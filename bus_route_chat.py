import json
import math
import re
import difflib
from collections import defaultdict

import torch
import torch.nn as nn

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class BusRouteSLM(nn.Module):
    # must match exactly what was saved in step3_train_model.py
    def __init__(self, num_stops, num_routes, d_model=128, nhead=4,
                 num_layers=4, dim_ff=256, dropout=0.0):
        super().__init__()
        self.d_model = d_model
        self.stop_embedding = nn.Embedding(num_stops, d_model)
        self.position_embedding = nn.Embedding(2, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.shared_fc = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),     nn.GELU(), nn.Dropout(dropout),
        )
        self.head_has_direct     = nn.Linear(d_model, 1)
        self.head_direct_routes  = nn.Linear(d_model, num_routes)
        self.head_has_connecting = nn.Linear(d_model, 1)
        self.head_transfer       = nn.Linear(d_model, num_stops)
        self.head_bus1           = nn.Linear(d_model, num_routes)
        self.head_bus2           = nn.Linear(d_model, num_routes)

    def forward(self, from_ids, to_ids):
        B = from_ids.size(0)
        pos = torch.arange(2, device=from_ids.device).unsqueeze(0).expand(B, -1)
        x = self.stop_embedding(torch.stack([from_ids, to_ids], dim=1)) + self.position_embedding(pos)
        x = self.norm(self.transformer(x * math.sqrt(self.d_model)))
        h = self.shared_fc(torch.cat([x[:, 0, :], x[:, 1, :]], dim=1))
        return (
            self.head_has_direct(h).squeeze(-1),
            self.head_direct_routes(h),
            self.head_has_connecting(h).squeeze(-1),
            self.head_transfer(h),
            self.head_bus1(h),
            self.head_bus2(h)
        )


class NLPParser:
    """Pull FROM and TO stop names out of natural language."""

    GREETINGS = ['hi', 'hello', 'hey', 'good morning', 'good evening',
                 'good afternoon', 'thanks', 'thank you', 'ok', 'okay']
    HELP_WORDS = ['help', 'how to use', 'what can you do', 'usage', 'commands']

    NOISE = {
        'please', 'pls', 'me', 'find', 'show', 'tell', 'give',
        'the', 'a', 'an', 'any', 'some', 'bus', 'route', 'number', 'no',
        'direct', 'connecting', 'available', 'options', 'stop', 'station',
        'i', 'want', 'need', 'go', 'travel', 'get', 'reach', 'take',
        'how', 'can', 'what', 'which', 'is', 'are', 'there', 'do', 'does',
        'will', 'shall', 'should', 'would', 'could', 'going', 'goes',
    }

    def __init__(self):
        # reversed=True means group1 is the TO stop, group2 is FROM
        self._patterns = [
            (re.compile(r'\bfrom\s+(.+?)\s+to\s+(.+)',      re.I), False),
            (re.compile(r'\breach\s+(.+?)\s+from\s+(.+)',   re.I), True),
            (re.compile(r'\bbetween\s+(.+?)\s+and\s+(.+)', re.I), False),
            (re.compile(r'^[^a-z]*(.+?)\s+to\s+(.+?)[\s?!.]*$', re.I), False),
        ]

    def _clean(self, raw):
        text = re.sub(r'[?!.,;:"\']]', '', raw).strip()
        words = [w for w in text.split() if w.lower() not in self.NOISE]
        return ' '.join(words).strip().upper()

    def parse(self, message):
        msg = message.strip()
        if not msg:
            return 'empty', None, None

        low = msg.lower()

        for g in self.GREETINGS:
            if low == g or low.startswith(g + ' ') or low.startswith(g + ','):
                return 'greeting', None, None

        for h in self.HELP_WORDS:
            if h in low:
                return 'help', None, None

        for pattern, reversed_order in self._patterns:
            m = pattern.search(msg)
            if m and len(m.groups()) >= 2:
                g1, g2 = m.group(1), m.group(2)
                from_raw, to_raw = (g2, g1) if reversed_order else (g1, g2)
                fr = self._clean(from_raw)
                to = self._clean(to_raw)
                if fr and to:
                    return 'route_query', fr, to

        return 'unknown', None, None


class StopMatcher:
    """Fuzzy match typed stop names to the real MTC stop list."""

    def __init__(self, all_stops):
        self.all_stops = sorted(all_stops)
        self.stop_set = set(all_stops)
        self.word_index = defaultdict(set)
        for stop in self.all_stops:
            for word in stop.split():
                self.word_index[word].add(stop)

    def match(self, query):
        """Returns (best_match, confidence, alternatives)."""
        q = query.strip().upper()

        if q in self.stop_set:
            return q, 1.0, []

        subs = sorted((s for s in self.all_stops if q in s), key=len)
        if len(subs) == 1:
            return subs[0], 0.95, []
        if len(subs) > 1:
            return subs[0], 0.90, subs[1:5]

        # check if the full stop name appears inside the query
        rev = [s for s in self.all_stops if s in q]
        if rev:
            return max(rev, key=len), 0.85, []

        # word overlap
        qwords = set(q.split())
        candidates = set()
        for w in qwords:
            if w in self.word_index:
                candidates.update(self.word_index[w])

        if candidates:
            scored = []
            for stop in candidates:
                sw = set(stop.split())
                score = len(qwords & sw) / max(len(qwords), len(sw))
                scored.append((stop, score))
            scored.sort(key=lambda x: -x[1])
            if scored[0][1] > 0.5:
                return scored[0][0], scored[0][1], [s for s, _ in scored[1:5]]

        close = difflib.get_close_matches(q, self.all_stops, n=5, cutoff=0.5)
        if close:
            ratio = difflib.SequenceMatcher(None, q, close[0]).ratio()
            return close[0], ratio, close[1:]

        for stop in self.all_stops:
            if any(difflib.SequenceMatcher(None, q, w).ratio() > 0.7 for w in stop.split()):
                return stop, 0.6, []

        return None, 0.0, []


class RouteEngine:
    def __init__(self, route_data, model, stop2id, id2stop, id2route, device):
        self.model = model
        self.stop2id = stop2id
        self.id2stop = id2stop
        self.id2route = id2route
        self.device = device

        self.stop_to_routes = defaultdict(set)
        self.route_stages = {}
        for route in route_data:
            rno = route['route_no']
            stages = [s['stage_name'] for s in route['stages']]
            self.route_stages[rno] = stages
            for s in stages:
                self.stop_to_routes[s].add(rno)

    def find_direct(self, fr, to):
        common = self.stop_to_routes.get(fr, set()) & self.stop_to_routes.get(to, set())
        results = []
        for rno in common:
            s = self.route_stages[rno]
            if fr in s and to in s:
                fi, ti = s.index(fr), s.index(to)
                if fi < ti:
                    results.append((rno, ti - fi, s[fi:ti + 1]))
        results.sort(key=lambda x: x[1])
        return results

    def find_connecting(self, fr, to, limit=3):
        results = []
        for r1 in self.stop_to_routes.get(fr, set()):
            s1 = self.route_stages[r1]
            fi = s1.index(fr)
            for transfer in s1[fi + 1:]:
                for r2 in self.stop_to_routes.get(transfer, set()):
                    if r2 == r1:
                        continue
                    s2 = self.route_stages[r2]
                    if to not in s2:
                        continue
                    tri, ti = s2.index(transfer), s2.index(to)
                    if tri < ti:
                        t1i = s1.index(transfer)
                        total = (t1i - fi) + (ti - tri)
                        results.append((r1, r2, transfer, t1i - fi, ti - tri, total,
                                        s1[fi:t1i + 1], s2[tri:ti + 1]))
        seen = set()
        unique = []
        for r in sorted(results, key=lambda x: x[5]):
            key = (r[0], r[2], r[1])
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique[:limit]

    def slm_confidence(self, fr, to):
        if fr not in self.stop2id or to not in self.stop2id:
            return None
        from_t = torch.tensor([self.stop2id[fr]], dtype=torch.long, device=self.device)
        to_t   = torch.tensor([self.stop2id[to]],   dtype=torch.long, device=self.device)
        with torch.no_grad():
            hd, _, hc, *_ = self.model(from_t, to_t)
        return {
            'direct_conf':  torch.sigmoid(hd).item() * 100,
            'connect_conf': torch.sigmoid(hc).item() * 100,
        }

    def search(self, fr, to):
        slm = self.slm_confidence(fr, to)

        direct = self.find_direct(fr, to)
        if direct:
            return {'type': 'direct', 'routes': direct, 'slm': slm}

        connecting = self.find_connecting(fr, to)
        if connecting:
            return {'type': 'connecting', 'connecting': connecting, 'slm': slm}

        return {'type': 'no_route', 'slm': slm}


class BusChatbot:
    def __init__(self, engine, matcher, parser):
        self.engine  = engine
        self.matcher = matcher
        self.parser  = parser

    def respond(self, message):
        intent, from_raw, to_raw = self.parser.parse(message)

        if intent == 'empty':
            return "Please type something! e.g. \"from Tambaram to Adyar\""
        if intent == 'greeting':
            return ("Hi! I'm your MTC Chennai bus route assistant.\n"
                    "Tell me where you want to go: \"from Tambaram to Adyar\"")
        if intent == 'help':
            return ("Just say where you're coming from and going to:\n"
                    "  \"I want to go from Tambaram to Thiruvanmiyur\"\n"
                    "  \"bus from Parrys to Koyambedu\"\n"
                    "  \"Chromepet to Guindy\"\n"
                    "Type 'quit' to exit.")
        if intent == 'unknown':
            return "I couldn't understand that. Try: \"from X to Y\" or type 'help'."

        from_stop, from_conf, _ = self.matcher.match(from_raw)
        if from_stop is None:
            return f"Couldn't find a stop matching \"{from_raw}\". Try a different spelling."

        to_stop, to_conf, _ = self.matcher.match(to_raw)
        if to_stop is None:
            return f"Couldn't find a stop matching \"{to_raw}\". Try a different spelling."

        if from_stop == to_stop:
            return f"FROM and TO both resolved to {from_stop}!"

        lines = []

        if from_conf < 1.0:
            lines.append(f"  FROM: {from_stop}  (guessed from \"{from_raw}\", {from_conf*100:.0f}% sure)")
        else:
            lines.append(f"  FROM: {from_stop}")

        if to_conf < 1.0:
            lines.append(f"  TO:   {to_stop}  (guessed from \"{to_raw}\", {to_conf*100:.0f}% sure)")
        else:
            lines.append(f"  TO:   {to_stop}")

        lines.append("")

        result = self.engine.search(from_stop, to_stop)

        if result['type'] == 'direct':
            routes = result['routes']
            lines.append("  DIRECT BUS: " + ", ".join(r[0] for r in routes))
            if result['slm']:
                lines.append(f"  (SLM confidence: {result['slm']['direct_conf']:.0f}%)")
            lines.append("")
            for rno, stops, path in routes[:5]:
                lines.append(f"  Bus {rno} — {stops} stops")
                lines.append(f"    {' -> '.join(path)}")
                lines.append("")

        elif result['type'] == 'connecting':
            lines.append("  No direct bus. Connecting options:")
            lines.append("")
            for i, (r1, r2, transfer, s1, s2, total, p1, p2) in enumerate(result['connecting'], 1):
                lines.append(f"  Option {i}:  ({total} total stops)")
                lines.append(f"    Take Bus {r1} ({s1} stops):")
                lines.append(f"      {' -> '.join(p1)}")
                lines.append(f"    Get off at {transfer}")
                lines.append(f"    Take Bus {r2} ({s2} stops):")
                lines.append(f"      {' -> '.join(p2)}")
                lines.append("")
        else:
            lines.append("  No direct or connecting route found.")
            lines.append("  These stops may not be well-connected.")

        return "\n".join(lines)


def main():
    print("Loading MTC chatbot...")

    with open('mtc_bus_routes.json', 'r', encoding='utf-8') as f:
        route_data = json.load(f)

    cp = torch.load('bus_route_slm.pth', map_location=DEVICE, weights_only=False)
    model = BusRouteSLM(
        num_stops=cp['num_stops'], num_routes=cp['num_routes'],
        d_model=cp['d_model'], nhead=cp['nhead'],
        num_layers=cp['num_layers'], dim_ff=cp['dim_ff']
    ).to(DEVICE)
    model.load_state_dict(cp['model_state_dict'])
    model.eval()

    all_stops = set(cp['stop2id'].keys())
    parser  = NLPParser()
    matcher = StopMatcher(all_stops)
    engine  = RouteEngine(route_data, model, cp['stop2id'], cp['id2stop'], cp['id2route'], DEVICE)
    chatbot = BusChatbot(engine, matcher, parser)

    print(f"Ready! {len(route_data)} routes, {len(all_stops)} stops  (accuracy: {cp['val_acc']:.1f}%)")
    print("Type where you want to go. 'quit' to exit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue
        if user_input.lower() in ('quit', 'exit', 'bye', 'q'):
            print("Bye!")
            break

        print()
        print("Bot:", chatbot.respond(user_input))
        print()


if __name__ == '__main__':
    main()
