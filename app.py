"""
app.py
------
Flask backend for the MTC Chennai Bus Route Chatbot.

Combines an NLP message parser, a fuzzy stop-name matcher, and two
route-finding strategies (direct & single-transfer) backed by a
lightweight Transformer SLM that provides a confidence score.

"""

from __future__ import annotations

import json
import logging
import math
import re
import difflib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_file

# Logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Configuration

DATA_FILE = Path("mtc_bus_routes.json")
MODEL_FILE = Path("bus_route_slm.pth")
FRONTEND_FILE = Path("index_updated.html")
HOST = "0.0.0.0"
PORT = 5000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model definition


class BusRouteSLM(nn.Module):
    """Transformer encoder that classifies a (from_stop, to_stop) pair.

    Outputs logits for:
      - **has_direct**:    Binary flag — is a direct bus available?
      - **direct_routes**: Ranked probability over all routes.
      - **has_connecting**: Binary flag — is a transfer route available?
      - **transfer_stop**: Most likely transfer stop.
      - **bus1 / bus2**:   Leg-1 and leg-2 routes for a transfer journey.
    """

    def __init__(
        self,
        num_stops: int,
        num_routes: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_ff: int = 256,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.stop_embedding = nn.Embedding(num_stops, d_model)
        self.position_embedding = nn.Embedding(2, d_model)  # positions: 0=from, 1=to

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        paired_dim = d_model * 2
        self.shared_fc = nn.Sequential(
            nn.Linear(paired_dim, paired_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(paired_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.head_has_direct = nn.Linear(d_model, 1)
        self.head_direct_routes = nn.Linear(d_model, num_routes)
        self.head_has_connecting = nn.Linear(d_model, 1)
        self.head_transfer = nn.Linear(d_model, num_stops)
        self.head_bus1 = nn.Linear(d_model, num_routes)
        self.head_bus2 = nn.Linear(d_model, num_routes)

    def forward(
        self, from_ids: torch.Tensor, to_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, ...]:
        batch = from_ids.size(0)
        positions = torch.arange(2, device=from_ids.device).unsqueeze(0).expand(batch, -1)
        stop_ids = torch.stack([from_ids, to_ids], dim=1)

        x = self.stop_embedding(stop_ids) + self.position_embedding(positions)
        x = x * math.sqrt(self.d_model)
        x = self.norm(self.transformer(x))

        # Pool both stop representations into a single vector
        h = self.shared_fc(torch.cat([x[:, 0, :], x[:, 1, :]], dim=1))

        return (
            self.head_has_direct(h).squeeze(-1),
            self.head_direct_routes(h),
            self.head_has_connecting(h).squeeze(-1),
            self.head_transfer(h),
            self.head_bus1(h),
            self.head_bus2(h),
        )


# NLP parser

# Words discarded when cleaning a stop name captured from user input
_NOISE_WORDS: Set[str] = {
    "please", "pls", "me", "find", "show", "tell", "give",
    "the", "a", "an", "any", "some", "bus", "route", "number", "no",
    "direct", "connecting", "available", "options", "stop", "station",
    "i", "want", "need", "go", "travel", "get", "reach", "take",
    "how", "can", "what", "which", "is", "are", "there", "do", "does",
    "will", "shall", "should", "would", "could", "going", "goes",
}

# (pattern, swap_groups) — if swap_groups is True, group 2 is FROM and group 1 is TO
_ROUTE_PATTERNS: List[Tuple[re.Pattern, bool]] = [
    (re.compile(r"\bfrom\s+(.+?)\s+to\s+(.+)", re.I), False),
    (re.compile(r"\breach\s+(.+?)\s+from\s+(.+)", re.I), True),
    (re.compile(r"\bbetween\s+(.+?)\s+and\s+(.+)", re.I), False),
    (re.compile(r"^[^a-z]*(.+?)\s+to\s+(.+?)[\s?!.]*$", re.I), False),
]

_GREETINGS: Tuple[str, ...] = (
    "hi", "hello", "hey", "good morning", "good evening",
    "good afternoon", "thanks", "thank you", "ok", "okay",
)


def _clean_stop(raw: str) -> str:
    """Strip punctuation and noise words; return an uppercased stop name."""
    text = re.sub(r'[?!.,;:"\']', "", raw).strip()
    words = [w for w in text.split() if w.lower() not in _NOISE_WORDS]
    return " ".join(words).strip().upper()


def parse_message(message: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Classify *message* and extract FROM / TO stop names where applicable.

    Returns:
        intent: One of ``'route'``, ``'greeting'``, ``'help'``,
                ``'unknown'``, or ``'empty'``.
        from_stop: Cleaned FROM stop, or ``None``.
        to_stop:   Cleaned TO stop, or ``None``.
    """
    message = message.strip()
    if not message:
        return "empty", None, None

    lowered = message.lower()

    for greeting in _GREETINGS:
        if lowered == greeting or lowered.startswith(greeting + " "):
            return "greeting", None, None

    if "help" in lowered:
        return "help", None, None

    for pattern, swap in _ROUTE_PATTERNS:
        match = pattern.search(message)
        if match and len(match.groups()) >= 2:
            g1, g2 = match.group(1), match.group(2)
            raw_from, raw_to = (g2, g1) if swap else (g1, g2)
            from_stop = _clean_stop(raw_from)
            to_stop = _clean_stop(raw_to)
            if from_stop and to_stop:
                return "route", from_stop, to_stop

    return "unknown", None, None


# Fuzzy stop matcher


def match_stop(query: str, stops_list: List[str], stop_set: Set[str]) -> Optional[str]:
    """Resolve *query* to the closest canonical stop name.

    Strategy (in order):
      1. Exact match.
      2. Shortest substring match.
      3. Fuzzy difflib match (cutoff = 0.5).
    """
    q = query.upper()

    if q in stop_set:
        return q

    substring_matches = sorted((s for s in stops_list if q in s), key=len)
    if substring_matches:
        return substring_matches[0]

    close = difflib.get_close_matches(q, stops_list, n=1, cutoff=0.5)
    return close[0] if close else None


# Application startup — load data & model

log.info("Loading route data from '%s'...", DATA_FILE)
with DATA_FILE.open("r", encoding="utf-8") as _fh:
    route_data: list = json.load(_fh)

log.info("Loading SLM checkpoint from '%s'...", MODEL_FILE)
_cp = torch.load(str(MODEL_FILE), map_location=DEVICE, weights_only=False)

slm: BusRouteSLM = BusRouteSLM(
    num_stops=_cp["num_stops"],
    num_routes=_cp["num_routes"],
    d_model=_cp["d_model"],
    nhead=_cp["nhead"],
    num_layers=_cp["num_layers"],
    dim_ff=_cp["dim_ff"],
).to(DEVICE)
slm.load_state_dict(_cp["model_state_dict"])
slm.eval()

stop2id: Dict[str, int] = _cp["stop2id"]
all_stops_list: List[str] = sorted(stop2id)
stop_set: Set[str] = set(all_stops_list)

# Build route lookup indexes
stop_to_routes: Dict[str, set] = defaultdict(set)
route_stages: Dict[str, List[str]] = {}

for _r in route_data:
    _rno = _r["route_no"]
    _stages = [s["stage_name"] for s in _r["stages"]]
    route_stages[_rno] = _stages
    for _s in _stages:
        stop_to_routes[_s].add(_rno)

log.info("Ready — %d routes, %d stops.", len(route_data), len(stop_set))

# Algorithmic route finding


def find_direct(from_stop: str, to_stop: str) -> List[dict]:
    """Return direct routes from *from_stop* to *to_stop*, sorted by stop count."""
    shared = stop_to_routes.get(from_stop, set()) & stop_to_routes.get(to_stop, set())
    results: List[dict] = []

    for rno in shared:
        stages = route_stages[rno]
        if from_stop in stages and to_stop in stages:
            fi = stages.index(from_stop)
            ti = stages.index(to_stop)
            if fi < ti:
                results.append({"bus": rno, "stops": ti - fi, "path": stages[fi : ti + 1]})

    results.sort(key=lambda x: x["stops"])
    return results


def find_connecting(from_stop: str, to_stop: str, *, limit: int = 3) -> List[dict]:
    """Return single-transfer routes, deduplicated and ranked by total stop count."""
    candidates: List[dict] = []

    for r1 in stop_to_routes.get(from_stop, set()):
        stages1 = route_stages[r1]
        fi = stages1.index(from_stop)

        for transfer in stages1[fi + 1 :]:
            for r2 in stop_to_routes.get(transfer, set()):
                if r2 == r1:
                    continue
                stages2 = route_stages[r2]
                if to_stop not in stages2:
                    continue

                tri = stages2.index(transfer)
                ti = stages2.index(to_stop)
                if tri < ti:
                    t1i = stages1.index(transfer)
                    total = (t1i - fi) + (ti - tri)
                    candidates.append({
                        "bus1": r1,
                        "bus2": r2,
                        "transfer": transfer,
                        "stops1": t1i - fi,
                        "stops2": ti - tri,
                        "total": total,
                        "path1": stages1[fi : t1i + 1],
                        "path2": stages2[tri : ti + 1],
                    })

    seen: Set[Tuple[str, str, str]] = set()
    unique: List[dict] = []
    for c in sorted(candidates, key=lambda x: x["total"]):
        key = (c["bus1"], c["transfer"], c["bus2"])
        if key not in seen:
            seen.add(key)
            unique.append(c)

    return unique[:limit]


def get_slm_confidence(from_stop: str, to_stop: str) -> Optional[float]:
    """Return the SLM's direct-route confidence (0–100), or ``None`` if unavailable."""
    if from_stop not in stop2id or to_stop not in stop2id:
        return None

    from_tensor = torch.tensor([stop2id[from_stop]], dtype=torch.long, device=DEVICE)
    to_tensor = torch.tensor([stop2id[to_stop]], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        has_direct, *_ = slm(from_tensor, to_tensor)

    return round(torch.sigmoid(has_direct).item() * 100, 1)


# Flask application

app = Flask(__name__)


@app.route("/")
def home() -> object:
    return send_file(str(FRONTEND_FILE))


@app.route("/chat", methods=["POST"])
def chat() -> object:
    """Handle a chatbot message and return a route reply as JSON."""
    message: str = request.json.get("message", "")
    intent, raw_from, raw_to = parse_message(message)

    # -- Handle non-route intents ------------------------------------------
    if intent == "empty":
        return jsonify({"reply": 'Please type something! Try: "from Tambaram to Adyar"'})

    if intent == "greeting":
        return jsonify({
            "reply": (
                "Hello! Tell me where you want to go.\n"
                "Example: \"from Tambaram to Thiruvanmiyur\""
            )
        })

    if intent == "help":
        return jsonify({
            "reply": (
                "Just type your journey!\n\n"
                "Examples:\n"
                '"from Tambaram to Adyar"\n'
                '"bus from Parrys to Koyambedu"\n'
                '"chromepet to guindy"\n'
                '"how to reach Koyambedu from Avadi?"'
            )
        })

    if intent == "unknown":
        return jsonify({"reply": 'Sorry, I didn\'t understand.\nTry: "from Tambaram to Adyar"'})

    # -- Resolve stop names ------------------------------------------------
    from_stop = match_stop(raw_from, all_stops_list, stop_set)
    to_stop = match_stop(raw_to, all_stops_list, stop_set)

    if not from_stop:
        return jsonify({"reply": f'Could not find stop: "{raw_from}"\nPlease check the name.'})
    if not to_stop:
        return jsonify({"reply": f'Could not find stop: "{raw_to}"\nPlease check the name.'})
    if from_stop == to_stop:
        return jsonify({"reply": f"FROM and TO are the same stop: {from_stop}"})

    # -- SLM confidence annotation -----------------------------------------
    confidence = get_slm_confidence(from_stop, to_stop)
    conf_note = f"\n[SLM Confidence: {confidence}%]" if confidence is not None else ""

    # -- Direct routes -----------------------------------------------------
    direct = find_direct(from_stop, to_stop)
    if direct:
        bus_list = ", ".join(d["bus"] for d in direct)
        lines = [
            "DIRECT BUS AVAILABLE!\n",
            f"FROM: {from_stop}",
            f"TO:   {to_stop}\n",
            f"Bus No(s): {bus_list}\n",
        ]
        for d in direct[:5]:
            lines.append(f"Bus {d['bus']} ({d['stops']} stops)")
            lines.append(" → ".join(d["path"]) + "\n")
        lines.append(conf_note)
        return jsonify({"reply": "\n".join(lines), "type": "direct"})

    # -- Connecting routes -------------------------------------------------
    connecting = find_connecting(from_stop, to_stop)
    if connecting:
        lines = [
            "NO DIRECT BUS\n",
            f"FROM: {from_stop}",
            f"TO:   {to_stop}\n",
            "Connecting options:\n",
        ]
        for i, c in enumerate(connecting, 1):
            lines.append(f"Option {i} ({c['total']} total stops)")
            lines.append(f"  Step 1: Bus {c['bus1']} ({c['stops1']} stops)")
            lines.append("  " + " → ".join(c["path1"]))
            lines.append(f"  Transfer at: {c['transfer']}")
            lines.append(f"  Step 2: Bus {c['bus2']} ({c['stops2']} stops)")
            lines.append("  " + " → ".join(c["path2"]) + "\n")
        lines.append(conf_note)
        return jsonify({"reply": "\n".join(lines), "type": "connecting"})

    return jsonify({
        "reply": f"No route found between {from_stop} and {to_stop}."
    })


# Entry point

if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False)
