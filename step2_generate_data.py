import json
import pickle
import random
import time
from collections import defaultdict

with open('mtc_bus_routes.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

stop_to_routes = defaultdict(set)
route_stages = {}

for route in data:
    rno = route['route_no']
    stages = [s['stage_name'] for s in route['stages']]
    route_stages[rno] = stages
    for s in stages:
        stop_to_routes[s].add(rno)

all_stops = sorted(set(stop_to_routes.keys()))
all_routes = sorted(route_stages.keys())

stop2id  = {s: i for i, s in enumerate(all_stops)}
id2stop  = {i: s for s, i in stop2id.items()}
route2id = {r: i for i, r in enumerate(all_routes)}
id2route = {i: r for r, i in route2id.items()}

print(f"Loaded {len(all_routes)} routes, {len(all_stops)} stops")


def find_direct(fr, to):
    common = stop_to_routes.get(fr, set()) & stop_to_routes.get(to, set())
    results = []
    for rno in common:
        stages = route_stages[rno]
        if fr in stages and to in stages:
            fi, ti = stages.index(fr), stages.index(to)
            if fi < ti:
                results.append(rno)
    return sorted(results)


def find_connecting_fast(fr, to):
    results = []
    for r1 in stop_to_routes.get(fr, set()):
        s1 = route_stages[r1]
        fi = s1.index(fr)
        for transfer in s1[fi + 1:]:
            for r2 in stop_to_routes.get(transfer, set()):
                if r2 == r1:
                    continue
                s2 = route_stages[r2]
                if to not in s2:
                    continue
                tri, ti = s2.index(transfer), s2.index(to)
                if tri < ti:
                    t1i = s1.index(transfer)
                    total = (t1i - fi) + (ti - tri)
                    results.append((r1, transfer, r2, total))

    seen = set()
    unique = []
    for r in sorted(results, key=lambda x: x[3]):
        key = (r[0], r[1], r[2])
        if key not in seen:
            seen.add(key)
            unique.append(r)
        if len(unique) >= 3:
            break
    return unique


print("Generating training data...")

training_data = []
start_time = time.time()

# walk every route and collect all (from, to) pairs that have a direct bus
direct_count = 0
pair_set = set()

for rno, stages in route_stages.items():
    for i in range(len(stages)):
        for j in range(i + 1, len(stages)):
            fr, to = stages[i], stages[j]
            if (fr, to) in pair_set:
                continue
            pair_set.add((fr, to))

            direct_routes = find_direct(fr, to)
            training_data.append({
                'from_id': stop2id[fr],
                'to_id': stop2id[to],
                'has_direct': True,
                'direct_routes': [route2id[r] for r in direct_routes],
                'best_connecting': None
            })
            direct_count += 1

print(f"  Direct pairs: {direct_count}")

# randomly sample pairs for connecting / no-route examples
connecting_count = 0
no_route_count = 0
max_samples = 15000
max_attempts = 100000

random.seed(42)
attempts = 0
stop_list = list(all_stops)

while connecting_count < max_samples and attempts < max_attempts:
    attempts += 1
    fr = random.choice(stop_list)
    to = random.choice(stop_list)

    if fr == to or (fr, to) in pair_set:
        continue
    pair_set.add((fr, to))

    direct = find_direct(fr, to)
    if direct:
        training_data.append({
            'from_id': stop2id[fr],
            'to_id': stop2id[to],
            'has_direct': True,
            'direct_routes': [route2id[r] for r in direct],
            'best_connecting': None
        })
        direct_count += 1
        continue

    conn = find_connecting_fast(fr, to)
    if conn:
        best = conn[0]
        training_data.append({
            'from_id': stop2id[fr],
            'to_id': stop2id[to],
            'has_direct': False,
            'direct_routes': [],
            'best_connecting': {
                'bus1': route2id[best[0]],
                'transfer': stop2id[best[1]],
                'bus2': route2id[best[2]]
            }
        })
        connecting_count += 1
    else:
        training_data.append({
            'from_id': stop2id[fr],
            'to_id': stop2id[to],
            'has_direct': False,
            'direct_routes': [],
            'best_connecting': None
        })
        no_route_count += 1

    if (connecting_count + no_route_count) % 2000 == 0 and (connecting_count + no_route_count) > 0:
        print(f"  ... {connecting_count} connecting, {no_route_count} no-route")

elapsed = time.time() - start_time
print(f"  Connecting: {connecting_count}, no-route: {no_route_count}  ({elapsed:.1f}s)")

random.shuffle(training_data)

print(f"\nTotal examples: {len(training_data)}")
print(f"  direct={direct_count}, connecting={connecting_count}, no-route={no_route_count}")

output = {
    'training_data': training_data,
    'stop2id': stop2id,
    'id2stop': id2stop,
    'route2id': route2id,
    'id2route': id2route,
    'num_stops': len(all_stops),
    'num_routes': len(all_routes)
}

with open('training_data.pkl', 'wb') as f:
    pickle.dump(output, f)

print("Saved to training_data.pkl")
