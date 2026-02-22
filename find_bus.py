import json
import sys
from collections import defaultdict
from pathlib import Path


DATA_FILE = Path("mtc_bus_routes.json")
MAX_CHOICES = 20


def load_data():
    with DATA_FILE.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def build_indexes(data):
    stop_to_routes = defaultdict(set)
    route_stages = {}
    for route in data:
        rno = route["route_no"]
        stages = [s["stage_name"] for s in route["stages"]]
        route_stages[rno] = stages
        for stop in stages:
            stop_to_routes[stop].add(rno)
    return stop_to_routes, route_stages


def resolve_stop(query, all_stops):
    q = query.strip().upper()
    if q in all_stops:
        return q

    candidates = sorted(s for s in all_stops if q in s)
    if not candidates:
        print(f"  Stop '{query}' not found.")
        return None
    if len(candidates) == 1:
        return candidates[0]

    display = candidates[:MAX_CHOICES]
    leftover = len(candidates) - MAX_CHOICES

    print(f"\n  Multiple stops match '{query}':")
    for i, stop in enumerate(display, 1):
        print(f"    {i:2d}. {stop}")
    if leftover > 0:
        print(f"    ... {leftover} more. Be more specific.")
        return None

    raw = input(f"  Pick a number (1-{len(display)}): ").strip()
    if raw.isdigit() and 1 <= int(raw) <= len(display):
        return display[int(raw) - 1]
    return None


def find_direct(origin, destination, stop_to_routes, route_stages):
    shared = stop_to_routes[origin] & stop_to_routes[destination]
    results = []
    for rno in shared:
        stages = route_stages[rno]
        fi, ti = stages.index(origin), stages.index(destination)
        if fi < ti:
            results.append((rno, ti - fi, stages[fi:ti + 1]))
    results.sort(key=lambda x: x[1])
    return results


def find_connecting(origin, destination, stop_to_routes, route_stages, limit=5):
    results = []
    for r1 in stop_to_routes[origin]:
        s1 = route_stages[r1]
        fi = s1.index(origin)
        for transfer in s1[fi + 1:]:
            for r2 in stop_to_routes[transfer]:
                if r2 == r1:
                    continue
                s2 = route_stages[r2]
                if destination not in s2:
                    continue
                ti2 = s2.index(transfer)
                di2 = s2.index(destination)
                if ti2 < di2:
                    ti1 = s1.index(transfer)
                    leg1 = ti1 - fi
                    leg2 = di2 - ti2
                    results.append((r1, r2, transfer, leg1, leg2, leg1 + leg2,
                                    s1[fi:ti1 + 1], s2[ti2:di2 + 1]))

    seen = set()
    unique = []
    for r in sorted(results, key=lambda x: x[5]):
        key = (r[0], r[2], r[1])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique[:limit]


def show_direct(results):
    print("\n  " + "=" * 50)
    print("   DIRECT BUS AVAILABLE!")
    print("   Bus No(s):", ", ".join(r[0] for r in results))
    print("  " + "-" * 50)
    for rno, stops, path in results:
        print(f"   Bus {rno:<8s} | {stops} stops")
        print(f"     {path[0]} → {path[-1]}")
        print(f"     Route: {' → '.join(path)}")
        print()


def show_connecting(results):
    print("\n  " + "=" * 50)
    print("   NO DIRECT BUS — CONNECTING OPTIONS")
    print("  " + "=" * 50)
    for i, (r1, r2, transfer, leg1, leg2, total, p1, p2) in enumerate(results, 1):
        print(f"\n   Option {i}:")
        print(f"     Take Bus {r1}  ({leg1} stops)")
        print(f"       [{' → '.join(p1)}]")
        print(f"     Get down at: {transfer}")
        print(f"     Then Bus {r2}  ({leg2} stops)")
        print(f"       [{' → '.join(p2)}]")
        print(f"     Total: {total} stops")
        print("  " + "-" * 44)


def main():
    data = load_data()
    stop_to_routes, route_stages = build_indexes(data)
    all_stops = set(stop_to_routes.keys())

    print("=" * 50)
    print("   MTC Chennai Bus Route Finder")
    print(f"   {len(data)} routes | {len(all_stops)} stops")
    print("=" * 50)

    while True:
        print()
        fr_input = input("  FROM stop (or 'q' to quit): ").strip()
        if fr_input.lower() in ("q", "quit", "exit"):
            break

        origin = resolve_stop(fr_input, all_stops)
        if not origin:
            continue

        to_input = input("  TO stop: ").strip()
        destination = resolve_stop(to_input, all_stops)
        if not destination:
            continue

        if origin == destination:
            print("  FROM and TO are the same stop!")
            continue

        print(f"\n  Searching: {origin} → {destination} ...\n")

        direct = find_direct(origin, destination, stop_to_routes, route_stages)
        if direct:
            show_direct(direct)
        else:
            connecting = find_connecting(origin, destination, stop_to_routes, route_stages)
            if connecting:
                show_connecting(connecting)
            else:
                print("  No direct or connecting bus found.")

    print("\n  Goodbye!")
    sys.exit(0)


if __name__ == "__main__":
    main()
