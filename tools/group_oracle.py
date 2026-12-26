"""Offline lower bound for a fully associative cache of equal-sized expert slots."""
import argparse
import csv
from collections import defaultdict, deque


def replay(rows, k, capacity):
    if not rows or k < 1 or len(rows) % k or capacity < k:
        raise ValueError("incomplete trace or insufficient capacity")
    future = defaultdict(deque)
    groups = []
    for i in range(0, len(rows), k):
        group = rows[i:i+k]
        if len(set(group)) != k or len({l for l, _ in group}) != 1:
            raise ValueError(f"invalid top-k at row {i}")
        groups.append(group)
        for key in group:
            future[key].append(i)
    lru, optimal = {}, {}
    misses = [0, 0]
    for group in groups:
        for key in group:
            future[key].popleft()
        for policy, live in enumerate((lru, optimal)):
            misses[policy] += sum(key not in live for key in group)
            for key in group:
                live.pop(key, None)
                live[key] = None
            while len(live) > capacity:
                eligible = (x for x in live if x not in group)
                victim = (max(eligible, key=lambda x: future[x][0] if future[x] else len(rows))
                          if policy else next(eligible))
                del live[victim]
    return misses


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-layer", action="store_true", help="capacity in slots per layer")
    parser.add_argument("trace")
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--slots", type=int, nargs="+", required=True)
    args = parser.parse_args()
    with open(args.trace, newline="") as f:
        rows = [(int(r["layer"]), int(r["expert"])) for r in csv.DictReader(f)]
    for cap in args.slots:
        if args.per_layer:
            if not rows or args.k < 1:
                parser.error("empty trace or invalid k")
            parts = defaultdict(list)
            for i in range(0, len(rows), args.k):
                parts[rows[i][0]].extend(rows[i:i+args.k])
            lru, bound = map(sum, zip(*(replay(g, args.k, cap) for g in parts.values())))
        else:
            lru, bound = replay(rows, args.k, cap)
        print(f"slots={cap} accesses={len(rows)} grouped_lru={lru} grouped_belady={bound} "
              f"avoidable_pct={100*(lru-bound)/lru:.2f}")
