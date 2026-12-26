#!/usr/bin/env python3
"""Coactivation layout + hardware-aware MILP placement oracle.

Integrates:
- Hexora coactivation layout (nearest-neighbour ordering of experts that are
  requested together in the same routing group) -> minimizes read runs.
- Inkling grouped demand-cache MILP with UFS/DDR/DMA/contention costs ->
  chooses which experts to pin/resident under a byte budget.

Input trace: JSONL lines with {"epoch"/"step", "layer", "expert"} (or
{"layer","experts":[...]}), or CSV "step,layer,expert".  Output JSON contains
the layout per layer, static resident set, predicted read-run reduction and
the oracle plan.  This tool never modifies weights or backups.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def load_trace(path: Path):
    groups = defaultdict(set)          # (step, layer) -> experts
    seen_unknown = 0
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    step = int(row.get("step", row.get("epoch", 0)))
                    layer = int(row["layer"])
                    exp = int(row["expert"])
                except (KeyError, ValueError):
                    seen_unknown += 1
                    continue
                if exp >= 0:
                    groups[(step, layer)].add(exp)
    else:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                seen_unknown += 1
                continue
            if ev.get("event", "DEMAND_ROUTE") != "DEMAND_ROUTE":
                continue
            step = int(ev.get("epoch", ev.get("step", 0)))
            layer = int(ev["layer"])
            if "experts" in ev:
                for e in ev["experts"]:
                    if int(e) >= 0:
                        groups[(step, layer)].add(int(e))
            else:
                e = int(ev.get("expert", -1))
                if e >= 0:
                    groups[(step, layer)].add(e)
    return groups, seen_unknown


def coactivation_layout(groups, layer: int):
    sets = [s for (_, l), s in groups.items() if l == layer]
    freq = Counter()
    pairs = Counter()
    for s in sets:
        freq.update(s)
        for a, b in combinations(sorted(s), 2):
            pairs[(a, b)] += 1
    adj = defaultdict(Counter)
    for (a, b), c in pairs.items():
        adj[a][b] += c
        adj[b][a] += c
    remaining = set(freq)
    layout = []
    while remaining:
        if not layout:
            cur = max(remaining, key=lambda e: (freq[e], -e))
        else:
            prev = layout[-1]
            cur = max(remaining, key=lambda e: (adj[prev][e], freq[e], -e))
        layout.append(cur)
        remaining.remove(cur)
    return layout, freq, sets


def mean_runs(sets, pos):
    if not sets:
        return 0.0
    total = 0
    for s in sets:
        ids = sorted(pos[e] for e in s if e in pos)
        if not ids:
            continue
        runs = 1
        for a, b in zip(ids, ids[1:]):
            if b != a + 1:
                runs += 1
        total += runs
    return total / len(sets)


def hardware_costs(sizes, hw):
    ufs = float(hw.get("ufs_bytes_per_s", 2.7e9))
    ddr = float(hw.get("ddr_bytes_per_s", 20e9))
    dma = float(hw.get("dma_setup_s", 0.0))
    ops = float(hw.get("dma_ops_per_load", 1.0))
    qd = max(1.0, float(hw.get("qd", 4.0)))
    contention = float(hw.get("contention", 0.0))
    overlap = float(hw.get("overlap", 0.0))
    if ufs <= 0 or ddr <= 0 or not (0 <= overlap <= 1):
        raise ValueError("invalid hardware parameters")
    gain = min(qd, 4.0) ** 0.45
    scale = int(hw.get("scale", 1_000_000))
    out = {}
    for k, size in sizes.items():
        t_io = size / (ufs * gain / (1.0 + contention))
        t_dma = dma * ops
        t_ddr = size / ddr * (1.0 + contention)
        out[k] = max(1, int(math.ceil(((t_io + t_dma) * (1.0 - overlap) +
                                      t_ddr * (1.0 - overlap * 0.5)) * scale)))
    return out


def solve_milp_hardware(groups, sizes, budget, hw, timeout_s=20):
    """Grouped demand cache MILP using hardware costs (scipy optional)."""
    try:
        import numpy as np
        from scipy.optimize import milp, Bounds, LinearConstraint
        from scipy.sparse import lil_matrix
    except Exception as e:  # pragma: no cover - optional dependency
        return {"status": "unavailable", "reason": str(e)}
    keys = sorted(set().union(*groups)) if groups else []
    T, K = len(groups), len(keys)
    if type(budget) is not int or budget < 0:
        raise ValueError("invalid budget")
    if any(sum(sizes[k] for k in g) > budget for g in groups):
        return {"status": "infeasible"}
    if not T or not K:
        return {"status": "optimal_solver", "load_cost": 0, "plan": [[] for _ in groups]}
    costs = hardware_costs({k: sizes[k] for k in keys}, hw)
    N = T * K
    c = np.zeros(2 * N)
    lo = np.zeros(2 * N)
    hi = np.ones(2 * N)
    A = lil_matrix((T + 2 * N, 2 * N))
    ub = np.zeros(T + 2 * N)
    for t, g in enumerate(groups):
        ub[t] = budget
        for j, k in enumerate(keys):
            i = t * K + j
            A[t, i] = sizes[k]
            c[N + i] = costs[k]
            if k in g:
                lo[i] = 1
            else:
                hi[N + i] = 0
            row = T + 2 * i
            A[row, i] = 1
            A[row, N + i] = -1
            if t:
                A[row, i - K] = -1
            A[row + 1, N + i] = 1
            if t:
                A[row + 1, i - K] = 1
            ub[row + 1] = 1
    r = milp(c, integrality=np.ones(2 * N), bounds=Bounds(lo, hi),
             constraints=LinearConstraint(A.tocsr(), -np.inf, ub),
             options={"time_limit": timeout_s, "mip_rel_gap": 0.0})
    out = {"status": "optimal_solver" if r.status == 0 else
           "limit" if r.status == 1 else "solver_failure",
           "solver_status": int(r.status), "costs": {str(k): v for k, v in costs.items()}}
    if r.x is not None:
        plan = [[keys[j] for j in range(K) if r.x[t * K + j] > .5] for t in range(T)]
        out["plan"] = plan
        out["load_cost"] = sum(costs[k] for t, g in enumerate(groups)
                               for k in g if k not in (plan[t - 1] if t else []))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--budget-bytes", type=int, required=True)
    ap.add_argument("--expert-bytes", type=int, default=1_769_472)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ufs-bytes-s", type=float, default=2.7e9)
    ap.add_argument("--ddr-bytes-s", type=float, default=20e9)
    ap.add_argument("--dma-setup-s", type=float, default=2e-6)
    ap.add_argument("--qd", type=float, default=4.0)
    ap.add_argument("--contention", type=float, default=0.2)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--pins-per-layer", type=int, default=4)
    args = ap.parse_args()
    groups, bad = load_trace(args.trace)
    layers = sorted({l for _, l in groups})
    report = {"trace": str(args.trace), "bad_lines": bad, "layers": {},
              "budget_bytes": args.budget_bytes, "expert_bytes": args.expert_bytes}
    for layer in layers:
        layout, freq, sets = coactivation_layout(groups, layer)
        natural = {e: e for e in set(freq) | {e for s in sets for e in s}}
        pos = {e: i for i, e in enumerate(layout)}
        report["layers"][str(layer)] = {
            "layout": layout,
            "runs_natural": round(mean_runs(sets, natural), 3),
            "runs_coactivation": round(mean_runs(sets, pos), 3),
            "freq_top": freq.most_common(8),
        }
    # MILP over per-layer routing groups ordered by step; expert key = (layer, e).
    ordered_keys = [(step, layer, e) for (step, layer), s in sorted(groups.items()) for e in sorted(s)]
    ordered_groups = []
    for key in sorted(groups):
        ordered_groups.append({(key[1], e) for e in groups[key]})
    sizes = {(layer, e): args.expert_bytes
             for (_, layer, e) in ordered_keys}
    # key by (layer,expert) so identical experts share residency across steps
    hw = {"ufs_bytes_per_s": args.ufs_bytes_s, "ddr_bytes_per_s": args.ddr_bytes_s,
          "dma_setup_s": args.dma_setup_s, "qd": args.qd,
          "contention": args.contention, "overlap": args.overlap}
    sol = solve_milp_hardware(ordered_groups, sizes, args.budget_bytes, hw, args.timeout)
    if "plan" in sol:
        sol["plan"] = [[list(k) for k in step] for step in sol["plan"]]
    report["milp"] = sol
    # Static pin suggestion: hottest experts fitting the budget.
    freq_all = Counter()
    for (_, layer), s in groups.items():
        for e in s:
            freq_all[(layer, e)] += 1
    budget_slots = max(0, args.budget_bytes // args.expert_bytes)
    per_layer: dict[int, list[int]] = defaultdict(list)
    pinned: list[list[int]] = []
    for (layer, e), _ in freq_all.most_common():
        if len(pinned) >= budget_slots:
            break
        if len(per_layer[layer]) >= max(1, args.pins_per_layer):
            continue
        per_layer[layer].append(e)
        pinned.append([layer, e])
    report["static_pin"] = pinned
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    csv_path = args.out.with_suffix(".csv")
    with csv_path.open("w", encoding="ascii", newline="\n") as f:
        f.write("layer,expert\n")
        for layer, e in pinned:
            f.write(f"{layer},{e}\n")
    report["placement_csv"] = str(csv_path)
    print(json.dumps({"layers": len(layers), "milp": sol.get("status"),
                      "static_pin": len(pinned),
                      "placement_csv": str(csv_path), "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
