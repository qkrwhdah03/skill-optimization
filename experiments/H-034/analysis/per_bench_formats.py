"""H-034: per-benchmark Δacc / cost of representation vs vague skills on v5 (train items of the #108 searches).

For each benchmark, every v5 candidate's (Δacc vs cot, token ratio) on all its items, a per-benchmark fit
Δacc = a + b ln(cost) over all candidates, and the mean residual of representation seeds vs the rest.

    python experiments/H-034/analysis/per_bench_formats.py
"""
from __future__ import annotations

import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_cv import load, stats  # noqa: E402

REP = ("rep-equations", "rep-symbolic", "rep-state", "rep-sketch", "mild-equations", "mild-symbolic", "mild-state")
VAGUE = ("direct", "cod", "mild-direct", "mild-concise")


def main() -> int:
    data = load()
    cot = data["cot"]
    print(f"{'bench':10} {'n':>4} {'slope/halving':>13} {'rep resid':>9} {'vague resid':>11}   representation points (dAcc pp @ cost)")
    for b in sorted(cot):
        ca, ct = stats(cot[b], cot[b])
        pts = []
        for k, v in data.items():
            if k == "cot" or b not in v:
                continue
            ids = [i for i in v[b] if i in cot[b]]
            a, t = stats(v[b], ids)
            a0, t0 = stats(cot[b], ids)
            if t0:
                pts.append((k, a - a0, max(t / t0, 1e-3)))
        xs = [math.log(c) for _, _, c in pts]; ys = [d for _, d, _ in pts]
        mx, my = st.fmean(xs), st.fmean(ys)
        sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        res = {k: d - (my + sl * (math.log(c) - mx)) for k, d, c in pts}
        rep = [res[k] for k, _, _ in pts if k.split("/")[1] in REP]
        vag = [res[k] for k, _, _ in pts if k.split("/")[1] in VAGUE]
        reps = sorted({(k.split("/")[1], round(100 * d), round(c, 2)) for k, d, c in pts if k.split("/")[1] in REP})
        print(f"{b:10} {len(cot[b]):4} {100 * sl * math.log(0.5):+13.1f} {100 * st.fmean(rep):+9.1f} {100 * st.fmean(vag):+11.1f}   "
              + "; ".join(f"{s} {d:+d}@{c}" for s, d, c in reps))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
