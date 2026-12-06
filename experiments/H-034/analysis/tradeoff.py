"""H-034: accuracy-cost trade-off over every val20 plug-in eval, by skill category, plus per-task routing.

Reads analysis/val20_items.jsonl.gz (export_val20.py). Per eval run: macro accuracy, NormCost (mean over benchmarks of
output tokens / that run's cot), paired bootstrap CI of dAcc vs the run's cot (items resampled within benchmarks).

    python experiments/H-034/analysis/tradeoff.py [--boot 1000]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def category(skill: str) -> str:
    if skill == "cot":
        return "cot"
    if skill.startswith("rp-"):
        return "rep_pareto"
    if skill.split("-")[0] in ("gepa", "mipro", "opro", "tgd", "skillopt"):
        return "instr-opt"
    if skill.startswith(("budget-", "lines-")):
        return "length-budget"
    return "hand-vague"  # direct, cod


def load():
    runs = defaultdict(lambda: defaultdict(dict))  # (model, eval) -> skill -> bench -> {item: row}
    for ln in gzip.open(HERE / "val20_items.jsonl.gz", "rt", encoding="utf-8"):
        r = json.loads(ln)
        runs[(r["model"], r["eval"])][r["skill"]].setdefault(r["bench"], {})[r["item"]] = r
    return runs


def point(sk: dict, cot: dict, benches, idx=None):
    accs, dacc, cost = [], [], []
    for b in benches:
        items = list(cot[b]) if idx is None else idx[b]
        a = st.fmean(sk[b][i]["correct"] for i in items)
        c = st.fmean(cot[b][i]["correct"] for i in items)
        accs.append(a)
        dacc.append(a - c)
        cost.append(st.fmean(sk[b][i]["out"] for i in items) / max(1e-9, st.fmean(cot[b][i]["out"] for i in items)))
    return st.fmean(accs), st.fmean(dacc), st.fmean(cost)


def table(runs, nboot: int) -> list[dict]:
    rng = random.Random(0)
    out = []
    for (model, ev), skills in sorted(runs.items()):
        cot = skills["cot"]
        for name, sk in skills.items():
            benches = [b for b in cot if b in sk and set(cot[b]) <= set(sk[b])]
            acc, d, c = point(sk, cot, benches)
            bs = []
            for _ in range(nboot):
                idx = {b: [rng.choice(list(cot[b])) for _ in cot[b]] for b in benches}
                bs.append(point(sk, cot, benches, idx)[1])
            bs.sort()
            trunc = st.fmean(st.fmean(r["truncated"] for r in sk[b].values()) for b in benches)
            out.append({"model": model, "eval": ev, "skill": name, "cat": category(name), "acc": round(acc, 4),
                        "dacc": round(d, 4), "lo": round(bs[int(0.025 * nboot)], 4) if bs else None,
                        "hi": round(bs[int(0.975 * nboot)], 4) if bs else None, "cost": round(c, 4),
                        "trunc": round(trunc, 4), "benches": len(benches)})
    return out


def fit(points):
    """dAcc = a + b*ln(cost), least squares over non-cot points."""
    xs = [math.log(p["cost"]) for p in points]
    ys = [p["dacc"] for p in points]
    mx, my = st.fmean(xs), st.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-12, sum((x - mx) ** 2 for x in xs))
    return my - b * mx, b


def routing(runs, sel_key, test_key, delta: float):
    """Per benchmark, the cheapest skill whose accuracy on the selection run is >= its cot - delta; scored on test."""
    S, T = runs[sel_key], runs[test_key]
    common = [s for s in S if s in T]
    choice, accs, costs, daccs = {}, [], [], []
    for b in S["cot"]:
        best = "cot"
        for s in common:
            if b not in S[s] or b not in T[s]:
                continue
            a = st.fmean(r["correct"] for r in S[s][b].values())
            c = st.fmean(r["out"] for r in S[s][b].values()) / st.fmean(r["out"] for r in S["cot"][b].values())
            a0 = st.fmean(r["correct"] for r in S["cot"][b].values())
            cb = st.fmean(r["out"] for r in S[best][b].values()) / st.fmean(r["out"] for r in S["cot"][b].values())
            if a >= a0 - delta - 1e-9 and c < cb:
                best = s
        choice[b] = best
        ta = st.fmean(r["correct"] for r in T[best][b].values())
        t0 = st.fmean(r["correct"] for r in T["cot"][b].values())
        accs.append(ta)
        daccs.append(ta - t0)
        costs.append(st.fmean(r["out"] for r in T[best][b].values()) / st.fmean(r["out"] for r in T["cot"][b].values()))
    return {"choice": choice, "acc": round(st.fmean(accs), 4), "dacc": round(st.fmean(daccs), 4),
            "cost": round(st.fmean(costs), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    runs = load()
    pts = table(runs, a.boot)
    (HERE / "tradeoff_points.json").write_text(json.dumps(pts, indent=1), encoding="utf-8")
    print(f"{'model':5} {'eval':22} {'skill':20} {'cat':13} {'acc':>6} {'dAcc pp [95% CI]':>22} {'cost':>5} {'trunc':>5}")
    for p in sorted(pts, key=lambda p: (p["model"], p["eval"], p["cost"])):
        print(f"{p['model']:5} {p['eval']:22} {p['skill']:20} {p['cat']:13} {p['acc']:.3f} "
              f"{100 * p['dacc']:+6.1f} [{100 * p['lo']:+5.1f},{100 * p['hi']:+5.1f}] {p['cost']:.2f} {p['trunc']:.3f}")
    nc = [p for p in pts if p["cat"] != "cot"]
    a0, b0 = fit(nc)
    print(f"\npooled fit over {len(nc)} points: dAcc = {100 * a0:+.1f} pp {100 * b0:+.1f} pp * ln(cost)"
          f"  (halving tokens: {100 * b0 * math.log(0.5):+.1f} pp)")
    for m in sorted({p["model"] for p in nc}):
        ps = [p for p in nc if p["model"] == m]
        am, bm = fit(ps)
        print(f"  {m:5} n={len(ps):2}: dAcc = {100 * am:+.1f} {100 * bm:+.1f}*ln(cost); halving: {100 * bm * math.log(0.5):+.1f} pp")
    print("residual vs pooled fit by category (pp; >0 = above the common curve):")
    for cat in sorted({p["cat"] for p in nc}):
        ps = [p for p in nc if p["cat"] == cat]
        res = [p["dacc"] - (a0 + b0 * math.log(p["cost"])) for p in ps]
        print(f"  {cat:13} n={len(ps):2} mean {100 * st.fmean(res):+.1f}  sd {100 * (st.pstdev(res)):.1f}")
    print("\nper-task routing (select per benchmark on one seed, score on the other):")
    seeds = [("base", e) for e in ("base-eval-val20", "base-s1-eval-val20", "base-s2-eval-val20") if ("base", e) in runs]
    for delta in (0.0, 0.05, 0.10):
        rs = []
        for s in seeds:
            for t in seeds:
                if s != t:
                    r = routing(runs, s, t, delta)
                    rs.append(r)
                    print(f"  delta {delta:.2f} sel {s[1]:18} -> {t[1]:18}: acc {r['acc']:.3f} dAcc {100 * r['dacc']:+.1f} pp "
                          f"cost {r['cost']:.2f}")
        print(f"  delta {delta:.2f} MEAN over {len(rs)} ordered seed pairs: dAcc {100 * st.fmean(r['dacc'] for r in rs):+.1f} pp "
              f"cost {st.fmean(r['cost'] for r in rs):.2f}")
    print("\nbase model, per skill across decoding seeds (val20; mean, sd and range of dAcc vs that seed's cot):")
    bp = [p for p in pts if p["model"] == "base" and p["eval"] in {e for _, e in seeds} and p["cat"] != "cot"]
    for sk in sorted({p["skill"] for p in bp}, key=lambda k: st.fmean(p["cost"] for p in bp if p["skill"] == k)):
        q = [p for p in bp if p["skill"] == sk]
        if len(q) < 2:
            continue
        d = [100 * p["dacc"] for p in q]
        print(f"  {sk:20} n_seeds={len(q)} cost {st.fmean(p['cost'] for p in q):.2f} (range {min(p['cost'] for p in q):.2f}-"
              f"{max(p['cost'] for p in q):.2f})  dAcc mean {st.fmean(d):+5.1f} sd {st.pstdev(d):4.1f} range [{min(d):+.1f},{max(d):+.1f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
