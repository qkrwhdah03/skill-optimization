"""H-034 #121: accuracy-cost trade-off synthesis over the val20 plug-in evals (CPU only).

Inputs: per-item eval files ``<run>/results/val/<bench>/<skill>.jsonl`` of the runs below (results branches of
#106, #107, #108, #112), all on the same 180 val items (20 per benchmark, 9 benchmarks), max_tokens 8192.
A compact per-item table (correct, output tokens, truncated) is written next to the summary so the numbers can
be recomputed without the result branches.

Questions (issue #121):
  1. Is the trade-off format-independent?  The budget/lines skills are length-only controls: they ask for a
     length, not a format. Their (NormCost, acc) points plus cot give a monotone (isotonic) length-only curve per
     model. A format skill's residual = its acc - the curve at its NormCost; residual ~ 0 means the format adds
     nothing beyond the length it induces.
  2. How much does per-task routing help?  Per benchmark, pick the cheapest skill whose accuracy on a selection
     half of the items is >= cot's on that half; score the other half. Compared with the best single skill chosen
     the same way (macro acc >= cot macro on the selection half). 2-fold, 500 random splits within each benchmark.
  3. Bootstrap CIs: items resampled within each benchmark (2000 draws), paired across skills of one run.

NormCost = mean over benchmarks of mean output tokens (think included) / the same run's cot. Accuracy deltas are vs
the same run's cot. Single seed per run except base (s0, s1): one run's acc sd is ~3.4 pp at 180 items (H-031).

    python experiments/H-034/tradeoff_synthesis.py --data <dir with runs/autoresearch/*_eval> [--out experiments/H-034]
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

RUNS = {  # run dir suffix -> (model, kind)
    "H-034-base-eval-val20_eval": ("base", "plugin-s0"),
    "H-034-base-s1-eval-val20_eval": ("base", "plugin-s1"),
    "H-034-v3d-eval-val20_eval": ("v3d", "plugin"),
    "H-034-v5-eval-val20_eval": ("v5", "plugin"),
    "H-034-base-budget-eval-val20_eval": ("base", "budget"),
    "H-034-v3d-budget-eval-val20_eval": ("v3d", "budget"),
    "H-034-v5-budget-eval-val20_eval": ("v5", "budget"),
}
LENGTH_ONLY = ("budget-", "lines-")
B = 2000
SPLITS = 500


def load(data: Path) -> dict:
    """{(model, kind): {skill: {bench: [(id, correct, out_tokens, truncated), ...]}}}, items in file order."""
    runs = {}
    for d in sorted((data / "runs" / "autoresearch").iterdir()):
        key = next((v for k, v in RUNS.items() if d.name.endswith(k)), None)
        if key is None:
            continue
        sk = defaultdict(dict)
        for f in sorted((d / "results" / "val").glob("*/*.jsonl")):
            rows = [json.loads(line) for line in f.open()]
            sk[f.stem][f.parent.name] = [(r["example_id"], bool(r["correct"]), int(r["usage"]["output_tokens"]),
                                          bool(r.get("truncated"))) for r in rows]
        runs[key] = dict(sk)
    return runs


def metrics(run: dict, skill: str, idx: dict | None = None) -> tuple[float, float, float]:
    """(macro acc, NormCost vs the run's cot, truncation rate) on item indices ``idx[bench]`` (all if None)."""
    accs, ratios, tr = [], [], []
    for bench, items in run[skill].items():
        ii = idx[bench] if idx else range(len(items))
        cot = run["cot"][bench]
        accs.append(sum(items[i][1] for i in ii) / len(ii))
        ratios.append(sum(items[i][2] for i in ii) / max(1, sum(cot[i][2] for i in ii)))
        tr.append(sum(items[i][3] for i in ii) / len(ii))
    n = len(accs)
    return sum(accs) / n, sum(ratios) / n, sum(tr) / n


def boot_idx(run: dict, rng: random.Random) -> dict:
    return {b: [rng.randrange(len(v)) for _ in v] for b, v in run["cot"].items()}


def isotonic(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Non-decreasing fit of acc on cost (pool-adjacent-violators), as (cost, fitted acc) knots."""
    pts = sorted(points)
    blocks = [[p[1], 1, p[0], p[0]] for p in pts]   # mean, weight, xmin, xmax
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            w = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / w, w, a[2], b[3]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    knots = []
    for m, _, x0, x1 in blocks:
        knots += [(x0, m), (x1, m)] if x1 > x0 else [(x0, m)]
    return knots


def curve_at(knots: list[tuple[float, float]], x: float) -> float:
    if x <= knots[0][0]:
        return knots[0][1]
    if x >= knots[-1][0]:
        return knots[-1][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if x0 <= x <= x1:
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return knots[-1][1]


def ci(xs: list[float]) -> list[float]:
    xs = sorted(xs)
    return [round(xs[int(0.025 * len(xs))], 4), round(xs[int(0.975 * len(xs)) - 1], 4)]


def points(runs: dict, rng: random.Random) -> list[dict]:
    out = []
    for (model, kind), run in sorted(runs.items()):
        base_acc = metrics(run, "cot")[0]
        draws = [boot_idx(run, rng) for _ in range(B)]
        cot_d = [metrics(run, "cot", d)[0] for d in draws]
        for skill in sorted(run):
            acc, cost, tr = metrics(run, skill)
            bd = [metrics(run, skill, d) for d in draws]
            out.append({"model": model, "run": kind, "skill": skill, "acc": round(acc, 4),
                        "dacc_vs_cot_pp": round(100 * (acc - base_acc), 2),
                        "dacc_ci_pp": [round(100 * v, 2) for v in ci([b[0] - c for b, c in zip(bd, cot_d)])],
                        "norm_cost": round(cost, 4), "norm_cost_ci": ci([b[1] for b in bd]),
                        "truncation": round(tr, 4)})
    return out


def format_residuals(runs: dict, rng: random.Random) -> dict:
    """Per model: residual of each plug-in skill vs the length-only isotonic curve of the budget run."""
    res = {}
    for model in ("base", "v3d", "v5"):
        bud = runs[(model, "budget")]
        plug_runs = [(k, r) for (m, k), r in runs.items() if m == model and k.startswith("plugin")]
        knots = isotonic([metrics(bud, s)[1::-1] for s in bud if s == "cot" or s.startswith(LENGTH_ONLY)])
        rows = []
        for kind, run in plug_runs:
            for skill in sorted(run):
                if skill == "cot":
                    continue
                acc, cost, _ = metrics(run, skill)
                draws = []
                for _ in range(B):
                    d = boot_idx(bud, rng)                  # same item ids, same order in every run
                    kn = isotonic([metrics(bud, s, d)[1::-1] for s in bud if s == "cot" or s.startswith(LENGTH_ONLY)])
                    a, c, _ = metrics(run, skill, d)
                    draws.append(a - curve_at(kn, c))
                rows.append({"run": kind, "skill": skill, "acc": round(acc, 4), "norm_cost": round(cost, 4),
                             "length_curve_acc": round(curve_at(knots, cost), 4),
                             "residual_pp": round(100 * (acc - curve_at(knots, cost)), 2),
                             "residual_ci_pp": [round(100 * v, 2) for v in ci(draws)]})
        res[model] = {"length_only_curve": [[round(x, 4), round(y, 4)] for x, y in knots], "skills": rows}
    return res


def routing(runs: dict, rng: random.Random) -> dict:
    """Cross-fitted per-benchmark routing vs a single skill, same selection rule, 2-fold over random splits."""
    out = {}
    for (model, kind), run in sorted(runs.items()):
        skills = [s for s in run if s != "cot"]
        benches = sorted(run["cot"])
        acc_r, cost_r, acc_s, cost_s, picks = [], [], [], [], defaultdict(int)
        for _ in range(SPLITS):
            halves = {}
            for b in benches:
                ii = list(range(len(run["cot"][b])))
                rng.shuffle(ii)
                halves[b] = (ii[: len(ii) // 2], ii[len(ii) // 2:])
            for sel, ev in ((0, 1), (1, 0)):
                S = {b: halves[b][sel] for b in benches}
                E = {b: halves[b][ev] for b in benches}
                # routing: per benchmark the cheapest skill with acc >= cot on the selection half (else cot)
                ra, rc = [], []
                for b in benches:
                    cot_a = sum(run["cot"][b][i][1] for i in S[b])
                    best, best_cost = "cot", 1.0
                    for s in skills:
                        if sum(run[s][b][i][1] for i in S[b]) >= cot_a:
                            c = sum(run[s][b][i][2] for i in S[b]) / max(1, sum(run["cot"][b][i][2] for i in S[b]))
                            if c < best_cost:
                                best, best_cost = s, c
                    picks[(b, best)] += 1
                    ra.append(sum(run[best][b][i][1] for i in E[b]) / len(E[b]))
                    rc.append(sum(run[best][b][i][2] for i in E[b]) / max(1, sum(run["cot"][b][i][2] for i in E[b])))
                acc_r.append(sum(ra) / len(ra))
                cost_r.append(sum(rc) / len(rc))
                # single skill: cheapest whose macro acc on the selection half >= cot's
                cot_m = metrics(run, "cot", S)[0]
                cand = [(metrics(run, s, S)[1], s) for s in skills if metrics(run, s, S)[0] >= cot_m]
                one = min(cand)[1] if cand else "cot"
                a, c, _ = metrics(run, one, E)
                acc_s.append(a)
                cost_s.append(c)
        cot_acc = metrics(run, "cot")[0]
        mean = lambda xs: round(sum(xs) / len(xs), 4)
        top = defaultdict(list)
        for (b, s), n in picks.items():
            top[b].append((n, s))
        out[f"{model}/{kind}"] = {
            "cot_acc": round(cot_acc, 4),
            "routing": {"acc": mean(acc_r), "acc_ci": ci(acc_r), "norm_cost": mean(cost_r), "norm_cost_ci": ci(cost_r)},
            "single": {"acc": mean(acc_s), "acc_ci": ci(acc_s), "norm_cost": mean(cost_s), "norm_cost_ci": ci(cost_s)},
            "most_picked": {b: max(v)[1] for b, v in sorted(top.items())},
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", default=Path(__file__).resolve().parent, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    runs = load(a.data)
    assert len(runs) == len(RUNS), sorted(runs)
    ids = {k: [x[0] for b in sorted(r["cot"]) for x in r["cot"][b]] for k, r in runs.items()}
    assert len({tuple(v) for v in ids.values()}) == 1, "runs are not on the same items"
    rng = random.Random(a.seed)
    summary = {"block": 121, "n_items": len(next(iter(ids.values()))), "bootstrap": B, "splits": SPLITS,
               "points": points(runs, rng), "format_residuals": format_residuals(runs, rng),
               "routing": routing(runs, rng)}
    (a.out / "tradeoff-b121.json").write_text(json.dumps(summary, indent=1))
    with gzip.open(a.out / "tradeoff-b121.items.jsonl.gz", "wt") as f:
        for (model, kind), run in sorted(runs.items()):
            for skill, bb in sorted(run.items()):
                for bench, items in sorted(bb.items()):
                    for i, c, t, tr in items:
                        f.write(json.dumps({"model": model, "run": kind, "skill": skill, "bench": bench, "id": i,
                                            "correct": c, "out_tokens": t, "truncated": tr}) + "\n")
    print(f"wrote {a.out / 'tradeoff-b121.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
