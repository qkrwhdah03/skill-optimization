"""H-036: is the LoRA v1 accuracy drop (#58) the cost of shorter thinking, or damage beyond it?

CPU only, no new generations. Inputs (already committed):
  --b58  experiments/H-027/evals/adherence-v1-b58-20261204-224652.items.jsonl.gz   (branch h/H-027-adherence-lora)
  --b61  runs/autoresearch/20261204-045153-proxy-b61-a8cb03/.../results/val        (results branch block-61-20261204-105759)

Each experiment is anchored on its own base cot (different item draws and harness: base cot 0.683 in #58, 0.728 in #61).
  dA   = acc(condition) - acc(base cot), same experiment, same items
  cost = mean over benchmarks of mean output tokens (think included) / base cot mean output tokens
Base curve: isotonic (non-decreasing) fit of dA on log(cost) through the base points.
Gap = dA_LoRA - curve(cost_LoRA); 95% CI from an item bootstrap within benchmark, per experiment (paired across
conditions of the same experiment). Decision rule pre-registered in ledger/H-036.md section 5.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import math
import os
import random

THRESH = 0.044  # 2 sd of a single-seed 9x20 proxy (H-031)


def load_b58(path):
    rows = [json.loads(line) for line in gzip.open(path, "rt", encoding="utf-8")]
    out = []
    for r in rows:
        out.append({
            "exp": "b58", "cond": f"{r['model']}:{r['condition']}", "bench": r["bench"], "item": r["item"],
            "correct": bool(r["correct"]), "out": r["output_tokens"], "think": r["think_tokens"],
            "trunc": bool(r.get("truncated")), "parsed": r.get("pred") not in (None, ""),
            "families": r.get("families") or [],
        })
    return out


def load_b61(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "*", "*.jsonl"))):
        bench, skill = f.split(os.sep)[-2], os.path.basename(f)[:-6]
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            u = r.get("usage") or {}
            out.append({
                "exp": "b61", "cond": f"base:{skill}", "bench": bench, "item": r["example_id"],
                "correct": bool(r["correct"]), "out": u.get("output_tokens", 0), "think": u.get("reasoning_tokens", 0),
                "trunc": bool(r.get("truncated")), "parsed": r.get("prediction") not in (None, ""), "families": [],
            })
    return out


def index(rows):
    """exp -> cond -> bench -> item -> list of rows"""
    d = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(
        lambda: collections.defaultdict(list))))
    for r in rows:
        d[r["exp"]][r["cond"]][r["bench"]][r["item"]].append(r)
    return d


def stats(idx, exp, cond, sample, fam=None):
    """macro acc, macro cost ratio vs base cot, think ratio, on the sampled items (bench -> list of item ids)."""
    accs, costs, thinks = [], [], []
    for bench, items in sample.items():
        c_rows = [r for i in items for r in idx[exp][cond][bench].get(i, []) if fam is None or fam in r["families"]]
        if not c_rows:
            continue
        used = {r["item"] for r in c_rows}
        b_rows = [r for i in items if i in used for r in idx[exp]["base:cot"][bench].get(i, [])]
        if fam is not None:  # paired anchor: cot on the same item occurrences
            b_rows = [r for i in items if i in used for r in idx[exp]["base:cot"][bench].get(i, [])
                      for _ in range(sum(1 for x in c_rows if x["item"] == i))]
        if not b_rows:
            continue
        mean = lambda xs: sum(xs) / len(xs)
        accs.append(mean([r["correct"] for r in c_rows]) - mean([r["correct"] for r in b_rows]))
        costs.append(mean([r["out"] for r in c_rows]) / max(1e-9, mean([r["out"] for r in b_rows])))
        thinks.append(mean([r["think"] for r in c_rows]) / max(1e-9, mean([r["think"] for r in b_rows])))
    if not accs:
        return None
    return sum(accs) / len(accs), sum(costs) / len(costs), sum(thinks) / len(thinks)


def isotonic(xs, ys):
    pts = sorted(zip(xs, ys))
    blocks = [[x, y, 1] for x, y in pts]  # x kept as list of xs via mean not needed: store first x
    xs_sorted = [p[0] for p in pts]
    vals, wts, starts = [], [], []
    for k, (_, y) in enumerate(pts):
        vals.append(y); wts.append(1); starts.append(k)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            w = wts[-2] + wts[-1]
            vals[-2:] = [v]; wts[-2:] = [w]; starts.pop()
    fitted = []
    for v, w in zip(vals, wts):
        fitted += [v] * w
    del blocks
    return xs_sorted, fitted


def curve_at(xs, fitted, x):
    if x <= xs[0]:
        return fitted[0], x < xs[0]
    if x >= xs[-1]:
        return fitted[-1], False
    for k in range(1, len(xs)):
        if x <= xs[k]:
            t = (x - xs[k - 1]) / max(1e-12, xs[k] - xs[k - 1])
            return fitted[k - 1] + t * (fitted[k] - fitted[k - 1]), False
    return fitted[-1], False


def breakdown(rows):
    n = len(rows)
    if not n:
        return {}
    return {"n": n, "acc": sum(r["correct"] for r in rows) / n,
            "parse_fail": sum((not r["parsed"]) for r in rows) / n,
            "truncated": sum(r["trunc"] for r in rows) / n,
            "wrong_parsed": sum((not r["correct"]) and r["parsed"] and not r["trunc"] for r in rows) / n,
            "mean_think": sum(r["think"] for r in rows) / n, "mean_out": sum(r["out"] for r in rows) / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b58", required=True)
    ap.add_argument("--b61", required=True)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = load_b58(a.b58) + load_b61(a.b61)
    idx = index(rows)
    full = {e: {b: sorted(idx[e]["base:cot"][b]) for b in idx[e]["base:cot"]} for e in idx}
    base_pts = [("b61", c) for c in idx["b61"] if c != "base:cot"] + \
               [("b58", c) for c in idx["b58"] if c.startswith("base:") and c != "base:cot"]
    lora_conds = sorted(c for c in idx["b58"] if c.startswith("lora:"))
    fams = sorted({f for r in rows if r["cond"].startswith("lora:") for f in r["families"]})
    targets = [(c, None) for c in lora_conds] + [("lora:*instructed", f) for f in fams]

    def lora_stats(sample, cond, fam):
        if cond == "lora:*instructed":  # pool the three instructed conditions for a family
            parts = [stats(idx, "b58", c, sample, fam) for c in ("lora:heldout", "lora:seen", "lora:unseen_n")]
            parts = [p for p in parts if p]
            if not parts:
                return None
            return tuple(sum(p[k] for p in parts) / len(parts) for k in range(3))
        return stats(idx, "b58", cond, sample, fam)

    def evaluate(sample):
        bx, by = [0.0], [0.0]  # both base cot anchors sit at (log 1, 0)
        pts = {}
        for e, c in base_pts:
            s = stats(idx, e, c, sample[e])
            pts[f"{e}:{c}"] = s
            bx.append(math.log(s[1])); by.append(s[0])
        xs, fit = isotonic(bx, by)
        res = {}
        for c, f in targets:
            s = lora_stats(sample["b58"], c, f)
            if s is None:
                continue
            cv, below = curve_at(xs, fit, math.log(s[1]))
            res[f"{c}|{f or ''}"] = {"dA": s[0], "cost": s[1], "think_ratio": s[2], "curve": cv,
                                     "gap": s[0] - cv, "below_base_range": below}
        return pts, res

    pts0, res0 = evaluate(full)
    rng = random.Random(a.seed)
    boots = collections.defaultdict(list)
    for _ in range(a.reps):
        samp = {e: {b: [rng.choice(items) for _ in items] for b, items in full[e].items()} for e in full}
        _, r = evaluate(samp)
        for k, v in r.items():
            boots[k].append(v["gap"])
    for k, v in res0.items():
        g = sorted(boots[k])
        lo, hi = g[int(0.025 * len(g))], g[int(0.975 * len(g)) - 1]
        v["gap_ci95"] = [lo, hi]
        if v["gap"] < -THRESH and hi < 0:
            v["verdict"] = "DAMAGE"
        elif abs(v["gap"]) <= THRESH:
            v["verdict"] = "LENGTH COST"
        else:
            v["verdict"] = "inconclusive"

    brk = {}
    for c in sorted(idx["b58"]):
        brk[f"b58:{c}"] = breakdown([r for b in idx["b58"][c].values() for it in b.values() for r in it])
    for f in fams:
        brk[f"b58:lora-instructed|{f}"] = breakdown([r for r in rows if r["cond"] in
                                                     ("lora:heldout", "lora:seen", "lora:unseen_n") and f in r["families"]])
        brk[f"b58:base-instructed|{f}"] = breakdown([r for r in rows if r["cond"] in
                                                     ("base:heldout", "base:seen", "base:unseen_n") and f in r["families"]])
    for c in sorted(idx["b61"]):
        brk[f"b61:{c}"] = breakdown([r for b in idx["b61"][c].values() for it in b.values() for r in it])

    per_bench = {}
    for c in ("base:cot", "lora:cot", "lora:heldout", "lora:seen", "lora:unseen_n"):
        per_bench[c] = {b: breakdown([r for it in idx["b58"][c][b].values() for r in it])["acc"]
                        for b in sorted(idx["b58"][c])}

    json.dump({"base_points": {k: {"dA": v[0], "cost": v[1], "think_ratio": v[2]} for k, v in pts0.items()},
               "lora": res0, "breakdown": brk, "per_bench_acc_b58": per_bench,
               "threshold": THRESH, "reps": a.reps},
              open(a.out, "w"), indent=1)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
