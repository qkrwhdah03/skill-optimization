"""H-028 #76: stable parent-only items from two paired seeds per split.

Usage: python stable_items.py <dir> <out.json>; <dir> holds s0/ (seed-0 train traces of rep_pareto_4b_all9, shared-1:
/root/skill-optimization-rp/runs/20261201-023336_rep_pareto_4b_all9/rounds/00{0,1}/results) and runs/ (results branch
autoresearch/results/block-76-20261204-184821: train seed 1, val seeds 0 and 1). Stable = winner correct and loser
wrong on both seeds of the split."""
import json, sys, glob, os
from collections import defaultdict
S = sys.argv[1]
A, B = "rep-state", "rp-i1-compress-c0"
def load(pattern):
    out = {}
    for f in glob.glob(pattern):
        bench = f.replace("\\", "/").split("/")[-2]
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            trunc = r.get("truncated", r["usage"]["output_tokens"] >= 8192)
            out[(bench, r["example_id"])] = (bool(r["correct"]), bool(trunc), r["usage"]["output_tokens"])
    return out
runs = {
  "train": [ {A: load(f"{S}/s0/000/results/*/{A}.jsonl"), B: load(f"{S}/s0/001/results/*/{B}.jsonl")},
             {k: load(f"{S}/runs/autoresearch/*train-s1*/results/train/*/{k}.jsonl") for k in (A, B)} ],
  "val":   [ {k: load(f"{S}/runs/autoresearch/*val-s{s}*/results/val/*/{k}.jsonl") for k in (A, B)} for s in (0, 1) ],
}
res = {}
for split, seeds in runs.items():
    keys = set.intersection(*[set(d[A]) & set(d[B]) for d in seeds])
    per = defaultdict(lambda: defaultdict(int)); ex = {"A_only": [], "B_only": []}
    for k in sorted(keys):
        b = k[0]; per[b]["n"] += 1
        a_wins = [d[A][k][0] and not d[B][k][0] for d in seeds]
        b_wins = [d[B][k][0] and not d[A][k][0] for d in seeds]
        single_a = a_wins[0]; single_b = b_wins[0]
        per[b]["A_only_seed0"] += single_a; per[b]["B_only_seed0"] += single_b
        if all(a_wins):
            per[b]["A_only_stable"] += 1
            if not any(d[A][k][1] for d in seeds): per[b]["A_only_stable_untrunc"] += 1; ex["A_only"].append(f"{k[0]}/{k[1]}")
        if all(b_wins):
            per[b]["B_only_stable"] += 1
            if not any(d[B][k][1] for d in seeds): per[b]["B_only_stable_untrunc"] += 1; ex["B_only"].append(f"{k[0]}/{k[1]}")
        for i, d in enumerate(seeds):
            for nm, sk in (("A", A), ("B", B)):
                per[b][f"acc_{nm}_s{i}"] += d[sk][k][0]; per[b][f"trunc_{nm}_s{i}"] += d[sk][k][1]
                per[b][f"tok_{nm}_s{i}"] += d[sk][k][2]
    tot = defaultdict(int)
    for b in per:
        for kk, v in per[b].items(): tot[kk] += v
    n_b = len(per)
    macro = {f"macro_acc_{nm}_s{i}": round(sum(per[b][f"acc_{nm}_s{i}"] / per[b]["n"] for b in per) / n_b, 4)
             for nm in "AB" for i in range(len(seeds))}
    res[split] = {"n_items": len(keys), "totals": dict(tot), **macro, "by_bench": {b: dict(v) for b, v in sorted(per.items())},
                  "stable_untrunc_ids": ex}
    print(split, len(keys), {k: tot[k] for k in ("A_only_seed0","B_only_seed0","A_only_stable","B_only_stable","A_only_stable_untrunc","B_only_stable_untrunc")}, macro)
json.dump(res, open(sys.argv[2], "w"), indent=1)
