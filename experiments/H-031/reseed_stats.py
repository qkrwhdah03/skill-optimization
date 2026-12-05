"""H-031 #92: generation-seed noise of cot and gepa-i1-c0 on VAL 9x20. Seed 0 = block #61 run, seeds 1-3 = block #92.
Reads per-item jsonl via git (no checkout of runs/). Usage: python experiments/H-031/reseed_stats.py <ref61> <ref92>"""
import ast, itertools, json, statistics, subprocess, sys
from pathlib import Path

R61 = "runs/autoresearch/20261204-045153-proxy-b61-a8cb03/20261204-045155_proxy-b61_eval/results/val"
R92 = ["runs/autoresearch/20261205-002339_H-031-reseed-g1_eval/results/val",
       "runs/autoresearch/20261205-014608_H-031-reseed-g2_eval/results/val",
       "runs/autoresearch/20261205-030652_H-031-reseed-g3_eval/results/val"]
BENCH = ("gsm8k", "bbh", "math500", "bbeh", "musr", "folio", "lsat_ar", "strategyqa", "mmlu_pro")


def rows(ref, path):
    out = {}
    txt = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True, encoding="utf-8").stdout
    for line in txt.splitlines():
        r = json.loads(line)
        u = r["usage"] if isinstance(r["usage"], dict) else ast.literal_eval(r["usage"])
        out[r["example_id"]] = (r["correct"] in (True, "True", "true", 1), float(u["output_tokens"]))
    return out


def main():
    ref61, ref92 = sys.argv[1], sys.argv[2]
    runs = {s: [] for s in ("cot", "gepa-i1-c0")}
    for s in runs:
        for ref, root in [(ref61, R61)] + [(ref92, r) for r in R92]:
            runs[s].append({b: rows(ref, f"{root}/{b}/{s}.jsonl") for b in BENCH})
    res = {}
    for s, rs in runs.items():
        same = {b: set.intersection(*(set(r[b]) for r in rs)) for b in BENCH}
        macro = [statistics.fmean(statistics.fmean(r[b][i][0] for i in same[b]) for b in BENCH) for r in rs]
        cost = [{b: statistics.fmean(r[b][i][1] for i in same[b]) for b in BENCH} for r in rs]
        flips = []
        for a, c in itertools.combinations(range(len(rs)), 2):
            n = sum(len(same[b]) for b in BENCH)
            flips.append(sum(rs[a][b][i][0] != rs[c][b][i][0] for b in BENCH for i in same[b]) / n)
        res[s] = {"n_items": sum(len(v) for v in same.values()), "macro_acc": [round(x, 4) for x in macro],
                  "macro_sd_pp": round(100 * statistics.stdev(macro), 2),
                  "macro_range_pp": round(100 * (max(macro) - min(macro)), 2),
                  "mean_cost": [round(statistics.fmean(c.values()), 1) for c in cost],
                  "pair_flip_rate": [round(f, 4) for f in flips], "mean_flip": round(statistics.fmean(flips), 4),
                  "_cost": cost, "_macro": macro}
    # NormCost of gepa vs cot and paired delta acc, per seed pairing (seed k vs seed k)
    nc = [statistics.fmean(res["gepa-i1-c0"]["_cost"][k][b] / res["cot"]["_cost"][k][b] for b in BENCH) for k in range(4)]
    dacc = [res["gepa-i1-c0"]["_macro"][k] - res["cot"]["_macro"][k] for k in range(4)]
    for s in res:
        del res[s]["_cost"], res[s]["_macro"]
    res["gepa_vs_cot"] = {"norm_cost_per_seed": [round(x, 4) for x in nc], "norm_cost_sd": round(statistics.stdev(nc), 4),
                          "d_acc_pp_per_seed": [round(100 * x, 2) for x in dacc],
                          "d_acc_sd_pp": round(100 * statistics.stdev(dacc), 2),
                          "d_acc_mean_pp": round(100 * statistics.fmean(dacc), 2)}
    Path("experiments/H-031/reseed-b92.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
