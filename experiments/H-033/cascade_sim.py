"""H-033 step 1: offline simulation of a no-think-first escalation cascade on existing per-item VAL traces.

Policy pi_g: answer every item with /no_think (skill nothink-plain); if gate g fires, also run cot and take its answer.
Per-item cost = out_tokens(nt) [+ out_tokens(second cheap answer) for agreement gates] + g * out_tokens(cot).
Cost metric is the protocol's (avg output tokens incl. <think>); NormCost = mean_b C_b(pi)/C_b(cot).
All skills come from one proxy run (block #61: same 9 benchmarks x 20 val items, same seed), so items are paired.

    python experiments/H-033/cascade_sim.py [--ref origin/autoresearch/results/block-61-20261204-105759]
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = "origin/autoresearch/results/block-61-20261204-105759"
RUN = "runs/autoresearch/20261204-045153-proxy-b61-a8cb03/20261204-045155_proxy-b61_eval/results/val"
TARGETS = ("cot", "direct", "budget-30")
SKILLS = ("cot", "nothink-plain", "direct", "cod2-direct", "gepa-i1-c0", "budget-30")


def git_show(ref: str, path: str) -> str:
    return subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True, encoding="utf-8",
                          check=True).stdout


EXTRA_REF = "origin/autoresearch/results/block-96-20261205-093050"
EXTRA = {"nt1": "runs/autoresearch/20261205-084909_H-033-nt-g1_eval/results/val",
         "nt2": "runs/autoresearch/20261205-091208_H-033-nt-g2_eval/results/val"}


def _rows(ref: str, path: str) -> dict:
    rows = {}
    for line in git_show(ref, path).splitlines():
        r = json.loads(line)
        u = r["usage"] if isinstance(r["usage"], dict) else ast.literal_eval(r["usage"])
        rows[r["example_id"]] = {"ok": r["correct"] in (True, "True", "true", 1), "cost": float(u["output_tokens"]),
                                 "pred": str(r.get("prediction")), "trunc": r.get("truncated") in (True, "True", "true", 1)}
    return rows


def load(ref: str, extra_ref: str | None = None) -> dict:
    benches = [Path(p).name for p in subprocess.run(["git", "ls-tree", "--name-only", ref, RUN + "/"],
                                                     capture_output=True, text=True, check=True).stdout.split()]
    data = {}
    for b in benches:
        per = {}
        for s in SKILLS:
            rows = {}
            for line in git_show(ref, f"{RUN}/{b}/{s}.jsonl").splitlines():
                r = json.loads(line)
                u = r["usage"] if isinstance(r["usage"], dict) else ast.literal_eval(r["usage"])
                ok = r["correct"] in (True, "True", "true", 1)
                trunc = r.get("truncated") in (True, "True", "true", 1)
                rows[r["example_id"]] = {"ok": ok, "cost": float(u["output_tokens"]), "pred": str(r.get("prediction")),
                                         "trunc": trunc}
            per[s] = rows
        if extra_ref:
            for k, root in EXTRA.items():
                per[k] = _rows(extra_ref, f"{root}/{b}/nothink-plain.jsonl")
        ids = sorted(set.intersection(*(set(v) for v in per.values())))
        data[b] = [{s: per[s][i] for s in per} for i in ids]
    return data


def norm(p: str) -> str:
    return p.strip().lower().rstrip(".").replace(" ", "")


def blank(p: str) -> bool:
    return norm(p) in ("", "none", "null")


# gate(item, ctx) -> (escalate: bool, extra_cost: float)
def gates(data: dict) -> dict:
    nt_med = {b: statistics.median(it["nothink-plain"]["cost"] for it in items) for b, items in data.items()}
    g = {
        "never (nothink-plain)": lambda it, b: (False, 0.0),
        "always (nt then cot)": lambda it, b: (True, 0.0),
        "oracle (nt wrong)": lambda it, b: (not it["nothink-plain"]["ok"], 0.0),
        "parse failure": lambda it, b: (blank(it["nothink-plain"]["pred"]) or it["nothink-plain"]["trunc"], 0.0),
    }
    for k in (1.0, 1.5, 2.0):
        g[f"nt length > {k:g} x bench median"] = (
            lambda it, b, k=k: (it["nothink-plain"]["cost"] > k * nt_med[b] or blank(it["nothink-plain"]["pred"]), 0.0))
    if "nt1" in next(iter(data.values()))[0]:
        P = lambda it, k: norm(it[k]["pred"])  # noqa: E731
        g["sc2: nt0 != nt1"] = lambda it, b: (P(it, "nothink-plain") != P(it, "nt1") or blank(it["nothink-plain"]["pred"]),
                                             it["nt1"]["cost"])
        g["sc3: not unanimous"] = lambda it, b: (len({P(it, "nothink-plain"), P(it, "nt1"), P(it, "nt2")}) > 1
                                                 or blank(it["nothink-plain"]["pred"]), it["nt1"]["cost"] + it["nt2"]["cost"])
    for second in ("direct", "cod2-direct", "budget-30"):
        g[f"disagree nt vs {second}"] = (
            lambda it, b, s=second: (norm(it["nothink-plain"]["pred"]) != norm(it[s]["pred"])
                                     or blank(it["nothink-plain"]["pred"]), it[s]["cost"]))
    return g


def evaluate(data: dict, gate, idx: dict | None = None, target: str = "cot") -> dict:
    accs, costs, cots, esc = [], [], [], []
    for b, items in data.items():
        sel = [items[i] for i in idx[b]] if idx else items
        a = c = cc = e = 0.0
        for it in sel:
            up, extra = gate(it, b)
            cost = it["nothink-plain"]["cost"] + extra + (it[target]["cost"] if up else 0.0)
            ok = it[target]["ok"] if up else it["nothink-plain"]["ok"]
            a += ok; c += cost; cc += it["cot"]["cost"]; e += up
        n = len(sel)
        accs.append(a / n); costs.append(c / n); cots.append(cc / n); esc.append(e / n)
    return {"acc": statistics.fmean(accs), "norm_cost": statistics.fmean(c / k for c, k in zip(costs, cots)),
            "escalation": statistics.fmean(esc), "per_bench_acc": accs}


def fixed(skill):
    return lambda it, b: (None, 0.0)


def skill_eval(data: dict, skill: str, idx=None) -> dict:
    accs, ratios = [], []
    for b, items in data.items():
        sel = [items[i] for i in idx[b]] if idx else items
        accs.append(statistics.fmean(it[skill]["ok"] for it in sel))
        ratios.append(sum(it[skill]["cost"] for it in sel) / sum(it["cot"]["cost"] for it in sel))
    return {"acc": statistics.fmean(accs), "norm_cost": statistics.fmean(ratios)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--extra-ref", default=None, help="results branch of #96 (extra no-think samples)")
    ap.add_argument("--out", default="cascade-b95.json")
    args = ap.parse_args()
    data = load(args.ref, args.extra_ref)
    rng = random.Random(0)
    boots = [{b: [rng.randrange(len(v)) for _ in v] for b, v in data.items()} for _ in range(args.boot)]
    out = {"ref": args.ref, "n_items": {b: len(v) for b, v in data.items()}, "skills": {}, "cascades": {}}
    cot_b = [skill_eval(data, "cot", ix)["acc"] for ix in boots]
    for s in SKILLS:
        r = skill_eval(data, s)
        bs = [skill_eval(data, s, ix) for ix in boots]
        d = sorted(x["acc"] - c for x, c in zip(bs, cot_b))
        r["d_acc_vs_cot_ci"] = [round(d[int(.025 * len(d))], 4), round(d[int(.975 * len(d)) - 1], 4)]
        out["skills"][s] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
    for target, name, g in [(tg, n if tg == "cot" else f"{n} -> {tg}", g) for tg in TARGETS
                            for n, g in gates(data).items() if tg == "cot" or not n.startswith("disagree")]:
        r = evaluate(data, g, target=target)
        bs = [evaluate(data, g, ix, target=target) for ix in boots]
        d = sorted(x["acc"] - c for x, c in zip(bs, cot_b))
        nc = sorted(x["norm_cost"] for x in bs)
        out["cascades"][name] = {"acc": round(r["acc"], 4), "d_acc_vs_cot": round(r["acc"] - out["skills"]["cot"]["acc"], 4),
                                 "d_acc_ci": [round(d[int(.025 * len(d))], 4), round(d[int(.975 * len(d)) - 1], 4)],
                                 "norm_cost": round(r["norm_cost"], 4),
                                 "norm_cost_ci": [round(nc[int(.025 * len(nc))], 4), round(nc[int(.975 * len(nc)) - 1], 4)],
                                 "escalation": round(r["escalation"], 4),
                                 "per_bench_acc": dict(zip(data, [round(x, 3) for x in r["per_bench_acc"]]))}
    (HERE / args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{'policy':34s} {'acc':>6s} {'dAcc':>6s} {'CI':>17s} {'Norm':>6s} {'esc':>5s}")
    for s, r in out["skills"].items():
        print(f"{'skill ' + s:34s} {r['acc']:6.3f} {r['acc'] - out['skills']['cot']['acc']:+6.3f} {str(r['d_acc_vs_cot_ci']):>17s} {r['norm_cost']:6.3f}")
    for s, r in out["cascades"].items():
        print(f"{s:34s} {r['acc']:6.3f} {r['d_acc_vs_cot']:+6.3f} {str(r['d_acc_ci']):>17s} {r['norm_cost']:6.3f} {r['escalation']:5.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
