"""Operation map: per instruction family, compliance gain and accuracy loss split into a length part and a format part.

For each model (base, v5 x3 seeds, v6b x2 seeds), every single-family instruction row is paired with the same model's
no-instruction cot row on the same item (same seed):  d_i = correct_f - correct_cot,  x_i = ln(think_f / think_cot).
Length-only reference: OLS d = a + b x on the rows of pure length-budget families (total_tokens, total_words,
max_lines, max_sentences) of that model. Format part of family f = mean_i [d_i - (a + b x_i)]; length part = mean
(a + b x_i). 95% CI by bootstrap over items (refitting the reference in each resample).
"""
import collections
import glob
import gzip
import json
import math
import random

D = "experiments/H-034/evals"  # base, v5 and v6b gate items (h/H-034-lora-v3)
LENGTH = {"total_tokens", "total_words", "max_lines", "max_sentences"}


def load(pat):
    rows = []
    for f in sorted(glob.glob(f"{D}/{pat}")):
        seed = f.split("-g")[1][0]
        rows += [dict(json.loads(l), seed=seed) for l in gzip.open(f, "rt")]
    return rows


def pairs(rows):
    cot = {(r["seed"], r["item"]): r for r in rows if r["condition"] == "cot"}
    out = []
    for r in rows:
        if r["condition"] == "cot" or len(r["families"]) != 1:
            continue
        c = cot.get((r["seed"], r["item"]))
        if not c:
            continue
        x = math.log(max(r["think_tokens"], 8) / max(c["think_tokens"], 8))
        out.append(dict(fam=r["families"][0], item=r["item"], d=int(r["correct"]) - int(c["correct"]), x=x,
                        ratio=r["think_tokens"] / max(c["think_tokens"], 1), comply=bool((r["comply"] or {}).get("all"))))
    return out


def fit(ps):
    L = [p for p in ps if p["fam"] in LENGTH]
    n = len(L); mx = sum(p["x"] for p in L) / n; md = sum(p["d"] for p in L) / n
    sxx = sum((p["x"] - mx) ** 2 for p in L) or 1e-9
    b = sum((p["x"] - mx) * (p["d"] - md) for p in L) / sxx
    return md - b * mx, b


def decompose(ps):
    a, b = fit(ps)
    by = collections.defaultdict(list)
    for p in ps:
        by[p["fam"]].append(p)
    res = {}
    for f, v in by.items():
        lp = sum(a + b * p["x"] for p in v) / len(v)
        tot = sum(p["d"] for p in v) / len(v)
        res[f] = dict(n=len(v), total=tot, length=lp, fmt=tot - lp,
                      think=sum(p["ratio"] for p in v) / len(v), comply=sum(p["comply"] for p in v) / len(v))
    return (a, b), res


def boot(ps, B=500, seed=0):
    rng = random.Random(seed)
    items = sorted({p["item"] for p in ps})
    by_item = collections.defaultdict(list)
    for p in ps:
        by_item[p["item"]].append(p)
    draws = collections.defaultdict(list)
    for _ in range(B):
        s = [p for it in (rng.choice(items) for _ in items) for p in by_item[it]]
        try:
            _, r = decompose(s)
        except ZeroDivisionError:
            continue
        for f, v in r.items():
            draws[f].append(v["fmt"])
    ci = {}
    for f, v in draws.items():
        v.sort(); ci[f] = (v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1])
    return ci


def main():
    base_comply = {r: v for r, v in decompose(pairs(load("adherence-base-*")))[1].items()}
    out = {}
    for name, pat in (("base", "adherence-base-*"), ("v5", "adherence-lora-v5-*"), ("v6b", "adherence-lora-v6b-*")):
        ps = pairs(load(pat))
        (a, b), res = decompose(ps)
        ci = boot(ps)
        out[name] = dict(curve=dict(a=a, b=b), families={f: dict(v, fmt_ci=ci.get(f)) for f, v in res.items()})
        print(f"\n== {name}: length-only curve d = {100*a:+.1f} + {100*b:.1f} ln(think ratio) pp "
              f"(halving think: {100*b*math.log(0.5):+.1f} pp)")
        print(f"{'family':14} {'n':>4} {'comply':>6} {'base':>5} {'think':>6} {'total':>7} {'length':>7} {'format':>7}  95% CI format")
        for f, v in sorted(res.items(), key=lambda kv: kv[1]["fmt"]):
            c = ci.get(f, (float('nan'),) * 2)
            bc = base_comply.get(f, {}).get("comply", float("nan"))
            tag = " *" if f in LENGTH else ""
            print(f"{f:14} {v['n']:4} {v['comply']:6.2f} {bc:5.2f} {v['think']:6.2f} {100*v['total']:+7.1f} "
                  f"{100*v['length']:+7.1f} {100*v['fmt']:+7.1f}  [{100*c[0]:+.1f}, {100*c[1]:+.1f}]{tag}")
    json.dump(out, open(f"{D}/opmap.json", "w"), indent=1)


if __name__ == "__main__":
    main()
