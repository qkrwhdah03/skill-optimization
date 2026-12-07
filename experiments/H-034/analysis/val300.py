"""H-034 #123: pre-registered held-out test (val split, up to 300 items per benchmark) of the v5 routing question.

Pre-registered in #119/#123 (selection on the train split only, see route_cv.py and route_picks_train.json):
  Q1 routing vs best single skill: per-benchmark picks chosen on train at delta 0/2/5 pp, against the one skill with
     the lowest train NormCost whose train macro accuracy is within delta of cot (both evaluated here on val).
  Q2 gsm8k: the symbolic chain (rep-symbolic) vs Chain of Draft (cod), paired on the same items.
  Q3 representation residual: do representation skills sit below the val trade-off curve dAcc = a + b ln(cost)?
  Q4 the -5 pp front: cheapest skill within 5 pp of cot on val.

    python experiments/H-034/analysis/val300.py <run_dir>     # run_dir holds results/<bench>/<skill>.jsonl
"""
from __future__ import annotations

import json
import math
import random
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REP = ("rep-equations", "rep-symbolic", "mild-equations")   # skills that prescribe a representation
DELTAS = (0.0, 0.02, 0.05)


def load(run_dir: Path):
    data = defaultdict(dict)   # skill -> bench -> {item: (correct, out_tokens, truncated)}
    for f in sorted(run_dir.rglob("*.jsonl")):
        m = re.search(r"results/(?:val/|train/)?([a-z0-9_]+)/([^/]+)\.jsonl$", f.as_posix())
        if not m:
            continue
        bench, skill = m.groups()
        rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        data[skill][bench] = {
            r["example_id"]: (bool(r["correct"]), r["usage"]["output_tokens"],
                              bool(r.get("truncated") or r.get("finish_reason") == "length"
                                   or r["usage"]["output_tokens"] >= 8192))
            for r in rows}
    return data


def score(data, pick, benches):
    """pick: bench -> skill. Returns (macro acc, NormCost vs cot, truncation rate)."""
    cot = data["cot"]
    accs, costs, trs = [], [], []
    for b in benches:
        d = data[pick[b]][b]
        items = [i for i in cot[b] if i in d]
        accs.append(st.fmean(d[i][0] for i in items))
        costs.append(st.fmean(d[i][1] for i in items) / st.fmean(cot[b][i][1] for i in items))
        trs.append(st.fmean(d[i][2] for i in items))
    return st.fmean(accs), st.fmean(costs), st.fmean(trs)


def paired_boot(data, pick, benches, n=2000, seed=0):
    """Bootstrap CI of dAcc vs cot, resampling items within each benchmark (paired)."""
    cot, rng, out = data["cot"], random.Random(seed), []
    per = {b: [i for i in cot[b] if i in data[pick[b]][b]] for b in benches}
    for _ in range(n):
        diffs = []
        for b in benches:
            its = per[b]
            s = [its[rng.randrange(len(its))] for _ in its]
            diffs.append(st.fmean(data[pick[b]][b][i][0] - cot[b][i][0] for i in s))
        out.append(st.fmean(diffs))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n)]


def train_singles():
    """Q1 comparator: the single train-selected skill per delta (lowest train NormCost within delta of cot)."""
    sys.path.insert(0, str(HERE))
    import route_cv  # noqa: E402  (same pool and loader as the cross-validation)
    tr = route_cv.load()
    cot = tr["cot"]
    benches = sorted(cot)
    cands = {k: v for k, v in tr.items() if k != "cot" and all(b in v and len(v[b]) >= 0.9 * len(cot[b]) for b in benches)}
    ca = st.fmean(st.fmean(c for c, _ in cot[b].values()) for b in benches)
    res = {}
    for dl in DELTAS:
        best = None
        for k, v in cands.items():
            acc = st.fmean(st.fmean(v[b][i][0] for i in v[b]) for b in benches)
            nc = st.fmean(st.fmean(v[b][i][1] for i in v[b] if i in cot[b]) / st.fmean(cot[b][i][1] for i in v[b] if i in cot[b])
                          for b in benches)
            if acc >= ca - dl - 1e-9 and (best is None or nc < best[1]):
                best = (k, nc, acc - ca)
        res[dl] = best
    return res


def main() -> int:
    run_dir = Path(sys.argv[1])
    data = load(run_dir)
    cot = data["cot"]
    benches = sorted(cot)
    print(f"{len(data)} skills; items per bench: " + ", ".join(f"{b} {len(cot[b])}" for b in benches))
    ca, _, ctr = score(data, {b: "cot" for b in benches}, benches)
    print(f"cot: macro acc {ca:.3f}, truncation {ctr:.3f}\n")

    rows = []
    for s in sorted(data):
        if not all(b in data[s] for b in benches):
            print(f"  (skipping {s}: missing benches)")
            continue
        a, c, t = score(data, {b: s for b in benches}, benches)
        rows.append((s, a, c, t))
    print("per skill (val): dAcc pp / NormCost / trunc")
    for s, a, c, t in sorted(rows, key=lambda r: r[2]):
        print(f"  {s:22} {100 * (a - ca):+6.1f} / {c:.3f} / {t:.3f}")

    # Q1
    picks = json.loads((HERE / "route_picks_train.json").read_text(encoding="utf-8"))
    singles = train_singles()
    print("\nQ1 routing (train picks) vs train-selected single skill, on val: dAcc pp [95% CI] / NormCost")
    for dl in DELTAS:
        pk = {b: picks[str(dl)][b].split("/", 1)[1] for b in benches}
        miss = sorted({s for s in pk.values() if s not in data})
        if miss:
            print(f"  delta {dl:.2f}: routed skills missing from this run: {miss}")
            continue
        a, c, t = score(data, pk, benches)
        lo, hi = paired_boot(data, pk, benches)
        line = f"  delta {100 * dl:3.0f} pp | route {100 * (a - ca):+5.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] / {c:.3f} (trunc {t:.3f})"
        sk = singles[dl]
        if sk:
            name = sk[0].split("/", 1)[1]
            if name in data and all(b in data[name] for b in benches):
                sp = {b: name for b in benches}
                a2, c2, t2 = score(data, sp, benches)
                lo2, hi2 = paired_boot(data, sp, benches)
                line += (f" | single {sk[0]} (train {100 * sk[2]:+.1f} / {sk[1]:.2f}) "
                         f"{100 * (a2 - ca):+5.1f} [{100 * lo2:+.1f}, {100 * hi2:+.1f}] / {c2:.3f}")
            else:
                line += f" | single {sk[0]} not in this run (train {100 * sk[2]:+.1f} / {sk[1]:.2f})"
        print(line)

    # Q2
    print("\nQ2 gsm8k: rep-symbolic vs cod (paired)")
    if all(s in data and "gsm8k" in data[s] for s in ("rep-symbolic", "cod")):
        g1, g2 = data["rep-symbolic"]["gsm8k"], data["cod"]["gsm8k"]
        its = [i for i in cot["gsm8k"] if i in g1 and i in g2]
        d = [g1[i][0] - g2[i][0] for i in its]
        rng = random.Random(0)
        bs = sorted(st.fmean(d[rng.randrange(len(d))] for _ in d) for _ in range(2000))
        ct = st.fmean(cot["gsm8k"][i][1] for i in its)
        print(f"  n={len(its)}  acc symbolic {st.fmean(g1[i][0] for i in its):.3f} vs cod {st.fmean(g2[i][0] for i in its):.3f}"
              f"  diff {100 * st.fmean(d):+.1f} pp [{100 * bs[50]:+.1f}, {100 * bs[1949]:+.1f}]"
              f"  cost/cot {st.fmean(g1[i][1] for i in its) / ct:.3f} vs {st.fmean(g2[i][1] for i in its) / ct:.3f}"
              f"  cot acc {st.fmean(cot['gsm8k'][i][0] for i in its):.3f}")

    # Q3 + Q4
    pts = [(s, math.log(c), 100 * (a - ca)) for s, a, c, _ in rows if s != "cot"]
    mx, my = st.fmean(p[1] for p in pts), st.fmean(p[2] for p in pts)
    b = sum((x - mx) * (y - my) for _, x, y in pts) / sum((x - mx) ** 2 for _, x, y in pts)
    a0 = my - b * mx
    res = {s: y - (a0 + b * x) for s, x, y in pts}
    sd = st.pstdev(res.values())
    print(f"\nQ3 val curve: dAcc = {a0:+.1f} {b:+.1f} ln c  (halving {b * math.log(0.5):+.1f} pp, residual sd {sd:.1f})")
    rep = [res[s] for s in REP if s in res]
    oth = [v for s, v in res.items() if s not in REP]
    print("  residuals: " + ", ".join(f"{s} {res[s]:+.1f}" for s in REP if s in res)
          + f" | representation mean {st.fmean(rep):+.1f} vs others {st.fmean(oth):+.1f}")
    print("\nQ4 cheapest skill within delta of cot on val:")
    for dl in (0.02, 0.05, 0.10):
        ok = [(c, s, a) for s, a, c, _ in rows if s != "cot" and a >= ca - dl - 1e-9]
        if ok:
            c, s, a = min(ok)
            print(f"  -{100 * dl:.0f} pp: {s} {100 * (a - ca):+.1f} / {c:.3f}")
    json.dump({"cot_acc": ca, "skills": {s: {"acc": a, "cost": c, "trunc": t} for s, a, c, t in rows},
               "fit": [a0, b]}, open(HERE / "val300.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
