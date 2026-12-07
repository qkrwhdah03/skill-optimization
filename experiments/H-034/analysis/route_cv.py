"""H-034: are task-adapted (per-benchmark) skills better than one skill? Cross-validated on the v5 search candidates.

Pool: every candidate of the six #108 searches on the v5 LoRA (train split, per-item results on
autoresearch/partial/block-108). For each random half split of every benchmark's items: on half A pick (i) per
benchmark the cheapest candidate whose accuracy is within delta of cot on that benchmark ("routing"), and (ii) the one
candidate with the lowest NormCost whose macro accuracy is within delta of cot ("single"). Both are scored on half B.
Averaged over 20 splits. Also reports the in-sample score of the routing choice (what you would believe without CV).

    python experiments/H-034/analysis/route_cv.py
"""
from __future__ import annotations

import json
import random
import re
import statistics as st
import subprocess
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REF = "origin/autoresearch/partial/block-108"
PAT = re.compile(r"runs/autoresearch/[^/]+-v5-([a-z_]+)/rounds/(\d+)/results/([a-z0-9_]+)/(.+)\.jsonl$")


def load():
    names = subprocess.run(["git", "ls-tree", "-r", "--name-only", REF, "runs/autoresearch"], cwd=ROOT,
                           capture_output=True, text=True).stdout.split()
    files = [n for n in names if PAT.match(n)]
    inp = "".join(f"{REF}:{f}\n" for f in files).encode()
    out = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input=inp, capture_output=True).stdout
    data, pos = defaultdict(dict), 0   # (run/skill) -> bench -> {item: (correct, out_tokens)}
    for f in files:
        nl = out.index(b"\n", pos)
        size = int(out[pos:nl].split()[2])
        body = out[nl + 1: nl + 1 + size].decode("utf-8")
        pos = nl + 1 + size + 1
        run, _rnd, bench, skill = PAT.match(f).groups()
        key = "cot" if skill == "cot" else f"{run}/{skill}"
        rows = [json.loads(x) for x in body.splitlines() if x.strip()]
        if key == "cot" and bench in data["cot"]:
            continue
        data[key][bench] = {r["example_id"]: (bool(r["correct"]), r["usage"]["output_tokens"]) for r in rows}
    return data


def stats(d, items):
    v = [d[i] for i in items if i in d]
    return (st.fmean(c for c, _ in v), st.fmean(t for _, t in v)) if v else (None, None)


def main() -> int:
    data = load()
    cot = data["cot"]
    benches = sorted(cot)
    cands = {k: v for k, v in data.items() if k != "cot" and all(b in v and len(v[b]) >= 0.9 * len(cot[b]) for b in benches)}
    print(f"{len(cands)} candidates with all {len(benches)} benchmarks; items per bench: "
          + ", ".join(f"{b} {len(cot[b])}" for b in benches))
    rng = random.Random(0)
    res = defaultdict(list)
    for _ in range(20):
        A, B = {}, {}
        for b in benches:
            ids = sorted(cot[b]); rng.shuffle(ids)
            A[b], B[b] = ids[: len(ids) // 2], ids[len(ids) // 2:]
        cA = {b: stats(cot[b], A[b]) for b in benches}
        cB = {b: stats(cot[b], B[b]) for b in benches}
        for delta in (0.0, 0.02, 0.05, 0.10):
            pick = {}
            for b in benches:
                ok = [(stats(v[b], A[b])[1] / cA[b][1], k) for k, v in cands.items()
                      if stats(v[b], A[b])[0] >= cA[b][0] - delta]
                pick[b] = min(ok)[1] if ok else "cot"
            def score(sel, H, cH):
                accs, costs = [], []
                for b in benches:
                    d = cot[b] if sel[b] == "cot" else cands[sel[b]][b]
                    a, t = stats(d, H[b])
                    accs.append(a - cH[b][0]); costs.append(t / cH[b][1])
                return st.fmean(accs), st.fmean(costs)
            res[("route-in", delta)].append(score(pick, A, cA))
            res[("route-cv", delta)].append(score(pick, B, cB))
            glob_ok = []
            for k in cands:
                da, c = score({b: k for b in benches}, A, cA)
                if da >= -delta:
                    glob_ok.append((c, k))
            k1 = min(glob_ok)[1] if glob_ok else None
            res[("single-in", delta)].append(score({b: k1 or "cot" for b in benches}, A, cA))
            res[("single-cv", delta)].append(score({b: k1 or "cot" for b in benches}, B, cB))
            res[("picks", delta)].append(tuple(sorted(pick.items())) + (("single", k1),))
    print("\nmean over 20 half-splits: dAcc pp (sd) / NormCost   [in = selection half, cv = held-out half]")
    for delta in (0.0, 0.02, 0.05, 0.10):
        cells = []
        for m in ("route-in", "route-cv", "single-in", "single-cv"):
            xs = res[(m, delta)]
            cells.append(f"{m} {100 * st.fmean(a for a, _ in xs):+5.1f} ({100 * st.pstdev([a for a, _ in xs]):.1f}) / "
                         f"{st.fmean(c for _, c in xs):.2f}")
        print(f"  delta {100 * delta:4.0f} pp | " + " | ".join(cells))
    print("\nmost frequent per-benchmark pick at delta 5 pp:")
    for b in benches:
        cnt = defaultdict(int)
        for p in res[("picks", 0.05)]:
            cnt[dict(p)[b]] += 1
        print(f"  {b:10} " + ", ".join(f"{k} x{n}" for k, n in sorted(cnt.items(), key=lambda x: -x[1])[:3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
