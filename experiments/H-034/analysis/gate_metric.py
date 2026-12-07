"""H-034: one consistent score for every LoRA adherence gate (val, 20 items/bench, eval_adherence.py items files).

Representation rows = rows whose instruction asks for one of the five representation formats (equations, symbolic,
table, numbered, bullets), without a length budget, paired with the same model's plain-cot row on the same item.
Reports per gate file: plain-cot accuracy and think tokens (the LoRA without any instruction), and on the
representation rows: n, dAcc vs cot (pp, paired bootstrap 95% CI), median think ratio, compliance, truncation;
then per benchmark (dAcc, ratio, truncation) so looping on hard benchmarks is visible.

    python experiments/H-034/analysis/gate_metric.py [tag-glob ...]      # default: every adherence-*-g*.items file
"""
from __future__ import annotations

import glob
import gzip
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVALS = HERE.parent / "evals"
REP = {"equations", "symbolic", "table", "numbered", "bullets"}


def rows_of(f: str) -> list[dict]:
    return [json.loads(ln) for ln in gzip.open(f, "rt", encoding="utf-8")]


def score(rows: list[dict], nboot: int = 2000) -> dict:
    cot = {(r["model"], r["bench"], r["item"]): r for r in rows if r["condition"] == "cot"}
    rep = [r for r in rows if set(r["families"]) & REP and not r["budget"] and (r["model"], r["bench"], r["item"]) in cot]
    key = lambda r: (r["model"], r["bench"], r["item"])  # noqa: E731
    d = [int(r["correct"]) - int(cot[key(r)]["correct"]) for r in rep]
    q = [r["think_tokens"] / max(1, cot[key(r)]["think_tokens"]) for r in rep]
    rng = random.Random(0)
    bs = sorted(st.fmean(rng.choice(d) for _ in d) for _ in range(nboot)) if d else [0.0]
    by = defaultdict(list)
    for r, x, y in zip(rep, d, q):
        by[r["bench"]].append((x, y, bool(r["truncated"])))
    cv = list(cot.values())
    return {
        "cot_acc": st.fmean(bool(r["correct"]) for r in cv), "cot_think": st.fmean(r["think_tokens"] for r in cv),
        "cot_trunc": st.fmean(bool(r["truncated"]) for r in cv),
        "n_rep": len(rep), "dacc": st.fmean(d) if d else 0.0, "lo": bs[int(0.025 * len(bs))], "hi": bs[int(0.975 * len(bs))],
        "ratio": st.median(q) if q else 0.0, "comply": st.fmean(bool(r["comply"].get("all")) for r in rep) if rep else 0.0,
        "trunc": st.fmean(bool(r["truncated"]) for r in rep) if rep else 0.0,
        "bench": {b: {"n": len(v), "dacc": st.fmean(x for x, _, _ in v), "ratio": st.median(y for _, y, _ in v),
                      "trunc": st.fmean(t for _, _, t in v)} for b, v in sorted(by.items())},
    }


def main(argv: list[str]) -> int:
    pats = argv or ["adherence-*-g[0-9]-*.items.jsonl.gz"]
    files = sorted({f for p in pats for f in glob.glob(str(EVALS / p))})
    out = {}
    print(f"{'gate':28} {'cot acc':>7} {'cot think':>9} {'n':>3} {'rep dAcc pp [95% CI]':>22} {'ratio':>5} {'comply':>6} {'trunc':>5}")
    for f in files:
        tag = Path(f).name.split("-b1")[0].removeprefix("adherence-")
        s = score(rows_of(f))
        out[tag] = s
        print(f"{tag:28} {s['cot_acc']:7.3f} {s['cot_think']:9.0f} {s['n_rep']:3} {100 * s['dacc']:+6.1f} "
              f"[{100 * s['lo']:+5.1f},{100 * s['hi']:+5.1f}] {s['ratio']:5.2f} {s['comply']:6.2f} {s['trunc']:5.2f}")
    print("\nper benchmark, representation rows: dAcc pp / median think ratio / truncation")
    benches = sorted({b for s in out.values() for b in s["bench"]})
    print(f"{'gate':28} " + " ".join(f"{b[:10]:>17}" for b in benches))
    for tag, s in out.items():
        cells = []
        for b in benches:
            v = s["bench"].get(b)
            cells.append(f"{100 * v['dacc']:+4.0f}/{v['ratio']:4.2f}/{v['trunc']:.2f}".rjust(17) if v else " " * 17)
        print(f"{tag:28} " + " ".join(cells))
    (HERE / "gate_metric.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
