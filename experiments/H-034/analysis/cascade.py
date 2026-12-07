"""H-034: format-first cascade with a think budget, simulated exactly on the LoRA gates.

Policy (per item, one requested representation format): generate in the format; if `<think>` passes B tokens, abort
and answer with a fresh plain-cot run instead. Cost = think tokens of the format run (capped at B) + think tokens of the
fallback cot run when aborted. Accuracy = the format run's correctness, or the cot run's when aborted. Exact on the gate
data: an aborted run is cut at B whatever it would have done later, and the fallback is the gate's own independent
no-instruction sample of the same item. Same 74 representation rows as gate_metric.py.

    python experiments/H-034/analysis/cascade.py
"""
from __future__ import annotations

import glob
import json
import random
import statistics as st
from pathlib import Path

from gate_metric import EVALS, REP, rows_of

HERE = Path(__file__).resolve().parent
BUDGETS = (500, 1000, 1500, 2000, 3000, 4000, 6000, 10**9)


def simulate(rows: list[dict], B: int, nboot: int = 2000) -> dict:
    cot = {(r["model"], r["bench"], r["item"]): r for r in rows if r["condition"] == "cot"}
    rep = [r for r in rows if set(r["families"]) & REP and not r["budget"] and (r["model"], r["bench"], r["item"]) in cot]
    d, cost, base, ab = [], [], [], 0
    for r in rep:
        c = cot[(r["model"], r["bench"], r["item"])]
        if r["think_tokens"] > B:
            ab += 1
            d.append(0)
            cost.append(B + c["think_tokens"])
        else:
            d.append(int(r["correct"]) - int(c["correct"]))
            cost.append(r["think_tokens"])
        base.append(c["think_tokens"])
    rng = random.Random(0)
    idx = range(len(d))
    bs = sorted(st.fmean(d[i] for i in s) for s in ([rng.choice(idx) for _ in idx] for _ in range(nboot)))
    return {"B": B, "n": len(d), "aborted": ab, "dacc": st.fmean(d), "lo": bs[int(0.025 * nboot)],
            "hi": bs[int(0.975 * nboot)], "cost_sum": sum(cost) / sum(base),
            "cost_med": st.median(x / max(1, y) for x, y in zip(cost, base))}


def main() -> int:
    files = sorted(glob.glob(str(EVALS / "adherence-*-g[0-9]-*.items.jsonl.gz")))
    out = {}
    print("cost_sum = total think tokens / total cot think tokens; cost_med = median per-row ratio; B=inf = no cascade")
    print(f"{'gate':16} {'B':>6} {'abort':>5} {'dAcc pp [95% CI]':>22} {'cost_sum':>8} {'cost_med':>8}")
    for f in files:
        tag = Path(f).name.split("-b1")[0].removeprefix("adherence-")
        rows = rows_of(f)
        out[tag] = [simulate(rows, B) for B in BUDGETS]
        for s in out[tag]:
            b = "inf" if s["B"] >= 10**9 else str(s["B"])
            print(f"{tag:16} {b:>6} {s['aborted']:5} {100 * s['dacc']:+6.1f} [{100 * s['lo']:+5.1f},{100 * s['hi']:+5.1f}] "
                  f"{s['cost_sum']:8.2f} {s['cost_med']:8.2f}")
        print()
    print("mean over decoding seeds per adapter:")
    fams = sorted({t.rsplit("-g", 1)[0] for t in out})
    for fam in fams:
        tags = [t for t in out if t.rsplit("-g", 1)[0] == fam]
        for i, B in enumerate(BUDGETS):
            b = "inf" if B >= 10**9 else str(B)
            print(f"  {fam:12} B={b:>5} seeds={len(tags)} dAcc {100 * st.fmean(out[t][i]['dacc'] for t in tags):+6.1f} "
                  f"cost_sum {st.fmean(out[t][i]['cost_sum'] for t in tags):.2f} "
                  f"aborted {st.fmean(out[t][i]['aborted'] for t in tags):4.1f}/74")
    (HERE / "cascade.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
