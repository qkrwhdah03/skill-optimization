"""H-034 #130/#134: format skills without overhead, task-adaptive and worked-example variants (val first 20/bench).

For each skill of an eval run: dAcc vs cot (pp, paired bootstrap CI), NormCost, truncation, and how the format is
used inside <think>: share of traces opening in the default CoT voice, share of terse symbolic lines (a symbol and at
most 6 words), words per trace, and re-check markers per trace (same definitions as the #108 train comparison in
the report, section 4.5). Also places each skill against the v5 val trade-off curve dAcc = 0.4 + 6.1 ln c.

    python experiments/H-034/analysis/fmt_eval.py <run_dir> [<run_dir> ...]   # each holds results/<bench>/<skill>.jsonl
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

SYM = re.compile(r"(=|→|->|=>|!=|≠|∧|∨|¬|&|\||≤|≥|<|>)")
VOICE = re.compile(r"\s*(Okay|Ok,|Let me|Let's|Hmm|Alright|So,|First)")
RECHECK = re.compile(r"(?i)wait|double-check|verify|let me check")


def load(run_dir: Path):
    data = defaultdict(dict)
    for f in sorted(run_dir.rglob("*.jsonl")):
        m = re.search(r"results/(?:val/|train/)?([a-z0-9_]+)/([^/]+)\.jsonl$", f.as_posix())
        if m:
            bench, skill = m.groups()
            data[skill][bench] = {r["example_id"]: r for r in
                                  (json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip())}
    return data


def symshare(t: str) -> float:
    ls = [l for l in t.split("\n") if l.strip()]
    return st.fmean(bool(SYM.search(l)) and len(re.findall(r"[A-Za-z]{3,}", l)) <= 6 for l in ls) if ls else 0.0


def report(run_dir: Path) -> dict:
    data = load(run_dir)
    cot = data["cot"]
    benches = sorted(cot)
    print(f"== {run_dir.name}: {len(data)} skills, items/bench " + ", ".join(f"{b} {len(cot[b])}" for b in benches))
    ca = st.fmean(st.fmean(bool(r["correct"]) for r in cot[b].values()) for b in benches)
    out = {}
    print(f"{'skill':22} {'dAcc':>6} {'95% CI':>15} {'cost':>6} {'trunc':>6} {'voice':>6} {'terse':>6} {'words':>6} {'rechk':>6} {'vs curve':>8}")
    for s in sorted(data, key=lambda k: (k != "cot", k)):
        if not all(b in data[s] for b in benches):
            print(f"  {s}: missing benches, skipped")
            continue
        acc = st.fmean(st.fmean(bool(r["correct"]) for r in data[s][b].values()) for b in benches)
        cost = st.fmean(st.fmean(r["usage"]["output_tokens"] for r in data[s][b].values())
                        / st.fmean(r["usage"]["output_tokens"] for r in cot[b].values()) for b in benches)
        rs = [r for b in benches for r in data[s][b].values()]
        tr = st.fmean(bool(r.get("truncated")) for r in rs)
        txt = [(r.get("reasoning_text") or "") for r in rs]
        rng, bs = random.Random(0), []
        per = {b: [i for i in cot[b] if i in data[s][b]] for b in benches}
        for _ in range(2000):
            d = []
            for b in benches:
                its = per[b]
                smp = [its[rng.randrange(len(its))] for _ in its]
                d.append(st.fmean(bool(data[s][b][i]["correct"]) - bool(cot[b][i]["correct"]) for i in smp))
            bs.append(st.fmean(d))
        bs.sort()
        da = 100 * (acc - ca)
        row = dict(dacc=da, lo=100 * bs[50], hi=100 * bs[1949], cost=cost, trunc=tr,
                   voice=st.fmean(bool(VOICE.match(t)) for t in txt), terse=st.fmean(symshare(t) for t in txt),
                   words=st.fmean(len(re.findall(r"[A-Za-z]{3,}", t)) for t in txt),
                   recheck=st.fmean(len(RECHECK.findall(t)) for t in txt),
                   resid=da - (0.4 + 6.1 * math.log(cost)) if s != "cot" else 0.0)
        out[s] = row
        print(f"{s:22} {da:+6.1f} [{row['lo']:+5.1f},{row['hi']:+5.1f}] {cost:6.3f} {tr:6.3f} {row['voice']:6.2f} "
              f"{row['terse']:6.2f} {row['words']:6.0f} {row['recheck']:6.1f} {row['resid']:+8.1f}")
    return out


def main() -> int:
    res = {Path(p).name: report(Path(p)) for p in sys.argv[1:]}
    (Path(__file__).resolve().parent / "fmt_eval.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
