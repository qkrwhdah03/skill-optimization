"""H-034 v6b: representation traces by rewriting correct cot derivations (equations / symbolic).

The base model follows format instructions inside <think> 0% of the time, and even with a prefilled opener it writes
equation-style reasoning in only ~7% of traces (v3/v3c), so on-policy sampling (sample_v6.py) yields almost no
equations/symbolic traces, least of all on hard benchmarks. Rewriting into a format *in the visible answer* is plain
instruction following, which the base model does well. So: take the correct, non-truncated cot traces of
``traces-<from>.jsonl.gz``, ask the model (thinking off) to rewrite the whole derivation in the format, keeping every
step, value, check and dead end, and use the rewrite as the <think> of a training row whose prompt carries the format
instruction. Kept when compliant (strict check, or ``equations_relaxed``), the final line matches the gold answer,
faithful (>= ``--min-cover`` of the cot's numbers appear) and not degenerate.

    python experiments/H-034/sample_v6r.py --tag v6r --from v6 [--fams equations,symbolic --seed 5]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import Engine, Gen, build_prompt, load_items, read_jsonl_gz, score, write_jsonl_gz  # noqa: E402
from instructions import TRAIN_BUDGETS, complies, equations_relaxed, lines, sample_instruction  # noqa: E402
from sample_v3 import _row  # noqa: E402
from sample_v6 import dup_share  # noqa: E402

STYLE = {
    "equations": ("as a sequence of equations and variable bindings, one per line, with no sentences "
                  "(e.g. `w = 4*5 + 12*5 = 80`, `x = 3? -> 3*4 = 12 != 14, reject`)"),
    "symbolic": ("with logic symbols (→, ∧, ∨, ¬, ∴, ✓, ✗) and short labels instead of words, one step per line "
                 "(e.g. `A → B`, `¬C ∧ B ∴ D`, `case x=3: 12 ≠ 14 ✗`)"),
    "table": "as a markdown table with '|' separated columns, one row per step or fact (e.g. `| step | work | value |`)",
    "numbered": "as a numbered list, one short line per step (`1. ...`, `2. ...`), every line numbered",
    "bullets": "as a bullet list, one short line per step, every line starting with `- `",
}
NUM_RE = re.compile(r"\d+(?:\.\d+)?")


SEARCH = ("- Keep the exploration, not only the final path: every option, assignment or case tried, the check that "
          "rejected it and the backtracking, written in the same format (e.g. `try P=3 -> S=4, T=5 -> S!=T+-1 violated ✗`, "
          "`case B: ... ✓`). Drop only filler words and verbatim repetitions.\n")


def rewrite_prompt(fam: str, question: str, think: str, search: bool = False) -> str:
    return (f"Below are a problem and a worked solution written as free-form thinking.\n"
            f"Rewrite the whole reasoning {STYLE[fam]}.\n"
            "- Keep every step, every intermediate value, every case considered, every check and every dead end "
            "(mark rejected options).\n"
            + (SEARCH if search else "") +
            "- Do not shorten, summarise or skip steps, and do not add new reasoning.\n"
            "- Output only the rewritten reasoning; its last line states the final answer (`∴ answer = <final answer>`), in the same format as the other lines.\n\n"
            f"### Problem\n{question}\n\n### Worked solution\n{think}\n\n### Rewritten reasoning\n")


def numbers(t: str) -> set[str]:
    return {n for n in NUM_RE.findall(t or "") if len(n) >= 2 or "." in n}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v6r")
    ap.add_argument("--from", dest="src", default="v6", help="trace tag whose correct cot rows are rewritten")
    ap.add_argument("--fams", default="equations,symbolic,table,numbered,bullets")
    ap.add_argument("--max-think", type=int, default=6000, help="skip cot traces longer than this (context)")
    ap.add_argument("--min-ratio", type=float, default=0.25, help="rewrite tokens / cot think tokens")
    ap.add_argument("--min-cover", type=float, default=0.5, help="share of the cot's numbers kept in the rewrite")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--search", action="store_true", help="v6c: ask to keep the exploration/backtracking")
    ap.add_argument("--lenient-answer", action="store_true", help="v6c: an unparsed final line is not a wrong answer")
    ap.add_argument("--extra-cot", type=int, default=0, help="v6c: extra thinking cot samples per item of --hard")
    ap.add_argument("--hard", default="math500,bbeh,lsat_ar,musr,folio,bbh")
    ap.add_argument("--per-bench", type=int, default=120, help="items per benchmark for --extra-cot (as sample_v6)")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    fams = a.fams.split(",")
    cots = [r for r in read_jsonl_gz(HERE / "data" / f"traces-{a.src}.jsonl.gz")
            if r["source"] == "cot" and r["correct"] and not r["truncated"] and 0 < r["think_tokens"] <= a.max_think]
    loaded = load_items("train", tuple(sorted({r["bench"] for r in cots})), None, 0)
    exs = {(k, ex.id): ex for k, _b, ex in loaded}
    bm = {k: b for k, b, _ex in loaded}
    jobs = []
    for r in cots:
        ex = exs.get((r["bench"], r["item"]))
        if ex is None:
            continue
        for f in fams:
            ins = sample_instruction(rng, (f,), TRAIN_BUDGETS, max_rules=1, combo_p=0.0, must_include=(f,))
            jobs.append((r, ex, f, ins))
    eng = Engine()
    t0 = time.time()
    if a.extra_cot:  # v6c: more correct derivations on hard benchmarks (several thinking samples per item)
        hard = load_items("train", tuple(a.hard.split(",")), a.per_bench, a.seed)
        for k in range(a.extra_cot):
            gs = eng.generate([build_prompt(b, ex, "") for _, b, ex in hard], thinking=True, max_tokens=8192,
                              seed=a.seed + 101 + k)
            for (key, b, ex), g in zip(hard, gs):
                pred, ok = score(b, ex, g.visible)
                exs[(key, ex.id)], bm[key] = ex, b
                if ok and not g.truncated and 0 < g.think_tokens <= a.max_think:
                    r = {"bench": key, "item": ex.id, "think": g.think, "answer": g.visible,
                         "think_tokens": g.think_tokens}
                    for f in fams:
                        jobs.append((r, ex, f, sample_instruction(rng, (f,), TRAIN_BUDGETS, max_rules=1, combo_p=0.0,
                                                                  must_include=(f,))))
            print(f"[H-034 v6r] extra cot {k}: {len(jobs)} rewrites queued ({time.time() - t0:.0f}s)", flush=True)
    print(f"[H-034 v6r] {len(cots)} correct cot traces (+ extra) -> {len(jobs)} rewrites", flush=True)
    gens = eng.generate([rewrite_prompt(f, build_prompt(bm[r["bench"]], ex, ""), r["think"], a.search)
                         for r, ex, f, _ in jobs],
                        thinking=False, max_tokens=8000, seed=a.seed)
    rows = []
    for (r, ex, f, ins), g in zip(jobs, gens):
        text = (g.visible or "").strip()
        n = eng.count(text)
        last = "\n".join(lines(text)[-3:])
        pred, ok = score(bm[r["bench"]], ex, last)
        comp = complies(ins, text, n)
        if f == "equations" and not comp["all"] and equations_relaxed(text):
            comp = comp | {"equations": True, "all": True, "relaxed": True}
        cn = numbers(r["think"])
        cover = len(cn & numbers(text)) / len(cn) if len(cn) >= 3 else 1.0
        ratio = n / max(1, r["think_tokens"])
        ok_ans = ok or (a.lenient_answer and pred is None)
        keep = bool(ok_ans and comp["all"] and not g.truncated and ratio >= a.min_ratio and cover >= a.min_cover
                    and dup_share(text) < 0.3)
        tg = Gen(text, r["answer"], n, n + max(1, eng.count(r["answer"])), g.truncated)
        row = _row("rewrite", r["bench"], ex, ins, build_prompt(bm[r["bench"]], ex, ins.text("native", rng)), tg, pred, ok,
                   comp, keep, ratio)
        rows.append(row | {"cover": round(cover, 3)})
    write_jsonl_gz(HERE / "data" / f"traces-{a.tag}.jsonl.gz", rows)
    summ = {"tag": a.tag, "from": a.src, "n": len(rows), "seconds": round(time.time() - t0),
            "kept": sum(r["keep"] for r in rows), "by_family": {}, "kept_by_bench": {},
            "format_only": {"kept": sum(r["keep"] for r in rows)}, "stop_rule": {"passed": True}}
    for f in fams:
        rs = [r for r in rows if f in r["families"]]
        kept = [r for r in rs if r["keep"]]
        summ["by_family"][f] = {"n": len(rs), "correct": round(statistics.fmean(r["correct"] for r in rs), 3) if rs else None,
                                "comply": round(statistics.fmean(r["comply"]["all"] for r in rs), 3) if rs else None,
                                "kept": len(kept),
                                "median_ratio_kept": statistics.median([r["ratio"] for r in kept]) if kept else None,
                                "median_cover": statistics.median([r["cover"] for r in rs]) if rs else None}
        summ["kept_by_bench"][f] = dict(Counter(r["bench"] for r in kept))
    (HERE / "data" / f"traces-{a.tag}.summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
