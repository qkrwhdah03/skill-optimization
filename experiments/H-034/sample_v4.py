"""H-034 v4: compliant traces for the HARD train families, written in non-thinking mode.

Diagnosis (v3/v3c/v3d, #104): eval compliance per family tracks how many compliant+correct traces the family had in
the SFT set. Prefilled thinking-mode sampling almost never complies with equations (13 kept), draft (1), step_words
(3), total_tokens (20), total_words (24); the LoRA cannot learn formats it never sees.

Fix: Qwen3 follows format rules well when it writes its answer (non-thinking mode). We ask it to write the reasoning
under ``REASONING:`` obeying the rules, then ``FINAL:`` with the answer; the reasoning becomes the <think> target and
must pass the same ``complies`` checkers (think tokens counted with the model tokenizer), FINAL must score correct.
The SFT example uses the unchanged eval prompt (``build_prompt`` with the instruction): context distillation of
non-thinking format-following into thinking mode. Source tag ``nothink``; train items only.

    python experiments/H-034/sample_v4.py --tag v4 [--per-bench 120 --k 3 --seed 2] [--mock --per-bench 3]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BENCHES, Engine, build_prompt, load_items, score, write_jsonl_gz  # noqa: E402
from instructions import TRAIN_BUDGETS, TRAIN_FAMILIES, complies, sample_instruction  # noqa: E402
from sample_v3 import _row  # noqa: E402

HARD = ("equations", "draft", "step_words", "total_tokens", "total_words", "symbolic", "no_recheck")
SUFFIX = ("\n\nFormat of your reply: first a line 'REASONING:' followed by your step-by-step reasoning, which must obey "
          "every rule above; then a line 'FINAL:' followed by the final answer exactly as the task asks.")
_SPLIT = re.compile(r"^\s*\**FINAL:?\**\s*", re.M | re.I)
_HEAD = re.compile(r"^\s*\**REASONING:?\**\s*\n?", re.I)


def split_reply(text: str) -> tuple[str, str] | None:
    parts = _SPLIT.split(text or "")
    if len(parts) < 2:  # no FINAL marker: last paragraph is the answer, the rest the reasoning
        paras = [x for x in re.split(r"\n\s*\n", (text or "").strip()) if x.strip()]
        if len(paras) < 2:
            return None
        parts = ["\n\n".join(paras[:-1]), paras[-1]]
    reasoning, final = _HEAD.sub("", "FINAL:".join(parts[:-1]), count=1).strip(), parts[-1].strip()
    return (reasoning, final) if reasoning and final else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--per-bench", type=int, default=120)
    ap.add_argument("--k", type=int, default=3, help="instructed samples per item")
    ap.add_argument("--combo-p", type=float, default=0.35, help="share of 2-rule instructions (hard + any train family)")
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    items = load_items("train", tuple(args.benchmarks.split(",")), args.per_bench, args.seed)
    print(f"[H-034 v4] {len(items)} train items", flush=True)
    eng = Engine(mock=args.mock)
    t0 = time.time()
    jobs = []
    for idx, (key, bench, ex) in enumerate(items):
        for _ in range(args.k):
            hard = rng.choice(HARD)
            ins = sample_instruction(rng, TRAIN_FAMILIES, TRAIN_BUDGETS, max_rules=2, combo_p=args.combo_p,
                                     must_include=(hard,))
            train_prompt = build_prompt(bench, ex, ins.text("native", rng))
            jobs.append((idx, ins, train_prompt))
    gens = eng.generate([p + SUFFIX for _, _, p in jobs], thinking=False, max_tokens=args.max_tokens, seed=args.seed)
    rows = []
    for (idx, ins, pr), g in zip(jobs, gens):
        key, bench, ex = items[idx]
        sp = split_reply(g.visible) if not args.mock else (g.visible or "x = 1", g.visible)
        reasoning, final = sp if sp else ("", g.visible)
        pred, ok = score(bench, ex, final)
        toks = eng.count(reasoning)
        comp = complies(ins, reasoning, toks) if reasoning else {f: False for f in ins.families} | {"all": False}
        keep = bool(sp and ok and comp["all"] and not g.truncated)
        g2 = type(g)(reasoning, final, toks, g.output_tokens, g.truncated)
        rows.append(_row("nothink", key, ex, ins, pr, g2, pred, ok, comp, keep, None))
    out = HERE / "data" / f"traces-{args.tag}.jsonl.gz"
    write_jsonl_gz(out, rows)
    summ = {"tag": args.tag, "n_items": len(items), "n": len(rows), "mock": args.mock, "seconds": round(time.time() - t0),
            "parsed": sum(1 for r in rows if r["think"]), "acc": round(statistics.fmean(r["correct"] for r in rows), 3),
            "comply": round(statistics.fmean(r["comply"]["all"] for r in rows), 3), "kept": sum(r["keep"] for r in rows),
            "by_family": {}, "format_only": {"kept": sum(r["keep"] for r in rows)},
            "stop_rule": {"passed": True, "note": "v4 has no length rule"}}
    for f in sorted({f for r in rows for f in r["families"]}):
        rs = [r for r in rows if f in r["families"]]
        summ["by_family"][f] = {"n": len(rs), "comply": round(statistics.fmean(bool(r["comply"].get(f)) for r in rs), 3),
                                "acc": round(statistics.fmean(r["correct"] for r in rs), 3),
                                "kept": sum(r["keep"] for r in rs),
                                "med_think": statistics.median([r["think_tokens"] for r in rs if r["keep"]] or [0])}
    (HERE / "data" / f"traces-{args.tag}.summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
