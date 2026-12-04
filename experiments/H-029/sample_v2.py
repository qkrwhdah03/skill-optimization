"""H-029 step 1: length-preserving adherence traces on TRAIN items (data for adherence LoRA v2).

LoRA v1 (H-027) learned "comply = think short": its transferred traces were fresh, compressed visible reasonings
(median 0.24x the same item's cot think length). Here the format is decoupled from length:

* ``cot``      thinking ON, no instruction, ``--k-cot`` samples per item (default behaviour + the 50% cot mix).
* ``rewrite``  thinking OFF: the model gets one of its own *correct* cot traces for the item and rewrites it IN FULL
               into the requested format (every step and check kept). The rewrite becomes the <think> trace of a
               training example whose prompt carries the native (``In your thinking, ...``) instruction.

Only format families (no length budgets, no chain-of-draft, no no-recheck: those shorten by design). Kept rewrites:
compliant, final answer correct, not truncated, and ``think_tokens >= --min-ratio x`` the source cot trace.
Stop rule of #87: fewer than ``--min-kept`` (600) kept rewrites -> report, do not train.

Output: experiments/H-029/data/traces-<tag>.jsonl.gz + .summary.json (same row schema as H-027, plus ``ratio``).

    python experiments/H-029/sample_v2.py --tag v2 [--mock --per-bench 3]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections import defaultdict

from common import BENCHES, HERE, Engine, build_prompt, load_items, score, write_jsonl_gz
from instructions import TRAIN_BUDGETS, complies, sample_instruction, split_transfer_output

FORMAT_FAMILIES = ("bullets", "numbered", "equations", "table", "symbolic", "lang_fr", "lang_es")

REWRITE = ("{problem}\n\nHere is a complete, correct draft of the reasoning for this problem:\n<draft>\n{draft}\n"
           "</draft>\n\nRewrite this reasoning IN FULL. Keep every step, every intermediate result and every check of "
           "the draft, in the same order; do not shorten, summarize or skip anything: change only its form. "
           "Rules for the rewritten reasoning: {rules}\nAfter the rewritten reasoning, give the final answer on its "
           "own last line, in the format the problem asks for.")


def rules_text(ins) -> str:
    return " ".join(r.text[0].upper() + r.text[1:] for r in ins.rules)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--k-cot", type=int, default=2)
    ap.add_argument("--k-rewrite", type=int, default=2, help="rewrites per correct cot trace")
    ap.add_argument("--per-bench", type=int, default=None)
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--max-tokens-think", type=int, default=6144)
    ap.add_argument("--max-draft-tokens", type=int, default=4096, help="skip cot sources longer than this")
    ap.add_argument("--min-ratio", type=float, default=0.8)
    ap.add_argument("--min-kept", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    items = load_items("train", tuple(args.benchmarks.split(",")), args.per_bench, args.seed)
    print(f"[H-029] {len(items)} train items", flush=True)
    eng = Engine(mock=args.mock)
    rows, t0 = [], time.time()

    # 1. cot samples
    cot_jobs = [idx for idx in range(len(items)) for _ in range(args.k_cot)]
    gens = eng.generate([build_prompt(items[i][1], items[i][2], "") for i in cot_jobs], thinking=True,
                        max_tokens=args.max_tokens_think, seed=args.seed)
    sources = []  # (item idx, cot think, cot think tokens)
    for idx, g in zip(cot_jobs, gens):
        key, bench, ex = items[idx]
        pred, ok = score(bench, ex, g.visible)
        keep = bool(ok and not g.truncated and g.think.strip())
        rows.append({"source": "cot", "bench": key, "item": ex.id, "split": "train", "instruction": None,
                     "families": [], "train_prompt": build_prompt(bench, ex, ""), "think": g.think,
                     "answer": g.visible, "think_tokens": g.think_tokens, "output_tokens": g.output_tokens,
                     "truncated": g.truncated, "pred": pred, "gold": ex.answer, "correct": ok,
                     "comply": {"all": True}, "keep": keep, "ratio": 1.0})
        if keep and g.think_tokens <= args.max_draft_tokens:
            sources.append((idx, g.think, g.think_tokens))
    print(f"[H-029] cot: {len(cot_jobs)} samples, {len(sources)} usable drafts ({time.time() - t0:.0f}s)", flush=True)

    # 2. full-length rewrites of correct drafts into a format
    jobs = []
    for idx, draft, dtok in sources:
        key, bench, ex = items[idx]
        problem = build_prompt(bench, ex, "")
        for _ in range(args.k_rewrite):
            ins = sample_instruction(rng, FORMAT_FAMILIES, TRAIN_BUDGETS, max_rules=2)
            jobs.append((idx, ins, dtok, REWRITE.format(problem=problem, draft=draft, rules=rules_text(ins)),
                         build_prompt(bench, ex, ins.text("native", rng))))
    gens = eng.generate([j[3] for j in jobs], thinking=False,
                        max_tokens=min(8192, int(args.max_draft_tokens * 1.6)), seed=args.seed)
    for (idx, ins, dtok, _, train_prompt), g in zip(jobs, gens):
        key, bench, ex = items[idx]
        think, final = split_transfer_output(g.visible)
        ttok = eng.count(think)
        pred, ok = score(bench, ex, final)
        comp = complies(ins, think, ttok)
        ratio = ttok / max(1, dtok)
        rows.append({"source": "rewrite", "bench": key, "item": ex.id, "split": "train",
                     "instruction": ins.to_dict(), "families": ins.families, "train_prompt": train_prompt,
                     "think": think, "answer": final, "think_tokens": ttok, "output_tokens": g.output_tokens,
                     "truncated": g.truncated, "pred": pred, "gold": ex.answer, "correct": ok, "comply": comp,
                     "ratio": round(ratio, 3),
                     "keep": bool(ok and comp["all"] and not g.truncated and think.strip()
                                  and ratio >= args.min_ratio)})
    print(f"[H-029] rewrite: {len(jobs)} samples ({time.time() - t0:.0f}s)", flush=True)

    out = HERE / "data" / f"traces-{args.tag}.jsonl.gz"
    write_jsonl_gz(out, rows)
    summ = summarize(rows)
    kept = summ["by_source"].get("rewrite", {}).get("kept", 0)
    summ.update({"tag": args.tag, "n_items": len(items), "mock": args.mock, "seconds": round(time.time() - t0),
                 "min_ratio": args.min_ratio, "min_kept": args.min_kept, "stop_rule_passed": kept >= args.min_kept})
    (HERE / "data" / f"traces-{args.tag}.summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ["by_source"], indent=1))
    return 0


def summarize(rows: list[dict]) -> dict:
    by_src, by_fam = defaultdict(list), defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
        for f in r["families"]:
            by_fam[f].append(r)

    def stats(rs):
        rat = [r["ratio"] for r in rs]
        return {"n": len(rs), "acc": round(sum(r["correct"] for r in rs) / len(rs), 3),
                "comply": round(sum(r["comply"]["all"] for r in rs) / len(rs), 3),
                "median_ratio": round(statistics.median(rat), 3), "kept": sum(r["keep"] for r in rs)}
    return {"by_source": {k: stats(v) for k, v in by_src.items()},
            "by_family": {k: stats(v) for k, v in sorted(by_fam.items())}}


if __name__ == "__main__":
    raise SystemExit(main())
