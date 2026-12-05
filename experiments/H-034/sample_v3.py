"""H-034 step 1: adherence traces v3 on TRAIN only, length-preserving by construction.

Three fixes over H-027 v1 (whose LoRA learned "comply = think less"):
1. Format traces are sampled in THINKING mode (not thinking-off transfer capped at 2048 tokens): the instruction is
   in the prompt and the <think> block is prefilled with a short format opener (e.g. "- ", "1. ", a table header, a
   French/Spanish first word), so the model continues in that format at its own natural length. The training
   example keeps the prompt with the instruction and the full think (opener included): context distillation.
2. Format-only instructions are kept only if think length >= --min-ratio x the same item's cot think length;
   length instructions (budgets) are kept when they comply (shortening is then what was asked).
3. Benchmarks are balanced (--per-bench items each) and every item gets --k-cot plain cot traces (the default-
   behaviour anchor, all lengths up to --max-tokens), so hard, long benchmarks are represented.

    python experiments/H-034/sample_v3.py --tag v3 [--per-bench 60 --k-inst 3 --k-cot 2] [--mock --per-bench 3]
Writes experiments/H-034/data/traces-<tag>.jsonl.gz (+ .summary.json); rows use the H-027 schema (train_lora.py).
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BENCHES, Gen, build_prompt, load_items, score, write_jsonl_gz  # noqa: E402
from common import Engine  # noqa: E402
from instructions import (LENGTH_FAMILIES, TRAIN_BUDGETS, TRAIN_FAMILIES, complies,  # noqa: E402
                          sample_instruction)

# think-block openers that put the model into the requested format; no opener = rely on the instruction alone
OPENERS = {
    "bullets": ["- "],
    "numbered": ["1. ", "Step 1: "],
    "table": ["| step | work |\n|---|---|\n| 1 | "],
    "equations": ["Let me write each step as an equation.\n"],
    "symbolic": ["Using symbols (→, ∧, ∴):\n"],
    "lang_fr": ["D'accord, ", "Bon, "],
    "lang_es": ["Bien, ", "Vale, "],
}
FORMAT_ONLY = tuple(f for f in TRAIN_FAMILIES if f not in LENGTH_FAMILIES and f != "draft")


def opener_for(ins, rng: random.Random) -> str:
    for f in ins.families:
        if f in OPENERS:
            return rng.choice(OPENERS[f])
    return ""


def generate_prefilled(eng: Engine, prompts: list[str], openers: list[str], max_tokens: int, seed: int) -> list[Gen]:
    """Thinking-mode generation with the <think> block prefilled by ``opener``; returned think includes it."""
    if eng.mock:
        return [Gen(o + g.think, g.visible, g.think_tokens, g.output_tokens, g.truncated)
                for o, g in zip(openers, eng.generate(prompts, thinking=True, max_tokens=max_tokens, seed=seed))]
    from vllm import SamplingParams
    from thoughtform.llm.thinking import render_chat_prompt, split_thinking
    gp = eng.p["generation"]
    sp = SamplingParams(temperature=gp["temperature"], top_p=gp["top_p"], top_k=gp["top_k"], max_tokens=max_tokens,
                        seed=seed)
    rendered = [render_chat_prompt(eng.tok, p, True) + "<think>\n" + o for p, o in zip(prompts, openers)]
    outs = eng.llm.generate(rendered, sp, use_tqdm=True)
    res = []
    for o, out in zip(openers, outs):
        c = out.outputs[0]
        think, vis = split_thinking("<think>\n" + o + c.text)
        res.append(Gen(think, vis, eng.count(think), len(c.token_ids or []), c.finish_reason == "length"))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--per-bench", type=int, default=60)
    ap.add_argument("--k-inst", type=int, default=3)
    ap.add_argument("--k-cot", type=int, default=2)
    ap.add_argument("--format-p", type=float, default=0.7, help="share of instructions that are format-only")
    ap.add_argument("--min-ratio", type=float, default=0.7)
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    items = load_items("train", tuple(args.benchmarks.split(",")), args.per_bench, args.seed)
    print(f"[H-034] {len(items)} train items", flush=True)
    eng = Engine(mock=args.mock)
    t0 = time.time()

    # 1) plain cot anchor + reference length per item
    cot_jobs = [(idx, build_prompt(b, ex, "")) for idx, (_, b, ex) in enumerate(items) for _ in range(args.k_cot)]
    gens = eng.generate([p for _, p in cot_jobs], thinking=True, max_tokens=args.max_tokens, seed=args.seed)
    rows, ref = [], defaultdict(list)
    for (idx, pr), g in zip(cot_jobs, gens):
        key, bench, ex = items[idx]
        pred, ok = score(bench, ex, g.visible)
        keep = bool(ok and not g.truncated and g.think.strip())
        if keep:
            ref[idx].append(g.think_tokens)
        rows.append(_row("cot", key, ex, None, pr, g, pred, ok, {"all": True}, keep, None))
    print(f"[H-034] cot: {len(gens)} done ({time.time() - t0:.0f}s)", flush=True)
    bench_med = {}
    for idx, (key, _, _) in enumerate(items):
        bench_med.setdefault(key, []).extend(ref[idx])
    bench_med = {k: statistics.median(v) if v else None for k, v in bench_med.items()}

    # 2) instructed, prefilled thinking traces
    jobs = []
    for idx, (key, bench, ex) in enumerate(items):
        for _ in range(args.k_inst):
            if rng.random() < args.format_p:
                ins = sample_instruction(rng, FORMAT_ONLY, TRAIN_BUDGETS, max_rules=2, combo_p=0.3)
            else:
                ins = sample_instruction(rng, TRAIN_FAMILIES, TRAIN_BUDGETS)
            jobs.append((idx, ins, build_prompt(bench, ex, ins.text("native", rng)), opener_for(ins, rng)))
    gens = generate_prefilled(eng, [j[2] for j in jobs], [j[3] for j in jobs], args.max_tokens, args.seed)
    for (idx, ins, pr, op), g in zip(jobs, gens):
        key, bench, ex = items[idx]
        pred, ok = score(bench, ex, g.visible)
        comp = complies(ins, g.think, g.think_tokens)
        length_rule = any(f in LENGTH_FAMILIES or f == "draft" for f in ins.families)
        base = statistics.median(ref[idx]) if ref[idx] else bench_med.get(key)
        ratio = (g.think_tokens / base) if base else None
        keep = bool(ok and comp["all"] and not g.truncated and g.think.strip()
                    and (length_rule or (ratio is not None and ratio >= args.min_ratio)))
        rows.append(_row("prefill", key, ex, ins, pr, g, pred, ok, comp, keep, ratio, opener=op))
    print(f"[H-034] prefill: {len(gens)} done ({time.time() - t0:.0f}s)", flush=True)

    out = HERE / "data" / f"traces-{args.tag}.jsonl.gz"
    write_jsonl_gz(out, rows)
    summ = summarize(rows)
    summ.update({"tag": args.tag, "n_items": len(items), "mock": args.mock, "seconds": round(time.time() - t0),
                 "min_ratio": args.min_ratio, "per_bench": args.per_bench})
    (HERE / "data" / f"traces-{args.tag}.summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


def _row(src, key, ex, ins, pr, g, pred, ok, comp, keep, ratio, opener=""):
    return {"source": src, "bench": key, "item": ex.id, "split": "train",
            "instruction": None if ins is None else ins.to_dict(), "families": [] if ins is None else ins.families,
            "train_prompt": pr, "opener": opener, "think": g.think, "answer": g.visible,
            "think_tokens": g.think_tokens, "output_tokens": g.output_tokens, "truncated": g.truncated,
            "pred": pred, "gold": ex.answer, "correct": ok, "comply": comp, "ratio": ratio, "keep": keep}


def summarize(rows: list[dict]) -> dict:
    def agg(rs):
        rat = [r["ratio"] for r in rs if r["ratio"] is not None]
        return {"n": len(rs), "acc": round(statistics.fmean(r["correct"] for r in rs), 3) if rs else None,
                "comply": round(statistics.fmean(r["comply"]["all"] for r in rs), 3) if rs else None,
                "median_ratio": round(statistics.median(rat), 3) if rat else None, "kept": sum(r["keep"] for r in rs)}
    out = {"by_source": {s: agg([r for r in rows if r["source"] == s]) for s in ("cot", "prefill")},
           "by_family": {}, "by_bench": {}}
    pre = [r for r in rows if r["source"] == "prefill"]
    for f in sorted({f for r in pre for f in r["families"]}):
        out["by_family"][f] = agg([r for r in pre if f in r["families"]])
    for b in sorted({r["bench"] for r in rows}):
        out["by_bench"][b] = {"cot_kept": sum(r["keep"] for r in rows if r["bench"] == b and r["source"] == "cot"),
                              "prefill_kept": sum(r["keep"] for r in pre if r["bench"] == b)}
    fmt = [r for r in pre if not any(f in LENGTH_FAMILIES or f == "draft" for f in r["families"])]
    out["format_only"] = agg(fmt)
    out["stop_rule"] = {"format_only_kept_min": 600, "passed": out["format_only"]["kept"] >= 600}
    return out


if __name__ == "__main__":
    raise SystemExit(main())
