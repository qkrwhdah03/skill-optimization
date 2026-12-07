"""H-034 v5: compliant traces for the families Qwen3-4B cannot follow on its own, built by construction.

v4 (#104) showed that asking in non-thinking mode does not help: 50% of replies ignore the REASONING/FINAL layout and
hard families comply ~5% (equations 4%, draft 5%, step_words 6%). Two constructive sources instead:

1. ``budget`` (total_tokens / total_words, optionally combined with a format family): budget forcing. The <think>
   block (prefilled with the format opener if any) is generated with max_tokens = the budget and stop="</think>";
   if it hits the cap it is cut at the last line break, closed, and the model writes the visible answer. Compliant
   by construction (checked anyway); kept when the answer is correct.
2. ``reject`` (draft, equations, step_words, symbolic): non-thinking rejection sampling, --k-reject samples per item
   (outputs are ~50-200 tokens, so this is cheap); kept when compliant, parsed and correct.
The SFT prompt is always the unchanged eval prompt with the instruction (context distillation). Train items only.

    python experiments/H-034/sample_v5.py --tag v5 [--per-bench 120 --k-budget 2 --k-reject 8 --seed 3]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BENCHES, Engine, Gen, build_prompt, load_items, score, write_jsonl_gz  # noqa: E402
from instructions import TRAIN_BUDGETS, TRAIN_FAMILIES, complies, sample_instruction  # noqa: E402
from sample_v3 import _row, opener_for  # noqa: E402
from sample_v4 import SUFFIX, split_reply  # noqa: E402

REJECT = ("draft", "equations", "step_words", "symbolic")
BUDGET = ("total_tokens", "total_words")
NO_COMBO = ("draft", "step_words", "lang_fr", "lang_es")  # keep budget traces in English, without line limits


def budget_cap(ins) -> int:
    for r in ins.rules:
        if r.family == "total_tokens":
            return int(r.n)
        if r.family == "total_words":
            return int(r.n * 1.25)
    raise ValueError("no budget rule")


def cut(text: str) -> str:
    """Cut a capped think at its last line break (or sentence end) so it ends on a complete step."""
    t = text.rstrip()
    i = t.rfind("\n")
    if i < len(t) * 0.5:
        i = max(t.rfind(". "), t.rfind(".\n"))
        i = i + 1 if i >= len(t) * 0.5 else len(t)
    return t[:i].rstrip()


def budget_forced(eng: Engine, prompts: list[str], openers: list[str], caps: list[int], seed: int) -> list[Gen]:
    from vllm import SamplingParams
    from thoughtform.llm.thinking import render_chat_prompt
    gp = eng.p["generation"]
    base = dict(temperature=gp["temperature"], top_p=gp["top_p"], top_k=gp["top_k"], seed=seed)
    heads = [render_chat_prompt(eng.tok, p, True) + "<think>\n" + o for p, o in zip(prompts, openers)]
    sps = [SamplingParams(max_tokens=max(8, c - eng.count(o)), stop=["</think>"], **base) for c, o in zip(caps, openers)]
    p1 = eng.llm.generate(heads, sps, use_tqdm=True)
    thinks, capped = [], []
    for o, out in zip(openers, p1):
        c = out.outputs[0]
        hit = c.finish_reason == "length"
        thinks.append((o + (cut(c.text) if hit else c.text)).strip())
        capped.append(hit)
    tails = [h[: -len(o)] if o else h for h, o in zip(heads, openers)]
    p2 = eng.llm.generate([t + th + "\n</think>\n\n" for t, th in zip(tails, thinks)],
                          SamplingParams(max_tokens=1024, **base), use_tqdm=True)
    res = []
    for th, hit, out in zip(thinks, capped, p2):
        c = out.outputs[0]
        res.append(Gen(th, c.text.strip(), eng.count(th), eng.count(th) + len(c.token_ids or []),
                       c.finish_reason == "length"))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v5")
    ap.add_argument("--per-bench", type=int, default=120)
    ap.add_argument("--k-budget", type=int, default=2)
    ap.add_argument("--k-reject", type=int, default=8)
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    items = load_items("train", tuple(a.benchmarks.split(",")), a.per_bench, a.seed)
    print(f"[H-034 v5] {len(items)} train items", flush=True)
    eng = Engine()
    t0 = time.time()
    rows = []

    # 1) budget forcing
    pool = tuple(f for f in TRAIN_FAMILIES if f not in NO_COMBO)
    jobs = []
    for idx, (key, bench, ex) in enumerate(items):
        for _ in range(a.k_budget):
            ins = sample_instruction(rng, pool, TRAIN_BUDGETS, max_rules=2, combo_p=0.35,
                                     must_include=(rng.choice(BUDGET),))
            jobs.append((idx, ins, build_prompt(bench, ex, ins.text("native", rng)), opener_for(ins, rng)))
    gens = budget_forced(eng, [j[2] for j in jobs], [j[3] for j in jobs], [budget_cap(j[1]) for j in jobs], a.seed)
    for (idx, ins, pr, op), g in zip(jobs, gens):
        key, bench, ex = items[idx]
        pred, ok = score(bench, ex, g.visible)
        comp = complies(ins, g.think, g.think_tokens)
        keep = bool(ok and comp["all"] and g.think and not g.truncated)
        rows.append(_row("budget", key, ex, ins, pr, g, pred, ok, comp, keep, None, opener=op))
    print(f"[H-034 v5] budget: {len(gens)} done ({time.time() - t0:.0f}s)", flush=True)

    # 2) non-thinking rejection sampling for line-format families
    jobs = []
    for idx, (key, bench, ex) in enumerate(items):
        for _ in range(a.k_reject):
            ins = sample_instruction(rng, TRAIN_FAMILIES, TRAIN_BUDGETS, max_rules=2, combo_p=0.2,
                                     must_include=(rng.choice(REJECT),))
            jobs.append((idx, ins, build_prompt(bench, ex, ins.text("native", rng))))
    gens = eng.generate([p + SUFFIX for _, _, p in jobs], thinking=False, max_tokens=2048, seed=a.seed)
    for (idx, ins, pr), g in zip(jobs, gens):
        key, bench, ex = items[idx]
        sp = split_reply(g.visible)
        reasoning, final = sp if sp else ("", g.visible)
        pred, ok = score(bench, ex, final)
        toks = eng.count(reasoning)
        comp = complies(ins, reasoning, toks) if reasoning else {f: False for f in ins.families} | {"all": False}
        keep = bool(sp and ok and comp["all"] and not g.truncated)
        rows.append(_row("reject", key, ex, ins, pr, Gen(reasoning, final, toks, g.output_tokens, g.truncated),
                         pred, ok, comp, keep, None))
    print(f"[H-034 v5] reject: {len(gens)} done ({time.time() - t0:.0f}s)", flush=True)

    out = HERE / "data" / f"traces-{a.tag}.jsonl.gz"
    write_jsonl_gz(out, rows)
    summ = {"tag": a.tag, "n_items": len(items), "seconds": round(time.time() - t0), "by_source": {}, "by_family": {},
            "format_only": {"kept": sum(r["keep"] for r in rows)}, "stop_rule": {"passed": True}}
    for s in ("budget", "reject"):
        rs = [r for r in rows if r["source"] == s]
        summ["by_source"][s] = {"n": len(rs), "parsed": sum(bool(r["think"]) for r in rs),
                                "acc": round(statistics.fmean(r["correct"] for r in rs), 3),
                                "comply": round(statistics.fmean(r["comply"]["all"] for r in rs), 3),
                                "kept": sum(r["keep"] for r in rs)}
    for f in sorted({f for r in rows for f in r["families"]}):
        rs = [r for r in rows if f in r["families"]]
        summ["by_family"][f] = {"n": len(rs), "comply": round(statistics.fmean(bool(r["comply"].get(f)) for r in rs), 3),
                                "kept": sum(r["keep"] for r in rs),
                                "med_think": statistics.median([r["think_tokens"] for r in rs if r["keep"]] or [0])}
    (HERE / "data" / f"traces-{a.tag}.summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
