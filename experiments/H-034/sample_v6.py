"""H-034 v6: representation traces at natural length (format = reasoning medium, not a brevity cue).

v5 (#104/#108) follows formats but couples every format with extreme brevity (format think 0.09-0.5x the item's cot,
-4 to -15 pp paired accuracy): its format traces were the naturally short ones (prefill median 0.35x cot, the length
filter was dropped). For representation search (rep_pareto) the model must reason *fully* in a representation.

Here the <think> block is prefilled with the format opener and generated with ``min_tokens`` = ``--min-frac`` x the
item's own cot think length, with ``</think>`` as a stop token id: vLLM masks it until min_tokens, so the model has to
keep reasoning (in the format) on hard items instead of cutting the derivation short. Then ``\\n</think>\\n\\n`` is
appended and the answer generated. Kept when compliant (same checkers), correct, not truncated, think >= ``--keep-frac``
x cot, and not degenerate (duplicate-line share < 0.3). key_value stays held out (generalisation test).

    python experiments/H-034/sample_v6.py --tag v6 [--per-bench 120 --k 4 --min-frac 0.6 --seed 5]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import BENCHES, Engine, Gen, build_prompt, load_items, score, write_jsonl_gz  # noqa: E402
from instructions import TRAIN_BUDGETS, complies, lines, sample_instruction  # noqa: E402
from sample_v3 import _row, opener_for  # noqa: E402

REP = ("equations", "symbolic", "table", "numbered", "bullets")
POOL = REP + ("lang_fr", "lang_es")  # combinable rules that do not limit length


def dup_share(text: str) -> float:
    ls = [x.strip() for x in lines(text) if x.strip()]
    return 0.0 if not ls else 1 - len(set(ls)) / len(ls)


def forced(eng: Engine, prompts: list[str], openers: list[str], mins: list[int], max_tokens: int, seed: int) -> list[Gen]:
    from vllm import SamplingParams
    from thoughtform.llm.thinking import render_chat_prompt
    gp = eng.p["generation"]
    base = dict(temperature=gp["temperature"], top_p=gp["top_p"], top_k=gp["top_k"], seed=seed)
    end = eng.tok.convert_tokens_to_ids("</think>")
    heads = [render_chat_prompt(eng.tok, p, True) + "<think>\n" + o for p, o in zip(prompts, openers)]
    sps = [SamplingParams(max_tokens=max_tokens, min_tokens=m, stop_token_ids=[end], stop=["</think>"], **base)
           for m in mins]
    p1 = eng.llm.generate(heads, sps, use_tqdm=True)
    thinks, trunc = [], []
    for o, out in zip(openers, p1):
        c = out.outputs[0]
        thinks.append((o + c.text.replace("</think>", "")).strip())
        trunc.append(c.finish_reason == "length")
    tails = [h[: -len(o)] if o else h for h, o in zip(heads, openers)]
    p2 = eng.llm.generate([t + th + "\n</think>\n\n" for t, th in zip(tails, thinks)],
                          SamplingParams(max_tokens=1024, **base), use_tqdm=True)
    res = []
    for th, tr, out in zip(thinks, trunc, p2):
        c = out.outputs[0]
        n = eng.count(th)
        res.append(Gen(th, c.text.strip(), n, n + len(c.token_ids or []), tr or c.finish_reason == "length"))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v6")
    ap.add_argument("--per-bench", type=int, default=120)
    ap.add_argument("--k", type=int, default=4, help="representation samples per item")
    ap.add_argument("--min-frac", type=float, default=0.6, help="min think tokens = this x the item's cot think")
    ap.add_argument("--keep-frac", type=float, default=0.5)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    items = load_items("train", tuple(a.benchmarks.split(",")), a.per_bench, a.seed)
    print(f"[H-034 v6] {len(items)} train items", flush=True)
    eng = Engine()
    t0 = time.time()

    # 1) cot reference length per item (rows double as anchor data)
    gens = eng.generate([build_prompt(b, ex, "") for _, b, ex in items], thinking=True, max_tokens=a.max_tokens,
                        seed=a.seed)
    rows, ref, bench_len = [], {}, defaultdict(list)
    for idx, ((key, bench, ex), g) in enumerate(zip(items, gens)):
        pred, ok = score(bench, ex, g.visible)
        keep = bool(ok and not g.truncated and g.think.strip())
        if not g.truncated:
            ref[idx] = g.think_tokens
            bench_len[key].append(g.think_tokens)
        rows.append(_row("cot", key, ex, None, build_prompt(bench, ex, ""), g, pred, ok, {"all": True}, keep, None))
    med = {k: statistics.median(v) for k, v in bench_len.items()}
    print(f"[H-034 v6] cot: {len(gens)} done ({time.time() - t0:.0f}s); median think {med}", flush=True)

    # 2) representation traces with a minimum length
    jobs = []
    for idx, (key, bench, ex) in enumerate(items):
        L = ref.get(idx, med.get(key, 1000))
        for j in range(a.k):
            fam = REP[(idx * a.k + j) % len(REP)]  # balanced over families
            ins = sample_instruction(rng, POOL, TRAIN_BUDGETS, max_rules=2, combo_p=0.2, must_include=(fam,))
            jobs.append((idx, ins, build_prompt(bench, ex, ins.text("native", rng)), opener_for(ins, rng), L))
    mins = [max(32, min(6000, int(a.min_frac * L))) for *_, L in jobs]
    gens = forced(eng, [j[2] for j in jobs], [j[3] for j in jobs], mins, a.max_tokens, a.seed)
    for (idx, ins, pr, op, L), g in zip(jobs, gens):
        key, bench, ex = items[idx]
        pred, ok = score(bench, ex, g.visible)
        comp = complies(ins, g.think, g.think_tokens)
        ratio = g.think_tokens / max(1, L)
        keep = bool(ok and comp["all"] and not g.truncated and ratio >= a.keep_frac and dup_share(g.think) < 0.3)
        rows.append(_row("repfull", key, ex, ins, pr, g, pred, ok, comp, keep, ratio, opener=op))
    print(f"[H-034 v6] repfull: {len(gens)} done ({time.time() - t0:.0f}s)", flush=True)

    write_jsonl_gz(HERE / "data" / f"traces-{a.tag}.jsonl.gz", rows)
    rep = [r for r in rows if r["source"] == "repfull"]
    summ = {"tag": a.tag, "n_items": len(items), "seconds": round(time.time() - t0), "min_frac": a.min_frac,
            "cot": {"n": len(items), "acc": round(statistics.fmean(r["correct"] for r in rows if r["source"] == "cot"), 3),
                    "median_think": med},
            "repfull": {"n": len(rep), "acc": round(statistics.fmean(r["correct"] for r in rep), 3),
                        "comply": round(statistics.fmean(r["comply"]["all"] for r in rep), 3),
                        "kept": sum(r["keep"] for r in rep),
                        "median_ratio_kept": statistics.median([r["ratio"] for r in rep if r["keep"]] or [0])},
            "by_family": {}, "kept_by_bench": dict(Counter(r["bench"] for r in rep if r["keep"])),
            "format_only": {"kept": sum(r["keep"] for r in rep)}, "stop_rule": {"passed": True}}
    for f in REP:
        rs = [r for r in rep if f in r["families"]]
        summ["by_family"][f] = {"n": len(rs), "comply": round(statistics.fmean(bool(r["comply"].get(f)) for r in rs), 3),
                                "acc": round(statistics.fmean(r["correct"] for r in rs), 3),
                                "kept": sum(r["keep"] for r in rs)}
    (HERE / "data" / f"traces-{a.tag}.summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
