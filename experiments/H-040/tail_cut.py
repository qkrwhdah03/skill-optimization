"""H-040 #126: how much accuracy does answering at a cut point recover on runaway thinking? (base Qwen3-4B, no training)

Input: the base-model cot traces of the val20 plug-in evals (#106 seed 0, #112 seed 1; 180 items each, committed in
data/). For every trace whose think reaches N tokens (N = 2048, 4096, 6144), the think is cut to its first N tokens,
then at the last line break (sample_v5.cut), closed with </think>, and the visible answer is generated (prefill, same
preset and sampling, seed = the run's seed, max 1024 answer tokens). Graded with the benchmark's own extractor/scorer.

Policy pi_N: traces shorter than N keep their original output and grade; longer ones get the cut think + new answer.
  C(pi_N) = mean over benchmarks of (tokens under pi_N / cot tokens), A(pi_N) = macro accuracy.
Output: experiments/H-040/tail-cut-b126.json (+ per-item .items.jsonl.gz).

    python experiments/H-040/tail_cut.py
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "H-034"))
import common  # noqa: E402  (H-034 helpers: protected prompt rendering, scoring, vLLM engine; read-only reuse)
from sample_v5 import cut  # noqa: E402

CUTS = (2048, 4096, 6144)
RUNS = {"s0": 0, "s1": 1}


def load_runs() -> dict:
    return {tag: [json.loads(line) for line in gzip.open(HERE / "data" / f"base-cot-val20-{tag}.jsonl.gz", "rt")]
            for tag in RUNS}


def macro(rows: list[dict], key_c: str, key_t: str, cot_t: dict) -> tuple[float, float]:
    by = defaultdict(list)
    for r in rows:
        by[r["bench"]].append(r)
    acc = sum(sum(r[key_c] for r in v) / len(v) for v in by.values()) / len(by)
    cost = sum(sum(r[key_t] for r in v) / len(v) / cot_t[b] for b, v in by.items()) / len(by)
    return acc, cost


def main() -> int:
    runs = load_runs()
    items = {(b, ex.id): (bench, ex) for b, bench, ex in common.load_items("val")}
    eng = common.Engine()
    from vllm import SamplingParams
    out_rows, summary = [], {"block": 126, "cuts": list(CUTS), "runs": {}}
    for tag, rows in runs.items():
        seed = RUNS[tag]
        g = eng.p["generation"]
        sp = SamplingParams(temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"], max_tokens=1024, seed=seed)
        cot_t = defaultdict(int)
        for r in rows:
            cot_t[r["bench"]] += r["output_tokens"]
        for b in cot_t:
            cot_t[b] /= sum(1 for r in rows if r["bench"] == b)
        res = {"cot": dict(zip(("acc", "norm_cost"), macro(rows, "correct", "output_tokens", cot_t)))}
        for n in CUTS:
            long_rows = [r for r in rows if (r["reasoning_tokens"] or 0) >= n]
            prompts, thinks = [], []
            for r in long_rows:
                bench, ex = items[(r["bench"], r["id"])]
                ids = eng.tok.encode(r["reasoning_text"], add_special_tokens=False)[:n]
                th = cut(eng.tok.decode(ids))
                thinks.append(th)
                head = common.render_chat_prompt(eng.tok, common.build_prompt(bench, ex, "Let's think step by step."),
                                                 True)
                prompts.append(head + "<think>\n" + th + "\n</think>\n\n")
            outs = eng.llm.generate(prompts, sp, use_tqdm=True) if prompts else []
            new = {}
            for r, th, o in zip(long_rows, thinks, outs):
                bench, ex = items[(r["bench"], r["id"])]
                c = o.outputs[0]
                pred, ok = common.score(bench, ex, c.text)
                tok = eng.count(th) + len(c.token_ids or [])
                new[r["id"]] = (ok, tok)
                out_rows.append({"run": tag, "cut": n, "bench": r["bench"], "id": r["id"], "orig_correct": r["correct"],
                                 "orig_tokens": r["output_tokens"], "orig_truncated": r["truncated"], "correct": ok,
                                 "tokens": tok, "pred": pred, "answer": c.text[-400:]})
            pol = [{**r, "pc": new[r["id"]][0] if r["id"] in new else r["correct"],
                    "pt": new[r["id"]][1] if r["id"] in new else r["output_tokens"]} for r in rows]
            acc, cost = macro(pol, "pc", "pt", cot_t)
            tr = [r for r in long_rows if r["truncated"]]
            res[f"cut{n}"] = {"acc": round(acc, 4), "norm_cost": round(cost, 4), "n_cut": len(long_rows),
                              "orig_acc_cut_items": round(sum(r["correct"] for r in long_rows) / max(1, len(long_rows)), 4),
                              "new_acc_cut_items": round(sum(new[r["id"]][0] for r in long_rows) / max(1, len(long_rows)), 4),
                              "n_truncated": len(tr),
                              "new_acc_truncated": round(sum(new[r["id"]][0] for r in tr) / max(1, len(tr)), 4)}
            print(f"[H-040] {tag} cut {n}: {res[f'cut{n}']}", flush=True)
        summary["runs"][tag] = res
    (HERE / "tail-cut-b126.json").write_text(json.dumps(summary, indent=1))
    with gzip.open(HERE / "tail-cut-b126.items.jsonl.gz", "wt") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
