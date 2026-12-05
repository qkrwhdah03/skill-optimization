"""H-027 step 3: held-out adherence gate, base vs base+LoRA, on VAL items.

Per item (seeded sample, ``--per-bench`` per benchmark), identical prompts for both models:

* ``cot``       no instruction (accuracy and default <think> length vs base cot)
* ``heldout``   ``--k-heldout`` instructions from the HELD-OUT families (types never seen in training)
* ``unseen_n``  one length rule of a TRAIN type with a HELD-OUT budget value (+ optionally a train format)
* ``seen``      one train-pool instruction with train budgets (in-distribution reference)

Metrics per model x condition (bootstrap 95% CIs over items): all-rules compliance, per-family compliance,
Spearman(requested budget, measured length) per length family, median measured/requested, mean think tokens,
accuracy. Writes experiments/H-027/evals/adherence-<tag>[-b<block>]-<stamp>.json and the per-item rows (.jsonl.gz).

    python experiments/H-027/eval_adherence.py --lora experiments/H-027/lora/v1 --tag v1 [--per-bench 20] [--mock]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import defaultdict
from pathlib import Path

from common import BENCHES, HERE, ROOT, Engine, build_prompt, load_items, score, sha256_file, write_jsonl_gz
from instructions import (HELDOUT_BUDGETS, HELDOUT_FAMILIES, LENGTH_FAMILIES, TRAIN_BUDGETS, TRAIN_FAMILIES,
                          Instruction, complies, make_rule, measured_length, sample_instruction)


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def boot(rows, stat, n=1000, seed=0):
    """Point estimate + 95% CI, resampling items (rows grouped by item)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["bench"], r["item"])].append(r)
    keys = list(groups)
    if not keys:
        return None
    point = stat(rows)
    if point is None:
        return None
    rng, vals = random.Random(seed), []
    for _ in range(n):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in groups[k]]
        v = stat(sample)
        if v is not None:
            vals.append(v)
    vals.sort()
    lo, hi = (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (None, None)
    return {"est": round(point, 4), "lo": None if lo is None else round(lo, 4), "hi": None if hi is None else round(hi, 4)}


def mean_of(key):
    return lambda rs: statistics.fmean(float(r[key]) for r in rs) if rs else None


def metrics(rows: list[dict]) -> dict:
    out = {"n": len(rows), "accuracy": boot(rows, mean_of("correct")),
           "think_tokens": boot(rows, mean_of("think_tokens")),
           "comply_all": boot(rows, lambda rs: statistics.fmean(r["comply"]["all"] for r in rs) if rs else None)}
    fams = sorted({f for r in rows for f in r["families"]})
    out["by_family"] = {}
    for f in fams:
        fr = [r for r in rows if f in r["families"]]
        m = {"n": len(fr), "comply": boot(fr, lambda rs, f=f: statistics.fmean(r["comply"][f] for r in rs))}
        if f in LENGTH_FAMILIES:
            def sp(rs, f=f):
                pts = [(r["budget"][f], r["measured"][f]) for r in rs]
                return spearman([p[0] for p in pts], [p[1] for p in pts])
            m["spearman"] = boot(fr, sp)
            m["median_ratio"] = round(statistics.median(r["measured"][f] / r["budget"][f] for r in fr), 3)
            m["by_budget"] = {str(b): round(statistics.median(r["measured"][f] for r in fr if r["budget"][f] == b), 1)
                              for b in sorted({r["budget"][f] for r in fr})}
        out["by_family"][f] = m
    return out


def generate_seeds(eng, prompts, grp, max_tokens, use_lora):
    """One vLLM call for len(grp) decoding seeds x prompts (per-request SamplingParams)."""
    from vllm import SamplingParams
    from thoughtform.llm.thinking import render_chat_prompt, split_thinking
    from common import Gen
    g = eng.p["generation"]
    rendered = [render_chat_prompt(eng.tok, p, True) for p in prompts]
    reqs, sps = [], []
    for _, s in grp:
        for r in rendered:
            reqs.append(r)
            sps.append(SamplingParams(temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"],
                                      max_tokens=max_tokens, seed=s))
    kw = {}
    if use_lora:
        from vllm.lora.request import LoRARequest
        kw["lora_request"] = LoRARequest("adherence", 1, str(eng.lora))
    outs = eng.llm.generate(reqs, sps, use_tqdm=True, **kw)
    res, n = {}, len(prompts)
    for k, (name, _) in enumerate(grp):
        lst = []
        for o in outs[k * n:(k + 1) * n]:
            c = o.outputs[0]
            think, vis = split_thinking(c.text)
            lst.append(Gen(think, vis, eng.count(think), len(c.token_ids or []), c.finish_reason == "length"))
        res[name] = lst
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default="experiments/H-027/lora/v1")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--per-bench", type=int, default=20)
    ap.add_argument("--k-heldout", type=int, default=2)
    ap.add_argument("--benchmarks", default=",".join(BENCHES))
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block", type=int, default=int(os.environ.get("AUTORESEARCH_BLOCK", 0)) or None)
    ap.add_argument("--no-base", action="store_true", help="evaluate only the LoRA model")
    ap.add_argument("--base-only", action="store_true", help="evaluate only the base model (H-034)")
    ap.add_argument("--gen-seeds", default=None,
                    help="H-034: comma-separated DECODING seeds; items/instructions stay on --seed (default: --seed)")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    lora = (ROOT / args.lora) if not Path(args.lora).is_absolute() else Path(args.lora)
    rng = random.Random(args.seed + 1)
    items = load_items("val", tuple(args.benchmarks.split(",")), args.per_bench, args.seed)
    jobs = []  # (condition, item_idx, Instruction|None)
    length_train = [f for f in TRAIN_FAMILIES if f in LENGTH_FAMILIES]
    formats_train = [f for f in TRAIN_FAMILIES if f not in LENGTH_FAMILIES]
    for idx in range(len(items)):
        jobs.append(("cot", idx, None))
        for _ in range(args.k_heldout):
            jobs.append(("heldout", idx, sample_instruction(rng, HELDOUT_FAMILIES, HELDOUT_BUDGETS, combo_p=0.3)))
        fam = rng.choice(length_train)
        rules = [make_rule(fam, rng, HELDOUT_BUDGETS)]
        if rng.random() < 0.4:
            f2 = rng.choice([f for f in formats_train if not (fam == "step_words" and f == "draft")])
            rules.append(make_rule(f2, rng, TRAIN_BUDGETS))
        jobs.append(("unseen_n", idx, Instruction(rules)))
        jobs.append(("seen", idx, sample_instruction(rng, TRAIN_FAMILIES, TRAIN_BUDGETS)))
    prompts = []
    for cond, idx, ins in jobs:
        key, bench, ex = items[idx]
        prompts.append(build_prompt(bench, ex, "" if ins is None else ins.text("native", random.Random(len(prompts)))))

    eng = Engine(lora=None if (args.mock or args.base_only) else str(lora), mock=args.mock)
    gseeds = [int(x) for x in args.gen_seeds.split(",")] if args.gen_seeds else [args.seed]
    models = [(f"{m}-g{gs}" if args.gen_seeds else m, use, gs)
              for gs in gseeds for m, use in (([] if args.no_base else [("base", False)])
                                              + ([] if args.base_only else [("lora", True)]))]
    rows, t0 = [], time.time()
    all_gens = {}
    for use_lora in sorted({u for _, u, _ in models}):
        grp = [(n, s) for n, u, s in models if u == use_lora]
        if args.mock or len(grp) == 1:
            for n, s in grp:
                all_gens[n] = eng.generate(prompts, thinking=True, max_tokens=args.max_tokens,
                                           use_lora=use_lora and not args.mock, seed=s)
        else:  # H-034: all decoding seeds in ONE vLLM batch, so the long-generation tail is paid once
            all_gens.update(generate_seeds(eng, prompts, grp, args.max_tokens, use_lora))
    for name, use_lora, gseed in models:
        gens = all_gens[name]
        for (cond, idx, ins), pr, g in zip(jobs, prompts, gens):
            key, bench, ex = items[idx]
            pred, ok = score(bench, ex, g.visible)
            comp = complies(ins, g.think, g.think_tokens) if ins else {"all": True}
            fams = ins.families if ins else []
            rows.append({"model": name, "condition": cond, "bench": key, "item": ex.id, "families": fams,
                         "instruction": ins.to_dict() if ins else None, "prompt": pr,
                         "budget": {r.family: r.n for r in ins.rules if r.n is not None} if ins else {},
                         "measured": {f: measured_length(f, g.think, g.think_tokens) for f in fams
                                      if f in LENGTH_FAMILIES},
                         "think": g.think, "answer": g.visible, "think_tokens": g.think_tokens,
                         "output_tokens": g.output_tokens, "truncated": g.truncated, "pred": pred,
                         "gold": ex.answer, "correct": ok, "comply": comp})
        print(f"[H-027] {name}: {len(gens)} generations ({time.time() - t0:.0f}s)", flush=True)

    summary = {"tag": args.tag, "block": args.block, "split": "val", "per_bench": args.per_bench,
               "n_items": len(items), "lora": str(args.lora), "mock": args.mock,
               "adapter_sha256": None if args.mock or not (lora / "adapter_model.safetensors").exists()
               else sha256_file(lora / "adapter_model.safetensors"), "results": {}}
    for name, _, _ in models:
        summary["results"][name] = {c: metrics([r for r in rows if r["model"] == name and r["condition"] == c])
                                    for c in ("cot", "heldout", "unseen_n", "seen")}
        summary["results"][name]["cot_by_bench"] = {
            b: round(statistics.fmean(r["correct"] for r in rows if r["model"] == name and r["condition"] == "cot"
                                      and r["bench"] == b), 3) for b in sorted({r["bench"] for r in rows})}
    summary["seconds"] = round(time.time() - t0)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    stem = f"adherence-{args.tag}" + (f"-b{args.block}" if args.block else "") + f"-{stamp}"
    out = HERE / "evals"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_jsonl_gz(out / f"{stem}.items.jsonl.gz", rows)
    for name in summary["results"]:
        r = summary["results"][name]
        print(f"[H-027] {name}: cot acc {r['cot']['accuracy']} | heldout comply {r['heldout']['comply_all']} | "
              f"unseen_n comply {r['unseen_n']['comply_all']} | seen comply {r['seen']['comply_all']}")
    print(f"[H-027] wrote {out / stem}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
