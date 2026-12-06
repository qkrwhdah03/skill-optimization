"""H-034 (copied from H-027 step 2; prefill source, bench-balanced 50% cot anchor, max_len 8192): build the SFT set from sampled traces and train the adherence LoRA (fp16 base, fp32 adapter).

SFT set = every kept (compliant AND correct, not truncated) instructed trace, at most ``--per-item`` per
(item, instruction-family set), plus plain cot traces making up ``--cot-frac`` of the final set. Loss on the
assistant turn only: ``<think>\\n{think}\\n</think>\\n\\n{answer}<|im_end|>`` after the chat-templated prompt
(thinking enabled, i.e. exactly what the evaluator renders).

Writes experiments/H-027/lora/<tag>/ (adapter_config.json, adapter_model.safetensors, manifest.json with the
adapter SHA-256, data stats and hyper-parameters). ``--merged-dir`` also saves base+LoRA merged weights there
(outside the repo: ~8 GB) for run.py searches.

    python experiments/H-027/train_lora.py --traces v1 --tag v1 [--rank 16 --epochs 2] [--mock]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from common import HERE, preset, read_jsonl_gz, sha256_file

NO_LENGTH_FILTER = False
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def ensure_peft():
    try:
        import peft  # noqa: F401
    except ImportError:  # install into a private dir, never into the shared environment
        target = Path(os.environ.get("H027_PYLIBS", Path.home() / ".cache" / "h027-pylibs"))
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(target),
                               "--no-deps", "peft==0.13.2", "accelerate==1.1.1"])
        sys.path.insert(0, str(target))


REP_ONLY_FROM: set = set()
RELAX_EQUATIONS = False


def build_sft(rows: list[dict], per_item: int, cot_frac: float, seed: int) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    if NO_LENGTH_FILTER:  # H-034 v3b: keep compliant + correct prefill traces whatever their length ratio
        for r in rows:
            if r["source"] == "prefill":
                r["keep"] = bool(r["correct"] and r["comply"]["all"] and not r["truncated"] and r["think"].strip())
    if RELAX_EQUATIONS:  # H-034 v6b: natural-length equation traces the strict checker rejects for connecting lines
        from instructions import equations_relaxed
        for r in rows:
            if (r["source"] == "repfull" and not r["keep"] and "equations" in r["families"] and r["correct"]
                    and not r["truncated"] and (r["ratio"] or 0) >= 0.5 and equations_relaxed(r["think"])
                    and all(v for k, v in r["comply"].items() if k not in ("equations", "all"))):
                r["keep"] = True
    inst = [r for r in rows if r["keep"] and r["source"] in ("native", "transfer", "prefill", "nothink", "budget", "reject",
                                                             "repfull", "rewrite")]
    if REP_ONLY_FROM:  # H-034 v6: representation-format examples only from the natural-length traces
        rep = {"equations", "symbolic", "table", "numbered", "bullets", "key_value"}
        inst = [r for r in inst if not (rep & set(r["families"])) or r.get("_tag") in REP_ONLY_FROM]
    rng.shuffle(inst)
    seen, chosen = Counter(), []
    for r in inst:
        k = (r["bench"], r["item"], tuple(sorted(r["families"])))
        if seen[k] < per_item:
            seen[k] += 1
            chosen.append(r)
    cot = [r for r in rows if r["keep"] and r["source"] == "cot"]
    rng.shuffle(cot)
    n_cot = min(len(cot), int(round(cot_frac * len(chosen) / max(1e-9, 1 - cot_frac))))
    # H-034: round-robin over benchmarks so long/hard benchmarks are in the default-behaviour anchor
    by_b: dict = {}
    for r in cot:
        by_b.setdefault(r["bench"], []).append(r)
    picked, i = [], 0
    while len(picked) < n_cot and any(by_b.values()):
        for b in sorted(by_b):
            if by_b[b] and len(picked) < n_cot:
                picked.append(by_b[b].pop())
    data = chosen + picked
    rng.shuffle(data)
    fam = Counter(f for r in chosen for f in r["families"])
    stats = {"n": len(data), "instructed": len(chosen), "cot": n_cot,
             "by_source": dict(Counter(r["source"] for r in data)), "by_bench": dict(Counter(r["bench"] for r in data)),
             "by_family": dict(fam)}
    return data, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", default="v3", help="tag of data/traces-<tag>.jsonl.gz")
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--per-item", type=int, default=2)
    ap.add_argument("--cot-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merged-dir", default=os.environ.get("H027_MERGED_DIR"))
    ap.add_argument("--mock", action="store_true", help="build the SFT set and stop (no GPU)")
    ap.add_argument("--no-length-filter", action="store_true")
    ap.add_argument("--rep-only-from", default="", help="trace tags allowed to supply representation-format examples")
    ap.add_argument("--relax-equations", action="store_true")
    args = ap.parse_args()
    global NO_LENGTH_FILTER, REP_ONLY_FROM, RELAX_EQUATIONS
    RELAX_EQUATIONS = args.relax_equations
    NO_LENGTH_FILTER = args.no_length_filter
    REP_ONLY_FROM = set(filter(None, args.rep_only_from.split(",")))

    rows = [r | {"_tag": tg} for tg in args.traces.split(",") for r in read_jsonl_gz(HERE / "data" / f"traces-{tg}.jsonl.gz")]
    data, stats = build_sft(rows, args.per_item, args.cot_frac, args.seed)
    print(f"[H-027] SFT set: {json.dumps(stats)}")
    out = HERE / "lora" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    if args.mock:
        (out / "sft_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
        return 0

    ensure_peft()
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, str(HERE.parents[1]))
    from thoughtform.llm.thinking import render_chat_prompt

    torch.manual_seed(args.seed)
    model_id = preset()["model"]
    tok = AutoTokenizer.from_pretrained(model_id)
    examples, dropped = [], 0
    for r in data:
        p = tok(render_chat_prompt(tok, r["train_prompt"], True), add_special_tokens=False)["input_ids"]
        a = tok(f"<think>\n{r['think'].strip()}\n</think>\n\n{r['answer'].strip()}<|im_end|>\n",
                add_special_tokens=False)["input_ids"]
        if len(p) + len(a) > args.max_len:
            dropped += 1
            continue
        examples.append((p, a))
    stats["dropped_too_long"] = dropped
    print(f"[H-027] {len(examples)} examples tokenized ({dropped} dropped > {args.max_len} tokens)")

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    for n, prm in model.named_parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_total = max(1, math.ceil(len(examples) * args.epochs / args.accum))
    warm = max(1, int(0.05 * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps_total))))
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    order, step, micro, t0, log = [], 0, 0, time.time(), []
    rng = random.Random(args.seed)
    n_micro = int(len(examples) * args.epochs)
    while len(order) < n_micro:
        idx = list(range(len(examples)))
        rng.shuffle(idx)
        order += idx
    order = order[:n_micro]
    run_loss, run_tok = 0.0, 0
    for i in order:
        p, a = examples[i]
        ids = torch.tensor([p + a], device="cuda")
        labels = torch.tensor([[-100] * len(p) + a], device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            loss = model(input_ids=ids, labels=labels).loss
        scaler.scale(loss / args.accum).backward()
        run_loss += loss.item() * len(a)
        run_tok += len(a)
        micro += 1
        if micro % args.accum == 0 or micro == len(order):
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 10 == 0 or step == steps_total:
                entry = {"step": step, "loss": round(run_loss / max(1, run_tok), 4), "lr": sched.get_last_lr()[0],
                         "secs": round(time.time() - t0)}
                log.append(entry)
                print(f"[H-027] {entry}", flush=True)
                run_loss, run_tok = 0.0, 0

    model.save_pretrained(str(out), safe_serialization=True)
    # store the adapter in fp16 (half the size; vLLM loads it in the engine dtype anyway)
    from safetensors.torch import load_file, save_file
    st = out / "adapter_model.safetensors"
    save_file({k: v.half() for k, v in load_file(str(st)).items()}, str(st))
    manifest = {"tag": args.tag, "base_model": model_id, "adapter_sha256": sha256_file(st),
                "hyper": {k: getattr(args, k) for k in ("rank", "alpha", "dropout", "lr", "epochs", "accum",
                                                         "max_len", "per_item", "cot_frac", "seed")},
                "targets": TARGETS, "traces": f"data/traces-{args.traces}.jsonl.gz", "sft": stats,
                "train_log": log, "seconds": round(time.time() - t0)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"[H-027] adapter saved to {out} sha256={manifest['adapter_sha256']}")
    if args.merged_dir:
        merged = model.merge_and_unload()
        merged.half().save_pretrained(args.merged_dir, safe_serialization=True)
        tok.save_pretrained(args.merged_dir)
        print(f"[H-027] merged model saved to {args.merged_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
