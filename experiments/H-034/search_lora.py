"""H-034: run a skill search (run.py) whose target model is Qwen3-4B + the adherence LoRA, merged into fp16 weights.

The framework has no LoRA support and its LLM code is protected, so the adapter is merged (W += alpha/r B A,
fp16) into a local model directory and run.py gets ``llm.target.model=<dir>`` (and the optimizer the same dir, so
both roles share one vLLM engine, as in the H-016 base run). Search settings default to H-016 (#22: rep_pareto,
seed_mode=length, 3 candidates, 3 iterations, same train sizes), whose finding was the base model's <think> brevity
floor (~1.2k think tokens); the LoRA is meant to break it.

    python experiments/H-034/search_lora.py --lora experiments/H-034/lora/v4 --name H-034-rp-length-v4 [--base]
    (--base: same search on the plain base model, the paired control on the same GPU)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "Qwen/Qwen3-4B"
H016 = ["optimizer.name=rep_pareto", "optimizer.seed_mode=length", "optimizer.num_candidates=3",
        "llm.target.preset=qwen3-4b-fp16-vllm", "llm.optimizer.preset=qwen3-4b-fp16-vllm",
        "llm.target.generation.max_tokens=8192", "max_iterations=3", "run.root=runs/autoresearch",
        "benchmarks.gsm8k.train=20", "benchmarks.bbh.train=1", "benchmarks.math500.train=20", "benchmarks.bbeh.train=1",
        "benchmarks.musr.train=5", "benchmarks.folio.train=20", "benchmarks.lsat_ar.train=15",
        "benchmarks.strategyqa.train=20", "benchmarks.mmlu_pro.train=2"]


def merge(lora: Path, out: Path) -> Path:
    """W <- W + (alpha/r) B A for every adapted Linear, applied to the base safetensors shards (no peft needed)."""
    if (out / "config.json").exists():
        print(f"[H-034] merged model cached at {out}", flush=True)
        return out
    import json
    import shutil
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    src = Path(snapshot_download(BASE))
    cfg = json.loads((lora / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    ad = load_file(str(lora / "adapter_model.safetensors"))
    pairs = {}
    for k, v in ad.items():  # base_model.model.<name>.lora_A.weight -> <name>.weight
        name = k.replace("base_model.model.", "", 1)
        for tag in (".lora_A.weight", ".lora_B.weight"):
            if name.endswith(tag):
                pairs.setdefault(name[: -len(tag)] + ".weight", {})[tag[6]] = v
    print(f"[H-034] merging {len(pairs)} LoRA pairs (scale {scale}) into {src} -> {out}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for f in sorted(src.iterdir()):
        if f.suffix == ".safetensors":
            sd = load_file(str(f))
            for k in list(sd):
                if k in pairs:
                    w = sd[k].float() + scale * (pairs[k]["B"].float() @ pairs[k]["A"].float())
                    sd[k] = w.to(sd[k].dtype)
                    done += 1
            save_file(sd, str(out / f.name), metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy(f, out / f.name)
    if done != len(pairs):
        raise SystemExit(f"merged {done}/{len(pairs)} LoRA pairs: key mismatch")
    print(f"[H-034] merged {done} weights", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=None)
    ap.add_argument("--base", action="store_true", help="control: plain base model")
    ap.add_argument("--name", required=True)
    ap.add_argument("--merged-root", default="/tmp/h034-merged")
    ap.add_argument("--set", action="append", default=[], help="extra run.py overrides")
    a = ap.parse_args()
    sets = H016 + [f"run.name={a.name}"]
    if not a.base:
        lora = (ROOT / a.lora).resolve()
        m = merge(lora, Path(a.merged_root) / lora.name)
        sets += [f"llm.target.model={m}", f"llm.optimizer.model={m}"]
    sets += a.set
    cmd = [sys.executable, str(ROOT / "run.py")] + [x for s in sets for x in ("--set", s)]
    print("[H-034]", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
