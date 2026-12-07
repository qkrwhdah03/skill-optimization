"""H-033 #96: extra no-think samples for the self-consistency gate. Skill nothink-plain on VAL 9x20 (same items as
the #61 proxy run: item seed 0, limit 20), canonical preset, 8192 cap, generation seeds 1 and 2 (seed 0 is #61).
Checkpointed: each finished seed is pushed to autoresearch/partial/block-<N> and skipped on restart."""
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ckpt  # noqa: E402

NINE = ("gsm8k", "bbh", "math500", "bbeh", "musr", "folio", "lsat_ar", "strategyqa", "mmlu_pro")
cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
cfg["benchmarks"] = {k: v for k, v in cfg["benchmarks"].items() if k in NINE}
# next to configs/config.yaml so configs/models/ presets resolve (as eval.py does); .yml never matches *.yaml
CFG = Path("configs/.H-033-nt-9.yml")
CFG.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
KEEP = ["runs/autoresearch"]
ckpt.restore(KEEP)

for gs in (1, 2):
    if any(Path("runs/autoresearch").glob(f"*_H-033-nt-g{gs}_eval/results/val/mmlu_pro/nothink-plain.jsonl")):
        print(f"[H-033] seed {gs} already done, skipping", flush=True)
        continue
    subprocess.run([sys.executable, "run.py", "--config", CFG.as_posix(), "--eval-only", "--split", "val", "--limit", "20",
                    "--skills", "experiments/H-033/skills/nothink-plain.json", "--set", "seed=0",
                    "--set", "llm.target.preset=qwen3-4b-fp16-vllm", "--set", "llm.target.generation.max_tokens=8192",
                    "--set", f"llm.target.generation.seed={gs}", "--set", "run.root=runs/autoresearch",
                    "--set", f"run.name=H-033-nt-g{gs}"], check=True)
    ckpt.push(KEEP, f"H-033 nt seed {gs}")
