"""H-031 #92: direct reseed noise. cot and gepa-i1-c0 on VAL 9x20 (same items as every 9x20 proxy: item seed 0,
limit 20), canonical preset, 8192 cap, generation seeds 1, 2, 3 (seed 0 runs already exist on the results branches)."""
import subprocess
import sys
from pathlib import Path

import yaml

NINE = ("gsm8k", "bbh", "math500", "bbeh", "musr", "folio", "lsat_ar", "strategyqa", "mmlu_pro")
cfg = yaml.safe_load(open("configs/config.yaml", encoding="utf-8"))
cfg["benchmarks"] = {k: v for k, v in cfg["benchmarks"].items() if k in NINE}
# same directory as configs/config.yaml so configs/models/ presets resolve (as eval.py does); .yml never matches *.yaml
CFG = Path("configs/.H-031-reseed-9.yml")
CFG.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

for gs in (1, 2, 3):
    subprocess.run([sys.executable, "run.py", "--config", CFG.as_posix(), "--eval-only", "--split", "val", "--limit", "20", "--skills", "cot",
                    "results/methods_4b_test_all12/skills/gepa-i1-c0.json", "--set", "seed=0",
                    "--set", "llm.target.preset=qwen3-4b-fp16-vllm", "--set", "llm.target.generation.max_tokens=8192",
                    "--set", f"llm.target.generation.seed={gs}", "--set", "run.root=runs/autoresearch",
                    "--set", f"run.name=H-031-reseed-g{gs}"], check=True)
