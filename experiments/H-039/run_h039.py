"""H-039 #125: LoRA v5, budget-phrased instructions with a per-benchmark budget chosen on train.

Stage 1 (train, seed 0, 40 items per benchmark; lsat_ar has 20, musr 30): cot + the 6 budget skills of the #108
sweep. Stage 2 (val, the 180 items of #106-#108, seeds 0-2): the same skills + direct. Selection (CPU, after the job,
experiments/H-039/analyze.py) picks per benchmark on train and scores on val, so val never chooses.
Uses experiments/H-034/search_lora.py and lora/v5 from the unmerged branch h/H-034-lora-v3.

    python experiments/H-039/run_h039.py
    python experiments/H-039/run_h039.py --val-seeds 1 2   # #141: only the routed skills, val, given seeds
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUDGET = [f"experiments/H-034/skills/{s}.json" for s in
          ("budget-256", "budget-512", "budget-1024", "budget-2048", "lines-15", "lines-40")]
BASE = [sys.executable, str(ROOT / "experiments/H-034/search_lora.py"), "--lora", "experiments/H-034/lora/v5",
        "--tag", "v5", "--mode", "eval"]


def step(args: list[str]) -> None:
    print("[H-039]", " ".join(args[1:]), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


ROUTED = ["cot", *(f"experiments/H-034/skills/{s}.json" for s in ("lines-15", "budget-256", "budget-512", "budget-1024"))]


def main() -> int:
    if "--val-seeds" in sys.argv:
        for g in sys.argv[sys.argv.index("--val-seeds") + 1:]:
            step(BASE + ["--eval-tag", f"h039-val-s{g}", "--split", "val", "--limit", "20",
                         "--skills", ",".join(ROUTED), "--set", f"llm.target.generation.seed={g}"])
        return 0
    step(BASE + ["--eval-tag", "h039-train", "--split", "train", "--limit", "40",
                 "--skills", ",".join(["cot", *BUDGET])])
    for g in (0, 1, 2):
        step(BASE + ["--eval-tag", f"h039-val-s{g}", "--split", "val", "--limit", "20",
                     "--skills", ",".join(["cot", "direct", *BUDGET]),
                     "--set", f"llm.target.generation.seed={g}"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
