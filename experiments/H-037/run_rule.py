"""H-037 GPU step: train the rule-format LoRA (v1 recipe and size), then the #58 gate on it (LoRA only, seed 0).

    python .research/board.py run --detach <N> -- python experiments/H-037/run_rule.py
    python experiments/H-037/run_rule.py --mock      # CPU check of both steps
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def step(args: list[str]) -> None:
    cmd = [sys.executable, *args]
    print("[H-037] $", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    mock = ["--mock"] if "--mock" in sys.argv[1:] else []
    step([str(HERE / "train_lora.py"), "--traces", "rule", "--tag", "rule", "--cot-frac", "0.25",
          "--per-item", "2", "--rank", "16", "--alpha", "32", "--epochs", "2", "--lr", "1e-4",
          # v1 recipe; the copied H-034 default 8192 failed on a 24 GB TITAN (#103 first run)
          "--max-len", "4096", *mock])
    if mock:
        print("[H-037] mock: training stops after the SFT set, gate not run", flush=True)
        return 0
    step([str(HERE / "eval_adherence.py"), "--lora", "experiments/H-037/lora/rule", "--tag", "rule",
          "--no-base", "--seed", "0"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
