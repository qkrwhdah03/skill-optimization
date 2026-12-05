"""H-034 on one GPU (Colab A100): sample v3 traces -> train LoRA v3 -> 3-seed gate, base and LoRA on the same GPU.

    python experiments/H-034/pipeline.py [--per-bench 60] [--seeds 0,1,2] [--skip-sample] [--skip-train]

Each step is a subprocess (frees the GPU between vLLM and training). Stops after sampling if the stop rule fails.
Outputs: data/traces-v3a.*, lora/v3a/, evals/adherence-v3a-gate-*.json (base-g*, lora-g* in one record).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def step(name: str, args: list[str]) -> None:
    t = time.time()
    print(f"[H-034] === {name}: {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], check=True)
    print(f"[H-034] === {name} done in {time.time() - t:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v3a")
    ap.add_argument("--per-bench", type=int, default=60)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--skip-sample", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    if not a.skip_sample:
        step("sample", [str(HERE / "sample_v3.py"), "--tag", a.tag, "--per-bench", str(a.per_bench),
                        "--k-inst", "3", "--k-cot", "2"])
    summ = json.loads((HERE / "data" / f"traces-{a.tag}.summary.json").read_text(encoding="utf-8"))
    print(f"[H-034] format-only: {summ['format_only']} stop rule: {summ['stop_rule']}", flush=True)
    if not summ["stop_rule"]["passed"]:
        print("[H-034] STOP RULE FAILED: not training", flush=True)
        return 0
    if not a.skip_train:
        step("train", [str(HERE / "train_lora.py"), "--traces", a.tag, "--tag", a.tag])
    step("gate", [str(HERE / "eval_adherence.py"), "--lora", str(HERE / "lora" / a.tag), "--tag", f"{a.tag}-gate",
                  "--gen-seeds", a.seeds])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
