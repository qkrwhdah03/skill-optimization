"""Run block 76 with fixed benchmark sampling and independent generation seeds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from thoughtform.cli import build_benchmark_specs, preempt_requested, run_eval_only
from thoughtform.config import load_config

PHASES = (("train", 1), ("val", 0), ("val", 1))


def configuration(split, generation_seed):
    audit = json.loads((HERE / "audit-b74.json").read_text())
    paths = []
    for parent in audit["parents"].values():
        path = ROOT / parent["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest()[:16] != parent["sha256_16"]:
            raise ValueError(f"Parent changed: {path}")
        paths.append(str(path))
    cfg = load_config(ROOT / "results/rep_pareto_4b_all9/config.yaml")
    cfg["benchmarks"] = {key: cfg["benchmarks"][key] for key in audit["train_single_seed"]["by_bench"]}
    cfg["llm"]["target"]["generation"]["seed"] = generation_seed
    cfg["eval"] = {"split": split, "skills": paths}
    cfg["run"] = {"name": f"H-028-b76-{split}-s{generation_seed}", "root": "runs/autoresearch"}
    return cfg


def check_items():
    cfg = configuration("train", 1)
    hashes = json.loads((HERE / "train-item-hashes.json").read_text())
    for spec in build_benchmark_specs(cfg["benchmarks"], cfg["seed"]):
        ids = sorted(item.id for item in spec.benchmark.load("train"))
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if digest != hashes[spec.key]:
            raise ValueError(f"Historical train items differ for {spec.key}")
        print(f"{spec.key}: train IDs match ({len(ids)}); val items {len(spec.benchmark.load('val'))}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, choices=range(len(PHASES)))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.phase is not None:
        run_eval_only(configuration(*PHASES[args.phase]))
    else:
        check_items()
        if not args.check_only:
            for index in range(len(PHASES)):
                if preempt_requested():
                    break
                subprocess.run([sys.executable, __file__, "--phase", str(index)], check=True)
