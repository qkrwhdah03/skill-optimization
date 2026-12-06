"""H-034: export every val20 plug-in eval (per item) from the job branches into one committed table, so the results
survive branch cleanup and feed the trade-off / routing analyses.

    python experiments/H-034/analysis/export_val20.py   # writes experiments/H-034/analysis/val20_items.jsonl.gz
"""
from __future__ import annotations

import gzip
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# (model, seed, git ref, run dir); ref = results/partial branch that holds runs/autoresearch/<dir>
SOURCES = [
    ("base", 0, "origin/autoresearch/results/block-106-20261205-234132", "20261205-174709_H-034-base-eval-val20_eval"),
    ("base", 1, "origin/autoresearch/results/block-112-20261206-053501", "20261205-234413_H-034-base-s1-eval-val20_eval"),
    ("base", 2, "origin/autoresearch/results/block-120-20261206-114339", "20261206-054134_H-034-base-s2-eval-val20_eval"),
    ("v3d", 0, "origin/autoresearch/results/block-107-20261205-223828", "20261205-174802_H-034-v3d-eval-val20_eval"),
    ("v5", 0, "origin/autoresearch/partial/block-108", "20261205-200450_H-034-v5-eval-val20_eval"),
    ("base", 0, "origin/autoresearch/partial/block-108", "20261206-032853_H-034-base-budget-eval-val20_eval"),
    ("v5", 0, "origin/autoresearch/partial/block-108", "20261206-035428_H-034-v5-budget-eval-val20_eval"),
    ("v3d", 0, "origin/autoresearch/partial/block-108", "20261206-041512_H-034-v3d-budget-eval-val20_eval"),
]


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def main() -> int:
    rows, skills = [], {}
    for model, seed, ref, run in SOURCES:
        base = f"runs/autoresearch/{run}"
        names = [p for p in git("ls-tree", "-r", "--name-only", ref, base).split() if p.endswith(".jsonl")]
        summ = json.loads(git("show", f"{ref}:{base}/summary.json"))
        for s in summ:
            if s.get("skill") or s.get("instruction"):
                skills.setdefault(s["skill_id"], s.get("skill") or s.get("instruction"))
        evaltag = run.split("_H-034-")[1].removesuffix("_eval")
        for p in names:
            bench, skill = p.split("/")[-2], p.split("/")[-1].removesuffix(".jsonl")
            for ln in git("show", f"{ref}:{p}").splitlines():
                d = json.loads(ln)
                u = d.get("usage") or {}
                rows.append({"model": model, "seed": seed, "eval": evaltag, "skill": skill, "bench": bench,
                             "item": d["example_id"], "correct": bool(d["correct"]), "out": u.get("output_tokens"),
                             "think": u.get("reasoning_tokens"), "truncated": bool(d.get("truncated"))})
        print(f"{model} s{seed} {evaltag}: {len(names)} files", flush=True)
    with gzip.open(HERE / "val20_items.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
