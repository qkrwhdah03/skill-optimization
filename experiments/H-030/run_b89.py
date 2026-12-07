"""H-030 #89: (1) TRAIN musr, cot vs cot-belief (subtask accuracy check), (2) VAL 9x20 proxy of cot, cot-belief,
gepa-i1-c0, gepa-i1-c0-belief. Both phases always run (cheap); the stop rule is applied when recording."""
import subprocess
import sys

H = ["--hypothesis", "H-030", "--block", "89"]
S = "experiments/H-030/skills/"
phases = [
    ["--split", "train", "--limit", "30", "--benchmarks", "musr", "--skill", "cot", "--skill", S + "cot-belief.json"],
    ["--split", "val", "--limit", "20", "--skill", "cot", "--skill", S + "cot-belief.json",
     "--skill", "results/methods_4b_test_all12/skills/gepa-i1-c0.json", "--skill", S + "gepa-i1-c0-belief.json"],
]
for p in phases:
    subprocess.run([sys.executable, "experiments/eval.py", "proxy", *H, *p], check=True)
