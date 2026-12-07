"""H-030 #89 phase 3: VAL musr (the target benchmark, absent from the proxy's default 5) for the 4 skills."""
import subprocess
import sys

S = "experiments/H-030/skills/"
subprocess.run([sys.executable, "experiments/eval.py", "proxy", "--hypothesis", "H-030", "--block", "89",
                "--split", "val", "--limit", "50", "--benchmarks", "musr", "--skill", "cot", "--skill",
                S + "cot-belief.json", "--skill", "results/methods_4b_test_all12/skills/gepa-i1-c0.json",
                "--skill", S + "gepa-i1-c0-belief.json"], check=True)
