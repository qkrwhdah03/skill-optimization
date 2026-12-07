"""H-031 #91: noise floor of the val proxy from committed per-item reruns of cot and gepa-i1-c0.

Reads runs/autoresearch/<run>/.../results/val/<bench>/<skill>.jsonl from every remote results branch
(autoresearch/results/block-*), dedupes by run directory, groups runs that cover identical item ids per benchmark,
and reports per-item flip rates and run-to-run spread of accuracy and output tokens.

    python experiments/H-031/noise_floor.py > experiments/H-031/noise-b91.json
"""
import itertools
import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict

SKILLS = ("cot", "gepa-i1-c0")
PAT = re.compile(r"^(runs/autoresearch/.+?)/results/val/([a-z0-9_]+)/(cot|gepa-i1-c0)\.jsonl$")


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8", check=True).stdout


runs = {}  # (rundir, bench, skill) -> {item: (correct, out_tokens, truncated)}
for br in git("for-each-ref", "--format=%(refname)", "refs/remotes/origin/autoresearch/results/").split():
    for path in git("ls-tree", "-r", "--name-only", br, "runs/autoresearch").split("\n"):
        m = PAT.match(path)
        if not m or (m.group(1), m.group(2), m.group(3)) in runs:
            continue
        rows = [json.loads(l) for l in git("show", f"{br}:{path}").splitlines() if l.strip()]
        runs[(m.group(1), m.group(2), m.group(3))] = {
            r["example_id"]: (bool(r["correct"]), r["usage"]["output_tokens"], bool(r.get("truncated"))) for r in rows}

out = {"n_run_files": len(runs), "by_skill": {}}
for skill in SKILLS:
    per_bench = {}
    for bench in sorted({k[1] for k in runs if k[2] == skill}):
        groups = defaultdict(list)  # identical item sets -> runs
        for (rd, b, s), items in runs.items():
            if b == bench and s == skill:
                groups[tuple(sorted(items))].append((rd, items))
        ids, rs = max(groups.items(), key=lambda kv: (len(kv[1]), len(kv[0])))
        if len(rs) < 2:
            continue
        accs = [sum(v[0] for v in it.values()) / len(it) for _, it in rs]
        toks = [statistics.mean(v[1] for v in it.values()) for _, it in rs]
        flips = [statistics.mean(a[i][0] != b[i][0] for i in ids) for (_, a), (_, b) in itertools.combinations(rs, 2)]
        per_bench[bench] = {"n_items": len(ids), "n_runs": len(rs), "acc": [round(a, 3) for a in accs],
                            "acc_sd": round(statistics.stdev(accs), 4), "tok_mean": [round(t) for t in toks],
                            "tok_cv": round(statistics.stdev(toks) / statistics.mean(toks), 4),
                            "flip_rate": round(statistics.mean(flips), 4),
                            "runs": [rd.split("/")[-1] for rd, _ in rs]}
    out["by_skill"][skill] = per_bench
json.dump(out, sys.stdout, indent=1)
