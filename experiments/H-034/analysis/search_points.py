"""H-034: every candidate skill evaluated by the training searches, as (Δacc vs the run's cot, NormCost) points.

Base model: results/<opt>_4b_all9 (train, up to 200 items per benchmark). v5 LoRA: the #108 search runs on
autoresearch/partial/block-108. Writes analysis/search_points.json and prints, per run, the cheapest candidate at
Δacc >= -2 / -5 / -10 pp (the front, not just the feasible point) and the fit residual per candidate category.

    python experiments/H-034/analysis/search_points.py
"""
from __future__ import annotations

import glob
import json
import re
import math
import statistics as st
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V5REF = "origin/autoresearch/partial/block-108"
V5RUNS = ["20261205-203617_H-034-v5-rep_pareto", "20261205-220722_H-034-v5-gepa", "20261205-223228_H-034-v5-opro",
          "20261205-234152_H-034-v5-rep_pareto_mild", "20261206-021508_H-034-v5-textgrad", "20261206-025923_H-034-v5-mipro"]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout


def category(sid: str, ins: str) -> str:
    if sid == "cot":
        return "cot"
    if sid in ("direct", "cod") or sid.startswith("mild-direct"):
        return "hand-vague"
    if sid.startswith("rep-"):
        return "rp-representation-seed"
    if sid.startswith("mild-"):
        return "rp-mild-seed"
    if sid.startswith("rp-"):
        return "rp-" + sid.split("-")[2]  # compress / explore / crossover
    return "opt-" + sid.split("-")[0]


def summaries_base():
    for run in sorted(glob.glob(str(ROOT / "results" / "*_4b_all9"))):
        name = Path(run).name.removesuffix("_4b_all9")
        rounds = []
        for f in sorted(glob.glob(f"{run}/rounds/*/summary.json")):
            rd = Path(f).parent
            ins = {}
            for sf in glob.glob(f"{rd}/skills/*.json"):
                s = json.loads(Path(sf).read_text(encoding="utf-8"))
                ins[s["id"]] = s.get("instruction", "")
            rounds.append((json.loads(Path(f).read_text(encoding="utf-8")), ins))
        yield "base", name, rounds


def summaries_v5():
    for run in V5RUNS:
        name = run.split("H-034-v5-")[1]
        base = f"runs/autoresearch/{run}/rounds"
        files = sorted(p for p in git("ls-tree", "-r", "--name-only", V5REF, base).split() if re.fullmatch(r".*/rounds/\d+/summary\.json", p))
        rounds = []
        for f in files:
            rd = f.rsplit("/", 1)[0]
            ins = {}
            for sf in [p for p in git("ls-tree", "-r", "--name-only", V5REF, f"{rd}/skills").split() if re.fullmatch(r".*/skills/[^/]+\.json", p)]:
                s = json.loads(git("show", f"{V5REF}:{sf}") or "{}")
                if s:
                    ins[s["id"]] = s.get("instruction", "")
            rounds.append((json.loads(git("show", f"{V5REF}:{f}")), ins))
        yield "v5", name, rounds


def points():
    out = []
    for model, run, rounds in [*summaries_base(), *summaries_v5()]:
        allsk = {}
        for summ, ins in rounds:
            for s in summ:
                if s["benchmarks"]:
                    allsk[s["skill_id"]] = (s["benchmarks"], ins.get(s["skill_id"], ""))
        if "cot" not in allsk:
            continue
        cot = allsk["cot"][0]
        for sid, (b, text) in allsk.items():
            bs = [x for x in b if x in cot]
            if len(bs) < len(cot):
                continue
            acc = st.fmean(b[x]["accuracy"] for x in bs)
            d = st.fmean(b[x]["accuracy"] - cot[x]["accuracy"] for x in bs)
            c = st.fmean(b[x]["avg_output_tokens"] / cot[x]["avg_output_tokens"] for x in bs)
            n = sum(b[x]["n"] for x in bs)
            out.append({"model": model, "run": run, "skill": sid, "cat": category(sid, text), "acc": round(acc, 4),
                        "dacc": round(d, 4), "cost": round(c, 4), "n": n, "instruction": text[:400]})
    return out


def fit(ps):
    xs = [math.log(p["cost"]) for p in ps]
    ys = [p["dacc"] for p in ps]
    mx, my = st.fmean(xs), st.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / max(1e-12, sum((x - mx) ** 2 for x in xs))
    return my - b * mx, b


def main() -> int:
    pts = points()
    (HERE / "search_points.json").write_text(json.dumps(pts, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(pts)} candidate points\n")
    print("front per run: cheapest candidate with dAcc >= -2 / -5 / -10 pp (cost, dAcc pp, skill)")
    for (model, run) in sorted({(p["model"], p["run"]) for p in pts}):
        ps = [p for p in pts if p["model"] == model and p["run"] == run and p["cat"] != "cot"]
        cells = []
        for eps in (0.02, 0.05, 0.10):
            ok = [p for p in ps if p["dacc"] >= -eps]
            best = min(ok, key=lambda p: p["cost"]) if ok else None
            cells.append(f"{best['cost']:.2f} {100 * best['dacc']:+.1f} {best['skill'][:20]:20}" if best else f"{'-':32}")
        print(f"  {model:4} {run:16} n={len(ps):2} | " + " | ".join(cells))
    for model in ("base", "v5"):
        ps = [p for p in pts if p["model"] == model and p["cat"] != "cot"]
        a0, b0 = fit(ps)
        print(f"\n{model}: {len(ps)} points, dAcc = {100 * a0:+.1f} {100 * b0:+.1f}*ln(cost) pp "
              f"(halving: {100 * b0 * math.log(0.5):+.1f} pp); residual by category:")
        for cat in sorted({p["cat"] for p in ps}):
            q = [p for p in ps if p["cat"] == cat]
            res = [p["dacc"] - (a0 + b0 * math.log(p["cost"])) for p in q]
            print(f"  {cat:24} n={len(q):2} mean {100 * st.fmean(res):+5.1f} sd {100 * st.pstdev(res):4.1f}"
                  f"   cost range {min(p['cost'] for p in q):.2f}-{max(p['cost'] for p in q):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
