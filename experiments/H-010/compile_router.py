"""H-010: compile a task-conditional routing skill from the TRAIN-split per-benchmark archive.

Reads only ``results/*_4b_all9/rounds/*/summary.json`` (optimizer train evaluations, split=train) and the matching
skill json files. For each task family it keeps the skills whose family accuracy is within ``eps`` of the family's
best, picks the cheapest of them (anchor-normalized cost vs cot on the same benchmarks), and writes one conditional
instruction. Families whose winner is h_best fall into the default clause, so the skill stays short.

    python experiments/H-010/compile_router.py [--eps 0.02] [--out experiments/H-010/skills/route-v1.json]
"""
from __future__ import annotations

import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H_BEST = "gepa-i1-c0"

FAMILIES: dict[str, dict] = {
    "math": {"benchmarks": ["gsm8k", "math500"],
             "cue": "a math or arithmetic problem with a numeric or symbolic answer"},
    "formal_logic": {"benchmarks": ["folio", "lsat_ar"],
                     "cue": "a formal logic, entailment or constraint-satisfaction (logic game) question"},
    "puzzles": {"benchmarks": ["bbh", "bbeh"],
                "cue": "an algorithmic or symbolic puzzle (tracking, sorting, navigation, word puzzles)"},
    "narrative": {"benchmarks": ["musr", "strategyqa"],
                  "cue": "a story, everyday-commonsense or multi-hop yes/no question"},
    "knowledge": {"benchmarks": ["mmlu_pro"],
                  "cue": "a knowledge multiple-choice question"},
}


def load_archive() -> tuple[dict, dict]:
    """skill_id -> benchmark -> list of (acc, cost); skill_id -> instruction. Train split only."""
    perf: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    instr: dict[str, str] = {}
    for summ in sorted(glob.glob(str(ROOT / "results" / "*_4b_all9" / "rounds" / "*" / "summary.json"))):
        run = Path(summ).parents[2].name
        for entry in json.loads(Path(summ).read_text(encoding="utf-8")):
            if entry.get("split") != "train":
                raise SystemExit(f"{summ}: refusing non-train entry {entry.get('split')}")
            sid = entry["skill_id"]
            # optimizer-specific ids are unique per run; baselines (cot/cod/direct) are shared across runs
            key = sid if sid in ("cot", "cod", "direct") else f"{sid}"
            skill_file = Path(summ).parent / "skills" / f"{sid}.json"
            if skill_file.is_file():
                instr.setdefault(key, json.loads(skill_file.read_text(encoding="utf-8"))["instruction"])
            for b, v in entry["benchmarks"].items():
                perf[key][b].append((v["accuracy"], v["avg_total_tokens"], run))
    return perf, instr


def mean(xs):
    return sum(xs) / len(xs)


def family_scores(perf: dict, fam: list[str]) -> dict[str, tuple[float, float]]:
    """skill -> (family accuracy, family cost normalized by cot); only skills measured on every benchmark of fam."""
    cot = {b: mean([c for _, c, _ in perf["cot"][b]]) for b in fam}
    out = {}
    for sid, bs in perf.items():
        if not all(b in bs for b in fam):
            continue
        acc = mean([mean([a for a, _, _ in bs[b]]) for b in fam])
        nc = mean([mean([c for _, c, _ in bs[b]]) / cot[b] for b in fam])
        out[sid] = (acc, nc)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=0.02)
    ap.add_argument("--anchor", choices=["cot", "best"], default="cot",
                    help="feasibility: family acc >= acc(cot)-eps (card math) or >= best family acc - eps")
    ap.add_argument("--out", default="experiments/H-010/skills/route-v1.json")
    args = ap.parse_args()

    perf, instr = load_archive()
    report, picks = {}, {}
    for name, fam in FAMILIES.items():
        sc = family_scores(perf, fam["benchmarks"])
        best_acc = max(a for a, _ in sc.values())
        ref = sc["cot"][0] if args.anchor == "cot" else best_acc
        feas = {s: v for s, v in sc.items() if v[0] >= ref - args.eps and s in instr}
        pick = min(feas, key=lambda s: feas[s][1])
        picks[name] = pick
        top = sorted(sc.items(), key=lambda kv: -kv[1][0])[:5]
        report[name] = {"pick": pick, "acc": round(sc[pick][0], 4), "norm_cost": round(sc[pick][1], 4),
                        "best_acc": round(best_acc, 4), "h_best": [round(x, 4) for x in sc.get(H_BEST, (None, None))
                                                                   if x is not None],
                        "top5_by_acc": [(s, round(a, 4), round(c, 4)) for s, (a, c) in top]}
        print(f"{name:13s} pick={pick:22s} acc={sc[pick][0]:.3f} nc={sc[pick][1]:.3f} "
              f"(best acc {best_acc:.3f}; h_best {sc.get(H_BEST)})")

    clauses = []
    for name, pick in picks.items():
        if pick == H_BEST:
            continue
        body = " ".join(instr[pick].split())
        clauses.append(f"- If it is {FAMILIES[name]['cue']}: {body}")
    default = " ".join(instr[H_BEST].split())
    instruction = ("First identify the question type, then follow the matching rule.\n" + "\n".join(clauses)
                   + f"\n- Otherwise: {default}") if clauses else instr[H_BEST]
    skill = {"id": Path(args.out).stem, "instruction": instruction, "few_shot": [], "parent_id": H_BEST,
             "metadata": {"hypothesis": "H-010", "eps": args.eps, "anchor": args.anchor, "picks": picks,
                          "source": "results/*_4b_all9/rounds/*/summary.json (train split only)"}}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(skill, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out.parent.parent / f"{out.stem}.report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n" + instruction)
    print(f"\nwrote {out.relative_to(ROOT)} ({len(instruction.split())} words)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
