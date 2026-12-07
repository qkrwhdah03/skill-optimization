"""H-027 #61 (CPU): per-channel adherence of existing skills on the BASE model, from saved per-item traces.

For each skill whose instruction states checkable rules (``RULES``), measure how often the hidden ``<think>`` trace
and the visible answer comply, against the same rule measured on ``cot`` traces (chance level of the rule), with
item-bootstrap 95% CIs; plus output-token saving vs cot and accuracy. Output: experiments/H-027/evals/
adherence-before[-b<block>].json and a scatter plot of adherence gain vs token saving per channel.

    python experiments/H-027/adherence_before.py --run-dir runs/autoresearch/<proxy run> [--block 61]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

from common import HERE, ROOT
from eval_adherence import boot
from instructions import FAMILIES, Instruction, Rule, complies

# rules stated by each skill's instruction (families of instructions.py; "state" is rep-state's own grammar)
RULES = {
    "gepa-i1-c0": [("step_words", 5)],
    "gepa-no-recheck": [("step_words", 5), ("no_recheck", None)],
    "cod2-direct": [("step_words", 2)],
    "budget-30": [("total_words", 30)],
    "budget-100": [("total_words", 100)],
    "rep-equations": [("equations", None)],
    "rep-state": [("state", None)],
}
CONTROLS = ("cot", "direct", "brief-only", "nothink-plain")


def _state(text: str) -> bool:
    ls = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return bool(ls) and sum(bool(re.match(r"^S\d+\s*[:=]", ln)) for ln in ls) / len(ls) >= 0.5


def rule_ok(fam: str, n, text: str, tokens: int | None) -> bool:
    if fam == "state":
        return _state(text)
    return complies(Instruction([Rule(fam, "", n)]), text, tokens)["all"]


def load_run(run_dir: Path) -> dict[str, list[dict]]:
    """{skill_id: [item rows]} from the per-item jsonl files of a run.py --eval-only run."""
    out: dict[str, list[dict]] = {}
    for f in sorted(run_dir.rglob("*.jsonl")):
        bench, skill = f.parent.name, f.stem
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out.setdefault(skill, []).append({"bench": bench, "item": r["example_id"], "correct": r["correct"],
                                                  "think": r.get("reasoning_text") or "",
                                                  "visible": r.get("response_text") or "",
                                                  "out_tokens": (r.get("usage") or {}).get("output_tokens", 0)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--block", type=int, default=None)
    args = ap.parse_args()
    runs = load_run(ROOT / args.run_dir)
    if "cot" not in runs:
        raise SystemExit(f"cot traces missing in {args.run_dir} (skills: {', '.join(runs)})")
    cot = runs["cot"]
    cot_tok = {b: statistics.fmean(r["out_tokens"] for r in cot if r["bench"] == b) for b in {r["bench"] for r in cot}}

    def saving(rows):
        benches = sorted({r["bench"] for r in rows})
        return 1 - statistics.fmean(statistics.fmean(r["out_tokens"] for r in rows if r["bench"] == b) / cot_tok[b]
                                    for b in benches)

    res = {"run_dir": args.run_dir, "block": args.block, "split": "val", "skills": {}}
    for sid, rows in sorted(runs.items()):
        e = {"n": len(rows), "accuracy": boot(rows, lambda rs: statistics.fmean(r["correct"] for r in rs)),
             "saving_vs_cot": boot(rows, saving),
             "think_words": round(statistics.fmean(len(r["think"].split()) for r in rows), 1), "rules": {}}
        for fam, n in RULES.get(sid, []):
            rule = {}
            for ch in ("think", "visible"):
                f = lambda rs, ch=ch: statistics.fmean(rule_ok(fam, n, r[ch], None) for r in rs)
                rule[ch] = boot(rows, f)
                rule[f"{ch}_cot"] = boot(cot, f)
                rule[f"{ch}_gain_pp"] = round(100 * (rule[ch]["est"] - rule[f"{ch}_cot"]["est"]), 1)
            e["rules"][f"{fam}" + (f"<={n}" if n is not None else "")] = rule
        res["skills"][sid] = e
    stem = "adherence-before" + (f"-b{args.block}" if args.block else "")
    out = HERE / "evals" / f"{stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT).as_posix()}")
    for sid, e in res["skills"].items():
        rules = "; ".join(f"{k}: think {v['think']['est']:.2f} (cot {v['think_cot']['est']:.2f}) "
                          f"visible {v['visible']['est']:.2f} (cot {v['visible_cot']['est']:.2f})"
                          for k, v in e["rules"].items())
        print(f"{sid:18s} acc {e['accuracy']['est']:.3f} saving {e['saving_vs_cot']['est']:+.3f} {rules}")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for ch, mk in (("think", "o"), ("visible", "s")):
            pts = [(v[f"{ch}_gain_pp"], 100 * e["saving_vs_cot"]["est"], f"{sid}:{k}")
                   for sid, e in res["skills"].items() for k, v in e["rules"].items()]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], marker=mk, label=f"<{ch}>" if ch == "think" else ch)
            for x, y, lab in pts:
                ax.annotate(lab, (x, y), fontsize=6)
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_xlabel("rule adherence gain vs cot (pp)")
        ax.set_ylabel("output-token saving vs cot (%)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(HERE / "evals" / f"{stem}.png", dpi=150)
    except ImportError:
        print("matplotlib missing: no plot")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
