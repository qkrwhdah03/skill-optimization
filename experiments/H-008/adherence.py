#!/usr/bin/env python
"""H-008: Measure hidden <think> trace adherence to instructed reasoning representations.

Reads per-item JSONL logs (``<run_dir>/results/<split>/<benchmark>/<skill_id>.jsonl``) and
``<run_dir>/summary.json``, scores each line of ``reasoning_text`` against representation line grammars
(equation, S_i state transition, <=6-token line, prose), and computes:

- Adh_b(s): mean per-item fraction of <think> lines matching phi_s
- Delta Adh_b(s) = Adh_b(s) - Adh_b(cot; phi_s)
- Token saving vs cot: 1 - C_b(s) / C_b(cot)
- Spearman rho and Pearson r between adherence and token saving
- Bloat markers (think token share, verification/restart loops, truncation)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

# Target line grammar phi_s for known skills (prefix/exact lookup falls back to short_6).
SKILL_GRAMMAR: dict[str, str] = {
    "rep-equations": "equation",
    "rep-state": "state",
    "rep-sketch": "short_6",
    "rp-i1-compress-c0": "short_6",
    "gepa-i1-c0": "short_6",
    "cod": "short_6",
    "cot": "prose",
}

ALL_GRAMMARS = ("equation", "state", "short_6", "short_5", "prose")

_EQ_OP_RE = re.compile(r"(?:!=|<=|>=|->|=>|[=≈≤≥])")
_MATH_TOK_RE = re.compile(r"(?:\d|[=+\-*/^<>≈≤≥]|->|=>|!=|^[a-zA-Z](?:_\w+)?$)")
_STATE_PREFIX_RE = re.compile(r"^\s*S\d+\s*:", re.IGNORECASE)
_STATE_INLINE_RE = re.compile(r"\bS\d+\s*:", re.IGNORECASE)
_KEY_VAL_ARROW_RE = re.compile(r"\b[A-Za-z_]\w*\s*[:=][^;\n]*?(?:->|=>)\s*[A-Za-z_]\w*\s*[:=]")
_RECHECK_RE = re.compile(
    r"\b(?:wait|double[- ]check|let(?:'s| me) (?:check|verify|double)|recheck|hold on|actually,)\b",
    re.IGNORECASE,
)


def target_grammar(skill_id: str) -> str:
    if skill_id in SKILL_GRAMMAR:
        return SKILL_GRAMMAR[skill_id]
    if "equation" in skill_id:
        return "equation"
    if "state" in skill_id:
        return "state"
    if skill_id.startswith(("rep-", "rp-", "gepa-", "cod")):
        return "short_6"
    return "prose"


def split_think_lines(reasoning_text: str | None) -> list[str]:
    if not reasoning_text:
        return []
    return [ln.strip() for ln in reasoning_text.splitlines() if ln.strip()]


def is_equation_line(line: str) -> bool:
    if not _EQ_OP_RE.search(line):
        return False
    tokens = line.split()
    if not tokens or len(tokens) > 14:
        return False
    math_hits = sum(1 for t in tokens if _MATH_TOK_RE.search(t.strip(".,;:()[]{}")))
    return (math_hits / len(tokens)) >= 0.35


def is_state_line(line: str) -> bool:
    if _STATE_PREFIX_RE.search(line):
        return True
    if _STATE_INLINE_RE.search(line) and ("->" in line or "=>" in line):
        return True
    tokens = line.split()
    return len(tokens) <= 16 and bool(_KEY_VAL_ARROW_RE.search(line))


def is_short_line(line: str, max_tokens: int = 6) -> bool:
    tokens = line.split()
    return 0 < len(tokens) <= max_tokens


def line_matches(line: str) -> dict[str, bool]:
    eq = is_equation_line(line)
    st = is_state_line(line)
    s6 = is_short_line(line, 6)
    s5 = is_short_line(line, 5)
    prose = not (eq or st or s6)
    return {"equation": eq, "state": st, "short_6": s6, "short_5": s5, "prose": prose}


# Which channel to score: the hidden trace ("reasoning_text") or the visible answer ("response_text").
CHANNEL_FIELD = "reasoning_text"


def score_item(item: dict[str, Any]) -> dict[str, Any]:
    lines = split_think_lines(item.get(CHANNEL_FIELD))
    n_lines = len(lines)
    counts = {g: 0 for g in ALL_GRAMMARS}
    recheck_lines = 0
    for ln in lines:
        m = line_matches(ln)
        for g in ALL_GRAMMARS:
            if m[g]:
                counts[g] += 1
        if _RECHECK_RE.search(ln):
            recheck_lines += 1
    fracs = {g: (counts[g] / n_lines if n_lines else 0.0) for g in ALL_GRAMMARS}
    usage = item.get("usage") or {}
    out_tok = float(usage.get("output_tokens") or 0.0)
    reas_tok = float(usage.get("reasoning_tokens") or 0.0)
    return {
        "n_lines": n_lines,
        "grammar_fracs": fracs,
        "recheck_line_frac": (recheck_lines / n_lines if n_lines else 0.0),
        "has_recheck": recheck_lines > 0,
        "think_share": (reas_tok / out_tok if out_tok > 0 else 0.0),
        "output_tokens": out_tok,
        "reasoning_tokens": reas_tok,
        "correct": 1.0 if item.get("correct") else 0.0,
        "truncated": 1.0 if item.get("truncated") else 0.0,
    }


def _ranks(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    if denx <= 1e-12 or deny <= 1e-12:
        return None
    return num / (denx * deny)


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    return pearson_r(_ranks(xs), _ranks(ys))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_summary_lookup(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    sp = run_dir / "summary.json"
    if not sp.is_file():
        return {}
    raw = json.loads(sp.read_text(encoding="utf-8"))
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in raw:
        sid = entry.get("skill_id")
        for bench, stats in (entry.get("benchmarks") or {}).items():
            lookup[(sid, bench)] = stats
    return lookup


def analyze_run(run_dir: Path, split: str = "val", anchor_id: str = "cot") -> dict[str, Any]:
    split_dir = run_dir / "results" / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"missing split results directory: {split_dir}")

    summary_lookup = _load_summary_lookup(run_dir)
    benchmarks = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
    if not benchmarks:
        raise ValueError(f"no benchmark directories under {split_dir}")

    # Collect per-(skill, benchmark) scores
    raw_stats: dict[str, dict[str, dict[str, Any]]] = {}
    skills_seen: list[str] = []
    for bench in benchmarks:
        for jp in sorted((split_dir / bench).glob("*.jsonl")):
            sid = jp.stem
            if sid not in raw_stats:
                raw_stats[sid] = {}
                skills_seen.append(sid)
            items = _read_jsonl(jp)
            scored = [score_item(it) for it in items]
            n = len(scored)
            mean_grammars = {
                g: (sum(it["grammar_fracs"][g] for it in scored) / n if n else 0.0)
                for g in ALL_GRAMMARS
            }
            s_entry = summary_lookup.get((sid, bench), {})
            avg_out = float(
                s_entry.get("avg_output_tokens")
                if "avg_output_tokens" in s_entry
                else (sum(it["output_tokens"] for it in scored) / n if n else 0.0)
            )
            avg_reas = float(
                s_entry.get("avg_reasoning_tokens")
                if "avg_reasoning_tokens" in s_entry
                else (sum(it["reasoning_tokens"] for it in scored) / n if n else 0.0)
            )
            acc = float(
                s_entry.get("accuracy")
                if "accuracy" in s_entry
                else (sum(it["correct"] for it in scored) / n if n else 0.0)
            )
            trunc = float(
                s_entry.get("truncation_rate")
                if "truncation_rate" in s_entry
                else (sum(it["truncated"] for it in scored) / n if n else 0.0)
            )
            raw_stats[sid][bench] = {
                "n": n,
                "accuracy": acc,
                "avg_output_tokens": avg_out,
                "avg_reasoning_tokens": avg_reas,
                "truncation_rate": trunc,
                "mean_lines": (sum(it["n_lines"] for it in scored) / n if n else 0.0),
                "think_share": (sum(it["think_share"] for it in scored) / n if n else 0.0),
                "recheck_line_rate": (sum(it["recheck_line_frac"] for it in scored) / n if n else 0.0),
                "recheck_trace_rate": (sum(1.0 for it in scored if it["has_recheck"]) / n if n else 0.0),
                "grammars": mean_grammars,
            }

    if anchor_id not in raw_stats:
        raise ValueError(f"anchor '{anchor_id}' not found in {split_dir} (found: {skills_seen})")

    per_skill: dict[str, Any] = {}
    pair_rows: list[dict[str, Any]] = []
    for sid in skills_seen:
        phi = target_grammar(sid)
        b_rows: dict[str, Any] = {}
        shared_benches = [b for b in benchmarks if b in raw_stats[sid] and b in raw_stats[anchor_id]]
        for b in shared_benches:
            st = raw_stats[sid][b]
            anc = raw_stats[anchor_id][b]
            adh = st["grammars"][phi]
            anc_adh_on_phi = anc["grammars"][phi]
            delta_adh = adh - anc_adh_on_phi
            out_saving = 1.0 - (st["avg_output_tokens"] / max(anc["avg_output_tokens"], 1.0))
            reas_saving = 1.0 - (st["avg_reasoning_tokens"] / max(anc["avg_reasoning_tokens"], 1.0))
            row = {
                **st,
                "phi": phi,
                "adh": adh,
                "anchor_adh_on_phi": anc_adh_on_phi,
                "delta_adh": delta_adh,
                "output_saving": out_saving,
                "reasoning_saving": reas_saving,
            }
            b_rows[b] = row
            if sid != anchor_id:
                pair_rows.append({"skill_id": sid, "benchmark": b, **row})

        k = len(shared_benches)
        macro_adh = sum(b_rows[b]["adh"] for b in shared_benches) / k
        macro_anc_adh = sum(b_rows[b]["anchor_adh_on_phi"] for b in shared_benches) / k
        macro_out_saving = sum(b_rows[b]["output_saving"] for b in shared_benches) / k
        macro_reas_saving = sum(b_rows[b]["reasoning_saving"] for b in shared_benches) / k
        macro_acc = sum(b_rows[b]["accuracy"] for b in shared_benches) / k
        macro_anc_acc = sum(raw_stats[anchor_id][b]["accuracy"] for b in shared_benches) / k
        macro_trunc = sum(b_rows[b]["truncation_rate"] for b in shared_benches) / k
        macro_think_share = sum(b_rows[b]["think_share"] for b in shared_benches) / k
        macro_recheck_trace = sum(b_rows[b]["recheck_trace_rate"] for b in shared_benches) / k
        macro_grammars = {
            g: sum(b_rows[b]["grammars"][g] for b in shared_benches) / k for g in ALL_GRAMMARS
        }
        per_skill[sid] = {
            "phi": phi,
            "macro_adh": macro_adh,
            "macro_anchor_adh_on_phi": macro_anc_adh,
            "macro_delta_adh": macro_adh - macro_anc_adh,
            "macro_output_saving": macro_out_saving,
            "macro_reasoning_saving": macro_reas_saving,
            "macro_acc": macro_acc,
            "macro_delta_acc": macro_acc - macro_anc_acc,
            "macro_truncation_rate": macro_trunc,
            "macro_think_share": macro_think_share,
            "macro_recheck_trace_rate": macro_recheck_trace,
            "macro_grammars": macro_grammars,
            "per_benchmark": b_rows,
        }

    # Correlations across non-anchor (skill, benchmark) pairs and across non-anchor skills
    non_anchor = [sid for sid in skills_seen if sid != anchor_id]
    rep_pairs = [r for r in pair_rows if r["skill_id"].startswith(("rep-", "rp-"))]
    correlations = {
        "all_non_anchor_pairs": {
            "n": len(pair_rows),
            "spearman_adh_vs_output_saving": spearman_rho(
                [r["adh"] for r in pair_rows], [r["output_saving"] for r in pair_rows]
            ),
            "pearson_adh_vs_output_saving": pearson_r(
                [r["adh"] for r in pair_rows], [r["output_saving"] for r in pair_rows]
            ),
            "spearman_delta_adh_vs_output_saving": spearman_rho(
                [r["delta_adh"] for r in pair_rows], [r["output_saving"] for r in pair_rows]
            ),
            "pearson_delta_adh_vs_output_saving": pearson_r(
                [r["delta_adh"] for r in pair_rows], [r["output_saving"] for r in pair_rows]
            ),
        },
        "rep_pairs": {
            "n": len(rep_pairs),
            "spearman_adh_vs_output_saving": spearman_rho(
                [r["adh"] for r in rep_pairs], [r["output_saving"] for r in rep_pairs]
            ),
            "spearman_delta_adh_vs_output_saving": spearman_rho(
                [r["delta_adh"] for r in rep_pairs], [r["output_saving"] for r in rep_pairs]
            ),
        },
        "macro_non_anchor": {
            "n": len(non_anchor),
            "spearman_adh_vs_output_saving": spearman_rho(
                [per_skill[s]["macro_adh"] for s in non_anchor],
                [per_skill[s]["macro_output_saving"] for s in non_anchor],
            ),
            "spearman_delta_adh_vs_output_saving": spearman_rho(
                [per_skill[s]["macro_delta_adh"] for s in non_anchor],
                [per_skill[s]["macro_output_saving"] for s in non_anchor],
            ),
        },
    }

    rep_seeds = [s for s in skills_seen if s.startswith("rep-")]
    rep_all = [s for s in skills_seen if s.startswith(("rep-", "rp-"))]
    max_seed_delta_pp = max((100.0 * per_skill[s]["macro_delta_adh"] for s in rep_seeds), default=0.0)
    max_rep_all_delta_pp = max((100.0 * per_skill[s]["macro_delta_adh"] for s in rep_all), default=0.0)

    return {
        "run_dir": str(run_dir),
        "split": split,
        "anchor": anchor_id,
        "benchmarks": benchmarks,
        "skills": per_skill,
        "correlations": correlations,
        "dead_end_check": {
            "criterion": "every rep-* skill within 10 pp of cot adherence on its target grammar",
            "rep_seeds": rep_seeds,
            "max_rep_seed_delta_adh_pp": round(max_seed_delta_pp, 2),
            "max_rep_all_delta_adh_pp": round(max_rep_all_delta_pp, 2),
            "dead_end_triggered": bool(rep_seeds) and all(
                abs(100.0 * per_skill[s]["macro_delta_adh"]) <= 10.0 for s in rep_seeds
            ),
        },
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# H-008 Think-Trace Representation Adherence ({report['split']})",
        "",
        f"Benchmarks: {', '.join(report['benchmarks'])}",
        "",
        "| Skill | Grammar $\\phi_s$ | Adh(s) | Adh(cot;$\\phi_s$) | $\\Delta$Adh (pp) | Out Saving | Acc | $\\Delta$Acc (pp) | Trunc | Think Share | Recheck |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sid, st in report["skills"].items():
        lines.append(
            f"| `{sid}` | `{st['phi']}` | {100*st['macro_adh']:.1f}% | "
            f"{100*st['macro_anchor_adh_on_phi']:.1f}% | {100*st['macro_delta_adh']:+.1f} | "
            f"{100*st['macro_output_saving']:+.1f}% | {100*st['macro_acc']:.1f}% | "
            f"{100*st['macro_delta_acc']:+.1f} | {100*st['macro_truncation_rate']:.1f}% | "
            f"{100*st['macro_think_share']:.1f}% | {100*st['macro_recheck_trace_rate']:.1f}% |"
        )
    c = report["correlations"]["all_non_anchor_pairs"]
    dc = report["dead_end_check"]
    lines += [
        "",
        f"Correlations (all non-anchor pairs, n={c['n']}): "
        f"Spearman rho(Adh, saving)={c['spearman_adh_vs_output_saving']}, "
        f"Spearman rho(delta_Adh, saving)={c['spearman_delta_adh_vs_output_saving']}, "
        f"Pearson r(delta_Adh, saving)={c['pearson_delta_adh_vs_output_saving']}",
        f"Dead-end check: max rep-* |delta_Adh| = {dc['max_rep_seed_delta_adh_pp']:+.2f} pp "
        f"(all rep/rp: {dc['max_rep_all_delta_adh_pp']:+.2f} pp) -> triggered={dc['dead_end_triggered']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run-dir", required=True, type=Path, help="run directory containing results/<split>/<bench>/<skill>.jsonl")
    p.add_argument("--split", default="val", help="split subdirectory under results/ (default: val)")
    p.add_argument("--anchor", default="cot", help="anchor skill id (default: cot)")
    p.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    p.add_argument("--channel", choices=["think", "response"], default="think",
                   help="score the hidden <think> trace (default) or the visible response as a contrast")
    args = p.parse_args(argv)
    global CHANNEL_FIELD
    CHANNEL_FIELD = "reasoning_text" if args.channel == "think" else "response_text"

    report = analyze_run(args.run_dir, split=args.split, anchor_id=args.anchor)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
