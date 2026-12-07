"""Write the pgfplots figures of the final report from committed result files (no plotting dependency).

    python report/make_figs.py        # writes report/fig_canonical.tex, report/fig_search.tex, report/fig_gates.tex

Sources: results/*_test_all12/summary.json (canonical test, 12 benchmarks, 550 items; already-committed summaries,
read only to describe results, never to select), ledger/H-014.md for the /no_think point, and
experiments/H-034/analysis/{search_points,gate_metric,cascade}.json.
"""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
AN = ROOT / "experiments" / "H-034" / "analysis"


def canonical_points() -> list[tuple[str, str, float, float]]:
    rows = {}
    for d in ("skillopt", "methods", "baselines2", "rep_pareto"):
        for e in json.loads((ROOT / f"results/{d}_4b_test_all12/summary.json").read_text(encoding="utf-8")):
            rows[e["skill_id"]] = e["benchmarks"]
    cot = rows["cot"]
    out = []
    for sid, bm in rows.items():
        acc = st.fmean(v["accuracy"] for v in bm.values())
        nc = st.fmean(v["avg_output_tokens"] / cot[k]["avg_output_tokens"] for k, v in bm.items())
        grp = ("anchor" if sid == "cot" else "hand" if sid in ("direct", "cod", "sot", "symbolic")
               else "rp" if sid.startswith("rp-") else "opt")
        out.append((sid, grp, nc, acc))
    out.append(("/no\\_think", "nothink", 0.193, 0.634))  # H-014 canonical test (#31), ledger/H-014.md
    return out


STYLE = {  # group -> (pgf mark options, legend)
    "anchor": ("mark=*, mark size=2.6pt, black", "CoT anchor"),
    "hand": ("mark=square*, mark size=2.2pt, blue!70!black", "Hand-written (direct, CoD, SoT, symbolic)"),
    "opt": ("mark=*, mark size=2.2pt, teal", "Instruction optimizers"),
    "rp": ("mark=triangle*, mark size=3pt, orange!90!black", "rep\\_pareto (ours)"),
    "nothink": ("mark=diamond*, mark size=3pt, red!80!black", "/no\\_think skill"),
}


def fig_canonical() -> str:
    pts = canonical_points()
    L = [r"\begin{tikzpicture}", r"\begin{axis}[width=0.93\columnwidth, height=6.2cm, xmode=log, xmin=0.15, xmax=1.15,",
         r"  ymin=0.58, ymax=0.77, xtick={0.2,0.3,0.5,0.7,1}, xticklabels={0.2,0.3,0.5,0.7,1},",
         r"  xlabel={NormCost (output tokens / CoT, log)}, ylabel={macro accuracy}, grid=major, grid style={gray!20},",
         r"  legend cell align=left, legend style={font=\tiny, at={(0.5,-0.30)}, anchor=north, legend columns=2, column sep=4pt},",
         r"  tick label style={font=\scriptsize}, label style={font=\small}]",
         r"\addplot[dashed, gray, forget plot] coordinates {(0.15,0.667) (1.15,0.667)};",
         r"\node[font=\tiny, gray, anchor=north west] at (axis cs:0.155,0.667) {CoT $-\varepsilon$ (feasibility)};"]
    for g, (opt, leg) in STYLE.items():
        c = " ".join(f"({nc:.3f},{acc:.3f})" for _, gg, nc, acc in pts if gg == g)
        L.append(f"\\addplot[only marks, {opt}] coordinates {{{c}}};\n\\addlegendentry{{{leg}}}")
    lab = {"gepa-i1-c0": ("east", "GEPA ($h_{best}$)"), "rp-i1-compress-c0": ("south west", "rep\\_pareto"),
           "cot": ("east", "CoT"), "direct": ("north east", "direct"), "cod": ("north", "CoD"),
           "/no\\_think": ("west", "/no\\_think"), "symbolic": ("south", "symbolic"),
           "mipro-i4-c0": ("east", "MIPROv2")}
    for sid, _, nc, acc in pts:
        if sid in lab:
            a, t = lab[sid]
            if sid == "/no\\_think":
                a = "south"
            L.append(f"\\node[font=\\tiny, anchor={a}, inner sep=2pt] at (axis cs:{nc:.3f},{acc:.3f}) {{{t}}};")
    L += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(L) + "\n"


SEARCH_GROUPS = [
    ("vague", "mark=*, mark size=1.6pt, blue!70!black", "vague (hand-written, instr.\\ optimizers)",
     lambda c: c == "hand-vague" or c.startswith("opt-")),
    ("seed", "mark=square*, mark size=1.8pt, red!80!black", "rep\\_pareto representation seeds",
     lambda c: c == "rp-representation-seed"),
    ("rp", "mark=triangle*, mark size=2.2pt, orange!90!black", "other rep\\_pareto candidates",
     lambda c: c.startswith("rp-") and c != "rp-representation-seed"),
]


def fit(ps):
    xs = [math.log(p["cost"]) for p in ps]
    ys = [100 * p["dacc"] for p in ps]
    mx, my = st.fmean(xs), st.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def fig_search() -> str:
    pts = [p for p in json.loads((AN / "search_points.json").read_text(encoding="utf-8")) if p["cat"] != "cot"]
    L = [r"\begin{tikzpicture}", r"\begin{groupplot}[group style={group size=2 by 1, horizontal sep=0.5cm, y descriptions at=edge left},",
         r"  width=0.5\textwidth, height=5.2cm, xmode=log, xmin=0.07, xmax=1.2, ymin=-30, ymax=10,",
         r"  xtick={0.1,0.2,0.5,1}, xticklabels={0.1,0.2,0.5,1}, grid=major, grid style={gray!20},",
         r"  tick label style={font=\scriptsize}, label style={font=\small}, title style={font=\small, yshift=-1ex},",
         r"  xlabel={NormCost (log)}]"]
    for i, (model, title) in enumerate((("base", "Qwen3-4B (base)"), ("v5", "Qwen3-4B + adherence LoRA v5"))):
        ps = [p for p in pts if p["model"] == model]
        a, b = fit(ps)
        opts = f"title={{{title}}}" + (r", ylabel={$\Delta$acc vs CoT (pp)}" if i == 0 else "")
        L.append(f"\\nextgroupplot[{opts}]")
        L.append(r"\addplot[gray!60, forget plot] coordinates {(0.07,0) (1.2,0)};")
        lo, hi = min(p["cost"] for p in ps), max(p["cost"] for p in ps)
        xs = [lo * (hi / lo) ** (k / 30) for k in range(31)]
        c = " ".join(f"({x:.4f},{a + b * math.log(x):.2f})" for x in xs)
        L.append(f"\\addplot[dashed, thick, gray, forget plot] coordinates {{{c}}};")
        L.append(f"\\node[font=\\tiny, gray!40!black, anchor=south east, align=right] at (rel axis cs:0.98,0.02) "
                 f"{{fit ${a:+.1f}{b:+.1f}\\ln c$\\\\halving: ${b * math.log(0.5):+.1f}$ pp}};")
        for _, opt, leg, pred in SEARCH_GROUPS:
            c = " ".join(f"({p['cost']:.4f},{max(-30, min(10, 100 * p['dacc'])):.2f})" for p in ps if pred(p["cat"]))
            L.append(f"\\addplot[only marks, {opt}{'' if i else ''}] coordinates {{{c}}};")
            if i == 1:
                L.append(f"\\addlegendentry{{{leg}}}")
    L[-1] = L[-1]  # legend on second panel
    L.insert(1, "")
    L += [r"\end{groupplot}", r"\end{tikzpicture}"]
    txt = "\n".join(L) + "\n"
    return txt.replace(r"\nextgroupplot[title={Qwen3-4B + adherence LoRA v5}",
                       r"\nextgroupplot[legend cell align=left, legend style={font=\scriptsize, at={(0.02,0.98)}, anchor=north west, legend columns=1}, title={Qwen3-4B + adherence LoRA v5}")


def fig_gates() -> str:
    g = json.loads((AN / "gate_metric.json").read_text(encoding="utf-8"))
    cas = json.loads((AN / "cascade.json").read_text(encoding="utf-8"))
    fam = {}
    for tag, s in g.items():
        fam.setdefault(tag.rsplit("-g", 1)[0].removeprefix("lora-").replace("base-a100", "base"), []).append(s)
    L = [r"\begin{tikzpicture}", r"\begin{axis}[width=\columnwidth, height=5.4cm, xmode=log, xmin=0.2, xmax=1.3, ymin=-20, ymax=4,",
         r"  xtick={0.2,0.3,0.5,0.7,1}, xticklabels={0.2,0.3,0.5,0.7,1}, grid=major, grid style={gray!20},",
         r"  xlabel={think tokens / CoT (log)}, ylabel={$\Delta$acc vs CoT (pp)},",
         r"  legend cell align=left, legend style={font=\tiny, at={(0.99,0.02)}, anchor=south east},",
         r"  tick label style={font=\scriptsize}, label style={font=\small}]",
         r"\addplot[gray!60, forget plot] coordinates {(0.2,0) (1.3,0)};"]
    xs = [0.2 * (1.3 / 0.2) ** (k / 30) for k in range(31)]
    L.append("\\addplot[dashed, thick, gray] coordinates {" + " ".join(f"({x:.4f},{0.4 + 6.1 * math.log(x):.2f})" for x in xs) + "};")
    L.append(r"\addlegendentry{v5 plug-in skills: $0.4+6.1\ln c$}")
    pts = []
    for f, ss in sorted(fam.items()):
        pts.append((f, st.fmean(s["ratio"] for s in ss), 100 * st.fmean(s["dacc"] for s in ss)))
    c = " ".join(f"({x:.3f},{y:.2f})" for _, x, y in pts)
    L.append(f"\\addplot[only marks, mark=*, mark size=2pt, red!80!black] coordinates {{{c}}};\\addlegendentry{{formats inside think (median ratio)}}")
    for f, x, y in pts:
        L.append(f"\\node[font=\\tiny, anchor=west] at (axis cs:{x:.3f},{y:.2f}) {{{f.replace('_', '-')}}};")
    cp = []
    for f in ("v5", "v6b", "v6c"):
        tags = [t for t in cas if t.rsplit("-g", 1)[0].removeprefix("lora-") == f]
        if not tags:
            continue
        i = 1  # B = 1000
        cp.append((f, st.fmean(cas[t][i]["cost_sum"] for t in tags), 100 * st.fmean(cas[t][i]["dacc"] for t in tags)))
    c = " ".join(f"({x:.3f},{y:.2f})" for _, x, y in cp)
    L.append(f"\\addplot[only marks, mark=triangle*, mark size=2.6pt, blue!70!black] coordinates {{{c}}};"
             r"\addlegendentry{cascade, abort at 1000 think tokens (sum ratio)}")
    for f, x, y in cp:
        L.append(f"\\node[font=\\tiny, anchor=north] at (axis cs:{x:.3f},{y:.2f}) {{{f}}};")
    L += [r"\end{axis}", r"\end{tikzpicture}"]
    return "\n".join(L) + "\n"


def main() -> int:
    (OUT / "fig_canonical.tex").write_text(fig_canonical(), encoding="utf-8")
    (OUT / "fig_search.tex").write_text(fig_search(), encoding="utf-8")
    (OUT / "fig_gates.tex").write_text(fig_gates(), encoding="utf-8")
    for sid, g, nc, acc in sorted(canonical_points(), key=lambda r: r[2]):
        print(f"{sid:20} {g:8} cost {nc:.3f} acc {acc:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
