"""H-034 report figure: accuracy-cost trade-off of every search candidate (train split), base vs v5 LoRA.

Reads analysis/search_points.json, writes analysis/fig_tradeoff.svg (no plotting dependency). Two panels sharing the
y axis; x = NormCost on a log scale; grey line = per-model fit dAcc = a + b ln(cost); markers by candidate type
(shape + colour, legend above the panels).

    python experiments/H-034/analysis/plot_tradeoff.py
"""
from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = [  # (label, colour, shape, predicate on category)
    ("Vague (hand-written, instruction optimizers)", "#257de0", "circle",
     lambda c: c == "hand-vague" or c.startswith("opt-")),
    ("Representation seeds (rep_pareto)", "#f47230", "square", lambda c: c == "rp-representation-seed"),
    ("Other rep_pareto candidates", "#00b894", "triangle",
     lambda c: c.startswith("rp-") and c != "rp-representation-seed"),
]
W, H = 900, 430
PANEL_W, PANEL_H, TOP, LEFT, GAP = 380, 300, 80, 70, 60
XMIN, XMAX, YMIN, YMAX = 0.07, 1.2, -30, 10
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def fit(ps):
    xs = [math.log(p["cost"]) for p in ps]; ys = [100 * p["dacc"] for p in ps]
    mx, my = st.fmean(xs), st.fmean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def marker(shape, x, y, color):
    ring = 'stroke="#ffffff" stroke-width="1.5"'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" {ring}/>'
    if shape == "square":
        return f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1" fill="{color}" {ring}/>'
    return f'<path d="M{x:.1f},{y - 6:.1f} L{x + 5.5:.1f},{y + 4:.1f} L{x - 5.5:.1f},{y + 4:.1f} Z" fill="{color}" {ring}/>'


def panel(ox, title, ps, ylabels):
    sx = lambda c: ox + PANEL_W * (math.log(c) - math.log(XMIN)) / (math.log(XMAX) - math.log(XMIN))
    sy = lambda d: TOP + PANEL_H * (YMAX - d) / (YMAX - YMIN)
    out = [f'<text x="{ox}" y="{TOP - 14}" font-size="14" font-weight="600" fill="{TEXT}">{title}</text>']
    for d in range(YMIN, YMAX + 1, 5):
        out.append(f'<line x1="{ox}" x2="{ox + PANEL_W}" y1="{sy(d):.1f}" y2="{sy(d):.1f}" stroke="{GRID}" stroke-width="1"/>')
        if ylabels:
            out.append(f'<text x="{ox - 8}" y="{sy(d) + 4:.1f}" font-size="11" text-anchor="end" fill="{MUTED}">{d:+d}</text>')
    out.append(f'<line x1="{ox}" x2="{ox + PANEL_W}" y1="{sy(0):.1f}" y2="{sy(0):.1f}" stroke="#9a9a9a" stroke-width="1"/>')
    for c in (0.1, 0.2, 0.5, 1.0):
        out.append(f'<line x1="{sx(c):.1f}" x2="{sx(c):.1f}" y1="{TOP}" y2="{TOP + PANEL_H}" stroke="{GRID}" stroke-width="1"/>')
        out.append(f'<text x="{sx(c):.1f}" y="{TOP + PANEL_H + 16}" font-size="11" text-anchor="middle" fill="{MUTED}">{c:g}</text>')
    a, b = fit(ps)
    lo, hi = min(p["cost"] for p in ps), max(p["cost"] for p in ps)  # no extrapolation beyond the data
    xs = [lo * (hi / lo) ** (i / 60) for i in range(61)]
    pts = " ".join(f"{sx(x):.1f},{sy(a + b * math.log(x)):.1f}" for x in xs if YMIN <= a + b * math.log(x) <= YMAX)
    out.append(f'<polyline points="{pts}" fill="none" stroke="#9a9a9a" stroke-width="2" stroke-dasharray="5 4"/>')
    half = b * math.log(0.5)
    out.append(f'<text x="{ox + PANEL_W - 4}" y="{TOP + PANEL_H - 8}" font-size="11" text-anchor="end" fill="{MUTED}">'
               f'fit: {a:+.1f} {b:+.1f}·ln(cost) pp; halving tokens {half:+.1f} pp</text>')
    for _label, color, shape, pred in GROUPS:
        for p in ps:
            if pred(p["cat"]):
                d = max(YMIN, min(YMAX, 100 * p["dacc"]))
                out.append(f'<g><title>{p["run"]} / {p["skill"]}: {100 * p["dacc"]:+.1f} pp at {p["cost"]:.2f} of cot</title>'
                           + marker(shape, sx(p["cost"]), sy(d), color) + "</g>")
    out.append(f'<text x="{ox + PANEL_W / 2}" y="{TOP + PANEL_H + 36}" font-size="12" text-anchor="middle" fill="{TEXT}">'
               f'output tokens / cot (log scale)</text>')
    return out


def main() -> int:
    pts = [p for p in json.loads((HERE / "search_points.json").read_text(encoding="utf-8")) if p["cat"] != "cot"]
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    lx = LEFT
    for label, color, shape, _ in GROUPS:
        svg.append(marker(shape, lx + 6, 24, color))
        svg.append(f'<text x="{lx + 16}" y="28" font-size="12" fill="{TEXT}">{label}</text>')
        lx += 16 + 6.1 * len(label) + 30
    nb = sum(p["model"] == "base" for p in pts); nv = sum(p["model"] == "v5" for p in pts)
    svg += panel(LEFT, f"Base Qwen3-4B ({nb} candidates)", [p for p in pts if p["model"] == "base"], True)
    svg += panel(LEFT + PANEL_W + GAP, f"Qwen3-4B + adherence LoRA v5 ({nv} candidates)",
                 [p for p in pts if p["model"] == "v5"], True)
    svg.append(f'<text x="18" y="{TOP + PANEL_H / 2}" font-size="12" fill="{TEXT}" text-anchor="middle" '
               f'transform="rotate(-90 18 {TOP + PANEL_H / 2})">accuracy vs cot (pp)</text>')
    svg.append("</svg>")
    (HERE / "fig_tradeoff.svg").write_text("\n".join(svg), encoding="utf-8")
    print("wrote", HERE / "fig_tradeoff.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
