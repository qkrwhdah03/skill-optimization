"""Generate docs/img/architecture-{light,dark}.svg: the static "Global Overview" of the autoresearch architecture.

Same layout as the team's interactive diagram (3 layers x 2 components, 12 flows), with this project's facts.
Edit NODES / EDGES below and run:  python docs/img/make_architecture.py
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

W, H = 1200, 660
OUT = Path(__file__).resolve().parent

THEMES = {
    "light": {"bg": "#f8fafc", "node": "#ffffff", "stroke": "#cbd5e1", "edge_dim": "#cbd5e1", "text": "#0f172a",
              "muted": "#475569", "band": "#eef4fc", "band_border": "#dbe5f1", "flow": "#0f172a"},
    "dark": {"bg": "#0d1426", "node": "#151f38", "stroke": "#2c3e66", "edge_dim": "#253455", "text": "#e6edf7",
             "muted": "#93a4c4", "band": "#111a31", "band_border": "#1d2a48", "flow": "#ffffff"},
}

NODES = [
    dict(id="human_atlas", x=40, y=52, color="#38bdf8", badge="ZERO-TOKEN ATLAS",
         title="Human Research Atlas & Steering", sub="GitHub Pages + KaTeX · HUMAN_STEERING.md",
         bullets=["• Frontier & global math · hypothesis DAG · works vs. doesn't",
                  "• Live ops view + one-file steering (goals, vetoes, budgets)"]),
    dict(id="block_library", x=692, y=52, color="#a78bfa", badge="BASE + CUSTOM",
         title="Modular Block Library (.research/blocks/)", sub="9 ScientistTwo base blocks + agent-made custom blocks",
         bullets=["• limitation · subset · critic · fix · ablation · review · eval",
                  "• Agents load 1 spec per block; add custom blocks mid-run"]),
    dict(id="github_dag", x=40, y=266, color="#22d3ee", badge="DUAL-KEY CAS",
         title="GitHub Blackboard, Dynamic DAG & Dual-Key CAS", sub="Issues DAG · ledger/ · refs/locks & refs/leases",
         bullets=["• Atomic refs/locks/block-N (CAS, 0 wasted tokens, 2 h TTL)",
                  "• Issue DAG with depends-on edges + ledger/H-xxx.md cards"]),
    dict(id="agent_swarm", x=692, y=266, color="#10b981", badge="$0 API · CPU ONLY",
         title="Subscription Agent Swarm", sub="Claude Code · Antigravity · Codex (teammates' laptops)",
         bullets=["• Any agent takes any eligible block; review by another family",
                  "• Spawns next blocks, waits when idle, resumes on reconnect"]),
    dict(id="dynamic_broker", x=40, y=480, color="#f59e0b", badge="BEST-FIT + PREEMPT",
         title="Capability Matcher & Lease Engine (board.py)", sub="Best-Fit · Cost Escalation · Work-Stealing · Preempt",
         bullets=["• Smallest GPU that fits, cheapest tier first (shared → Colab)",
                  "• Shared-GPU work-stealing + soft preemption (refs/preempt/*)"]),
    dict(id="compute_pool", x=692, y=480, color="#fb7185", badge="3 HARD INVARIANTS",
         title="Compute Pool & 3 Hard Invariants", sub="2 shared TITAN RTX 24 GB · home RTX 2080S · Colab",
         bullets=["• Frozen, hashed experiments/eval.py; canonical test protocol",
                  "• Promotion gate · spawn budgets · Human Card sync"]),
]
NW, NH = 468, 142

EDGES = [
    ("human_atlas", "github_dag", "HUMAN_STEERING.md", "#38bdf8"),
    ("github_dag", "human_atlas", "GitHub Action → Atlas", "#38bdf8"),
    ("block_library", "agent_swarm", "Load 1 Block Spec", "#a78bfa"),
    ("agent_swarm", "block_library", "Commit Custom Block", "#10b981"),
    ("github_dag", "agent_swarm", "CAS Lock + Context", "#22d3ee"),
    ("agent_swarm", "github_dag", "Spawn DAG + Card", "#10b981"),
    ("github_dag", "dynamic_broker", "Live Leases & Specs", "#f59e0b"),
    ("dynamic_broker", "github_dag", "Lease / Preempt Refs", "#f59e0b"),
    ("agent_swarm", "dynamic_broker", "Step VRAM Request", "#f59e0b"),
    ("dynamic_broker", "compute_pool", "Dispatch / Migrate", "#fb7185"),
    ("compute_pool", "agent_swarm", "Metrics & Traces", "#fb7185"),
    ("compute_pool", "github_dag", "Frontier Update", "#fb7185"),
]

BANDS = [
    (18, "LAYER 1 · HUMAN INTERFACE & MODULAR SCIENTIFIC PALETTE"),
    (232, "LAYER 2 · GITHUB BLACKBOARD, DUAL-KEY CAS & SUBSCRIPTION AGENT SWARM"),
    (446, "LAYER 3 · CAPABILITY COMPUTE MATCHER & HETEROGENEOUS EXECUTION POOL"),
]

FONT = '-apple-system, BlinkMacSystemFont, &quot;Segoe UI&quot;, Roboto, Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace'


def edge_path(a: dict, b: dict) -> tuple[str, float, float]:
    """Port of the interactive diagram's routing (fixed anchor points per edge)."""
    k = (a["id"], b["id"])
    ax, ay, bx, by = a["x"], a["y"], b["x"], b["y"]
    if k in {("human_atlas", "github_dag"), ("block_library", "agent_swarm"), ("github_dag", "dynamic_broker")}:
        x = ax + 135
        return f"M {x} {ay + NH} L {x} {by}", x, (ay + NH + by) / 2 + 4
    if k in {("github_dag", "human_atlas"), ("agent_swarm", "block_library"), ("dynamic_broker", "github_dag"),
             ("compute_pool", "agent_swarm")}:
        x = ax + 335
        return f"M {x} {ay} L {x} {by + NH}", x, (ay + by + NH) / 2 + 4
    if k == ("github_dag", "agent_swarm"):
        y = ay + 46
        return f"M {ax + NW} {y} L {bx} {y}", (ax + NW + bx) / 2, y - 10
    if k == ("agent_swarm", "github_dag"):
        y = ay + 98
        return f"M {ax} {y} L {bx + NW} {y}", (ax + bx + NW) / 2, y + 18
    if k == ("agent_swarm", "dynamic_broker"):
        x1, y1, x2, y2 = ax + 48, ay + NH, bx + NW, by + 24
        return f"M {x1} {y1} C {x1} {y1 + 52}, {x2 + 65} {y2 - 22}, {x2} {y2}", 600, 432
    if k == ("dynamic_broker", "compute_pool"):
        y = ay + 76
        return f"M {ax + NW} {y} L {bx} {y}", (ax + NW + bx) / 2, y - 10
    if k == ("compute_pool", "github_dag"):
        x1, y1, x2, y2 = ax + 48, ay, bx + NW, by + NH - 14
        return f"M {x1} {y1} C {x1} {y1 - 45}, {x2 + 65} {y2 + 24}, {x2} {y2}", 600, 458
    raise KeyError(k)


def render(theme: str) -> str:
    t = THEMES[theme]
    colors = sorted({c for *_, c in EDGES})
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
           'aria-label="Autoresearch architecture: 3 layers, 6 components, 12 flows">',
           "<defs><style>",
           f".tier{{font-family:{FONT};font-size:10.5px;font-weight:700;letter-spacing:.08em;fill:{t['muted']}}}",
           f".title{{font-family:{FONT};font-size:14.5px;font-weight:700;fill:{t['text']}}}",
           f".sub{{font-family:{FONT};font-size:11.5px;fill:{t['muted']}}}",
           f".bul{{font-family:{FONT};font-size:11px;fill:{t['muted']}}}",
           f".lbl{{font-family:{FONT};font-size:10.5px;font-weight:600;text-anchor:middle}}",
           f".badge{{font-family:{MONO};font-size:10px;font-weight:700;fill:#fff;text-anchor:middle}}",
           "@keyframes flow{to{stroke-dashoffset:-28}}",
           ".flow{stroke-dasharray:8 6;animation:flow .9s linear infinite}",
           "</style>"]
    for i, c in enumerate(colors):
        out.append(f'<marker id="a{i}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" '
                   f'orient="auto-start-reverse"><path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{c}"/></marker>')
    out.append("</defs>")
    out.append(f'<rect width="{W}" height="{H}" rx="12" fill="{t["bg"]}"/>')
    for y, label in BANDS:
        out.append(f'<rect x="20" y="{y}" width="{W - 40}" height="192" rx="12" fill="{t["band"]}" '
                   f'stroke="{t["band_border"]}"/>')
        out.append(f'<text x="38" y="{y + 19}" class="tier">{escape(label)}</text>')
    nodes = {n["id"]: n for n in NODES}
    labels = []
    for a, b, label, c in EDGES:
        d, lx, ly = edge_path(nodes[a], nodes[b])
        out.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2.4" marker-end="url(#a{colors.index(c)})"/>')
        out.append(f'<path d="{d}" fill="none" stroke="{t["flow"]}" stroke-opacity=".45" stroke-width="2" class="flow"/>')
        labels.append((label, lx, ly, c))
    for n in NODES:
        x, y = n["x"], n["y"]
        out.append(f'<rect x="{x}" y="{y}" width="{NW}" height="{NH}" rx="12" fill="{t["node"]}" stroke="{n["color"]}" '
                   'stroke-width="2"/>')
        out.append(f'<rect x="{x}" y="{y}" width="{NW}" height="5" rx="3" fill="{n["color"]}" opacity=".95"/>')
        out.append(f'<text x="{x + 16}" y="{y + 30}" class="title">{escape(n["title"])}</text>')
        out.append(f'<text x="{x + 16}" y="{y + 49}" class="sub">{escape(n["sub"])}</text>')
        out.append(f'<line x1="{x + 16}" y1="{y + 62}" x2="{x + NW - 16}" y2="{y + 62}" stroke="{t["band_border"]}"/>')
        for i, bullet in enumerate(n["bullets"]):
            out.append(f'<text x="{x + 16}" y="{y + 84 + 20 * i}" class="bul">{escape(bullet)}</text>')
        bw = max(115, len(n["badge"]) * 6.8 + 18)
        bx, by = x + NW - bw - 12, y + NH - 28
        out.append(f'<rect x="{bx:.1f}" y="{by}" width="{bw:.1f}" height="20" rx="10" fill="{n["color"]}"/>')
        out.append(f'<text x="{bx + bw / 2:.1f}" y="{by + 13.5}" class="badge">{escape(n["badge"])}</text>')
    for label, lx, ly, c in labels:  # labels last so they sit above nodes and edges
        pw = len(label) * 6.3 + 14
        out.append(f'<rect x="{lx - pw / 2:.1f}" y="{ly - 11.5}" width="{pw:.1f}" height="17" rx="5" fill="{t["bg"]}" '
                   f'fill-opacity=".95" stroke="{c}" stroke-width=".9"/>')
        out.append(f'<text x="{lx}" y="{ly}" class="lbl" fill="{c}">{escape(label)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    for theme in THEMES:
        path = OUT / f"architecture-{theme}.svg"
        path.write_text(render(theme), encoding="utf-8", newline="\n")
        print(path)
