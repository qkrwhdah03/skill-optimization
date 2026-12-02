"""Human Research Atlas: static Markdown pages (MkDocs + KaTeX + Mermaid) compiled with zero LLM tokens.

Views
    1. Frontier & Global Math      docs/atlas/index.md     state.json + promoted cards
    2. Hypothesis & Block DAG      docs/atlas/dag.md       GitHub Issues DAG (mermaid) + ledger lineage
    3. Works vs. Doesn't           docs/atlas/ledger.md    promoted/frontier cards vs dead ends
    4. Live Ops & Steering         docs/atlas/ops.md       refs/locks|leases|preempt, custom blocks, HUMAN_STEERING.md
Cards are copied to docs/atlas/cards/.
"""
from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

from . import dag as dagmod
from . import ledger
from .common import ROOT, compute_cfg, list_block_specs, protocol, state, steering

ATLAS = ROOT / "docs" / "atlas"


def _pct(x) -> str:
    return f"{100 * float(x):.2f}%" if x is not None else "—"


def _fmt_ts(t) -> str:
    try:
        return datetime.fromtimestamp(float(t), timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:  # noqa: BLE001
        return str(t)


def frontier_page(st: dict, cards: dict[str, ledger.Card]) -> str:
    proto = protocol()
    obj, canon = proto.get("objective") or {}, proto.get("canonical") or {}
    hb, eb = st.get("h_best") or {}, st.get("E_best") or {}
    lines = [
        "# 1 · Frontier & Global Math", "",
        f"_Compiled {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} from `.research/state.json` "
        "and `ledger/` (no LLM tokens)._", "",
        "## Objective", "",
        "We keep the target model $M$ fixed and search for a reasoning skill $s$ (instruction + optional demos):", "",
        r"$$\min_s \;\mathrm{NormCost}(s)=\frac{1}{|B|}\sum_{b\in B}\frac{C_b(s)}{C_b(\text{"
        + str(canon.get("anchor", "cot")) + r"})}\quad\text{s.t.}\quad \bar A(s)\ \ge\ \bar A(\text{"
        + str(canon.get("anchor", "cot")) + r"})-\varepsilon,\ \ \varepsilon=" + str(obj.get("epsilon")) + "$$", "",
        f"$C_b$ = `{obj.get('cost_metric')}` (includes `<think>` tokens). Canonical protocol: "
        f"`{canon.get('preset')}`, split `{canon.get('split')}`, `--limit {canon.get('limit')}`, "
        f"`max_tokens={canon.get('max_tokens')}`, seed {canon.get('seed')}, benchmarks `{canon.get('benchmarks')}`. "
        f"Promotion needs a norm_cost gain ≥ {obj.get('min_improvement')}.", "",
        "## Current best $h_{\\text{best}}$", "",
    ]
    if hb:
        card = cards.get(hb.get("hypothesis", ""))
        lines += [
            f"**`{hb.get('skill_id')}`** from [{hb.get('hypothesis')}](cards/{hb.get('hypothesis')}.md)"
            + (f" — {card.meta.get('title')}" if card else ""), "",
            "| Macro acc | Δacc vs anchor | Macro cost | norm_cost | Feasible | Items |",
            "|---:|---:|---:|---:|:---:|---:|",
            f"| {_pct(eb.get('macro_acc'))} | {100 * float(eb.get('delta_acc', 0)):+.2f} pp | "
            f"{eb.get('macro_cost')} | {eb.get('norm_cost')} | {'yes' if eb.get('feasible') else 'no'} | "
            f"{eb.get('n_items')} |", "",
        ]
        if card:
            lines += ["**Concept.** " + card.section(ledger.SECTIONS[0]), "",
                      "**Delta formula.**", "", card.section(ledger.SECTIONS[1]), ""]
    pts = st.get("frontier_points") or []
    if pts:
        front = set(st.get("frontier") or [])
        lines += ["## Pareto frontier (macro accuracy ↑, norm_cost ↓)", "",
                  "| Skill | Hypothesis | Macro acc | norm_cost | On frontier |", "|---|---|---:|---:|:---:|"]
        for p in sorted(pts, key=lambda p: p["norm_cost"]):
            lines.append(f"| `{p['skill_id']}` | [{p['hypothesis']}](cards/{p['hypothesis']}.md) | "
                         f"{_pct(p['macro_acc'])} | {p['norm_cost']:.4f} | {'★' if p['skill_id'] in front else ''} |")
        lines.append("")
    hist = st.get("history") or []
    if hist:
        first = hist[0]
        lines += ["## Promotion history (monotonic)", "", "| When | h_best | Hypothesis | norm_cost | Review |",
                  "|---|---|---|---:|---|"]
        for e in hist:
            lines.append(f"| {e.get('at')} | `{e.get('skill_id')}` | {e.get('hypothesis')} | {e.get('norm_cost')} | "
                         f"{'genesis' if e.get('genesis') else e.get('review')} |")
        lines += ["", f"Cumulative change since genesis: norm_cost {first.get('norm_cost')} → "
                      f"{hist[-1].get('norm_cost')}.", ""]
    return "\n".join(lines) + "\n"


def dag_page(blocks: list[dagmod.Block] | None, locks: set[int], cards: dict[str, ledger.Card]) -> str:
    dead = {h for h, c in cards.items() if c.status in ("dead-end", "vetoed")}
    lines = ["# 2 · Hypothesis & Dynamic Block DAG", "",
             "Legend: done (green) · active/locked (blue) · ready (amber) · blocked (grey) · dead end (red) · "
             "dashed = spawned mid-run.", ""]
    if blocks is None:
        lines += ["> The GitHub Issues DAG was not reachable while compiling (no `gh` auth). Lineage below comes "
                  "from the ledger only.", ""]
    elif blocks:
        lines += ["```mermaid", dagmod.mermaid(blocks, locks, dead), "```", ""]
        lines += ["| # | Block | Hypothesis | State | Outcome | Depends on |", "|---:|---|---|---|---|---|"]
        for b in blocks:
            lines.append(f"| {b.number} | `{b.block}` | {b.hypothesis} | {b.state} | {b.outcome or ''} | "
                         f"{', '.join('#' + str(d) for d in b.depends_on)} |")
        lines.append("")
    lines += ["## Hypothesis lineage", "", "```mermaid", "flowchart TD"]
    for c in cards.values():
        lines.append(f'  {c.id.replace("-", "_")}["{c.id}: {str(c.meta.get("title", ""))[:48]}<br/>({c.status})"]')
        for p in c.meta.get("parents") or []:
            lines.append(f"  {str(p).replace('-', '_')} --> {c.id.replace('-', '_')}")
    lines += ["```", ""]
    return "\n".join(lines) + "\n"


def ledger_page(cards: dict[str, ledger.Card]) -> str:
    works = [c for c in cards.values() if c.status in ("promoted", "frontier", "done")]
    fails = [c for c in cards.values() if c.status in ("dead-end", "vetoed", "superseded")]
    live = [c for c in cards.values() if c.status in ("proposed", "active")]
    def rows(cs):
        out = ["| Card | Status | Causal takeaway |", "|---|---|---|"]
        for c in cs:
            take = c.section(ledger.SECTIONS[3]).split("\n\n")[0].replace("\n", " ").replace("|", "\\|")
            out.append(f"| [{c.id}](cards/{c.id}.md) {c.meta.get('title')} | {c.status} | {take[:400]} |")
        return out
    return "\n".join(["# 3 · Works vs. Doesn't", "",
                      "So no idea is tried twice: verified wins and proven dead ends, with the mechanism.", "",
                      "## Works / measured", "", *rows(works), "", "## Dead ends & superseded", "", *rows(fails), "",
                      "## In flight", "", *rows(live), ""]) + "\n"


def ops_page(refs: dict | None) -> str:
    st = steering()
    lines = ["# 4 · Live Ops, Custom Blocks & Steering", ""]
    if refs is None:
        lines += ["> Remote refs were not reachable while compiling.", ""]
    else:
        lines += ["| Ref | Owner | Agent | Block | Node | Expires |", "|---|---|---|---|---|---|"]
        for ref, s in sorted(refs.items()):
            p = s.payload
            lines.append(f"| `{ref}` | {p.get('owner')}@{p.get('host')} | {p.get('agent', '')} | "
                         f"#{p.get('block', p.get('for_block', ''))} | {p.get('node', '')} | "
                         f"{_fmt_ts(p.get('expires_at'))}{' (expired)' if s.expired else ''} |")
        if not refs:
            lines.append("| _no live locks, leases or preemption signals_ | | | | | |")
        lines.append("")
    nodes = compute_cfg().get("nodes") or []
    lines += ["## Compute pool", "", "| Node | GPU | VRAM | Tier | Access | Certified |", "|---|---|---:|---|---|:---:|"]
    for n in nodes:
        lines.append(f"| `{n.get('id')}` | {n.get('gpu', '')} | {n.get('vram_gb')} | {n.get('cost_tier')} | "
                     f"{n.get('access')} | {'✓' if n.get('canonical_certified') else ''} |")
    lines += ["", "## Block library", "", "| Block | Kind | GPU | Goal |", "|---|---|:---:|---|"]
    for s in list_block_specs():
        lines.append(f"| `{s['name']}` | {s.get('kind')} | {'✓' if (s.get('requires') or {}).get('gpu') else ''} | "
                     f"{str(s.get('goal', '')).strip()[:160]} |")
    lines += ["", "## Human steering (`HUMAN_STEERING.md`)", "", "```yaml"]
    import yaml
    lines += [yaml.safe_dump({k: v for k, v in st.items()}, sort_keys=False).strip(), "```", ""]
    return "\n".join(lines) + "\n"


def build(blocks: list[dagmod.Block] | None, refs: dict | None, out: Path = ATLAS) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    cards = {c.id: c for c in ledger.all_cards()}
    locks = set()
    for ref in (refs or {}):
        if ref.startswith("refs/locks/block-"):
            locks.add(int(ref.rsplit("-", 1)[1]))
    pages = {
        "index.md": frontier_page(state(), cards),
        "dag.md": dag_page(blocks, locks, cards),
        "ledger.md": ledger_page(cards),
        "ops.md": ops_page(refs),
    }
    written = []
    for name, text in pages.items():
        p = out / name
        p.write_text(text, encoding="utf-8", newline="\n")
        written.append(p)
    cdir = out / "cards"
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir()
    for c in cards.values():
        text = c.path.read_text(encoding="utf-8")
        # Links inside cards are written relative to ledger/; rebase the common ones for the site.
        text = text.replace("](../experiments/", "](../../../experiments/").replace("](../results/", "](../../../results/")
        (cdir / c.path.name).write_text(text, encoding="utf-8", newline="\n")
        written.append(cdir / c.path.name)
    return written
