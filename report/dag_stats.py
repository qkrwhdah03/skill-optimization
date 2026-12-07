"""Statistics of the autoresearch DAG for the report appendix (GitHub Issues labelled `autoresearch`).

    gh issue list --label autoresearch --state all --limit 500 --json number,title,state,labels,createdAt,closedAt,body > issues.json
    python report/dag_stats.py issues.json        # prints tables, writes report/dag_stats.json and report/fig_dag.tex
"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = {"limitation_extract", "idea_evolver", "subset_experiment", "critic_triage", "engineering_fix",
        "causal_ablation", "cross_review", "rebuttal", "canonical_eval"}


def meta(body: str) -> dict:
    m = re.search(r"<!-- autoresearch-block(.*?)-->", body or "", re.S)
    out = {}
    if not m:
        return out
    txt = m.group(1)
    for key in ("block", "hypothesis", "spawned_by", "depth"):
        mm = re.search(rf"^{key}:\s*(.+)$", txt, re.M)
        if mm:
            out[key] = mm.group(1).strip()
    dm = re.search(r"depends_on:\s*\[(.*?)\]", txt) or re.search(r"depends_on:\s*\n((?:\s*- *\d+\s*\n)+)", txt)
    out["depends_on"] = [int(x) for x in re.findall(r"\d+", dm.group(1))] if dm else []
    for key in ("agent", "family", "human"):
        mm = re.search(rf"^\s+{key}:\s*(.+)$", txt, re.M)
        if mm:
            out[key] = mm.group(1).strip()
    gm = re.search(r"^\s+gpu:\s*(\w+)", txt, re.M)
    out["gpu"] = gm and gm.group(1) == "true"
    return out


def main() -> int:
    issues = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    rows = []
    for i in issues:
        labels = [l["name"] for l in i["labels"]]
        m = meta(i.get("body", ""))
        blk = m.get("block") or next((l.split(":", 1)[1] for l in labels if l.startswith("block:")), "?")
        out = next((l.split(":", 1)[1] for l in labels if l.startswith("outcome:")), None)
        hyp = m.get("hypothesis") or next((l.split(":", 1)[1] for l in labels if l.startswith("hypothesis:")), "?")
        rows.append(dict(n=i["number"], block=blk, hyp=hyp, state=i["state"], outcome=out, gpu=m.get("gpu"),
                         family=m.get("family"), agent=m.get("agent"), human=m.get("human"),
                         spawned_by=m.get("spawned_by"), deps=m.get("depends_on", []),
                         depth=int(m["depth"]) if m.get("depth", "").isdigit() else None,
                         created=i["createdAt"], closed=i.get("closedAt")))
    rows.sort(key=lambda r: r["n"])
    n = len(rows)
    print(f"{n} blocks, issues #{rows[0]['n']}..#{rows[-1]['n']}, "
          f"{sum(r['state'] == 'CLOSED' for r in rows)} closed, {sum(r['state'] == 'OPEN' for r in rows)} open")
    t0 = min(datetime.fromisoformat(r["created"].replace("Z", "+00:00")) for r in rows)
    t1 = max(datetime.fromisoformat((r["closed"] or r["created"]).replace("Z", "+00:00")) for r in rows)
    print(f"span {t0:%Y-%m-%d %H:%M} -> {t1:%Y-%m-%d %H:%M} UTC ({(t1 - t0).total_seconds() / 86400:.1f} days)")

    by_block = Counter(r["block"] for r in rows)
    print("\nper block type: count (base/custom) | gpu | outcomes")
    stats = {}
    for b, c in by_block.most_common():
        oc = Counter(r["outcome"] or ("open" if r["state"] == "OPEN" else "none") for r in rows if r["block"] == b)
        gpu = sum(bool(r["gpu"]) for r in rows if r["block"] == b)
        stats[b] = dict(count=c, base=b in BASE, gpu=gpu, outcomes=dict(oc))
        print(f"  {b:24} {c:3} {'base' if b in BASE else 'CUSTOM':6} gpu {gpu:3} | " + ", ".join(f"{k} {v}" for k, v in oc.most_common()))

    by_hyp = Counter(r["hyp"] for r in rows)
    print("\nper hypothesis:", ", ".join(f"{h} {c}" for h, c in sorted(by_hyp.items())))
    fam = Counter(r["family"] for r in rows)
    print("author family:", dict(fam))
    hum = Counter(r["human"] for r in rows)
    print("human seat:", dict(hum))
    ag = Counter(r["agent"] for r in rows)
    print("agent tool:", dict(ag))

    spawned = [r for r in rows if r["spawned_by"] and r["spawned_by"] not in ("null", "None", "~")]
    print(f"\n{len(spawned)} blocks spawned by another block, {n - len(spawned)} seeded/auto (no spawned_by)")
    depth = Counter(r["depth"] for r in rows)
    print("depth:", dict(sorted((k, v) for k, v in depth.items() if k is not None)))
    edges = sum(len(r["deps"]) for r in rows)
    print(f"dependency edges: {edges}")
    hours = [(datetime.fromisoformat(r["closed"].replace("Z", "+00:00"))
              - datetime.fromisoformat(r["created"].replace("Z", "+00:00"))).total_seconds() / 3600
             for r in rows if r["closed"]]
    print(f"open->closed hours: median {st.median(hours):.1f}, p90 {sorted(hours)[int(0.9 * len(hours))]:.1f}")
    per_day = Counter(r["created"][:10] for r in rows)
    print("created per day:", dict(sorted(per_day.items())))

    res = dict(n=n, closed=sum(r["state"] == "CLOSED" for r in rows), blocks=stats, hyp=dict(by_hyp),
               family={str(k): v for k, v in fam.items()}, agent={str(k): v for k, v in ag.items()},
               spawned=len(spawned), depth={str(k): v for k, v in depth.items()}, edges=edges,
               median_hours=st.median(hours), per_day=dict(sorted(per_day.items())),
               rows=[{k: r[k] for k in ("n", "block", "hyp", "outcome", "family", "spawned_by", "deps", "state")} for r in rows])
    (OUT / "dag_stats.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    tot = Counter(r["outcome"] or ("open" if r["state"] == "OPEN" else "other") for r in rows)
    print("outcomes overall:", dict(tot))

    # stacked bar chart: block type x outcome
    order = [b for b, _ in by_block.most_common()][::-1]
    cats = [("good", "teal!70"), ("bad", "red!65"), ("done", "blue!45"), ("engineer", "orange!80"),
            ("other", "gray!40"), ("open", "white")]

    def cat(r):
        o = r["outcome"] or ("open" if r["state"] == "OPEN" else "other")
        return o if o in ("good", "bad", "done", "engineer", "open") else "other"

    L = [r"\begin{tikzpicture}",
         r"\begin{axis}[xbar stacked, width=0.62\textwidth, height=6.2cm, bar width=7pt, xmin=0, xmax=60,",
         "  symbolic y coords={" + ",".join(order) + "}, ytick=data,",
         "  yticklabels={" + ",".join(b.replace("_", r"\_") + (r"$^\ast$" if b not in BASE else "") for b in order) + "},",
         r"  tick label style={font=\scriptsize}, xlabel={blocks (GitHub issues)}, label style={font=\small},",
         r"  legend style={font=\scriptsize, at={(0.98,0.03)}, anchor=south east}, legend cell align=left,",
         r"  xmajorgrids, grid style={gray!20}, enlarge y limits=0.08]"]
    for c, col in cats:
        pts = " ".join(f"({sum(cat(r) == c for r in rows if r['block'] == b)},{b})" for b in order)
        L.append(f"\\addplot[fill={col}, draw=black!60] coordinates {{{pts}}};")
    L.append(r"\legend{good, bad, done, engineer, other, open}")
    L += [r"\end{axis}", r"\end{tikzpicture}"]
    (OUT / "fig_blocks.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
