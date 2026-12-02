# experiments/

| Path | Mutable? | What |
|---|---|---|
| `eval.py` | **no** (protected, SHA-256 in `.research/state.json`) | the only way measurements enter the loop: `proxy`, `canonical`, `score`, `hash` |
| `H-xxx/evals/*.json` | append-only | eval records: `proxy-*` (train/val vs h_best), `canonical-*` (test protocol, promotable), `legacy-*` (pre-framework results imported at genesis) |
| `H-xxx/skills/*.json` | yes | hand-designed skills for a hypothesis (same schema as `results/*/skills/*.json`) |

Mutable research code (new optimizers) lives in `thoughtform/optimizer/algorithms/`; see `AGENTS.md`.

Each record holds: `validity_mode`, `hypothesis`, `block`, `node`, `git_commit`, `eval_sha256`, the full
per-benchmark `summary` and `E` (macro accuracy, anchor-normalized cost, Δacc, feasibility). Proxy records add
`delta_pct` (cost %, accuracy pp, node-bound latency %) against the cached reference of that node
(`.research/baselines/<node>/`).
