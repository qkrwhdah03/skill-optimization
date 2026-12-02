---
name: canonical_eval
goal: Run the authoritative benchmark on a canonical_certified GPU and, if the gate passes, monotonically promote (h_best, E_best, C_best).
requires: {gpu: true, min_vram_gb: 24, validity_mode: canonical, priority: 100, checkpointable: false}
inputs:
  - an approving cross_review from a different family (ledger/reviews/H-xxx-r*.md)
  - candidate skill json(s)
outputs:
  - experiments/H-xxx/evals/canonical-*.json (experiments/eval.py canonical)
  - if it improves E_best, .research/state.json updated by board.py promote and card status promoted
exit: The canonical record is committed; either the promotion succeeded or the card records why E_best was not improved.
next: [limitation_extract, idea_evolver]
---

# canonical_eval

**Invariant 1.** Only this block changes the frontier. The board picks a `canonical_certified` node and may preempt
a lower-priority checkpointable job on it (soft preemption: that job stops at its next round boundary).

## Procedure

1. Run (the protocol comes from `.research/protocol.yaml`; you cannot change split, limit, preset, `max_tokens`,
   seed or benchmarks):
   ```
   python .research/board.py run <N> -- python experiments/eval.py canonical --skill <skill.json> \
     --hypothesis H-xxx --block <N> --node <node>
   ```
2. `python .research/board.py promote experiments/H-xxx/evals/<record>.json`. The gate checks: canonical validity,
   certified node, eval SHA-256, approval from a different family, strict improvement of norm_cost while feasible.
   If it fails, keep the record as evidence and write why in the card.
3. Append evidence (canonical, macro acc, norm_cost, Δ vs E_best); commit `state.json`, the card and the record;
   `done`.
4. If promoted, spawn `limitation_extract` on the new h_best.
