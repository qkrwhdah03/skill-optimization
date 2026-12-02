---
name: causal_ablation
goal: Disable or replace the proposed mechanism under identical settings to isolate its causal contribution.
requires: {gpu: true, min_vram_gb: 16, validity_mode: proxy, priority: 45, checkpointable: true}
inputs:
  - the Good candidate and its exact configuration
  - ledger/H-xxx.md section 2 (which term of the delta formula is tested)
outputs:
  - the ablated variant (same seed, items, max_tokens, rounds) and its proxy record
  - evidence row "mechanism on vs off" with Δcost and Δacc
exit: The card states whether the gain is caused by the claimed mechanism and how much of it, or that something else explains it.
next: [cross_review]
---

# causal_ablation

**Purpose.** A win is only a contribution if it survives removing the thing we claim causes it.

## Procedure

1. Name the single mechanism to switch off (one per block; spawn parallel `causal_ablation` blocks for several).
   Typical mechanisms in this codebase: representation seeds vs wording-only seeds, anchor-normalized Pareto archive
   vs scalar selection, contrastive-failure feedback vs random failures, cosine edit budget vs unbounded rewrites,
   few-shot demos vs instruction only.
2. Expose it as an optimizer option (`--set optimizer.<flag>=...`) rather than a code fork, so the ablation is one
   config change.
3. Keep everything else identical: seed, preset, `max_tokens`, benchmarks, items, rounds, candidates per round.
4. Proxy-evaluate both final skills with `experiments/eval.py proxy` on the same split and limit (the cached
   reference makes them comparable). Evidence row: "on: ..., off: ..., attributable: ...".
