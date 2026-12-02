---
name: critic_triage
goal: Emit a 3-way verdict on a measured candidate (Bad = dead end, Engineer = targeted fix, Good = advance) and spawn the matching next blocks.
requires: {gpu: false, validity_mode: none, priority: 70}
inputs:
  - the proxy record(s) of the parent block
  - ledger/H-xxx.md
outputs:
  - verdict and reasoning in the evidence row
  - Bad → card status dead-end with the failure mechanism in section 4
  - Engineer → one engineering_fix block (budget-capped)
  - Good → the blocks this hypothesis actually needs (causal_ablation and/or cross_review, then canonical_eval)
exit: The verdict is recorded and the DAG reflects it (no hypothesis left without an open block or a final status).
next: [engineering_fix, causal_ablation, cross_review, canonical_eval]
---

# critic_triage

**Purpose.** Be the skeptic before more compute is spent.

## Verdict rules (accuracy-constrained compression)

- **Bad**: the candidate is far outside the accuracy constraint (Δacc < −(ε + 0.12) vs the anchor on the proxy), or
  costs more than h_best with no accuracy gain, *and* you can state why (section 4, Causal Takeaway).
  `board.py card status H-xxx dead-end`, then `board.py done <N> --outcome bad`.
- **Engineer**: the idea is plausible but the measurement is broken: truncation spikes, answer-format failures,
  optimizer collapse, crashes, empty generations. Spawn one `engineering_fix` (at most 2 per hypothesis; the board
  enforces the budget).
- **Good**: feasible on the proxy (Δacc ≥ −ε) and cheaper than h_best (`E_vs_reference.norm_cost` < 1), or clearly
  more accurate at equal cost. Choose the path:
  - *Fast path*: the change cannot alter what is measured beyond the claim (e.g. a pure refactor or speedup of
    the search code) → `cross_review` → `canonical_eval`.
  - *Deep path*: a new mechanism (representation, operator, selection rule) → one or more `causal_ablation` blocks
    in parallel, all gating `cross_review`, then `canonical_eval`.

## Rubric

- Look at per-benchmark numbers, not only macro means. With ≤ 50 items per benchmark one item is ≈ 2 pp: say when a
  delta is within noise.
