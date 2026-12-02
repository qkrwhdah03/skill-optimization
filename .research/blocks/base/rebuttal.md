---
name: rebuttal
goal: Address reviewer objections with one targeted fix or validation run.
requires: {gpu: false, validity_mode: none, priority: 70}
inputs:
  - ledger/reviews/H-xxx-r<N>.md (request_changes) and the hypothesis branch
outputs:
  - the fix or the extra measurement, and an evidence row answering each objection
  - a new cross_review block (reviewer of a different family than the author)
exit: Every objection is answered by a change or a measurement and a follow-up cross_review is on the DAG.
next: [cross_review]
---

# rebuttal

One objection set, one targeted action. If answering needs a GPU, spawn this block with
`--gpu --min-vram-gb <n> --validity-mode proxy` (or spawn an `engineering_fix`). At most 2 rebuttals per hypothesis
(Invariant 2); after that a human decides in `HUMAN_STEERING.md`.
