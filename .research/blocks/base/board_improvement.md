---
name: board_improvement
goal: Fix a reported coordination failure of the board once, for every agent, without touching the hard invariants.
requires: {gpu: false, min_vram_gb: 0, validity_mode: none, priority: 75, checkpointable: false}
inputs:
  - the block issue and its friction comments (one per agent that hit the problem)
  - ledger/H-000.md (past fixes; do not undo one without saying why)
  - .research/board.py, .research/boardlib/, AGENTS.md, docs/autoresearch.md, tests/test_autoresearch.py
outputs:
  - a failing test that reproduces the friction, then the smallest change that makes it pass
  - AGENTS.md / docs/autoresearch.md updated when agent behaviour changes
  - a PR to main (board code only takes effect for everyone from main), and a cross_review block on it
  - evidence row on ledger/H-000.md
exit: The friction is reproduced by a test that now passes, `python -m pytest -q` is green, the PR is open, and a cross_review from another model family is spawned on it.
next: [cross_review]
---

# board_improvement

**Purpose.** The board is the protocol all agents share. When it makes agents idle, duplicate each other's reasoning,
fight over a GPU, lose results, or hand a review to the wrong agent, fix it here once instead of every agent working
around it in its own session. Two goals decide every design choice:

1. **Less redundant reasoning:** one agent plans, fixes or reviews a thing; the others reuse the result (cards,
   records, friction comments) instead of rediscovering it.
2. **Smooth collaboration:** shared GPUs stay busy with the most useful job, ideas reach an agent that can run them,
   reviews reach an eligible family, and nobody waits without a reason.

## Procedure

1. Read every friction comment on the issue: they are independent reports of the same problem. If they describe
   different problems, split them (`board.py friction --key <new-slug>`) and fix only this one.
2. Reproduce the failure as a test in `tests/test_autoresearch.py` (CLI tests run `board.py` against a local bare
   remote and `AUTORESEARCH_DAG=local`; see the existing `_board` helper). It must fail before your change.
3. Make the smallest change in `.research/board.py` / `.research/boardlib/` that makes it pass. Keep the board
   deterministic and token-free: rules over judgment, and every new knob a named constant or a HUMAN_STEERING key.
4. Update `AGENTS.md` (the contract) and `docs/autoresearch.md` if what agents should do changes. Keep it short.
5. Branch `board/<slug>`, run `python -m pytest -q`, push, open a PR to `main`, spawn
   `cross_review --hypothesis H-000 --depends-on <this issue>` (another family reviews the diff), append evidence to
   `ledger/H-000.md`, `done`.

## Never (humans only)

- Weaken or bypass the three hard invariants (canonical promotion gate, anti-rabbit-hole budgets, Human Card sync),
  the eval hash, or the protected-file list. If the friction comes from one of them, write it under "Requests to
  humans" in `HUMAN_STEERING.md` and close the block with `--outcome engineer`.
- Edit the YAML block of `HUMAN_STEERING.md`.
- Merge your own PR.
