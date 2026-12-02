---
name: limitation_extract
goal: Diagnose the theoretical or empirical bottlenecks of (h_best, E_best) and turn each into a grounded, falsifiable hypothesis card.
requires: {gpu: false, validity_mode: none, priority: 60}
inputs:
  - .research/state.json (h_best, E_best, frontier_points)
  - ledger card of h_best and the canonical eval record it points to (per-benchmark table)
  - the run dirs / items behind E_best (failures, truncations, longest correct traces)
outputs:
  - 1-3 new ledger/H-xxx.md cards (status proposed), each with concept + delta formula
  - one first block per new card on the DAG (usually subset_experiment)
  - evidence row on the card this block belongs to
exit: Every proposed hypothesis names (a) the measured symptom with numbers, (b) the mechanism believed to cause it, (c) the predicted change in macro_acc / norm_cost, and (d) the cheapest proxy experiment that could falsify it.
next: [subset_experiment, idea_evolver]
---

# limitation_extract

**Purpose.** Look at what currently wins and find *why it is not better*. CPU only: you read numbers and traces,
you do not run models.

## Procedure

1. Read `E_best.per_benchmark` in `.research/state.json` and the record in `C_best.eval_record`. Rank the
   benchmarks by (a) accuracy gap to the best skill on that benchmark in `frontier_points`, (b) share of the
   anchor-normalized cost, and (c) truncation rate.
2. Open the items behind the worst benchmarks (`<run_dir>/results/<bench>/<skill>.jsonl` when available): look for
   systematic failure modes (truncation at `max_tokens`, verification loops, answer-format misses, a reasoning
   representation that does not suit the task type).
3. Read `ledger/` (all statuses, especially `dead-end`) so you do not re-propose something already refuted.
4. For each limitation, create a card:
   `python .research/board.py card new --title "..." --concept "..." --math "..." --parents H-xxx`
   (the board refuses near-duplicates of existing cards; read them before using `--force`).
5. Spawn the first block of each new card:
   `python .research/board.py spawn --block subset_experiment --hypothesis H-new --goal "..." --spawned-by <this issue>`.

## Rubric

- Grounded: every claim cites a number from a record or an item id.
- Falsifiable: states the outcome that would make it a dead end.
- Cheap first: the first experiment fits a proxy eval (train/val, `--limit` ≤ 20, ≤ 5 benchmarks).
