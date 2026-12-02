---
name: idea_evolver
goal: Read winning and failed traces R_<k in ledger/, synthesize evolved ideas I_k and mix them with fresh seeds H_0^(k) into the next hypothesis set H_k = I_k ∪ H_0^(k).
requires: {gpu: false, validity_mode: none, priority: 40}
inputs:
  - every ledger/ card (promoted, frontier, done, dead-end), state.json frontier_points, HUMAN_STEERING.md active_goals
outputs:
  - 2-4 new cards; at least one evolved (parents set) and at least one fresh seed (no parents)
  - the first block of each on the DAG
exit: New cards pass the duplicate check, each states its parents (or "fresh seed") and why it is not a re-run of a dead end.
next: [subset_experiment, limitation_extract]
---

# idea_evolver

$$\mathcal{H}_k = \mathcal{I}_k \cup \mathcal{H}_0^{(k)},\qquad \mathcal{I}_k = \mathrm{Evolve}(\mathbf{R}_{<k})$$

## Procedure

1. Build a table from the ledger: mechanism → outcome (section 4 of each card). Group dead ends by *why* they died.
2. **Evolve** ($\mathcal{I}_k$): rescue a dead end whose failure mechanism is now fixable; combine two
   complementary skills (they win on different benchmarks: compare `frontier_points` and per-benchmark tables);
   push a promoted mechanism further along its axis.
3. **Seed** ($\mathcal{H}_0^{(k)}$): at least one idea not derived from existing cards, so the search does not
   collapse onto variants of the current best.
4. Respect `HUMAN_STEERING.md` (active goals, vetoes, pinned hypotheses).
5. `board.py card new ...` for each (duplicate check), then `board.py spawn --block subset_experiment ...`.
