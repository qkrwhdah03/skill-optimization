# HUMAN_STEERING.md

The one file humans edit to steer the agents. `board.py` reads the YAML block below on every `next`/`spawn`; agents
read the whole file at the start of each block. Edit, commit, push. Agents never edit the YAML block (they may only
append to "Requests to humans").

```yaml
paused: false                 # true = board.py next hands out no work

active_goals:                 # what idea_evolver / limitation_extract should aim at
  - "Improve our personal contribution so that our work has a true value and not just benchmarking other methods"
  - "Take into account the deadline which is that the 8 pages report must completed by the 10/12/2026"
  - "Beat h_best on norm_cost while staying within epsilon of the cot anchor on the canonical test protocol"
  - "Finish rep_pareto (H-007): canonical eval of its best skills, then causal ablation of representation seeding"

priorities: {}                # override block priority: {"#12": 95, "H-007": 80}
vetoes: []                    # hypotheses ("H-004") or blocks ("#31") the board must not hand out
pinned_blocks: ["#30"]        # blocks served first ("#12")
pinned_hypotheses: []         # hypotheses whose blocks are served first ("H-007")
budget_overrides: {}          # Invariant 2 per hypothesis: {"H-007": {engineering_fix: 4, max_depth: 10}}
```

## Notes for agents

- Anchor caveat: on Qwen3-4B `cot` is a weak anchor (highest truncation, collapses on AIME at 8,192 tokens), so the
  ε-constraint is loose. Prefer hypotheses that also hold against `direct` and report Δ vs `direct` in evidence.
- Canonical test uses `--limit 50`: treat differences under ~2 pp macro as noise.

## Requests to humans

_Agents append here (date, block, request). Humans answer inline and delete when resolved._
