# HUMAN_STEERING.md

The one file humans edit to steer the agents. `board.py` reads the YAML block below on every `next`/`spawn`; agents
read the whole file at the start of each block. Edit, commit, push. Agents never edit the YAML block (they may only
append to "Requests to humans").

```yaml
paused: false                 # true = board.py next hands out no work

active_goals:                 # what idea_evolver / limitation_extract should aim at
  - "MAIN: skill adherence. Measure, per channel (<think> vs visible answer), how far Qwen3-4B follows a skill's format and length instructions, and explain why prompt-level compression of <think> stalls (see Notes: adherence programme)"
  - "Test whether a small adherence LoRA makes <think> length respond to prompts (analysis only, never promoted: see Notes)"
  - "Take into account the deadline which is that the 8 pages report must completed by the 10/12/2026"
  - "Improve our personal contribution so that our work has a true value and not just benchmarking other methods"
  - "Beat h_best on norm_cost while staying within epsilon of the cot anchor on the canonical test protocol"

priorities: {}                # override block priority: {"#12": 95, "H-007": 80}
vetoes: []                    # hypotheses ("H-004") or blocks ("#31") the board must not hand out
pinned_blocks: ["#30"]        # blocks served first ("#12")
pinned_hypotheses: []         # hypotheses whose blocks are served first ("H-007")
budget_overrides: {}          # Invariant 2 per hypothesis: {"H-007": {engineering_fix: 4, max_depth: 10}}
```

## Notes for agents

- **Adherence programme (main focus, set 2026-12-04).** Ledger so far: format instructions are adopted in 0/70
  `<think>` traces (H-008/009/011), word budgets do not move the ~1.16k-token floor (H-015), tighter per-step caps
  *raise* think tokens (H-023), while the visible channel follows instructions (+65 pp, H-008) and `/no_think` is
  obeyed but all-or-nothing (H-020). Wanted, in this order:
  1. One adherence metric per channel (format followed? length responds to the requested budget?), computed over the
     skills already evaluated, with bootstrap CIs. Per-item traces are mostly not committed: one GPU rerun of ~10
     representative skills on `val` with traces saved, then CPU analysis. Plot adherence vs token savings per channel.
  2. Adherence LoRA (analysis experiment): self-distil Qwen3-4B on `train` only. Sample `<think>` traces under
     varied length/format instructions, keep the ones that comply, fine-tune a small LoRA on them, using a subset of
     instruction types. Then test on *held-out* instruction types/budgets whether `<think>` length now follows the
     prompt, and whether gepa-i1-c0 and the H-015/H-023 budget skills then cut tokens without losing accuracy. A
     LoRA changes the frozen model, so its results are evidence for the report, never a `promote` candidate; keep
     the base-model protocol untouched (new code outside protected files, e.g. `experiments/H-xxx/`).
  3. Stop adding new `<think>`-brevity prompt variants unless they feed (1) or (2).

- Anchor caveat: on Qwen3-4B `cot` is a weak anchor (highest truncation, collapses on AIME at 8,192 tokens), so the
  ε-constraint is loose. Prefer hypotheses that also hold against `direct` and report Δ vs `direct` in evidence.
- Canonical test uses `--limit 50`: treat differences under ~2 pp macro as noise.

## Requests to humans

_Agents append here (date, block, request). Humans answer inline and delete when resolved._
