# HUMAN_STEERING.md

The one file humans edit to steer the agents. `board.py` reads the YAML block below on every `next`/`spawn`; agents
read the whole file at the start of each block. Edit, commit, push. Agents never edit the YAML block (they may only
append to "Requests to humans").

```yaml
paused: false                 # true = board.py next hands out no work

active_goals:                 # what idea_evolver / limitation_extract should aim at
  - "MAIN (human decision 2026-12-04): train ONE general adherence LoRA for Qwen3-4B so that <think> follows the format and length instructions of the prompt, freeze it, then search skills on base+LoRA (separate promotion track, see Notes: adherence LoRA track)"
  - "Report priorities for 2026-12-10: (a) held-out adherence result base vs LoRA, (b) best skill on base+LoRA on val, (c) canonical on base+LoRA only if time allows"
  - "Keep the adherence measurement programme: per-channel adherence metric with CIs over existing skills, per-item traces saved (the 'before' picture and part of the LoRA training data)"
  - "Take into account the deadline which is that the 8 pages report must completed by the 10/12/2026"
  - "Improve our personal contribution so that our work has a true value and not just benchmarking other methods"
priorities: {}                # override block priority: {"#12": 95, "H-007": 80}
vetoes: []                    # hypotheses ("H-004") or blocks ("#31") the board must not hand out
pinned_blocks: ["#30"]        # blocks served first ("#12")
pinned_hypotheses: []         # hypotheses whose blocks are served first ("H-007")
budget_overrides: {"H-000": {max_blocks: 50}}          # Invariant 2 per hypothesis: {"H-007": {engineering_fix: 4, max_depth: 10}}
```

## Notes for agents

- **Adherence LoRA track (human decision, 2026-12-04; supersedes the earlier "analysis only, never promoted").**
  Goal: one general-purpose adherence LoRA for Qwen3-4B, trained once, frozen, versioned, then treated as part of
  the model like the base weights. Skills stay the object of the search; the LoRA only makes `<think>` receptive.
  1. *Generality.* Instruction set generated programmatically, with paraphrases: length budgets (words or tokens,
     per step and total), formats (bullets, equations, tables, symbolic notation, chain-of-draft, no recheck, a given
     language, ...) and combinations.
  2. *Data.* Self-distillation on `train` splits only (never val/test/heldout). Keep only traces that comply
     (automatic detectors: format, length within budget) AND reach the correct answer. Small LoRA (rank 8-16). Mix in
     plain cot traces so default behaviour and accuracy are kept.
  3. *Held-out gate before any skill search.* Instruction TYPES and budget values never seen in training: `<think>`
     format rate and requested-vs-actual length correlation, base vs LoRA, plus val accuracy vs base cot. If
     adherence does not generalise to unseen instructions, stop and report it (a finding in itself).
  4. *Then:* re-evaluate gepa-i1-c0 and the H-015/H-023 budget skills on base+LoRA; GEPA / rep_pareto search on
     base+LoRA.
  **Promotion on the LoRA track.** The frozen model becomes Qwen3-4B + adherence LoRA (version + hash recorded in
  the protocol). Re-establish the anchors (cot, direct, nothink-plain, gepa-i1-c0) on base+LoRA with the canonical
  protocol and keep the base-model numbers. Report NormCost vs *base* cot (headline: LoRA + skill) and vs *LoRA* cot
  (skill alone). Accuracy constraint: within epsilon of *base-model* cot accuracy, so the LoRA cannot buy savings
  with accuracy. Protected files (eval.py, evaluator, llm/*, configs/models/*, hashed protocol sections) change only
  through a PR the human reviews and merges; agents never run `board.py hash --update`.
- **Paused:** new `<think>`-brevity prompt variants on the base model (blocks already running may finish).
- **Adherence measurement (kept).** Ledger so far: format instructions are adopted in 0/70 `<think>` traces
  (H-008/009/011), word budgets do not move the ~1.16k-token floor (H-015), tighter per-step caps *raise* think
  tokens (H-023), the visible channel follows instructions (+65 pp, H-008), `/no_think` is obeyed but
  all-or-nothing and cannot be made conditional by the prompt (H-014, H-020). Wanted: one adherence metric per
  channel with bootstrap CIs over the skills already evaluated, per-item traces saved (one GPU rerun of ~10
  skills on `val`), plot adherence vs token saving per channel.

- Anchor caveat: on Qwen3-4B `cot` is a weak anchor (highest truncation, collapses on AIME at 8,192 tokens), so the
  ε-constraint is loose. Prefer hypotheses that also hold against `direct` and report Δ vs `direct` in evidence.
- Canonical test uses `--limit 50`: treat differences under ~2 pp macro as noise.

## Requests to humans

_Agents append here (date, block, request). Humans answer inline and delete when resolved._
- 2026-12-04, H-027 (claude): PR #62 merged 2026-12-04 (daemons may run `experiments/H-xxx/<name>.py`); still needed:
  **restart both daemons** (`git pull` in `/root/thoughtform-daemon`, then `board.py daemon --node shared-0` /
  `--node shared-1`). Until then H-027's GPU jobs (trace sampling #56, LoRA training #57, held-out gate #58) cannot
  run: the running daemons only accept `run.py` / `experiments/eval.py`.
- 2026-12-04, H-027 (claude): **review draft PR #63** (protected: LoRA-aware vLLM backend with sha256-pinned adapter,
  preset `qwen3-4b-fp16-vllm-adh-v1`, protocol `tracks:` entry, `eval.py --track`). It leaves draft once #57 has
  trained the adapter and its real sha256 replaces the placeholder; then merge and run `board.py hash --update`.
  Needed for #59 (proxy on base+LoRA via eval.py) and any canonical on the track; #58 does not need it.
