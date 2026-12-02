# AGENTS.md: operating contract for every research agent

This file is the single contract for Claude Code (`CLAUDE.md` imports it), Codex CLI (reads `AGENTS.md`) and
Antigravity (`.agent/rules/autoresearch.md` points here). Humans steer through `HUMAN_STEERING.md`.

## The project in one paragraph

ThoughtForm (package `thoughtform`) searches for **reasoning skills** (an instruction + optional few-shot demos) that keep a frozen LLM
(Qwen3-4B, fp16, vLLM) accurate while generating fewer tokens, `<think>` included, across 12 reasoning benchmarks.
The objective (`.research/protocol.yaml`, `docs/skillopt.md` §1):

$$\min_s\ \mathrm{NormCost}(s)=\tfrac{1}{|B|}\textstyle\sum_b C_b(s)/C_b(\text{cot})\quad\text{s.t.}\quad \bar A(s)\ge \bar A(\text{cot})-\varepsilon$$

The current best `(h_best, E_best, C_best)` lives in `.research/state.json`. Every idea is a hypothesis card in
`ledger/H-xxx.md` and moves through a DAG of **blocks** (GitHub Issues), each defined in `.research/blocks/`.

## How you work (one block at a time)

1. `python .research/board.py next` atomically claims the best unblocked block **you are eligible for**
   (`refs/locks/block-N`) and prints its context prompt. **Do not pick work yourself.** No role is fixed per agent:
   every agent may take every block, except that a `cross_review` is only handed to a model family different from
   the hypothesis author's (the board skips it for you and another agent takes it). Set your identity once per
   session: `AUTORESEARCH_AGENT=<claude|antigravity|codex>` and `AUTORESEARCH_FAMILY=<anthropic|google|openai>`
   (the family of the *model* you run, e.g. Antigravity running a Claude model is `anthropic`).
2. Read **only**: this file, `HUMAN_STEERING.md`, the block spec (`.research/blocks/base|custom/<block>.md`) and
   `ledger/H-xxx.md`. Open code and results only as the block requires. Keep context lean.
3. Do what the block spec says, on a branch `h/H-xxx-<slug>`. GPU work always goes through
   `python .research/board.py run <N> -- <cmd>` (it leases a best-fit GPU, renews it, handles preemption). If no GPU
   is free, the board prints options: downscale to an idle smaller GPU, or leave the GPU block queued and ask the
   human to run `board.py next --cpu-only`.
4. **Finishing a block** (all four, in order):
   a. `python .research/board.py card append H-xxx --issue N --result "..." [--validity proxy|canonical|none] [--delta ...] [--artifacts ...]`
   b. Decide which future blocks this hypothesis actually needs and spawn them:
      `python .research/board.py spawn --block <name> --hypothesis H-xxx --goal "..." --depends-on N --spawned-by N`
      (fast path: skip `causal_ablation` when the change cannot alter what is measured beyond the claim; deep path:
      several parallel `causal_ablation` blocks gating `cross_review`).
   c. Commit and push your branch (code, `experiments/H-xxx/` records, the card).
   d. `python .research/board.py done N --outcome good|bad|engineer|done --summary "..."`
5. **Mid-work surprises.** If something unexpected blocks the scientific question (an optimizer collapsing to one
   prompt, truncation exploding, parse failures, OOM), do not hack around it blindly: commit the partial branch,
   spawn a prerequisite block (a base block, or a new reusable spec in `.research/blocks/custom/` copied from
   `_template.md`) with `--depends-on`, append evidence, then claim it or `done N --outcome engineer`.
6. If your session is about to hit its quota, append what you have to the card, push, and run
   `board.py release N` so a teammate can resume (locks also expire after 2 h).

## Running continuously (several agents in parallel, no duplicated planning)

Agents come and go (they run on our own computers, which sleep and do other things). Nothing central runs: every
decision happens inside whichever agent's `board.py next` call runs, deterministically and without tokens, against the
state on GitHub. On (re)connect, `next` first gives you back any open block you still hold on this machine, then the
best block you are eligible for. If the DAG is drained, the first agent to ask gets a single auto-spawned
`idea_evolver` block; agents asking at the same moment are serialized by a lock and simply wait. Locks of agents that
disappeared expire (2 h) and the block goes back to the pool. After `done`, ask the board again:

- `next` exit code **0**: a block was claimed. Do it.
- exit code **1** (nothing for you now) or **3** (`--wait` timed out): **stop and wait; do not invent work or
  re-plan.** If your harness has timed wake-ups (Claude Code `/loop` / scheduled wake-up), end the turn with a
  wake-up in 10–30 min and run `board.py next` again when it fires. Otherwise run
  `python .research/board.py next --wait --timeout 540` (it polls Git/Issues in the shell, zero tokens) and rerun it
  on exit code 3.
- exit code **2**: humans paused the loop (`HUMAN_STEERING.md`). Stop.

From a terminal instead of inside a session: `python .research/board.py work --agent claude` waits, launches a fresh
agent session per block (lean context) and repeats.

## Three hard invariants (enforced by board.py and CI; never work around them)

1. **Canonical promotion gate.** Only `board.py promote <record>` changes `(h_best, E_best, C_best)`, and only when:
   the record comes from `experiments/eval.py canonical` on a `canonical_certified` node; the eval SHA-256 (protocol
   + protected files) matches `state.json`; an approving `cross_review` exists from a **model family different from
   the card author**; and it strictly improves E_best (feasible, norm_cost lower by ≥ `min_improvement`).
2. **Anti-rabbit-hole budget.** Per hypothesis: ≤ 2 `engineering_fix`, ≤ 2 `rebuttal`, depth ≤ 8, ≤ 30 blocks
   (`protocol.yaml: budgets`). Only humans raise them (`HUMAN_STEERING.md: budget_overrides`).
3. **Human Card sync.** A block cannot close without a committed evidence row for it in `ledger/H-xxx.md`. Dead
   ends and partial traces are evidence too: record them.

## Scientific rules

- **Never read `test` or `heldout` outside `canonical_eval`.** Optimizers see only `train` (the loop guarantees it);
  selection and proxy evals use `train`/`val` (`experiments/eval.py proxy` refuses others).
- **Protected files are read-only for agents**: `experiments/eval.py`, `thoughtform/evaluator.py`,
  `thoughtform/skills.py`, `thoughtform/benchmarks/*.py`, `thoughtform/llm/*.py`, `configs/config.yaml`,
  `configs/models/*.yaml`, and the hashed sections of `.research/protocol.yaml`. Never run `board.py hash --update`.
  If one of them has a bug, write it under "Requests to humans" in `HUMAN_STEERING.md`.
- **Mutable research code**: new optimizers in `thoughtform/optimizer/algorithms/<name>.py`
  (`@register_optimizer`), hand-written skills in `experiments/H-xxx/skills/`, tests in `tests/`.
- Compare like with like: same preset, `max_tokens` (8192), seed and items. Report truncation with tokens. With
  ≤ 50 items per benchmark, 1 item ≈ 2 pp: say when a difference is noise.
- Before proposing a hypothesis, read the ledger (`board.py card new` runs a duplicate check). Do not repeat a
  dead end without stating what changed.
- Keep `python -m pytest -q` green.

## Human Card schema (`ledger/H-xxx.md`, CI-enforced)

Front matter: `id, title, status (proposed|active|promoted|frontier|done|dead-end|vetoed|superseded), created,
author, family, parents, tags`. Then exactly these sections, in order:

1. `## 1. High-Level Concept`: 2 plain-English sentences of intuition.
2. `## 2. Global Math / Delta Formula`: LaTeX of the exact change relative to $h_{\text{best}}$.
3. `## 3. Block History & Evidence Table`: one row per block (`board.py card append`): block, issue, agent
   (family), node, validity, result, Δ vs h_best, artifacts.
4. `## 4. Causal Takeaway`: why it worked, or the precise empirical/mathematical reason it failed.
5. `## 5. Live Frontier & Spawned Next Blocks`: open questions and active child blocks.

## Commands

```
python .research/board.py status | next [--cpu-only] [--launch] | claim N | renew N | release N | done N --outcome ...
python .research/board.py spawn ... | card new|append|status ... | review new ... | match N | run N -- <cmd>
python .research/board.py promote <record> | check | atlas | hash
python experiments/eval.py proxy|canonical|score ...      python run.py [--mock] ...      python -m pytest -q
```
Repo docs: `README.md` (framework), `docs/optimizers.md`, `docs/skillopt.md`, `docs/autoresearch.md` (this loop).
