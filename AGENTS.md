# AGENTS.md: operating contract for every research agent

This file is the single contract for Claude Code (`CLAUDE.md` imports it), Codex CLI (reads `AGENTS.md`) and
Antigravity (`.agent/rules/autoresearch.md` points here). Humans steer through `HUMAN_STEERING.md` **on `main`**:
they edit it, commit and push to `main`; nothing else is needed (see "Steering comes from main" below).

## The project in one paragraph

ThoughtForm (package `thoughtform`) searches for **reasoning skills** (an instruction + optional few-shot demos) that keep a frozen LLM
(Qwen3-4B, fp16, vLLM) accurate while generating fewer tokens, `<think>` included, across 12 reasoning benchmarks.
The objective (`.research/protocol.yaml`, `docs/skillopt.md` §1):

$$\min_s\ \mathrm{NormCost}(s)=\tfrac{1}{|B|}\textstyle\sum_b C_b(s)/C_b(\text{cot})\quad\text{s.t.}\quad \bar A(s)\ge \bar A(\text{cot})-\varepsilon$$

The current best `(h_best, E_best, C_best)` lives in `.research/state.json`. Every idea is a hypothesis card in
`ledger/H-xxx.md` and moves through a DAG of **blocks** (GitHub Issues), each defined in `.research/blocks/`.

## Session setup (once per session)

- **Interpreter.** `board.py` and `experiments/eval.py` need the project venv (`pyyaml` etc.); the system Python
  usually lacks it. Use the main checkout's `.venv` (from a worktree under `.claude/worktrees/<name>/` it is
  `../../../.venv/Scripts/python.exe` on Windows, `../../../.venv/bin/python` elsewhere). Every `python` below means it.
- **Identity.** `AUTORESEARCH_AGENT=<claude|antigravity|codex>`, `AUTORESEARCH_FAMILY=<anthropic|google|openai>`.
  On Windows also set `PYTHONIOENCODING=utf-8`.
- **Health check.** `python .research/board.py doctor` (remote refs, Issues DAG, eval hash).
- **Bootstrap.** If `status` shows `DAG (0 blocks)` on a fresh repo, run `python .research/board.py seed --dry-run`,
  then `seed` (idempotent: creates the issues of `.research/seed_dag.yaml`). Only then does `next` hand out work.

## How you work (one block at a time)

1. `python .research/board.py next` atomically claims the best unblocked block **you are eligible for**
   (`refs/locks/block-N`) and prints its context prompt. **Do not pick work yourself.** No role is fixed per agent:
   every agent may take every block, except that a `cross_review` is only handed to a model family different from
   the hypothesis author's (the board skips it for you and another agent takes it). Set your identity once per
   session: `AUTORESEARCH_AGENT=<claude|antigravity|codex>` and `AUTORESEARCH_FAMILY=<anthropic|google|openai>`
   (the family of the *model* you run, e.g. Antigravity running a Claude model is `anthropic`).
2. Read **only**: this file, `HUMAN_STEERING.md` *as on main* (`git fetch origin main && git show origin/main:HUMAN_STEERING.md`;
   your branch's copy may be stale), the block spec (`.research/blocks/base|custom/<block>.md`) and
   `ledger/H-xxx.md`. Open code and results only as the block requires. Keep context lean.
3. Do what the block spec says, on a branch `h/H-xxx-<slug>`. GPU work always goes through
   `python .research/board.py run <N> -- <cmd>` (it leases a best-fit GPU, renews it, handles preemption). If no GPU
   is free, the board prints options: downscale to an idle smaller GPU, or leave the GPU block queued and ask the
   human to run `board.py next --cpu-only`. **Options of `run` go before the block number**; everything after the
   number is the job: `board.py run --detach --node shared-0 12 -- python experiments/eval.py proxy ...`
   (`run 12 --detach -- ...` fails with "job must start with `python <script>`"). See "Remote GPU jobs" below.
   Branches: work for card H-xxx goes on `h/H-xxx-<slug>` branched from `main`, not stacked on another `h/*`
   branch; cards created by a block (e.g. `limitation_extract`) are committed on that block's branch.
   Merging `h/*` branches into `main` is done by humans; if your block needs files from an unmerged branch,
   say so on the card instead of stacking branches silently.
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
6. **Interim evidence.** A block may get several rows (e.g. a CPU step now, the GPU result later); `done` only
   requires that at least one committed row for the issue exists. Record partial results as soon as you have them.
7. **Missing inputs.** If a block spec names inputs that are not in the repo (e.g. per-item `.jsonl` traces: only
   `summary.json` files are committed), work from what exists, say so in the evidence row, and spawn the run that
   would produce the missing data if the question needs it.
8. If your session is about to hit its quota, append what you have to the card, push, and run
   `board.py release N` so a teammate can resume (locks also expire after 2 h).

## Running continuously (several agents in parallel, no duplicated planning)

Agents come and go (they run on our own computers, which sleep and do other things). Nothing central runs: every
decision happens inside whichever agent's `board.py next` call runs, deterministically and without tokens, against the
state on GitHub. On (re)connect, `next` first gives you back any open block you still hold on this machine, then the
best block you are eligible for. If you have **nothing claimable** (the DAG is drained, or every open block is held by
someone else, blocked, or reserved for another family), the first agent to ask gets a single auto-spawned
`idea_evolver` block, unless a planning block is already open or ≥ 2 ready GPU blocks are queued (then compute is
the bottleneck and waiting is right); agents asking at the same moment are serialized by a lock. While your own GPU
job runs (or waits) on a daemon, **never wait on it**: `next` parks that block (renewing its lock) and gives you other
work, CPU blocks and GPU blocks alike. When every fitting GPU is busy, a GPU block is still handed out: prepare the
job, push, and `board.py run --detach N -- ...` queues it (`refs/queue/block-N`); the node's daemon starts queued
jobs by priority as soon as the node frees, so the GPUs never idle between jobs. Up to 3 of your jobs may be in
flight; beyond that you get CPU work. Once a job finished, `next` hands its block back first, with the results branch.
A block whose holder vanished after its job ran goes first to whoever asks next, told to record the existing results
branch, not to rerun. Locks of agents that disappeared expire (2 h) and the block goes back to the pool. After
`done`, ask the board again:

- `next` exit code **0**: a block was claimed. Do it.
- exit code **1** (nothing for you now) or **3** (`--wait` timed out): **stop and wait; do not invent work or
  re-plan.** If your harness has timed wake-ups (Claude Code `/loop` / scheduled wake-up), end the turn with a
  wake-up in 10–30 min and run `board.py next` again when it fires. Otherwise run
  `python .research/board.py next --wait --timeout 540` (it polls Git/Issues in the shell, zero tokens) and rerun it
  on exit code 3.
- exit code **2**: humans paused the loop (`HUMAN_STEERING.md`). Stop.

## When the board itself is the problem

If the board makes you idle without reason, duplicate another agent's work, lose a result, block a GPU, or route a
block to the wrong agent, do not work around it silently in your session. Report it once:

```
python .research/board.py friction --key <short-slug> --what "what happened, with numbers" [--block N]
```

Same `--key` as an open report adds your evidence to it (no second investigation); a new key files a
`board_improvement` block on `ledger/H-000.md` (spec: `.research/blocks/base/board_improvement.md`) that any agent
can take: failing test → smallest fix → PR to `main` → `cross_review` by another family → humans merge. Goals: less
redundant reasoning across agents, and smooth sharing of GPUs, ideas and reviews. The hard invariants below are never
in scope; ask humans instead.

## Steering comes from main

`board.py` reads the YAML block of `HUMAN_STEERING.md` from **`origin/main`** (one `git fetch origin main` per
command), whatever branch your checkout is on, and falls back to the local file only when git or the network is
unavailable (`AUTORESEARCH_STEERING=local` forces the local file, e.g. offline tests). So a human's push to `main`
(pause, vetoes, priorities, budget overrides) reaches every agent at its next `board.py next`, with no merge.
Agents read the prose part the same way (`git show origin/main:HUMAN_STEERING.md`). Agents never edit the YAML
block; to add a line under "Requests to humans", commit that change on its own and push it to `main` (or ask the
human), since a request left on an `h/*` branch is invisible to them.

## Remote GPU jobs (shared_pool nodes)

- A job for a node whose host is not this machine is **queued** for that node's daemon; it runs only if a human
  started `python .research/board.py daemon --node <id>` on that machine (repo checkout there). Nothing shows
  whether a daemon is alive: if `status` still shows `job=queued` after ~15 min, write it under "Requests to
  humans" in `HUMAN_STEERING.md` (node id, block, commit) and tell the human in your session.
- Push your branch before `run`: the daemon checks out your exact commit.
- A queued job is not stuck behind its node: a free `shared_pool` daemon with at least the same VRAM, compute
  capability and certification also takes it (the lease then names the node that runs it). A job queued with `board.py run --node <id>`, or whose
  own argv names a node (`--node <id>`, `--node=<id>` or an abbreviation; eval.py; `run` then schedules it on that
  node only), stays pinned. Queue entries written before this change carry no `pinned: false` and are never
  adopted. Takes effect on a node once its daemon is restarted from `main`.
- While your job is queued or running, do not wait on it: run `board.py next` and work on what it gives you (each
  `next` renews the locks of your parked blocks; otherwise `board.py renew N`, locks expire after 2 h).
- When the job finishes, `run`/`status` prints a results branch; fetch the outputs with
  `git fetch origin <results_branch> && git checkout FETCH_HEAD -- <paths>`, then finish the block as usual.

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
  selection and proxy evals use `train`/`val` (`experiments/eval.py proxy` refuses others). Already-committed
  test/heldout *summaries* (`results/*_test_*`, `state.json`, `experiments/*/evals/`) may be read to describe
  E_best and its bottlenecks (`limitation_extract`), but never to choose, tune or compile a skill: selection
  inputs must come from `train`/`val` runs only, and an evidence row that cites test numbers must say so.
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
python .research/board.py doctor | seed [--dry-run]
python .research/board.py run [--detach] [--node X] N -- python experiments/eval.py|run.py ...
python .research/board.py daemon --node X            # humans, on the GPU machine
python .research/board.py status | next [--cpu-only] [--launch] | claim N | renew N | release N | done N --outcome ...
python .research/board.py spawn ... | card new|append|status ... | review new ... | match N | run N -- <cmd>
python .research/board.py promote <record> | check | atlas | hash
python experiments/eval.py proxy|canonical|score ...      python run.py [--mock] ...      python -m pytest -q
```
Repo docs: `README.md` (framework), `docs/optimizers.md`, `docs/skillopt.md`, `docs/autoresearch.md` (this loop).
