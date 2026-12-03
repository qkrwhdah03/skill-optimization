# Autoresearch loop: how the team and its agents run this repo

A ScientistTwo-style research loop scaled down to 4 people, each running a **subscription agent** (Claude Code,
Codex CLI, Antigravity) on a laptop CPU with no API key, sharing a small heterogeneous GPU pool. Everything is in
this repository. The only infrastructure is GitHub: Issues, atomic ref updates, Actions and Pages.

```mermaid
flowchart TB
  subgraph L1["Layer 1 · Human interface & scientific palette"]
    HA["Human Research Atlas & Steering<br/>docs/atlas (GitHub Pages + KaTeX) · HUMAN_STEERING.md"]
    BL["Modular Block Library<br/>.research/blocks/base + custom"]
  end
  subgraph L2["Layer 2 · Coordination & agent swarm"]
    DAG["GitHub Blackboard, DAG & dual-key CAS<br/>Issues DAG · ledger/ · refs/locks · refs/leases"]
    SW["4-person subscription agent swarm<br/>Claude Code · Codex · Antigravity (laptop CPUs)"]
  end
  subgraph L3["Layer 3 · Allocation & execution"]
    BR["Capability matcher & lease engine<br/>board.py: best-fit · cost escalation · work-stealing · preempt"]
    POOL["Heterogeneous compute & 3 invariants<br/>compute.yaml · experiments/eval.py · state.json"]
  end
  HA -->|HUMAN_STEERING.md| DAG
  DAG -->|Action → Atlas| HA
  BL -->|load 1 block spec| SW
  SW -->|commit custom block| BL
  DAG -->|CAS lock + context| SW
  SW -->|spawn blocks + card| DAG
  DAG -->|live leases & specs| BR
  BR -->|lease / preempt refs| DAG
  SW -->|step VRAM request| BR
  BR -->|dispatch / migrate| POOL
  POOL -->|metrics & traces| SW
  POOL -->|frontier update| DAG
```

## The six components and where they live

| Component | Files | What it does |
|---|---|---|
| **1. Human Research Atlas & Steering** | `HUMAN_STEERING.md`, `ledger/H-xxx.md`, `.research/boardlib/atlas.py`, `mkdocs.yml`, `.github/workflows/build-atlas.yml` | 4 views compiled for free on every push, issue event and every 30 min: (1) frontier & global math, (2) hypothesis & block DAG, (3) works vs. doesn't, (4) live ops, custom blocks & steering. Humans steer by editing one file. |
| **2. Modular block library** | `.research/blocks/base/*.md` (9 ScientistTwo primitives), `.research/blocks/custom/` | Each spec = goal, `requires` (GPU, VRAM, validity, priority, checkpointable), inputs, outputs, exit rubric, typical next blocks. Agents load only the one they claimed. |
| **3. GitHub blackboard, DAG & dual-key CAS** | GitHub Issues (`autoresearch`, `block:*`, `hypothesis:*`, `outcome:*` labels, `Depends on: #N`), `.research/boardlib/{dag,gitrefs}.py` | `refs/locks/block-N` (2 h TTL), `refs/leases/node-X` (30 min, renewed), `refs/preempt/node-X`; all changed with `git push --force-with-lease` (and `--atomic` for lock+lease), so races resolve on GitHub's server before any token is spent. |
| **4. Subscription agent swarm** | `AGENTS.md` (contract), `CLAUDE.md` → `@AGENTS.md`, `.codex/instructions.md`, `.agent/rules/autoresearch.md`, `.research/agents.yaml` | Every tool obeys the same contract; agents decide which blocks a hypothesis needs next, spawn prerequisite or custom blocks mid-run, and adapt when GPUs are busy. |
| **5. Capability matcher & lease engine** | `.research/board.py`, `.research/boardlib/{compute,runner}.py`, `.research/compute.yaml` | Best-fit bin packing, cost escalation `free_local → shared → cloud_paid`, idle work-stealing on shared GPUs, soft preemption at round boundaries, pull daemon for `shared_pool` machines. |
| **6. Compute pool & 3 hard invariants** | `.research/protocol.yaml`, `.research/state.json`, `experiments/eval.py`, `.research/boardlib/invariants.py`, `.github/workflows/invariants.yml` | (1) promotion only by canonical eval on certified hardware + intact eval SHA-256 + cross-family review + strict improvement; (2) spawn budgets; (3) every closed block has a committed card row. |

### How the generic design maps onto this project

| Concept | In ThoughtForm |
|---|---|
| $h_{\text{best}}$ | a skill json (instruction + demos) and the optimizer/hypothesis that produced it |
| $\mathcal{E}_{\text{best}}$ | canonical test-protocol metrics: per-benchmark accuracy and output tokens, macro accuracy, anchor-normalized cost `norm_cost`, feasibility |
| $\mathcal{C}_{\text{best}}$ | commit, eval record, node, run dir, eval SHA-256 |
| "compute-invariant metric" | accuracy and token counts at a fixed item budget (identical on any GPU); wall-clock latency is node-bound and only reported as Δ% vs the cached per-node reference |
| `canonical_certified` | a node running the canonical fp16 Qwen3-4B vLLM preset in the pinned environment |
| checkpoint / preemption boundary | the end of an optimizer round (`run.py` saves every round; `AUTORESEARCH_PREEMPT_FILE` stops the loop cleanly) |
| mutable research code | `thoughtform/optimizer/algorithms/`, `experiments/H-xxx/skills/` |
| immutable eval | `experiments/eval.py` + evaluator, scorers, LLM backends, configs (`protocol.yaml: protected_paths`) |

## One-time setup (team)

1. **Merge this branch** and make sure every teammate pulls it. If a teammate had a private, untracked
   `CLAUDE.md`, they should move it to `CLAUDE.local.md` first (it is now tracked and imports `AGENTS.md`).
2. **Fill `.research/compute.yaml`** with the real GPUs (`enabled: true`, `hosts`, `owner`, certified or not) and
   `.research/agents.yaml` with the 4 teammates (their `git config user.name`, tools, strengths).
3. Everyone: `gh auth login`, `pip install -e .[dev]`, then `python .research/board.py init` (creates the labels and
   runs `doctor`, which tests the ref CAS against GitHub).
4. **Create the initial DAG**: `python .research/board.py seed --dry-run`, then `python .research/board.py seed`.
5. On each `shared_pool` GPU machine: `python .research/board.py daemon --node shared-0` (in tmux/screen; set
   `AUTORESEARCH_PYTHON` to the venv with vLLM).
   For a machine whose host name changes (Colab), set `AUTORESEARCH_NODE=<node id>` there, then run board.py or the
   daemon on it.
6. Enable **GitHub Pages** (Settings → Pages → Source: GitHub Actions). Private repos need a paid plan; otherwise
   use the `atlas-site` artifact of the `build-atlas` workflow or `pip install -e .[atlas]`,
   `python .research/board.py atlas`, `mkdocs serve`.
7. Optional: protect `main` so the `invariants` workflow must pass, and add a `CODEOWNERS` entry requiring a human
   review for `experiments/eval.py`, `thoughtform/evaluator.py`, `thoughtform/benchmarks/`, `thoughtform/llm/`,
   `configs/` and `.research/protocol.yaml`.

## Daily loop (each teammate)

```bash
python .research/board.py status                 # what is running, ready, blocked; who holds which GPU
python .research/board.py next --launch          # claim the best block you can run, start your agent with it
#   (or: next --cpu-only when your GPU options are busy; next --dry-run to just look)
```

**Several agents at once.** No role is fixed: Claude and Antigravity sessions both pull from the same DAG, and the
board gives each one the best block it is *eligible* for (the only restriction: `cross_review` goes to a family other
than the hypothesis author's). Idle agents wait instead of re-planning, in one of three ways:

| Mode | How | Token cost while idle |
|---|---|---|
| Harness timer | Claude Code `/loop`: after each block, `board.py next`; nothing → schedule a wake-up | one short turn per wake-up |
| Shell wait | `board.py next --wait --timeout 540`, rerun on exit code 3 | none until a block arrives |
| Terminal loop | `AUTORESEARCH_FAMILY=anthropic board.py work --agent claude` (fresh session per block) | none |

Agents can be switched on and off at any time: there is no coordinator process. Whoever connects runs the checks
(a held block whose job finished, with its results branch → a held block with no job in flight → best eligible
block, GPU blocks included even when every GPU is busy (their jobs go to the node queue `refs/queue/block-N`, which the
node's daemon drains by priority; blocks whose job is in flight stay parked, never waited on) → if nothing is claimable, spawn one `idea_evolver`, guarded by
`refs/locks/auto-evolve` so two agents connecting at the same moment don't both plan, and skipped while a planning
block is open or ≥ 2 ready GPU blocks wait for a GPU). Locks of agents that went
offline expire after 2 h and their blocks return to the pool.
The agent then follows `AGENTS.md`: does the block, runs GPU work through `board.py run N -- <cmd>`, appends
evidence to the card, spawns the next blocks, pushes, and closes the block with `board.py done`.

Humans steer by editing `HUMAN_STEERING.md` (pause, priorities, vetoes, pinned work, budget overrides) and read the
Atlas.

## What a hypothesis typically goes through

```mermaid
flowchart LR
  L[limitation_extract / idea_evolver] --> S[subset_experiment] --> T{critic_triage}
  T -- Bad --> D[dead-end card]
  T -- Engineer --> E[engineering_fix ≤2] --> T
  T -- Good, fast path --> R[cross_review]
  T -- Good, deep path --> A1[causal_ablation] & A2[causal_ablation] --> R
  R -- request_changes --> RB[rebuttal ≤2] --> R
  R -- approve --> C[canonical_eval] --> P[(promote: state.json)]
  C --> L
```
Agents may insert any base or custom block at any point (e.g. a `trace_bloat_probe` custom block before an
`engineering_fix`), within the hypothesis budget.

## Genesis state (what was imported from the pre-framework work)

The results already in `results/` were produced with exactly the canonical protocol (test split, `--limit 50`,
12 benchmarks, fp16 Qwen3-4B, `max_tokens` 8192, seed 0). They were scored by `experiments/eval.py score --legacy`
into `experiments/H-001..H-006/evals/legacy-*.json` and summarized in cards `ledger/H-001..H-007.md`. The genesis
`h_best` is `gepa-i1-c0` (H-006): macro accuracy 74.83%, norm_cost 0.493, the only Pareto-optimal skill among the 14.
`rep_pareto` (H-007) is the active hypothesis.

## Troubleshooting

- `doctor` says CAS failed: you need push access to the repo; refs under `refs/locks/` etc. are ordinary refs.
- A teammate's agent died with a lock held: locks expire after 2 h (`status` lists expired refs; `next` reclaims
  them automatically), or `board.py release N --force` after checking with them.
- `check` fails on the eval hash: someone changed a protected file. If intended, a human runs
  `python .research/board.py hash --update --reason "..."` in a dedicated commit; every later canonical eval then
  uses the new hash (older records stay valid history but cannot be promoted again).
- Offline / no `gh`: `AUTORESEARCH_DAG=local` keeps the DAG in `.research/.session/local_dag.json` (single machine).
