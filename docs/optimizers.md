# Discrete Prompt Optimization Methods for Reasoning Compression

All implemented optimizers optimize discrete `Skill` objects (`instruction` + optional `few_shot` demonstrations) for a frozen reasoning LLM under the constrained length-reduction objective:

$$\min_s \; \mathbb{E}\big[T(M, x, s)\big] \qquad \text{s.t.} \qquad A(M, s) \ge A_{\text{anchor}} - \varepsilon$$

---

## 1. Collapse Analysis (CS599 Deck 14 $\rightarrow$ Single-LLM, Single-Skill Setting)

In CS599 Lecture Deck 14 (*Optimizing Agentic AI via Textual Optimization*), many agentic textual optimization algorithms assume multi-agent pipelines, gradient access to soft embeddings, or an external tool/harness skill repository. Under our single-LLM (`BaseLLM` text-only), single-prompt setting, the viable published methods collapse into **5 orthogonal algorithmic families**, which we reimplement as baselines (our own method, `rep_pareto`, is described in [Section 2](#2-our-method-rep_pareto-representation-aware-reflective-pareto-optimizer)):

| Key (`optimizer.name`) | Implementation | Unifies / Adapts | What is distinct |
|---|---|---|---|
| `opro` | [`thoughtform/optimizer/algorithms/opro.py`](../thoughtform/optimizer/algorithms/opro.py) | **OPRO** (*Yang et al., ICLR 2024*) | Score-ordered history meta-prompting (`acc desc`, `output_tokens asc`) with top-`k` skills and failure examples. |
| `skillopt` | [`thoughtform/optimizer/algorithms/skill_opt.py`](../thoughtform/optimizer/algorithms/skill_opt.py) | **SkillOpt** (*Yang et al., arXiv:2605.23904v2*) | Internal disjoint `D_tr` / `D_sel` split (`75%/25%`), parallel failure + efficiency analysts, hierarchical JSON patch merging (`append`/`insert_after`/`replace`/`delete`) under cosine edit budget $L_t$, strict `D_sel` validation gate with anti-gaming guard, epoch slow update, meta-skill memory, and rejected-edit buffer. |
| `gepa` | [`thoughtform/optimizer/algorithms/gepa.py`](../thoughtform/optimizer/algorithms/gepa.py) | **GEPA** (*Agrawal et al., ICLR 2026 Oral*) + **EvoPrompt** (*Guo et al., ICLR 2024*) | Maintains the union Pareto frontier across global `(acc, -norm_cost)` and every per-benchmark `(acc_b, -cost_b)`, samples parents by dominance frequency, and alternates reflective single-parent mutation (`gepa_mutate`) with two-parent specialist crossover (`gepa_merge`). |
| `textgrad` | [`thoughtform/optimizer/algorithms/textgrad.py`](../thoughtform/optimizer/algorithms/textgrad.py) | **TextGrad** (*Nature 2025*) + **ProTeGi** (*EMNLP 2024*) + **AgentGrad Step 2** (*Chu et al.*) | Extracts per-example natural-language critiques ("textual gradients") for errors and `<think>` bloat, clusters similar critiques via token Jaccard similarity into abstracted rules (preventing per-sample overfitting), and applies beam-search `TGD.step()` updates (`textgrad_step`). |
| `mipro` | [`thoughtform/optimizer/algorithms/mipro.py`](../thoughtform/optimizer/algorithms/mipro.py) | **MIPROv2** (*Opsahl-Ong et al., 2024*) | Only method jointly optimizing **both `Skill.instruction` AND `Skill.few_shot`**: bootstraps shortest correct traces as compact demos (`<think>` stripped), generates grounded instructions, and selects unobserved `(instruction_idx, demo_set_idx)` pairs via empirical-Bayes UCB. |

### Why Other Course Techniques Collapse or Do Not Apply Directly

- **ProTeGi + AgentGrad Step 2 + TextGrad $\rightarrow$ `textgrad`:** In a single-node prompt pipeline, multi-node graph backpropagation reduces to direct critique generation on the single skill, while AgentGrad Step 1 (counterfactual multi-agent attribution) requires multiple agents; only gradient extraction + semantic clustering/abstraction + beam step remain distinct.
- **EvoPrompt + GEPA $\rightarrow$ `gepa`:** Multi-module System-Aware Merge reduces to two-parent clause crossover between an accuracy specialist and a token-efficiency specialist selected from the per-benchmark Pareto pool.
- **PRESTO / InstructZero / INSTINCT:** Optimize continuous embedding vectors $v$ decoded through `inputs_embeds` of a white-box model. Our `BaseLLM` / `VLLMBackend` exposes a text-in/text-out interface only.
- **RASO:** Requires retrieval over an external procedural skill corpus (`BM25` + cross-harness translation); without an external skill library, rollouts collapse to standard textual-gradient reflection.
- **Deck 7 & Deck 11 methods (GRPO, GSPO, OPSD, LoRA, CoOp/VPT/ProMetaR):** Modify model weights or continuous visual/soft tokens rather than discrete text skills for a frozen model.
- **Deck 13 inference loops (CoT-SC, Multi-Agent Debate, ReAct):** Multi-sample or multi-turn test-time loops multiply generated tokens instead of compressing single-pass reasoning.

---

## 2. Our Method: `rep_pareto` (Representation-Aware Reflective Pareto Optimizer)

Implementation: [`thoughtform/optimizer/algorithms/rep_pareto.py`](../thoughtform/optimizer/algorithms/rep_pareto.py) · Tests: [`tests/test_rep_pareto.py`](../tests/test_rep_pareto.py)

The five optimizers above are reproductions of published prompt optimizers. They all search over *prompt wording*: they start from `direct` / `cot` / `cod` and edit the instruction text. On Qwen3-4B, almost all of them converge to small variations of Chain of Draft ("think step by step, ≤5 words per step").

`rep_pareto` is our contribution and implements the method described in the project proposal: it searches over the **representation of the intermediate reasoning** (equations, state transitions, symbolic logic, pseudocode, …) rather than over the wording of a generic "be concise" instruction, while keeping several accuracy/cost trade-offs alive instead of a single best prompt.

### 2.1 How it works

1. **Representation seeding (round 0).** Instead of the `direct` / `cot` / `cod` baselines, round 0 evaluates the `cot` accuracy anchor plus four structurally different representation archetypes:

   | Seed | Representation |
   |---|---|
   | `rep-equations` | minimal algebraic equations and variable bindings (`a=4; b=2a=8 -> ans=12`) |
   | `rep-state` | key-value state transitions (`S0: vars -> S1: delta -> S2: goal`) |
   | `rep-symbolic` | symbolic/logical shorthand (`=, !=, ->, =>, &, \|, ~`) |
   | `rep-sketch` | telegraphic scratchpad of ≤6-token lines mixing labels and math/logic symbols |

   Every seed explicitly targets the model's **internal `<think>` trace**, not only the visible answer (on Qwen3 the hidden reasoning is >90% of generated tokens).

2. **Anchor-normalized Pareto archive.** Each skill's cost on each benchmark is divided by the `cot` anchor's cost on that benchmark, then averaged (`norm_cost`), so long-context benchmarks (LSAT-AR, AIME) do not dominate short ones (StrategyQA, GSM8K). The optimizer keeps:
   - the global non-dominated frontier over `(mean accuracy, −norm_cost)`;
   - a **per-benchmark specialist**: the cheapest skill that stays within `ε` of the anchor on that benchmark;
   - a **feasibility** flag (`mean Δacc vs. anchor ≥ −ε`, default `ε = 0.02`, the proposal's 2-point tolerance) and a **near-feasible repair band** (`ε + 0.12`).

3. **Two-sided trace diagnosis.** Meta-prompts include:
   - **verbose but correct** traces, with automatic bloat detection (share of `<think>` tokens, "wait / double-check" verification loops, restating the question, truncation), each turned into an explicit instruction (e.g. "forbid re-checking finished derivations");
   - **contrastive failures**: items the candidate gets wrong but the anchor or the best-accuracy skill gets right, prioritised by how discriminative they are.

4. **Four targeted operators.** Each round's candidate budget is split across slots according to search state:

   | Operator | Parent(s) | Goal |
   |---|---|---|
   | `compress` | a feasible / frontier skill | remove remaining waste from the representation without losing state |
   | `repair` | a near-feasible skill | fix the failures that make it miss the accuracy floor while keeping its format |
   | `crossover` | two complementary skills (they solve different items) | combine the accuracy specialist's rules with the cheapest skill's notation |
   | `explore` | a frontier skill + an untried paradigm | try a new representation: register pseudocode, constraint ledger, dependency chain, delta table, goal-backward decomposition, typed micro-notation, or a self-routed hybrid with per-question mode tags (`[EQ]` / `[ST]` / `[LOG]`) |

   With inaccurate candidates the cycle is `compress → repair → crossover → explore`; when everything is feasible it is `compress → crossover → compress → explore`; after ≥2 stagnant rounds it switches to `explore` first.

5. **Safeguards.** A cosine-annealed edit budget `L_t` (3 → 1 edits, borrowed from SkillOpt) limits destructive rewrites; regressed child directions are fed back as "rejected directions"; candidates that are empty, truncated, duplicate, too long (>1,200 chars) or too similar to their parent (Jaccard > 0.94) are rejected and regenerated (up to 2 retries); the run stops early after `patience = 3` rounds with neither a ≥1% feasible cost reduction nor a new Pareto point.

### 2.2 How it differs from the other methods

| | OPRO | TextGrad | GEPA | MIPRO | SkillOpt | **`rep_pareto`** |
|---|---|---|---|---|---|---|
| What is searched | instruction wording | instruction wording | instruction wording | instruction + few-shot demos | instruction via atomic patches | **reasoning representation** (format of the trace) |
| Starting points | baselines | baselines | baselines | baselines | baselines | **`cot` anchor + 4 representation archetypes** |
| Feedback used | score history + top failures | per-trace critiques of errors and bloat | reflective feedback on rollouts | bootstrapped correct traces | failure + efficiency analysts | **verbose-correct traces with automatic bloat diagnosis + contrastive failures** |
| Selection | best score | beam (width 2) | Pareto pool (global + per-benchmark) | UCB over (instruction, demos) pairs | strict validation gate | **anchor-normalized Pareto frontier + per-benchmark specialists + ε-feasibility** |
| Edit operators | free rewrite | gradient step | mutation, 2-parent merge | instruction/demo proposal | bounded add/delete/replace patches | **state-dependent mix of `compress`, `repair`, `crossover`, `explore` (7 new paradigms)** |
| Accuracy constraint | implicit (ranking) | implicit | implicit | implicit | gate vs. current skill | **explicit `Δacc ≥ −ε` vs. CoT, with a repair band** |

In short: GEPA and `rep_pareto` both keep a Pareto pool, and `rep_pareto` borrows SkillOpt's edit budget, but only `rep_pareto` (i) starts from and explores *structurally different reasoning formats*, (ii) diagnoses *why* correct traces are long, and (iii) enforces the proposal's explicit `ε` accuracy constraint relative to CoT.

### 2.3 Running it

```bash
# No-GPU smoke test
python run.py --mock --set optimizer.name=rep_pareto

# Same setting as the other *_4b_all9 runs
python run.py \
  --set optimizer.name=rep_pareto \
  --set max_iterations=5 \
  --set llm.target.preset=qwen3-4b-fp16-vllm \
  --set llm.optimizer.preset=qwen3-4b-fp16-vllm \
  --set llm.target.generation.max_tokens=8192
```

Main options (`--set optimizer.<key>=...`): `initial` (default `[cot, rep-equations, rep-state, rep-symbolic, rep-sketch]`), `anchor_id` (`cot`), `epsilon` (`0.02`), `per_benchmark_epsilon` (off), `repair_band` (`0.12`), `cost_metric` (`output` / `total` / `reasoning`), `num_candidates` (`4`), `patience` (`3`), `max_edits` / `min_edits` (`3` / `1`).

**Status:** first full Qwen3-4B run (`rep_pareto_4b_all9`, 9 train benchmarks, followed by a test-split eval on all 12) launched on 2026-12-01; results will be added to `results/` when it finishes.

---

## 3. Running Any Optimizer

```bash
# Quick no-GPU smoke test
python run.py --mock --set optimizer.name=gepa
python run.py --mock --set optimizer.name=textgrad
python run.py --mock --set optimizer.name=mipro
python run.py --mock --set optimizer.name=rep_pareto

# Real Qwen3-4B run on a 24 GB GPU
python run.py \
  --set optimizer.name=gepa \
  --set llm.target.preset=qwen3-4b-fp16-vllm \
  --set llm.optimizer.preset=qwen3-4b-fp16-vllm \
  --set llm.target.generation.max_tokens=8192
```

Shared scoring, `Skill.metadata`/`SkillOrigin` tracking, and validation helpers live in [`_common.py`](../thoughtform/optimizer/algorithms/_common.py) (skipped cleanly by `discover_optimizers()`).

See [`docs/skillopt.md`](skillopt.md) for the mathematical objective formulation and saved `Qwen/Qwen3-4B` benchmark results.
