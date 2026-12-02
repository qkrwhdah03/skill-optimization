---
name: subset_experiment
goal: Implement the hypothesis as a code or skill diff and measure it with a fast, compute-invariant proxy eval against h_best.
requires: {gpu: true, min_vram_gb: 16, validity_mode: proxy, priority: 50, checkpointable: true}
inputs:
  - ledger/H-xxx.md (concept, delta formula)
  - thoughtform/optimizer/algorithms/ (mutable research code) and the h_best skill json
outputs:
  - a branch with the diff (optimizer under thoughtform/optimizer/algorithms/, or skill json under experiments/H-xxx/skills/)
  - proxy eval record(s) in experiments/H-xxx/evals/ (experiments/eval.py proxy)
  - evidence row with cost Δ% and accuracy Δpp vs h_best
exit: A proxy record exists for the candidate and the card states the measured deltas; a critic_triage block depends on this one.
next: [critic_triage]
---

# subset_experiment

**Purpose.** The cheapest possible test of the idea. Results are comparable across GPUs because they are accuracy
and token counts at a fixed item budget, not wall-clock.

## Procedure

1. Branch: `git switch -c h/H-xxx-<slug>`.
2. Implement:
   - a new search method → `thoughtform/optimizer/algorithms/<name>.py` with `@register_optimizer("<name>")`
     (start from `my_optimizer.py`; `opro.py` is the worked example) plus a unit test in `tests/`;
   - a hand-designed skill → `experiments/H-xxx/skills/<id>.json` (same schema as `results/*/skills/*.json`).
3. Smoke test without GPU: `python run.py --mock --set optimizer.name=<name>` and `python -m pytest -q`.
4. Produce candidate skills on **train** (the optimize loop only ever sees train):
   ```
   python .research/board.py run <N> -- python run.py --set optimizer.name=<name> \
     --set llm.target.preset=qwen3-4b-fp16-vllm --set llm.optimizer.preset=qwen3-4b-fp16-vllm \
     --set llm.target.generation.max_tokens=8192 --set max_iterations=2 --set run.name=H-xxx-<slug>
   ```
   (lower `benchmarks.<key>.train` for speed when the hypothesis allows it).
5. Proxy-evaluate the best candidate(s) against h_best on **train or val**, never test:
   ```
   python .research/board.py run <N> -- python experiments/eval.py proxy --skill <skill.json> \
     --hypothesis H-xxx --block <N> --node <node> --split val --limit 10
   ```
6. `python .research/board.py card append H-xxx --issue <N> --validity proxy --result "..." --delta "cost -x%, acc +y pp" --artifacts <record>`
7. Spawn `critic_triage` with `--depends-on <N>`.

## Rubric

- Same item budget for candidate and reference (eval.py guarantees it).
- Report the truncation rate next to tokens: a cheaper skill that truncates more is not cheaper.
- If something unexpected happens mid-run (parse failures explode, the optimizer collapses to one prompt, vLLM OOM),
  do not hack around it: commit the partial branch, spawn a prerequisite block (a base block, or a new reusable
  spec in `.research/blocks/custom/`) with `--depends-on`, and claim it or hand it back to the pool.
