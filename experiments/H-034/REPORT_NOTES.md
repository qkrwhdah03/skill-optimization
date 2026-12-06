# H-034 report notes: making Qwen3-4B's chain of thought cheaper with skills

Living notes for the final report (deadline 2026-12-10). Every number here has an evidence row in `ledger/H-034.md`
and a committed artifact. Negative results are kept on purpose. Updated 2026-12-06.

## 1. Question

Can a *skill* (instruction text, optionally with a model adapted to follow it) cut the tokens Qwen3-4B spends,
`<think>` included, while keeping accuracy reasonable? Two sub-questions:

- **Instruction space.** Do optimizers that edit vague instructions (gepa, opro, textgrad, mipro, skillopt) differ from
  rep_pareto, which searches *representations* (equations, symbolic chains, tables, numbered steps) plus compression and
  exploration moves?
- **Model side.** The base model ignores representation instructions inside `<think>` (0% compliance). Can a LoRA make
  it follow them, so that representation search has something to search over?

Cost = NormCost (mean over benchmarks of output tokens / that model's own cot). Accuracy is reported as Δ vs the same
run's cot; "feasible" in the protocol means Δ ≥ −2 pp. Below we also report the whole trade-off curve.

## 2. Noise floor (read first)

- val20 = 20 items × 9 benchmarks = 180 items. One item = 0.55 pp of the macro score. Paired bootstrap 95% CI of Δacc
  per skill point is about ±5 pp (`analysis/tradeoff.txt`).
- Same skills, three decoding seeds (base, #106/#112/#120): costs replicate within 0.04, but accuracy does not. gepa moves
  7.2 pp between seeds (0.667 → 0.739). Single-seed differences under ~5 pp are noise.
- The cot macro score itself moves 0.672–0.733 across decoding seeds of the same model and items (base seed 2: 0.672).

## 3. Main result: one accuracy-cost trade-off, whatever the skill type

`analysis/tradeoff.py` over 63 skill points (base × 3 seeds, v3d, v5, plus budget sweeps), val20:

- Pooled fit: **Δacc ≈ +0.9 pp + 6.1 pp · ln(cost)**. Halving the tokens costs about 4.2 pp on average.
- Residual against this common curve, by skill category:

  | Category | n | Mean residual (pp) | sd |
  |---|---|---|---|
  | hand-written vague (direct, cod) | 10 | +0.6 | 5.0 |
  | instruction optimizers | 25 | +0.9 | 6.3 |
  | length budgets ("at most N tokens / lines") | 18 | −1.1 | 1.8 |
  | rep_pareto | 10 | −0.7 | 8.3 |

  **The trade-off does not depend on the format or the optimizer.** A skill buys a cost reduction and pays the curve's
  price. Optimizers differ mainly in *where* on the curve they land, not in beating it.
- Per model: the base model has the flattest curve (−0.9 pp per halving); v3d (−3.7) and v5 (−4.2) are steeper but
  reach much lower costs (v5 down to 0.06–0.3 of cot).
- Base model, 3 decoding seeds (#106, #112, #120), mean Δacc (sd across seeds) at cost:

  | Skill | Cost | Δacc mean (sd) | Range over seeds |
  |---|---|---|---|
  | gepa-i1-c0 | 0.43 | +0.6 (3.5) | −4.4 to +3.3 |
  | mipro-i4-c0 | 0.44 | +0.0 (4.0) | −3.3 to +5.6 |
  | skillopt-i5-c1 | 0.49 | +1.1 (3.4) | −2.8 to +5.6 |
  | cod | 0.50 | +0.6 (2.0) | −1.1 to +3.3 |
  | tgd-i2-c1 | 0.51 | +1.1 (2.4) | −1.1 to +4.4 |
  | rp-i1-compress-c0 (rep_pareto) | 0.55 | +1.5 (3.5) | −2.2 to +6.1 |
  | direct | 0.66 | +2.2 (1.8) | 0.0 to +4.4 |
  | opro-i1-c0 | 0.67 | +3.3 (2.1) | +1.1 to +6.1 |

  On the base model every skill keeps cot accuracy within noise while cutting tokens to 0.43–0.67 of cot. Costs
  replicate within 0.04 across seeds; single-seed accuracy swings up to 9 pp. rep_pareto is not ahead.

### Search candidates on the training split (`analysis/search_points.py`)

Every candidate the searches evaluated (train split, 50–260 items per benchmark, about 1,900 items per point), Δacc
and NormCost against the same run's cot. 59 points on the base model, 58 on v5:

| Model | Fit | Cost of halving tokens | Lowest cost reached |
|---|---|---|---|
| base | Δacc = +2.1 + 1.8·ln(cost) pp | −1.2 pp | 0.45 (mipro), 0.46 (gepa) |
| v5 LoRA | Δacc = +1.0 + 7.6·ln(cost) pp | −5.2 pp | 0.09 (cod) |

Residual from the model's curve, by candidate type:

| Candidate type | base: n, mean (sd) | v5: n, mean (sd) |
|---|---|---|
| hand-written vague (direct, cod) | 10, −0.1 (1.2) | 9, +2.5 (1.2) |
| instruction optimizers (gepa, mipro, opro, textgrad, skillopt) | 27, +0.3 to +1.7 | 9, −2.7 to +1.4 |
| rep_pareto representation seeds (equations, state, symbolic, sketch) | 4, −0.3 (0.7) | 4, **−5.2** (3.1) |
| rep_pareto compress | 8, −0.9 (1.2) | 6, +2.2 (1.8) |
| rep_pareto explore | 5, −0.3 (1.6) | 10, −2.5 (5.7) |
| rep_pareto crossover | 5, −0.7 (0.7) | 8, −0.8 (2.9) |
| rep_pareto repair / mild seeds | — | 9, +0.4 / 3, +3.0 |

- **Base model.** With ~10× more items than val20, every candidate type is within about 1 pp of one curve (sd ≤ 1.6).
  The base model cannot go below about 0.45 of cot with any instruction: it mostly ignores what is asked inside
  `<think>`, so all skills are vague in effect.
- **v5.** The adapted model reaches much lower costs, along a steeper curve. At equal cost, the representation
  seeds are 5 pp *below* the curve and the vague hand-written skills 2.5 pp *above* it. For example, at about 0.2
  of cot: rep-equations −13.8, rep-state −15.4, rep-sketch −20.6 pp; at 0.09, cod −13.4 pp. At about 0.5, plain
  "direct" costs −3.0 pp.
- **Fronts.** Cheapest candidate within −2 / −5 / −10 pp of cot on v5: rep_pareto_mild 0.56 / 0.31 / 0.13;
  opro 0.67 / 0.49 / 0.49; textgrad 0.77 / 0.50 / 0.30; strict rep_pareto — / — / 0.25. The mild seeds (vague text,
  then compress/crossover moves) give the best front. Strict representation seeds give the worst.
- **Reading.** Format-independence holds as "no format beats the curve". On the adapted model, imposing a
  representation is *worse* than an equally short vague request, consistent with the model reasoning less well in a
  format it was not pretrained to reason in (4 seed points; suggestive, not conclusive).

### Length budgets (#108)

| Instruction | base: acc / cost | v3d: acc / cost | v5: acc / cost |
|---|---|---|---|
| cot | 0.733 / 1.00 | 0.744 / 1.00 | 0.728 / 1.00 |
| at most 256 tokens | 0.689 / 0.58 | 0.706 / 0.49 | 0.678 / 0.43 |
| at most 512 tokens | 0.711 / 0.61 | 0.683 / 0.55 | 0.683 / 0.45 |
| at most 1024 tokens | 0.717 / 0.76 | 0.733 / 0.76 | 0.711 / 0.64 |
| at most 2048 tokens | 0.694 / 0.78 | 0.728 / 0.79 | 0.689 / 0.69 |
| at most 15 lines | 0.717 / 0.52 | 0.661 / 0.34 | 0.683 / 0.29 |
| at most 40 lines | 0.706 / 0.71 | 0.656 / 0.48 | 0.683 / 0.38 |

The stated N is not calibrated: 256 vs 2048 changes cost by about 0.2 only. Budgets have the lowest residual sd
(1.7): they move along the curve most predictably.

### Per-task skills (routing)

Pick per benchmark the cheapest skill within δ of cot on one seed, score it on the other seed (base):

| δ | Selected on seed 0 → scored on seed 1 | Selected on seed 1 → scored on seed 0 |
|---|---|---|
| 0 | −2.2 pp at 0.48 | −1.7 pp at 0.50 |
| 5 pp | +0.0 pp at 0.45 | −2.2 pp at 0.46 |
| 10 pp | +1.1 pp at 0.44 | −1.1 pp at 0.46 |

Over all 6 ordered pairs of the 3 base seeds: +0.9 pp at 0.48 (δ = 0), +0.9 at 0.45 (5 pp), +1.1 at 0.45 (10 pp).

At 20 items per benchmark, routing is no better than the best single skill (gepa 0.43): per-benchmark selection
overfits the noise. A fair test of task-adapted skills needs ≥ 50 items per benchmark for selection.

**Cross-validated on the v5 search items** (`analysis/route_cv.py`): 58 candidates with per-item results on 738
train items (bbh 260, gsm8k 200, math500 50, mmlu_pro 52, bbeh 46, folio 40, strategyqa 40, musr 30, lsat_ar 20).
Each benchmark's items are split in random halves; the choice is made on one half and scored on the other; 20 splits.

| δ | Routing, selection half | Routing, held-out half | Single skill, selection half | Single skill, held-out half |
|---|---|---|---|---|
| 0 | +2.6 pp at 0.26 | −7.3 pp (sd 4.0) at 0.31 | +1.5 at 0.45 | −1.9 (4.2) at 0.47 |
| 2 pp | +2.2 at 0.22 | −7.7 (4.2) at 0.26 | −0.7 at 0.33 | −4.8 (5.1) at 0.35 |
| 5 pp | −0.1 at 0.16 | −8.9 (3.6) at 0.21 | −3.4 at 0.21 | −7.1 (4.8) at 0.23 |
| 10 pp | −3.4 at 0.12 | −9.7 (3.5) at 0.17 | −7.0 at 0.12 | −8.4 (4.7) at 0.13 |

Routing looks best in-sample and loses about 10 pp out of sample (winner's curse: the minimum of 58 noisy
per-benchmark estimates on 10–130 items). At equal held-out cost it is about 1–2 pp *below* the single-skill front.
With this much data, per-task selection does not pay. A held-out val test with ~740 items (#123) is queued.

**Per benchmark, representations vs vague skills on v5** (`analysis/per_bench_formats.py`): fit the trade-off per
benchmark over all candidates. Representation skills sit below the curve on all 9 benchmarks (−0.7 to −7.8 pp mean
residual) and vague ones above it on all 9 (+0.9 to +16 pp). One strong exception, on enough items to matter:
**gsm8k, rep-symbolic: −4.5 pp at 0.12 of cot (200 items, CI −8.5 to −1.0)**, against cod −10.0 pp at 0.11. Paired,
symbolic beats cod by +5.5 pp (CI 0 to +11) at nearly the same cost (104 vs 89 output tokens). For arithmetic word
problems, a symbolic chain is a better *short* reasoning form than "draft" sentences. Pre-registered for #123.

## 4. Model side: adherence LoRAs (negative result, with the mechanism)

| Model | No instruction (acc / think tok) | Format compliance (seen / held-out) | Representation formats vs same-item cot |
|---|---|---|---|
| base | 0.676 / 2561 (3 seeds) | 0.02 / 0.06 | +1.4 pp at 0.93× (format ignored) |
| v3d | 0.676 / 2560 | 0.44 / 0.30 | — |
| v5 | 0.670 / 2522 | 0.53 / 0.39 | −8.1 pp at 0.26× |
| v6b (seeds 0, 1) | 0.661 / 2488, 0.689 / 2476 | 0.56 / 0.34, 0.53 / 0.36 | −13.5 pp at 0.33×, −12.2 at 0.31× |

Last column: the 74 single-format rows (equations, symbolic, table, numbered, bullets; no length budget) paired with
the same item's no-instruction cot, seed 0 unless stated. An earlier card row quoted −17.9 / −9.0 / −1.5 pp from a
broader row selection; the direction and ranking are the same.

**All gates on one metric** (`analysis/gate_metric.py`, `.txt`): the same 74 rows for every adapter and decoding seed.

| Model (gate seeds) | rep dAcc pp, per seed | mean | median think ratio | compliance | truncation |
|---|---|---|---|---|---|
| base (g0) | +1.4 | +1.4 | 0.93 | 0.00 | 0.09 |
| v3b (g0–g2) | −8.1, −17.6, −17.6 | −14.4 | 0.28–0.36 | 0.54–0.57 | 0.08–0.15 |
| v3c (g0–g2) | −9.5, −16.2, −20.3 | −15.3 | 0.28–0.33 | 0.55–0.62 | 0.05–0.14 |
| v3d (g0–g2) | −6.8, −21.6, −20.3 | −16.2 | 0.26–0.29 | 0.58–0.62 | 0.07–0.14 |
| v5 (g0–g2) | −8.1, −10.8, −6.8 | **−8.6** | 0.24–0.26 | 0.58–0.65 | 0.00–0.08 |
| v6b (g0, g1) | −13.5, −12.2 | −12.9 | 0.31–0.33 | 0.68–0.69 | 0.09–0.16 |
| v6c (g0) | −16.2 | −16.2 | 0.32 | **0.76** | **0.22** |

Per-seed 95% CIs are about ±10 pp (74 paired rows), so differences between adapters below about 5 pp are noise;
seed 0 is systematically the kindest seed for v3b–v3d. Read against §3: the v5 plug-in curve
(dAcc = +0.4 + 6.1·ln cost) predicts −8 pp at 0.25× cost, and v5's format rows lose −8.6 pp at 0.25× think tokens.
The adapter does not change the exchange rate; it lets the model reach the cheap end of the same curve on request
(the base model, asked for the same formats, ignores them and stays at 0.93×). v6b sits about 6 pp below that line.
Approximate: the gate ratio is a median think-token ratio, the curve uses NormCost (mean output-token ratio).

**What the LoRAs achieve.** No-instruction accuracy is preserved within noise. Compliance goes from about 0 to 0.4–0.6
(numbered and table 1.00, held-out key_value 0.58 for v6b). They also extend the reachable cost range (v5 plug-in down
to 0.06).

**What they do not achieve.** Following a format inside `<think>` costs accuracy, because the formatted reasoning
drops the search:

- Base model, prefilled opener: formatted reasoning is naturally short (median 0.35× cot, v3).
- v5 learned "format = write little" (0.09–0.5× cot), losing 4–28 pp per family.
- v6 tried to force natural length with vLLM `min_tokens` (mask `</think>` until 0.6× cot). Only 143 of 2072 samples
  were usable and 54% were truncated: the model finishes early and then loops (`The answer is 32.` × hundreds) or
  drifts back to prose. Length cannot be forced out of a format the model does not reason in.
- v6b trained on rewrites of correct cot into the five formats (789 kept, compact at 0.32–0.53×, all intermediate
  values kept). Compliance went up, but on lsat_ar it fell 65 pp, with 10/17 answers hitting the token cap: the model
  restates the constraints as numbered lines hundreds of times. The rewrites transcribe a *solved* derivation, so the
  model never learned to explore in the format.
- v6c rewrites while keeping the exploration (`try P=3 → … ✗`), adds 2 extra cot samples per hard item and loosens
  the filters (3696 SFT rows, lsat_ar 127). Best compliance so far (0.76), but −16.2 pp [−25.7, −8.1], with 22% of
  format rows hitting the token cap (lsat_ar: 1.73× cot, 67% truncated). It learned to *search* in the format but not
  to *stop*: the runaways are short-line loops (`λ = 2 | x = 0.5 → f(x) = x ✗` ×367) or endless enumerations
  (`n = 3 … 528 → squares`).

**Where the loss comes from** (gate data). For v6b and v6c, about two thirds of the format-row loss comes from runaway
(truncated) rows. Rows that terminate lose only −3.2 / −7.5 pp (v6b g0 / g1) and −6.9 pp (v6c); for v5 truncation is
rare and the loss is spread out (−8.6 pp on terminating rows).

**Cascade** (`analysis/cascade.py`, exact on the gate data): reason in the format, abort at B think tokens, and answer
with a fresh plain-cot run. Cost counts both runs.

| Adapter | B = ∞ (format only) | B = 1000 | B = 2000 |
|---|---|---|---|
| v5 (3 seeds) | −8.6 pp at 0.38× | −5.4 at 0.57× | −7.7 at 0.50× |
| v6b (2 seeds) | −12.8 at 0.63× | **−2.0 at 0.68×** | −4.7 at 0.58× |
| v6c (1 seed) | −16.2 at 0.78× | −5.4 at 0.70× | −5.4 at 0.74× |
| base (1 seed) | +1.4 at 0.91× | +0.0 at 1.17× | +2.7 at 1.23× |

(Cost here = total think tokens / total cot think tokens, so it weights long items more than the median ratios above.)
The cascade removes the runaway losses but lands back on the common curve: the v5 plug-in fit predicts −2.0 pp at
0.68×, exactly v6b's cascade point. It does not beat the base model with a gepa instruction (≈0 pp at 0.43×). B was
picked from a small grid on these same 74 rows (±8 pp CI), so this is indicative only.

**Takeaway.** For a 4B reasoning model, accuracy lives in the long, verbose `<think>` search. Any skill that shortens it,
vague or formatted, pays roughly the same price per token saved (§3). Formats are not a free compression channel.

## 5. Searches on the adapted model (#108, train split)

v5, best feasible (Δ ≥ −2 pp): opro 0.695 at 0.67, textgrad 0.679 at 0.77, rep_pareto_mild seed mild-direct
0.661 at 0.56. rep_pareto with strict representation seeds and gepa: no feasible skill; their cheap points were
0.17–0.41 at −5 to −15 pp. On the base model (results/*_4b_all9): gepa 0.680 at 0.46, opro/textgrad cod 0.53,
rep_pareto 0.55.

## 6. Running / planned

- #119 v6c: done (negative, above). The LoRA line is closed for the report.
- If v6c keeps format accuracy within a few pp: rep_pareto vs the instruction optimizers on v6c, compared on the
  *whole front* (area or cost at Δ = −2/−5 pp), not only the single feasible point.

## 7. Artifacts

- `analysis/val20_items.jsonl.gz`: every val20 plug-in item (model, seed, skill, benchmark, correct, tokens).
- `analysis/tradeoff.py`, `analysis/tradeoff.txt`, `analysis/tradeoff_points.json`: the curve, CIs, routing.
- `analysis/search_points.py`, `analysis/search_points.txt`, `analysis/search_points.json`: all 129 search candidates.
- `analysis/fig_tradeoff.svg` (`plot_tradeoff.py`): Figure 1, the search candidates on both models with the fitted curves.
- `analysis/route_cv.py`, `per_bench_formats.py` (+ `.txt`): routing cross-validation, per-benchmark residuals.
- `analysis/gate_metric.py` (+ `.txt`, `.json`): every LoRA gate scored on the same 74 representation rows.
- `analysis/cascade.py` (+ `.txt`, `.json`): format-first cascade with a think budget, simulated on the gates.
- `evals/adherence-*.json(.items.jsonl.gz)`: LoRA gates. `data/traces-v*.summary.json`: training data per version.
- `lora/v3c`, `lora/v3d`, `lora/v5`: adapters. v6b and v6c are on `autoresearch/partial/block-119`.
