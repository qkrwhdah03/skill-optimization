"""Representation-Aware Reflective Pareto Optimizer (``rep_pareto``).

Automatically discovers reusable, token-efficient reasoning representations (skills)
for a frozen reasoning LLM under an accuracy-preservation constraint:

    min_s E[T(M, x, s)]   s.t.   A(M, s) >= A_anchor - epsilon

Key differences from generic prompt optimizers (e.g., OPRO):
1. Representation seeding: Round 0 evaluates an accuracy anchor (``cot``) alongside
   distinct structural representation archetypes (equations, state transitions,
   symbolic shorthand, telegraphic sketch).
2. Anchor-normalized Pareto archive: normalizes token cost per benchmark relative to
   the anchor so long-context and short-context benchmarks carry equal weight, and
   maintains a full accuracy-efficiency Pareto frontier plus per-benchmark specialists.
3. Two-sided trace diagnosis: inspects both *verbose correct* ``<think>`` traces
   (detecting prose restatement and verification loops) and *contrastive failures*
   (errors where the anchor or best-accuracy skill succeeded).
4. Targeted structural operators: allocates each round's budget across ``compress``,
   ``repair``, ``crossover``, and ``explore``, logging lineage via ``SkillOrigin``.
"""
from __future__ import annotations

import dataclasses
import logging
import math
import re
from dataclasses import dataclass

from thoughtform.baselines import BASELINE_NAMES, get_baseline
from thoughtform.evaluator import EvalResult, ItemResult, SkillEvaluation
from thoughtform.llm import BaseLLM
from thoughtform.optimizer.base import Optimizer, register_optimizer
from thoughtform.skills import FewShotExample, Skill, SkillOrigin

logger = logging.getLogger(__name__)

DEFAULT_INITIAL: tuple[str, ...] = (
    "cot",
    "rep-equations",
    "rep-state",
    "rep-symbolic",
    "rep-sketch",
)

SEED_ARCHETYPES: dict[str, tuple[str, str]] = {
    "rep-equations": (
        "compact algebraic equations and variable bindings",
        "In both internal thinking and your response, reason solely as minimal algebraic equations "
        "and variable bindings (e.g., a=4; b=2a=8 -> ans=12). Never restate the question, narrate "
        "in sentences, or double-check finished steps. End with the exact final answer format requested.",
    ),
    "rep-state": (
        "minimal key-value state transitions",
        "In both internal thinking and your response, track reasoning only as compressed state "
        "transitions (S0: vars -> S1: delta -> S2: goal). Log only changing values or truth states; "
        "omit prose, explanations, and re-verification. Stop at the goal and output the requested final answer.",
    ),
    "rep-symbolic": (
        "compressed symbolic and logical shorthand",
        "In both internal thinking and your response, use only symbolic shorthand (=, !=, ->, =>, &, |, ~, "
        "short entity tags) with zero filler prose. Do not repeat prompt facts or test alternative paths "
        "once derived. Output the final answer in the exact format requested.",
    ),
    "rep-sketch": (
        "telegraphic hybrid math-and-label scratchpad",
        "In both internal thinking and your response, write a telegraphic scratchpad of <=6-token lines "
        "combining short labels with math or logic symbols. Skip question restatement, transition words, "
        "and self-checks. Finish immediately with the exact requested final answer.",
    ),
    # Mild seeds (H-034 #108) for an instruction-following target (adherence LoRA): the strict archetypes above are
    # obeyed there and cost 10-15 pp, so round 0 also needs feasible mid-cost points for ``compress`` to tighten.
    # mild-equations / mild-direct are the base-run train finalists rp-i2-compress-c2 and opro-i1-c0.
    "mild-equations": (
        "plain algebraic equations, no prohibitions",
        "In both internal thinking and your response, use minimal algebraic equations and variable bindings "
        "(e.g., a=4; b=2a=8 -> ans=12). End with the exact final answer.",
    ),
    "mild-direct": (
        "direct answer with minimal explanation",
        "Answer the question directly with minimal explanation.",
    ),
    "mild-no-recheck": (
        "full reasoning without re-verification loops",
        "Think step by step, but once you reach an answer, do not re-check it or restart. "
        "End with the exact final answer.",
    ),
    "mild-concise": (
        "concise thinking without restatement or filler",
        "Keep your thinking concise: do not restate the question and skip filler words. "
        "End with the exact final answer.",
    ),
    # Format seeds (H-034 #130): the representation seeds above are half-followed and add scaffolding on an
    # instruction-following target; these ban the overhead (restating, templates, variable lists, re-checks), pick the
    # notation per step type, and (``-demo``) show it in worked examples (SEED_FEW_SHOT), which the model copies.
    "fmt-concise-eq": (
        "equations, overhead banned (no restating, templates, variable lists, re-checks)",
        "Think in short equations, one step per line (pens = 4*3 = 12; total = pens + 10 = 22). Write words only where a step cannot be an equation. Do not restate the question or these instructions, do not write templates or lists of variables, and do not re-check finished steps. End with the exact final answer.",
    ),
    "fmt-adaptive": (
        "notation per step type: equations / constraints / bullet facts; overhead banned",
        "Think tersely, one step per line, in the notation that fits each step: arithmetic as equations (cost = 4*3 = 12), logic as compact constraints (A<B; E=5th), facts from a story or about the world as short bullet facts (- Dan was at the gym at 9 -> alibi). Do not restate the question or these instructions, do not write templates or lists of variables, and do not re-check finished steps. End with the exact final answer.",
    ),
    "fmt-adaptive-demo": (
        "fmt-adaptive + 3 invented worked examples, one per notation",
        "Think tersely, one step per line, in the notation that fits each step: arithmetic as equations (cost = 4*3 = 12), logic as compact constraints (A<B; E=5th), facts from a story or about the world as short bullet facts (- Dan was at the gym at 9 -> alibi). Do not restate the question or these instructions, do not write templates or lists of variables, and do not re-check finished steps. End with the exact final answer. Your thinking should look like the reasoning in the worked examples below.",
    ),
}
MILD_INITIAL: tuple[str, ...] = ("cot", "mild-equations", "mild-direct", "mild-no-recheck", "mild-concise")
FMT_INITIAL: tuple[str, ...] = ("cot", "mild-concise", "fmt-concise-eq", "fmt-adaptive", "fmt-adaptive-demo")
# Worked examples attached to a seed (invented problems, no benchmark items); kept by crossover/mutation via few_shot.
SEED_FEW_SHOT: dict[str, tuple[tuple[str, str], ...]] = {
    "fmt-adaptive-demo": (
        ("A shop sells pens at $3 each and notebooks at $5 each. Lena buys 4 pens and 2 notebooks and pays with a $50 bill. How much change does she get?",
         "pens = 4*3 = 12\nnotebooks = 2*5 = 10\ntotal = 12 + 10 = 22\nchange = 50 - 22 = 28\nThe answer is 28."),
        ("Five runners A, B, C, D and E finish a race with no ties. A finishes before B. C finishes immediately after D. E finishes last. B finishes before D. Who finishes first?",
         "A<B; B<D; D->C adjacent; E=5th\nchain: A<B<D<C, E last\norder: A,B,D,C,E\nThe answer is A."),
        ("A person is allergic to cats because of the Fel d 1 protein. Could they safely adopt a hairless sphynx cat? Answer yes or no.",
         "- Fel d 1 comes from saliva and skin, not fur\n- sphynx has no fur but still has skin and saliva\n- -> still exposed to Fel d 1\nThe answer is no."),
    ),
}

_EXPLORE_PARADIGMS: tuple[tuple[str, str], ...] = (
    (
        "register-pseudocode",
        "single-assignment pseudocode registers (r1=..., r2=..., return r2) with no prose comments",
    ),
    (
        "constraint-ledger",
        "compact constraint and elimination ledger (C1: ...; elim X; => Y)",
    ),
    (
        "dependency-chain",
        "directed value-flow dependency chain (inputs -> subgoal1 -> subgoal2 -> answer)",
    ),
    (
        "delta-table",
        "minimal pipe-delimited state table (step | var=val) logging only changed variables",
    ),
    (
        "goal-backward",
        "backward goal decomposition (need X <- Y, Z; compute only required terms -> X)",
    ),
    (
        "typed-micro-notation",
        "a 1-line compact operator legend (:= define, -> next, => deduce, ! eliminate) followed by a pure symbolic trace",
    ),
    (
        "self-routed-hybrid",
        "a shared anti-bloat core (no prompt restatement or re-checks) plus a 1-token input-conditioned mode tag "
        "([EQ] equations for math, [ST] state deltas for tracking, [LOG] symbolic rules for logic)",
    ),
)

_SKILL_RE = re.compile(r"<skill>(.*?)</skill>", re.DOTALL | re.IGNORECASE)
_RATIONALE_RE = re.compile(r"<rationale>(.*?)</rationale>", re.DOTALL | re.IGNORECASE)
_INSTR_WRAP_RE = re.compile(r"^\s*<instruction>(.*)</instruction>\s*$", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_WORD_RE = re.compile(r"[a-z0-9]+")
_BLOAT_HEDGE_RE = re.compile(
    r"\b(wait|let me check|let's check|double[- ]check|verify|actually|hold on|alternatively|to be sure|recheck|check again)\b",
    re.IGNORECASE,
)

_VALID_COST_METRICS = ("output", "total", "reasoning")
_VALID_SEED_MODES = ("representation", "length")
_UNSET = object()
_TOL = 1e-9

LENGTH_INITIAL: tuple[str, ...] = (
    "cot",
    "len-gepa-hbest",
    "len-brief-only",
    "len-budget-30",
    "len-budget-100",
)

LENGTH_SEED_ARCHETYPES: dict[str, tuple[str, str]] = {
    "len-gepa-hbest": (
        "h_best (gepa-i1-c0) drafting + direct brevity baseline",
        "Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most.\n"
        "Answer the question directly. Do not explain.",
    ),
    "len-brief-only": (
        "format-free brevity control (H-008)",
        "Keep your thinking brief. End with the exact final answer.",
    ),
    "len-budget-30": (
        "tight 30-word budget seed (H-015 top val accuracy)",
        "Think in at most 30 words. End with the exact final answer.",
    ),
    "len-budget-100": (
        "100-word budget seed (H-015 lowest budget cost)",
        "Think in at most 100 words. End with the exact final answer.",
    ),
}

_LENGTH_EXPLORE_PARADIGMS: tuple[tuple[str, str], ...] = (
    (
        "terse-imperative",
        "two crisp imperatives: ultra-short internal reasoning plus direct answer with zero visible explanation",
    ),
    (
        "word-cap-direct",
        "an explicit short per-step or total word cap paired with direct final-answer-only output",
    ),
    (
        "no-recheck-brief",
        "keep internal thinking brief and forbid re-checking, second-guessing, or restarting once a candidate answer is found",
    ),
    (
        "minimal-steps-direct",
        "solve in the fewest possible mental steps without prose filler and output only the requested answer",
    ),
    (
        "zero-preamble",
        "skip question restatement, framing, and explanations entirely; think concisely and emit only the final answer",
    ),
    (
        "decisive-finish",
        "reason briefly to the first verified conclusion and stop immediately without extra verification or commentary",
    ),
    (
        "hybrid-brevity",
        "combine concise 4-6 word mental drafts on multi-step problems with immediate direct answering on simple ones",
    ),
)


# ------------------------------------------------------------------ validation helpers


def _check_non_negative_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an int >= 0, got {value!r}")
    return value


def _check_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be an int > 0, got {value!r}")
    return value


def _check_non_negative_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0.0:
        raise ValueError(f"{name} must be a float >= 0, got {value!r}")
    return float(value)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _word_tokens(text: str) -> set[str]:
    return set(_WORD_RE.findall((text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    wa, wb = _word_tokens(a), _word_tokens(b)
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


# ------------------------------------------------------------------ stats & Pareto


@dataclass(frozen=True)
class _SkillStats:
    round_idx: int
    ev: SkillEvaluation
    mean_acc: float
    raw_cost: float
    norm_cost: float
    acc_delta: float
    worst_acc_delta: float
    mean_output_tokens: float
    mean_reasoning_tokens: float
    reasoning_ratio: float
    truncation_rate: float
    feasible: bool
    near_feasible: bool
    bench_acc: dict[str, float]
    bench_cost: dict[str, float]


@dataclass(frozen=True)
class _SlotSpec:
    operation: str
    parents: tuple[_SkillStats, ...]
    paradigm: tuple[str, str] | None = None
    directive: str = ""


def _bench_cost(result: EvalResult, cost_metric: str) -> float:
    if cost_metric == "output":
        return float(result.avg_output_tokens)
    if cost_metric == "total":
        return float(result.avg_total_tokens)
    if cost_metric == "reasoning":
        return float(result.avg_reasoning_tokens)
    raise ValueError(f"unknown cost_metric '{cost_metric}'")


def _raw_summary(ev: SkillEvaluation, cost_metric: str) -> tuple[float, float, float, float, float]:
    """Return ``(mean_acc, raw_cost, mean_out, mean_think, trunc_rate)`` over benchmarks with ``n > 0``."""
    active = [r for r in ev.results.values() if r.n > 0]
    if not active:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    k = len(active)
    mean_acc = sum(r.accuracy for r in active) / k
    raw_cost = sum(_bench_cost(r, cost_metric) for r in active) / k
    mean_out = sum(r.avg_output_tokens for r in active) / k
    mean_think = sum(r.avg_reasoning_tokens for r in active) / k
    trunc_rate = sum(r.truncation_rate for r in active) / k
    return mean_acc, raw_cost, mean_out, mean_think, trunc_rate


def _find_anchor(
    rounds: list[list[SkillEvaluation]],
    cost_metric: str,
    anchor_id: str,
) -> tuple[int, SkillEvaluation] | None:
    """Locate the anchor skill (first match for ``anchor_id``, else highest-accuracy Round 0 or global)."""
    for r_idx, rnd in enumerate(rounds):
        for ev in rnd:
            if ev.skill_id == anchor_id and any(r.n > 0 for r in ev.results.values()):
                return r_idx, ev
    for r_idx, rnd in enumerate(rounds):
        for ev in rnd:
            if ev.skill_id == anchor_id:
                return r_idx, ev

    pool = [(0, ev) for ev in rounds[0]] if rounds and rounds[0] else [
        (r_idx, ev) for r_idx, rnd in enumerate(rounds) for ev in rnd
    ]
    if not pool:
        return None

    def _key(item: tuple[int, SkillEvaluation]) -> tuple[float, float, int, str]:
        r_idx, ev = item
        acc, cost, _, _, _ = _raw_summary(ev, cost_metric)
        return (-acc, cost, r_idx, ev.skill_id)

    return min(pool, key=_key)


def _compute_stats(
    rounds: list[list[SkillEvaluation]],
    cost_metric: str,
    anchor_id: str,
    epsilon: float,
    per_benchmark_epsilon: float | None,
    repair_band: float,
) -> tuple[_SkillStats | None, list[_SkillStats], dict[str, float], dict[str, float]]:
    """Compute anchor-normalized statistics for every evaluation across all rounds."""
    anchor_pair = _find_anchor(rounds, cost_metric, anchor_id)
    if anchor_pair is None:
        return None, [], {}, {}

    anchor_round, anchor_ev = anchor_pair
    anchor_acc: dict[str, float] = {}
    anchor_cost: dict[str, float] = {}
    for bench, res in anchor_ev.results.items():
        if res.n > 0:
            anchor_acc[bench] = float(res.accuracy)
            anchor_cost[bench] = max(_bench_cost(res, cost_metric), 1.0)
    anchor_mean_acc, _, _, _, _ = _raw_summary(anchor_ev, cost_metric)

    fallback_cost: dict[str, float] = {}
    for rnd in rounds:
        for ev in rnd:
            for bench, res in ev.results.items():
                if res.n > 0:
                    c = max(_bench_cost(res, cost_metric), 1.0)
                    fallback_cost[bench] = max(fallback_cost.get(bench, 1.0), c)

    all_stats: list[_SkillStats] = []
    anchor_stats: _SkillStats | None = None
    for r_idx, rnd in enumerate(rounds):
        for ev in rnd:
            active = [(b, r) for b, r in ev.results.items() if r.n > 0]
            if not active:
                st = _SkillStats(
                    round_idx=r_idx,
                    ev=ev,
                    mean_acc=0.0,
                    raw_cost=0.0,
                    norm_cost=1.0,
                    acc_delta=-anchor_mean_acc,
                    worst_acc_delta=-anchor_mean_acc,
                    mean_output_tokens=0.0,
                    mean_reasoning_tokens=0.0,
                    reasoning_ratio=0.0,
                    truncation_rate=0.0,
                    feasible=False,
                    near_feasible=False,
                    bench_acc={},
                    bench_cost={},
                )
            else:
                mean_acc, raw_cost, mean_out, mean_think, trunc_rate = _raw_summary(ev, cost_metric)
                bench_acc = {b: float(r.accuracy) for b, r in active}
                bench_cost = {b: _bench_cost(r, cost_metric) for b, r in active}
                ratios = [
                    bench_cost[b] / max(anchor_cost.get(b, fallback_cost.get(b, 1.0)), 1.0)
                    for b, _ in active
                ]
                norm_cost = sum(ratios) / len(ratios)
                shared = [b for b in bench_acc if b in anchor_acc]
                if shared:
                    deltas = [bench_acc[b] - anchor_acc[b] for b in shared]
                    acc_delta = sum(deltas) / len(deltas)
                    worst_acc_delta = min(deltas)
                else:
                    acc_delta = mean_acc - anchor_mean_acc
                    worst_acc_delta = acc_delta
                feasible = acc_delta >= -epsilon - _TOL
                if per_benchmark_epsilon is not None:
                    feasible = feasible and (worst_acc_delta >= -per_benchmark_epsilon - _TOL)
                near_feasible = (not feasible) and (acc_delta >= -(epsilon + repair_band) - _TOL)
                st = _SkillStats(
                    round_idx=r_idx,
                    ev=ev,
                    mean_acc=mean_acc,
                    raw_cost=raw_cost,
                    norm_cost=norm_cost,
                    acc_delta=acc_delta,
                    worst_acc_delta=worst_acc_delta,
                    mean_output_tokens=mean_out,
                    mean_reasoning_tokens=mean_think,
                    reasoning_ratio=mean_think / max(mean_out, 1.0),
                    truncation_rate=trunc_rate,
                    feasible=feasible,
                    near_feasible=near_feasible,
                    bench_acc=bench_acc,
                    bench_cost=bench_cost,
                )
            all_stats.append(st)
            if r_idx == anchor_round and ev is anchor_ev:
                anchor_stats = st
    return anchor_stats, all_stats, anchor_acc, anchor_cost


def _dominates(b: _SkillStats, a: _SkillStats) -> bool:
    return (
        b.mean_acc >= a.mean_acc - _TOL
        and b.norm_cost <= a.norm_cost + _TOL
        and (b.mean_acc > a.mean_acc + _TOL or b.norm_cost < a.norm_cost - _TOL)
    )


def _pareto_frontier(stats: list[_SkillStats]) -> list[_SkillStats]:
    """Return non-dominated evaluations over ``(mean_acc, -norm_cost)`` sorted deterministically."""
    active = [s for s in stats if s.bench_acc]
    if not active:
        return []
    nd = [s for s in active if not any(_dominates(other, s) for other in active if other is not s)]
    dedup: dict[tuple[int, int], _SkillStats] = {}
    for s in sorted(nd, key=lambda x: (-x.mean_acc, x.norm_cost, x.raw_cost, x.round_idx, x.ev.skill_id)):
        key = (round(s.mean_acc * 1_000_000), round(s.norm_cost * 1_000_000))
        dedup.setdefault(key, s)
    return sorted(dedup.values(), key=lambda x: (-x.mean_acc, x.norm_cost, x.round_idx, x.ev.skill_id))


def _best_feasible(stats: list[_SkillStats]) -> _SkillStats | None:
    feas = [s for s in stats if s.feasible and s.bench_acc]
    if not feas:
        return None
    return min(feas, key=lambda s: (s.norm_cost, -s.mean_acc, s.raw_cost, s.round_idx, s.ev.skill_id))


def _benchmark_specialists(
    stats: list[_SkillStats],
    anchor_acc: dict[str, float],
    epsilon: float,
) -> dict[str, _SkillStats]:
    """For each active benchmark, choose the lowest-cost skill meeting ``anchor_acc - epsilon`` (or highest acc)."""
    benches: list[str] = []
    for s in stats:
        for b in s.bench_acc:
            if b not in benches:
                benches.append(b)
    out: dict[str, _SkillStats] = {}
    for b in benches:
        cands = [s for s in stats if b in s.bench_acc]
        if not cands:
            continue
        floor = anchor_acc.get(b, max(s.bench_acc[b] for s in cands)) - epsilon - _TOL
        ok = [s for s in cands if s.bench_acc[b] >= floor]
        if ok:
            out[b] = min(ok, key=lambda s: (s.bench_cost[b], -s.bench_acc[b], s.norm_cost, s.ev.skill_id))
        else:
            out[b] = min(cands, key=lambda s: (-s.bench_acc[b], s.bench_cost[b], s.ev.skill_id))
    return out


def _count_stagnant_rounds(
    rounds: list[list[SkillEvaluation]],
    all_stats: list[_SkillStats],
    min_improvement: float,
    epsilon: float,
    repair_band: float,
) -> int:
    """Count trailing optimization rounds without feasible token reduction or relevant Pareto progress."""
    if len(rounds) <= 1 or not all_stats:
        return 0
    by_round: dict[int, list[_SkillStats]] = {}
    for st in all_stats:
        by_round.setdefault(st.round_idx, []).append(st)

    cum: list[_SkillStats] = list(by_round.get(0, []))
    bf = _best_feasible(cum)
    prev_feas_cost = bf.norm_cost if bf is not None else None
    prev_frontier_pts = {(round(s.mean_acc, 6), round(s.norm_cost, 6)) for s in _pareto_frontier(cum)}

    stagnant = 0
    acc_floor = -(epsilon + repair_band) - _TOL
    for r_idx in range(1, len(rounds)):
        cum.extend(by_round.get(r_idx, []))
        curr_bf = _best_feasible(cum)
        curr_feas_cost = curr_bf.norm_cost if curr_bf is not None else None
        curr_frontier = _pareto_frontier(cum)

        progressed = False
        if prev_feas_cost is None and curr_feas_cost is not None:
            progressed = True
        elif prev_feas_cost is not None and curr_feas_cost is not None:
            rel_drop = (prev_feas_cost - curr_feas_cost) / max(prev_feas_cost, _TOL)
            if rel_drop >= min_improvement:
                progressed = True
        if not progressed:
            for s in curr_frontier:
                if s.round_idx == r_idx and s.acc_delta >= acc_floor:
                    pt = (round(s.mean_acc, 6), round(s.norm_cost, 6))
                    if pt not in prev_frontier_pts:
                        progressed = True
                        break

        stagnant = 0 if progressed else stagnant + 1
        prev_feas_cost = curr_feas_cost
        prev_frontier_pts = {(round(s.mean_acc, 6), round(s.norm_cost, 6)) for s in curr_frontier}
    return stagnant


def _edit_budget(iteration: int, max_edits: int, min_edits: int, schedule_rounds: int) -> int:
    """Cosine-annealed atomic edit budget ``L_t`` from ``max_edits`` down to ``min_edits`` (SkillOpt)."""
    if schedule_rounds <= 1 or max_edits <= min_edits:
        return min_edits
    t = min(max(iteration - 1, 0), schedule_rounds - 1) / (schedule_rounds - 1)
    val = round(min_edits + 0.5 * (max_edits - min_edits) * (1.0 + math.cos(math.pi * t)))
    return max(min_edits, min(max_edits, int(val)))


def _rejected_directions(all_stats: list[_SkillStats], limit: int) -> list[str]:
    """Summarize recent child directions that regressed relative to their primary parent."""
    if limit <= 0 or not all_stats:
        return []
    by_id: dict[str, _SkillStats] = {}
    for st in all_stats:
        by_id.setdefault(st.ev.skill_id, st)

    rejected: list[tuple[tuple[int, float, float, str], str]] = []
    for st in all_stats:
        if st.round_idx <= 0 or not st.bench_acc:
            continue
        sk = st.ev.skill
        if sk.origin is not None and sk.origin.parents:
            pid = sk.origin.parents[0]
            op = sk.origin.operation
        elif sk.parent_id:
            pid = sk.parent_id
            op = "edit"
        else:
            continue
        parent = by_id.get(pid)
        if parent is None or not parent.bench_acc:
            continue
        d_acc = st.mean_acc - parent.mean_acc
        d_cost = st.norm_cost - parent.norm_cost
        is_rejected = (
            (parent.feasible and not st.feasible and d_acc < -_TOL)
            or (d_acc < -0.01 and d_cost >= -0.05)
            or (d_cost > 0.05 and d_acc <= _TOL)
        )
        if not is_rejected:
            continue
        raw_note = sk.origin.note.strip() if sk.origin is not None and sk.origin.note.strip() else ""
        summary = (raw_note or sk.instruction.strip())[:140]
        line = (
            f"- [{op}] {sk.id} (from {pid}): REJECTED "
            f"(acc {d_acc:+.3f}, norm_cost {d_cost:+.2f}x) — {summary}"
        )
        rejected.append(((-st.round_idx, d_acc, -d_cost, sk.id), line))

    rejected.sort(key=lambda pair: pair[0])
    return [line for _, line in rejected[:limit]]


def _item_solve_counts(all_stats: list[_SkillStats]) -> dict[tuple[str, str], tuple[int, int]]:
    """Map ``(benchmark, example_id)`` -> ``(num_correct, num_total)`` across all evaluated skills."""
    counts: dict[tuple[str, str], list[int]] = {}
    for st in all_stats:
        for bench, res in st.ev.results.items():
            if res.n <= 0:
                continue
            for it in res.items:
                pair = counts.setdefault((bench, it.example_id), [0, 0])
                pair[1] += 1
                if it.correct:
                    pair[0] += 1
    return {k: (v[0], v[1]) for k, v in counts.items()}


# ------------------------------------------------------------------ diagnostics


def _item_trace(it: ItemResult, max_chars: int) -> str:
    think = (it.reasoning_text or "").strip()
    vis = (it.response_text or "").strip()
    if think and vis:
        combined = f"<think>{think}</think> {vis}"
    else:
        combined = think or vis
    if len(combined) > max_chars:
        return combined[:max_chars] + "..."
    return combined


def _diagnose_bloat(ev: SkillEvaluation) -> list[str]:
    """Automated diagnosis of token waste patterns across correct predictions."""
    correct_items: list[ItemResult] = []
    for res in ev.results.values():
        if res.n > 0:
            correct_items.extend(it for it in res.items if it.correct)
    notes: list[str] = []
    if correct_items:
        n = len(correct_items)
        avg_out = sum(it.usage.output_tokens for it in correct_items) / n
        avg_think = sum(it.usage.reasoning_tokens for it in correct_items) / n
        think_share = avg_think / max(avg_out, 1.0)
        if think_share >= 0.70 and avg_think > 0:
            notes.append(
                f"Internal <think> tokens dominate output ({think_share:.0%}, avg {avg_think:.1f}/{avg_out:.1f} tok); "
                "require the shorthand notation INSIDE internal thinking as well as visible output."
            )
        hedge_hits = 0
        restate_hits = 0
        restate_elig = 0
        for it in correct_items:
            trace = f"{it.reasoning_text or ''} {it.response_text or ''}"
            if _BLOAT_HEDGE_RE.search(trace):
                hedge_hits += 1
            q_words = _word_tokens(it.question)
            if len(q_words) >= 6:
                restate_elig += 1
                prefix = (it.reasoning_text or it.response_text or "")[:140]
                p_words = _word_tokens(prefix)
                if p_words and len(q_words & p_words) / len(q_words) >= 0.45:
                    restate_hits += 1
        if hedge_hits / n >= 0.25:
            notes.append(
                f"{hedge_hits}/{n} correct traces show self-verification/backtracking loops ('wait/verify/double-check'); "
                "explicitly forbid re-checking finished derivations."
            )
        if restate_elig > 0 and restate_hits / restate_elig >= 0.25:
            notes.append(
                f"{restate_hits}/{restate_elig} correct traces restate prompt facts upfront; "
                "forbid copying or paraphrasing problem text before computing."
            )

    active = [r for r in ev.results.values() if r.n > 0]
    if active:
        trunc_rate = sum(r.truncation_rate for r in active) / len(active)
        if trunc_rate > 0.0:
            notes.append(
                f"Truncation rate is {trunc_rate:.1%}; enforce bounded step counts or direct termination at the final answer."
            )
    return notes


def _verbose_successes(
    ev: SkillEvaluation,
    k: int,
    max_chars: int,
    compact_ref_evals: list[SkillEvaluation] | tuple[SkillEvaluation, ...] = (),
) -> list[str]:
    """Select up to ``k`` highest-token *correct* traces across active benchmarks, with compact contrast."""
    if k <= 0:
        return []
    compact_map: dict[tuple[str, str], tuple[str, ItemResult]] = {}
    for ref in compact_ref_evals:
        if ref.skill_id == ev.skill_id:
            continue
        for key, res in ref.results.items():
            for it in res.items:
                if not it.correct:
                    continue
                cur = compact_map.get((key, it.example_id))
                cand_key = (it.usage.output_tokens, it.usage.reasoning_tokens, ref.skill_id)
                if cur is None or cand_key < (cur[1].usage.output_tokens, cur[1].usage.reasoning_tokens, cur[0]):
                    compact_map[(key, it.example_id)] = (ref.skill_id, it)

    buckets: list[tuple[str, list[ItemResult]]] = []
    for key, res in ev.results.items():
        if res.n <= 0:
            continue
        items = sorted(
            (it for it in res.items if it.correct),
            key=lambda it: (-it.usage.output_tokens, -it.usage.reasoning_tokens, it.example_id),
        )
        if items:
            buckets.append((key, items))
    if not buckets:
        return []

    lines: list[str] = []
    idx = 0
    while len(lines) < k:
        progressed = False
        for key, items in buckets:
            if idx < len(items):
                it = items[idx]
                vis_tok = max(0, it.usage.output_tokens - it.usage.reasoning_tokens)
                entry = (
                    f"[{key}] out={it.usage.output_tokens} (think={it.usage.reasoning_tokens}, vis={vis_tok}) "
                    f"| Q: {it.question[:180]}\n  Trace: {_item_trace(it, max_chars)}"
                )
                ref_hit = compact_map.get((key, it.example_id))
                if ref_hit is not None:
                    other_id, other_it = ref_hit
                    if (
                        other_it.usage.output_tokens <= 0.85 * it.usage.output_tokens
                        and (it.usage.output_tokens - other_it.usage.output_tokens) >= 5
                    ):
                        entry += (
                            f"\n  Compact contrast — '{other_id}' solved this in "
                            f"{other_it.usage.output_tokens} tok: "
                            f"{_item_trace(other_it, max(160, max_chars // 2))}"
                        )
                lines.append(entry)
                progressed = True
                if len(lines) >= k:
                    break
        if not progressed:
            break
        idx += 1
    return lines


def _durable_success_summary(ev: SkillEvaluation, max_chars: int) -> str:
    """Return the single most compact correct trace of ``ev`` as a preservation anchor."""
    best: tuple[tuple[int, int, str, str], str, ItemResult] | None = None
    for key, res in ev.results.items():
        if res.n <= 0:
            continue
        for it in res.items:
            if not it.correct:
                continue
            sort_key = (it.usage.output_tokens, it.usage.reasoning_tokens, key, it.example_id)
            if best is None or sort_key < best[0]:
                best = (sort_key, key, it)
    if best is None:
        return ""
    _, key, it = best
    return (
        f"Durable winning behavior to PRESERVE on '{ev.skill_id}': solved [{key}] in "
        f"{it.usage.output_tokens} tok — {_item_trace(it, max(160, max_chars // 2))}"
    )


def _cluster_failures(ev: SkillEvaluation, reference_evals: list[SkillEvaluation]) -> str:
    """Aggregate wrong items into structural failure clusters (AgentGrad)."""
    solved_by_ref: set[tuple[str, str]] = set()
    for ref in reference_evals:
        if ref.skill_id == ev.skill_id:
            continue
        for key, res in ref.results.items():
            for it in res.items:
                if it.correct:
                    solved_by_ref.add((key, it.example_id))

    counts = {"information_loss": 0, "format_or_empty": 0, "truncation": 0, "hard_unsolved": 0}
    total = 0
    for key, res in ev.results.items():
        if res.n <= 0:
            continue
        for it in res.items:
            if it.correct:
                continue
            total += 1
            if it.truncated:
                counts["truncation"] += 1
            elif it.prediction is None:
                counts["format_or_empty"] += 1
            elif (key, it.example_id) in solved_by_ref:
                counts["information_loss"] += 1
            else:
                counts["hard_unsolved"] += 1
    if total == 0:
        return ""
    summary = ", ".join(f"{name}={n}" for name, n in counts.items() if n > 0)
    return f"Failure clusters (fix the underlying general rule, not individual questions): {summary}"


def _contrastive_failures(
    ev: SkillEvaluation,
    reference_evals: list[SkillEvaluation],
    k: int,
    max_chars: int,
    solve_counts: dict[tuple[str, str], tuple[int, int]] | None = None,
) -> list[str]:
    """Select up to ``k`` errors, prioritizing discriminative mixed-outcome and reference-matched items."""
    if k <= 0:
        return []
    ref_map: dict[tuple[str, str], tuple[str, ItemResult]] = {}
    for ref in reference_evals:
        if ref.skill_id == ev.skill_id:
            continue
        for key, res in ref.results.items():
            for it in res.items:
                if it.correct and (key, it.example_id) not in ref_map:
                    ref_map[(key, it.example_id)] = (ref.skill_id, it)

    def _is_discriminative(bench: str, ex_id: str) -> int:
        if solve_counts is None:
            return 0
        c, tot = solve_counts.get((bench, ex_id), (0, 0))
        return 0 if 0 < c < tot else 1

    buckets: list[tuple[str, list[ItemResult]]] = []
    for key, res in ev.results.items():
        if res.n <= 0:
            continue
        wrong = [it for it in res.items if not it.correct]
        if wrong:
            wrong.sort(
                key=lambda it: (
                    _is_discriminative(key, it.example_id),
                    0 if (key, it.example_id) in ref_map else 1,
                    0 if it.truncated else 1,
                    it.example_id,
                )
            )
            buckets.append((key, wrong))
    if not buckets:
        return []

    lines: list[str] = []
    idx = 0
    while len(lines) < k:
        progressed = False
        for key, items in buckets:
            if idx < len(items):
                it = items[idx]
                trunc_tag = " [TRUNCATED]" if it.truncated else ""
                entry = (
                    f"[{key} #{len(lines) + 1}]{trunc_tag} Q: {it.question[:180]}\n"
                    f"  Pred: {it.prediction!r} | Gold: {it.gold!r}\n"
                    f"  Failed trace: {_item_trace(it, max_chars)}"
                )
                ref_hit = ref_map.get((key, it.example_id))
                if ref_hit is not None:
                    ref_id, ref_it = ref_hit
                    entry += (
                        f"\n  Contrast — '{ref_id}' solved this in {ref_it.usage.output_tokens} tok: "
                        f"{_item_trace(ref_it, max(180, max_chars // 2))}"
                    )
                lines.append(entry)
                progressed = True
                if len(lines) >= k:
                    break
        if not progressed:
            break
        idx += 1
    return lines


# ------------------------------------------------------------------ candidate parsing


def _clean_instruction(raw: str) -> str:
    s = (raw or "").strip()
    m_fence = _FENCE_RE.match(s)
    if m_fence:
        s = m_fence.group(1).strip()
    m_wrap = _INSTR_WRAP_RE.match(s)
    if m_wrap:
        s = m_wrap.group(1).strip()
    return s


def _parse_candidate(
    text: str | None,
    truncated: bool,
    seen_norm: set[str],
    parent_instructions: list[str],
    max_skill_chars: int,
    max_parent_similarity: float,
) -> tuple[str, str, str | None]:
    """Return ``(instruction, rationale, rejection_reason_or_None)``."""
    raw = text or ""
    rat_matches = _RATIONALE_RE.findall(raw)
    rationale = re.sub(r"\s+", " ", rat_matches[-1]).strip()[:240] if rat_matches else ""

    blocks = _SKILL_RE.findall(raw)
    if blocks:
        instruction = _clean_instruction(blocks[-1])
    elif truncated:
        return "", rationale, "truncated"
    else:
        stripped = _RATIONALE_RE.sub("", raw)
        instruction = _clean_instruction(stripped)

    norm = _normalize_text(instruction)
    if not norm or norm in {"...", "<your skill>", "<skill>", "none", "n/a"}:
        return instruction, rationale, "empty"
    if len(instruction) > max_skill_chars:
        return instruction, rationale, "too_long"
    if norm in seen_norm:
        return instruction, rationale, "duplicate"
    if max_parent_similarity < 1.0:
        for p_instr in parent_instructions:
            if _jaccard(instruction, p_instr) >= max_parent_similarity:
                return instruction, rationale, "too_similar"
    return instruction, rationale, None


# ------------------------------------------------------------------ optimizer


@register_optimizer("rep_pareto")
class RepParetoOptimizer(Optimizer):
    """Representation-aware reflective Pareto optimizer for token-efficient reasoning skills."""

    def __init__(
        self,
        llm: BaseLLM,
        initial: list[str] | tuple[str, ...] | object = _UNSET,
        seed_mode: str = "representation",
        anchor_id: str = "cot",
        epsilon: float = 0.02,
        per_benchmark_epsilon: float | None = None,
        repair_band: float = 0.12,
        cost_metric: str = "output",
        num_candidates: int = 4,
        top_k: int = 6,
        num_failures: int = 3,
        num_verbose: int = 2,
        max_trace_chars: int = 500,
        max_skill_chars: int = 1200,
        max_parent_similarity: float = 0.94,
        max_retries: int = 2,
        patience: int | None = 3,
        min_improvement: float = 0.01,
        max_edits: int = 3,
        min_edits: int = 1,
        edit_schedule_rounds: int = 6,
        max_rejected_notes: int = 4,
        **gen_kwargs,
    ) -> None:
        if not isinstance(seed_mode, str) or seed_mode not in _VALID_SEED_MODES:
            raise ValueError(f"seed_mode must be one of {_VALID_SEED_MODES}, got {seed_mode!r}")
        if initial is _UNSET:
            initial = LENGTH_INITIAL if seed_mode == "length" else DEFAULT_INITIAL
        if isinstance(initial, str) or not isinstance(initial, (list, tuple)) or not initial:
            raise ValueError(f"initial must be a non-empty list/tuple of skill names, got {initial!r}")
        init_list = [str(name) for name in initial]
        known_seeds = set(BASELINE_NAMES) | set(SEED_ARCHETYPES) | set(LENGTH_SEED_ARCHETYPES)
        seen_init: set[str] = set()
        for name in init_list:
            if name not in known_seeds:
                raise ValueError(
                    f"unknown initial skill '{name}'; available: {', '.join(sorted(known_seeds))}"
                )
            if name in seen_init:
                raise ValueError(f"duplicate initial skill '{name}'")
            seen_init.add(name)

        if not isinstance(anchor_id, str) or not anchor_id.strip():
            raise ValueError(f"anchor_id must be a non-empty string, got {anchor_id!r}")
        if cost_metric not in _VALID_COST_METRICS:
            raise ValueError(f"cost_metric must be one of {_VALID_COST_METRICS}, got {cost_metric!r}")

        epsilon_f = _check_non_negative_float(epsilon, "epsilon")
        per_bench_eps_f = (
            None
            if per_benchmark_epsilon is None
            else _check_non_negative_float(per_benchmark_epsilon, "per_benchmark_epsilon")
        )
        repair_band_f = _check_non_negative_float(repair_band, "repair_band")
        num_candidates_i = _check_non_negative_int(num_candidates, "num_candidates")
        top_k_i = _check_non_negative_int(top_k, "top_k")
        num_failures_i = _check_non_negative_int(num_failures, "num_failures")
        num_verbose_i = _check_non_negative_int(num_verbose, "num_verbose")
        max_trace_chars_i = _check_non_negative_int(max_trace_chars, "max_trace_chars")
        max_skill_chars_i = _check_positive_int(max_skill_chars, "max_skill_chars")

        if (
            isinstance(max_parent_similarity, bool)
            or not isinstance(max_parent_similarity, (int, float))
            or not (0.0 < float(max_parent_similarity) <= 1.0)
        ):
            raise ValueError(f"max_parent_similarity must be in (0, 1], got {max_parent_similarity!r}")
        max_sim_f = float(max_parent_similarity)

        max_retries_i = _check_non_negative_int(max_retries, "max_retries")
        patience_i = None if patience is None else _check_positive_int(patience, "patience")
        min_imp_f = _check_non_negative_float(min_improvement, "min_improvement")
        max_edits_i = _check_positive_int(max_edits, "max_edits")
        min_edits_i = _check_positive_int(min_edits, "min_edits")
        if min_edits_i > max_edits_i:
            raise ValueError(f"min_edits ({min_edits_i}) must be <= max_edits ({max_edits_i})")
        edit_sched_i = _check_positive_int(edit_schedule_rounds, "edit_schedule_rounds")
        max_rej_i = _check_non_negative_int(max_rejected_notes, "max_rejected_notes")

        super().__init__(
            llm,
            initial=init_list,
            seed_mode=seed_mode,
            anchor_id=anchor_id,
            epsilon=epsilon_f,
            per_benchmark_epsilon=per_bench_eps_f,
            repair_band=repair_band_f,
            cost_metric=cost_metric,
            num_candidates=num_candidates_i,
            top_k=top_k_i,
            num_failures=num_failures_i,
            num_verbose=num_verbose_i,
            max_trace_chars=max_trace_chars_i,
            max_skill_chars=max_skill_chars_i,
            max_parent_similarity=max_sim_f,
            max_retries=max_retries_i,
            patience=patience_i,
            min_improvement=min_imp_f,
            max_edits=max_edits_i,
            min_edits=min_edits_i,
            edit_schedule_rounds=edit_sched_i,
            max_rejected_notes=max_rej_i,
            **gen_kwargs,
        )
        self.initial = init_list
        self.seed_mode = seed_mode
        self.anchor_id = anchor_id
        self.epsilon = epsilon_f
        self.per_benchmark_epsilon = per_bench_eps_f
        self.repair_band = repair_band_f
        self.cost_metric = cost_metric
        self.num_candidates = num_candidates_i
        self.top_k = top_k_i
        self.num_failures = num_failures_i
        self.num_verbose = num_verbose_i
        self.max_trace_chars = max_trace_chars_i
        self.max_skill_chars = max_skill_chars_i
        self.max_parent_similarity = max_sim_f
        self.max_retries = max_retries_i
        self.patience = patience_i
        self.min_improvement = min_imp_f
        self.max_edits = max_edits_i
        self.min_edits = min_edits_i
        self.edit_schedule_rounds = edit_sched_i
        self.max_rejected_notes = max_rej_i
        self.gen_kwargs = dict(gen_kwargs)

    # ------------------------------------------------------------------ Round 0

    def initial_prompts(self) -> list[Skill]:
        archetypes = {**SEED_ARCHETYPES, **LENGTH_SEED_ARCHETYPES}
        skills: list[Skill] = []
        for name in self.initial:
            if name in BASELINE_NAMES:
                note = f"anchor baseline '{name}'" if name == self.anchor_id else f"baseline '{name}'"
                skills.append(
                    dataclasses.replace(
                        get_baseline(name),
                        origin=SkillOrigin(parents=[], operation="initial", note=note),
                    )
                )
            else:
                desc, instr = archetypes[name]
                skills.append(
                    Skill(
                        id=name,
                        instruction=instr,
                        few_shot=[FewShotExample(question=q, answer=a) for q, a in SEED_FEW_SHOT.get(name, ())],
                        metadata={"optimizer": "rep_pareto", "seed_mode": self.seed_mode, "seed_archetype": name},
                        origin=SkillOrigin(
                            parents=[],
                            operation="initial",
                            note=f"seed archetype '{name}': {desc}",
                        ),
                    )
                )
        return skills

    # ------------------------------------------------------------------ Planning

    @staticmethod
    def _lineage_counts(all_stats: list[_SkillStats]) -> tuple[dict[str, int], dict[tuple[str, str], int]]:
        by_parent: dict[str, int] = {}
        by_parent_op: dict[tuple[str, str], int] = {}
        for st in all_stats:
            sk = st.ev.skill
            op = sk.origin.operation if sk.origin is not None else ""
            if sk.origin is not None and sk.origin.parents:
                pid = sk.origin.parents[0]
            elif sk.parent_id:
                pid = sk.parent_id
            else:
                continue
            by_parent[pid] = by_parent.get(pid, 0) + 1
            if op:
                by_parent_op[(pid, op)] = by_parent_op.get((pid, op), 0) + 1
        return by_parent, by_parent_op

    @staticmethod
    def _tried_paradigms(all_stats: list[_SkillStats]) -> list[str]:
        tried: list[str] = []
        for st in all_stats:
            p = st.ev.skill.metadata.get("paradigm") if isinstance(st.ev.skill.metadata, dict) else None
            if isinstance(p, str) and p and p not in tried:
                tried.append(p)
        return tried

    def _next_paradigm(self, tried: list[str], offset: int) -> tuple[str, str]:
        pool = _LENGTH_EXPLORE_PARADIGMS if self.seed_mode == "length" else _EXPLORE_PARADIGMS
        tried_set = set(tried)
        untried = [pair for pair in pool if pair[0] not in tried_set]
        if untried:
            return untried[offset % len(untried)]
        idx = (len(tried) + offset) % len(pool)
        return pool[idx]

    def _pick_compress_parent(
        self,
        feasible: list[_SkillStats],
        frontier: list[_SkillStats],
        all_stats: list[_SkillStats],
        by_parent: dict[str, int],
        by_parent_op: dict[tuple[str, str], int],
        rank_offset: int,
    ) -> _SkillStats:
        pool = list(feasible) if feasible else list(frontier) or list(all_stats)
        pool.sort(
            key=lambda s: (
                by_parent_op.get((s.ev.skill_id, "compress"), 0),
                s.norm_cost,
                -s.mean_acc,
                by_parent.get(s.ev.skill_id, 0),
                s.ev.skill_id,
            )
        )
        return pool[rank_offset % len(pool)]

    def _pick_repair_parent(
        self,
        near_feasible: list[_SkillStats],
        inaccurate: list[_SkillStats],
        anchor: _SkillStats | None,
        all_stats: list[_SkillStats],
        by_parent: dict[str, int],
        by_parent_op: dict[tuple[str, str], int],
    ) -> _SkillStats | None:
        pool = list(near_feasible) if near_feasible else list(inaccurate)
        if not pool:
            return None
        pool.sort(
            key=lambda s: (
                by_parent_op.get((s.ev.skill_id, "repair"), 0),
                s.norm_cost if s.near_feasible else -s.mean_acc,
                -s.mean_acc,
                by_parent.get(s.ev.skill_id, 0),
                s.ev.skill_id,
            )
        )
        chosen = pool[0]
        if anchor is not None and chosen.ev.skill_id == anchor.ev.skill_id and len(pool) > 1:
            return pool[1]
        return chosen

    @staticmethod
    def _instance_complementarity(a: _SkillStats, b: _SkillStats) -> tuple[int, int, int]:
        """Measure per-item complementarity: ``(min_mutual_wins, total_wins, shorter_gain)``."""
        win_a = 0
        win_b = 0
        shorter_gain = 0
        for bench, res_a in a.ev.results.items():
            res_b = b.ev.results.get(bench)
            if res_a.n <= 0 or res_b is None or res_b.n <= 0:
                continue
            items_b = {it.example_id: it for it in res_b.items}
            for it_a in res_a.items:
                it_b = items_b.get(it_a.example_id)
                if it_b is None:
                    continue
                if it_a.correct and not it_b.correct:
                    win_a += 1
                elif it_b.correct and not it_a.correct:
                    win_b += 1
                elif it_a.correct and it_b.correct:
                    if abs(it_a.usage.output_tokens - it_b.usage.output_tokens) >= 5:
                        shorter_gain += 1
        return min(win_a, win_b), win_a + win_b, shorter_gain

    def _pick_crossover_parents(
        self,
        frontier: list[_SkillStats],
        specialists: dict[str, _SkillStats],
        feasible: list[_SkillStats],
        all_stats: list[_SkillStats],
    ) -> tuple[_SkillStats, _SkillStats] | None:
        # 1) Prefer two distinct per-benchmark specialists (e.g., math specialist + logic specialist)
        spec_list = list(specialists.values())
        distinct_specs: list[_SkillStats] = []
        seen_ids: set[str] = set()
        for sp in spec_list:
            if sp.ev.skill_id not in seen_ids:
                seen_ids.add(sp.ev.skill_id)
                distinct_specs.append(sp)
        if len(distinct_specs) >= 2:
            # Pair the two specialists with highest complementary gap
            best_pair: tuple[_SkillStats, _SkillStats] | None = None
            best_score = float("-inf")
            for i in range(len(distinct_specs)):
                for j in range(i + 1, len(distinct_specs)):
                    a, b = distinct_specs[i], distinct_specs[j]
                    shared = set(a.bench_acc) & set(b.bench_acc)
                    comp = sum(abs(a.bench_acc[k] - b.bench_acc[k]) for k in shared)
                    cost_bonus = 0.05 * (2.0 - min(a.norm_cost, 2.0) - min(b.norm_cost, 2.0))
                    score = comp + cost_bonus
                    if score > best_score:
                        best_score = score
                        best_pair = (a, b) if a.mean_acc >= b.mean_acc else (b, a)
            if best_pair is not None:
                return best_pair

        # 2) GEPA-style instance-level complementarity over frontier + top unique archive skills
        unique_by_id: dict[str, _SkillStats] = {}
        for st in frontier:
            unique_by_id.setdefault(st.ev.skill_id, st)
        for st in sorted(all_stats, key=lambda s: (-s.mean_acc, s.norm_cost, s.ev.skill_id)):
            if not st.bench_acc:
                continue
            unique_by_id.setdefault(st.ev.skill_id, st)
            if len(unique_by_id) >= 12:
                break
        unique = list(unique_by_id.values())
        if len(unique) < 2:
            return None

        best_inst_pair: tuple[_SkillStats, _SkillStats] | None = None
        best_inst_key: tuple[float, float, float] = (0.0, float("-inf"), float("-inf"))
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                a, b = unique[i], unique[j]
                min_win, total_win, shorter_gain = self._instance_complementarity(a, b)
                if total_win == 0 and shorter_gain == 0:
                    continue
                comp_score = 2.0 * min_win + 1.0 * total_win + 0.5 * shorter_gain
                key = (comp_score, -min(a.norm_cost, b.norm_cost), a.mean_acc + b.mean_acc)
                if key > best_inst_key:
                    best_inst_key = key
                    ordered = (
                        (a, b)
                        if (a.mean_acc, -a.norm_cost, b.ev.skill_id) >= (b.mean_acc, -b.norm_cost, a.ev.skill_id)
                        else (b, a)
                    )
                    best_inst_pair = ordered
        if best_inst_pair is not None:
            return best_inst_pair

        # 3) Fallback: highest-accuracy Pareto skill paired with shortest feasible/near-feasible skill
        acc_parent = max(unique, key=lambda s: (s.mean_acc, -s.norm_cost, s.ev.skill_id))
        others = [s for s in (feasible or unique) if s.ev.skill_id != acc_parent.ev.skill_id]
        if not others:
            others = [s for s in unique if s.ev.skill_id != acc_parent.ev.skill_id]
        if not others:
            return None
        short_parent = min(
            others,
            key=lambda s: (s.norm_cost, -s.mean_acc, s.ev.skill_id),
        )
        return (acc_parent, short_parent)

    def _plan_slots(
        self,
        anchor: _SkillStats | None,
        all_stats: list[_SkillStats],
        frontier: list[_SkillStats],
        specialists: dict[str, _SkillStats],
        stagnant_rounds: int,
    ) -> list[_SlotSpec]:
        if self.num_candidates == 0 or not all_stats:
            return []
        by_parent, by_parent_op = self._lineage_counts(all_stats)
        tried_paradigms = self._tried_paradigms(all_stats)
        feasible = [s for s in all_stats if s.feasible and s.bench_acc]
        near_feasible = [s for s in all_stats if s.near_feasible and s.bench_acc]
        inaccurate = [s for s in all_stats if not s.feasible and s.bench_acc]

        if stagnant_rounds >= 2:
            cycle = ["explore", "crossover", "compress", "repair"]
        elif not inaccurate:
            cycle = ["compress", "crossover", "compress", "explore"]
        else:
            cycle = ["compress", "repair", "crossover", "explore"]

        slots: list[_SlotSpec] = []
        compress_idx = 0
        explore_idx = 0
        for i in range(self.num_candidates):
            op = cycle[i % len(cycle)]
            if op == "repair":
                rp = self._pick_repair_parent(
                    near_feasible, inaccurate, anchor, all_stats, by_parent, by_parent_op
                )
                if rp is not None:
                    slots.append(_SlotSpec(operation="repair", parents=(rp,)))
                    continue
                op = "compress"

            if op == "crossover":
                pair = self._pick_crossover_parents(frontier, specialists, feasible, all_stats)
                if pair is not None:
                    slots.append(_SlotSpec(operation="crossover", parents=pair))
                    continue
                op = "explore"

            if op == "compress":
                cp = self._pick_compress_parent(
                    feasible, frontier, all_stats, by_parent, by_parent_op, compress_idx
                )
                directive = (
                    "Push representation compression aggressively while keeping essential intermediate state."
                    if compress_idx > 0
                    else ""
                )
                slots.append(_SlotSpec(operation="compress", parents=(cp,), directive=directive))
                compress_idx += 1
                continue

            # explore
            ep_pool = list(frontier) if frontier else list(all_stats)
            ep_pool.sort(
                key=lambda s: (
                    by_parent_op.get((s.ev.skill_id, "explore"), 0),
                    0 if s.feasible else 1,
                    s.norm_cost,
                    -s.mean_acc,
                    s.ev.skill_id,
                )
            )
            ep = ep_pool[explore_idx % len(ep_pool)]
            paradigm = self._next_paradigm(tried_paradigms, explore_idx)
            slots.append(_SlotSpec(operation="explore", parents=(ep,), paradigm=paradigm))
            explore_idx += 1

        return slots

    # ------------------------------------------------------------------ Meta-prompt

    def _scoreboard_block(
        self,
        anchor: _SkillStats | None,
        all_stats: list[_SkillStats],
        frontier: list[_SkillStats],
    ) -> str:
        chosen: list[_SkillStats] = []
        seen: set[tuple[int, str]] = set()

        def _add(st: _SkillStats) -> None:
            key = (st.round_idx, st.ev.skill_id)
            if key not in seen and len(chosen) < self.top_k:
                seen.add(key)
                chosen.append(st)

        if anchor is not None:
            _add(anchor)
        for st in frontier:
            _add(st)
        remaining = sorted(
            all_stats,
            key=lambda s: (0 if s.feasible else (1 if s.near_feasible else 2), s.norm_cost, -s.mean_acc, s.ev.skill_id),
        )
        for st in remaining:
            _add(st)

        lines = ["Candidate scoreboard (accuracy vs anchor, anchor-normalized token cost, and status):"]
        for st in chosen:
            status = "FEASIBLE" if st.feasible else ("NEAR" if st.near_feasible else "LOW-ACC")
            per_b = ", ".join(
                f"{b}: acc={st.bench_acc[b]:.3f} cost={st.bench_cost[b]:.1f}" for b in st.bench_acc
            )
            tok_info = f"skill_tok={st.ev.skill_tokens}" if st.ev.skill_tokens is not None else "skill_tok=?"
            lines.append(
                f"- {st.ev.skill_id} [{status}] mean_acc={st.mean_acc:.3f} (delta={st.acc_delta:+.3f}) "
                f"norm_cost={st.norm_cost:.2f}x out={st.mean_output_tokens:.1f} think={st.mean_reasoning_tokens:.1f} "
                f"{tok_info} | {per_b}\n"
                f"  <instruction>{st.ev.skill.instruction.strip()}</instruction>"
            )
        return "\n".join(lines)

    def _reference_evals(
        self,
        anchor: _SkillStats | None,
        all_stats: list[_SkillStats],
    ) -> list[SkillEvaluation]:
        refs: list[SkillEvaluation] = []
        if anchor is not None:
            refs.append(anchor.ev)
        best_acc = sorted(all_stats, key=lambda s: (-s.mean_acc, s.norm_cost, s.ev.skill_id))
        for st in best_acc[:3]:
            if st.ev not in refs:
                refs.append(st.ev)
        return refs

    def build_meta_prompt(
        self,
        slot: _SlotSpec,
        anchor: _SkillStats | None,
        all_stats: list[_SkillStats],
        frontier: list[_SkillStats],
        tried_paradigms: list[str],
        *,
        edit_budget: int | None = None,
        solve_counts: dict[tuple[str, str], tuple[int, int]] | None = None,
    ) -> str:
        anchor_acc_str = f"{anchor.mean_acc:.3f}" if anchor is not None else "N/A"
        min_acc_str = f"{(anchor.mean_acc - self.epsilon):.3f}" if anchor is not None else "N/A"
        is_length = self.seed_mode == "length"
        if is_length:
            role_desc = (
                "You are designing a reusable **brevity & length-prior skill** (concise wording that triggers "
                "shorter internal thinking and direct answers) for a frozen reasoning LLM."
            )
            req_1 = (
                "1. Phrase concise, natural-language brevity & direct-answer rules (e.g., short drafting limits, "
                "forbidding re-checks/explanations); do NOT prescribe custom symbolic notations, equation formats, or state schemas.\n"
            )
        else:
            role_desc = (
                "You are designing a reusable **reasoning skill** (an intermediate reasoning representation + usage rules) "
                "for a frozen reasoning LLM."
            )
            req_1 = (
                "1. Specify *how* intermediate reasoning is represented (equations, state transitions, symbols, registers, etc.) "
                "and explicitly enforce that format INSIDE internal thinking as well as visible output.\n"
            )

        parts: list[str] = [
            f"{role_desc}\n"
            f"Objective: minimize total output tokens (including internal <think> tokens, cost_metric='{self.cost_metric}') "
            f"while preserving accuracy >= anchor ({anchor_acc_str}) - {self.epsilon:.2f} (= {min_acc_str}).\n"
            "Requirements for every proposed skill:\n"
            + req_1
            + "2. Keep the skill domain-general across math, logic, and multi-step reasoning (no dataset-specific rules).\n"
            "3. Preserve whatever final answer format each task specifies; never drop intermediate constraints needed for correctness.\n"
            f"4. Keep the instruction concise (under {min(self.max_skill_chars, 600)} chars)."
        ]

        if self.top_k > 0 and all_stats:
            parts.append(self._scoreboard_block(anchor, all_stats, frontier))

        rejected_notes = _rejected_directions(all_stats, self.max_rejected_notes)
        if rejected_notes:
            parts.append(
                "Rejected directions from earlier rounds (do NOT repeat these failed edits):\n"
                + "\n".join(rejected_notes)
            )

        compact_refs = [
            st.ev
            for st in sorted(all_stats, key=lambda s: (s.norm_cost, -s.mean_acc, s.ev.skill_id))[:6]
        ]

        op = slot.operation
        if op == "compress":
            p = slot.parents[0]
            bloat = _diagnose_bloat(p.ev)
            verbose = _verbose_successes(p.ev, self.num_verbose, self.max_trace_chars, compact_refs)
            preserve = _durable_success_summary(p.ev, self.max_trace_chars)
            sec = [
                f"TASK [COMPRESS]: Compress the {'brevity wording' if is_length else 'reasoning representation'} of '{p.ev.skill_id}' "
                f"(mean_acc={p.mean_acc:.3f}, norm_cost={p.norm_cost:.2f}x, out={p.mean_output_tokens:.1f}, "
                f"think={p.mean_reasoning_tokens:.1f}).",
                f"Parent instruction:\n<instruction>\n{p.ev.skill.instruction.strip()}\n</instruction>",
            ]
            if edit_budget is not None:
                sec.append(
                    f"Edit budget L_t = {edit_budget}: apply at most {edit_budget} atomic ADD / DELETE / REPLACE "
                    "rule edit(s) to the parent instruction; preserve durable rules that already keep accuracy high and tokens low."
                )
            if preserve:
                sec.append(preserve)
            if bloat:
                sec.append("Automated token-waste diagnosis:\n- " + "\n- ".join(bloat))
            if verbose:
                sec.append("Longest CORRECT traces (where tokens are still wasted):\n" + "\n\n".join(verbose))
            if slot.directive:
                sec.append(slot.directive)
            sec.append(
                "Refine the brevity and directness wording to cut redundant thinking and explanation tokens while retaining accuracy."
                if is_length
                else "Rewrite the representation rules to cut redundant prose/thinking tokens further while retaining accuracy."
            )
            parts.append("\n\n".join(sec))

        elif op == "repair":
            p = slot.parents[0]
            refs = self._reference_evals(anchor, all_stats)
            clusters = _cluster_failures(p.ev, refs)
            failures = _contrastive_failures(
                p.ev, refs, self.num_failures, self.max_trace_chars, solve_counts=solve_counts
            )
            preserve = _durable_success_summary(p.ev, self.max_trace_chars)
            sec = [
                f"TASK [REPAIR]: Recover accuracy on '{p.ev.skill_id}' "
                f"(mean_acc={p.mean_acc:.3f}, delta={p.acc_delta:+.3f}, norm_cost={p.norm_cost:.2f}x) "
                "without reverting to verbose natural language.",
                f"Parent instruction:\n<instruction>\n{p.ev.skill.instruction.strip()}\n</instruction>",
            ]
            if edit_budget is not None:
                sec.append(
                    f"Edit budget L_t = {edit_budget}: apply at most {edit_budget} atomic ADD / DELETE / REPLACE "
                    "rule edit(s) to the parent instruction; preserve durable rules that already keep accuracy high and tokens low."
                )
            if preserve:
                sec.append(preserve)
            if clusters:
                sec.append(clusters)
            if failures:
                sec.append(
                    "Contrastive failures (where information or constraints were lost):\n" + "\n\n".join(failures)
                )
            sec.append(
                "Adjust ONLY the minimal wording clause needed to prevent these errors while preserving brevity."
                if is_length
                else "Add back ONLY the minimal structural slot or rule needed to prevent these errors while keeping tokens compact."
            )
            parts.append("\n\n".join(sec))

        elif op == "crossover":
            pa, pb = slot.parents[0], slot.parents[1]
            shared = [b for b in pa.bench_acc if b in pb.bench_acc]
            comp_lines = [
                f"- {b}: {pa.ev.skill_id}(acc={pa.bench_acc[b]:.3f}, cost={pa.bench_cost[b]:.1f}) vs "
                f"{pb.ev.skill_id}(acc={pb.bench_acc[b]:.3f}, cost={pb.bench_cost[b]:.1f})"
                for b in shared
            ]
            sec = [
                f"TASK [CROSSOVER]: Synthesize the {'wording strengths' if is_length else 'representation strengths'} of '{pa.ev.skill_id}' "
                f"(acc={pa.mean_acc:.3f}, norm_cost={pa.norm_cost:.2f}x) and '{pb.ev.skill_id}' "
                f"(acc={pb.mean_acc:.3f}, norm_cost={pb.norm_cost:.2f}x) into one unified {'concise skill' if is_length else 'representation'}.",
                f"Parent A ({pa.ev.skill_id}):\n<instruction>\n{pa.ev.skill.instruction.strip()}\n</instruction>",
                f"Parent B ({pb.ev.skill_id}):\n<instruction>\n{pb.ev.skill.instruction.strip()}\n</instruction>",
            ]
            if comp_lines:
                sec.append("Per-benchmark comparison:\n" + "\n".join(comp_lines))
            sec.append(
                "Merge Parent A's reliability with Parent B's brevity phrasing into a single cohesive instruction."
                if is_length
                else "Merge Parent A's reliability with Parent B's compactness into a single cohesive representation."
            )
            parts.append("\n\n".join(sec))

        else:  # explore
            p = slot.parents[0]
            default_pool = _LENGTH_EXPLORE_PARADIGMS if is_length else _EXPLORE_PARADIGMS
            pname, pdesc = slot.paradigm or default_pool[0]
            explore_task = (
                f"TASK [EXPLORE]: Propose a fresh length-prior wording strategy using style '{pname}': {pdesc} (no custom notation formats)."
                if is_length
                else f"TASK [EXPLORE]: Propose a structurally NEW reasoning representation using paradigm '{pname}': {pdesc}."
            )
            sec = [
                explore_task,
                f"Contrast against current parent '{p.ev.skill_id}' (acc={p.mean_acc:.3f}, norm_cost={p.norm_cost:.2f}x):\n"
                f"<instruction>\n{p.ev.skill.instruction.strip()}\n</instruction>",
            ]
            if tried_paradigms:
                sec.append(f"Already-explored {'styles' if is_length else 'paradigms'} (do not repeat): " + ", ".join(tried_paradigms))
            sec.append(
                "Create a crisp, model-friendly skill implementing this brevity wording."
                if is_length
                else "Create a crisp, model-friendly skill implementing this new representation."
            )
            parts.append("\n\n".join(sec))

        parts.append(
            "Output format:\n"
            "<rationale>One concise sentence explaining your structural change.</rationale>\n"
            "<skill>The new instruction only.</skill>"
        )
        return "\n\n".join(parts)

    # ------------------------------------------------------------------ Update loop

    def update(self, results: list[SkillEvaluation], history: list[list[SkillEvaluation]]) -> list[Skill]:
        rounds = list(history) + [list(results)]
        iteration = len(history) + 1

        anchor, all_stats, anchor_acc, _ = _compute_stats(
            rounds,
            self.cost_metric,
            self.anchor_id,
            self.epsilon,
            self.per_benchmark_epsilon,
            self.repair_band,
        )
        stagnant_rounds = _count_stagnant_rounds(
            rounds, all_stats, self.min_improvement, self.epsilon, self.repair_band
        )
        if self.patience is not None and stagnant_rounds >= self.patience:
            logger.info(
                f"rep_pareto round {iteration}: stopping early after {stagnant_rounds} rounds "
                f"without >= {self.min_improvement:.1%} improvement or Pareto progress"
            )
            return []

        frontier = _pareto_frontier(all_stats)
        specialists = _benchmark_specialists(all_stats, anchor_acc, self.epsilon)
        slots = self._plan_slots(anchor, all_stats, frontier, specialists, stagnant_rounds)
        tried_paradigms = self._tried_paradigms(all_stats)
        edit_budget = _edit_budget(iteration, self.max_edits, self.min_edits, self.edit_schedule_rounds)
        solve_counts = _item_solve_counts(all_stats)

        seen_norm: set[str] = {_normalize_text(st.ev.skill.instruction) for st in all_stats}
        used_ids: set[str] = {st.ev.skill_id for st in all_stats}

        proposals: list[Skill] = []
        rejected = {"empty": 0, "duplicate": 0, "truncated": 0, "too_long": 0, "too_similar": 0}
        attempts = 0

        for slot_idx, slot in enumerate(slots):
            base_prompt = self.build_meta_prompt(
                slot,
                anchor,
                all_stats,
                frontier,
                tried_paradigms,
                edit_budget=edit_budget,
                solve_counts=solve_counts,
            )
            parent_instructions = [p.ev.skill.instruction for p in slot.parents]
            last_reason: str | None = None

            for attempt in range(1 + self.max_retries):
                attempts += 1
                prompt = base_prompt
                if attempt > 0 and last_reason is not None:
                    prompt += (
                        f"\n\nPrevious attempt was rejected ({last_reason}). "
                        "Produce a genuinely distinct, concise instruction wrapped cleanly in <skill>...</skill>."
                    )
                resp = self.llm.generate(prompt, **self.gen_kwargs)
                instruction, rationale, reason = _parse_candidate(
                    resp.text,
                    resp.truncated,
                    seen_norm,
                    parent_instructions,
                    self.max_skill_chars,
                    self.max_parent_similarity,
                )
                if reason is not None:
                    rejected[reason] += 1
                    last_reason = reason
                    logger.debug(
                        f"update round {iteration}: slot {slot_idx} ({slot.operation}) "
                        f"attempt {attempt + 1} rejected ({reason})"
                    )
                    continue

                seen_norm.add(_normalize_text(instruction))
                base_id = f"rp-i{iteration}-{slot.operation}-c{slot_idx}"
                sid, suffix = base_id, 1
                while sid in used_ids:
                    suffix += 1
                    sid = f"{base_id}-{suffix}"
                used_ids.add(sid)

                primary = slot.parents[0]
                few_shot = [
                    FewShotExample(question=fs.question, answer=fs.answer)
                    for fs in primary.ev.skill.few_shot
                ]
                parent_ids = [p.ev.skill_id for p in slot.parents]
                meta: dict = {
                    "optimizer": "rep_pareto",
                    "iteration": iteration,
                    "operation": slot.operation,
                    "edit_budget": edit_budget,
                    "optimizer_model": self.llm.model,
                }
                if slot.paradigm is not None:
                    meta["paradigm"] = slot.paradigm[0]
                    tried_paradigms.append(slot.paradigm[0])

                context_note = f"{slot.operation} from {', '.join(parent_ids)}"
                if slot.paradigm is not None:
                    context_note += f" (paradigm: {slot.paradigm[0]})"
                note = f"{rationale} [{context_note}]" if rationale else context_note

                proposals.append(
                    Skill(
                        id=sid,
                        instruction=instruction,
                        few_shot=few_shot,
                        parent_id=primary.ev.skill_id,
                        metadata=meta,
                        origin=SkillOrigin(
                            parents=parent_ids,
                            operation=slot.operation,
                            note=note,
                        ),
                    )
                )
                break

        if len(proposals) < len(slots):
            msg = (
                f"update round {iteration}: {len(proposals)}/{len(slots)} new prompts after {attempts} "
                f"generations (rejected: empty={rejected['empty']}, duplicate={rejected['duplicate']}, "
                f"truncated={rejected['truncated']}, too_long={rejected['too_long']}, "
                f"too_similar={rejected['too_similar']})"
            )
            if not proposals:
                msg += "; returning [] stops the loop"
            logger.warning(msg)

        return proposals
