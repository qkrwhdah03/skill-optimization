"""Tests for RepParetoOptimizer (``rep_pareto``): registry, Pareto, diagnostics, operators, retries, stopping, E2E."""
from __future__ import annotations

import logging
import os
import subprocess
import sys

import pytest

from helpers import CONFIGS, PROJECT_ROOT, element_by_id, make_evaluation, make_mock, make_skill, read_json, uniq
from thoughtform.cli import MOCK_OPTIMIZER_RESPONSES, main
from thoughtform.evaluator import EvalResult, ItemResult, SkillEvaluation
from thoughtform.llm import BaseLLM, RawGeneration, TokenUsage, register_llm
from thoughtform.optimizer import OPTIMIZER_REGISTRY, Optimizer, build_optimizer, discover_optimizers
from thoughtform.optimizer.algorithms.rep_pareto import (
    _EXPLORE_PARADIGMS,
    _LENGTH_EXPLORE_PARADIGMS,
    DEFAULT_INITIAL,
    LENGTH_INITIAL,
    LENGTH_SEED_ARCHETYPES,
    _NOTHINK_REP_EXPLORE_PARADIGMS,
    DEFAULT_INITIAL,
    NOTHINK_REP_INITIAL,
    NOTHINK_REP_SEED_ARCHETYPES,
    SEED_ARCHETYPES,
    RepParetoOptimizer,
    _cluster_failures,
    _compute_stats,
    _contrastive_failures,
    _diagnose_bloat,
    _durable_success_summary,
    _edit_budget,
    _enforce_nothink_prefix,
    _item_solve_counts,
    _pareto_frontier,
    _rejected_directions,
    _verbose_successes,
)
from thoughtform.report import load_run
from thoughtform.skills import FewShotExample, Skill, SkillOrigin

RP_LOGGER = "thoughtform.optimizer.algorithms.rep_pareto"
CONFIG = CONFIGS / "config.yaml"


class _ScriptedLLM(BaseLLM):
    uses_gpu = False

    def __init__(self, config, role="default"):
        super().__init__(config, role=role)
        self.script: list[tuple[str, bool]] = []
        self.calls: list[str] = []

    def _generate(self, prompt, gen):
        self.calls.append(prompt)
        text, truncated = self.script.pop(0)
        return RawGeneration(text=text, truncated=truncated)

    def count_tokens(self, text):
        return len(text.split())


_SCRIPTED = uniq("rp_scripted")
register_llm(_SCRIPTED)(_ScriptedLLM)


def _make_scripted(script: list[tuple[str, bool]]) -> _ScriptedLLM:
    llm = _ScriptedLLM({"backend": _SCRIPTED, "model": "scripted"}, role="optimizer")
    llm.script = list(script)
    return llm


def _opt(responses, **kw):
    llm = make_mock(list(responses), role="optimizer")
    return llm, RepParetoOptimizer(llm, **kw)


def _ev(
    sid: str,
    metrics: dict,
    instruction: str | None = None,
    few_shot=None,
    origin: SkillOrigin | None = None,
    metadata: dict | None = None,
    skill_tokens: int | None = 20,
) -> SkillEvaluation:
    sk = make_skill(
        sid,
        instruction or f"Use compact notation {sid}.",
        few_shot=few_shot,
        origin=origin,
        metadata=metadata or {},
    )
    ev = make_evaluation(sid, metrics, skill=sk)
    ev.skill_tokens = skill_tokens
    return ev


def _round0_mixed() -> list[SkillEvaluation]:
    return [
        _ev("cot", {"gsm8k": (0.80, 200), "bbh": (0.75, 200)}, "Let's think step by step."),
        _ev(
            "rep-equations",
            {"gsm8k": (0.80, 90), "bbh": (0.75, 110)},
            "Solve with compact algebraic equations alpha.",
        ),
        _ev(
            "rep-state",
            {"gsm8k": (0.72, 60), "bbh": (0.70, 70)},
            "Track minimal key-value state transitions beta.",
        ),
        _ev(
            "rep-symbolic",
            {"gsm8k": (0.50, 30), "bbh": (0.50, 40)},
            "Use pure symbolic shorthand gamma.",
        ),
    ]


# ------------------------------------------------------------------ 1. Registry & imports


def test_registered_and_discoverable():
    found = discover_optimizers()
    assert "thoughtform.optimizer.algorithms.rep_pareto" in found
    assert "rep_pareto" in OPTIMIZER_REGISTRY
    llm = make_mock(["<skill>x</skill>"], role="optimizer")
    opt = build_optimizer({"name": "rep_pareto", "num_candidates": 3, "epsilon": 0.03}, llm)
    assert isinstance(opt, RepParetoOptimizer)
    assert isinstance(opt, Optimizer)
    assert opt.params["num_candidates"] == 3
    assert opt.params["epsilon"] == pytest.approx(0.03)


def test_import_pulls_no_heavy_dependencies():
    code = (
        "import sys\n"
        "heavy = ('vllm', 'torch', 'transformers', 'datasets', 'numpy')\n"
        "pre = {m for m in heavy if m in sys.modules}\n"
        "import thoughtform.optimizer.algorithms.rep_pareto\n"
        "bad = [m for m in heavy if m in sys.modules and m not in pre]\n"
        "assert not bad, bad\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ------------------------------------------------------------------ 2. Constructor validation


@pytest.mark.parametrize(
    "kw",
    [
        {"initial": []},
        {"initial": "cot"},
        {"initial": ["cot", "unknown_seed"]},
        {"initial": ["cot", "cot"]},
        {"anchor_id": ""},
        {"anchor_id": "   "},
        {"cost_metric": "latency"},
        {"epsilon": -0.01},
        {"epsilon": True},
        {"per_benchmark_epsilon": -0.1},
        {"per_benchmark_epsilon": False},
        {"repair_band": -0.05},
        {"num_candidates": -1},
        {"num_candidates": True},
        {"top_k": -1},
        {"num_failures": -1},
        {"num_verbose": -1},
        {"max_trace_chars": -1},
        {"max_skill_chars": 0},
        {"max_skill_chars": -10},
        {"max_parent_similarity": 0.0},
        {"max_parent_similarity": 1.2},
        {"max_parent_similarity": True},
        {"max_retries": -1},
        {"max_retries": True},
        {"patience": 0},
        {"patience": -1},
        {"patience": False},
        {"min_improvement": -0.01},
        {"max_edits": 0},
        {"max_edits": True},
        {"min_edits": 0},
        {"min_edits": 4, "max_edits": 3},
        {"edit_schedule_rounds": 0},
        {"max_rejected_notes": -1},
        {"max_rejected_notes": True},
    ],
)
def test_constructor_validation(kw):
    llm = make_mock(["<skill>x</skill>"], role="optimizer")
    with pytest.raises(ValueError):
        RepParetoOptimizer(llm, **kw)


# ------------------------------------------------------------------ 3. initial_prompts()


def test_initial_prompts_defaults_and_origins():
    llm, opt = _opt(["<skill>x</skill>"])
    skills = opt.initial_prompts()
    assert llm.calls == []
    assert [s.id for s in skills] == list(DEFAULT_INITIAL)
    assert all(isinstance(s, Skill) for s in skills)
    mock_texts = {m.replace("<skill>", "").replace("</skill>", "").strip() for m in MOCK_OPTIMIZER_RESPONSES}
    for s in skills:
        assert s.origin is not None
        assert s.origin.operation == "initial"
        assert s.origin.parents == []
        assert s.instruction.strip()
        assert s.instruction.strip() not in mock_texts
    assert "anchor" in skills[0].origin.note


def test_initial_prompts_custom_subset():
    _, opt = _opt(["<skill>x</skill>"], initial=["direct", "rep-symbolic"])
    skills = opt.initial_prompts()
    assert [s.id for s in skills] == ["direct", "rep-symbolic"]
    assert SEED_ARCHETYPES["rep-symbolic"][1] == skills[1].instruction


# ------------------------------------------------------------------ 4 & 5. Anchor-normalized scoring & Pareto


def test_anchor_normalized_cost_equal_weighting():
    # GSM8K anchor=100 tok, MATH500 anchor=2000 tok.
    # Skill A cuts MATH500 by 50% (1000) and GSM8K stays 100 -> norm_cost = (1.0 + 0.5)/2 = 0.75
    # Skill B cuts GSM8K by 50% (50) and MATH500 stays 2000 -> norm_cost = (0.5 + 1.0)/2 = 0.75
    r0 = [
        _ev("cot", {"gsm8k": (0.80, 100), "math500": (0.60, 2000)}, "CoT."),
        _ev("skill-a", {"gsm8k": (0.80, 100), "math500": (0.60, 1000)}, "Skill A."),
        _ev("skill-b", {"gsm8k": (0.80, 50), "math500": (0.60, 2000)}, "Skill B."),
    ]
    anchor, stats, _, _ = _compute_stats([r0], "output", "cot", 0.02, None, 0.12)
    assert anchor is not None and anchor.ev.skill_id == "cot"
    by_id = {s.ev.skill_id: s for s in stats}
    assert by_id["cot"].norm_cost == pytest.approx(1.0)
    assert by_id["skill-a"].norm_cost == pytest.approx(0.75)
    assert by_id["skill-b"].norm_cost == pytest.approx(0.75)
    # Without normalization raw avg would be 550 vs 1025, unfairly ignoring GSM8K!
    assert by_id["skill-a"].raw_cost == pytest.approx(550.0)
    assert by_id["skill-b"].raw_cost == pytest.approx(1025.0)


def test_cost_metrics_output_total_reasoning():
    sk = make_skill("cot", "CoT.")
    it = ItemResult(
        example_id="e0",
        prediction="1",
        gold="1",
        correct=True,
        usage=TokenUsage(input_tokens=50, output_tokens=100, reasoning_tokens=80),
        latency=0.1,
        response_text="The answer is 1.",
        reasoning_text="steps",
    )
    ev = SkillEvaluation(skill=sk, split="train", results={"gsm8k": EvalResult("cot", "gsm8k", "train", [it])})
    for metric, expected in (("output", 100.0), ("total", 150.0), ("reasoning", 80.0)):
        _, stats, _, _ = _compute_stats([[ev]], metric, "cot", 0.02, None, 0.12)
        assert stats[0].raw_cost == pytest.approx(expected)


def test_missing_anchor_fallback_and_zero_n_benchmark_ignored():
    ev_no_cot_1 = _ev("s1", {"gsm8k": (0.90, 80), "empty": (0.0, 0, 0)}, "S1.")
    ev_no_cot_2 = _ev("s2", {"gsm8k": (0.70, 40), "empty": (0.0, 0, 0)}, "S2.")
    anchor, stats, _, _ = _compute_stats([[ev_no_cot_1, ev_no_cot_2]], "output", "cot", 0.02, None, 0.12)
    assert anchor is not None and anchor.ev.skill_id == "s1"
    assert all("empty" not in s.bench_acc for s in stats)


def test_pareto_frontier_and_per_benchmark_epsilon():
    r0 = [
        _ev("cot", {"gsm8k": (0.80, 100, 100), "bbh": (0.80, 100, 100)}, "CoT."),
        _ev("good-balanced", {"gsm8k": (0.80, 70, 100), "bbh": (0.79, 70, 100)}, "Balanced."),
        _ev("lopsided", {"gsm8k": (0.90, 65, 100), "bbh": (0.68, 65, 100)}, "Lopsided."),
        _ev("dominated", {"gsm8k": (0.75, 110, 100), "bbh": (0.75, 110, 100)}, "Dominated."),
    ]
    # Mean acc of lopsided = 0.79 (within global 0.02), but bbh delta = -0.12 (violates per_benchmark_epsilon=0.05)
    _, stats, _, _ = _compute_stats([r0], "output", "cot", 0.02, 0.05, 0.12)
    by_id = {s.ev.skill_id: s for s in stats}
    assert by_id["good-balanced"].feasible is True
    assert by_id["lopsided"].feasible is False
    frontier_ids = {s.ev.skill_id for s in _pareto_frontier(stats)}
    assert "good-balanced" in frontier_ids
    assert "dominated" not in frontier_ids


# ------------------------------------------------------------------ 6. Two-sided trace diagnostics


def test_two_sided_diagnostics_bloat_verbose_and_contrastive():
    cot_items = [
        ItemResult(
            example_id="q1",
            prediction="42",
            gold="42",
            correct=True,
            usage=TokenUsage(input_tokens=20, output_tokens=160, reasoning_tokens=150),
            latency=0.1,
            response_text="The answer is 42.",
            reasoning_text="Suppose a shop sells 12 apples and 30 pears every morning. Wait let me double-check.",
            question="Suppose a shop sells 12 apples and 30 pears every morning, how many total?",
        ),
        ItemResult(
            example_id="q2",
            prediction="10",
            gold="10",
            correct=True,
            usage=TokenUsage(input_tokens=20, output_tokens=90, reasoning_tokens=80),
            latency=0.1,
            response_text="The answer is 10.",
            reasoning_text="5+5=10. Wait let me verify again.",
            question="5+5=?",
        ),
    ]
    cot_ev = SkillEvaluation(
        skill=make_skill("cot", "Let's think step by step."),
        split="train",
        results={"gsm8k": EvalResult("cot", "gsm8k", "train", cot_items)},
    )
    bloat = _diagnose_bloat(cot_ev)
    assert any("<think>" in b for b in bloat)
    assert any("self-verification" in b or "verify" in b.lower() for b in bloat)
    assert any("restate" in b for b in bloat)

    verbose = _verbose_successes(cot_ev, k=1, max_chars=200)
    assert len(verbose) == 1
    assert "out=160" in verbose[0] and "42" in verbose[0]

    # Short skill fails q1 while CoT solved q1
    short_items = [
        ItemResult(
            example_id="q1",
            prediction="30",
            gold="42",
            correct=False,
            usage=TokenUsage(input_tokens=20, output_tokens=25, reasoning_tokens=20),
            latency=0.05,
            response_text="The answer is 30.",
            reasoning_text="missed 12",
            question="Suppose a shop sells 12 apples and 30 pears every morning, how many total?",
            truncated=True,
        )
    ]
    short_ev = SkillEvaluation(
        skill=make_skill("rep-symbolic", "Use symbols."),
        split="train",
        results={"gsm8k": EvalResult("rep-symbolic", "gsm8k", "train", short_items)},
    )
    failures = _contrastive_failures(short_ev, [cot_ev], k=2, max_chars=200)
    assert len(failures) == 1
    assert "[TRUNCATED]" in failures[0]
    assert "Contrast — 'cot' solved this in 160 tok" in failures[0]


# ------------------------------------------------------------------ 7. Operator planning & adaptation


def test_normal_regime_emits_all_four_operators_and_crossover_parents():
    responses = [
        "<rationale>Trim prose</rationale><skill>Use eqs v2.</skill>",
        "<rationale>Keep step slot</rationale><skill>Track vars v2.</skill>",
        "<rationale>Combine math and logic</rationale><skill>Unified eq+logic v2.</skill>",
        "<rationale>Try registers</rationale><skill>Use r1, r2 registers.</skill>",
    ]
    llm, opt = _opt(responses, num_candidates=4)
    out = opt.update(_round0_mixed(), [])
    assert [s.origin.operation for s in out] == ["compress", "repair", "crossover", "explore"]
    assert [s.id for s in out] == [
        "rp-i1-compress-c0",
        "rp-i1-repair-c1",
        "rp-i1-crossover-c2",
        "rp-i1-explore-c3",
    ]
    cross = out[2]
    assert len(cross.origin.parents) == 2
    assert len(set(cross.origin.parents)) == 2
    assert cross.parent_id == cross.origin.parents[0]
    assert "Trim prose" in out[0].origin.note
    assert out[3].metadata["paradigm"] == "register-pseudocode"
    assert len(llm.calls) == 4


def test_specialist_crossover_picks_complementary_benchmark_specialists():
    r0 = [
        _ev("cot", {"gsm8k": (0.80, 200), "bbh": (0.80, 200)}, "CoT."),
        _ev("math-spec", {"gsm8k": (0.95, 70), "bbh": (0.60, 120)}, "Math specialist."),
        _ev("logic-spec", {"gsm8k": (0.65, 130), "bbh": (0.92, 65)}, "Logic specialist."),
    ]
    llm, opt = _opt(
        ["<skill>C0.</skill>", "<skill>R1.</skill>", "<skill>Cross.</skill>", "<skill>E3.</skill>"],
        num_candidates=4,
    )
    out = opt.update(r0, [])
    cross = [s for s in out if s.origin.operation == "crossover"][0]
    assert set(cross.origin.parents) == {"math-spec", "logic-spec"}


def test_all_feasible_regime_replaces_repair_with_compress():
    r0 = [
        _ev("cot", {"gsm8k": (0.80, 200), "bbh": (0.80, 200)}, "CoT."),
        _ev("s1", {"gsm8k": (0.85, 100), "bbh": (0.82, 110)}, "Skill 1."),
    ]
    _, opt = _opt(["<skill>A.</skill>", "<skill>B.</skill>", "<skill>C.</skill>", "<skill>D.</skill>"])
    out = opt.update(r0, [])
    ops = [s.origin.operation for s in out]
    assert "repair" not in ops
    assert ops == ["compress", "crossover", "compress", "explore"]


def test_single_skill_fallback_no_crash():
    r0 = [_ev("cot", {"gsm8k": (0.80, 100)}, "CoT.")]
    _, opt = _opt(["<skill>A.</skill>", "<skill>B.</skill>", "<skill>C.</skill>", "<skill>D.</skill>"])
    out = opt.update(r0, [])
    assert len(out) == 4
    assert all(len(s.origin.parents) == 1 for s in out)


def test_explore_rotates_paradigms_across_rounds():
    r0 = _round0_mixed()
    # First round explore uses paradigm 0 ("register-pseudocode")
    _, opt = _opt(["<skill>A1.</skill>", "<skill>B1.</skill>", "<skill>C1.</skill>", "<skill>D1.</skill>"])
    out1 = opt.update(r0, [])
    assert out1[3].metadata["paradigm"] == "register-pseudocode"

    # Evaluate round 1 with improvement so stagnation doesn't fire yet, check round 2 picks paradigm 1
    r1 = [
        _ev(
            out1[3].id,
            {"gsm8k": (0.82, 50), "bbh": (0.78, 60)},
            out1[3].instruction,
            origin=out1[3].origin,
            metadata=out1[3].metadata,
        )
    ]
    _, opt2 = _opt(["<skill>A2.</skill>", "<skill>B2.</skill>", "<skill>C2.</skill>", "<skill>D2.</skill>"])
    out2 = opt2.update(r1, [r0])
    explore2 = [s for s in out2 if s.origin.operation == "explore"][0]
    assert explore2.metadata["paradigm"] == "constraint-ledger"


# ------------------------------------------------------------------ 8. Parsing, guardrails, retries, immutability


def test_retries_on_empty_duplicate_truncated_too_long_too_similar(caplog):
    caplog.set_level(logging.INFO, logger="thoughtform")
    long_parent = " ".join(f"w{i}" for i in range(30))
    nearly_same = " ".join(f"w{i}" for i in range(29)) + " alt"
    r0 = [
        _ev("cot", {"gsm8k": (0.80, 200)}, "Let's think step by step."),
        _ev("p1", {"gsm8k": (0.80, 100)}, long_parent),
    ]
    # num_candidates=2 (slot 0 compress, slot 1 crossover), max_retries=4 -> up to 5 attempts each
    # Slot 0 attempts: empty -> duplicate -> truncated -> too_long -> valid (5th)
    # Slot 1 attempts: too_similar -> valid (2nd)
    llm = _make_scripted([
        ("<skill>   </skill>", False),
        ("<skill>  let's   think STEP by step. </skill>", False),
        ("<think>unclosed", True),
        ("<skill>" + ("x" * 200) + "</skill>", False),
        ("```text\n<skill>Clean distinct compressed skill.</skill>\n```", False),
        (f"<skill>{nearly_same}</skill>", False),
        ("<skill><instruction>Merged clean skill.</instruction></skill>", False),
    ])
    opt = RepParetoOptimizer(
        llm, num_candidates=2, max_retries=4, max_skill_chars=150, max_parent_similarity=0.90
    )
    out = opt.update(r0, [])
    assert [s.instruction for s in out] == ["Clean distinct compressed skill.", "Merged clean skill."]
    assert len(llm.calls) == 7
    assert "Previous attempt was rejected (empty)" in llm.calls[1]
    assert "Previous attempt was rejected (duplicate)" in llm.calls[2]
    assert "Previous attempt was rejected (truncated)" in llm.calls[3]
    assert "Previous attempt was rejected (too_long)" in llm.calls[4]
    assert "Previous attempt was rejected (too_similar)" in llm.calls[6]


def test_shortfall_and_all_rejected_warnings(caplog):
    caplog.set_level(logging.INFO, logger="thoughtform")
    r0 = _round0_mixed()
    _, opt = _opt(["<skill>Let's think step by step.</skill>"], num_candidates=2, max_retries=1)
    out = opt.update(r0, [])
    assert out == []
    warns = [r.getMessage() for r in caplog.records if r.name == RP_LOGGER and r.levelno == logging.WARNING]
    assert len(warns) == 1
    assert "0/2" in warns[0]
    assert "duplicate=4" in warns[0]
    assert "stops the loop" in warns[0]


def test_id_collision_and_few_shot_and_no_input_mutation():
    fs = [FewShotExample(question="1+1?", answer="1+1=2. The answer is 2.")]
    r0 = [
        _ev("cot", {"gsm8k": (0.80, 200)}, "CoT."),
        _ev("rep-equations", {"gsm8k": (0.80, 90)}, "Equations.", few_shot=fs),
        _ev("rp-i1-compress-c0", {"gsm8k": (0.70, 150)}, "Preexisting colliding id."),
    ]
    results_snapshot = [e.skill_id for e in r0]
    _, opt = _opt(["<skill>Fresh compressed.</skill>"], num_candidates=1)
    out = opt.update(r0, [])
    assert out[0].id == "rp-i1-compress-c0-2"
    assert out[0].few_shot == fs
    assert [e.skill_id for e in r0] == results_snapshot


# ------------------------------------------------------------------ 9. Patience / early stopping


def test_patience_stops_after_stagnant_rounds_and_resets_on_progress():
    r0 = _round0_mixed()
    # Rounds 1 and 2 make no progress (worse accuracy and higher cost)
    r1 = [_ev("rp-i1-compress-c0", {"gsm8k": (0.70, 150), "bbh": (0.65, 150)}, "Stagnant 1.")]
    r2 = [_ev("rp-i2-compress-c0", {"gsm8k": (0.70, 150), "bbh": (0.65, 150)}, "Stagnant 2.")]

    llm, opt = _opt(["<skill>Next.</skill>"], num_candidates=1, patience=2)
    # After 2 stagnant rounds (r1, r2), stops early without calling LLM
    assert opt.update(r2, [r0, r1]) == []
    assert llm.calls == []

    # Now insert a genuinely improved feasible skill in r2 -> resets stagnant counter to 0!
    r2_better = [_ev("rp-i2-compress-c0", {"gsm8k": (0.82, 40), "bbh": (0.78, 50)}, "Breakthrough.")]
    llm2, opt2 = _opt(["<skill>Continue.</skill>"], num_candidates=1, patience=2)
    out = opt2.update(r2_better, [r0, r1])
    assert len(out) == 1
    assert len(llm2.calls) == 1

    # patience=None disables early stopping
    llm3, opt3 = _opt(["<skill>Keep going.</skill>"], num_candidates=1, patience=None)
    assert len(opt3.update(r2, [r0, r1])) == 1
    assert len(llm3.calls) == 1


# ------------------------------------------------------------------ 10. E2E CLI mock + report rendering


@pytest.fixture
def _restore_logger():
    logger = logging.getLogger("thoughtform")
    level, handlers, propagate = logger.level, list(logger.handlers), logger.propagate
    yield
    logger.setLevel(level)
    for h in list(logger.handlers):
        if h not in handlers:
            logger.removeHandler(h)
    for h in handlers:
        if h not in logger.handlers:
            logger.addHandler(h)
    logger.propagate = propagate


def test_e2e_cli_mock_default_responses(tmp_path, _restore_logger):
    run = main([
        "--config", str(CONFIG), "--mock",
        "--set", f"run.root={tmp_path.as_posix()}",
        "--set", "optimizer.name=rep_pareto",
    ])
    rj = read_json(run / "run.json")
    assert rj["rounds"] >= 2
    assert (run / "report.html").is_file()


def test_e2e_cli_mock_determinism_and_report(tmp_path, _restore_logger):
    import json

    responses = [
        f"<rationale>op {i}</rationale><skill>Representation variant {i}: use tag-{i} arrows only.</skill>"
        for i in range(10)
    ]
    resp_json = json.dumps(responses)
    args1 = [
        "--config", str(CONFIG), "--mock",
        "--set", f"run.root={(tmp_path / 'r1').as_posix()}",
        "--set", "optimizer.name=rep_pareto",
        "--set", "optimizer.patience=null",
        "--set", f"llm.optimizer.responses={resp_json}",
        "--set", "max_iterations=2",
    ]
    args2 = [
        "--config", str(CONFIG), "--mock",
        "--set", f"run.root={(tmp_path / 'r2').as_posix()}",
        "--set", "optimizer.name=rep_pareto",
        "--set", "optimizer.patience=null",
        "--set", f"llm.optimizer.responses={resp_json}",
        "--set", "max_iterations=2",
    ]
    run1 = main(args1)
    run2 = main(args2)

    assert read_json(run1 / "run.json") == {"rounds": 3, "stop_reason": "max_iterations", "max_iterations": 2}
    assert sorted(p.stem for p in (run1 / "rounds" / "000" / "skills").glob("*.json")) == sorted(DEFAULT_INITIAL)

    # Identical generated skills & accuracies across runs (deterministic)
    for rnd in ("000", "001", "002"):
        s1 = [p.stem for p in sorted((run1 / "rounds" / rnd / "skills").glob("*.json"))]
        s2 = [p.stem for p in sorted((run2 / "rounds" / rnd / "skills").glob("*.json"))]
        assert s1 == s2

    # Interactive HTML report renders multi-operation lineage & crossover edges cleanly
    html = (run1 / "report.html").read_text(encoding="utf-8")
    assert 'http-equiv="refresh"' not in html
    assert element_by_id(html, "r000-cot") is not None
    assert element_by_id(html, "r000-rep-equations") is not None
    data = load_run(run1)
    r1_ops = {sk["operation"] for sk in data["rounds"][1]["skills"]}
    assert "compress" in r1_ops and "explore" in r1_ops
    cross_skills = [sk for sk in data["rounds"][1]["skills"] if sk["operation"] == "crossover"]
    if cross_skills:
        assert len(cross_skills[0]["parents"]) == 2
        assert all(p["round"] == 0 for p in cross_skills[0]["parents"])


# ------------------------------------------------------------------ 11. Lecture 11-14 integrations


def test_cosine_edit_budget_schedule_and_metadata():
    budgets = [_edit_budget(it, max_edits=4, min_edits=1, schedule_rounds=5) for it in range(1, 7)]
    assert budgets[0] == 4
    assert budgets[-1] == 1
    assert budgets == sorted(budgets, reverse=True)

    r0 = _round0_mixed()
    llm, opt = _opt(
        ["<skill>C0.</skill>", "<skill>R1.</skill>", "<skill>X2.</skill>", "<skill>E3.</skill>"],
        num_candidates=4,
        max_edits=4,
        min_edits=1,
        edit_schedule_rounds=5,
    )
    out = opt.update(r0, [])
    assert all(sk.metadata["edit_budget"] == 4 for sk in out)
    # compress (slot 0) and repair (slot 1) include atomic edit budget L_t directive
    assert "Edit budget L_t = 4:" in llm.calls[0]
    assert "Edit budget L_t = 4:" in llm.calls[1]


def test_rejected_directions_buffer_captures_regressions_only():
    r0 = _round0_mixed()
    r1 = [
        _ev(
            "bad-compress",
            {"gsm8k": (0.50, 80), "bbh": (0.50, 90)},
            "Too aggressive.",
            origin=SkillOrigin(parents=["rep-equations"], operation="compress", note="dropped intermediate steps"),
        ),
        _ev(
            "good-compress",
            {"gsm8k": (0.82, 60), "bbh": (0.77, 70)},
            "Cleanly compressed.",
            origin=SkillOrigin(parents=["rep-equations"], operation="compress", note="tight symbol table"),
        ),
    ]
    _, stats, _, _ = _compute_stats([r0, r1], "output", "cot", 0.02, None, 0.12)
    notes = _rejected_directions(stats, limit=4)
    assert len(notes) == 1
    assert "bad-compress" in notes[0] and "REJECTED" in notes[0]
    assert "dropped intermediate steps" in notes[0]

    llm, opt = _opt(["<skill>Next.</skill>"], num_candidates=1, max_rejected_notes=3)
    opt.update(r1, [r0])
    assert "Rejected directions from earlier rounds" in llm.calls[0]
    assert "bad-compress" in llm.calls[0]


def test_compact_vs_bloated_contrast_and_durable_success_anchor():
    def _mk_ev(sid: str, tok_a: int, tok_b: int, instr: str) -> SkillEvaluation:
        items = [
            ItemResult(
                example_id="ex0",
                prediction="1",
                gold="1",
                correct=True,
                usage=TokenUsage(output_tokens=tok_a, reasoning_tokens=max(0, tok_a - 5)),
                latency=0.05,
                response_text="The answer is 1.",
                reasoning_text=f"{sid} trace ex0",
                question="Q0?",
            ),
            ItemResult(
                example_id="ex1",
                prediction="2",
                gold="2",
                correct=True,
                usage=TokenUsage(output_tokens=tok_b, reasoning_tokens=max(0, tok_b - 5)),
                latency=0.05,
                response_text="The answer is 2.",
                reasoning_text=f"{sid} trace ex1",
                question="Q1?",
            ),
        ]
        return SkillEvaluation(
            skill=make_skill(sid, instr),
            split="train",
            results={"gsm8k": EvalResult(sid, "gsm8k", "train", items)},
        )

    bloated = _mk_ev("cot", 120, 40, "Let's think step by step.")
    compact = _mk_ev("rep-eq", 30, 35, "Equations.")
    lines = _verbose_successes(bloated, k=1, max_chars=200, compact_ref_evals=[compact])
    assert len(lines) == 1
    assert "Compact contrast — 'rep-eq' solved this in 30 tok" in lines[0]

    durable = _durable_success_summary(bloated, max_chars=200)
    assert "Durable winning behavior to PRESERVE on 'cot': solved [gsm8k] in 40 tok" in durable

    llm, opt = _opt(["<skill>Compressed CoT.</skill>"], num_candidates=1)
    opt.update([bloated, compact], [])
    assert "Durable winning behavior to PRESERVE" in llm.calls[0]


def test_failure_clustering_and_discriminative_filtering():
    cot_items = [
        ItemResult("ex0", "1", "1", True, TokenUsage(output_tokens=30), 0.01, "1", "ok", "Q0?"),
        ItemResult("ex1", "0", "1", False, TokenUsage(output_tokens=30), 0.01, "0", "wrong", "Q1?"),
        ItemResult("ex2", "0", "1", False, TokenUsage(output_tokens=30), 0.01, "0", "wrong", "Q2?"),
        ItemResult("ex3", "0", "1", False, TokenUsage(output_tokens=30), 0.01, "0", "wrong", "Q3?"),
    ]
    cand_items = [
        ItemResult("ex0", "0", "1", False, TokenUsage(output_tokens=20), 0.01, "0", "dropped", "Q0?"),
        ItemResult("ex1", None, "1", False, TokenUsage(output_tokens=20), 0.01, "bad fmt", "fmt", "Q1?"),
        ItemResult("ex2", None, "1", False, TokenUsage(output_tokens=200), 0.01, "", "cut", "Q2?", truncated=True),
        ItemResult("ex3", "0", "1", False, TokenUsage(output_tokens=20), 0.01, "0", "hard", "Q3?"),
    ]
    cot_ev = SkillEvaluation(make_skill("cot", "CoT."), "train", {"bbh": EvalResult("cot", "bbh", "train", cot_items)})
    cand_ev = SkillEvaluation(
        make_skill("cand", "Cand."), "train", {"bbh": EvalResult("cand", "bbh", "train", cand_items)}
    )
    cluster_str = _cluster_failures(cand_ev, [cot_ev])
    assert "information_loss=1" in cluster_str
    assert "format_or_empty=1" in cluster_str
    assert "truncation=1" in cluster_str
    assert "hard_unsolved=1" in cluster_str

    _, stats, _, _ = _compute_stats([[cot_ev, cand_ev]], "output", "cot", 0.02, None, 0.12)
    solve_counts = _item_solve_counts(stats)
    assert solve_counts[("bbh", "ex0")] == (1, 2)
    assert solve_counts[("bbh", "ex3")] == (0, 2)

    # With k=1, discriminative mixed item ex0 is chosen ahead of universally failed ex1/ex2/ex3
    picked = _contrastive_failures(cand_ev, [cot_ev], k=1, max_chars=200, solve_counts=solve_counts)
    assert len(picked) == 1
    assert "Q0?" in picked[0]


def test_single_benchmark_instance_complementarity_crossover():
    def _from_mask(sid: str, mask: list[bool], tokens: int, instr: str) -> SkillEvaluation:
        items = [
            ItemResult(
                example_id=f"ex{i}",
                prediction="1" if ok else "2",
                gold="1",
                correct=ok,
                usage=TokenUsage(output_tokens=tokens),
                latency=0.01,
                response_text="1" if ok else "2",
                reasoning_text="",
                question=f"Q{i}?",
            )
            for i, ok in enumerate(mask)
        ]
        return SkillEvaluation(make_skill(sid, instr), "train", {"gsm8k": EvalResult(sid, "gsm8k", "train", items)})

    # Anchor cot solves ex0..ex2 (3/4, 200 tok)
    # skill-a solves ex0, ex1 (2/4, 50 tok)
    # skill-b solves ex2, ex3 (2/4, 55 tok) -> strictly complementary with skill-a!
    # skill-c solves ex0, ex1 (2/4, 48 tok) -> redundant with skill-a
    r0 = [
        _from_mask("cot", [True, True, True, False], 200, "CoT."),
        _from_mask("skill-a", [True, True, False, False], 50, "Skill A."),
        _from_mask("skill-b", [False, False, True, True], 55, "Skill B."),
        _from_mask("skill-c", [True, True, False, False], 48, "Skill C."),
    ]
    _, opt = _opt(["<skill>C0.</skill>", "<skill>R1.</skill>", "<skill>X2.</skill>", "<skill>E3.</skill>"])
    out = opt.update(r0, [])
    cross = [s for s in out if s.origin.operation == "crossover"][0]
    assert "skill-b" in cross.origin.parents
    assert len(set(cross.origin.parents)) == 2


def test_self_routed_hybrid_paradigm_present():
    names = [name for name, _ in _EXPLORE_PARADIGMS]
    assert len(_EXPLORE_PARADIGMS) == 7
    assert names[-1] == "self-routed-hybrid"


def test_seed_mode_length_initial_and_explore():
    llm = _ScriptedLLM({"model": "mock-opt"})
    opt = RepParetoOptimizer(llm, seed_mode="length", num_candidates=4)
    seeds = opt.initial_prompts()
    assert [s.id for s in seeds] == list(LENGTH_INITIAL)
    assert set(LENGTH_SEED_ARCHETYPES) == {"len-gepa-hbest", "len-brief-only", "len-budget-30", "len-budget-100"}
    assert all(s.metadata.get("seed_mode") == "length" for s in seeds if s.id != "cot")

    r0 = [
        make_evaluation(seeds[0].id, {"gsm8k": (0.80, 200), "folio": (0.80, 200)}, split="train", skill=seeds[0]),
        make_evaluation(seeds[1].id, {"gsm8k": (0.80, 90), "folio": (0.80, 90)}, split="train", skill=seeds[1]),
        make_evaluation(seeds[2].id, {"gsm8k": (0.80, 110), "folio": (0.80, 110)}, split="train", skill=seeds[2]),
        make_evaluation(seeds[3].id, {"gsm8k": (0.85, 100), "folio": (0.75, 100)}, split="train", skill=seeds[3]),
        make_evaluation(seeds[4].id, {"gsm8k": (0.75, 105), "folio": (0.85, 105)}, split="train", skill=seeds[4]),
    ]
    llm.script = [
        ("<skill>Cut filler words and state answer only.</skill>", False),
        ("<skill>Merge brief drafting with direct answer output.</skill>", False),
        ("<skill>Keep reasoning to a crisp minimum; reply directly.</skill>", False),
        ("<skill>Think briefly without re-checking; output only the final answer.</skill>", False),
    ]
    out = opt.update(r0, [])
    assert len(out) == 4
    explore_skills = [s for s in out if s.origin.operation == "explore"]
    assert explore_skills
    length_paradigms = {name for name, _ in _LENGTH_EXPLORE_PARADIGMS}
    assert all(s.metadata.get("paradigm") in length_paradigms for s in explore_skills)
    assert any("brevity & length-prior skill" in call for call in llm.calls)
    assert all("register-pseudocode" not in call for call in llm.calls)


def test_seed_mode_invalid_raises():
    llm = _ScriptedLLM({"model": "mock-opt"})
    with pytest.raises(ValueError, match="seed_mode"):
        RepParetoOptimizer(llm, seed_mode="invalid_mode")
def test_fmt_seed_carries_worked_examples():
    from thoughtform.optimizer.algorithms.rep_pareto import FMT_INITIAL, SEED_FEW_SHOT
    assert set(FMT_INITIAL) - {"cot"} <= set(SEED_ARCHETYPES)
    assert len(SEED_FEW_SHOT["fmt-adaptive-demo"]) == 3
    for q, a in SEED_FEW_SHOT["fmt-adaptive-demo"]:
        assert q and a.rstrip().splitlines()[-1].startswith("The answer is")


def test_fmt_demo_seed_round0_has_few_shot():
    _, opt = _opt(["<skill>x</skill>"], initial=["cot", "fmt-adaptive", "fmt-adaptive-demo"])
    skills = opt.initial_prompts()
    by = {s.id: s for s in skills}
    assert by["fmt-adaptive"].few_shot == []
    assert len(by["fmt-adaptive-demo"].few_shot) == 3
def test_nothink_rep_seed_mode_and_prefix_enforcement():
    with pytest.raises(ValueError, match="seed_mode"):
        RepParetoOptimizer(make_mock([], role="optimizer"), seed_mode="invalid_mode")

    llm, opt = _opt(["<skill>x</skill>"], seed_mode="nothink_rep")
    assert opt.seed_mode == "nothink_rep"
    assert tuple(opt.initial) == NOTHINK_REP_INITIAL
    seeds = opt.initial_prompts()
    assert [s.id for s in seeds] == list(NOTHINK_REP_INITIAL)
    assert seeds[0].id == "cot"
    for sk in seeds[1:]:
        assert sk.instruction.startswith("/no_think\n")
        assert sk.metadata["seed_mode"] == "nothink_rep"
    assert _enforce_nothink_prefix("Solve concisely.") == "/no_think\nSolve concisely."
    assert _enforce_nothink_prefix("  /no_think\nAlready prefixed.") == "/no_think\nAlready prefixed."
    assert len(_NOTHINK_REP_EXPLORE_PARADIGMS) == 7
    assert len(NOTHINK_REP_SEED_ARCHETYPES) == 4


def test_nothink_rep_meta_prompt_and_update_enforces_prefix_and_dedups():
    r0 = [
        _ev("cot", {"gsm8k": (0.80, 200), "bbh": (0.75, 200)}, "Let's think step by step."),
        _ev(
            "nt-plain",
            {"gsm8k": (0.80, 90), "bbh": (0.75, 110)},
            "/no_think\nEnd with the exact final answer.",
        ),
        _ev(
            "nt-equations",
            {"gsm8k": (0.70, 60), "bbh": (0.65, 70)},
            "/no_think\nUse equations only. End with the exact final answer.",
        ),
    ]
    # 1st attempt omits /no_think AND duplicates nt-equations after prefixing -> rejected, retried cleanly.
    # 2nd attempt omits /no_think with distinct text -> accepted and prefixed with /no_think.
    llm = _make_scripted(
        [
            ("<skill>Use equations only. End with the exact final answer.</skill>", False),
            ("<skill>Use compact pipe table. End with the exact final answer.</skill>", False),
        ]
    )
    opt = RepParetoOptimizer(llm, seed_mode="nothink_rep", num_candidates=1, max_retries=1)
    out = opt.update(r0, [])
    assert len(out) == 1
    assert out[0].instruction == "/no_think\nUse compact pipe table. End with the exact final answer."
    assert out[0].metadata["seed_mode"] == "nothink_rep"
    assert "/no_think" in llm.calls[0]
    assert "visible" in llm.calls[0].lower()
    assert "duplicate" in llm.calls[1]
