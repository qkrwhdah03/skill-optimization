"""Tests for H-008 think-trace representation adherence scoring."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from helpers import PROJECT_ROOT

_SPEC = importlib.util.spec_from_file_location("h008_adherence", PROJECT_ROOT / "experiments" / "H-008" / "adherence.py")
assert _SPEC and _SPEC.loader
adh = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(adh)


def test_line_grammar_classifiers():
    assert adh.is_equation_line("a=4; b=2a=8 -> ans=12")
    assert adh.is_equation_line("3x - 2 = 7 => x = 3")
    assert not adh.is_equation_line(
        "Let us carefully verify whether the first option is actually consistent with all constraints stated above."
    )

    assert adh.is_state_line("S0: x=4, y=2 -> S1: x=6")
    assert adh.is_state_line("s1: A=true, B=false")
    assert adh.is_state_line("step1: count=3 -> count=5")
    assert not adh.is_state_line("First, consider the two possibilities in the story carefully.")

    assert adh.is_short_line("x=4 -> y=8", 6)
    assert not adh.is_short_line("one two three four five six seven", 6)

    m = adh.line_matches("Wait, let me double-check every single step of this calculation to be completely certain.")
    assert m["prose"] is True and not m["equation"] and not m["state"] and not m["short_6"]


def test_correlations():
    assert adh.pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert adh.spearman_rho([0.1, 0.5, 0.9], [0.2, 0.4, 0.8]) == pytest.approx(1.0)
    assert adh.spearman_rho([0.9, 0.5, 0.1], [0.1, 0.5, 0.9]) == pytest.approx(-1.0)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_analyze_run_end_to_end(tmp_path):
    run_dir = tmp_path / "run"
    for bench, factor in (("gsm8k", 1.0), ("folio", 1.2)):
        _write_jsonl(
            run_dir / "results" / "val" / bench / "cot.jsonl",
            [
                {
                    "example_id": "1",
                    "correct": True,
                    "truncated": False,
                    "reasoning_text": (
                        "Let us carefully read every sentence in the problem statement.\n"
                        "Wait, let me double-check if we missed any condition here.\n"
                        "After checking all numbers again, the answer should be ten."
                    ),
                    "usage": {"output_tokens": int(200 * factor), "reasoning_tokens": int(190 * factor)},
                }
            ],
        )
        _write_jsonl(
            run_dir / "results" / "val" / bench / "rep-equations.jsonl",
            [
                {
                    "example_id": "1",
                    "correct": True,
                    "truncated": False,
                    "reasoning_text": "a=4\nb=2*a=8\na+b=12",
                    "usage": {"output_tokens": int(60 * factor), "reasoning_tokens": int(50 * factor)},
                }
            ],
        )
        _write_jsonl(
            run_dir / "results" / "val" / bench / "rep-state.jsonl",
            [
                {
                    "example_id": "1",
                    "correct": True,
                    "truncated": False,
                    "reasoning_text": "S0: a=4 -> S1: b=8\nS2: sum=12",
                    "usage": {"output_tokens": int(80 * factor), "reasoning_tokens": int(70 * factor)},
                }
            ],
        )
        _write_jsonl(
            run_dir / "results" / "val" / bench / "rep-sketch.jsonl",
            [
                {
                    "example_id": "1",
                    "correct": True,
                    "truncated": False,
                    "reasoning_text": "a=4\nb=8\nsum=12",
                    "usage": {"output_tokens": int(50 * factor), "reasoning_tokens": int(40 * factor)},
                }
            ],
        )

    out_json = tmp_path / "report.json"
    rc = adh.main(["--run-dir", str(run_dir), "--split", "val", "--out", str(out_json)])
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["skills"]["rep-equations"]["macro_adh"] == pytest.approx(1.0)
    assert rep["skills"]["rep-state"]["macro_adh"] == pytest.approx(1.0)
    assert rep["skills"]["rep-sketch"]["macro_adh"] == pytest.approx(1.0)
    assert rep["skills"]["cot"]["macro_recheck_trace_rate"] == pytest.approx(1.0)
    assert rep["dead_end_check"]["dead_end_triggered"] is False
    assert rep["dead_end_check"]["max_rep_seed_delta_adh_pp"] == pytest.approx(100.0)
