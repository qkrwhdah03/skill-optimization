"""H-027 adherence LoRA: instruction generator, compliance detectors, and a mock end-to-end sampling run."""
from __future__ import annotations

import importlib
import random
import sys
from pathlib import Path

import pytest

H027 = Path(__file__).resolve().parents[1] / "experiments" / "H-027"
sys.path.insert(0, str(H027))
ins = importlib.import_module("instructions")


def test_train_and_heldout_pools_are_disjoint():
    assert not set(ins.TRAIN_FAMILIES) & set(ins.HELDOUT_FAMILIES)
    for fam, vals in ins.HELDOUT_BUDGETS.items():
        assert not set(vals) & set(ins.TRAIN_BUDGETS.get(fam, ())), fam


@pytest.mark.parametrize("family,good,bad", [
    ("bullets", "- a = 1\n- b = 2", "First a is 1.\nThen b is 2."),
    ("numbered", "1. a\n2. b\n3. c", "a\nb"),
    ("equations", "x = 3 + 4\ny = 2x\ny = 14", "We add three and four to get seven, then double it."),
    ("table", "| a | 1 |\n| b | 2 |", "a is 1, b is 2"),
    ("symbolic", "A → B\nB ∧ C\n∴ C", "A implies B and so C"),
    ("no_recheck", "x = 2, so answer 2.", "x = 2. Wait, let me check that again."),
    ("lang_fr", "Donc le nombre est 4 et la réponse est donc 4 pour nous.", "So the number is 4 and the answer is 4."),
    ("lang_de", "Also ist die Zahl 4 und das ist nicht falsch.", "So the number is 4 and that is the answer."),
    ("lang_zh", "所以答案是四，因为二加二等于四。", "So the answer is four."),
    ("lowercase", "x is 4 so the answer is 4", "X is 4 So The Answer"),
    ("key_value", "apples: 3\npears: 4\ntotal: 7", "three apples and four pears"),
    ("goal_first", "Goal: total fruit\n3+4=7", "3+4=7\nGoal: fruit"),
])
def test_format_detectors(family, good, bad):
    rule = ins.Rule(family, "x")
    assert ins.complies(ins.Instruction([rule]), good)["all"] is True
    assert ins.complies(ins.Instruction([rule]), bad)["all"] is False


def test_length_detectors_and_measurement():
    words_40 = " ".join(["w"] * 40)
    assert ins.complies(ins.Instruction([ins.Rule("total_words", "x", 40)]), words_40)["all"]
    assert not ins.complies(ins.Instruction([ins.Rule("total_words", "x", 30)]), words_40)["all"]
    assert ins.complies(ins.Instruction([ins.Rule("total_tokens", "x", 100)]), "a", think_tokens=105)["all"]
    assert not ins.complies(ins.Instruction([ins.Rule("total_tokens", "x", 100)]), "a", think_tokens=200)["all"]
    assert ins.complies(ins.Instruction([ins.Rule("step_words", "x", 3)]), "a b c\nd e\nf")["all"]
    assert ins.measured_length("max_lines", "a\nb\n\nc", None) == 3
    assert ins.measured_length("total_words", words_40, None) == 40


def test_sampled_instructions_render_and_avoid_conflicts():
    rng = random.Random(1)
    for _ in range(300):
        i = ins.sample_instruction(rng, ins.TRAIN_FAMILIES, ins.TRAIN_BUDGETS)
        fams = i.families
        assert len(set(fams)) == len(fams) and set(fams) <= set(ins.TRAIN_FAMILIES)
        assert not any(frozenset((a, b)) in ins._CONFLICTS for a in fams for b in fams if a != b)
        native, transfer = i.text("native", rng), i.text("transfer", rng)
        assert native.startswith(ins.THINK) and "{n}" not in native and "final answer" in transfer
        assert ins.Instruction.from_dict(i.to_dict()).families == fams
    held = ins.sample_instruction(rng, ins.HELDOUT_FAMILIES, ins.HELDOUT_BUDGETS, combo_p=0.0)
    assert set(held.families) <= set(ins.HELDOUT_FAMILIES)


def test_mock_sampling_end_to_end(tmp_path, monkeypatch):
    common = importlib.import_module("common")
    st = importlib.import_module("sample_traces")

    class Ex:
        def __init__(self, i):
            self.id, self.question, self.answer = f"q{i}", "What is 1+1?", "2"

    class Bench:
        def build_prompt(self, skill, ex):
            return f"{skill.instruction}\n\nQ: {ex.question}\nA:"

        def extract_answer_for(self, text, ex):
            return "2" if "answer is 2" in text else None

        def score(self, pred, gold):
            return pred == gold

    monkeypatch.setattr(st, "load_items", lambda *a, **k: [("gsm8k", Bench(), Ex(i)) for i in range(4)])
    monkeypatch.setattr(common, "preset", lambda: {})
    monkeypatch.setattr(st, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["sample_traces.py", "--mock", "--tag", "t"])
    assert st.main() == 0
    rows = common.read_jsonl_gz(tmp_path / "data" / "traces-t.jsonl.gz")
    assert {r["source"] for r in rows} == {"cot", "native", "transfer"}
    assert len(rows) == 4 * (1 + 3 + 4)
    tr = [r for r in rows if r["source"] == "transfer"]
    assert all(r["train_prompt"].startswith(ins.THINK) for r in tr)  # trained under the <think>-addressed wording
    assert all(r["correct"] for r in rows)


def _fake_items(st, monkeypatch, n=6):
    class Ex:
        def __init__(self, i):
            self.id, self.question, self.answer = f"q{i}", "What is 1+1?", "2"

    class Bench:
        def build_prompt(self, skill, ex):
            return f"{skill.instruction}\n\nQ: {ex.question}\nA:"

        def extract_answer_for(self, text, ex):
            return "2" if "answer is 2" in text else None

        def score(self, pred, gold):
            return pred == gold

    monkeypatch.setattr(st, "load_items", lambda *a, **k: [(b, Bench(), Ex(i)) for i in range(n) for b in ("gsm8k", "bbh")])


def test_mock_adherence_gate_and_sft_build(tmp_path, monkeypatch):
    common = importlib.import_module("common")
    ev = importlib.import_module("eval_adherence")
    tr = importlib.import_module("train_lora")
    _fake_items(ev, monkeypatch)
    monkeypatch.setattr(common, "preset", lambda: {})
    monkeypatch.setattr(ev, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["eval_adherence.py", "--mock", "--tag", "t"])
    assert ev.main() == 0
    out = next((tmp_path / "evals").glob("adherence-t-*.json"))
    summ = __import__("json").loads(out.read_text(encoding="utf-8"))
    assert set(summ["results"]) == {"base", "lora"}
    assert summ["results"]["base"]["cot"]["accuracy"]["est"] == 1.0
    assert summ["results"]["lora"]["heldout"]["n"] == 2 * 6 * 2
    assert ev.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    rows = [{"keep": True, "source": s, "bench": "b", "item": f"q{i}", "families": [] if s == "cot" else ["bullets"]}
            for i in range(10) for s in ("cot", "transfer", "transfer", "transfer")]
    data, stats = tr.build_sft(rows, per_item=2, cot_frac=0.25, seed=0)
    assert stats["instructed"] == 20 and stats["cot"] == 7 and len(data) == 27


def test_adherence_before_on_fake_run(tmp_path, monkeypatch):
    import json as _json
    ab = importlib.import_module("adherence_before")
    run = tmp_path / "run" / "results"
    for bench in ("gsm8k", "bbh"):
        (run / bench).mkdir(parents=True)
        for sid, think, vis, tok in (("cot", "Okay so first I compute the long sum of things here.", "We add one and one together, which gives two. The answer is 2.", 100),
                                     ("gepa-i1-c0", "Okay so first I compute the long sum.", "a = 1\nb = 1\nThe answer is 2.", 50)):
            rows = [{"example_id": f"q{i}", "correct": True, "reasoning_text": think, "response_text": vis,
                     "usage": {"output_tokens": tok}} for i in range(5)]
            (run / bench / f"{sid}.jsonl").write_text("\n".join(_json.dumps(r) for r in rows), encoding="utf-8")
    monkeypatch.setattr(ab, "ROOT", tmp_path)
    monkeypatch.setattr(ab, "HERE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["adherence_before.py", "--run-dir", "run"])
    assert ab.main() == 0
    res = _json.loads((tmp_path / "evals" / "adherence-before.json").read_text(encoding="utf-8"))
    g = res["skills"]["gepa-i1-c0"]
    assert abs(g["saving_vs_cot"]["est"] - 0.5) < 1e-9
    r = g["rules"]["step_words<=5"]
    assert r["think"]["est"] == 0.0 and r["visible"]["est"] == 1.0 and r["visible_gain_pp"] == 100.0
