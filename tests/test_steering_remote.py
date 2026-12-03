"""HUMAN_STEERING.md is read from origin/main by default, with a local fallback."""
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".research"))

common = importlib.import_module("boardlib.common")

YAML = "# x\n\n```yaml\npaused: {p}\nvetoes: [{v}]\n```\n"


def test_explicit_path_reads_local_file(tmp_path):
    f = tmp_path / "HUMAN_STEERING.md"
    f.write_text(YAML.format(p="true", v="H-001"), encoding="utf-8")
    s = common.steering(f)
    assert s["paused"] is True and s["vetoes"] == ["H-001"]


def test_remote_text_wins_over_local(monkeypatch):
    monkeypatch.setattr(common, "steering_text", lambda: YAML.format(p="true", v="H-009"))
    s = common.steering()
    assert s["paused"] is True and s["vetoes"] == ["H-009"]


def test_falls_back_to_local_when_remote_missing(monkeypatch, tmp_path):
    (tmp_path / "HUMAN_STEERING.md").write_text(YAML.format(p="false", v="H-002"), encoding="utf-8")
    monkeypatch.setattr(common, "steering_text", lambda: None)
    monkeypatch.setattr(common, "ROOT", tmp_path)
    s = common.steering()
    assert s["paused"] is False and s["vetoes"] == ["H-002"]


def test_local_mode_env_disables_remote(monkeypatch):
    monkeypatch.setenv("AUTORESEARCH_STEERING", "local")
    common._STEERING_CACHE.clear()
    assert common.steering_text() is None
