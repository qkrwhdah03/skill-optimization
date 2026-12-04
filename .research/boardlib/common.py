"""Repo paths, config loading (protocol, compute, agents, steering, state) and the protected eval module."""
from __future__ import annotations

import importlib.util
import json
import os
import re
from pathlib import Path

import yaml

RESEARCH = Path(__file__).resolve().parents[1]
ROOT = RESEARCH.parent
BLOCKS = RESEARCH / "blocks"
LEDGER = ROOT / "ledger"
EXPERIMENTS = ROOT / "experiments"
SESSION = RESEARCH / ".session"          # gitignored per-machine scratch (what this machine holds)

BASE_BLOCKS: tuple[str, ...] = (
    "limitation_extract", "subset_experiment", "critic_triage", "engineering_fix", "causal_ablation",
    "cross_review", "rebuttal", "canonical_eval", "idea_evolver", "board_improvement",
)

_eval_module = None


def eval_module():
    """``experiments/eval.py`` (protected): scoring, promotion rule, eval hash. Single source of truth."""
    global _eval_module
    if _eval_module is None:
        spec = importlib.util.spec_from_file_location("autoresearch_eval", ROOT / "experiments" / "eval.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _eval_module = mod
    return _eval_module


def read_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def protocol() -> dict:
    return read_yaml(RESEARCH / "protocol.yaml")


def compute_cfg() -> dict:
    """``.research/compute.yaml`` (``AUTORESEARCH_COMPUTE`` points elsewhere, e.g. for tests)."""
    return read_yaml(Path(os.environ.get("AUTORESEARCH_COMPUTE") or RESEARCH / "compute.yaml"))


def agents_cfg() -> dict:
    return read_yaml(RESEARCH / "agents.yaml")


def state() -> dict:
    return read_json(RESEARCH / "state.json", {}) or {}


def save_state(obj: dict) -> Path:
    return write_json(RESEARCH / "state.json", obj)


_YAML_BLOCK = re.compile(r"```ya?ml\s*\n(.*?)```", re.S)


_STEERING_CACHE: dict[str, str | None] = {}


def steering_text() -> str | None:
    """HUMAN_STEERING.md as pushed to ``origin/main`` (fetched once per process).

    Humans steer every agent by pushing to main, whatever branch the agent has checked out.
    ``AUTORESEARCH_STEERING=local`` disables it; ``AUTORESEARCH_STEERING_REF`` overrides the ref (default
    ``origin/main``). Returns None when git or the remote is unavailable (callers fall back to the local file)."""
    import os
    import subprocess

    if os.environ.get("AUTORESEARCH_STEERING", "remote") == "local":
        return None
    ref = os.environ.get("AUTORESEARCH_STEERING_REF", "origin/main")
    if ref in _STEERING_CACHE:
        return _STEERING_CACHE[ref]
    text = None
    try:
        remote, _, branch = ref.partition("/")
        if branch:
            subprocess.run(["git", "fetch", "-q", remote, branch], cwd=ROOT, capture_output=True, timeout=30)
        out = subprocess.run(["git", "show", f"{ref}:HUMAN_STEERING.md"], cwd=ROOT, capture_output=True, timeout=30)
        if out.returncode == 0:
            text = out.stdout.decode("utf-8")
    except (OSError, subprocess.SubprocessError):
        text = None
    _STEERING_CACHE[ref] = text
    return text


def steering(path: Path | None = None) -> dict:
    """Machine-readable part of HUMAN_STEERING.md: the first ```yaml fenced block.

    With no ``path``, reads the version on ``origin/main`` (``steering_text``), else the local file."""
    text = steering_text() if path is None else None
    if text is None:
        path = path or (ROOT / "HUMAN_STEERING.md")
        if not path.is_file():
            return {}
        text = path.read_text(encoding="utf-8")
    m = _YAML_BLOCK.search(text)
    data = yaml.safe_load(m.group(1)) if m else {}
    data = data or {}
    for key in ("vetoes", "pinned_blocks", "pinned_hypotheses", "active_goals", "injected_blocks"):
        data[key] = list(data.get(key) or [])
    data["priorities"] = dict(data.get("priorities") or {})
    data["budget_overrides"] = dict(data.get("budget_overrides") or {})
    data["paused"] = bool(data.get("paused", False))
    return data


def budgets_for(hypothesis: str, proto: dict | None = None, steer: dict | None = None) -> dict:
    proto = protocol() if proto is None else proto
    steer = steering() if steer is None else steer
    out = dict(proto.get("budgets") or {})
    out.update((steer.get("budget_overrides") or {}).get(hypothesis) or {})
    return out


def block_spec_path(name: str) -> Path | None:
    for sub in ("base", "custom"):
        p = BLOCKS / sub / f"{name}.md"
        if p.is_file():
            return p
    return None


_FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)


def front_matter(text: str) -> tuple[dict, str]:
    m = _FRONT.match(text.replace("\r\n", "\n"))
    if not m:
        return {}, text
    return (yaml.safe_load(m.group(1)) or {}), text.replace("\r\n", "\n")[m.end():]


def block_spec(name: str) -> dict:
    """Front matter of a block spec (``requires`` defaults, ``next`` suggestions, ...)."""
    p = block_spec_path(name)
    if p is None:
        raise KeyError(f"unknown block '{name}': no .research/blocks/base/{name}.md or custom/{name}.md")
    meta, _ = front_matter(p.read_text(encoding="utf-8"))
    meta.setdefault("name", name)
    meta["path"] = p.relative_to(ROOT).as_posix()
    return meta


def list_block_specs() -> list[dict]:
    out = []
    for sub in ("base", "custom"):
        for p in sorted((BLOCKS / sub).glob("*.md")):
            if p.name.startswith(("_", "README")):
                continue
            meta, _ = front_matter(p.read_text(encoding="utf-8"))
            meta.setdefault("name", p.stem)
            meta["path"] = p.relative_to(ROOT).as_posix()
            meta["kind"] = sub
            out.append(meta)
    return out


def model_family(agent: str | None, cfg: dict | None = None) -> str | None:
    """Model family of an agent tool name or family name (``claude`` -> ``anthropic``)."""
    if not agent:
        return None
    cfg = agents_cfg() if cfg is None else cfg
    fams = cfg.get("families") or {}
    if agent in fams.values():
        return agent
    return fams.get(agent, agent)
