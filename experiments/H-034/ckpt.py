"""Checkpointing for jobs on preemptible GPUs (Colab): push partial outputs to GitHub after every step and restore
them when a restarted job begins, so a lost session costs at most one step.

Partial branch: autoresearch/partial/block-<N> (force-pushed; N from AUTORESEARCH_BLOCK, set by the board daemon).
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _git(*a: str, check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          check=check)


def branch() -> str | None:
    b = os.environ.get("AUTORESEARCH_BLOCK")
    return f"autoresearch/partial/block-{b}" if b else None


def restore(paths: list[str]) -> bool:
    """Bring back files of an earlier attempt of this block (no-op outside the daemon or on first run)."""
    br = branch()
    if not br or _git("fetch", "-q", "origin", br).returncode != 0:
        return False
    ok = False
    for p in paths:
        ok |= _git("checkout", "FETCH_HEAD", "--", p).returncode == 0
    print(f"[ckpt] restored from {br}: {ok}", flush=True)
    return ok


def push(paths: list[str], msg: str) -> None:
    """Commit ``paths`` (force-add, they may be git-ignored) on top of HEAD and force-push the partial branch."""
    br = branch()
    if not br:
        return
    existing = [p for p in paths if (ROOT / p).exists()]
    if not existing:
        return
    _git("add", "-f", *existing)
    if _git("diff", "--cached", "--quiet").returncode == 0:
        return
    _git("-c", "user.name=autoresearch-ckpt", "-c", "user.email=daemon@autoresearch.invalid", "commit", "-q", "-m",
         f"[ckpt] {msg}")
    r = _git("push", "-q", "-f", "origin", f"HEAD:refs/heads/{br}")
    print(f"[ckpt] pushed '{msg}' to {br}: {'ok' if r.returncode == 0 else r.stderr.strip()[:200]}", flush=True)
