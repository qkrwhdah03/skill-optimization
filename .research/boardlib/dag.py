"""The live block DAG: one GitHub Issue per block instance.

Issue conventions
    title   ``[<block>] H-xxx: <goal>``
    labels  ``autoresearch``, ``block:<name>``, ``hypothesis:H-xxx``; on close ``outcome:<good|bad|engineer|done|...>``
    body    visible ``Depends on: #12, #13`` line (GitHub links it) + a hidden machine block:

        <!-- autoresearch-block
        block: subset_experiment
        hypothesis: H-007
        depends_on: [12, 13]
        requires: {gpu: true, min_vram_gb: 20, validity_mode: proxy, priority: 50, checkpointable: false}
        spawned_by: 11
        depth: 3
        author: {human: alice, agent: claude, family: anthropic}
        -->

Backends: ``GitHubDag`` (``gh`` CLI, default) and ``LocalDag`` (a JSON file, for offline work and tests;
``AUTORESEARCH_DAG=local``).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .common import RESEARCH, ROOT, block_spec, budgets_for

LABEL = "autoresearch"
_META = re.compile(r"<!--\s*autoresearch-block\s*\n(.*?)-->", re.S)
_DEPENDS = re.compile(r"depends[- ]on:?\s*((?:#\d+[,\s]*)+)", re.I)

REQ_DEFAULTS = {"gpu": False, "min_vram_gb": 0, "validity_mode": "none", "priority": 50, "checkpointable": False}


@dataclass
class Block:
    number: int
    title: str
    state: str                      # "open" | "closed"
    block: str
    hypothesis: str
    depends_on: list[int] = field(default_factory=list)
    requires: dict = field(default_factory=dict)
    spawned_by: int | None = None
    depth: int = 1
    author: dict = field(default_factory=dict)
    labels: list[str] = field(default_factory=list)
    body: str = ""
    created_at: str = ""

    @property
    def outcome(self) -> str | None:
        for lab in self.labels:
            if lab.startswith("outcome:"):
                return lab.split(":", 1)[1]
        return None

    @property
    def is_open(self) -> bool:
        return self.state.lower() == "open"

    @property
    def needs_gpu(self) -> bool:
        return bool(self.requires.get("gpu"))

    @property
    def priority(self) -> int:
        return int(self.requires.get("priority", 50))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("number", "title", "state", "block", "hypothesis", "depends_on",
                                              "requires", "spawned_by", "depth", "author", "labels", "body",
                                              "created_at")}


def render_body(meta: dict, text: str = "") -> str:
    deps = meta.get("depends_on") or []
    lines = []
    if deps:
        lines.append("Depends on: " + ", ".join(f"#{d}" for d in deps))
    lines.append(f"Block spec: `{block_spec(meta['block'])['path']}` · Card: `ledger/{meta['hypothesis']}.md`")
    if text:
        lines += ["", text.strip()]
    lines += ["", "<!-- autoresearch-block", yaml.safe_dump(meta, sort_keys=False).strip(), "-->"]
    return "\n".join(lines) + "\n"


def parse_issue(raw: dict) -> Block | None:
    body = raw.get("body") or ""
    labels = [lab["name"] if isinstance(lab, dict) else str(lab) for lab in raw.get("labels") or []]
    m = _META.search(body)
    meta = (yaml.safe_load(m.group(1)) or {}) if m else {}
    block = meta.get("block") or next((x.split(":", 1)[1] for x in labels if x.startswith("block:")), None)
    hyp = meta.get("hypothesis") or next((x.split(":", 1)[1] for x in labels if x.startswith("hypothesis:")), None)
    if not block or not hyp:
        return None
    deps = meta.get("depends_on")
    if deps is None:
        dm = _DEPENDS.search(body)
        deps = [int(x) for x in re.findall(r"#(\d+)", dm.group(1))] if dm else []
    return Block(
        number=int(raw["number"]), title=raw.get("title", ""), state=str(raw.get("state", "open")).lower(),
        block=block, hypothesis=hyp, depends_on=[int(d) for d in deps],
        requires={**REQ_DEFAULTS, **(meta.get("requires") or {})}, spawned_by=meta.get("spawned_by"),
        depth=int(meta.get("depth", 1)), author=meta.get("author") or {}, labels=labels, body=body,
        created_at=raw.get("createdAt", raw.get("created_at", "")),
    )


class DagBackend:
    def list(self) -> list[Block]: ...
    def create(self, title: str, body: str, labels: list[str]) -> int: ...
    def close(self, number: int, outcome: str, comment: str) -> None: ...
    def comment(self, number: int, text: str) -> None: ...
    def add_labels(self, number: int, labels: list[str]) -> None: ...
    def ensure_labels(self, labels: list[str]) -> None: ...


class GitHubDag(DagBackend):
    def __init__(self, repo: str | None = None) -> None:
        self.repo = repo

    def _gh(self, *args: str, input: str | None = None) -> str:
        cmd = ["gh", *args]
        if self.repo:
            cmd += ["--repo", self.repo]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              input=input)
        if proc.returncode != 0:
            raise RuntimeError(f"gh {' '.join(args[:2])} failed: {proc.stderr.strip()}")
        return proc.stdout

    def list(self) -> list[Block]:
        out = self._gh("issue", "list", "--label", LABEL, "--state", "all", "--limit", "2000",
                       "--json", "number,title,state,labels,body,createdAt")
        return sorted((b for b in (parse_issue(r) for r in json.loads(out or "[]")) if b), key=lambda b: b.number)

    def create(self, title: str, body: str, labels: list[str]) -> int:
        self.ensure_labels(labels)
        args = ["issue", "create", "--title", title, "--body-file", "-"]
        for lab in labels:
            args += ["--label", lab]
        url = self._gh(*args, input=body).strip().splitlines()[-1]
        return int(url.rstrip("/").rsplit("/", 1)[-1])

    def close(self, number: int, outcome: str, comment: str) -> None:
        self.add_labels(number, [f"outcome:{outcome}"])
        self._gh("issue", "close", str(number), "--comment", comment)

    def comment(self, number: int, text: str) -> None:
        self._gh("issue", "comment", str(number), "--body-file", "-", input=text)

    def add_labels(self, number: int, labels: list[str]) -> None:
        self.ensure_labels(labels)
        self._gh("issue", "edit", str(number), *sum((["--add-label", lab] for lab in labels), []))

    _known: set[str] = set()

    def ensure_labels(self, labels: list[str]) -> None:
        colors = {"block": "6f42c1", "hypothesis": "0e8a16", "outcome": "fbca04", LABEL: "1d76db"}
        for lab in labels:
            if lab in self._known:
                continue
            color = colors.get(lab.split(":", 1)[0], "c5def5")
            self._gh("label", "create", lab, "--color", color, "--force")
            self._known.add(lab)


class LocalDag(DagBackend):
    """Same semantics as GitHubDag, stored in a JSON file (offline / tests)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or os.environ.get("AUTORESEARCH_DAG_FILE") or RESEARCH / ".session" / "local_dag.json")

    def _load(self) -> list[dict]:
        if not self.path.is_file():
            return []
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, rows: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def list(self) -> list[Block]:
        return [b for b in (parse_issue(r) for r in self._load()) if b]

    def create(self, title: str, body: str, labels: list[str]) -> int:
        rows = self._load()
        n = max([r["number"] for r in rows], default=0) + 1
        rows.append({"number": n, "title": title, "state": "open", "labels": [{"name": x} for x in labels],
                     "body": body, "comments": []})
        self._save(rows)
        return n

    def _edit(self, number: int, fn) -> None:
        rows = self._load()
        for r in rows:
            if r["number"] == number:
                fn(r)
        self._save(rows)

    def close(self, number: int, outcome: str, comment: str) -> None:
        def fn(r):
            r["state"] = "closed"
            r["labels"].append({"name": f"outcome:{outcome}"})
            r.setdefault("comments", []).append(comment)
        self._edit(number, fn)

    def comment(self, number: int, text: str) -> None:
        self._edit(number, lambda r: r.setdefault("comments", []).append(text))

    def add_labels(self, number: int, labels: list[str]) -> None:
        self._edit(number, lambda r: r["labels"].extend({"name": x} for x in labels))

    def ensure_labels(self, labels: list[str]) -> None:
        pass


def backend() -> DagBackend:
    if os.environ.get("AUTORESEARCH_DAG", "github").lower() == "local":
        return LocalDag()
    return GitHubDag(os.environ.get("AUTORESEARCH_REPO"))


# ----------------------------------------------------------------------------------------------------------------
# Graph logic (pure)
# ----------------------------------------------------------------------------------------------------------------

def index(blocks: list[Block]) -> dict[int, Block]:
    return {b.number: b for b in blocks}


def blocked_by(b: Block, idx: dict[int, Block]) -> list[int]:
    """Open (or missing) dependencies of ``b``."""
    return [d for d in b.depends_on if d not in idx or idx[d].is_open]


def pruned(b: Block, idx: dict[int, Block], dead: set[str]) -> bool:
    """A block is pruned if its hypothesis is a dead end / vetoed, or an ancestor ended ``bad``."""
    if b.hypothesis in dead:
        return True
    seen, stack = set(), list(b.depends_on)
    while stack:
        n = stack.pop()
        if n in seen or n not in idx:
            continue
        seen.add(n)
        if idx[n].outcome in ("bad", "pruned"):
            return True
        stack.extend(idx[n].depends_on)
    return False


def ready(blocks: list[Block], dead: set[str] = frozenset()) -> list[Block]:
    idx = index(blocks)
    return [b for b in blocks if b.is_open and not blocked_by(b, idx) and not pruned(b, idx, set(dead))]


def depth_for(depends_on: list[int], idx: dict[int, Block]) -> int:
    return 1 + max((idx[d].depth for d in depends_on if d in idx), default=0)


def check_budget(hypothesis: str, block: str, depends_on: list[int], blocks: list[Block],
                 budgets: dict | None = None) -> list[str]:
    """Invariant 2 (anti-rabbit-hole): reasons this spawn would exceed the hypothesis budget ([] = ok)."""
    budgets = budgets_for(hypothesis) if budgets is None else budgets
    idx = index(blocks)
    mine = [b for b in blocks if b.hypothesis == hypothesis]
    problems = []
    for kind in ("engineering_fix", "rebuttal"):
        cap = budgets.get(kind)
        if block == kind and cap is not None and sum(1 for b in mine if b.block == kind) >= int(cap):
            problems.append(f"{hypothesis} already has {cap} {kind} block(s) (budget {kind}={cap})")
    if budgets.get("max_depth") is not None and depth_for(depends_on, idx) > int(budgets["max_depth"]):
        problems.append(f"depth {depth_for(depends_on, idx)} > max_depth {budgets['max_depth']}")
    if budgets.get("max_blocks") is not None and len(mine) >= int(budgets["max_blocks"]):
        problems.append(f"{hypothesis} already has {len(mine)} blocks (max_blocks {budgets['max_blocks']})")
    for d in depends_on:
        if d not in idx:
            problems.append(f"dependency #{d} does not exist")
    return problems


def mermaid(blocks: list[Block], live_locks: set[int] = frozenset(), dead: set[str] = frozenset()) -> str:
    """Mermaid flowchart of the DAG grouped by hypothesis, colored by status."""
    idx = index(blocks)
    lines = ["flowchart LR",
             "  classDef done fill:#d1fae5,stroke:#059669,color:#064e3b",
             "  classDef active fill:#dbeafe,stroke:#2563eb,color:#1e3a8a",
             "  classDef ready fill:#fef3c7,stroke:#d97706,color:#78350f",
             "  classDef blocked fill:#f1f5f9,stroke:#94a3b8,color:#334155",
             "  classDef dead fill:#ffe4e6,stroke:#e11d48,color:#881337",
             "  classDef spawned stroke-dasharray:4 3"]
    by_h: dict[str, list[Block]] = {}
    for b in blocks:
        by_h.setdefault(b.hypothesis, []).append(b)
    for h, bs in sorted(by_h.items()):
        lines.append(f'  subgraph {h.replace("-", "_")}["{h}"]')
        for b in bs:
            lines.append(f'    B{b.number}["#{b.number} {b.block}"]')
        lines.append("  end")
    for b in blocks:
        for d in b.depends_on:
            if d in idx:
                lines.append(f"  B{d} --> B{b.number}")
    for b in blocks:
        if not b.is_open:
            cls = "dead" if b.outcome in ("bad", "pruned", "dead-end") else "done"
        elif b.number in live_locks:
            cls = "active"
        elif pruned(b, idx, set(dead)):
            cls = "dead"
        elif blocked_by(b, idx):
            cls = "blocked"
        else:
            cls = "ready"
        lines.append(f"  class B{b.number} {cls}")
        if b.spawned_by and b.spawned_by in idx and b.spawned_by not in b.depends_on:
            lines.append(f"  class B{b.number} spawned")
    return "\n".join(lines)
