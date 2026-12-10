#!/usr/bin/env python
"""Immutable evaluation entry point of the autoresearch loop.

THIS FILE IS PROTECTED. Its bytes are part of the eval SHA-256 stored in ``.research/state.json``
(``protocol.yaml: protected_paths``). Agents never edit it; a human changes it with
``python .research/board.py hash --update`` in a dedicated commit.

It wraps ``run.py --eval-only`` so every measurement used by the loop is produced, scored and recorded the same way:

    # authoritative measurement for frontier promotion (canonical_eval block; canonical_certified GPU)
    python experiments/eval.py canonical --skill <skill.json> --hypothesis H-007 --block 42 --node shared-0

    # fast proxy measurement (subset_experiment / causal_ablation / engineering_fix): train or val only
    python experiments/eval.py proxy --skill <skill.json> --hypothesis H-007 --block 42 --node alice-3080 \
        --split train --limit 10 --benchmarks gsm8k,bbh

    # score an existing summary.json without running anything (imports pre-framework results)
    python experiments/eval.py score --summary results/x/summary.json --skill-id gepa-i1-c0 --hypothesis H-005

    python experiments/eval.py hash          # print the current eval SHA-256

Records go to ``experiments/<H-xxx>/evals/<mode>-<skill_id>-b<block>-<stamp>.json``. Add ``--mock`` to any
running mode for a no-GPU smoke test (record marked ``validity_mode: mock``; never promotable).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / ".research"
PROTOCOL_PATH = RESEARCH / "protocol.yaml"
STATE_PATH = RESEARCH / "state.json"
CONFIG_PATH = ROOT / "configs" / "config.yaml"
BASELINE_CACHE = RESEARCH / "baselines"

HASHED_PROTOCOL_SECTIONS = ("canonical", "objective", "protected_paths", "tracks")
FORBIDDEN_PROXY_SPLITS = ("test", "heldout")


# ----------------------------------------------------------------------------------------------------------------
# Protocol, hash
# ----------------------------------------------------------------------------------------------------------------

def load_protocol(path: Path = PROTOCOL_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def protected_files(protocol: dict, root: Path = ROOT) -> list[str]:
    """Sorted repo-relative POSIX paths matched by ``protected_paths`` (``__pycache__`` excluded)."""
    out: set[str] = set()
    for pattern in protocol.get("protected_paths") or []:
        for p in glob.glob(str(root / pattern), recursive=True):
            path = Path(p)
            if path.is_file() and "__pycache__" not in path.parts:
                out.add(path.relative_to(root).as_posix())
    return sorted(out)


def eval_sha256(protocol: dict | None = None, root: Path = ROOT) -> str:
    """SHA-256 over the hashed protocol sections and every protected file (CRLF normalized, OS independent)."""
    protocol = load_protocol(root / ".research" / "protocol.yaml") if protocol is None else protocol
    h = hashlib.sha256()
    sections = {k: protocol.get(k) for k in HASHED_PROTOCOL_SECTIONS}
    h.update(json.dumps(sections, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for rel in protected_files(protocol, root):
        data = (root / rel).read_bytes().replace(b"\r\n", b"\n")
        h.update(b"\0" + rel.encode("utf-8") + b"\0" + hashlib.sha256(data).hexdigest().encode("ascii"))
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------------------
# Scoring (pure functions; board.py imports them)
# ----------------------------------------------------------------------------------------------------------------

def find_entry(summary: list[dict], skill_id: str) -> dict:
    for entry in summary:
        if entry.get("skill_id") == skill_id:
            return entry
    raise KeyError(f"skill '{skill_id}' not in summary (has: {', '.join(e.get('skill_id', '?') for e in summary)})")


def benchmark_table(entry: dict, cost_metric: str) -> dict[str, dict]:
    """``{benchmark: {accuracy, cost, n, truncation_rate, avg_latency}}`` from one summary.json entry."""
    out = {}
    for bench, r in (entry.get("benchmarks") or {}).items():
        out[bench] = {
            "accuracy": float(r["accuracy"]),
            "cost": float(r[cost_metric]),
            "n": int(r["n"]),
            "truncation_rate": float(r.get("truncation_rate", 0.0)),
            "avg_latency": float(r.get("avg_latency", 0.0)),
        }
    return out


def score(entry: dict, anchor_entry: dict, objective: dict) -> dict:
    """E for one skill: macro accuracy/cost, anchor-normalized cost, feasibility (benchmarks shared with anchor)."""
    metric = objective.get("cost_metric", "avg_output_tokens")
    eps = float(objective.get("epsilon", 0.02))
    cand = benchmark_table(entry, metric)
    anchor = benchmark_table(anchor_entry, metric)
    benches = [b for b in cand if b in anchor]
    if not benches:
        raise ValueError("candidate and anchor share no benchmark")
    n_items = sum(cand[b]["n"] for b in benches)
    macro_acc = sum(cand[b]["accuracy"] for b in benches) / len(benches)
    anchor_acc = sum(anchor[b]["accuracy"] for b in benches) / len(benches)
    norm_cost = sum(cand[b]["cost"] / max(anchor[b]["cost"], 1.0) for b in benches) / len(benches)
    delta_acc = macro_acc - anchor_acc
    return {
        "skill_id": entry.get("skill_id"),
        "benchmarks": benches,
        "n_items": n_items,
        "macro_acc": round(macro_acc, 6),
        "micro_acc": round(sum(cand[b]["accuracy"] * cand[b]["n"] for b in benches) / max(n_items, 1), 6),
        "macro_cost": round(sum(cand[b]["cost"] for b in benches) / len(benches), 3),
        "norm_cost": round(norm_cost, 6),
        "anchor_skill_id": anchor_entry.get("skill_id"),
        "anchor_macro_acc": round(anchor_acc, 6),
        "delta_acc": round(delta_acc, 6),
        "feasible": delta_acc >= -eps - 1e-12,
        "truncation_rate": round(
            sum(cand[b]["truncation_rate"] * cand[b]["n"] for b in benches) / max(n_items, 1), 6
        ),
        "per_benchmark": {b: {"accuracy": cand[b]["accuracy"], "cost": cand[b]["cost"], "n": cand[b]["n"]}
                          for b in benches},
    }


def improves(new: dict, best: dict | None, objective: dict) -> tuple[bool, str]:
    """Monotonic promotion rule: feasible, and norm_cost lower than E_best by >= min_improvement."""
    if not new.get("feasible"):
        return False, f"infeasible: delta_acc {new['delta_acc']:+.4f} < -epsilon {objective.get('epsilon')}"
    if best is None:
        return True, "no current E_best"
    gain = float(best["norm_cost"]) - float(new["norm_cost"])
    need = float(objective.get("min_improvement", 0.0))
    if gain < need:
        return False, f"norm_cost {new['norm_cost']:.4f} vs E_best {best['norm_cost']:.4f}: gain {gain:.4f} < {need}"
    return True, f"norm_cost {best['norm_cost']:.4f} -> {new['norm_cost']:.4f} (gain {gain:.4f})"


def pareto(points: list[dict]) -> list[dict]:
    """Non-dominated points over (macro_acc max, norm_cost min), sorted by norm_cost."""
    front = []
    for p in points:
        dominated = any(
            q is not p
            and q["macro_acc"] >= p["macro_acc"] and q["norm_cost"] <= p["norm_cost"]
            and (q["macro_acc"] > p["macro_acc"] or q["norm_cost"] < p["norm_cost"])
            for q in points
        )
        if not dominated:
            front.append(p)
    return sorted(front, key=lambda p: p["norm_cost"])


# ----------------------------------------------------------------------------------------------------------------
# Running run.py --eval-only
# ----------------------------------------------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def _load_json(path: Path) -> dict | list:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def _skill_id(spec: str) -> str:
    p = Path(spec)
    if p.suffix == ".json" and (p.is_file() or (ROOT / p).is_file()):
        return str(_load_json(p if p.is_file() else ROOT / p)["id"])
    return spec  # a baseline name


def _all_benchmarks() -> list[str]:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return list((yaml.safe_load(f) or {}).get("benchmarks") or {})


def run_eval_only(skills: list[str], split: str, limit: int | None, *, preset: str | None, max_tokens: int | None,
                  seed: int, benchmarks: list[str] | None, mock: bool, tag: str) -> Path:
    """Run ``run.py --eval-only`` in a fresh run root; returns the run dir (holding summary.json)."""
    run_root = ROOT / "runs" / "autoresearch" / f"{_stamp()}-{tag}-{uuid.uuid4().hex[:6]}"
    cmd = [sys.executable, "run.py", "--eval-only", "--split", split, "--skills", *skills,
           "--set", f"seed={seed}", "--set", f"run.root={run_root.as_posix()}", "--set", f"run.name={tag}"]
    if mock:
        cmd.insert(2, "--mock")
    else:
        if preset:
            cmd += ["--set", f"llm.target.preset={preset}"]
        if max_tokens:
            cmd += ["--set", f"llm.target.generation.max_tokens={int(max_tokens)}"]
    if limit:
        cmd += ["--limit", str(int(limit))]
    if benchmarks:
        unknown = [b for b in benchmarks if b not in _all_benchmarks()]
        if unknown:
            raise SystemExit(f"unknown benchmark(s): {', '.join(unknown)}")
        # `--set` cannot remove a benchmark, so the subset goes through a temporary copy of configs/config.yaml.
        cfg_path = _subset_config(benchmarks)
        cmd[2:2] = ["--config", cfg_path.as_posix()]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    print("$ " + " ".join(cmd), file=sys.stderr)
    try:
        proc = subprocess.run(cmd, cwd=ROOT, env=env)
    finally:
        if benchmarks:
            _subset_config_cleanup()
    if proc.returncode != 0:
        raise SystemExit(f"run.py failed with exit code {proc.returncode}")
    runs = [p for p in run_root.iterdir() if p.is_dir()]
    if len(runs) != 1 or not (runs[0] / "summary.json").is_file():
        raise SystemExit(f"could not find the run dir with summary.json under {run_root}")
    return runs[0]


_SUBSET_FILES: list[Path] = []


def _subset_config(benchmarks: list[str]) -> Path:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["benchmarks"] = {k: v for k, v in raw["benchmarks"].items() if k in benchmarks}
    # Same directory so `configs/models/` presets resolve; `.yml` so it never matches configs/*.yaml.
    path = CONFIG_PATH.parent / f".eval-subset-{uuid.uuid4().hex[:8]}.yml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(raw, f, sort_keys=False)
    _SUBSET_FILES.append(path)
    return path


def _subset_config_cleanup() -> None:
    while _SUBSET_FILES:
        _SUBSET_FILES.pop().unlink(missing_ok=True)


# ----------------------------------------------------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------------------------------------------------

def _record_path(hypothesis: str, mode: str, skill_id: str, block: int | None) -> Path:
    b = f"-b{block}" if block is not None else ""
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in skill_id)
    return ROOT / "experiments" / hypothesis / "evals" / f"{mode}-{safe}{b}-{_stamp()}.json"


def track_config(protocol: dict, name: str | None) -> dict | None:
    """``protocol.tracks[name]`` (None for the base track). A track swaps the frozen model (preset) only."""
    if not name or name == "base":
        return None
    tracks = protocol.get("tracks") or {}
    if name not in tracks:
        raise SystemExit(f"unknown track '{name}' (protocol.yaml tracks: {', '.join(tracks) or 'none'})")
    return tracks[name]


def score_on_track(entry: dict, track_anchor: dict, base_anchor: dict, objective: dict) -> dict:
    """Track scoring: E vs the *base-model* anchor (cost and accuracy constraint: the headline, used to rank on the
    track) plus norm_cost vs the anchor re-run on the track's model (saving due to the skill alone)."""
    e = score(entry, base_anchor, objective)
    e_track = score(entry, track_anchor, objective)
    e["norm_cost_vs_track_anchor"] = e_track["norm_cost"]
    e["delta_acc_vs_track_anchor"] = e_track["delta_acc"]
    return e


def _base_record(mode: str, args, protocol: dict) -> dict:
    return {
        "schema": 1,
        "validity_mode": "mock" if getattr(args, "mock", False) else mode,
        "hypothesis": args.hypothesis,
        "block": getattr(args, "block", None),
        "node": getattr(args, "node", None),
        "created_at": _now(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "eval_sha256": eval_sha256(protocol),
        "track": getattr(args, "track", None) or "base",
    }


def cmd_canonical(args) -> int:
    protocol = load_protocol()
    canon, objective = protocol["canonical"], protocol["objective"]
    track = track_config(protocol, getattr(args, "track", None))
    state = _load_json(STATE_PATH)
    anchor_entry = (state.get("anchor") or {}).get("summary")
    base_anchor = anchor_entry
    if track is not None:
        if base_anchor is None:
            raise SystemExit("a track needs the base-model anchor in state.json (run the base canonical first)")
        args.with_anchor = True  # the anchor is always re-run on the track's model
    skills = list(args.skill)
    if args.with_anchor or anchor_entry is None:
        skills = [canon["anchor"]] + [s for s in skills if s != canon["anchor"]]
    benches = None if canon.get("benchmarks", "all") == "all" else list(canon["benchmarks"])
    run_dir = run_eval_only(skills, canon["split"], canon.get("limit"),
                            preset=track["preset"] if track else canon["preset"],
                            max_tokens=canon["max_tokens"], seed=int(canon.get("seed", 0)), benchmarks=benches,
                            mock=args.mock, tag=f"canonical-b{args.block}")
    summary = _load_json(run_dir / "summary.json")
    if args.with_anchor or anchor_entry is None:
        anchor_entry = find_entry(summary, canon["anchor"])
    paths = []
    for spec in args.skill:
        sid = _skill_id(spec)
        rec = _base_record("canonical", args, protocol)
        rec.update({
            "skill_id": sid,
            "skill_path": spec,
            "protocol": canon,
            "objective": objective,
            "run_dir": run_dir.relative_to(ROOT).as_posix(),
            "summary": find_entry(summary, sid),
            "anchor_source": "this run" if (args.with_anchor or not state.get("anchor")) else "state.json anchor",
            "E": (score_on_track(find_entry(summary, sid), anchor_entry, base_anchor, objective) if track
                  else score(find_entry(summary, sid), anchor_entry, objective)),
        })
        best = ((state.get("tracks") or {}).get(args.track) or {}).get("E_best") if track else state.get("E_best")
        ok, why = improves(rec["E"], best, objective)
        rec["improves_E_best"] = {"result": ok, "reason": why}
        paths.append(_write_json(_record_path(args.hypothesis, "canonical", sid, args.block), rec))
    for p in paths:
        print(p.relative_to(ROOT).as_posix())
    return 0


def _proxy_key(node: str, split: str, limit: int, benches: list[str], h_best: str, mock: bool) -> str:
    raw = json.dumps([node, split, limit, sorted(benches), h_best, mock], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def cmd_proxy(args) -> int:
    protocol = load_protocol()
    proxy, canon, objective = protocol["proxy"], protocol["canonical"], protocol["objective"]
    track = track_config(protocol, getattr(args, "track", None))
    split = args.split
    if split in FORBIDDEN_PROXY_SPLITS or split not in proxy.get("allowed_splits", ["train", "val"]):
        raise SystemExit(f"split '{split}' is not allowed for proxy evals (allowed: {proxy.get('allowed_splits')}); "
                         "test/heldout are reserved for canonical_eval")
    limit = int(args.limit or proxy.get("default_limit", 10))
    benches = args.benchmarks.split(",") if args.benchmarks else list(proxy.get("default_benchmarks") or [])
    state = _load_json(STATE_PATH)
    ref_spec = args.reference or (state.get("h_best") or {}).get("skill_path") or canon["anchor"]
    ref_id = _skill_id(ref_spec)
    key = _proxy_key(args.node or "unknown", split, limit, benches, ref_id, args.mock)
    if track is not None:  # a separate baseline cache per track (other model)
        key = hashlib.sha1(f"{key}:{args.track}".encode()).hexdigest()[:16]
    cache = BASELINE_CACHE / (args.node or "unknown") / f"{key}.json"
    skills = list(args.skill)
    cached = None if args.refresh_baseline or not cache.is_file() else _load_json(cache)
    if cached is None:
        skills = [ref_spec] + [s for s in skills if _skill_id(s) != ref_id]
    run_dir = run_eval_only(skills, split, limit, preset=track["preset"] if track else canon["preset"],
                            max_tokens=canon["max_tokens"],
                            seed=int(canon.get("seed", 0)), benchmarks=benches, mock=args.mock,
                            tag=f"proxy-b{args.block}")
    summary = _load_json(run_dir / "summary.json")
    if cached is None:
        cached = {"key": key, "node": args.node, "split": split, "limit": limit, "benchmarks": benches,
                  "reference": ref_id, "created_at": _now(), "summary": find_entry(summary, ref_id)}
        _write_json(cache, cached)
    ref_entry = cached["summary"]
    paths = []
    for spec in args.skill:
        sid = _skill_id(spec)
        entry = find_entry(summary, sid)
        e = score(entry, ref_entry, objective)
        ref_lat = sum(r.get("avg_latency", 0.0) for r in ref_entry["benchmarks"].values())
        lat = sum(r.get("avg_latency", 0.0) for r in entry["benchmarks"].values())
        rec = _base_record("proxy", args, protocol)
        rec.update({
            "skill_id": sid, "skill_path": spec, "split": split, "limit": limit, "benchmarks": benches,
            "reference": ref_id, "baseline_cache": cache.relative_to(ROOT).as_posix(),
            "run_dir": run_dir.relative_to(ROOT).as_posix(), "summary": entry,
            "E_vs_reference": e,
            "delta_pct": {
                "cost": round(100 * (e["norm_cost"] - 1.0), 2),
                "macro_acc_pp": round(100 * e["delta_acc"], 2),
                "latency_node_bound": round(100 * (lat / ref_lat - 1.0), 2) if ref_lat > 0 else None,
            },
        })
        paths.append(_write_json(_record_path(args.hypothesis, "proxy", sid, args.block), rec))
    for p in paths:
        print(p.relative_to(ROOT).as_posix())
    return 0


def cmd_score(args) -> int:
    protocol = load_protocol()
    objective = protocol["objective"]
    summary = _load_json(ROOT / args.summary if not Path(args.summary).is_absolute() else Path(args.summary))
    if args.anchor_summary:
        anchor_entry = find_entry(_load_json(ROOT / args.anchor_summary), protocol["canonical"]["anchor"])
    else:
        anchor_entry = (_load_json(STATE_PATH).get("anchor") or {}).get("summary") \
            or find_entry(summary, protocol["canonical"]["anchor"])
    entry = find_entry(summary, args.skill_id)
    rec = _base_record("canonical_legacy" if args.legacy else "scored", args, protocol)
    rec.update({
        "skill_id": args.skill_id,
        "skill_path": args.skill_path,
        "source_summary": args.summary,
        "summary": entry,
        "E": score(entry, anchor_entry, objective),
        "note": args.note,
    })
    path = _record_path(args.hypothesis, "legacy" if args.legacy else "scored", args.skill_id, args.block)
    if args.out:
        path = ROOT / args.out
    _write_json(path, rec)
    print(path.relative_to(ROOT).as_posix())
    return 0


def cmd_hash(args) -> int:
    print(eval_sha256())
    if args.files:
        for rel in protected_files(load_protocol()):
            print("  " + rel)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="experiments/eval.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("canonical", help="authoritative test-split eval under protocol.yaml (canonical_eval)")
    c.add_argument("--skill", action="append", required=True, help="skill json path or baseline name (repeatable)")
    c.add_argument("--hypothesis", required=True)
    c.add_argument("--block", type=int, default=None, help="DAG block issue number")
    c.add_argument("--node", default=None, help="compute node id from .research/compute.yaml")
    c.add_argument("--with-anchor", action="store_true", help="re-evaluate the anchor in the same run")
    c.add_argument("--track", default="base", help="protocol.yaml track (frozen-model variant), default base")
    c.add_argument("--mock", action="store_true")
    c.set_defaults(func=cmd_canonical)

    x = sub.add_parser("proxy", help="fast train/val eval vs. h_best (cached per node)")
    x.add_argument("--skill", action="append", required=True)
    x.add_argument("--hypothesis", required=True)
    x.add_argument("--block", type=int, default=None)
    x.add_argument("--node", default=None)
    x.add_argument("--split", default="train")
    x.add_argument("--limit", type=int, default=None)
    x.add_argument("--benchmarks", default=None, help="comma-separated benchmark keys")
    x.add_argument("--reference", default=None, help="reference skill (default: h_best from state.json)")
    x.add_argument("--refresh-baseline", action="store_true")
    x.add_argument("--track", default="base", help="protocol.yaml track (frozen-model variant), default base")
    x.add_argument("--mock", action="store_true")
    x.set_defaults(func=cmd_proxy)

    s = sub.add_parser("score", help="score an existing summary.json (no run)")
    s.add_argument("--summary", required=True)
    s.add_argument("--skill-id", required=True)
    s.add_argument("--skill-path", default=None)
    s.add_argument("--hypothesis", required=True)
    s.add_argument("--block", type=int, default=None)
    s.add_argument("--anchor-summary", default=None)
    s.add_argument("--legacy", action="store_true", help="pre-framework result produced under the canonical protocol")
    s.add_argument("--note", default=None)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_score, node="legacy", mock=False)

    h = sub.add_parser("hash", help="print the eval SHA-256")
    h.add_argument("--files", action="store_true", help="also list the protected files")
    h.set_defaults(func=cmd_hash)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
