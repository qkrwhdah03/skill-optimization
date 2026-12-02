"""The three hard invariants, checked by board.py and by CI (``board.py check``).

1. Canonical promotion gate: (h_best, E_best, C_best) changes only through a canonical eval record produced on a
   canonical_certified node with the current eval SHA-256, approved by a cross_review from a different model family
   than the hypothesis author, and strictly improving E_best (experiments/eval.py ``improves``).
2. Anti-rabbit-hole budget: enforced at spawn time (dag.check_budget), defaults in protocol.yaml, human overrides
   in HUMAN_STEERING.md.
3. Human Card sync: a block cannot be closed unless ledger/H-xxx.md has an evidence row for it; CI validates cards.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from . import ledger
from .common import (BASE_BLOCKS, LEDGER, ROOT, compute_cfg, eval_module, front_matter, list_block_specs,
                     model_family, protocol, read_json, state, steering)
from .compute import load_nodes

REVIEWS = LEDGER / "reviews"
REQUIRED_BLOCK_KEYS = ("name", "goal", "requires", "inputs", "outputs", "exit")


def current_hash() -> str:
    return eval_module().eval_sha256()


def reviews_for(hid: str) -> list[dict]:
    out = []
    for p in sorted(REVIEWS.glob(f"{hid}-*.md")):
        meta, body = front_matter(p.read_text(encoding="utf-8"))
        meta["path"] = p.relative_to(ROOT).as_posix()
        out.append(meta)
    return out


def author_family(hid: str) -> str | None:
    p = ledger.card_path(hid)
    if not p.is_file():
        return None
    return model_family(ledger.load(p).meta.get("family") or None)


def approving_review(hid: str, record_rel: str | None, skill_id: str | None) -> tuple[dict | None, str]:
    fam = author_family(hid)
    if not fam:
        return None, f"{hid} card has no author `family` (needed to check the reviewer is a different family)"
    reasons = []
    for r in reviews_for(hid):
        rf = model_family(r.get("reviewer_family") or r.get("reviewer_agent"))
        if str(r.get("verdict", "")).lower() != "approve":
            reasons.append(f"{r['path']}: verdict {r.get('verdict')}")
            continue
        if not rf or rf == fam:
            reasons.append(f"{r['path']}: reviewer family {rf} == author family {fam}")
            continue
        target = str(r.get("target") or "")
        if target and record_rel and target not in (record_rel, skill_id):
            reasons.append(f"{r['path']}: reviews {target}, not {record_rel}")
            continue
        return r, "ok"
    return None, "; ".join(reasons) or f"no review file ledger/reviews/{hid}-*.md"


def gate(record_path: Path) -> tuple[list[str], dict]:
    """Invariant 1: problems blocking promotion of this canonical record ([] = promotable)."""
    ev = eval_module()
    proto = protocol()
    st = state()
    rec = read_json(record_path, {}) or {}
    rel = record_path.resolve().relative_to(ROOT).as_posix() if record_path.is_absolute() else record_path.as_posix()
    problems = []
    if rec.get("validity_mode") != "canonical":
        problems.append(f"validity_mode is {rec.get('validity_mode')!r}, must be 'canonical' (mock/proxy never promote)")
    h = current_hash()
    if rec.get("eval_sha256") != h:
        problems.append(f"record eval_sha256 {str(rec.get('eval_sha256'))[:12]} != current {h[:12]}")
    if st.get("eval_sha256") != h:
        problems.append(f"state.json eval_sha256 {str(st.get('eval_sha256'))[:12]} != current {h[:12]} "
                        "(protected files changed: a human must run `board.py hash --update`)")
    if rec.get("protocol") != proto.get("canonical"):
        problems.append("record protocol differs from protocol.yaml canonical section")
    nodes = {n.id: n for n in load_nodes(compute_cfg())}
    node = nodes.get(str(rec.get("node")))
    if node is None or not node.canonical_certified:
        problems.append(f"node {rec.get('node')!r} is not a canonical_certified node in compute.yaml")
    hid = rec.get("hypothesis")
    review, why = approving_review(hid, rel, rec.get("skill_id")) if hid else (None, "record has no hypothesis")
    if review is None:
        problems.append(f"no approving cross_review from a different model family: {why}")
    if "E" not in rec:
        problems.append("record has no E")
    else:
        ok, reason = ev.improves(rec["E"], st.get("E_best"), proto.get("objective") or {})
        if not ok:
            problems.append(f"does not improve E_best: {reason}")
    return problems, {"record": rec, "review": review, "record_rel": rel}


def promote(record_path: Path, ctx: dict, commit: str) -> dict:
    """Apply a passed gate to state.json (monotonic); returns the new state."""
    ev = eval_module()
    st = state()
    rec = ctx["record"]
    prev = st.get("h_best") or {}
    entry = {
        "skill_id": rec["skill_id"], "skill_path": rec.get("skill_path"), "hypothesis": rec["hypothesis"],
        "macro_acc": rec["E"]["macro_acc"], "norm_cost": rec["E"]["norm_cost"], "eval_record": ctx["record_rel"],
    }
    st["h_best"] = {k: entry[k] for k in ("skill_id", "skill_path", "hypothesis")}
    st["E_best"] = rec["E"]
    st["C_best"] = {"commit": commit, "eval_record": ctx["record_rel"], "node": rec.get("node"),
                    "run_dir": rec.get("run_dir"), "eval_sha256": rec.get("eval_sha256")}
    points = [p for p in st.get("frontier_points", []) if p.get("skill_id") != entry["skill_id"]] + [entry]
    st["frontier_points"] = points
    st["frontier"] = [p["skill_id"] for p in ev.pareto(points)]
    st.setdefault("history", []).append({
        "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "genesis": False,
        "previous": prev.get("skill_id"), **entry, "review": ctx["review"]["path"],
        "eval_sha256": rec.get("eval_sha256"),
    })
    return st


# ---- CI ----------------------------------------------------------------------------------------------------------

def check_all() -> list[str]:
    errs: list[str] = []
    proto = protocol()
    st = state()

    # Invariant 1a: protected measurement untouched.
    h = current_hash()
    if st.get("eval_sha256") != h:
        errs.append(f"[eval-hash] protected files or protocol changed: current {h[:16]} != state.json "
                    f"{str(st.get('eval_sha256'))[:16]}. Only a human may run `board.py hash --update`.")

    # Invariant 1b: frontier history is monotonic and every non-genesis promotion is fully evidenced.
    hist = st.get("history") or []
    if hist and not hist[0].get("genesis"):
        errs.append("[state] history[0] must be the genesis entry")
    for i, e in enumerate(hist):
        if e.get("genesis"):
            if i != 0:
                errs.append(f"[state] genesis entry at position {i}: only history[0] may be genesis")
            continue
        rec_path = ROOT / str(e.get("eval_record", ""))
        rec = read_json(rec_path, None)
        if rec is None:
            errs.append(f"[state] history[{i}]: eval record {e.get('eval_record')} missing")
            continue
        if rec.get("validity_mode") != "canonical":
            errs.append(f"[state] history[{i}]: record is {rec.get('validity_mode')}, not canonical")
        rv = ROOT / str(e.get("review", ""))
        if not rv.is_file():
            errs.append(f"[state] history[{i}]: review file {e.get('review')} missing")
        else:
            meta, _ = front_matter(rv.read_text(encoding="utf-8"))
            fam = author_family(rec.get("hypothesis", ""))
            rf = model_family(meta.get("reviewer_family") or meta.get("reviewer_agent"))
            if str(meta.get("verdict", "")).lower() != "approve" or not rf or rf == fam:
                errs.append(f"[state] history[{i}]: review must approve and come from a family != {fam}")
        if i > 0 and float(e.get("norm_cost", 1e9)) > float(hist[i - 1].get("norm_cost", 1e9)) - \
                float((proto.get("objective") or {}).get("min_improvement", 0)) + 1e-9:
            errs.append(f"[state] history[{i}]: norm_cost not monotonically improving")
    if hist and st.get("h_best", {}).get("skill_id") != hist[-1].get("skill_id"):
        errs.append("[state] h_best must equal the last history entry")
    if st.get("E_best") and hist and abs(float(st["E_best"]["norm_cost"]) - float(hist[-1]["norm_cost"])) > 1e-9:
        errs.append("[state] E_best.norm_cost must equal the last history entry")

    # Invariant 3: every card follows the 5-part schema.
    for card in ledger.all_cards():
        errs += [f"[card] {m}" for m in ledger.validate(card)]

    # Block library: base blocks present and well-formed; custom blocks well-formed.
    names = set()
    for spec in list_block_specs():
        names.add(spec["name"])
        missing = [k for k in REQUIRED_BLOCK_KEYS if k not in spec]
        if missing:
            errs.append(f"[block] {spec['path']}: front matter missing {missing}")
        if not isinstance(spec.get("requires", {}), dict):
            errs.append(f"[block] {spec['path']}: requires must be a mapping")
    for b in BASE_BLOCKS:
        if b not in names:
            errs.append(f"[block] base block {b} missing in .research/blocks/base/")

    # Steering and agent contract.
    try:
        steering()
    except Exception as exc:  # noqa: BLE001
        errs.append(f"[steering] HUMAN_STEERING.md yaml block does not parse: {exc}")
    if not (ROOT / "AGENTS.md").is_file():
        errs.append("[agents] AGENTS.md missing")
    claude = ROOT / "CLAUDE.md"
    if claude.is_file() and "@AGENTS.md" not in claude.read_text(encoding="utf-8"):
        errs.append("[agents] CLAUDE.md must import @AGENTS.md")
    for node in (compute_cfg().get("nodes") or []):
        if node.get("cost_tier") not in ("free_local", "shared", "cloud_paid"):
            errs.append(f"[compute] node {node.get('id')}: cost_tier must be free_local|shared|cloud_paid")
        if node.get("access") not in ("shared_pool", "owner_only"):
            errs.append(f"[compute] node {node.get('id')}: access must be shared_pool|owner_only")
    return errs
