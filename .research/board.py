#!/usr/bin/env python
"""board.py: deterministic coordinator of the autoresearch loop. Runs on a laptop CPU and spends no LLM tokens.

    python .research/board.py next                 # claim the best unblocked block for you (atomic), print its context
    python .research/board.py status               # DAG, locks, leases, preemption, frontier
    python .research/board.py run 42 -- python experiments/eval.py proxy ...   # lease best-fit GPU and run
    python .research/board.py spawn --block causal_ablation --hypothesis H-007 --depends-on 42 --goal "..."
    python .research/board.py card append H-007 --issue 42 --result "..."      # Invariant 3
    python .research/board.py done 42 --outcome good
    python .research/board.py promote experiments/H-007/evals/canonical-....json   # Invariant 1
    python .research/board.py check                # CI: all invariants
    python .research/board.py atlas                # compile the Human Research Atlas (docs/atlas/)

Environment: AUTORESEARCH_USER (default git user.name), AUTORESEARCH_AGENT (claude|codex|antigravity|...),
AUTORESEARCH_DAG=local (offline DAG in .research/.session/local_dag.json), AUTORESEARCH_REMOTE (default origin).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from boardlib import atlas, compute, ledger  # noqa: E402
from boardlib import dag as dagmod  # noqa: E402
from boardlib import invariants as inv  # noqa: E402
from boardlib.common import (ROOT, SESSION, agents_cfg, block_spec, budgets_for, compute_cfg,  # noqa: E402
                             eval_module, front_matter, list_block_specs, model_family, protocol, read_json,
                             save_state, state, steering, write_json)
from boardlib.gitrefs import (FINISHED_JOB, GitError, RefStore, identity, lease_ref, lock_ref, now, preempt_ref,
                              queue_ref)  # noqa: E402
from boardlib.runner import argv_node, check_argv, daemon_loop, is_local, queue_pump, queued_jobs, run_with_lease  # noqa: E402

OUTCOMES = ("good", "bad", "engineer", "done", "pruned", "superseded")


# ----------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------

def store() -> RefStore:
    return RefStore(ROOT, os.environ.get("AUTORESEARCH_REMOTE", "origin"))


def reachable_nodes(who: str, keep: str | None = None) -> list:
    """Nodes a job can actually start on from this machine (``keep``: a node the user named explicitly)."""
    return [n for n in nodes() if compute.reachable(n, is_local(n, who)) or n.id == keep]


def ttl(kind: str) -> float:
    t = compute_cfg().get("ttl") or {}
    minutes = {"lock": t.get("lock_min", 120), "lease": t.get("lease_min", 30), "preempt": t.get("preempt_min", 60),
               "queue": t.get("queue_min", 1440)}
    return float(minutes[kind]) * 60.0


def me() -> dict:
    return identity()


def agent_name(args) -> str:
    return getattr(args, "agent", None) or os.environ.get("AUTORESEARCH_AGENT") or _teammate().get("default_tool") \
        or "unknown"


def _teammate() -> dict:
    who = me()["owner"]
    for t in agents_cfg().get("teammates") or []:
        if who in (t.get("name"), t.get("git_name"), t.get("github")):
            return t
    return {}


def family_of(args) -> str:
    """Model family of the acting agent: --family, else AUTORESEARCH_FAMILY, else the family of the tool name."""
    return (getattr(args, "family", None) or model_family(os.environ.get("AUTORESEARCH_FAMILY"))
            or model_family(agent_name(args)) or "unknown")


def nodes() -> list[compute.Node]:
    return compute.load_nodes(compute_cfg())


def live(refs: dict, prefix: str) -> dict:
    return {r: s for r, s in refs.items() if r.startswith(prefix) and not s.expired}


def live_leases(refs: dict) -> dict[str, dict]:
    return {r[len("refs/leases/node-"):]: s.payload for r, s in live(refs, "refs/leases/").items()}


def busy_leases(refs: dict) -> dict[str, dict]:
    """Live leases that still occupy their node (a finished daemon job frees the node before the lease expires)."""
    return {n: p for n, p in live_leases(refs).items() if (p.get("job") or {}).get("status") not in FINISHED_JOB}


def queue_entries(refs: dict) -> dict[int, dict]:
    """Queued daemon jobs waiting for a busy node: ``{block: payload}``."""
    return {int(r.rsplit("-", 1)[1]): s.payload for r, s in live(refs, "refs/queue/block-").items()}


def node_backlog(refs: dict) -> dict[str, int]:
    """Jobs running or queued per node (where a new queued job would wait the least)."""
    out: dict[str, int] = {}
    for n in busy_leases(refs):
        out[n] = out.get(n, 0) + 1
    for p in queue_entries(refs).values():
        out[p.get("node")] = out.get(p.get("node"), 0) + 1
    return out


def results_branches(s: RefStore) -> dict[int, list[str]]:
    """Daemon results branches on the remote, by block (``autoresearch/results/block-N-<stamp>``). They outlive
    locks and leases, so a block whose holder vanished still shows that its job already ran (friction #24)."""
    try:
        out = s._git("ls-remote", s.remote, "refs/heads/autoresearch/results/*", check=False).stdout
    except Exception:  # noqa: BLE001
        return {}
    found: dict[int, list[str]] = {}
    for line in out.splitlines():
        ref = line.partition(chr(9))[2]
        m = re.match(r"refs/heads/(autoresearch/results/block-(\d+)-.+)$", ref)
        if m:
            found.setdefault(int(m.group(2)), []).append(m.group(1))
    return {k: sorted(v) for k, v in found.items()}


def locked_blocks(refs: dict) -> dict[int, dict]:
    return {int(r.rsplit("-", 1)[1]): s.payload for r, s in live(refs, "refs/locks/block-").items()}


def dead_hypotheses(steer: dict) -> set[str]:
    dead = {c.id for c in ledger.all_cards() if c.status in ("dead-end", "vetoed")}
    return dead | {str(v) for v in steer.get("vetoes") or [] if str(v).startswith("H-")}


def find_block(blocks: list[dagmod.Block], number: int) -> dagmod.Block:
    for b in blocks:
        if b.number == number:
            return b
    raise SystemExit(f"block #{number} not found in the DAG")


def iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def effective_priority(b: dagmod.Block, steer: dict) -> int:
    pr = steer.get("priorities") or {}
    for key in (f"#{b.number}", b.number, b.hypothesis):
        if key in pr:
            return int(pr[key])
    return b.priority


def strip_meta(body: str) -> str:
    return dagmod._META.sub("", body).strip()


def context_prompt(b: dagmod.Block, lock_until: float | None, compute_note: str) -> str:
    spec = block_spec(b.block)
    card = f"ledger/{b.hypothesis}.md"
    lines = [
        f"You are executing autoresearch block #{b.number} [{b.block}] for hypothesis {b.hypothesis}.",
        "",
        "Read ONLY these files, in this order (keep your context lean):",
        "  1. AGENTS.md",
        "  2. HUMAN_STEERING.md as pushed to main: git fetch origin main && git show origin/main:HUMAN_STEERING.md",
        f"  3. {spec['path']}",
        f"  4. {card}" + ("" if (ROOT / card).is_file() else "  (does not exist yet: create it with `board.py card new`)"),
        "",
        f"Block instance (GitHub issue #{b.number}): {b.title}",
        strip_meta(b.body),
        "",
        f"Requires: {json.dumps(b.requires)}",
        f"Compute: {compute_note}",
    ]
    if lock_until:
        lines.append(f"Your lock refs/locks/block-{b.number} expires {iso(lock_until)} "
                     f"(extend: python .research/board.py renew {b.number}).")
    lines += [
        "",
        "Finish protocol (AGENTS.md section 'Finishing a block'):",
        f"  a. python .research/board.py card append {b.hypothesis} --issue {b.number} --result \"...\" [--delta ...]",
        "  b. spawn the next blocks this hypothesis actually needs: python .research/board.py spawn ...",
        "  c. commit + push your branch (code, experiments/ records, ledger card)",
        f"  d. python .research/board.py done {b.number} --outcome <good|bad|engineer|done> --summary \"...\"",
    ]
    return "\n".join(lines)


def save_session(b: dagmod.Block, prompt: str, payload: dict) -> Path:
    SESSION.mkdir(parents=True, exist_ok=True)
    claims = read_json(SESSION / "claims.json", {}) or {}
    claims[str(b.number)] = {"block": b.block, "hypothesis": b.hypothesis, "claimed_at": now(), "payload": payload}
    write_json(SESSION / "claims.json", claims)
    p = SESSION / f"block-{b.number}.md"
    p.write_text(prompt + "\n", encoding="utf-8")
    return p


def launch(tool: str, prompt_path: Path, prompt: str, headless: bool = False) -> None:
    tools = agents_cfg().get("tools") or {}
    spec = (tools.get(tool) or {}).get("headless" if headless else "launch")
    if not spec:
        print(f"\n[board] {tool} has no {'headless ' if headless else ''}CLI launcher: do the block in its session "
              f"from {prompt_path}")
        if headless:
            input("[board] press Enter once the block is finished ... ")
        return
    argv = [a.replace("{prompt}", prompt).replace("{prompt_file}", str(prompt_path)) for a in spec]
    print(f"[board] launching {tool} ...")
    subprocess.run(argv, cwd=ROOT)


# ----------------------------------------------------------------------------------------------------------------
# commands: coordination
# ----------------------------------------------------------------------------------------------------------------

def cmd_status(args) -> int:
    steer = steering()
    try:
        refs = store().list()
    except GitError as exc:
        refs = {}
        print(f"[refs unavailable: {exc}]")
    try:
        blocks = dagmod.backend().list()
    except Exception as exc:  # noqa: BLE001
        blocks = []
        print(f"[DAG unavailable: {exc}]")
    dead = dead_hypotheses(steer)
    idx = dagmod.index(blocks)
    locks = locked_blocks(refs)
    rdy = {b.number for b in dagmod.ready(blocks, dead)}
    if args.json:
        print(json.dumps({"blocks": [b.to_dict() for b in blocks], "locks": locks, "leases": live_leases(refs),
                          "state": state(), "steering": steer}, indent=2, default=str))
        return 0
    st = state()
    hb = st.get("h_best") or {}
    eb = st.get("E_best") or {}
    print(f"h_best: {hb.get('skill_id')} ({hb.get('hypothesis')})  macro_acc={eb.get('macro_acc')}  "
          f"norm_cost={eb.get('norm_cost')}  frontier={st.get('frontier')}")
    if steer.get("paused"):
        print("!! HUMAN_STEERING.md: paused = true (board.py next will not hand out work)")
    print(f"\nDAG ({len(blocks)} blocks):")
    for b in blocks:
        if not b.is_open and not args.all:
            continue
        if b.number in locks:
            tag = f"ACTIVE  {locks[b.number].get('owner')}/{locks[b.number].get('agent')}"
        elif not b.is_open:
            tag = f"closed  {b.outcome or ''}"
        elif dagmod.pruned(b, idx, dead):
            tag = "pruned"
        elif b.number in rdy:
            tag = "ready"
        else:
            tag = "blocked by " + ",".join(f"#{d}" for d in dagmod.blocked_by(b, idx))
        gpu = f"gpu>={b.requires.get('min_vram_gb')}GB/{b.requires.get('validity_mode')}" if b.needs_gpu else "cpu"
        print(f"  #{b.number:<4} {b.block:<20} {b.hypothesis:<7} p={effective_priority(b, steer):<3} {gpu:<22} {tag}")
    print("\nLeases:")
    leases = live_leases(refs)
    for n in nodes():
        lp = leases.get(n.id)
        job = (lp or {}).get("job") or {}
        what = (f"#{lp.get('block')} by {lp.get('owner')} until {iso(lp['expires_at'])}"
                + (f" job={job.get('status')}" if job else "")) if lp else "idle"
        print(f"  {n.id:<18} {n.vram_gb:>5g} GB {n.cost_tier:<10} {n.access:<11} "
              f"{'certified' if n.canonical_certified else '':<9} {what}")
    for b_no, qp in sorted(queue_entries(refs).items(),
                           key=lambda kv: (kv[1].get("node", ""), -int(kv[1].get("priority", 50)))):
        print(f"  QUEUED #{b_no} for {qp.get('node')} by {qp.get('owner')} (priority {qp.get('priority', 50)})")
    pre = live(refs, "refs/preempt/")
    for r, s in pre.items():
        print(f"  PREEMPT {r} for #{s.payload.get('for_block')} (priority {s.payload.get('priority')})")
    stale = [r for r, s in refs.items() if s.expired]
    if stale:
        print(f"\nExpired (reclaimable): {', '.join(stale)}")
    return 0


AUTO_EVOLVE_REF = "refs/locks/auto-evolve"
EXIT_NO_WORK_YET = 3


def ineligible_reason(b: dagmod.Block, family: str) -> str | None:
    """Why an agent of ``family`` may not take block ``b`` (None = eligible).

    Blocks whose spec sets ``independent_of_author: true`` (cross_review) must be done by a model family different
    from the hypothesis author's (Invariant 1). Every other block is open to every agent."""
    spec = block_spec(b.block)
    if spec.get("independent_of_author"):
        author = _author_family_anywhere(b.hypothesis)
        if author is None:
            return (f"author family of {b.hypothesis} is unknown here (card neither in this checkout nor on a remote "
                    f"branch): fetch, or leave it to an agent that has the card")
        if author not in ("unknown", "human") and author == family:
            return f"needs a reviewer from a family other than the author's ({author})"
        # friction #80: nor a family that produced the evidence under review, while another family is left to do it
        ran = set().union(*(evidence_families(t) for t in _card_texts_anywhere(b.hypothesis)))
        others = {f for f in set((agents_cfg().get("families") or {}).values()) if f not in (author, family)}
        if family in ran and others - ran:
            return (f"{family} produced evidence rows of {b.hypothesis}; needs a reviewer from "
                    f"{'/'.join(sorted(others - ran))}")
    return None


def evidence_families(card_text: str) -> set[str]:
    """Model families of the agents that wrote evidence rows (section 3), review rows excluded."""
    fams, in_table = set(), False
    for line in card_text.splitlines():
        if line.startswith("## "):
            in_table = line.startswith("## 3.")
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")] if in_table and line.startswith("|") else []
        if len(cells) < 3 or cells[0] in ("Block", "cross_review") or set(cells[0]) <= set("-: "):
            continue
        m = re.search(r"\(([a-z]+)\)", cells[2])
        if m:
            fams.add(model_family(m.group(1)) or m.group(1))
    return fams


def _card_texts_anywhere(hid: str) -> list[str]:
    """Every copy of the card: this checkout's and each remote branch's. Rows live on whichever branch recorded
    them (h/ branch, daemon results branches with stale copies), so evidence is the union of all copies."""
    path = ledger.card_path(hid)
    local = [path.read_text(encoding="utf-8")] if path.is_file() else []
    return local + ledger.remote_card_texts(hid, ledger.ROOT)


def _author_family_anywhere(hid: str) -> str | None:
    """Author family from the card in this checkout, else from the card on any remote branch (cards live on h/
    branches until merged). Used for routing only; the promotion gate keeps its own check (Invariant 1)."""
    fam = inv.author_family(hid)
    if fam:
        return fam
    text = ledger.remote_card_text(hid, ledger.ROOT)
    if not text:
        return None
    meta, _ = front_matter(text)
    return model_family(meta.get("family") or None) or meta.get("family") or None


PLANNING_BLOCKS = ("idea_evolver", "limitation_extract")
MAX_GPU_BACKLOG = 2   # this many ready GPU blocks already waiting for a GPU: compute is the bottleneck, do not plan more


def _maybe_auto_evolve(s: RefStore, blocks: list[dagmod.Block], refs: dict, steer: dict, args,
                       gpu_backlog: int = 0) -> int | None:
    """When an agent has nothing it can claim, exactly one agent spawns an idea_evolver block, guarded by a CAS
    lock, so idle agents never plan in parallel. This covers a drained DAG and also a starved one (the only open
    blocks are held by others, blocked, or reserved for another family). It does not fire while a planning block
    is already open, or while ``MAX_GPU_BACKLOG`` ready GPU blocks wait for a GPU (then waiting is right)."""
    dead = dead_hypotheses(steer)
    idx = dagmod.index(blocks)
    if any(b.is_open and b.block in PLANNING_BLOCKS and not dagmod.pruned(b, idx, dead) for b in blocks):
        return None
    if gpu_backlog >= MAX_GPU_BACKLOG:
        return None
    guard = refs.get(AUTO_EVOLVE_REF)
    if guard is not None and not guard.expired:
        return None
    hyp = (state().get("h_best") or {}).get("hypothesis")
    if not hyp or not ledger.card_path(hyp).is_file():
        return None
    if dagmod.check_budget(hyp, "idea_evolver", [], blocks):
        return None
    ok, _ = s.acquire([(AUTO_EVOLVE_REF, s.make_payload("auto-evolve", 600, agent=agent_name(args)))],
                      current=refs, steal_expired=True)
    if not ok:
        return None
    spec = block_spec("idea_evolver")
    meta = {"block": "idea_evolver", "hypothesis": hyp, "depends_on": [],
            "requires": {**dagmod.REQ_DEFAULTS, **(spec.get("requires") or {})}, "spawned_by": None, "depth": 1,
            "author": {"human": me()["owner"], "agent": "board (auto)", "family": "human"}}
    n = dagmod.backend().create(f"[idea_evolver] {hyp}: agents idle, evolve the ledger into new hypotheses",
                                dagmod.render_body(meta, "Auto-spawned by board.py because an agent had no "
                                                         "claimable block and nobody was planning."),
                                [dagmod.LABEL, "block:idea_evolver", f"hypothesis:{hyp}"])
    print(f"[board] no claimable work: spawned #{n} [idea_evolver] (only one agent does this; others wait)")
    return n


MAX_JOBS_IN_FLIGHT = 3    # daemon jobs (running or queued) one agent may have at once; beyond, it takes CPU work


def _job_in_flight(refs: dict, block: int) -> str | None:
    """Where ``block``'s daemon job is pending: the node whose lease runs it, ``"<node> (queued)"`` if it waits in
    the node queue, else None (no job, or it finished)."""
    for node, p in live_leases(refs).items():
        job = p.get("job") or {}
        if p.get("block") == block and job.get("status") in ("queued", "running"):
            return node
    q = queue_entries(refs).get(block)
    return f"{q.get('node')} (queued)" if q else None


def _results_note(block: int, results: dict[int, list[str]]) -> str:
    rb = results.get(block) or []
    if not rb:
        return ""
    return (f"; its daemon job already ran: results branch {rb[-1]} (fetch: git fetch origin {rb[-1]} && git checkout "
            "FETCH_HEAD -- experiments runs/autoresearch .research/baselines); record it, do not rerun")


def _resume_own(args, s: RefStore, steer: dict | None = None,
                results: dict[int, list[str]] | None = None) -> tuple[dict | None, list]:
    """Agents come and go (laptops sleep, sessions end). On (re)connect, first hand back an open block this same
    agent still holds on this machine, renewing its lock, instead of starting a new one.

    A held block whose GPU job is still pending on a daemon (running or queued) is *parked*: returned in the second
    value with its lock renewed, never handed back while the job runs. Waiting on your own job wastes the agent and
    leaves compute unscheduled, so the caller gives other work meanwhile (CPU blocks, or GPU blocks queued behind
    busy nodes). Blocks whose job finished come back first, with their results branch."""
    results = results or {}
    refs = s.list()
    mine = {n: p for n, p in locked_blocks(refs).items()
            if p.get("owner") == me()["owner"] and p.get("host") == me()["host"] and p.get("agent") == agent_name(args)}
    if not mine:
        return None, []
    parked = []
    held = [b for b in dagmod.backend().list() if b.number in mine and b.is_open]
    # finished jobs first (results to record), then blocks with no job
    held.sort(key=lambda b: (b.number not in results, b.number))
    for b in held:
        s.renew(lock_ref(b.number), ttl("lock"))
        node = _job_in_flight(refs, b.number)
        if node:
            parked.append((b, node))
            continue
        payload = {**mine[b.number], "expires_at": now() + ttl("lock")}
        note = ("RESUMED: you already held this block (check your branch and the card for partial work)"
                + _results_note(b.number, results))
        prompt = context_prompt(b, payload["expires_at"], note)
        return {"block": b, "prompt": prompt, "path": save_session(b, prompt, payload), "payload": payload,
                "resumed": True}, parked
    return None, parked


def try_claim(args, s: RefStore, *, verbose: bool = True) -> tuple[dict | None, dict]:
    """One deterministic claim attempt (no LLM). Returns ``(claim, info)``; claim has block/prompt/path/payload."""
    steer = steering()
    info: dict = {"paused": bool(steer.get("paused")), "gpu_wait": [], "ineligible": [], "busy": 0, "ready": 0,
                  "parked": []}
    if info["paused"]:
        return None, info
    family = family_of(args)
    cpu_only = bool(args.cpu_only)
    results = results_branches(s)
    if not args.dry_run:
        resumed, info["parked"] = _resume_own(args, s, steer, results)
        if resumed:
            return resumed, info
        if len(info["parked"]) >= MAX_JOBS_IN_FLIGHT:
            cpu_only = True          # enough of your jobs queued on the GPUs: take CPU work meanwhile
    for attempt in range(2):
        info["gpu_wait"], info["ineligible"] = [], []
        refs = s.list()
        blocks = dagmod.backend().list()
        dead = dead_hypotheses(steer)
        vetoed = {int(str(v).lstrip("#")) for v in steer.get("vetoes") or [] if str(v).lstrip("#").isdigit()}
        locks = locked_blocks(refs)
        leases = busy_leases(refs)
        backlog = node_backlog(refs)
        who = me()["owner"]
        pinned = {int(str(x).lstrip("#")) for x in steer.get("pinned_blocks") or []}
        pinned_h = set(steer.get("pinned_hypotheses") or [])
        ready = [b for b in dagmod.ready(blocks, dead) if b.number not in vetoed]
        # a block whose daemon job is still pending (running or queued) is held by that job even when its agent's
        # lock lapsed (friction #77): handing it out would rerun the job; once the job finished, its results branch
        # sends the block first to whoever asks next (friction #24)
        in_flight = {b.number for b in ready if b.number not in locks and _job_in_flight(refs, b.number)}
        info["busy"] = len(locks) + len(in_flight)
        cands = [b for b in ready if b.number not in locks and b.number not in in_flight]
        info["ready"] = len(cands)
        if args.block_type:
            cands = [b for b in cands if b.block in args.block_type]
        canonical_waiting = any(b.needs_gpu and b.requires.get("validity_mode") == "canonical" for b in cands)
        # a block whose daemon job already ran (holder gone, friction #24) goes first: its results only need recording
        cands.sort(key=lambda b: (b.number not in results, b.number not in pinned, b.hypothesis not in pinned_h,
                                  -effective_priority(b, steer), b.number))
        for b in cands:
            if (b.needs_gpu and cpu_only) or (not b.needs_gpu and args.gpu_only):
                continue
            why = ineligible_reason(b, family)
            if why:
                info["ineligible"].append((b, why))
                continue
            note = "CPU only (no GPU lease needed)"
            if b.needs_gpu:
                m = compute.match(b.requires, reachable_nodes(who), leases, who, canonical_waiting=canonical_waiting)
                if m.action == "wait":
                    tgt = compute.queue_target(b.requires, reachable_nodes(who), who, backlog)
                    if tgt is None:
                        info["gpu_wait"].append((b, m.reason, m.hints))
                        continue
                    note = (f"queue: no idle node fits, so prepare the job now and queue it behind {tgt.id} "
                            f"({backlog.get(tgt.id, 0)} job(s) ahead, served by priority): push, then "
                            f"board.py run --detach {b.number} -- <cmd>. Its daemon starts it when the node frees; "
                            "`next` gives you other work meanwhile and hands this block back with its results")
                else:
                    note = f"{m.action}: {m.reason}. Lease it only while running: board.py run {b.number} -- <cmd>"
            note += _results_note(b.number, results)
            payload = s.make_payload("lock", ttl("lock"), block=b.number, hypothesis=b.hypothesis, blocktype=b.block,
                                     agent=agent_name(args), family=family)
            if args.dry_run:
                return {"block": b, "dry_run": True, "note": note}, info
            ok, _ = s.acquire([(lock_ref(b.number), payload)], current=refs)
            if not ok:
                if verbose:
                    print(f"[board] #{b.number} was claimed by someone else a moment ago; pivoting (0 tokens spent)")
                continue
            if info["parked"]:
                pb, pnode = info["parked"][0]
                note += (f"; meanwhile your #{pb.number} [{pb.block}] {pb.hypothesis} keeps running on {pnode}; "
                         f"`next` hands #{pb.number} back once its job finished")
            prompt = context_prompt(b, payload["expires_at"], note)
            return {"block": b, "prompt": prompt, "path": save_session(b, prompt, payload), "payload": payload}, info
        starved = attempt == 0 and not args.dry_run and not args.block_type and not args.gpu_only
        if starved:
            # untested ideas are the backlog: every open GPU experiment (waiting, claimed, queued or running) still has
            # to report before planning more pays off; plan only when fewer than MAX_GPU_BACKLOG are pending
            dead_h = dead_hypotheses(steer)
            idx_now = dagmod.index(blocks)
            backlog_now = sum(1 for b in blocks if b.is_open and b.needs_gpu and not dagmod.pruned(b, idx_now, dead_h))
            n = _maybe_auto_evolve(s, blocks, refs, steer, args, gpu_backlog=backlog_now)
            if n:
                for _ in range(SPAWN_DEP_RETRIES):          # the issue list lags behind a fresh spawn (friction #32)
                    if n in dagmod.index(dagmod.backend().list()):
                        break
                    time.sleep(SPAWN_DEP_WAIT_S)
                continue
        break
    return None, info


def _explain_no_work(info: dict, family: str) -> None:
    if info["paused"]:
        print("HUMAN_STEERING.md says paused: true. No work is handed out.")
        return
    print(f"No block for you ({family}) right now: {info['ready']} ready, {info['busy']} being worked on.")
    for b, node in info.get("parked") or []:
        print(f"  your #{b.number} [{b.block}] {b.hypothesis} is running on {node}; no CPU block to take meanwhile")
    for b, why in info["ineligible"][:5]:
        print(f"  #{b.number} [{b.block}] {b.hypothesis}: {why}; another agent will take it")
    for b, reason, hints in info["gpu_wait"][:5]:
        print(f"  #{b.number} [{b.block}] waits for GPU: {reason}")
        for h in hints:
            print(f"      - {h}")


def _print_claim(claim: dict, args) -> None:
    b = claim["block"]
    if claim.get("dry_run"):
        print(f"[dry-run] would claim #{b.number} [{b.block}] {b.hypothesis}\n  {claim['note']}")
        return
    verb = "resumed your" if claim.get("resumed") else "claimed"
    print(f"[board] {verb} #{b.number} [{b.block}] {b.hypothesis} as {me()['owner']}/{claim['payload']['agent']} "
          f"({claim['payload']['family']})\n")
    print(claim["prompt"])
    print(f"\n(prompt saved to {claim['path'].relative_to(ROOT).as_posix()})")


def wait_for_claim(args, s: RefStore, timeout: float | None) -> tuple[dict | None, dict]:
    """Poll the board (Git + Issues only, zero LLM tokens) until a block is claimed or ``timeout`` elapses."""
    deadline = None if not timeout else time.time() + timeout
    announced = None
    while True:
        try:
            claim, info = try_claim(args, s)
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:   # gh/git network blips: poll again
            if deadline is not None and time.time() >= deadline:
                raise
            print(f"[board] poll failed, retrying in {args.interval:g}s: {e}", flush=True)
            time.sleep(args.interval if deadline is None else max(0.0, min(args.interval, deadline - time.time())))
            continue
        if claim:
            return claim, info
        key = (info["paused"], info["ready"], info["busy"], len(info["ineligible"]), len(info["gpu_wait"]))
        if key != announced:
            _explain_no_work(info, family_of(args))
            print(f"[board] waiting for work (polling every {args.interval:g}s, no tokens spent) ...", flush=True)
            announced = key
        if deadline is not None and time.time() >= deadline:
            return None, info
        pause = args.interval if deadline is None else max(0.0, min(args.interval, deadline - time.time()))
        time.sleep(pause)


def cmd_next(args) -> int:
    """Exit codes: 0 claimed, 1 nothing for you now, 2 paused, 3 (--wait) timeout with nothing claimable."""
    s = store()
    if args.wait:
        claim, info = wait_for_claim(args, s, args.timeout)
        if claim is None:
            print("NO_WORK_YET: nothing claimable before the timeout. Run the same command again to keep waiting.")
            return EXIT_NO_WORK_YET
    else:
        claim, info = try_claim(args, s)
        if claim is None:
            _explain_no_work(info, family_of(args))
            return 2 if info["paused"] else 1
    _print_claim(claim, args)
    if args.launch and not claim.get("dry_run"):
        tool = args.launch if isinstance(args.launch, str) else claim["payload"]["agent"]
        launch(tool, claim["path"], claim["prompt"])
    return 0


def cmd_work(args) -> int:
    """Terminal-driven worker: wait for a block this agent may do (zero tokens), launch the agent on it with a
    fresh session (lean context), repeat. Run one `work` loop per agent; atomic claims prevent duplicate work."""
    s = store()
    tool = agent_name(args)
    done = 0
    while args.max_blocks is None or done < args.max_blocks:
        claim, _ = wait_for_claim(args, s, None)
        _print_claim(claim, args)
        b = claim["block"]
        launch(tool, claim["path"], claim["prompt"], headless=args.headless)
        still = s.list().get(lock_ref(b.number))
        open_now = any(x.number == b.number and x.is_open for x in dagmod.backend().list())
        if open_now and still is not None and still.held_by(me()):
            print(f"[board] #{b.number} is still open and locked by you (agent stopped before `done`). Resume it with "
                  f"`board.py context {b.number}` or hand it back with `board.py release {b.number}`.")
            if not args.keep_going:
                return 1
        done += 1
    return 0


def cmd_claim(args) -> int:
    s = store()
    blocks = dagmod.backend().list()
    b = find_block(blocks, args.number)
    why = ineligible_reason(b, family_of(args))
    if why:
        print(f"#{b.number} [{b.block}]: {why}. Not claimed.")
        return 2
    payload = s.make_payload("lock", ttl("lock"), block=b.number, hypothesis=b.hypothesis, blocktype=b.block,
                             agent=agent_name(args), family=family_of(args))
    ok, blockers = s.acquire([(lock_ref(b.number), payload)])
    if not ok:
        for r, st in blockers.items():
            print(f"held: {r} by {st.payload.get('owner')}@{st.payload.get('host')} until {iso(st.expires_at)}")
        return 1
    prompt = context_prompt(b, payload["expires_at"], "see `board.py match` for GPU options")
    path = save_session(b, prompt, payload)
    print(prompt + f"\n\n(prompt saved to {path.relative_to(ROOT).as_posix()})")
    return 0


def cmd_context(args) -> int:
    b = find_block(dagmod.backend().list(), args.number)
    print(context_prompt(b, None, "see `board.py match`"))
    return 0


def cmd_renew(args) -> int:
    ok = store().renew(lock_ref(args.number), ttl("lock"))
    print("renewed" if ok else "not renewed (not yours, or no lock)")
    return 0 if ok else 1


def cmd_release(args) -> int:
    refs = [lock_ref(n) for n in args.number] + [lease_ref(n) for n in (args.lease or [])]
    ok = store().release(refs, force=args.force)
    print("released" if ok else "release lost a race; re-run `board.py status`")
    return 0 if ok else 1


def _head_contains(rel: str, needle_issue: int) -> bool:
    proc = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        return False
    import re
    return re.search(rf"\|\s*#{needle_issue}\s*\|", proc.stdout) is not None


def cmd_done(args) -> int:
    blocks = dagmod.backend().list()
    b = find_block(blocks, args.number)
    rel = f"ledger/{b.hypothesis}.md"
    # Invariant 3: the evidence row must exist and be committed before the block can close.
    if not ledger.has_evidence_for(b.hypothesis, b.number):
        print(f"Invariant 3: {rel} has no evidence row for #{b.number}. Run `board.py card append "
              f"{b.hypothesis} --issue {b.number} ...` first.")
        return 2
    if not args.allow_uncommitted and not _head_contains(rel, b.number):
        print(f"Invariant 3: the evidence row for #{b.number} is not committed yet (git commit {rel}, then push).")
        return 2
    comment = f"**Outcome: {args.outcome}** (by {me()['owner']}/{agent_name(args)})\n\n{args.summary or ''}\n\n" \
              f"Card: `{rel}`"
    dagmod.backend().close(b.number, args.outcome, comment)
    try:
        store().release([lock_ref(b.number)], force=False)
    except GitError as exc:
        print(f"[warn] lock not released: {exc}")
    claims = read_json(SESSION / "claims.json", {}) or {}
    claims.pop(str(b.number), None)
    write_json(SESSION / "claims.json", claims)
    print(f"closed #{b.number} with outcome {args.outcome}; lock released")
    children = [x for x in blocks if b.number in x.depends_on and x.is_open]
    if not children and args.outcome in ("good", "engineer"):
        print("note: no open child block depends on this one. If the hypothesis should continue, spawn its next "
              "block(s) now (`board.py spawn ... --depends-on %d`)." % b.number)
    return 0


SPAWN_DEP_RETRIES = 5      # x SPAWN_DEP_WAIT_S: how long a just-spawned dependency may take to appear (friction #32)
SPAWN_DEP_WAIT_S = 3.0


def cmd_spawn(args) -> int:
    spec = block_spec(args.block)
    blocks = dagmod.backend().list()
    deps = list(args.depends_on or [])
    # GitHub's issue list lags a few seconds behind a fresh `spawn`: re-list before calling a dependency missing
    for _ in range(SPAWN_DEP_RETRIES):
        missing = [d for d in deps if d not in dagmod.index(blocks)]
        if not missing:
            break
        time.sleep(SPAWN_DEP_WAIT_S)
        blocks = dagmod.backend().list()
    missing = [d for d in deps if d not in dagmod.index(blocks)]
    if missing:
        print(f"dependency {', '.join(f'#{d}' for d in missing)} not found in the DAG (not a budget problem): check "
              "the number, or retry in a minute if you just spawned it.")
        return 2
    problems = dagmod.check_budget(args.hypothesis, args.block, deps, blocks)
    if problems and not args.human_override:
        print("Invariant 2 (anti-rabbit-hole budget) blocks this spawn:\n  - " + "\n  - ".join(problems))
        print("A human can raise the budget in HUMAN_STEERING.md `budget_overrides`.")
        return 2
    if not ledger.card_path(args.hypothesis).is_file():
        print(f"ledger/{args.hypothesis}.md does not exist; create the card first (`board.py card new`).")
        return 2
    req = {**dagmod.REQ_DEFAULTS, **(spec.get("requires") or {})}
    for key, val in (("gpu", args.gpu), ("min_vram_gb", args.min_vram_gb), ("validity_mode", args.validity_mode),
                     ("priority", args.priority), ("checkpointable", args.checkpointable)):
        if val is not None:
            req[key] = val
    idx = dagmod.index(blocks)
    meta = {"block": args.block, "hypothesis": args.hypothesis, "depends_on": deps, "requires": req,
            "spawned_by": args.spawned_by, "depth": dagmod.depth_for(deps, idx),
            "author": {"human": me()["owner"], "agent": agent_name(args), "family": family_of(args)}}
    full = f"[{args.block}] {args.hypothesis}: {args.goal}"
    title = full[:250]
    goal = f"Goal (the title is cut at 250 chars): {args.goal}" if len(full) > 250 else ""
    body = dagmod.render_body(meta, "\n\n".join(x for x in (goal, args.details or "") if x))
    labels = [dagmod.LABEL, f"block:{args.block}", f"hypothesis:{args.hypothesis}"]
    if args.dry_run:
        print(title + "\n" + body)
        return 0
    n = dagmod.backend().create(title, body, labels)
    print(f"spawned #{n} {title}")
    return 0


BOARD_CARD = "H-000"   # standing infrastructure card; board_improvement blocks attach to it


def _friction_key(raw: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    if not key:
        raise SystemExit("--key must contain letters or digits (e.g. starved-agents)")
    return key[:60]


def cmd_friction(args) -> int:
    """Report a coordination failure of the board. Same --key as an open board_improvement block: add the report to
    it as a comment (no new block, no duplicate reasoning). Otherwise spawn one board_improvement block on H-000."""
    key = _friction_key(args.key)
    tag = f"[{key}]"
    who = f"{me()['owner']}/{agent_name(args)} ({family_of(args)})"
    report = f"Friction report from {who}" + (f" while on #{args.block}" if args.block else "") + f": {args.what}"
    backend = dagmod.backend()
    for b in backend.list():
        if b.is_open and b.block == "board_improvement" and tag in b.title:
            backend.comment(b.number, report)
            print(f"[board] friction {tag} is already tracked by #{b.number}: your report was added to it")
            return 0
    if not ledger.card_path(BOARD_CARD).is_file():
        print(f"ledger/{BOARD_CARD}.md is missing; cannot file board friction")
        return 2
    blocks = backend.list()
    problems = dagmod.check_budget(BOARD_CARD, "board_improvement", [], blocks)
    if problems:
        print("Invariant 2 blocks a new board_improvement block:\n  - " + "\n  - ".join(problems))
        print("Ask a human to raise the H-000 budget in HUMAN_STEERING.md `budget_overrides`.")
        return 2
    spec = block_spec("board_improvement")
    meta = {"block": "board_improvement", "hypothesis": BOARD_CARD, "depends_on": [],
            "requires": {**dagmod.REQ_DEFAULTS, **(spec.get("requires") or {})}, "spawned_by": args.block,
            "depth": 1, "author": {"human": me()["owner"], "agent": agent_name(args), "family": family_of(args)}}
    title = f"[board_improvement] {BOARD_CARD}: {tag} {args.what}"[:250]
    n = backend.create(title, dagmod.render_body(meta, report),
                       [dagmod.LABEL, "block:board_improvement", f"hypothesis:{BOARD_CARD}"])
    print(f"[board] filed friction {tag} as #{n} [board_improvement]")
    return 0


def cmd_match(args) -> int:
    refs = store().list()
    if args.number:
        req = find_block(dagmod.backend().list(), args.number).requires
    else:
        req = {"gpu": True, "min_vram_gb": args.min_vram_gb or 0, "validity_mode": args.validity_mode or "proxy",
               "priority": args.priority or 50}
    m = compute.match(req, reachable_nodes(me()["owner"]), busy_leases(refs), me()["owner"])
    print(f"{m.action}: {m.reason}")
    for h in m.hints:
        print(f"  - {h}")
    return 0


# ----------------------------------------------------------------------------------------------------------------
# commands: compute
# ----------------------------------------------------------------------------------------------------------------

def _wait_free(s: RefStore, node_id: str, timeout: float) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = s.get(lease_ref(node_id))
        if st is None or st.expired:
            return True
        print(f"[board] waiting for {node_id} to yield (held by #{st.payload.get('block')}) ...")
        time.sleep(30)
    return False


def cmd_run(args) -> int:
    argv = list(args.cmd)
    if argv and argv[0] == "--":
        argv = argv[1:]
    if not argv:
        raise SystemExit("usage: board.py run N [--node X] -- python run.py|experiments/eval.py ...")
    named = argv_node(argv)       # the job names its node (eval.py --node X): schedule it there, nowhere else (#116)
    if named is not None:
        if args.node not in (None, named):
            raise SystemExit(f"run --node {args.node} conflicts with the job's own --node {named}")
        args.node = named
    s = store()
    blocks = dagmod.backend().list()
    b = find_block(blocks, args.number)
    refs = s.list()
    lock = refs.get(lock_ref(b.number))
    if lock is None or not lock.held_by(me()):
        print(f"you do not hold refs/locks/block-{b.number}; claim it first (`board.py claim {b.number}`)")
        return 2
    holder_agent = lock.payload.get("agent")
    if holder_agent and holder_agent != agent_name(args):
        # same human on the same machine, but another agent (e.g. Claude Code and Antigravity side by side)
        print(f"#{b.number} is held by your other agent '{holder_agent}' on this machine, not by "
              f"'{agent_name(args)}'; leave its job to it (or `board.py release {b.number}` from that agent first)")
        return 2
    who = me()["owner"]
    excluded: set[str] = set()
    attempts = 0
    while True:
        leases = busy_leases(refs)
        all_nodes = [n for n in reachable_nodes(who, keep=args.node) if n.id not in excluded]
        req = b.requires if b.needs_gpu else {**b.requires, "gpu": True}
        m = compute.match(req, all_nodes, leases, who, only=args.node)
        if m.action == "wait":
            remote = [n for n in all_nodes if not is_local(n, who)]   # this machine runs jobs, it does not queue them
            tgt = compute.queue_target(req, remote, who, node_backlog(refs), only=args.node)
            if tgt is not None and not is_local(tgt, who):
                return _queue_job(s, b, tgt, argv, lock, refs, pinned=bool(args.node))
            print(f"no node available: {m.reason}")
            for h in m.hints:
                print(f"  - {h}")
            return 3
        node = m.node
        signal_sha = None
        if m.action == "preempt":
            print(f"[board] {m.reason}: sending refs/preempt/node-{node.id}")
            s.signal(preempt_ref(node.id), s.make_payload("preempt", ttl("preempt"), for_block=b.number,
                                                          priority=b.priority, node=node.id))
            if not _wait_free(s, node.id, args.preempt_timeout):
                print("[board] the job did not yield in time; giving up (preempt signal left in place)")
                return 3
            refs = s.list()
            sig = refs.get(preempt_ref(node.id))
            signal_sha = sig.sha if sig else None
        local = is_local(node, who)
        payload = s.make_payload("lease", ttl("lease"), block=b.number, hypothesis=b.hypothesis, node=node.id,
                                 priority=b.priority, checkpointable=bool(b.requires.get("checkpointable")),
                                 agent=lock.payload.get("agent"), validity_mode=b.requires.get("validity_mode"))
        if not local:
            job = _daemon_job(b, argv, node)
            if job is None:
                return 2
            payload["job"] = job
        lock_payload = {**lock.payload, "expires_at": now() + ttl("lock")}
        items = [(lease_ref(node.id), payload), (lock_ref(b.number), lock_payload)]
        ok, blockers = s.acquire(items, current=refs)
        if ok and signal_sha:
            s.release([preempt_ref(node.id)], force=True)
        if not ok:
            attempts += 1
            if attempts >= 5:
                print("[board] could not acquire a lease after 5 attempts; try again later")
                return 3
            print(f"[board] lost the race for {node.id}; re-matching (0 GPU time wasted)")
            refs = s.list()
            continue
        print(f"[board] dual-key acquired: refs/locks/block-{b.number} + refs/leases/node-{node.id} ({m.reason})")
        if not local:
            print(f"[board] job queued for the {node.id} daemon (commit {payload['job']['commit'][:10]})")
            if args.detach:
                return 0
            while True:
                time.sleep(30)
                st = s.get(lease_ref(node.id))
                job = (st.payload.get("job") if st else None) or {}
                if job.get("status") in ("done", "failed", "preempted"):
                    print(f"[board] job {job.get('status')} rc={job.get('returncode')} results branch: "
                          f"{job.get('results_branch') or '-'}")
                    if job.get("results_branch"):
                        print(f"  git fetch origin {job['results_branch']} && git checkout FETCH_HEAD -- "
                              "experiments runs/autoresearch .research/baselines")
                    s.release([lease_ref(node.id)], force=True)
                    return 0 if job.get("status") == "done" else 1
                if st is None:
                    print("[board] lease vanished (expired?)")
                    return 1
                print(f"[board] {node.id}: job {job.get('status', 'queued')}")
        local_argv = list(argv)
        if Path(local_argv[0]).name.lower() in ("python", "python3", "python.exe", "py"):
            local_argv[0] = sys.executable  # same environment as board.py (the project venv)
        res = run_with_lease(s, node_id=node.id, block=b.number, argv=local_argv, cwd=ROOT, lease_ttl=ttl("lease"),
                             lock_ttl=ttl("lock"), renew_lock=True)
        s.release([lease_ref(node.id)], force=True)
        print(f"[board] job finished rc={res.returncode} in {res.seconds / 60:.1f} min; lease on {node.id} released")
        if res.preempted:
            print("[board] the job was preempted at a round boundary (outputs so far are saved in its run dir).")
            if args.migrate:
                excluded.add(node.id)
                refs = s.list()
                print("[board] migrating: re-matching on another node ...")
                continue
        return res.returncode


def _daemon_job(b: dagmod.Block, argv: list[str], node: compute.Node) -> dict | None:
    """The job a remote node's daemon runs: your pushed HEAD + argv. None (with a message) if HEAD is unpushed."""
    check_argv(argv)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    pushed = subprocess.run(["git", "branch", "-r", "--contains", head], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    if not pushed:
        print(f"{node.id} is a remote {node.access} node: push your branch first (HEAD {head[:10]} is not on "
              "the remote) so its daemon can check it out.")
        return None
    return {"commit": head, "branch": branch, "argv": argv, "block": b.number, "hypothesis": b.hypothesis,
            "status": "queued", "submitted_at": now()}


def _queue_job(s: RefStore, b: dagmod.Block, node: compute.Node, argv: list[str], lock, refs: dict,
               pinned: bool = False) -> int:
    """No idle node: put the job in ``refs/queue/block-N`` for ``node``'s daemon, which starts it (highest priority
    first) as soon as the node frees. The agent goes on with other work; ``next`` hands the block back after."""
    job = _daemon_job(b, argv, node)
    if job is None:
        return 2
    ahead = node_backlog(refs).get(node.id, 0)
    payload = s.make_payload("queue", ttl("queue"), block=b.number, hypothesis=b.hypothesis, node=node.id,
                             priority=b.priority, checkpointable=bool(b.requires.get("checkpointable")),
                             agent=lock.payload.get("agent"), validity_mode=b.requires.get("validity_mode"), job=job,
                             pinned=pinned)   # `run --node X`: only X's daemon may take it (no stand-in, #114)
    lock_payload = {**lock.payload, "expires_at": now() + ttl("lock")}
    ok, blockers = s.acquire([(queue_ref(b.number), payload), (lock_ref(b.number), lock_payload)], current=refs)
    if not ok:
        print(f"[board] could not queue #{b.number}: {', '.join(blockers) or 'lost a race'}; try again")
        return 3
    print(f"[board] no idle node: #{b.number} queued for the {node.id} daemon behind {ahead} job(s) "
          f"(priority {b.priority}, commit {job['commit'][:10]}). Go on with `board.py next`; it hands #{b.number} "
          "back once the job finished, with its results branch.")
    return 0


def cmd_daemon(args) -> int:
    known = {n.id for n in nodes()}
    for nid in args.node:
        if nid not in known:
            raise SystemExit(f"unknown node {nid}")
    if args.promote_only:
        queue_pump(store(), args.node, ttl("lease"), interval=args.interval, once=args.once,
                   adopt={nid: compute.stand_in_for(nodes(), nid) for nid in args.node})
        return 0
    if len(args.node) != 1:
        raise SystemExit("a daemon serves one node (several --node only with --promote-only)")
    daemon_loop(store(), args.node[0], ttl("lease"), interval=args.interval, once=args.once,
                adopt=compute.stand_in_for(nodes(), args.node[0]))
    return 0


def cmd_preempt(args) -> int:
    s = store()
    ok = s.signal(preempt_ref(args.node), s.make_payload("preempt", ttl("preempt"), for_block=args.for_block,
                                                         priority=args.priority, node=args.node))
    print("preemption signal set" if ok else "could not set the signal")
    return 0 if ok else 1


def cmd_unlease(args) -> int:
    ok = store().release([lease_ref(args.node)], force=args.force)
    print("lease released" if ok else "lost race")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------------
# commands: ledger, reviews, frontier
# ----------------------------------------------------------------------------------------------------------------

def cmd_card_new(args) -> int:
    sims = ledger.similar_cards(args.title, args.concept)
    if sims and not args.force:
        print("Possible duplicate of existing hypotheses (semantic check vs ledger/):")
        for hid, j in sims:
            print(f"  {hid}  similarity {j}  ({ledger.load(ledger.card_path(hid)).meta.get('title')})")
        print("Read those cards first. If this really is new, re-run with --force and say how it differs.")
        return 2
    # ids must not collide with cards that so far live only on other agents' h/ branches (ledger.next_id)
    subprocess.run(["git", "fetch", "-q", "--prune", os.environ.get("AUTORESEARCH_REMOTE", "origin")], cwd=ROOT,
                   capture_output=True, timeout=120)
    path = ledger.new_card(args.title, args.concept, math=args.math or "", parents=args.parents or [],
                           author=me()["owner"], family=family_of(args), status="proposed")
    print(path.relative_to(ROOT).as_posix())
    return 0


def cmd_card_append(args) -> int:
    block_name = args.block
    if not block_name and str(args.issue).isdigit():
        try:
            block_name = find_block(dagmod.backend().list(), int(args.issue)).block
        except (SystemExit, Exception):  # noqa: BLE001
            block_name = "?"
    path = ledger.append_evidence(args.hypothesis, block=block_name or "?", issue=args.issue,
                                  agent=f"{agent_name(args)} ({family_of(args)})", node=args.node or "cpu",
                                  validity=args.validity or "-", result=args.result, delta=args.delta or "",
                                  artifacts=args.artifacts or "")
    print(f"appended evidence for #{args.issue} to {path.relative_to(ROOT).as_posix()}")
    return 0


def cmd_card_status(args) -> int:
    ledger.set_status(args.hypothesis, args.status)
    print(f"{args.hypothesis}: status {args.status}")
    return 0


def cmd_review_new(args) -> int:
    fam = family_of(args)
    author = inv.author_family(args.hypothesis)
    if author and fam == author:
        print(f"cross_review must come from a different model family than the author ({author}); you are {fam}.")
        return 2
    path = inv.REVIEWS / f"{args.hypothesis}-r{args.issue}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"hypothesis": args.hypothesis, "review_block": args.issue, "target": args.target or "",
            "reviewer_agent": agent_name(args), "reviewer_family": fam, "author_family": author,
            "verdict": args.verdict, "date": datetime.now().date().isoformat()}
    import yaml
    body = ("## Math\n\n_Is the delta formula in the card correct and does the code implement it?_\n\n"
            "## Code alignment\n\n## Confounders & leakage\n\n_Test split untouched during search? Same protocol?_\n\n"
            "## Human Card quality\n\n## Required changes\n\n")
    path.write_text("---\n" + yaml.safe_dump(meta, sort_keys=False) + "---\n\n" + body, encoding="utf-8",
                    newline="\n")
    print(path.relative_to(ROOT).as_posix())
    return 0


def cmd_promote(args) -> int:
    rec = Path(args.record)
    rec = rec if rec.is_absolute() else ROOT / rec
    problems, ctx = inv.gate(rec)
    if problems:
        print("Invariant 1 (canonical promotion gate) FAILED:\n  - " + "\n  - ".join(problems))
        return 2
    if args.dry_run:
        print("gate passed (dry run, nothing written)")
        return 0
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    prev = (state().get("h_best") or {}).get("hypothesis")
    new_state = inv.promote(rec, ctx, commit)
    save_state(new_state)
    ledger.set_status(ctx["record"]["hypothesis"], "promoted")
    if prev and prev != ctx["record"]["hypothesis"] and ledger.card_path(prev).is_file():
        ledger.set_status(prev, "superseded")
    print(f"promoted {ctx['record']['skill_id']} ({ctx['record']['hypothesis']}): "
          f"norm_cost {ctx['record']['E']['norm_cost']}. Commit .research/state.json and the cards.")
    return 0


def cmd_hash(args) -> int:
    h = inv.current_hash()
    st = state()
    print(f"current : {h}\nstate   : {st.get('eval_sha256')}")
    if args.files:
        for rel in eval_module().protected_files(protocol()):
            print("  " + rel)
    if args.update:
        if not args.reason:
            raise SystemExit("--update needs --reason (humans only; agents must never run this)")
        st.setdefault("eval_hash_log", []).append({"at": datetime.now(timezone.utc).isoformat(), "old":
                                                   st.get("eval_sha256"), "new": h, "by": me()["owner"],
                                                   "reason": args.reason})
        st["eval_sha256"] = h
        save_state(st)
        print("state.json eval_sha256 updated")
    return 0 if h == state().get("eval_sha256") else 1


def cmd_check(args) -> int:
    errs = inv.check_all()
    for e in errs:
        print(e)
    print(f"{len(errs)} problem(s)" if errs else "all invariants hold")
    return 1 if errs else 0


def cmd_atlas(args) -> int:
    blocks = refs = None
    if not args.offline:
        try:
            blocks = dagmod.backend().list()
        except Exception as exc:  # noqa: BLE001
            print(f"[atlas] DAG unavailable: {exc}")
        try:
            refs = store().list()
        except GitError as exc:
            print(f"[atlas] refs unavailable: {exc}")
    out = Path(args.out) if args.out else atlas.ATLAS
    written = atlas.build(blocks, refs, out if out.is_absolute() else ROOT / out)
    print(f"wrote {len(written)} files under {(out if out.is_absolute() else ROOT / out).relative_to(ROOT).as_posix()}")
    return 0


def cmd_seed(args) -> int:
    import yaml
    path = ROOT / args.file
    seed = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    be = dagmod.backend()
    existing = {b.title: b.number for b in be.list()}
    keymap: dict[str, int] = {}
    for item in seed.get("blocks") or []:
        spec = block_spec(item["block"])
        title = f"[{item['block']}] {item['hypothesis']}: {item['goal']}"[:250]
        if title in existing:
            keymap[item["key"]] = existing[title]
            print(f"exists #{existing[title]} {title}")
            continue
        deps = [keymap[k] if isinstance(k, str) else int(k) for k in item.get("depends_on") or []]
        blocks = be.list()
        meta = {"block": item["block"], "hypothesis": item["hypothesis"], "depends_on": deps,
                "requires": {**dagmod.REQ_DEFAULTS, **(spec.get("requires") or {}), **(item.get("requires") or {})},
                "spawned_by": None, "depth": dagmod.depth_for(deps, dagmod.index(blocks)),
                "author": {"human": me()["owner"], "agent": "seed", "family": "human"}}
        if args.dry_run:
            print(f"[dry-run] {title}  deps={deps}")
            keymap[item["key"]] = -len(keymap) - 1
            continue
        n = be.create(title, dagmod.render_body(meta, item.get("details", "")),
                      [dagmod.LABEL, f"block:{item['block']}", f"hypothesis:{item['hypothesis']}"])
        keymap[item["key"]] = n
        print(f"created #{n} {title}")
    return 0


def cmd_init(args) -> int:
    be = dagmod.backend()
    labels = [dagmod.LABEL] + [f"block:{s['name']}" for s in list_block_specs()] + \
             [f"outcome:{o}" for o in OUTCOMES] + [f"hypothesis:{c.id}" for c in ledger.all_cards()]
    be.ensure_labels(labels)
    print(f"ensured {len(labels)} labels")
    return cmd_doctor(args)


def cmd_doctor(args) -> int:
    ok = True
    s = store()
    print(f"identity: {me()}  agent: {agent_name(args)} ({family_of(args)})")
    try:
        s.list()
        print("remote refs: reachable")
        probe = f"refs/locks/probe-{me()['owner'].replace(' ', '_')}-{int(time.time())}"
        created, _ = s.acquire([(probe, s.make_payload("probe", 60))])
        again, _ = s.acquire([(probe, {**s.make_payload("probe", 60), "owner": "someone-else", "host": "x"})],
                             current={}, steal_expired=False)
        s.release([probe], force=True)
        print(f"CAS create: {'ok' if created else 'FAILED'}; CAS conflict detected: {'ok' if not again else 'FAILED'}")
        ok &= created and not again
    except GitError as exc:
        print(f"remote refs: FAILED ({exc})")
        ok = False
    if os.environ.get("AUTORESEARCH_DAG", "github") != "local":
        try:
            n = len(dagmod.backend().list())
            print(f"GitHub Issues DAG: ok ({n} blocks)")
        except Exception as exc:  # noqa: BLE001
            print(f"GitHub Issues DAG: FAILED ({exc}); run `gh auth login`")
            ok = False
    h = inv.current_hash()
    print(f"eval hash: {'ok' if h == state().get('eval_sha256') else 'MISMATCH'}")
    print(f"budgets default: {budgets_for('H-000')}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="board.py", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--agent", default=None, help="agent tool you are driving (claude|codex|antigravity|...)")
    p.add_argument("--family", default=None, help="model family (anthropic|openai|google|...); default from agents.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, func, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(func=func)
        return sp

    sp = add("status", cmd_status, "DAG, locks, leases, preemption, frontier")
    sp.add_argument("--all", action="store_true", help="include closed blocks")
    sp.add_argument("--json", action="store_true")

    sp = add("next", cmd_next, "claim the best unblocked block you can run now")
    sp.add_argument("--cpu-only", action="store_true")
    sp.add_argument("--gpu-only", action="store_true")
    sp.add_argument("--block-type", action="append", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--launch", nargs="?", const=True, default=None, help="launch the agent CLI with the prompt")
    sp.add_argument("--wait", action="store_true", help="block (zero tokens) until a block is claimable")
    sp.add_argument("--timeout", type=float, default=None, help="--wait: give up after N s (exit code 3)")
    sp.add_argument("--interval", type=float, default=60, help="--wait: seconds between polls")

    sp = add("work", cmd_work, "loop: wait for a block (zero tokens), launch the agent, repeat")
    sp.add_argument("--cpu-only", action="store_true")
    sp.add_argument("--gpu-only", action="store_true")
    sp.add_argument("--block-type", action="append", default=None)
    sp.add_argument("--interval", type=float, default=60)
    sp.add_argument("--headless", action="store_true", help="use the tool's `headless` launcher (agents.yaml)")
    sp.add_argument("--max-blocks", type=int, default=None)
    sp.add_argument("--keep-going", action="store_true", help="continue even if a block was left open")
    sp.set_defaults(dry_run=False, wait=True, timeout=None, launch=None)

    sp = add("claim", cmd_claim, "claim a specific block")
    sp.add_argument("number", type=int)
    sp = add("context", cmd_context, "print a block's context prompt")
    sp.add_argument("number", type=int)
    sp = add("renew", cmd_renew, "extend your block lock")
    sp.add_argument("number", type=int)
    sp = add("release", cmd_release, "release block lock(s) without closing")
    sp.add_argument("number", type=int, nargs="*", default=[])
    sp.add_argument("--lease", action="append", help="also release refs/leases/node-<id>")
    sp.add_argument("--force", action="store_true")

    sp = add("done", cmd_done, "close a block (requires its committed ledger evidence row)")
    sp.add_argument("number", type=int)
    sp.add_argument("--outcome", required=True, choices=OUTCOMES)
    sp.add_argument("--summary", default="")
    sp.add_argument("--allow-uncommitted", action="store_true")

    sp = add("spawn", cmd_spawn, "add a block instance to the DAG (budget-checked)")
    sp.add_argument("--block", required=True)
    sp.add_argument("--hypothesis", required=True)
    sp.add_argument("--goal", required=True)
    sp.add_argument("--details", default="")
    sp.add_argument("--depends-on", type=int, action="append", default=[])
    sp.add_argument("--spawned-by", type=int, default=None)
    sp.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=None)
    sp.add_argument("--min-vram-gb", type=float, default=None)
    sp.add_argument("--validity-mode", choices=["none", "proxy", "canonical"], default=None)
    sp.add_argument("--priority", type=int, default=None)
    sp.add_argument("--checkpointable", action=argparse.BooleanOptionalAction, default=None)
    sp.add_argument("--human-override", action="store_true", help=argparse.SUPPRESS)
    sp.add_argument("--dry-run", action="store_true")

    sp = add("match", cmd_match, "show which node the matcher would pick")
    sp.add_argument("number", type=int, nargs="?")
    sp.add_argument("--min-vram-gb", type=float)
    sp.add_argument("--validity-mode")
    sp.add_argument("--priority", type=int)

    sp = add("run", cmd_run, "lease a GPU (dual-key with the block lock) and run a job")
    sp.add_argument("number", type=int)
    sp.add_argument("--node", default=None)
    sp.add_argument("--detach", action="store_true", help="remote nodes: queue and return")
    sp.add_argument("--migrate", action="store_true", help="if preempted, re-run on another node")
    sp.add_argument("--preempt-timeout", type=float, default=3600)
    sp.add_argument("cmd", nargs=argparse.REMAINDER)

    sp = add("daemon", cmd_daemon, "pull daemon for a shared_pool node")
    sp.add_argument("--node", required=True, action="append", help="node id (repeat with --promote-only)")
    sp.add_argument("--interval", type=float, default=30)
    sp.add_argument("--once", action="store_true")
    sp.add_argument("--promote-only", action="store_true",
                    help="only move queued jobs onto free node leases (runs anywhere; the node's daemon, even an "
                         "older one, then runs them). Lets the queue work without restarting a busy daemon")

    sp = add("preempt", cmd_preempt, "send a soft preemption signal to a node")
    sp.add_argument("--node", required=True)
    sp.add_argument("--for-block", type=int, required=True)
    sp.add_argument("--priority", type=int, default=100)
    sp = add("unlease", cmd_unlease, "release a GPU lease")
    sp.add_argument("--node", required=True)
    sp.add_argument("--force", action="store_true")

    sp = add("friction", cmd_friction, "report a coordination failure of the board (deduplicated by --key)")
    sp.add_argument("--key", required=True, help="short slug naming the problem, e.g. starved-agents")
    sp.add_argument("--what", required=True, help="what happened, with numbers (block, minutes idle, ...)")
    sp.add_argument("--block", type=int, default=None, help="the block you were on when it happened")
    card = sub.add_parser("card", help="Human Cards (ledger/)").add_subparsers(dest="card_cmd", required=True)
    sp = card.add_parser("new", help="new hypothesis card (semantic duplicate check)")
    sp.set_defaults(func=cmd_card_new)
    sp.add_argument("--title", required=True)
    sp.add_argument("--concept", required=True, help="2 plain-English sentences")
    sp.add_argument("--math", default="")
    sp.add_argument("--parents", nargs="*")
    sp.add_argument("--force", action="store_true")
    sp = card.add_parser("append", help="append an evidence row (Invariant 3)")
    sp.set_defaults(func=cmd_card_append)
    sp.add_argument("hypothesis")
    sp.add_argument("--issue", required=True)
    sp.add_argument("--result", required=True)
    sp.add_argument("--block", default=None)
    sp.add_argument("--node", default=None)
    sp.add_argument("--validity", default=None, help="proxy | canonical | none | mock")
    sp.add_argument("--delta", default=None)
    sp.add_argument("--artifacts", default=None)
    sp = card.add_parser("status", help="set a card status")
    sp.set_defaults(func=cmd_card_status)
    sp.add_argument("hypothesis")
    sp.add_argument("status", choices=ledger.STATUSES)

    rv = sub.add_parser("review", help="cross_review files").add_subparsers(dest="review_cmd", required=True)
    sp = rv.add_parser("new", help="create ledger/reviews/H-xxx-r<issue>.md (family-checked)")
    sp.set_defaults(func=cmd_review_new)
    sp.add_argument("hypothesis")
    sp.add_argument("--issue", type=int, required=True)
    sp.add_argument("--verdict", choices=["approve", "request_changes", "reject"], required=True)
    sp.add_argument("--target", default=None, help="eval record path being approved")

    sp = add("promote", cmd_promote, "Invariant 1 gate, then update (h_best, E_best, C_best)")
    sp.add_argument("record")
    sp.add_argument("--dry-run", action="store_true")
    sp = add("hash", cmd_hash, "show / (humans) update the eval SHA-256")
    sp.add_argument("--update", action="store_true")
    sp.add_argument("--reason", default=None)
    sp.add_argument("--files", action="store_true")
    add("check", cmd_check, "check all invariants (CI)")
    sp = add("atlas", cmd_atlas, "compile the Human Research Atlas into docs/atlas/")
    sp.add_argument("--out", default=None)
    sp.add_argument("--offline", action="store_true")
    sp = add("seed", cmd_seed, "create DAG issues from a seed file")
    sp.add_argument("--file", default=".research/seed_dag.yaml")
    sp.add_argument("--dry-run", action="store_true")
    add("init", cmd_init, "create GitHub labels, then run doctor")
    add("doctor", cmd_doctor, "check remote refs CAS, gh auth, eval hash")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
