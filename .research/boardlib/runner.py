"""Running GPU jobs under a lease: local execution, and the stateless pull daemon of shared_pool nodes.

While a job runs, the lease (and the block lock) are renewed every ttl/3, and ``refs/preempt/node-<id>`` is polled.
When a higher-priority block asks this node to yield, the runner creates the file named by
``AUTORESEARCH_PREEMPT_FILE``; ``run.py`` (thoughtform/cli.py) checks it after every saved round and stops cleanly
with ``stop_reason: preempted``. The runner then releases the lease so the canonical job can take the node.

Remote jobs (``board.py run`` on a node that is not this machine): the job spec rides inside the lease payload
(``job: {commit, argv, block, hypothesis, status: queued}``). The node's daemon checks out that commit in a
throw-away worktree, runs it, pushes ``runs/autoresearch`` + new ``experiments/`` records to
``autoresearch/results/block-<N>-<stamp>`` and marks the job done in the payload. Only ``python run.py ...`` and
``python experiments/eval.py ...`` and ``python experiments/H-xxx/<name>.py ...`` (research scripts of a hypothesis)
are ever executed by a daemon.
"""
from __future__ import annotations

import os
import shutil
import socket
import re
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .common import ROOT, SESSION
from .gitrefs import Change, GitError, RefStore, git_timeout, identity, lease_is_free, lease_ref, lock_ref, now, preempt_ref

ALLOWED_SCRIPTS = ("run.py", "experiments/eval.py")
# Research scripts of a hypothesis (mutable research code, AGENTS.md): experiments/H-xxx/<name>.py, nothing deeper.
RESEARCH_SCRIPT_RE = re.compile(r"^experiments/H-\d{3}/[a-z][a-z0-9_]*\.py$")
POLL_S = 5.0
PREEMPT_POLL_S = 20.0


@dataclass
class JobResult:
    returncode: int
    preempted: bool
    seconds: float


def is_local(node, user: str) -> bool:
    """This machine *is* the node if ``AUTORESEARCH_NODE`` names it (ephemeral hosts such as Colab) or if the host
    name is listed in ``hosts``. Otherwise jobs for it are queued for its daemon (``board.py daemon --node <id>``)."""
    if os.environ.get("AUTORESEARCH_NODE") == node.id:
        return True
    return socket.gethostname() in (node.hosts or [])


def check_argv(argv: list[str]) -> list[str]:
    """Whitelist for daemon-executed jobs: run.py, experiments/eval.py, or experiments/H-xxx/<name>.py."""
    if len(argv) < 2 or Path(argv[0]).name.lower() not in ("python", "python3", "python.exe", "py"):
        raise ValueError("job must start with `python <script>`")
    script = Path(argv[1]).as_posix()
    if script not in ALLOWED_SCRIPTS and not RESEARCH_SCRIPT_RE.match(script):
        raise ValueError(f"job script must be one of {ALLOWED_SCRIPTS} or experiments/H-xxx/<name>.py, got {script}")
    return [sys.executable, script, *argv[2:]]


def update_if(store: RefStore, ref: str, keep, **fields) -> bool:
    """CAS-update ``ref`` only while ``keep(payload)`` holds for the lease as read (friction #115, review #118: an
    owner-agnostic update by node ref alone could extend or overwrite a replacement job's lease)."""
    st = store.get(ref)
    if st is None or not keep(st.payload):
        return False
    return store.apply([Change(ref, {**st.payload, **fields}, st.sha)])


def run_with_lease(store: RefStore, *, node_id: str, block: int, argv: list[str], cwd: Path, lease_ttl: float,
                   lock_ttl: float | None, renew_lock: bool, owner_agnostic: bool = False,
                   log=print, run_id: str | None = None) -> JobResult:
    """Run ``argv`` while renewing the lease (and the block lock) and watching for preemption."""
    SESSION.mkdir(parents=True, exist_ok=True)
    flag = SESSION / f"preempt-{node_id}-b{block}"
    flag.unlink(missing_ok=True)
    env = dict(os.environ, AUTORESEARCH_PREEMPT_FILE=str(flag), AUTORESEARCH_NODE=node_id,
               AUTORESEARCH_BLOCK=str(block), PYTHONIOENCODING="utf-8")
    started = time.time()
    proc = subprocess.Popen(argv, cwd=cwd, env=env)
    last_renew, last_preempt, preempted = time.time(), 0.0, False
    try:
        while proc.poll() is None:
            time.sleep(POLL_S)
            t = time.time()
            if t - last_renew >= lease_ttl / 3:
                # a transient git/GitHub failure must not kill a running job (friction #83): warn, retry next poll
                try:
                    ok = (update_if(store, lease_ref(node_id), lambda p: (p.get("job") or {}).get("run_id") == run_id
                                    if run_id else (int(p.get("block", -1)) == int(block)
                                                    and (p.get("job") or {}).get("status") == "running"),
                                    expires_at=now() + lease_ttl, renewed_at=now())
                          if owner_agnostic else store.renew(lease_ref(node_id), lease_ttl))
                    if renew_lock and lock_ttl:
                        store.renew(lock_ref(block), lock_ttl)
                except (GitError, RuntimeError, OSError) as exc:
                    log(f"[board] WARNING: lease renewal on {node_id} failed ({exc}); retrying, job keeps running")
                else:
                    if not ok:
                        log(f"[board] WARNING: could not renew lease on {node_id}")
                    last_renew = t
            if not preempted and t - last_preempt >= PREEMPT_POLL_S:
                last_preempt = t
                try:
                    sig = store.get(preempt_ref(node_id))
                except (GitError, RuntimeError, OSError) as exc:
                    log(f"[board] WARNING: preemption check on {node_id} failed ({exc}); retrying, job keeps running")
                    sig = None
                if sig is not None and int(sig.payload.get("for_block", -1)) != int(block) and not sig.expired:
                    preempted = True
                    flag.write_text(str(sig.payload), encoding="utf-8")
                    log(f"[board] preemption requested by block #{sig.payload.get('for_block')} "
                        f"(priority {sig.payload.get('priority')}): job will stop at the next round boundary")
    except BaseException:
        # never leave an orphaned job behind (its worktree is removed next): stop it, then propagate
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise
    finally:
        flag.unlink(missing_ok=True)
    return JobResult(proc.returncode, preempted, time.time() - started)


# ---------------------------------------------------------------------------------------------------------------
# Daemon (shared_pool nodes)
# ---------------------------------------------------------------------------------------------------------------

def _git(*args: str, cwd: Path = ROOT, check: bool = True) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=git_timeout(args))
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"git {' '.join(args)} timed out after {git_timeout(args):g}s") from None
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def git_retry_window() -> float:
    """Seconds during which the daemon keeps retrying a failed network git command (AUTORESEARCH_GIT_RETRY_WINDOW)."""
    return float(os.environ.get("AUTORESEARCH_GIT_RETRY_WINDOW", 900))


def _git_retry(*args: str, cwd: Path = ROOT, window: float | None = None, wait: float = 60.0, log=print) -> str:
    """Network git, retried every ``wait`` s until ``window`` s have elapsed since the first attempt.

    Guarantee: an outage shorter than ``window - wait`` (default 900 - 60 = 840 s, i.e. > 5 min with margin) never
    fails the job fetch nor the results push, whether git errors out at once or hangs until its own timeout
    (each attempt is bounded by ``git_timeout``). Past the window the last error propagates; for a results push the
    committed local branch ``autoresearch/results/block-N-*`` stays in the daemon checkout, and the log says how to
    publish it (``git push <remote> <branch>``)."""
    window = git_retry_window() if window is None else window
    start, attempt = time.monotonic(), 0
    while True:
        attempt += 1
        try:
            return _git(*args, cwd=cwd)
        except RuntimeError as exc:
            if time.monotonic() - start + wait > window:
                raise
            log(f"[daemon] {exc}; retry {attempt} in {wait:g}s (gives up {window:g}s after the first attempt)")
            time.sleep(wait)


def execute_job(store: RefStore, node_id: str, job: dict, lease_ttl: float, log=print) -> dict:
    """Run one queued job from a lease payload in a detached worktree; returns the status fields."""
    argv = check_argv(list(job["argv"]))
    commit = str(job["commit"])
    block = int(job["block"])
    _git_retry("fetch", "--quiet", store.remote, str(job.get("branch") or commit), log=log)
    work = Path(tempfile.mkdtemp(prefix=f"autoresearch-b{block}-"))
    shutil.rmtree(work)
    _git("worktree", "add", "--detach", str(work), commit)
    try:
        venv_hint = os.environ.get("AUTORESEARCH_PYTHON")
        if venv_hint:
            argv[0] = venv_hint
        log(f"[daemon] #{block} on {node_id}: {' '.join(argv)} @ {commit[:10]}")
        res = run_with_lease(store, node_id=node_id, block=block, argv=argv, cwd=work, lease_ttl=lease_ttl,
                             lock_ttl=None, renew_lock=False, owner_agnostic=True, log=log, run_id=job.get("run_id"))
        branch = f"autoresearch/results/block-{block}-{time.strftime('%Y%m%d-%H%M%S')}"
        _git("checkout", "--quiet", "-b", branch, cwd=work)
        paths = [p for p in ("runs/autoresearch", "experiments", ".research/baselines") if (work / p).exists()]
        if paths:
            _git("add", "-f", *paths, cwd=work)
        if _git("status", "--porcelain", cwd=work, check=False):
            _git("-c", f"user.name=autoresearch-daemon-{node_id}", "-c", "user.email=daemon@autoresearch.invalid",
                 "commit", "--quiet", "-m", f"[daemon {node_id}] results of block #{block}", cwd=work)
            try:
                _git_retry("push", "--quiet", store.remote, f"HEAD:refs/heads/{branch}", cwd=work, log=log)
            except RuntimeError:
                log(f"[daemon] results of #{block} committed locally but not pushed; publish them with: "
                    f"git -C {ROOT} push {store.remote} {branch}")
                raise
        else:
            branch = ""
        status = "preempted" if res.preempted else ("done" if res.returncode == 0 else "failed")
        return {"status": status, "returncode": res.returncode, "results_branch": branch,
                "seconds": round(res.seconds, 1), "finished_at": now()}
    finally:
        _git("worktree", "remove", "--force", str(work), check=False)


def _is_node_flag(key: str) -> bool:
    """argparse accepts unambiguous prefixes: ``--nod`` is eval.py's ``--node``; ``--no`` is ambiguous there (``--note``)
    and is rejected by argparse, so it is not a node flag (review #116 re-check)."""
    return len(key) >= 5 and "--node".startswith(key)


def argv_node(argv) -> str | None:
    """The node a job names itself (``--node X``, ``--node=X`` or an abbreviation, e.g. eval.py's record/baseline
    node), or None. Like argparse, the last occurrence wins (review #116)."""
    argv = [str(a) for a in (argv or [])]
    found = None
    for i, a in enumerate(argv):
        key, eq, val = a.partition("=")
        if _is_node_flag(key):
            if eq:
                found = val
            elif i + 1 < len(argv):
                found = argv[i + 1]
    return found


def pinned_argv(argv) -> bool:
    """A job that names its node itself must run there: a stand-in would leave the record naming another node than
    the lease (review #111)."""
    return argv_node(argv) is not None or any(_is_node_flag(str(a).partition("=")[0]) for a in (argv or []))


def queued_jobs(store: RefStore, node_id: str | None = None, adopt: frozenset = frozenset()) -> list:
    """Live queue entries (``refs/queue/block-N``), optionally for one node, in service order:
    highest priority first, then first submitted. ``adopt``: other nodes whose entries ``node_id`` may also take
    (``compute.stand_in_for``), except jobs pinned to their node by ``--node`` in their argv."""
    def mine(p: dict) -> bool:
        if node_id is None or p.get("node") == node_id:
            return True
        # only entries that say pinned=False are movable: entries queued by an older board carry no flag and may
        # have been queued with `run --node X` (review #116)
        return p.get("node") in adopt and p.get("pinned") is False and not pinned_argv((p.get("job") or {}).get("argv"))
    entries = [st for st in store.list("refs/queue/").values() if not st.expired and mine(st.payload)]
    return sorted(entries, key=lambda st: (-int(st.payload.get("priority", 50)),
                                           float((st.payload.get("job") or {}).get("submitted_at", 0))))


def promote_queued(store: RefStore, node_id: str, lease_ttl: float, current=None, log=print,
                   adopt: frozenset = frozenset()) -> bool:
    """Move the next queued job for ``node_id`` onto its (free) lease, in one atomic push. The lease keeps the
    submitter's identity, so ``run``/``status``/``next`` treat it exactly like a job they queued directly."""
    for q in queued_jobs(store, node_id, adopt):
        t = now()
        payload = {**q.payload, "kind": "lease", "node": node_id, "acquired_at": t, "expires_at": t + lease_ttl, "ttl_s": lease_ttl,
                   "job": {**(q.payload.get("job") or {}), "status": "queued", "dequeued_at": t}}
        expect = current.sha if current is not None else ""
        if store.apply([Change(lease_ref(node_id), payload, expect), Change(q.ref, None, q.sha)]):
            moved = "" if q.payload.get("node") == node_id else f" (queued for {q.payload.get('node')})"
            log(f"[daemon] {node_id} free: took queued #{q.payload.get('block')}{moved} "
                f"(priority {q.payload.get('priority', 50)}, by {q.payload.get('owner')})")
            return True
        return False          # lost a race (an agent leased the node meanwhile): retry at the next poll
    return False


def queue_pump(store: RefStore, node_ids: list[str], lease_ttl: float, interval: float = 30.0, once: bool = False,
               log=print, adopt: dict | None = None) -> None:
    """Promote queued jobs onto free leases of ``node_ids`` and nothing else (CAS-safe next to real daemons)."""
    log(f"[queue] promoting queued jobs for {', '.join(node_ids)} (poll {interval:g}s)")
    while True:
        for nid in node_ids:
            try:
                st = store.get(lease_ref(nid))
                if lease_is_free(st):
                    promote_queued(store, nid, lease_ttl, current=st, log=log, adopt=(adopt or {}).get(nid, frozenset()))
            except Exception as exc:  # noqa: BLE001  (network / ref races: retry at the next poll, never die)
                log(f"[queue] {nid}: {str(exc)[:200]}; retrying next poll")
        if once:
            return
        time.sleep(interval)


def daemon_loop(store: RefStore, node_id: str, lease_ttl: float, interval: float = 30.0, once: bool = False,
                log=print, adopt: frozenset = frozenset()) -> None:
    log(f"[daemon] serving node {node_id} as {identity()['owner']}@{socket.gethostname()} (poll {interval:g}s)")
    while True:
        # a transient git/GitHub error (timeout, a lease ref deleted between listing and fetching) must not kill the
        # daemon: friction #83, shared-1's daemon died on one and left its node unserved. Log and poll again.
        try:
            _daemon_step(store, node_id, lease_ttl, log, adopt)
        except (GitError, RuntimeError, OSError) as exc:
            log(f"[daemon] WARNING: {exc}; polling again in {interval:g}s")
        if once:
            return
        time.sleep(interval)


def _daemon_step(store: RefStore, node_id: str, lease_ttl: float, log=print, adopt: frozenset = frozenset()) -> None:
    """One daemon poll: promote a queued job onto the free node, run it, record its outcome on the lease."""
    st = store.get(lease_ref(node_id))
    if lease_is_free(st) and promote_queued(store, node_id, lease_ttl, current=st, log=log, adopt=adopt):
        st = store.get(lease_ref(node_id))
    job = (st.payload.get("job") if st else None) or {}
    if st and not st.expired and job.get("status") == "queued":
        # CAS on the lease *as read above*, not a re-read: a second daemon on the same node may have run and finished
        # this job in between, and re-reading would start it again (friction #115).
        run_id = uuid.uuid4().hex        # identifies this run: timestamps can repeat (review #118 re-check)
        running = {**st.payload, "job": {**job, "status": "running", "started_at": now(), "run_id": run_id},
                   "expires_at": now() + lease_ttl}
        if not store.apply([Change(lease_ref(node_id), running, st.sha)]):
            log("[daemon] lost the race to update the lease; retrying")
        else:
            try:
                out = execute_job(store, node_id, {**job, "run_id": run_id}, lease_ttl, log=log)
            except Exception as exc:  # noqa: BLE001
                out = {"status": "failed", "error": str(exc)[:500], "finished_at": now()}
                log(f"[daemon] job failed: {exc}")
            # record the outcome only on *this* run's lease (same run_id), with a CAS on what was read: a lease
            # that expired and now carries another job must not get this job's results (review #118)
            mine = lambda p: (p.get("job") or {}).get("run_id") == run_id
            recorded = False
            for _ in range(3):
                cur = store.get(lease_ref(node_id))
                if cur is None or not mine(cur.payload):
                    log(f"[daemon] #{job.get('block')}: lease on {node_id} now holds another job; outcome not recorded there")
                    break
                if store.apply([Change(lease_ref(node_id), {**cur.payload, "job": {**cur.payload["job"], **out},
                                                            "expires_at": now() + 600}, cur.sha)]):
                    recorded = True
                    break
            log(f"[daemon] #{job.get('block')} -> {out.get('status')} {out.get('results_branch', '')}"
                + ("" if recorded else " (not recorded on the lease)"))
