"""Dual-key atomic Git-ref mutex: compare-and-swap on hidden ref namespaces of the shared remote (no server).

Each lock is a ref pointing at a parentless commit whose message is a JSON payload (owner, agent, expiry, ...):

    refs/locks/block-<N>      exclusive ownership of DAG block #N        (TTL ~2 h, survives a 5 h quota stop)
    refs/leases/node-<id>     exclusive physical ownership of a GPU node  (TTL 15-30 min, renewed while running)
    refs/preempt/node-<id>    soft "please yield" signal on a shared GPU
    refs/queue/block-<N>      a daemon job for block #N waiting for its (busy) node; the daemon promotes it to the
                              node's lease when the node frees up, so agents never wait on a busy GPU

Every mutation is ``git push --force-with-lease=<ref>:<expected>``: the remote applies it only if the ref still
has the expected value (empty = must not exist), so two teammates racing for the same block are serialized by the
Git server and the loser learns it before any LLM token is spent. Several refs can change in one ``--atomic`` push
(block lock + GPU lease = the "dual key").
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

NAMESPACES: tuple[str, ...] = ("refs/locks/", "refs/leases/", "refs/preempt/", "refs/queue/")
CACHE_PREFIX = "refs/board-cache/"


# Network git commands get a timeout: a dead connection (e.g. a GitHub outage seen from the GPU servers) must fail
# like any git error instead of blocking a daemon forever (friction #64). Local commands keep no timeout.
NETWORK_GIT = ("fetch", "push", "ls-remote", "pull", "clone")


def git_timeout(args) -> float | None:
    if not args or args[0] not in NETWORK_GIT:
        return None
    return float(os.environ.get("AUTORESEARCH_GIT_TIMEOUT", "180"))


class GitError(RuntimeError):
    pass


def lock_ref(block: int) -> str:
    return f"refs/locks/block-{int(block)}"


def lease_ref(node: str) -> str:
    return f"refs/leases/node-{node}"


def preempt_ref(node: str) -> str:
    return f"refs/preempt/node-{node}"


def queue_ref(block: int) -> str:
    return f"refs/queue/block-{int(block)}"


FINISHED_JOB = ("done", "failed", "preempted")


def lease_is_free(st: "RefState | None") -> bool:
    """A node is free when it has no lease, the lease expired, or its daemon job already finished."""
    if st is None or st.expired:
        return True
    return ((st.payload.get("job") or {}).get("status") in FINISHED_JOB)


def now() -> float:
    return time.time()


def identity() -> dict:
    """Who is acting: AUTORESEARCH_USER or git user.name, plus the host name."""
    user = os.environ.get("AUTORESEARCH_USER")
    if not user:
        try:
            user = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True).stdout.strip()
        except Exception:
            user = ""
    return {"owner": user or os.environ.get("USERNAME") or os.environ.get("USER") or "unknown",
            "host": socket.gethostname()}


@dataclass
class RefState:
    ref: str
    sha: str
    payload: dict = field(default_factory=dict)

    @property
    def expires_at(self) -> float:
        return float(self.payload.get("expires_at", 0))

    @property
    def expired(self) -> bool:
        return self.expires_at <= now()

    def held_by(self, who: dict) -> bool:
        return self.payload.get("owner") == who.get("owner") and self.payload.get("host") == who.get("host")


@dataclass
class Change:
    ref: str
    new_payload: dict | None  # None = delete
    expect: str               # current sha, or "" = must not exist


class RefStore:
    def __init__(self, repo: Path, remote: str = "origin") -> None:
        self.repo = Path(repo)
        self.remote = remote

    # -- plumbing -------------------------------------------------------------------------------------------------
    def _git(self, *args: str, input: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.setdefault("GIT_AUTHOR_NAME", "autoresearch-board")
        env.setdefault("GIT_AUTHOR_EMAIL", "board@autoresearch.invalid")
        env.setdefault("GIT_COMMITTER_NAME", "autoresearch-board")
        env.setdefault("GIT_COMMITTER_EMAIL", "board@autoresearch.invalid")
        env["GIT_TERMINAL_PROMPT"] = "0"
        try:
            proc = subprocess.run(["git", *args], cwd=self.repo, input=input, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", env=env, timeout=git_timeout(args))
        except subprocess.TimeoutExpired:
            raise GitError(f"git {' '.join(args)} timed out after {git_timeout(args):g}s") from None
        if check and proc.returncode != 0:
            raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip() or proc.stdout.strip()}")
        return proc

    def _payload_commit(self, payload: dict) -> str:
        tree = self._git("mktree", input="").stdout.strip()
        msg = json.dumps(payload, sort_keys=True)
        return self._git("commit-tree", tree, "-m", msg).stdout.strip()

    def _read_payload(self, sha: str) -> dict:
        proc = self._git("cat-file", "commit", sha, check=False)
        if proc.returncode != 0:
            return {}
        _, _, body = proc.stdout.partition("\n\n")
        try:
            return json.loads(body.strip())
        except json.JSONDecodeError:
            return {"raw": body.strip()}

    # -- reads ----------------------------------------------------------------------------------------------------
    def list(self, prefix: str | tuple[str, ...] = NAMESPACES) -> dict[str, RefState]:
        """Live refs on the remote under ``prefix`` (with payloads; fetched if not local yet)."""
        prefixes = (prefix,) if isinstance(prefix, str) else tuple(prefix)
        proc = self._git("ls-remote", self.remote, *[p + "*" for p in prefixes])
        found: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            sha, _, ref = line.partition("\t")
            if any(ref.startswith(p) for p in prefixes):
                found[ref] = sha
        missing = [ref for ref, sha in found.items()
                   if self._git("cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode != 0]
        if missing:
            specs = [f"+{ref}:{CACHE_PREFIX}{ref[len('refs/'):]}" for ref in missing]
            for attempt in range(3):   # two board processes on one machine may update the same cache ref at once
                try:
                    self._git("fetch", "--no-tags", "--quiet", self.remote, *specs)
                    break
                except GitError:
                    if attempt == 2:
                        raise
                    time.sleep(1.0 + attempt)
        return {ref: RefState(ref, sha, self._read_payload(sha)) for ref, sha in found.items()}

    def get(self, ref: str) -> RefState | None:
        return self.list(ref.rsplit("/", 1)[0] + "/").get(ref)

    # -- CAS writes -----------------------------------------------------------------------------------------------
    def apply(self, changes: list[Change]) -> bool:
        """Apply all changes in one atomic push; True on success, False if any lease (CAS) was lost."""
        if not changes:
            return True
        args = ["push", "--porcelain", "--no-verify"]
        if len(changes) > 1:
            args.append("--atomic")
        specs = []
        for ch in changes:
            args.append(f"--force-with-lease={ch.ref}:{ch.expect}")
            if ch.new_payload is None:
                specs.append(f":{ch.ref}")
            else:
                specs.append(f"{self._payload_commit(ch.new_payload)}:{ch.ref}")
        proc = self._git(*args, self.remote, *specs, check=False)
        if proc.returncode == 0:
            return True
        text = (proc.stdout + proc.stderr).lower()
        if any(s in text for s in ("stale info", "rejected", "already exists", "fetch first", "atomic push failed",
                                   "failed to push")) and "could not read from remote" not in text:
            return False
        raise GitError(f"push failed: {proc.stderr.strip() or proc.stdout.strip()}")

    # -- high level -----------------------------------------------------------------------------------------------
    def make_payload(self, kind: str, ttl_s: float, **extra) -> dict:
        t = now()
        return {"kind": kind, **identity(), "acquired_at": t, "expires_at": t + float(ttl_s), "ttl_s": float(ttl_s),
                **extra}

    def acquire(self, items: list[tuple[str, dict]], current: dict[str, RefState] | None = None,
                steal_expired: bool = True) -> tuple[bool, dict[str, RefState]]:
        """Atomically take every ``(ref, payload)``: absent refs, expired refs (stolen), or refs already ours
        (renewed). Returns ``(ok, blockers)`` where blockers are live refs held by someone else."""
        current = self.list() if current is None else current
        me = identity()
        changes, blockers = [], {}
        for ref, payload in items:
            st = current.get(ref)
            if st is None:
                changes.append(Change(ref, payload, ""))
            elif st.held_by(me) or (steal_expired and st.expired) or (ref.startswith("refs/leases/")
                                                                       and lease_is_free(st)):
                if st.held_by(me) and "acquired_at" in st.payload:
                    payload = {**payload, "acquired_at": st.payload["acquired_at"]}
                changes.append(Change(ref, {**payload, "replaced": st.sha[:12]}, st.sha))
            else:
                blockers[ref] = st
        if blockers:
            return False, blockers
        return self.apply(changes), {}

    def renew(self, ref: str, ttl_s: float, **extra) -> bool:
        st = self.get(ref)
        if st is None or not st.held_by(identity()):
            return False
        payload = {**st.payload, **extra, "expires_at": now() + float(ttl_s), "renewed_at": now()}
        return self.apply([Change(ref, payload, st.sha)])

    def update(self, ref: str, **fields) -> bool:
        """CAS-update payload fields of a ref regardless of owner (used for job status written by a daemon)."""
        st = self.get(ref)
        if st is None:
            return False
        return self.apply([Change(ref, {**st.payload, **fields}, st.sha)])

    def release(self, refs: list[str], force: bool = False, current: dict[str, RefState] | None = None) -> bool:
        current = self.list() if current is None else current
        me = identity()
        changes = []
        for ref in refs:
            st = current.get(ref)
            if st is None:
                continue
            if not force and not st.held_by(me) and not st.expired:
                raise GitError(f"{ref} is held by {st.payload.get('owner')}@{st.payload.get('host')} "
                               "(use --force only if you are sure it is abandoned)")
            changes.append(Change(ref, None, st.sha))
        return self.apply(changes)

    def signal(self, ref: str, payload: dict) -> bool:
        """Create a signal ref (preempt) if absent; True if created or already present."""
        st = self.get(ref)
        if st is not None and not st.expired:
            return True
        return self.apply([Change(ref, payload, st.sha if st else "")])
