"""Autoresearch framework (.research/board.py + boardlib): CAS refs, matcher, DAG, ledger, scoring, invariants."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from helpers import PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / ".research"))

from boardlib import compute, dag, gitrefs, invariants, ledger  # noqa: E402
from boardlib.common import block_spec, eval_module, state  # noqa: E402

BOARD = PROJECT_ROOT / ".research" / "board.py"


def _git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def remote_pair(tmp_path):
    """A bare 'GitHub' remote and two clones (two teammates)."""
    bare = tmp_path / "remote.git"
    _git("init", "--bare", "-q", str(bare), cwd=tmp_path)
    clones = []
    for name in ("alice", "bob"):
        c = tmp_path / name
        _git("init", "-q", str(c), cwd=tmp_path)
        _git("remote", "add", "origin", str(bare), cwd=c)
        clones.append(c)
    return bare, clones


def _as(monkeypatch, user):
    monkeypatch.setenv("AUTORESEARCH_USER", user)


# --- dual-key atomic git-ref mutex ---------------------------------------------------------------------------------

def test_cas_lock_race_and_release(remote_pair, monkeypatch):
    _, (alice, bob) = remote_pair
    sa, sb = gitrefs.RefStore(alice), gitrefs.RefStore(bob)
    ref = gitrefs.lock_ref(42)
    _as(monkeypatch, "alice")
    ok, _ = sa.acquire([(ref, sa.make_payload("lock", 3600, block=42))])
    assert ok
    _as(monkeypatch, "bob")
    ok, blockers = sb.acquire([(ref, sb.make_payload("lock", 3600, block=42))])
    assert not ok and blockers[ref].payload["owner"] == "alice"
    # Stale view: bob believes the ref is absent; the server still refuses (compare-and-swap).
    assert sb.apply([gitrefs.Change(ref, sb.make_payload("lock", 3600), "")]) is False
    with pytest.raises(gitrefs.GitError):
        sb.release([ref])
    _as(monkeypatch, "alice")
    assert sa.renew(ref, 7200)
    assert sa.release([ref])
    assert sa.list() == {}


def test_cas_expired_lock_is_stolen(remote_pair, monkeypatch):
    _, (alice, bob) = remote_pair
    sa, sb = gitrefs.RefStore(alice), gitrefs.RefStore(bob)
    ref = gitrefs.lock_ref(7)
    _as(monkeypatch, "alice")
    assert sa.acquire([(ref, sa.make_payload("lock", -1, block=7))])[0]  # already expired
    _as(monkeypatch, "bob")
    ok, _ = sb.acquire([(ref, sb.make_payload("lock", 3600, block=7))])
    assert ok
    assert sb.get(ref).payload["owner"] == "bob"


def test_dual_key_atomic_all_or_nothing(remote_pair, monkeypatch):
    _, (alice, bob) = remote_pair
    sa, sb = gitrefs.RefStore(alice), gitrefs.RefStore(bob)
    _as(monkeypatch, "alice")
    assert sa.acquire([(gitrefs.lease_ref("gpu0"), sa.make_payload("lease", 600, node="gpu0"))])[0]
    _as(monkeypatch, "bob")
    # bob holds nothing; the lease is alice's -> lock+lease must fail together, leaving no lock behind.
    ok = sb.apply([gitrefs.Change(gitrefs.lock_ref(1), sb.make_payload("lock", 600), ""),
                   gitrefs.Change(gitrefs.lease_ref("gpu0"), sb.make_payload("lease", 600), "")])
    assert ok is False
    assert gitrefs.lock_ref(1) not in sb.list()


# --- capability matcher ----------------------------------------------------------------------------------------------

NODES = [
    compute.Node("shared-0", 80, "shared", "shared_pool", canonical_certified=True),
    compute.Node("alice-3080", 10, "free_local", "owner_only", owner="alice"),
    compute.Node("bob-24", 24, "free_local", "owner_only", owner="bob"),
    compute.Node("cloud-l4", 24, "cloud_paid", "owner_only", owner="alice"),
]


def test_match_cpu_block():
    assert compute.match({"gpu": False}, NODES, {}, "alice").action == "cpu"


def test_match_best_fit_and_cost_escalation():
    m = compute.match({"gpu": True, "min_vram_gb": 8}, NODES, {}, "alice")
    assert m.node.id == "alice-3080"            # free_local, smallest that fits
    m = compute.match({"gpu": True, "min_vram_gb": 16}, NODES, {}, "alice")
    assert m.node.id == "shared-0"               # bob-24 is owner_only for bob; shared before cloud_paid
    m = compute.match({"gpu": True, "min_vram_gb": 16}, NODES, {"shared-0": {"block": 3}}, "alice")
    assert m.node.id == "cloud-l4"               # escalate to paid only when local + shared are busy


def test_match_canonical_needs_certified_and_preempts():
    req = {"gpu": True, "min_vram_gb": 24, "validity_mode": "canonical", "priority": 100}
    assert compute.match(req, NODES, {}, "alice").node.id == "shared-0"
    busy = {"shared-0": {"block": 9, "priority": 45, "checkpointable": True}}
    m = compute.match(req, NODES, busy, "alice")
    assert m.action == "preempt" and m.node.id == "shared-0" and m.preempt_holder["block"] == 9
    busy = {"shared-0": {"block": 9, "priority": 45, "checkpointable": False}}
    assert compute.match(req, NODES, busy, "alice").action == "wait"


def test_match_work_stealing_yields_to_waiting_canonical():
    req = {"gpu": True, "min_vram_gb": 16, "validity_mode": "proxy"}
    assert compute.match(req, NODES, {}, "bob").node.id == "bob-24"
    m = compute.match(req, NODES, {"bob-24": {"block": 1}}, "bob", canonical_waiting=True)
    assert m.action == "wait" and any("handoff" in h for h in m.hints)


# --- DAG -------------------------------------------------------------------------------------------------------------

def _issue(n, block, hyp="H-007", deps=(), state_="open", outcome=None):
    meta = {"block": block, "hypothesis": hyp, "depends_on": list(deps), "requires": {"gpu": False}, "depth": 1}
    labels = [{"name": "autoresearch"}] + ([{"name": f"outcome:{outcome}"}] if outcome else [])
    return {"number": n, "title": f"[{block}] {hyp}: x", "state": state_, "labels": labels,
            "body": dag.render_body(meta, "goal")}


def test_dag_roundtrip_ready_blocked_pruned():
    raw = [_issue(1, "subset_experiment", state_="closed", outcome="good"),
           _issue(2, "critic_triage", deps=[1]),
           _issue(3, "cross_review", deps=[2]),
           _issue(4, "causal_ablation", hyp="H-006", deps=[5]),
           _issue(5, "critic_triage", hyp="H-006", state_="closed", outcome="bad")]
    blocks = [dag.parse_issue(r) for r in raw]
    assert blocks[1].depends_on == [1] and "Depends on: #1" in raw[1]["body"]
    ready = {b.number for b in dag.ready(blocks)}
    assert ready == {2}                       # 3 blocked by #2; 4 pruned (ancestor ended bad)
    assert "flowchart" in dag.mermaid(blocks, {2})


def test_dag_budget_invariant_2():
    blocks = [dag.parse_issue(_issue(i, "engineering_fix")) for i in (1, 2)]
    probs = dag.check_budget("H-007", "engineering_fix", [], blocks, {"engineering_fix": 2, "max_depth": 8})
    assert probs and "engineering_fix" in probs[0]
    assert dag.check_budget("H-007", "critic_triage", [1], blocks, {"engineering_fix": 2, "max_depth": 8}) == []
    assert dag.check_budget("H-007", "critic_triage", [1], blocks, {"max_depth": 1})


def test_local_dag_backend(tmp_path):
    be = dag.LocalDag(tmp_path / "dag.json")
    meta = {"block": "subset_experiment", "hypothesis": "H-007", "depends_on": [], "requires": {"gpu": True}}
    n = be.create("[subset_experiment] H-007: t", dag.render_body(meta), ["autoresearch"])
    be.close(n, "good", "done")
    (b,) = be.list()
    assert b.number == n and not b.is_open and b.outcome == "good" and b.needs_gpu


# --- ledger (Invariant 3) --------------------------------------------------------------------------------------------

def test_card_schema_append_and_duplicates(tmp_path):
    p = ledger.new_card("Task-routed demos", "Use one compact demo per benchmark family. It should transfer better.",
                        math="$s=(i,d_{f(x)})$", author="t", family="openai", ledger=tmp_path)
    card = ledger.load(p)
    assert ledger.validate(card) == []
    assert not ledger.has_evidence_for(card.id, 12, ledger=tmp_path)
    ledger.append_evidence(card.id, block="subset_experiment", issue=12, agent="codex (openai)", node="n",
                           validity="proxy", result="cost -10% | acc +1pp", ledger=tmp_path)
    assert ledger.has_evidence_for(card.id, 12, ledger=tmp_path)
    assert ledger.validate(ledger.load(p)) == []
    assert ledger.similar_cards("task routed demos per benchmark family", "compact demo transfer", 0.3,
                                ledger=tmp_path)


def test_repo_cards_are_valid():
    cards = ledger.all_cards()
    assert {c.id for c in cards} >= {f"H-00{i}" for i in range(1, 8)}
    for c in cards:
        assert ledger.validate(c) == [], c.id


# --- scoring, hash, invariants ---------------------------------------------------------------------------------------

def _entry(sid, acc, tok):
    return {"skill_id": sid, "benchmarks": {b: {"n": 50, "accuracy": acc, "avg_output_tokens": tok}
                                            for b in ("gsm8k", "bbh")}}


def test_score_improves_pareto():
    ev = eval_module()
    obj = {"cost_metric": "avg_output_tokens", "epsilon": 0.02, "min_improvement": 0.005}
    anchor = _entry("cot", 0.80, 1000)
    good = ev.score(_entry("a", 0.79, 500), anchor, obj)
    bad = ev.score(_entry("b", 0.70, 100), anchor, obj)
    assert good["feasible"] and good["norm_cost"] == pytest.approx(0.5)
    assert not bad["feasible"]
    assert ev.improves(good, None, obj)[0]
    assert not ev.improves(bad, None, obj)[0]
    assert not ev.improves(ev.score(_entry("c", 0.8, 498), anchor, obj), good, obj)[0]  # gain < min_improvement
    assert [p["skill_id"] for p in ev.pareto([good, bad, ev.score(_entry("d", 0.7, 900), anchor, obj)])] == ["b", "a"]


def test_eval_hash_ignores_line_endings(tmp_path):
    ev = eval_module()
    proto = {"canonical": {"x": 1}, "objective": {}, "protected_paths": ["f.py"]}
    (tmp_path / "f.py").write_bytes(b"a = 1\nb = 2\n")
    h1 = ev.eval_sha256(proto, tmp_path)
    (tmp_path / "f.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    assert ev.eval_sha256(proto, tmp_path) == h1
    (tmp_path / "f.py").write_bytes(b"a = 2\n")
    assert ev.eval_sha256(proto, tmp_path) != h1


def test_repo_invariants_hold():
    assert invariants.check_all() == []
    st = state()
    assert st["h_best"]["skill_id"] == "gepa-i1-c0" and st["history"][0]["genesis"]
    assert st["eval_sha256"] == eval_module().eval_sha256()


def test_gate_rejects_legacy_record_and_missing_review():
    rec = PROJECT_ROOT / state()["C_best"]["eval_record"]
    problems, _ = invariants.gate(rec)
    text = " ".join(problems)
    assert "must be 'canonical'" in text and "cross_review" in text and "does not improve" in text


def test_proxy_refuses_test_split():
    proc = subprocess.run([sys.executable, "experiments/eval.py", "proxy", "--skill", "cot", "--hypothesis", "H-999",
                           "--split", "test", "--mock"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert proc.returncode != 0 and "reserved for canonical_eval" in proc.stderr


# --- end to end: board.py with an offline DAG and a local bare remote ------------------------------------------------

def test_board_cli_spawn_next_race_done_gate(remote_pair, tmp_path):
    bare, _ = remote_pair
    env = dict(os.environ, AUTORESEARCH_DAG="local", AUTORESEARCH_DAG_FILE=str(tmp_path / "dag.json"),
               AUTORESEARCH_REMOTE=str(bare), AUTORESEARCH_AGENT="codex", PYTHONIOENCODING="utf-8")

    def board(*args, user="alice"):
        e = dict(env, AUTORESEARCH_USER=user)
        return subprocess.run([sys.executable, str(BOARD), *args], cwd=PROJECT_ROOT, env=e, capture_output=True,
                              text=True, encoding="utf-8")

    r = board("spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", "triage")
    assert r.returncode == 0, r.stdout + r.stderr
    r = board("spawn", "--block", "cross_review", "--hypothesis", "H-007", "--goal", "review", "--depends-on", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    r = board("next", "--cpu-only")
    assert r.returncode == 0 and "claimed #1" in r.stdout, r.stdout + r.stderr
    assert "AGENTS.md" in r.stdout and ".research/blocks/base/critic_triage.md" in r.stdout
    r = board("next", "--cpu-only", user="bob")            # #1 locked, #2 blocked by #1: bob is starved
    assert r.returncode == 0 and "spawned #3 [idea_evolver]" in r.stdout and "claimed #3" in r.stdout, r.stdout
    r = board("next", "--cpu-only", user="carol")          # a planner is already open: carol waits
    assert r.returncode == 1 and "No block for you" in r.stdout
    r = board("claim", "1", user="bob")
    assert r.returncode == 1 and "held" in r.stdout
    r = board("done", "1", "--outcome", "good")           # Invariant 3: no evidence row for #1 in ledger/H-007.md
    assert r.returncode == 2 and "Invariant 3" in r.stdout
    r = board("status")
    assert r.returncode == 0 and "ACTIVE" in r.stdout
    r = board("release", "1")
    assert r.returncode == 0
    r = board("next", "--cpu-only", "--dry-run", user="bob")
    assert r.returncode == 0 and "would claim #1" in r.stdout


def test_seed_file_is_valid():
    import yaml

    seed = yaml.safe_load((PROJECT_ROOT / ".research" / "seed_dag.yaml").read_text(encoding="utf-8"))
    keys = set()
    for item in seed["blocks"]:
        block_spec(item["block"])
        assert (PROJECT_ROOT / "ledger" / f"{item['hypothesis']}.md").is_file()
        assert all(d in keys for d in item.get("depends_on") or [])
        keys.add(item["key"])


def test_is_local_by_host_or_env(monkeypatch):
    import socket

    from boardlib.runner import is_local

    node = compute.Node("colab", 16, "cloud_paid", "owner_only", owner="alice")
    monkeypatch.delenv("AUTORESEARCH_NODE", raising=False)
    assert not is_local(node, "alice")                 # owner alone is not enough: the laptop is not the Colab VM
    monkeypatch.setenv("AUTORESEARCH_NODE", "colab")
    assert is_local(node, "alice")
    monkeypatch.delenv("AUTORESEARCH_NODE")
    assert is_local(compute.Node("box", 24, hosts=[socket.gethostname()]), "bob")


def test_repo_compute_pool_matches_canonical_requirements():
    from boardlib.common import block_spec, compute_cfg

    nodes = compute.load_nodes(compute_cfg())
    canon = block_spec("canonical_eval")["requires"]
    m = compute.match({**canon, "gpu": True}, nodes, {}, "Virgile Thonnier")
    assert m.action == "lease" and m.node.canonical_certified and m.node.access == "shared_pool"
    small = compute.match({"gpu": True, "min_vram_gb": 6}, nodes, {}, "Virgile Thonnier")
    assert small.node.id == "virgile-2080s"           # free_local first
    assert "172." not in (PROJECT_ROOT / ".research" / "compute.yaml").read_text(encoding="utf-8")


def _board_env(tmp_path, bare):
    return dict(os.environ, AUTORESEARCH_DAG="local", AUTORESEARCH_DAG_FILE=str(tmp_path / "dag.json"),
                AUTORESEARCH_REMOTE=str(bare), PYTHONIOENCODING="utf-8")


def _board(env, *args, user="alice", agent="claude", family=None):
    e = dict(env, AUTORESEARCH_USER=user, AUTORESEARCH_AGENT=agent)
    e.pop("AUTORESEARCH_FAMILY", None)
    if family:
        e["AUTORESEARCH_FAMILY"] = family
    return subprocess.run([sys.executable, str(BOARD), *args], cwd=PROJECT_ROOT, env=e, capture_output=True,
                          text=True, encoding="utf-8")


def test_cross_review_goes_to_the_other_family(remote_pair, tmp_path):
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    r = _board(env, "spawn", "--block", "cross_review", "--hypothesis", "H-007", "--goal", "review")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _board(env, "next")                                   # claude = anthropic = author family of H-007
    assert r.returncode == 0 and "claimed #2 [idea_evolver]" in r.stdout, r.stdout + r.stderr  # plans instead
    r = _board(env, "claim", "1")
    assert r.returncode == 2
    r = _board(env, "next", agent="antigravity", family="anthropic")   # Antigravity running a Claude model
    assert r.returncode == 1
    r = _board(env, "next", agent="antigravity")               # Gemini (google): eligible
    assert r.returncode == 0 and "claimed #1" in r.stdout and "(google)" in r.stdout, r.stdout + r.stderr


def test_reconnecting_agent_resumes_its_block(remote_pair, tmp_path):
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    for goal in ("a", "b"):
        assert _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", goal).returncode == 0
    assert "claimed #1" in _board(env, "next").stdout
    r = _board(env, "next")                                    # laptop came back: same agent, same host
    assert r.returncode == 0 and "resumed your #1" in r.stdout, r.stdout + r.stderr
    r = _board(env, "next", agent="antigravity")               # a different agent on the same machine
    assert "claimed #2" in r.stdout, r.stdout + r.stderr


def test_drained_dag_first_agent_gets_one_idea_evolver(remote_pair, tmp_path):
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    r = _board(env, "next")
    assert r.returncode == 0 and "spawned #1 [idea_evolver]" in r.stdout and "claimed #1" in r.stdout, r.stdout
    r = _board(env, "next", user="bob", agent="antigravity")
    assert r.returncode == 1 and "spawned" not in r.stdout     # bob waits; no second planner
    r = _board(env, "next", "--wait", "--timeout", "1", "--interval", "0.3", user="bob", agent="antigravity")
    assert r.returncode == 3 and "NO_WORK_YET" in r.stdout


def test_starved_agent_gets_one_idea_evolver_while_others_work(remote_pair, tmp_path):
    """Not drained, but nothing claimable: alice holds the only open block. bob must not idle forever."""
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    assert _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", "x").returncode == 0
    assert "claimed #1" in _board(env, "next").stdout                          # alice works on #1
    r = _board(env, "next", user="bob", agent="antigravity")
    assert r.returncode == 0 and "spawned #2 [idea_evolver]" in r.stdout and "claimed #2" in r.stdout, r.stdout
    r = _board(env, "next", user="carol", agent="codex")
    assert r.returncode == 1 and "spawned" not in r.stdout                     # one planner at a time


def _fake_daemon_job(clone, monkeypatch, block, node="shared-0", status="running"):
    monkeypatch.setenv("AUTORESEARCH_USER", "alice")
    st = gitrefs.RefStore(clone)
    ok, _ = st.acquire([(gitrefs.lease_ref(node), st.make_payload("lease", 600, node=node, block=block,
                                                                  job={"status": status}))])
    assert ok


@pytest.mark.parametrize("priority, expect", [("50", "claimed #2"), ("90", "resumed your #1")])
def test_agent_waits_only_on_a_promising_in_flight_block(remote_pair, tmp_path, monkeypatch, priority, expect):
    """While its GPU job runs on a daemon, an agent takes one CPU block unless the held block is promising."""
    bare, (alice, _) = remote_pair
    env = _board_env(tmp_path, bare)
    assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", "gpu",
                  "--priority", priority).returncode == 0
    assert _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", "cpu").returncode == 0
    assert _board(env, "claim", "1").returncode == 0
    _fake_daemon_job(alice, monkeypatch, block=1)
    r = _board(env, "next")
    assert r.returncode == 0 and expect in r.stdout, r.stdout + r.stderr
    if priority == "50":
        assert "keeps running on shared-0" in r.stdout
        r = _board(env, "next")                                # working on the CPU block: it comes back first
        assert "resumed your #2" in r.stdout, r.stdout


def test_friction_reports_are_deduplicated_into_one_board_improvement(remote_pair, tmp_path):
    """Two agents hitting the same board problem produce one fix block, not two parallel investigations."""
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    r = _board(env, "friction", "--key", "Starved agents", "--what", "idle 20 min while #7 was held")
    assert r.returncode == 0 and "filed friction [starved-agents] as #1" in r.stdout, r.stdout + r.stderr
    r = _board(env, "friction", "--key", "starved-agents", "--what", "same here", user="bob", agent="antigravity")
    assert r.returncode == 0 and "already tracked by #1" in r.stdout, r.stdout + r.stderr
    r = _board(env, "friction", "--key", "lost-results", "--what", "lock expired before recording")
    assert "as #2" in r.stdout, r.stdout
    status = _board(env, "status").stdout
    assert "board_improvement" in status and "H-000" in status


def test_no_planning_while_gpu_blocks_queue():
    """When ready GPU blocks already wait for a GPU, compute is the bottleneck: wait instead of planning more."""
    import board as board_mod

    # returns before touching the ref store (None) or the DAG backend
    assert board_mod._maybe_auto_evolve(None, [], {}, {}, None, gpu_backlog=board_mod.MAX_GPU_BACKLOG) is None


def test_github_dag_tls_fallback(monkeypatch):
    import io
    import json
    import urllib.error
    import urllib.request

    calls = []
    be = dag.GitHubDag(repo="owner/repo")
    monkeypatch.setenv("GH_TOKEN", "test-token")

    def boom(*args, **kwargs):
        raise RuntimeError("gh issue list failed: tls: failed to verify certificate: x509: unknown authority")

    monkeypatch.setattr(be, "_gh", boom)

    class _Resp:
        def __init__(self, body):
            self._body = json.dumps(body).encode("utf-8")

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req):
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        calls.append((req.get_method(), req.full_url, body))
        if req.get_method() == "GET" and "/issues?" in req.full_url:
            return _Resp([
                _issue(1, "subset_experiment"),
                {**_issue(2, "subset_experiment"), "pull_request": {"url": "https://example/pr/2"}},
            ])
        if req.get_method() == "POST" and req.full_url.endswith("/labels") and body and "name" in body:
            if body["name"] == "autoresearch":
                raise urllib.error.HTTPError(req.full_url, 422, "Unprocessable", {}, io.BytesIO(b"exists"))
            return _Resp({"name": body["name"]})
        if req.get_method() == "POST" and req.full_url.endswith("/issues"):
            return _Resp({"number": 42})
        return _Resp({})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    blocks = be.list()
    assert [b.number for b in blocks] == [1]  # skips pull_request #2
    assert be._use_rest is True

    n = be.create("[subset_experiment] H-007: test", "body", ["autoresearch", "block:subset_experiment"])
    assert n == 42
    be.close(42, "good", "all done")

    methods = [(m, u.rsplit("/repos/owner/repo", 1)[1]) for m, u, _ in calls]
    assert ("GET", "/issues?labels=autoresearch&state=all&per_page=100&page=1") in methods
    assert ("POST", "/labels") in methods
    assert ("POST", "/issues") in methods
    assert ("POST", "/issues/42/labels") in methods
    assert ("POST", "/issues/42/comments") in methods
    assert ("PATCH", "/issues/42") in methods
