"""Autoresearch framework (.research/board.py + boardlib): CAS refs, matcher, DAG, ledger, scoring, invariants."""
from __future__ import annotations

import os
import socket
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

    r = board("spawn", "--block", "critic_triage", "--hypothesis", "H-001", "--goal", "triage")
    assert r.returncode == 0, r.stdout + r.stderr
    r = board("spawn", "--block", "cross_review", "--hypothesis", "H-001", "--goal", "review", "--depends-on", "1")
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
    r = board("done", "1", "--outcome", "good")           # Invariant 3: no evidence row for #1 in ledger/H-001.md (H-007 now has a real #1 row)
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


def _push_results_branch(bare, clone, block):
    tree = _git("write-tree", cwd=clone)
    sha = _git("-c", "user.name=d", "-c", "user.email=d@x", "commit-tree", tree, "-m", "results", cwd=clone)
    _git("push", "-q", str(bare), f"{sha}:refs/heads/autoresearch/results/block-{block}-20261204", cwd=clone)


@pytest.mark.parametrize("priority", ["50", "100"])
def test_agent_never_waits_on_its_own_in_flight_job(remote_pair, tmp_path, monkeypatch, priority):
    """While its GPU job runs on a daemon, an agent takes other work, however promising the job; the block comes
    back once the job finished."""
    bare, (alice, _) = remote_pair
    env = _board_env(tmp_path, bare)
    assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", "gpu",
                  "--priority", priority).returncode == 0
    assert _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", "cpu").returncode == 0
    assert _board(env, "claim", "1").returncode == 0
    _fake_daemon_job(alice, monkeypatch, block=1)
    r = _board(env, "next")
    assert r.returncode == 0 and "claimed #2" in r.stdout and "keeps running on shared-0" in r.stdout, r.stdout
    r = _board(env, "next")                                    # working on the CPU block: it comes back first
    assert "resumed your #2" in r.stdout, r.stdout
    st = gitrefs.RefStore(alice)
    assert st.update(gitrefs.lease_ref("shared-0"), job={"status": "done"})
    _push_results_branch(bare, alice, 1)
    r = _board(env, "next")                                    # job finished: #1 comes back first, with its results
    assert "resumed your #1" in r.stdout and "autoresearch/results/block-1-20261204" in r.stdout, r.stdout


def test_busy_gpus_queue_jobs_and_the_daemon_starts_them(remote_pair, tmp_path, monkeypatch):
    """No idle GPU: the block is still claimed, its job goes to the node queue, the daemon promotes it when free."""
    from boardlib import runner
    bare, (alice, _) = remote_pair
    env = _board_env(tmp_path, bare)
    assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", "gpu").returncode == 0
    for node, blk in (("shared-0", 90), ("shared-1", 91)):    # both shared GPUs run someone else's job
        monkeypatch.setenv("AUTORESEARCH_USER", "bob")
        st = gitrefs.RefStore(alice)
        assert st.acquire([(gitrefs.lease_ref(node), st.make_payload("lease", 600, node=node, block=blk,
                                                                      job={"status": "running"}))])[0]
    r = _board(env, "next")
    assert r.returncode == 0 and "claimed #1" in r.stdout and "queue it behind" in r.stdout, r.stdout + r.stderr
    r = _board(env, "run", "--detach", "1", "--", "python", "experiments/eval.py", "proxy", "--skill", "x.json")
    assert r.returncode == 0 and "queued for the shared-" in r.stdout, r.stdout + r.stderr
    r = _board(env, "status")
    assert "QUEUED #1 for shared-" in r.stdout, r.stdout
    node = "shared-0" if "QUEUED #1 for shared-0" in r.stdout else "shared-1"
    st = gitrefs.RefStore(alice)
    runner.queue_pump(st, ["shared-0", "shared-1"], 600, once=True, log=lambda *_: None)   # node busy: no-op
    assert st.get(gitrefs.queue_ref(1)) is not None
    assert st.update(gitrefs.lease_ref(node), job={"status": "done"})
    runner.queue_pump(st, ["shared-0", "shared-1"], 600, once=True, log=lambda *_: None)
    lease = st.get(gitrefs.lease_ref(node)).payload
    assert lease["block"] == 1 and lease["job"]["status"] == "queued" and lease["owner"] == "alice"
    assert st.get(gitrefs.queue_ref(1)) is None


def test_argv_node_follows_argparse():
    """Review #116: abbreviations and repeats resolve the way eval.py's argparse resolves them."""
    from boardlib.runner import argv_node, pinned_argv
    ev = ["python", "experiments/eval.py", "proxy"]
    assert argv_node(ev + ["--nod", "shared-0"]) == "shared-0"
    assert argv_node(ev + ["--nod=shared-1"]) == "shared-1"
    assert argv_node(["python", "experiments/eval.py", "score", "--no=review-note"]) is None   # ambiguous with --note
    assert argv_node(ev + ["--node", "shared-0", "--node=shared-1"]) == "shared-1"      # last wins
    assert argv_node(ev + ["--no-base", "--nodes", "x"]) is None                        # not the flag
    assert pinned_argv(ev + ["--nod"]) and not pinned_argv(ev + ["--limit", "20"])


def test_a_free_shared_gpu_takes_a_job_queued_for_another_busy_one(remote_pair, tmp_path, monkeypatch):
    """Friction #109: #105 and #103 waited 5 h in shared-0's queue while shared-1 (same 24 GB TITAN) sat idle,
    because a daemon only promoted entries queued for its own node. A free shared_pool node now also takes a job
    queued for another shared_pool node it can stand in for (enough VRAM and compute capability, certified if the
    original is); the lease is rewritten to the node that runs it and the queue entry is consumed, so no double run.
    A job pinned with --node in its argv stays where it was queued."""
    from boardlib import compute, runner
    bare, (alice, _) = remote_pair
    st = gitrefs.RefStore(alice)
    big = compute.Node(id="big", vram_gb=24, access="shared_pool", canonical_certified=True, compute_capability=7.5)
    small = compute.Node(id="small", vram_gb=8, access="shared_pool", compute_capability=7.5)
    mine = compute.Node(id="mine", vram_gb=40, access="owner_only", owner="bob", compute_capability=8.0)
    twin = compute.Node(id="twin", vram_gb=24, access="shared_pool", canonical_certified=True, compute_capability=7.5)
    pool = [big, small, mine, twin]
    assert compute.stand_in_for(pool, "twin") == frozenset({"big", "small"})
    assert compute.stand_in_for(pool, "small") == frozenset()          # too little VRAM for the 24 GB nodes
    assert compute.stand_in_for(pool, "mine") == frozenset()           # owner_only nodes never adopt others' jobs
    job = lambda n, argv: {"commit": "c", "argv": argv, "block": n, "status": "queued", "submitted_at": float(n)}
    ev = ["python", "experiments/eval.py", "proxy", "--skill", "x.json"]
    for n, node, argv, pin in ((1, "big", ev + ["--node", "big"], False), (3, "big", ev + ["--node=big"], False),
                               (4, "big", ev, True), (5, "big", ev, None), (2, "big", ["python", "run.py"], False)):
        assert st.acquire([(gitrefs.queue_ref(n), st.make_payload("queue", 600, block=n, node=node, priority=50,
                                                                 **({} if pin is None else {"pinned": pin}),
                                                                 job=job(n, argv)))])[0]
    runner.queue_pump(st, ["twin"], 600, once=True, log=lambda *_: None)       # no stand-in rule: nothing moves
    assert gitrefs.lease_is_free(st.get(gitrefs.lease_ref("twin")))
    runner.queue_pump(st, ["twin"], 600, once=True, log=lambda *_: None, adopt={"twin": compute.stand_in_for(pool, "twin")})
    lease = st.get(gitrefs.lease_ref("twin")).payload
    assert lease["block"] == 2 and lease["node"] == "twin" and lease["job"]["status"] == "queued"
    assert st.get(gitrefs.queue_ref(2)) is None
    # pinned by argv (both forms), by the board, or queued by an older board without the flag (#116)
    assert all(st.get(gitrefs.queue_ref(n)) is not None for n in (1, 3, 4, 5))


def test_board_run_node_pin_survives_queueing(remote_pair, tmp_path, monkeypatch):
    """Review #111: `board.py run --detach --node shared-0` must keep the job on shared-0 even when shared-1, an
    equivalent node, frees first; without --node the free twin takes it."""
    from boardlib import compute, runner
    bare, (alice, _) = remote_pair
    env = _board_env(tmp_path, bare)
    assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", "a").returncode == 0
    monkeypatch.setenv("AUTORESEARCH_USER", "bob")
    st = gitrefs.RefStore(alice)
    for node, blk in (("shared-0", 90), ("shared-1", 91)):
        assert st.acquire([(gitrefs.lease_ref(node), st.make_payload("lease", 600, node=node, block=blk,
                                                                      job={"status": "running"}))])[0]
    ev = ["python", "experiments/eval.py", "proxy", "--skill", "x.json"]
    if socket.gethostname() in ("cs59900a-15",):     # shared-0's own host runs it, it does not queue it
        pytest.skip("shared-0 is local here")
    assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", "b").returncode == 0
    assert "claimed #1" in _board(env, "next").stdout
    r = _board(env, "run", "--detach", "--node", "shared-0", "1", "--", *ev)
    assert r.returncode == 0 and "queued for the shared-0" in r.stdout, r.stdout + r.stderr
    st = gitrefs.RefStore(alice)
    assert st.get(gitrefs.queue_ref(1)).payload.get("pinned") is True
    assert "claimed #2" in _board(env, "next").stdout                # the job's own --node=X schedules and pins it
    r = _board(env, "run", "--detach", "2", "--", *ev, "--node=shared-1", "--nod", "shared-0")   # argparse: last wins
    assert r.returncode == 0 and "queued for the shared-0" in r.stdout, r.stdout + r.stderr
    assert st.get(gitrefs.queue_ref(2)).payload.get("pinned") is True
    r = _board(env, "run", "--detach", "--node", "shared-1", "2", "--", *ev, "--node=shared-0")
    assert r.returncode != 0 and "conflicts" in r.stderr, r.stdout + r.stderr
    assert st.release([gitrefs.queue_ref(2)], force=True)
    q = st.get(gitrefs.queue_ref(1)).payload                         # same job queued without the board pin
    assert st.acquire([(gitrefs.queue_ref(2), {**q, "block": 2, "pinned": False,
                                               "job": {**q["job"], "block": 2}})])[0]
    pool = compute.load_nodes({"nodes": [
        {"id": "shared-0", "vram_gb": 24, "access": "shared_pool", "canonical_certified": True, "compute_capability": 7.5},
        {"id": "shared-1", "vram_gb": 24, "access": "shared_pool", "canonical_certified": True, "compute_capability": 7.5}]})
    adopt = {"shared-1": compute.stand_in_for(pool, "shared-1")}
    free = "shared-1"
    assert st.update(gitrefs.lease_ref(free), job={"status": "done"})
    runner.queue_pump(st, [free], 600, once=True, log=lambda *_: None, adopt=adopt)
    assert st.get(gitrefs.queue_ref(1)) is not None                     # pinned: still waits for shared-0
    lease = st.get(gitrefs.lease_ref(free)).payload
    assert lease["block"] == 2 and lease["node"] == free, lease
def test_run_detach_queues_on_a_remote_node_when_the_shortest_queue_is_local(remote_pair, tmp_path, monkeypatch):
    """Friction #129: with every GPU busy, queue_target picked the node with the shortest backlog, which was the
    agent's own machine; cmd_run refuses to queue on a local node, so `run --detach` printed 'no node available'.
    The queue target is now chosen among nodes this machine is not."""
    bare, (alice, _) = remote_pair
    if socket.gethostname() in ("cs59900a-15",):     # shared-0's own host: both nodes would be local
        pytest.skip("shared-0 is local here")
    env = dict(_board_env(tmp_path, bare), AUTORESEARCH_NODE="shared-1")
    assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", "a").returncode == 0
    monkeypatch.setenv("AUTORESEARCH_USER", "bob")
    st = gitrefs.RefStore(alice)
    for node, blk in (("shared-0", 90), ("shared-1", 91)):
        assert st.acquire([(gitrefs.lease_ref(node), st.make_payload("lease", 600, node=node, block=blk,
                                                                      job={"status": "running"}))])[0]
    assert st.acquire([(gitrefs.queue_ref(92), st.make_payload("queue", 600, block=92, node="shared-0", priority=50,
                                                              job={"status": "queued", "block": 92}))])[0]
    assert "claimed #1" in _board(env, "next").stdout
    r = _board(env, "run", "--detach", "1", "--", "python", "experiments/eval.py", "proxy", "--skill", "x.json")
    assert r.returncode == 0 and "queued for the shared-0" in r.stdout, r.stdout + r.stderr


def test_a_second_daemon_on_the_same_node_does_not_rerun_a_finished_job(remote_pair, monkeypatch):
    """Friction #115 (found in review #111): daemon A reads the lease while its job is queued; daemon B on the same
    node runs and finishes it; A's queued->running transition must fail (CAS on what A read), not rerun the job."""
    from boardlib import runner
    _, (alice, _) = remote_pair
    st = gitrefs.RefStore(alice)
    job = {"commit": "c", "argv": ["python", "run.py"], "block": 7, "status": "queued"}
    assert st.acquire([(gitrefs.lease_ref("shared-0"), st.make_payload("lease", 600, node="shared-0", block=7, job=job))])[0]
    stale = st.get(gitrefs.lease_ref("shared-0"))                        # what daemon A saw
    assert st.update(gitrefs.lease_ref("shared-0"), job={**job, "status": "done"})   # daemon B ran it meanwhile
    calls, real_get = [], st.get
    first = {"done": False}
    def get(ref):
        if ref == gitrefs.lease_ref("shared-0") and not first["done"]:
            first["done"] = True
            return stale
        return real_get(ref)
    monkeypatch.setattr(st, "get", get)
    monkeypatch.setattr(runner, "execute_job", lambda *a, **k: calls.append(a) or {"status": "done"})
    runner._daemon_step(st, "shared-0", 600, log=lambda *_: None)
    assert calls == [] and real_get(gitrefs.lease_ref("shared-0")).payload["job"]["status"] == "done"


def test_a_finishing_daemon_does_not_overwrite_a_replacement_job(remote_pair, monkeypatch):
    """Review #118: while block 7 ran, its lease expired and block 8 took the node. Block 7's daemon must not mark
    block 8 done with block 7's results, and its renewals must not extend block 8's lease."""
    from boardlib import runner
    _, (alice, _) = remote_pair
    st = gitrefs.RefStore(alice)
    ref = gitrefs.lease_ref("shared-0")
    job7 = {"commit": "c", "argv": ["python", "run.py"], "block": 7, "status": "queued"}
    assert st.acquire([(ref, st.make_payload("lease", 600, node="shared-0", block=7, job=job7))])[0]
    def replaced(*a, **k):                              # block 7 runs; meanwhile the node is handed to block 8
        cur = st.get(ref)
        assert st.apply([gitrefs.Change(ref, {**cur.payload, "block": 8,
                                              "job": {"block": 8, "status": "running", "started_at": 1.0}}, cur.sha)])
        return {"status": "done", "results_branch": "autoresearch/results/block-7-x"}
    monkeypatch.setattr(runner, "execute_job", replaced)
    runner._daemon_step(st, "shared-0", 600, log=lambda *_: None)
    lease = st.get(ref).payload
    assert lease["block"] == 8 and lease["job"] == {"block": 8, "status": "running", "started_at": 1.0}
    assert not runner.update_if(st, ref, lambda p: int(p.get("block", -1)) == 7, renewed_at=1.0)
    assert runner.update_if(st, ref, lambda p: int(p.get("block", -1)) == 8, renewed_at=1.0)
    # same block rerun with the same start timestamp: only the run_id tells the runs apart
    cur = st.get(ref)
    assert st.apply([gitrefs.Change(ref, {**cur.payload, "block": 7, "job": {**job7, "status": "queued"}}, cur.sha)])
    seen = {}
    def rerun(store, node_id, job, *a, **k):
        seen["first"] = job["run_id"]
        cur = st.get(ref)
        assert st.apply([gitrefs.Change(ref, {**cur.payload, "job": {**cur.payload["job"], "run_id": "other"}}, cur.sha)])
        return {"status": "done"}
    monkeypatch.setattr(runner, "execute_job", rerun)
    monkeypatch.setattr(runner, "now", lambda: 5.0)
    runner._daemon_step(st, "shared-0", 600, log=lambda *_: None)
    assert seen["first"] and st.get(ref).payload["job"]["status"] == "running"     # the other run is untouched


def test_unrecorded_results_go_first_to_whoever_takes_the_block(remote_pair, tmp_path):
    """Friction #24: the holder's lock expired after its job ran; the next agent gets the block first, told to
    record the existing results branch instead of rerunning."""
    bare, (alice, _) = remote_pair
    env = _board_env(tmp_path, bare)
    for goal in ("a", "b"):
        assert _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", goal,
                      "--priority", "90" if goal == "a" else "40").returncode == 0
    _push_results_branch(bare, alice, 2)
    r = _board(env, "next", user="bob", agent="codex")
    assert "claimed #2" in r.stdout and "do not rerun" in r.stdout, r.stdout + r.stderr


def test_block_with_a_running_job_is_not_handed_out_after_its_lock_lapsed(remote_pair, tmp_path, monkeypatch):
    """Friction #77: the holder's lock on #1 lapsed while its daemon job still ran; next gave #1 to another agent,
    who would have rerun ~4.5 GPU-h. A live running or queued job holds the block; once it finished, the block
    goes first to whoever asks, with its results branch."""
    bare, (alice, _) = remote_pair
    env = _board_env(tmp_path, bare)
    for goal in ("a", "b"):
        assert _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", goal,
                      "--priority", "90" if goal == "a" else "40").returncode == 0
    _fake_daemon_job(alice, monkeypatch, 1)
    r = _board(env, "next", user="bob", agent="codex")
    assert "claimed #2" in r.stdout and "#1" not in r.stdout.split("claimed")[1][:4], r.stdout + r.stderr
    _board(env, "release", "2", user="bob", agent="codex")
    assert gitrefs.RefStore(alice).update(gitrefs.lease_ref("shared-0"), job={"status": "done"})
    _push_results_branch(bare, alice, 1)
    r = _board(env, "next", user="bob", agent="codex")
    assert "claimed #1" in r.stdout and "do not rerun" in r.stdout, r.stdout + r.stderr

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


def test_card_ids_are_allocated_across_remote_branches(tmp_path):
    """Cards created on h/ branches must reserve their id: main's ledger alone would reissue H-008."""
    repo = tmp_path / "repo"
    _git("init", "-q", str(repo), cwd=tmp_path)
    _git("config", "user.email", "t@t", cwd=repo)
    _git("config", "user.name", "t", cwd=repo)
    (repo / "ledger").mkdir()
    (repo / "ledger" / "H-007.md").write_text("x", encoding="utf-8")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "main", cwd=repo)
    _git("switch", "-q", "-c", "h/H-020-x", cwd=repo)
    (repo / "ledger" / "H-020.md").write_text("x", encoding="utf-8")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "card on a branch", cwd=repo)
    _git("update-ref", "refs/remotes/origin/h/H-020-x", "HEAD", cwd=repo)
    _git("switch", "-q", "-", cwd=repo)                     # back on main: H-020 is not in the working tree
    assert not (repo / "ledger" / "H-020.md").exists()
    assert ledger.remote_card_numbers(repo) >= {7, 20}
    assert ledger.next_id(repo / "ledger", repo=repo) == "H-021"
    assert ledger.next_id(repo / "ledger") == "H-008"       # working tree only (old behaviour, still available)


def test_cross_review_family_check_reads_cards_on_remote_branches(tmp_path, monkeypatch):
    """A cross_review must never reach the author's family just because the card is not in this checkout."""
    import board as board_mod

    repo = tmp_path / "repo"
    _git("init", "-q", str(repo), cwd=tmp_path)
    _git("config", "user.email", "t@t", cwd=repo)
    _git("config", "user.name", "t", cwd=repo)
    (repo / "README").write_text("x", encoding="utf-8")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "main", cwd=repo)
    _git("switch", "-q", "-c", "h/H-099-x", cwd=repo)
    (repo / "ledger").mkdir()
    (repo / "ledger" / "H-099.md").write_text("---\nid: H-099\nfamily: anthropic\n---\n", encoding="utf-8")
    _git("add", ".", cwd=repo)
    _git("commit", "-qm", "card", cwd=repo)
    _git("update-ref", "refs/remotes/origin/h/H-099-x", "HEAD", cwd=repo)
    monkeypatch.setattr(ledger, "ROOT", repo)
    review = dag.Block(number=1, title="t", state="open", block="cross_review", hypothesis="H-099")
    assert "other than the author's (anthropic)" in board_mod.ineligible_reason(review, "anthropic")
    assert board_mod.ineligible_reason(review, "google") is None
    unknown = dag.Block(number=2, title="t", state="open", block="cross_review", hypothesis="H-098")
    assert "unknown" in board_mod.ineligible_reason(unknown, "anthropic")    # no card anywhere: refuse


def test_cross_review_skips_the_family_that_ran_the_evidence(tmp_path, monkeypatch):
    """Friction #80: H-026 (author google) had every evidence row run by claude; next handed its cross_review to
    claude, who would have audited its own runs. Exclude evidence families while another family can review."""
    import board as board_mod

    repo = tmp_path / "repo"
    (repo / "ledger").mkdir(parents=True)
    rows = ("| subset_experiment | #53 | claude (anthropic) | cpu | proxy | x | - | - |\n"
            "| cross_review | #9 | codex (openai) | cpu | none | ok | - | - |\n")
    card = ("---\nid: H-099\nfamily: google\n---\n## 2. Math\n| a | b | not (openai) |\n"
            "## 3. Block History & Evidence Table\n\n| Block | Issue | Agent (family) | Node |\n|---|---|---|---|\n"
            + rows + "\n## 4. Causal Takeaway\n")
    (repo / "ledger" / "H-099.md").write_text(card, encoding="utf-8")
    monkeypatch.setattr(ledger, "ROOT", repo)
    monkeypatch.setattr(ledger, "card_path", lambda hid: repo / "ledger" / f"{hid}.md")
    assert board_mod.evidence_families(card) == {"anthropic"}          # review rows and other sections ignored
    review = dag.Block(number=1, title="t", state="open", block="cross_review", hypothesis="H-099")
    assert "produced evidence" in board_mod.ineligible_reason(review, "anthropic")
    assert board_mod.ineligible_reason(review, "openai") is None
    assert "author" in board_mod.ineligible_reason(review, "google")
    # every non-author family ran evidence: fall back to the author-only rule rather than block the review forever
    (repo / "ledger" / "H-099.md").write_text(card.replace(rows, rows.replace("cross_review", "rebuttal")),
                                              encoding="utf-8")
    assert board_mod.ineligible_reason(review, "anthropic") is None


def test_evidence_families_read_every_remote_copy_of_the_card(tmp_path, monkeypatch):
    """Friction #80, second incident: the first remote branch with the card was a daemon results branch holding a
    stale copy without rows (autoresearch/results/... sorts before h/...), so the check saw no evidence."""
    import board as board_mod

    repo = tmp_path / "repo"
    _git("init", "-q", str(repo), cwd=tmp_path)
    _git("config", "user.email", "t@t", cwd=repo)
    _git("config", "user.name", "t", cwd=repo)
    (repo / "ledger").mkdir()
    head = "---\nid: H-099\nfamily: google\n---\n## 3. Block History & Evidence Table\n\n| Block | Issue | Agent (family) |\n|---|---|---|\n"
    for branch, body in (("h/H-099-x", head + "| subset_experiment | #53 | claude (anthropic) |\n"),
                         ("autoresearch/results/block-53-1", head)):
        (repo / "ledger" / "H-099.md").write_text(body, encoding="utf-8")
        _git("add", ".", cwd=repo)
        _git("commit", "-qm", branch, cwd=repo)
        _git("update-ref", f"refs/remotes/origin/{branch}", "HEAD", cwd=repo)
    (repo / "ledger" / "H-099.md").unlink()                              # card not in this checkout
    monkeypatch.setattr(ledger, "ROOT", repo)
    assert len(ledger.remote_card_texts("H-099", repo)) == 2 and ledger.remote_card_text("H-099", repo) == head
    review = dag.Block(number=1, title="t", state="open", block="cross_review", hypothesis="H-099")
    assert "produced evidence" in board_mod.ineligible_reason(review, "anthropic")
    assert board_mod.ineligible_reason(review, "openai") is None


def test_spawn_with_missing_dependency_says_so_not_budget(remote_pair, tmp_path):
    """Friction #32: a dependency the issue list does not show yet must not be reported as Invariant 2."""
    bare, _ = remote_pair
    env = dict(_board_env(tmp_path, bare))
    r = _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", "x", "--depends-on", "99")
    assert r.returncode == 2 and "not found in the DAG" in r.stdout and "Invariant 2" not in r.stdout, r.stdout


def test_a_long_spawn_goal_reaches_the_next_prompt_whole(remote_pair, tmp_path):
    """Friction #128: issue titles are cut at 250 chars, so a longer goal must also be kept in the issue body,
    which `next` prints."""
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    goal = "measure " + "x" * 300 + " then KILL-IF-NO-GAIN"
    assert _board(env, "spawn", "--block", "critic_triage", "--hypothesis", "H-007", "--goal", goal).returncode == 0
    r = _board(env, "next", "--cpu-only")
    assert r.returncode == 0 and "claimed #1" in r.stdout, r.stdout + r.stderr
    assert "KILL-IF-NO-GAIN" in r.stdout, r.stdout


def test_no_planning_while_gpu_experiments_are_pending(remote_pair, tmp_path):
    """Untested ideas are backlog too: with two GPU experiments claimed (running or queued) by others, an idle agent
    must not spawn yet another idea_evolver."""
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    for g in ("a", "b"):
        assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", g).returncode == 0
    for n in ("1", "2"):
        assert _board(env, "claim", n, user="bob", agent="antigravity", family="google").returncode == 0
    r = _board(env, "next")
    assert r.returncode == 1 and "spawned" not in r.stdout, r.stdout + r.stderr

def test_run_refuses_a_block_held_by_another_agent_of_the_same_human(remote_pair, tmp_path):
    """Claude Code and Antigravity run as the same human on one host: one must not launch the other's job."""
    bare, _ = remote_pair
    env = _board_env(tmp_path, bare)
    assert _board(env, "spawn", "--block", "subset_experiment", "--hypothesis", "H-007", "--goal", "g").returncode == 0
    assert _board(env, "claim", "1", agent="antigravity", family="google").returncode == 0
    r = _board(env, "run", "--detach", "1", "--", "python", "experiments/eval.py", "proxy", "--skill", "x.json")
    assert r.returncode == 2 and "other agent 'antigravity'" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("script,ok", [
    ("run.py", True), ("experiments/eval.py", True), ("experiments/H-027/sample_traces.py", True),
    ("experiments/H-027/sub/x.py", False), ("experiments/H-27/x.py", False), ("experiments/H-027/../../evil.py", False),
    ("thoughtform/cli.py", False), ("experiments/H-027/X.py", False),
])
def test_daemon_whitelist_accepts_hypothesis_research_scripts(script, ok):
    from boardlib.runner import check_argv
    if ok:
        assert check_argv(["python", script, "--x"])[1] == script
    else:
        with pytest.raises(ValueError):
            check_argv(["python", script])


@pytest.mark.parametrize("module", ["gitrefs", "runner"])
def test_git_network_calls_time_out_instead_of_hanging(module, monkeypatch, tmp_path):
    """A dead connection must not block the daemon forever (friction #64: GitHub outage, fetch never returned):
    network git commands get a timeout and a timeout becomes an ordinary git error; local commands get none."""
    import subprocess as sp

    from boardlib import gitrefs as gr
    from boardlib import runner as rn

    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd[1], kw.get("timeout")))
        if cmd[1] in ("fetch", "push", "ls-remote"):
            raise sp.TimeoutExpired(cmd, kw.get("timeout"))
        return sp.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(gr.subprocess, "run", fake_run)
    monkeypatch.setattr(rn.subprocess, "run", fake_run)
    call = (lambda *a: gr.RefStore(tmp_path, "origin")._git(*a)) if module == "gitrefs" else \
        (lambda *a: rn._git(*a, cwd=tmp_path))
    for net in (("fetch", "origin", "x"), ("push", "origin", "x"), ("ls-remote", "origin")):
        with pytest.raises((gr.GitError, RuntimeError), match="timed out"):
            call(*net)
    call("status")
    timeouts = dict(seen)
    assert all(timeouts[c] and timeouts[c] <= 600 for c in ("fetch", "push", "ls-remote"))
    assert timeouts["status"] is None


def test_running_job_survives_git_errors_in_lease_renewal_and_preempt_checks(tmp_path, monkeypatch):
    """Friction #83: #58 ran 2.8 h, then one 'git ls-remote refs/preempt/* timed out' escaped run_with_lease, the
    daemon marked it failed and removed its worktree while the child still ran. Transient git errors in the
    monitor loop must be logged and retried; the job must finish with its own return code."""
    from boardlib import runner as rn

    monkeypatch.setattr(rn, "POLL_S", 0.05)
    monkeypatch.setattr(rn, "PREEMPT_POLL_S", 0.05)
    monkeypatch.setattr(rn, "SESSION", tmp_path)
    calls = {"n": 0}

    class FlakyStore:
        def _boom(self, *a, **k):
            calls["n"] += 1
            raise gitrefs.GitError("git ls-remote origin refs/preempt/* timed out after 180s")
        update = renew = get = _boom

    logs = []
    res = rn.run_with_lease(FlakyStore(), node_id="shared-1", block=58,
                            argv=[sys.executable, "-c", "import time; time.sleep(1.0); raise SystemExit(0)"],
                            cwd=tmp_path, lease_ttl=0.3, lock_ttl=None, renew_lock=False, owner_agnostic=True,
                            log=logs.append)
    assert res.returncode == 0 and not res.preempted
    assert calls["n"] >= 3 and any("job keeps running" in m for m in logs)


def test_daemon_survives_git_errors_between_jobs(monkeypatch):
    """Friction #83: shared-1's daemon died on 'couldn't find remote ref refs/leases/node-shared-1' (lease released
    between listing and fetching) and on a GitHub connect timeout, leaving the node unserved. The loop logs and
    polls again."""
    from boardlib import runner as rn

    calls, logs = {"n": 0}, []

    class FlakyStore:
        def get(self, ref):
            calls["n"] += 1
            if calls["n"] < 3:
                raise gitrefs.GitError("git fetch origin +refs/leases/node-shared-1 failed: couldn't find remote ref")
            raise KeyboardInterrupt  # third poll: stop the test loop

    monkeypatch.setattr(rn.time, "sleep", lambda s: None)
    with pytest.raises(KeyboardInterrupt):
        rn.daemon_loop(FlakyStore(), "shared-1", 600, interval=0.0, log=logs.append)
    assert calls["n"] == 3 and sum("polling again" in m for m in logs) == 2


def test_monitor_crash_never_leaves_an_orphaned_job(tmp_path, monkeypatch):
    """If anything else escapes the monitor loop, the child is stopped before the error propagates."""
    from boardlib import runner as rn

    monkeypatch.setattr(rn, "POLL_S", 0.05)
    monkeypatch.setattr(rn, "SESSION", tmp_path)
    started = []
    real_popen = subprocess.Popen

    def popen(*a, **k):
        started.append(real_popen(*a, **k))
        return started[-1]

    class BrokenStore:
        def update(self, *a, **k):
            raise ValueError("bug")

        get = apply = update            # owner-agnostic renewal reads then CAS-applies (review #118)

    monkeypatch.setattr(rn.subprocess, "Popen", popen)
    with pytest.raises(ValueError):
        rn.run_with_lease(BrokenStore(), node_id="n", block=1, argv=[sys.executable, "-c", "import time; time.sleep(60)"],
                          cwd=tmp_path, lease_ttl=0.1, lock_ttl=None, renew_lock=False, owner_agnostic=True,
                          log=lambda m: None)
    assert started and started[0].poll() is not None


def test_daemon_git_retry_survives_a_five_minute_outage(monkeypatch):
    """Review #70: immediate network errors for 300 s (simulated clock) must not exhaust the retries,
    for the job fetch nor the results push; only an outage longer than the window propagates."""
    from boardlib import runner as rn

    clock = [0.0]
    monkeypatch.setattr(rn.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rn.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    def outage(until):
        def fake(*args, cwd=None, check=True):
            clock[0] += 1.0  # an immediate failure still costs a little time
            if clock[0] < until:
                raise RuntimeError(f"git {args[0]}: ssh: connect to host github.com port 22: Connection timed out")
            return f"{args[0]} ok"
        return fake

    for cmd in ("fetch", "push"):
        clock[0] = 0.0
        monkeypatch.setattr(rn, "_git", outage(300.0))
        assert rn._git_retry(cmd, "origin", "x", log=lambda m: None) == f"{cmd} ok"
        assert 300.0 <= clock[0] < 400.0
    clock[0] = 0.0
    monkeypatch.setattr(rn, "_git", outage(1e9))
    with pytest.raises(RuntimeError, match="Connection timed out"):
        rn._git_retry("push", "origin", "x", log=lambda m: None)
    assert rn.git_retry_window() - 60.0 <= clock[0] <= rn.git_retry_window() + 1.0


def test_never_lease_an_unreachable_owner_node_while_shared_gpus_can_queue():
    """Friction #68: with both shared GPUs busy, run leased the owner's Colab node (owner_only, no hosts, no daemon):
    the job could never start. An owner_only node without hosts is reachable only from that machine itself."""
    colab = compute.Node("virgile-colab", 16, "cloud_paid", "owner_only", owner="alice")
    home = compute.Node("alice-pc", 8, "free_local", "owner_only", owner="alice", hosts=["alice-pc"])
    shared = compute.Node("shared-0", 24, "shared", "shared_pool", canonical_certified=True)
    assert not compute.reachable(colab, local=False)
    assert compute.reachable(colab, local=True)            # running on Colab itself (AUTORESEARCH_NODE)
    assert compute.reachable(home, local=False) and compute.reachable(shared, local=False)
    req = {"gpu": True, "min_vram_gb": 16, "validity_mode": "proxy", "priority": 80}
    pool = [n for n in (colab, shared) if compute.reachable(n, local=False)]
    m = compute.match(req, pool, {"shared-0": {"block": 9}}, "alice")
    assert m.action == "wait" and compute.queue_target(req, pool, "alice", {"shared-0": 1}).id == "shared-0"


def _board_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("board_cli_under_test", BOARD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_wait_survives_a_transient_github_error(monkeypatch):
    """Friction #138: one 'TLS handshake timeout' from `gh issue list` ended `next --wait` after 50 min; the wait
    loop must log it and poll again. A failure that never clears is still raised at the deadline."""
    import types
    b = _board_module()
    calls = []

    def flaky(args, s):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("gh issue list failed: Post https://api.github.com/graphql: net/http: TLS handshake timeout")
        return {"block": 7}, {"paused": False}

    monkeypatch.setattr(b, "try_claim", flaky)
    monkeypatch.setattr(b.time, "sleep", lambda _s: None)
    args = types.SimpleNamespace(interval=0.0)
    claim, _ = b.wait_for_claim(args, None, 60)
    assert claim == {"block": 7} and len(calls) == 2

    def down(args, s):
        raise RuntimeError("gh issue list failed: TLS handshake timeout")

    monkeypatch.setattr(b, "try_claim", down)
    with pytest.raises(RuntimeError):
        b.wait_for_claim(args, None, 0.001)
