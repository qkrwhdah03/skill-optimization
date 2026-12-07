"""Capability-based compute matcher (deterministic; runs before any LLM or GPU work).

Nodes (``.research/compute.yaml``) declare capabilities; each block declares what *this step* needs
(``requires: {gpu, min_vram_gb, validity_mode, priority, checkpointable, min_compute_capability}``).
``match`` applies four rules:

1. Best-fit bin-packing: among eligible idle nodes, the smallest ``vram_gb`` that fits.
2. Cost-aware escalation: strict tier order ``free_local -> shared -> cloud_paid`` (best fit within a tier).
3. Idle work-stealing: any non-canonical block may lease an idle shared GPU, unless a canonical_eval is waiting
   and that GPU is the only certified node able to serve it.
4. Soft preemption: a canonical block with no idle certified node may preempt a certified node leased by a
   lower-priority *checkpointable* block (``refs/preempt/node-<id>``).

If nothing fits, the result carries adaptation hints (downscale to a smaller idle GPU, or hand off to a CPU block).
"""
from __future__ import annotations

from dataclasses import dataclass, field

TIERS: tuple[str, ...] = ("free_local", "shared", "cloud_paid")


@dataclass
class Node:
    id: str
    vram_gb: float
    cost_tier: str = "free_local"
    access: str = "owner_only"          # owner_only | shared_pool
    owner: str | None = None
    canonical_certified: bool = False
    compute_capability: float = 0.0
    gpu: str = ""
    hosts: list[str] = field(default_factory=list)
    enabled: bool = True
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Node":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        known["hosts"] = list(d.get("hosts") or [])
        return cls(**known)


@dataclass
class Match:
    node: Node | None
    action: str                          # "lease" | "preempt" | "wait" | "cpu"
    reason: str
    preempt_holder: dict | None = None   # lease payload of the job asked to yield
    hints: list[str] = field(default_factory=list)


def load_nodes(cfg: dict) -> list[Node]:
    return [Node.from_dict(n) for n in (cfg.get("nodes") or []) if n.get("enabled", True)]


def stand_in_for(nodes: list[Node], node_id: str) -> frozenset[str]:
    """Ids of the other shared_pool nodes whose queued jobs ``node_id`` may run when it is free (friction #109: a
    job queued for a busy GPU waited hours next to an idle twin). The stand-in must itself be shared_pool and at
    least match the original on VRAM and compute capability, and be canonical_certified if the original is."""
    me = next((n for n in nodes if n.id == node_id), None)
    if me is None or me.access != "shared_pool":
        return frozenset()
    return frozenset(n.id for n in nodes if n.id != me.id and n.access == "shared_pool" and n.vram_gb <= me.vram_gb
                     and n.compute_capability <= me.compute_capability
                     and (me.canonical_certified or not n.canonical_certified))


def can_use(node: Node, user: str) -> bool:
    return node.access == "shared_pool" or node.owner in (None, user)


def reachable(node: Node, local: bool) -> bool:
    """Can a job for ``node`` start from here? Shared nodes run a daemon; an owner's machine listed with ``hosts``
    is expected to run one; an owner_only node without hosts (e.g. a Colab notebook) only from that machine itself
    (``AUTORESEARCH_NODE``). Leasing an unreachable node would park the job forever (friction #68)."""
    return local or node.access == "shared_pool" or bool(node.hosts)


def _tier(node: Node) -> int:
    return TIERS.index(node.cost_tier) if node.cost_tier in TIERS else len(TIERS)


def _fits(node: Node, req: dict) -> bool:
    if node.vram_gb < float(req.get("min_vram_gb", 0) or 0):
        return False
    if node.compute_capability and float(req.get("min_compute_capability", 0) or 0) > node.compute_capability:
        return False
    if req.get("validity_mode") == "canonical" and not node.canonical_certified:
        return False
    return True


def rank(nodes: list[Node]) -> list[Node]:
    """Rules 1+2: cost tier first, then smallest VRAM (best fit), then id for determinism."""
    return sorted(nodes, key=lambda n: (_tier(n), n.vram_gb, n.id))


def queue_target(req: dict, nodes: list[Node], user: str, backlog: dict[str, int], *,
                 only: str | None = None) -> Node | None:
    """Node to queue a GPU job on when none is idle: a fitting node with a daemon (not a teammate's own machine),
    shortest backlog (running + queued) first, then best fit. None when no node could ever run it."""
    fitting = [n for n in nodes if can_use(n, user) and _fits(n, req) and n.access == "shared_pool"
               and only in (None, n.id)]
    if not fitting:
        return None
    return sorted(fitting, key=lambda n: (backlog.get(n.id, 0), _tier(n), n.vram_gb, n.id))[0]


def match(req: dict, nodes: list[Node], leases: dict[str, dict], user: str, *,
          canonical_waiting: bool = False, allowed_tiers: tuple[str, ...] = TIERS,
          only: str | None = None) -> Match:
    """Pick a node for a block. ``leases``: ``{node_id: live lease payload}``."""
    if not req.get("gpu"):
        return Match(None, "cpu", "CPU block: no GPU lease needed")
    usable = [n for n in nodes if can_use(n, user) and n.cost_tier in allowed_tiers and (only in (None, n.id))]
    fitting = [n for n in usable if _fits(n, req)]
    idle = [n for n in fitting if n.id not in leases]
    canonical = req.get("validity_mode") == "canonical"

    if not canonical and canonical_waiting:
        # Rule 3 guard: keep idle certified shared GPUs for the waiting canonical_eval if they are the only ones.
        certified_idle = [n for n in idle if n.canonical_certified]
        if len(certified_idle) <= 1:
            idle = [n for n in idle if not (n.canonical_certified and n.access == "shared_pool")] or []

    if idle:
        best = rank(idle)[0]
        why = f"best fit: {best.id} ({best.vram_gb:g} GB, {best.cost_tier}) for min_vram_gb={req.get('min_vram_gb', 0)}"
        if best.access == "shared_pool" and not canonical:
            why += " [work-stealing idle shared GPU]"
        return Match(best, "lease", why)

    if canonical:
        # Rule 4: preempt the lowest-priority checkpointable job on a certified node.
        victims = []
        for n in fitting:
            lease = leases.get(n.id)
            if not lease or not lease.get("checkpointable"):
                continue
            if int(lease.get("priority", 50)) >= int(req.get("priority", 100)):
                continue
            victims.append((int(lease.get("priority", 50)), _tier(n), n.vram_gb, n, lease))
        if victims:
            victims.sort(key=lambda v: v[:3])
            _, _, _, n, lease = victims[0]
            return Match(n, "preempt", f"preempt {n.id}: block #{lease.get('block')} "
                                       f"(priority {lease.get('priority', 50)}, checkpointable)", preempt_holder=lease)

    hints = []
    smaller = rank([n for n in usable if n.id not in leases and not _fits(n, req)])
    if smaller:
        s = smaller[0]
        hints.append(f"downscale: {s.id} is idle with {s.vram_gb:g} GB (e.g. qwen3-4b instead of 8b, lower "
                     "evaluator.batch_size or max_tokens, fewer benchmarks) and set min_vram_gb accordingly")
    hints.append("handoff: leave this GPU block queued and claim a CPU block (`board.py next --cpu-only`)")
    busy = ", ".join(f"{nid} (#{lp.get('block')} by {lp.get('owner')})" for nid, lp in sorted(leases.items()))
    return Match(None, "wait", f"no idle node fits {req}; busy: {busy or 'none'}", hints=hints)
