"""Baseline reasoning styles expressed as skills: ready-made skills an Optimizer may use.

- ``direct``: answer without explicit intermediate steps.
- ``cot``: zero-shot Chain-of-Thought (Kojima et al., 2022).
- ``cod``: Chain of Draft (Xu et al., 2025).
- ``sot``: Sketch-of-Thought-style prompt (Aytes et al., 2025). Single zero-shot instruction folding its three
  paradigms (Conceptual Chaining, Chunked Symbolism, Expert Lexicons) together; no paradigm router or exemplars.
- ``symbolic``: manually specified symbolic reasoning (variables, equations, logical operators, state transitions).
"""
from __future__ import annotations

from .skills import Skill

BASELINE_NAMES: tuple[str, ...] = ("direct", "cot", "cod", "sot", "symbolic")

_INSTRUCTIONS: dict[str, str] = {
    "direct": "Answer the question directly. Do not explain.",
    "cot": "Let's think step by step.",
    "cod": "Think step by step, but only keep a minimum draft for each thinking step, with 5 words at most.",
    "sot": (
        "Reason with compact sketches, not full sentences. For calculations, write only variables, equations, "
        "and results (e.g. 3*4 = 12). For logic or multi-hop questions, link key concepts with arrows "
        "(A -> B -> C). Use domain shorthand and abbreviations."
    ),
    "symbolic": (
        "Write your reasoning only in symbolic notation: define variables, then use equations, logical operators "
        "(&, |, ~, ->), sets, and state transitions (s0 -> s1). No natural-language sentences."
    ),
}


def get_baseline(name: str) -> Skill:
    if name not in _INSTRUCTIONS:
        raise KeyError(f"unknown baseline '{name}'; available: {', '.join(BASELINE_NAMES)}")
    return Skill(id=name, instruction=_INSTRUCTIONS[name], few_shot=[], metadata={"baseline": True})
