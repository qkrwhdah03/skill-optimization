"""The plain runner: initial_prompts() -> Evaluator -> update(results, history) -> Evaluator -> ...

Every round evaluates the ``train`` split of every benchmark (no limit).

No scoring, ranking, selection or final evaluation: it stops when ``update`` returns ``[]`` or after
``max_iterations`` updates. Every decision belongs to the user's ``Optimizer``.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Callable

from thoughtform.evaluator import Evaluator, SkillEvaluation
from thoughtform.logs import preview
from thoughtform.skills import Skill

from .base import Optimizer

TRAIN_SPLIT: str = "train"

logger = logging.getLogger(__name__)


@dataclass
class LoopResult:
    history: list[list[SkillEvaluation]]  # every evaluated round, index 0 = initial prompts
    stop_reason: str  # "max_iterations" | "empty_update" | "preempted"


def _check_prompts(prompts, where: str) -> list[Skill]:
    if not isinstance(prompts, (list, tuple)):
        raise TypeError(f"{where} must return a list of Skill, got {type(prompts).__name__}")
    seen: set[str] = set()
    for i, skill in enumerate(prompts):
        if not isinstance(skill, Skill):
            raise TypeError(f"{where} returned a non-Skill at index {i}: {type(skill).__name__}")
        if skill.id in seen:
            raise ValueError(f"{where} returned duplicate skill id '{skill.id}'")
        seen.add(skill.id)
    return list(prompts)


def _log_prompts(prompts: list[Skill]) -> None:
    for skill in prompts:
        logger.info(f"  new prompt {skill.id}: {preview(skill.instruction)}")
        logger.debug(f"prompt {skill.id} full instruction: {skill.instruction}")


def optimize(
    optimizer: Optimizer,
    evaluator: Evaluator,
    max_iterations: int,
    *,
    on_round: Callable[[int, list[SkillEvaluation]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> LoopResult:
    """Run the loop on the ``train`` split; ``update`` is called at most ``max_iterations`` times.

    ``should_stop`` is checked after each saved round (round boundary = checkpoint); if it returns True the loop
    stops with ``stop_reason="preempted"`` (used by the autoresearch board for soft GPU preemption).
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError(f"max_iterations must be an int >= 0, got {max_iterations!r}")

    prompts = _check_prompts(optimizer.initial_prompts(), "initial_prompts()")
    if not prompts:
        raise ValueError("initial_prompts() returned no skills")
    logger.info(f"initial prompts: {len(prompts)}")
    _log_prompts(prompts)

    history: list[list[SkillEvaluation]] = []
    index = 0
    while True:
        logger.info(f"round {index}/{max_iterations}: evaluating {len(prompts)} prompts on split {TRAIN_SPLIT}")
        results = evaluator.evaluate(prompts, TRAIN_SPLIT)
        if on_round is not None:
            on_round(index, results)
        if index >= max_iterations:
            history.append(results)
            return _stop(history, "max_iterations")
        if should_stop is not None and should_stop():
            history.append(results)
            return _stop(history, "preempted")
        logger.info(f"round {index}: optimizer generating new prompts ...")
        started = time.perf_counter()
        updated = optimizer.update(results, list(history))
        secs = time.perf_counter() - started
        prompts = _check_prompts(updated, "update()")
        logger.info(f"round {index}: optimizer returned {len(prompts)} prompts in {secs:.1f}s")
        _log_prompts(prompts)
        history.append(results)
        if not prompts:
            return _stop(history, "empty_update")
        index += 1


def _stop(history: list[list[SkillEvaluation]], stop_reason: str) -> LoopResult:
    logger.info(f"stop: {stop_reason} after {len(history)} rounds")
    return LoopResult(history=history, stop_reason=stop_reason)
