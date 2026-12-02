"""Single command-line entry point (``run.py``): the optimize loop, or ``--eval-only``.

Wiring and saving only. The loop is ``initial_prompts()`` -> Evaluator -> ``update(results, history)`` -> ... on
split ``train`` until ``update`` returns ``[]`` or ``max_iterations`` updates; the algorithm is the configured
``optimizer:`` class, measurements come from ``thoughtform.evaluator``. Every round is saved under ``rounds/<NNN>/``.
``--eval-only --split <split>`` evaluates skills on any other split (val, test, heldout, ...).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from .baselines import BASELINE_NAMES, get_baseline
from .config import load_config, read_raw_config, resolve_path
from .evaluator import BenchmarkSpec, EvalResult, Evaluator, SkillEvaluation, build_benchmark_specs
from .llm import BaseLLM, build_role_llms
from .llm.base import UsageSnapshot
from .logs import LEVELS, setup_logging
from . import report as run_report
from .optimizer import build_optimizer, optimize
from .runlog import RunDir, set_seed
from .skills import Skill

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: str = "configs/config.yaml"

MOCK_OPTIMIZER_RESPONSES: tuple[str, ...] = (
    "<skill>Solve it step by step, keeping each step short.</skill>",
    "<skill>Write only the essential computations, then the answer.</skill>",
    "<skill>Compute directly and state the final answer.</skill>",
)

# Per-benchmark overrides for --mock: bundled sample data, tiny splits.
_MOCK_BENCHMARK_OVERRIDES: dict[str, list[tuple[str, str]]] = {
    "gsm8k": [("source", "local"), ("data_dir", "data/sample/gsm8k"), ("train", "4"), ("val", "2")],
    "bbh": [
        ("source", "local"),
        ("data_dir", "data/sample/bbh"),
        ("tasks", "all"),
        ("train", "2"),
        ("val", "2"),
    ],
    "math500": [("source", "local"), ("data_dir", "data/sample/math500"), ("train", "2"), ("val", "2")],
    "aime2024": [("source", "local"), ("data_dir", "data/sample/aime2024")],
    "aime2025": [("source", "local"), ("data_dir", "data/sample/aime2025")],
    "amc2023": [("source", "local"), ("data_dir", "data/sample/amc2023")],
    "bbeh": [
        ("source", "local"),
        ("data_dir", "data/sample/bbeh"),
        ("tasks", "all"),
        ("train", "2"),
        ("val", "2"),
    ],
    "musr": [
        ("source", "local"),
        ("data_dir", "data/sample/musr"),
        ("tasks", "all"),
        ("train", "2"),
        ("val", "2"),
    ],
    "folio": [("source", "local"), ("data_dir", "data/sample/folio"), ("train", "2"), ("val", "2")],
    "lsat_ar": [("source", "local"), ("data_dir", "data/sample/lsat_ar"), ("train", "2"), ("val", "2")],
    "strategyqa": [("source", "local"), ("data_dir", "data/sample/strategyqa"), ("train", "2"), ("val", "2")],
    "mmlu_pro": [
        ("source", "local"),
        ("data_dir", "data/sample/mmlu_pro"),
        ("categories", "all"),
        ("train", "2"),
        ("val", "2"),
    ],
}


def mock_overrides(config: dict) -> list[str]:
    """``--set`` strings that turn the real config into a no-GPU mock run (derived from the RAW config)."""
    out = [
        "llm.target.preset=mock",
        "llm.optimizer.preset=mock",
        f"llm.optimizer.responses={json.dumps(list(MOCK_OPTIMIZER_RESPONSES))}",
        "evaluator.batch_size=16",
        "max_iterations=2",
        "run.name=mock",
    ]
    benchmarks = (config or {}).get("benchmarks")
    if isinstance(benchmarks, dict):  # anything else: build_benchmark_specs raises the clear error later
        for bkey, entry in benchmarks.items():
            name = entry.get("name", bkey) if isinstance(entry, dict) else bkey
            for opt, value in _MOCK_BENCHMARK_OVERRIDES.get(name, []):
                out.append(f"benchmarks.{bkey}.{opt}={value}")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Optimize reasoning skills for a fixed target LLM (or only evaluate skills with --eval-only).",
    )
    p.add_argument("--config", default=DEFAULT_CONFIG, help=f"path to the YAML config (default {DEFAULT_CONFIG})")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set max_iterations=5 (repeatable)",
    )
    p.add_argument("--mock", action="store_true", help="no GPU: mock model presets + bundled sample data")
    p.add_argument("--eval-only", action="store_true", help="only evaluate skills (no optimization)")
    p.add_argument("--skills", nargs="+", default=None, help="[--eval-only] baseline names or skill json paths")
    p.add_argument("--split", default=None, help="[--eval-only] split: train, val, test or heldout")
    p.add_argument("--limit", type=int, default=None, help="[--eval-only] max items per benchmark")
    log = p.add_mutually_exclusive_group()
    log.add_argument(
        "--log-level",
        dest="log_level",
        type=str.upper,
        choices=LEVELS,
        default="INFO",
        metavar="LEVEL",
        help=f"terminal log level: {', '.join(LEVELS)} (default INFO; logs go to stderr)",
    )
    log.add_argument("-v", "--verbose", dest="log_level", action="store_const", const="DEBUG", help="= --log-level DEBUG")
    log.add_argument("-q", "--quiet", dest="log_level", action="store_const", const="WARNING", help="= --log-level WARNING")
    return p


def _fmt(r: EvalResult) -> str:
    return (
        f"{r.skill_id:<24} {r.benchmark:<12} acc={r.accuracy:.3f}  out_tok={r.avg_output_tokens:8.1f}  "
        f"think_tok={r.avg_reasoning_tokens:8.1f}  total_tok={r.avg_total_tokens:8.1f}  n={r.n}"
    )


def _log_evaluation(ev: SkillEvaluation, prefix: str | None = None) -> None:
    for r in ev.results.values():
        logger.info(f"{ev.split if prefix is None else prefix} | {_fmt(r)}")


def _fmt_usage(u: UsageSnapshot) -> str:
    return (
        f"calls={u.calls} input={u.input_tokens} output={u.output_tokens} reasoning={u.reasoning_tokens} "
        f"total={u.total_tokens} time={u.latency:.1f}s"
    )


def _benchmark_configs(cfg: dict) -> dict:
    if cfg.get("benchmarks") is None:
        if "benchmark" in cfg:
            raise ValueError(
                "config key 'benchmark:' is no longer supported; use the mapping form instead: "
                "benchmarks: {<name>: {...}}"
            )
        raise ValueError("config is missing 'benchmarks:' (a mapping keyed by benchmark name: {<name>: {...}})")
    return cfg["benchmarks"]


def _prepare_run(cfg: dict, bench_cfgs: dict, suffix: str = "") -> tuple[list[BenchmarkSpec], RunDir]:
    """Build the benchmark specs (config errors before any LLM is built), seed, and create the run dir."""
    seed = int(cfg.get("seed", 0))
    specs = build_benchmark_specs(bench_cfgs, seed)
    set_seed(seed)
    run_cfg = cfg.get("run", {}) or {}
    run = RunDir(run_cfg.get("root", "runs"), f"{run_cfg.get('name', 'run')}{suffix}", cfg)
    return specs, run


def _vram_budget(cfg: dict) -> float | None:
    return (cfg.get("hardware", {}) or {}).get("vram_gb")


def _save_usage(run: RunDir, llms: dict[str, BaseLLM]) -> dict[str, UsageSnapshot]:
    """Snapshot each role's usage and write ``usage/<role>.json``; returns the snapshots."""
    snapshots = {role: llm.usage.snapshot() for role, llm in llms.items()}
    for role, snapshot in snapshots.items():
        run.save_usage(role, snapshot)
    return snapshots


def _loop_settings(cfg: dict) -> tuple[dict, int]:
    """Validate ``optimizer:`` and ``max_iterations`` (before any LLM is built)."""
    if "optimize" in cfg:
        raise ValueError(
            "config section 'optimize:' is no longer supported; use top-level 'optimizer: {name: ...}' "
            "and 'max_iterations: N' instead"
        )
    opt_cfg = cfg.get("optimizer")
    if not isinstance(opt_cfg, dict) or not isinstance(opt_cfg.get("name"), str):
        raise ValueError(f"config 'optimizer' must be a mapping with a 'name' key, got {opt_cfg!r}")
    max_iterations = cfg.get("max_iterations")
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations < 0:
        raise ValueError(f"config 'max_iterations' must be an int >= 0, got {max_iterations!r}")
    return opt_cfg, max_iterations


def _write_report(path: Path) -> None:
    """(Re)write ``<run>/report.html``; a failure is a WARNING, never fatal to the run."""
    try:
        run_report.write_report(path)
    except Exception as exc:
        logger.warning(f"report not written: {exc}")


def preempt_requested() -> bool:
    """True when the autoresearch board asked this run to yield its GPU (``AUTORESEARCH_PREEMPT_FILE`` exists)."""
    flag = os.environ.get("AUTORESEARCH_PREEMPT_FILE")
    return bool(flag) and Path(flag).exists()


def run_loop(cfg: dict) -> Path:
    """Run the optimize loop on split ``train``, saving every round; returns the run dir."""
    bench_cfgs = _benchmark_configs(cfg)
    opt_cfg, max_iterations = _loop_settings(cfg)
    specs, run = _prepare_run(cfg, bench_cfgs)

    llms = build_role_llms(cfg["llm"], _vram_budget(cfg))
    target, optimizer_llm = llms["target"], llms["optimizer"]
    roles = {"target": target, "optimizer": optimizer_llm}
    evaluator = Evaluator(target, specs, **(cfg.get("evaluator") or {}))
    optimizer = build_optimizer(opt_cfg, optimizer_llm)

    def on_round(index: int, evaluations: list[SkillEvaluation]) -> None:
        rd = run.save_round(index, evaluations)
        usage = _save_usage(run, roles)
        run.save_json(
            str((rd / "usage.json").relative_to(run.path)),
            {role: snapshot.to_dict() for role, snapshot in usage.items()},
        )
        for ev in evaluations:
            _log_evaluation(ev, f"round {index}")
        _write_report(run.path)

    logger.info(f"run dir: {run.path}")
    result = optimize(optimizer, evaluator, max_iterations, on_round=on_round, should_stop=preempt_requested)

    run.save_json(
        "run.json",
        {"rounds": len(result.history), "stop_reason": result.stop_reason, "max_iterations": max_iterations},
    )
    usage = _save_usage(run, roles)
    _write_report(run.path)
    logger.info(f"finished: stop_reason={result.stop_reason} rounds={len(result.history)}")
    for role, snapshot in usage.items():
        logger.info(f"usage {role}: {_fmt_usage(snapshot)}")
    logger.info(f"run dir: {run.path}")
    return run.path


def _resolve_skill(spec: str) -> Skill:
    if spec in BASELINE_NAMES:
        return get_baseline(spec)
    path = resolve_path(spec)
    if path.is_file():
        with open(path, "r", encoding="utf-8") as f:
            return Skill.from_dict(json.load(f))
    raise ValueError(f"'{spec}' is neither a baseline ({', '.join(BASELINE_NAMES)}) nor a skill json file")


def run_eval_only(cfg: dict) -> Path:
    """Evaluate ``cfg["eval"]["skills"]`` on split ``eval.split`` (default test) of every benchmark providing it."""
    bench_cfgs = _benchmark_configs(cfg)
    ev_cfg = cfg.get("eval") or {}
    if "stage" in ev_cfg:
        raise ValueError(
            "config key 'eval.stage' is no longer supported; use 'eval.split' (train, val, test or heldout)"
        )
    skills = [_resolve_skill(str(s)) for s in (ev_cfg.get("skills") or list(BASELINE_NAMES))]
    split = str(ev_cfg.get("split") or "test")
    limit = ev_cfg.get("limit")

    specs, run = _prepare_run(cfg, bench_cfgs, "_eval")

    target = build_role_llms({"target": cfg["llm"]["target"]}, _vram_budget(cfg))["target"]
    evaluator = Evaluator(target, specs, **(cfg.get("evaluator") or {}))

    logger.info(f"run dir: {run.path}")
    evaluations = evaluator.evaluate(skills, split, limit) if evaluator.pooled else None
    summaries = []
    for i, skill in enumerate(skills, 1):
        logger.info(f"skill {i}/{len(skills)}: {skill.id}")
        evaluation = (
            evaluations[i - 1] if evaluations is not None else evaluator.evaluate_skill(skill, split, limit)
        )
        run.save_skill(skill, evaluation.skill_tokens)
        run.save_evaluation(evaluation)
        summaries.append(evaluation.summary())
        _log_evaluation(evaluation)
    run.save_json("summary.json", summaries)
    usage = _save_usage(run, {"target": target})
    logger.info(f"finished: {len(skills)} skills evaluated on split {split}")
    logger.info(f"usage target: {_fmt_usage(usage['target'])}")
    logger.info(f"run dir: {run.path}")
    return run.path


def main(argv: list[str] | None = None) -> Path:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    if not args.eval_only and (args.skills is not None or args.split is not None or args.limit is not None):
        parser.error("--skills/--split/--limit require --eval-only")

    overrides = list(args.overrides)
    if args.mock:
        overrides = mock_overrides(read_raw_config(args.config)) + overrides
    cfg = load_config(args.config, overrides)

    if args.eval_only:
        ev_cfg = cfg.get("eval") or {}
        if args.skills is not None:
            ev_cfg["skills"] = list(args.skills)
        if args.split is not None:
            ev_cfg["split"] = args.split
        if args.limit is not None:
            ev_cfg["limit"] = args.limit
        cfg["eval"] = ev_cfg
        return run_eval_only(cfg)
    return run_loop(cfg)
