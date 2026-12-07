"""H-034 on the Colab A100, checkpointed (a lost session costs at most one step; rerun the same command to resume).

    python experiments/H-034/pipeline.py calib                 # base model, decoding seed 0, on this GPU
    python experiments/H-034/pipeline.py train-gate --traces-ref <results branch of #97>
        -> fetch traces-v3 from #97 -> train LoRA v3 -> LoRA gate, one decoding seed per step (0, 1, 2)

Every step pushes its outputs to autoresearch/partial/block-<N> and is skipped if already there.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ckpt  # noqa: E402

REL = "experiments/H-034"
KEEP = [f"{REL}/evals", f"{REL}/lora"]


def step(name: str, args: list[str]) -> None:
    t = time.time()
    print(f"[H-034] === {name}: {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, *args], check=True)
    print(f"[H-034] === {name} done in {time.time() - t:.0f}s", flush=True)


def done(tag: str) -> bool:
    return any((HERE / "evals").glob(f"adherence-{tag}-*.json"))


def gate(tag: str, lora: Path | None, seed: int) -> None:
    if done(tag):
        print(f"[H-034] skip {tag} (already done)", flush=True)
        return
    extra = ["--base-only"] if lora is None else ["--lora", str(lora), "--no-base"]
    step(tag, [str(HERE / "eval_adherence.py"), "--tag", tag, "--gen-seeds", str(seed), *extra])
    ckpt.push(KEEP, tag)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("calib", "train-gate"))
    ap.add_argument("--traces-ref", default=None)
    ap.add_argument("--tag", default="v3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--traces", default="v3", help="comma-separated trace tags; missing ones (not v3) are sampled here")
    ap.add_argument("--per-bench", type=int, default=120)
    ap.add_argument("--sample-seed", type=int, default=1)
    ap.add_argument("--cot-frac", type=float, default=0.5, help="share of plain-cot rows in the SFT mix")
    ap.add_argument("--no-length-filter", action="store_true", help="v3b: ignore the stop rule and the length filter")
    ap.add_argument("--rep-only-from", default="", help="v6: tags allowed to supply representation-format examples")
    ap.add_argument("--relax-equations", action="store_true", help="v6b: also keep repfull equation traces passing equations_relaxed")
    a = ap.parse_args()
    ckpt.restore(KEEP + [f"{REL}/data"])  # data too: a restarted job must not resample
    if a.mode == "calib":
        gate("base-a100-g0", None, 0)
        return 0
    data = HERE / "data" / f"traces-{a.traces.split(',')[0]}.jsonl.gz"
    for tg in a.traces.split(","):
        if not (HERE / "data" / f"traces-{tg}.jsonl.gz").exists() and not a.traces_ref:
            if tg.startswith("v6c"):  # rewrites that keep the search, lenient filters, extra hard-item cot
                step(f"sample {tg}", [str(HERE / "sample_v6r.py"), "--tag", tg, "--from", "v6", "--search",
                                      "--lenient-answer", "--min-ratio", "0.15", "--max-think", "7000",
                                      "--extra-cot", "2", "--per-bench", str(a.per_bench), "--seed", str(a.sample_seed)])
            elif tg.startswith("v6r"):  # rewrites of correct cot into the five formats (after the v6 tag)
                step(f"sample {tg}", [str(HERE / "sample_v6r.py"), "--tag", tg, "--from", a.traces.split(",")[0],
                                      "--seed", str(a.sample_seed)])
            elif tg.startswith("v6"):  # representation traces at natural length (min_tokens forcing)
                step(f"sample {tg}", [str(HERE / "sample_v6.py"), "--tag", tg, "--per-bench", str(a.per_bench),
                                      "--seed", str(a.sample_seed)])
            elif tg.startswith("v5"):  # budget forcing + non-thinking rejection for the hard families
                step(f"sample {tg}", [str(HERE / "sample_v5.py"), "--tag", tg, "--per-bench", str(a.per_bench),
                                      "--seed", str(a.sample_seed)])
            elif tg.startswith("v4"):  # non-thinking format traces for the hard families
                step(f"sample {tg}", [str(HERE / "sample_v4.py"), "--tag", tg, "--per-bench", str(a.per_bench),
                                      "--seed", str(a.sample_seed)])
            else:
                step(f"sample {tg}", [str(HERE / "sample_v3.py"), "--tag", tg, "--per-bench", str(a.per_bench),
                                      "--k-inst", "3", "--k-cot", "1", "--seed", str(a.sample_seed)])
            ckpt.push(KEEP + [f"{REL}/data/traces-{tg}.jsonl.gz", f"{REL}/data/traces-{tg}.summary.json"], f"traces {tg}")
    if not data.exists():
        subprocess.run(["git", "fetch", "-q", "origin", a.traces_ref], cwd=HERE.parents[1], check=True)
        subprocess.run(["git", "checkout", "FETCH_HEAD", "--", f"{REL}/data"], cwd=HERE.parents[1], check=True)
    summ = json.loads((HERE / "data" / f"traces-{a.traces.split(',')[0]}.summary.json").read_text(encoding="utf-8"))
    print(f"[H-034] format-only: {summ['format_only']} stop rule: {summ['stop_rule']}", flush=True)
    if not summ["stop_rule"]["passed"] and not a.no_length_filter:
        print("[H-034] STOP RULE FAILED: not training", flush=True)
        return 0
    lora = HERE / "lora" / a.tag
    if not (lora / "adapter_model.safetensors").exists():
        step("train", [str(HERE / "train_lora.py"), "--traces", a.traces, "--tag", a.tag]
             + (["--no-length-filter"] if a.no_length_filter else []) + ["--cot-frac", str(a.cot_frac)]
             + (["--rep-only-from", a.rep_only_from] if a.rep_only_from else [])
             + (["--relax-equations"] if a.relax_equations else []))
        ckpt.push(KEEP, "lora trained")
    for s in [int(x) for x in a.seeds.split(",")]:
        gate(f"lora-{a.tag}-g{s}", lora, s)
    gate("base-a100-g0", None, 0)   # same-GPU base reference (skipped if the calib job already ran it)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
