"""H-034: run a skill search (run.py) whose target model is Qwen3-4B + the adherence LoRA, merged into fp16 weights.

The framework has no LoRA support and its LLM code is protected, so the adapter is merged (W += alpha/r B A,
fp16) into a local model directory and run.py gets ``llm.target.model=<dir>`` (and the optimizer the same dir, so
both roles share one vLLM engine, as in the H-016 base run). Search settings default to H-016 (#22: rep_pareto,
seed_mode=length, 3 candidates, 3 iterations, same train sizes), whose finding was the base model's <think> brevity
floor (~1.2k think tokens); the LoRA is meant to break it.

    python experiments/H-034/search_lora.py --lora experiments/H-034/lora/v4 --tag v4 --mode eval    # finalists, val
    python experiments/H-034/search_lora.py --lora experiments/H-034/lora/v4 --tag v4 --mode search  # 6 optimizers
    python experiments/H-034/search_lora.py --base --tag base --mode eval                             # control
Modes: eval (base-run finalist skills, run.py --eval-only, val, --limit per benchmark), search (each optimizer with
the exact argv of its base reference run results/<opt>_4b_all9, target swapped), h016 (H-016 rep_pareto length).
Finished runs (restored from the partial branch) are skipped, so a restarted Colab job resumes at run granularity.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "Qwen/Qwen3-4B"
H016 = ["optimizer.name=rep_pareto", "optimizer.seed_mode=length", "optimizer.num_candidates=3",
        "llm.target.preset=qwen3-4b-fp16-vllm", "llm.optimizer.preset=qwen3-4b-fp16-vllm",
        "llm.target.generation.max_tokens=8192", "max_iterations=3", "run.root=runs/autoresearch",
        "benchmarks.gsm8k.train=20", "benchmarks.bbh.train=1", "benchmarks.math500.train=20", "benchmarks.bbeh.train=1",
        "benchmarks.musr.train=5", "benchmarks.folio.train=20", "benchmarks.lsat_ar.train=15",
        "benchmarks.strategyqa.train=20", "benchmarks.mmlu_pro.train=2"]


def merge(lora: Path, out: Path) -> Path:
    """W <- W + (alpha/r) B A for every adapted Linear, applied to the base safetensors shards (no peft needed)."""
    if (out / "config.json").exists():
        print(f"[H-034] merged model cached at {out}", flush=True)
        return out
    import json
    import shutil
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file, save_file
    src = Path(snapshot_download(BASE))
    cfg = json.loads((lora / "adapter_config.json").read_text())
    scale = cfg["lora_alpha"] / cfg["r"]
    ad = load_file(str(lora / "adapter_model.safetensors"))
    pairs = {}
    for k, v in ad.items():  # base_model.model.<name>.lora_A.weight -> <name>.weight
        name = k.replace("base_model.model.", "", 1)
        for tag in (".lora_A.weight", ".lora_B.weight"):
            if name.endswith(tag):
                pairs.setdefault(name[: -len(tag)] + ".weight", {})[tag[6]] = v
    print(f"[H-034] merging {len(pairs)} LoRA pairs (scale {scale}) into {src} -> {out}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for f in sorted(src.iterdir()):
        if f.suffix == ".safetensors":
            sd = load_file(str(f))
            for k in list(sd):
                if k in pairs:
                    w = sd[k].float() + scale * (pairs[k]["B"].float() @ pairs[k]["A"].float())
                    sd[k] = w.to(sd[k].dtype)
                    done += 1
            save_file(sd, str(out / f.name), metadata={"format": "pt"})
        elif f.is_file():
            shutil.copy(f, out / f.name)
    if done != len(pairs):
        raise SystemExit(f"merged {done}/{len(pairs)} LoRA pairs: key mismatch")
    print(f"[H-034] merged {done} weights", flush=True)
    return out


SKILLS = ["cot", "direct", "cod"] + [f"results/{d}/skills/{s}.json" for d, s in [
    ("methods_4b_test_all12", "gepa-i1-c0"), ("methods_4b_test_all12", "mipro-i4-c0"),
    ("methods_4b_test_all12", "opro-i1-c0"), ("methods_4b_test_all12", "tgd-i2-c1"),
    ("skillopt_4b_test_all12", "skillopt-i5-c1"), ("rep_pareto_4b_test_all12", "rp-i1-compress-c0"),
    ("rep_pareto_4b_test_all12", "rp-i2-compress-c2")]]
# exact argv of the base reference searches (results/<opt>_4b_all9/meta.json), minus run.name
REF = ["llm.target.preset=qwen3-4b-fp16-vllm", "llm.optimizer.preset=qwen3-4b-fp16-vllm",
       "llm.target.generation.max_tokens=8192", "run.root=runs/autoresearch"]
REF_EXTRA = {"rep_pareto": ["max_iterations=5"],
             # ours with mild round-0 seeds (#108: strict seeds are obeyed by the LoRA and cost 10-15 pp)
             "rep_pareto_mild": ["max_iterations=5",
                                 "optimizer.initial=[cot,mild-equations,mild-direct,mild-no-recheck,mild-concise]"],
             # #130/#131: overhead-free and task-adaptive format seeds, one with worked examples (few-shot)
             "rep_pareto_fmt": ["max_iterations=5",
                                "optimizer.initial=[cot,mild-concise,fmt-concise-eq,fmt-adaptive,fmt-adaptive-demo]"],
             "skillopt": [], "gepa": [], "mipro": [], "opro": [], "textgrad": []}
RUNS = "runs/autoresearch"


def done(name: str) -> bool:
    return any((d / "summary.json").exists() or (d / "run.json").exists() and (d / "report.html").exists()
               for d in (ROOT / RUNS).glob(f"*_{name}*") if d.is_dir())


def run(sets: list[str], extra: list[str], name: str) -> int:
    return run_many([(sets, extra, name)], 1)


def run_many(jobs: list[tuple[list[str], list[str], str]], parallel: int) -> int:
    """Run run.py jobs, ``parallel`` at a time on one GPU (each engine gets 0.9/parallel of the memory), pushing
    runs/autoresearch every 10 min and after each job."""
    import threading
    import time
    import ckpt
    paths = [f"{RUNS}"]
    stop = threading.Event()

    def beat():  # push partial run dirs every 10 min (preemptible GPU)
        while not stop.wait(600):
            ckpt.push(paths, "partial " + ",".join(j[2] for j in jobs))
    threading.Thread(target=beat, daemon=True).start()
    mem = [] if parallel <= 1 else [f"llm.{r}.engine.gpu_memory_utilization={0.9 / parallel:.3f}"
                                    for r in ("target", "optimizer")]
    (ROOT / RUNS).mkdir(parents=True, exist_ok=True)
    todo, live, rc = list(jobs), {}, 0
    while todo or live:
        while todo and len(live) < parallel:
            sets, extra, name = todo.pop(0)
            cmd = [sys.executable, str(ROOT / "run.py")] + extra + [
                x for s in sets + mem + [f"run.name={name}"] for x in ("--set", s)]
            print("[H-034]", " ".join(cmd), flush=True)
            log = open(ROOT / RUNS / f"{name}.log", "w") if parallel > 1 else None
            live[name] = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT if log else None)
            if parallel > 1:
                time.sleep(120)  # stagger engine start-ups (vLLM profiles free memory at init)
        for name, pr in list(live.items()):
            if pr.poll() is not None:
                rc |= pr.returncode
                print(f"[H-034] {name} rc={pr.returncode}", flush=True)
                del live[name]
                ckpt.push(paths, f"done {name} rc={pr.returncode}")
        time.sleep(10)
    stop.set()
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=None, help="adapter dir (repo-relative); omit with --base")
    ap.add_argument("--base", action="store_true", help="control: plain base model")
    ap.add_argument("--tag", required=True, help="run-name tag, e.g. base, v3d, v4")
    ap.add_argument("--mode", default="eval", help="eval, search, h016, or a comma list run in order")
    ap.add_argument("--optimizers", default="rep_pareto,gepa,opro,textgrad,mipro,skillopt")
    ap.add_argument("--split", default="val")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--merged-root", default="/tmp/h034-merged")
    ap.add_argument("--parallel", type=int, default=1, help="search mode: optimizer runs sharing the GPU at once. Slower on a 40 GB A100 (KV cache halves; #108)")
    ap.add_argument("--models", default=None, help="eval mode: comma list of adapter dirs and/or 'base' (overrides --lora/--base)")
    ap.add_argument("--eval-tag", default=None, help="eval mode: run-name tag (default --tag)")
    ap.add_argument("--skills", default=None, help="eval mode: comma list of skills (default: the base-run finalists)")
    ap.add_argument("--set", action="append", default=[], help="extra run.py overrides")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    import ckpt
    ckpt.restore([RUNS])
    def target(lora: str | None) -> list[str]:
        if not lora or lora == "base":
            return []
        m = merge((ROOT / lora).resolve(), Path(a.merged_root) / Path(lora).name)
        return [f"llm.target.model={m}", f"llm.optimizer.model={m}"]
    model = target(None if a.base else a.lora)
    rc = 0
    modes = a.mode.split(",")
    if "eval" in modes:
        skills = a.skills.split(",") if a.skills else SKILLS
        for lora in (a.models.split(",") if a.models else [None if a.base else a.lora]):
            et = a.eval_tag or a.tag
            tag = et if not a.models else f"{Path(lora).name if lora != 'base' else 'base'}-{et}"
            name = f"H-034-{tag}-eval-{a.split}{a.limit}"
            if not done(name):
                extra = ["--eval-only", "--skills", *skills, "--split", a.split, "--limit", str(a.limit)]
                rc |= run(REF + (target(lora) if a.models else model) + a.set, extra, name)
    if "h016" in modes:
        name = f"H-034-{a.tag}-rp-length"
        if not done(name):
            rc |= run(H016 + model + a.set, [], name)
    if "search" in modes:
        jobs = []
        for opt in a.optimizers.split(","):
            name = f"H-034-{a.tag}-{opt}"
            if done(name):
                print(f"[H-034] {name} already done", flush=True)
                continue
            jobs.append((REF + [f"optimizer.name={'rep_pareto' if opt.startswith('rep_pareto') else opt}"] + REF_EXTRA[opt] + model + a.set, [], name))
        rc |= run_many(jobs, a.parallel)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
