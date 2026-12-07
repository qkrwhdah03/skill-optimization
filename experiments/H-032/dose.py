"""H-032 step 1: dose curve of the frozen H-027 v1 adherence adapter.

W(s) = W0 + s * (alpha/r) * B A is obtained without touching the weights by setting lora_alpha = s * 32 in a copy of
the adapter config (PEFT/vLLM scaling = lora_alpha / r). For each s the H-027 held-out gate (eval_adherence.py, same
val items, seeds and max_tokens as block #58) is rerun on the LoRA model only; base numbers come from #58.

    python experiments/H-032/dose.py [--scales 0.25,0.5,0.75] [--per-bench 20] [--mock]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "lora" / "v1"


def scaled_adapter(s: float, root: Path) -> Path:
    d = root / f"v1-s{s:g}"
    shutil.copytree(SRC, d)
    cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["lora_alpha"] = round(32 * s, 6)
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="0.25,0.5,0.75")
    ap.add_argument("--per-bench", type=int, default=20)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    root = Path(tempfile.mkdtemp(prefix="h032-"))
    rc = 0
    try:
        for s in [float(x) for x in args.scales.split(",")]:
            lora = scaled_adapter(s, root)
            cmd = [sys.executable, str(HERE / "eval_adherence.py"), "--lora", str(lora), "--tag", f"dose-s{s:g}",
                   "--per-bench", str(args.per_bench), "--no-base"] + (["--mock"] if args.mock else [])
            print(f"[H-032] s={s:g}: {' '.join(cmd)}", flush=True)
            r = subprocess.run(cmd, env=dict(os.environ))
            rc = rc or r.returncode
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
