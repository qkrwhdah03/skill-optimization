"""H-027 shared helpers: benchmark items, a vLLM engine (optionally with the adherence LoRA), scoring.

Reuses the protected measurement code read-only (benchmarks, prompt rendering, <think> splitting, preset) so that
prompts, answer extraction and scoring are exactly those of experiments/eval.py.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thoughtform.config import load_config  # noqa: E402
from thoughtform.evaluator import build_benchmark_specs  # noqa: E402
from thoughtform.llm.thinking import render_chat_prompt, split_thinking  # noqa: E402
from thoughtform.skills import Skill  # noqa: E402

PRESET = "qwen3-4b-fp16-vllm"
BENCHES = ("gsm8k", "bbh", "math500", "bbeh", "musr", "folio", "lsat_ar", "strategyqa", "mmlu_pro")
FORBIDDEN_SPLITS = ("test", "heldout")


def load_items(split: str, benches=BENCHES, per_bench: int | None = None, seed: int = 0) -> list[tuple]:
    """[(bench_key, benchmark, example)] of ``split``; ``per_bench`` keeps a seeded sample (first items of val)."""
    if split in FORBIDDEN_SPLITS:
        raise SystemExit(f"H-027 scripts never read split '{split}'")
    cfg = load_config(ROOT / "configs" / "config.yaml")
    specs = {s.key: s for s in build_benchmark_specs(cfg["benchmarks"], seed=int(cfg.get("seed", 0)))}
    out = []
    for key in benches:
        b = specs[key].benchmark
        if split not in b.splits:
            continue
        exs = b.load(split)
        if per_bench is not None:
            exs = exs[:per_bench] if split == "val" else random.Random(seed).sample(exs, min(per_bench, len(exs)))
        out += [(key, b, ex) for ex in exs]
    return out


def preset() -> dict:
    return load_config(ROOT / "configs" / "config.yaml", [f"llm.target.preset={PRESET}"])["llm"]["target"]


def build_prompt(bench, ex, instruction: str) -> str:
    return bench.build_prompt(Skill(id="h027", instruction=instruction), ex)


def score(bench, ex, visible: str) -> tuple[str | None, bool]:
    pred = bench.extract_answer_for(visible, ex)
    return pred, bool(bench.score(pred, ex.answer))


@dataclass
class Gen:
    think: str
    visible: str
    think_tokens: int
    output_tokens: int
    truncated: bool


class Engine:
    """vLLM engine on the canonical fp16 preset; ``lora`` (adapter dir) enables per-request LoRA."""

    def __init__(self, lora: str | None = None, max_model_len: int = 16384, mock: bool = False):
        self.mock, self.lora = mock, lora
        self.p = preset()
        if mock:
            self.tok = None
            return
        import vllm
        eng = dict(self.p.get("engine", {}))
        eng["max_model_len"] = max_model_len
        if lora:
            eng.update(enable_lora=True, max_lora_rank=64, max_loras=1)
        self.llm = vllm.LLM(model=self.p["model"], seed=0, **eng)
        self.tok = self.llm.get_tokenizer()

    def count(self, text: str) -> int:
        if self.mock:
            return int(len((text or "").split()) * 1.3)
        return len(self.tok.encode(text or "", add_special_tokens=False))

    def generate(self, prompts: list[str], *, thinking: bool, max_tokens: int, use_lora: bool = False,
                 seed: int = 0) -> list[Gen]:
        if self.mock:
            return [_mock_gen(p, thinking, i) for i, p in enumerate(prompts)]
        from vllm import SamplingParams
        g = self.p["generation"]
        sp = SamplingParams(temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"],
                            max_tokens=max_tokens, seed=seed)
        rendered = [render_chat_prompt(self.tok, p, thinking) for p in prompts]
        kw = {}
        if use_lora:
            from vllm.lora.request import LoRARequest
            kw["lora_request"] = LoRARequest("adherence", 1, str(self.lora))
        outs = self.llm.generate(rendered, sp, use_tqdm=True, **kw)
        res = []
        for o in outs:
            c = o.outputs[0]
            think, vis = split_thinking(c.text)
            res.append(Gen(think, vis, self.count(think), len(c.token_ids or []), c.finish_reason == "length"))
        return res


def _mock_gen(prompt: str, thinking: bool, i: int) -> Gen:
    body = "- step one = 1\n- so x = 2\n- answer follows" if i % 2 else "We compute the value and it is 2 and so on."
    vis = "The answer is 2."
    if not thinking:
        return Gen("", body + "\n" + vis, 0, 30, False)
    return Gen(body, vis, int(len(body.split()) * 1.3), 40, False)


def write_jsonl_gz(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
