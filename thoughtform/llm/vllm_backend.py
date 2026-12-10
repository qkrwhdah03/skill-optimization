"""vLLM in-process backend. ``vllm`` is imported lazily inside the engine factory.

Optional ``lora: {name, path, sha256}`` in the model config applies a LoRA adapter to every request (the adapter
is part of the frozen model on a protocol track). The adapter file's SHA-256 is checked before first use.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from typing import Any, ClassVar

from .base import BaseLLM, RawGeneration
from .registry import register_llm
from .resources import engine_key, get_or_create_engine
from .thinking import render_chat_prompt, split_thinking

_SAMPLING_KEYS = ("temperature", "top_p", "top_k", "max_tokens", "seed")


@register_llm("vllm")
class VLLMBackend(BaseLLM):
    """Runs a model with ``vllm.LLM``. Roles with the same backend/model/engine share one engine."""

    supports_continuous_batching: ClassVar[bool] = True

    def __init__(self, config: dict, role: str = "default") -> None:
        super().__init__(config, role=role)
        self.engine_config: dict = dict(config.get("engine", {}) or {})
        self.lora: dict | None = dict(config["lora"]) if config.get("lora") else None
        self._lora_request: Any = None

    # ------------------------------------------------------------------ engine
    def _engine(self) -> Any:
        def factory() -> Any:
            import vllm  # lazy heavy import

            kwargs = dict(self.engine_config)
            seed = kwargs.pop("seed", self.config.get("seed", 0))
            if self.lora:
                kwargs.setdefault("enable_lora", True)
                kwargs.setdefault("max_lora_rank", int(self.lora.get("max_rank", 16)))
                kwargs.setdefault("max_loras", 1)
            return vllm.LLM(model=self.model, seed=seed, **kwargs)

        return get_or_create_engine(engine_key(self.config), factory)

    def _lora(self) -> Any:
        """The pinned ``LoRARequest`` (None without ``lora``); refuses an adapter whose SHA-256 differs."""
        if not self.lora:
            return None
        if self._lora_request is None:
            from vllm.lora.request import LoRARequest  # lazy heavy import

            from ..config import resolve_path

            path = Path(resolve_path(self.lora["path"]))
            weights = path / "adapter_model.safetensors"
            digest = hashlib.sha256(weights.read_bytes()).hexdigest() if weights.is_file() else None
            if digest is None or digest != str(self.lora.get("sha256", "")):
                raise RuntimeError(f"LoRA adapter {weights}: sha256 {digest} does not match the pinned "
                                   f"{self.lora.get('sha256')} (model preset)")
            self._lora_request = LoRARequest(str(self.lora.get("name", "lora")), 1, str(path))
        return self._lora_request

    def _tokenizer(self) -> Any:
        return self._engine().get_tokenizer()

    def _render(self, prompt: str, gen: dict) -> str:
        return render_chat_prompt(self._tokenizer(), prompt, bool(gen.get("enable_thinking", True)))

    def _sampling_params(self, gen: dict) -> Any:
        from vllm import SamplingParams  # lazy heavy import

        return SamplingParams(**{k: gen[k] for k in _SAMPLING_KEYS if gen.get(k) is not None})

    # ------------------------------------------------------------------ generation
    def _generate(self, prompt: str, gen: dict) -> RawGeneration:
        return self._generate_batch([prompt], gen)[0]

    def _generate_batch(self, prompts: list[str], gen: dict) -> list[RawGeneration]:
        engine = self._engine()
        rendered = [self._render(p, gen) for p in prompts]
        extra = {"lora_request": self._lora()} if self.lora else {}  # base presets: call unchanged
        outputs = engine.generate(rendered, self._sampling_params(gen), use_tqdm=False, **extra)
        results: list[RawGeneration] = []
        for text_in, out in zip(rendered, outputs):
            completion = out.outputs[0]
            reasoning, visible = split_thinking(completion.text)
            results.append(
                RawGeneration(
                    text=visible,
                    reasoning_text=reasoning,
                    prompt_text=text_in,
                    input_tokens=len(out.prompt_token_ids or []),
                    output_tokens=len(completion.token_ids or []),
                    reasoning_tokens=None,
                    raw=completion.text,
                    truncated=(getattr(completion, "finish_reason", None) == "length"),
                )
            )
        return results

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenizer().encode(text, add_special_tokens=False))

    @classmethod
    def estimate_vram_gb(cls, config: dict, vram_budget_gb: float) -> float:
        if config.get("est_vram_gb") is not None:
            return float(config["est_vram_gb"])
        util = (config.get("engine", {}) or {}).get("gpu_memory_utilization", 0.9)
        return float(util) * float(vram_budget_gb)
