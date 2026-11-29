"""vLLM offline batched inference.

Why vLLM offline (and not Ollama or plain transformers) on the server:
- Continuous batching keeps the GPU busy across thousands of prompts.
- Automatic prefix caching: the ~70 questions about one itinerary share a
  10-30K token prefix, which is computed once and reused.
- No HTTP layer, so nothing to start, keep alive or time out.

Prompts are rendered with the model's own chat template and passed to vLLM as
token ids. That gives an exact length check before generation and avoids a
doubled BOS token on templates (Llama, Gemma) that already include one.
"""

from __future__ import annotations

import logging
import time

from ..config import ModelConfig
from .base import GenResult

log = logging.getLogger(__name__)


def _structured_kwargs(schema: dict) -> dict:
    """JSON-schema constrained decoding; the parameter name changed across vLLM versions."""
    try:
        from vllm.sampling_params import StructuredOutputsParams  # newer vLLM
        return {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:
        pass
    try:
        from vllm.sampling_params import GuidedDecodingParams    # older vLLM
        return {"guided_decoding": GuidedDecodingParams(json=schema)}
    except ImportError:
        return {}


class VLLMBackend:
    name = "vllm"

    def __init__(self, cfg: ModelConfig):
        from vllm import LLM  # imported here so the rest of the package runs without vLLM

        self.cfg = cfg
        kwargs = dict(
            model=cfg.model,
            tensor_parallel_size=cfg.tensor_parallel_size,
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enable_prefix_caching=True,
            trust_remote_code=cfg.trust_remote_code,
            dtype=cfg.dtype,
            seed=cfg.seed,
        )
        kwargs.update(cfg.llm_kwargs or {})
        log.info("loading %s with %s", cfg.model, {k: v for k, v in kwargs.items() if k != "model"})
        self.llm = LLM(**kwargs)
        self.tokenizer = self._load_tokenizer()
        self.template_kwargs = {}
        if cfg.enable_thinking is not None:
            self.template_kwargs["enable_thinking"] = bool(cfg.enable_thinking)
        self._structured_ok = cfg.structured_output

    def _load_tokenizer(self):
        tok = self.llm.get_tokenizer()
        if hasattr(tok, "apply_chat_template") and hasattr(tok, "encode"):
            return tok
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(self.cfg.model, trust_remote_code=self.cfg.trust_remote_code)

    # ------------------------------------------------------------------
    def render_text(self, messages: list) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.template_kwargs)

    def encode_many(self, texts: list) -> list:
        """Batch encoding runs in parallel inside fast (Rust) tokenizers; fall back to one by one."""
        if not texts:
            return []
        try:
            enc = self.tokenizer(texts, add_special_tokens=False)
            ids = enc["input_ids"]
            if len(ids) == len(texts):
                return [list(x) for x in ids]
        except Exception:
            pass
        return [self.tokenizer.encode(t, add_special_tokens=False) for t in texts]

    def _sampling_params(self, max_tokens: int, schema):
        from vllm import SamplingParams

        base = dict(temperature=self.cfg.temperature, top_p=self.cfg.top_p,
                    max_tokens=max_tokens, seed=self.cfg.seed)
        if self.cfg.top_k and self.cfg.top_k > 0:
            base["top_k"] = self.cfg.top_k
        base.update(self.cfg.sampling_kwargs or {})
        if schema is not None and self._structured_ok:
            extra = _structured_kwargs(schema)
            try:
                return SamplingParams(**base, **extra)
            except TypeError as e:
                log.warning("structured output not supported by this vLLM (%s); continuing without", e)
                self._structured_ok = False
        return SamplingParams(**base)

    def generate(self, requests: list) -> list:
        results = {}
        prompts, params, order = [], [], []
        texts, rendered = [], []
        for req in requests:
            try:
                texts.append(self.render_text(req.messages))
                rendered.append(req)
            except Exception as e:  # a template error must not kill the batch
                results[req.id] = GenResult(id=req.id, error=f"template_error: {e}")
        for req, ids in zip(rendered, self.encode_many(texts)):
            room = self.cfg.max_model_len - len(ids)
            max_tokens = min(self.cfg.max_tokens, room)
            if max_tokens < min(self.cfg.min_tokens_left, self.cfg.max_tokens):
                results[req.id] = GenResult(
                    id=req.id, prompt_tokens=len(ids),
                    error=f"context_overflow: prompt {len(ids)} tokens, max_model_len {self.cfg.max_model_len}")
                continue
            prompts.append({"prompt_token_ids": ids})
            params.append(self._sampling_params(max_tokens, req.json_schema))
            order.append(req.id)

        if prompts:
            t0 = time.time()
            outputs = self.llm.generate(prompts, params, use_tqdm=True)
            log.info("generated %d outputs in %.1fs", len(outputs), time.time() - t0)
            for rid, out in zip(order, outputs):
                comp = out.outputs[0]
                results[rid] = GenResult(
                    id=rid, text=comp.text,
                    prompt_tokens=len(out.prompt_token_ids or []),
                    completion_tokens=len(comp.token_ids or []),
                    finish_reason=comp.finish_reason)
        return [results[r.id] for r in requests]

    def close(self) -> None:
        try:
            del self.llm
            import gc
            gc.collect()
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
