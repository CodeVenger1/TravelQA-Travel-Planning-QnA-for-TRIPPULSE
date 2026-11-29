"""Any OpenAI-compatible chat server, e.g. `vllm serve <model>`.

Use this when the model is already served (shared lab server, a judge served
on other GPUs, or an API). Requests run concurrently with retries.
"""

from __future__ import annotations

import asyncio
import logging
import random

from ..config import ModelConfig
from ..prompts import estimate_tokens, messages_text
from .base import GenRequest, GenResult

log = logging.getLogger(__name__)


class OpenAIBackend:
    name = "openai"

    def __init__(self, cfg: ModelConfig):
        import openai  # fail early if the package is missing
        log.debug("openai package %s", openai.__version__)

        self.cfg = cfg
        self.tokenizer = None
        tok_name = cfg.tokenizer
        if tok_name:
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(tok_name, trust_remote_code=cfg.trust_remote_code)
            except Exception as e:
                log.warning("could not load tokenizer %s (%s); using a rough token estimate", tok_name, e)

    def count_tokens(self, messages: list) -> int:
        if self.tokenizer is not None:
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return estimate_tokens(messages_text(messages))

    def _body(self, req: GenRequest, max_tokens: int) -> dict:
        body = dict(model=self.cfg.model, messages=req.messages, max_tokens=max_tokens,
                    temperature=self.cfg.temperature, top_p=self.cfg.top_p, seed=self.cfg.seed)
        extra = dict(self.cfg.sampling_kwargs or {})
        if self.cfg.top_k and self.cfg.top_k > 0:
            extra["top_k"] = self.cfg.top_k
        if self.cfg.enable_thinking is not None:
            extra["chat_template_kwargs"] = {"enable_thinking": bool(self.cfg.enable_thinking)}
        if extra:
            body["extra_body"] = extra
        if req.json_schema is not None and self.cfg.structured_output:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "verdict", "schema": req.json_schema}}
        return body

    async def _one(self, client, sem, req: GenRequest) -> GenResult:
        n_prompt = self.count_tokens(req.messages)
        max_tokens = min(self.cfg.max_tokens, self.cfg.max_model_len - n_prompt)
        if max_tokens < min(self.cfg.min_tokens_left, self.cfg.max_tokens):
            return GenResult(id=req.id, prompt_tokens=n_prompt,
                             error=f"context_overflow: prompt ~{n_prompt} tokens, max_model_len {self.cfg.max_model_len}")
        body = self._body(req, max_tokens)
        last_err = None
        async with sem:
            for attempt in range(self.cfg.max_retries + 1):
                try:
                    resp = await client.chat.completions.create(**body)
                    choice = resp.choices[0]
                    msg = choice.message
                    extra = getattr(msg, "model_extra", None) or {}
                    reasoning = (getattr(msg, "reasoning_content", None) or extra.get("reasoning_content")
                                 or getattr(msg, "reasoning", None) or extra.get("reasoning"))
                    usage = resp.usage
                    return GenResult(
                        id=req.id, text=msg.content or "", reasoning=reasoning,
                        prompt_tokens=getattr(usage, "prompt_tokens", None),
                        completion_tokens=getattr(usage, "completion_tokens", None),
                        finish_reason=choice.finish_reason)
                except Exception as e:  # network errors, 5xx, rate limits
                    last_err = e
                    status = getattr(e, "status_code", None)
                    if status == 400 and "response_format" in body:
                        log.warning("server rejected response_format; retrying without structured output")
                        body.pop("response_format", None)
                        self.cfg.structured_output = False
                        continue
                    if status is not None and 400 <= status < 500 and status != 429:
                        break                                   # bad request: retrying will not help
                    await asyncio.sleep(min(60, 2 ** attempt + random.random()))
        return GenResult(id=req.id, error=f"request_failed: {type(last_err).__name__}: {last_err}")

    async def _run(self, requests: list) -> list:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(base_url=self.cfg.base_url, api_key=self.cfg.api_key,
                             timeout=self.cfg.request_timeout, max_retries=0)
        sem = asyncio.Semaphore(max(1, self.cfg.concurrency))
        try:
            return await asyncio.gather(*(self._one(client, sem, r) for r in requests))
        finally:
            await client.close()

    def generate(self, requests: list) -> list:
        return asyncio.run(self._run(requests))

    def close(self) -> None:
        pass
