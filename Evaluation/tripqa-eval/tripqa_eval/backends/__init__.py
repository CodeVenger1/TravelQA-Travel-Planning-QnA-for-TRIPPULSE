"""Backends: vLLM offline engine (default on a GPU server), any OpenAI-compatible
server (e.g. `vllm serve`), and a mock used for local testing without a GPU."""

from __future__ import annotations

from ..config import ModelConfig
from .base import GenRequest, GenResult


def make_backend(cfg: ModelConfig):
    if cfg.backend == "vllm":
        from .vllm_backend import VLLMBackend
        return VLLMBackend(cfg)
    if cfg.backend == "openai":
        from .openai_backend import OpenAIBackend
        return OpenAIBackend(cfg)
    if cfg.backend == "mock":
        from .mock_backend import MockBackend
        return MockBackend(cfg)
    raise ValueError(f"unknown backend '{cfg.backend}' (use vllm, openai or mock)")


__all__ = ["make_backend", "GenRequest", "GenResult"]
