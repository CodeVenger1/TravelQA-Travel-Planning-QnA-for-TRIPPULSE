"""Common request/result types and the backend interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Protocol


@dataclass
class GenRequest:
    id: str
    messages: list
    meta: dict = field(default_factory=dict)        # read only by the mock backend
    json_schema: Optional[dict] = None              # structured output (judge)


@dataclass
class GenResult:
    id: str
    text: str = ""
    reasoning: Optional[str] = None                 # separate reasoning field, if the server returns one
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    error: Optional[str] = None


class Backend(Protocol):
    name: str

    def generate(self, requests: list) -> list:
        """Return one GenResult per request, in the same order. Never raise for a single bad request."""
        ...

    def close(self) -> None:
        ...
