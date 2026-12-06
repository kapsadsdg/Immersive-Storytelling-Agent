"""Provider-neutral LLM interface used by every agent."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextvars import ContextVar
from typing import Callable, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)
DeltaCallback = Callable[[str], None]

# Telemetry sets this around each call; adapters report token usage into it when the provider returns it,
# and the model router reports route, model, attempts, fallback and cache use.
_usage_sink: ContextVar[dict | None] = ContextVar("llm_usage_sink", default=None)

# Context renderers place this marker after the part of a prompt that stays the same for a whole story
# (world bible and cast). A provider with prompt caching may cache everything before it; every other
# client receives the prompt with the marker replaced by a blank line (see strip_cache_marker).
CACHE_BREAK = "\n\n<<<stable-prefix-end>>>\n\n"


def strip_cache_marker(prompt: str) -> str:
    return prompt.replace(CACHE_BREAK, "\n\n")


def report_usage(input_tokens: int | None, output_tokens: int | None, *,
                 cache_read_tokens: int | None = None, cache_write_tokens: int | None = None) -> None:
    """Adapters call this with the provider's token counts. A no-op outside an instrumented call."""
    sink = _usage_sink.get()
    if sink is not None:
        sink["input_tokens"] = input_tokens
        sink["output_tokens"] = output_tokens
        if cache_read_tokens is not None:
            sink["cache_read_tokens"] = cache_read_tokens
        if cache_write_tokens is not None:
            sink["cache_write_tokens"] = cache_write_tokens


def report_call_info(**info) -> None:
    """Routing details for the current call (route, model, attempts, fallback, cache). Never prompt text."""
    sink = _usage_sink.get()
    if sink is not None:
        sink.update(info)


# Failure classes (roadmap 3.7). Only transient ones are retried; the rest fail the call at once.
ERROR_KINDS = ("timeout", "rate_limit", "overloaded", "server", "connection", "auth", "bad_request",
               "not_found", "refusal", "truncated", "invalid_output", "budget", "unknown")
RETRYABLE_KINDS = frozenset({"timeout", "rate_limit", "overloaded", "server", "connection"})


class LLMError(RuntimeError):
    """The model call failed or returned something unusable.

    `kind` classifies the failure (one of ERROR_KINDS); `retry_after` is the provider's hint in seconds.
    """

    def __init__(self, message: str = "", *, kind: str = "unknown", retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind if kind in ERROR_KINDS else "unknown"
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS


class BudgetExceeded(LLMError):
    """The turn's call or token budget is used up. Nothing from the turn is committed."""

    def __init__(self, message: str):
        super().__init__(message, kind="budget")


def kind_for_status(status: int | None) -> str:
    """Classify an HTTP status code from any provider."""
    if status is None:
        return "unknown"
    if status == 408:
        return "timeout"
    if status == 429:
        return "rate_limit"
    if status == 529:
        return "overloaded"
    if status >= 500:
        return "server"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "not_found"
    if 400 <= status < 500:
        return "bad_request"
    return "unknown"


def retry_after_seconds(exc: BaseException) -> float | None:
    """The `retry-after` header of an SDK status error, if present and numeric."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    try:
        value = headers.get("retry-after")
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


class LLMClient(ABC):
    """Two capabilities are enough for the whole agent:

    * ``structured`` - fill in a Pydantic schema (planning, decisions, state updates)
    * ``text``       - write free prose, optionally streamed chunk by chunk

    A client that understands CACHE_BREAK sets ``accepts_cache_marker = True``; every other client gets
    prompts with the marker removed.
    """

    name: str = "llm"
    accepts_cache_marker: bool = False

    @abstractmethod
    def structured(self, *, role: str, system: str, prompt: str, schema: type[T]) -> T: ...

    @abstractmethod
    def text(self, *, role: str, system: str, prompt: str, on_delta: DeltaCallback | None = None) -> str: ...
