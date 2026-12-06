"""Per-turn observability, budgets and cancellation.

* InstrumentedLLM wraps any LLMClient and records every call into the current turn's
  TurnMetrics: agent role, call kind, route, model, attempts, fallback, duration, token
  usage (and prompt-cache reads/writes) when the provider reports it, prompt and answer
  sizes in characters, and the error type. It never records prompt or response text.
  It also enforces the turn's call/token budget and serves repeated calls from the
  response cache when one is configured.
* turn_scope() binds a TurnMetrics, an optional cancel flag and an optional TurnBudget to
  the running turn. Context variables keep this per thread, so concurrent web turns do not
  mix metrics; parallel jobs inside a turn run in copies of the turn's context.
* checkpoint() raises TurnCancelled once the turn's cancel flag (or the cancel flag of the
  parallel group the code runs in) is set. InstrumentedLLM calls it before every model call
  and on every streamed chunk.
* log_turn() writes one JSON line per turn to the "story_agent.metrics" logger, and keeps the same
  record in a small in-memory ring (recent_turns) so the developer view can show failed and
  cancelled turns, which leave nothing in the story itself. Counts and sizes only, never text.

Not measured: retries made inside the provider SDKs when the SDK is used directly (the model
router turns them off and retries itself, so routed calls count every attempt), and token
usage of streamed OpenAI responses (the stream does not report it).
"""

from __future__ import annotations

import itertools
import json
import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator

from .llm.base import CACHE_BREAK, BudgetExceeded, DeltaCallback, LLMClient, T, _usage_sink, strip_cache_marker
from .llm.cache import ResponseCache, make_key
from .models import CallMetric, TurnMetrics

metrics_log = logging.getLogger("story_agent.metrics")

_current_metrics: ContextVar[TurnMetrics | None] = ContextVar("turn_metrics", default=None)
_current_cancel: ContextVar[threading.Event | None] = ContextVar("turn_cancel", default=None)
_group_cancel: ContextVar[threading.Event | None] = ContextVar("group_cancel", default=None)
_current_start: ContextVar[float | None] = ContextVar("turn_start", default=None)
_current_budget: ContextVar["TurnBudget | None"] = ContextVar("turn_budget", default=None)
_parallel_group: ContextVar[int] = ContextVar("parallel_group", default=0)
_group_ids = itertools.count(1)


class TurnCancelled(RuntimeError):
    """The player cancelled the turn. Nothing from it is committed."""


@dataclass
class TurnBudget:
    """Hard limits for one turn. Optional steps check remaining() and are skipped first; a required call
    beyond the limit raises BudgetExceeded, which fails the turn without committing anything."""

    max_calls: int = 0  # 0 = unlimited
    max_tokens: int = 0  # input + output tokens reported by the provider; 0 = unlimited


@contextmanager
def turn_scope(metrics: TurnMetrics, cancel: threading.Event | None = None,
               budget: TurnBudget | None = None) -> Iterator[TurnMetrics]:
    started = time.perf_counter()
    s_token = _current_start.set(started)
    m_token = _current_metrics.set(metrics)
    c_token = _current_cancel.set(cancel)
    b_token = _current_budget.set(budget)
    try:
        yield metrics
    finally:
        _current_metrics.reset(m_token)
        _current_cancel.reset(c_token)
        _current_start.reset(s_token)
        _current_budget.reset(b_token)


def set_budget(budget: TurnBudget) -> None:
    """Replace the running turn's budget once its strategy is known (inside turn_scope)."""
    current = _current_budget.get()
    if current is not None:
        current.max_calls, current.max_tokens = budget.max_calls, budget.max_tokens


def new_group_id() -> int:
    return next(_group_ids)


@contextmanager
def group_cancel(event: threading.Event, group_id: int = 0) -> Iterator[None]:
    """Code inside also stops when `event` is set (used to stop sibling jobs of a failed parallel job);
    model calls inside are tagged with `group_id`, so metrics show which calls overlapped."""
    token = _group_cancel.set(event)
    g_token = _parallel_group.set(group_id)
    try:
        yield
    finally:
        _group_cancel.reset(token)
        _parallel_group.reset(g_token)


def elapsed_ms() -> int:
    """Milliseconds since the current turn started (0 outside a turn)."""
    started = _current_start.get()
    return int((time.perf_counter() - started) * 1000) if started is not None else 0


def checkpoint() -> None:
    for event in (_current_cancel.get(), _group_cancel.get()):
        if event is not None and event.is_set():
            raise TurnCancelled("The turn was cancelled.")


def cancellable_sleep(seconds: float) -> None:
    """Sleep (e.g. a retry backoff) but wake up at once if the turn is cancelled."""
    cancel = _current_cancel.get()
    if cancel is not None:
        cancel.wait(max(seconds, 0.0))
    else:
        time.sleep(max(seconds, 0.0))
    checkpoint()


def calls_remaining() -> int | None:
    """Model calls still allowed in this turn, or None when there is no call limit."""
    budget, metrics = _current_budget.get(), _current_metrics.get()
    if budget is None or not budget.max_calls or metrics is None:
        return None
    return max(budget.max_calls - metrics.call_count, 0)


def can_afford(calls: int) -> bool:
    remaining = calls_remaining()
    return remaining is None or remaining >= calls


def _check_budget() -> None:
    budget, metrics = _current_budget.get(), _current_metrics.get()
    if budget is None or metrics is None:
        return
    if budget.max_calls and metrics.call_count >= budget.max_calls:
        raise BudgetExceeded(f"The turn reached its limit of {budget.max_calls} model calls.")
    if budget.max_tokens:
        ins, outs = metrics.token_totals()
        if (ins or 0) + (outs or 0) >= budget.max_tokens:
            raise BudgetExceeded(f"The turn reached its limit of {budget.max_tokens} tokens.")


RECENT_TURNS_KEPT = 200
_recent_turns: deque[dict] = deque(maxlen=RECENT_TURNS_KEPT)
_recent_lock = threading.Lock()


def turn_record(metrics: TurnMetrics) -> dict:
    """The log line of one turn: ids, status, counts, sizes and durations. Never prompt or story text."""
    ins, outs = metrics.token_totals()
    return {
        "request_id": metrics.request_id, "story_id": metrics.story_id, "turn": metrics.turn,
        "commit_status": metrics.commit_status, "error_type": metrics.error_type,
        "duration_ms": metrics.duration_ms, "calls": metrics.call_count, "strategy": metrics.strategy,
        "retries": metrics.retries, "cache_hits": metrics.cache_hits, "repairs": metrics.repairs,
        "input_tokens": ins, "output_tokens": outs,
        "agents": [c.agent for c in metrics.calls],
        "errors": [c.error for c in metrics.calls if c.error],
    }


def log_turn(metrics: TurnMetrics) -> None:
    record = turn_record(metrics)
    with _recent_lock:
        _recent_turns.append(dict(record, logged_at=time.time()))
    metrics_log.info(json.dumps(record))


def recent_turns(story_id: str, limit: int = 30) -> list[dict]:
    """The last turns logged for one story in this process (committed, duplicate, failed or cancelled)."""
    with _recent_lock:
        found = [dict(r) for r in _recent_turns if r["story_id"] == story_id]
    return found[-limit:]


class InstrumentedLLM(LLMClient):
    """Transparent wrapper: same interface, plus metrics, budgets, cancellation and the response cache."""

    def __init__(self, inner: LLMClient, cache: ResponseCache | None = None):
        self.inner = inner
        self.name = inner.name
        self.cache = cache

    @property
    def model(self) -> str:
        return str(getattr(self.inner, "model", "") or self.inner.name)

    def model_for(self, role: str) -> str:
        model_for = getattr(self.inner, "model_for", None)
        return model_for(role) if callable(model_for) else self.model

    def _prompt(self, prompt: str) -> str:
        return prompt if self.inner.accepts_cache_marker or CACHE_BREAK not in prompt else strip_cache_marker(prompt)

    def _key(self, role: str, kind: str, schema: str, system: str, prompt: str) -> str | None:
        if self.cache is None:
            return None
        return make_key(provider=self.inner.name, model=self.model_for(role), role=role, kind=kind, schema=schema,
                        system=system, prompt=prompt)

    def _record(self, role: str, kind: str, started: float, usage: dict, error: BaseException | None, *,
                prompt_chars: int, output_chars: int = 0, cached: bool = False, cacheable_chars: int = 0) -> None:
        metrics = _current_metrics.get()
        if metrics is None:
            return
        metrics.calls.append(CallMetric(
            agent=role, kind=kind, model=str(usage.get("model") or self.model_for(role)),
            duration_ms=int((time.perf_counter() - started) * 1000),
            input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
            error=type(error).__name__ if error else "", route=str(usage.get("route", "")),
            attempts=int(usage.get("attempts", 1)), fallback=str(usage.get("fallback", "")), cached=cached,
            cache_read_tokens=usage.get("cache_read_tokens"), cache_write_tokens=usage.get("cache_write_tokens"),
            prompt_chars=prompt_chars, output_chars=output_chars, cacheable_chars=cacheable_chars,
            parallel_group=_parallel_group.get(),
        ))

    @staticmethod
    def _sizes(system: str, prompt: str) -> tuple[int, int]:
        stable = prompt.split(CACHE_BREAK, 1)[0] if CACHE_BREAK in prompt else ""
        return len(system) + len(strip_cache_marker(prompt)), len(system) + len(stable)

    def structured(self, *, role: str, system: str, prompt: str, schema: type[T]) -> T:
        checkpoint()
        started = time.perf_counter()
        size, stable = self._sizes(system, prompt)
        key = self._key(role, "structured", schema.__name__, system, prompt)
        hit = self.cache.get(key) if self.cache is not None else None
        if hit is not None:
            self._record(role, "structured", started, {}, None, prompt_chars=size, cached=True)
            return hit  # type: ignore[return-value]
        _check_budget()
        usage: dict = {}
        token = _usage_sink.set(usage)
        error: BaseException | None = None
        result = None
        try:
            result = self.inner.structured(role=role, system=system, prompt=self._prompt(prompt), schema=schema)
            if self.cache is not None:
                self.cache.put(key, result)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            _usage_sink.reset(token)
            out = len(result.model_dump_json()) if result is not None else 0
            self._record(role, "structured", started, usage, error, prompt_chars=size, output_chars=out,
                         cacheable_chars=stable)

    def text(self, *, role: str, system: str, prompt: str, on_delta: DeltaCallback | None = None) -> str:
        checkpoint()
        started = time.perf_counter()
        size, stable = self._sizes(system, prompt)
        key = self._key(role, "text", "", system, prompt)
        hit = self.cache.get(key) if self.cache is not None else None
        if hit is not None:
            if on_delta:
                on_delta(hit)  # replayed as one chunk
            self._record(role, "text", started, {}, None, prompt_chars=size, output_chars=len(hit), cached=True)
            return hit

        def guarded(delta: str) -> None:
            checkpoint()  # stop a stream as soon as the turn is cancelled
            if on_delta:
                on_delta(delta)

        _check_budget()
        usage: dict = {}
        token = _usage_sink.set(usage)
        error: BaseException | None = None
        result = ""
        try:
            result = self.inner.text(role=role, system=system, prompt=self._prompt(prompt), on_delta=guarded)
            if self.cache is not None:
                self.cache.put(key, result)
            return result
        except BaseException as exc:
            error = exc
            raise
        finally:
            _usage_sink.reset(token)
            self._record(role, "text", started, usage, error, prompt_chars=size, output_chars=len(result or ""),
                         cacheable_chars=stable)
