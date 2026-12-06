"""Response cache for model calls (roadmap 3.3).

Purpose: when a turn fails part-way (a timeout in the Chronicler, a failed save, a cancelled stream) and the
player retries, the steps that already succeeded are not paid for again. Entries are only reused inside the
same story, branch and story version, for the same agent, model, prompt version, audience and exact prompt,
so a cached answer can never cross stories, branches, committed turns or permission boundaries.

The cache lives in memory only: story text is never written to disk by it. It is bounded (LRU) and entries
expire. Streaming prose served from the cache is replayed to the listener as one chunk.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Iterator

from pydantic import BaseModel

# Bump when prompts change meaning, so answers to old prompts are not reused (part of every key).
PROMPT_VERSION = "2026-12-06.6"


@dataclass(frozen=True)
class CacheScope:
    story_id: str
    branch_id: str = "main"
    story_version: int = 0


_scope: ContextVar[CacheScope | None] = ContextVar("llm_cache_scope", default=None)
_audience: ContextVar[str] = ContextVar("llm_cache_audience", default="author")


@contextmanager
def cache_scope(scope: CacheScope | None) -> Iterator[None]:
    """Calls inside may use the cache. Outside any scope nothing is cached (e.g. story creation)."""
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def audience(name: str) -> Iterator[None]:
    """Whose permissions the prompt was built with (e.g. "character:Ilse"); part of the cache key."""
    token = _audience.set(name)
    try:
        yield
    finally:
        _audience.reset(token)


def current_audience() -> str:
    return _audience.get()


def make_key(*, provider: str, model: str, role: str, kind: str, schema: str, system: str, prompt: str) -> str | None:
    scope = _scope.get()
    if scope is None:
        return None
    digest = hashlib.sha256(f"{system}\x00{prompt}".encode("utf-8")).hexdigest()
    parts = (PROMPT_VERSION, provider, model, role, kind, schema, scope.story_id, scope.branch_id,
             str(scope.story_version), _audience.get(), digest)
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, max_entries: int = 256, ttl_s: float = 1800.0, clock=time.monotonic):
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, object]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str | None):
        if key is None:
            return None
        with self._lock:
            entry = self._data.get(key)
            if entry is None or self._clock() - entry[0] > self.ttl_s:
                if entry is not None:
                    del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            value = entry[1]
        return value.model_copy(deep=True) if isinstance(value, BaseModel) else value

    def put(self, key: str | None, value: object) -> None:
        if key is None:
            return
        stored = value.model_copy(deep=True) if isinstance(value, BaseModel) else value
        with self._lock:
            self._data[key] = (self._clock(), stored)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
