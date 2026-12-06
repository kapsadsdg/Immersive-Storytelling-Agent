"""Bounded parallel execution of independent jobs inside a turn (roadmap 3.4).

Only truly independent work runs here - today the Character Agent's separate per-character calls.
Steps that depend on each other (Scene Director -> Narrator -> Critic -> Chronicler) stay sequential.

Guarantees:
  * results come back in the order of the jobs, whatever order they finish in;
  * each job runs in a copy of the caller's context, so turn metrics, the cancel flag, the call budget and
    the cache scope apply inside it;
  * at most `max_workers` jobs run at once;
  * if a job fails, the others are told to stop (their next checkpoint raises) and the first error is
    raised; a job still running cannot be killed, but its result is discarded;
  * `timeout_s` bounds the wait for the whole group (raises LLMError kind "timeout");
  * cancelling the turn stops the jobs at their next checkpoint.
"""

from __future__ import annotations

import contextvars
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Callable, TypeVar

from .llm.base import LLMError
from .telemetry import checkpoint, group_cancel, new_group_id

R = TypeVar("R")


def run_parallel(jobs: list[Callable[[], R]], *, max_workers: int = 3, timeout_s: float | None = None) -> list[R]:
    if not jobs:
        return []
    if len(jobs) == 1 or max_workers <= 1:
        return [job() for job in jobs]
    stop = threading.Event()
    group = new_group_id()

    def wrapped(job: Callable[[], R]) -> R:
        with group_cancel(stop, group):
            checkpoint()
            return job()

    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(jobs)), thread_name_prefix="story-parallel")
    try:
        futures = [pool.submit(contextvars.copy_context().run, wrapped, job) for job in jobs]
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        pending = set(futures)
        while pending:
            remaining = None if deadline is None else max(deadline - time.monotonic(), 0.0)
            done, pending = wait(pending, timeout=remaining, return_when=FIRST_EXCEPTION)
            failed = next((f for f in futures if f.done() and not f.cancelled() and f.exception() is not None), None)
            if failed is not None:
                stop.set()
                raise failed.exception()  # type: ignore[misc]
            if pending and deadline is not None and time.monotonic() >= deadline:
                stop.set()
                raise LLMError(f"Parallel calls did not finish within {timeout_s:g} s.", kind="timeout")
        return [f.result() for f in futures]
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
