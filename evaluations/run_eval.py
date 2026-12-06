"""Evaluation runner (roadmap task 0.6).

Offline (default, free, deterministic):
    python -m evaluations.run_eval
Runs every scenario on the built-in mock model with scripted Chronicler output and fault
injection, checks exact expectations plus invariants, and reports calls, rejected events
and commit results per scenario. Mock timings are not performance data.

Real model (OFF by default; can cost money):
    STORY_EVAL_REAL=1 STORY_EVAL_MAX_CALLS=60 python -m evaluations.run_eval --real
Needs all three: the --real flag, STORY_EVAL_REAL=1 and a positive STORY_EVAL_MAX_CALLS
budget, plus a configured provider in .env. Without them it refuses before any model client
is created. The budget caps model calls for the whole run; when it is spent, the running
scenario fails with BudgetExceeded and no further calls are made.

Results are printed and written to evaluations/results/ (ignored by git).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

from story_agent.config import Settings
from story_agent.engine import StoryEngine
from story_agent.llm import create_llm
from story_agent.llm.base import DeltaCallback, LLMClient, LLMError, T
from story_agent.llm.mock_llm import MockLLM
from story_agent.storage import JSONStorage

from .scenarios import INVARIANTS, SCENARIOS, Context, Scenario

THEME = "A lamplighter investigates why the harbour bell went silent"
RESULTS_DIR = Path(__file__).parent / "results"


class BudgetExceeded(RuntimeError):
    """The real-model call budget for this evaluation run is spent."""


class BudgetedLLM(LLMClient):
    """Counts calls across a whole run and refuses once the budget is spent."""

    def __init__(self, inner: LLMClient, max_calls: int):
        self.inner, self.max_calls, self.used = inner, max_calls, 0
        self.name = inner.name
        self.model = getattr(inner, "model", inner.name)

    def _spend(self) -> None:
        if self.used >= self.max_calls:
            raise BudgetExceeded(f"Evaluation budget of {self.max_calls} model calls is spent.")
        self.used += 1

    def structured(self, *, role: str, system: str, prompt: str, schema: type[T]) -> T:
        self._spend()
        return self.inner.structured(role=role, system=system, prompt=prompt, schema=schema)

    def text(self, *, role: str, system: str, prompt: str, on_delta: DeltaCallback | None = None) -> str:
        self._spend()
        return self.inner.text(role=role, system=system, prompt=prompt, on_delta=on_delta)


class EvalMockLLM(MockLLM):
    """The mock, plus one-shot fault injection for the failure scenario."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_next_role = ""

    def _maybe_fail(self, role: str) -> None:
        if self.fail_next_role and role == self.fail_next_role:
            self.fail_next_role = ""
            raise LLMError("Injected failure for the evaluation")

    def structured(self, *, role, system, prompt, schema):
        self._maybe_fail(role)
        return super().structured(role=role, system=system, prompt=prompt, schema=schema)

    def text(self, *, role, system, prompt, on_delta=None):
        self._maybe_fail(role)
        return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)


def real_mode_allowed(args: argparse.Namespace, env: dict[str, str]) -> tuple[bool, str, int]:
    """All three switches are required before any real model can be called."""
    if not args.real:
        return False, "", 0
    if env.get("STORY_EVAL_REAL") != "1":
        return False, "Refusing: real-model evaluation needs STORY_EVAL_REAL=1.", 0
    try:
        budget = int(env.get("STORY_EVAL_MAX_CALLS", "0"))
    except ValueError:
        budget = 0
    if budget <= 0:
        return False, "Refusing: set STORY_EVAL_MAX_CALLS to a positive call budget.", 0
    return True, "", budget


def run_scenario(scenario: Scenario, engine: StoryEngine, storage: JSONStorage, llm: LLMClient, *,
                 offline: bool) -> dict:
    started = time.perf_counter()
    ctx = Context(story=None, storage=storage, strategy=engine.settings.strategy)
    failures: list[str] = []
    try:
        story, _ = engine.start(THEME)
    except Exception as exc:  # the opening itself failed
        return {"name": scenario.name, "category": scenario.category, "passed": False,
                "failures": [f"opening failed: {type(exc).__name__}: {exc}"]}
    ctx.story = story
    if scenario.long_story:
        story.pacing.target_turns = 100  # keep the pacing limit from ending a long test early
    mock = llm if offline else None

    for i, step in enumerate(scenario.steps):
        ctx.snapshots.append((story.version, story.state.model_copy(deep=True)))
        if mock is not None:
            # The step's scripted record holds for every Chronicler call of the step, repair rounds included.
            mock.delta_script, mock.fixed_delta = [], step.delta
            mock.fail_next_role = step.fail_role
        version_before = story.version
        try:
            ctx.results.append(engine.play(story, step.player_input, mode=step.mode, target=step.target,
                                           command=step.command))
        except Exception as exc:
            ctx.errors.append((i, type(exc).__name__))
            if not step.expect_error:
                failures.append(f"step {i} ({step.player_input!r}) failed: {type(exc).__name__}: {exc}")
            if isinstance(exc, BudgetExceeded):
                break
        else:
            if step.expect_error:
                failures.append(f"step {i} was expected to fail but committed")
        committed = story.version > version_before
        ctx.calls_per_step.append(story.decisions[-1].metrics.call_count if committed else 0)

    for check in (scenario.checks if offline else []) + scenario.real_checks + INVARIANTS:
        try:
            failures += check(ctx)
        except Exception as exc:
            failures.append(f"check {getattr(check, '__name__', 'check')} crashed: {type(exc).__name__}: {exc}")

    turn_metrics = [d.metrics for d in story.decisions if d.metrics]
    committed_turns = [m for m in turn_metrics if m.commit_status == "committed"]
    calls = [m.call_count for m in committed_turns[1:]]  # player turns, without the opening
    tokens_in = [t for m in committed_turns for t in [m.token_totals()[0]] if t is not None]
    tokens_out = [t for m in committed_turns for t in [m.token_totals()[1]] if t is not None]
    return {
        "name": scenario.name,
        "category": scenario.category,
        "passed": not failures,
        "failures": failures,
        "steps": len(scenario.steps),
        "committed_player_turns": len(calls),
        "errors": [f"{i}:{name}" for i, name in ctx.errors],
        "model_calls_per_player_turn": calls,
        "mean_calls_per_player_turn": round(sum(calls) / len(calls), 2) if calls else None,
        "rejected_events": sum(len(d.validation.rejected) for d in story.decisions if d.validation),
        "input_tokens": sum(tokens_in) if tokens_in else None,
        "output_tokens": sum(tokens_out) if tokens_out else None,
        "wall_ms": int((time.perf_counter() - started) * 1000),
    }


def run(args: argparse.Namespace, env: dict[str, str] | None = None) -> dict:
    env = dict(os.environ if env is None else env)
    real, refusal, budget = real_mode_allowed(args, env)
    if args.real and not real:
        return {"refused": True, "reason": refusal}
    scenarios = [s for s in SCENARIOS if not args.scenario or s.name in args.scenario]
    settings = Settings.from_env() if real else Settings(provider="mock")
    if real and settings.provider == "mock":
        return {"refused": True, "reason": "Refusing: no real provider is configured in .env."}

    shared = BudgetedLLM(create_llm(settings), budget) if real else None
    reports = []
    with tempfile.TemporaryDirectory(prefix="story-eval-") as tmp:
        for scenario in scenarios:
            llm = shared if real else EvalMockLLM()
            storage = JSONStorage(Path(tmp) / scenario.name)
            overrides = {"save_dir": storage.directory, "strategy": getattr(args, "strategy", None) or settings.strategy}
            engine = StoryEngine(llm, Settings(**{**settings.__dict__, **overrides}), storage)
            reports.append(run_scenario(scenario, engine, storage, llm, offline=not real))
    return {
        "refused": False,
        "mode": "real" if real else "offline-mock",
        "provider": settings.provider,
        "model": settings.model_label,
        "strategy": getattr(args, "strategy", None) or settings.strategy,
        "call_budget": budget if real else None,
        "calls_used": shared.used if shared else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "scenarios": reports,
        "passed": sum(r["passed"] for r in reports),
        "total": len(reports),
        "note": "Offline mode uses scripted mock output: it checks engine behaviour, not story quality or speed.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the storytelling engine.")
    parser.add_argument("--real", action="store_true", help="use the configured real model (needs env switches)")
    parser.add_argument("--scenario", action="append", help="run only this scenario (repeatable)")
    parser.add_argument("--no-save", action="store_true", help="do not write a results file")
    parser.add_argument("--strategy", choices=["fast", "balanced", "cinematic", "auto", "baseline"],
                        help="turn strategy to evaluate (default: the configured one, balanced)")
    args = parser.parse_args(argv)
    report = run(args)
    if report["refused"]:
        print(report["reason"], file=sys.stderr)
        return 2
    for r in report["scenarios"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"{mark}  {r['name']:<22} turns={r.get('committed_player_turns', 0):<3} "
              f"calls/turn={r.get('mean_calls_per_player_turn')}  rejected={r.get('rejected_events', 0)}")
        for f in r["failures"]:
            print(f"      - {f}")
    where = report["mode"] if report["mode"] == "offline-mock" else f"{report['mode']}, {report['model']}"
    print(f"\n{report['passed']}/{report['total']} scenarios passed ({where}, strategy {report['strategy']}).")
    if not args.no_save:
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / f"eval-{report['mode']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Results written to {out}")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
