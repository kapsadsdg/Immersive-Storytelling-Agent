"""Compare turn strategies on one fixed evaluation set (roadmap 3.9).

    python -m evaluations.compare_strategies            # offline, free, about a second
    python -m evaluations.compare_strategies --json out.json

For each strategy - "baseline" (the dispatch rules before stage 3: sequential Character Agent calls,
critic on key moments only, no repair), then fast, balanced, cinematic and auto - it plays:
  * the same 12-move session on the mock model, through the model router, with a transient overload
    injected on every 9th model call (so retries are exercised the same way for every strategy);
  * the 10 fixed scenarios of evaluations.scenarios (state errors and invariant failures).

Reported per strategy: model calls per player turn (all turns, and ordinary turns only), prompt and
answer size in characters per turn, simulated latency P50/P95, retry rate, state errors (rejected
changes left at commit, failed invariants, failed scenarios) and the deterministic quality score.

What the numbers are, and are not:
  * calls, retries, state errors and quality proxies are counted exactly on the mock;
  * sizes are characters of prompts and answers, a stand-in for tokens; mock answers are much shorter
    than real ones, so absolute sizes are not representative - only the relative change is meaningful;
  * latency is SIMULATED from a fixed per-call model (time to first token + output characters at a
    fixed speed + prompt characters at a fixed prefill speed), summing sequential calls and taking the
    longest call of each parallel group. It shows the effect of call structure, not real speed;
  * no real API is called, so there is no billing data.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

from story_agent.config import Settings
from story_agent.engine import StoryEngine
from story_agent.llm.base import LLMError
from story_agent.llm.mock_llm import MockLLM
from story_agent.llm.router import ModelRouter, Route, RouteTable
from story_agent.models import TurnMetrics
from story_agent.scheduler import END_REQUEST
from story_agent.storage import JSONStorage
from story_agent.views import player_view

from .quality import score_story

THEME = "A lamplighter investigates why the harbour bell went silent"
SESSION = [
    "Climb the tower",                          # a suggested choice
    "I search the lamp room for anything out of place",
    "Question Old Marsh",                        # a suggested choice with a cast member
    "I ask Ilse what she is smuggling tonight",
    "Walk into the fog",                         # a suggested choice
    "I light a second lamp and listen",
    "I follow the counting voice toward the docks",
    "I confront Old Marsh about the silent bell",  # a turning point
    "I check the brass key against the bell housing",
    "I tell Ilse the channel is not safe",
    "I wait for dawn on the tower stairs",
    END_REQUEST,
]
STRATEGY_ORDER = ["baseline", "fast", "balanced", "cinematic", "auto"]

# Prompt-caching estimate: published cache pricing multipliers relative to normal input (read 0.1x, write
# 1.25x). Assumes the stable prefix is long enough to cache and is re-read within the cache lifetime.
CACHE_READ_FACTOR = 0.1
CACHE_WRITE_FACTOR = 1.25

# Simulated latency model (see module docstring). Not a measurement.
TTFT_MS = 800.0
MS_PER_OUTPUT_CHAR = 4.0
MS_PER_PROMPT_CHAR = 0.02


class FlakyMock(MockLLM):
    """The mock, with a retryable overload on every `every`-th call (deterministic)."""

    def __init__(self, every: int = 9):
        super().__init__()
        self.every, self.count = every, 0

    def _tick(self) -> None:
        self.count += 1
        if self.every and self.count % self.every == 0:
            raise LLMError("Injected overload", kind="overloaded")

    def structured(self, *, role, system, prompt, schema):
        self._tick()
        return super().structured(role=role, system=system, prompt=prompt, schema=schema)

    def text(self, *, role, system, prompt, on_delta=None):
        self._tick()
        return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)


def simulated_latency_ms(metrics: TurnMetrics) -> float:
    """Sequential calls add up; calls that ran in the same parallel group count once, as the longest."""
    total = 0.0
    groups: dict[int, float] = {}
    for call in metrics.calls:
        if call.cached:
            continue
        one = (TTFT_MS + call.output_chars * MS_PER_OUTPUT_CHAR + call.prompt_chars * MS_PER_PROMPT_CHAR) * call.attempts
        if call.parallel_group:
            groups[call.parallel_group] = max(groups.get(call.parallel_group, 0.0), one)
        else:
            total += one
    return total + sum(groups.values())


def billed_prompt_estimate(decisions) -> list[float]:
    """Per turn: prompt characters weighted as a provider with prompt caching would bill them (estimate).

    The first call per agent writes its stable prefix (system prompt + world and cast) to the cache; later
    calls read it. Everything after the prefix is billed normally.
    """
    seen: set[str] = set()
    out = []
    for d in decisions:
        total = 0.0
        for c in d.metrics.calls:
            if c.cached:
                continue
            factor = CACHE_READ_FACTOR if c.agent in seen else CACHE_WRITE_FACTOR
            seen.add(c.agent)
            total += (c.prompt_chars - c.cacheable_chars) + c.cacheable_chars * factor
        out.append(total)
    return out


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _router(llm: MockLLM) -> ModelRouter:
    table = RouteTable(routes={"main": Route(name="main", provider="mock", model="mock", max_retries=2)},
                       agents={}, default="main")
    return ModelRouter(table, lambda route: llm, sleep=lambda s: None)


def play_session(strategy: str, workdir: Path, moves: list[str] = SESSION) -> dict:
    parallel = strategy != "baseline"
    settings = Settings(provider="mock", save_dir=workdir, strategy=strategy,
                        max_parallel_calls=3 if parallel else 1)
    storage = JSONStorage(workdir)
    engine = StoryEngine(_router(FlakyMock()), settings, storage)
    story, _ = engine.start(THEME)
    for move in moves:
        if story.status == "concluded":
            break
        try:
            engine.play(story, move)
        except LLMError:
            pass  # a turn that still failed after retries commits nothing; the session goes on
    committed = [d for d in story.decisions if d.metrics and d.metrics.commit_status == "committed"]
    billed = billed_prompt_estimate(committed)[1:]  # the opening warms the cache; player turns follow
    player = committed[1:]
    ordinary = [d for d in player if d.action == "advance" and not any(
        s.agent == "narrative_critic" and s.ran for s in d.trace)]
    calls = [d.metrics.call_count for d in player]
    sizes = [d.metrics.char_totals() for d in player]
    latency = [simulated_latency_ms(d.metrics) for d in player]
    attempts = sum(c.attempts for d in player for c in d.metrics.calls if not c.cached)
    retries = sum(d.metrics.retries for d in player)
    view = json.dumps(player_view(story), ensure_ascii=False)
    leaks = [c.name for c in story.characters if c.secret and c.secret in view]
    from story_agent.state_reducer import replay

    return {
        "player_turns": len(player),
        "calls_per_turn": round(statistics.fmean(calls), 2) if calls else 0.0,
        "calls_per_ordinary_turn": round(statistics.fmean([d.metrics.call_count for d in ordinary]), 2)
        if ordinary else None,
        "ordinary_turns": len(ordinary),
        "prompt_chars_per_turn": round(statistics.fmean(s[0] for s in sizes)) if sizes else 0,
        "output_chars_per_turn": round(statistics.fmean(s[1] for s in sizes)) if sizes else 0,
        "cacheable_share": round(sum(c.cacheable_chars for d in player for c in d.metrics.calls if not c.cached)
                                 / max(sum(s[0] for s in sizes), 1), 3),
        "est_billed_prompt_chars_with_cache": round(statistics.fmean(billed)) if billed else 0,
        "latency_p50_s": round(_percentile(latency, 0.5) / 1000, 2),
        "latency_p95_s": round(_percentile(latency, 0.95) / 1000, 2),
        "retry_rate": round(retries / attempts, 3) if attempts else 0.0,
        "rejected_at_commit": sum(len(d.validation.rejected) for d in player if d.validation),
        "repairs": sum(d.metrics.repairs for d in player),
        "invariant_failures": int(replay(story.initial_state, story.event_log) != story.state) + len(leaks),
        "quality": score_story(story).as_dict(),
        "status": story.status,
    }


def run_scenarios(strategy: str) -> dict:
    from .run_eval import run as run_eval

    report = run_eval(argparse.Namespace(real=False, scenario=None, no_save=True, strategy=strategy), env={})
    return {"passed": report["passed"], "total": report["total"],
            "rejected_events": sum(s.get("rejected_events", 0) for s in report["scenarios"])}


def compare(strategies: list[str] = STRATEGY_ORDER, moves: list[str] = SESSION, scenarios: bool = True) -> dict:
    results = {}
    with tempfile.TemporaryDirectory(prefix="story-compare-") as tmp:
        for name in strategies:
            work = Path(tmp) / name
            work.mkdir()
            results[name] = play_session(name, work, moves)
            if scenarios:
                results[name]["scenarios"] = run_scenarios(name)
    base = results.get("baseline")
    if base:
        for name, r in results.items():
            r["vs_baseline"] = {
                key: (round(100 * (r[key] - base[key]) / base[key], 1) if base[key] else None)
                for key in ("calls_per_turn", "prompt_chars_per_turn", "output_chars_per_turn", "latency_p50_s",
                            "latency_p95_s")
            }
            # Stage 2 had no prompt caching: compare the cached estimate with the baseline's plain prompt size.
            r["vs_baseline"]["est_billed_prompt_with_cache_vs_uncached_baseline"] = round(
                100 * (r["est_billed_prompt_chars_with_cache"] - base["prompt_chars_per_turn"])
                / base["prompt_chars_per_turn"], 1) if base["prompt_chars_per_turn"] else None
    return {
        "mode": "offline-mock",
        "session_moves": len(moves),
        "latency_model": {"ttft_ms": TTFT_MS, "ms_per_output_char": MS_PER_OUTPUT_CHAR,
                          "ms_per_prompt_char": MS_PER_PROMPT_CHAR, "note": "simulated, not measured"},
        "fault_injection": "a retryable overload on every 9th model call, max 2 retries",
        "prompt_cache_estimate": {"read_factor": CACHE_READ_FACTOR, "write_factor": CACHE_WRITE_FACTOR,
                                  "note": "estimate from published multipliers, not measured hit rates"},
        "strategies": results,
        "note": "Sizes are characters (a token proxy); mock answers are far shorter than real ones. "
                "No real API was called; there is no billing data.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare turn strategies on the offline mock.")
    parser.add_argument("--json", type=Path, help="also write the full report to this file")
    parser.add_argument("--no-scenarios", action="store_true", help="skip the fixed scenarios (faster)")
    args = parser.parse_args(argv)
    report = compare(scenarios=not args.no_scenarios)
    head = (f"{'strategy':<10} {'calls':>6} {'ordinary':>8} {'prompt ch':>10} {'cached est':>10} {'answer ch':>10} {'p50 s':>6} "
            f"{'p95 s':>6} {'retry':>6} {'rejected':>8} {'quality':>8} {'scenarios':>9}")
    print(head)
    for name, r in report["strategies"].items():
        sc = r.get("scenarios")
        sc_text = f"{sc['passed']}/{sc['total']}" if sc else "-"
        print(f"{name:<10} {r['calls_per_turn']:>6} {str(r['calls_per_ordinary_turn']):>8} "
              f"{r['prompt_chars_per_turn']:>10} {r['est_billed_prompt_chars_with_cache']:>10} "
              f"{r['output_chars_per_turn']:>10} {r['latency_p50_s']:>6} "
              f"{r['latency_p95_s']:>6} {r['retry_rate']:>6} {r['rejected_at_commit']:>8} "
              f"{r['quality']['overall']:>8} {sc_text:>9}")
    if "baseline" in report["strategies"]:
        print("\nChange against baseline (%):")
        for name, r in report["strategies"].items():
            if True:
                print(f"  {name:<10} " + ", ".join(f"{k} {v:+}" for k, v in r["vs_baseline"].items() if v is not None))
    print("\n" + report["note"] + " Latency is simulated: " + json.dumps(report["latency_model"]))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
