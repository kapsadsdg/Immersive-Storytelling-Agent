"""The evaluation entry point: offline scenarios pass, and real-model runs stay off unless explicitly enabled."""

from __future__ import annotations

import argparse

import pytest

from evaluations import run_eval
from evaluations.scenarios import SCENARIOS
from story_agent.llm.mock_llm import MockLLM

REQUIRED_CATEGORIES = {"ordinary dialogue", "item handoff", "secret", "conflict", "location change", "time passing",
                       "foreshadowing payoff", "unexpected player choice", "long memory", "failure and rollback",
                       "world simulation",  # stage 4
                       "branches and rollback",  # stage 5
                       "play modes"}  # stage 6


def args(**kw) -> argparse.Namespace:
    return argparse.Namespace(real=kw.get("real", False), scenario=kw.get("scenario"), no_save=True)


def test_every_required_scenario_category_exists():
    assert {s.category for s in SCENARIOS} == REQUIRED_CATEGORIES


def test_offline_evaluation_passes_all_scenarios():
    report = run_eval.run(args(), env={})
    failed = {r["name"]: r["failures"] for r in report["scenarios"] if not r["passed"]}
    assert not failed and report["passed"] == report["total"] == len(SCENARIOS)
    long = next(r for r in report["scenarios"] if r["name"] == "long_memory")
    assert long["committed_player_turns"] == 30


@pytest.mark.parametrize("env, reason", [
    ({}, "STORY_EVAL_REAL"),
    ({"STORY_EVAL_REAL": "1"}, "STORY_EVAL_MAX_CALLS"),
    ({"STORY_EVAL_REAL": "1", "STORY_EVAL_MAX_CALLS": "0"}, "STORY_EVAL_MAX_CALLS"),
    ({"STORY_EVAL_REAL": "yes", "STORY_EVAL_MAX_CALLS": "50"}, "STORY_EVAL_REAL"),
])
def test_real_mode_refuses_without_every_switch(monkeypatch, env, reason):
    def no_client(*a, **k):
        raise AssertionError("a model client was created although real mode is not enabled")

    monkeypatch.setattr(run_eval, "create_llm", no_client)
    report = run_eval.run(args(real=True), env=env)
    assert report["refused"] and reason in report["reason"]


def test_real_mode_needs_a_configured_provider(monkeypatch, tmp_path):
    monkeypatch.setattr(run_eval, "create_llm", lambda s: (_ for _ in ()).throw(AssertionError("no client")))
    monkeypatch.setattr(run_eval.Settings, "from_env", classmethod(lambda cls: cls(provider="mock")))
    report = run_eval.run(args(real=True), env={"STORY_EVAL_REAL": "1", "STORY_EVAL_MAX_CALLS": "5"})
    assert report["refused"] and "provider" in report["reason"]


def test_budget_stops_calls_once_spent():
    llm = run_eval.BudgetedLLM(MockLLM(), max_calls=2)
    llm.text(role="narrator", system="s", prompt="MODE: opening")
    llm.text(role="narrator", system="s", prompt="MODE: opening")
    with pytest.raises(run_eval.BudgetExceeded):
        llm.text(role="narrator", system="s", prompt="MODE: opening")
    assert llm.used == 2 and len(llm.inner.calls) == 2
