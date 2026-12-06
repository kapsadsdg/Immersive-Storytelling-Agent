"""Stage 3: model routing, strategies, budgets, caching, parallel calls, risk-triggered review,
structured local repair, failure handling, and the quality and comparison evaluations.

Everything runs on the offline mock or on fake HTTP transports: no network, no API key, no cost."""

from __future__ import annotations

import dataclasses
import json
import threading
import time

import httpx2
import pytest
from pydantic import BaseModel

from evaluations.scenarios import delta
from story_agent.config import ROLES, Settings
from story_agent.context import budget_for, budget_overrides
from story_agent.engine import StoryEngine
from story_agent.llm.anthropic_llm import AnthropicLLM
from story_agent.llm.base import CACHE_BREAK, BudgetExceeded, LLMClient, LLMError, kind_for_status, report_usage
from story_agent.llm.cache import CacheScope, ResponseCache, audience, cache_scope, make_key
from story_agent.llm.mock_llm import MockLLM
from story_agent.llm.openai_llm import OpenAILLM
from story_agent.llm.router import ModelRouter, Route, RouteConfigError, RouteTable
from story_agent.models import TurnMetrics
from story_agent.pacing import assess
from story_agent.parallel import run_parallel
from story_agent.scheduler import plain_action_intent, review_reason, touches_world_rules
from story_agent.schemas import ItemMove, ScenePlan
from story_agent.storage import JSONStorage
from story_agent.strategy import STRATEGIES, choose
from story_agent.telemetry import InstrumentedLLM, TurnBudget, TurnCancelled, checkpoint, turn_scope

class Note(BaseModel):
    note: str


THEME = "A lamplighter keeps watch over a haunted harbour"


def engine(tmp_path, llm=None, **settings):
    llm = llm if llm is not None else MockLLM()
    st = JSONStorage(tmp_path)
    return StoryEngine(llm, Settings(provider="mock", save_dir=tmp_path, **settings), st), st, llm


def table(routes: dict[str, Route], agents: dict[str, str] | None = None, default: str = "main") -> RouteTable:
    return RouteTable(routes=routes, agents=agents or {}, default=default)


def ran(story, turn=-1) -> list[str]:
    return [s.agent for s in story.decisions[turn].trace if s.ran]


class Flaky(MockLLM):
    """Raises the given errors on the next calls (any role), then behaves like the mock."""

    def __init__(self, errors: list[LLMError] | None = None, **kwargs):
        super().__init__(**kwargs)
        self.errors = list(errors or [])
        self.attempts = 0

    def _maybe(self):
        self.attempts += 1
        if self.errors:
            raise self.errors.pop(0)

    def structured(self, *, role, system, prompt, schema):
        self._maybe()
        return super().structured(role=role, system=system, prompt=prompt, schema=schema)

    def text(self, *, role, system, prompt, on_delta=None):
        self._maybe()
        return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)


# =========================================================================== 3.1 routing


def test_agents_use_their_configured_route_without_code_changes(tmp_path):
    light, main = MockLLM(), MockLLM()
    router = ModelRouter(table({"main": Route("main", "mock", "big-model"), "light": Route("light", "mock", "small-model")},
                               {"intent_interpreter": "light", "chronicler": "light"}),
                         lambda r: light if r.name == "light" else main)
    eng, _, _ = engine(tmp_path, router)
    story, _ = eng.start(THEME)
    eng.play(story, "I search the lamp room for clues")
    assert set(light.roles_called()) == {"intent_interpreter", "chronicler"}
    assert "chronicler" not in main.roles_called() and "narrator" in main.roles_called()
    calls = story.decisions[-1].metrics.calls
    assert {c.agent: (c.route, c.model) for c in calls}["chronicler"] == ("light", "small-model")
    assert {c.agent: (c.route, c.model) for c in calls}["narrator"] == ("main", "big-model")


@pytest.mark.parametrize("data, message", [
    ({}, "non-empty"),
    ({"routes": {"a": {"provider": "nope"}}}, "provider"),
    ({"routes": {"a": {"provider": "mock"}}, "agents": {"bard": "a"}}, "Unknown agent"),
    ({"routes": {"a": {"provider": "mock"}}, "agents": {"narrator": "b"}}, "undefined route"),
    ({"routes": {"a": {"provider": "mock", "fallback": "a"}}}, "itself"),
    ({"routes": {"a": {"provider": "mock", "fallback": "z"}}}, "undefined route"),
    ({"routes": {"a": {"provider": "mock", "colour": "red"}}}, "unknown keys"),
    ({"routes": {"a": {"provider": "mock", "capabilities": ["telepathy"]}}}, "capabilities"),
    ({"routes": {"a": {"provider": "mock"}}, "default": "b"}, "Default route"),
])
def test_route_configuration_is_validated(data, message):
    with pytest.raises(RouteConfigError, match=message):
        RouteTable.parse(data, {}, ROLES)


def test_model_names_come_from_configuration_not_code(monkeypatch):
    monkeypatch.setenv("SMALL_MODEL", "small-from-env")
    t = RouteTable.parse({"routes": {"a": {"provider": "anthropic", "model_env": "SMALL_MODEL"},
                                     "b": {"provider": "anthropic"},
                                     "c": {"provider": "openai", "model": "explicit"}}},
                         {"anthropic": "configured-default", "openai": "oa-default"}, ROLES)
    assert [t.routes[n].model for n in "abc"] == ["small-from-env", "configured-default", "explicit"]
    example = RouteTable.load("configs/model_routes.example.json", {"anthropic": "x"}, ROLES)
    assert example.for_role("chronicler").name == "light" and example.for_role("narrator").name == "main"


def test_route_context_budgets_reach_the_context_builder():
    router = ModelRouter(table({"main": Route("main", "mock"), "tight": Route("tight", "mock", context_budget=3000)},
                               {"narrator": "tight"}), lambda r: MockLLM())
    assert budget_for("narrator") > 3000
    with budget_overrides(router.context_budgets()):
        assert budget_for("narrator") == 3000 and budget_for("chronicler") > 3000


# =========================================================================== 3.7 failures


def test_status_codes_are_classified():
    assert [kind_for_status(s) for s in (408, 429, 529, 500, 503, 401, 403, 404, 400, 422)] == [
        "timeout", "rate_limit", "overloaded", "server", "server", "auth", "auth", "not_found", "bad_request",
        "bad_request"]
    assert LLMError("x", kind="rate_limit").retryable and not LLMError("x", kind="auth").retryable
    assert LLMError("x", kind="made-up").kind == "unknown"


def _anthropic(handler, **kwargs):
    return AnthropicLLM("claude-opus-5-5", {}, False, api_key="test-key", max_retries=0,
                        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)), **kwargs)


@pytest.mark.parametrize("status, kind, headers", [
    (429, "rate_limit", {"retry-after": "7"}), (529, "overloaded", {}), (500, "server", {}), (401, "auth", {}),
])
def test_anthropic_errors_are_classified(monkeypatch, status, kind, headers):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    body = {"type": "error", "error": {"type": "x", "message": "boom"}}
    llm = _anthropic(lambda req: httpx2.Response(status, json=body, headers=headers))
    with pytest.raises(LLMError) as err:
        llm.text(role="narrator", system="s", prompt="p")
    assert err.value.kind == kind
    assert err.value.retry_after == (7.0 if headers else None)


def test_openai_errors_are_classified(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    body = {"error": {"message": "slow down", "type": "rate_limit"}}
    llm = OpenAILLM("gpt-x", api_key="test-key", max_retries=0,
                    http_client=httpx2.Client(transport=httpx2.MockTransport(lambda r: httpx2.Response(429, json=body))))
    with pytest.raises(LLMError) as err:
        llm.text(role="narrator", system="s", prompt="p")
    assert err.value.kind == "rate_limit" and err.value.retryable


def _router(client, *, retries=2, backoff=1.0, sleeps=None, rand=1.0, **route):
    return ModelRouter(table({"main": Route("main", "mock", "m", max_retries=retries, backoff_s=backoff, **route)}),
                       lambda r: client, sleep=(sleeps.append if sleeps is not None else (lambda s: None)),
                       rand=lambda: rand)


def test_transient_errors_are_retried_with_exponential_backoff():
    sleeps: list[float] = []
    client = Flaky([LLMError("t", kind="timeout"), LLMError("o", kind="overloaded")])
    router = _router(client, sleeps=sleeps)
    metrics = TurnMetrics()
    with turn_scope(metrics):
        InstrumentedLLM(router).text(role="narrator", system="s", prompt="MODE: advance")
    assert client.attempts == 3 and sleeps == [1.0, 2.0]  # rand=1.0: the full exponential step
    assert metrics.calls[0].attempts == 3 and metrics.retries == 2 and metrics.call_count == 1


def test_provider_retry_after_hint_is_honoured():
    sleeps: list[float] = []
    router = _router(Flaky([LLMError("r", kind="rate_limit", retry_after=7)]), sleeps=sleeps)
    router.text(role="narrator", system="s", prompt="MODE: advance")
    assert sleeps == [7.0]


def test_retry_cap_then_the_turn_fails_and_commits_nothing(tmp_path):
    client = Flaky()
    router = _router(client, retries=2)
    eng, st, _ = engine(tmp_path, router)
    story, _ = eng.start(THEME)
    before, saved = story.model_dump(), (st.directory / f"{story.id}.json").read_bytes()
    client.errors = [LLMError("down", kind="server")] * 10
    with pytest.raises(LLMError):
        eng.play(story, "Climb the tower")
    assert client.attempts - 0 >= 3 and len(client.errors) == 7  # exactly 3 attempts: 1 + 2 retries
    assert story.model_dump() == before and (st.directory / f"{story.id}.json").read_bytes() == saved


def test_non_retryable_errors_fail_at_once():
    client = Flaky([LLMError("bad key", kind="auth")])
    with pytest.raises(LLMError, match="bad key"):
        _router(client).text(role="narrator", system="s", prompt="MODE: advance")
    assert client.attempts == 1


def test_streamed_prose_is_never_retried_after_it_started():
    class HalfStream(MockLLM):
        attempts = 0

        def text(self, *, role, system, prompt, on_delta=None):
            HalfStream.attempts += 1
            if on_delta:
                on_delta("The fog ")
            raise LLMError("connection dropped", kind="connection")

    shown: list[str] = []
    with pytest.raises(LLMError):
        _router(HalfStream()).text(role="narrator", system="s", prompt="p", on_delta=shown.append)
    assert HalfStream.attempts == 1 and shown == ["The fog "]


def test_fallback_needs_explicit_consent_to_change_provider():
    primary = Flaky([LLMError("o", kind="overloaded")] * 5)
    backup = MockLLM()
    clients = {"main": primary, "same": backup, "other": backup}

    def router(fallback, consent=False):
        routes = {"main": Route("main", "anthropic", "a", max_retries=1, fallback=fallback,
                                fallback_cross_provider=consent),
                  "same": Route("same", "anthropic", "b"), "other": Route("other", "openai", "c")}
        return ModelRouter(table(routes), lambda r: clients[r.name], sleep=lambda s: None)

    metrics = TurnMetrics()
    with turn_scope(metrics):
        InstrumentedLLM(router("same")).text(role="narrator", system="s", prompt="MODE: advance")
    assert metrics.calls[-1].fallback == "same" and backup.roles_called() == ["narrator"]

    primary.errors = [LLMError("o", kind="overloaded")] * 5
    with pytest.raises(LLMError):
        router("other").text(role="narrator", system="s", prompt="MODE: advance")
    assert backup.roles_called() == ["narrator"]  # private context never went to the other provider

    primary.errors = [LLMError("o", kind="overloaded")] * 5
    router("other", consent=True).text(role="narrator", system="s", prompt="MODE: advance")
    assert backup.roles_called() == ["narrator", "narrator"]


def test_cancelling_during_a_backoff_stops_at_once():
    cancel = threading.Event()
    router = ModelRouter(table({"main": Route("main", "mock", max_retries=3, backoff_s=30)}),
                         lambda r: Flaky([LLMError("o", kind="overloaded")] * 5), rand=lambda: 1.0)
    threading.Timer(0.2, cancel.set).start()
    started = time.perf_counter()
    with turn_scope(TurnMetrics(), cancel), pytest.raises(TurnCancelled):
        router.text(role="narrator", system="s", prompt="p")
    assert time.perf_counter() - started < 5


# =========================================================================== 3.2 strategies and budgets


@pytest.mark.parametrize("strategy, agents", [
    ("fast", ["narrator", "chronicler"]),
    ("balanced", ["scene_director", "narrator", "chronicler"]),
    ("cinematic", ["scene_director", "narrator", "narrative_critic", "chronicler"]),
])
def test_strategy_call_paths_for_a_picked_suggestion(tmp_path, strategy, agents):
    eng, _, llm = engine(tmp_path, strategy=strategy)
    story, _ = eng.start(THEME)
    result = eng.play(story, "Climb the tower")
    assert ran(story) == agents and story.decisions[-1].metrics.call_count == len(agents)
    assert result.strategy == strategy and story.decisions[-1].metrics.strategy == strategy
    # A picked suggestion skips the Intent Interpreter, so it may fall below the design range, never above.
    assert len(agents) <= STRATEGIES[strategy].design_calls[1]


def test_fast_reads_plain_actions_itself_but_not_rule_touching_or_meta_input(tmp_path):
    eng, _, llm = engine(tmp_path, strategy="fast")
    story, _ = eng.start(THEME)
    eng.play(story, "I sit down beside the old nets")
    assert "intent_interpreter" not in ran(story) and story.decisions[-1].metrics.call_count == 2
    eng.play(story, "I throw my lamp into the sea")  # touches the rule about oil lamps
    assert "intent_interpreter" in ran(story)
    for text in ("Rewrite the last scene please", "What is in the tower?", "I want the story to end", "Go"):
        assert plain_action_intent(story, text) is None
    assert touches_world_rules(story, "I light an electric torch")  # shares "light" with the no-electricity rule
    assert not touches_world_rules(story, "I sit down beside the old nets")


def test_auto_strategy_follows_risk(tmp_path):
    eng, _, _ = engine(tmp_path)
    story, _ = eng.start(THEME)
    p = assess(story)
    pick = lambda text, mode="advance", picked=False: choose("auto", story, player_input=text, mode=mode, pacing=p,
                                                            picked_suggestion=picked)[0].name
    assert pick("Climb the tower", picked=True) == "fast"
    assert pick("I ask Old Marsh what he heard") == "balanced"
    assert pick("I confront Old Marsh about the bell") == "cinematic"
    assert pick("anything", mode="ending") == "cinematic"
    story.outline.current_beat().tension_target = 9
    assert pick("Climb the tower", picked=True) == "cinematic"


def test_every_strategy_still_validates_state(tmp_path):
    for strategy in ("fast", "balanced", "cinematic", "auto"):
        llm = MockLLM(delta_script=[])
        eng, _, _ = engine(tmp_path / strategy, llm, strategy=strategy)
        story, _ = eng.start(THEME)
        bad = delta(item_moves=[ItemMove(item="brass key", from_owner="Ilse", to_owner="protagonist")])
        llm.delta_script = [bad, bad, bad]
        eng.play(story, "Climb the tower")
        assert story.decisions[-1].validation.rejected, strategy
        assert story.state.inventory.count("brass key") == 1


def test_call_budget_skips_optional_steps_first(tmp_path):
    eng, _, _ = engine(tmp_path, strategy="cinematic", turn_max_calls=3)
    story, _ = eng.start(THEME)
    eng.play(story, "Climb the tower")
    critic = [s for s in story.decisions[-1].trace if s.agent == "narrative_critic"][0]
    assert not critic.ran and "budget" in critic.reason
    assert story.decisions[-1].metrics.call_count == 3 and story.version == 2


def test_exhausted_call_budget_fails_the_turn_without_committing(tmp_path):
    eng, st, _ = engine(tmp_path)
    story, _ = eng.start(THEME)
    eng.settings = dataclasses.replace(eng.settings, turn_max_calls=1)
    before = story.model_dump()
    with pytest.raises(BudgetExceeded):
        eng.play(story, "Climb the tower")
    assert story.model_dump() == before and st.load(story.id).version == 1


def test_token_budget_is_enforced():
    class Reporting(MockLLM):
        def text(self, *, role, system, prompt, on_delta=None):
            report_usage(1000, 500)
            return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)

    llm = InstrumentedLLM(Reporting())
    with turn_scope(TurnMetrics(), budget=TurnBudget(max_tokens=1500)):
        llm.text(role="narrator", system="s", prompt="MODE: advance")
        with pytest.raises(BudgetExceeded, match="1500 tokens"):
            llm.text(role="narrator", system="s", prompt="MODE: advance")


# =========================================================================== 3.3 caching


def test_cache_keys_separate_stories_branches_versions_audiences_and_roles():
    base = dict(provider="mock", model="m", role="narrator", kind="text", schema="", system="s", prompt="p")
    assert make_key(**base) is None  # outside a turn nothing is cached
    keys = set()
    for scope in (CacheScope("a", "main", 1), CacheScope("b", "main", 1), CacheScope("a", "side", 1),
                  CacheScope("a", "main", 2)):
        with cache_scope(scope):
            keys.add(make_key(**base))
            with audience("character:Ilse"):
                keys.add(make_key(**base))
            keys.add(make_key(**{**base, "role": "chronicler"}))
            keys.add(make_key(**{**base, "model": "other"}))
    assert len(keys) == 16


def test_a_retried_turn_reuses_the_calls_that_succeeded(tmp_path):
    from tests.test_transactions import FaultyLLM

    llm = FaultyLLM("chronicler", LLMError("timed out", kind="timeout"))
    eng, _, _ = engine(tmp_path, llm)
    story, _ = eng.start(THEME)
    llm.armed = True
    with pytest.raises(LLMError):
        eng.play(story, "Climb the tower")
    assert llm.roles_called()[-2:] == ["scene_director", "narrator"]  # the failed call is not recorded
    calls_before = len(llm.calls)
    eng.play(story, "Climb the tower")
    assert llm.roles_called()[calls_before:] == ["chronicler"]  # director and narrator came from the cache
    m = story.decisions[-1].metrics
    assert m.cache_hits == 2 and m.call_count == 1 and story.version == 2


def test_cached_answers_never_cross_a_committed_turn(tmp_path):
    eng, _, llm = engine(tmp_path)
    story, _ = eng.start(THEME)
    eng.play(story, "I keep watch")
    eng.play(story, "I keep watch")
    assert story.decisions[-1].metrics.cache_hits == 0


def test_response_cache_is_bounded_and_expires():
    now = [0.0]
    cache = ResponseCache(max_entries=2, ttl_s=10, clock=lambda: now[0])
    for k in "abc":
        cache.put(k, k)
    assert cache.get("a") is None and cache.get("c") == "c" and len(cache) == 2
    now[0] = 11
    assert cache.get("c") is None and cache.hit_rate == pytest.approx(1 / 3)


def test_anthropic_prompt_cache_marks_the_stable_prefix(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps({"note": "Fog."})}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 50, "output_tokens": 5, "cache_read_input_tokens": 900,
                      "cache_creation_input_tokens": 0}})

    metrics = TurnMetrics()
    with turn_scope(metrics):
        InstrumentedLLM(_anthropic(handler, prompt_cache=True)).structured(
            role="chronicler", system="SYSTEM", prompt=f"WORLD AND CAST{CACHE_BREAK}STATE", schema=Note)
    body = seen["body"]
    assert body["system"] == [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}]
    stable, dynamic = body["messages"][0]["content"]
    assert stable == {"type": "text", "text": "WORLD AND CAST", "cache_control": {"type": "ephemeral"}}
    assert dynamic == {"type": "text", "text": "STATE"}
    call = metrics.calls[0]
    assert (call.cache_read_tokens, call.cache_write_tokens) == (900, 0)
    assert call.cacheable_chars == len("SYSTEM") + len("WORLD AND CAST")

    _anthropic(handler).structured(role="chronicler", system="SYSTEM", prompt=f"WORLD{CACHE_BREAK}STATE", schema=Note)
    assert seen["body"]["system"] == "SYSTEM" and seen["body"]["messages"][0]["content"] == "WORLD\n\nSTATE"


def test_the_cache_marker_never_reaches_other_clients(tmp_path):
    class Spy(MockLLM):
        prompts: list[str] = []

        def structured(self, *, role, system, prompt, schema):
            Spy.prompts.append(prompt)
            return super().structured(role=role, system=system, prompt=prompt, schema=schema)

        def text(self, *, role, system, prompt, on_delta=None):
            Spy.prompts.append(prompt)
            return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)

    eng, _, _ = engine(tmp_path, Spy())
    story, _ = eng.start(THEME)
    eng.play(story, "Question Old Marsh")
    assert Spy.prompts and not any(CACHE_BREAK.strip() in p for p in Spy.prompts)
    assert story.decisions[-1].metrics.calls[0].cacheable_chars > 0


# =========================================================================== 3.4 parallel work


def test_parallel_jobs_keep_their_order_and_the_concurrency_limit():
    running, peak, lock = [0], [0], threading.Lock()

    def job(i, pause):
        def run():
            with lock:
                running[0] += 1
                peak[0] = max(peak[0], running[0])
            time.sleep(pause)
            with lock:
                running[0] -= 1
            return i
        return run

    jobs = [job(i, p) for i, p in enumerate([0.15, 0.01, 0.1, 0.02, 0.05])]
    assert run_parallel(jobs, max_workers=2) == [0, 1, 2, 3, 4] and peak[0] <= 2


def test_a_failed_parallel_job_stops_its_siblings_and_raises():
    stopped = []

    def slow():
        for _ in range(100):
            time.sleep(0.01)
            try:
                checkpoint()
            except TurnCancelled:
                stopped.append(True)
                raise
        return "done"

    def broken():
        time.sleep(0.05)
        raise LLMError("bad output", kind="invalid_output")

    with pytest.raises(LLMError, match="bad output"):
        run_parallel([slow, broken], max_workers=2)
    time.sleep(0.2)
    assert stopped == [True]


def test_parallel_group_times_out():
    with pytest.raises(LLMError) as err:
        run_parallel([lambda: time.sleep(1), lambda: 1], max_workers=2, timeout_s=0.1)
    assert err.value.kind == "timeout"


def test_parallel_jobs_run_inside_the_turn(tmp_path):
    llm = InstrumentedLLM(MockLLM())
    metrics, cancel = TurnMetrics(), threading.Event()
    with turn_scope(metrics, cancel):
        run_parallel([lambda: llm.text(role="narrator", system="s", prompt="MODE: advance")] * 3, max_workers=3)
        assert metrics.call_count == 3 and len({c.parallel_group for c in metrics.calls}) == 1
        cancel.set()
        with pytest.raises(TurnCancelled):
            run_parallel([lambda: llm.text(role="narrator", system="s", prompt="p")] * 2, max_workers=2)


def test_character_calls_run_in_parallel_and_merge_in_order(tmp_path):
    eng, _, llm = engine(tmp_path, strategy="cinematic")
    story, _ = eng.start(THEME)
    eng.play(story, "I confront Ilse and Old Marsh together")
    calls = [c for c in story.decisions[-1].metrics.calls if c.agent == "character_agent"]
    assert len(calls) == 2 and calls[0].parallel_group and calls[0].parallel_group == calls[1].parallel_group
    assert "parallel" in [s.reason for s in story.decisions[-1].trace if s.agent == "character_agent"][0]


def test_critic_and_chronicler_share_the_draft_in_parallel(tmp_path):
    llm = MockLLM(inject_critic_rejection=False)
    eng, _, _ = engine(tmp_path, llm, strategy="cinematic")
    story, _ = eng.start(THEME)
    eng.play(story, "Climb the tower")
    calls = {c.agent: c for c in story.decisions[-1].metrics.calls}
    assert calls["narrative_critic"].parallel_group == calls["chronicler"].parallel_group != 0
    # A rejected draft: the parallel record is discarded and the rewrite is recorded instead.
    llm.inject_critic_rejection = True
    eng.play(story, "Walk into the fog")
    agents = [c.agent for c in story.decisions[-1].metrics.calls]
    assert agents.count("chronicler") == 2 and agents.count("narrator") == 2
    assert any("discarded" in n for n in story.decisions[-1].dispatch_notes)


# =========================================================================== 3.5 risk-triggered review


def _plan(**kw):
    base = dict(scene_goal="Move on.", location="The Lamp Tower", outcome="It works.", events=["Fog."],
                involved_characters=[], pivotal=False, tension=4, ending_hook="Hook.", narrator_notes="")
    return ScenePlan(**{**base, **kw})


def test_review_policies(tmp_path):
    eng, _, _ = engine(tmp_path)
    story, _ = eng.start(THEME)
    calm = "The fog lies quiet over the harbour while you trim the wick and watch the water. " * 6
    assert review_reason(story, "advance", _plan(), calm, "hard") == ""
    assert review_reason(story, "advance", _plan(), calm, "risk") == ""
    assert "every scene" in review_reason(story, "advance", _plan(), calm, "always")
    assert "turning point" in review_reason(story, "advance", _plan(pivotal=True), calm, "hard")
    assert "death" in review_reason(story, "advance", _plan(events=["Ilse is killed."]), calm, "hard")
    leak = calm + " Everyone learns that Marsh silenced the bell himself."
    assert "secret" in review_reason(story, "advance", _plan(), leak, "hard")
    assert review_reason(story, "advance", _plan(tension=9), calm, "hard") == ""
    assert "High-tension" in review_reason(story, "advance", _plan(tension=9), calm, "risk")
    assert "new place" in review_reason(story, "advance", _plan(location="The Moon"), calm, "risk")
    assert "new character" in review_reason(story, "advance", _plan(involved_characters=["Zed"]), calm, "risk")
    pressing = _plan(involved_characters=["Old Marsh"], events=["Wren demands the truth."])
    assert "secret" in review_reason(story, "advance", pressing, calm, "risk")
    assert review_reason(story, "advance", _plan(involved_characters=["Old Marsh"]), calm, "risk") == ""


# =========================================================================== 3.6 structured local repair


def test_local_repair_rewrites_and_records_again(tmp_path):
    llm = MockLLM(delta_script=[])
    eng, _, _ = engine(tmp_path, llm)
    story, _ = eng.start(THEME)
    bad = delta(item_moves=[ItemMove(item="brass key", from_owner="Ilse", to_owner="protagonist")])
    good = delta(item_moves=[ItemMove(item="rusty hook", from_owner="world", to_owner="protagonist")])
    llm.delta_script = [bad, good]
    eng.play(story, "Climb the tower")
    report = story.decisions[-1].validation
    assert [r.type for r in report.repaired] == ["item_transferred"] and not report.rejected and not report.degraded
    assert "rusty hook" in story.state.inventory and story.decisions[-1].metrics.repairs == 1
    assert ran(story).count("narrator") == 2 and ran(story).count("chronicler") == 2


def test_repair_limit_then_only_valid_changes_are_committed(tmp_path):
    llm = MockLLM(delta_script=[])
    eng, _, _ = engine(tmp_path, llm)
    story, _ = eng.start(THEME)
    bad = delta(minutes_passed=30, item_moves=[ItemMove(item="brass key", from_owner="Ilse", to_owner="protagonist")])
    llm.delta_script = [bad, bad, bad]
    clock = story.state.clock_minutes
    eng.play(story, "Climb the tower")
    report = story.decisions[-1].validation
    assert report.degraded and [r.type for r in report.rejected] == ["item_transferred"]
    assert story.state.clock_minutes == clock + 30  # the valid part of the record was applied
    assert story.decisions[-1].metrics.repairs == 1  # balanced allows one repair round

    llm.delta_script = [bad]
    eng2, _, _ = engine(tmp_path / "fast", llm, strategy="fast")
    s2, _ = eng2.start(THEME)
    llm.delta_script = [bad]
    eng2.play(s2, "Climb the tower")
    assert s2.decisions[-1].metrics.repairs == 0 and s2.decisions[-1].validation.degraded


# =========================================================================== 3.8 / 3.9 evaluation


def test_quality_score_has_six_weighted_dimensions(tmp_path):
    from evaluations.quality import THRESHOLDS, WEIGHTS, score_story

    assert sum(WEIGHTS.values()) == pytest.approx(1.0) and len(WEIGHTS) == 6 and set(WEIGHTS) <= set(THRESHOLDS)
    eng, _, _ = engine(tmp_path)
    story, _ = eng.start(THEME)
    for move in ("Climb the tower", "I search the lamp room"):
        eng.play(story, move)
    report = score_story(story)
    assert set(report.scores) == set(WEIGHTS) and 0 <= report.overall <= 1 and not report.calibrated
    leaked = story.model_copy(deep=True)
    leaked.segments[-1].text += " Then Old Marsh admits it: he silenced the bell himself."
    assert score_story(leaked).scores["character_consistency"] < report.scores["character_consistency"]
    broken = story.model_copy(deep=True)
    broken.state.inventory.append("forged coin")
    assert score_story(broken).scores["world_consistency"] == 0.0


def test_model_judge_and_human_calibration():
    from evaluations.quality import JudgeScores, calibrate, combine, judge_story, score_story, spearman

    class Judge(LLMClient):
        name = "judge"

        def structured(self, *, role, system, prompt, schema):
            return JudgeScores(world_consistency=11, causality=8, character_consistency=6, player_agency=7,
                               literary=0, emotion_pacing=5, evidence=["e"] * 6)

        def text(self, **kw):
            raise AssertionError

    story = _played_story()
    judged = judge_story(Judge(), story)
    assert judged.scores["world_consistency"] == 1.0 and judged.scores["literary"] == 0.1  # clamped in code
    assert combine(score_story(story), judged).source == "combined"
    assert calibrate([{}] * 3, [{}] * 3)["status"] == "insufficient"
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0 and spearman([1, 2, 3], [3, 2, 1]) == -1.0


def _played_story():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        eng, _, _ = engine(Path(tmp))
        story, _ = eng.start(THEME)
        eng.play(story, "Climb the tower")
    return story


def test_strategy_comparison_runs_offline(tmp_path):
    from evaluations.compare_strategies import SESSION, compare

    report = compare(["baseline", "fast", "cinematic"], moves=SESSION[:4], scenarios=False)
    rows = report["strategies"]
    assert rows["fast"]["calls_per_turn"] < rows["baseline"]["calls_per_turn"] < rows["cinematic"]["calls_per_turn"]
    assert all(r["invariant_failures"] == 0 for r in rows.values())
    assert rows["baseline"]["retry_rate"] > 0  # the injected overloads were retried, not fatal
    assert "simulated" in report["latency_model"]["note"]
