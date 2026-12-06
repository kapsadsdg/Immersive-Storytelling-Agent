"""Stage 1 turn transactions: all-or-nothing commits, idempotency, conflicts, cancellation,
fault injection, migration of old saves, the player view and per-turn metrics."""

from __future__ import annotations

import json
import logging
import threading

import pydantic
import pytest
from fastapi.testclient import TestClient

from story_agent import storage as storage_module
from story_agent.config import Settings
from story_agent.engine import HistoryViolation, StoryEngine
from story_agent.llm.base import LLMError
from story_agent.llm.mock_llm import MockLLM
from story_agent.models import SCHEMA_VERSION
from story_agent.schemas import IntentReading
from story_agent.state_reducer import replay
from story_agent.storage import JSONStorage, StoryConflict
from story_agent.telemetry import TurnCancelled
from story_agent.views import player_view
from story_agent.web.app import create_app


class FaultyLLM(MockLLM):
    """Mock that fails the n-th call of one agent role with a chosen exception."""

    def __init__(self, role: str, exc: BaseException, nth: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.fail_role, self.exc, self.nth, self.seen = role, exc, nth, 0
        self.armed = False

    def _maybe_fail(self, role: str) -> None:
        if self.armed and role == self.fail_role:
            self.seen += 1
            if self.seen == self.nth:
                raise self.exc

    def structured(self, *, role, system, prompt, schema):
        self._maybe_fail(role)
        return super().structured(role=role, system=system, prompt=prompt, schema=schema)

    def text(self, *, role, system, prompt, on_delta=None):
        self._maybe_fail(role)
        return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)


def make(tmp_path, llm=None):
    llm = llm or MockLLM()
    st = JSONStorage(tmp_path)
    return StoryEngine(llm, Settings(provider="mock", save_dir=tmp_path), st), st, llm


def file_bytes(st, story_id):
    return (st.directory / f"{story_id}.json").read_bytes()


# --------------------------------------------------------------------------- all-or-nothing


@pytest.mark.parametrize("role, exc", [
    ("chronicler", LLMError("Anthropic API error 408: request timed out")),          # model timeout
    ("scene_director", LLMError("Model did not return valid JSON for ScenePlan")),   # invalid JSON (adapter)
    ("chronicler", pydantic.ValidationError.from_exception_data("ChronicleDelta", [])),  # malformed output escaping
    ("narrator", RuntimeError("provider crashed mid-stream")),
])
def test_failed_turn_changes_nothing(tmp_path, role, exc):
    llm = FaultyLLM(role, exc)
    eng, st, _ = make(tmp_path, llm)
    story, _ = eng.start("t")
    before, saved = story.model_copy(deep=True), file_bytes(st, story.id)
    llm.armed = True
    with pytest.raises(type(exc)):
        eng.play(story, "I light my lamp and listen")
    assert story == before
    assert file_bytes(st, story.id) == saved
    assert not list(tmp_path.glob("*.tmp"))


def test_save_failure_changes_nothing_and_leaves_no_temp_file(tmp_path, monkeypatch):
    eng, st, _ = make(tmp_path)
    story, _ = eng.start("t")
    before, saved = story.model_copy(deep=True), file_bytes(st, story.id)

    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(storage_module.os, "replace", broken_replace)
    with pytest.raises(OSError):
        eng.play(story, "Climb the tower")
    assert story == before and file_bytes(st, story.id) == saved
    assert not list(tmp_path.glob("*.json.tmp"))


def test_cancelled_turn_changes_nothing(tmp_path, caplog):
    eng, st, _ = make(tmp_path)
    story, _ = eng.start("t")
    before, saved = story.model_copy(deep=True), file_bytes(st, story.id)
    cancel = threading.Event()

    def on_event(e):
        if e.kind == "delta":  # cancel while the Narrator is streaming
            cancel.set()

    with caplog.at_level(logging.INFO, logger="story_agent.metrics"):
        with pytest.raises(TurnCancelled):
            eng.play(story, "Climb the tower", on_event=on_event, cancel=cancel)
    assert story == before and file_bytes(st, story.id) == saved
    assert json.loads(caplog.records[-1].getMessage())["commit_status"] == "cancelled"


def test_failed_opening_saves_nothing(tmp_path):
    llm = FaultyLLM("chronicler", LLMError("timed out"))
    llm.armed = True
    eng, st, _ = make(tmp_path, llm)
    with pytest.raises(LLMError):
        eng.start("t")
    assert st.list() == [] and not list(tmp_path.glob("*.json"))


def test_history_guard_refuses_rewriting_committed_scenes(tmp_path, monkeypatch):
    eng, st, _ = make(tmp_path)
    story, _ = eng.start("t")
    before = story.model_copy(deep=True)
    original = eng._play

    def tampering(working, *args):
        result = original(working, *args)
        working.segments[0] = working.segments[0].model_copy(update={"text": "History, rewritten."})
        return result

    monkeypatch.setattr(eng, "_play", tampering)
    with pytest.raises(HistoryViolation):
        eng.play(story, "Climb the tower")
    assert story == before


# --------------------------------------------------------------------------- idempotency and conflicts


def test_repeated_request_is_not_applied_twice(tmp_path):
    eng, st, llm = make(tmp_path)
    story, _ = eng.start("t")
    first = eng.play(story, "Climb the tower", request_id="req-1")
    calls, segments, events, version = len(llm.calls), len(story.segments), len(story.event_log), story.version
    again = eng.play(story, "Climb the tower", request_id="req-1")
    assert again.duplicate and again.text == first.text and again.version == first.version == version
    assert (len(llm.calls), len(story.segments), len(story.event_log), story.version) == (calls, segments, events, version)


def test_stale_writer_is_refused(tmp_path):
    eng, st, _ = make(tmp_path)
    story, _ = eng.start("t")
    a, b = st.load(story.id), st.load(story.id)  # two players open the same story
    eng.play(a, "Climb the tower")
    b_before = b.model_copy(deep=True)
    with pytest.raises(StoryConflict):
        eng.play(b, "Question Old Marsh")
    assert b == b_before
    on_disk = st.load(story.id)
    assert on_disk.version == 2 and on_disk.segments[-1].user_input == "Climb the tower"


def test_expected_version_mismatch_is_refused_before_any_model_call(tmp_path):
    eng, st, llm = make(tmp_path)
    story, _ = eng.start("t")
    calls = len(llm.calls)
    with pytest.raises(StoryConflict):
        eng.play(story, "Climb the tower", expected_version=story.version + 1)
    assert len(llm.calls) == calls


def test_concurrent_turns_on_one_story_never_both_commit(tmp_path):
    eng, st, _ = make(tmp_path, MockLLM(delay=0.02))
    story, _ = eng.start("t")
    copies = [st.load(story.id) for _ in range(4)]
    outcomes: list[str] = []

    def run(s, text):
        try:
            eng.play(s, text)
            outcomes.append("ok")
        except StoryConflict:
            outcomes.append("conflict")

    threads = [threading.Thread(target=run, args=(c, f"I try move {i}")) for i, c in enumerate(copies)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    final = st.load(story.id)
    assert outcomes.count("ok") == final.version - 1 >= 1
    assert len(final.segments) == final.version  # one scene per committed turn, none lost or doubled
    assert replay(final.initial_state, final.event_log) == final.state


# --------------------------------------------------------------------------- replay, rollback, migration


def test_full_story_replays_and_rolls_back_consistently(tmp_path):
    eng, st, _ = make(tmp_path)
    story, _ = eng.start("t")
    for text in ["Climb the tower", "Question Old Marsh", "rewrite that so the stairs are broken",
                 "from now on the plot should involve pirates, revise it", "I confront the Warden"]:
        eng.play(story, text)
        assert replay(story.initial_state, story.event_log) == story.state, text
    versions = [d.metrics.commit_status for d in story.decisions if d.metrics]
    assert set(versions) == {"committed"} and story.version == 6
    assert {"oil lamp", "brass key"} <= set(story.state.inventory)  # never silently dropped any more


_V2_CHARACTER = ("alive", "inventory")
_V3_CHARACTER = ("id", "goal", "mood", "location", "plan", "relations")
_V3_STATE = ("scheduled", "world_log", "schedule_seq")
_V3_EVENTS = {"relationship_set", "mood_set", "plan_set", "goal_set", "npc_moved", "world_event_scheduled",
              "world_event_cancelled", "world_event_fired", "event_discovered"}
_V4_STORY = ("branch_id", "lineage_id", "branch_label", "parent_story_id", "parent_branch_id", "fork_version",
             "fork_turn_id", "checkpoints")


def _as_version_4(data: dict) -> dict:
    """Strip everything schema 5 (stage 6) added, to imitate a save from the stage 5 release."""
    data["schema_version"] = 4
    data.pop("direction", None)
    for cp in data.get("checkpoints", []):
        cp.pop("direction", None)
    for d in data["decisions"]:
        assert d.get("mode", "reader") == "reader", "a stage 5 save has reader turns only"
        d.pop("mode", None)
        d.pop("target", None)
    return data


def _as_version_3(data: dict) -> dict:
    """Strip everything schema 4 and 5 (stages 5-6) added, to imitate a save from the stage 4 release."""
    _as_version_4(data)
    data["schema_version"] = 3
    for key in _V4_STORY:
        data.pop(key, None)
    for outline in [data["outline"]] + [snap["outline"] for snap in data["snapshots"]]:
        outline.pop("graph", None)
    for d in data["decisions"]:
        d.pop("plot", None)
    return data


def _as_version_2(data: dict) -> dict:
    """Strip everything schema 3 and 4 (stages 4-5) added, to imitate a save from the stage 1-3 releases."""
    _as_version_3(data)
    data["schema_version"] = 2
    for state in [data["state"], data["initial_state"]] + [snap["state"] for snap in data["snapshots"]]:
        for key in _V3_STATE:
            state.pop(key, None)
        for c in state["characters"]:
            for key in _V3_CHARACTER:
                c.pop(key, None)
    for d in data["decisions"]:
        d.pop("world", None)
    data["event_log"] = [e for e in data["event_log"] if e.get("visibility", "public") == "public"
                         and e["type"] not in _V3_EVENTS]
    for e in data["event_log"]:
        e.pop("visibility", None)
    return data


def _as_version_1(data: dict) -> dict:
    """Strip everything schema 2, 3 and 4 added, recursively, to imitate a save from the original release."""
    _as_version_3(data)
    for key in ("schema_version", "version", "initial_state", "event_log", "request_log", "migrated_from"):
        data.pop(key, None)
    for c in data["state"]["characters"]:
        for key in _V2_CHARACTER + _V3_CHARACTER:
            c.pop(key, None)
    for key in ("clock_minutes",) + _V3_STATE:
        data["state"].pop(key, None)
    for d in data["decisions"]:
        for key in ("request_id", "validation", "metrics", "world"):
            d.pop(key, None)
    for snap in data["snapshots"]:
        snap.pop("event_log_len", None)
        for c in snap["state"]["characters"]:
            for key in _V2_CHARACTER + _V3_CHARACTER:
                c.pop(key, None)
        for key in ("clock_minutes",) + _V3_STATE:
            snap["state"].pop(key, None)
    return data


def test_old_save_is_backed_up_migrated_and_playable(tmp_path):
    eng, st, _ = make(tmp_path)
    story, _ = eng.start("t")
    eng.play(story, "Climb the tower")
    path = st.directory / f"{story.id}.json"
    v1 = json.dumps(_as_version_1(json.loads(path.read_text(encoding="utf-8"))), indent=2)
    path.write_text(v1, encoding="utf-8")

    loaded = st.load(story.id)
    backup = st.backup_dir / f"{story.id}.v1.json"
    assert backup.read_text(encoding="utf-8") == v1  # original preserved before anything is written
    assert loaded.migrated_from == 1 and loaded.schema_version == SCHEMA_VERSION and loaded.version == 0
    assert loaded.segments == story.segments and loaded.state.inventory == story.state.inventory

    eng.play(loaded, "Question Old Marsh")
    assert st.load(story.id).version == 1 and backup.read_text(encoding="utf-8") == v1
    assert replay(loaded.initial_state, loaded.event_log) == loaded.state
    loaded.restore_last_snapshot()  # a pre-migration snapshot cannot break the event log
    assert replay(loaded.initial_state, loaded.event_log) == loaded.state


# --------------------------------------------------------------------------- player view


def _hidden_strings(story) -> list[str]:
    hidden = [c.secret for c in story.characters if c.secret] + [c.motivation for c in story.characters]
    hidden += ["The bell's clapper is hidden under the tower stairs.", "A hidden channel runs under the Drowned Market."]
    current = story.outline.current_beat()
    for b in story.outline.beats:
        if b.status == "pending":
            hidden += [b.title, b.description]
        elif current is not None and b.id == current.id:
            hidden.append(b.description)
    if story.outline.central_conflict:
        hidden.append(story.outline.central_conflict)
    return hidden


def test_player_view_hides_secrets_and_future_plot(tmp_path):
    eng, st, _ = make(tmp_path)
    story, _ = eng.start("t")
    streamed: list[dict] = []
    for text in ["Question Old Marsh", "I confront the Warden"]:
        eng.play(story, text, on_event=lambda e: streamed.append({"kind": e.kind, **e.data}))
    view = json.dumps(player_view(story), ensure_ascii=False)
    stream = json.dumps(streamed, ensure_ascii=False)
    hidden = _hidden_strings(story)
    assert hidden, "the fixture must contain hidden facts"
    for secret in hidden:
        assert secret not in view, secret
        assert secret not in stream, secret
    assert json.loads(view)["outline"]["upcoming_beats"] >= 1


def test_web_api_serves_only_the_player_view(tmp_path):
    client = TestClient(create_app(Settings(provider="mock", save_dir=tmp_path), MockLLM()))
    lines = client.post("/api/stories", json={"theme": "a bell"}).text
    story_id = json.loads(lines.splitlines()[-1])["story"]["id"]
    lines += client.post(f"/api/stories/{story_id}/turns", json={"input": "Question Old Marsh"}).text
    lines += client.get(f"/api/stories/{story_id}").text
    full = JSONStorage(tmp_path).load(story_id)
    for secret in _hidden_strings(full):
        assert secret not in lines, secret
    assert client.get(f"/api/stories/{story_id}/debug").status_code == 404


def test_debug_view_is_opt_in(tmp_path):
    client = TestClient(create_app(Settings(provider="mock", save_dir=tmp_path, debug_view=True), MockLLM()))
    story_id = json.loads(client.post("/api/stories", json={"theme": "a bell"}).text.splitlines()[-1])["story"]["id"]
    debug = client.get(f"/api/stories/{story_id}/debug")
    assert debug.status_code == 200 and "He silenced the bell himself." in debug.text


def test_web_turns_are_idempotent_and_version_checked(tmp_path):
    client = TestClient(create_app(Settings(provider="mock", save_dir=tmp_path), MockLLM()))
    story = json.loads(client.post("/api/stories", json={"theme": "t"}).text.splitlines()[-1])["story"]
    body = {"input": "Climb the tower", "request_id": "abc123", "expected_version": story["version"]}
    first = json.loads(client.post(f"/api/stories/{story['id']}/turns", json=body).text.splitlines()[-1])
    again = json.loads(client.post(f"/api/stories/{story['id']}/turns", json=body).text.splitlines()[-1])
    assert first["result"]["version"] == again["result"]["version"] == 2 and again["result"]["duplicate"]
    stale = client.post(f"/api/stories/{story['id']}/turns",
                        json={"input": "Question Old Marsh", "expected_version": 1})
    assert stale.status_code == 409
    assert client.post(f"/api/stories/{story['id']}/cancel").status_code == 409  # no turn running
    assert JSONStorage(tmp_path).load(story["id"]).version == 2


# --------------------------------------------------------------------------- metrics


def test_turn_metrics_are_recorded_without_story_text(tmp_path, caplog):
    eng, st, llm = make(tmp_path)
    story, _ = eng.start("t")
    calls_before = len(llm.calls)
    with caplog.at_level(logging.INFO, logger="story_agent.metrics"):
        result = eng.play(story, "Question Old Marsh", request_id="r-42")
    m = story.decisions[-1].metrics
    assert m.commit_status == "committed" and m.request_id == "r-42" and m.story_id == story.id
    assert m.call_count == len(llm.calls) - calls_before
    assert [c.agent for c in m.calls] == [role for role, _ in llm.calls[calls_before:]]
    assert all(c.model and c.duration_ms >= 0 and c.input_tokens is None for c in m.calls)  # mock reports no tokens
    line = json.loads(caplog.records[-1].getMessage())
    assert line["commit_status"] == "committed" and line["calls"] == m.call_count
    serialized = m.model_dump_json() + caplog.records[-1].getMessage()
    assert result.text[:40] not in serialized and "Question Old Marsh" not in serialized


def test_validation_report_is_saved_with_the_turn(tmp_path):
    eng, st, llm = make(tmp_path)
    story, _ = eng.start("t")
    from story_agent.schemas import ChronicleDelta, ItemMove

    bad = ChronicleDelta(location="", time_label="", minutes_passed=-5, situation="Still here", protagonist_condition="",
                         item_moves=[ItemMove(item="crown", from_owner="protagonist", to_owner="Ilse")],
                         new_characters=[], characters_entered=[], characters_left=[], character_changes=[],
                         knowledge_gained=[], threads_opened=[], threads_resolved=[], tension=4, summary="s",
                         new_key_events=[], beat_completed=False, major_turn=False, suggested_choices=["a", "b"],
                         nodes_reached=[])
    llm.delta_script.extend([bad, bad])  # the first record and the one repair round both report the bad changes
    eng.play(story, "Climb the tower")
    report = story.decisions[-1].validation
    assert {r.type for r in report.rejected} == {"item_transferred", "time_advanced"} and report.degraded
    assert "crown" not in story.state.inventory and report.accepted >= 3
    assert replay(story.initial_state, story.event_log) == story.state


def test_intent_reading_schema_is_unchanged():
    # Guard against accidental changes to an LLM-facing schema that other tests rely on.
    assert "plot_change_request" in IntentReading.model_fields
