"""Stage 6: play modes (reader, character, director, developer), the turn API's validation and error codes,
cancel / retry, branch switching and save import / export, permissions between the player view, the developer
view and exports, log redaction and the page's output escaping.

Offline only (MockLLM). The acceptance criteria of the roadmap each have tests here:
  * the old CLI and web features keep working and the new modes have clear boundaries;
  * the commit status of each turn and the visible branches can be seen; errors are recoverable;
  * the player view, the developer view and exports each show only what they should;
  * the new APIs and the page's key flows are tested.
"""

from __future__ import annotations

import io
import json
import logging
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from rich.console import Console

from evaluations.scenarios import delta
from story_agent import branching, modes
from story_agent.cli import StoryCLI
from story_agent.config import Settings
from story_agent.engine import StoryEngine
from story_agent.llm.cache import current_audience
from story_agent.llm.mock_llm import MockLLM
from story_agent.models import SCHEMA_VERSION
from story_agent.schemas import ItemMove
from story_agent.state_reducer import replay
from story_agent.storage import JSONStorage
from story_agent.telemetry import TurnCancelled
from story_agent.views import developer_view, player_view, transcript_export
from story_agent.web.app import create_app
from tests.test_transactions import _as_version_4

THEME = "A lamplighter keeps watch over a haunted harbour"
SECRETS = ("He silenced the bell himself.", "She owes the fog a debt.")  # the mock cast's secrets
PAGE = Path(__file__).resolve().parents[1] / "story_agent" / "web" / "static" / "index.html"


class Spy(MockLLM):
    """Records every prompt with the role and the audience (permission boundary) it was made under."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.seen: list[tuple[str, str, str]] = []

    def structured(self, *, role, system, prompt, schema):
        self.seen.append((role, current_audience(), prompt))
        return super().structured(role=role, system=system, prompt=prompt, schema=schema)

    def text(self, *, role, system, prompt, on_delta=None):
        self.seen.append((role, current_audience(), prompt))
        return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)

    def since(self, mark: int, role: str | None = None) -> list[tuple[str, str, str]]:
        return [s for s in self.seen[mark:] if role is None or s[0] == role]


def engine(tmp_path, llm=None, **settings):
    llm = llm if llm is not None else MockLLM()
    st = JSONStorage(tmp_path)
    return StoryEngine(llm, Settings(provider="mock", save_dir=tmp_path, **settings), st), st, llm


def started(tmp_path, llm=None, **settings):
    eng, st, llm = engine(tmp_path, llm, **settings)
    story, _ = eng.start(THEME)
    story.pacing.target_turns = 200  # keep the pacing limit from ending a long test
    return eng, st, llm, story


def saved(st, story):
    return (st.directory / f"{story.id}.json").read_text(encoding="utf-8")


def stream(client, url, body):
    """POST a streaming endpoint; returns (status code, parsed events)."""
    res = client.post(url, json=body)
    if res.status_code != 200:
        return res.status_code, [res.json()]
    return 200, [json.loads(line) for line in res.text.splitlines() if line.strip()]


# --------------------------------------------------------------------------- 6.3 character mode


@pytest.mark.parametrize("strategy", ["fast", "balanced", "cinematic"])
def test_character_mode_talks_with_one_character_from_their_own_knowledge(tmp_path, strategy):
    spy = Spy()
    eng, _, _, story = started(tmp_path, llm=spy, strategy=strategy, response_cache=False)
    assert modes.talk_targets(story) == ["Old Marsh"]
    mark, before = len(spy.seen), len(story.segments)

    result = eng.play(story, "Who rang the bell three nights ago?", mode="character", target="old marsh")

    assert result.mode == "character" and result.action == "advance"
    assert len(story.segments) == before + 1
    assert story.segments[-1].user_input == "To Old Marsh: Who rang the bell three nights ago?"
    d = story.decisions[-1]
    assert (d.mode, d.target, d.user_input) == ("character", "Old Marsh", "Who rang the bell three nights ago?")
    assert not spy.since(mark, "intent_interpreter")  # words to a character are never read as a command
    calls = spy.since(mark, "character_agent")
    assert len(calls) == 1 and calls[0][1] == "character:Old Marsh"  # one call, in their own audience
    prompt = calls[0][2]
    assert "He silenced the bell himself." in prompt  # their own secret: they may act on it
    assert "She owes the fog a debt." not in prompt and "hidden channel" not in prompt  # never anyone else's
    assert "Old Marsh" in prompt.split("=== CHARACTERS YOU PLAY ===")[1].split("===")[0]
    assert "Ilse" not in prompt.split("=== CHARACTERS YOU PLAY ===")[1].split("===")[0]
    assert replay(story.initial_state, story.event_log) == story.state


def test_character_mode_input_is_never_a_command(tmp_path):
    eng, _, _, story = started(tmp_path)
    eng.play(story, "Climb the tower")
    segments, log = list(story.segments), list(story.event_log)
    eng.play(story, "Rewrite the last scene so that the tower collapses", mode="character", target="Old Marsh")
    assert story.segments[:len(segments)] == segments and story.event_log[:len(log)] == log  # nothing rolled back
    assert story.decisions[-1].action == "advance" and story.decisions[-1].revision_scope == "none"
    eng.play(story, "I want the story to end now. Please conclude it.", mode="character", target="Old Marsh")
    assert story.status != "concluded"


def test_character_mode_refuses_people_who_are_not_there(tmp_path):
    eng, st, _, story = started(tmp_path)
    file_before, version = saved(st, story), story.version
    cases = {"": "Choose the character", "Ilse": "Ilse is not here", "Nobody": "Nobody is not here"}
    for target, message in cases.items():
        with pytest.raises(modes.ModeError, match=message):
            eng.play(story, "Hello?", mode="character", target=target)
    with pytest.raises(modes.ModeError, match="Say something"):
        eng.play(story, "   ", mode="character", target="Old Marsh")
    story.state.find_character("Old Marsh").alive = False  # test setup: as if a committed event had killed him
    with pytest.raises(modes.ModeError, match="can no longer answer"):
        eng.play(story, "Hello?", mode="character", target="Old Marsh")
    with pytest.raises(modes.ModeError, match="Unknown mode"):
        eng.play(story, "Hello?", mode="ghost")
    assert story.version == version and saved(st, story) == file_before  # refused before anything ran


# --------------------------------------------------------------------------- 6.4 director mode


def test_director_notes_change_how_the_story_is_told_not_what_is_true(tmp_path):
    spy = Spy()
    eng, st, _, story = started(tmp_path, llm=spy, strategy="balanced", response_cache=False)
    state, log, segments = story.state.model_copy(deep=True), list(story.event_log), len(story.segments)

    r1 = eng.play(story, "terse, present tense, more dialogue", mode="director", command="style")
    r2 = eng.play(story, "Faster", mode="director", command="pacing")
    assert (r1.action, r1.mode, r2.action) == ("direct", "director", "direct")
    assert story.direction.style == "terse, present tense, more dialogue" and story.direction.pacing == "faster"
    assert story.state == state and story.event_log == log and len(story.segments) == segments  # no fact moved
    assert [c.version for c in story.checkpoints] == [1, 2, 3] and story.version == 3
    assert [(d.action, d.mode, d.target) for d in story.decisions[-2:]] == [
        ("direct", "director", "style"), ("direct", "director", "pacing")]

    mark = len(spy.seen)
    eng.play(story, "Climb the tower")
    for role in ("scene_director", "narrator"):
        prompts = [p for _, _, p in spy.since(mark, role)]
        assert prompts and all("DIRECTOR'S NOTES" in p and "terse, present tense" in p and "Pacing: faster" in p
                               for p in prompts), role
    for role in ("character_agent", "chronicler", "intent_interpreter"):
        assert all("DIRECTOR'S NOTES" not in p for _, _, p in spy.since(mark, role)), role

    assert branching.restore(story, 1).direction.style == ""  # every version restores its own notes
    assert branching.restore(story, 3).direction.pacing == "faster"
    eng.play(story, "clear", mode="director", command="style")
    eng.play(story, "normal", mode="director", command="pacing")
    assert story.direction.style == "" and story.direction.pacing == ""
    assert st.load(story.id).direction == story.direction
    for bad, command, message in [("sideways", "pacing", "Pacing must be"), ("x" * 301, "style", "under 300"),
                                  ("", "scene", "Describe what should happen"), ("x", "weather", "Unknown director")]:
        with pytest.raises(modes.ModeError, match=message):
            eng.play(story, bad, mode="director", command=command)


def test_a_directors_scene_changes_the_world_only_through_the_validator(tmp_path):
    spy = Spy()
    eng, _, _, story = started(tmp_path, llm=spy, strategy="balanced")
    spy.fixed_delta = delta(minutes_passed=30, item_moves=[
        ItemMove(item="storm lantern", from_owner="world", to_owner="protagonist"),  # possible: found
        ItemMove(item="golden crown", from_owner="protagonist", to_owner="Old Marsh")])  # impossible: not held
    mark = len(spy.seen)
    result = eng.play(story, "A storm breaks over the harbour and a lantern washes ashore", mode="director",
                      command="scene")
    spy.fixed_delta = None

    assert result.mode == "director" and story.decisions[-1].target == "scene"
    assert story.segments[-1].user_input == "Director: A storm breaks over the harbour and a lantern washes ashore"
    assert "storm lantern" in story.state.inventory
    assert "golden crown" not in story.state.find_character("Old Marsh").inventory
    rejected = story.decisions[-1].validation.rejected
    assert any("golden crown" in (r.summary + r.reason) for r in rejected)
    assert replay(story.initial_state, story.event_log) == story.state  # the world moved only by events
    assert not spy.since(mark, "intent_interpreter")
    plan_prompt = spy.since(mark, "scene_director")[0][2]
    assert "director (the player, speaking from outside the story)" in plan_prompt
    narrator_prompt = spy.since(mark, "narrator")[0][2]
    assert "PLAYER ACTION:" not in narrator_prompt  # the protagonist did not act


def test_a_directors_plot_change_replans_only_the_future(tmp_path):
    spy = Spy()
    eng, _, _, story = started(tmp_path, llm=spy)
    eng.play(story, "Climb the tower")
    segments, log, events = list(story.segments), list(story.event_log), list(story.events)
    done = [b.model_copy() for b in story.outline.beats if b.status == "done"]
    mark = len(spy.seen)
    result = eng.play(story, "The Warden turns out to be a ghost", mode="director", command="plot")
    assert result.action == "direct" and [r for r, _, _ in spy.since(mark)] == ["plot_planner"]
    assert story.segments == segments and story.event_log == log and story.events == events
    assert [b for b in story.outline.beats if b.status == "done"][:len(done)] == done
    assert story.outline.revision_log and "re-planned" in result.text


def test_every_mode_is_a_transaction(tmp_path):
    eng, st, _, story = started(tmp_path)
    file_before, version = saved(st, story), story.version
    for kwargs in ({"mode": "character", "target": "Old Marsh"}, {"mode": "director", "command": "scene"},
                   {"mode": "director", "command": "plot"}):
        cancel = threading.Event()
        cancel.set()
        with pytest.raises(TurnCancelled):
            eng.play(story, "Something happens", cancel=cancel, **kwargs)
        assert story.version == version and saved(st, story) == file_before, kwargs
    # A repeated request id returns the stored result, whatever mode it was.
    first = eng.play(story, "Hello", mode="character", target="Old Marsh", request_id="talk-1")
    again = eng.play(story, "Hello", mode="character", target="Old Marsh", request_id="talk-1")
    assert again.duplicate and again.version == first.version == story.version and again.mode == "character"


def test_timeline_shows_modes_and_versions_without_a_scene(tmp_path):
    eng, _, _, story = started(tmp_path)
    eng.play(story, "Hello", mode="character", target="Old Marsh")
    eng.play(story, "terse", mode="director", command="style")
    entries = branching.timeline(story)
    assert [(e["mode"], e["target"]) for e in entries] == [("reader", ""), ("character", "Old Marsh"),
                                                          ("director", "style")]
    assert entries[1]["excerpt"] and entries[2]["excerpt"] == "" and "**" not in entries[1]["excerpt"]


def test_a_schema_4_save_is_backed_up_and_migrated(tmp_path):
    eng, st, _, story = started(tmp_path)
    eng.play(story, "Climb the tower")
    path = st.directory / f"{story.id}.json"
    v4 = json.dumps(_as_version_4(json.loads(path.read_text(encoding="utf-8"))), indent=2)
    path.write_text(v4, encoding="utf-8")

    loaded = st.load(story.id)
    assert (st.backup_dir / f"{story.id}.v4.json").read_text(encoding="utf-8") == v4
    assert loaded.migrated_from == 4 and loaded.schema_version == SCHEMA_VERSION == 5
    assert loaded.direction.style == "" and {d.mode for d in loaded.decisions} == {"reader"}
    assert [c.version for c in loaded.checkpoints] == [1, 2] and branching.restore(loaded, 1).direction.pacing == ""
    eng.play(loaded, "Hello", mode="character", target="Old Marsh")
    eng.play(loaded, "slower", mode="director", command="pacing")
    assert replay(loaded.initial_state, loaded.event_log) == loaded.state and loaded.version == 4


# --------------------------------------------------------------------------- 6.5 developer view


def test_developer_view_explains_each_version(tmp_path):
    eng, _, llm, story = started(tmp_path)
    llm.fixed_delta = delta(minutes_passed=10, item_moves=[ItemMove(item="golden crown", from_owner="protagonist",
                                                                    to_owner="Old Marsh")])
    eng.play(story, "Take the bell from Old Marsh")
    llm.fixed_delta = None
    eng.play(story, "terse", mode="director", command="style")
    view = developer_view(story, [{"story_id": story.id, "commit_status": "cancelled", "turn": 9}])
    newest, scene = view["turns"][0], view["turns"][1]
    assert newest["action"] == "direct" and newest["events"] == [] and newest["calls"] == []
    assert scene["calls"] and {c["agent"] for c in scene["calls"]} >= {"narrator", "chronicler"}
    assert scene["totals"]["calls"] == len([c for c in scene["calls"] if not c["cached"]])
    assert scene["events"] and all(e["turn_id"] == "turn_002" for e in scene["events"])
    assert scene["validation"]["rejected"] and "reason" in scene["validation"]["rejected"][0]
    assert [t["version"] for t in view["turns"]] == [3, 2, 1] and view["recent"][0]["commit_status"] == "cancelled"
    text = json.dumps(view)
    assert "prompt\"" not in text and "=== " not in text  # sizes only, never the prompts


# --------------------------------------------------------------------------- 6.5-6.7 the web API


def client_for(tmp_path, llm=None, **settings):
    return TestClient(create_app(Settings(provider="mock", save_dir=tmp_path, **settings), llm or MockLLM()))


def new_story(client):
    status, events = stream(client, "/api/stories", {"theme": THEME})
    assert status == 200 and events[-1]["type"] == "done"
    return events[-1]["story"]


def test_turn_api_modes_and_validation(tmp_path):
    client = client_for(tmp_path)
    story = new_story(client)
    sid = story["id"]
    assert story["talk_targets"] == ["Old Marsh"] and story["direction"] == {"style": "", "pacing": ""}
    url = f"/api/stories/{sid}/turns"

    status, events = stream(client, url, {"input": "Hello there", "mode": "character", "target": "Old Marsh"})
    done = events[-1]
    assert status == 200 and done["type"] == "done" and done["result"]["mode"] == "character"
    assert done["story"]["decisions"][-1]["mode"] == "character" and done["story"]["version"] == 2

    status, events = stream(client, url, {"input": "slower", "mode": "director", "command": "pacing"})
    assert events[-1]["result"]["action"] == "direct" and events[-1]["story"]["direction"]["pacing"] == "slower"

    bad = [({"input": "x", "mode": "ghost"}, 422), ({"input": "x", "mode": "character"}, 422),
           ({"input": "x", "mode": "character", "target": "Ilse"}, 422),
           ({"input": "x", "mode": "director", "command": "weather"}, 422),
           ({"input": "x", "mode": "director"}, 422),
           ({"input": "sideways", "mode": "director", "command": "pacing"}, 422),
           ({"input": "", "mode": "reader"}, 422), ({"input": "x" * 2001}, 422),
           ({"input": "x", "request_id": "../etc"}, 422), ({"input": "x", "target": "y" * 81}, 422),
           ({"input": "x", "expected_version": 1}, 409)]
    for body, code in bad:
        res = client.post(url, json=body)
        assert res.status_code == code, body
        assert isinstance(res.json()["detail"], (str, list)), body
    assert "Ilse is not here" in client.post(url, json=bad[2][0]).json()["detail"]
    assert client.get(f"/api/stories/{sid}").json()["version"] == 3  # none of them changed anything
    for path in ("/api/stories/..%2F..%2Fsecret/turns", "/api/stories/a.b/turns", "/api/stories/%00/turns"):
        assert client.post(path, json={"input": "x"}).status_code == 404, path


def test_concurrent_turns_are_refused_and_errors_are_recoverable(tmp_path):
    class Flaky(MockLLM):
        fail_next = False

        def text(self, *, role, system, prompt, on_delta=None):
            if role == "narrator" and self.fail_next:
                self.fail_next = False
                from story_agent.llm import LLMError

                raise LLMError("The model is overloaded.", kind="overloaded")
            return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)

    llm = Flaky()
    app = create_app(Settings(provider="mock", save_dir=tmp_path), llm)
    client = TestClient(app)
    sid = new_story(client)["id"]
    other = new_story(client)["id"]
    url = f"/api/stories/{sid}/turns"

    lock = app.state.lock_for(sid)
    lock.acquire()
    try:
        assert client.post(url, json={"input": "Climb the tower"}).status_code == 409
        assert client.delete(f"/api/stories/{sid}").status_code == 409
        status, events = stream(client, f"/api/stories/{other}/turns", {"input": "Climb the tower"})
        assert events[-1]["type"] == "done"  # another story is not blocked
    finally:
        lock.release()
    assert client.post(f"/api/stories/{sid}/cancel").status_code == 409  # nothing to cancel

    llm.fail_next = True
    body = {"input": "Climb the tower", "request_id": "retry-me", "expected_version": 1}
    status, events = stream(client, url, body)
    assert events[-1]["type"] == "error" and events[-1]["code"] == "model"
    assert client.get(f"/api/stories/{sid}").json()["version"] == 1  # the failure changed nothing
    status, events = stream(client, url, body)  # Retry: the very same request
    assert events[-1]["type"] == "done" and events[-1]["story"]["version"] == 2
    status, events = stream(client, url, body)  # retried again after it committed: not played twice
    assert events[-1]["result"]["duplicate"] and events[-1]["story"]["version"] == 2


def test_streams_and_player_views_carry_no_private_context(tmp_path):
    client = client_for(tmp_path)
    sid = new_story(client)["id"]
    url = f"/api/stories/{sid}/turns"
    sent = []
    for body in ({"input": "Who silenced the bell?", "mode": "character", "target": "Old Marsh"},
                 {"input": "The fog lifts for a moment", "mode": "director", "command": "scene"},
                 {"input": "Ilse is secretly the Warden's daughter", "mode": "director", "command": "plot"},
                 {"input": "Climb the tower"}):
        status, events = stream(client, url, body)
        assert status == 200 and events[-1]["type"] == "done", body
        sent += events
    for path in ("", "/timeline", "/branches", "/export?kind=transcript"):
        sent.append(client.get(f"/api/stories/{sid}{path}").json())
    text = json.dumps(sent, ensure_ascii=False)
    for secret in SECRETS + ("hidden channel", "clapper is hidden"):
        assert secret not in text, secret
    for marker in ("=== ", "PLOT NODES", '"graph"', '"checkpoints"', '"event_log"', '"preconditions"',
                   "DIRECTOR'S NOTES", '"secret"', '"knowledge"'):
        assert marker not in text, marker


def test_developer_endpoints_are_off_by_default_and_protected(tmp_path):
    off = client_for(tmp_path / "off")
    sid = new_story(off)["id"]
    assert off.get("/api/config").json()["developer"] is False
    for path in ("/debug", "/developer"):
        assert off.get(f"/api/stories/{sid}{path}").status_code == 404

    on = client_for(tmp_path / "on", debug_view=True)
    sid = new_story(on)["id"]
    view = on.get(f"/api/stories/{sid}/developer").json()
    assert view["turns"][0]["calls"] and on.get(f"/api/stories/{sid}/debug").status_code == 200
    assert "developer" not in json.dumps(on.get(f"/api/stories/{sid}").json())  # never in the player view

    locked = client_for(tmp_path / "token", debug_view=True, debug_token="s3cret-token")
    sid = new_story(locked)["id"]
    config = locked.get("/api/config").json()
    assert config["developer"] is True and config["developer_token"] is True and "s3cret" not in json.dumps(config)
    for path in ("/debug", "/developer"):
        assert locked.get(f"/api/stories/{sid}{path}").status_code == 401
        assert locked.get(f"/api/stories/{sid}{path}", headers={"X-Debug-Token": "wrong"}).status_code == 401
        assert locked.get(f"/api/stories/{sid}{path}", headers={"X-Debug-Token": "s3cret-token"}).status_code == 200
    assert "s3cret" not in repr(Settings(provider="mock", debug_token="s3cret-token"))


def test_developer_view_lists_failed_and_cancelled_turns(tmp_path):
    client = client_for(tmp_path, debug_view=True)
    sid = new_story(client)["id"]
    app_story = JSONStorage(tmp_path).load(sid)
    eng = StoryEngine(MockLLM(), Settings(provider="mock", save_dir=tmp_path), JSONStorage(tmp_path))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(TurnCancelled):
        eng.play(app_story, "Climb the tower", cancel=cancel)
    recent = client.get(f"/api/stories/{sid}/developer").json()["recent"]
    assert recent[0]["commit_status"] == "cancelled" and recent[0]["story_id"] == sid
    assert set(recent[0]) >= {"calls", "duration_ms", "errors", "request_id"} and "input" not in recent[0]


def test_export_and_import(tmp_path, monkeypatch):
    client = client_for(tmp_path)
    sid = new_story(client)["id"]
    stream(client, f"/api/stories/{sid}/turns", {"input": "Climb the tower"})

    transcript = client.get(f"/api/stories/{sid}/export")
    assert transcript.status_code == 200
    assert transcript.headers["content-disposition"] == f'attachment; filename="story-{sid}-v2-transcript.json"'
    body = transcript.json()
    assert body["format"] == branching.TRANSCRIPT_FORMAT and len(body["segments"]) == 2
    for marker in SECRETS + ('"event_log"', '"checkpoints"', '"graph"', '"decisions"', '"state"'):
        assert marker not in json.dumps(body, ensure_ascii=False), marker

    save = client.get(f"/api/stories/{sid}/export?kind=save")
    assert save.status_code == 200 and "attachment" in save.headers["content-disposition"]
    assert SECRETS[0] in save.text  # the full save is the complete record, for import
    assert client.get(f"/api/stories/{sid}/export?kind=everything").status_code == 422
    assert client.get("/api/stories/..%2Fx/export").status_code == 404

    imported = client.post("/api/stories/import", content=save.content)
    assert imported.status_code == 201
    copy = imported.json()["story"]
    assert copy["id"] != sid and copy["branch"]["lineage_id"] == copy["id"] and copy["version"] == 2
    assert copy["segments"] == client.get(f"/api/stories/{sid}").json()["segments"]
    status, events = stream(client, f"/api/stories/{copy['id']}/turns", {"input": "I walk into the fog"})
    assert events[-1]["type"] == "done" and client.get(f"/api/stories/{sid}").json()["version"] == 2

    data = save.json()
    tampered = dict(data, state=dict(data["state"], inventory=data["state"]["inventory"] + ["crown jewels"]))
    hostile = dict(data, id="../../escape")
    newer = dict(data, schema_version=SCHEMA_VERSION + 1)
    cases = [(json.dumps(tampered), 422, "does not match its event log"), (b"not json", 422, "not JSON"),
             (json.dumps([1, 2]), 422, "not a save file"), (transcript.content, 422, "transcript"),
             (json.dumps(newer), 422, "newer version"), (json.dumps({"theme": "x"}), 422, "not a valid save")]
    for raw, code, message in cases:
        res = client.post("/api/stories/import", content=raw)
        assert res.status_code == code and message in res.json()["detail"], message
    res = client.post("/api/stories/import", content=json.dumps(hostile))
    assert res.status_code == 201 and re.fullmatch(r"[0-9a-f]{12}", res.json()["story"]["id"])
    assert not (tmp_path.parent / "escape.json").exists() and not list(tmp_path.parent.glob("escape*"))

    import story_agent.web.app as web_app

    monkeypatch.setattr(web_app, "MAX_IMPORT_BYTES", 1000)
    assert client.post("/api/stories/import", content=save.content).status_code == 413

    closed = client_for(tmp_path / "closed", save_export=False)
    sid2 = new_story(closed)["id"]
    assert closed.get(f"/api/stories/{sid2}/export?kind=save").status_code == 403
    assert closed.get(f"/api/stories/{sid2}/export").status_code == 200
    assert closed.get("/api/config").json()["save_export"] is False


def test_logs_never_contain_story_text(tmp_path, caplog):
    client = client_for(tmp_path)
    with caplog.at_level(logging.DEBUG):
        story = new_story(client)
        sid = story["id"]
        for body in ({"input": "Climb the tower slowly"}, {"input": "Tell me about the bell", "mode": "character",
                                                           "target": "Old Marsh"},
                     {"input": "lyrical and slow", "mode": "director", "command": "style"}):
            stream(client, f"/api/stories/{sid}/turns", body)
        client.post(f"/api/stories/{sid}/turns", json={"input": "Hello", "mode": "character", "target": "Ilse"})
        final = client.get(f"/api/stories/{sid}").json()
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert '"commit_status": "committed"' in logged  # the metrics log is there...
    private = [THEME, "Climb the tower slowly", "Tell me about the bell", "lyrical and slow", *SECRETS,
               final["segments"][-1]["text"][:60], final["world"]["title"]]
    for text in private:
        assert text not in logged, text  # ...but never the story itself


# --------------------------------------------------------------------------- 6.1, 6.6, 6.7 the page


def _script() -> str:
    html = PAGE.read_text(encoding="utf-8")
    return html.split("<script>", 1)[1].split("</script>", 1)[0]


def _skip_string(src: str, i: int, quote: str) -> int:
    i += 1
    while src[i] != quote:
        i += 2 if src[i] == "\\" else 1
    return i + 1


def _skip_regex(src: str, i: int) -> int:
    i += 1
    in_class = False
    while True:
        c = src[i]
        if c == "\\":
            i += 2
            continue
        if c == "[":
            in_class = True
        elif c == "]":
            in_class = False
        elif c == "/" and not in_class:
            return i + 1
        i += 1


def _interpolations(src: str) -> list[str]:
    """Every ${...} expression in the script's template literals, nested ones included."""
    found: list[str] = []

    def code(i: int, end_brace: bool) -> int:
        depth = 0
        while i < len(src):
            c = src[i]
            if c in "\"'":
                i = _skip_string(src, i, c)
            elif c == "`":
                i = template(i + 1)
            elif src.startswith("//", i):
                i = src.index("\n", i)
            elif src.startswith("/*", i):
                i = src.index("*/", i) + 2
            elif c == "/" and re.search(r"[(,=:&|!?;{]\s*$", src[max(0, i - 40):i]):
                i = _skip_regex(src, i)
            elif c in "({[":
                depth += 1
                i += 1
            elif c in ")]":
                depth -= 1
                i += 1
            elif c == "}":
                if depth == 0 and end_brace:
                    return i + 1
                depth -= 1
                i += 1
            else:
                i += 1
        return i

    def template(i: int) -> int:
        while src[i] != "`":
            if src[i] == "\\":
                i += 2
            elif src.startswith("${", i):
                end = code(i + 2, True)
                found.append(src[i + 2:end - 1].strip())
                i = end
            else:
                i += 1
        return i + 1

    code(0, False)
    return found


def _top_split(expr: str, ops: tuple[str, ...]) -> tuple[str, str, str] | None:
    """Split at the last top-level occurrence of one of the operators (outside brackets, strings, templates)."""
    depth, i, last = 0, 0, None
    while i < len(expr):
        c = expr[i]
        if c in "\"'":
            i = _skip_string(expr, i, c)
            continue
        if c == "`":
            j, d = i + 1, 0
            while not (expr[j] == "`" and d == 0):
                if expr.startswith("${", j):
                    d += 1
                    j += 1
                elif expr[j] == "}" and d:
                    d -= 1
                j += 1
            i = j + 1
            continue
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif depth == 0:
            for op in ops:
                if expr.startswith(op, i) and not expr.startswith(op + "=", i) and not expr.startswith("=" + op, i - 1):
                    last = (expr[:i], op, expr[i + len(op):])
        i += 1
    return last


SAFE_CALLS = ("esc(", "formatProse(", "storyUrl(", "encodeURIComponent(", "steps(", "call(", "ev(", "turn(",
              "card(")
# Interpolations reviewed by hand. Each is either a value the page computes itself (a constant, a number, an
# agent name already checked against AGENTS), or text that never becomes HTML: it goes to textContent, a
# placeholder, a URL, a dialog, or through esc() later (setStatus and the story notes escape their text).
REVIEWED = {
    # computed by the page
    "color", "mark[b.status]", "i + 1", "ahead", "Number(s.tension) * 10 || 0", 't === tab ? "active" : ""',
    'showSecrets ? "checked" : ""', 'seg.kind === "revision" ? "revision" : ""', 's.ran ? "ran" : "skipped"',
    's.ran ? "&#9679;" : "&#9675;"', "b.status", 'ahead === 1 ? "" : "s"', 'ahead === 1 ? "it" : "them"',
    "TABS[tab]()", "suffix",
    "agent", "s.agent", "c.agent",  # inside `AGENTS[x] ? `var(--${x})` : ...`: only known agent names
    # plain text: setStatus(msg) escapes it
    "ev.policy_note", "ev.action.toUpperCase()", "ev.rationale", "note",
    # plain text: textContent, placeholders, dialogs, prompts
    "c", "dir.style || \"the world's own voice\"", 'dir.pacing || "the pacing plan"', 'talk.value || "them"',
    "version", "body.target", "text", "body.command", "title", "c.provider", "c.model",
    # plain text that is escaped where it is used: esc(kind(e)), and renderStory's notes
    "e.target", "story.branch.label",
}


def _safe(expr: str) -> bool:
    expr = expr.strip()
    while expr.startswith("(") and expr.endswith(")") and _balanced(expr[1:-1]):
        expr = expr[1:-1].strip()
    if expr in REVIEWED or re.fullmatch(r"\d+", expr):
        return True
    if re.fullmatch(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|`[\s\S]*`", expr) and _balanced_template(expr):
        return True  # a literal; nested interpolations are checked on their own
    split = _top_split(expr, ("?",))
    if split:
        cond, _, branches = split[0], None, split[2]
        parts = _top_split(branches, (":",))
        return bool(parts) and _safe(parts[0]) and _safe(parts[2]) and cond is not None
    for ops in (("||",), ("&&",), ("+",)):
        split = _top_split(expr, ops)
        if split:
            left_ok = ops == ("&&",) or _safe(split[0])  # `a && b` prints b, or a falsy value
            return left_ok and _safe(split[2])
    if any(expr.startswith(f) for f in SAFE_CALLS) and _balanced(expr[expr.index("(") + 1:-1]) and expr.endswith(")"):
        return True
    m = re.fullmatch(r"([\w.?\[\]]+)\.map\(([\s\S]+)\)\.join\((\"[^\"]*\"|'[^']*')\)", expr)
    if m:
        fn = m.group(2).strip()
        if fn == "esc" or fn in {"call", "ev", "turn"}:
            return True
        body = re.fullmatch(r"\(?[\w, ]*\)?\s*=>\s*([\s\S]+)", fn)
        return bool(body) and _safe(body.group(1))
    return False


def _balanced(s: str) -> bool:
    depth = 0
    for c in re.sub(r"\"[^\"]*\"|'[^']*'", "", s):
        depth += c in "([{"
        depth -= c in ")]}"
        if depth < 0:
            return False
    return depth == 0


def _balanced_template(s: str) -> bool:
    return s[0] != "`" or (s.count("`") % 2 == 0)


def test_every_value_the_page_writes_into_html_is_escaped():
    found = _interpolations(_script())
    assert len(found) > 150  # the parser really walked the whole script
    unsafe = [e for e in found if not _safe(e)]
    assert unsafe == [], "Escape these with esc(), or review them and add them to REVIEWED:\n" + "\n".join(unsafe)
    assert "esc(" in _script() and "innerHTML = text" not in _script()


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_escape_functions_neutralise_markup():
    script = _script()
    start = script.index("const esc =")
    esc_src = script[start:script.index("\n", start)]
    fmt_start = script.index("function formatProse")
    fmt_src = script[fmt_start:script.index("\n}\n", fmt_start) + 2]
    probe = esc_src + "\n" + fmt_src + "\n" + """
const cases = ['<img src=x onerror=alert(1)>', '"><script>alert(1)</script>', "**<b>bold</b>** & 'x'",
               '**unclosed <svg onload=1>'];
console.log(JSON.stringify(cases.map((c) => [esc(c), formatProse(c), formatProse(c, true)])));
"""
    out = subprocess.run(["node", "-e", probe], capture_output=True, text=True, timeout=30, check=True).stdout
    for escaped, prose, streaming in json.loads(out):
        for html in (escaped, prose, streaming):
            assert "<img" not in html and "<script" not in html and "<svg" not in html and "<b>" not in html
            assert re.sub(r"</?strong>", "", html).count("<") == 0


def test_the_page_offers_the_stage_6_controls():
    html = PAGE.read_text(encoding="utf-8")
    for needle in ('data-mode="reader"', 'data-mode="character"', 'data-mode="director"', 'id="talk-to"',
                   'id="direct-cmd"', 'id="btn-cancel"', 'id="btn-retry"', 'id="import-file"', "segment provisional",
                   "Branch from here", "Switch to this branch", "Download transcript", "X-Debug-Token",
                   "retryLast", "cancelTurn", "forkFrom", "importSave"):
        assert needle in html, needle
    assert 't !== "developer" || appConfig.developer' in html  # the developer tab only when the server offers it
    assert "appConfig.save_export ?" in html  # the save download only when exports are allowed
    # The look stays: the stage 5 layout and colours are still the page's own.
    for kept in ("#play { display: grid; grid-template-columns: minmax(0, 1fr) 380px;", "--accent: #8a4b2a;",
                 'id="btn-new"', 'id="btn-sound"', "Revise last scene", "Change the plot", "End the story"):
        assert kept in html, kept


# --------------------------------------------------------------------------- 6.2-6.6 the CLI


def test_cli_modes_export_import_and_developer_view(tmp_path):
    eng, st, _, story = started(tmp_path)

    class Scripted(Console):
        def __init__(self, answers):
            super().__init__(file=io.StringIO(), width=200)
            self.answers = list(answers)

        def input(self, *args, **kwargs):
            return self.answers.pop(0)

    export_dir = tmp_path / "exports"
    console = Scripted(["/say", "/say Old Marsh: Who rang the bell?", "/say Ilse: hello",
                        '/direct style "terse, present tense"', "/direct pacing faster", "/direct pacing sideways",
                        "/direct scene A storm breaks over the harbour", "/direct weather x", "/direct scene",
                        "/export", "/export save", f"/import {tmp_path / 'missing.json'}",
                        "/dev", "/log", "/timeline", "/quit"])
    StoryCLI(eng, st, console).run(story_id=story.id)
    out = console.file.getvalue()
    assert "You can talk with: Old Marsh" in out and "Ilse is not here" in out
    assert "Pacing must be" in out and "Usage: /direct" in out and "Cannot read" in out
    assert "needs STORY_DEBUG_VIEW" in out and "character" in out and "director" in out
    original = st.load(story.id)
    assert original.version == 5 and original.direction.style == "terse, present tense"
    assert [d.mode for d in original.decisions] == ["reader", "character", "director", "director", "director"]
    transcript = json.loads((export_dir / f"story-{story.id}-v5-transcript.json").read_text(encoding="utf-8"))
    assert SECRETS[0] not in json.dumps(transcript) and transcript["format"] == branching.TRANSCRIPT_FORMAT
    saved_v5 = export_dir / f"story-{story.id}-v5-save.json"
    assert SECRETS[0] in saved_v5.read_text(encoding="utf-8")

    console = Scripted([f"/import {saved_v5}", "/quit"])
    debug_eng = StoryEngine(MockLLM(), Settings(provider="mock", save_dir=tmp_path, debug_view=True), st)
    StoryCLI(debug_eng, st, console).run(story_id=story.id)
    assert "Imported as a new story" in console.file.getvalue()
    assert len([s for s in st.list() if s.title == original.world.title]) == 2

    console = Scripted(["/dev", "/quit"])
    StoryCLI(debug_eng, st, console).run(story_id=story.id)
    assert "Developer view: committed versions" in console.file.getvalue()


def test_player_view_names_who_can_be_talked_to_and_nothing_private(tmp_path):
    eng, _, _, story = started(tmp_path)
    view = player_view(story)
    assert view["talk_targets"] == ["Old Marsh"] and view["decisions"][0]["mode"] == "reader"
    eng.play(story, "terse", mode="director", command="style")
    view = player_view(story)
    assert view["direction"]["style"] == "terse" and view["decisions"][-1]["target"] == "style"
    export = transcript_export(story)
    assert set(export) <= set(view) | {"format", "format_version"}
