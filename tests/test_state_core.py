"""Stage 1 core: events, the pure reducer and the deterministic validator. No model involved."""

from __future__ import annotations

import pytest

from story_agent.config import Settings
from story_agent.engine import StoryEngine
from story_agent.events import chronicle_to_events, delta_to_events
from story_agent.llm.mock_llm import MockLLM
from story_agent.models import PROTAGONIST_ID, WORLD_ID, DomainEvent, WorldBible
from story_agent.schemas import ChronicleDelta, ItemMove, KnowledgeGain
from story_agent.state_reducer import apply_events, replay
from story_agent.state_validator import validate_events


@pytest.fixture()
def story():
    s, _ = StoryEngine(MockLLM(), Settings(provider="mock")).start("t")
    return s


def ev(type_, n=1, **fields) -> DomainEvent:
    return DomainEvent(event_id=f"evt_t_{n:03d}", turn_id="turn_t", type=type_, **fields)


def delta(**overrides) -> ChronicleDelta:
    base = dict(location="", time_label="", minutes_passed=0, situation="", protagonist_condition="",
                item_moves=[], new_characters=[], characters_entered=[], characters_left=[], character_changes=[],
                knowledge_gained=[], threads_opened=[], threads_resolved=[], tension=5, summary="",
                new_key_events=[], beat_completed=False, major_turn=False, suggested_choices=["a", "b"],
                nodes_reached=[])
    base.update(overrides)
    return ChronicleDelta(**base)


def check(story, events, world=None):
    return validate_events(story.state, events, world or story.world)


# --------------------------------------------------------------------------- reducer


def test_unchanged_fields_are_preserved(story):
    before = story.state.model_copy(deep=True)
    new = apply_events(before, delta_to_events(before, delta(location="The Drowned Market"), protagonist_name="Wren"))
    assert new.location == "The Drowned Market"
    for field in ("inventory", "characters", "open_threads", "time", "situation", "protagonist_condition",
                  "summary", "present_characters"):
        assert getattr(new, field) == getattr(before, field), field
    assert new.turn == before.turn + 1


def test_reducer_is_pure_and_deterministic(story):
    state = story.state
    snapshot = state.model_copy(deep=True)
    events = delta_to_events(state, delta(location="Quay", minutes_passed=30, time_label="Midnight",
                                          item_moves=[ItemMove(item="oil lamp", from_owner="protagonist", to_owner="world")]),
                             protagonist_name="Wren")
    a, b = apply_events(state, events), apply_events(state, events)
    assert a == b
    assert state == snapshot  # input untouched
    assert "oil lamp" not in a.inventory and a.clock_minutes == state.clock_minutes + 30


def test_legacy_full_state_chronicle_only_changes_what_differs(story):
    from story_agent.schemas import Chronicle, CharacterUpdate

    s = story.state
    c = Chronicle(location=s.location, time=s.time, situation="New situation", protagonist_condition=s.protagonist_condition,
                  inventory=list(s.inventory) + ["map"], present_characters=list(s.present_characters),
                  character_updates=[CharacterUpdate(name="Ilse", status="On her ship", disposition="Curious",
                                                     learned=[], memory="")],
                  open_threads=list(s.open_threads), tension=4, summary="x", new_key_events=[], beat_completed=False,
                  major_turn=False, suggested_choices=[])
    new = apply_events(s, chronicle_to_events(s, c, protagonist_name="Wren"))
    assert new.inventory == s.inventory + ["map"]
    ilse = new.find_character("Ilse")
    assert (ilse.status, ilse.disposition) == ("On her ship", "Curious")
    assert new.find_character("Old Marsh") == s.find_character("Old Marsh")  # untouched characters stay as they were


# --------------------------------------------------------------------------- validator: items and entities


def test_items_must_be_held_by_the_giver(story):
    assert "oil lamp" in story.state.inventory
    r = check(story, [ev("item_transferred", actor_id=PROTAGONIST_ID, target_id="Ilse", item_id="silver ring")])
    assert not r.accepted and "does not hold" in r.rejected[0].reason

    r = check(story, [ev("item_transferred", actor_id="Ilse", target_id=PROTAGONIST_ID, item_id="oil lamp")])
    assert not r.accepted and "held by protagonist" in r.rejected[0].reason  # no duplicating a known item

    chain = [ev("item_transferred", 1, actor_id=WORLD_ID, target_id=PROTAGONIST_ID, item_id="silver ring"),
             ev("item_transferred", 2, actor_id=PROTAGONIST_ID, target_id="Ilse", item_id="silver ring"),
             ev("item_transferred", 3, actor_id="Ilse", target_id="Old Marsh", item_id="silver ring")]
    r = check(story, chain)
    assert len(r.accepted) == 3 and not r.rejected
    final = apply_events(story.state, r.accepted)
    assert final.find_character("Old Marsh").inventory == ["silver ring"]
    assert "silver ring" not in final.inventory and final.find_character("Ilse").inventory == []


def test_unknown_entities_are_rejected_unless_introduced(story):
    r = check(story, [ev("character_entered", target_id="Captain Vane"),
                      ev("item_transferred", 2, actor_id=PROTAGONIST_ID, target_id="Captain Vane", item_id="oil lamp")])
    assert not r.accepted and len(r.rejected) == 2 and "unknown" in r.rejected[0].reason

    r = check(story, [ev("character_introduced", target_id="Captain Vane", value="On the quay"),
                      ev("character_entered", 2, target_id="Captain Vane"),
                      ev("item_transferred", 3, actor_id=PROTAGONIST_ID, target_id="Captain Vane", item_id="oil lamp")])
    assert len(r.accepted) == 3


def test_new_characters_per_scene_are_capped(story):
    intro = [ev("character_introduced", i, target_id=f"Stranger {i}") for i in range(1, 6)]
    r = check(story, intro)
    assert len(r.accepted) == 3 and len(r.rejected) == 2


# --------------------------------------------------------------------------- validator: time, life, knowledge, threads, history


def test_time_cannot_move_backwards(story):
    r = check(story, [ev("time_advanced", amount=-60, value="Yesterday")])
    assert not r.accepted and "backwards" in r.rejected[0].reason
    assert apply_events(story.state, r.accepted).clock_minutes == story.state.clock_minutes


def test_the_dead_cannot_act_and_revival_needs_a_rule(story):
    died = [ev("character_entered", 1, target_id="Ilse"), ev("character_died", 2, target_id="Ilse")]
    r = check(story, died)
    assert len(r.accepted) == 2
    dead = apply_events(story.state, r.accepted)
    for e in (ev("knowledge_gained", 3, target_id="Ilse", value="x", source="witnessed"),
              ev("item_transferred", 4, actor_id=PROTAGONIST_ID, target_id="Ilse", item_id="oil lamp"),
              ev("disposition_set", 5, target_id="Ilse", value="friendly"),
              ev("character_revived", 6, target_id="Ilse")):
        assert validate_events(dead, [e], story.world).rejected, e.type

    raising = WorldBible(**{**story.world.model_dump(), "world_rules": ("The tide can revive the drowned.",)})
    assert validate_events(dead, [ev("character_revived", 7, target_id="Ilse")], raising).accepted


def test_knowledge_needs_a_legal_source(story):
    absent = check(story, [ev("knowledge_gained", target_id="Ilse", value="The key is brass", source="witnessed")])
    assert absent.rejected and "not present" in absent.rejected[0].reason

    present = [ev("character_entered", 1, target_id="Ilse"), ev("character_entered", 2, target_id="Old Marsh")]
    ok = check(story, present + [ev("knowledge_gained", 3, target_id="Ilse", value="Marsh lied", source="told:Old Marsh")])
    assert len(ok.accepted) == 3
    no_source = check(story, present + [ev("knowledge_gained", 3, target_id="Ilse", value="Marsh lied", source="rumour")])
    assert no_source.rejected and "source" in no_source.rejected[0].reason
    assert "The Warden" not in story.state.present_characters
    teller_absent = check(story, [present[0], ev("knowledge_gained", 3, target_id="Ilse", value="x",
                                                 source="told:The Warden")])
    assert teller_absent.rejected and "both be in the scene" in teller_absent.rejected[0].reason


def test_secret_does_not_spread_without_a_source(story):
    secret = next(c.secret for c in story.characters if c.name == "Old Marsh")
    d = delta(knowledge_gained=[KnowledgeGain(character="Ilse", fact=secret, source="witnessed", told_by="")])
    events = delta_to_events(story.state, d, protagonist_name="Wren")
    r = check(story, events)
    assert any(x.type == "knowledge_gained" for x in r.rejected)
    assert secret not in apply_events(story.state, r.accepted).find_character("Ilse").knowledge


def test_threads_and_turn_counter(story):
    r = check(story, [ev("thread_resolved", value="Who stole the moon?")])
    assert r.rejected and "no such open thread" in r.rejected[0].reason
    r = check(story, [ev("turn_advanced", amount=story.state.turn + 5)])
    assert r.rejected and "advance by one" in r.rejected[0].reason


def test_rejected_events_never_change_the_state(story):
    bad = [ev("item_transferred", 1, actor_id=PROTAGONIST_ID, target_id="Ilse", item_id="nonexistent"),
           ev("time_advanced", 2, amount=-1), ev("character_entered", 3, target_id="Nobody")]
    r = check(story, bad)
    assert not r.accepted and apply_events(story.state, r.accepted) == story.state


def test_event_ids_are_unique_and_ordered(story):
    events = delta_to_events(story.state, delta(location="Quay", threads_opened=["A", "B"]), protagonist_name="Wren")
    ids = [e.event_id for e in events]
    assert len(ids) == len(set(ids)) and ids == sorted(ids)
    assert events[-1].type == "turn_advanced" and all(e.evidence_segment_id for e in events)


def test_replay_reconstructs_the_state(story):
    assert replay(story.initial_state, story.event_log) == story.state
