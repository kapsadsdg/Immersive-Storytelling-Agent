"""Stage 4: world clock, scheduled world events, autonomous NPCs, visibility and limits.

Offline only (MockLLM). Time passes only through the Chronicler's scripted deltas."""

from __future__ import annotations

import json


from evaluations.scenarios import delta
from story_agent import world_sim
from story_agent.config import Settings
from story_agent.engine import StoryEngine
from story_agent.llm.mock_llm import MockLLM
from story_agent.memory import build_memory, visible_to
from story_agent.models import (
    MAX_CHAIN_DEPTH,
    MAX_FIRED_PER_TURN,
    MAX_PENDING_WORLD_EVENTS,
    MAX_WORLD_LOG,
    SCHEMA_VERSION,
    DomainEvent,
    Story,
)
from story_agent.schemas import CharacterChange, NewCharacter, NPCPlanProposal
from story_agent.sqlite_storage import SQLiteStorage
from story_agent.state_reducer import apply_events, replay
from story_agent.state_validator import validate_events
from story_agent.storage import JSONStorage
from story_agent.views import player_view
from tests.test_transactions import _as_version_2

THEME = "A lamplighter keeps watch over a haunted harbour"
HOURS = 120  # minutes per scripted scene: enough for routine plans (60-240 min) to come due


def engine(tmp_path, llm=None, storage=None, **settings):
    llm = llm if llm is not None else MockLLM()
    st = storage if storage is not None else JSONStorage(tmp_path)
    return StoryEngine(llm, Settings(provider="mock", save_dir=tmp_path, **settings), st), st, llm


def started(tmp_path, **settings):
    eng, st, llm = engine(tmp_path, **settings)
    story, _ = eng.start(THEME)
    story.pacing.target_turns = 200  # keep the pacing limit from ending a long test
    return eng, st, llm, story


def play_hours(eng, llm, story, turns, move="I keep watch", **delta_fields):
    for _ in range(turns):
        llm.fixed_delta = delta(**{"minutes_passed": HOURS, **delta_fields})
        eng.play(story, move)
    llm.fixed_delta = None


def ev(type_, n=1, **fields) -> DomainEvent:
    return DomainEvent(event_id=f"evt_t_{n:03d}", turn_id="turn_999", type=type_,
                       **{"visibility": "offscreen", **fields})


def reasons(story, *events):
    return [r.reason for r in validate_events(story.state, list(events), story.world).rejected]


def schedule(story, sid, *, due=None, actor="", location="The Drowned Market", depth=0, kind="npc_plan",
             description=None):
    """Put a pending world event straight into the state through the reducer (test setup)."""
    e = ev("world_event_scheduled", item_id=sid, actor_id=actor, target_id=location, amount=due or 0,
           value=description or f"{sid} happens", source=f"{kind}:{depth}:rule")
    result = validate_events(story.state, [e], story.world)
    assert not result.rejected, result.rejected
    story.state = apply_events(story.state, result.accepted)
    story.event_log.extend(result.accepted)


# =========================================================================== 4.1 clock and scheduler


def test_world_moves_only_with_the_story_clock(tmp_path):
    eng, _, llm, story = started(tmp_path)
    pending = {s.id: s.due_minute for s in story.state.scheduled}
    assert pending and all(due > story.state.clock_minutes for due in pending.values())
    eng.play(story, "I keep watch")  # the mock's scene takes 10 minutes: nothing is due yet
    assert story.decisions[-1].world.fired == []
    play_hours(eng, llm, story, 2)
    fired = [sid for d in story.decisions[-2:] for sid in d.world.fired]
    assert set(pending) <= set(fired) | {s.id for s in story.state.scheduled}
    assert all(r.minute >= pending.get(r.id, 0) for r in story.state.world_log)


def test_a_clarifying_question_does_not_move_the_world(tmp_path):
    eng, _, _, story = started(tmp_path)
    log = len(story.event_log)
    result = eng.play(story, "?")
    assert result.action == "clarify" and len(story.event_log) == log and story.decisions[-1].world is None


def test_world_clock_label():
    assert world_sim.WorldClock(0).label() == "day 1, +00:00"
    assert world_sim.WorldClock(24 * 60 + 125).label() == "day 2, +02:05"


# =========================================================================== 4.2 NPC identity and state


def test_characters_have_stable_ids_and_goals(tmp_path):
    eng, st, llm, story = started(tmp_path)
    ids = {c.name: c.id for c in story.state.characters}
    assert ids == {"Old Marsh": "npc_old_marsh", "Ilse": "npc_ilse", "The Warden": "npc_the_warden"}
    assert story.state.find_character("npc_ilse").name == "Ilse"
    motivations = {c.name: c.motivation for c in story.characters}
    assert all(c.goal == motivations[c.name] for c in story.state.characters)
    llm.fixed_delta = delta(new_characters=[NewCharacter(name="Pell", status="A ferryman")],
                            characters_entered=["Pell"])
    eng.play(story, "I hail the ferry")
    assert story.state.find_character("Pell").id == "npc_pell"
    play_hours(eng, llm, story, 2)
    loaded = st.load(story.id)
    assert {c.name: c.id for c in loaded.state.characters} == {**ids, "Pell": "npc_pell"}
    assert replay(loaded.initial_state, loaded.event_log) == loaded.state


def test_id_clashes_get_a_suffix_in_order():
    from story_agent.models import npc_id

    assert npc_id("Old Marsh", {"npc_old_marsh"}) == "npc_old_marsh_2"
    assert npc_id("老马") == "npc_老马" and npc_id("  ") == "npc_npc"


def test_schema_2_save_is_backed_up_migrated_and_replays(tmp_path):
    eng, st, llm, story = started(tmp_path)
    llm.fixed_delta = delta(new_characters=[NewCharacter(name="Pell", status="A ferryman")])
    eng.play(story, "I hail the ferry")
    llm.fixed_delta = None
    path = st.directory / f"{story.id}.json"
    v2 = json.dumps(_as_version_2(json.loads(path.read_text(encoding="utf-8"))), indent=2)
    path.write_text(v2, encoding="utf-8")

    loaded = st.load(story.id)
    assert (st.backup_dir / f"{story.id}.v2.json").read_text(encoding="utf-8") == v2
    assert loaded.schema_version == SCHEMA_VERSION and loaded.migrated_from == 2
    assert [c.id for c in loaded.state.characters] == ["npc_old_marsh", "npc_ilse", "npc_the_warden", "npc_pell"]
    assert loaded.state.find_character("Ilse").goal and loaded.state.find_character("Pell").goal == ""
    assert all(e.visibility == "public" for e in loaded.event_log)
    assert replay(loaded.initial_state, loaded.event_log) == loaded.state
    assert all(c.id for snap in loaded.snapshots for c in snap.state.characters)
    eng.play(loaded, "I keep watch")
    assert replay(loaded.initial_state, loaded.event_log) == loaded.state and loaded.version == 3


# =========================================================================== 4.4 / 4.5 / 4.8 validation of world events


def test_offscreen_events_never_involve_the_protagonist(tmp_path):
    _, _, _, story = started(tmp_path)
    assert "act for or on the protagonist" in reasons(story, ev("relationship_set", actor_id="Ilse",
                                                                 target_id="protagonist", value="fond"))[0]
    assert "needs the player's scene" in reasons(story, ev("item_transferred", actor_id="Ilse",
                                                           target_id="protagonist", item_id="coin"))[0]
    assert "needs the player's scene" in reasons(story, ev("knowledge_gained", target_id="Ilse", value="x",
                                                           source="discovered"))[0]
    assert "only the player decides" in reasons(story, ev("relationship_set", actor_id="protagonist",
                                                          target_id="Ilse", value="fond",
                                                          visibility="public"))[0]
    assert "behind-the-scenes event" in reasons(story, ev("world_event_cancelled", item_id="sch_1",
                                                          visibility="public"))[0]


def test_world_event_rules(tmp_path):
    _, _, _, story = started(tmp_path)
    clock = story.state.clock_minutes
    def sch(sid, **kw):
        fields = {"value": "Ilse walks.", "actor_id": "Ilse", "target_id": "The Drowned Market",
                  "amount": clock + 30, "source": "npc_plan:0:rule", **kw}
        return ev("world_event_scheduled", item_id=sid, **fields)
    assert "in the past" in reasons(story, sch("sch_90", amount=clock - 1))[0]
    assert "levels deep" in reasons(story, sch("sch_91", source=f"meeting:{MAX_CHAIN_DEPTH + 1}:rule"))[0]
    assert "unknown world event kind" in reasons(story, sch("sch_92", source="party:0:rule"))[0]
    assert "already used" in reasons(story, sch(story.state.scheduled[0].id))[0]
    assert "already pending" in reasons(story, sch("sch_93"), sch("sch_94"))[0]
    assert "is in the player's scene" in reasons(story, ev("npc_moved", target_id="Old Marsh", value="The Drowned Market"))[0]
    assert "before it is due" in reasons(story, ev("world_event_fired", item_id=story.state.scheduled[0].id))[0]
    assert "no offscreen event" in reasons(story, ev("event_discovered", item_id="sch_404", visibility="public"))[0]
    assert "two different characters" in reasons(story, ev("relationship_set", actor_id="Ilse", target_id="npc_ilse",
                                                           value="vain"))[0]
    many = [sch(f"sch_{100 + i}", value=f"Step {i}.") for i in range(MAX_PENDING_WORLD_EVENTS + 2)]
    assert any(f"at most {MAX_PENDING_WORLD_EVENTS}" in r for r in reasons(story, *many))


def test_dead_characters_do_not_act_and_their_plans_are_cancelled(tmp_path):
    eng, _, llm, story = started(tmp_path)
    warden = next(s for s in story.state.scheduled if s.actor == "The Warden")
    llm.fixed_delta = delta(minutes_passed=HOURS * 3, character_changes=[
        CharacterChange(name="The Warden", status="", disposition="", memory="", died=True, revived=False)])
    eng.play(story, "I keep watch")
    assert warden.id in story.decisions[-1].world.cancelled
    assert not any(s.actor == "The Warden" for s in story.state.scheduled)
    assert "dead" in reasons(story, ev("mood_set", target_id="The Warden", value="calm"))[0]


def test_the_players_scene_has_priority(tmp_path):
    eng, _, llm, story = started(tmp_path)
    ilse = next(s for s in story.state.scheduled if s.actor == "Ilse")
    llm.fixed_delta = delta(minutes_passed=HOURS * 3, characters_entered=["Ilse"])
    eng.play(story, "I call Ilse over")
    assert ilse.id in story.decisions[-1].world.cancelled  # she is with the protagonist, so she cannot go
    assert story.state.find_character("Ilse").location == ""
    llm.fixed_delta = delta(minutes_passed=10, characters_left=["Ilse"])
    eng.play(story, "I let Ilse go")
    assert story.state.find_character("Ilse").location == story.state.location  # she stays where the scene was


def test_fired_events_per_turn_and_one_action_per_character(tmp_path):
    _, _, _, story = started(tmp_path)
    story.state.scheduled.clear()
    now = story.state.clock_minutes
    for i in range(MAX_FIRED_PER_TURN + 2):
        schedule(story, f"sch_{50 + i}", due=now, description=f"Bells ring {i}.")
    schedule(story, "sch_70", due=now, actor="Ilse", description="Ilse goes to the market.")
    schedule(story, "sch_71", due=now, actor="Ilse", location="The Lamp Tower", description="Ilse goes to the tower.")
    report = world_sim.simulate(story)
    assert len(report.fired) == MAX_FIRED_PER_TURN
    assert set(report.deferred) == {s.id for s in story.state.scheduled if s.due_minute <= now}
    assert len([r for r in story.state.world_log if r.actor == "Ilse"]) <= 1
    over = validate_events(story.state, [ev("world_event_fired", n=i, item_id=s.id)
                                         for i, s in enumerate(story.state.scheduled)], story.world)
    assert any("per turn" in r.reason for r in over.rejected) or len(over.accepted) <= MAX_FIRED_PER_TURN


def test_chained_events_stop_at_the_depth_limit(tmp_path):
    _, _, _, story = started(tmp_path)
    story.state.scheduled.clear()
    now = story.state.clock_minutes
    story.state = apply_events(story.state, [ev("npc_moved", target_id="The Warden", value="The Drowned Market")])
    schedule(story, "sch_80", due=now, actor="Ilse", description="Ilse goes to the market.")
    report = world_sim.simulate(story)
    meeting = [r for r in story.state.world_log if r.kind == "meeting"]
    assert len(meeting) == 1 and meeting[0].id in report.fired
    ilse = story.state.find_character("Ilse")
    assert [(r.other, r.attitude) for r in ilse.relations] == [("The Warden", "acquainted")]

    story2 = Story.model_validate_json(story.model_dump_json())
    story2.state.scheduled.clear()
    story2.state = apply_events(story2.state, [ev("npc_moved", target_id="Ilse", value="The Lamp Tower")])
    schedule(story2, "sch_81", due=now, actor="Ilse", location="The Drowned Market", depth=MAX_CHAIN_DEPTH,
             description="Ilse is pulled along.")
    world_sim.simulate(story2)
    assert not any(r.kind == "meeting" and r.turn == story2.state.turn and r.id != meeting[0].id
                   for r in story2.state.world_log)  # a chain at the limit triggers nothing more


# =========================================================================== 4.3 / 4.6 Character Agent plans


class PlanSpy(MockLLM):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.plan_prompts: list[str] = []

    def structured(self, *, role, system, prompt, schema):
        if schema is NPCPlanProposal:
            self.plan_prompts.append(prompt)
        return super().structured(role=role, system=system, prompt=prompt, schema=schema)


def test_important_moments_get_one_isolated_model_plan(tmp_path):
    llm = PlanSpy()
    eng, _, _ = engine(tmp_path, llm)
    story, _ = eng.start(THEME)
    story.pacing.target_turns = 200
    llm.fixed_delta = delta(minutes_passed=30, tension=9)
    eng.play(story, "I keep watch")
    assert len(llm.plan_prompts) == 1
    planned = story.decisions[-1].world.model_plan
    assert planned in ("Ilse", "The Warden")
    prompt = llm.plan_prompts[0]
    others = [c for c in story.characters if c.name != planned and c.secret]
    assert others and not any(c.secret in prompt for c in others)  # never another character's secret
    plan = next(s for s in story.state.scheduled if s.actor == planned and s.origin == "model")
    assert plan.due_minute > story.state.clock_minutes  # a plan, not a fact
    assert not any(r.actor == planned and r.turn == story.state.turn for r in story.state.world_log)
    calls = [c.agent for c in story.decisions[-1].metrics.calls]
    assert calls.count("character_agent") == 1 and calls[-1] == "character_agent"  # one plan, after the scene

    eng.play(story, "I keep watch")  # tension stays high, but a model plan for them is still pending
    assert story.decisions[-1].world.model_plan in ("", "Ilse", "The Warden")
    assert story.decisions[-1].world.model_plan != planned


def test_no_model_plans_in_fast_mode_or_without_budget(tmp_path):
    for settings in ({"strategy": "fast"}, {"npc_plan_calls": 0}, {"turn_max_calls": 4}):
        llm = PlanSpy()
        eng, _, _ = engine(tmp_path / str(len(settings)) / next(iter(settings)), llm, **settings)
        story, _ = eng.start(THEME)
        llm.fixed_delta = delta(minutes_passed=30, tension=9)
        eng.play(story, "I keep watch")
        assert llm.plan_prompts == [], settings
        assert story.decisions[-1].world is not None  # the rules still ran


def test_plan_proposals_are_clamped_and_cleaned(tmp_path):
    _, _, _, story = started(tmp_path)
    marsh_secret = next(c.secret for c in story.characters if c.name == "Old Marsh")
    ilse_secret = next(c.secret for c in story.characters if c.name == "Ilse")
    bad = NPCPlanProposal(name="Ilse", goal="Pay the debt.", plan="Meet the fog at midnight.", mood="afraid",
                          destination="The Moon", minutes_from_now=99999,
                          public_description=f"Ilse whispers that {ilse_secret.lower()}")
    report = world_sim.simulate(story, proposals=[bad])
    plan = next(s for s in story.state.scheduled if s.origin == "model")
    assert plan.location == story.state.find_character("Ilse").location or plan.location == ""  # unknown place: stay
    assert plan.due_minute - story.state.clock_minutes == world_sim.PLAN_MINUTES[1]
    assert ilse_secret.lower() not in plan.description.lower() and plan.description.startswith("Ilse")
    assert story.state.find_character("Ilse").mood == "afraid" and report.model_plan == "Ilse"
    present = world_sim.simulate(story, proposals=[NPCPlanProposal(
        name="Old Marsh", goal="", plan="Run.", mood="", destination="", minutes_from_now=30,
        public_description=marsh_secret)])
    assert present.rejected and not present.model_plan  # he is with the protagonist: no offscreen plan


# =========================================================================== 4.7 / 4.8 visibility


def test_player_sees_only_discovered_results(tmp_path):
    eng, _, llm, story = started(tmp_path)
    play_hours(eng, llm, story, 4, location="The Drowned Market")
    view = json.dumps(player_view(story))
    discovered = [r for r in story.state.world_log if r.discovered]
    hidden = [r for r in story.state.world_log if not r.discovered]
    assert discovered, "something should have happened where the protagonist is"
    assert [n["text"] for n in player_view(story)["world_news"]] == [r.description for r in discovered][-10:]
    for c in story.state.characters:
        assert not c.plan or c.plan not in view
        for key in ('"mood"', '"plan"', '"goal"', '"relations"', '"scheduled"', '"world_log"', '"location": "The'):
            assert key not in view or key == '"location": "The' and story.state.location in view
    assert all(r.description not in view for r in hidden if not any(r.description == d.description for d in discovered))


def test_memory_respects_offscreen_audiences(tmp_path):
    eng, _, llm, story = started(tmp_path)
    play_hours(eng, llm, story, 5)
    items = build_memory(story)
    hidden = [r for r in story.state.world_log if not r.discovered]
    for r in hidden:
        fired = [i for i in items if i.text == r.description]
        assert fired and all(not visible_to(i, "player") for i in fired)
        assert all(not visible_to(i, "character:Old Marsh") for i in fired)
    plans = [i for i in items if " planned: " in i.text]
    assert plans
    for i in plans:
        owner = i.text.split(" planned: ")[0]
        assert visible_to(i, f"character:{owner}") and not visible_to(i, "player")
        assert not any(visible_to(i, f"character:{c.name}") for c in story.state.characters if c.name != owner)


def test_world_simulation_spreads_no_knowledge(tmp_path):
    eng, _, llm, story = started(tmp_path)
    before = {c.name: list(c.knowledge) for c in story.state.characters}
    play_hours(eng, llm, story, 10)
    offscreen = [e for e in story.event_log if e.visibility == "offscreen"]
    assert offscreen and not any(e.type in ("knowledge_gained", "memory_recorded", "item_transferred")
                                 for e in offscreen)
    assert {c.name: list(c.knowledge) for c in story.state.characters} == before
    secrets = [c.secret for c in story.characters if c.secret]
    assert not any(s in k for s in secrets for c in story.state.characters for k in c.knowledge)


# =========================================================================== save, restore, replay, limits


def test_world_state_survives_save_restore_replay_and_retcon(tmp_path):
    db = SQLiteStorage(tmp_path / "stories.db")
    eng, st, llm = engine(tmp_path, storage=db)
    story, _ = eng.start(THEME)
    story.pacing.target_turns = 200
    play_hours(eng, llm, story, 6)
    loaded = db.load(story.id)
    assert loaded.state == story.state and replay(loaded.initial_state, loaded.event_log) == loaded.state
    con = db._connect()
    try:
        rows = con.execute("SELECT schedule_id FROM world_schedule WHERE story_id = ? ORDER BY schedule_id",
                           (story.id,)).fetchall()
        hidden = con.execute("SELECT COUNT(*) FROM events WHERE story_id = ? AND visibility = 'offscreen'",
                             (story.id,)).fetchone()[0]
        ids = {r[0] for r in con.execute("SELECT npc_id FROM characters WHERE story_id = ?", (story.id,))}
    finally:
        con.close()
    assert sorted(r[0] for r in rows) == sorted(s.id for s in story.state.scheduled)
    assert hidden == sum(1 for e in story.event_log if e.visibility == "offscreen") > 0
    assert ids == {c.id for c in story.state.characters}

    before = story.model_copy(deep=True)
    llm.fixed_delta = delta(minutes_passed=HOURS)
    eng.play(story, "I keep watch")
    eng.play(story, "Rewrite the last scene: it should rain")  # the mock reads this as a retcon of the last scene
    llm.fixed_delta = None
    assert story.event_log[: len(before.event_log)] == before.event_log
    assert replay(story.initial_state, story.event_log) == story.state


def test_long_run_stays_within_the_limits(tmp_path):
    llm = PlanSpy()
    eng, _, _ = engine(tmp_path, llm)
    story, _ = eng.start(THEME)
    story.pacing.target_turns = 200
    for i in range(40):
        llm.fixed_delta = delta(minutes_passed=HOURS + 30 * (i % 3), tension=9 if i % 7 == 0 else 5,
                                location="The Drowned Market" if i % 5 == 2 else "The Lamp Tower")
        eng.play(story, "I keep watch")
        d = story.decisions[-1]
        assert len(d.world.fired) <= MAX_FIRED_PER_TURN and len(story.state.scheduled) <= MAX_PENDING_WORLD_EVENTS
        assert sum(1 for c in d.metrics.calls if c.agent == "character_agent") <= 1
        assert not d.world.rejected, d.world.rejected
    assert len(story.state.world_log) <= MAX_WORLD_LOG
    assert 0 < len(llm.plan_prompts) <= 40
    assert replay(story.initial_state, story.event_log) == story.state


def test_simulation_is_deterministic(tmp_path):
    logs = []
    for run in ("a", "b"):
        eng, _, llm, story = started(tmp_path / run)
        play_hours(eng, llm, story, 6)
        logs.append([(e.event_id, e.type, e.actor_id, e.target_id, e.item_id, e.value, e.amount)
                     for e in story.event_log])
    assert logs[0] == logs[1]


def test_world_simulation_can_be_switched_off(tmp_path):
    eng, _, llm, story = started(tmp_path, world_sim=False)
    play_hours(eng, llm, story, 3)
    assert not any(e.visibility == "offscreen" for e in story.event_log) and not story.state.scheduled
    assert story.decisions[-1].world is None


def test_a_schema_1_database_is_backed_up_migrated_and_keeps_working(tmp_path):
    """A database written by stage 2 (DB schema 1, story schema 2) opens with the current code."""
    import sqlite3

    from story_agent import sqlite_storage as sqlite_module

    eng, st, llm, story = started(tmp_path / "json", world_sim=False)
    eng.play(story, "Climb the tower")
    v2 = _as_version_2(json.loads(story.model_dump_json()))
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    for statement in (s.strip() for s in sqlite_module._DDL_V1.split(";")):
        if statement:
            con.execute(statement)
    con.execute("INSERT INTO schema_meta (key, value) VALUES ('schema_version', '1')")
    con.execute("INSERT INTO stories (story_id, lineage_id, version, schema_version, title, theme, status, turn, "
                "updated_at, story_json) VALUES (?, ?, ?, 2, '', '', 'active', 2, '', ?)",
                (story.id, story.id, story.version, json.dumps(v2)))
    con.commit()
    con.close()

    db = SQLiteStorage(path)
    assert db.schema_version() == len(sqlite_module.MIGRATIONS) == sqlite_module.DB_SCHEMA_VERSION
    assert (tmp_path / "old.db.bak-v1").exists()
    loaded = db.load(story.id)
    assert loaded.migrated_from == 2 and replay(loaded.initial_state, loaded.event_log) == loaded.state
    eng2, _, _ = engine(tmp_path / "json2", storage=db)
    eng2.play(loaded, "I keep watch")
    assert db.load(story.id).version == loaded.version == story.version + 1
