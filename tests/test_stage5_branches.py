"""Stage 5: the story graph (limited lookahead), branches, restore points, timeline and retcon compatibility.

Offline only (MockLLM). The acceptance criteria of the roadmap each have a test here:
  * two different, independent routes from one historical node;
  * after a branch switch or a restore, items, characters, memory, time and plot progress are consistent;
  * no later event, cache entry or private knowledge leaks between branches;
  * re-planning never deletes or changes committed events.
"""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from rich.console import Console

from evaluations.scenarios import delta
from story_agent import branching, plot_graph, state_manager
from story_agent.branching import BranchError
from story_agent.cli import StoryCLI
from story_agent.config import Settings
from story_agent.engine import HistoryViolation, StoryEngine, _guard_history
from story_agent.llm.cache import CacheScope
from story_agent.llm.mock_llm import MockLLM
from story_agent.memory import build_memory, recall
from story_agent.models import (
    MAX_GRAPH_NODES,
    MAX_LOOKAHEAD,
    MAX_OPEN_ENDINGS,
    SCHEMA_VERSION,
    PlotReport,
    Story,
)
from story_agent.pacing import assess
from story_agent.schemas import CharacterChange, ConditionSpec, ItemMove, KnowledgeGain, NodeSpec, PlotPlan
from story_agent.sqlite_storage import SQLiteStorage
from story_agent.state_reducer import replay
from story_agent.storage import JSONStorage, StoryConflict
from story_agent.views import player_view
from story_agent.web.app import create_app
from tests.test_transactions import _as_version_3

THEME = "A lamplighter keeps watch over a haunted harbour"


def engine(tmp_path, llm=None, storage=None, **settings):
    llm = llm if llm is not None else MockLLM()
    st = storage if storage is not None else JSONStorage(tmp_path)
    return StoryEngine(llm, Settings(provider="mock", save_dir=tmp_path, **settings), st), st, llm


def started(tmp_path, **settings):
    eng, st, llm = engine(tmp_path, **settings)
    story, _ = eng.start(THEME)
    story.pacing.target_turns = 200  # keep the pacing limit from ending a long test
    return eng, st, llm, story


def node(title, goal="It happens.", kind="event", pre=(), triggers=(), people=(), after=(), group="",
         alternative_to="") -> NodeSpec:
    return NodeSpec(title=title, goal=goal, kind=kind, preconditions=list(pre), triggers=list(triggers),
                    people=list(people), foreshadowing=[], consequences=[], after=list(after), group=group,
                    alternative_to=alternative_to)


def cond(kind, subject="", value="") -> ConditionSpec:
    return ConditionSpec(kind=kind, subject=subject, value=value)


def fresh_graph(story, *specs):
    """Replace the graph with exactly these nodes (test setup), and settle it."""
    story.outline.graph.nodes, story.outline.graph.seq = [], 0
    plot_graph.add_nodes(story, list(specs))
    plot_graph.settle(story, PlotReport())
    return {n.title: n for n in story.outline.graph.nodes}


def record(story):
    """What must be identical after a restore: state, plot, memory, time and pacing."""
    return {"state": story.state.model_copy(deep=True), "outline": story.outline.model_copy(deep=True),
            "memory": build_memory(story), "clock": story.state.clock_minutes, "time": story.state.time,
            "pacing": assess(story).render(), "segments": list(story.segments), "events": list(story.events),
            "choices": list(story.choices), "status": story.status}


def play_recording(eng, story, inputs):
    seen = {story.version: record(story)}
    for text in inputs:
        eng.play(story, text)
        seen[story.version] = record(story)
    return seen


# --------------------------------------------------------------------------- 5.1-5.3 story graph


def test_a_new_story_plans_only_a_little_ahead(tmp_path):
    _, _, _, story = started(tmp_path)
    graph = story.outline.graph
    events = graph.open_nodes(kind="event")
    assert 1 <= len(events) <= MAX_LOOKAHEAD and len({n.id for n in graph.nodes}) == len(graph.nodes)
    warning = next(n for n in graph.nodes if n.title == "Marsh's warning")
    assert [c.kind for c in warning.preconditions] == ["character_alive"] and warning.people == ["Old Marsh"]
    ledger = next(n for n in graph.nodes if n.title == "Ilse's ledger")
    bargain = next(n for n in graph.nodes if n.title == "Ilse's bargain")
    assert ledger.status == "standby" and ledger.alternative_to == bargain.id  # an alternative goal waits
    assert story.decisions[0].plot is not None and set(story.decisions[0].plot.added) >= {warning.id, bargain.id}


def test_planner_proposals_are_clamped_to_what_exists(tmp_path):
    _, _, _, story = started(tmp_path)
    nodes = fresh_graph(
        story,
        node("A", pre=[cond("character_alive", "Nobody Real"), cond("character_alive", "ilse")],
             triggers=[cond("tension_at_least", value="99"), cond("at_location", "Atlantis")]),
        node("B", after=["A", "no such node"], people=["Old Marsh", "A Stranger"]),
        node("C", alternative_to="a"),
        node("D"),  # beyond the lookahead limit
        node("A", goal="duplicate title"),
        node("End 1", kind="ending"), node("End 2", kind="ending"), node("End 3", kind="ending"),
        node("End 4", kind="ending"),
        node("", goal="no title"), node("No goal", goal=" "),
    )
    assert set(nodes) == {"A", "B", "C", "End 1", "End 2", "End 3"}
    assert len(story.outline.graph.open_nodes(kind="event")) == MAX_LOOKAHEAD
    assert len(story.outline.graph.open_nodes(kind="ending")) == MAX_OPEN_ENDINGS
    a = nodes["A"]
    assert [(c.kind, c.subject) for c in a.preconditions] == [("character_alive", "Ilse")]  # unknown name dropped
    assert [(c.kind, c.value) for c in a.triggers] == [("tension_at_least", "10")]  # clamped; unknown place dropped
    assert nodes["B"].after == [a.id] and nodes["B"].people == ["Old Marsh"]
    assert nodes["C"].alternative_to == a.id and nodes["C"].status == "standby"


def test_reached_claims_are_checked_and_branches_close(tmp_path):
    eng, _, llm, story = started(tmp_path)
    nodes = fresh_graph(
        story,
        node("Talk to Marsh", pre=[cond("character_alive", "Old Marsh")], group="lead"),
        node("Meet Ilse", pre=[cond("at_location", "The Drowned Market")], group="lead"),
        node("Read the ledger", alternative_to="Meet Ilse"),
    )
    talk, meet, ledger = nodes["Talk to Marsh"], nodes["Meet Ilse"], nodes["Read the ledger"]
    llm.delta_script.append(delta(nodes_reached=["n99", meet.id, ledger.id]))
    eng.play(story, "I keep watch")
    report = story.decisions[-1].plot
    assert report.reached == [] and len(report.rejected) == 3
    assert any("no such plot node" in r for r in report.rejected)
    assert any(r.startswith(meet.id) and "preconditions" in r for r in report.rejected)
    assert any(r.startswith(ledger.id) and "standby" in r for r in report.rejected)

    llm.delta_script.append(delta(nodes_reached=[talk.id]))
    eng.play(story, "Question Old Marsh")
    graph = story.outline.graph
    assert graph.find(talk.id).status == "reached" and graph.find(talk.id).closed_turn == story.state.turn
    assert graph.find(meet.id).status == "superseded"  # the other branch of the group
    assert graph.find(ledger.id).status == "superseded"  # its original will not happen now
    assert graph.open_nodes(kind="event")  # something is always planned ahead (here: from the outline beat)


def test_an_impossible_node_is_invalidated_and_its_alternative_opens(tmp_path):
    eng, _, llm, story = started(tmp_path, strategy="balanced")
    nodes = fresh_graph(story, node("Ilse's bargain", pre=[cond("character_alive", "Ilse")]),
                        node("Ilse's ledger", alternative_to="Ilse's bargain"))
    llm.delta_script.append(delta(character_changes=[CharacterChange(name="Ilse", status="dead", disposition="",
                                                                     memory="", died=True, revived=False)]))
    calls_before = len(llm.calls)
    eng.play(story, "I keep watch")
    graph, report = story.outline.graph, story.decisions[-1].plot
    assert graph.find(nodes["Ilse's bargain"].id).status == "invalid"
    assert "Ilse is dead" in graph.find(nodes["Ilse's bargain"].id).note
    assert nodes["Ilse's ledger"].id in report.opened and graph.find(nodes["Ilse's ledger"].id).status == "open"
    assert ("plot_planner", "PlotPlan") not in llm.calls[calls_before:]  # an alternative was left: no re-plan


def test_when_the_player_closes_off_every_planned_node_the_future_is_replanned(tmp_path):
    for strategy, replans in (("balanced", True), ("fast", False)):
        eng, _, llm, story = started(tmp_path / strategy, strategy=strategy)
        fresh_graph(story, node("Ilse's bargain", pre=[cond("character_alive", "Ilse")]))
        llm.delta_script.append(delta(character_changes=[CharacterChange(name="Ilse", status="dead", disposition="",
                                                                         memory="", died=True, revived=False)]))
        log = list(story.event_log)
        eng.play(story, "I keep watch")
        ran = any(s.agent == "plot_planner" and s.ran for s in story.decisions[-1].trace)
        assert ran == replans, strategy
        assert story.event_log[:len(log)] == log
        assert story.outline.graph.open_nodes(kind="event")  # planner nodes, or the outline beat under fast


def test_a_merge_node_opens_after_either_branch(tmp_path):
    eng, _, llm, story = started(tmp_path)
    nodes = fresh_graph(story, node("Left", group="fork"), node("Right", group="fork"),
                        node("Together again", after=["Left", "Right"]))
    merge = nodes["Together again"]
    assert not plot_graph.available(merge, story.state, story)
    llm.delta_script.append(delta(nodes_reached=[nodes["Right"].id]))
    eng.play(story, "I keep watch")
    merge = story.outline.graph.find(merge.id)
    assert merge.status == "open" and plot_graph.due(merge, story.state, story)
    assert f"{merge.id} [due now]" in plot_graph.render_nodes(story)


def test_endings_are_reached_only_by_the_final_scene(tmp_path):
    eng, _, llm, story = started(tmp_path)
    nodes = fresh_graph(story, node("Keep watching"), node("The bell rings", kind="ending"),
                        node("The harbour drowns", kind="ending", pre=[cond("thread_resolved", "Nothing like it")]))
    bell, drown = nodes["The bell rings"], nodes["The harbour drowns"]
    llm.delta_script.append(delta(nodes_reached=[bell.id]))
    eng.play(story, "I keep watch")
    assert any("only by the final scene" in r for r in story.decisions[-1].plot.rejected)
    llm.delta_script.append(delta(nodes_reached=[drown.id, bell.id]))
    eng.play(story, "end the story now")
    graph = story.outline.graph
    assert story.status == "concluded" and graph.find(bell.id).status == "reached"
    assert graph.find(drown.id).status == "superseded" and not graph.open_nodes()


def test_the_outline_beat_stands_in_when_nothing_is_planned(tmp_path):
    eng, _, _, story = started(tmp_path)
    fresh_graph(story)
    stand_in = story.outline.graph.open_nodes(kind="event")
    beat = story.outline.current_beat()
    assert [n.origin for n in stand_in] == ["beat"] and stand_in[0].beat_id == beat.id
    eng.play(story, "Climb the tower")  # the mock Chronicler completes the beat
    assert story.outline.graph.find(stand_in[0].id).status == "reached"
    assert story.outline.graph.open_nodes(kind="event")[0].beat_id == story.outline.current_beat().id


def test_the_graph_stays_within_its_limits_over_a_long_story(tmp_path):
    eng, _, llm, story = started(tmp_path)
    for i in range(30):
        if i % 5 == 0:
            state_manager.apply_replan(story, PlotPlan(central_conflict="", beats=[], target_turns=6, pacing_style="",
                                                       rationale="", next_nodes=[node(f"N{i}a"), node(f"N{i}b")]),
                                       f"test {i}")
        eng.play(story, f"I keep watch, hour {i}")
        graph = story.outline.graph
        assert len(graph.open_nodes(kind="event")) <= MAX_LOOKAHEAD and len(graph.nodes) <= MAX_GRAPH_NODES
    ids = [int(n.id[1:]) for n in story.outline.graph.nodes]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)  # never reused


def test_replanning_never_changes_committed_history(tmp_path):
    eng, _, _, story = started(tmp_path)
    for text in ["Climb the tower", "Question Old Marsh", "I go to the market"]:
        eng.play(story, text)
    log, segments, events = list(story.event_log), list(story.segments), list(story.events)
    checkpoints = list(story.checkpoints)
    reached = [n.model_copy() for n in story.outline.graph.nodes if n.status == "reached"]
    done = [b.model_copy() for b in story.outline.beats if b.status == "done"]
    eng.play(story, "revise the plot from now on: the Warden is a ghost")  # player redirect
    eng.play(story, "I betray Old Marsh")  # a major turn the outline no longer fits
    planners = [s for d in story.decisions[-2:] for s in d.trace if s.agent == "plot_planner" and s.ran]
    assert len(planners) >= 2
    assert story.event_log[:len(log)] == log and story.segments[:len(segments)] == segments
    assert story.events[:len(events)] == events and story.checkpoints[:len(checkpoints)] == checkpoints
    graph = story.outline.graph
    assert all(graph.find(n.id) == n for n in reached)  # reached nodes are history
    assert [b for b in story.outline.beats if b.status == "done"][:len(done)] == done
    assert any(n.status == "superseded" and n.note.startswith("re-planned") for n in graph.nodes)


def test_plans_never_reach_the_player(tmp_path):
    eng, st, _, story = started(tmp_path)
    secret = "The Warden is Wren's own father"
    fresh_graph(story, node("A family secret", goal=secret, pre=[cond("character_alive", "Old Marsh")]))
    eng.play(story, "Climb the tower")
    views = [player_view(story), branching.timeline(story), branching.branch_info(story),
             [s.__dict__ for s in branching.lineage(st, story)]]
    text = json.dumps(views, ensure_ascii=False)
    assert secret not in text and "A family secret" not in text
    for key in ('"graph"', '"preconditions"', '"checkpoints"', '"plot"'):
        assert key not in text


def test_plot_nodes_go_only_to_the_planning_agents(tmp_path):
    class Spy(MockLLM):
        def __init__(self):
            super().__init__()
            self.prompts: dict[str, list[str]] = {}

        def structured(self, *, role, system, prompt, schema):
            self.prompts.setdefault(role, []).append(prompt)
            return super().structured(role=role, system=system, prompt=prompt, schema=schema)

        def text(self, *, role, system, prompt, on_delta=None):
            self.prompts.setdefault(role, []).append(prompt)
            return super().text(role=role, system=system, prompt=prompt, on_delta=on_delta)

    spy = Spy()
    eng, _, _ = engine(tmp_path, llm=spy, strategy="cinematic", response_cache=False)
    story, _ = eng.start(THEME)
    goal = "Old Marsh warns Wren away from the bell."
    eng.play(story, "Question Old Marsh")
    eng.play(story, "I betray Old Marsh")
    for role in ("scene_director", "chronicler", "plot_planner"):
        assert any("PLOT NODES" in p for p in spy.prompts[role]), role
    for role in ("narrator", "character_agent", "intent_interpreter", "narrative_critic"):
        assert all(goal not in p and "PLOT NODES" not in p for p in spy.prompts.get(role, [])), role


# --------------------------------------------------------------------------- 5.4-5.5 branches and restore


def test_every_committed_version_restores_exactly(tmp_path):
    eng, _, llm, story = started(tmp_path)
    llm.fixed_delta = None
    seen = play_recording(eng, story, ["Climb the tower", "?", "Question Old Marsh", "I go to the market",
                                       "I keep watch"])
    assert [c.version for c in story.checkpoints] == sorted(seen)
    for version, expected in seen.items():
        restored = branching.restore(story, version)
        assert record(restored) == expected, version
        assert replay(restored.initial_state, restored.event_log) == restored.state
    assert seen[3]["status"] == "awaiting_clarification"  # the "?" turn asked a question; it restores too


def test_two_independent_routes_from_one_historical_node(tmp_path):
    eng, st, _, story = started(tmp_path)
    seen = play_recording(eng, story, ["Climb the tower", "Question Old Marsh", "I go to the market"])
    parent_log, parent_version = list(story.event_log), story.version
    a = branching.create_branch(st, story, 2, label="Route A")
    b = branching.create_branch(st, story, 2, label="Route B")
    for branch in (a, b):
        assert record(branch) == seen[2] and branch.version == 2 and branch.fork_turn_id == f"turn_{seen[2]['state'].turn}"
        assert branch.parent_story_id == story.id and branch.parent_branch_id == "main"
        assert branch.lineage_id == story.id and branch.id != story.id and branch.branch_id != "main"
    eng.play(a, "I confront Old Marsh about the bell")
    eng.play(a, "I climb back to the lamp room")
    eng.play(b, "I walk into the fog")
    a, b = st.load(a.id), st.load(b.id)  # what was saved, not what is in memory
    shared = len(seen[2]["segments"])
    assert a.segments[:shared] == b.segments[:shared] == story.segments[:shared]
    assert a.segments[shared].user_input != b.segments[shared].user_input
    assert len(a.segments) == shared + 2 and len(b.segments) == shared + 1
    fork_len = next(c for c in a.checkpoints if c.version == 2).event_log_len
    assert a.event_log[:fork_len] == b.event_log[:fork_len] == parent_log[:fork_len]
    after = [a.event_log[fork_len:], b.event_log[fork_len:], parent_log[fork_len:]]
    assert all(after) and after[0] != after[1] and after[0] != after[2] and after[1] != after[2]
    for s in (a, b):
        assert replay(s.initial_state, s.event_log) == s.state
    parent = st.load(story.id)
    assert parent.version == parent_version and parent.event_log == parent_log  # the parent never moved
    ids = [s.id for s in branching.lineage(st, story)]
    assert ids[0] == story.id and sorted(ids[1:]) == sorted([a.id, b.id])


def test_branch_switching_through_storage_is_consistent(tmp_path):
    for backend in ("json", "sqlite"):
        root = tmp_path / backend
        st = JSONStorage(root) if backend == "json" else SQLiteStorage(root / "stories.db")
        eng, _, _ = engine(root, storage=st)
        story, _ = eng.start(THEME)
        seen = play_recording(eng, story, ["Climb the tower", "Question Old Marsh", "I keep watch"])
        for version in seen:
            branch = branching.create_branch(st, story, version)
            loaded = st.load(branch.id)  # "switch" to the branch: load it like any story
            assert record(loaded) == seen[version], (backend, version)
            eng.play(loaded, "I keep watch")
            assert replay(loaded.initial_state, loaded.event_log) == loaded.state
            assert loaded.version == version + 1 and [c.version for c in loaded.checkpoints][-1] == version + 1
        assert st.load(story.id).version == max(seen)


def test_nothing_leaks_between_branches(tmp_path):
    db = SQLiteStorage(tmp_path / "s.db")
    eng, _, llm, story = started(tmp_path, storage=db)
    eng.play(story, "Climb the tower")
    other = branching.create_branch(db, story, story.version, label="Other")
    fact = "The ledger is hidden under the ninth stair"
    llm.delta_script.append(delta(
        characters_entered=["Ilse"],
        knowledge_gained=[KnowledgeGain(character="Ilse", fact=fact, source="witnessed", told_by="")],
        item_moves=[ItemMove(item="silver whistle", from_owner="world", to_owner="protagonist")],
        threads_opened=["Who hid the ledger?"]))
    eng.play(story, "I watch Ilse hide something on the stairs")
    for _ in range(3):
        eng.play(story, "I keep watch")  # the world moves on in the parent only
    other = db.load(other.id)
    ilse = other.state.find_character("Ilse")
    assert fact not in ilse.knowledge and "silver whistle" not in other.state.inventory
    assert "Who hid the ledger?" not in other.state.open_threads
    assert not {e.event_id for e in other.event_log} - {e.event_id for e in story.event_log}
    assert len(other.event_log) < len(story.event_log)
    for audience in ("author", "player", "character:Ilse"):
        assert not [i for i in recall(other, "ledger ninth stair", audience=audience) if "ledger" in i.text.lower()]
        assert not [i for i in db.search(other.id, "ledger hidden stair", audience=audience) if fact in i.text]
    assert [i for i in db.search(story.id, "ledger hidden stair", audience="author") if fact in i.text]
    assert CacheScope(story.id, story.branch_id, 0) != CacheScope(other.id, other.branch_id, 0)
    assert branching.asset_namespace(story) != branching.asset_namespace(other)


def test_the_response_cache_is_never_shared_between_branches(tmp_path):
    eng, st, llm, story = started(tmp_path, response_cache=True, strategy="balanced")
    eng.play(story, "Climb the tower")
    first = branching.create_branch(st, story, story.version)
    second = branching.create_branch(st, story, story.version)
    twin = Story.model_validate_json(first.model_dump_json())  # same branch, same version: same cache scope
    eng.play(first, "Question Old Marsh")
    eng.play(second, "Question Old Marsh")  # identical state and input: identical prompts
    assert first.decisions[-1].metrics.call_count == second.decisions[-1].metrics.call_count > 0
    assert second.decisions[-1].metrics.cache_hits == 0
    assert first.segments[-1].text == second.segments[-1].text  # same answers, but from the model, not the cache
    hits = eng.response_cache.hits  # control: within one branch and version the cache does answer
    with pytest.raises(StoryConflict):
        eng.play(twin, "Question Old Marsh")  # a stale copy: every call is a cache hit, then the save is refused
    assert eng.response_cache.hits - hits >= first.decisions[-1].metrics.call_count


def test_fork_refuses_versions_it_cannot_restore(tmp_path):
    eng, st, _, story = started(tmp_path)
    eng.play(story, "Climb the tower")
    for version in (0, 3, 99):
        with pytest.raises(BranchError, match="no restore point"):
            branching.fork(story, version)
    assert len(st.list()) == 1


# --------------------------------------------------------------------------- 5.6 retcon compatibility


def test_a_retcon_still_rewrites_the_last_scene_and_keeps_the_original(tmp_path):
    eng, st, _, story = started(tmp_path)
    for text in ["Climb the tower", "Question Old Marsh"]:
        eng.play(story, text)
    original = Story.model_validate_json(story.model_dump_json())
    result = eng.play(story, "rewrite that so the stairs are broken")
    assert result.action == "revise" and "rolled back" in " ".join(result.notes)
    assert len(story.segments) == len(original.segments)
    assert story.segments[:-1] == original.segments[:-1] and story.segments[-1].user_input == "Question Old Marsh"
    assert [c.version for c in story.checkpoints] == [1, 2, 4]  # version 3 was the rewritten scene
    kept = st.load(result.kept_branch)
    assert kept.segments == original.segments and kept.event_log == original.event_log
    assert kept.state == original.state and kept.version == original.version
    assert kept.parent_story_id == story.id and kept.fork_version == 2 and kept.lineage_id == story.lineage_id
    assert "kept as the branch" in " ".join(result.notes)
    eng.play(kept, "I keep watch")  # the original goes on as a story of its own
    assert st.load(kept.id).version == original.version + 1 and st.load(story.id).version == 4


def test_a_retcon_without_keeping_the_original(tmp_path):
    eng, st, _, story = started(tmp_path, keep_rewritten=False)
    eng.play(story, "Climb the tower")
    result = eng.play(story, "rewrite that so the stairs are broken")
    assert result.kept_branch == "" and [s.id for s in st.list()] == [story.id]
    no_storage = StoryEngine(MockLLM(), Settings(provider="mock", save_dir=tmp_path / "x"), None)
    s2, _ = no_storage.start(THEME)
    no_storage.play(s2, "Climb the tower")
    assert no_storage.play(s2, "rewrite that so the stairs are broken").kept_branch == ""


def test_a_retcon_may_change_only_the_rolled_back_scene(tmp_path):
    eng, _, _, story = started(tmp_path)
    for text in ["Climb the tower", "Question Old Marsh"]:
        eng.play(story, text)
    working = Story.model_validate_json(story.model_dump_json())
    snap = working.restore_last_snapshot()
    _guard_history(story, working, rolled_back=snap)  # rolling back alone is fine
    tampered = Story.model_validate_json(working.model_dump_json())
    tampered.segments[0] = tampered.segments[0].model_copy(update={"text": "A different opening."})
    with pytest.raises(HistoryViolation, match="segments"):
        _guard_history(story, tampered, rolled_back=snap)
    tampered = Story.model_validate_json(working.model_dump_json())
    tampered.event_log.pop(0)
    with pytest.raises(HistoryViolation, match="event_log"):
        _guard_history(story, tampered, rolled_back=snap)
    tampered = Story.model_validate_json(story.model_dump_json())
    tampered.checkpoints.pop()
    with pytest.raises(HistoryViolation, match="checkpoints"):
        _guard_history(story, tampered, rolled_back=None)


def test_a_failed_commit_leaves_no_kept_branch_behind(tmp_path):
    class FailingSave(JSONStorage):
        fail = False

        def save(self, story, expected_version=None):
            if self.fail and expected_version != 0:
                raise OSError("disk full")
            return super().save(story, expected_version)

    st = FailingSave(tmp_path)
    eng, _, _ = engine(tmp_path, storage=st)
    story, _ = eng.start(THEME)
    eng.play(story, "Climb the tower")
    before = story.model_dump_json()
    st.fail = True
    with pytest.raises(OSError):
        eng.play(story, "rewrite that so the stairs are broken")
    assert story.model_dump_json() == before and [s.id for s in st.list()] == [story.id]
    assert st.load(story.id).model_dump_json() == before


def test_a_branch_from_an_earlier_version_can_rewrite_its_own_last_scene(tmp_path):
    eng, st, _, story = started(tmp_path)
    seen = play_recording(eng, story, ["Climb the tower", "Question Old Marsh", "I go to the market"])
    branch = branching.create_branch(st, story, 3)
    assert branch.snapshots and branch.snapshots[-1].segments_len == len(seen[3]["segments"]) - 1
    eng.play(branch, "rewrite that so the stairs are broken")
    assert len(branch.segments) == len(seen[3]["segments"])
    assert branch.segments[:-1] == seen[3]["segments"][:-1]
    assert branch.segments[-1].user_input == "Question Old Marsh"
    assert replay(branch.initial_state, branch.event_log) == branch.state


# --------------------------------------------------------------------------- compatibility and storage


def test_a_schema_3_save_is_backed_up_migrated_and_branchable(tmp_path):
    eng, st, _, story = started(tmp_path)
    for text in ["Climb the tower", "Question Old Marsh"]:
        eng.play(story, text)
    path = st.directory / f"{story.id}.json"
    v3 = json.dumps(_as_version_3(json.loads(path.read_text(encoding="utf-8"))), indent=2)
    path.write_text(v3, encoding="utf-8")

    loaded = st.load(story.id)
    assert (st.backup_dir / f"{story.id}.v3.json").read_text(encoding="utf-8") == v3
    assert loaded.migrated_from == 3 and loaded.schema_version == SCHEMA_VERSION
    assert loaded.branch_id == "main" and loaded.lineage_id == story.id
    assert [c.version for c in loaded.checkpoints] == [story.version] and loaded.outline.graph.nodes == []
    assert replay(loaded.initial_state, loaded.event_log) == loaded.state
    assert branching.restore(loaded, story.version).state == loaded.state
    with pytest.raises(BranchError):
        branching.fork(loaded, story.version - 1)  # no outline was stored for earlier versions
    eng.play(loaded, "I keep watch")
    assert loaded.outline.graph.open_nodes() and [c.version for c in loaded.checkpoints] == [3, 4]
    branch = branching.create_branch(st, loaded, story.version)
    assert branch.segments == st.load(story.id).segments[:len(branch.segments)]


def test_sqlite_lists_branches_and_keeps_children_when_a_parent_is_deleted(tmp_path):
    db = SQLiteStorage(tmp_path / "s.db")
    eng, _, _, story = started(tmp_path, storage=db)
    eng.play(story, "Climb the tower")
    child = branching.create_branch(db, story, 1, label="Back to the start")
    rows = {s.id: s for s in db.list()}
    assert rows[child.id].lineage_id == story.id and rows[child.id].parent_branch_id == "main"
    assert rows[child.id].branch_label == "Back to the start" and rows[child.id].fork_turn_id.startswith("turn_")
    assert rows[story.id].branch_id == "main" and rows[child.id].version == 1
    assert len(db.events(child.id)) == child.checkpoints[-1].event_log_len < len(db.events(story.id))
    db.delete(story.id)
    assert db.load(child.id).segments == child.segments  # a branch is a complete story of its own
    eng.play(db.load(child.id), "I keep watch")


def test_a_schema_2_database_gets_branch_columns_with_a_backup(tmp_path):
    import sqlite3

    from story_agent import sqlite_storage as sqlite_module

    path = tmp_path / "v2.db"
    con = sqlite3.connect(path)
    for step in sqlite_module.MIGRATIONS[:2]:
        for statement in (s.strip() for s in step.split(";")):
            if statement:
                con.execute(statement)
    con.execute("INSERT INTO schema_meta (key, value) VALUES ('schema_version', '2')")
    con.commit()
    con.close()
    db = SQLiteStorage(path)
    assert db.schema_version() == sqlite_module.DB_SCHEMA_VERSION == 3
    assert (tmp_path / "v2.db.bak-v2").exists()
    eng, _, _, story = started(tmp_path / "j", storage=db)
    assert db.list()[0].lineage_id == story.id and db.integrity_check() == "ok"


# --------------------------------------------------------------------------- interfaces


def test_branch_endpoints(tmp_path):
    client = TestClient(create_app(Settings(provider="mock", save_dir=tmp_path), MockLLM()))
    lines = client.post("/api/stories", json={"theme": THEME}).text.splitlines()
    story = json.loads(lines[-1])["story"]
    sid = story["id"]
    for text in ("Climb the tower", "Question Old Marsh"):
        client.post(f"/api/stories/{sid}/turns", json={"input": text})

    timeline = client.get(f"/api/stories/{sid}/timeline").json()
    assert [e["version"] for e in timeline["timeline"]] == [1, 2, 3] and timeline["timeline"][-1]["current"]
    assert timeline["timeline"][1]["input"] == "Climb the tower" and timeline["branch"]["branch_id"] == "main"

    created = client.post(f"/api/stories/{sid}/branches", json={"version": 2, "label": "Another way"})
    assert created.status_code == 201
    branch = created.json()["story"]
    assert branch["branch"]["label"] == "Another way" and branch["branch"]["parent_story_id"] == sid
    assert branch["version"] == 2 and len(branch["segments"]) == 2 and "graph" not in json.dumps(branch)
    lines = client.post(f"/api/stories/{branch['id']}/turns", json={"input": "I walk into the fog"}).text.splitlines()
    assert json.loads(lines[-1])["type"] == "done"
    assert client.get(f"/api/stories/{sid}").json()["version"] == 3  # the parent did not move

    listed = client.get(f"/api/stories/{branch['id']}/branches").json()
    assert [b["id"] for b in listed] == [sid, branch["id"]] and listed[1]["fork_turn_id"]
    assert client.post(f"/api/stories/{sid}/branches", json={"version": 9}).status_code == 404
    assert client.post(f"/api/stories/{sid}/branches", json={"version": 0}).status_code == 422
    assert client.post(f"/api/stories/{sid}/branches", json={"version": 1, "label": "x" * 81}).status_code == 422
    assert client.post("/api/stories/nope/branches", json={"version": 1}).status_code == 404
    assert client.get("/api/stories/../timeline").status_code == 404


def test_cli_timeline_fork_and_switch(tmp_path):
    eng, st, _, story = started(tmp_path)
    eng.play(story, "Climb the tower")

    class Scripted(Console):
        def __init__(self, answers):
            super().__init__(file=io.StringIO(), width=200)
            self.answers = list(answers)

        def input(self, *args, **kwargs):
            return self.answers.pop(0)

    console = Scripted(["/timeline", "/fork 1 Back to the start", "/branches", "I walk into the fog",
                        f"/switch {story.id}", "/fork 99", "/quit"])
    StoryCLI(eng, st, console).run(story_id=story.id)
    out = console.file.getvalue()
    assert "Timeline of branch main" in out and "New branch" in out and "Back to the start" in out
    assert "has no restore point" in out
    branches = [s for s in st.list() if s.id != story.id]
    assert len(branches) == 1 and branches[0].turn == 2 and branches[0].branch_label == "Back to the start"
    assert st.load(story.id).version == story.version  # playing the branch never touched the original
