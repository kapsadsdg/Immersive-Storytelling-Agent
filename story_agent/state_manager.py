"""State Manager (deterministic): every change to the story's canonical state goes through here.

The agents propose (a world, a plot plan, a record of what changed); this module
validates those proposals and commits them. Keeping all state transitions in one
place makes them testable without a model:

* create_story         - World Architect + Plot Planner output -> a fresh Story
* replace_future_beats - Plot Planner re-plan -> new beats; completed beats stay fixed
* apply_replan         - replace_future_beats plus the new plot nodes ahead (stage 5 story graph)
* propose_scene        - Chronicler's ChronicleDelta -> events -> validator (nothing applied yet)
* apply_scene          - accepted events -> reducer, plus key events and beat progress
* commit_scene         - propose_scene + apply_scene in one step
* apply_chronicle      - legacy full-state Chronicle -> diffed events -> reducer
                         (compatibility adapter; trusted input, not validated)
* snapshots            - Story.push_snapshot / restore_last_snapshot, used for retcons

The state itself only ever changes through state_reducer.apply_events, so
story.initial_state replayed through story.event_log always equals story.state.
"""

from __future__ import annotations

from .llm.base import LLMError
from . import plot_graph
from .models import (
    Beat,
    Character,
    CharacterState,
    KeyEvent,
    Location,
    PacingPlan,
    PlotOutline,
    PlotReport,
    Story,
    StoryState,
    ValidationReport,
    WorldBible,
    assign_npc_ids,
)
from .events import chronicle_to_events, delta_to_events
from .schemas import BeatSpec, CharacterSpec, Chronicle, ChronicleDelta, EventSpec, PlotPlan, WorldBlueprint
from .state_reducer import apply_events
from .state_validator import ValidationResult, validate_events


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def beats_from_specs(specs: list[BeatSpec], start_index: int = 1) -> list[Beat]:
    return [
        Beat(
            id=f"b{start_index + i}",
            act=clamp(spec.act, 1, 3),
            title=spec.title.strip(),
            description=spec.description.strip(),
            tension_target=clamp(spec.tension_target, 1, 10),
        )
        for i, spec in enumerate(s for s in specs if s.title.strip())
    ]


def _character(spec: CharacterSpec) -> Character:
    return Character(
        name=spec.name.strip(),
        role=spec.role.strip(),
        description=spec.description.strip(),
        motivation=spec.motivation.strip(),
        secret=spec.secret.strip(),
    )


def _merge(existing: list[str], new: list[str], limit: int) -> list[str]:
    """Append new items that are not already present (case-insensitive), keeping the most recent `limit`."""
    seen = {item.lower() for item in existing}
    merged = list(existing)
    for item in (n.strip() for n in new):
        if item and item.lower() not in seen:
            merged.append(item)
            seen.add(item.lower())
    return merged[-limit:]


# --------------------------------------------------------------------------- creation


def create_story(theme: str, bp: WorldBlueprint, plan: PlotPlan, language: str = "auto") -> Story:
    """Validate the World Architect's and Plot Planner's output and build a fresh Story."""
    beats = beats_from_specs(plan.beats)
    if not beats:
        raise LLMError("The Plot Planner produced an empty outline.")
    beats[0].status = "active"

    protagonist = _character(bp.protagonist)
    seen = {protagonist.name.lower()}
    cast: list[Character] = []
    specs: dict[str, CharacterSpec] = {}
    for spec in bp.characters:
        name = spec.name.strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            cast.append(_character(spec))
            specs[name] = spec

    world = WorldBible(
        title=bp.title.strip(),
        logline=bp.logline.strip(),
        genre=bp.genre.strip(),
        tone=bp.tone.strip(),
        setting=bp.setting.strip(),
        world_rules=tuple(r.strip() for r in bp.world_rules if r.strip()),
        locations=tuple(Location(name=l.name.strip(), description=l.description.strip()) for l in bp.locations),
        themes=tuple(t.strip() for t in bp.themes if t.strip()),
        narrative_style=bp.narrative_style.strip(),
        language=language if language.lower() != "auto" else (bp.language.strip() or "English"),
    )

    init = bp.initial_state
    state = StoryState(
        turn=0,
        location=init.location,
        time=init.time,
        situation=init.situation,
        protagonist_condition=init.protagonist_condition,
        inventory=list(init.inventory),
        present_characters=[],
        characters=[
            CharacterState(name=c.name, status="not yet met", disposition="unknown", goal=c.motivation,
                           knowledge=_merge([], specs[c.name].knowledge, CharacterState.MAX_KNOWLEDGE))
            for c in cast
        ],
        open_threads=list(init.open_threads),
        tension=clamp(beats[0].tension_target, 1, 10),
        summary="",
    )
    assign_npc_ids(state.characters)

    story = Story(
        theme=theme.strip(),
        world=world,
        protagonist=protagonist,
        characters=cast,
        pacing=PacingPlan(target_turns=clamp(plan.target_turns, 4, 20), style=plan.pacing_style.strip()),
        outline=PlotOutline(beats=beats, central_conflict=plan.central_conflict.strip()),
        state=state,
        initial_state=state.model_copy(deep=True),
    )
    plot_graph.add_nodes(story, plan.next_nodes)
    plot_graph.settle(story, PlotReport())
    return story


# --------------------------------------------------------------------------- outline


def replace_future_beats(story: Story, plan: PlotPlan, reason: str) -> bool:
    """Swap every not-yet-completed beat for the Plot Planner's new ones. Completed beats are history."""
    outline = story.outline
    done = [b for b in outline.beats if b.status == "done"]
    old_current = outline.current_beat()
    next_id = max((int(b.id[1:]) for b in outline.beats if b.id[1:].isdigit()), default=0) + 1
    new = beats_from_specs(plan.beats, start_index=next_id)
    if not new:
        return False
    new[0].status = "active"
    if old_current and new[0].title.strip().lower() == old_current.title.strip().lower():
        new[0].turns_spent = old_current.turns_spent
    outline.beats = done + new
    if plan.central_conflict.strip():
        outline.central_conflict = plan.central_conflict.strip()
    outline.revision_log.append(f"Turn {story.state.turn}: {reason}")
    return True


def apply_replan(story: Story, plan: PlotPlan, reason: str, report: PlotReport | None = None) -> bool:
    """A Plot Planner re-plan: new future beats and new plot nodes ahead. History is never touched: completed
    beats, reached nodes, segments, key events and the event log stay exactly as committed."""
    changed = replace_future_beats(story, plan, reason)
    before = len(story.outline.graph.nodes), [n.status for n in story.outline.graph.nodes]
    plot_graph.refresh(story, plan.next_nodes, reason, report)
    if not plan.next_nodes:
        plot_graph.settle(story, report or PlotReport())  # a new current beat may need a node ahead
    return changed or before != (len(story.outline.graph.nodes), [n.status for n in story.outline.graph.nodes])


# --------------------------------------------------------------------------- scene commit


def _progress(story: Story, *, key_events: list[EventSpec], beat_completed: bool, choices: list[str],
              ending: bool, before: StoryState | None = None, nodes_reached: list[str] | None = None,
              plot: PlotReport | None = None) -> None:
    """Record key events and move the outline and the plot nodes forward. Called after the scene's state
    is applied; `before` is the state the scene started from."""
    beat = story.outline.current_beat()
    if beat is not None:
        beat.turns_spent += 1
    turn = story.state.turn
    story.events.extend(
        KeyEvent(turn=turn, description=e.description, significance=e.significance, consequences=e.consequences)
        for e in key_events
        if e.description.strip()
    )
    done = ""
    if ending:
        if beat is not None:
            beat.status = "done"
            done = beat.id
        story.status = "concluded"
        story.choices = []
    else:
        if beat_completed and beat is not None:
            beat.status = "done"
            done = beat.id
            story.outline.activate_next()
        story.choices = [ch for ch in choices if ch.strip()][:4]
    plot_graph.after_scene(story, before if before is not None else story.state, reached=nodes_reached or [],
                           beat_done=done, ending=ending, report=plot if plot is not None else PlotReport())


def propose_scene(story: Story, delta: ChronicleDelta, *, involved: list[str] | None = None) -> ValidationResult:
    """Turn the Chronicler's delta into events and validate them, without changing anything (stage 3 repair)."""
    proposed = delta_to_events(story.state, delta, protagonist_name=story.protagonist.name,
                               involved=involved or [])
    return validate_events(story.state, proposed, story.world)


def apply_scene(story: Story, delta: ChronicleDelta, result: ValidationResult, *, ending: bool,
                plot: PlotReport | None = None) -> ValidationReport:
    """Apply only the accepted events of a validated proposal, then record key events, beat progress and
    the plot nodes the scene reached (checked by plot_graph; `plot` collects what happened to the graph)."""
    before = story.state
    story.state = apply_events(story.state, result.accepted)
    story.event_log.extend(result.accepted)
    _progress(story, key_events=delta.new_key_events, beat_completed=delta.beat_completed,
              choices=delta.suggested_choices, ending=ending, before=before, nodes_reached=delta.nodes_reached,
              plot=plot)
    return ValidationReport(accepted=len(result.accepted), rejected=result.rejected)


def commit_scene(story: Story, delta: ChronicleDelta, *, ending: bool, involved: list[str] | None = None,
                 plot: PlotReport | None = None) -> ValidationReport:
    """Turn the Chronicler's delta into events, keep only those that pass validation, and apply them.

    Rejected events never touch the state; they are returned in the report so the turn can record them.
    """
    return apply_scene(story, delta, propose_scene(story, delta, involved=involved), ending=ending, plot=plot)


def apply_chronicle(story: Story, c: Chronicle, ending: bool) -> None:
    """Legacy adapter: apply a full-state Chronicle as a diff, through the same reducer.

    Anything the Chronicle leaves out stays as it was, instead of being wiped. The input is
    treated as trusted (not validated), as it was before; new code should use commit_scene.
    """
    events = chronicle_to_events(story.state, c, protagonist_name=story.protagonist.name)
    story.state = apply_events(story.state, events)
    story.event_log.extend(events)
    _progress(story, key_events=c.new_key_events, beat_completed=c.beat_completed,
              choices=c.suggested_choices, ending=ending)
