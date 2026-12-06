"""State reducer (deterministic, pure): apply_events(state, events) -> new state.

This is the only code that turns events into state. It never mutates its input,
fields that no event touches keep their values, and replaying the same ordered
events from the same starting state always gives the same result. It does not
judge whether an event is allowed; that is state_validator's job, and only
validated events reach the reducer during a turn.
"""

from __future__ import annotations

from typing import Iterable

from .models import (
    MAX_WORLD_LOG,
    PROTAGONIST_ID,
    WORLD_ID,
    CharacterState,
    DomainEvent,
    Relation,
    ScheduledEvent,
    StoryState,
    WorldRecord,
    npc_id,
)


def parse_schedule_source(source: str) -> tuple[str, int, str]:
    """world_event_scheduled carries "kind:depth:origin" in DomainEvent.source."""
    parts = (source.split(":") + ["", "", ""])[:3]
    kind = parts[0] or "npc_plan"
    try:
        depth = int(parts[1] or 0)
    except ValueError:
        depth = 0
    return kind, depth, parts[2] or "rule"


def attitude_for(score: int) -> str:
    """The default label for a relation score (used by the world simulation's rules)."""
    if score <= -50:
        return "hostile"
    if score < 0:
        return "cool"
    if score < 30:
        return "acquainted"
    if score < 60:
        return "friendly"
    return "close"


def _set_relation(c: CharacterState, other: str, attitude: str, score: int) -> None:
    score = max(-100, min(100, score))
    for r in c.relations:
        if _same(r.other, other):
            r.attitude, r.score = attitude, score
            return
    c.relations.append(Relation(other=other, attitude=attitude, score=score))
    del c.relations[: -CharacterState.MAX_RELATIONS]


def _same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def merge_unique(existing: list[str], new: list[str], limit: int) -> list[str]:
    """Append new items not already present (case-insensitive), keeping the most recent `limit`."""
    seen = {item.casefold() for item in existing}
    merged = list(existing)
    for item in (n.strip() for n in new):
        if item and item.casefold() not in seen:
            merged.append(item)
            seen.add(item.casefold())
    return merged[-limit:]


def _remove_one(items: list[str], item: str) -> bool:
    for i, held in enumerate(items):
        if _same(held, item):
            del items[i]
            return True
    return False


def _inventory_of(state: StoryState, owner: str) -> list[str] | None:
    if _same(owner, PROTAGONIST_ID):
        return state.inventory
    if _same(owner, WORLD_ID):
        return None
    character = state.find_character(owner)
    return character.inventory if character else None


def apply_event(state: StoryState, e: DomainEvent) -> None:
    """Apply one event to `state` in place. Use apply_events for the pure version."""
    t = e.type
    if t == "character_introduced":
        if state.find_character(e.target_id) is None:
            state.characters.append(CharacterState(name=e.target_id.strip(), status=e.value or "newly met",
                                                   disposition="unknown",
                                                   id=npc_id(e.target_id, {c.id for c in state.characters})))
    elif t == "character_entered":
        if not any(_same(p, e.target_id) for p in state.present_characters):
            state.present_characters.append(e.target_id.strip())
    elif t == "character_left":
        state.present_characters = [p for p in state.present_characters if not _same(p, e.target_id)]
    elif t == "location_changed":
        state.location = e.value
    elif t == "time_advanced":
        state.clock_minutes += max(0, e.amount)
        if e.value:
            state.time = e.value
    elif t == "item_transferred":
        source = _inventory_of(state, e.actor_id)
        if source is not None:
            _remove_one(source, e.item_id)
        target = _inventory_of(state, e.target_id)
        if target is not None:
            target.append(e.item_id.strip())
    elif t == "character_status_set":
        c = state.find_character(e.target_id)
        if c:
            c.status = e.value
    elif t == "disposition_set":
        c = state.find_character(e.target_id)
        if c:
            c.disposition = e.value
    elif t == "character_died":
        c = state.find_character(e.target_id)
        if c:
            c.alive = False
            c.status = e.value or "dead"
    elif t == "character_revived":
        c = state.find_character(e.target_id)
        if c:
            c.alive = True
            c.status = e.value or "alive again"
    elif t == "knowledge_gained":
        c = state.find_character(e.target_id)
        if c:
            c.knowledge = merge_unique(c.knowledge, [e.value], CharacterState.MAX_KNOWLEDGE)
    elif t == "memory_recorded":
        c = state.find_character(e.target_id)
        if c:
            c.memories = merge_unique(c.memories, [e.value], CharacterState.MAX_MEMORIES)
    elif t == "thread_opened":
        state.open_threads = merge_unique(state.open_threads, [e.value], 1_000)
    elif t == "thread_resolved":
        state.open_threads = [th for th in state.open_threads if not _same(th, e.value)]
    elif t == "situation_set":
        state.situation = e.value
    elif t == "protagonist_condition_set":
        state.protagonist_condition = e.value
    elif t == "tension_set":
        state.tension = max(1, min(10, e.amount))
    elif t == "summary_set":
        state.summary = e.value
    elif t == "turn_advanced":
        state.turn = e.amount
    # ------------------------------------------------------------------ stage 4: the world behind the scenes
    elif t == "relationship_set":
        c = state.find_character(e.actor_id)
        if c:
            other = state.find_character(e.target_id)
            _set_relation(c, other.name if other is not None else e.target_id.strip(), e.value, e.amount)
    elif t in ("mood_set", "plan_set", "goal_set", "npc_moved"):
        c = state.find_character(e.target_id)
        if c:
            setattr(c, {"mood_set": "mood", "plan_set": "plan", "goal_set": "goal", "npc_moved": "location"}[t],
                    e.value.strip())
    elif t == "world_event_scheduled":
        kind, depth, origin = parse_schedule_source(e.source)
        state.scheduled.append(ScheduledEvent(id=e.item_id, due_minute=e.amount, kind=kind, actor=e.actor_id,  # type: ignore[arg-type]
                                              location=e.target_id, description=e.value, depth=depth,
                                              origin=origin, created_turn=state.turn))  # type: ignore[arg-type]
        state.schedule_seq += 1
    elif t == "world_event_cancelled":
        state.scheduled = [s for s in state.scheduled if s.id != e.item_id]
    elif t == "world_event_fired":
        due = state.find_scheduled(e.item_id)
        if due is not None:
            state.scheduled = [s for s in state.scheduled if s.id != e.item_id]
            state.world_log.append(WorldRecord(id=due.id, event_id=e.event_id, turn=state.turn,
                                               minute=state.clock_minutes, kind=due.kind, actor=due.actor,
                                               location=due.location, description=due.description))
            del state.world_log[: -MAX_WORLD_LOG]
    elif t == "event_discovered":
        record = state.find_record(e.item_id)
        if record is not None:
            record.discovered = True
            record.discovered_turn = state.turn
    else:  # pragma: no cover - EventType is a closed Literal, so this is unreachable
        raise ValueError(f"Unknown event type: {t}")


def apply_events(state: StoryState, events: Iterable[DomainEvent]) -> StoryState:
    """Return a new state with `events` applied in order. The input state is not modified."""
    new = state.model_copy(deep=True)
    for event in events:
        apply_event(new, event)
    return new


def replay(initial: StoryState, events: Iterable[DomainEvent]) -> StoryState:
    """Rebuild a story's state from its initial state and event log."""
    return apply_events(initial, events)
