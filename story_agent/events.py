"""Event builder (deterministic): turns the Chronicler's output into ordered DomainEvents.

* delta_to_events     - from a ChronicleDelta (schema 2, what the Chronicler returns now)
* chronicle_to_events - from a legacy full-state Chronicle (schema 1), by diffing it against
                        the current state, so the old interface keeps working through the
                        same reducer instead of overwriting the state wholesale.

The order is fixed so that later events can rely on earlier ones: characters are
introduced and enter before they act, items move before anyone talks about them,
and people leave last.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from .models import PROTAGONIST_ID, WORLD_ID, DomainEvent, StoryState
from .schemas import Chronicle, ChronicleDelta


def _same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


class EventFactory:
    """Numbers events within one turn: evt_<turn>_<seq>, all tied to turn_<turn> and scene_<turn>."""

    def __init__(self, turn: int, protagonist_name: str = "", seq: int = 0):
        self.turn = turn
        self.seq = seq  # events already numbered in this turn (the world simulation continues after the scene)
        self.protagonist_name = protagonist_name
        self.events: list[DomainEvent] = []

    @property
    def scene_id(self) -> str:
        return f"scene_{self.turn:03d}"

    def entity(self, name: str) -> str:
        """Map the names a model might use for the protagonist or the world onto the fixed entity ids."""
        name = name.strip()
        if _same(name, PROTAGONIST_ID) or _same(name, "you") or (self.protagonist_name and _same(name, self.protagonist_name)):
            return PROTAGONIST_ID
        if _same(name, WORLD_ID) or _same(name, "nowhere") or _same(name, "nobody"):
            return WORLD_ID
        return name

    def add(self, type_: str, **fields) -> None:
        self.seq += 1
        self.events.append(DomainEvent(event_id=f"evt_{self.turn:03d}_{self.seq:03d}", turn_id=f"turn_{self.turn:03d}",
                                       type=type_, evidence_segment_id=self.scene_id, **fields))


def delta_to_events(state: StoryState, delta: ChronicleDelta, *, protagonist_name: str = "",
                    involved: Iterable[str] = ()) -> list[DomainEvent]:
    """Events for one scene. `involved` are characters the Scene Director put in the scene."""
    f = EventFactory(state.turn + 1, protagonist_name)

    for nc in delta.new_characters:
        f.add("character_introduced", target_id=nc.name.strip(), value=nc.status.strip())

    entering: list[str] = []
    for name in list(involved) + list(delta.characters_entered):
        if f.entity(name) != PROTAGONIST_ID and not any(_same(name, n) for n in entering) \
                and not any(_same(name, p) for p in state.present_characters):
            entering.append(name.strip())
    for name in entering:
        f.add("character_entered", target_id=name)

    if delta.location.strip() and not _same(delta.location, state.location):
        f.add("location_changed", value=delta.location.strip())
    if delta.minutes_passed or (delta.time_label.strip() and not _same(delta.time_label, state.time)):
        f.add("time_advanced", amount=delta.minutes_passed, value=delta.time_label.strip())

    for move in delta.item_moves:
        f.add("item_transferred", actor_id=f.entity(move.from_owner), target_id=f.entity(move.to_owner),
              item_id=move.item.strip())

    for ch in delta.character_changes:
        if f.entity(ch.name) == PROTAGONIST_ID:
            continue
        if ch.status.strip():
            f.add("character_status_set", target_id=ch.name.strip(), value=ch.status.strip())
        if ch.disposition.strip():
            f.add("disposition_set", target_id=ch.name.strip(), value=ch.disposition.strip())
    for k in delta.knowledge_gained:
        source = f"told:{f.entity(k.told_by)}" if k.source == "told" else k.source
        f.add("knowledge_gained", target_id=k.character.strip(), value=k.fact.strip(), source=source)
    for ch in delta.character_changes:
        if f.entity(ch.name) != PROTAGONIST_ID and ch.memory.strip():
            f.add("memory_recorded", target_id=ch.name.strip(), value=ch.memory.strip())
    # Death and revival come after what the character learned and remembered in the scene.
    for ch in delta.character_changes:
        if f.entity(ch.name) == PROTAGONIST_ID:
            continue
        if ch.died:
            f.add("character_died", target_id=ch.name.strip())
        if ch.revived:
            f.add("character_revived", target_id=ch.name.strip())

    for thread in delta.threads_opened:
        f.add("thread_opened", value=thread.strip())
    for thread in delta.threads_resolved:
        f.add("thread_resolved", value=thread.strip())

    if delta.situation.strip():
        f.add("situation_set", value=delta.situation.strip())
    if delta.protagonist_condition.strip():
        f.add("protagonist_condition_set", value=delta.protagonist_condition.strip())
    f.add("tension_set", amount=delta.tension)
    if delta.summary.strip():
        f.add("summary_set", value=delta.summary.strip())

    for name in delta.characters_left:
        if f.entity(name) != PROTAGONIST_ID:
            f.add("character_left", target_id=name.strip())
    f.add("turn_advanced", amount=f.turn)
    return f.events


def chronicle_to_events(state: StoryState, c: Chronicle, *, protagonist_name: str = "") -> list[DomainEvent]:
    """Diff a legacy full-state Chronicle against the current state. Anything it leaves out stays unchanged."""
    f = EventFactory(state.turn + 1, protagonist_name)

    for upd in c.character_updates:
        name = upd.name.strip()
        if name and f.entity(name) != PROTAGONIST_ID and state.find_character(name) is None \
                and not any(e.type == "character_introduced" and _same(e.target_id, name) for e in f.events):
            f.add("character_introduced", target_id=name, value=upd.status)

    present_now = [p for p in c.present_characters if p.strip() and f.entity(p) != PROTAGONIST_ID]
    for p in present_now:
        if not any(_same(p, q) for q in state.present_characters):
            f.add("character_entered", target_id=p.strip())

    if c.location.strip() and not _same(c.location, state.location):
        f.add("location_changed", value=c.location.strip())
    if c.time.strip() and not _same(c.time, state.time):
        f.add("time_advanced", amount=0, value=c.time.strip())

    old_inv = Counter(i.strip().casefold() for i in state.inventory if i.strip())
    new_inv = Counter(i.strip().casefold() for i in c.inventory if i.strip())
    spelling = {i.strip().casefold(): i.strip() for i in list(state.inventory) + list(c.inventory)}
    for key, n in (old_inv - new_inv).items():
        for _ in range(n):
            f.add("item_transferred", actor_id=PROTAGONIST_ID, target_id=WORLD_ID, item_id=spelling[key])
    for key, n in (new_inv - old_inv).items():
        for _ in range(n):
            f.add("item_transferred", actor_id=WORLD_ID, target_id=PROTAGONIST_ID, item_id=spelling[key])

    for upd in c.character_updates:
        name = upd.name.strip()
        if not name or f.entity(name) == PROTAGONIST_ID:
            continue
        old = state.find_character(name)
        if upd.status.strip() and (old is None or old.status != upd.status):
            f.add("character_status_set", target_id=name, value=upd.status.strip())
        if upd.disposition.strip() and (old is None or old.disposition != upd.disposition):
            f.add("disposition_set", target_id=name, value=upd.disposition.strip())
        for fact in upd.learned:
            if fact.strip():
                f.add("knowledge_gained", target_id=name, value=fact.strip(), source="legacy")
        if upd.memory.strip():
            f.add("memory_recorded", target_id=name, value=upd.memory.strip())

    for thread in c.open_threads:
        if thread.strip() and not any(_same(thread, t) for t in state.open_threads):
            f.add("thread_opened", value=thread.strip())
    for thread in state.open_threads:
        if not any(_same(thread, t) for t in c.open_threads):
            f.add("thread_resolved", value=thread)

    if c.situation.strip() and c.situation != state.situation:
        f.add("situation_set", value=c.situation.strip())
    if c.protagonist_condition.strip() and c.protagonist_condition != state.protagonist_condition:
        f.add("protagonist_condition_set", value=c.protagonist_condition.strip())
    f.add("tension_set", amount=c.tension)
    if c.summary.strip():
        f.add("summary_set", value=c.summary.strip())

    for p in state.present_characters:
        if not any(_same(p, q) for q in present_now):
            f.add("character_left", target_id=p)
    f.add("turn_advanced", amount=f.turn)
    return f.events
