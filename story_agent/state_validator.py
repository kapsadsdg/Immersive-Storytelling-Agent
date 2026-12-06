"""State validator (deterministic): decides which proposed events may change the state.

Events are checked one at a time, in order, against a working copy of the state,
so an item picked up earlier in a batch can be handed on later in the same batch.
An event that breaks a rule is rejected with a reason and never reaches the state.

Rules (structural, checkable without a model):
  * entities: characters must exist, or be introduced by a character_introduced event;
  * items: the giver must hold the item; an item known to be held by someone else
    cannot be handed over by a third party; the dead cannot receive;
  * life and death: the dead cannot act, learn, remember or join a scene; revival is
    allowed only if a world rule explicitly mentions it;
  * time: in-story time only moves forward;
  * knowledge: every new fact needs a legal source (witnessed or discovered while
    present, or told by someone present);
  * threads: only open threads can be resolved;
  * history: the turn counter only advances by one, so committed turns cannot be rewritten.
  * the world behind the scenes (stage 4): offscreen events are limited to NPC moves, moods, plans,
    goals, relationships and world-event scheduling; they never involve the protagonist (NPCs cannot
    act for or on the player); scheduled events must be unique, not due in the past, within the
    pending limit and the chain-depth limit, and not duplicate a pending one; at most
    MAX_FIRED_PER_TURN fire per batch, only when due, and never for the dead or for someone who is in
    the player's scene; an NPC in the player's scene cannot move offscreen.

What it cannot check: whether free text (a location, a fact) obeys the meaning of a
world rule. That remains the Narrative Critic's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .models import (
    MAX_CHAIN_DEPTH,
    MAX_FIRED_PER_TURN,
    MAX_PENDING_WORLD_EVENTS,
    PROTAGONIST_ID,
    WORLD_EVENT_KINDS,
    WORLD_ID,
    DomainEvent,
    RejectedEvent,
    StoryState,
    WorldBible,
)
from .state_reducer import apply_event, parse_schedule_source

MAX_NEW_CHARACTERS_PER_BATCH = 3
MAX_MINUTES_PER_SCENE = 60 * 24 * 365 * 10  # ten in-story years
# What may happen behind the scenes. Everything else needs the player's scene.
OFFSCREEN_TYPES = frozenset({"relationship_set", "mood_set", "plan_set", "goal_set", "npc_moved",
                             "world_event_scheduled", "world_event_cancelled", "world_event_fired"})
_OFFSCREEN_ONLY = frozenset({"world_event_scheduled", "world_event_cancelled", "world_event_fired"})
_REVIVAL_WORDS = ("resurrect", "revive", "reviv", "raise the dead", "return from death", "back from the dead",
                  "undead", "reborn", "necroman", "rise again")


@dataclass
class ValidationResult:
    accepted: list[DomainEvent] = field(default_factory=list)
    rejected: list[RejectedEvent] = field(default_factory=list)


def _same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def describe(e: DomainEvent) -> str:
    """A short, text-light description of an event for logs and the validation report."""
    parts = [e.type]
    if e.actor_id:
        parts.append(f"from={e.actor_id}")
    if e.target_id:
        parts.append(f"to={e.target_id}")
    if e.item_id:
        parts.append(f"item={e.item_id}")
    if e.type in ("time_advanced", "tension_set", "turn_advanced"):
        parts.append(f"amount={e.amount}")
    return " ".join(parts)


class _Checker:
    def __init__(self, state: StoryState, world: WorldBible | None):
        self.state = state.model_copy(deep=True)
        self.world = world
        self.introduced = 0
        self.fired = 0

    # ------------------------------------------------------------------ helpers

    def is_protagonist(self, name: str) -> bool:
        return _same(name, PROTAGONIST_ID)

    def exists(self, name: str) -> bool:
        return self.is_protagonist(name) or self.state.find_character(name) is not None

    def alive(self, name: str) -> bool:
        if self.is_protagonist(name):
            return True
        c = self.state.find_character(name)
        return bool(c and c.alive)

    def present(self, name: str) -> bool:
        return self.is_protagonist(name) or any(_same(p, name) for p in self.state.present_characters)

    def holder_of(self, item: str) -> str | None:
        if any(_same(i, item) for i in self.state.inventory):
            return PROTAGONIST_ID
        for c in self.state.characters:
            if any(_same(i, item) for i in c.inventory):
                return c.name
        return None

    def holds(self, owner: str, item: str) -> bool:
        if self.is_protagonist(owner):
            return any(_same(i, item) for i in self.state.inventory)
        c = self.state.find_character(owner)
        return bool(c and any(_same(i, item) for i in c.inventory))

    def revival_allowed(self) -> bool:
        rules = " ".join(self.world.world_rules).casefold() if self.world else ""
        return any(word in rules for word in _REVIVAL_WORDS)

    def need_npc(self, name: str) -> str:
        if not name.strip():
            return "no character named"
        if self.is_protagonist(name):
            return "the protagonist is not tracked as a character"
        if self.state.find_character(name) is None:
            return f"unknown character '{name}'"
        return ""

    # ------------------------------------------------------------------ rules

    def check(self, e: DomainEvent) -> str:
        """Return an empty string if the event is allowed, otherwise the reason it is not."""
        t = e.type
        if e.visibility == "offscreen":
            if t not in OFFSCREEN_TYPES:
                return f"'{t}' cannot happen behind the scenes; it needs the player's scene"
            if self.is_protagonist(e.actor_id) or self.is_protagonist(e.target_id):
                return "events behind the scenes cannot act for or on the protagonist"
        elif t in _OFFSCREEN_ONLY:
            return f"'{t}' is a behind-the-scenes event"
        if t in ("relationship_set", "mood_set", "plan_set", "goal_set", "npc_moved", "world_event_scheduled",
                 "world_event_cancelled", "world_event_fired", "event_discovered"):
            return self.check_world(e)
        if t == "character_introduced":
            name = e.target_id.strip()
            if not name or len(name) > 60:
                return "a new character needs a name of at most 60 characters"
            if self.exists(name):
                return f"'{name}' already exists"
            if self.introduced >= MAX_NEW_CHARACTERS_PER_BATCH:
                return f"at most {MAX_NEW_CHARACTERS_PER_BATCH} new characters per scene"
            return ""
        if t == "character_entered":
            return self.need_npc(e.target_id) or ("" if self.alive(e.target_id) else "the dead cannot join a scene")
        if t == "character_left":
            return self.need_npc(e.target_id)
        if t == "location_changed":
            return "" if 0 < len(e.value.strip()) <= 200 else "a location must be 1-200 characters"
        if t == "time_advanced":
            if e.amount < 0:
                return "in-story time cannot move backwards"
            if e.amount > MAX_MINUTES_PER_SCENE:
                return "a single scene cannot span more than ten years"
            return ""
        if t == "item_transferred":
            return self.check_item(e)
        if t in ("character_status_set", "character_died", "character_revived", "disposition_set",
                 "knowledge_gained", "memory_recorded"):
            missing = self.need_npc(e.target_id)
            if missing:
                return missing
            if t == "character_status_set":
                return "" if e.value.strip() else "a status cannot be empty"
            if t == "character_died":
                return "" if self.alive(e.target_id) else f"'{e.target_id}' is already dead"
            if t == "character_revived":
                if self.alive(e.target_id):
                    return f"'{e.target_id}' is not dead"
                return "" if self.revival_allowed() else "no world rule allows the dead to return"
            if not self.alive(e.target_id):
                return f"'{e.target_id}' is dead and cannot change, learn or remember"
            if t == "disposition_set":
                return "" if e.value.strip() else "a disposition cannot be empty"
            if t == "memory_recorded":
                if not e.value.strip():
                    return "a memory cannot be empty"
                return "" if self.present(e.target_id) else f"'{e.target_id}' was not in the scene to remember it"
            return self.check_knowledge(e)
        if t == "thread_opened":
            if not e.value.strip():
                return "a thread cannot be empty"
            return "" if not any(_same(x, e.value) for x in self.state.open_threads) else "this thread is already open"
        if t == "thread_resolved":
            return "" if any(_same(x, e.value) for x in self.state.open_threads) else "no such open thread"
        if t in ("situation_set", "protagonist_condition_set", "summary_set"):
            return "" if e.value.strip() else f"{t} needs a value"
        if t == "tension_set":
            return ""
        if t == "turn_advanced":
            return "" if e.amount == self.state.turn + 1 else "the turn counter can only advance by one"
        return f"unknown event type '{t}'"

    def check_item(self, e: DomainEvent) -> str:
        item, giver, taker = e.item_id.strip(), e.actor_id.strip(), e.target_id.strip()
        if not item:
            return "an item transfer needs an item"
        giver_is_world, taker_is_world = _same(giver, WORLD_ID), _same(taker, WORLD_ID)
        if giver_is_world and taker_is_world:
            return "an item cannot move from the world to the world"
        if _same(giver, taker):
            return "an item cannot be given to its own holder"
        if not giver_is_world and not self.exists(giver):
            return f"unknown giver '{giver}'"
        if not taker_is_world and not self.exists(taker):
            return f"unknown receiver '{taker}'"
        if not taker_is_world and not self.alive(taker):
            return f"'{taker}' is dead and cannot receive items"
        if giver_is_world:
            return ""
        if self.holds(giver, item):
            return ""
        if self.is_protagonist(giver):
            return f"the protagonist does not hold '{item}'"
        holder = self.holder_of(item)
        if holder is not None:
            return f"'{item}' is held by {holder}, not {giver}"
        return ""  # an NPC handing over an item nobody is known to hold: their possession was untracked

    def check_world(self, e: DomainEvent) -> str:
        t = e.type
        if t == "relationship_set":
            if self.is_protagonist(e.actor_id):
                return "only the player decides how the protagonist feels"
            missing = self.need_npc(e.actor_id)
            if missing:
                return missing
            if not self.alive(e.actor_id):
                return f"'{e.actor_id}' is dead and cannot change"
            if not self.exists(e.target_id):
                return f"unknown character '{e.target_id}'"
            if _same(e.actor_id, e.target_id) or (self.state.find_character(e.target_id) is
                                                   self.state.find_character(e.actor_id)):
                return "a relationship needs two different characters"
            return "" if 0 < len(e.value.strip()) <= 60 else "an attitude must be 1-60 characters"
        if t in ("mood_set", "plan_set", "goal_set", "npc_moved"):
            missing = self.need_npc(e.target_id)
            if missing:
                return missing
            if not self.alive(e.target_id):
                return f"'{e.target_id}' is dead and cannot change, plan or move"
            if t == "mood_set":
                return "" if 0 < len(e.value.strip()) <= 60 else "a mood must be 1-60 characters"
            if t == "npc_moved":
                if not 0 < len(e.value.strip()) <= 200:
                    return "a location must be 1-200 characters"
                if any(_same(p, self.state.find_character(e.target_id).name) for p in self.state.present_characters):
                    return f"'{e.target_id}' is in the player's scene and cannot be elsewhere"
                return ""
            return "" if len(e.value) <= 300 else "a plan or goal must be at most 300 characters"
        if t == "world_event_scheduled":
            sid = e.item_id.strip()
            kind, depth, origin = parse_schedule_source(e.source)
            if not sid:
                return "a scheduled event needs an id"
            if self.state.find_scheduled(sid) or self.state.find_record(sid):
                return f"'{sid}' is already used"
            if kind not in WORLD_EVENT_KINDS or origin not in ("rule", "model"):
                return f"unknown world event kind '{e.source}'"
            if depth < 0 or depth > MAX_CHAIN_DEPTH:
                return f"chained events may only go {MAX_CHAIN_DEPTH} levels deep"
            if e.amount < self.state.clock_minutes:
                return "a world event cannot be scheduled in the past"
            if len(self.state.scheduled) >= MAX_PENDING_WORLD_EVENTS:
                return f"at most {MAX_PENDING_WORLD_EVENTS} world events may be pending"
            if not 0 < len(e.value.strip()) <= 300:
                return "a world event needs a description of 1-300 characters"
            if e.actor_id:
                missing = self.need_npc(e.actor_id)
                if missing:
                    return missing
                if not self.alive(e.actor_id):
                    return f"'{e.actor_id}' is dead and cannot act"
            for s in self.state.scheduled:
                if (s.kind, s.actor.casefold(), s.location.casefold(), s.description.casefold()) == (
                        kind, e.actor_id.casefold(), e.target_id.casefold(), e.value.casefold()):
                    return f"the same event is already pending as {s.id}"
            return ""
        if t == "world_event_cancelled":
            return "" if self.state.find_scheduled(e.item_id) else f"no pending world event '{e.item_id}'"
        if t == "world_event_fired":
            due = self.state.find_scheduled(e.item_id)
            if due is None:
                return f"no pending world event '{e.item_id}'"
            if due.due_minute > self.state.clock_minutes:
                return "a world event cannot happen before it is due"
            if self.fired >= MAX_FIRED_PER_TURN:
                return f"at most {MAX_FIRED_PER_TURN} world events per turn"
            if due.actor:
                if not self.alive(due.actor):
                    return f"'{due.actor}' is dead and cannot act"
                actor = self.state.find_character(due.actor)
                if actor and any(_same(p, actor.name) for p in self.state.present_characters):
                    return f"'{due.actor}' is in the player's scene"
            return ""
        # event_discovered
        record = self.state.find_record(e.item_id)
        if record is None:
            return f"no offscreen event '{e.item_id}'"
        return "" if not record.discovered else "this event is already known to the player"

    def check_knowledge(self, e: DomainEvent) -> str:
        if not e.value.strip():
            return "a fact cannot be empty"
        source = e.source.strip()
        if source in ("witnessed", "discovered"):
            return "" if self.present(e.target_id) else f"'{e.target_id}' was not present to learn this"
        if source.startswith("told:"):
            teller = source[len("told:"):].strip()
            if not self.exists(teller):
                return f"unknown teller '{teller}'"
            if not self.alive(teller):
                return f"'{teller}' is dead and cannot tell anyone anything"
            if not (self.present(teller) and self.present(e.target_id)):
                return "teller and listener must both be in the scene"
            return ""
        return "knowledge needs a source: witnessed, discovered or told by someone"


class Validator:
    """Validates batches of proposed events against one running copy of the state.

    The world simulation offers events in phases (each phase reads the result of the last), and the
    per-batch limits (new characters, fired world events) hold across all of them."""

    def __init__(self, state: StoryState, world: WorldBible | None = None):
        self._checker = _Checker(state, world)

    @property
    def state(self) -> StoryState:
        """The state with every accepted event so far applied (read-only use: decisions, not commits)."""
        return self._checker.state

    def offer(self, events: Iterable[DomainEvent]) -> ValidationResult:
        checker = self._checker
        result = ValidationResult()
        for e in events:
            reason = checker.check(e)
            if reason:
                result.rejected.append(RejectedEvent(type=e.type, reason=reason, summary=describe(e)))
                continue
            if e.type == "character_introduced":
                checker.introduced += 1
            elif e.type == "world_event_fired":
                checker.fired += 1
            apply_event(checker.state, e)
            result.accepted.append(e)
        return result


def validate_events(state: StoryState, events: Iterable[DomainEvent], world: WorldBible | None = None
                    ) -> ValidationResult:
    """Split proposed events into accepted and rejected, checking each against the state so far."""
    return Validator(state, world).offer(events)
