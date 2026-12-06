"""World simulation (roadmap stage 4): the world moves on behind the player's scenes. Deterministic.

After each committed scene the engine calls simulate(story). It proposes offscreen events, the
validator checks them against the running state, and the reducer applies the accepted ones. Nothing
here writes the state directly, calls a model or reads the real-time clock.

The world clock is StoryState.clock_minutes. Only time_advanced events from the player's scenes move it,
so the world advances exactly as far as the story's own time does; a turn that does not advance time
(a clarifying question) does not run the simulation at all.

One step, in this order (the explicit priority for conflicts):
  1. the player's scene has already been applied: it always wins. Characters in it are busy;
  2. sync: characters who left the player's scene stay where the scene was;
  3. due events fire in order of due minute, then chain depth (causes before consequences), then id;
     at most MAX_FIRED_PER_TURN per turn, one own action per character (chained consequences excepted);
     events of the dead are cancelled, events of characters in the player's scene are cancelled;
  4. an optional Character Agent plan (model proposal, already chosen by the engine) is executed;
  5. routines: characters with a goal and nothing pending get a rule-based next step;
  6. moods follow the story's tension;
  7. discovery: offscreen events at the player's location within the last few turns become visible.

Chained events: an NPC arriving where other NPCs are triggers a meeting (depth + 1, at most
MAX_CHAIN_DEPTH). A meeting changes how they regard each other. Nobody learns anyone's secret from it:
knowledge only spreads through validated knowledge events in the player's scenes.

Rules never act for the protagonist (the validator also refuses any offscreen event that involves them).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

from .events import EventFactory
from .models import (
    MAX_CHAIN_DEPTH,
    MAX_FIRED_PER_TURN,
    MAX_PENDING_WORLD_EVENTS,
    CharacterState,
    DomainEvent,
    RejectedEvent,
    ScheduledEvent,
    Story,
    StoryState,
    WorldReport,
)
from .scheduler import secret_exposure
from .schemas import NPCPlanProposal
from .state_reducer import apply_events, attitude_for
from .state_validator import Validator

MAX_NEW_ROUTINES_PER_TURN = 3
ROUTINE_MINUTES = (60, 240)  # a routine step happens this many in-story minutes after it is planned
PLAN_MINUTES = (15, 720)  # a model plan's delay is clamped to this range
MEETING_STEP = 10  # how much a meeting warms two characters to each other
DISCOVERY_TURNS = 5  # offscreen events older than this are not "discovered" by walking past later
HIGH_TENSION, LOW_TENSION = 7, 3


def _same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def _stable(*parts: object) -> int:
    """A deterministic number from the given parts (Python's hash() is salted per process)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


@dataclass(frozen=True)
class WorldClock:
    """The in-story clock: minutes since the story began. It never runs on its own."""

    minutes: int

    @property
    def day(self) -> int:
        return self.minutes // (24 * 60) + 1

    def label(self) -> str:
        hours, mins = divmod(self.minutes % (24 * 60), 60)
        return f"day {self.day}, +{hours:02d}:{mins:02d}"


def present(state: StoryState, name: str) -> bool:
    return any(_same(p, name) for p in state.present_characters)


def whereabouts(state: StoryState, c: CharacterState) -> str:
    """Where a character is: with the protagonist if in the scene, else their last known location."""
    return state.location if present(state, c.name) else c.location


def known_places(story: Story, state: StoryState | None = None) -> list[str]:
    """Places characters may go: the world's named locations, plus where the protagonist is now."""
    state = state or story.state
    places = [loc.name for loc in story.world.locations if loc.name.strip()]
    if state.location.strip() and not any(_same(state.location, p) for p in places):
        places.append(state.location.strip())
    return places


class _Step:
    """Collects one simulation step: numbered events, phase-by-phase validation, the report."""

    def __init__(self, story: Story):
        self.story = story
        turn_id = f"turn_{story.state.turn:03d}"
        already = sum(1 for e in story.event_log if e.turn_id == turn_id)
        self.factory = EventFactory(story.state.turn, story.protagonist.name, seq=already)
        self.validator = Validator(story.state, story.world)
        self.accepted: list[DomainEvent] = []
        self.report = WorldReport()
        self.acted: set[str] = set()  # characters who used their own action this turn

    @property
    def state(self) -> StoryState:
        return self.validator.state

    def offer(self, *events: tuple[str, dict]) -> list[DomainEvent]:
        """Number, validate and keep a group of events. Returns the accepted ones."""
        start = len(self.factory.events)
        for type_, fields in events:
            self.factory.add(type_, **{"visibility": "offscreen", **fields})
        result = self.validator.offer(self.factory.events[start:])
        self.accepted += result.accepted
        self.report.rejected += result.rejected
        return result.accepted

    def next_id(self) -> str:
        return f"sch_{self.state.schedule_seq + 1}"

    def schedule(self, *, kind: str, actor: str, location: str, description: str, due: int, depth: int,
                 origin: str) -> str:
        sid = self.next_id()
        ok = self.offer(("world_event_scheduled", dict(item_id=sid, actor_id=actor, target_id=location,
                                                        value=description, amount=due,
                                                        source=f"{kind}:{depth}:{origin}")))
        if ok:
            self.report.scheduled.append(sid)
            return sid
        return ""


def simulate(story: Story, *, proposals: list[NPCPlanProposal] | tuple = ()) -> WorldReport:
    """Run one world step on `story` (the turn's working copy) and return what happened.

    `proposals` are Character Agent plans the engine asked for this turn (usually none)."""
    step = _Step(story)
    _sync_departures(step)
    _fire_due(step)
    for proposal in proposals:
        execute_plan(step, proposal)
    _routines(step)
    _moods(step)
    _discover(step)
    story.state = apply_events(story.state, step.accepted)
    story.event_log.extend(step.accepted)
    step.report.events = len(step.accepted)
    return step.report


# --------------------------------------------------------------------------- phases


def _sync_departures(step: _Step) -> None:
    """Characters who left the player's scene this turn stay where the scene was."""
    turn_id = f"turn_{step.story.state.turn:03d}"
    left = [e.target_id for e in step.story.event_log if e.turn_id == turn_id and e.type == "character_left"]
    for name in dict.fromkeys(left):
        c = step.state.find_character(name)
        if c and c.alive and not present(step.state, c.name) and not _same(c.location, step.state.location):
            step.offer(("npc_moved", dict(target_id=c.name, value=step.state.location)))


def _due_order(s: ScheduledEvent) -> tuple:
    return s.due_minute, s.depth, int(s.id.split("_")[-1]) if s.id.split("_")[-1].isdigit() else 0


def _fire_due(step: _Step) -> None:
    fired = 0
    seen: set[str] = set()
    while fired < MAX_FIRED_PER_TURN:
        due = sorted((s for s in step.state.scheduled
                      if s.due_minute <= step.state.clock_minutes and s.id not in seen), key=_due_order)
        if not due:
            break
        ev = due[0]
        seen.add(ev.id)
        actor = step.state.find_character(ev.actor) if ev.actor else None
        if actor is not None and not actor.alive:
            if step.offer(("world_event_cancelled", dict(item_id=ev.id, actor_id=ev.actor, value="dead"))):
                step.report.cancelled.append(ev.id)
            continue
        if actor is not None and present(step.state, actor.name):
            # The player's scene has priority: someone who is with the protagonist cannot be elsewhere.
            if step.offer(("world_event_cancelled", dict(item_id=ev.id, actor_id=ev.actor, value="busy"))):
                step.report.cancelled.append(ev.id)
            continue
        if actor is not None and ev.depth == 0 and actor.name.casefold() in step.acted:
            step.report.deferred.append(ev.id)  # one own action per character per turn; it stays pending
            continue
        if not step.offer(("world_event_fired", dict(item_id=ev.id, actor_id=ev.actor, value=ev.description))):
            continue
        fired += 1
        step.report.fired.append(ev.id)
        if actor is not None and ev.depth == 0:
            step.acted.add(actor.name.casefold())
        _effects(step, ev)
    pending_due = [s.id for s in step.state.scheduled if s.due_minute <= step.state.clock_minutes
                   and s.id not in step.report.deferred]
    step.report.deferred += pending_due  # over the per-turn limit: they fire on a later turn


def _effects(step: _Step, ev: ScheduledEvent) -> None:
    """What a fired event changes, and the events it triggers."""
    if ev.kind == "npc_plan" and ev.actor:
        actor = step.state.find_character(ev.actor)
        if actor is None:
            return
        if ev.location and not _same(actor.location, ev.location):
            step.offer(("npc_moved", dict(target_id=actor.name, value=ev.location)))
        if actor.plan:
            step.offer(("plan_set", dict(target_id=actor.name, value="")))  # this step of the plan is done
        others = [c for c in step.state.characters if c.alive and c is not actor and not present(step.state, c.name)
                  and ev.location and _same(c.location, ev.location)]
        if others and ev.depth + 1 <= MAX_CHAIN_DEPTH:
            names = " and ".join([actor.name] + [c.name for c in others[:2]])
            step.schedule(kind="meeting", actor=actor.name, location=ev.location, due=step.state.clock_minutes,
                          description=f"{names} meet at {ev.location}.", depth=ev.depth + 1, origin="rule")
    elif ev.kind == "meeting" and ev.actor:
        actor = step.state.find_character(ev.actor)
        if actor is None:
            return
        others = [c for c in step.state.characters if c.alive and c is not actor and not present(step.state, c.name)
                  and _same(c.location, ev.location)][:2]
        for other in others:
            for a, b in ((actor, other), (other, actor)):
                current = next((r.score for r in a.relations if _same(r.other, b.name)), 0)
                score = min(100, current + MEETING_STEP)
                step.offer(("relationship_set", dict(actor_id=a.name, target_id=b.name, value=attitude_for(score),
                                                     amount=score)))


def execute_plan(step: _Step, proposal: NPCPlanProposal) -> bool:
    """Carry out a Character Agent plan deterministically: clamp, check, schedule. Returns True if accepted."""
    c = step.state.find_character(proposal.name)
    if c is None or not c.alive or present(step.state, c.name):
        step.report.rejected.append(RejectedEvent(type="npc_plan", summary=f"plan for {proposal.name}",
                                                  reason=f"no living character '{proposal.name}' offscreen"))
        return False
    places = known_places(step.story, step.state)
    destination = next((p for p in places if _same(p, proposal.destination)), "")
    minutes = max(PLAN_MINUTES[0], min(PLAN_MINUTES[1], int(proposal.minutes_from_now)))
    for s in [s for s in step.state.scheduled if _same(s.actor, c.name) and s.kind == "npc_plan"]:
        if step.offer(("world_event_cancelled", dict(item_id=s.id, actor_id=c.name, value="replanned"))):
            step.report.cancelled.append(s.id)
    goal, plan, mood = proposal.goal.strip()[:300], proposal.plan.strip()[:300], proposal.mood.strip()[:60]
    if goal and goal != c.goal:
        step.offer(("goal_set", dict(target_id=c.name, value=goal)))
    if plan:
        step.offer(("plan_set", dict(target_id=c.name, value=plan)))
    if mood and mood != c.mood:
        step.offer(("mood_set", dict(target_id=c.name, value=mood)))
    where = destination or whereabouts(step.state, c)
    seen = _public_description(step.story, c, proposal.public_description, where)
    sid = step.schedule(kind="npc_plan", actor=c.name, location=where, description=seen,
                        due=step.state.clock_minutes + minutes, depth=0, origin="model")
    if sid:
        step.report.model_plan = ", ".join(x for x in (step.report.model_plan, c.name) if x)
    return bool(sid)


def _public_description(story: Story, c: CharacterState, text: str, where: str) -> str:
    """What onlookers see. A model's description that echoes the character's secret or private plan is
    replaced by a neutral one, so a discovered event can never reveal it."""
    text = " ".join(text.split())[:300]
    neutral = f"{c.name} goes to {where}." if where else f"{c.name} goes about their business."
    if not text or secret_exposure(story, text) or (c.plan and c.plan.casefold() in text.casefold()):
        return neutral
    return text


def _routines(step: _Step) -> None:
    """Rule-based next steps for characters with a goal and nothing pending."""
    places = [loc.name for loc in step.story.world.locations if loc.name.strip()]
    if len(places) < 2:
        return
    made = 0
    for c in sorted(step.state.characters, key=lambda x: x.name.casefold()):
        if made >= MAX_NEW_ROUTINES_PER_TURN or len(step.state.scheduled) >= MAX_PENDING_WORLD_EVENTS - 2:
            break
        if not c.alive or not c.goal or present(step.state, c.name):
            continue
        if any(_same(s.actor, c.name) for s in step.state.scheduled):
            continue
        options = [p for p in places if not _same(p, c.location)]
        pick = _stable(c.id or c.name, step.state.turn, step.state.clock_minutes)
        destination = options[pick % len(options)]
        delay = ROUTINE_MINUTES[0] + pick % (ROUTINE_MINUTES[1] - ROUTINE_MINUTES[0] + 1)
        step.offer(("plan_set", dict(target_id=c.name, value=f"Go to {destination} and pursue: {c.goal}"[:300])))
        if step.schedule(kind="npc_plan", actor=c.name, location=destination,
                         description=f"{c.name} goes to {destination}.", due=step.state.clock_minutes + delay,
                         depth=0, origin="rule"):
            made += 1


def _moods(step: _Step) -> None:
    """Moods follow the story's tension: those with something to hide grow uneasy when it rises."""
    tension = step.state.tension
    secrets = {c.name.casefold() for c in step.story.characters if c.secret}
    for c in step.state.characters:
        if not c.alive:
            continue
        if tension >= HIGH_TENSION:
            mood = "uneasy" if c.name.casefold() in secrets or c.knowledge else "tense"
        elif tension <= LOW_TENSION:
            mood = "calm"
        else:
            continue
        if mood != c.mood:
            step.offer(("mood_set", dict(target_id=c.name, value=mood)))


def _discover(step: _Step) -> None:
    """Offscreen events at the protagonist's location (recent ones) become known to the player."""
    here = step.state.location
    for record in step.state.world_log:
        if record.discovered or not record.location or not _same(record.location, here):
            continue
        if step.state.turn - record.turn > DISCOVERY_TURNS:
            continue
        if step.offer(("event_discovered", dict(item_id=record.id, value=record.description, visibility="public"))):
            step.report.discovered.append(record.id)
