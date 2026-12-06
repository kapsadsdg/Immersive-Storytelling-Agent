"""Domain model: everything the agent knows about one story session.

The split mirrors the requirements:
  * WorldBible   - fixed world settings (frozen after creation)
  * StoryState   - current state, derived from the initial state plus the event log
  * DomainEvent  - one validated, committed change to the state (append-only)
  * KeyEvent     - the narrative record of key events (append-only, except on revision)
  * PlotOutline  - the adjustable plot outline (future beats can be revised)
  * DecisionRecord - each turn's decision, dispatch trace, validation and metrics

Schema history (Story.schema_version):
  1 - original saves: StoryState rewritten wholesale by the Chronicler, no event log.
  2 - event log, initial_state, version counter, request log, NPC alive/inventory, clock.
      Version-1 saves are migrated on load (see Story.from_saved) and backed up by JSONStorage.
  3 - world simulation (stage 4): stable NPC ids, NPC goal/mood/location/plan/relations, scheduled
      world events, the offscreen world log, event visibility, and the world report per turn.
      Version-2 saves get ids and goals assigned the same way in the initial state, the state and the
      snapshots, so replaying the event log still gives the saved state.
  4 - story graph and branches (stage 5): plot nodes in the outline (PlotOutline.graph), a checkpoint per
      committed version (restore points), and branch metadata (branch_id, lineage_id, parent, fork point).
      Version-3 saves get one checkpoint at their current version (earlier turns cannot be restored, because
      their outlines were never stored) and become the "main" branch of their own lineage.
  5 - play modes (stage 6): the director's standing notes (Story.direction, also in every checkpoint), the
      mode and target of each decision, and the "direct" action. Version-4 saves get empty notes; their
      decisions were all reader turns.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, ClassVar, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

Action = Literal["opening", "advance", "clarify", "revise", "conclude", "direct"]
SCHEMA_VERSION = 5
# Stage 6: how the player's input is meant. "reader": an action or a request, read by the Scheduler or the
# Intent Interpreter as before. "character": words to one character in the scene, never a command.
# "director": an instruction from outside the story (style, pacing, the next scene, the plot).
PlayMode = Literal["reader", "character", "director"]
DirectorCommand = Literal["style", "pacing", "scene", "plot"]
PacingSetting = Literal["", "slower", "steady", "faster"]
MAX_STYLE_NOTE = 300
PROTAGONIST_ID = "protagonist"  # entity id of the player's character in events
WORLD_ID = "world"  # pseudo-entity: where found items come from and consumed items go

EventType = Literal[
    "character_introduced", "character_entered", "character_left",
    "location_changed", "time_advanced",
    "item_transferred",
    "character_status_set", "disposition_set", "character_died", "character_revived",
    "knowledge_gained", "memory_recorded",
    "thread_opened", "thread_resolved",
    "situation_set", "protagonist_condition_set", "tension_set", "summary_set",
    "turn_advanced",
    # Stage 4: the world behind the scenes.
    "relationship_set", "mood_set", "plan_set", "goal_set", "npc_moved",
    "world_event_scheduled", "world_event_cancelled", "world_event_fired", "event_discovered",
]
Visibility = Literal["public", "offscreen"]

# World simulation limits (stage 4). The validator enforces them; world_sim stays well inside them.
MAX_PENDING_WORLD_EVENTS = 16
MAX_FIRED_PER_TURN = 4
MAX_CHAIN_DEPTH = 2
MAX_WORLD_LOG = 40
WORLD_EVENT_KINDS = ("npc_plan", "meeting")

# Story graph limits (stage 5): limited lookahead, so plans stay cheap and are never mistaken for facts.
MAX_LOOKAHEAD = 3  # open or standby event nodes
MAX_OPEN_ENDINGS = 3
MAX_GRAPH_NODES = 40  # closed nodes beyond this are trimmed, oldest first (checkpoints keep the old outlines)
ConditionKind = Literal[
    "character_alive", "character_dead", "character_present", "at_location", "has_item",
    "thread_open", "thread_resolved", "node_reached", "tension_at_least", "turn_at_least", "turn_at_most",
]
NodeStatus = Literal["open", "standby", "reached", "invalid", "superseded"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def npc_id(name: str, taken: set[str] | frozenset[str] = frozenset()) -> str:
    """A stable id for a non-player character, derived from the name when the character first appears.

    The id never changes afterwards. Letters of any script are kept (so Chinese names work); clashes get a
    numeric suffix in the order characters appear, which is the same order on creation, migration and replay.
    """
    slug = re.sub(r"\W+", "_", name.strip().casefold()).strip("_")[:40] or "npc"
    base = f"npc_{slug}"
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}_{n}", n + 1
    return candidate


# --------------------------------------------------------------------------- world


class Location(BaseModel):
    model_config = ConfigDict(frozen=True)
    name: str
    description: str


class WorldBible(BaseModel):
    """Fixed world settings. Created once from the theme and never edited."""

    model_config = ConfigDict(frozen=True)

    title: str
    logline: str
    genre: str
    tone: str
    setting: str
    world_rules: tuple[str, ...]
    locations: tuple[Location, ...]
    themes: tuple[str, ...]
    narrative_style: str
    language: str = "English"


class Character(BaseModel):
    """A member of the core cast. Identity is fixed; their live status lives in StoryState."""

    model_config = ConfigDict(frozen=True)

    name: str
    role: str
    description: str
    motivation: str
    secret: str = ""


class PacingPlan(BaseModel):
    target_turns: int
    style: str

    @property
    def max_turns(self) -> int:
        """Hard ceiling after which the story is wrapped up regardless of the outline."""
        return self.target_turns + max(3, self.target_turns // 2)


# --------------------------------------------------------------------------- outline


class Beat(BaseModel):
    id: str
    act: int
    title: str
    description: str
    tension_target: int
    status: Literal["pending", "active", "done"] = "pending"
    turns_spent: int = 0


class Condition(BaseModel):
    """A check code can evaluate against the story's state (stage 5). Preconditions must all hold; any one
    trigger holding makes an available node due. Subjects are names (characters, places, items, threads) or
    node ids; numeric kinds read `value`."""

    kind: ConditionKind
    subject: str = ""
    value: str = ""


class PlotNode(BaseModel):
    """An important moment the plot may reach: a plan, never a fact (stage 5).

    Branch: nodes sharing a `group` are alternatives; reaching one supersedes the others. Merge: a node with
    several ids in `after` becomes possible once any of them is reached. Alternative goal: a node with
    `alternative_to` waits on standby and opens only if that node becomes impossible. Optional ending: a node
    of kind "ending", reachable only by the final scene.
    """

    id: str
    title: str
    goal: str
    kind: Literal["event", "ending"] = "event"
    status: NodeStatus = "open"
    origin: Literal["planner", "beat"] = "planner"
    beat_id: str = ""  # the outline beat a beat-derived node stands for
    preconditions: list[Condition] = Field(default_factory=list)
    triggers: list[Condition] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    foreshadowing: list[str] = Field(default_factory=list)
    consequences: list[str] = Field(default_factory=list)
    after: list[str] = Field(default_factory=list)
    group: str = ""
    alternative_to: str = ""
    created_turn: int = 0
    closed_turn: int | None = None
    note: str = ""  # why it was reached, invalidated or superseded (developer record)


class StoryGraph(BaseModel):
    nodes: list[PlotNode] = Field(default_factory=list)
    seq: int = 0  # node ids are n1, n2, ... and never reused

    def find(self, node_id: str) -> PlotNode | None:
        key = node_id.strip().casefold()
        return next((n for n in self.nodes if n.id.casefold() == key), None)

    def open_nodes(self, *, kind: str | None = None) -> list[PlotNode]:
        return [n for n in self.nodes if n.status in ("open", "standby") and (kind is None or n.kind == kind)]

    def next_id(self) -> str:
        self.seq += 1
        return f"n{self.seq}"


class PlotOutline(BaseModel):
    beats: list[Beat]
    central_conflict: str = ""
    revision_log: list[str] = Field(default_factory=list)
    graph: StoryGraph = Field(default_factory=StoryGraph)  # stage 5: the plot nodes ahead (plans)

    def current_beat(self) -> Beat | None:
        for beat in self.beats:
            if beat.status != "done":
                return beat
        return None

    def done_count(self) -> int:
        return sum(1 for b in self.beats if b.status == "done")

    def is_complete(self) -> bool:
        return all(b.status == "done" for b in self.beats)

    def activate_next(self) -> None:
        beat = self.current_beat()
        if beat is not None and beat.status == "pending":
            beat.status = "active"


# --------------------------------------------------------------------------- state


class Relation(BaseModel):
    """How one character regards another (stage 4). Private to the character who holds it."""

    other: str  # the other character's name, or "protagonist"
    attitude: str  # a short label, e.g. "wary", "friendly"
    score: int = 0  # -100 (hostile) .. 100 (close), clamped by the reducer


class CharacterState(BaseModel):
    """Live state of one cast member: kept by the Chronicler and the world simulation, read by the
    Character Agent. Everything except name, status, disposition and alive is private to the character."""

    MAX_KNOWLEDGE: ClassVar[int] = 12
    MAX_MEMORIES: ClassVar[int] = 8
    MAX_RELATIONS: ClassVar[int] = 12

    name: str
    status: str
    disposition: str
    knowledge: list[str] = Field(default_factory=list)
    memories: list[str] = Field(default_factory=list)
    alive: bool = True
    inventory: list[str] = Field(default_factory=list)  # items this character is known to hold
    # Stage 4 (schema 3).
    id: str = ""  # stable id (npc_<slug>), assigned at creation, migration or introduction; never changes
    goal: str = ""  # what they want now (starts as the cast motivation)
    mood: str = ""  # "" until the world simulation or a plan sets it
    location: str = ""  # last known whereabouts when not in the player's scene ("" = unknown)
    plan: str = ""  # what they intend to do next
    relations: list[Relation] = Field(default_factory=list)  # toward other characters


class ScheduledEvent(BaseModel):
    """A world event that will happen at an in-story minute unless it is cancelled (stage 4).

    Proposed by world_sim (rules) or by a Character Agent plan (model), validated, and kept in the state
    until it fires or is cancelled. A scheduled event is a plan, not a fact: nothing it describes has
    happened until a world_event_fired event is committed.
    """

    id: str  # sch_<n>, never reused
    due_minute: int  # in-story minute (StoryState.clock_minutes) at or after which it may fire
    kind: Literal["npc_plan", "meeting"]
    actor: str = ""  # the character who acts
    location: str = ""
    description: str  # what an onlooker would see; never a secret
    depth: int = 0  # chain depth: 0 for plans, parent + 1 for events triggered by another event
    origin: Literal["rule", "model"] = "rule"
    created_turn: int = 0


class WorldRecord(BaseModel):
    """Something that happened behind the scenes. `discovered` once the player could see its result."""

    id: str  # the scheduled event's id
    event_id: str  # the world_event_fired DomainEvent
    turn: int
    minute: int
    kind: str
    actor: str = ""
    location: str = ""
    description: str
    discovered: bool = False
    discovered_turn: int = 0  # the turn in which the player could first see its result


class StoryState(BaseModel):
    """Live state of the story. Changed only by applying validated DomainEvents (state_reducer)."""

    turn: int = 0
    location: str
    time: str
    situation: str
    protagonist_condition: str
    inventory: list[str] = Field(default_factory=list)
    present_characters: list[str] = Field(default_factory=list)
    characters: list[CharacterState] = Field(default_factory=list)
    open_threads: list[str] = Field(default_factory=list)
    tension: int = 3
    summary: str = ""
    clock_minutes: int = 0  # in-story minutes elapsed; only ever moves forward
    # Stage 4: the world behind the scenes.
    scheduled: list[ScheduledEvent] = Field(default_factory=list)  # pending, in creation order
    world_log: list[WorldRecord] = Field(default_factory=list)  # the last MAX_WORLD_LOG offscreen happenings
    schedule_seq: int = 0  # number of world events ever scheduled; ids are sch_<n>

    def find_character(self, name: str) -> CharacterState | None:
        """By name (case-insensitive) or by stable id."""
        key = name.strip().casefold()
        if not key:
            return None
        return next((c for c in self.characters if c.name.casefold() == key or c.id == key), None)

    def find_scheduled(self, schedule_id: str) -> ScheduledEvent | None:
        return next((s for s in self.scheduled if s.id == schedule_id), None)

    def find_record(self, schedule_id: str) -> WorldRecord | None:
        return next((r for r in self.world_log if r.id == schedule_id), None)


def assign_npc_ids(characters: list[CharacterState]) -> None:
    """Give every character without an id a stable one, in list order (creation and migration)."""
    taken = {c.id for c in characters if c.id}
    for c in characters:
        if not c.id:
            c.id = npc_id(c.name, taken)
            taken.add(c.id)


class DomainEvent(BaseModel):
    """One committed change to the story state. The event log is the authoritative history.

    A deliberately flat shape: every event type uses the same optional fields, so the log
    stays easy to store, diff and replay. `value` and `amount` carry the type's payload.
    """

    model_config = ConfigDict(frozen=True)

    event_id: str
    turn_id: str
    type: EventType
    actor_id: str = ""  # who causes it, or where an item comes from
    target_id: str = ""  # who or what it applies to, or where an item goes
    item_id: str = ""
    value: str = ""
    amount: int = 0
    source: str = ""  # for knowledge: witnessed | told:<entity> | discovered; for world_event_scheduled: kind:depth:origin
    evidence_segment_id: str = ""
    # Stage 4. "public": happened in the player's scene (or is its visible result). "offscreen": happened
    # behind the scenes; the player learns of it only through an event_discovered event.
    visibility: Visibility = "public"


class RejectedEvent(BaseModel):
    type: str
    reason: str
    summary: str = ""


class ValidationReport(BaseModel):
    accepted: int = 0
    rejected: list[RejectedEvent] = Field(default_factory=list)
    # Stage 3: structured local repair. Rejections fixed by rewriting the scene, and whether the turn was
    # committed with some events still rejected after the repair limit (degraded: only valid events applied).
    repaired: list[RejectedEvent] = Field(default_factory=list)
    degraded: bool = False


class CallMetric(BaseModel):
    """One model call (or one answer served from the response cache). Never holds prompt or response text."""

    agent: str
    kind: Literal["structured", "text"]
    model: str = ""
    duration_ms: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    error: str = ""
    # Stage 3: routing, retries and caching. Sizes are character counts of the prompt and answer, used as a
    # provider-independent proxy when token counts are not reported (e.g. the mock); never the text itself.
    route: str = ""
    attempts: int = 1
    fallback: str = ""
    cached: bool = False
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    prompt_chars: int = 0
    output_chars: int = 0
    cacheable_chars: int = 0  # system prompt + stable story prefix: what provider prompt caching can reuse
    parallel_group: int = 0  # calls with the same non-zero group ran at the same time


class TurnMetrics(BaseModel):
    request_id: str = ""
    story_id: str = ""
    turn: int = 0
    duration_ms: int = 0
    calls: list[CallMetric] = Field(default_factory=list)
    commit_status: str = "pending"  # committed | duplicate | failed:<ErrorType> | cancelled
    error_type: str = ""
    strategy: str = ""  # fast | balanced | cinematic (stage 3)
    repairs: int = 0  # structured local repair rounds in this turn

    @property
    def call_count(self) -> int:
        """Model calls made (answers served from the response cache are not calls)."""
        return sum(1 for c in self.calls if not c.cached)

    @property
    def cache_hits(self) -> int:
        return sum(1 for c in self.calls if c.cached)

    @property
    def retries(self) -> int:
        return sum(max(c.attempts - 1, 0) for c in self.calls)

    def token_totals(self) -> tuple[int | None, int | None]:
        ins = [c.input_tokens for c in self.calls if c.input_tokens is not None and not c.cached]
        outs = [c.output_tokens for c in self.calls if c.output_tokens is not None and not c.cached]
        return (sum(ins) if ins else None, sum(outs) if outs else None)

    def char_totals(self) -> tuple[int, int]:
        """Prompt and answer characters of the model calls made (a cost proxy, not billed tokens)."""
        made = [c for c in self.calls if not c.cached]
        return sum(c.prompt_chars for c in made), sum(c.output_chars for c in made)


class KeyEvent(BaseModel):
    turn: int
    description: str
    significance: Literal["minor", "major", "critical"]
    consequences: str


# --------------------------------------------------------------------------- history


class Segment(BaseModel):
    turn: int
    kind: Literal["opening", "advance", "revision", "ending"]
    text: str
    user_input: str = ""


class WorldReport(BaseModel):
    """What the world simulation did in one turn (stage 4). Developer record; never sent to the player."""

    fired: list[str] = Field(default_factory=list)  # schedule ids
    scheduled: list[str] = Field(default_factory=list)
    cancelled: list[str] = Field(default_factory=list)
    discovered: list[str] = Field(default_factory=list)
    deferred: list[str] = Field(default_factory=list)  # due but left for a later turn (limits, one act per NPC)
    events: int = 0  # domain events committed by the simulation
    rejected: list[RejectedEvent] = Field(default_factory=list)
    model_plan: str = ""  # the character whose plan came from the Character Agent this turn, if any


class PlotReport(BaseModel):
    """What happened to the story graph in one turn (stage 5). Developer record; never sent to the player."""

    reached: list[str] = Field(default_factory=list)  # node ids
    invalidated: list[str] = Field(default_factory=list)
    superseded: list[str] = Field(default_factory=list)
    opened: list[str] = Field(default_factory=list)  # standby alternatives that opened
    added: list[str] = Field(default_factory=list)
    rejected: list[str] = Field(default_factory=list)  # reached claims that failed the checks, with reasons


class AgentStep(BaseModel):
    """One entry in a turn's dispatch trace: an agent that ran, or was skipped, and why."""

    agent: str
    ran: bool
    reason: str


class Direction(BaseModel):
    """The director's standing notes (stage 6): how the story is told, not what is true in it.

    Set only by director commands, read by the Scene Director and the Narrator. Never a world fact: anything a
    director asks to happen in the story happens in a scene, through the Chronicler and the validator."""

    style: str = ""  # e.g. "terse, present tense, more dialogue" (at most MAX_STYLE_NOTE characters)
    pacing: PacingSetting = ""  # "" = follow the pacing plan

    def render(self) -> str:
        lines = []
        if self.style.strip():
            lines.append(f"Style: {self.style.strip()}")
        if self.pacing:
            lines.append({"slower": "Pacing: slower. Linger in scenes, give moments room, delay the next beat.",
                          "steady": "Pacing: steady. One clear development per scene.",
                          "faster": "Pacing: faster. Move briskly toward the next beat; skip transitions."}[self.pacing])
        return "\n".join(lines)


class DecisionRecord(BaseModel):
    """Audit trail of one turn: what was decided, why, and which agents ran."""

    turn: int
    user_input: str
    action: Action
    mode: PlayMode = "reader"  # stage 6
    target: str = ""  # stage 6: the character spoken to (character mode) or the command (director mode)
    rationale: str
    revision_scope: str = "none"
    overridden_by_policy: str = ""
    trace: list[AgentStep] = Field(default_factory=list)
    dispatch_notes: list[str] = Field(default_factory=list)  # strategy choice, budget skips (stage 3)
    request_id: str = ""
    validation: ValidationReport | None = None
    metrics: TurnMetrics | None = None
    world: WorldReport | None = None  # stage 4: the world simulation step after the scene
    plot: PlotReport | None = None  # stage 5: what happened to the plot nodes
    timestamp: str = Field(default_factory=utc_now)


class Snapshot(BaseModel):
    """State before a segment was written, so that segment can be revised (retconned)."""

    state: StoryState
    outline: PlotOutline
    events_len: int
    segments_len: int
    choices: list[str]
    event_log_len: int | None = None  # None in snapshots saved before schema 2


class Checkpoint(BaseModel):
    """A committed version (stage 5): enough to rebuild the story exactly as it was then.

    The state is not stored: it is the initial state replayed through the first `event_log_len` events.
    Everything else in the story is append-only (segments, key events, decisions) except the outline,
    which is stored here."""

    version: int
    turn: int
    event_log_len: int
    segments_len: int
    events_len: int
    decisions_len: int
    outline: PlotOutline
    choices: list[str] = Field(default_factory=list)
    status: Literal["active", "awaiting_clarification", "concluded"] = "active"
    pending_question: str = ""
    created_at: str = Field(default_factory=utc_now)
    direction: Direction = Field(default_factory=Direction)  # stage 6


class RequestRecord(BaseModel):
    """Result of a committed request, so a repeated request returns it instead of running again."""

    request_id: str
    version: int
    result: dict[str, Any]


# --------------------------------------------------------------------------- session


class Story(BaseModel):
    schema_version: int = SCHEMA_VERSION
    version: int = 0  # increases by one on every committed turn; used for conflict checks
    id: str = Field(default_factory=lambda: uuid4().hex[:12])
    theme: str
    status: Literal["active", "awaiting_clarification", "concluded"] = "active"
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    world: WorldBible
    protagonist: Character
    characters: list[Character]
    pacing: PacingPlan
    outline: PlotOutline
    state: StoryState
    events: list[KeyEvent] = Field(default_factory=list)
    segments: list[Segment] = Field(default_factory=list)
    decisions: list[DecisionRecord] = Field(default_factory=list)
    snapshots: list[Snapshot] = Field(default_factory=list)

    choices: list[str] = Field(default_factory=list)
    pending_question: str = ""

    initial_state: StoryState | None = None  # replay origin: initial_state + event_log == state
    event_log: list[DomainEvent] = Field(default_factory=list)
    request_log: list[RequestRecord] = Field(default_factory=list)
    migrated_from: int | None = None  # schema version this story was migrated from, if any

    # Stage 5: every branch is its own story record; branches of one story share a lineage.
    branch_id: str = "main"
    lineage_id: str = ""  # the id of the story the lineage started from (set to id when empty)
    branch_label: str = ""
    parent_story_id: str = ""
    parent_branch_id: str = ""
    fork_version: int = 0  # the parent's version this branch's history was copied from
    fork_turn_id: str = ""  # turn_<n>: the last turn the branch shares with its parent
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    direction: Direction = Field(default_factory=Direction)  # stage 6: the director's standing notes

    MAX_SNAPSHOTS: ClassVar[int] = 4
    MAX_REQUESTS: ClassVar[int] = 20

    @model_validator(mode="after")
    def _lineage(self) -> "Story":
        if not self.lineage_id:
            self.lineage_id = self.id
        return self

    def checkpoint(self) -> Checkpoint:
        """A restore point for the story as it is now (taken when a version is committed)."""
        return Checkpoint(version=self.version, turn=self.state.turn, event_log_len=len(self.event_log),
                          segments_len=len(self.segments), events_len=len(self.events),
                          decisions_len=len(self.decisions), outline=self.outline.model_copy(deep=True),
                          choices=list(self.choices), status=self.status, pending_question=self.pending_question,
                          direction=self.direction.model_copy(deep=True))

    @staticmethod
    def migrate(data: dict[str, Any]) -> dict[str, Any]:
        """Upgrade the JSON of a saved story to the current schema. New fields get defaults; nothing is dropped.

        Only saved data goes through here (see from_saved): a Story built in code is always current.
        """
        old = data.get("schema_version", 1)
        if old >= SCHEMA_VERSION:
            return data
        data = dict(data)
        data["schema_version"] = SCHEMA_VERSION
        data["migrated_from"] = old
        if old < 2:
            # The event log starts at migration time: replay begins from the state as it was then.
            data.setdefault("initial_state", data.get("state"))
            data.setdefault("event_log", [])
            data.setdefault("version", 0)
        if old < 3:
            # Stable ids and goals, assigned identically wherever a state is stored, so that
            # replay(initial_state, event_log) == state still holds: characters introduced later get
            # their id from the reducer in the same order and have no cast motivation.
            goals = {c.get("name", "").strip().casefold(): c.get("motivation", "")
                     for c in data.get("characters", []) if isinstance(c, dict)}

            def upgrade(state: Any) -> Any:
                if not isinstance(state, dict):
                    return state
                state = dict(state)
                chars, taken = [], set()
                for c in state.get("characters", []):
                    c = dict(c)
                    if not c.get("id"):
                        c["id"] = npc_id(c.get("name", ""), taken)
                    taken.add(c["id"])
                    c.setdefault("goal", goals.get(c.get("name", "").strip().casefold(), ""))
                    chars.append(c)
                state["characters"] = chars
                return state

            data["state"] = upgrade(data.get("state"))
            data["initial_state"] = upgrade(data.get("initial_state"))
            data["snapshots"] = [dict(s, state=upgrade(s.get("state"))) if isinstance(s, dict) else s
                                 for s in data.get("snapshots", [])]
        if old < 4:
            # Branch metadata and one restore point at the current version. Earlier versions cannot be
            # rebuilt: their outlines were never stored.
            data.setdefault("branch_id", "main")
            data.setdefault("lineage_id", data.get("id", ""))
            state = data.get("state") if isinstance(data.get("state"), dict) else {}
            if data.get("outline") is not None:
                data["checkpoints"] = [{
                    "version": data.get("version", 0), "turn": state.get("turn", 0),
                    "event_log_len": len(data.get("event_log", [])), "segments_len": len(data.get("segments", [])),
                    "events_len": len(data.get("events", [])), "decisions_len": len(data.get("decisions", [])),
                    "outline": data["outline"], "choices": list(data.get("choices", [])),
                    "status": data.get("status", "active"), "pending_question": data.get("pending_question", ""),
                    "created_at": data.get("updated_at") or utc_now(),
                }]
        if old < 5:
            # Stage 6: no director's notes yet; every earlier decision was a reader turn.
            data.setdefault("direction", {})
        return data

    @classmethod
    def from_saved(cls, raw: str | bytes) -> "Story":
        """Load a saved story's JSON, migrating older schema versions."""
        return cls.model_validate(cls.migrate(json.loads(raw)))

    def push_snapshot(self) -> None:
        self.snapshots.append(
            Snapshot(
                state=self.state.model_copy(deep=True),
                outline=self.outline.model_copy(deep=True),
                events_len=len(self.events),
                segments_len=len(self.segments),
                choices=list(self.choices),
                event_log_len=len(self.event_log),
            )
        )
        del self.snapshots[: -self.MAX_SNAPSHOTS]

    def restore_last_snapshot(self) -> Snapshot | None:
        if not self.snapshots:
            return None
        snap = self.snapshots.pop()
        self.state = snap.state
        self.outline = snap.outline
        del self.events[snap.events_len :]
        del self.segments[snap.segments_len :]
        if snap.event_log_len is not None:
            del self.event_log[snap.event_log_len :]
        self.choices = snap.choices
        # Restore points of the removed scene no longer describe this story's history (stage 5).
        self.checkpoints = [c for c in self.checkpoints
                            if c.segments_len <= len(self.segments) and c.events_len <= len(self.events)
                            and c.event_log_len <= len(self.event_log)]
        return snap

    def find_request(self, request_id: str) -> RequestRecord | None:
        return next((r for r in self.request_log if r.request_id == request_id), None) if request_id else None

    def remember_request(self, request_id: str, result: dict[str, Any]) -> None:
        if not request_id:
            return
        self.request_log.append(RequestRecord(request_id=request_id, version=self.version, result=result))
        del self.request_log[: -self.MAX_REQUESTS]

    def all_character_names(self) -> list[str]:
        return [self.protagonist.name] + [c.name for c in self.characters]
