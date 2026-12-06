"""Long-term memory and permission-aware retrieval (roadmap stage 2).

Memory is a deterministic projection of a Story: build_memory(story) derives every item from
the committed record (event log, key events, state, world bible). Nothing here is
authoritative. The event log and the state are; memory is an index over them that can be
rebuilt at any time, and every item names the events it came from.

Five logical layers:
  L1 working     - the current scene: situation, the last player input, the last scene's prose
  L2 short-term  - changes of the last few turns (moves, items, attitudes)
  L3 long-term   - key events and significant changes over the whole story
  L4 private     - what one character knows and remembers (visible to that character only)
  L5 world facts - world rules, places, identities, who holds what, unresolved threads

Visibility and audiences:
  "public"            happened on the page or is part of the world's stated setup
  "private:<name>"    known to that character only (their knowledge, memories, secret, holdings)
  "hidden"            behind the scenes (future plot, the planned conflict, offscreen events the
                      player has not discovered)
  audience "player"           -> public items
  audience "character:<name>" -> world facts (L5 public), the current scene (L1), events that involve
                                 them, and their own private items; never another character's
  audience "author"           -> everything (the planning and writing agents act as the author)

Retrieval ranks items by lexical overlap (words for Latin scripts, character bigrams for CJK,
so Chinese works without a tokenizer), entity matches, importance and recency. An optional
embedding function can be plugged in; without one, retrieval stays lexical.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal

from .models import PROTAGONIST_ID, DomainEvent, Story

Layer = Literal["L1", "L2", "L3", "L4", "L5"]
SHORT_TERM_TURNS = 5
_WORD = re.compile(r"[a-z0-9]+")
_CJK_RUN = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]+")
_STOP = frozenset("a an the and or of to in on at for with from by is are was were be been it its this that "
                  "he she they them his her their you your i me my we our as into onto out up down over".split())
_IMPORTANCE = {"minor": 1, "major": 2, "critical": 3}


@dataclass(frozen=True)
class MemoryItem:
    id: str
    layer: Layer
    text: str
    turn: int = 0
    importance: int = 1  # 1-3
    entities: tuple[str, ...] = ()  # names involved, casefolded
    visibility: str = "public"
    sources: tuple[str, ...] = ()  # event ids (or record ids) this item was derived from

    def cite(self) -> str:
        src = f" [{', '.join(self.sources[:3])}]" if self.sources else ""
        return f"(turn {self.turn}) {self.text}{src}"


def tokenize(text: str) -> list[str]:
    """Words for Latin scripts, overlapping character bigrams for CJK runs."""
    text = text.casefold()
    out = [w for w in _WORD.findall(text) if len(w) > 1 and w not in _STOP]
    for run in _CJK_RUN.findall(text):
        out += [run] if len(run) == 1 else [run[i:i + 2] for i in range(len(run) - 1)]
    return out


def _names(*names: str) -> tuple[str, ...]:
    return tuple(sorted({n.strip().casefold() for n in names if n and n.strip() and n != PROTAGONIST_ID}))


def _event_text(e: DomainEvent) -> str | None:
    t = e.type
    if t == "item_transferred":
        giver = "found" if e.actor_id == "world" else f"from {e.actor_id}"
        taker = "used up or lost" if e.target_id == "world" else f"to {e.target_id}"
        return f"{e.item_id} moved {giver} {taker}"
    if t == "location_changed":
        return f"The protagonist went to {e.value}"
    if t == "character_introduced":
        return f"{e.target_id} appeared: {e.value}"
    if t == "character_died":
        return f"{e.target_id} died"
    if t == "character_revived":
        return f"{e.target_id} came back to life"
    if t == "thread_opened":
        return f"A question arose: {e.value}"
    if t == "thread_resolved":
        return f"Resolved: {e.value}"
    if t == "disposition_set":
        return f"{e.target_id} now feels {e.value} toward the protagonist"
    if t == "character_entered":
        return f"{e.target_id} joined the scene"
    if t == "character_left":
        return f"{e.target_id} left the scene"
    if t == "npc_moved":
        return f"{e.target_id} went to {e.value}"
    if t == "relationship_set":
        return f"{e.actor_id} now feels {e.value} toward {e.target_id}"
    if t == "mood_set":
        return f"{e.target_id} felt {e.value}"
    if t == "plan_set":
        return f"{e.target_id} planned: {e.value}" if e.value else None
    if t == "goal_set":
        return f"{e.target_id} now wants: {e.value}"
    if t == "world_event_fired":
        return e.value or None
    return None


def _event_visibility(e: DomainEvent, discovered: set[str]) -> str:
    """Who may recall an event: scene events are public; offscreen ones are private to the character
    they concern, and a world event stays hidden until the player discovers it."""
    if getattr(e, "visibility", "public") == "public":
        return "public"
    if e.type == "world_event_fired":
        return "public" if e.item_id in discovered else "hidden"
    if e.type == "relationship_set":
        return f"private:{e.actor_id.casefold()}"
    return f"private:{e.target_id.casefold()}"


_SIGNIFICANT = {"item_transferred", "location_changed", "character_introduced", "character_died",
                "character_revived", "thread_opened", "thread_resolved"}


def _turn_of(e: DomainEvent) -> int:
    try:
        return int(e.turn_id.rsplit("_", 1)[-1])
    except ValueError:
        return 0


def build_memory(story: Story) -> list[MemoryItem]:
    """Project a story's committed record into memory items. Deterministic and side-effect free."""
    items: list[MemoryItem] = []
    s = story.state
    now = s.turn
    add = items.append

    # L5 world facts
    for i, rule in enumerate(story.world.world_rules):
        add(MemoryItem(f"rule:{i}", "L5", f"World rule: {rule}", 0, 3))
    for loc in story.world.locations:
        add(MemoryItem(f"place:{loc.name}", "L5", f"Place: {loc.name}. {loc.description}", 0, 1, _names()))
    p = story.protagonist
    add(MemoryItem("who:protagonist", "L5", f"{p.name} is the protagonist: {p.description}", 0, 2, _names(p.name)))
    for c in story.characters:
        add(MemoryItem(f"who:{c.name}", "L5", f"{c.name} ({c.role}): {c.description}", 0, 2, _names(c.name)))
        if c.secret:
            add(MemoryItem(f"secret:{c.name}", "L5", f"{c.name}'s secret: {c.secret}", 0, 3, _names(c.name),
                           f"private:{c.name.casefold()}"))
        add(MemoryItem(f"goal:{c.name}", "L5", f"{c.name} wants: {c.motivation}", 0, 2, _names(c.name),
                       f"private:{c.name.casefold()}"))
    for item in s.inventory:
        add(MemoryItem(f"holds:protagonist:{item}", "L5", f"The protagonist holds {item}", now, 2, ()))
    for c in s.characters:
        for item in c.inventory:
            add(MemoryItem(f"holds:{c.name}:{item}", "L5", f"{c.name} holds {item}", now, 2, _names(c.name),
                           f"private:{c.name.casefold()}"))
        if not c.alive:
            add(MemoryItem(f"dead:{c.name}", "L5", f"{c.name} is dead", now, 3, _names(c.name)))
    opened = {e.value.casefold(): e for e in story.event_log if e.type == "thread_opened"}
    for thread in s.open_threads:
        src = opened.get(thread.casefold())
        add(MemoryItem(f"thread:{thread}", "L5", f"Unresolved: {thread}", _turn_of(src) if src else 0, 3, (),
                       "public", (src.event_id,) if src else ()))
    if story.outline.central_conflict:
        add(MemoryItem("plan:conflict", "L5", f"Planned conflict: {story.outline.central_conflict}", 0, 2, (), "hidden"))
    for b in story.outline.beats:
        if b.status != "done":
            add(MemoryItem(f"plan:{b.id}", "L5", f"Planned beat: {b.title} - {b.description}", 0, 1, (), "hidden"))

    # L4 private knowledge and memories
    learned = {}
    for e in story.event_log:
        if e.type in ("knowledge_gained", "memory_recorded"):
            learned.setdefault((e.target_id.casefold(), e.value.casefold()), e)
    for c in s.characters:
        who = c.name.casefold()
        for kind, values in (("knows", c.knowledge), ("remembers", c.memories)):
            for v in values:
                src = learned.get((who, v.casefold()))
                add(MemoryItem(f"{kind}:{c.name}:{v}", "L4", f"{c.name} {kind}: {v}", _turn_of(src) if src else 0, 2,
                               _names(c.name), f"private:{who}", (src.event_id,) if src else ()))

    # L3 long-term: key events and significant changes; L2 short-term: recent changes
    for i, k in enumerate(story.events):
        involved = [c.name for c in story.characters if c.name.casefold() in (k.description + k.consequences).casefold()]
        add(MemoryItem(f"key:{i}", "L3", f"{k.description} -> {k.consequences}", k.turn,
                       _IMPORTANCE.get(k.significance, 1), _names(*involved), "public", (f"key_{i}",)))
    discovered = {r.id for r in s.world_log if r.discovered}
    for e in story.event_log:
        text = _event_text(e)
        if text is None:
            continue
        visibility = _event_visibility(e, discovered)
        turn = _turn_of(e)
        recent = now - turn < SHORT_TERM_TURNS
        if e.type in _SIGNIFICANT:
            add(MemoryItem(f"evt:{e.event_id}", "L3", text, turn, 2, _names(e.actor_id, e.target_id), visibility,
                           (e.event_id,)))
        elif recent:
            add(MemoryItem(f"evt:{e.event_id}", "L2", text, turn, 1, _names(e.actor_id, e.target_id), visibility,
                           (e.event_id,)))

    # L1 working memory
    add(MemoryItem("now:situation", "L1", f"Now ({s.location}, {s.time}): {s.situation}", now, 3,
                   _names(*s.present_characters)))
    if story.segments:
        last = story.segments[-1]
        if last.user_input:
            add(MemoryItem("now:input", "L1", f"The player just did: {last.user_input}", last.turn, 2))
        add(MemoryItem("now:scene", "L1", f"Last scene: {last.text[:600]}", last.turn, 2,
                       _names(*s.present_characters), "public", (f"scene_{last.turn:03d}",)))
    return items


def visible_to(item: MemoryItem, audience: str) -> bool:
    if audience == "author":
        return True
    if audience == "player":
        return item.visibility == "public"
    if audience.startswith("character:"):
        who = audience.split(":", 1)[1].strip().casefold()
        if item.visibility == f"private:{who}":
            return True
        if item.visibility != "public":
            return False
        return item.layer in ("L1", "L5") or who in item.entities
    raise ValueError(f"unknown audience {audience!r}")


Embedder = Callable[[list[str]], list[list[float]]]


@dataclass
class MemoryIndex:
    """Ranks memory items for a query. Optional embedder adds semantic similarity; it is never required."""

    items: list[MemoryItem]
    embedder: Embedder | None = None
    _docs: list[list[str]] = field(default_factory=list, init=False)
    _idf: dict[str, float] = field(default_factory=dict, init=False)
    _vectors: list[list[float]] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._docs = [tokenize(i.text) for i in self.items]
        df = Counter(t for d in self._docs for t in set(d))
        n = max(1, len(self._docs))
        self._idf = {t: math.log(1 + n / c) for t, c in df.items()}
        if self.embedder is not None and self.items:
            try:
                self._vectors = self.embedder([i.text for i in self.items])
            except Exception:
                self._vectors = None  # degrade to lexical retrieval

    def search(self, query: str, *, audience: str, k: int = 8, entities: Iterable[str] = (),
               layers: Iterable[str] | None = None, now_turn: int = 0) -> list[MemoryItem]:
        q = Counter(tokenize(query))
        wanted = {e.casefold() for e in entities if e}
        allowed = set(layers) if layers else None
        qvec = None
        if self._vectors is not None and query.strip():
            try:
                qvec = self.embedder([query])[0]  # type: ignore[misc]
            except Exception:
                qvec = None
        scored = []
        for idx, (item, doc) in enumerate(zip(self.items, self._docs)):
            if allowed is not None and item.layer not in allowed:
                continue
            if not visible_to(item, audience):
                continue
            present = set(doc)
            lexical = sum(self._idf.get(t, 0.0) * min(c, 2) for t, c in q.items() if t in present)
            entity = 2.0 * len(wanted & set(item.entities))
            semantic = 0.0
            if qvec is not None and self._vectors is not None:
                semantic = 3.0 * _cosine(qvec, self._vectors[idx])
            relevance = lexical + entity + semantic
            if q and relevance <= 0:
                continue
            recency = 1.0 / (1 + max(0, now_turn - item.turn)) if now_turn else 0.0
            scored.append((relevance + 0.3 * item.importance + 0.5 * recency, idx))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.items[i] for _, i in scored[:k]]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# --------------------------------------------------------------------------- context budgets


# Characters of retrieved-memory text each agent may receive on top of its fixed context.
MEMORY_BUDGETS = {
    "intent_interpreter": 800, "scene_director": 1500, "narrator": 1500, "chronicler": 600,
    "narrative_critic": 1000, "plot_planner": 2000, "character_agent": 1000, "world_architect": 0,
}


def recall(story: Story, query: str, *, audience: str = "author", role: str = "narrator", k: int = 8,
           entities: Iterable[str] = (), exclude_recent_key_events: int = 15,
           embedder: Embedder | None = None) -> list[MemoryItem]:
    """Retrieve memory for an agent, skipping what its fixed context already shows (recent key events,
    the current state), and fitting the role's character budget."""
    budget = MEMORY_BUDGETS.get(role, 1000)
    if budget <= 0 or not query.strip():
        return []
    items = [i for i in build_memory(story) if i.layer in ("L3", "L4", "L5")]
    cutoff = len(story.events) - exclude_recent_key_events
    items = [i for i in items if not (i.id.startswith("key:") and int(i.id.split(":")[1]) >= cutoff)]
    found = MemoryIndex(items, embedder).search(query, audience=audience, k=k, entities=entities,
                                                now_turn=story.state.turn)
    out, used = [], 0
    for item in found:
        cost = len(item.cite()) + 3
        if used + cost > budget:
            break
        out.append(item)
        used += cost
    return out


def render_recall(items: list[MemoryItem]) -> str:
    return "\n".join(f"- {i.cite()}" for i in items) or "(nothing relevant from earlier)"
