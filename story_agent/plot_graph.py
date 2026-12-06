"""Story graph (roadmap stage 5, deterministic): the plot nodes ahead of the story, and what became of them.

The Plot Planner proposes the next 1-3 important nodes (limited lookahead) whenever it plans; this module
clamps them, links them, and keeps them honest against the committed state:

  * a node is *available* when its preconditions hold and (if it has `after` links) one of those nodes was
    reached; it is *due* when it is available and one of its triggers holds (or it has none);
  * the Chronicler may report that the scene reached listed nodes; a claim is accepted only for an open node
    whose preconditions hold before or after the scene (endings only in the final scene);
  * reaching a node supersedes the other nodes of its group (branches) and its standby alternatives;
  * a node whose preconditions can no longer hold becomes invalid, and its alternatives open;
  * when no event node is left ahead, a node is derived from the current outline beat (no model call);
  * a re-plan supersedes the open nodes it replaces and adds new ones. Reached nodes and committed events are
    never changed: the graph is a plan, the event log is the record.

Nothing here reaches the player: the player view leaves the graph out entirely.
"""

from __future__ import annotations

from .models import (
    MAX_GRAPH_NODES,
    MAX_LOOKAHEAD,
    MAX_OPEN_ENDINGS,
    Condition,
    PlotNode,
    PlotReport,
    Story,
    StoryGraph,
    StoryState,
)
from .schemas import ConditionSpec, NodeSpec

_NAMED = {"character_alive", "character_dead", "character_present"}
_NUMERIC = {"tension_at_least", "turn_at_least", "turn_at_most"}
MAX_CONDITIONS = 4
MAX_LIST = 4
MAX_TEXT = 300


def _fold(text: str) -> str:
    return " ".join(text.split()).casefold()


def _int(value: str) -> int | None:
    try:
        return int(str(value).strip())
    except ValueError:
        return None


def _clip(items: list[str], limit: int = MAX_LIST) -> list[str]:
    out: list[str] = []
    for item in (i.strip()[:MAX_TEXT] for i in items):
        if item and _fold(item) not in {_fold(o) for o in out}:
            out.append(item)
    return out[:limit]


# --------------------------------------------------------------------------- conditions


def _resolve_condition(story: Story, spec: ConditionSpec, ids: dict[str, str]) -> Condition | None:
    """A Planner condition in a form code can check, or None if it names nothing that exists."""
    kind, subject, value = spec.kind, spec.subject.strip(), spec.value.strip()
    if kind in _NAMED:
        c = story.state.find_character(subject)
        return Condition(kind=kind, subject=c.name) if c else None
    if kind == "at_location":
        known = {_fold(l.name): l.name for l in story.world.locations}
        known.setdefault(_fold(story.state.location), story.state.location)
        name = known.get(_fold(subject))
        return Condition(kind=kind, subject=name) if name else None
    if kind == "has_item":
        return Condition(kind=kind, subject=subject[:80]) if subject else None
    if kind in ("thread_open", "thread_resolved"):
        return Condition(kind=kind, subject=subject[:MAX_TEXT]) if subject else None
    if kind == "node_reached":
        node_id = ids.get(_fold(subject))
        return Condition(kind=kind, subject=node_id) if node_id else None
    if kind in _NUMERIC:
        number = _int(value) if _int(value) is not None else _int(subject)
        if number is None:
            return None
        if kind == "tension_at_least":
            number = max(1, min(10, number))
        return Condition(kind=kind, value=str(max(0, number)))
    return None


def _thread_resolved(story: Story, thread: str) -> bool:
    key = _fold(thread)
    return any(e.type == "thread_resolved" and _fold(e.value) == key for e in story.event_log)


def holds(c: Condition, state: StoryState, story: Story) -> bool:
    if c.kind in _NAMED:
        ch = state.find_character(c.subject)
        if ch is None:
            return False
        if c.kind == "character_alive":
            return ch.alive
        if c.kind == "character_dead":
            return not ch.alive
        return _fold(ch.name) in {_fold(n) for n in state.present_characters}
    if c.kind == "at_location":
        return _fold(state.location) == _fold(c.subject)
    if c.kind == "has_item":
        return _fold(c.subject) in {_fold(i) for i in state.inventory}
    if c.kind == "thread_open":
        return _fold(c.subject) in {_fold(t) for t in state.open_threads}
    if c.kind == "thread_resolved":
        return _fold(c.subject) not in {_fold(t) for t in state.open_threads} and _thread_resolved(story, c.subject)
    if c.kind == "node_reached":
        node = story.outline.graph.find(c.subject)
        return node is not None and node.status == "reached"
    number = _int(c.value) or 0
    if c.kind == "tension_at_least":
        return state.tension >= number
    if c.kind == "turn_at_least":
        return state.turn >= number
    if c.kind == "turn_at_most":
        return state.turn <= number
    return False


def impossible(c: Condition, state: StoryState, story: Story) -> str:
    """Why a precondition can no longer hold, or an empty string if it still might."""
    if c.kind == "character_alive":
        ch = state.find_character(c.subject)
        if ch is not None and not ch.alive:
            return f"{ch.name} is dead"
    if c.kind == "thread_open" and _fold(c.subject) not in {_fold(t) for t in state.open_threads} \
            and _thread_resolved(story, c.subject):
        return f"the thread '{c.subject}' is resolved"
    if c.kind == "node_reached":
        node = story.outline.graph.find(c.subject)
        if node is None or node.status in ("invalid", "superseded"):
            return f"node {c.subject} will not happen"
    if c.kind == "turn_at_most" and state.turn > (_int(c.value) or 0):
        return f"turn {c.value} has passed"
    return ""


def describe(c: Condition) -> str:
    text = {
        "character_alive": "{s} alive", "character_dead": "{s} dead", "character_present": "{s} present",
        "at_location": "at {s}", "has_item": "holding {s}", "thread_open": "thread open: {s}",
        "thread_resolved": "thread resolved: {s}", "node_reached": "after {s}", "tension_at_least": "tension >= {v}",
        "turn_at_least": "turn >= {v}", "turn_at_most": "by turn {v}",
    }[c.kind]
    return text.format(s=c.subject, v=c.value)


def available(node: PlotNode, state: StoryState, story: Story) -> bool:
    if node.status != "open":
        return False
    if node.after and not any((p := story.outline.graph.find(a)) and p.status == "reached" for a in node.after):
        return False
    return all(holds(c, state, story) for c in node.preconditions)


def due(node: PlotNode, state: StoryState, story: Story) -> bool:
    return available(node, state, story) and (not node.triggers or any(holds(c, state, story)
                                                                           for c in node.triggers))


# --------------------------------------------------------------------------- building nodes


def add_nodes(story: Story, specs: list[NodeSpec], *, report: PlotReport | None = None) -> list[PlotNode]:
    """Clamp the Planner's proposals and add them to the graph, within the lookahead limits."""
    graph = story.outline.graph
    turn = story.state.turn
    ids = {_fold(n.id): n.id for n in graph.nodes} | {_fold(n.title): n.id for n in graph.open_nodes()}
    cast = {_fold(c.name): c.name for c in story.characters} | {_fold(story.protagonist.name): story.protagonist.name}
    room = {"event": MAX_LOOKAHEAD - len(graph.open_nodes(kind="event")),
            "ending": MAX_OPEN_ENDINGS - len(graph.open_nodes(kind="ending"))}
    pending: list[tuple[PlotNode, NodeSpec]] = []
    for spec in specs:
        title, goal = spec.title.strip()[:120], spec.goal.strip()[:MAX_TEXT]
        kind = "ending" if spec.kind == "ending" else "event"
        if not title or not goal or room[kind] <= 0 or _fold(title) in ids:
            continue
        room[kind] -= 1
        node = PlotNode(id=graph.next_id(), title=title, goal=goal, kind=kind, created_turn=turn,
                        people=[cast[_fold(p)] for p in spec.people if _fold(p) in cast][:MAX_LIST],
                        foreshadowing=_clip(spec.foreshadowing), consequences=_clip(spec.consequences),
                        group=spec.group.strip()[:40])
        ids[_fold(title)] = node.id
        pending.append((node, spec))
    for node, spec in pending:  # links may point at nodes of the same batch
        node.preconditions = [c for s in spec.preconditions[:MAX_CONDITIONS]
                              if (c := _resolve_condition(story, s, ids)) is not None]
        node.triggers = [c for s in spec.triggers[:MAX_CONDITIONS]
                         if (c := _resolve_condition(story, s, ids)) is not None]
        node.after = [ids[_fold(a)] for a in spec.after if _fold(a) in ids and ids[_fold(a)] != node.id][:MAX_LIST]
        target = ids.get(_fold(spec.alternative_to)) if spec.alternative_to.strip() else None
        if target and target != node.id:
            original = graph.find(target) or next((n for n, _ in pending if n.id == target), None)
            node.alternative_to = target
            if original is not None and original.status in ("open", "standby"):
                node.status = "standby"
        graph.nodes.append(node)
        if report is not None:
            report.added.append(node.id)
    return [n for n, _ in pending]


def _beat_node(story: Story) -> PlotNode | None:
    """When nothing is planned ahead, the current outline beat stands in as the next node (no model call)."""
    beat = story.outline.current_beat()
    graph = story.outline.graph
    if beat is None or graph.open_nodes(kind="event"):
        return None
    if any(n.origin == "beat" and n.beat_id == beat.id and n.status == "open" for n in graph.nodes):
        return None
    node = PlotNode(id=graph.next_id(), title=beat.title, goal=beat.description, origin="beat", beat_id=beat.id,
                    created_turn=story.state.turn)
    graph.nodes.append(node)
    return node


def _close(node: PlotNode, status: str, turn: int, note: str) -> None:
    node.status = status  # type: ignore[assignment]
    node.closed_turn = turn
    node.note = note[:MAX_TEXT]


def _trim(graph: StoryGraph) -> None:
    excess = len(graph.nodes) - MAX_GRAPH_NODES
    if excess <= 0:
        return
    needed = {ref for n in graph.open_nodes() for ref in
              [*n.after, n.alternative_to, *(c.subject for c in n.preconditions + n.triggers if c.kind == "node_reached")]}
    closed = [n for n in graph.nodes if n.status not in ("open", "standby") and n.id not in needed]
    # Drop invalid and superseded nodes first, then the oldest reached ones; open nodes always stay.
    order = sorted(closed, key=lambda n: (n.status == "reached", n.closed_turn or 0, int(n.id[1:] or 0)))
    gone = {n.id for n in order[:excess]}
    graph.nodes = [n for n in graph.nodes if n.id not in gone]


# --------------------------------------------------------------------------- after a scene, after a re-plan


def settle(story: Story, report: PlotReport) -> None:
    """Close what can no longer happen, open alternatives, keep one node ahead, trim. Idempotent."""
    graph = story.outline.graph
    state, turn = story.state, story.state.turn
    changed = True
    while changed:  # an invalid node can make others impossible (node_reached chains)
        changed = False
        for node in graph.open_nodes():
            why = next((w for c in node.preconditions if (w := impossible(c, state, story))), "")
            if not why and node.after and all((p := graph.find(a)) is None or p.status in ("invalid", "superseded")
                                              for a in node.after):
                why = "every node it follows will not happen"
            if why:
                _close(node, "invalid", turn, why)
                report.invalidated.append(node.id)
                changed = True
        for node in graph.nodes:
            if node.status != "standby":
                continue
            original = graph.find(node.alternative_to)
            if original is None or original.status == "invalid":
                node.status = "open"
                report.opened.append(node.id)
                changed = True
            elif original.status in ("reached", "superseded"):
                _close(node, "superseded", turn, f"{original.id} was {original.status}")
                report.superseded.append(node.id)
                changed = True
    added = _beat_node(story)
    if added is not None:
        report.added.append(added.id)
    _trim(graph)


def after_scene(story: Story, before: StoryState, *, reached: list[str], beat_done: str, ending: bool,
                report: PlotReport) -> None:
    """Apply the Chronicler's reached claims and the beat that completed, then settle the graph."""
    graph = story.outline.graph
    turn = story.state.turn
    for raw in dict.fromkeys(r.strip() for r in reached if r.strip()):
        node = graph.find(raw)
        if node is None:
            report.rejected.append(f"{raw[:40]}: no such plot node")
        elif node.status != "open":
            report.rejected.append(f"{node.id}: the node is {node.status}")
        elif node.kind == "ending" and not ending:
            report.rejected.append(f"{node.id}: an ending is reached only by the final scene")
        elif not (available(node, before, story) or available(node, story.state, story)):
            report.rejected.append(f"{node.id}: its preconditions do not hold")
        elif ending and node.kind == "ending" and any(n.kind == "ending" and n.status == "reached"
                                                      for n in graph.nodes):
            report.rejected.append(f"{node.id}: another ending was already reached")
        else:
            _reach(story, node, turn, "reported by the Chronicler", report)
    if beat_done:
        for node in graph.nodes:
            if node.origin == "beat" and node.beat_id == beat_done and node.status == "open":
                _reach(story, node, turn, "its outline beat was completed", report)
    if ending:
        for node in graph.open_nodes():
            _close(node, "superseded", turn, "the story ended")
            report.superseded.append(node.id)
        return
    settle(story, report)


def _reach(story: Story, node: PlotNode, turn: int, note: str, report: PlotReport) -> None:
    _close(node, "reached", turn, note)
    report.reached.append(node.id)
    if node.group:
        for other in story.outline.graph.open_nodes():
            if other.group and _fold(other.group) == _fold(node.group):
                _close(other, "superseded", turn, f"the branch through {node.id} was taken")
                report.superseded.append(other.id)


def refresh(story: Story, specs: list[NodeSpec], reason: str, report: PlotReport | None = None) -> PlotReport:
    """A re-plan: the open nodes are replaced by the Planner's new ones. Closed nodes are history."""
    report = report or PlotReport()
    if not specs:
        return report
    turn = story.state.turn
    for node in story.outline.graph.open_nodes():
        _close(node, "superseded", turn, f"re-planned: {reason}")
        report.superseded.append(node.id)
    add_nodes(story, specs, report=report)
    settle(story, report)
    return report


# --------------------------------------------------------------------------- prompts (author agents only)


def render_nodes(story: Story, *, for_chronicler: bool = False) -> str:
    """The plot nodes ahead, for the Scene Director, the Plot Planner and the Chronicler. Never the player."""
    graph, state = story.outline.graph, story.state
    lines = []
    for node in graph.open_nodes():
        if node.status == "standby":
            if for_chronicler:
                continue
            mark = f"alternative if {node.alternative_to} becomes impossible"
        elif due(node, state, story):
            mark = "due now"
        elif available(node, state, story):
            mark = "possible"
        else:
            unmet = [describe(c) for c in node.preconditions if not holds(c, state, story)]
            if node.after and not any((p := graph.find(a)) and p.status == "reached" for a in node.after):
                unmet.append("after " + " or ".join(node.after))
            mark = "waiting: needs " + "; ".join(unmet)
        kind = "ENDING " if node.kind == "ending" else ""
        if for_chronicler:
            lines.append(f"- {node.id} [{mark}] {kind}{node.title}: {node.goal}")
            continue
        extra = []
        if node.people:
            extra.append("people: " + ", ".join(node.people))
        if node.triggers:
            extra.append("trigger: " + " or ".join(describe(c) for c in node.triggers))
        if node.foreshadowing:
            extra.append("foreshadowing: " + "; ".join(node.foreshadowing))
        if node.consequences:
            extra.append("may lead to: " + "; ".join(node.consequences))
        if node.group:
            extra.append(f"branch group: {node.group}")
        lines.append(f"- {node.id} [{mark}] {kind}{node.title}: {node.goal}" + (f" ({'; '.join(extra)})" if extra else ""))
    reached = [n for n in graph.nodes if n.status == "reached"][-3:]
    if reached and not for_chronicler:
        lines.append("Recently reached: " + "; ".join(f"{n.id} {n.title} (turn {n.closed_turn})" for n in reached))
    return "\n".join(lines) or "(no plot nodes planned ahead)"
