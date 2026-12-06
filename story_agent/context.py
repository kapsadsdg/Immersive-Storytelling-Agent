"""Context Builder (deterministic): renders pieces of a Story into compact prompt text.

Every agent sees the same canonical rendering of the world, state, outline and
event record, so they share one consistent picture of "what is true".
Long histories are handled by sending the rolling summary, the key-event
record and only the most recent segments verbatim.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

from .llm.base import CACHE_BREAK
from .models import CharacterState, KeyEvent, PlotOutline, Segment, StoryState, Story, WorldBible
from .schemas import CharacterActions, ScenePlan, WorldBlueprint


def _bullets(items, empty: str = "(none)") -> str:
    items = [str(i) for i in items if str(i).strip()]
    return "\n".join(f"- {i}" for i in items) if items else empty


def render_world(world: WorldBible) -> str:
    locations = _bullets(f"{loc.name}: {loc.description}" for loc in world.locations)
    return (
        f"Title: {world.title}\n"
        f"Logline: {world.logline}\n"
        f"Genre: {world.genre} | Tone: {world.tone} | Language: {world.language}\n"
        f"Setting: {world.setting}\n"
        f"Narrative style: {world.narrative_style}\n"
        f"Themes: {', '.join(world.themes)}\n"
        f"WORLD RULES (fixed, never break):\n{_bullets(world.world_rules)}\n"
        f"Locations:\n{locations}"
    )


def render_cast(story: Story, include_secrets: bool = True) -> str:
    lines = []
    p = story.protagonist
    lines.append(f"- {p.name} (PROTAGONIST, played by the player): {p.description} Goal: {p.motivation}")
    for c in story.characters:
        line = f"- {c.name} ({c.role}): {c.description} Wants: {c.motivation}"
        if include_secrets and c.secret:
            line += f" [Secret: {c.secret}]"
        lines.append(line)
    return "\n".join(lines)


def render_state(state: StoryState) -> str:
    chars = _bullets(f"{c.name}: {c.status}; toward protagonist: {c.disposition}" for c in state.characters)
    return (
        f"Turn: {state.turn}\n"
        f"Location: {state.location}\n"
        f"Time: {state.time}\n"
        f"Situation: {state.situation}\n"
        f"Protagonist condition: {state.protagonist_condition}\n"
        f"Inventory: {', '.join(state.inventory) or '(nothing)'}\n"
        f"Present: {', '.join(state.present_characters) or '(no one else)'}\n"
        f"Tension: {state.tension}/10\n"
        f"Characters:\n{chars}\n"
        f"Open threads:\n{_bullets(state.open_threads)}\n"
        f"Story so far: {state.summary or '(the story is just beginning)'}"
    )


def render_outline(outline: PlotOutline) -> str:
    marks = {"done": "[x]", "active": "[>]", "pending": "[ ]"}
    beats = "\n".join(
        f"{marks[b.status]} {b.id} (Chapter {b.act}, tension {b.tension_target}): {b.title} - {b.description}"
        for b in outline.beats
    )
    conflict = f"Central conflict: {outline.central_conflict}\n" if outline.central_conflict else ""
    return conflict + beats


def render_events(events: list[KeyEvent], limit: int = 15) -> str:
    if not events:
        return "(no key events yet)"
    shown = events[-limit:]
    return "\n".join(
        f"- Turn {e.turn} [{e.significance}]: {e.description} -> {e.consequences}" for e in shown
    )


def render_recent_segments(segments: list[Segment], count: int = 2) -> str:
    if not segments:
        return "(nothing has been narrated yet)"
    parts = []
    for seg in segments[-count:]:
        header = f"[Turn {seg.turn}]"
        if seg.user_input:
            header += f" Player: {seg.user_input}"
        parts.append(f"{header}\n{seg.text}")
    return "\n\n".join(parts)


# Total characters of story context each role receives (stage 2 context budgets). The fixed sections -
# world rules, cast, current state and outline - are always kept whole; when the budget is tight the
# lower-priority sections shrink first: older key events, then recent prose.
CONTEXT_BUDGETS = {
    "intent_interpreter": 14000, "scene_director": 18000, "narrator": 22000, "narrative_critic": 16000,
    "plot_planner": 18000, "chronicler": 18000, "character_agent": 8000,
}


# Per-agent budgets from the model routes (stage 3), set by the engine for the running turn.
_budget_overrides: ContextVar[dict[str, int] | None] = ContextVar("context_budgets", default=None)


@contextmanager
def budget_overrides(budgets: dict[str, int] | None) -> Iterator[None]:
    token = _budget_overrides.set(budgets or None)
    try:
        yield
    finally:
        _budget_overrides.reset(token)


def budget_for(role: str) -> int:
    overrides = _budget_overrides.get() or {}
    return overrides.get(role) or CONTEXT_BUDGETS.get(role, 18000)


def render_story_context(story: Story, segments: int = 2, *, query: str = "", role: str = "narrator",
                         budget: int | None = None) -> str:
    """The shared story context, in priority order, fitted to the role's budget.

    `query` (usually the player's action) pulls in relevant earlier memory beyond the recent window,
    each item citing the events it came from.
    """
    from .memory import recall, render_recall  # local import: memory imports models only

    # World bible and cast never change during a story: they come first and end with CACHE_BREAK, so a
    # provider with prompt caching can reuse them (every other client gets the marker removed).
    fixed = (
        f"=== WORLD BIBLE ===\n{render_world(story.world)}\n\n"
        f"=== CAST ===\n{render_cast(story)}{CACHE_BREAK}"
        f"=== CURRENT STATE ===\n{render_state(story.state)}\n\n"
        f"=== PLOT OUTLINE ([x] done, [>] current, [ ] upcoming) ===\n{render_outline(story.outline)}\n\n"
    )
    recalled = ""
    if query.strip():
        recalled = f"=== RELEVANT EARLIER MEMORY (retrieved, with sources) ===\n" \
                   f"{render_recall(recall(story, query, audience='author', role=role))}\n\n"
    limit = budget if budget is not None else budget_for(role)
    for n_events, n_segments, max_chars in ((15, segments, None), (5, segments, None), (5, 1, None),
                                            (0, 1, None), (0, 1, 1200), (0, 1, 300)):
        seg = story.segments[-n_segments:] if n_segments else []
        if max_chars is not None:
            seg = [s.model_copy(update={"text": s.text[:max_chars]}) for s in seg]
        text = (fixed + recalled
                + f"=== KEY EVENTS ===\n{render_events(story.events, limit=n_events) if n_events else '(see memory)'}\n\n"
                + f"=== MOST RECENT SEGMENTS ===\n{render_recent_segments(seg, n_segments)}")
        if len(text) <= limit:
            return text
    return text  # the fixed sections alone exceed the budget: they are never cut


def render_character_minds(characters: list[CharacterState], names: list[str] | None = None) -> str:
    """What each character knows and remembers: the private context the Character Agent plays from."""
    wanted = {n.lower() for n in names} if names else None
    parts = []
    for c in characters:
        if wanted is not None and c.name.lower() not in wanted:
            continue
        inner = [f"  Wants now: {c.goal}" if c.goal else "", f"  Mood: {c.mood}" if c.mood else "",
                 f"  Intends: {c.plan}" if c.plan else "",
                 "  Regards: " + "; ".join(f"{r.other} as {r.attitude}" for r in c.relations) if c.relations else ""]
        parts.append(
            f"{c.name} ({c.status}; toward protagonist: {c.disposition})\n"
            f"  Knows: {'; '.join(c.knowledge) or '(nothing special)'}\n"
            f"  Remembers: {'; '.join(c.memories[-4:]) or '(nothing yet)'}"
            + "".join(f"\n{line}" for line in inner if line)
        )
    return "\n".join(parts) or "(no characters)"


def render_offscreen(state: StoryState, *, limit: int = 6) -> str:
    """Behind the scenes, for the author agents only (Scene Director, Plot Planner): where the characters
    are, what they intend, what happened offscreen and what is coming. Never shown to the player."""
    from .world_sim import WorldClock, present

    who = []
    for c in state.characters:
        if not c.alive:
            continue
        where = "with the protagonist" if present(state, c.name) else (c.location or "whereabouts unknown")
        extra = "; ".join(x for x in (f"mood {c.mood}" if c.mood else "", f"intends: {c.plan}" if c.plan else "") if x)
        who.append(f"- {c.name}: {where}" + (f" ({extra})" if extra else ""))
    happened = [f"- (turn {r.turn}) {r.description}" + (" [the protagonist saw this]" if r.discovered else "")
                for r in state.world_log[-limit:]]
    coming = [f"- in {max(0, s.due_minute - state.clock_minutes)} min: {s.description}"
              for s in sorted(state.scheduled, key=lambda s: s.due_minute)[:limit]]
    return (f"Clock: {WorldClock(state.clock_minutes).label()}\n"
            f"Where people are:\n{chr(10).join(who) or '(no one)'}\n"
            f"Happened offscreen recently:\n{chr(10).join(happened) or '(nothing yet)'}\n"
            f"Coming up unless something changes:\n{chr(10).join(coming) or '(nothing planned)'}")


def render_noticed(state: StoryState) -> str:
    """Offscreen events the protagonist has discovered in the latest turn: results the scene may show."""
    fresh = [r.description for r in state.world_log if r.discovered and r.discovered_turn >= state.turn]
    return "\n".join(f"- {d}" for d in fresh[-4:])


def render_blueprint(bp: WorldBlueprint) -> str:
    """The World Architect's output, before a Story exists (read by the first Plot Planner call)."""
    cast = "\n".join(f"- {c.name} ({c.role}): {c.description} Wants: {c.motivation} [Secret: {c.secret or 'none'}]"
                     for c in bp.characters)
    p, init = bp.protagonist, bp.initial_state
    return (
        f"Title: {bp.title}\nLogline: {bp.logline}\n"
        f"Genre: {bp.genre} | Tone: {bp.tone} | Language: {bp.language}\n"
        f"Setting: {bp.setting}\nWORLD RULES:\n{_bullets(bp.world_rules)}\n"
        f"Protagonist: {p.name}: {p.description} Goal: {p.motivation}\nCast:\n{cast}\n"
        f"Opening: {init.situation} ({init.location}, {init.time})\nOpen threads:\n{_bullets(init.open_threads)}"
    )


def render_scene_plan(plan: ScenePlan) -> str:
    events = "\n".join(f"{i}. {e}" for i, e in enumerate(plan.events, 1))
    return (
        f"Scene goal: {plan.scene_goal}\n"
        f"Location: {plan.location}\n"
        f"Outcome of the player's action: {plan.outcome}\n"
        f"Events, in order:\n{events}\n"
        f"Characters taking part: {', '.join(plan.involved_characters) or '(none)'}\n"
        f"Tension: {plan.tension}/10{' (pivotal scene)' if plan.pivotal else ''}\n"
        f"End on: {plan.ending_hook}\n"
        f"Notes: {plan.narrator_notes}"
    )


def render_npc_actions(actions: CharacterActions | None) -> str:
    if actions is None or not actions.characters:
        return "(no character notes for this scene)"
    return "\n".join(
        f"- {a.name}: wants {a.goal_in_scene}. Knows: {a.knows}. Feels: {a.feels}. Does: {a.action}. "
        f"Says: {a.says}.{' Hides: ' + a.hides + '.' if a.hides else ''}"
        for a in actions.characters
    )
