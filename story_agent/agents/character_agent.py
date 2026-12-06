"""Character Agent: plays the important non-player characters in a scene.

Runs only when the Scene Director's plan involves cast members. Each character is played
from their own goals, knowledge, memories and relationship with the protagonist.

Permission isolation (roadmap 2.8 / 4.6): a character's private knowledge, memories and
secret are never put in a prompt that plays another character. When several characters take
part and any of them holds private information, each is played in a separate call that only
contains their own private context plus memory retrieved with their own permissions
(audience "character:<name>"). Only characters with nothing private are batched together.
The separate calls are independent, so the engine runs them in parallel (stage 3); the merged
result is always in the order the characters were named, whatever order the calls finish in.
The cinematic strategy plays every character in its own call ("separate").

Behind the scenes (stage 4), plan_next() asks what one offscreen character means to do next. Its
prompt holds only that character's private context. The answer is a proposal; world_sim executes it
deterministically and the validator checks it. The engine calls it only at important moments
(scheduler.npc_planning_candidate), at most once per turn and within the turn's call budget.
"""

from __future__ import annotations

from typing import Callable

from ..context import render_character_minds, render_scene_plan, render_world
from ..llm.base import CACHE_BREAK, LLMClient
from ..llm.cache import audience
from ..memory import recall, render_recall
from ..models import Story
from ..prompts import CHARACTER_AGENT_SYSTEM, CHARACTER_PLAN_SYSTEM
from ..schemas import CharacterActions, NPCPlanProposal, ScenePlan

# Runs a list of zero-argument jobs and returns their results in the same order.
Runner = Callable[[list[Callable[[], CharacterActions]]], list[CharacterActions]]


def has_private_context(story: Story, name: str) -> bool:
    cast = next((c for c in story.characters if c.name.casefold() == name.casefold()), None)
    state = story.state.find_character(name)
    return bool((cast and (cast.secret or cast.motivation)) or (state and (
        state.knowledge or state.memories or state.goal or state.plan or state.mood or state.relations)))


def plan_calls(story: Story, names: list[str], grouping: str = "grouped") -> list[list[str]]:
    """Group the characters into calls: one call per character with private context, the rest together
    ("grouped"), or one call per character ("separate")."""
    if len(names) <= 1:
        return [names] if names else []
    if grouping == "separate":
        return [[n] for n in names]
    private = [[n] for n in names if has_private_context(story, n)]
    shared = [n for n in names if not has_private_context(story, n)]
    return private + ([shared] if shared else [])


class CharacterAgent:
    role = "character_agent"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def prompt_for(self, story: Story, plan: ScenePlan, names: list[str]) -> str:
        wanted = {n.lower() for n in names}
        profiles = "\n".join(
            f"- {c.name} ({c.role}): {c.description} Wants: {c.motivation} Secret: {c.secret or '(none)'}"
            for c in story.characters if c.name.lower() in wanted
        )
        recalled = ""
        if len(names) == 1:
            items = recall(story, f"{plan.scene_goal} {' '.join(plan.events)}", audience=f"character:{names[0]}",
                           role=self.role, entities=names)
            recalled = f"=== WHAT {names[0].upper()} REMEMBERS THAT MATTERS HERE ===\n{render_recall(items)}\n\n"
        return (
            f"=== WORLD ===\n{render_world(story.world)}{CACHE_BREAK}"
            f"PROTAGONIST (played by the player, never by you): {story.protagonist.name}\n\n"
            f"=== CHARACTERS YOU PLAY ===\n{profiles}\n\n"
            f"=== WHAT THEY KNOW AND REMEMBER ===\n{render_character_minds(story.state.characters, names)}\n\n"
            f"{recalled}"
            f"=== THE SCENE ===\n{render_scene_plan(plan)}\n\n"
            f"Story so far: {story.state.summary or '(just beginning)'}\n\n"
            f"CHARACTERS TO PLAY: {', '.join(names)}\n"
            "For each of them, decide what they want, know, feel, do, say and hide in this scene."
        )

    def act(self, story: Story, plan: ScenePlan, names: list[str], run: Runner | None = None, *,
            grouping: str = "grouped") -> CharacterActions:
        groups = plan_calls(story, names, grouping)

        def call(group: list[str]) -> CharacterActions:
            who = f"character:{group[0]}" if len(group) == 1 else "characters:" + ",".join(group)
            with audience(who):  # part of the response-cache key: answers never cross permission boundaries
                return self.llm.structured(role=self.role, system=CHARACTER_AGENT_SYSTEM,
                                           prompt=self.prompt_for(story, plan, group), schema=CharacterActions)

        jobs = [lambda g=g: call(g) for g in groups]
        results = run(jobs) if run is not None else [job() for job in jobs]
        merged = [a for r in results for a in r.characters]
        order = {n.casefold(): i for i, n in enumerate(names)}
        merged.sort(key=lambda a: order.get(a.name.casefold(), len(order)))  # stable, independent of call order
        return CharacterActions(characters=merged)

    def plan_next(self, story: Story, name: str) -> NPCPlanProposal:
        """What `name` means to do next, offscreen. Only their own private context is in the prompt."""
        from ..world_sim import WorldClock, known_places, whereabouts

        cast = next((c for c in story.characters if c.name.casefold() == name.casefold()), None)
        state = story.state.find_character(name)
        profile = (f"- {cast.name} ({cast.role}): {cast.description} Wants: {cast.motivation} "
                   f"Secret: {cast.secret or '(none)'}") if cast else f"- {name}"
        where = whereabouts(story.state, state) if state else ""
        items = recall(story, f"{name} {state.goal if state else ''} {story.state.situation}",
                       audience=f"character:{name}", role=self.role, entities=[name])
        prompt = (
            f"=== WORLD ===\n{render_world(story.world)}{CACHE_BREAK}"
            f"PROTAGONIST (played by the player; never decide for them): {story.protagonist.name}\n\n"
            f"=== THE CHARACTER ===\n{profile}\n\n"
            f"=== WHAT THEY KNOW, FEEL AND INTEND ===\n{render_character_minds(story.state.characters, [name])}\n\n"
            f"=== WHAT {name.upper()} REMEMBERS THAT MATTERS NOW ===\n{render_recall(items)}\n\n"
            f"NOW: {WorldClock(story.state.clock_minutes).label()} ({story.state.time}). "
            f"{name} is at: {where or '(unknown)'}.\n"
            f"KNOWN PLACES: {'; '.join(known_places(story))}\n\n"
            f"CHARACTER TO PLAN FOR: {name}\n"
            "What does this character do next, on their own?"
        )
        with audience(f"character:{name}"):
            return self.llm.structured(role=self.role, system=CHARACTER_PLAN_SYSTEM, prompt=prompt,
                                       schema=NPCPlanProposal)
