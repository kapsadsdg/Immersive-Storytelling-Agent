"""Turn strategies (roadmap 3.2): how much model work a turn may spend.

    strategy   design budget  Scene Director         Character Agent           Critic             repairs
    ---------  -------------  ---------------------  ------------------------  -----------------  -------
    fast       2-3 calls      rules for ordinary,    not called (the Narrator  hard risks only    0
                              low-risk scenes;       voices the cast)
                              model otherwise
    balanced   3-5 calls      model                  one call per character    risk-triggered     1
               (default)                             with private context,
                                                     others batched
    cinematic  5-8 calls      model                  one call per character    every scene        2

"auto" picks one per turn: fast for low-risk turns (a picked suggestion, or plain input with nobody from
the cast named, in a calm part of the story), cinematic for high-risk turns (climax beats, high tension,
confrontations, deaths, secrets being pushed), balanced otherwise.

Budgets are design targets, not promises: retries, the Intent Interpreter and repairs can add calls. The
hard per-turn limit (max_calls) is a cost ceiling: optional steps (critic, rewrite, repair, re-plan,
character calls) are skipped before it is reached; a required call beyond it fails the turn, uncommitted.
No strategy ever skips the deterministic state validation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .models import Story
from .pacing import PacingReport

StrategyName = Literal["fast", "balanced", "cinematic", "baseline"]
STRATEGY_CHOICES = ("fast", "balanced", "cinematic", "auto")


@dataclass(frozen=True)
class Strategy:
    name: StrategyName
    design_calls: tuple[int, int]
    max_calls: int
    rule_scene_plan: bool  # ordinary scenes planned by rules instead of the Scene Director
    character_calls: Literal["off", "grouped", "separate"]
    critic: Literal["hard", "risk", "always", "legacy"]
    repairs: int
    critic_rewrite: bool = True
    parallel_record: bool = True  # the Chronicler records while the Critic reviews (both read the draft)


STRATEGIES: dict[str, Strategy] = {
    "fast": Strategy("fast", (2, 3), max_calls=6, rule_scene_plan=True, character_calls="off", critic="hard",
                     repairs=0),
    "balanced": Strategy("balanced", (3, 5), max_calls=9, rule_scene_plan=False, character_calls="grouped",
                         critic="risk", repairs=1),
    "cinematic": Strategy("cinematic", (5, 8), max_calls=14, rule_scene_plan=False, character_calls="separate",
                          critic="always", repairs=2),
    # The dispatch rules as they were before stage 3, kept only so evaluations can compare against them.
    # Not selectable through STORY_STRATEGY.
    "baseline": Strategy("baseline", (3, 6), max_calls=99, rule_scene_plan=False, character_calls="grouped",
                         critic="legacy", repairs=0, parallel_record=False),
}

_HIGH_RISK_INPUT = re.compile(r"\b(confront|accuse|betray|kill|attack|reveal|confess|die|duel|sacrifice)\w*", re.I)


def high_risk_input(text: str) -> bool:
    """A move that may change the story for good (used to keep the Scene Director even in fast mode)."""
    return bool(_HIGH_RISK_INPUT.search(text))


def cast_named(story: Story, text: str) -> list[str]:
    low = text.casefold()
    return [c.name for c in story.characters if c.name.casefold() in low]


def choose(setting: str, story: Story, *, player_input: str, mode: str, pacing: PacingReport,
           picked_suggestion: bool) -> tuple[Strategy, str]:
    """The strategy for this turn and why. `setting` is fast | balanced | cinematic | auto."""
    if setting in STRATEGIES:
        return STRATEGIES[setting], f"Configured strategy: {setting}."
    beat = story.outline.current_beat()
    climax = (beat is not None and beat.tension_target >= 8) or pacing.must_conclude or (
        pacing.should_wrap_beat and pacing.phase == "climax and resolution")
    if mode in ("ending", "revision", "opening") or climax:
        return STRATEGIES["cinematic"], "Key moment (opening, ending, rewrite or climax)."
    if high_risk_input(player_input):
        return STRATEGIES["cinematic"], "The move may change the story for good."
    if story.state.tension >= 7:
        return STRATEGIES["balanced"], "Tension is high."
    if cast_named(story, player_input):
        return STRATEGIES["balanced"], "A cast member is addressed directly."
    if picked_suggestion or len(player_input.split()) <= 25:
        return STRATEGIES["fast"], "An ordinary, low-risk move."
    return STRATEGIES["balanced"], "A long or complex move."
