"""Play modes (roadmap stage 6, deterministic): what the player's input is allowed to mean.

  reader     The default. An in-story action or line of dialogue, or a request to the system ("rewrite that",
             "end the story"), read by the Scheduler or the Intent Interpreter exactly as before.
  character  Words or a gesture toward ONE character in the scene. Always an in-story action, never a
             command: the Intent Interpreter does not run, nothing is rolled back or re-planned. Only that
             character takes part through the Character Agent, with their own knowledge (audience
             character:<name>); no other character's private context is in that call.
  director   An instruction from outside the story. "style" and "pacing" change the director's standing notes
             (Story.direction: how the story is told, never what is true in it). "scene" stages the next scene
             now; whatever changes in the world goes through the Chronicler, the validator and the event log
             like any scene. "plot" asks the Plot Planner to re-plan what has not happened yet.

Every mode runs inside the same turn transaction and commits a new version (with a checkpoint), so a director's
note can be undone by restoring or forking an earlier version like anything else.
"""

from __future__ import annotations

from typing import get_args

from .models import MAX_STYLE_NOTE, DirectorCommand, PacingSetting, PlayMode, Story
from .scheduler import blank_reading
from .schemas import IntentReading

MODES: tuple[str, ...] = get_args(PlayMode)
DIRECTOR_COMMANDS: tuple[str, ...] = get_args(DirectorCommand)
PACING_SETTINGS: tuple[str, ...] = tuple(p for p in get_args(PacingSetting) if p)
CLEAR_WORDS = ("normal", "default", "plan", "reset", "clear", "none", "off")  # "back to the default"
MAX_INPUT = 2000


class ModeError(ValueError):
    """The request does not fit its mode (unknown mode, nobody to talk to, a bad director command)."""


def talk_targets(story: Story) -> list[str]:
    """Characters the player can talk with in character mode: alive and in the scene with the protagonist."""
    out = []
    for name in story.state.present_characters:
        state = story.state.find_character(name)
        if (state is None or state.alive) and name.strip() and name not in out:
            out.append(name.strip())
    return out


def check(story: Story, *, mode: str, text: str, target: str = "", command: str = "") -> tuple[str, str]:
    """Validate a request before any work starts. Returns (target, value): the canonical name of the character
    spoken to, or the director command and its normalised value. Raises ModeError with a message for the player.
    """
    text = text.strip()
    if mode not in MODES:
        raise ModeError(f"Unknown mode {mode!r}. Use one of: {', '.join(MODES)}.")
    if len(text) > MAX_INPUT:
        raise ModeError(f"The input is longer than {MAX_INPUT} characters.")
    if mode == "reader":
        return "", text
    if mode == "character":
        wanted = target.strip().casefold()
        if not wanted:
            raise ModeError("Choose the character you want to talk with.")
        if not text:
            raise ModeError("Say something to them.")
        for name in talk_targets(story):
            state = story.state.find_character(name)
            if name.casefold() == wanted or (state is not None and state.id and state.id == target.strip()):
                return name, text
        known = story.state.find_character(target)
        if known is not None and not known.alive:
            raise ModeError(f"{known.name} can no longer answer.")
        here = ", ".join(talk_targets(story)) or "no one"
        raise ModeError(f"{target.strip()} is not here. You can talk with: {here}.")
    # director
    if command not in DIRECTOR_COMMANDS:
        raise ModeError(f"Unknown director command {command!r}. Use one of: {', '.join(DIRECTOR_COMMANDS)}.")
    if command == "pacing":
        value = text.casefold()
        if value in CLEAR_WORDS or value == "":
            return command, ""
        if value not in PACING_SETTINGS:
            raise ModeError(f"Pacing must be one of: {', '.join(PACING_SETTINGS)} (or 'normal').")
        return command, value
    if command == "style":
        if len(text) > MAX_STYLE_NOTE:
            raise ModeError(f"Keep the style note under {MAX_STYLE_NOTE} characters.")
        return command, "" if text.casefold() in CLEAR_WORDS else text  # "clear" (or nothing) clears the note
    if not text:
        raise ModeError("Describe what should happen." if command == "scene" else "Describe the new direction.")
    return command, text


def character_reading(target: str, text: str) -> IntentReading:
    """The reading of a character-mode turn: in-story words to one character, decided without a model call."""
    action = f"(Speaking with {target}) {text.strip()}"
    return blank_reading(interpreted_intent=action, player_action=action,
                         rationale=f"Character mode: the player talks with {target}; the input is in-story "
                                   "speech, never a command.")


def character_guidance(target: str) -> str:
    return (f"Character mode: the player is talking with {target}. Keep the scene to the protagonist and {target}: "
            f"an unhurried exchange. {target} answers only from what they know, want and feel; anyone else present "
            "stays in the background. No new character joins.")


def director_scene_guidance(text: str) -> str:
    return (f"The director (the player, speaking from outside the story) asks for this scene: {text.strip()} "
            "Stage it inside the world's fixed rules and the established facts; where the request would break them, "
            "stage the nearest thing the world allows. The protagonist does not act on their own initiative beyond "
            "what the direction implies.")
