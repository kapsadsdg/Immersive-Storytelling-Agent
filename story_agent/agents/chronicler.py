"""Chronicler: after each scene, reports what changed - movements, time, items, who learned what and how,
relationships, deaths, threads - plus key events and the long-term summary.

Runs after every finished scene. It returns a ChronicleDelta, never a whole new state: the
State Manager turns the delta into events, the validator checks them, and only accepted
events change the state. Anything the delta leaves out stays as it was.
"""

from __future__ import annotations

from ..context import render_cast, render_character_minds, render_events, render_outline, render_state, render_world
from ..llm.base import CACHE_BREAK, LLMClient
from ..plot_graph import render_nodes
from ..models import Story
from ..prompts import CHRONICLER_SYSTEM
from ..schemas import ChronicleDelta


def render_holdings(story: Story) -> str:
    """Who holds what and who is alive, so the Chronicler can report legal item moves."""
    lines = [f"- protagonist ({story.protagonist.name}): {', '.join(story.state.inventory) or '(nothing)'}"]
    for c in story.state.characters:
        life = "" if c.alive else " [DEAD]"
        lines.append(f"- {c.name}{life}: {', '.join(c.inventory) or '(nothing known)'}")
    return "\n".join(lines)


def _render_corrections(corrections: list[str] | None) -> str:
    if not corrections:
        return ""
    lines = "\n".join(f"- {c}" for c in corrections)
    return ("=== CHANGES REJECTED IN THE LAST RECORD OF THIS SCENE ===\n"
            "The story's state could not accept these. Report them only if the rewritten scene now shows them "
            f"happening in a way the state allows.\n{lines}\n\n")


class Chronicler:
    role = "chronicler"

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def record(self, story: Story, segment_text: str, player_action: str, mode: str, *,
               corrections: list[str] | None = None) -> ChronicleDelta:
        """`corrections` are the validator's reasons for changes it rejected in the previous record of this
        scene (stage 3 local repair), so the Chronicler does not report them again. They also make the
        prompt differ from the first record, so the response cache cannot replay the rejected answer."""
        beat = story.outline.current_beat()
        beat_line = f"{beat.id} '{beat.title}': {beat.description}" if beat else "(none - story resolving)"
        action = player_action.strip() or (
            "(story opening)" if mode == "opening" else "(no direct action: the story moves on)")
        threads = "\n".join(f"- {t}" for t in story.state.open_threads) or "(none)"
        prompt = (
            f"=== WORLD BIBLE ===\n{render_world(story.world)}\n\n"
            f"=== CAST ===\n{render_cast(story)}{CACHE_BREAK}"
            f"=== CURRENT STATE ===\n{render_state(story.state)}\n\n"
            f"=== WHO HOLDS WHAT ===\n{render_holdings(story)}\n\n"
            f"=== OPEN THREADS (resolve them by repeating them exactly) ===\n{threads}\n\n"
            f"=== WHAT EACH CHARACTER KNOWS AND REMEMBERS ===\n{render_character_minds(story.state.characters)}\n\n"
            f"=== OUTLINE ===\n{render_outline(story.outline)}\n\n"
            f"CURRENT BEAT: {beat_line}\n\n"
            f"=== PLOT NODES (list in nodes_reached only those this scene achieved) ===\n"
            f"{render_nodes(story, for_chronicler=True)}\n\n"
            f"=== KEY EVENTS SO FAR ===\n{render_events(story.events)}\n\n"
            f"PLAYER ACTION: {action}\n"
            f"SEGMENT TYPE: {mode}\n\n"
            f"=== NEW SCENE ===\n{segment_text}\n\n"
            f"{_render_corrections(corrections)}"
            "Report only what changed in this scene."
        )
        return self.llm.structured(role=self.role, system=CHRONICLER_SYSTEM, prompt=prompt, schema=ChronicleDelta)
