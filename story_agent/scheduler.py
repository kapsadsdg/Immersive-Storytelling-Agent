"""Scheduler (deterministic): decides which of the eight agents run on each turn.

Not every turn needs every agent. The Scheduler applies cheap, explainable
rules so that model calls are spent only where they add something:

  agent               runs when
  ------------------  ---------------------------------------------------------
  World Architect     the story is created
  Plot Planner        the story is created, the player redirects the plot, the
                      Chronicler records a major turn, or (stage 5, balanced and
                      cinematic) the player's choices closed off every planned node
  Intent Interpreter  the input is free-form; skipped for a picked suggestion
                      or the End command
  Scene Director      every scene
  Character Agent     cast members take part in the planned scene; and behind the scenes
                      (stage 4) for one offscreen character at an important moment
                      (tension >= 8, a death, a plot change; under cinematic also a
                      secret holder without a plan), never under fast, at most
                      NPC_PLAN_CALLS per turn and only within the call budget
  Narrator            every scene
  Narrative Critic    risk-triggered (stage 3): hard risks always (opening, ending,
                      rewrites, deaths, a possible secret reveal, anomalous drafts);
                      medium risks under the balanced strategy (turning points,
                      high tension, a scene that presses on someone's secret,
                      new people or places);
                      every scene under the cinematic strategy
  Chronicler          after every scene

Under the fast strategy an ordinary scene is planned by rule_scene_plan instead of
the Scene Director, and the Narrator voices the cast itself.

Every decision is written to a trace (ran or skipped, and why), which is saved
with the turn and shown in both interfaces.
"""

from __future__ import annotations

import re

from .config import AGENT_LABELS
from .models import AgentStep, PlotReport, RejectedEvent, Story
from .pacing import PacingReport
from .schemas import Chronicle, ChronicleDelta, IntentReading, ScenePlan

END_REQUEST = "I want the story to end now. Please conclude it."  # sent by the End button and /end
MAX_SCENE_CHARACTERS = 3
HIGH_TENSION = 8
_META_LEAK = re.compile(r"\b(the player|as an ai|language model|option [1-4]|suggested choices?)\b", re.I)
_NUMBERING = re.compile(r"^\s*\d+[.)]\s*")
_SECRET_PRESSURE = re.compile(r"\b(secret\w*|reveal\w*|confess\w*|truth|hidden|hides?|lies|lying|lied|"
                              r"expose\w*|admit\w*|unmask\w*)\b", re.I)
_DEATH = re.compile(r"\b(dies|died|dead|death|killed|kills|murder\w*|slain|corpse|stabbed to death)\b", re.I)
_STOP = {"that", "this", "with", "from", "have", "they", "their", "them", "were", "what", "when", "will", "would",
         "about", "into", "only", "than", "then", "there", "which", "while", "your", "been", "also", "himself",
         "herself", "itself", "because", "never", "always", "every", "after", "before", "once"}

SKIP_REASONS = {
    "world_architect": "Runs only when a story is created.",
    "plot_planner": "No major plot turn this turn.",
    "intent_interpreter": "Not needed this turn.",
    "scene_director": "No scene was written this turn.",
    "character_agent": "No important character took part.",
    "narrator": "No scene was written this turn.",
    "narrative_critic": "Not a key moment, and the draft showed no anomaly.",
    "chronicler": "No scene was written this turn.",
}


class TurnTrace:
    """Collects which agents ran or were skipped during one turn, with reasons."""

    def __init__(self) -> None:
        self.steps: list[AgentStep] = []
        self.notes: list[str] = []

    def ran(self, agent: str, reason: str) -> None:
        self.steps.append(AgentStep(agent=agent, ran=True, reason=reason))

    def skipped(self, agent: str, reason: str) -> None:
        self.steps.append(AgentStep(agent=agent, ran=False, reason=reason))

    def note(self, text: str) -> None:
        """A dispatch remark that is not about one agent running (strategy, budget, skipped repair)."""
        self.notes.append(text)

    def complete(self) -> list[AgentStep]:
        """The full trace: every agent appears at least once, skipped ones with a default reason."""
        present = {s.agent for s in self.steps}
        missing = [AgentStep(agent=a, ran=False, reason=SKIP_REASONS[a]) for a in AGENT_LABELS if a not in present]
        return self.steps + missing

    def summary(self) -> dict[str, list[str]]:
        steps = self.complete()
        ran = list(dict.fromkeys(AGENT_LABELS[s.agent] for s in steps if s.ran))
        skipped = [AGENT_LABELS[s.agent] for s in steps if not s.ran and AGENT_LABELS[s.agent] not in ran]
        return {"ran": ran, "skipped": list(dict.fromkeys(skipped))}


def _normalise(text: str) -> str:
    return _NUMBERING.sub("", text).strip().strip(".!?").casefold()


def blank_reading(**fields) -> IntentReading:
    base = dict(intent_type="action", interpreted_intent="", player_action="", action="advance", rationale="",
                clarifying_question="", clarifying_options=[], revision_scope="none", revision_instructions="",
                plot_change_request="")
    base.update(fields)
    return IntentReading(**base)


def fast_intent(story: Story, player_input: str) -> IntentReading | None:
    """Readings for simple instructions, so the Intent Interpreter can be skipped."""
    text = player_input.strip()
    if text == END_REQUEST:
        return blank_reading(intent_type="end_request", interpreted_intent="End the story now.", action="conclude",
                             rationale="The player used the End command.")
    target = _normalise(text)
    for choice in story.choices:
        if target and _normalise(choice) == target:
            return blank_reading(interpreted_intent=choice, player_action=choice,
                                 rationale="The player picked a suggested choice, so no interpretation was needed.")
    return None


def scene_characters(story: Story, plan: ScenePlan) -> list[str]:
    """Cast members the Character Agent should play: named in the plan, known to the story, at most three."""
    cast = {c.name.lower(): c.name for c in story.characters}
    names: list[str] = []
    for raw in plan.involved_characters:
        name = cast.get(raw.strip().lower())
        if name and name not in names:
            names.append(name)
    return names[:MAX_SCENE_CHARACTERS]


def critic_reason(mode: str, plan: ScenePlan, text: str) -> str:
    """Why the Narrative Critic should review this draft, or an empty string if it should not."""
    if mode == "opening":
        return "The opening sets up the whole story."
    if mode == "ending":
        return "The ending is a key moment."
    if mode == "revision":
        return "Rewritten scenes are always checked."
    if plan.pivotal:
        return "The Scene Director marked this scene as a turning point."
    if plan.tension >= HIGH_TENSION:
        return f"High-tension scene ({plan.tension}/10)."
    words = len(text.split())
    if words < 80:
        return f"Anomaly: the draft is unusually short ({words} words)."
    if words > 900:
        return f"Anomaly: the draft is unusually long ({words} words)."
    if _META_LEAK.search(text):
        return "Anomaly: the draft seems to break the fourth wall."
    return ""


def replan_reason(chronicle: Chronicle | ChronicleDelta, ending: bool) -> str:
    """Why the Plot Planner should re-plan after a scene, or an empty string."""
    if not ending and chronicle.major_turn:
        return "The Chronicler recorded a major plot turn that the outline no longer fits."
    return ""


def plot_replan_reason(story: Story, plot: PlotReport | None, strategy: str) -> str:
    """Stage 5: the player's choices made the planned plot nodes impossible and nothing the Planner proposed is
    left ahead. Balanced and cinematic turns re-plan the future (fast ones go on with the outline beat)."""
    if strategy in ("fast", "baseline") or plot is None or not plot.invalidated or story.status == "concluded":
        return ""
    graph = story.outline.graph
    if any(n.origin == "planner" for n in graph.open_nodes(kind="event")):
        return ""
    titles = [n.title for i in plot.invalidated if (n := graph.find(i)) is not None]
    return f"The player's choices closed off the planned plot ({'; '.join(titles)}). Plan what could come next."


# --------------------------------------------------------------------------- stage 3: risk and cheap plans


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z'-]{3,}", text.casefold()) if w not in _STOP}


def secret_exposure(story: Story, text: str) -> str:
    """Name of a cast member whose secret the draft seems to spell out, or an empty string.

    A cheap lexical check: most of the secret's distinctive words (at least two) appear in the draft.
    It can miss paraphrases and flag innocent overlaps; it only decides whether the Critic looks closer.
    """
    words = _content_words(text)
    for c in story.characters:
        secret = _content_words(c.secret)
        if len(secret) >= 2 and len(secret & words) / len(secret) >= 0.6:
            return c.name
    return ""


def review_reason(story: Story, mode: str, plan: ScenePlan, text: str, policy: str) -> str:
    """Why the Narrative Critic should review this draft under the given policy (hard | risk | always).

    Hard risks are reviewed under every policy; medium risks under "risk" and "always"; "always" reviews
    every scene. The deterministic state validation runs on every turn regardless.
    """
    if policy == "legacy":  # the pre-stage-3 rule, kept for before/after evaluations
        return critic_reason(mode, plan, text)
    hard = critic_reason(mode, plan, text) if mode in ("opening", "ending", "revision") else ""
    if not hard and _DEATH.search(" ".join(plan.events) + " " + plan.outcome + " " + text):
        hard = "A death may happen in this scene."
    if not hard and plan.pivotal:
        hard = "The Scene Director marked this scene as a turning point."
    if not hard:
        exposed = secret_exposure(story, text)
        if exposed:
            hard = f"The draft may reveal {exposed}'s secret."
    if not hard:
        anomaly = critic_reason("advance", plan.model_copy(update={"pivotal": False, "tension": 0}), text)
        hard = anomaly  # length and fourth-wall anomalies
    if hard or policy == "hard":
        return hard
    medium = critic_reason(mode, plan, text)  # turning point, high tension
    cast = {c.name.casefold(): c for c in story.characters}
    if not medium and _SECRET_PRESSURE.search(" ".join([plan.scene_goal, plan.outcome, *plan.events])):
        holders = [cast[n.casefold()].name for n in plan.involved_characters
                   if n.casefold() in cast and cast[n.casefold()].secret]
        if holders:
            medium = f"The scene presses on a secret held by {', '.join(holders)}."
    if not medium:
        known = set(cast) | {c.name.casefold() for c in story.state.characters} | {story.protagonist.name.casefold()}
        new = [n for n in plan.involved_characters if n.strip() and n.casefold() not in known]
        if new:
            medium = f"A new character appears: {', '.join(new)}."
    if not medium:
        places = {loc.name.casefold() for loc in story.world.locations} | {story.state.location.casefold()}
        if plan.location.strip() and plan.location.casefold() not in places:
            medium = f"A new place appears: {plan.location}."
    if medium:
        return medium
    if policy == "always":
        return "The cinematic strategy reviews every scene."
    return ""


def rule_scene_plan(story: Story, *, mode: str, pacing: PacingReport, player_action: str, guidance: str = ""
                    ) -> ScenePlan:
    """A scene plan built by rules, for ordinary scenes under the fast strategy (no Scene Director call).

    It carries the player's action, the current beat and the pacing target; the Narrator fills in the rest.
    """
    beat = pacing.beat
    action = player_action.strip() or guidance.strip() or "The protagonist takes in the situation."
    present = [n for n in story.state.present_characters
               if any(c.name.casefold() == n.casefold() for c in story.characters)]
    goal = f"Advance the beat '{beat.title}': {beat.description}" if beat else "Bring the story toward its end."
    return ScenePlan(
        scene_goal=goal,
        location=story.state.location,
        outcome=f"The protagonist's action plays out with believable consequences: {action}",
        events=[f"The protagonist: {action}",
                "The world and anyone present react, true to what they know and want.",
                "A new detail or complication points toward the current beat."],
        involved_characters=present[:MAX_SCENE_CHARACTERS],
        pivotal=False,
        tension=pacing.tension_target,
        ending_hook="A moment that invites the protagonist's next move.",
        narrator_notes=f"{story.world.narrative_style} Voice the characters present yourself; keep their secrets."
                       + (f" Direction: {guidance}" if guidance and guidance != action else ""),
    )


# Rejections that mean the prose itself describes something impossible; a rewrite can fix those.
# Others (thread bookkeeping, tension, the turn counter) are recording slips: dropping them is enough.
REPAIRABLE_EVENTS = {"item_transferred", "character_died", "character_revived", "character_entered",
                     "character_left", "character_introduced", "knowledge_gained", "memory_recorded",
                     "time_advanced", "character_status_set", "disposition_set", "location_changed"}


def repairable(rejected: list[RejectedEvent]) -> list[RejectedEvent]:
    return [r for r in rejected if r.type in REPAIRABLE_EVENTS]


_META_WORDS = re.compile(
    r"\b(revise|rewrite|retcon|undo|instead|change|plot|story|chapter|outline|end|ending|finish|stop|quit|"
    r"restart|again|narrator|player|go back|what if|please|can you|could you|let me)\b", re.I)
_FIRST_PERSON = re.compile(r"^\s*(i|i'm|i'll|i've|we)\b", re.I)


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def touches_world_rules(story: Story, text: str) -> bool:
    """True if the text shares a distinctive word (roughly stemmed) with any fixed world rule."""
    action = {_stem(w) for w in _content_words(text)}
    rules = {_stem(w) for rule in story.world.world_rules for w in _content_words(rule)}
    return bool(action & rules)


def plain_action_intent(story: Story, player_input: str) -> IntentReading | None:
    """A reading for a plain first-person in-story action, so the fast strategy can skip the Intent
    Interpreter. Anything that might be a request to the system - a question, a rewrite, an ending, a
    plot change, a very short or very long input - returns None and goes to the model as before."""
    text = player_input.strip()
    words = len(text.split())
    if not (3 <= words <= 40) or "?" in text or not _FIRST_PERSON.match(text) or _META_WORDS.search(text):
        return None
    if touches_world_rules(story, text):
        return None  # the Intent Interpreter decides whether the move conflicts with a fixed rule
    return blank_reading(interpreted_intent=text, player_action=text,
                         rationale="A plain in-story action; the fast strategy reads it without a model call.")


def npc_planning_candidates(story: Story, strategy: str, *, limit: int = 1, plot_changed: bool = False
                            ) -> list[tuple[str, str]]:
    """Offscreen characters whose next move deserves a Character Agent call this turn, with the reason.

    Everyone else follows world_sim's rules. Only cast members (who have a motivation, and maybe a
    secret) are considered, only when alive and away from the protagonist, and not while a plan the
    model made for them is still pending."""
    if strategy in ("fast", "baseline") or limit <= 0 or story.status == "concluded":
        return []
    s = story.state
    turn_id = f"turn_{s.turn:03d}"
    died = any(e.type == "character_died" and e.turn_id == turn_id for e in story.event_log)
    moment = ("A death changes everyone's plans." if died else
              f"A turning point (tension {s.tension})." if s.tension >= HIGH_TENSION else
              "The story's direction changed." if plot_changed else "")
    pending_model = {x.actor.casefold() for x in s.scheduled if x.origin == "model"}
    last_text = story.segments[-1].text.casefold() if story.segments else ""
    found = []
    for c in story.characters:
        st = s.find_character(c.name)
        if st is None or not st.alive or any(p.casefold() == c.name.casefold() for p in s.present_characters):
            continue
        if c.name.casefold() in pending_model:
            continue
        if moment:
            found.append((c, moment))
        elif strategy == "cinematic" and c.secret and not st.plan:
            found.append((c, "A character with a secret has no plan yet."))
    found.sort(key=lambda x: (not x[0].secret, x[0].name.casefold() not in last_text, x[0].name.casefold()))
    return [(c.name, f"{why} {c.name} decides what to do next, behind the scenes.") for c, why in found[:limit]]
