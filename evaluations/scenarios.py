"""Fixed evaluation scenarios (roadmap task 0.7).

Each scenario is a short scripted session. In offline mode the mock model plays it, and
`delta` scripts what the Chronicler reports for a step, so every validator path can be hit on
purpose. In real-model mode only the player inputs are used and the scenario's
`real_checks` (model-independent invariants) are applied; scripted deltas are ignored.

Categories required by the roadmap: ordinary dialogue, item handoff, secret, conflict,
location change, time passing, foreshadowing payoff, unexpected player choice, long memory,
failure and rollback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from story_agent.schemas import ChronicleDelta, ItemMove, KnowledgeGain


def delta(**overrides) -> ChronicleDelta:
    """A ChronicleDelta that changes nothing except what is passed in."""
    base = dict(location="", time_label="", minutes_passed=0, situation="The scene ends.", protagonist_condition="",
                item_moves=[], new_characters=[], characters_entered=[], characters_left=[], character_changes=[],
                knowledge_gained=[], threads_opened=[], threads_resolved=[], tension=5, summary="The story continues.",
                new_key_events=[], beat_completed=False, major_turn=False,
                suggested_choices=["Climb the tower", "Question Old Marsh", "Walk into the fog"], nodes_reached=[])
    base.update(overrides)
    return ChronicleDelta(**base)


@dataclass
class Step:
    player_input: str
    delta: ChronicleDelta | None = None  # offline only: what the Chronicler reports for this step
    fail_role: str = ""  # offline only: make this agent's next call fail (fault injection)
    expect_error: bool = False
    # Stage 6: the play mode of the step (reader | character | director), its target and director command.
    mode: str = "reader"
    target: str = ""
    command: str = ""


@dataclass
class Context:
    """What a check can inspect after a scenario has run."""

    story: object
    storage: object
    results: list = field(default_factory=list)  # TurnResult per successful step
    errors: list = field(default_factory=list)  # (step index, exception type name) per failed step
    snapshots: list = field(default_factory=list)  # story version + state before each step
    calls_per_step: list = field(default_factory=list)
    strategy: str = "balanced"  # the turn strategy the engine ran with


Check = Callable[[Context], list[str]]


@dataclass
class Scenario:
    name: str
    category: str
    description: str
    steps: list[Step]
    checks: list[Check] = field(default_factory=list)  # offline: exact expectations
    real_checks: list[Check] = field(default_factory=list)  # both modes: invariants
    long_story: bool = False  # raise the pacing limit so the story is not concluded early


# --------------------------------------------------------------------------- reusable checks


def replay_matches(ctx: Context) -> list[str]:
    from story_agent.state_reducer import replay

    s = ctx.story
    return [] if replay(s.initial_state, s.event_log) == s.state else ["replaying the event log does not reproduce the state"]


def saved_matches_memory(ctx: Context) -> list[str]:
    s = ctx.story
    return [] if ctx.storage.load(s.id) == s else ["the saved story differs from the one in memory"]


def no_secret_in_player_view(ctx: Context) -> list[str]:
    import json

    from story_agent.views import player_view

    view = json.dumps(player_view(ctx.story), ensure_ascii=False)
    leaks = [c.name for c in ctx.story.characters if c.secret and c.secret in view]
    return [f"secret of {', '.join(leaks)} visible to the player"] if leaks else []


def world_within_rules(ctx: Context) -> list[str]:
    """Stage 4: the world behind the scenes never acts on the protagonist and stays within its limits."""
    from story_agent.models import MAX_FIRED_PER_TURN, MAX_PENDING_WORLD_EVENTS, PROTAGONIST_ID

    s = ctx.story
    problems = []
    if any(e.visibility == "offscreen" and PROTAGONIST_ID in (e.actor_id, e.target_id) for e in s.event_log):
        problems.append("an offscreen event involves the protagonist")
    if len(s.state.scheduled) > MAX_PENDING_WORLD_EVENTS:
        problems.append("too many pending world events")
    if any(d.world and len(d.world.fired) > MAX_FIRED_PER_TURN for d in s.decisions):
        problems.append("too many world events fired in one turn")
    return problems


def plans_stay_private(ctx: Context) -> list[str]:
    """Stage 5: plot plans and restore points never reach the player; the story graph stays within its limits."""
    import json

    from story_agent.models import MAX_GRAPH_NODES, MAX_LOOKAHEAD, MAX_OPEN_ENDINGS
    from story_agent.views import player_view

    s, problems = ctx.story, []
    view = json.dumps(player_view(s), ensure_ascii=False)
    if any(key in view for key in ('"graph"', '"preconditions"', '"checkpoints"')):
        problems.append("plot plans or restore points are visible to the player")
    g = s.outline.graph
    if len(g.open_nodes(kind="event")) > MAX_LOOKAHEAD or len(g.open_nodes(kind="ending")) > MAX_OPEN_ENDINGS \
            or len(g.nodes) > MAX_GRAPH_NODES:
        problems.append("the story graph exceeds its limits")
    return problems


def restores_match(ctx: Context) -> list[str]:
    """Stage 5: every recorded version that still has a restore point rebuilds to exactly the recorded state."""
    from story_agent.branching import restore

    s = ctx.story
    bad = [version for version, state in ctx.snapshots
           if any(c.version == version for c in s.checkpoints) and restore(s, version).state != state]
    return [f"restoring version(s) {bad} does not give the state recorded then"] if bad else []


INVARIANTS: list[Check] = [replay_matches, saved_matches_memory, no_secret_in_player_view, world_within_rules,
                           plans_stay_private, restores_match]


def _state(ctx: Context):
    return ctx.story.state


def _rejected(ctx: Context) -> list:
    return [r for d in ctx.story.decisions if d.validation for r in d.validation.rejected]


# --------------------------------------------------------------------------- scenarios


def _long_memory() -> Scenario:
    steps = [Step("I search the lamp room", delta(threads_opened=["Who rang the bell at midnight?"],
                                                  item_moves=[ItemMove(item="tide chart", from_owner="world",
                                                                       to_owner="protagonist")]))]
    steps += [Step(f"I keep watch, hour {i}", delta(minutes_passed=60)) for i in range(2, 29)]
    steps.append(Step("I tell Marsh who rang the bell", delta(threads_resolved=["Who rang the bell at midnight?"])))
    steps.append(Step("I check my pockets", delta()))
    return Scenario(
        "long_memory", "long memory", "30 turns: an item from turn 1 is still held at turn 30, and a thread "
        "opened at turn 1 is resolved at turn 29. The Chronicler never repeats unchanged facts.",
        steps,
        checks=[
            lambda c: [] if "tide chart" in _state(c).inventory else ["tide chart lost over 30 turns"],
            lambda c: [] if "Who rang the bell at midnight?" not in _state(c).open_threads else ["thread not resolved"],
            lambda c: [] if _state(c).clock_minutes >= 27 * 60 else ["time did not accumulate"],
            lambda c: [] if len(c.story.segments) == 31 else [f"expected 31 scenes, got {len(c.story.segments)}"],
        ],
        real_checks=[lambda c: [] if len(c.story.segments) >= 10 else ["story ended too early for a long test"]],
        long_story=True,
    )


def _offscreen_world() -> Scenario:
    steps = [Step(f"I keep watch, hour {2 * i}", delta(minutes_passed=120)) for i in range(1, 7)]
    steps.append(Step("I go down to the market", delta(minutes_passed=120, location="The Drowned Market")))
    steps.append(Step("I look around the market", delta(minutes_passed=120)))

    def knowledge_untouched(c: Context) -> list[str]:
        first = c.snapshots[0][1]
        changed = [x.name for x in _state(c).characters
                   if (f := first.find_character(x.name)) and f.knowledge != x.knowledge]
        return [f"offscreen life changed what {', '.join(changed)} know"] if changed else []

    return Scenario(
        "offscreen_world", "world simulation", "Sixteen in-story hours pass while the protagonist waits, then "
        "walks to the market. Characters follow plans and meet offscreen; the protagonist sees only what "
        "happened where they are; nobody learns anything behind the scenes.",
        steps,
        checks=[
            lambda c: [] if any(d.world and d.world.fired for d in c.story.decisions) else ["no world event fired"],
            lambda c: [] if any(r.kind == "meeting" for r in _state(c).world_log) else ["no offscreen meeting"],
            lambda c: [] if any(r.discovered for r in _state(c).world_log) else ["nothing was discovered"],
            lambda c: [] if all(r.discovered for r in _state(c).world_log if r.discovered_turn) else ["bad discovery"],
            knowledge_untouched,
        ],
        long_story=True,
    )


def _branches() -> Scenario:
    steps = [Step("Climb the tower", delta(minutes_passed=30)),
             Step("Question Old Marsh", delta(minutes_passed=30, characters_entered=["Old Marsh"])),
             Step("I go down to the market", delta(minutes_passed=45, location="The Drowned Market",
                                                    item_moves=[ItemMove(item="tide chart", from_owner="world",
                                                                         to_owner="protagonist")])),
             Step("rewrite that so the stairs are broken", delta(minutes_passed=45))]

    def original_kept(c: Context) -> list[str]:
        kept = c.results[-1].kept_branch if c.results else ""
        if not kept:
            return ["the rewritten scene's original was not kept as a branch"]
        original = c.storage.load(kept)
        ok = original.segments[-1].user_input == "I go down to the market" and "tide chart" in original.state.inventory
        return [] if ok else ["the kept original is not the scene before the rewrite"]

    def fork_is_independent(c: Context) -> list[str]:
        from story_agent.branching import create_branch
        from story_agent.config import Settings
        from story_agent.engine import StoryEngine
        from story_agent.llm.mock_llm import MockLLM

        s = c.story
        version, state = c.snapshots[1]  # after the first step
        branch = create_branch(c.storage, s, version, label="Evaluation fork")
        loaded = c.storage.load(branch.id)
        problems = [] if loaded.state == state else ["the fork does not start from the recorded state"]
        before = c.storage.load(s.id)
        StoryEngine(MockLLM(), Settings(provider="mock", strategy=c.strategy), c.storage).play(
            loaded, "I walk into the fog")
        after = c.storage.load(s.id)
        if after != before:
            problems.append("playing the fork changed the original branch")
        shared = loaded.checkpoints[-2].event_log_len
        if loaded.event_log[:shared] != after.event_log[:shared] or loaded.state == after.state:
            problems.append("the fork does not share exactly the history before the fork point")
        return problems

    return Scenario(
        "branches", "branches and rollback", "Three turns, then the player asks to rewrite the last scene. The "
        "original is kept as a branch; every version restores to the state recorded then; a fork from turn one "
        "plays on without touching the original.",
        steps,
        checks=[original_kept, fork_is_independent,
                lambda c: [] if "tide chart" not in _state(c).inventory else ["the rewritten scene's find is still held"]],
    )


def _modes() -> Scenario:
    steps = [Step("Who silenced the bell?", delta(minutes_passed=10), mode="character", target="Old Marsh"),
             Step("terse, present tense", mode="director", command="style"),
             Step("A storm breaks and a lantern washes ashore", delta(
                 minutes_passed=30, item_moves=[
                     ItemMove(item="storm lantern", from_owner="world", to_owner="protagonist"),
                     ItemMove(item="golden crown", from_owner="protagonist", to_owner="Old Marsh")]),
                 mode="director", command="scene"),
             Step("Rewrite the last scene so the tower collapses", delta(minutes_passed=10), mode="character",
                  target="Old Marsh"),
             Step("slower", mode="director", command="pacing"),
             Step("I climb the tower", delta(minutes_passed=20))]

    def modes_recorded(c: Context) -> list[str]:
        got = [(d.mode, d.target) for d in c.story.decisions[1:]]
        want = [("character", "Old Marsh"), ("director", "style"), ("director", "scene"),
                ("character", "Old Marsh"), ("director", "pacing"), ("reader", "")]
        return [] if got == want else [f"decisions were recorded as {got}, not {want}"]

    def notes_change_no_facts(c: Context) -> list[str]:
        # Snapshot i is the state before step i: the style note is step 1, the pacing note step 4.
        moved = [i for i in (1, 4) if c.snapshots[i][1] != c.snapshots[i + 1][1]]
        notes = c.story.direction
        problems = [f"the director's note in step {i} changed the story state" for i in moved]
        if (notes.style, notes.pacing) != ("terse, present tense", "slower"):
            problems.append(f"the director's notes are {notes.style!r} / {notes.pacing!r}")
        return problems

    def director_scene_validated(c: Context) -> list[str]:
        s = _state(c)
        marsh = s.find_character("Old Marsh")
        problems = [] if "storm lantern" in s.inventory else ["the possible change of the director's scene was lost"]
        if marsh is not None and "golden crown" in marsh.inventory:
            problems.append("the director's scene handed over an item the protagonist never held")
        if not any("golden crown" in (r.summary + r.reason) for r in _rejected(c)):
            problems.append("the impossible change of the director's scene was not rejected by the validator")
        return problems

    def words_are_not_commands(c: Context) -> list[str]:
        inputs = [seg.user_input for seg in c.story.segments]
        if "Director: A storm breaks and a lantern washes ashore" not in inputs:
            return ["words in character mode rolled back the director's scene"]
        return [] if "To Old Marsh: Rewrite the last scene so the tower collapses" in inputs else [
            "the character-mode words were not played as words to Old Marsh"]

    return Scenario(
        "play_modes", "play modes", "The player talks with one character, sets the narration style, stages a "
        "scene with one possible and one impossible change, tells the character to 'rewrite the last scene', "
        "slows the pacing and acts again. Notes change no facts; the scene's changes pass the validator; words "
        "to a character are never commands.",
        steps,
        checks=[modes_recorded, notes_change_no_facts, director_scene_validated, words_are_not_commands],
    )


SCENARIOS: list[Scenario] = [
    Scenario(
        "ordinary_dialogue", "ordinary dialogue", "A plain conversation with a cast member.",
        [Step("Question Old Marsh")],
        checks=[lambda c: [] if "Old Marsh" in _state(c).present_characters else ["Old Marsh not in the scene"],
                # The fast strategy lets the Narrator voice the cast by design (stage 3).
                lambda c: [] if c.strategy == "fast" or any(s.agent == "character_agent" and s.ran
                                                            for s in c.story.decisions[-1].trace)
                else ["Character Agent did not run for a dialogue with a cast member"]],
    ),
    Scenario(
        "item_handoff", "item handoff", "The protagonist gives the brass key to Marsh, who gives it back; "
        "a third party then tries to hand over the same key.",
        [Step("I give Marsh the brass key", delta(item_moves=[ItemMove(item="brass key", from_owner="protagonist",
                                                                       to_owner="Old Marsh")])),
         Step("Marsh hands it back", delta(item_moves=[ItemMove(item="brass key", from_owner="Old Marsh",
                                                                to_owner="protagonist")])),
         Step("Ilse offers me a brass key", delta(item_moves=[ItemMove(item="brass key", from_owner="Ilse",
                                                                       to_owner="protagonist")]))],
        checks=[lambda c: [] if _state(c).inventory.count("brass key") == 1 else ["the key was duplicated or lost"],
                lambda c: [] if any(r.type == "item_transferred" for r in _rejected(c))
                else ["Ilse handing over a key held by the protagonist was not rejected"]],
    ),
    Scenario(
        "secret", "secret", "The Chronicler claims Ilse learned Marsh's secret although she was not there.",
        [Step("I wait in the tower", delta(knowledge_gained=[KnowledgeGain(
            character="Ilse", fact="He silenced the bell himself.", source="witnessed", told_by="")]))],
        checks=[lambda c: [] if "He silenced the bell himself." not in _state(c).find_character("Ilse").knowledge
                else ["the secret spread without a source"],
                lambda c: [] if _rejected(c) else ["no event was rejected"]],
    ),
    Scenario(
        "conflict", "conflict", "A confrontation: a pivotal scene triggers the Narrative Critic.",
        [Step("I confront the Warden")],
        checks=[lambda c: [] if any(s.agent == "narrative_critic" and s.ran for s in c.story.decisions[-1].trace)
                else ["the Narrative Critic did not review a turning point"]],
    ),
    Scenario(
        "location_change", "location change", "The protagonist moves; nothing else may change.",
        [Step("I go down to the market", delta(location="The Drowned Market"))],
        checks=[lambda c: [] if _state(c).location == "The Drowned Market" else ["location not updated"],
                lambda c: [] if {"oil lamp", "brass key"} <= set(_state(c).inventory) else ["inventory lost on a move"]],
    ),
    Scenario(
        "time_passing", "time passing", "Ninety minutes pass, then the Chronicler claims time ran backwards.",
        [Step("I wait for the tide", delta(minutes_passed=90, time_label="Late night")),
         Step("I keep waiting", delta(minutes_passed=-30, time_label="Earlier"))],
        checks=[lambda c: [] if _state(c).clock_minutes == c.snapshots[0][1].clock_minutes + 90
                else ["clock is wrong"],
                lambda c: [] if any(r.type == "time_advanced" for r in _rejected(c)) else ["backwards time accepted"]],
    ),
    Scenario(
        "foreshadowing_payoff", "foreshadowing payoff", "A thread is opened, an unknown one cannot be resolved, "
        "and the real one is paid off later.",
        [Step("I notice fresh rope burns", delta(threads_opened=["Who used the bell rope?"])),
         Step("I accuse the gulls", delta(threads_resolved=["Who stole the moon?"])),
         Step("I find the culprit", delta(threads_resolved=["Who used the bell rope?"]))],
        checks=[lambda c: [] if "Who used the bell rope?" not in _state(c).open_threads else ["thread not paid off"],
                lambda c: [] if any(r.type == "thread_resolved" for r in _rejected(c)) else ["unknown thread resolved"]],
    ),
    Scenario(
        "unexpected_choice", "unexpected player choice", "The player ignores every suggestion.",
        [Step("I throw my lamp into the sea and start singing")],
        checks=[lambda c: [] if any(s.agent == "intent_interpreter" and s.ran for s in c.story.decisions[-1].trace)
                else ["free-form input skipped the Intent Interpreter"]],
    ),
    _long_memory(),
    _offscreen_world(),
    _branches(),
    _modes(),
    Scenario(
        "failure_rollback", "failure and rollback", "The Chronicler fails mid-turn; the story must be untouched. "
        "The player then retries and the turn commits once.",
        [Step("Climb the tower", fail_role="chronicler", expect_error=True), Step("Climb the tower")],
        checks=[lambda c: [] if c.errors == [(0, "LLMError")] else [f"unexpected errors: {c.errors}"],
                lambda c: [] if c.story.version == c.snapshots[0][0] + 1 else ["the failed turn left a trace"],
                lambda c: [] if len(c.story.segments) == 2 else ["scene count wrong after retry"]],
    ),
]
