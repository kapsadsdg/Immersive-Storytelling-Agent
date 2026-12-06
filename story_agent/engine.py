"""StoryEngine: the orchestrator that runs a story from theme to ending.

Eight logical agents do the creative work; deterministic modules keep it on
track. The engine wires them together, and the Scheduler decides which agents
run on each turn.

    start(theme)
        World Architect -> world, rules, cast, secrets, opening situation
        Plot Planner    -> central conflict, chapters, key beats, pacing
        State Manager   -> builds the Story
        scene(opening)

    play(story, player_input)
        Pacing Controller  measures progress against the outline
        Scheduler          reads simple input itself, or calls the Intent Interpreter
        Policy Guard       enforces hard limits on the decision
        clarify  -> ask one question; nothing else runs
        revise   -> roll back the last scene and/or have the Plot Planner re-plan, then scene()
        advance  -> scene()
        conclude -> scene(ending)

    scene(mode)
        Scene Director   plans what happens          (every scene)
        Character Agent  plays the NPCs involved     (only if cast members take part)
        Narrator         writes the prose, streamed  (every scene)
        Narrative Critic reviews the draft           (key moments or anomalies; may send it back once)
        Chronicler       reports what changed        (every scene) -> events -> validator -> reducer
        Plot Planner     re-plans                    (only after a major turn)

Turn transactions (stage 1): every turn runs on a deep copy of the story. Only when
the whole turn succeeds is the copy committed: the history guard checks that
committed scenes and events were not altered (except by a requested retcon), the
version goes up by one, the request id is remembered, and the copy is saved with a
version check before it replaces the in-memory story. Any error, a cancellation or a
failed save leaves both the in-memory story and the saved file exactly as they were.

Every turn's dispatch trace, validation report and call metrics are saved with the
turn's DecisionRecord. Metrics never contain prompt or story text.

Stage 3 (cost and quality control):
  * a strategy (fast / balanced / cinematic, or auto per turn) decides how much model work the
    turn may spend, and sets a hard per-turn call limit; optional steps are skipped before it;
  * Character Agent calls for different characters run in parallel (bounded, ordered merge);
  * the Narrative Critic is risk-triggered;
  * structured local repair: when the validator rejects changes that the prose itself describes,
    the Narrator rewrites the scene with the reasons and the Chronicler records it again, up to the
    strategy's repair limit; after that only the valid events are applied (degraded, never invalid);
  * a response cache lets a retried turn reuse the calls that succeeded before it failed.

Stage 4 (the world behind the scenes): after the turn's scene, world_sim.simulate moves the world on
by the scene's own in-story time: scheduled events fire, characters follow their plans, meet and change
mood, and the player discovers what happened where they are. It is deterministic; only at important
moments does the Character Agent propose one offscreen character's next plan (scheduler
.npc_planning_candidates). Everything it does is validated and part of the same turn transaction.

Stage 5 (story graph and branches): every plan carries the next 1-3 plot nodes; plot_graph checks the
Chronicler's reached claims and closes what became impossible (a re-plan follows when nothing planned is left,
outside the fast strategy). Every committed version leaves a checkpoint, so any version can be restored by
replay and forked into a branch of its own (branching.py). A retcon may change only what came after the
snapshot it rolled back to, and the original is saved first as a branch of its own (KEEP_REWRITTEN_SCENES).

Stage 6 (play modes, see modes.py): play(..., mode=) reads the input as a reader turn (as before), as words to one
character (character mode: no Intent Interpreter, only that character's Character Agent call, with their own
knowledge), or as a director's instruction (director mode: style and pacing notes, a re-plan, or a scene staged
from outside the story). Every mode is a turn transaction like any other and commits a version with a checkpoint;
whatever a director's scene changes in the world goes through the Chronicler, the validator and the event log.
"""

from __future__ import annotations

import threading
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from typing import Any, Callable
from uuid import uuid4

from . import branching, modes, scheduler, state_manager, world_sim
from .agents import (
    CharacterAgent,
    Chronicler,
    IntentInterpreter,
    NarrativeCritic,
    Narrator,
    PlotPlanner,
    SceneDirector,
    WorldArchitect,
)
from .config import AGENT_LABELS, Settings
from .context import budget_overrides
from .llm.base import LLMClient
from .llm.cache import CacheScope, ResponseCache, cache_scope
from .models import (
    DecisionRecord,
    PlotReport,
    RejectedEvent,
    Segment,
    Snapshot,
    Story,
    TurnMetrics,
    ValidationReport,
    WorldReport,
    utc_now,
)
from .pacing import assess
from .parallel import run_parallel
from .policy import PolicyOutcome, apply_policy, plot_request
from .scheduler import TurnTrace
from .schemas import CharacterActions, CriticReport, IntentReading
from .storage import StorageBackend, StoryConflict
from .strategy import STRATEGIES, Strategy, choose, high_risk_input
from .telemetry import (
    InstrumentedLLM,
    TurnBudget,
    TurnCancelled,
    can_afford,
    checkpoint,
    elapsed_ms,
    log_turn,
    set_budget,
    turn_scope,
)


class HistoryViolation(RuntimeError):
    """A turn tried to change already committed scenes or events without an authorised retcon."""


@dataclass
class EngineEvent:
    kind: str  # status | story | decision | delta | reset | trace
    data: dict[str, Any] = field(default_factory=dict)


EventCallback = Callable[[EngineEvent], None]


@dataclass
class TurnResult:
    action: str  # opening | advance | clarify | revise | conclude | direct | ended
    text: str
    choices: list[str]
    rationale: str = ""
    status: str = "active"
    notes: list[str] = field(default_factory=list)
    agents_ran: list[str] = field(default_factory=list)
    version: int = 0  # the story version after this turn committed
    request_id: str = ""
    duplicate: bool = False  # True when a repeated request returned the stored result
    strategy: str = ""  # the turn strategy used (fast | balanced | cinematic)
    kept_branch: str = ""  # stage 5: story id of the branch that keeps the original of a rewritten scene
    mode: str = "reader"  # stage 6: reader | character | director


_SCENE_MESSAGES = {
    "opening": "Setting the opening scene",
    "advance": "Planning what happens next",
    "revision": "Re-planning the scene you asked to change",
    "ending": "Planning the final scene",
}


def _status_for(exc: BaseException) -> str:
    return "cancelled" if isinstance(exc, TurnCancelled) else f"failed:{type(exc).__name__}"


def _repair_critique(problems: list[RejectedEvent]) -> CriticReport:
    """The validator's reasons, phrased as a Critic report so the Narrator's rewrite path can use them."""
    return CriticReport(
        verdict="revise", causality_issues=[],
        consistency_issues=[f"{r.summary or r.type}: {r.reason}" for r in problems],
        agency_issues=[], quality_issues=[],
        rewrite_guidance="These changes are impossible in the story's current state. Rewrite the scene so they "
                         "do not happen (or happen in a way the state allows); keep the player's action, the "
                         "scene plan and everything else that worked.")


def _same_rejection(a: RejectedEvent, b: RejectedEvent) -> bool:
    return a.type == b.type and a.summary == b.summary


def _guard_history(story: Story, working: Story, *, rolled_back: Snapshot | None) -> None:
    """Committed history is append-only. A retcon may replace only what came after the snapshot it rolled back
    to (the rewritten scene); everything before it must be exactly as committed."""
    if rolled_back is not None:
        log_len = rolled_back.event_log_len if rolled_back.event_log_len is not None else len(story.event_log)
        limits = {"segments": rolled_back.segments_len, "event_log": log_len, "events": rolled_back.events_len,
                  "checkpoints": len(working.checkpoints)}
    else:
        limits = {name: len(getattr(story, name)) for name in ("segments", "event_log", "events", "checkpoints")}
    for name, keep in limits.items():
        if getattr(working, name)[:keep] != getattr(story, name)[:keep] or len(getattr(working, name)) < keep:
            raise HistoryViolation(f"The turn tried to change committed {name}.")


def _discard(storage: StorageBackend, story_id: str) -> None:
    """Remove a branch this turn saved before its commit failed (best effort; the turn's error is what matters)."""
    try:
        storage.delete(story_id)
    except Exception:  # noqa: BLE001 - never hide the commit failure behind a cleanup failure
        pass

class StoryEngine:
    def __init__(self, llm: LLMClient, settings: Settings | None = None, storage: StorageBackend | None = None):
        self.settings = settings or Settings(provider=llm.name)
        self.response_cache = ResponseCache() if self.settings.response_cache else None
        self.llm = llm if isinstance(llm, InstrumentedLLM) else InstrumentedLLM(llm, self.response_cache)
        self.storage = storage
        self.world_architect = WorldArchitect(self.llm)
        self.plot_planner = PlotPlanner(self.llm)
        self.intent_interpreter = IntentInterpreter(self.llm)
        self.scene_director = SceneDirector(self.llm)
        self.character_agent = CharacterAgent(self.llm)
        self.narrator = Narrator(self.llm)
        self.narrative_critic = NarrativeCritic(self.llm)
        self.chronicler = Chronicler(self.llm)

    # ------------------------------------------------------------------ public API

    def start(self, theme: str, on_event: EventCallback | None = None, *, request_id: str = "",
              cancel: threading.Event | None = None) -> tuple[Story, TurnResult]:
        """Create a story and its opening scene. Nothing is saved unless the whole opening succeeds."""
        emit = on_event or (lambda e: None)
        if not theme.strip():
            raise ValueError("Please give the story a theme.")
        metrics = TurnMetrics(request_id=request_id.strip() or uuid4().hex, turn=1)
        strat = STRATEGIES.get(self.settings.strategy, STRATEGIES["cinematic"])  # auto: the opening is key
        metrics.strategy = strat.name
        with turn_scope(metrics, cancel, self._budget(strat, extra=2)), budget_overrides(self._route_budgets()):
            try:
                trace = TurnTrace()
                report = ValidationReport()
                language = self.settings.story_language

                self._status(emit, "world_architect", "Building the world, its rules and its people")
                blueprint = self.world_architect.design(theme, language)
                trace.ran("world_architect", "A new story is being created.")

                self._status(emit, "plot_planner", "Planning the chapters and the central conflict")
                plan = self.plot_planner.initial(theme, blueprint)
                trace.ran("plot_planner", "A new story needs a plot.")

                story = state_manager.create_story(theme, blueprint, plan, language)
                metrics.story_id = story.id
                plot = PlotReport(added=[n.id for n in story.outline.graph.nodes])
                emit(EngineEvent("story", {"story_id": story.id, "title": story.world.title}))

                trace.skipped("intent_interpreter", "There is no player input yet.")
                notes = self._scene(story, trace, emit, report, strat, metrics, mode="opening", plot=plot)
                world = self._world_step(story, trace, emit, strat)
                story.decisions.append(DecisionRecord(turn=0, user_input="(story start)", action="opening",
                                                      rationale="The story was created from the theme.",
                                                      trace=trace.complete(), dispatch_notes=trace.notes,
                                                      request_id=metrics.request_id,
                                                      validation=report, metrics=metrics, world=world, plot=plot))
                result = self._result(story, trace, emit, action="opening", rationale="", notes=notes)
                result.strategy = strat.name
                checkpoint()
                self._commit_new(story, metrics, result)
            except BaseException as exc:
                metrics.commit_status, metrics.error_type = _status_for(exc), type(exc).__name__
                metrics.duration_ms = elapsed_ms()
                log_turn(metrics)
                raise
        log_turn(metrics)
        return story, result

    def play(self, story: Story, player_input: str, on_event: EventCallback | None = None, *,
             request_id: str = "", expected_version: int | None = None,
             cancel: threading.Event | None = None, mode: str = "reader", target: str = "",
             command: str = "") -> TurnResult:
        """Run one turn. The story is changed only if the whole turn succeeds and is saved.

        request_id: a repeated id returns the stored result of the committed turn instead of running again.
        expected_version: if given and the story is at another version, StoryConflict is raised.
        cancel: setting this event stops the turn at the next checkpoint; nothing is committed.
        mode: "reader" (default), "character" (target: the character spoken to) or "director" (command: style |
        pacing | scene | plot). A request that does not fit its mode raises modes.ModeError before anything runs.
        """
        emit = on_event or (lambda e: None)
        if story.status == "concluded":
            return TurnResult(action="ended", text="This story has ended. Start a new one to play again.",
                              choices=[], status=story.status, version=story.version)
        rid = request_id.strip()
        prior = story.find_request(rid)
        if prior is not None:
            log_turn(TurnMetrics(request_id=rid, story_id=story.id, turn=story.state.turn,
                                 commit_status="duplicate"))
            return TurnResult(**{**prior.result, "duplicate": True})
        if expected_version is not None and expected_version != story.version:
            raise StoryConflict(f"Story {story.id} is at version {story.version}, not {expected_version}.")
        target, value = modes.check(story, mode=mode, text=player_input, target=target, command=command)

        # An independent copy. A JSON round trip is about 2.5x faster than deepcopy for a long story
        # (many small pydantic objects) and shares nothing with the committed story.
        working = Story.model_validate_json(story.model_dump_json())
        metrics = TurnMetrics(request_id=rid or uuid4().hex, story_id=story.id, turn=story.state.turn + 1)
        scope = CacheScope(story.id, str(getattr(story, "branch_id", "") or "main"), story.version)
        with ExitStack() as stack:
            stack.enter_context(turn_scope(metrics, cancel, self._budget(STRATEGIES["cinematic"])))
            stack.enter_context(cache_scope(scope))
            stack.enter_context(budget_overrides(self._route_budgets()))
            try:
                if mode == "reader":
                    result, rolled_back = self._play(working, player_input, emit, metrics)
                elif mode == "director" and target != "scene":
                    result, rolled_back = self._direct(working, target, value, emit, metrics), None
                else:
                    result, rolled_back = self._play(working, value, emit, metrics, mode=mode, target=target)
                checkpoint()
                self._commit(story, working, metrics, result, rolled_back=rolled_back)
            except BaseException as exc:
                metrics.commit_status, metrics.error_type = _status_for(exc), type(exc).__name__
                metrics.duration_ms = elapsed_ms()
                log_turn(metrics)
                raise
        log_turn(metrics)
        return result

    # ------------------------------------------------------------------ decide and act (on the working copy)

    def _play(self, story: Story, player_input: str, emit: EventCallback, metrics: TurnMetrics, *,
              mode: str = "reader", target: str = "") -> tuple[TurnResult, Snapshot | None]:
        """Run the turn on the working copy. Returns the result and, for a retcon, the snapshot it rolled
        back to (the only point after which committed history may differ).

        Character mode (target: the character) and a director's scene (target: "scene") come with a fixed
        reading: their input is never a request to roll back, re-plan or end the story."""
        player_input = player_input.strip() or "I wait and watch what happens."
        trace = TurnTrace()
        report = ValidationReport()

        # Perceive and decide.
        pacing = assess(story)
        focus = ""
        if mode == "character":
            reading = modes.character_reading(target, player_input)
            focus = target
        elif mode == "director":
            reading = scheduler.blank_reading(
                interpreted_intent=modes.director_scene_guidance(player_input),
                rationale="Director mode: the player stages the next scene from outside the story.")
        else:
            reading = scheduler.fast_intent(story, player_input)
        if reading is None and self.settings.strategy in ("fast", "auto"):
            pre, _ = choose(self.settings.strategy, story, player_input=player_input, mode="advance", pacing=pacing,
                            picked_suggestion=False)
            if pre.name == "fast":
                reading = scheduler.plain_action_intent(story, player_input)
        if reading is not None:
            trace.skipped("intent_interpreter", reading.rationale)
        else:
            self._status(emit, "intent_interpreter", "Reading your move")
            reading = self.intent_interpreter.read(story, player_input, pacing)
            trace.ran("intent_interpreter", "Free-form input needs interpreting.")
        outcome = apply_policy(story, reading, pacing)
        scene_mode = {"conclude": "ending", "advance": "advance", "clarify": "clarify"}.get(
            outcome.action, "revision" if outcome.scope in ("last_segment", "both") else "advance")
        strat, why = choose(self.settings.strategy, story, player_input=player_input, mode=scene_mode,
                            pacing=pacing, picked_suggestion=not trace.steps or not trace.steps[0].ran)
        metrics.strategy = strat.name
        set_budget(self._budget(strat))
        trace.note(f"Strategy {strat.name}: {why}")

        record = DecisionRecord(turn=story.state.turn, user_input=player_input, action=outcome.action,  # type: ignore[arg-type]
                                mode=mode, target=target,  # type: ignore[arg-type]
                                rationale=reading.rationale, revision_scope=outcome.scope,
                                overridden_by_policy=outcome.note, request_id=metrics.request_id,
                                validation=report, metrics=metrics, plot=PlotReport())
        story.decisions.append(record)
        emit(EngineEvent("decision", {"action": outcome.action, "scope": outcome.scope,
                                      "rationale": reading.rationale, "policy_note": outcome.note}))
        notes = [outcome.note] if outcome.note else []

        if outcome.action == "clarify":
            story.status = "awaiting_clarification"
            story.pending_question = reading.clarifying_question.strip()
            if reading.clarifying_options:
                story.choices = [o for o in reading.clarifying_options if o.strip()][:4]
            for agent in ("scene_director", "character_agent", "narrator", "narrative_critic", "chronicler"):
                trace.skipped(agent, "Waiting for the player's answer to a question.")
            record.trace, record.dispatch_notes = trace.complete(), trace.notes
            return self._result(story, trace, emit, action="clarify", rationale=reading.rationale, notes=notes,
                                text=story.pending_question), None

        # Act.
        guidance = reading.interpreted_intent
        if story.status == "awaiting_clarification" and story.pending_question and mode == "reader":
            guidance = f"The player was asked: {story.pending_question} Their reply means: {reading.interpreted_intent}"
        story.status = "active"
        story.pending_question = ""
        # Only in-story actions reach the scene as the protagonist's action. A request such as
        # "end the story now" is an instruction to the system, not something the protagonist does.
        action_text = reading.player_action.strip() or (
            player_input if outcome.action == "advance" and mode == "reader" else "")
        if outcome.action == "conclude" and not action_text and mode == "reader":
            guidance = f"The player asked to end the story here. {guidance}".strip()
        record_input = player_input
        if mode == "character":
            guidance, record_input = modes.character_guidance(target), f"To {target}: {player_input}"
        elif mode == "director":
            record_input = f"Director: {player_input}"

        rolled_back: Snapshot | None = None
        if outcome.action == "revise":
            more, rolled_back = self._revise(story, reading, outcome, player_input, trace, emit, report, strat,
                                             metrics, record.plot)
            notes += more
        else:
            kind = "ending" if outcome.action == "conclude" else "advance"
            notes += self._scene(story, trace, emit, report, strat, metrics, mode=kind,
                                 player_action=action_text, record_input=record_input, guidance=guidance,
                                 plot=record.plot, focus=focus)
        record.world = self._world_step(story, trace, emit, strat,
                                        plot_changed=outcome.action == "revise" and outcome.scope in ("outline", "both"))

        if story.status != "concluded" and story.outline.is_complete():
            notes.append("The final beat is complete. Your next move will bring the story to its close.")
        record.trace, record.dispatch_notes = trace.complete(), trace.notes
        result = self._result(story, trace, emit, action=outcome.action, rationale=reading.rationale, notes=notes)
        result.strategy, result.mode = strat.name, mode
        return result, rolled_back

    def _direct(self, story: Story, command: str, value: str, emit: EventCallback, metrics: TurnMetrics
                ) -> TurnResult:
        """A director's note (style, pacing) or re-plan (plot), on the working copy. No scene is played and no
        world fact changes: notes change how the story is told, a re-plan changes only what has not happened."""
        trace = TurnTrace()
        report = ValidationReport()
        metrics.turn = story.state.turn
        rationale = {"style": "Director mode: a note on how the story is told.",
                     "pacing": "Director mode: a note on the story's pace.",
                     "plot": "Director mode: the player changes the plot ahead."}[command]
        record = DecisionRecord(turn=story.state.turn, user_input=value or "(back to the default)", action="direct",
                                mode="director", target=command,  # type: ignore[arg-type]
                                rationale=rationale, request_id=metrics.request_id, validation=report,
                                metrics=metrics, plot=PlotReport())
        story.decisions.append(record)
        emit(EngineEvent("decision", {"action": "direct", "scope": command, "rationale": rationale,
                                      "policy_note": ""}))
        if command == "style":
            story.direction.style = value
            message = f"From now on the story is told like this: {value}" if value \
                else "The style note was cleared; the story follows the world's own voice again."
        elif command == "pacing":
            story.direction.pacing = value  # type: ignore[assignment]
            message = f"Pacing set to {value}." if value else "Pacing follows the story's pacing plan again."
        else:
            self._status(emit, "plot_planner", "Re-planning the plot as the director asked")
            plan = self.plot_planner.replan(story, assess(story), reason="The director changed the plot.",
                                            request=value)
            trace.ran("plot_planner", "The director asked to change the plot.")
            changed = state_manager.apply_replan(story, plan, value, record.plot)
            message = ("The plot ahead was re-planned. Scenes already played stay as they are." if changed
                       else "The Plot Planner kept the plot as it was.")
        for agent in ("scene_director", "character_agent", "narrator", "narrative_critic", "chronicler"):
            trace.skipped(agent, "A director's note: no scene is played.")
        trace.skipped("intent_interpreter", "Director mode: the command says what it is.")
        record.trace, record.dispatch_notes = trace.complete(), trace.notes
        result = self._result(story, trace, emit, action="direct", rationale=rationale, notes=[message], text=message)
        result.mode = "director"
        return result

    def _revise(self, story: Story, reading: IntentReading, outcome: PolicyOutcome, player_input: str,
                trace: TurnTrace, emit: EventCallback, report: ValidationReport, strat: Strategy,
                metrics: TurnMetrics, plot: PlotReport | None = None) -> tuple[list[str], Snapshot | None]:
        notes: list[str] = []
        retcon = outcome.scope in ("last_segment", "both")
        original_input = player_input
        rolled_back = None

        if retcon:
            original_input = story.segments[-1].user_input
            rolled_back = story.restore_last_snapshot()
            notes.append("The last scene was rolled back and rewritten.")

        if outcome.scope in ("outline", "both"):
            request = plot_request(reading)
            self._status(emit, "plot_planner", "Re-planning the plot in the new direction")
            plan = self.plot_planner.replan(story, assess(story), reason="The player asked to change the plot.",
                                            request=request)
            trace.ran("plot_planner", "The player asked to change the plot.")
            if state_manager.apply_replan(story, plan, request, plot):
                notes.append("The plot outline was revised.")

        if retcon:
            mode = "revision" if story.segments else "opening"  # rolling back the first scene rewrites the opening
            notes += self._scene(story, trace, emit, report, strat, metrics, mode=mode, player_action=original_input,
                                 record_input=original_input,
                                 revision_instructions=reading.revision_instructions.strip() or player_input,
                                 plot=plot)
        else:
            notes += self._scene(story, trace, emit, report, strat, metrics, mode="advance", record_input=player_input,
                                 guidance=f"The story's direction has just changed: {plot_request(reading)}. "
                                          "Begin moving toward the new direction.", plot=plot)
        return notes, rolled_back

    def _scene(self, story: Story, trace: TurnTrace, emit: EventCallback, report: ValidationReport,
               strat: Strategy, metrics: TurnMetrics, *, mode: str, player_action: str = "",
               record_input: str | None = None, guidance: str = "", revision_instructions: str = "",
               plot: PlotReport | None = None, focus: str = "") -> list[str]:
        """Plan, cast, write, review, record and (if needed) repair one scene, running only the agents it needs.

        focus (character mode): the one character the player talks with. Only they are played by the Character
        Agent, in a call of their own (even under the fast strategy, if the budget allows)."""
        notes: list[str] = []
        story.push_snapshot()
        pacing = assess(story)

        if strat.rule_scene_plan and mode == "advance" and not high_risk_input(f"{player_action} {guidance}"):
            plan = scheduler.rule_scene_plan(story, mode=mode, pacing=pacing, player_action=player_action,
                                             guidance=guidance)
            trace.skipped("scene_director", "Fast strategy: an ordinary scene is planned by rules.")
        else:
            self._status(emit, "scene_director", _SCENE_MESSAGES[mode])
            plan = self.scene_director.plan(story, mode=mode, pacing=pacing, player_action=player_action,
                                            guidance=guidance, revision_instructions=revision_instructions)
            trace.ran("scene_director", "Every scene is planned before it is written.")

        names = [focus] if focus else scheduler.scene_characters(story, plan)
        npc_actions: CharacterActions | None = None
        groups = len(self.character_agent_groups(story, names, strat))
        if not names:
            trace.skipped("character_agent", "No important character takes part in this scene.")
        elif focus and can_afford(3):
            self._status(emit, "character_agent", f"{focus} considers what to say")
            npc_actions = self.character_agent.act(story, plan, names, run=self._run_parallel, grouping="separate")
            trace.ran("character_agent", f"Character mode: {focus} answers from their own knowledge.")
        elif strat.character_calls == "off":
            trace.skipped("character_agent", "Fast strategy: the Narrator voices the characters itself.")
        elif not can_afford(groups + 2):  # the calls themselves, then the Narrator and the Chronicler
            trace.skipped("character_agent", "The turn's call budget is nearly used up.")
        else:
            self._status(emit, "character_agent", f"Giving voice to {', '.join(names)}")
            npc_actions = self.character_agent.act(story, plan, names, run=self._run_parallel,
                                                   grouping=strat.character_calls)
            trace.ran("character_agent", f"{', '.join(names)} {'takes' if len(names) == 1 else 'take'} part"
                                         + (f" ({groups} parallel calls)." if groups > 1 else "."))

        def stream(delta: str) -> None:
            emit(EngineEvent("delta", {"text": delta}))

        self._status(emit, "narrator", "Writing the scene")
        text = self.narrator.write(story, mode=mode, pacing=pacing, plan=plan, npc_actions=npc_actions,
                                   player_action=player_action, revision_instructions=revision_instructions,
                                   on_delta=stream)
        trace.ran("narrator", "Every scene is written as prose.")

        reason = scheduler.review_reason(story, mode, plan, text, strat.critic)
        delta = None
        if reason and self.settings.self_correction and can_afford(2):  # the review, then the Chronicler
            self._status(emit, "narrative_critic", "Checking causality, consistency and player agency")

            def review() -> CriticReport:
                return self.narrative_critic.review(story, draft=text, plan=plan, mode=mode,
                                                    player_action=player_action, reason=reason)

            if strat.parallel_record:
                # Both only read the finished draft, so they run side by side; if the Critic sends the
                # draft back, this record is discarded and the rewrite is recorded instead.
                self._status(emit, "chronicler", "Recording what changed")
                critique, delta = self._run_parallel(
                    [review, lambda: self.chronicler.record(story, text, player_action, mode)])
                trace.ran("narrative_critic", reason)
                trace.ran("chronicler", "Recorded while the Critic reviewed the draft (in parallel).")
            else:
                critique = review()
                trace.ran("narrative_critic", reason)
            if critique.verdict == "revise" and strat.critic_rewrite and can_afford(2):
                if delta is not None:
                    trace.note("The record made in parallel with the review was discarded with the draft.")
                    delta = None
                self._status(emit, "narrator", "Rewriting the scene after the Critic's review")
                emit(EngineEvent("reset", {}))
                text = self.narrator.write(story, mode=mode, pacing=pacing, plan=plan, npc_actions=npc_actions,
                                           player_action=player_action, revision_instructions=revision_instructions,
                                           critique=critique, rejected_draft=text, on_delta=stream)
                trace.ran("narrator", "The Narrative Critic asked for a rewrite.")
                notes.append("The Narrative Critic sent the scene back once, and it was rewritten.")
            elif critique.verdict == "revise":
                trace.note("The Critic asked for a rewrite, but the turn's call budget does not allow one.")
        elif reason and self.settings.self_correction:
            trace.skipped("narrative_critic", f"{reason} The turn's call budget is nearly used up.")
        elif reason:
            trace.skipped("narrative_critic", f"{reason} Self-correction is turned off.")
        else:
            trace.skipped("narrative_critic", "Not a key moment, and the draft showed no risk or anomaly.")

        if delta is None:
            self._status(emit, "chronicler", "Recording what changed")
            delta = self.chronicler.record(story, text, player_action, mode)
            trace.ran("chronicler", "Every finished scene is recorded.")
        proposal = state_manager.propose_scene(story, delta, involved=names)

        # Structured local repair (stage 3): the prose describes changes the state cannot accept.
        rounds = 0
        while (problems := scheduler.repairable(proposal.rejected)) and rounds < strat.repairs:
            if not can_afford(2):
                trace.note("A repair was needed, but the turn's call budget does not allow one.")
                break
            rounds += 1
            self._status(emit, "narrator", "Repairing the scene so it fits the story's facts")
            emit(EngineEvent("reset", {}))
            text = self.narrator.write(story, mode=mode, pacing=pacing, plan=plan, npc_actions=npc_actions,
                                       player_action=player_action, revision_instructions=revision_instructions,
                                       critique=_repair_critique(problems), rejected_draft=text, on_delta=stream)
            trace.ran("narrator", f"Repair {rounds}: the validator rejected {len(problems)} change(s) the prose "
                                  "described.")
            delta = self.chronicler.record(story, text, player_action, mode,
                                           corrections=[f"{r.summary or r.type}: {r.reason}" for r in problems])
            trace.ran("chronicler", f"Repair {rounds}: the rewritten scene is recorded again.")
            proposal = state_manager.propose_scene(story, delta, involved=names)
            report.repaired.extend(p for p in problems if not any(_same_rejection(p, r) for r in proposal.rejected))
        metrics.repairs += rounds
        if rounds:
            notes.append("The scene was rewritten to fit the story's established facts.")
        if scheduler.repairable(proposal.rejected):
            report.degraded = True  # committed with only the valid changes; the rest is recorded as rejected

        ending = mode == "ending"
        scene_report = state_manager.apply_scene(story, delta, proposal, ending=ending, plot=plot)
        report.accepted += scene_report.accepted
        report.rejected.extend(scene_report.rejected)
        story.segments.append(Segment(turn=story.state.turn, kind=mode, text=text,  # type: ignore[arg-type]
                                      user_input=record_input if record_input is not None else player_action))

        replan = scheduler.replan_reason(delta, ending) or scheduler.plot_replan_reason(story, plot, strat.name)
        if replan and can_afford(1):
            self._status(emit, "plot_planner", "Re-planning after a major turn")
            new_plan = self.plot_planner.replan(story, assess(story), reason=replan)
            trace.ran("plot_planner", replan)
            if state_manager.apply_replan(story, new_plan, replan, plot):
                notes.append("A major turn changed the story's course, so the plot was re-planned.")
        elif replan:
            trace.skipped("plot_planner", f"{replan} The turn's call budget is used up; the next turn can re-plan.")
        return notes

    # ------------------------------------------------------------------ stage 4: the world behind the scenes

    def _world_step(self, story: Story, trace: TurnTrace, emit: EventCallback, strat: Strategy, *,
                    plot_changed: bool = False) -> WorldReport | None:
        """Move the world on after the turn's scene (on the working copy, inside the turn transaction)."""
        if not self.settings.world_sim or story.status == "concluded":
            return None
        proposals = []
        for name, why in scheduler.npc_planning_candidates(story, strat.name, limit=self.settings.npc_plan_calls,
                                                           plot_changed=plot_changed):
            if not can_afford(1):
                trace.note(f"Behind the scenes: {name} follows the rules this turn; the call budget is used up.")
                break
            self._status(emit, "character_agent", f"{name} makes plans of their own")
            proposals.append(self.character_agent.plan_next(story, name))
            trace.ran("character_agent", why)
        return world_sim.simulate(story, proposals=proposals)

    # ------------------------------------------------------------------ stage 3 helpers

    def _budget(self, strat: Strategy, extra: int = 0) -> TurnBudget:
        calls = self.settings.turn_max_calls or strat.max_calls
        return TurnBudget(max_calls=calls + extra, max_tokens=self.settings.turn_max_tokens)

    def _route_budgets(self) -> dict[str, int] | None:
        budgets = getattr(self.llm.inner, "context_budgets", None)
        return budgets() if callable(budgets) else None

    def _run_parallel(self, jobs):
        return run_parallel(jobs, max_workers=self.settings.max_parallel_calls,
                            timeout_s=self.settings.parallel_timeout_s)

    @staticmethod
    def character_agent_groups(story: Story, names: list[str], strat: Strategy) -> list[list[str]]:
        from .agents.character_agent import plan_calls

        return plan_calls(story, names, strat.character_calls) if names else []

    # ------------------------------------------------------------------ commit

    def _commit_new(self, story: Story, metrics: TurnMetrics, result: TurnResult) -> None:
        story.version = 1
        story.updated_at = utc_now()
        story.checkpoints = [story.checkpoint()]
        metrics.commit_status = "committed"
        metrics.duration_ms = elapsed_ms()
        result.version, result.request_id = story.version, metrics.request_id
        story.remember_request(metrics.request_id, asdict(result))
        if self.storage is not None:
            self.storage.save(story, expected_version=0)

    def _commit(self, story: Story, working: Story, metrics: TurnMetrics, result: TurnResult, *,
                rolled_back: Snapshot | None = None) -> None:
        """Make the working copy the story, all at once, or not at all."""
        _guard_history(story, working, rolled_back=rolled_back)
        kept = None
        if rolled_back is not None and self.storage is not None and self.settings.keep_rewritten and story.segments:
            # Nothing is overwritten: the original stays playable as a branch of its own, saved first.
            common = working.checkpoints[-1] if working.checkpoints else None
            kept = branching.keep_original(story, common=common, turn=story.segments[-1].turn)
            result.kept_branch = kept.id
            result.notes.append(f"The original scene was kept as the branch \"{kept.branch_label}\".")
        working.version = story.version + 1
        working.updated_at = utc_now()
        working.checkpoints.append(working.checkpoint())
        metrics.commit_status = "committed"
        metrics.duration_ms = elapsed_ms()
        result.version, result.request_id = working.version, metrics.request_id
        working.remember_request(metrics.request_id, asdict(result))
        if self.storage is not None:
            if kept is not None:
                self.storage.save(kept, expected_version=0)
            try:
                # Compare-and-swap: refuses if the saved story moved on since this turn started.
                self.storage.save(working, expected_version=story.version)
            except BaseException:
                if kept is not None:
                    _discard(self.storage, kept.id)
                raise
        for name in Story.model_fields:
            setattr(story, name, getattr(working, name))

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _status(emit: EventCallback, agent: str, message: str) -> None:
        emit(EngineEvent("status", {"agent": agent, "label": AGENT_LABELS[agent], "message": message}))

    @staticmethod
    def _result(story: Story, trace: TurnTrace, emit: EventCallback, *, action: str, rationale: str,
                notes: list[str], text: str | None = None) -> TurnResult:
        summary = trace.summary()
        emit(EngineEvent("trace", summary))
        return TurnResult(action=action, text=story.segments[-1].text if text is None else text,
                          choices=list(story.choices), rationale=rationale, status=story.status, notes=notes,
                          agents_ran=summary["ran"])
