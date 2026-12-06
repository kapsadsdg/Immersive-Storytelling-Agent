# AGENTS.md - working rules for this repository

These rules apply to anyone, human or AI coding agent, who changes this repository.
The long-term plan is `Immersive-Storytelling-Agent_2.0_Codex_Roadmap.txt`; progress is tracked in
`docs/ROADMAP.md` and `docs/DEVELOPMENT_LOG.md`.

## Ground rules

1. **Read first.** Before changing code, read `README.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, the
   latest entry of `docs/DEVELOPMENT_LOG.md`, `git status` and the tests. The repository is the source of
   truth; plans and roadmaps are proposals.
2. **Keep the eight agents and their jobs.** World Architect, Intent Interpreter, Plot Planner, Scene
   Director, Character Agent, Narrator, Narrative Critic, Chronicler. Which ones run on a turn is decided by
   the deterministic Scheduler, not by a model.
3. **Models propose, code decides.** An LLM never writes the authoritative state directly. The Chronicler
   reports a `ChronicleDelta`; `events.py` turns it into `DomainEvent`s; `state_validator.py` checks them;
   only `state_reducer.py` applies them. Do not add another path that assigns `story.state` fields.
4. **Turns are transactions.** `StoryEngine.play` and `start` work on a copy and commit once. A failure,
   a cancellation or a failed save must leave the in-memory story and the saved file unchanged.
5. **The player sees only `views.player_view`.** Add a field there only on purpose. Never send secrets,
   NPC private knowledge, future beats, rejected-event reasons or prompts to the player. The full record is
   for developers only, behind `STORY_DEBUG_VIEW`.
6. **Old saves keep working.** Bump `SCHEMA_VERSION` for incompatible changes, give new fields defaults,
   extend `Story.migrate`, and test loading a save from the previous version. `JSONStorage.load` backs up
   the original before migration.
7. **Small, compatible steps.** Do not rewrite or move modules without a clear benefit. Keep the CLI, the
   Web API and the mock provider working; if an interface must change, keep a compatibility path and
   document it.

8. **Storage goes through the protocol.** The engine, web and CLI use `storage.create_storage` and the
   `StorageBackend` methods only. In SQLite, `stories`/`events`/`turns`/`snapshots` are the record; every
   other table is a projection rebuilt in the same transaction. A DB schema change adds a migration to
   `sqlite_storage.MIGRATIONS` and must back up the file first.
9. **Memory respects audiences.** Retrieval for the player uses audience `player`; for a character,
   `character:<name>`; only planning agents use `author`. Never put two characters' private context in one
   prompt. Every memory item cites its sources.
10. **Models come from configuration.** Never hard-code a model id in agent code; use `MODEL_ROUTES` routes
    or the provider settings. Model calls go through `InstrumentedLLM` (and the `ModelRouter` when routes
    are set) so that every attempt, retry, fallback, cache hit and budget check is recorded.
11. **Cheaper never means unchecked.** A strategy may skip optional agents (Character Agent, Critic,
    repair, re-plan) but never the validator. Only steps that do not read each other's output may run in
    parallel. A local repair re-records and re-validates; what still fails is rejected and the turn is
    flagged `degraded`, never committed unvalidated.
12. **The world moves only by events.** World simulation runs inside the turn transaction, uses the story clock
    (never real time) and goes through the validator like everything else. Offscreen events never involve the
    protagonist; NPC plans are proposals until a `world_event_fired` event commits them. Keep the limits in
    `models.py` (pending, fired per turn, chain depth, log size) and keep model planning budgeted.
13. **Plans are not facts; history is never lost.** Plot nodes (`PlotOutline.graph`) are proposals; only
    `plot_graph` closes or reaches them, after checking. Re-plans touch only what has not happened. Every
    committed version leaves a checkpoint; restore by replay, never by editing history. A branch is its own
    story record (`branching.fork`), so events, memory, cache and media never cross branches. Never delete or
    overwrite a branch or a scene unless the user asked for it: a retcon keeps the original as a branch.
14. **Modes keep their boundaries.** `modes.check` validates a request before anything runs. Character-mode
    input is words to one character, never a command; only that character's context goes into its call.
    Director notes (`Story.direction`) change how the story is told, never a fact: anything a director wants
    to happen happens in a scene, through the validator. Developer endpoints stay 404 unless
    `STORY_DEBUG_VIEW` is on (and need `X-Debug-Token` when `STORY_DEBUG_TOKEN` is set); the full save export
    is a download only. Every value the page writes into HTML goes through `esc()`
    (`tests/test_stage6_modes.py` checks the whole script); imports are untrusted and get a new id.
15. **Media are an optional plugin that only reads.** Nothing outside `story_agent/multimedia/` imports it.
    It reads committed stories and writes only into `STORY_MEDIA_DIR/<asset_namespace>/`; a media failure
    never changes a story, a branch or a save. Storyboards and manifests hold public information only, job
    records no story text. Real providers, Blender and FFmpeg stay off unless `STORY_MEDIA_REAL=true` (and
    uploads unless `STORY_MEDIA_ALLOW_UPLOAD=true`); programs start only through `multimedia/runner.py` from
    argument lists, with a timeout, never through a shell and never with text a model wrote.

## Tests and evidence

- Every new capability needs tests. Never delete valid tests, weaken assertions or hard-code answers.
- Before calling a task done, run:
  ```bash
  python -m pyflakes story_agent tests evaluations
  python -m pytest -q
  python -m evaluations.run_eval --no-save
  ```
- Tests use the offline `MockLLM` and must not need network access, API keys or paid services.
- Report numbers only with their source (command, environment, sample size). Mock timings are not
  performance data. Never mark an untested task DONE.

## Safety and cost

- Never put API keys, tokens, personal data or private story context in code, logs, commits or fixtures.
  Metrics record call counts, durations and token counts, never prompt or story text.
- Private story context goes only to the provider of the agent's route. A fallback to another provider
  needs `fallback_cross_provider: true` in the route file, set by the owner.
- The response cache stays in process memory and its key always includes story, branch, version and
  audience; never persist it or share entries across those boundaries.
- Real model calls, paid APIs, large downloads and long renders are off by default. The real-model
  evaluation needs `--real`, `STORY_EVAL_REAL=1` and a `STORY_EVAL_MAX_CALLS` budget.
- Do not commit, push, force-push, rewrite history or delete branches without the owner's explicit consent.
  Keep the owner's uncommitted changes.

## Conventions

- Code, comments, docs and UI text are in English. Stories are English by default (`STORY_LANGUAGE`).
- Python 3.10+, Pydantic 2, standard library first. LLM-facing schemas: every field required, no dicts,
  no numeric constraints; clamp and validate in code.
- New agent: prompt in `prompts.py`, schema in `schemas.py`, class in `agents/`, label in
  `config.AGENT_LABELS`, trigger rule in `scheduler.py`, mock answer in `llm/mock_llm.py`, tests.
