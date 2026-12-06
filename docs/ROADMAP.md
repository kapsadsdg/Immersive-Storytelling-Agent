# Roadmap and progress

Source plan: `Immersive-Storytelling-Agent_2.0_Codex_Roadmap.txt`. Status values: TODO, IN_PROGRESS, DONE,
BLOCKED. A task is DONE only when it is implemented, tested and its acceptance gate passed.
Details and evidence for each stage are in `docs/DEVELOPMENT_LOG.md`.

| Stage | Priority | Theme | Status |
|---|---|---|---|
| 0 | P0 | Repository review, baseline, observability, evaluation | DONE |
| 1 | P0 | Event-based state, causal validation, turn transactions, player view | DONE |
| 2 | P0 | SQLite, event store, long-term memory, permission-aware retrieval | DONE |
| 3 | P0 | Model routing, cost control, quality evaluation | DONE (real-model targets open) |
| 4 | P1 | World clock, event scheduling, autonomous NPCs | DONE |
| 5 | P1 | Story graph, branches, rollback | DONE |
| 6 | P1 | Web/CLI experience, director and developer modes | DONE |
| 7 | P2 | Storyboards, voice, Blender, video (optional plugins) | PROTOTYPE DONE (mock and dry run; no real render) |

## Stage 0 - review and baseline

| Task | Description | Status | Where |
|---|---|---|---|
| 0.1 | Structure, Python, install, start and test commands | DONE | ARCHITECTURE.md "Runtime and entry points" |
| 0.2 | Read all modules; real dependency map | DONE | ARCHITECTURE.md "Modules and real dependencies" |
| 0.3 | Agent call map, parallelism, retries, commit and rollback | DONE | ARCHITECTURE.md "The eight agents as actually called" |
| 0.4 | Run the full baseline test suite | DONE | DEVELOPMENT_LOG.md, baseline: 82 passed |
| 0.5 | Per-turn observability (request id, agent, model, calls, time, tokens, errors, commit status) | DONE | `telemetry.py`, `DecisionRecord.metrics`, `story_agent.metrics` log |
| 0.6 | Offline evaluation and opt-in real-model evaluation | DONE | `evaluations/run_eval.py` |
| 0.7 | Fixed scenarios (10 categories) | DONE | `evaluations/scenarios.py` |
| 0.8 | Development documents, risks, scope per stage | DONE | AGENTS.md, docs/ |

Gate: architecture and run commands documented; baseline recorded; one full mock turn traceable (dispatch
trace + metrics + validation report + commit status); real-model evaluation configurable and refused without
explicit switches; no regression (all 82 baseline tests still pass). **Passed.**

## Stage 1 - world state, causal validation, turn transactions

| Task | Description | Status | Where |
|---|---|---|---|
| 1.1 | `DomainEvent` (id, type, turn id, entity ids, evidence scene, parameters) | DONE | `models.py` |
| 1.2 | Chronicler reports deltas; legacy full-state adapter | DONE | `schemas.ChronicleDelta`, `agents/chronicler.py`, `events.py`, `state_manager.apply_chronicle` |
| 1.3 | Pure reducer, deterministic replay | DONE | `state_reducer.py` |
| 1.4 | Deterministic validator (entities, items, life/death/revival, time, knowledge sources, threads, history) | DONE | `state_validator.py` |
| 1.5 | Turn transaction: work on a copy, commit once, discard on failure | DONE | `engine.py` (`_play`, `_commit`) |
| 1.6 | Idempotent requests, version checks, conflict refusal | DONE | `Story.request_log`, `JSONStorage.save(expected_version)`, web 409 |
| 1.7 | Player view by allowlist; CLI/stream/log checked | DONE | `views.py`, `web/app.py`, `cli.py` |
| 1.8 | `schema_version`, migration with defaults, backup before migration | DONE | `Story.migrate/from_saved`, `JSONStorage.load` |

Gate: legal events update the state and illegal ones do not; fault injection shows no partial or duplicate
commit and no lost events; the player view hides fixture secrets and future plot; all earlier tests pass.
**Passed** (126 tests). Limits are listed in the development log.

## Stage 2 - SQLite, long-term memory, fact retrieval

| Task | Description | Status | Where |
|---|---|---|---|
| 2.1 | Storage interface; JSON kept; SQLite (stdlib sqlite3) added | DONE | `storage.StorageBackend`, `create_storage`, `sqlite_storage.py` |
| 2.2 | Tables: stories, snapshots, turns, events, characters, knowledge, relationships, foreshadowing, memory items, world facts view, FTS | DONE | `sqlite_storage._DDL_V1` |
| 2.3 | One transaction per commit; schema migrations with backup; JSON import/export; backup and restore | DONE | `SQLiteStorage.save/_migrate/backup`, `storage_tool.py` |
| 2.4 | Five memory layers L1-L5 | DONE | `memory.build_memory` |
| 2.5 | Retrieval by story, permission, entity, time, importance; FTS5 trigram + LIKE for short CJK terms; CJK bigram ranking | DONE | `memory.MemoryIndex`, `SQLiteStorage.search` |
| 2.6 | Optional embeddings; works without them | DONE | `MemoryIndex(embedder=...)`, degradation test |
| 2.7 | Per-agent context budgets, fixed sections first | DONE | `context.CONTEXT_BUDGETS`, `memory.MEMORY_BUDGETS` |
| 2.8 | Retrieval cites events; summaries never override facts; no cross-character leaks (incl. Character Agent prompts) | DONE | `MemoryItem.sources`, `visible_to`, `agents/character_agent.plan_calls` |

Gate: JSON saves migrate losslessly with the originals untouched (tested, and run on copies of the five
real saves); 100-turn simulation traces key events and item ownership (recall@5 = 1.0 on 50 labelled
samples, synthetic); private facts never reach another character's prompt or the player; earlier tests pass.
**Passed** (146 tests).

## Stage 3 - model routing, cost control, quality evaluation

| Task | Description | Status | Where |
|---|---|---|---|
| 3.1 | Per-agent Model Router: provider, model (from config or env, never hard-coded), timeout, retries, context budget, capabilities | DONE | `llm/router.py`, `configs/model_routes.example.json`, `MODEL_ROUTES` |
| 3.2 | Strategies fast / balanced (default) / cinematic, plus auto; hard validation never skipped | DONE | `strategy.py`, `STORY_STRATEGY`, `engine._play/_scene` |
| 3.3 | Response cache keyed by prompt version, provider, model, role, schema, story, branch, version, audience; opt-in Anthropic prompt caching on the stable prefix; hit counts recorded | DONE | `llm/cache.py`, `CACHE_BREAK`, `ANTHROPIC_PROMPT_CACHE`, `TurnMetrics.cache_hits` |
| 3.4 | Parallel only for independent work (separate Character Agent calls; Critic with Chronicler on the same draft); bounded, timed out, cancel propagated, ordered merge | DONE | `parallel.run_parallel`, `MAX_PARALLEL_CALLS`, `PARALLEL_TIMEOUT_S` |
| 3.5 | Risk-triggered Critic (hard / risk / always); every turn still passes the validator | DONE | `scheduler.review_reason` |
| 3.6 | Structured local repair with a round limit; re-record and re-validate; degraded flag; nothing unvalidated is committed | DONE | `engine._scene`, `ValidationReport.repaired/degraded`, `Chronicler.record(corrections=...)` |
| 3.7 | Error classes, exponential backoff with jitter, retry-after, controlled fallback (cross-provider only with consent), call and token caps | DONE | `llm/base.LLMError`, `ModelRouter._attempts`, `TurnBudget`, `TURN_MAX_CALLS/TOKENS` |
| 3.8 | Six weighted quality dimensions; deterministic proxies + optional model judge + human calibration (Spearman); thresholds uncalibrated | DONE | `evaluations/quality.py` |
| 3.9 | Before/after comparison: calls, chars, simulated P50/P95, retry rate, state errors, quality | DONE (mock only) | `evaluations/compare_strategies.py` |

Gate: agent models are configurable without editing agent code (tested); ordinary turns use 2-4 calls on
the mock (balanced 3.8, fast 2.2, auto 3.0); no strategy adds rule violations or knowledge leaks (0 rejected
at commit, 0 invariant failures, 0 secrets in the player view, 10/10 scenarios under all five strategies);
only mock data is reported. **Passed** (198 tests) **for the mock-verifiable criteria.**

Open, needs authorised real-model runs (**BLOCKED** on consent for paid API calls): the token target
(-30% to -50%) and the latency target (-30%). On the mock the fast strategy measured -26.9% prompt
characters and -24.7% simulated P50 latency against the baseline dispatch; the -39.6% (balanced) and
-54.6% (fast) "billed prompt" numbers are estimates that assume Anthropic prompt caching works as priced,
which has not been checked against the real API. See the development log for the method.

## Stage 4 - world clock, event scheduling, autonomous NPCs

| Task | Description | Status | Where |
|---|---|---|---|
| 4.1 | WorldClock and EventScheduler; world time moves only with the scenes' own time events | DONE | `world_sim.WorldClock`, `StoryState.scheduled`, `world_sim.simulate` |
| 4.2 | NPC stable ids, goal, mood, relations, whereabouts, private knowledge, plan; new characters mid-story get ids | DONE | `CharacterState` (schema 3), `models.npc_id`, reducer `character_introduced` |
| 4.3 | Rule-driven NPC behaviour; Character Agent only at important moments | DONE | `world_sim._routines/_moods/_effects`, `scheduler.npc_planning_candidates`, `CharacterAgent.plan_next` |
| 4.4 | Propose -> execute deterministically -> record; plans are not facts; explicit conflict priority | DONE | `NPCPlanProposal`, `world_sim.execute_plan`, `_fire_due` order |
| 4.5 | Trigger, cancel, dedupe, max pending, max fired per turn, chain depth | DONE | `MAX_*` in `models.py`, `state_validator.check_world` |
| 4.6 | Isolated private context for important characters; no cross-character secrets | DONE | `plan_next` prompt, `has_private_context`, memory audiences |
| 4.7 | New event types: relationship, mood, plan, goal, NPC move, world event scheduled/cancelled/fired, discovered | DONE | `models.EventType`, `state_reducer`, `state_validator` |
| 4.8 | Offscreen vs discovered vs visible; NPCs never act for the player | DONE | `DomainEvent.visibility`, `WorldRecord.discovered`, `views.player_view["world_news"]`, `OFFSCREEN_TYPES` |

Gate: the world produces rule-abiding offscreen events as turns advance (scenario `offscreen_world`, 40-turn
limits test); NPC knowledge and goals stay separate and nothing spreads offscreen (tested); every change is
an event and save/load/replay agree on JSON and SQLite, including retcons and a schema-2 save and a
schema-1 database (tested; real saves rehearsed on copies 5/5); model planning is bounded (at most
`NPC_PLAN_CALLS` per turn, never under fast, inside the call budget) and event counts are capped.
**Passed** (221 tests, 11/11 scenarios under all five strategies).

## Stage 5 - story graph, branches, rollback

| Task | Description | Status | Where |
|---|---|---|---|
| 5.1 | Plot Planner output extended to a story graph: node id, goal, preconditions, triggers, status, people, foreshadowing, consequences | DONE | `PlotNode`, `Condition`, `StoryGraph` in `models.py` (inside `PlotOutline`), `NodeSpec` in `schemas.py`, `plot_graph.add_nodes` |
| 5.2 | Limited lookahead (1-3 nodes); an unexpected player choice re-plans only the future | DONE | `MAX_LOOKAHEAD`, `plot_graph.settle` (beat stand-in, no model call), `scheduler.plot_replan_reason`, `state_manager.apply_replan` |
| 5.3 | Branch, merge, invalidate, alternative goals, optional endings; plans are not facts and never reach the player | DONE | `group`, `after`, `alternative_to`, kind `ending`; `plot_graph.after_scene` checks every reached claim; `views.player_view` leaves the graph out |
| 5.4 | Branch from any committed version with `parent_branch_id` and `fork_turn_id`; later events, memory, cache and media isolated | DONE | `branching.fork/create_branch`, branch fields on `Story` (schema 4), one record per branch, `CacheScope`, `branching.asset_namespace` |
| 5.5 | Restore any committed version by checkpoint + event replay; switch branches; timeline; no deletion without the user | DONE | `Story.checkpoints`, `branching.restore`, `branching.timeline/lineage`, `/timeline` `/branches` `/fork` `/switch` (CLI), `GET .../timeline`, `GET/POST .../branches` (API) |
| 5.6 | Compatible last-scene rewrite/rollback | DONE | Retcon unchanged for the player; the original is kept as a branch (`KEEP_REWRITTEN_SCENES`), the history guard allows changes only after the rolled-back snapshot |

Gate: two different, independent routes from one historical version (tested); after a branch switch or a
restore, items, characters, memory, time and plot progress match what was recorded at that version, on
JSON and SQLite (tested for every version); no later event, response-cache entry or private knowledge
crosses branches (tested, with a positive cache control); re-planning never deletes or changes committed
events, segments, key events, checkpoints, done beats or reached nodes (tested). Schema-3 saves and
schema-2 databases migrate with backups (tested; real saves rehearsed on copies 5/5).
**Passed** (249 tests, 12/12 scenarios under all five strategies).

## Stage 6 - Web/CLI experience, director and developer modes

| Task | Description | Status | Where |
|---|---|---|---|
| 6.1 | Change the existing page step by step; no React/Vue, no build tools | DONE | `web/static/index.html` keeps its layout, colours and controls; additions only (mode bar, Cancel, Retry, draft marker, two tabs, import) |
| 6.2 | Reader mode: story text, free action, optional suggestions, character states, timeline | DONE | Default mode (unchanged turn path); State tab; new Timeline tab (versions, branches, export) |
| 6.3 | Character mode: talk with one NPC within their knowledge and state | DONE | `modes.py` (`check`, `talk_targets`, `character_reading`), `StoryEngine._scene(focus=)`: no Intent Interpreter, one Character Agent call in audience `character:<name>`; only alive characters present in the scene |
| 6.4 | Director mode, kept apart from player actions; style, pacing, scene planning; fact changes through the rules and the event log | DONE | `Story.direction` (schema 5), `StoryEngine._direct` (style, pacing, plot re-plan), director scenes through `_play` -> Chronicler -> validator -> events; `DIRECTOR'S NOTES` in the Scene Director and Narrator prompts only |
| 6.5 | Developer mode: call chain, latency, tokens, errors, state changes; off by default or protected; no hidden plot for players | DONE | `views.developer_view`, `telemetry.recent_turns`, `GET .../developer` (404 unless `STORY_DEBUG_VIEW`; `STORY_DEBUG_TOKEN` adds an `X-Debug-Token` check), Developer tab only when offered, CLI `/dev` |
| 6.6 | Busy state, cancel, retry, branch switching, save import/export; streamed text marked as a draft; no private prompts in the stream | DONE | Cancel button (`POST .../cancel`), Retry with the same request id, "Draft" marker until the commit, Timeline tab (fork, switch), `GET .../export?kind=transcript|save`, `POST /api/stories/import` (`branching.import_save`), CLI `/export` `/import` |
| 6.7 | API validation, error codes, concurrency, path safety, log redaction, output escaping | DONE | 422 for requests that do not fit their mode, 409 / 404 / 401 / 403 / 413 codes, per-story locks, ids checked by the store, metrics without text, every page interpolation escaped (checked by a test) |
| 6.8 | README, configuration examples, test commands, migration notes | DONE | `README.md`, `.env.example`, `docs/ARCHITECTURE.md`, this file, `docs/DEVELOPMENT_LOG.md` |

Gate: the earlier CLI and web features still work (all earlier tests unchanged and passing, the page keeps its
layout); the new modes have tested boundaries (a character's call holds only their context; words to a
character are never commands; a director's note changes no fact; a director's scene changes facts only
through the validator); each turn's commit status ("Saved as version N", the timeline, the developer view)
and the visible branches can be seen; errors are recoverable (cancel, retry without double play, 409 and
422 leave the story unchanged); the player view, the developer view and the two exports each carry only
what they should (tested on the stream, the views and the files); new APIs, the CLI and the page's flows
are tested, and the page was checked in a browser. Schema-4 saves migrate with a backup (tested; real
saves rehearsed on copies 5/5). **Passed** (273 tests, 13/13 scenarios under all five strategies).

## Stage 7 - optional media: storyboards, voice, Blender, video

Scope for now, as agreed: an independent plugin and a mock prototype that prepares headless Blender rendering.
Real media generation (Blender, FFmpeg, paid image or voice services) needs the owner's separate authorization
and was not run. Status DONE below means implemented and tested with mocks and dry runs.

| Task | Description | Status | Where |
|---|---|---|---|
| 7.1 | StoryboardGenerator: committed scenes as SceneSpec / ShotSpec (scene id, location, character ids, shots, lighting, action, dialogue, duration, sound, subtitles) | DONE | `multimedia/storyboard.py` (rules, no model call; each scene uses the state of the version that committed it), JSON Schema `docs/schemas/storyboard.schema.json`, `validate_storyboard` |
| 7.2 | Character, location and voice asset manifest; stable ids and versions; licensed material only; no downloads or uploads by default | DONE | `multimedia/assets.py`: ids from the stable state ids, a new version only when the public description changes, unused assets retired (never removed), owner-provided local files with a stated license, one manifest per branch |
| 7.3 | Replaceable image, TTS, sound-effect and music providers; mock/placeholder first; real services only by configuration and authorization | DONE (mock providers only) | `multimedia/providers.py`: protocols, deterministic mock PNG and WAV (standard library), `register()`, gates `STORY_MEDIA_REAL` and `STORY_MEDIA_ALLOW_UPLOAD`. No real provider is included |
| 7.4 | BlenderRenderer: prepared .blend, cameras, lights, character positions, existing animation, headless render; configurable blender.exe path | DONE as dry run; real render BLOCKED | `multimedia/blender_renderer.py` (plan, argument-list command `blender -b <scene.blend> --python-exit-code 1 -P render_scene.py -- --spec ... --out ...`, frame count check), `multimedia/blender/render_scene.py` (runs inside Blender; its pure functions are tested). Never run in Blender: Blender is not installed, no .blend scene exists, and a real render needs the owner's authorization |
| 7.5 | A simple reproducible scene template first; clear errors when assets are missing | DONE (format and checks); real template BLOCKED | `RenderTemplate` (cameras per framing, light and set collections, character rigs with actions, marks), `blender/template.example.json`; `MissingAssetsError` names everything missing before anything runs. The .blend scene itself has to be made by the owner |
| 7.6 | FFmpeg: pictures, voice, music, subtitles; configurable path; argument arrays, timeouts, resource limits; never model-written shell | DONE as dry run; real run not done | `multimedia/video_composer.py` (.srt, narration track, ffconcat list, a filter graph of filter names and numbers only; story text never on the command line), `multimedia/runner.py` (list-only commands, no shell, timeout, below-normal priority on Windows, CPU and file-size limits on POSIX, output in a log file). An opt-in test runs FFmpeg (`STORY_MEDIA_FFMPEG_TEST=1`); it was not run |
| 7.7 | Resumable media jobs: status, input scene version, output paths, errors; start, cancel, retry; a media failure never undoes committed text | DONE | `multimedia/jobs.py`: the storyboard frozen per job, atomic files, resume from the step that stopped, cancel between files (also from another process), recovery of jobs left running, errors without story text; jobs only read stories |
| 7.8 | Dry run without Blender or TTS; mock tests; real rendering only with dependencies, assets, budget and authorization | DONE | Dry run is the default; `tests/test_stage7_multimedia.py` (55 tests, 1 of them opt-in and skipped); `python -m story_agent.multimedia` (doctor, schema, storyboard, assets, provide, start, run, cancel, retry, status, jobs) |

Gate: committed scenes give storyboard JSON that passes the schema (tests; also copies of the five real saves:
15 scenes, 0 problems); the text engine runs every test without Blender and never imports the plugin (checked
in a fresh process); a media failure leaves the story, its branches and its saved files byte for byte
unchanged (tested); only interface and mock results are reported. **Passed for the prototype** (327 tests
passed, 1 opt-in skipped; 13/13 scenarios under all five strategies). **Not verified**: "with suitable
Blender assets and the executable, a short clip renders without a window" (no Blender, no .blend assets, no
authorization for a real render).
