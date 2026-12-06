# Architecture

Status: after roadmap stages 0-6 and the stage-7 media prototype (story schema version 5, SQLite schema version 3). This describes the code as it is, not the target.

## Runtime and entry points

| Item | Value |
|---|---|
| Language | Python 3.10+ (developed and tested on 3.12.3, Windows 11) |
| Install | `pip install -r requirements.txt` (or `pip install -e .[dev]`) |
| Web | `python -m story_agent.web` (FastAPI + one static page), default http://127.0.0.1:8000 |
| Terminal | `python -m story_agent` |
| Self-check | `python -m story_agent --check` |
| Tests | `python -m pytest -q` |
| Offline evaluation | `python -m evaluations.run_eval` |
| Memory evaluation | `python -m evaluations.memory_eval` (100 turns, synthetic) |
| Storage tool | `python -m story_agent.storage_tool {import-json,export-json,verify,backup,restore,check}` |
| Strategy comparison | `python -m evaluations.compare_strategies` (offline mock, simulated latency) |
| Media plugin (optional) | `python -m story_agent.multimedia {doctor,schema,storyboard,assets,provide,start,run,cancel,retry,status,jobs}` |
| Providers | Anthropic, OpenAI or any OpenAI-compatible server, offline `MockLLM` |

## A turn, as executed

```
web / cli ─▶ StoryEngine.play(story, input, request_id, expected_version, cancel, mode, target, command)
             │ duplicate request_id?      ─▶ return the stored result (nothing runs)
             │ expected_version mismatch? ─▶ StoryConflict (nothing runs)
             │ modes.check fails?         ─▶ ModeError (nothing runs; 422 on the web)
             ▼
   working = deep copy of story                         (all work happens on the copy)
   director style | pacing | plot ─▶ StoryEngine._direct: notes, or a Plot Planner re-plan; no scene
   Pacing Controller ─▶ reading: Scheduler.fast_intent or Intent Interpreter (reader mode), or a fixed
     reading (character mode: words to one character; director scene: the director's plan) ─▶ Policy Guard
   clarify | revise (snapshot rollback and/or Plot Planner) | advance | conclude
   strategy.choose (fast | balanced | cinematic, or auto per turn) ─▶ call budget for the turn
   scene:
     Scene Director (or a rule-based plan in fast mode) ─▶ Character Agent (if cast involved;
       separate calls run in parallel) ─▶ Narrator (streamed, provisional)
       ─▶ [Narrative Critic ∥ Chronicler] when review_reason() finds a risk; "revise" discards the
          record and the Narrator rewrites once ─▶ Chronicler: ChronicleDelta
       ─▶ propose_scene: events.delta_to_events ─▶ state_validator (nothing applied yet)
       ─▶ local repair: repairable rejections ─▶ Narrator rewrite ─▶ Chronicler (told the reasons)
          ─▶ validate again (strategy's round limit; what still fails is rejected, turn "degraded")
       ─▶ apply_scene: state_reducer.apply_events (accepted events only) ─▶ key events, beats
          ─▶ plot_graph.after_scene: check reached claims, close the impossible, keep one node ahead
       ─▶ Plot Planner re-plan (after a major turn, or when every planned node was closed off, budgeted)
   world step (stage 4, after the scene, not on a clarifying question):
     scheduler.npc_planning_candidates ─▶ Character Agent plan_next (important moments only, budgeted)
     world_sim.simulate: sync leavers ─▶ fire due events ─▶ execute model plans ─▶ routines ─▶ moods
       ─▶ discovery; each phase validated (offscreen rules, limits) and applied by the reducer
   commit (all or nothing):
     history guard (committed scenes, key events, event log and checkpoints unchanged; a retcon may
       change only what came after the snapshot it rolled back to)
     retcon: the original is saved first as a branch of its own (removed again if the commit fails)
     version + 1, checkpoint appended, request remembered, metrics stamped
     storage.save(working, expected_version=old)       (JSON: CAS + temp file + os.replace;
                                                        SQLite: one BEGIN IMMEDIATE transaction)
     working's fields copied into story                (only after the save succeeded)
```

Every model call goes through `telemetry.InstrumentedLLM`, which records agent, route, model, attempts,
fallback, duration, tokens (including provider cache reads/writes), prompt/answer/cacheable sizes, cache
hits, parallel group and error type; it checks the cancel flag and the turn budget before each call and the
cancel flag on every streamed chunk. Below it sits either one provider client or the `ModelRouter`.

## Modules and real dependencies

Extracted from the import statements (`story_agent/`):

| Module | Role | Imports |
|---|---|---|
| `engine` | Orchestrator, turn transactions, strategy and budget per turn, local repair | agents, config, context, llm.base, llm.cache, models, pacing, parallel, policy, scheduler, schemas, state_manager, storage, strategy, telemetry |
| `agents/*` | The eight agents (one prompt, schema, method each) | context, llm.base, models, pacing, prompts, schemas |
| `scheduler` | Which agents run; dispatch trace; review risk; rule scene plan; plain-action reading | config, models, schemas |
| `strategy` | fast / balanced / cinematic / auto profiles and the per-turn choice | models, pacing |
| `world_sim` | World clock, scheduled world events, NPC routines, moods, meetings, discovery | events, models, scheduler, schemas, state_reducer, state_validator |
| `plot_graph` | Story graph: clamp Planner nodes, conditions, reached claims, invalidation, alternatives, lookahead, prompt rendering | models, schemas |
| `branching` | Restore points, restore by replay, fork, kept originals, timeline, lineage, media namespace, save import | models, state_reducer |
| `parallel` | Bounded, cancellable, ordered parallel jobs inside a turn | llm.base, telemetry |
| `policy` | Hard rules on the decision | models, pacing, schemas |
| `pacing` | Progress, tension target, length limit | models |
| `state_manager` | Story creation, beat replacement and re-plans, scene commit, legacy adapter | events, llm.base, models, plot_graph, schemas, state_reducer, state_validator |
| `events` | Delta / legacy chronicle -> ordered `DomainEvent`s | models, schemas |
| `state_validator` | Deterministic rules on events | models, state_reducer |
| `state_reducer` | Pure `apply_events`, `replay` | models |
| `context` | Prompt rendering shared by agents, per-agent budgets | memory, models, schemas |
| `memory` | Memory layers L1-L5, audiences, lexical/optional-vector retrieval | models |
| `views` | `player_view` allowlist, `debug_view`, `developer_view`, transcript and save exports | branching, models, modes, pacing |
| `modes` | Play modes: request checks, who can be talked to, fixed readings and scene guidance | models, scheduler, schemas |
| `telemetry` | Metrics, cancellation, call/token budget, response-cache lookup, metrics log, recent turns | llm.base, llm.cache, models |
| `storage` | Storage protocol and factory, JSON store, compare-and-swap, migration backup | config, models |
| `sqlite_storage` | SQLite store: transactions, event table, projections, FTS, migrations, backup | memory, models, storage |
| `storage_tool` | JSON import/export, verify, backup, restore (CLI) | sqlite_storage, storage, state_reducer |
| `models`, `schemas`, `config`, `prompts` | Data and configuration | (none inside the package, except config in scheduler/doctor/llm) |
| `llm/*` | Provider adapters, error classes, mock, usage reporting, router, response cache | llm.base (+ schemas for the mock, config for the factory and router) |
| `web.app`, `cli`, `doctor` | Interfaces | engine, views, storage, telemetry, llm, config |
| `multimedia/*` (optional plugin) | Storyboards, asset manifest, media providers, Blender and FFmpeg plans, media jobs, its CLI | branching, config, models, state_reducer (+ storage through its CLI) |

There are no import cycles. `models` depends on nothing in the package. Nothing outside `multimedia/` imports
it (a test checks this in a fresh process).

## The eight agents as actually called

| Agent | Called when (Scheduler / engine) | Output | Calls per turn |
|---|---|---|---|
| World Architect | `start` only | `WorldBlueprint` | 0 (1 at creation) |
| Plot Planner | `start`; player redirects the plot; Chronicler reports `major_turn`; (balanced, cinematic) every planned node was closed off by the player's choices. Each plan carries the next 1-3 plot nodes | `PlotPlan` | 0-2 |
| Intent Interpreter | Free-form input; skipped for a picked suggestion, the End command, or (fast) a plain first-person action that touches no world rule | `IntentReading` | 0-1 |
| Scene Director | Every scene; fast mode uses a rule-based plan for plain advance turns | `ScenePlan` | 0-1 |
| Character Agent | Cast members named in the plan (up to 3); off in fast mode; balanced: one call per character with private context, the rest batched; cinematic: one call each. Behind the scenes: one offscreen character's plan at an important moment | `CharacterActions`, `NPCPlanProposal` | 0-4 |
| Narrator | Every scene, plus one rewrite if the Critic asks, plus one per repair round | prose (streamed) | 1-4 |
| Narrative Critic | `scheduler.review_reason` by policy: hard risks always; balanced adds medium risks; cinematic every scene | `CriticReport` | 0-1 |
| Chronicler | Every scene (in parallel with the Critic when both run), plus one per repair round | `ChronicleDelta` | 1-4 |

Parallel work (stage 3) is limited to steps that do not depend on each other: separate Character Agent
calls, and the Critic with the Chronicler on the same finished draft. The Narrator never runs in parallel
with anything that reads its draft. Retries: without `MODEL_ROUTES` the provider SDKs retry transport
errors (invisible to the metrics); with routes, the SDK retries are off and the router retries transient
errors itself, so every attempt is counted. A failed turn commits nothing; the player can try again with
the same request id, and calls that already succeeded in the failed attempt are served from the response
cache.

## State model (schema 2, extended in 3 and 4)

- **Authoritative history**: `story.event_log` (`DomainEvent`s, append-only, numbered `evt_<turn>_<seq>`,
  tied to `turn_<n>` and `scene_<n>`). `story.state == replay(story.initial_state, story.event_log)` holds
  after every committed turn, including retcons (snapshots record the event log length and truncate it).
- **Narrative record**: `story.events` (`KeyEvent`, human-readable key events), `story.segments` (prose).
- **Entities**: the protagonist is `protagonist`; other characters are identified by name (case-insensitive)
  in events and have a stable id (`npc_<slug>`, schema 3) that `find_character` also accepts; `world` is
  where found items come from and used items go.
- **Validator rules**: entity existence or legal introduction (max 3 per scene); item ownership (giver must
  hold it; a known item cannot be handed over by a third party; the dead cannot receive); the dead cannot
  act, learn, remember or enter; revival only if a world rule mentions it; time only forward (minutes,
  <= 10 years per scene); knowledge needs a source (witnessed/discovered while present, or told by someone
  present and alive); only open threads can be resolved; the turn counter advances by exactly one.
- **Not checked deterministically**: whether free text obeys the meaning of a world rule (e.g. "no one may
  leave the harbour"). That remains with the Narrative Critic.

## Key design decisions (stage 1)

1. **Rejected events are dropped, the turn still commits.** Rejecting a whole turn for one bad event would
   make play fragile; committing an illegal change would corrupt the state. Each rejection is stored with
   its reason in `DecisionRecord.validation`. Trade-off: prose may mention something the state refused
   (e.g. a handover of an item the giver never had). Stage 3's structured local repair can close that gap.
2. **One authoritative path.** The legacy full-state `Chronicle` is still accepted by
   `state_manager.apply_chronicle`, but it is diffed into events and applied by the same reducer; there is
   no second state. It is treated as trusted input (not validated) for backwards compatibility only.
3. **NPC inventories are partial knowledge.** An NPC can hand over an item nobody is known to hold
   (their possession was simply untracked), but not one the protagonist or another character holds.
4. **Atomicity claim is limited to one file.** A JSON save is a single `os.replace`. The compare-and-swap
   lock covers threads in one process, not separate processes; SQLite (stage 2) will make that a real
   transaction.
5. **Player view by allowlist.** The web API and CLI build the player's data field by field. NPC
   motivations, secrets, private knowledge, inventories, future beats, the current beat's goal and the
   planned central conflict are hidden. The decision rationale written by the Intent Interpreter is still
   shown (known residual risk: a model could mention a hidden fact in it).

## Storage (stage 2)

`create_storage(settings)` returns `JSONStorage` (default) or `SQLiteStorage` (`STORAGE_BACKEND=sqlite`).
Both implement `save(story, expected_version)` (compare-and-swap), `load`, `delete`, `list`,
`stored_version`. The engine only uses this protocol.

SQLite layout (`sqlite_storage.MIGRATIONS`, schema version in `schema_meta`; 3 since stage 5). Every
branch is a row of its own in `stories`, with `branch_id`, `lineage_id`, `branch_label`, `parent_story_id`,
`parent_branch_id`, `fork_turn_id` and `created_at` columns; every other table is keyed by story id, so
branches never share events, turns, snapshots or projections:

| Table | Content | Source of truth? |
|---|---|---|
| `stories` | Full story JSON, version, schema, title, branch/lineage columns | yes (with `events`) |
| `events` | One row per `DomainEvent` (type, actor, target, item, value, turn, scene) | yes |
| `turns` | One row per `DecisionRecord` (request id, decision, metrics) | yes |
| `snapshots` | State and outline after every committed version | yes |
| `characters`, `character_knowledge`, `relationships`, `foreshadowing`, `memory_items`, view `world_facts` | Projections, rebuilt in the same transaction on each commit | no, derived |
| `memory_fts` | FTS5 (trigram) over `memory_items` | no, derived |

A save is one `BEGIN IMMEDIATE` transaction: version check, story row, appended events (the common prefix is
kept; a retcon truncates), turns, snapshots, projections. Any error rolls everything back. Schema upgrades
copy the file to `<db>.bak-v<old>` first.

## Memory and retrieval (stage 2)

`memory.build_memory(story)` derives memory items from the committed story; nothing is stored that cannot
be rebuilt from it.

| Layer | Content | Visibility |
|---|---|---|
| L1 | Current situation, last input, last scene | public |
| L2 | Domain events of the last 5 turns | public (knowledge events private to the learner) |
| L3 | Key events, significant domain events (deaths, transfers, threads) | public |
| L4 | Character knowledge and memories, with the event that gave them | `private:<name>` |
| L5 | World rules, places, identities, holdings, deaths, open threads; NPC secrets and goals; pending plot | public / `private:<name>` / `hidden` |

Audiences: `player` (public only), `character:<name>` (public + own private), `author` (everything; used by
planning agents). Retrieval filters by audience before ranking, so a forbidden item can never be returned.
Ranking: IDF-weighted term overlap (Latin words without stop words, CJK character bigrams), entity match,
importance and recency, plus cosine similarity when an embedder is configured. Each agent passes a query
(player input, scene goal or planning request) and gets results within its budget
(`memory.MEMORY_BUDGETS`, `context.CONTEXT_BUDGETS`).

## Routing, strategies and cost control (stage 3)

**Model Router** (`llm/router.py`). `MODEL_ROUTES` names a JSON file with `routes` (provider, `model` or
`model_env`, base URL, timeout, retries, backoff, effort, context budget, capabilities, prompt cache,
fallback, `fallback_cross_provider`), `agents` (role -> route) and `default`. Example:
`configs/model_routes.example.json`. Model names come from the file or the environment, never from code.

| Error kind | Retried | Fallback |
|---|---|---|
| timeout, rate_limit, overloaded, server, connection | yes, backoff `backoff_s * 2^n * (0.5..1)` (max 30 s) or the provider's `retry-after` | yes |
| not_found | no | yes |
| auth, bad_request, refusal, truncated, invalid_output, budget, unknown | no | no |

A stream that already showed text is never retried. A fallback to a route of another provider happens only
when the primary route says `fallback_cross_provider: true` (private story context goes to that provider).

**Strategies** (`strategy.py`, `STORY_STRATEGY`):

| | fast | balanced (default) | cinematic | auto |
|---|---|---|---|---|
| Design calls / call limit | 2-3 / 6 | 3-5 / 9 | 5-8 / 14 | per turn |
| Scene plan | rules for plain moves | model | model | per turn |
| Character Agent | off (Narrator voices the cast) | grouped by privacy | one call each | per turn |
| Critic policy | hard risks | hard + medium risks | every scene | per turn |
| Repair rounds | 0 | 1 | 2 | per turn |

`auto` picks cinematic for openings, endings, revisions, climaxes and high-risk input (confront, betray,
kill, reveal, ...), balanced for tense scenes or named cast, fast for picked suggestions and short plain
moves. The choice and its reason are in `DecisionRecord.dispatch_notes` and `TurnMetrics.strategy`.

**Budget**: each turn has a call limit (the strategy's, or `TURN_MAX_CALLS`) and an optional
`TURN_MAX_TOKENS`. Optional steps (Character Agent, Critic, repair, re-plan) are skipped first with a
reason in the trace; a required call over the limit raises `BudgetExceeded` and the turn commits nothing.

**Response cache** (`llm/cache.py`, `RESPONSE_CACHE`): in process memory, LRU (256) with a 30-minute TTL.
Keys include the prompt version, provider, model, role, call kind, schema, story id, branch, story version,
audience and a hash of the prompt, so answers never cross stories, branches, committed versions or
permission boundaries. Its purpose is a retried turn; committed turns do not share entries.

**Prompt caching**: agents put `CACHE_BREAK` after the stable world/cast part of the prompt. With
`ANTHROPIC_PROMPT_CACHE=true` the Anthropic adapter sends the system prompt and that prefix with
`cache_control: ephemeral` and records cache read/write tokens; every other client gets the marker replaced
by a blank line. Off by default and not yet verified against the real API.

**Quality evaluation** (`evaluations/quality.py`): six dimensions weighted 25/20/20/15/10/10 (world
consistency, causality, character consistency, player agency, literary quality, emotion and pacing),
scored by deterministic proxies, optionally combined with a model judge and calibrated against human scores
(Spearman). The thresholds are uncalibrated configuration, not quality claims.

## The world behind the scenes (stage 4)

`world_sim.simulate(story)` runs after each turn's scene, inside the turn transaction. It never calls a
model and never reads real time: the clock is `StoryState.clock_minutes`, which only the scene's
`time_advanced` events move.

| State | Meaning | Who may see it |
|---|---|---|
| `CharacterState.id` | stable id, never changes | everyone (an identifier) |
| `goal`, `plan`, `mood`, `relations` | what the character wants, intends, feels, how they regard others | the character and the author agents |
| `location` | whereabouts when not with the protagonist | author agents |
| `StoryState.scheduled` | pending world events (`ScheduledEvent`: id, due minute, kind, actor, place, public description, depth, origin) | author agents |
| `StoryState.world_log` | what happened offscreen (`WorldRecord`), with `discovered` | the player sees discovered records only (`world_news`) |

Order of one step (the conflict priority): the player's scene (already applied; characters in it are busy)
-> leavers stay where the scene was -> due events by due minute, chain depth, id (max 4 per turn, one own
action per character, the dead's and the busy's plans cancelled) -> Character Agent plans (proposals,
clamped) -> routines for characters with nothing pending (max 3 new per turn) -> moods from tension ->
discovery at the protagonist's location.

| Event | Visibility | Rule highlights |
|---|---|---|
| `npc_moved`, `mood_set`, `plan_set`, `goal_set` | offscreen | living NPC; a character in the player's scene cannot move away offscreen |
| `relationship_set` | offscreen (or public) | two different existing characters; the protagonist's feelings are never set |
| `world_event_scheduled` | offscreen only | unique id, not in the past, kind `npc_plan`/`meeting`, depth <= 2, <= 16 pending, no duplicate |
| `world_event_cancelled`, `world_event_fired` | offscreen only | must be pending; fired only when due, <= 4 per batch, not for the dead or the busy |
| `event_discovered` | public | an undiscovered record |

Offscreen events may never have the protagonist as actor or target, and no other event type may happen
offscreen (no items, knowledge or memories change behind the scenes).

Model planning (`scheduler.npc_planning_candidates`): offscreen cast members, at tension >= 8, after a death
or a plot change (cinematic: also a secret holder with no plan), not while a model plan for them is pending,
never under fast or baseline, at most `NPC_PLAN_CALLS` per turn and only within the turn's call budget.

## Story graph and branches (stage 5)

**Plans.** `PlotOutline.graph` holds the plot nodes ahead: important moments the story could reach, each
with preconditions (all must hold), triggers (any one makes an available node "due now"), people,
foreshadowing, consequences, and links: `group` (alternative branches; reaching one supersedes the others),
`after` (a merge: opens once any listed node is reached), `alternative_to` (a stand-in that waits on standby
until its original becomes impossible), kind `ending` (only the final scene can reach one). The Planner
proposes 1-3 at a time (`MAX_LOOKAHEAD`); when nothing is planned, the current outline beat stands in, so
fast turns need no extra call. Conditions use a small vocabulary that code evaluates against the state.

| Who | Sees the nodes? | Can change them? |
|---|---|---|
| Plot Planner | yes (open and recently reached) | proposes new ones; a re-plan supersedes the open ones |
| Scene Director | yes, with due / possible / waiting marks | no; stages a due node if the player's action allows |
| Chronicler | open ones, ids and goals | claims `nodes_reached`; `plot_graph` accepts or rejects each |
| Narrator, Character Agent, Intent Interpreter, Critic | no | no |
| Player (view, timeline, branch list) | no | no |

A node is never a fact: the event log is. Re-plans never touch reached nodes, done beats or anything
committed.

**Restore points.** Every committed version appends a `Checkpoint` (outline, choices, status, pending
question, and the lengths of event log, scenes, key events and decisions). `branching.restore(story, v)`
rebuilds version v: the state by `replay(initial_state, event_log[:n])`, the rest from the checkpoint and
prefixes of the append-only records. A retcon drops the checkpoints of the scene it removes.

**Branches.** `branching.fork(story, v)` makes a new story record (new id, new `branch_id`, same
`lineage_id`, `parent_story_id` / `parent_branch_id`, `fork_version`, `fork_turn_id`) from version v. Isolation
follows from the record: events, memory and SQLite projections are per story id; the response cache key holds
story id, branch and version; media (stage 7) go under `branching.asset_namespace(story)`. Switching branch
means loading another story record. Nothing deletes a branch automatically; deleting a parent leaves its
children complete.

**Retcons.** Rewriting the last scene works as before for the player. Before the rewrite is saved, the
original is saved as a branch "Original of turn N, before the rewrite" (`KEEP_REWRITTEN_SCENES`, default on),
so overwriting a scene never loses it.

| Surface | Timeline | Branches | Fork |
|---|---|---|---|
| CLI | `/timeline` | `/branches`, `/switch <id>` | `/fork <version> [label]` |
| Web API | `GET /api/stories/{id}/timeline` | `GET /api/stories/{id}/branches` | `POST /api/stories/{id}/branches` |
| Web page | Timeline tab | Timeline tab, start page | "Branch from here" |

## Play modes and who sees what (stage 6)

`modes.check` decides, before anything runs, whether a request fits its mode; the engine runs every mode as
a turn transaction that commits one version with a checkpoint and a `DecisionRecord` (`mode`, `target`).

| Mode | Input means | Agents | What can change |
|---|---|---|---|
| reader (default) | an action, a line of dialogue, or a request to the storyteller | as before | as before |
| character (`target`) | words or a gesture to one character who is alive and in the scene; never a command | no Intent Interpreter; Character Agent for that character only, alone in its call (audience `character:<name>`) | what the scene's events change, after the validator |
| director `style`, `pacing` | how the story is told | none | `Story.direction` only; no event, no scene |
| director `plot` | the direction of what has not happened | Plot Planner | future beats and plot nodes (`apply_replan`) |
| director `scene` | a scene staged from outside the story; the protagonist does not act on their own | as for a scene; no Intent Interpreter | what the scene's events change, after the validator |

`Story.direction` reaches the Scene Director and the Narrator as `DIRECTOR'S NOTES`; no other agent sees it.
Each checkpoint stores the notes, so restoring or forking a version brings back the notes of that version.

| Surface | Shows | Never shows | Access |
|---|---|---|---|
| Player view (page, turn stream, `GET .../{id}`, timeline, branches) | `views.player_view`: scenes, public cast, state the protagonist knows, done beats, branch labels, director's notes, who can be talked to | secrets, NPC knowledge, plans, plot nodes, checkpoints, event log, rejection reasons, prompts | everyone |
| Transcript export (`?kind=transcript`) | a subset of the player view | same as the player view | everyone |
| Developer view (`GET .../developer`, Developer tab, CLI `/dev`) | per version: call chain, models, durations, tokens, sizes, error types, events, rejections with reasons, world and plot reports; failed turns of this process | prompts and answers (never stored) | 404 unless `STORY_DEBUG_VIEW`; `X-Debug-Token` when `STORY_DEBUG_TOKEN` is set |
| Full record (`GET .../debug`) | the whole story record | prompts | as the developer view |
| Save export (`?kind=save`) | the complete save file, for import | prompts | everyone, unless `STORY_SAVE_EXPORT=false` (403) |

Save import (`POST /api/stories/import`, CLI `/import`, `branching.import_save`) treats the file as untrusted:
at most 20 MB, migrated and validated like a saved story, its state must equal its event log replayed and its
restore points must fit its history; it gets a new id and lineage, so it never overwrites or joins a story.

Error codes of the web API: 404 unknown story, version or invalid id (ids are checked by the store and never
used as paths); 409 stale `expected_version`, or a turn already running for that story (per-story lock; other
stories are not blocked); 422 a body that fails validation or a request that does not fit its mode; 401 a
missing or wrong developer token; 403 save export turned off; 413 an import over the size limit. A turn's
stream ends with `done`, or `error` with `code` `conflict`, `cancelled`, `model`, `invalid` or `internal`;
after any error nothing was saved, and the page offers Retry (same request id: a turn that did commit is
returned, never played twice) except for `conflict` (reload) and `invalid` (fix the request).

## Media plugin (stage 7, optional)

`story_agent/multimedia/` turns committed scenes into media. The engine, the web server and the CLI never
import it. It reads a story (through the story store, from its own CLI) and writes only into
`STORY_MEDIA_DIR/<lineage>/<branch>/<story id>/` (`branching.asset_namespace`), so branches never share media.

```
committed story ─▶ StoryboardGenerator (rules; the state of the version that committed each scene)
                     ─▶ Storyboard JSON (docs/schemas/storyboard.schema.json, validate_storyboard)
MediaPipeline.start ─▶ freeze storyboard.json in jobs/<job id>/, update assets.json (per branch)
MediaPipeline.run   ─▶ assets (placeholder pictures) ─▶ images (one per shot; stills mode)
                     ─▶ voice (one clip per subtitle cue, then the narration track) ─▶ sound (music,
                        ambience, effects) ─▶ subtitles (.srt) ─▶ render (Blender plan; blender mode)
                     ─▶ compose (FFmpeg plan) ─▶ job.json: status, input version, outputs, errors
```

| Module | Role |
|---|---|
| `storyboard` | `SceneSpec`, `ShotSpec`, `Storyboard`; the rules; JSON Schema and checks |
| `assets` | Asset manifest: stable ids, versions by public fingerprint, retired assets, owner-provided local files |
| `providers` | Image, speech and sound protocols; mock PNG/WAV providers; registry and gates |
| `blender_renderer`, `blender/render_scene.py` | Scene template, render plan and command; the script Blender runs |
| `video_composer` | .srt, narration track, ffconcat list, FFmpeg plan and run |
| `runner` | The only place a program is started: argument lists, no shell, timeout, limits, log file |
| `jobs` | Job records, `MediaPipeline` (start, run, cancel, retry), `JobStore` |
| `common`, `cli` | Settings (`MediaSettings.from_env`), errors, safe names, atomic writes; the command line |

Boundaries:
- **Read only.** A job never writes a story, a branch or a save; a media failure is recorded in `job.json`
  and changes nothing else. Inputs are frozen at `start()`, so a retry uses the same scenes even after the
  story moved on.
- **Public information only.** Storyboards and manifests hold scene text the player read, public names, roles,
  locations and descriptions, and the committed state's place, time, cast present and tension. Never secrets,
  knowledge, memories, plans, future beats, plot nodes or scheduled world events. Job records hold no story
  text at all (errors keep our own messages or only the exception type).
- **Off by default.** Real providers, Blender and FFmpeg run only with `STORY_MEDIA_REAL=true` and a real-run
  request; providers that send story text off the machine also need `STORY_MEDIA_ALLOW_UPLOAD=true`. Without
  them, mock providers make placeholder files and the render and compose steps stop at a written plan.
- **No shell.** Commands are argument lists built from settings, ids, numbers and job-folder paths; story text
  never appears on a command line (it is in the .srt file) and nothing a model wrote is executed.
- **No invented assets.** Blender arranges only what the prepared .blend contains; anything a scene needs that
  the template lacks is named before anything runs.
