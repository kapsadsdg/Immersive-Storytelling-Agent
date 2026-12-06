# Development log

Newest entry first. Every number below comes from a command run in the stated environment.

---

## 2026-12-05 - Stages 0 and 1

Environment: Windows 11, Python 3.12.3, project `.venv` (anthropic 1.13.0, openai 3.28.0, pydantic 2.14.0,
fastapi 0.143.0, uvicorn 0.54.0, rich 15.0.0, python-dotenv 1.2.4, pytest 9.1.1, httpx 0.28.1,
httpx2 2.13.1, pyflakes 4.0.3). Provider in all tests: offline `MockLLM`. No real model was called.
Starting point: commit `7ba44dd` ("Initial open-source release"), clean working tree except the roadmap file.

### Stage 0 - baseline and findings

**Baseline** (before any change):

| Command | Result |
|---|---|
| `python -m pytest -q` | 82 passed, 0 failed, 0 skipped (5.57 s) |
| `python -m pyflakes story_agent tests` | clean |

**Findings in the code as it was**

1. The Chronicler returned the whole world state every scene and `apply_chronicle` replaced
   `story.state` with it. Anything the model forgot (an item, a character's attitude, an open thread) was
   silently lost, and nothing checked whether a change was legal.
2. The engine changed the story object in place while a turn ran. A failure mid-turn left the CLI's
   in-memory story half-changed (decision appended, snapshot pushed). `start()` saved the new story
   before its opening scene existed, so a failed opening left an empty story on disk.
3. The web API loaded a story before taking its lock, so a turn could start from a stale copy.
4. `GET /api/stories/<id>` and the streamed `done` events contained the full record: every secret, NPC
   private knowledge and the whole future outline. The page hid secrets only on the client side.
5. No request ids, no version numbers, no protection against duplicate or concurrent turns, no metrics.
6. Character identity is the name (no stable IDs); NPCs had no inventory or life status.
7. Agent calls are sequential by design (each step feeds the next). Retries exist only inside the SDKs
   (3, invisible), the OpenAI JSON-mode repair (1) and the Critic rewrite (1).
8. Rollback existed only for the last scene (4 snapshots kept).

**Risks noted for later stages**: prose can still mention a change the validator rejected (stage 3 local
repair); cross-process writes are not locked (stage 2 SQLite); names as IDs (stage 4); the Intent
Interpreter's rationale is shown to the player and could in principle mention a hidden fact (stage 6
developer mode should move it).

### Stage 0 - what was added

- `telemetry.py`: `InstrumentedLLM` (per call: agent, kind, model, duration, input/output tokens when the
  provider reports them, error type; never text), `turn_scope` (per-thread via context variables),
  cancellation checkpoints, one JSON line per turn on the `story_agent.metrics` logger.
- Adapters report token usage (`llm/base.report_usage`): Anthropic for structured and streamed calls,
  OpenAI for structured calls. Not available: streamed OpenAI usage, SDK-internal retries.
- `evaluations/`: 10 fixed scenarios covering the 10 required categories; offline runner with scripted
  Chronicler output and fault injection; real-model mode that refuses unless `--real`,
  `STORY_EVAL_REAL=1` and `STORY_EVAL_MAX_CALLS>0` are all set, with a run-wide call budget.
- Docs: `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, this log.

### Stage 1 - what was implemented

| File | Purpose |
|---|---|
| `story_agent/models.py` | `DomainEvent`, `ValidationReport`, `CallMetric`, `TurnMetrics`, `RequestRecord`; `Story.schema_version/version/initial_state/event_log/request_log/migrated_from`; NPC `alive`/`inventory`; `StoryState.clock_minutes`; snapshots record the event log length; `Story.migrate/from_saved` |
| `story_agent/schemas.py` | `ChronicleDelta` (+ `ItemMove`, `NewCharacter`, `CharacterChange`, `KnowledgeGain`); legacy `Chronicle` kept |
| `story_agent/events.py` | Delta -> ordered events; legacy full-state chronicle -> diffed events |
| `story_agent/state_reducer.py` | Pure `apply_events` / `replay` |
| `story_agent/state_validator.py` | Deterministic rules, sequential validation with reasons |
| `story_agent/state_manager.py` | `commit_scene` (validated path), `apply_chronicle` as adapter, `initial_state` at creation |
| `story_agent/engine.py` | Turn transactions, history guard, versions, idempotent requests, cancellation, metrics |
| `story_agent/storage.py` | Compare-and-swap save, temp-file cleanup on failure, backup before migration |
| `story_agent/views.py` | `player_view` allowlist and `debug_view` |
| `story_agent/web/app.py` | Player view everywhere; `request_id`/`expected_version`; lock before load; `/cancel`; `/debug` behind `STORY_DEBUG_VIEW`; coded error events |
| `story_agent/web/static/index.html` | Sends request id and version; reloads on conflict; hides secrets toggle and future beats; shows validation counts |
| `story_agent/cli.py` | `/cast all` and `/outline` follow the player view unless `STORY_DEBUG_VIEW` |
| `story_agent/agents/chronicler.py`, `prompts.py` | Chronicler asks for deltas and sees holdings and open threads |
| `story_agent/llm/mock_llm.py` | Delta answers and scripted deltas for tests and evaluations |
| `story_agent/config.py`, `.env.example` | `STORY_DEBUG_VIEW` |
| `tests/test_state_core.py` | 14 tests: reducer, validator, events, replay |
| `tests/test_transactions.py` | 21 tests: fault injection, cancellation, history guard, idempotency, conflicts, concurrency, migration, player view, metrics |
| `tests/test_evaluations.py` | 8 tests: scenario coverage, offline pass, real-mode refusal, budget |
| `tests/test_llm_adapters.py` | +1 test: token usage reaches the metrics |

**Compatibility**

- Public CLI commands, web routes and request bodies are unchanged; new body fields are optional.
- `TurnResult` gained `version`, `request_id`, `duplicate`; `play`/`start` gained keyword-only options.
- `apply_chronicle(story, Chronicle, ending)` still works (now a diff, so omissions no longer wipe state).
- Schema-1 saves load through `JSONStorage.load`: the original is copied to `saves/backups/<id>.v1.json`,
  then migrated in memory (event log starts at the migration point). Tested on a schema-1 file produced
  by stripping every schema-2 field.
- Behaviour change: the player no longer sees NPC motivations, secrets or future beats. Developers can
  switch on `STORY_DEBUG_VIEW=true` for the full record (web `/debug` endpoint, CLI `/cast all`).

### Tests and evaluation

| Command | Result |
|---|---|
| `python -m pyflakes story_agent tests evaluations` | clean |
| `python -m pytest -q` | 126 passed, 0 failed, 0 skipped (7.6 s) |
| `python -m evaluations.run_eval --no-save` | 10/10 scenarios passed (offline mock) |

Required stage-1 tests and where they are: unchanged fields kept (`test_unchanged_fields_are_preserved`),
illegal item transfer (`test_items_must_be_held_by_the_giver`), invalid entity
(`test_unknown_entities_are_rejected_unless_introduced`), illegal time (`test_time_cannot_move_backwards`),
secret leak (`test_secret_does_not_spread_without_a_source`, `test_player_view_hides_secrets_and_future_plot`,
`test_web_api_serves_only_the_player_view`), duplicate request (`test_repeated_request_is_not_applied_twice`,
`test_web_turns_are_idempotent_and_version_checked`), concurrency conflict (`test_stale_writer_is_refused`,
`test_concurrent_turns_on_one_story_never_both_commit`), model timeout and invalid JSON
(`test_failed_turn_changes_nothing`), save failure (`test_save_failure_changes_nothing_and_leaves_no_temp_file`),
cancellation (`test_cancelled_turn_changes_nothing`), replay and rollback
(`test_full_story_replays_and_rolls_back_consistently`, `test_replay_reconstructs_the_state`), old save
(`test_old_save_is_backed_up_migrated_and_playable`), normal story generation (all earlier tests).

**Mutation check** (are the tests able to fail?): temporarily replacing the player view with the full
record, disabling the history guard, or removing the compare-and-swap made the corresponding tests fail
(1, 1 and 2 failures). The mutations were reverted.

**Browser check** (offline mock, scratch save folder): a story started and a turn committed (version
1 -> 2, 3 model calls for a picked suggestion); the cast showed no secrets or secrets toggle; the outline
showed done beats, the current beat title and "3 more beats ahead"; a stale version produced a reload with
"The story changed elsewhere" and no change. Only console error: the browser's own log line for the 409.

**Mock call counts** (offline evaluation, not real-model data): 3 calls for a picked suggestion with no
cast member, 4 for free text or a dialogue with one cast member, 6 for a pivotal confrontation.

### Not done or not measured

- No real-model run (no authorisation or budget for paid calls). Prompt quality of the new delta
  Chronicler on real models is untested; it is the main risk to check first.
- Coverage not measured: `coverage`/`pytest-cov` are not installed and were not installed without consent.
- Python 3.10 not run locally (CI matrix covers 3.10 and 3.12 on Windows and Ubuntu).
- Cancelling from the web page: the API (`POST /api/stories/<id>/cancel`) and the engine support it; a
  cancel button in the page is left for stage 6.
- `start()` is not idempotent (a repeated request creates a second story).

### Next stage (2) - suggestions

1. Decide stable entity IDs (protagonist, cast, introduced characters, items) before designing tables.
2. Add a `Storage` protocol; keep `JSONStorage`; add `SQLiteStorage` with one transaction per commit,
   using the event log as the source of truth and snapshots for fast loading.
3. Import schema-2 JSON into SQLite and export back; prove equality with `replay`.
4. Build the memory layers on the event log (knowledge already has sources and characters).
5. Before that, run a small authorised real-model evaluation (`STORY_EVAL_MAX_CALLS` around 60) to see how
   often real deltas are rejected, so stage 3's repair work is aimed at real failure modes.

## 2026-12-05 - Stage 2: SQLite, long-term memory, permission-aware retrieval

Environment: Windows 11, Python 3.12.3 (.venv), SQLite 3.47 (stdlib `sqlite3`, FTS5 with the trigram
tokenizer available). No new dependencies were installed. FAISS and embedding models were **not** installed
(large download, not authorised); vector retrieval is an optional interface instead (2.6).

### What was implemented

| Task | Implementation |
|---|---|
| 2.1 | `storage.StorageBackend` protocol (`save/load/delete/list/stored_version`), `create_storage(settings)`. `STORAGE_BACKEND=json` (default) or `sqlite`; `SQLITE_PATH` (default `<SAVE_DIR>/stories.db`). Web and CLI use the factory. |
| 2.2 | `sqlite_storage.py`, schema v1: `stories` (full record + version + branch/lineage columns for stage 5), `snapshots`, `turns`, `events` (one row per `DomainEvent`), and projections rebuilt from the story on every commit: `characters`, `character_knowledge` (with visibility `private:<name>`), `relationships`, `foreshadowing` (threads), `memory_items`, view `world_facts`, FTS5 `memory_fts` (trigram). |
| 2.3 | One `BEGIN IMMEDIATE` transaction per save with compare-and-swap on `version`; any error rolls back. Real cross-process safety (tested with a killed process and a second process). DB schema migrations are a list (`MIGRATIONS`) and back up the file to `<db>.bak-v<n>` first. `python -m story_agent.storage_tool` imports JSON (originals untouched; old schemas migrated in memory), exports back to JSON, verifies equality and replay, makes online backups (`sqlite3.backup`) and restores them (integrity-checked, keeps the replaced file). |
| 2.4 | `memory.build_memory(story)`: L1 current scene, L2 recent events (< 5 turns), L3 key events and significant domain events, L4 character knowledge and memories (private), L5 rules, places, identities, holdings, deaths, open threads, plus hidden plot (author only). Every item cites its sources (event ids, `KE-n`, `rule-n`). |
| 2.5 | `MemoryIndex.search`: audience filter first, then IDF-weighted lexical score (Latin words, CJK bigrams), entity match, importance, recency. SQLite search uses FTS5 for terms of 3+ characters and `LIKE` for shorter ones (2-character Chinese words), then the same ranking. Always scoped to one story. |
| 2.6 | `MemoryIndex(embedder=...)`: any function text -> vector adds a cosine term; if it raises, retrieval falls back to lexical only. No model ships with the project. |
| 2.7 | `context.CONTEXT_BUDGETS` / `memory.MEMORY_BUDGETS` per agent. World, cast, state and outline are never cut; retrieved memory, then key events, then prose are shrunk to fit. Agents pass a query (player input or scene goal) so relevant old facts come back even when they are outside the recent window. |
| 2.8 | Audiences: `player` sees public items, `character:<name>` sees public + own private, `author` sees all. Summaries are their own L1/L3 items and never replace event-sourced facts. The Character Agent (roadmap 4.6, pulled forward because the stage-2 gate requires it) now plays each character with private context in a separate call: no prompt contains another character's secret, motivation, knowledge or memories. |

### Tests and evaluation

| Command | Result |
|---|---|
| `python -m pyflakes story_agent tests evaluations` | clean |
| `python -m pytest -q` | 146 passed, 0 failed, 0 skipped (11.7 s) |
| `python -m evaluations.run_eval --no-save` | 10/10 scenarios passed (offline mock) |
| `python -m evaluations.memory_eval` | 100 turns, 50 labelled samples, recall@5 = 1.0, 0 ownership errors, integrity ok (about 2.7 s) |

New file `tests/test_stage2_storage_memory.py` (20 tests): SQLite round trip and delete; factory; failed
commit leaves the database unchanged; a process killed inside a transaction leaves the last commit intact;
a second process with a stale version is refused; DB schema migration with backup; JSON -> SQLite lossless,
JSON files byte-identical afterwards, export back, skip existing; schema-1 JSON import; backup and restore
(and a corrupt backup refused); memory layers cite sources; character and player permissions; Chinese and
English retrieval (in memory and in SQLite FTS/LIKE); no cross-story results; unresolved threads; a fact
from turn 2 recalled into the narrator's context at turn 40; works without vectors and with a toy embedder;
budget keeps fixed sections; the 100-turn evaluation; the web app on SQLite; the Character Agent never mixes
two characters' private context.

**Migration rehearsal on real data**: copies of the five schema-1 saves in `saves/` were imported into a
scratch database and verified (5/5 equal after export, replay consistent, integrity ok). The real `saves/`
folder was not modified (no backup folder created).

**Memory evaluation scope**: synthetic, mock model, labelled by construction (20 item ownerships, 10 threads,
20 key events planted at known turns, queried at turn 100). It measures whether committed facts survive and
are retrievable over 100 turns, not whether a real model writes consistent long stories.

### Not done or limits

- No vector index: FAISS / sentence-transformers would be a large download. The interface and the
  degradation path are tested; a real embedder is a later, opt-in choice.
- Projections are rebuilt per commit from the story (simple and always consistent; the cost grows with
  story size). Not benchmarked; the whole 100-turn memory evaluation, mock agents included, takes about
  2.7 s on this machine.
- JSON stays the default backend; SQLite must be switched on with `STORAGE_BACKEND=sqlite`.
- Entities are still identified by name; stable NPC ids come with stage 4.

## 2026-12-05 - Stage 3: model routing, strategies, cost control, quality evaluation

Environment: Windows 11, Python 3.12.3 (.venv), offline `MockLLM` and fake HTTP transports only. No real
model was called and no API key was used; every number below is from the mock and is labelled as such.

### What was implemented

| Task | Implementation |
|---|---|
| 3.1 | `llm/router.py`: `Route` (provider, model or `model_env`, base URL, timeout, retries, backoff, effort, context budget, capabilities, prompt cache, fallback) and `RouteTable` loaded from the JSON file named by `MODEL_ROUTES`; agents map to routes by role, so models change without touching agent code. Config is validated (unknown keys, roles, routes, providers, capabilities, self-fallback). Without `MODEL_ROUTES` the single-provider setup works as before. |
| 3.2 | `strategy.py`: `fast` (2-3 calls, rule-based scene plan for plain moves, Narrator voices the cast, critic only on hard risks, no repair), `balanced` (default, 3-5, grouped Character Agent, risk-triggered critic, 1 repair round), `cinematic` (5-8, one call per character, critic every scene, 2 repair rounds), `auto` (picks per turn from mode, beat tension, input risk words and named cast). A hidden `baseline` profile reproduces the stage-2 dispatch for comparisons. Every strategy goes through the same validator. |
| 3.3 | `llm/cache.py`: in-memory LRU+TTL response cache. The key covers prompt version, provider, model, role, call kind, schema, story id, branch, story version, audience (`character:<name>`, ...) and a hash of system+prompt; nothing is cached outside a turn. A retried turn reuses the calls that already succeeded; committed turns never share answers. Agents put `CACHE_BREAK` after the stable world/cast prefix; with `ANTHROPIC_PROMPT_CACHE=true` the Anthropic adapter marks that prefix with `cache_control` (other clients never see the marker). Cache hits and provider cache-read/write tokens are recorded per call. |
| 3.4 | `parallel.run_parallel`: thread pool bounded by `MAX_PARALLEL_CALLS`, group timeout (`PARALLEL_TIMEOUT_S`), each job in a copy of the turn context (metrics, cancel flag, budget, cache scope), first failure stops the siblings at their next checkpoint, results in job order. Used for separate Character Agent calls and for Critic with Chronicler on the same finished draft (a "revise" verdict discards that record). Narrator and Critic never run in parallel. |
| 3.5 | `scheduler.review_reason`: hard risks (opening, ending, revision, death words, pivotal scene, a draft exposing a secret, length/meta anomalies) always trigger the critic when the budget allows; `risk` adds tension >= 8, pressing on a secret holder, new character, new place; `always` reviews every scene. |
| 3.6 | Local repair in `engine._scene`: `state_manager.propose_scene` validates without applying; repairable rejections are sent back to the Narrator as a structured critique, the rewrite is recorded again (the Chronicler is told what was rejected), and re-validated, up to the strategy's round limit. What still fails is rejected and the turn is flagged `degraded`; only accepted events are applied. |
| 3.7 | `LLMError.kind` (timeout, rate_limit, overloaded, server, connection, auth, bad_request, not_found, refusal, truncated, invalid_output, budget, unknown); both adapters classify SDK errors. The router retries only transient kinds, with exponential backoff and jitter capped at 30 s, honours `retry-after`, never retries a stream that already showed text, sleeps cancellably, and falls back to another route only for transient or not-found errors; a fallback to a different provider needs `fallback_cross_provider: true`. `TurnBudget` (strategy limit or `TURN_MAX_CALLS`, plus `TURN_MAX_TOKENS`): optional steps are skipped first, then `BudgetExceeded` fails the turn without committing. |
| 3.8 | `evaluations/quality.py`: six dimensions weighted 25/20/20/15/10/10 with deterministic proxies (replay and invariants, causal links, secret exposure, player-action uptake, prose checks, tension series), an optional model judge (real runs only; scores clamped in code), `combine`, and `calibrate` (Spearman against human scores, needs >= 5 samples). Thresholds are configuration, marked uncalibrated. |
| 3.9 | `evaluations/compare_strategies.py`: the same 12-move session (6 player turns committed) and the 10 scenarios under baseline, fast, balanced, cinematic and auto, with an injected overload every 9th call to exercise retries. |

### Bugs found and fixed while testing

- The secret-pressure regex contained literal backspace characters (a shell heredoc turned `\b` into
  `\x08`), so it never matched. Fixed; no other file contains backspaces.
- The "secret holder takes part" critic trigger fired on almost every balanced dialogue turn (5 calls).
  Narrowed to scenes whose plan presses on the secret.
- Fast strategy, three scenario failures: the Character Agent check is now strategy-aware (fast lets the
  Narrator voice the cast by design); high-risk input uses the model Scene Director even in fast mode and
  pivotal scenes are a hard risk; input that touches a world rule still goes to the Intent Interpreter.
- **Local repair replayed the rejected record from the response cache.** When the rewritten scene was
  identical to the first draft (always on the mock, possible with a real model) the Chronicler prompt was
  identical, so the cache returned the same rejected delta and the repair could never succeed. Fixed by
  giving the Chronicler the validator's reasons (`corrections=`), which is also better guidance. Two older
  tests and three evaluation scenarios scripted a bad record only once and had passed only because of this
  replay; they now script the record for every Chronicler call of the step (`MockLLM.fixed_delta`,
  `delta_script=[bad, bad]`), with the same assertions plus `degraded`.
- The latency simulation ignored overlapping parallel calls; calls now carry a `parallel_group`.

### Tests and evaluation

| Command | Result |
|---|---|
| `python -m pyflakes story_agent tests evaluations` | clean |
| `python -m pytest -q` | 198 passed, 0 failed, 0 skipped (14.1 s) |
| `python -m evaluations.run_eval --no-save` | 10/10 scenarios passed (offline mock, balanced) |
| `python -m evaluations.run_eval --no-save --strategy X` | 10/10 for each of baseline, fast, balanced, cinematic, auto |
| `python -m evaluations.compare_strategies` | table below (about 8 s) |

New file `tests/test_stage3_routing_cost.py` (52 tests): routing without agent changes; route validation;
model names from config/env; route context budgets; status classification; Anthropic 429/529/500/401 and
OpenAI 429 through fake HTTP transports; backoff and retry-after; retry cap commits nothing; non-retryable
errors fail at once; started streams are not retried; same-provider fallback, cross-provider refused without
consent; cancel during backoff; call paths per strategy; fast reads plain actions itself but not rule- or
meta-input; auto choices; every strategy still validates; call budget skips the critic first; exhausted
budget fails without committing; token budget; cache key isolation; a retried turn reuses cached calls;
no cache hits across committed turns; LRU/TTL; Anthropic `cache_control` request shape and cache-token
metrics; the marker never reaches other clients; parallel order, concurrency limit, failure, timeout,
context; parallel character calls and critic with chronicler; review policies; repair succeeds, repair limit
then degraded, fast does not repair; quality weights, secret and replay effects; judge clamping and
calibration; comparison smoke test.

### Strategy comparison (offline mock)

Source: `python -m evaluations.compare_strategies`, this machine, mock model, 1 session of 6 committed
player turns per strategy plus the 10 scenarios. "Chars" are prompt/answer characters, a token proxy; mock
answers are much shorter than real ones. Latency is **simulated** (800 ms to first token, 4 ms per output
character, 0.02 ms per prompt character, parallel calls overlap), not measured. "Billed est." applies
Anthropic's published cache pricing ratios (read 0.1x, write 1.25x) to the stable prefix; it is an estimate
that has not been checked against the real API.

| Strategy | Calls/turn | Ordinary turn | Prompt chars | Sim. P50 | Sim. P95 | Retry rate | Rejected at commit | Scenarios |
|---|---|---|---|---|---|---|---|---|
| baseline | 4.0 | 3.8 | 22219 | 12.85 s | 14.17 s | 0.111 | 0 | 10/10 |
| fast | 2.67 | 2.2 | 16235 | 9.68 s | 12.33 s | 0.111 | 0 | 10/10 |
| balanced | 4.0 | 3.8 | 22219 | 12.49 s | 14.17 s | 0.111 | 0 | 10/10 |
| cinematic | 4.83 | n/a (critic always runs) | 26611 | 13.23 s | 16.25 s | 0.121 | 0 | 10/10 |
| auto | 4.0 | 3.0 | 22519 | 11.48 s | 15.21 s | 0.111 | 0 | 10/10 |

Against baseline: fast -33.2% calls, -26.9% prompt chars, -24.7% P50, -13.0% P95; balanced -2.8% P50;
auto -10.7% P50, +7.3% P95; cinematic +20.8% calls. Billed-prompt estimate with caching against the
uncached baseline: balanced -39.6%, fast -54.6%, auto -37.9%, cinematic -26.9%. Quality score 0.965 for
every strategy: the mock writes the same kind of prose whatever the strategy, so it cannot show quality
differences. Invariant failures: 0. Secrets in the player view: 0.

### Acceptance and what is still open

- Met (mock): configurable per-agent models; ordinary turns at 2-4 calls; no added rule violations or
  leaks; only mock data reported.
- **Not met / not verifiable offline**: token -30% to -50% (measured proxy: fast -26.9%; only the unverified
  caching estimate passes) and latency -30% (simulated: fast -24.7%). Verifying them needs real model calls,
  which need the owner's consent and a budget (`--real`, `STORY_EVAL_REAL=1`, `STORY_EVAL_MAX_CALLS`).
- Anthropic prompt caching is off by default and has only been tested against a fake transport.
- The response cache lives in process memory; it is lost on restart and is not shared between workers.
- Quality thresholds are uncalibrated: no human-scored sample exists yet.

## 2026-12-05 - Stage 4: world clock, scheduled events, autonomous NPCs

Environment: Windows 11, Python 3.12.3 (.venv), offline `MockLLM` only. No real model was called.

### What was implemented

| Task | Implementation |
|---|---|
| 4.1 | `world_sim.simulate(story)` runs once after each committed scene (never on a clarifying question), on the turn's working copy, inside the turn transaction. The clock is `StoryState.clock_minutes`, moved only by the scene's `time_advanced` events; nothing reads real time. Pending events live in `StoryState.scheduled`, what happened in `StoryState.world_log` (last 40). |
| 4.2 | Story schema 3: `CharacterState.id` (`npc_<slug>`, Unicode-aware, numbered on clashes), `goal` (starts as the cast motivation), `mood`, `location` (whereabouts when not with the protagonist), `plan`, `relations` (`Relation(other, attitude, score)`). `find_character` accepts names or ids. Introduced characters get an id from the reducer. |
| 4.3 | Rules: routine next steps between the world's named places (CRC32-seeded, so deterministic), moods that follow tension (secret holders grow uneasy at tension >= 7, calm at <= 3), meetings when an arrival finds others there. Model planning only at important moments: tension >= 8, a death, or a plot change (cinematic also plans for a secret holder with no plan); never under fast or baseline; at most `NPC_PLAN_CALLS` (default 1) per turn and only if the call budget allows. |
| 4.4 | `NPCPlanProposal` (name, goal, plan, mood, destination, minutes, public description) is executed by `world_sim.execute_plan`: unknown places mean "stay", the delay is clamped to 15-720 minutes, a public description that echoes the character's secret or plan is replaced by a neutral one, the old plan is cancelled, and the step is scheduled. It is a plan until a `world_event_fired` event is committed. Priority: the player's scene first (characters in it are busy and their plans are cancelled), then due time, chain depth, id; one own action per character per turn. |
| 4.5 | `MAX_PENDING_WORLD_EVENTS` 16, `MAX_FIRED_PER_TURN` 4, `MAX_CHAIN_DEPTH` 2, `MAX_WORLD_LOG` 40, at most 3 new routines per turn, dedupe of identical pending events, ids never reused (`schedule_seq`). The validator enforces the limits; one `Validator` instance spans all phases of a step so per-turn limits hold. |
| 4.6 | `CharacterAgent.plan_next` puts only that character's profile, knowledge, memories, mood, plan and relations in the prompt, plus memory recalled with audience `character:<name>`. `has_private_context` now also counts goal, plan, mood and relations, so such characters are never batched. |
| 4.7 | Event types `relationship_set`, `mood_set`, `plan_set`, `goal_set`, `npc_moved`, `world_event_scheduled` (payload: id, actor, location, description, due minute, `kind:depth:origin`), `world_event_cancelled`, `world_event_fired`, `event_discovered`. |
| 4.8 | `DomainEvent.visibility` (`public` / `offscreen`). Offscreen events are limited to NPC moves, moods, plans, goals, relationships and world-event scheduling and may never involve the protagonist. A fired event at the protagonist's location (or one they reach within 5 turns) becomes discovered (`event_discovered`). The player view gains `world_news` (discovered results only); memory makes undiscovered events `hidden`, and plans/moods/moves private to their character. The Scene Director and Plot Planner get a behind-the-scenes block; the Narrator only what the protagonist can notice. |

Also: SQLite DB schema 2 (`MIGRATIONS[1]`): `events.visibility`, NPC columns in `characters`, relation
scores, projection `world_schedule`; the file is backed up first. The turn's working copy is now made by a
JSON round trip instead of `deepcopy` (7.9 ms vs 20.3 ms for the 100-turn evaluation story, 5 runs each,
this machine; equality checked), because the world state adds many small objects.

### Tests and evaluation

| Command | Result |
|---|---|
| `python -m pyflakes story_agent tests evaluations` | clean |
| `python -m pytest -q` | 221 passed, 0 failed, 0 skipped (29.6 s) |
| `python -m evaluations.run_eval --no-save` | 11/11 scenarios passed (offline mock, balanced) |
| `python -m evaluations.run_eval --no-save --strategy X` | 11/11 for each of fast, balanced, cinematic, auto, baseline |
| `python -m evaluations.memory_eval` | recall@5 = 1.0, integrity ok |
| `python -m evaluations.compare_strategies --no-scenarios` | calls per turn unchanged against stage 3 for every strategy; prompt characters about +4% (behind-the-scenes block) |

New file `tests/test_stage4_world.py` (23 tests): the world moves only with story time; a clarifying
question moves nothing; clock labels; stable ids (including a character introduced mid-story) survive
save/load/replay; id clashes; a schema-2 save is backed up, migrated and replays; a schema-1 SQLite database
is backed up, migrated and keeps working; offscreen events never involve the protagonist; scheduling rules
(past, depth, kind, duplicate id, duplicate event, pending limit, present NPC, not due, unknown record, self
relation); the dead's plans are cancelled; the player's scene has priority and leavers stay where the scene
was; fired-per-turn limit and one action per character; chain depth limit; one isolated model plan at a
turning point (no other character's secret in the prompt; a plan, not a fact); no model plans under fast,
without `NPC_PLAN_CALLS` or without budget; proposals clamped and cleaned; the player sees only discovered
results; memory audiences for offscreen events; nothing is learned offscreen; SQLite projections and a
retcon; 40-turn limits run; determinism; the switch.

New evaluation scenario `offscreen_world` (category "world simulation") and invariant `world_within_rules`
(applied to every scenario). Two existing tests were adjusted to the new versions without weakening them:
the DB-migration test now counts from the real migration list, the save-migration test checks
`SCHEMA_VERSION`, and its v1 converter also strips the schema-3 fields.

**Real-save rehearsal**: copies of the five schema-1 saves in `saves/` loaded (migrated 1 -> 3), replay
consistent 5/5, ids assigned, one mock turn played on the three unfinished ones. The originals were hashed
before and after: unchanged; no backup folder was created in `saves/`.

**Timing note**: the 100-turn memory evaluation took between 2.7 s and 7.8 s across identical runs on this
machine (disk-bound SQLite writes); in the fast runs the world simulation added about 25% (event log +52%).
Mock timings are not performance data.

### Not done or limits

- Characters move only between the world's named places; there is no travel time or map.
- Meetings change relationships but never transfer knowledge or items; information spreads only in the
  player's scenes. Richer offscreen interaction (rumours) would need its own validated rules.
- Moods follow simple tension rules; they are not a psychological model.
- Discovery is by location only (being where it happened within 5 turns).
- Events still name characters; the stable id is stored and accepted by `find_character`, but events keep
  using names for compatibility.
- No real-model run: whether a real Character Agent writes useful plans is untested.

## 2026-12-05 - Stage 5: story graph, branches, rollback

Environment: Windows 11, Python 3.12.3 (.venv), offline `MockLLM` only. No real model was called.

### What was implemented

| Task | Implementation |
|---|---|
| 5.1 | `PlotOutline.graph` (`StoryGraph`) holds `PlotNode`s: id (`n1`, `n2`, ... never reused), title, goal, kind (`event` / `ending`), status (`open`, `standby`, `reached`, `invalid`, `superseded`), origin (`planner` / `beat`), preconditions and triggers (`Condition`: alive, dead, present, at a place, holding an item, thread open/resolved, node reached, tension >= n, turn >= n, by turn n), people, foreshadowing, consequences, `after`, `group`, `alternative_to`, closing turn and note. `PlotPlan.next_nodes` (`NodeSpec`, every field required) carries the Planner's proposals; `plot_graph.add_nodes` resolves names to the cast and world, drops what names nothing, clamps numbers and limits. |
| 5.2 | At most 3 open or standby event nodes and 3 endings (`MAX_LOOKAHEAD`, `MAX_OPEN_ENDINGS`); at most 40 nodes kept (closed ones trimmed first, never one an open node refers to). When nothing is planned ahead, the current outline beat stands in as a node (no model call). When the player's choices make every planner node impossible, balanced and cinematic turns re-plan (`scheduler.plot_replan_reason`); fast and baseline go on with the beat. `state_manager.apply_replan` = future beats + `plot_graph.refresh` (open nodes are superseded, not deleted). |
| 5.3 | Branches: nodes of one `group` are alternatives; reaching one supersedes the rest. Merge: `after` lists several nodes, any one reached opens it. Invalidation: a precondition that can no longer hold (a dead character, a resolved thread, a node that will not happen, a passed turn) closes the node, and its `alternative_to` stand-in opens. Optional endings: kind `ending`, reachable only in the final scene; the end supersedes every open node. The Chronicler's `nodes_reached` are claims: accepted only for an open node whose preconditions hold before or after the scene; the rest are recorded in `DecisionRecord.plot.rejected`. Only the Scene Director, the Plot Planner and the Chronicler see the nodes; the player view, the timeline and the branch list carry none of them. |
| 5.4 | Story schema 4: `branch_id`, `lineage_id`, `branch_label`, `parent_story_id`, `parent_branch_id`, `fork_version`, `fork_turn_id`. A branch is its own story record (new id), so events, SQLite projections and memory are per branch; the response cache key already holds story id and branch; `branching.asset_namespace` (lineage/branch/story) is the media key for stage 7. `branching.fork` copies only the history up to the chosen version (and the retcon snapshots that still describe its last scenes). |
| 5.5 | `Story.checkpoints`: one `Checkpoint` per committed version (outline, choices, status, question, and the lengths of the event log, scenes, key events and decisions). `branching.restore(story, v)` rebuilds the story at version v: the state by replaying the event log up to the checkpoint. `timeline()` lists versions from what the player already saw; `lineage()` lists a story's saved branches. CLI: `/timeline`, `/branches`, `/fork <version> [label]`, `/switch <id>`. API: `GET /api/stories/{id}/timeline`, `GET /api/stories/{id}/branches`, `POST /api/stories/{id}/branches` (201; 404 for an unknown version; 422 for a bad body). Nothing deletes a branch except an explicit delete by the user; deleting a parent leaves its children complete. |
| 5.6 | A retcon still rewrites the last scene in place, as before. New: the original is saved first as a branch of its own ("Original of turn N, before the rewrite"; `TurnResult.kept_branch`, a note to the player; off with `KEEP_REWRITTEN_SCENES=false`). If the main save then fails, that branch is removed again. The history guard now allows a retcon to change only what came after the snapshot it rolled back to, and checkpoints are append-only like scenes and events. |

Also: SQLite DB schema 3 (`MIGRATIONS[2]`): branch columns on `stories` and an index on `lineage_id`, backed
up first. `StorySummary` gained branch fields with defaults (`StorySummary.of`). The mock model plans three
first nodes (two branches and an alternative), reports the first node due, and adds an ending when it
re-plans after a betrayal. Prompt version bumped to `2026-12-05.5` (new prompt sections).

### Bugs found and fixed during the stage

- Two branches created within the same second listed in random order: `lineage()` now breaks ties by id.
- The first retcon guard allowed any change when no checkpoint was left (rewriting the opening, or a story
  migrated with its last scene before the migration). The guard now uses the snapshot the retcon actually
  rolled back to.

### Tests and evaluation

| Command | Result |
|---|---|
| `python -m pyflakes story_agent tests evaluations` | clean |
| `python -m pytest -q` | 249 passed, 0 failed, 0 skipped (38.8 s; 22-39 s across runs on this machine, mostly disk) |
| `python -m evaluations.run_eval --no-save --strategy X` | 12/12 for each of fast, balanced, cinematic, auto, baseline |
| `python -m evaluations.memory_eval` | recall@5 = 1.0, integrity ok |
| `python -m evaluations.compare_strategies` | calls per turn unchanged against stage 3 for every strategy (baseline 4.0, fast 2.67, cinematic 4.83); prompt characters per turn baseline 23922 vs 22219 in the stage-3 table (+7.7% over stages 4 and 5 together; the plot-node section is about half of it). Simulated latency only. |

New file `tests/test_stage5_branches.py` (28 tests): limited lookahead and the standby alternative; clamped
proposals (unknown names, places, numbers, duplicates, limits); reached claims checked (unknown, unmet
preconditions, standby, endings outside the final scene); group branches superseded; a death invalidates a
node and opens its alternative; a re-plan when every planned node is closed off (balanced) and none under
fast; merge after either branch; endings; the beat stand-in; 30-turn limits; re-planning keeps every
committed record; plans never reach the player; plot nodes only in the planning agents' prompts; every
committed version (including a clarifying question) restores exactly (state, outline, memory, clock, pacing,
scenes, choices, status); two independent routes from one version; branch switching through JSON and
SQLite for every version; no leaking of events, items, threads, knowledge, memory search or cache between
branches (with a positive cache control); unknown versions refused; the retcon rewrites the scene and
keeps the original as a playable branch; retcon without keeping; the retcon guard; a failed commit removes
the kept branch; a branch from an earlier version can rewrite its own last scene; a schema-3 save is backed
up, migrated and branchable; SQLite branch listing and deleting a parent; a schema-2 database migration;
the three API endpoints (validation, 404, 422, playing a branch); the CLI commands.

New evaluation scenario `branches` (category "branches and rollback") and invariants `plans_stay_private`
and `restores_match` (applied to every scenario, including the 30-turn one). Existing tests adjusted without
weakening them: the ChronicleDelta / PlotPlan test builders got the two new required fields; the SQLite
round-trip test now expects exactly the story and the kept original (and checks the original's events);
the DB-migration test compares with `DB_SCHEMA_VERSION`; the save converters also strip the schema-4 fields.

**Real-save rehearsal**: copies of the five schema-1 saves in `saves/` loaded (migrated 1 -> 4), replay
consistent 5/5, a restore point at the current version, a branch created and (for the three unfinished ones)
played. The originals were hashed before and after: unchanged; no backup was written next to them.

### Acceptance

The gate in `docs/ROADMAP.md` passed. Known limits:
- Only versions committed with this code (or the version at migration) can be restored; older outlines were
  never stored.
- A checkpoint stores the outline per version; a 30-turn story keeps about 30 outlines in its file.
- Condition kinds are a small fixed vocabulary; anything else a Planner wants is left to the Scene Director.
- The web page does not show the timeline or branches yet (stage 6); the API and the CLI do.
- No real-model run: whether a real Plot Planner writes useful nodes and a real Chronicler reports them
  reliably is untested.

## 2026-12-06 - Stage 6: Web/CLI experience, director and developer modes

Environment: Windows 11, Python 3.12.3 (.venv), offline `MockLLM` only. No real model was called. The page
was checked in the app's built-in browser against a scratch server (mock model, scratch save folder).

### What was implemented

| Task | Implementation |
|---|---|
| 6.1 | The page stays one HTML file without a build step; the stage-5 layout, colours and controls are unchanged. Added: a small mode bar above the input, a Cancel button next to Send, a Retry button in the status line, a "Draft" marker on streamed prose, a branch line under the title, the Timeline and (when offered) Developer tabs, the director's notes on the World tab, and "Import a save file" on the start page. |
| 6.2 | Reader mode is the turn path as before (the Scheduler or the Intent Interpreter reads the input; suggestions, rewrites, plot changes and the End button work as they did). The Timeline tab lists every saved version (input, mode, scene opening) and the story's branches. |
| 6.3 | `modes.py` checks a request before anything runs (`ModeError` -> 422): character mode needs a character who is alive and in the scene (`talk_targets`, also in the player view). The turn has a fixed reading (no Intent Interpreter: the words are never a command, so "rewrite the last scene" said to a character is just words), the Scene Director is told to keep the scene to the two of them, and the Character Agent plays only that character in a call of its own (audience `character:<name>`; also under the fast strategy when the budget allows). The scene is recorded and validated like any other. |
| 6.4 | `Story.direction` (schema 5) holds the director's standing notes: a style note (at most 300 characters) and a pacing setting (`slower`, `steady`, `faster`, or the pacing plan). They appear as `DIRECTOR'S NOTES` in the Scene Director's and the Narrator's prompts only. Director commands: `style` and `pacing` commit a version with no scene and no event; `plot` asks the Plot Planner to re-plan what has not happened (`apply_replan`); `scene` stages a scene now through the normal scene path, so anything it changes in the world goes through the Chronicler, the validator and the event log. Every command is a turn transaction with a checkpoint (each version restores its own notes) and a `DecisionRecord` with `mode` and `target`; action `direct` for notes and re-plans. |
| 6.5 | `views.developer_view`: one entry per committed version with the call chain (agent, model, route, attempts, cache, duration, tokens, characters, error type), dispatch notes, totals, the domain events the version committed, validator rejections with reasons, repairs, world and plot reports, plus the failed and cancelled turns this process logged (`telemetry.recent_turns`, an in-memory ring of the metrics log line). `GET /api/stories/{id}/developer` and `/debug` answer 404 unless `STORY_DEBUG_VIEW` is on; with `STORY_DEBUG_TOKEN` set they also need a matching `X-Debug-Token` header (constant-time compare; 401). `/api/config` says whether the view exists, never the token. The page shows the Developer tab only then (and asks for the token if needed); CLI `/dev`. A startup warning appears when the view is on, the server listens beyond localhost and no token is set. |
| 6.6 | Cancel (`POST .../cancel`, existing) is a button while a turn runs. After a failed or cancelled turn, Retry sends the same request with the same request id, so a turn that did commit before a broken connection is returned, not played twice. Streamed prose carries a "Draft" note and a faded style until the turn's `done` event re-renders the committed story. After each turn the status line shows "Saved as version N". The Timeline tab forks from any version and switches branches. Export: `GET .../export?kind=transcript` (player-safe subset of the player view) and `?kind=save` (the complete record, a download marked as containing spoilers; off with `STORY_SAVE_EXPORT=false` -> 403). Import: `POST /api/stories/import` (`branching.import_save`): at most 20 MB (413), JSON, not a transcript, not from a newer schema, a valid story after migration, its state equal to its event log replayed, restore points within its history; a new id and lineage, so it never overwrites or joins a story. CLI: `/say`, `/direct`, `/export`, `/import`, `/dev`. |
| 6.7 | `PlayerTurn` validates `mode`, `target` (80 characters), `command`, `request_id` (pattern) and the input size (422). Error codes: 404 unknown or invalid id (ids are checked by the store, never used as paths), 409 stale version or a turn already running, 422 invalid request, 401 developer token, 403 save export off, 413 import too large; stream errors carry `conflict`, `cancelled`, `model`, `invalid` or `internal`. Concurrency: per-story locks (another story is never blocked). Logs: the metrics line holds ids, counts, sizes, durations and error types only. Page: every value written into HTML goes through `esc()` (two values that did not were fixed: an act number and an agent name in a style attribute); ids in URLs go through `encodeURIComponent`. |
| 6.8 | README (modes, commands, endpoints, settings, permissions, migration), `.env.example` (stage-6 section), ARCHITECTURE (modes, permissions, module table), AGENTS rule 14. |

Also: story schema 5 (`Story.direction`, `Checkpoint.direction`, `DecisionRecord.mode` / `target`, action
`direct`); `Story.migrate` gives version-4 saves empty notes and reader decisions. `TurnResult.mode`. Timeline
entries gained `mode` and `target`; versions that added no scene (a question, a director's note) have no
excerpt, and excerpts no longer show `**` markers. Prompt version bumped to `2026-12-06.6`.

### Bugs found and fixed during the stage

- Two page values reached HTML unescaped (the act number in the Outline tab, an agent name inside a style
  attribute); found by the new escaping test, fixed.
- The timeline repeated the previous scene's opening for versions without a scene of their own.
- A test of my own first used an "impossible" item move that the validator rightly accepts (an NPC handing
  over an untracked item); replaced by a move of an item the protagonist does not hold.

### Tests and evaluation

| Command | Result |
|---|---|
| `python -m pyflakes story_agent tests evaluations` | clean |
| `python -m pytest -q` | 273 passed, 0 failed, 0 skipped (23-29 s across runs on this machine) |
| `python -m evaluations.run_eval --no-save --strategy X` | 13/13 for each of fast, balanced, cinematic, auto, baseline |
| `python -m evaluations.compare_strategies` | reader turns unchanged against stage 5: calls per turn baseline 4.0, fast 2.67, cinematic 4.83; prompt characters per turn baseline 23922 (identical: the director's notes appear only when set). Simulated latency only. |

New file `tests/test_stage6_modes.py` (24 tests, 22 functions): character mode under fast, balanced and cinematic (one call
in the character's own audience, their own secret in, no one else's); words to a character are never
commands; who cannot be talked to (absent, dead, nobody, empty) is refused before anything runs; director
notes change no fact, reach only the Scene Director and the Narrator, restore per version and can be
cleared; a director's scene changes the world only through the validator (one possible and one impossible
change); a director's re-plan keeps every committed record; every mode is a transaction (cancelled turns
leave memory and file unchanged; a repeated request id returns the stored result); timeline modes and
excerpts; schema-4 migration with backup; the developer view per version; the turn API (modes, 422/409/404,
nothing changed by refused requests); concurrency (409 while locked, other stories not blocked) and
recovery (a model error, Retry with the same id, no double play); streams and player views carry no secret,
plan, prompt section or private knowledge; developer endpoints off by default, token-protected, absent from
the player view; failed and cancelled turns in the developer view; export and import (headers, contents,
tampered, hostile id, transcript, newer schema, not JSON, too large, export turned off); logs never contain
story text; every page interpolation escaped (a parser of the page's template literals; six deliberate
mutations were all caught); the page's escape functions neutralise markup (run with node when installed);
the page offers the new controls and keeps the old look; the CLI commands; the player view's new fields.
`tests/test_evaluations.py` requires the new category; the save converter in `tests/test_transactions.py`
also strips the schema-5 fields.

New evaluation scenario `play_modes` (category "play modes"): a character turn, a style note, a director's
scene with one possible and one impossible change, "rewrite the last scene" said to a character, a pacing
note and a reader turn, checked by all invariants (replay, saved = memory, no secret in the player view,
world limits, plans private, restores exact).

**Real-save rehearsal**: copies of the five schema-1 saves migrated 1 -> 5, replay consistent 5/5; on the
three unfinished ones a style note and (where someone was present) a character turn were played; each
original also imported in memory as a new story with a secret-free transcript. The originals were hashed
before and after: unchanged; nothing was written next to them.

### Acceptance

The gate in `docs/ROADMAP.md` passed. Known limits:
- Character mode needs the character to be in the scene; going to find someone is a reader action first.
- The director's notes are prompt guidance: a real model may follow a style note loosely. Only the scene's
  facts are enforced (by the validator).
- The developer view lists failed turns only for the running server process (they leave nothing in the
  story); the metrics log has them all.
- The full save export contains every secret by design (it is the story's file); a shared server should set
  `STORY_SAVE_EXPORT=false`. There is still no multi-user deployment: no accounts, and every story on the
  server is visible to everyone who can reach it.
- No real-model run.

## 2026-12-06 - Stage 7: optional media plugin (mock prototype)

Environment: Windows 11, Python 3.12.3 (.venv), offline `MockLLM` only. No model, paid API, Blender or FFmpeg
was run. Blender is not installed. FFmpeg happens to be installed on this machine; it was deliberately not
run, because running it is real media generation, which the owner has not authorized yet. Nothing was
installed or downloaded.

### What was implemented

A new package `story_agent/multimedia/` that the text engine never imports. It reads committed stories and
writes only under `STORY_MEDIA_DIR/<lineage>/<branch>/<story id>/` (`branching.asset_namespace`).

| Task | Implementation |
|---|---|
| 7.1 | `storyboard.py`: `StoryboardGenerator(story).build(version=, scenes=)` turns committed scenes into a `Storyboard` of `SceneSpec`s (scene id `sc<position>_<sha256 of the text>`, the committing version, location id and name, time, lighting preset/key/contrast, mood band, tension, cast as id/name/role, shots, duration, sound cues, subtitles, source digest) and `ShotSpec`s (camera slot, framing, angle, movement, subject, on-screen ids, action, animation name, narration, dialogue with speaker ids, key moment). Rules only: paragraphs become at most 12 balanced shots (very short ones join a neighbour); a new place opens with an establishing shot; dialogue gives over-the-shoulder shots, bold key moments close-ups with a push-in; a quoted line goes to the protagonist ("you say/ask ..."), else the character the paragraph names, else the last speaker; reading time at 2.5 words per second (a CJK character counts as half a word) sets each shot's duration; subtitles of at most 84 characters timed by their share of words; music by the page's tension bands, ambience by the place, effects by keywords. Each scene uses the state of the version that committed it (first restore point that includes the scene, event log replayed incrementally); scenes of migrated saves without such a point are `state_exact: false` and use only their text. Only public information is read. `storyboard_schema()` is written to `docs/schemas/storyboard.schema.json`; `check_schema` (standard library subset of JSON Schema) and `validate_storyboard` (schema, model, unique ids, contiguous shots, subtitles inside the scene, references). |
| 7.2 | `assets.py`: one manifest per branch (`assets.json`). Ids: `protagonist` and the stable NPC ids, `voice_<id>` and `voice_narrator`, `loc_<slug>`, the sound cue names. Version 1 at first; a new version only when the public description an asset is made from changes (its placeholder files are then made again); assets the story no longer needs are marked `retired`, never removed. Owner-provided assets (`provide_asset`, CLI `provide`): a local file (no URLs), a stated license, path and checksum recorded, never copied or replaced by the generator. A manifest of another branch is refused. |
| 7.3 | `providers.py`: `ImageProvider`, `SpeechProvider`, `SoundProvider` protocols; mock providers that write deterministic PNG (zlib) and mono 16-bit WAV (wave) files; `register()` for real services; `get_provider()` refuses anything but a mock unless `STORY_MEDIA_REAL=true`, and a provider that is not local unless `STORY_MEDIA_ALLOW_UPLOAD=true`. |
| 7.4 / 7.5 | `blender_renderer.py`: a scene template (JSON) names what a prepared .blend contains: cameras per framing, light and set collections, character rigs with their actions, marks. `plan()` maps a scene onto it (camera, light, set per shot; character objects on marks playing existing actions; the protagonist may stay off screen), writes `render_spec.json` and builds `[blender, -b, scene.blend, --python-exit-code, 1, -P, render_scene.py, --, --spec, ..., --out, ...]`. Everything missing (the .blend, cameras, light rigs, sets, rigs, actions, marks) is reported by name before anything runs. `execute()` runs only with `STORY_MEDIA_REAL=true` and a real-run request, checks the Blender path, the exit code and the number of frames. `blender/render_scene.py` runs inside Blender: it checks every name, cuts between cameras with timeline markers, switches light and set collections per shot, places characters and adds their actions as NLA strips, renders PNG frames; it never creates geometry. |
| 7.6 | `video_composer.py`: `.srt` subtitles, the narration track (speech clips placed at their cue times; one format per scene), an ffconcat list for still pictures (names checked; FFmpeg's safe mode stays on), and the FFmpeg command: pictures or frames, narration, music and ambience beds, delayed effects, soft subtitles (`mov_text`), H.264/AAC, a duration cap. The filter graph holds filter names and numbers only; story text is only in the `.srt` file. `runner.py` runs a program from an argument list only (no shell; strings and NUL bytes refused), with a timeout, below-normal priority on Windows, CPU-time and file-size limits on POSIX, output to a log file in the job folder. |
| 7.7 | `jobs.py`: `MediaPipeline.start()` builds, validates and freezes the storyboard of the chosen scenes (default: the newest scene of the version) and updates the branch's manifest; `run()` executes storyboard, assets, images, voice, sound, subtitles, render, compose; `cancel()` (a pending job at once; a running one before its next file, also from another process through a `cancel.request` file); `retry()` continues from the step that stopped and keeps finished files. `job.json` keeps status, input version and scene ids, the video mode, dry or real, attempts, each step's outputs, note and error. Errors keep our own messages (ids, paths, settings) or only the exception type, never story text. A job left "running" by a stopped process can be retried after the timeout. Limits: scenes per job, seconds per scene, frames, image size. |
| 7.8 | Dry run is the default: mock providers make the placeholder files, the render and compose steps write their plans and stop ("planned"). `python -m story_agent.multimedia`: `doctor`, `schema`, `storyboard`, `assets`, `provide`, `start`, `run`, `cancel`, `retry`, `status`, `jobs`. Settings in `.env.example` (stage-7 section). |

### Bugs found and fixed during the stage

- The first shot grouping put every paragraph after the eleventh into one last shot, and capped shots at
  60 s; on the real saves (10 to 40 paragraphs per scene) this made one shot hold most of a scene and cut its
  reading time. Replaced by balanced grouping; the reading time is kept (90 s is only a safety bound). The
  default scene limit became 300 s: real scenes run 150 to 200 s, one ending about 420 s (1035 words), which
  a job now refuses by name unless `STORY_MEDIA_MAX_SCENE_SECONDS` is raised.
- Quoted lines were all given to the first character a paragraph named; now the protagonist's own lines
  ("you say ...") and lines after a named speaker are attributed as described above.

### Tests and evaluation

| Command | Result |
|---|---|
| `python -m pyflakes story_agent tests evaluations` | clean |
| `python -m pytest -q` | 327 passed, 1 skipped (the opt-in FFmpeg test), 0 failed (about 32 s on this machine) |
| `python -m evaluations.run_eval --no-save --strategy X` | 13/13 for each of fast, balanced, cinematic, auto, baseline |

New file `tests/test_stage7_multimedia.py` (55 tests, 42 functions): storyboard JSON passes the schema file
and the model; the schema file is current; ten kinds of broken files are found; each scene uses its own
version's state (place, light, mood, establishing shots); earlier versions and single scenes; stable ids that
follow the text; dialogue, speakers, subtitles and sound; balanced shots; saves without old restore points;
Chinese text; no private context (secrets, motivations, knowledge, plans, future beats) in storyboards,
manifests or job files; manifest ids and versions, version bumps and retirement, owner-provided assets
(license, local files only), branches never sharing media, checked folder names and job ids; valid and
deterministic mock PNG and WAV; real providers and uploads off by default; argument lists, NUL bytes,
timeouts and logs; no shell, `os.system` or network import anywhere in the plugin; the Blender plan, missing
assets named, Blender run only when allowed (fake runner: success, missing frames, exit code, timeout); the
Blender-side script's checks and arguments; the example template; .srt and ffconcat files; the narration
track; the dry-run job; story text never on the FFmpeg command line; FFmpeg run only when allowed; a media
failure leaves the story, its branch and its saved files byte for byte unchanged and the story plays on;
retry from the failed step with the frozen scenes after the story moved on; cancel between files and retry;
recovery of a job left running; gates and limits; Blender mode (missing template named, render and compose
planned); the text engine never imports the plugin (fresh process); the command line; settings from the
environment. Twelve deliberate mutations of the plugin (gates, error redaction, schema strictness, resume,
cancel, provider gate, asset versions, protagonist rule, per-version state, list-file names, command type)
were each caught by these tests.

**Real-save rehearsal** (copies in the scratch folder; the originals hashed before and after: unchanged):
the five schema-1 saves migrated 1 -> 5; storyboards of all 15 scenes (153 shots) passed the schema check;
none of the cast's secrets or private knowledge appeared in a storyboard or manifest; a dry-run job of each
save's newest scene succeeded (render skipped in stills mode, compose planned). Earlier scenes of these saves
have no restore points (they predate stage 5) and are marked `state_exact: false`.

### Acceptance

The gate in `docs/ROADMAP.md` passed for the prototype. Not verified and not claimed:
- A real Blender render: Blender is not installed, no .blend scene or rigs exist, and the render script has
  never run inside Blender (its Blender API calls are untested).
- A real FFmpeg composition: the command is tested only as a plan; the opt-in test was not run.
- Real image, voice or music providers: none is included; only mocks were run.
Known limits: storyboards come from rules (speaker attribution and shot choice are best guesses); the
narration track needs all speech clips of a scene in one format; two jobs of the same branch that update the
shared manifest at the same moment keep the last write (files are made again if lost); resource limits other
than the timeout and priority apply on POSIX only.
Prerequisites for a real run: Blender installed and `STORY_BLENDER_PATH` set; a prepared .blend with the
template's cameras, light and set collections, rigs, actions and marks, and its template JSON in
`STORY_BLENDER_TEMPLATE`; `STORY_MEDIA_REAL=true`; a time and disk budget; the owner's go-ahead.
