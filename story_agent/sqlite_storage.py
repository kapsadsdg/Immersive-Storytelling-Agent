"""SQLite story store (roadmap stage 2), standard library only.

One database file holds every story. A commit is one SQLite transaction (BEGIN IMMEDIATE):
the version check, the story record, the appended events, the turn log, the per-version
snapshot and the memory projections are written together or not at all. Because SQLite
locks the file, this also protects writers in separate processes, unlike the JSON store.

Tables (database schema 3; schema 2 added event visibility, NPC columns and world_schedule; schema 3 added
branch columns to stories):
  stories             current record of each story (full JSON) + summary and branch columns; every
                      branch is its own record, branches of one story share lineage_id
  snapshots           state and outline after every committed version (restore points)
  turns               one row per decision (request id, action, commit status, calls)
  events              the event log, one row per DomainEvent, in order
  characters          projection: life, status, attitude, stable id, goal, mood, whereabouts, plan
  character_knowledge projection: what each character knows / remembers, with source event
  relationships       projection: attitudes between characters (protagonist included), with scores
  world_schedule      projection: pending world events (stage 4)
  foreshadowing       projection: threads, when opened and when resolved
  memory_items        projection: every memory item (layers L1-L5) with visibility and sources
  world_facts         view over memory_items layer L5
  memory_fts          FTS5 full-text index (trigram tokenizer, so Chinese substrings match)

The event log and the story record are authoritative; every projection is rebuilt from them
on each commit and can be regenerated with rebuild_projections().
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import threading
from pathlib import Path
from typing import Iterator

from .memory import MemoryIndex, MemoryItem, build_memory, tokenize, visible_to
from .models import DomainEvent, Story, utc_now
from .storage import StoryConflict, StorySummary, check_story_id

DB_SCHEMA_VERSION = 3

_DDL_V1 = """
CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stories (
    story_id TEXT PRIMARY KEY, branch_id TEXT NOT NULL DEFAULT 'main', lineage_id TEXT NOT NULL,
    version INTEGER NOT NULL, schema_version INTEGER NOT NULL, title TEXT, theme TEXT, status TEXT,
    turn INTEGER, updated_at TEXT, story_json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS snapshots (
    story_id TEXT NOT NULL, version INTEGER NOT NULL, turn INTEGER, state_json TEXT NOT NULL,
    outline_json TEXT NOT NULL, event_count INTEGER, segment_count INTEGER, created_at TEXT,
    PRIMARY KEY (story_id, version));
CREATE TABLE IF NOT EXISTS turns (
    story_id TEXT NOT NULL, seq INTEGER NOT NULL, turn INTEGER, request_id TEXT, action TEXT,
    user_input TEXT, commit_status TEXT, calls INTEGER, duration_ms INTEGER, PRIMARY KEY (story_id, seq));
CREATE TABLE IF NOT EXISTS events (
    story_id TEXT NOT NULL, seq INTEGER NOT NULL, event_id TEXT NOT NULL, turn_id TEXT, type TEXT NOT NULL,
    actor_id TEXT, target_id TEXT, item_id TEXT, value TEXT, amount INTEGER, source TEXT,
    evidence_segment_id TEXT, event_json TEXT NOT NULL, PRIMARY KEY (story_id, seq));
CREATE INDEX IF NOT EXISTS events_by_type ON events (story_id, type);
CREATE INDEX IF NOT EXISTS events_by_target ON events (story_id, target_id);
CREATE INDEX IF NOT EXISTS events_by_item ON events (story_id, item_id);
CREATE TABLE IF NOT EXISTS characters (
    story_id TEXT NOT NULL, name TEXT NOT NULL, alive INTEGER, status TEXT, disposition TEXT,
    PRIMARY KEY (story_id, name));
CREATE TABLE IF NOT EXISTS character_knowledge (
    story_id TEXT NOT NULL, character TEXT NOT NULL, kind TEXT NOT NULL, text TEXT NOT NULL,
    source_event_id TEXT, turn INTEGER);
CREATE INDEX IF NOT EXISTS knowledge_by_character ON character_knowledge (story_id, character);
CREATE TABLE IF NOT EXISTS relationships (
    story_id TEXT NOT NULL, character TEXT NOT NULL, other TEXT NOT NULL, disposition TEXT,
    PRIMARY KEY (story_id, character, other));
CREATE TABLE IF NOT EXISTS foreshadowing (
    story_id TEXT NOT NULL, thread TEXT NOT NULL, opened_turn INTEGER, opened_event_id TEXT,
    resolved_turn INTEGER, resolved_event_id TEXT, PRIMARY KEY (story_id, thread));
CREATE TABLE IF NOT EXISTS memory_items (
    story_id TEXT NOT NULL, item_id TEXT NOT NULL, layer TEXT NOT NULL, text TEXT NOT NULL,
    turn INTEGER, importance INTEGER, entities TEXT, visibility TEXT NOT NULL, sources TEXT,
    PRIMARY KEY (story_id, item_id));
CREATE VIEW IF NOT EXISTS world_facts AS SELECT * FROM memory_items WHERE layer = 'L5';
CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    story_id UNINDEXED, item_id UNINDEXED, text, tokenize = 'trigram');
"""

# Stage 4: event visibility, NPC state, relationship scores and the pending world schedule.
_DDL_V2 = """
ALTER TABLE events ADD COLUMN visibility TEXT NOT NULL DEFAULT 'public';
CREATE INDEX IF NOT EXISTS events_by_visibility ON events (story_id, visibility);
ALTER TABLE characters ADD COLUMN npc_id TEXT;
ALTER TABLE characters ADD COLUMN goal TEXT;
ALTER TABLE characters ADD COLUMN mood TEXT;
ALTER TABLE characters ADD COLUMN location TEXT;
ALTER TABLE characters ADD COLUMN plan TEXT;
ALTER TABLE relationships ADD COLUMN score INTEGER;
CREATE TABLE IF NOT EXISTS world_schedule (
    story_id TEXT NOT NULL, schedule_id TEXT NOT NULL, due_minute INTEGER, kind TEXT, actor TEXT, location TEXT,
    description TEXT, depth INTEGER, origin TEXT, PRIMARY KEY (story_id, schedule_id))
"""

# Stage 5: branch metadata, so the lineage of a story can be listed without reading every story's JSON.
_DDL_V3 = """
ALTER TABLE stories ADD COLUMN branch_label TEXT NOT NULL DEFAULT '';
ALTER TABLE stories ADD COLUMN parent_story_id TEXT NOT NULL DEFAULT '';
ALTER TABLE stories ADD COLUMN parent_branch_id TEXT NOT NULL DEFAULT '';
ALTER TABLE stories ADD COLUMN fork_turn_id TEXT NOT NULL DEFAULT '';
ALTER TABLE stories ADD COLUMN created_at TEXT NOT NULL DEFAULT '';
CREATE INDEX IF NOT EXISTS stories_by_lineage ON stories (lineage_id)
"""

# Applied in order to bring a database to DB_SCHEMA_VERSION. Index 0 creates schema 1, index 1 schema 2, and
# so on. A database is backed up to <file>.bak-v<old> before any step runs.
MIGRATIONS: list[str] = [_DDL_V1, _DDL_V2, _DDL_V3]
PROJECTIONS = ("characters", "character_knowledge", "relationships", "foreshadowing", "memory_items", "memory_fts",
               "world_schedule")

_CJK_RUN = re.compile(r"[぀-ヿ㐀-䶿一-鿿豈-﫿가-힯]+")


def _turn_of(event_id_or_turn: str) -> int:
    try:
        return int(event_id_or_turn.rsplit("_", 1)[-1]) if event_id_or_turn.startswith("turn_") \
            else int(event_id_or_turn.split("_")[1])
    except (IndexError, ValueError):
        return 0


class SQLiteStorage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # one writer at a time inside this process; SQLite locks across processes
        self._migrate()

    # ------------------------------------------------------------------ connection and schema

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA busy_timeout = 15000")
        return con

    def schema_version(self) -> int:
        con = self._connect()
        try:
            exists = con.execute("SELECT name FROM sqlite_master WHERE name = 'schema_meta'").fetchone()
            if not exists:
                return 0
            row = con.execute("SELECT value FROM schema_meta WHERE key = 'schema_version'").fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()

    def _migrate(self) -> None:
        current = self.schema_version()
        target = len(MIGRATIONS)
        if current >= target:
            return
        if current > 0 and self.path.exists():
            # Keep the old database before changing its schema.
            shutil.copy2(self.path, self.path.with_name(f"{self.path.name}.bak-v{current}"))
        con = self._connect()
        try:
            con.execute("BEGIN IMMEDIATE")
            for step in MIGRATIONS[current:]:
                for statement in (s.strip() for s in step.split(";")):
                    if statement:
                        con.execute(statement)
            con.execute("INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)", (str(target),))
            con.execute("COMMIT")
        except BaseException:
            con.execute("ROLLBACK")
            raise
        finally:
            con.close()

    # ------------------------------------------------------------------ StorageBackend

    def stored_version(self, story_id: str) -> int | None:
        con = self._connect()
        try:
            row = con.execute("SELECT version FROM stories WHERE story_id = ?", (check_story_id(story_id),)).fetchone()
            return int(row[0]) if row else None
        finally:
            con.close()

    def save(self, story: Story, expected_version: int | None = None) -> Path:
        check_story_id(story.id)
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                row = con.execute("SELECT version FROM stories WHERE story_id = ?", (story.id,)).fetchone()
                on_disk = int(row[0]) if row else None
                if expected_version is not None and (on_disk or 0) != expected_version:
                    raise StoryConflict(
                        f"Story {story.id} is at version {on_disk}, not {expected_version}: it changed elsewhere.")
                self._write_story(con, story)
                self._write_events(con, story)
                self._write_turns(con, story)
                self._write_snapshot(con, story)
                self._write_projections(con, story)
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()
        return self.path

    def load(self, story_id: str) -> Story:
        con = self._connect()
        try:
            row = con.execute("SELECT story_json FROM stories WHERE story_id = ?", (check_story_id(story_id),)).fetchone()
        finally:
            con.close()
        if row is None:
            raise FileNotFoundError(f"No saved story with id {story_id!r}")
        return Story.from_saved(row[0])

    def delete(self, story_id: str) -> None:
        check_story_id(story_id)
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                if con.execute("SELECT 1 FROM stories WHERE story_id = ?", (story_id,)).fetchone() is None:
                    raise FileNotFoundError(f"No saved story with id {story_id!r}")
                for table in ("stories", "snapshots", "turns", "events") + PROJECTIONS:
                    con.execute(f"DELETE FROM {table} WHERE story_id = ?", (story_id,))
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()

    def list(self) -> list[StorySummary]:
        con = self._connect()
        try:
            rows = con.execute("SELECT story_id, title, theme, status, turn, updated_at, branch_id, lineage_id, "
                               "branch_label, parent_story_id, parent_branch_id, fork_turn_id, version, created_at "
                               "FROM stories ORDER BY updated_at DESC").fetchall()
        finally:
            con.close()
        return [StorySummary(r[0], r[1] or "", r[2] or "", r[3] or "", int(r[4] or 0), r[5] or "", r[6] or "main",
                             r[7] or r[0], r[8] or "", r[9] or "", r[10] or "", r[11] or "", int(r[12] or 0),
                             r[13] or "") for r in rows]

    # ------------------------------------------------------------------ writes (inside the caller's transaction)

    def _write_story(self, con: sqlite3.Connection, story: Story) -> None:
        con.execute(
            "INSERT OR REPLACE INTO stories (story_id, branch_id, lineage_id, version, schema_version, title, theme, "
            "status, turn, updated_at, story_json, branch_label, parent_story_id, parent_branch_id, fork_turn_id, "
            "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (story.id, story.branch_id or "main", story.lineage_id or story.id, story.version, story.schema_version,
             story.world.title, story.theme, story.status, story.state.turn, story.updated_at, story.model_dump_json(),
             story.branch_label, story.parent_story_id, story.parent_branch_id, story.fork_turn_id, story.created_at))

    def _write_events(self, con: sqlite3.Connection, story: Story) -> None:
        stored = [r[0] for r in con.execute("SELECT event_json FROM events WHERE story_id = ? ORDER BY seq",
                                            (story.id,))]
        wanted = [e.model_dump_json() for e in story.event_log]
        keep = 0
        while keep < min(len(stored), len(wanted)) and stored[keep] == wanted[keep]:
            keep += 1
        # Only a requested retcon removes events; the engine's history guard enforces that.
        con.execute("DELETE FROM events WHERE story_id = ? AND seq >= ?", (story.id, keep))
        con.executemany(
            "INSERT INTO events (story_id, seq, event_id, turn_id, type, actor_id, target_id, item_id, value, amount, "
            "source, evidence_segment_id, event_json, visibility) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(story.id, i, e.event_id, e.turn_id, e.type, e.actor_id, e.target_id, e.item_id, e.value, e.amount,
              e.source, e.evidence_segment_id, raw, e.visibility)
             for i, (e, raw) in enumerate(zip(story.event_log, wanted)) if i >= keep])

    def _write_turns(self, con: sqlite3.Connection, story: Story) -> None:
        con.execute("DELETE FROM turns WHERE story_id = ?", (story.id,))
        con.executemany(
            "INSERT INTO turns (story_id, seq, turn, request_id, action, user_input, commit_status, calls, duration_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(story.id, i, d.turn, d.request_id, d.action, d.user_input,
              d.metrics.commit_status if d.metrics else "", d.metrics.call_count if d.metrics else None,
              d.metrics.duration_ms if d.metrics else None) for i, d in enumerate(story.decisions)])

    def _write_snapshot(self, con: sqlite3.Connection, story: Story) -> None:
        con.execute(
            "INSERT OR REPLACE INTO snapshots (story_id, version, turn, state_json, outline_json, event_count, "
            "segment_count, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (story.id, story.version, story.state.turn, story.state.model_dump_json(), story.outline.model_dump_json(),
             len(story.event_log), len(story.segments), utc_now()))

    def _write_projections(self, con: sqlite3.Connection, story: Story) -> None:
        sid = story.id
        for table in PROJECTIONS:
            con.execute(f"DELETE FROM {table} WHERE story_id = ?", (sid,))
        s = story.state
        con.executemany("INSERT INTO characters (story_id, name, alive, status, disposition, npc_id, goal, mood, "
                        "location, plan) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [(sid, c.name, int(c.alive), c.status, c.disposition, c.id, c.goal, c.mood, c.location, c.plan)
                         for c in s.characters])
        con.executemany("INSERT INTO world_schedule (story_id, schedule_id, due_minute, kind, actor, location, "
                        "description, depth, origin) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [(sid, x.id, x.due_minute, x.kind, x.actor, x.location, x.description, x.depth, x.origin)
                         for x in s.scheduled])
        sources: dict[tuple[str, str], DomainEvent] = {}
        for e in story.event_log:
            if e.type in ("knowledge_gained", "memory_recorded"):
                sources.setdefault((e.target_id.casefold(), e.value.casefold()), e)
        rows = []
        for c in s.characters:
            for kind, values in (("knows", c.knowledge), ("remembers", c.memories)):
                for v in values:
                    src = sources.get((c.name.casefold(), v.casefold()))
                    rows.append((sid, c.name, kind, v, src.event_id if src else None, _turn_of(src.turn_id) if src else None))
        con.executemany("INSERT INTO character_knowledge (story_id, character, kind, text, source_event_id, turn) "
                        "VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.executemany("INSERT OR REPLACE INTO relationships (story_id, character, other, disposition) "
                        "VALUES (?, ?, 'protagonist', ?)", [(sid, c.name, c.disposition) for c in s.characters])
        con.executemany("INSERT OR REPLACE INTO relationships (story_id, character, other, disposition, score) "
                        "VALUES (?, ?, ?, ?, ?)",
                        [(sid, c.name, r.other, r.attitude, r.score) for c in s.characters for r in c.relations
                         if r.other != "protagonist"])
        threads: dict[str, list] = {}
        for e in story.event_log:
            if e.type == "thread_opened":
                threads.setdefault(e.value.casefold(), [e.value, _turn_of(e.turn_id), e.event_id, None, None])
            elif e.type == "thread_resolved" and e.value.casefold() in threads:
                threads[e.value.casefold()][3:] = [_turn_of(e.turn_id), e.event_id]
        for t in s.open_threads:  # threads that predate the event log (initial state or migrated saves)
            threads.setdefault(t.casefold(), [t, 0, None, None, None])
        con.executemany("INSERT OR REPLACE INTO foreshadowing (story_id, thread, opened_turn, opened_event_id, "
                        "resolved_turn, resolved_event_id) VALUES (?, ?, ?, ?, ?, ?)",
                        [(sid, *v) for v in threads.values()])
        items = build_memory(story)
        con.executemany(
            "INSERT OR REPLACE INTO memory_items (story_id, item_id, layer, text, turn, importance, entities, visibility, "
            "sources) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(sid, i.id, i.layer, i.text, i.turn, i.importance, json.dumps(i.entities), i.visibility,
              json.dumps(i.sources)) for i in items])
        con.executemany("INSERT INTO memory_fts (story_id, item_id, text) VALUES (?, ?, ?)",
                        [(sid, i.id, i.text) for i in items])

    # ------------------------------------------------------------------ queries

    def rebuild_projections(self, story_id: str) -> None:
        story = self.load(story_id)
        with self._lock:
            con = self._connect()
            try:
                con.execute("BEGIN IMMEDIATE")
                self._write_projections(con, story)
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()

    def events(self, story_id: str, *, type_: str | None = None, entity: str | None = None,
               item: str | None = None) -> list[DomainEvent]:
        sql, args = "SELECT event_json FROM events WHERE story_id = ?", [check_story_id(story_id)]
        if type_:
            sql, args = sql + " AND type = ?", args + [type_]
        if entity:
            sql += " AND (lower(target_id) = lower(?) OR lower(actor_id) = lower(?))"
            args += [entity, entity]
        if item:
            sql, args = sql + " AND lower(item_id) = lower(?)", args + [item]
        con = self._connect()
        try:
            return [DomainEvent.model_validate_json(r[0]) for r in con.execute(sql + " ORDER BY seq", args)]
        finally:
            con.close()

    def item_history(self, story_id: str, item: str) -> list[tuple[str, str, str]]:
        """(event id, from, to) for every committed move of an item, oldest first."""
        return [(e.event_id, e.actor_id, e.target_id) for e in self.events(story_id, type_="item_transferred", item=item)]

    def unresolved_threads(self, story_id: str) -> list[str]:
        con = self._connect()
        try:
            return [r[0] for r in con.execute("SELECT thread FROM foreshadowing WHERE story_id = ? AND resolved_turn "
                                              "IS NULL ORDER BY opened_turn", (check_story_id(story_id),))]
        finally:
            con.close()

    def search(self, story_id: str, query: str, *, audience: str, k: int = 8,
               entities: tuple[str, ...] = ()) -> list[MemoryItem]:
        """Full-text search over memory, filtered by audience, ranked like MemoryIndex.

        FTS5's trigram tokenizer matches substrings of 3+ characters (any script); shorter terms, such as
        two-character Chinese words, fall back to LIKE on the same rows.
        """
        check_story_id(story_id)
        terms = [w for w in re.split(r"\s+", query.strip()) if w]
        long_terms = [t for t in terms if len(t) >= 3]
        short_terms = [t for t in terms if len(t) < 3] + [run for run in _CJK_RUN.findall(query) if len(run) < 3]
        ids: set[str] = set()
        con = self._connect()
        try:
            if long_terms:
                match = " OR ".join('"' + t.replace('"', '""') + '"' for t in long_terms)
                ids |= {r[0] for r in con.execute(
                    "SELECT item_id FROM memory_fts WHERE story_id = ? AND memory_fts MATCH ? LIMIT 400",
                    (story_id, match))}
            for t in short_terms:
                ids |= {r[0] for r in con.execute(
                    "SELECT item_id FROM memory_items WHERE story_id = ? AND text LIKE ? LIMIT 400",
                    (story_id, f"%{t}%"))}
            rows = [con.execute("SELECT item_id, layer, text, turn, importance, entities, visibility, sources FROM "
                                "memory_items WHERE story_id = ? AND item_id = ?", (story_id, i)).fetchone()
                    for i in sorted(ids)]
            turn_row = con.execute("SELECT turn FROM stories WHERE story_id = ?", (story_id,)).fetchone()
        finally:
            con.close()
        items = [MemoryItem(r[0], r[1], r[2], r[3] or 0, r[4] or 1, tuple(json.loads(r[5] or "[]")), r[6],
                            tuple(json.loads(r[7] or "[]"))) for r in rows if r]
        items = [i for i in items if visible_to(i, audience)]
        if not tokenize(query):
            return items[:k]
        return MemoryIndex(items).search(query, audience=audience, k=k, entities=entities,
                                         now_turn=int(turn_row[0]) if turn_row else 0)

    def integrity_check(self) -> str:
        con = self._connect()
        try:
            return con.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            con.close()

    def backup(self, dest: str | Path) -> Path:
        """A consistent copy of the whole database, safe while the app is running."""
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        src, dst = self._connect(), sqlite3.connect(dest)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        return dest

    def story_ids(self) -> Iterator[str]:
        return (s.id for s in self.list())
