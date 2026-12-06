"""Stage 2: SQLite store, JSON migration, backup and recovery, memory layers and permission-aware retrieval."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from evaluations.memory_eval import run_memory_eval
from evaluations.scenarios import delta
from story_agent import sqlite_storage as sqlite_module
from story_agent.config import Settings
from story_agent.context import render_story_context
from story_agent.engine import StoryEngine
from story_agent.llm.mock_llm import MockLLM
from story_agent.memory import MemoryIndex, build_memory, tokenize, visible_to
from story_agent.schemas import EventSpec, ItemMove, KnowledgeGain
from story_agent.sqlite_storage import SQLiteStorage
from story_agent.state_reducer import replay
from story_agent.storage import JSONStorage, StorageBackend, StoryConflict, create_storage
from story_agent.storage_tool import export_json, import_json, restore, verify


ROOT = Path(__file__).resolve().parents[1]  # subprocesses run from the project root


def sqlite_engine(tmp_path, llm=None, name="stories.db"):
    llm = llm or MockLLM()
    db = SQLiteStorage(tmp_path / name)
    return StoryEngine(llm, Settings(provider="mock", save_dir=tmp_path), db), db, llm


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- the SQLite store


def test_sqlite_is_a_storage_backend_and_round_trips(tmp_path):
    eng, db, _ = sqlite_engine(tmp_path)
    assert isinstance(db, StorageBackend) and isinstance(JSONStorage(tmp_path / "j"), StorageBackend)
    story, _ = eng.start("t")
    for text in ["Climb the tower", "Question Old Marsh"]:
        eng.play(story, text)
    original_log = list(story.event_log)
    result = eng.play(story, "rewrite that so the stairs are broken")
    loaded = db.load(story.id)
    assert loaded == story and replay(loaded.initial_state, loaded.event_log) == loaded.state
    # Stage 5: the retcon kept the original scene as a branch of its own; nothing else was saved.
    kept = result.kept_branch
    assert kept and sorted(s.id for s in db.list()) == sorted([story.id, kept])
    assert db.stored_version(story.id) == story.version
    assert len(db.events(story.id)) == len(story.event_log)  # the retcon's removed events are gone from this branch
    assert db.events(kept) == original_log  # ...and kept, unchanged, in the original's
    db.delete(story.id)
    assert [s.id for s in db.list()] == [kept] and db.events(story.id) == []
    db.delete(kept)
    assert db.list() == []


def test_factory_picks_the_backend(tmp_path):
    assert isinstance(create_storage(Settings(provider="mock", save_dir=tmp_path)), JSONStorage)
    s = Settings(provider="mock", save_dir=tmp_path, storage_backend="sqlite", sqlite_path=tmp_path / "x.db")
    assert isinstance(create_storage(s), SQLiteStorage)


def test_failed_commit_rolls_back_everything(tmp_path, monkeypatch):
    eng, db, _ = sqlite_engine(tmp_path)
    story, _ = eng.start("t")
    before, events_before = story.model_copy(deep=True), len(db.events(story.id))

    def crash(self, con, s):
        raise OSError("power cut while writing projections")

    monkeypatch.setattr(SQLiteStorage, "_write_projections", crash)
    with pytest.raises(OSError):
        eng.play(story, "Climb the tower")
    monkeypatch.undo()
    assert story == before and db.load(story.id) == before
    assert len(db.events(story.id)) == events_before and db.integrity_check() == "ok"


def test_killed_process_mid_transaction_leaves_the_database_intact(tmp_path):
    eng, db, _ = sqlite_engine(tmp_path)
    story, _ = eng.start("t")
    saved = db.load(story.id)
    script = textwrap.dedent(f"""
        import os
        from story_agent.sqlite_storage import SQLiteStorage
        db = SQLiteStorage({str(tmp_path / 'stories.db')!r})
        story = db.load({story.id!r})
        story.version += 1
        story.theme = "half-written"
        SQLiteStorage._write_projections = lambda self, con, s: os._exit(9)  # die inside the transaction
        db.save(story, expected_version=story.version - 1)
    """)
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, timeout=60)
    assert proc.returncode == 9
    after = SQLiteStorage(tmp_path / "stories.db")
    assert after.integrity_check() == "ok" and after.load(story.id) == saved


def test_writers_in_other_processes_are_refused(tmp_path):
    eng, db, _ = sqlite_engine(tmp_path)
    story, _ = eng.start("t")
    stale = db.load(story.id)
    eng.play(story, "Climb the tower")  # moves the database to version 2
    script = textwrap.dedent(f"""
        import sys
        from story_agent.sqlite_storage import SQLiteStorage
        from story_agent.storage import StoryConflict
        db = SQLiteStorage({str(tmp_path / 'stories.db')!r})
        story = db.load({story.id!r})
        story.version = 99
        try:
            db.save(story, expected_version={stale.version})
        except StoryConflict:
            sys.exit(3)
    """)
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, timeout=60)
    assert proc.returncode == 3, proc.stderr.decode()
    assert db.stored_version(story.id) == 2
    with pytest.raises(StoryConflict):
        eng.play(stale, "Question Old Marsh")


def test_database_schema_migration_backs_up_first(tmp_path, monkeypatch):
    path = tmp_path / "stories.db"
    SQLiteStorage(path)
    current = len(sqlite_module.MIGRATIONS)  # the real schema version today
    monkeypatch.setattr(sqlite_module, "MIGRATIONS", sqlite_module.MIGRATIONS + [
        "CREATE TABLE IF NOT EXISTS future_feature (story_id TEXT)"])
    migrated = SQLiteStorage(path)
    assert migrated.schema_version() == current + 1
    assert (tmp_path / f"stories.db.bak-v{current}").exists()
    assert SQLiteStorage(path).schema_version() == current + 1  # reopening is idempotent


# --------------------------------------------------------------------------- migration, export, backup, restore


def test_json_to_sqlite_migration_is_lossless_and_never_touches_json(tmp_path):
    json_dir = tmp_path / "json"
    eng = StoryEngine(MockLLM(), Settings(provider="mock", save_dir=json_dir), JSONStorage(json_dir))
    ids = []
    for theme in ("a", "b"):
        story, _ = eng.start(theme)
        eng.play(story, "Climb the tower")
        ids.append(story.id)
    before = {p.name: digest(p) for p in json_dir.glob("*.json")}

    db = SQLiteStorage(tmp_path / "stories.db")
    report = import_json(JSONStorage(json_dir), db)
    assert sorted(report.copied) == sorted(ids) and report.ok
    assert {p.name: digest(p) for p in json_dir.glob("*.json")} == before
    assert verify(JSONStorage(json_dir), db).ok
    assert import_json(JSONStorage(json_dir), db).skipped == report.copied  # no silent overwrite

    out = export_json(db, tmp_path / "exported")
    assert out.ok and all(JSONStorage(tmp_path / "exported").load(i) == JSONStorage(json_dir).load(i) for i in ids)
    again = export_json(db, tmp_path / "exported")
    assert again.copied == [] and sorted(again.skipped) == sorted(ids)


def test_schema_1_json_save_imports_with_backup(tmp_path):
    from tests.test_transactions import _as_version_1

    json_dir = tmp_path / "json"
    eng = StoryEngine(MockLLM(), Settings(provider="mock", save_dir=json_dir), JSONStorage(json_dir))
    story, _ = eng.start("t")
    path = json_dir / f"{story.id}.json"
    v1 = json.dumps(_as_version_1(json.loads(path.read_text(encoding="utf-8"))))
    path.write_text(v1, encoding="utf-8")
    db = SQLiteStorage(tmp_path / "stories.db")
    assert import_json(JSONStorage(json_dir), db).ok
    assert path.read_text(encoding="utf-8") == v1 and (json_dir / "backups" / f"{story.id}.v1.json").exists()
    assert db.load(story.id).migrated_from == 1


def test_backup_and_restore(tmp_path):
    eng, db, _ = sqlite_engine(tmp_path)
    story, _ = eng.start("t")
    backup = db.backup(tmp_path / "snap.db")
    eng.play(story, "Climb the tower")
    assert db.stored_version(story.id) == 2
    kept = restore(backup, db.path)
    assert SQLiteStorage(db.path).stored_version(story.id) == 1
    assert kept is not None and SQLiteStorage(kept).stored_version(story.id) == 2  # nothing is thrown away
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"not a database at all" * 50)
    with pytest.raises(Exception):
        restore(bad, db.path)
    assert SQLiteStorage(db.path).stored_version(story.id) == 1


# --------------------------------------------------------------------------- memory, permissions, retrieval


@pytest.fixture()
def played(tmp_path):
    llm = MockLLM()
    eng, db, _ = sqlite_engine(tmp_path, llm)
    story, _ = eng.start("t")
    llm.delta_script = [delta(characters_entered=["Ilse"], knowledge_gained=[
        KnowledgeGain(character="Ilse", fact="The smugglers meet under the pier at low tide", source="witnessed",
                      told_by="")], threads_opened=["谁在午夜敲响了钟？"],
        item_moves=[ItemMove(item="黄铜钥匙", from_owner="world", to_owner="protagonist")])]
    eng.play(story, "I watch the pier")
    return story, db


def test_memory_layers_cite_their_sources(played):
    story, _ = played
    items = build_memory(story)
    assert {i.layer for i in items} == {"L1", "L2", "L3", "L4", "L5"}
    ilse = next(i for i in items if "smugglers" in i.text)
    assert ilse.layer == "L4" and ilse.visibility == "private:ilse" and ilse.sources[0].startswith("evt_")
    assert all(i.sources for i in items if i.layer in ("L2", "L3"))


def test_character_and_player_permissions(played):
    story, db = played
    items = build_memory(story)
    marsh_secret = next(i for i in items if i.id == "secret:Old Marsh")
    ilse_fact = next(i for i in items if "smugglers" in i.text)
    assert visible_to(ilse_fact, "character:Ilse") and not visible_to(ilse_fact, "character:Old Marsh")
    assert not visible_to(ilse_fact, "player") and not visible_to(marsh_secret, "player")
    assert not visible_to(marsh_secret, "character:Ilse") and visible_to(marsh_secret, "character:Old Marsh")
    for audience in ("player", "character:Old Marsh"):
        found = MemoryIndex(items).search("smugglers pier low tide", audience=audience, k=20)
        assert all("smugglers" not in i.text for i in found), audience
        assert all("smugglers" not in i.text for i in db.search(story.id, "smugglers pier", audience=audience))
    assert any("smugglers" in i.text for i in db.search(story.id, "smugglers pier", audience="character:Ilse"))
    hidden = [i for i in items if i.visibility == "hidden"]
    assert hidden and not any(visible_to(i, "player") or visible_to(i, "character:Ilse") for i in hidden)


def test_chinese_and_english_retrieval(played):
    story, db = played
    assert tokenize("黄铜钥匙") == ["黄铜", "铜钥", "钥匙"]
    index = MemoryIndex(build_memory(story))
    assert any("黄铜钥匙" in i.text for i in index.search("钥匙在哪里", audience="player", k=3))
    assert any("钟" in i.text for i in index.search("午夜的钟声", audience="player", k=5))
    assert any("黄铜钥匙" in i.text for i in db.search(story.id, "钥匙", audience="player"))  # 2 chars: LIKE path
    assert any("午夜敲响" in i.text for i in db.search(story.id, "午夜敲响", audience="player"))  # trigram FTS path
    assert any("brass key" in i.text for i in db.search(story.id, "brass key", audience="player"))


def test_cross_story_isolation(tmp_path):
    llm = MockLLM()
    eng, db, _ = sqlite_engine(tmp_path, llm)
    a, _ = eng.start("a")
    b, _ = eng.start("b")
    llm.delta_script = [delta(threads_opened=["Only story A knows the violet comet"])]
    eng.play(a, "I look up")
    assert db.search(a.id, "violet comet", audience="author")
    assert not db.search(b.id, "violet comet", audience="author")
    assert all(e.event_id for e in db.events(b.id)) and not any("violet" in e.value for e in db.events(b.id))


def test_unresolved_threads_are_tracked(tmp_path):
    llm = MockLLM()
    eng, db, _ = sqlite_engine(tmp_path, llm)
    story, _ = eng.start("t")
    llm.delta_script = [delta(threads_opened=["Who cut the rope?", "Why is the tide wrong?"])]
    eng.play(story, "I look around")
    llm.delta_script = [delta(threads_resolved=["Who cut the rope?"])]
    eng.play(story, "I find the knife")
    assert "Who cut the rope?" not in db.unresolved_threads(story.id)
    assert "Why is the tide wrong?" in db.unresolved_threads(story.id)


def test_long_distance_recall_reaches_the_agents(tmp_path):
    llm = MockLLM()
    eng, db, _ = sqlite_engine(tmp_path, llm)
    story, _ = eng.start("t")
    story.pacing.target_turns = 200
    llm.delta_script = [delta(threads_opened=["Who left the drowned violin?"])]
    eng.play(story, "I search the shore")
    for i in range(25):  # push the thread far outside the recent window
        llm.delta_script = [delta(new_key_events=[EventSpec(description=f"Routine watch {i}", significance="minor",
                                                            consequences="Nothing")])]
        eng.play(story, f"I keep watch {i}")
    context = render_story_context(story, query="the drowned violin", role="narrator")
    assert "RELEVANT EARLIER MEMORY" in context and "drowned violin" in context.split("RELEVANT EARLIER MEMORY")[1]
    assert "Routine watch 0" not in context.split("=== KEY EVENTS ===")[1]  # outside the recent window


def test_retrieval_degrades_gracefully_without_vectors(played):
    story, _ = played
    items = build_memory(story)

    def broken(texts):
        raise RuntimeError("embedding service unavailable")

    lexical = MemoryIndex(items).search("brass key", audience="player", k=3)
    degraded = MemoryIndex(items, embedder=broken).search("brass key", audience="player", k=3)
    assert lexical and degraded == lexical

    def toy(texts):  # maps "lockpick" and "key" to the same direction
        return [[1.0, 0.0] if ("key" in t.lower() or "钥匙" in t or "lockpick" in t.lower()) else [0.0, 1.0] for t in texts]

    semantic = MemoryIndex(items, embedder=toy).search("lockpick", audience="player", k=3)
    assert semantic and any("key" in i.text.lower() or "钥匙" in i.text for i in semantic)


def test_context_budget_keeps_rules_and_threads_first(played):
    story, _ = played
    tight = render_story_context(story, segments=2, role="narrator", budget=500)
    for rule in story.world.world_rules:
        assert rule in tight
    assert "谁在午夜敲响了钟？" in tight
    roomy = render_story_context(story, segments=2, role="narrator")
    assert len(tight) < len(roomy) and story.segments[-1].text in roomy


def test_hundred_turn_memory_evaluation(tmp_path):
    report = run_memory_eval(tmp_path)
    assert report["turns"] == 100 and report["samples"] == 50
    assert report["recall_at_5"] >= 0.95, report["failures"]
    assert report["ownership_errors"] == [] and report["integrity"] == "ok"


def test_web_app_runs_on_sqlite(tmp_path):
    from fastapi.testclient import TestClient

    from story_agent.web.app import create_app

    settings = Settings(provider="mock", save_dir=tmp_path, storage_backend="sqlite", sqlite_path=tmp_path / "web.db")
    client = TestClient(create_app(settings, MockLLM()))
    story = json.loads(client.post("/api/stories", json={"theme": "t"}).text.splitlines()[-1])["story"]
    done = json.loads(client.post(f"/api/stories/{story['id']}/turns",
                                  json={"input": "Climb the tower", "expected_version": 1}).text.splitlines()[-1])
    assert done["story"]["version"] == 2
    assert client.get("/api/stories").json()[0]["id"] == story["id"]
    assert SQLiteStorage(tmp_path / "web.db").stored_version(story["id"]) == 2
    assert client.delete(f"/api/stories/{story['id']}").status_code == 204


def test_character_agent_never_mixes_private_contexts(tmp_path):
    class Recorder(MockLLM):
        def __init__(self):
            super().__init__()
            self.prompts = []

        def structured(self, *, role, system, prompt, schema):
            if role == "character_agent":
                self.prompts.append(prompt)
            return super().structured(role=role, system=system, prompt=prompt, schema=schema)

    llm = Recorder()
    eng, db, _ = sqlite_engine(tmp_path, llm)
    story, _ = eng.start("t")
    llm.prompts.clear()
    eng.play(story, "I confront Ilse and Old Marsh together")
    assert len(llm.prompts) == 2, "each character with private context gets their own call"
    marsh_secret, ilse_secret = "He silenced the bell himself.", "She owes the fog a debt."
    for prompt in llm.prompts:
        assert (marsh_secret in prompt) != (ilse_secret in prompt)
        assert ("hidden under the tower stairs" in prompt) == (marsh_secret in prompt)
        assert ("channel runs under the Drowned Market" in prompt) == (ilse_secret in prompt)
