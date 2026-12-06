"""Save and load story sessions as JSON files (one file per story).

Guarantees of this JSON store (stage 1):
  * one story = one file, written to a temporary file and moved into place with os.replace,
    so a reader sees either the old or the new version, never half of one;
  * a failed write leaves the previous file untouched and removes the temporary file;
  * save(story, expected_version=n) is a compare-and-swap: it refuses with StoryConflict if
    the file on disk is no longer at version n. The check and the replace run under a lock
    per storage object, which covers threads in one process. Two separate processes writing
    the same story are NOT fully protected; the SQLite store planned for stage 2 is;
  * loading a story saved under an older schema first copies the original file to
    backups/<id>.v<old>.json (once), then migrates it in memory.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .models import SCHEMA_VERSION, Story

if TYPE_CHECKING:  # pragma: no cover
    from .config import Settings

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class StoryConflict(RuntimeError):
    """The story changed since it was loaded, so this write would overwrite someone else's turn."""


@runtime_checkable
class StorageBackend(Protocol):
    """What the engine, the web app and the CLI need from a story store. JSONStorage and SQLiteStorage
    both implement it; save() must be all-or-nothing and must refuse with StoryConflict when
    expected_version does not match the stored version."""

    def save(self, story: Story, expected_version: int | None = None) -> object: ...

    def load(self, story_id: str) -> Story: ...

    def delete(self, story_id: str) -> None: ...

    def list(self) -> list["StorySummary"]: ...

    def stored_version(self, story_id: str) -> int | None: ...


def create_storage(settings: "Settings") -> StorageBackend:
    """The store chosen by STORAGE_BACKEND: "json" (default, one file per story) or "sqlite"."""
    if settings.storage_backend == "sqlite":
        from .sqlite_storage import SQLiteStorage

        return SQLiteStorage(settings.sqlite_path)
    return JSONStorage(settings.save_dir)


def check_story_id(story_id: str) -> str:
    if not _SAFE_ID.match(story_id):
        raise ValueError(f"Invalid story id: {story_id!r}")
    return story_id


@dataclass(frozen=True)
class StorySummary:
    id: str
    title: str
    theme: str
    status: str
    turn: int
    updated_at: str
    # Stage 5: branches. Every branch is its own story record; branches of one story share lineage_id.
    branch_id: str = "main"
    lineage_id: str = ""
    branch_label: str = ""
    parent_story_id: str = ""
    parent_branch_id: str = ""
    fork_turn_id: str = ""
    version: int = 0
    created_at: str = ""

    @classmethod
    def of(cls, story: Story) -> "StorySummary":
        return cls(story.id, story.world.title, story.theme, story.status, story.state.turn, story.updated_at,
                   story.branch_id, story.lineage_id or story.id, story.branch_label, story.parent_story_id,
                   story.parent_branch_id, story.fork_turn_id, story.version, story.created_at)


class JSONStorage:
    def __init__(self, directory: str | os.PathLike):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path(self, story_id: str) -> Path:
        if not _SAFE_ID.match(story_id):
            raise ValueError(f"Invalid story id: {story_id!r}")
        return self.directory / f"{story_id}.json"

    @property
    def backup_dir(self) -> Path:
        return self.directory / "backups"

    def stored_version(self, story_id: str) -> int | None:
        """The version currently on disk, or None if the story has never been saved."""
        path = self._path(story_id)
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return int(data.get("version", 0))

    def save(self, story: Story, expected_version: int | None = None) -> Path:
        path = self._path(story.id)
        tmp = path.with_suffix(".json.tmp")
        payload = story.model_dump_json(indent=2)
        with self._lock:
            if expected_version is not None:
                on_disk = self.stored_version(story.id)
                if (on_disk or 0) != expected_version:
                    raise StoryConflict(
                        f"Story {story.id} is at version {on_disk}, not {expected_version}: it changed elsewhere."
                    )
            try:
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, path)  # atomic on the same filesystem
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        return path

    def load(self, story_id: str) -> Story:
        path = self._path(story_id)
        if not path.exists():
            raise FileNotFoundError(f"No saved story with id {story_id!r}")
        raw = path.read_text(encoding="utf-8")
        old = json.loads(raw).get("schema_version", 1)
        if old < SCHEMA_VERSION:
            self.backup_dir.mkdir(exist_ok=True)
            backup = self.backup_dir / f"{story_id}.v{old}.json"
            if not backup.exists():
                shutil.copy2(path, backup)  # keep the original before the migrated version is ever saved
        return Story.from_saved(raw)

    def delete(self, story_id: str) -> None:
        path = self._path(story_id)
        if not path.exists():
            raise FileNotFoundError(f"No saved story with id {story_id!r}")
        path.unlink()

    def list(self) -> list[StorySummary]:
        summaries = []
        for path in self.directory.glob("*.json"):
            try:
                story = Story.from_saved(path.read_text(encoding="utf-8"))
            except Exception:
                continue  # skip corrupt or foreign files
            summaries.append(StorySummary.of(story))
        return sorted(summaries, key=lambda s: s.updated_at, reverse=True)
