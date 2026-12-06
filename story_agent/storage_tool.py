"""Storage maintenance: move stories between JSON files and SQLite, verify, back up and restore.

    python -m story_agent.storage_tool import-json   # JSON saves -> SQLite (JSON files are never changed)
    python -m story_agent.storage_tool verify        # every JSON story equals its SQLite copy
    python -m story_agent.storage_tool export-json --to exported/   # SQLite -> new JSON files
    python -m story_agent.storage_tool backup        # consistent copy of the database
    python -m story_agent.storage_tool restore --from saves/stories.db.backup-... --yes
    python -m story_agent.storage_tool check         # SQLite integrity check

Recommended switch: import-json, verify, then set STORAGE_BACKEND=sqlite. Nothing is deleted;
restore keeps a copy of the database it replaces.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .sqlite_storage import SQLiteStorage
from .state_reducer import replay
from .storage import JSONStorage


@dataclass
class Report:
    copied: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed


def same_story(a, b) -> bool:
    return a == b and (a.initial_state is None or replay(a.initial_state, a.event_log) == a.state)


def import_json(source: JSONStorage, target: SQLiteStorage, *, overwrite: bool = False) -> Report:
    """Copy every JSON story into SQLite and check each copy. Source files are only read
    (an old-schema file is backed up by JSONStorage.load before it is migrated in memory)."""
    report = Report()
    for summary in source.list():
        story = source.load(summary.id)
        if target.stored_version(story.id) is not None and not overwrite:
            report.skipped.append(story.id)
            continue
        target.save(story)
        if same_story(target.load(story.id), story):
            report.copied.append(story.id)
        else:
            report.failed.append(story.id)
    return report


def export_json(source: SQLiteStorage, target_dir: Path, *, overwrite: bool = False) -> Report:
    report = Report()
    target = JSONStorage(target_dir)
    for summary in source.list():
        path = target.directory / f"{summary.id}.json"
        if path.exists() and not overwrite:
            report.skipped.append(summary.id)
            continue
        story = source.load(summary.id)
        target.save(story)
        if same_story(target.load(story.id), story):
            report.copied.append(story.id)
        else:
            report.failed.append(story.id)
    return report


def verify(json_store: JSONStorage, db: SQLiteStorage) -> Report:
    report = Report()
    for summary in json_store.list():
        try:
            ok = same_story(db.load(summary.id), json_store.load(summary.id))
        except FileNotFoundError:
            ok = False
        (report.copied if ok else report.failed).append(summary.id)
    if db.integrity_check() != "ok":
        report.failed.append("integrity_check")
    return report


def restore(backup: Path, db_path: Path) -> Path | None:
    """Replace the database with a backup after checking it. The replaced database is kept."""
    con = sqlite3.connect(backup)
    try:
        if con.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ValueError(f"{backup} failed its integrity check; nothing was restored")
    finally:
        con.close()
    kept = None
    if db_path.exists():
        kept = db_path.with_name(f"{db_path.name}.before-restore-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(db_path, kept)
    shutil.copy2(backup, db_path)
    return kept


def main(argv: list[str] | None = None) -> int:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(prog="python -m story_agent.storage_tool", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("import-json", "verify", "export-json", "backup", "restore", "check"):
        p = sub.add_parser(name)
        p.add_argument("--db", type=Path, default=settings.sqlite_path)
        if name in ("import-json", "verify"):
            p.add_argument("--from", dest="source", type=Path, default=settings.save_dir)
        if name in ("import-json", "export-json"):
            p.add_argument("--overwrite", action="store_true")
        if name == "export-json":
            p.add_argument("--to", type=Path, required=True)
        if name == "backup":
            p.add_argument("--to", type=Path)
        if name == "restore":
            p.add_argument("--from", dest="source", type=Path, required=True)
            p.add_argument("--yes", action="store_true", help="confirm replacing the database")
    args = parser.parse_args(argv)

    if args.cmd == "restore":
        if not args.yes:
            print("Restoring replaces the current database (a copy is kept). Add --yes to confirm.")
            return 2
        kept = restore(args.source, args.db)
        print(f"Restored {args.db} from {args.source}." + (f" Previous database kept as {kept}." if kept else ""))
        return 0
    db = SQLiteStorage(args.db)
    if args.cmd == "check":
        result = db.integrity_check()
        print(f"Integrity check: {result}")
        return 0 if result == "ok" else 1
    if args.cmd == "backup":
        dest = args.to or args.db.with_name(f"{args.db.name}.backup-{time.strftime('%Y%m%d-%H%M%S')}")
        print(f"Backup written to {db.backup(dest)}")
        return 0
    if args.cmd == "import-json":
        report = import_json(JSONStorage(args.source), db, overwrite=args.overwrite)
    elif args.cmd == "export-json":
        report = export_json(db, args.to, overwrite=args.overwrite)
    else:
        report = verify(JSONStorage(args.source), db)
    print(f"ok: {len(report.copied)}  skipped (already present): {len(report.skipped)}  failed: {len(report.failed)}")
    for sid in report.failed:
        print(f"  FAILED {sid}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
