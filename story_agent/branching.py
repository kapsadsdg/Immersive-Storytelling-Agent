"""Branches, restore points and the timeline (roadmap stage 5, deterministic).

Every committed version leaves a Checkpoint in the story (Story.checkpoints). A checkpoint stores the
outline and the lengths of the append-only records; the state is rebuilt by replaying the event log up to
that point (restore = checkpoint + event replay). Nothing here calls a model.

A branch is its own story record with its own id, sharing a lineage (Story.lineage_id) with the story it
came from. fork() copies only the history up to the chosen version: the events, key events, scenes,
decisions, memory (derived from those), outline and plot nodes as they were then. What either branch does
afterwards stays in that branch: events and memory are stored per story id, the response cache is keyed by
story id and branch, and media assets (stage 7) must use asset_namespace(). Branches are never deleted
automatically; a retcon keeps the original as a branch of its own (see StoryEngine).
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from pydantic import ValidationError

from .models import SCHEMA_VERSION, Checkpoint, Snapshot, Story, utc_now
from .state_reducer import replay

MAX_LABEL = 80
MAX_IMPORT_BYTES = 20 * 1024 * 1024  # a long story's save file is a few MB
TRANSCRIPT_FORMAT = "immersive-storyteller-transcript"


class BranchError(ValueError):
    """The requested version cannot be restored (no restore point), or the branch request is invalid."""


def find_checkpoint(story: Story, version: int) -> tuple[int, Checkpoint]:
    for i, cp in enumerate(story.checkpoints):
        if cp.version == version:
            return i, cp
    known = ", ".join(str(c.version) for c in story.checkpoints) or "none"
    raise BranchError(f"Version {version} of story {story.id} has no restore point (restorable versions: {known}).")


def _retcon_snapshots(story: Story, cp: Checkpoint) -> list[Snapshot]:
    """The parent's retcon snapshots that still describe the branch's last scenes, newest last.

    A snapshot is the state before one scene; a retcon restores the newest one. Keep only an unbroken run
    that ends with the snapshot of the checkpoint's own last scene, or none at all.
    """
    usable = [s for s in story.snapshots
              if s.segments_len < cp.segments_len and (s.event_log_len or 0) <= cp.event_log_len
              and s.events_len <= cp.events_len]
    run: list[Snapshot] = []
    expected = cp.segments_len - 1
    for snap in reversed(usable):
        if snap.segments_len != expected:
            break
        run.insert(0, snap)
        expected -= 1
    return [s.model_copy(deep=True) for s in run]


def restore(story: Story, version: int) -> Story:
    """The story exactly as it was when `version` was committed: checkpoint + event replay.

    Returns a new object with the same id and branch; the given story is not changed and nothing is saved.
    """
    i, cp = find_checkpoint(story, version)
    if story.initial_state is None:
        raise BranchError(f"Story {story.id} has no initial state to replay from.")
    data = story.model_dump(mode="json", exclude={"state", "outline", "events", "segments", "decisions",
                                                  "event_log", "checkpoints", "snapshots", "request_log"})
    restored = Story.model_validate({
        **data,
        "version": cp.version,
        "status": cp.status,
        "choices": list(cp.choices),
        "pending_question": cp.pending_question,
        "direction": cp.direction.model_dump(mode="json"),
        "outline": cp.outline.model_dump(mode="json"),
        "state": replay(story.initial_state, story.event_log[:cp.event_log_len]).model_dump(mode="json"),
        "events": [e.model_dump(mode="json") for e in story.events[:cp.events_len]],
        "segments": [s.model_dump(mode="json") for s in story.segments[:cp.segments_len]],
        "decisions": [d.model_dump(mode="json") for d in story.decisions[:cp.decisions_len]],
        "event_log": [e.model_dump(mode="json") for e in story.event_log[:cp.event_log_len]],
        "checkpoints": [c.model_dump(mode="json") for c in story.checkpoints[:i + 1]],
        "snapshots": [s.model_dump(mode="json") for s in _retcon_snapshots(story, cp)],
        "request_log": [r.model_dump(mode="json") for r in story.request_log if r.version <= cp.version],
    })
    if restored.state.turn != cp.turn:
        raise BranchError(f"Replaying story {story.id} to version {version} gave turn {restored.state.turn}, "
                          f"not {cp.turn}: the restore point does not match the event log.")
    return restored


def fork(story: Story, version: int, *, label: str = "") -> Story:
    """A new branch whose history is `story` up to `version`. Not saved: see create_branch."""
    branch = restore(story, version)
    cp = branch.checkpoints[-1]
    branch.id = uuid4().hex[:12]
    branch.branch_id = f"b{uuid4().hex[:6]}"
    branch.lineage_id = story.lineage_id or story.id
    branch.parent_story_id = story.id
    branch.parent_branch_id = story.branch_id
    branch.fork_version = cp.version
    branch.fork_turn_id = f"turn_{cp.turn}"
    branch.branch_label = (label.strip() or f"From turn {cp.turn}")[:MAX_LABEL]
    branch.request_log = []  # idempotency is per story record
    branch.created_at = branch.updated_at = utc_now()
    return branch


def create_branch(storage: Any, story: Story, version: int, *, label: str = "") -> Story:
    """fork() and save the new branch as a new record. The parent is neither changed nor saved."""
    branch = fork(story, version, label=label)
    storage.save(branch, expected_version=0)
    return branch


def keep_original(story: Story, *, common: Checkpoint | None, turn: int) -> Story:
    """A copy of the committed story, before a retcon rewrites its last scene, as a branch of its own.

    `common` is the last restore point the rewritten story still shares with it (None before the opening).
    """
    original = fork(story, story.version, label=f"Original of turn {turn}, before the rewrite")
    original.fork_version = common.version if common else 0
    original.fork_turn_id = f"turn_{common.turn if common else 0}"
    return original


class SaveImportError(ValueError):
    """The file cannot be imported as a story (not a save, a newer schema, or inconsistent history)."""


def import_save(raw: bytes | str) -> Story:
    """A save file (views.save_export, or a file from the store) as a new, independent story. Not saved.

    Nothing in the file is trusted: it is migrated and validated like any saved story, its state must be its
    event log replayed (so the world still moved only by events), and its restore points must fit its history.
    The import gets a new id and a lineage of its own, so it never overwrites or joins an existing story."""
    if len(raw) > MAX_IMPORT_BYTES:
        raise SaveImportError(f"The file is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB.")
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise SaveImportError("The file is not JSON.") from exc
    if not isinstance(data, dict):
        raise SaveImportError("The file is not a save file.")
    if data.get("format") == TRANSCRIPT_FORMAT:
        raise SaveImportError("This is a transcript (for reading), not a save file. Export the save file instead.")
    if isinstance(data.get("schema_version"), int) and data["schema_version"] > SCHEMA_VERSION:
        raise SaveImportError("The save was made by a newer version of the storyteller.")
    try:
        story = Story.model_validate(Story.migrate(data))
    except (ValidationError, ValueError, TypeError, KeyError, AttributeError) as exc:
        raise SaveImportError("The file is not a valid save file.") from exc
    if story.initial_state is None or replay(story.initial_state, story.event_log) != story.state:
        raise SaveImportError("The save's state does not match its event log, so it was not imported.")
    if any(c.event_log_len > len(story.event_log) or c.segments_len > len(story.segments)
           or c.events_len > len(story.events) or c.decisions_len > len(story.decisions) or c.version > story.version
           for c in story.checkpoints):
        raise SaveImportError("The save's restore points do not match its history, so it was not imported.")
    story.id = uuid4().hex[:12]
    story.lineage_id, story.branch_id = story.id, "main"
    story.parent_story_id = story.parent_branch_id = story.fork_turn_id = ""
    story.fork_version = 0
    story.request_log = []  # idempotency is per story record
    story.updated_at = utc_now()
    return story


def asset_namespace(story: Story) -> str:
    """Where generated media for this branch belong (stage 7): never shared between branches."""
    return f"{story.lineage_id or story.id}/{story.branch_id}/{story.id}"


# --------------------------------------------------------------------------- what the player may see


def branch_info(story: Story) -> dict[str, Any]:
    """Branch metadata for the player view: identifiers and labels only."""
    return {"branch_id": story.branch_id, "lineage_id": story.lineage_id or story.id, "label": story.branch_label,
            "parent_story_id": story.parent_story_id, "parent_branch_id": story.parent_branch_id,
            "fork_version": story.fork_version, "fork_turn_id": story.fork_turn_id}


def timeline(story: Story, *, excerpt: int = 160) -> list[dict[str, Any]]:
    """One entry per committed version, built only from what the player already saw: their input, the action
    taken and the opening words of the scene they read. No outline, plot node or hidden state.

    A version that added no scene (a question, a director's note) has no excerpt."""
    out = []
    previous = 0
    for cp in story.checkpoints:
        decision = story.decisions[cp.decisions_len - 1] if 0 < cp.decisions_len <= len(story.decisions) else None
        scene = story.segments[cp.segments_len - 1] \
            if 0 < cp.segments_len <= len(story.segments) and cp.segments_len > previous else None
        previous = cp.segments_len
        out.append({
            "version": cp.version, "turn": cp.turn, "status": cp.status,
            "action": decision.action if decision else "",
            "mode": decision.mode if decision else "",
            "target": decision.target if decision else "",
            "input": decision.user_input if decision else "",
            "excerpt": " ".join(scene.text.replace("**", "").split())[:excerpt] if scene else "",
            "question": cp.pending_question,
            "created_at": cp.created_at,
            "current": cp.version == story.version,
        })
    return out


def lineage(storage: Any, story: Story) -> list[Any]:
    """The saved branches of this story's lineage (StorySummary entries): the main branch first, then the
    others by creation time (ties, within the same second, by id)."""
    key = story.lineage_id or story.id
    found = [s for s in storage.list() if (getattr(s, "lineage_id", "") or s.id) == key]
    return sorted(found, key=lambda s: (s.branch_id != "main", getattr(s, "created_at", "") or s.updated_at, s.id))
