"""What each audience may see of a story.

player_view(story) is built from an explicit allowlist: a field reaches the player only if
it is named here. It never contains
  * any character's secret, or the motivations of non-player characters;
  * what non-player characters privately know or remember, or what they carry;
  * outline beats that have not been reached yet, or the current beat's goal;
  * the central conflict as planned behind the scenes;
  * rollback snapshots, the raw event log, rejected-event reasons, request logs or
    any agent prompt or context;
  * anything from the world behind the scenes (stage 4) except the results the player has
    discovered ("world_news"): no NPC whereabouts, moods, plans, goals or relationships, no
    scheduled events, no undiscovered offscreen events, no world-simulation reports;
  * the story graph (stage 5): no plot node, reached or not, and no plot report. Plans are not
    facts, and a node's goal can spell out a secret. Restore points (checkpoints) are left out
    too; the branch metadata ("branch") is identifiers and labels only, and the timeline
    (branching.timeline) is built from what the player already saw.
Everything the web page, the API's "done" events and the terminal show the player comes
from this view. Stage 6 adds the director's standing notes ("direction": the player's own
style and pacing notes) and the characters the player can talk with ("talk_targets": names
of people present in the scene); each decision says its mode and target.

debug_view(story) is the full record. developer_view(story) is the developer mode's turn by
turn account: call chain, latency, tokens, errors, accepted and rejected state changes. Serve
both only to developers, and only when STORY_DEBUG_VIEW is switched on.

save_export(story) is the complete save file, for import elsewhere. It holds everything the
story knows, secrets and plans included, so it is served as a file download marked as such
(STORY_SAVE_EXPORT), never rendered by the player page. transcript_export(story) is the
player-safe export: the player view's scenes and the world as the player knows it.
"""

from __future__ import annotations

from typing import Any

from .branching import TRANSCRIPT_FORMAT, branch_info
from .modes import talk_targets
from .models import Story
from .pacing import assess


def _decision(d) -> dict[str, Any]:
    return {
        "turn": d.turn,
        "user_input": d.user_input,
        "action": d.action,
        "mode": d.mode,
        "target": d.target,
        "rationale": d.rationale,
        "revision_scope": d.revision_scope,
        "overridden_by_policy": d.overridden_by_policy,
        "trace": [s.model_dump(mode="json") for s in d.trace],
        # Counts only: rejection reasons can name items or people the player has not seen.
        "state_changes": None if d.validation is None else {
            "accepted": d.validation.accepted, "rejected": len(d.validation.rejected)},
        "calls": None if d.metrics is None else d.metrics.call_count,
    }


def _pacing_summary(story: Story) -> str:
    p = assess(story)
    lines = [f"Turn {p.turn} of about {p.target_turns}.", f"Chapters progress: {p.beats_done} of {p.beats_total} beats complete."]
    if p.beat is not None:
        lines.append(f"Now playing: {p.beat.title}.")
    return "\n".join(lines)


def player_view(story: Story) -> dict[str, Any]:
    """The story as the player may see it. Built field by field; nothing is passed through wholesale."""
    s = story.state
    current = story.outline.current_beat()
    visible_beats = []
    for b in story.outline.beats:
        if b.status == "done":
            visible_beats.append({"id": b.id, "act": b.act, "title": b.title, "description": b.description,
                                  "status": b.status, "tension_target": b.tension_target})
        elif current is not None and b.id == current.id:
            visible_beats.append({"id": b.id, "act": b.act, "title": b.title, "description": "",
                                  "status": b.status, "tension_target": b.tension_target})
    return {
        "id": story.id,
        "version": story.version,
        "theme": story.theme,
        "status": story.status,
        "created_at": story.created_at,
        "updated_at": story.updated_at,
        "world": story.world.model_dump(mode="json"),
        "protagonist": {"name": story.protagonist.name, "role": story.protagonist.role,
                        "description": story.protagonist.description, "motivation": story.protagonist.motivation},
        "characters": [{"name": c.name, "role": c.role, "description": c.description} for c in story.characters],
        "pacing": {"target_turns": story.pacing.target_turns, "style": story.pacing.style},
        "pacing_report": _pacing_summary(story),
        "outline": {
            "beats": visible_beats,
            "upcoming_beats": sum(1 for b in story.outline.beats if b.status != "done") - (1 if current else 0),
            "revision_log": list(story.outline.revision_log),
        },
        "state": {
            "turn": s.turn, "location": s.location, "time": s.time, "situation": s.situation,
            "protagonist_condition": s.protagonist_condition, "inventory": list(s.inventory),
            "present_characters": list(s.present_characters), "open_threads": list(s.open_threads),
            "tension": s.tension, "summary": s.summary,
            "characters": [{"name": c.name, "status": c.status, "disposition": c.disposition, "alive": c.alive}
                           for c in s.characters],
        },
        "events": [e.model_dump(mode="json") for e in story.events],
        "segments": [seg.model_dump(mode="json") for seg in story.segments],
        "decisions": [_decision(d) for d in story.decisions],
        "world_news": [{"turn": r.discovered_turn or r.turn, "text": r.description}
                       for r in s.world_log if r.discovered][-10:],
        "choices": list(story.choices),
        "pending_question": story.pending_question,
        "can_revise": bool(story.snapshots),
        "branch": branch_info(story),
        "restorable_versions": [c.version for c in story.checkpoints],
        "direction": {"style": story.direction.style, "pacing": story.direction.pacing},
        "talk_targets": talk_targets(story),
    }


def debug_view(story: Story) -> dict[str, Any]:
    """Everything, for developers only (STORY_DEBUG_VIEW=true)."""
    data = story.model_dump(mode="json", exclude={"snapshots", "checkpoints"})
    data["checkpoint_versions"] = [c.version for c in story.checkpoints]
    data["pacing_report"] = assess(story).render()
    data["can_revise"] = bool(story.snapshots)
    return data


def _calls(metrics) -> list[dict[str, Any]]:
    keys = ("agent", "kind", "model", "route", "duration_ms", "input_tokens", "output_tokens", "attempts",
            "fallback", "cached", "error", "parallel_group", "prompt_chars", "output_chars")
    return [{k: getattr(c, k) for k in keys} for c in metrics.calls] if metrics else []


def _totals(metrics) -> dict[str, Any] | None:
    if metrics is None:
        return None
    ins, outs = metrics.token_totals()
    prompt, answer = metrics.char_totals()
    return {"calls": metrics.call_count, "cache_hits": metrics.cache_hits, "retries": metrics.retries,
            "repairs": metrics.repairs, "input_tokens": ins, "output_tokens": outs, "prompt_chars": prompt,
            "output_chars": answer, "duration_ms": metrics.duration_ms, "strategy": metrics.strategy,
            "commit_status": metrics.commit_status}


def developer_view(story: Story, recent: list[dict[str, Any]] | None = None, *, limit: int = 30) -> dict[str, Any]:
    """Developer mode (STORY_DEBUG_VIEW only): one entry per committed version, newest first, with the
    call chain (agents in order, skipped ones with the reason), latency, tokens, errors, and the state changes
    the version committed (domain events) or the validator rejected (with reasons). `recent` are the turns this
    process logged for the story, failed and cancelled ones included (telemetry.recent_turns).

    Prompts are never stored, so they are not here either."""
    turns = []
    previous_log = 0
    for i, cp in enumerate(story.checkpoints):
        d = story.decisions[cp.decisions_len - 1] if 0 < cp.decisions_len <= len(story.decisions) else None
        first_known = i > 0 or cp.version == 1  # a migrated story's first restore point lumps earlier turns
        events = story.event_log[previous_log:cp.event_log_len] if first_known else []
        previous_log = cp.event_log_len
        if d is None:
            continue
        v = d.validation
        turns.append({
            "version": cp.version, "turn": d.turn, "action": d.action, "mode": d.mode, "target": d.target,
            "request_id": d.request_id, "input": d.user_input, "rationale": d.rationale,
            "policy": d.overridden_by_policy, "timestamp": d.timestamp,
            "trace": [s.model_dump(mode="json") for s in d.trace],
            "notes": list(d.dispatch_notes),
            "calls": _calls(d.metrics),
            "totals": _totals(d.metrics),
            "events": [e.model_dump(mode="json") for e in events],
            "validation": None if v is None else {
                "accepted": v.accepted, "degraded": v.degraded,
                "rejected": [r.model_dump(mode="json") for r in v.rejected],
                "repaired": [r.model_dump(mode="json") for r in v.repaired]},
            "world": None if d.world is None else d.world.model_dump(mode="json"),
            "plot": None if d.plot is None else d.plot.model_dump(mode="json"),
        })
    return {
        "story_id": story.id, "version": story.version, "branch": branch_info(story),
        "direction": story.direction.model_dump(mode="json"),
        "turns": turns[::-1][:limit],
        "recent": list(reversed(recent or [])),
    }


def transcript_export(story: Story) -> dict[str, Any]:
    """The player-safe export: what the player read and knows, nothing more (a subset of player_view)."""
    view = player_view(story)
    keep = ("id", "version", "theme", "status", "created_at", "updated_at", "world", "protagonist", "characters",
            "segments", "events", "world_news", "branch", "direction")
    return {"format": TRANSCRIPT_FORMAT, "format_version": 1, **{k: view[k] for k in keep}}


def save_export(story: Story) -> dict[str, Any]:
    """The complete save (the same JSON the store keeps): secrets and plans included. Developer or owner only."""
    return story.model_dump(mode="json")
