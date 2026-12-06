"""Web interface: a FastAPI backend that streams the agent's work to a single-page UI.

Each story turn is streamed as newline-delimited JSON events
(status / decision / delta / reset / trace / done / error), so the page can show which
agent is working and render prose as it is written. Streamed prose is provisional: a
turn is part of the story only once its "done" event arrives (the turn committed).

Everything sent to the page goes through views.player_view, an allowlist that leaves out
secrets, NPC private knowledge and future plot. The full record is available at
/api/stories/<id>/debug only when STORY_DEBUG_VIEW is on.

Error events carry a code: "conflict" (the story changed elsewhere; reload it),
"cancelled", "model" (the model failed) or "internal".

Branches (stage 5): GET /api/stories/<id>/timeline lists the committed versions (from what the
player already saw), GET /api/stories/<id>/branches lists the saved branches of the story's
lineage, and POST /api/stories/<id>/branches {"version": n, "label": "..."} forks a new branch
from version n (no model call; the parent is not changed). Every branch is a story of its own:
play, load and delete it with the usual endpoints.

Play modes (stage 6): a turn may carry "mode": "reader" (default), "character" with "target" (the
character spoken to) or "director" with "command" (style | pacing | scene | plot). A request that does
not fit its mode is refused with 422 before anything runs. See story_agent/modes.py.

Who sees what (stage 6):
  * player   - /api/stories/<id>, the turn stream, /timeline, /branches, transcript export: player_view only;
  * developer- /debug (full record) and /developer (call chain, latency, tokens, errors, state changes):
               404 unless STORY_DEBUG_VIEW is on; with STORY_DEBUG_TOKEN set they also need X-Debug-Token;
  * save     - /export?kind=save is the complete save file (secrets included), as a download, for import
               (POST /api/stories/import). STORY_SAVE_EXPORT=false turns it off. Imports get a new id, must be
               valid saves whose state matches their event log, and never overwrite a story.
Story ids are checked by the store (letters, digits, "_" and "-"); anything else is a 404, never a path.
"""

from __future__ import annotations

import hmac
import json
import logging
import queue
import threading
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import modes
from ..branching import (
    MAX_IMPORT_BYTES,
    BranchError,
    SaveImportError,
    branch_info,
    create_branch,
    import_save,
    lineage,
    timeline,
)
from ..config import Settings
from ..engine import EngineEvent, HistoryViolation, StoryEngine
from ..llm import LLMClient, LLMError, create_llm
from ..models import Story
from ..storage import StoryConflict, create_storage
from ..telemetry import TurnCancelled, recent_turns
from ..views import debug_view, developer_view, player_view, save_export, transcript_export

log = logging.getLogger("story_agent.web")
STATIC = Path(__file__).parent / "static"
AUDIO_DIR = STATIC / "audio"
AUDIO_EXTENSIONS = (".mp3", ".ogg", ".m4a", ".wav")  # preference order when several exist
MUSIC_BANDS = {"calm": "thinking-calm", "tense": "thinking-tense", "climax": "thinking-climax", "default": "thinking"}


class NewStory(BaseModel):
    theme: str = Field(min_length=1, max_length=2000)


class PlayerTurn(BaseModel):
    input: str = Field(min_length=1, max_length=2000)
    # Optional, for safe retries: a repeated request_id returns the committed result instead of playing again.
    request_id: str = Field(default="", max_length=64, pattern=r"^[A-Za-z0-9_-]*$")
    # Optional: the story version the client last saw. A mismatch is refused with 409.
    expected_version: int | None = None
    # Stage 6: how the input is meant (see story_agent/modes.py).
    mode: Literal["reader", "character", "director"] = "reader"
    target: str = Field(default="", max_length=80)  # character mode: who the player talks with
    command: Literal["", "style", "pacing", "scene", "plot"] = ""  # director mode: what is directed


class NewBranch(BaseModel):
    version: int = Field(ge=1)  # the committed version to branch from (see the timeline)
    label: str = Field(default="", max_length=80)


story_view = player_view  # backwards-compatible name


def audio_manifest(audio_dir: Path) -> dict[str, Any]:
    """List the user's optional sound files so the page only requests files that exist."""
    found: dict[str, str] = {}
    if audio_dir.is_dir():
        files = {p.name.lower(): p.name for p in audio_dir.iterdir() if p.is_file()}
        for stem in ("click", *MUSIC_BANDS.values()):
            for ext in AUDIO_EXTENSIONS:
                if stem + ext in files:
                    found[stem] = f"/audio/{files[stem + ext]}"
                    break
    return {
        "click": found.get("click"),
        "thinking": {band: found.get(stem) for band, stem in MUSIC_BANDS.items()},
    }


def create_app(settings: Settings | None = None, llm: LLMClient | None = None,
               audio_dir: Path | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    audio_dir = Path(audio_dir) if audio_dir else AUDIO_DIR
    audio_dir.mkdir(parents=True, exist_ok=True)
    storage = create_storage(settings)
    engine = StoryEngine(llm or create_llm(settings), settings, storage)
    locks: dict[str, threading.Lock] = {}
    locks_guard = threading.Lock()
    cancels: dict[str, threading.Event] = {}  # story id -> cancel flag of its running turn

    def lock_for(story_id: str) -> threading.Lock:
        with locks_guard:
            return locks.setdefault(story_id, threading.Lock())

    def stream(job: Callable[[Callable[[EngineEvent], None]], dict], release: Callable[[], None] | None = None):
        events: queue.Queue = queue.Queue()

        def worker() -> None:
            try:
                final = job(lambda e: events.put({"type": e.kind, **e.data}))
                events.put({"type": "done", **final})
            except StoryConflict as exc:
                events.put({"type": "error", "code": "conflict", "message": str(exc)})
            except modes.ModeError as exc:
                events.put({"type": "error", "code": "invalid", "message": str(exc)})
            except TurnCancelled:
                events.put({"type": "error", "code": "cancelled", "message": "The turn was cancelled. Nothing changed."})
            except LLMError as exc:
                events.put({"type": "error", "code": "model", "message": str(exc)})
            except HistoryViolation as exc:
                log.error("history guard refused a turn: %s", exc)
                events.put({"type": "error", "code": "internal", "message": "The turn was refused to protect the story."})
            except Exception as exc:  # report, never hang the stream
                log.exception("story turn failed")
                events.put({"type": "error", "code": "internal", "message": f"Unexpected error: {type(exc).__name__}"})
            finally:
                if release:
                    release()
                events.put(None)

        threading.Thread(target=worker, daemon=True).start()

        def body():
            while (item := events.get()) is not None:
                yield json.dumps(item, ensure_ascii=False) + "\n"

        return StreamingResponse(body(), media_type="application/x-ndjson")

    app = FastAPI(title="Immersive Storytelling Agent")
    app.state.lock_for = lock_for  # per-story locks, exposed for tests and diagnostics
    app.mount("/audio", StaticFiles(directory=audio_dir), name="audio")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/config")
    def config() -> dict:
        return {"provider": settings.provider, "model": settings.model_label,
                # Stage 6: what the page may offer. "developer" says only whether the developer view exists.
                "developer": settings.debug_view, "developer_token": bool(settings.debug_view and settings.debug_token),
                "save_export": settings.save_export, "modes": list(modes.MODES),
                "director_commands": list(modes.DIRECTOR_COMMANDS), "pacing": list(modes.PACING_SETTINGS)}

    def require_developer(request: Request) -> None:
        """Developer endpoints: invisible unless STORY_DEBUG_VIEW is on; with a token set, the token is needed."""
        if not settings.debug_view:
            raise HTTPException(404, "Not found")  # do not reveal that the endpoint exists
        if settings.debug_token:
            given = request.headers.get("x-debug-token", "")
            if not hmac.compare_digest(given.encode(), settings.debug_token.encode()):
                raise HTTPException(401, "The developer view needs the X-Debug-Token header.")

    @app.get("/api/audio")
    def audio() -> dict:
        return audio_manifest(audio_dir)

    @app.get("/api/stories")
    def list_stories() -> list[dict]:
        return [s.__dict__ for s in storage.list()]

    @app.get("/api/stories/{story_id}")
    def get_story(story_id: str) -> dict:
        try:
            return player_view(storage.load(story_id))
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, str(exc)) from exc

    def load_or_404(story_id: str) -> Story:
        try:
            return storage.load(story_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/stories/{story_id}/debug")
    def get_story_debug(story_id: str, request: Request) -> dict:
        require_developer(request)
        return debug_view(load_or_404(story_id))

    @app.get("/api/stories/{story_id}/developer")
    def get_story_developer(story_id: str, request: Request) -> dict:
        require_developer(request)
        story = load_or_404(story_id)
        return developer_view(story, recent_turns(story.id))

    @app.get("/api/stories/{story_id}/export")
    def export_story(story_id: str, kind: Literal["transcript", "save"] = Query("transcript")) -> JSONResponse:
        story = load_or_404(story_id)
        if kind == "save" and not settings.save_export:
            raise HTTPException(403, "Exporting save files is turned off on this server (STORY_SAVE_EXPORT).")
        body = save_export(story) if kind == "save" else transcript_export(story)
        name = f"story-{story.id}-v{story.version}-{kind}.json"  # the id is checked by the store: safe in a header
        return JSONResponse(body, headers={"Content-Disposition": f'attachment; filename="{name}"',
                                           "Cache-Control": "no-store"})

    @app.post("/api/stories/import", status_code=201)
    async def import_story(request: Request) -> dict:
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_IMPORT_BYTES:
            raise HTTPException(413, f"The file is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB.")
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > MAX_IMPORT_BYTES:
                raise HTTPException(413, f"The file is larger than {MAX_IMPORT_BYTES // (1024 * 1024)} MB.")
        try:
            story = import_save(bytes(raw))
        except SaveImportError as exc:
            raise HTTPException(422, str(exc)) from exc
        storage.save(story, expected_version=0)
        return {"story": player_view(story)}

    @app.get("/api/stories/{story_id}/timeline")
    def get_timeline(story_id: str) -> dict:
        story = load_or_404(story_id)
        return {"story_id": story.id, "version": story.version, "branch": branch_info(story),
                "timeline": timeline(story)}

    @app.get("/api/stories/{story_id}/branches")
    def get_branches(story_id: str) -> list[dict]:
        return [s.__dict__ for s in lineage(storage, load_or_404(story_id))]

    @app.post("/api/stories/{story_id}/branches", status_code=201)
    def new_branch(story_id: str, body: NewBranch) -> dict:
        story = load_or_404(story_id)
        try:
            branch = create_branch(storage, story, body.version, label=body.label)
        except BranchError as exc:
            raise HTTPException(404, str(exc)) from exc
        return {"story": player_view(branch)}

    @app.post("/api/stories")
    def new_story(body: NewStory):
        def job(on_event):
            story, result = engine.start(body.theme, on_event=on_event)
            return {"result": result.__dict__, "story": player_view(story)}

        return stream(job)

    @app.post("/api/stories/{story_id}/turns")
    def play_turn(story_id: str, body: PlayerTurn):
        lock = lock_for(story_id)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "This story is already taking a turn.")
        # Load only after taking the lock, so the turn always starts from the latest committed version.
        try:
            story = storage.load(story_id)
        except (FileNotFoundError, ValueError) as exc:
            lock.release()
            raise HTTPException(404, str(exc)) from exc
        duplicate = story.find_request(body.request_id) is not None
        if body.expected_version is not None and body.expected_version != story.version and not duplicate:
            lock.release()
            raise HTTPException(409, f"The story is at version {story.version}, not {body.expected_version}. Reload it.")
        if not duplicate and story.status != "concluded":
            try:
                modes.check(story, mode=body.mode, text=body.input, target=body.target, command=body.command)
            except modes.ModeError as exc:
                lock.release()
                raise HTTPException(422, str(exc)) from exc
        cancel = threading.Event()
        cancels[story_id] = cancel

        def job(on_event):
            result = engine.play(story, body.input, on_event=on_event, request_id=body.request_id, cancel=cancel,
                                 mode=body.mode, target=body.target, command=body.command)
            return {"result": result.__dict__, "story": player_view(story)}

        def release() -> None:
            cancels.pop(story_id, None)
            lock.release()

        return stream(job, release=release)

    @app.post("/api/stories/{story_id}/cancel", status_code=202)
    def cancel_turn(story_id: str) -> dict:
        cancel = cancels.get(story_id)
        if cancel is None:
            raise HTTPException(409, "No turn is running for this story.")
        cancel.set()
        return {"cancelling": True}

    @app.delete("/api/stories/{story_id}", status_code=204)
    def delete_story(story_id: str) -> None:
        lock = lock_for(story_id)
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "This story is taking a turn. Try again when it finishes.")
        try:
            storage.delete(story_id)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(404, str(exc)) from exc
        finally:
            lock.release()
            with locks_guard:
                locks.pop(story_id, None)

    return app


def main() -> None:
    import argparse
    import os

    import uvicorn

    parser = argparse.ArgumentParser(description="Immersive storytelling agent (web UI).")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--provider", choices=["anthropic", "openai", "mock"], help="override LLM_PROVIDER")
    parser.add_argument("--open", action="store_true", help="open the page in the default browser")
    args = parser.parse_args()
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    settings = Settings.from_env()
    print(f"Model: {settings.provider} / {settings.model_label}")
    for note in settings.diagnostics():
        print(f"! {note}")
    if settings.debug_view and not settings.debug_token and args.host not in ("127.0.0.1", "localhost", "::1"):
        print("! The developer view is on and the server listens beyond this computer without STORY_DEBUG_TOKEN: "
              "anyone who can reach it can read every story's secrets.")
    url = f"http://{args.host}:{args.port}"
    print(f"Open {url} in your browser. Press Ctrl+C to stop.")
    if args.open:
        import webbrowser

        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    uvicorn.run(create_app(settings), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
