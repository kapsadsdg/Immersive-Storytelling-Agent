"""Shared pieces of the media plugin: settings, errors, safe names and atomic file writes.

Nothing here touches a story's save: media live in their own folder (STORY_MEDIA_DIR), one sub-folder per
branch (branching.asset_namespace), and a media failure never changes a story, a branch or a save.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import DEFAULT_ENV_FILE, PROJECT_ROOT, load_env_file

# Names that become file or folder names: letters of any script, digits, "_" and "-". Never a separator,
# a dot or a drive letter, so a name can never leave the folder it is joined to.
SAFE_NAME = re.compile(r"^[\w-]{1,96}$")
JOB_ID = re.compile(r"^job_[0-9a-f]{12}$")


class MediaError(RuntimeError):
    """A media step cannot run. Messages name ids, paths and settings only, never story text."""


class MediaGateError(MediaError):
    """Something that is off by default was asked for: a real render, a real provider or an upload."""


class MissingAssetsError(MediaError):
    """The prepared assets do not cover what a scene needs. Blender never invents models, rigs or actions."""

    def __init__(self, missing: list[str], what: str = "The Blender scene template"):
        self.missing = list(missing)
        super().__init__(f"{what} lacks {len(self.missing)} asset(s): " + "; ".join(self.missing))


class ToolNotFoundError(MediaError):
    """A configured program (Blender, FFmpeg) is not where the settings say."""


class ProcessError(MediaError):
    """An external program failed or ran out of time."""


def safe_name(value: str, what: str = "name") -> str:
    if not isinstance(value, str) or not SAFE_NAME.match(value):
        raise MediaError(f"Invalid {what}: {value!r} (letters, digits, '_' and '-' only).")
    return value


def check_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not JOB_ID.match(job_id):
        raise MediaError(f"Invalid media job id: {job_id!r}")
    return job_id


def namespace_path(root: Path, namespace: str) -> Path:
    """The folder of one branch's media: root/<lineage>/<branch>/<story id>, every part checked."""
    parts = namespace.split("/")
    if len(parts) != 3:
        raise MediaError(f"Invalid media namespace: {namespace!r}")
    for part in parts:
        safe_name(part, "media namespace part")
    return root.joinpath(*parts)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write a whole file or nothing: a cancelled or failed step never leaves half a file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json_atomic(path: Path, data: Any) -> None:
    write_bytes_atomic(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, "").strip() or default


def _env_bool(name: str, default: bool = False) -> bool:
    value = _env(name)
    return default if not value else value.lower() in {"1", "true", "yes", "on"}


def _env_number(name: str, default: float, low: float, high: float) -> float:
    value = _env(name)
    if not value:
        return default
    try:
        number = float(value)
    except ValueError:
        raise ValueError(f"{name} must be a number (got {value!r})") from None
    return min(max(number, low), high)


@dataclass(frozen=True)
class MediaSettings:
    """Settings of the media plugin. Everything that costs money, leaves the machine or runs a large program is
    off unless the owner turns it on."""

    media_dir: Path = PROJECT_ROOT / "media"
    real: bool = False  # STORY_MEDIA_REAL: allow Blender, FFmpeg and non-mock providers to run at all
    allow_upload: bool = False  # STORY_MEDIA_ALLOW_UPLOAD: allow providers that send story text off this machine
    image_provider: str = "mock"
    speech_provider: str = "mock"
    sound_provider: str = "mock"
    blender_path: str = ""  # STORY_BLENDER_PATH, e.g. C:\\Program Files\\Blender Foundation\\Blender 4.2\\blender.exe
    blender_template: str = ""  # STORY_BLENDER_TEMPLATE: the JSON that describes a prepared .blend scene
    ffmpeg_path: str = ""  # STORY_FFMPEG_PATH; "" = look for ffmpeg on PATH (real runs only)
    timeout_s: float = 600.0  # per external program run
    max_scenes: int = 10  # per job
    max_scene_seconds: float = 300.0  # a long scene of about 600 words
    image_width: int = 320
    image_height: int = 180
    sample_rate: int = 8000  # mock audio; small files
    fps: int = 24

    @classmethod
    def from_env(cls, env_file: str | os.PathLike | None = None) -> "MediaSettings":
        load_env_file(Path(env_file) if env_file else DEFAULT_ENV_FILE)
        media_dir = Path(_env("STORY_MEDIA_DIR", "media"))
        if not media_dir.is_absolute():
            media_dir = PROJECT_ROOT / media_dir
        return cls(
            media_dir=media_dir,
            real=_env_bool("STORY_MEDIA_REAL"),
            allow_upload=_env_bool("STORY_MEDIA_ALLOW_UPLOAD"),
            image_provider=_env("STORY_IMAGE_PROVIDER", "mock").lower(),
            speech_provider=_env("STORY_TTS_PROVIDER", "mock").lower(),
            sound_provider=_env("STORY_SOUND_PROVIDER", "mock").lower(),
            blender_path=_env("STORY_BLENDER_PATH"),
            blender_template=_env("STORY_BLENDER_TEMPLATE"),
            ffmpeg_path=_env("STORY_FFMPEG_PATH"),
            timeout_s=_env_number("STORY_MEDIA_TIMEOUT", 600.0, 5.0, 6 * 3600.0),
            max_scenes=int(_env_number("STORY_MEDIA_MAX_SCENES", 10, 1, 200)),
            max_scene_seconds=_env_number("STORY_MEDIA_MAX_SCENE_SECONDS", 300.0, 5.0, 3600.0),
        )
