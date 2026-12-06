"""Replaceable media providers: images, speech (TTS), sound effects, ambience and music (roadmap 7.3).

A provider is any object with the methods of the protocols below. The built-in providers are mocks that make
small placeholder files on this machine with the standard library only (PNG via zlib, WAV via wave): the same
request always gives the same bytes. Real services are registered with `register()` and used only when the
owner turns them on (STORY_MEDIA_REAL=true and the provider named in the settings); a provider that sends story
text off this machine (`local = False`) also needs STORY_MEDIA_ALLOW_UPLOAD=true.
"""

from __future__ import annotations

import io
import math
import random
import struct
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .common import MediaError, MediaGateError, MediaSettings, sha256_bytes, write_bytes_atomic

MAX_IMAGE_SIDE = 1920
MAX_AUDIO_SECONDS = 600.0


@dataclass(frozen=True)
class ImageRequest:
    key: str  # what the picture is for (a shot or asset id); the mock derives its colours from it
    prompt: str  # public description only: location, framing, who is on screen, the action
    width: int = 320
    height: int = 180


@dataclass(frozen=True)
class SpeechRequest:
    key: str
    text: str
    voice_id: str
    voice_params: dict[str, str] = field(default_factory=dict)
    duration: float = 0.0  # seconds the line must fit in (0 = the provider decides)


@dataclass(frozen=True)
class SoundRequest:
    kind: str  # music | ambience | sfx
    cue: str  # an asset id of the manifest, e.g. music_tense, amb_sea, sfx_bell
    duration: float


@dataclass(frozen=True)
class ProducedFile:
    path: Path
    media_type: str
    provider: str
    bytes: int
    sha256: str
    duration: float | None = None


class ImageProvider(Protocol):
    name: str
    local: bool  # True: never sends anything off this machine

    def generate(self, request: ImageRequest, out: Path) -> ProducedFile: ...


class SpeechProvider(Protocol):
    name: str
    local: bool

    def synthesize(self, request: SpeechRequest, out: Path) -> ProducedFile: ...


class SoundProvider(Protocol):
    name: str
    local: bool

    def render(self, request: SoundRequest, out: Path) -> ProducedFile: ...


# --------------------------------------------------------------------------- file formats (standard library)


def png_bytes(width: int, height: int, rows: list[bytes]) -> bytes:
    """An 8-bit RGB PNG from raw rows (3 bytes per pixel)."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + row for row in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def wav_bytes(samples: list[int], rate: int) -> bytes:
    """A mono 16-bit PCM WAV."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def _produced(path: Path, data: bytes, media_type: str, provider: str, duration: float | None = None) -> ProducedFile:
    write_bytes_atomic(path, data)
    return ProducedFile(path=path, media_type=media_type, provider=provider, bytes=len(data),
                        sha256=sha256_bytes(data), duration=duration)


def _seed(text: str) -> int:
    return int(sha256_bytes(text.encode("utf-8"))[:12], 16)


def _clip(value: float) -> int:
    return max(-32767, min(32767, int(value)))


# --------------------------------------------------------------------------- mock providers


class MockImageProvider:
    """Flat placeholder frames: a background colour and a band derived from the request key."""

    name = "mock"
    local = True

    def __init__(self, settings: MediaSettings | None = None):
        self.settings = settings or MediaSettings()
        self.calls = 0

    def generate(self, request: ImageRequest, out: Path) -> ProducedFile:
        self.calls += 1
        w = max(16, min(MAX_IMAGE_SIDE, request.width or self.settings.image_width))
        h = max(16, min(MAX_IMAGE_SIDE, request.height or self.settings.image_height))
        rng = random.Random(_seed(request.key))
        bg = bytes(rng.randrange(30, 140) for _ in range(3))
        band = bytes(rng.randrange(150, 255) for _ in range(3))
        top, bottom = int(h * 0.62), int(h * 0.70)
        plain, striped = bg * w, band * w
        rows = [striped if top <= y < bottom else plain for y in range(h)]
        return _produced(out, png_bytes(w, h, rows), "image/png", self.name)


class MockSpeechProvider:
    """A soft beep per word at the voice's pitch: placeholder speech that fits the requested time."""

    name = "mock"
    local = True

    def __init__(self, settings: MediaSettings | None = None):
        self.settings = settings or MediaSettings()
        self.calls = 0

    def synthesize(self, request: SpeechRequest, out: Path) -> ProducedFile:
        self.calls += 1
        rate = self.settings.sample_rate
        words = max(1, len(request.text.split()))
        seconds = request.duration if request.duration > 0 else words / 2.5
        seconds = min(MAX_AUDIO_SECONDS, max(0.2, seconds))
        n = int(rate * seconds)
        pitch = float(request.voice_params.get("pitch_hz", "150") or 150)
        per_word = max(1, n // words)
        samples = []
        for i in range(n):
            pos = (i % per_word) / per_word
            envelope = math.sin(math.pi * min(1.0, pos / 0.8)) if pos < 0.8 else 0.0
            samples.append(_clip(6000 * envelope * math.sin(2 * math.pi * pitch * i / rate)))
        return _produced(out, wav_bytes(samples, rate), "audio/wav", self.name, n / rate)


class MockSoundProvider:
    """Music beds (a quiet chord per mood), ambience (soft noise) and effects (a short burst)."""

    name = "mock"
    local = True
    CHORDS = {"calm": (220.0, 277.2, 329.6), "tense": (196.0, 233.1, 293.7), "climax": (164.8, 196.0, 246.9)}

    def __init__(self, settings: MediaSettings | None = None):
        self.settings = settings or MediaSettings()
        self.calls = 0

    def render(self, request: SoundRequest, out: Path) -> ProducedFile:
        self.calls += 1
        rate = self.settings.sample_rate
        seconds = min(MAX_AUDIO_SECONDS, max(0.2, request.duration))
        n = int(rate * seconds)
        rng = random.Random(_seed(request.cue))
        if request.kind == "music":
            chord = self.CHORDS.get(request.cue.removeprefix("music_"), self.CHORDS["calm"])
            samples = [_clip(2500 * sum(math.sin(2 * math.pi * f * i / rate) for f in chord) / 3) for i in range(n)]
        elif request.kind == "ambience":
            level, samples = 0.0, []
            for _ in range(n):
                level = 0.97 * level + 0.03 * rng.uniform(-1, 1)
                samples.append(_clip(20000 * level))
        elif request.kind == "sfx":
            samples = [_clip(9000 * rng.uniform(-1, 1) * math.exp(-6 * i / n)) for i in range(n)]
        else:
            raise MediaError(f"Unknown sound kind {request.kind!r} (music, ambience or sfx).")
        return _produced(out, wav_bytes(samples, rate), "audio/wav", self.name, n / rate)


# --------------------------------------------------------------------------- registry and gates

_REGISTRY: dict[tuple[str, str], Callable[[MediaSettings], Any]] = {
    ("image", "mock"): MockImageProvider,
    ("speech", "mock"): MockSpeechProvider,
    ("sound", "mock"): MockSoundProvider,
}


def register(kind: str, name: str, factory: Callable[[MediaSettings], Any]) -> None:
    """Make a provider available by name (kind: image, speech or sound). It still runs only when enabled."""
    if kind not in ("image", "speech", "sound"):
        raise MediaError(f"Unknown provider kind {kind!r} (image, speech or sound).")
    _REGISTRY[(kind, name.lower())] = factory


def get_provider(kind: str, settings: MediaSettings, name: str | None = None) -> Any:
    """The provider of a kind named in the settings, after the gates: anything but a mock needs
    STORY_MEDIA_REAL=true, and a provider that is not local also needs STORY_MEDIA_ALLOW_UPLOAD=true."""
    name = (name or {"image": settings.image_provider, "speech": settings.speech_provider,
                     "sound": settings.sound_provider}.get(kind, "")).lower()
    factory = _REGISTRY.get((kind, name))
    if factory is None:
        known = ", ".join(sorted(n for k, n in _REGISTRY if k == kind)) or "none"
        raise MediaError(f"No {kind} provider named {name!r} (available: {known}).")
    if name != "mock" and not settings.real:
        raise MediaGateError(f"The {kind} provider {name!r} is a real service: set STORY_MEDIA_REAL=true to use it.")
    provider = factory(settings)
    if not getattr(provider, "local", False) and not settings.allow_upload:
        raise MediaGateError(f"The {kind} provider {name!r} sends story text off this machine: set "
                             "STORY_MEDIA_ALLOW_UPLOAD=true to allow it.")
    return provider
