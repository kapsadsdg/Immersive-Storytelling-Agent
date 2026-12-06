"""Composing a scene's video with FFmpeg: pictures, voice, music, sound and subtitles (roadmap 7.6).

This module prepares everything FFmpeg needs as files: the subtitles (.srt), the narration track (the scene's
speech clips placed at their cue times, standard library only) and, for still pictures, an ffconcat list with
each shot's duration. The FFmpeg command is a list of arguments built from settings, numbers and file paths
in the job folder; story text never appears in it (it is in the .srt file). The filter graph is made of fixed
filter names and numbers only.

`execute()` runs FFmpeg only when STORY_MEDIA_REAL=true and the caller asks for a real run; otherwise the
plan is the result (dry run).
"""

from __future__ import annotations

import io
import re
import shutil
import wave
from array import array
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from .common import MediaError, MediaSettings, ProcessError, ToolNotFoundError, write_bytes_atomic
from .runner import run_process
from .storyboard import SceneSpec, SoundCue, SubtitleCue

AUDIO_RATE = 44100
_LIST_NAME = re.compile(r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_.-]+)*$")


def srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rest = divmod(ms, 3_600_000)
    m, rest = divmod(rest, 60_000)
    s, ms = divmod(rest, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt_text(cues: list[SubtitleCue]) -> str:
    blocks = []
    for n, cue in enumerate(cues, 1):
        text = cue.text.replace("\r", " ").replace("\n", " ").strip()
        blocks.append(f"{n}\n{srt_time(cue.start)} --> {srt_time(cue.end)}\n{text}\n")
    return "\n".join(blocks)


def write_srt(cues: list[SubtitleCue], path: Path) -> None:
    write_bytes_atomic(path, srt_text(cues).encode("utf-8"))


def place_clips(clips: list[tuple[float, Path]], total: float, out: Path) -> float:
    """One mono 16-bit track of `total` seconds with each clip starting at its time (later clips win where
    they overlap; nothing runs past the end). All clips must share one format. Returns the track's length."""
    rate = None
    buffer = array("h")
    for start, path in clips:
        with wave.open(str(path), "rb") as w:
            fmt = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            if fmt[0] != 1 or fmt[1] != 2:
                raise MediaError(f"{path.name}: speech clips must be mono 16-bit WAV (got {fmt[0]} channel(s), "
                                 f"{fmt[1] * 8}-bit).")
            if rate is None:
                rate = fmt[2]
                buffer = array("h", bytes(2 * int(round(total * rate))))
            elif fmt[2] != rate:
                raise MediaError(f"{path.name}: all speech clips of a scene must share one sample rate "
                                 f"({rate} Hz, got {fmt[2]} Hz).")
            samples = array("h")
            samples.frombytes(w.readframes(w.getnframes()))
        at = int(round(start * rate))
        room = max(0, len(buffer) - at)
        buffer[at:at + min(room, len(samples))] = samples[:room]
    if rate is None:
        rate = 8000
        buffer = array("h", bytes(2 * int(round(total * rate))))
    data = io.BytesIO()
    with wave.open(data, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(buffer.tobytes())
    write_bytes_atomic(out, data.getvalue())
    return len(buffer) / rate


def write_ffconcat(stills: list[tuple[str, float]], path: Path) -> None:
    """An ffconcat list of pictures (paths relative to the list's folder) with each one's duration."""
    if not stills:
        raise MediaError("A slideshow needs at least one picture.")
    lines = ["ffconcat version 1.0"]
    for name, duration in stills:
        if not _LIST_NAME.match(name) or ".." in name.split("/"):
            raise MediaError(f"Unsafe file name for the picture list: {name!r}")
        lines += [f"file {name}", f"duration {duration:.3f}"]
    lines.append(f"file {stills[-1][0]}")  # the concat demuxer applies the last duration only to a repeated file
    write_bytes_atomic(path, ("\n".join(lines) + "\n").encode("utf-8"))


class ComposePlan(BaseModel):
    scene_id: str
    mode: Literal["stills", "frames"]
    inputs: list[str]  # every file FFmpeg reads, in input order
    output: str
    duration: float
    filter_graph: str
    command: list[str]


class VideoComposer:
    def __init__(self, settings: MediaSettings):
        self.settings = settings

    def plan(self, scene: SceneSpec, *, work_dir: Path, mode: Literal["stills", "frames"], video_input: Path,
             narration: Path, beds: list[tuple[SoundCue, Path]], effects: list[tuple[SoundCue, Path]],
             subtitles: Path, output: Path, fps: int | None = None, width: int = 1280, height: int = 720,
             ) -> ComposePlan:
        """The FFmpeg command for one scene. `video_input` is an ffconcat list (stills) or a frame folder
        (frames, frame_0001.png ...). Beds (music, ambience) start at 0; effects at their cue times."""
        fps = fps or self.settings.fps
        width, height = width - width % 2, height - height % 2
        duration = min(scene.duration, self.settings.max_scene_seconds)
        cmd = [self.settings.ffmpeg_path or "ffmpeg", "-hide_banner", "-nostdin", "-y", "-loglevel", "error"]
        if mode == "stills":
            cmd += ["-f", "concat", "-i", str(video_input)]
        else:
            cmd += ["-framerate", str(fps), "-start_number", "1", "-i", str(video_input / "frame_%04d.png")]
        inputs = [str(video_input), str(narration)]
        cmd += ["-i", str(narration)]
        parts = [f"[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
                 f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},format=yuv420p[vout]",
                 f"[1:a]aresample={AUDIO_RATE}[a0]"]
        labels = ["[a0]"]
        index = 2
        for cue, path in beds + effects:
            cmd += ["-i", str(path)]
            inputs.append(str(path))
            delay = int(round(cue.start * 1000))
            chain = f"[{index}:a]aresample={AUDIO_RATE}"
            if delay > 0:
                chain += f",adelay={delay}:all=1"
            chain += f",volume={cue.volume:.3f}[a{len(labels)}]"
            parts.append(chain)
            labels.append(f"[a{len(labels)}]")
            index += 1
        cmd += ["-i", str(subtitles)]
        inputs.append(str(subtitles))
        n = len(labels)
        parts.append(f"{''.join(labels)}amix=inputs={n}:duration=first:dropout_transition=0,volume={n}[aout]")
        graph = ";".join(parts)
        cmd += ["-filter_complex", graph, "-map", "[vout]", "-map", "[aout]", "-map", f"{index}:s",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac", "-b:a", "128k",
                "-c:s", "mov_text", "-t", f"{duration:.3f}", "-threads", "2", "-movflags", "+faststart",
                str(output)]
        return ComposePlan(scene_id=scene.scene_id, mode=mode, inputs=inputs, output=str(output),
                           duration=duration, filter_graph=graph, command=cmd)

    def execute(self, plan: ComposePlan, *, real: bool, log_path: Path) -> str:
        """"planned" for a dry run; "done" after FFmpeg wrote the video."""
        if not (real and self.settings.real):
            return "planned"
        found = self.settings.ffmpeg_path or shutil.which("ffmpeg") or ""
        if not found or not Path(found).is_file():
            raise ToolNotFoundError(f"FFmpeg was not found at {self.settings.ffmpeg_path or '(PATH)'}: set "
                                    "STORY_FFMPEG_PATH to the full path of ffmpeg (ffmpeg.exe on Windows).")
        missing = [p for p in plan.inputs if not Path(p).exists()]
        if plan.mode == "frames" and not list(Path(plan.inputs[0]).glob("frame_*.png")):
            missing.append(str(Path(plan.inputs[0]) / "frame_*.png"))
        if missing:
            raise MediaError("FFmpeg inputs are missing: " + "; ".join(missing))
        output = Path(plan.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result = run_process([found] + plan.command[1:], cwd=Path(plan.inputs[0]).parent,
                             timeout=self.settings.timeout_s, log_path=log_path)
        if result.timed_out:
            raise ProcessError(f"FFmpeg ran out of time after {self.settings.timeout_s:.0f} s (log: {result.log}).")
        if result.returncode != 0 or not output.is_file() or output.stat().st_size == 0:
            raise ProcessError(f"FFmpeg exited with code {result.returncode} (log: {result.log}).")
        return "done"
