"""Resumable media jobs: start, run, cancel, retry (roadmap 7.7, 7.8).

A job turns committed scenes into media in fixed steps:

    storyboard -> assets -> images -> voice -> sound -> subtitles -> render -> compose

`start()` freezes the input: it builds and validates the storyboard of the chosen scenes at the chosen version
and writes it into the job folder, so a retry days later uses exactly the same scenes even if the story moved
on, was retconned or was branched. The job record (job.json) keeps the status, the input version and scene
ids, each step's outputs and a short error (error type and a message made of ids and paths; never story text).

Every file is written whole (atomic replace) and a step skips files that already exist, so a failed or
cancelled job resumes where it stopped. Cancelling is checked between files. A media job never writes a
story, a branch or a save: it only reads the story it was started from and writes into
STORY_MEDIA_DIR/<lineage>/<branch>/<story>/.

Dry run (the default): local mock providers make placeholder pictures and sound; the render and compose steps
write their Blender and FFmpeg plans and stop ("planned"). A real run (`real=True`) needs STORY_MEDIA_REAL=true.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from ..models import Story, utc_now
from .assets import fill_placeholders, load_manifest, manifest_path, save_manifest, update_manifest, voice_pitch
from .blender_renderer import BlenderRenderer, load_template
from .common import (MediaError, MediaGateError, MediaSettings, check_job_id, namespace_path, write_bytes_atomic,
                     write_json_atomic)
from .providers import ImageRequest, SoundRequest, SpeechRequest, get_provider
from .storyboard import SceneSpec, ShotSpec, Storyboard, StoryboardGenerator, validate_storyboard
from .video_composer import VideoComposer, place_clips, write_ffconcat, write_srt

JOB_FORMAT = "immersive-storyteller-media-job"
STEPS = ("storyboard", "assets", "images", "voice", "sound", "subtitles", "render", "compose")
FINISHED_STEP = ("done", "planned", "skipped")

JobStatus = Literal["pending", "running", "succeeded", "failed", "cancelled"]
StepStatus = Literal["pending", "running", "done", "planned", "skipped", "failed", "cancelled"]


class JobStep(BaseModel):
    name: str
    status: StepStatus = "pending"
    outputs: list[str] = Field(default_factory=list)  # relative to the branch's media folder
    note: str = ""
    error: str = ""
    started_at: str = ""
    finished_at: str = ""


class MediaJob(BaseModel):
    format: Literal["immersive-storyteller-media-job"] = JOB_FORMAT
    format_version: Literal[1] = 1
    job_id: str
    story_id: str
    branch_id: str
    lineage_id: str
    namespace: str
    story_version: int  # the committed version the scenes were taken from
    scene_ids: list[str]
    scene_indices: list[int]
    video: Literal["stills", "blender"] = "stills"
    real: bool = False  # run Blender, FFmpeg and real providers (needs STORY_MEDIA_REAL=true)
    status: JobStatus = "pending"
    steps: list[JobStep]
    attempts: int = 0
    error: str = ""
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    def step(self, name: str) -> JobStep:
        return next(s for s in self.steps if s.name == name)

    @property
    def outputs(self) -> list[str]:
        return [o for s in self.steps for o in s.outputs]


class JobCancelled(Exception):
    """Raised inside a step when the job was asked to stop."""


def safe_error(exc: BaseException) -> str:
    """What a job record may keep of an error: our own messages (ids, paths, settings), or only the type."""
    if isinstance(exc, MediaError):
        return f"{type(exc).__name__}: {exc}"[:1000]
    return f"{type(exc).__name__} (details not recorded: they may contain story text)"


def _age_seconds(stamp: str) -> float:
    try:
        then = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return float("inf")
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - then).total_seconds()


class JobStore:
    """Job records under STORY_MEDIA_DIR/<namespace>/jobs/<job id>/job.json."""

    def __init__(self, media_dir: Path):
        self.media_dir = Path(media_dir)

    def folder(self, job: MediaJob) -> Path:
        """The branch's media folder: job outputs are relative to it."""
        return namespace_path(self.media_dir, job.namespace)

    def job_dir(self, job: MediaJob) -> Path:
        return self.folder(job) / "jobs" / check_job_id(job.job_id)

    def save(self, job: MediaJob) -> None:
        job.updated_at = utc_now()
        write_json_atomic(self.job_dir(job) / "job.json", job.model_dump(mode="json"))

    def find(self, job_id: str) -> Path:
        check_job_id(job_id)
        found = list(self.media_dir.glob(f"*/*/*/jobs/{job_id}/job.json"))
        if len(found) != 1:
            raise MediaError(f"No media job {job_id} in {self.media_dir}.")
        return found[0]

    def load(self, job_id: str) -> MediaJob:
        path = self.find(job_id)
        try:
            return MediaJob.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except (ValueError, TypeError) as exc:
            raise MediaError(f"The record of media job {job_id} is not valid ({type(exc).__name__}).") from None

    def list(self, namespace: str | None = None) -> list[MediaJob]:
        pattern = f"{namespace}/jobs/*/job.json" if namespace else "*/*/*/jobs/*/job.json"
        if namespace:
            namespace_path(self.media_dir, namespace)  # checks the parts
        jobs = []
        for path in self.media_dir.glob(pattern):
            try:
                jobs.append(MediaJob.model_validate(json.loads(path.read_text(encoding="utf-8"))))
            except (ValueError, TypeError):
                continue
        return sorted(jobs, key=lambda j: (j.created_at, j.job_id))


class MediaPipeline:
    """Starts, runs, cancels and retries media jobs. Providers default to the ones named in the settings."""

    def __init__(self, settings: MediaSettings, *, images: Any = None, speech: Any = None, sound: Any = None,
                 renderer: BlenderRenderer | None = None, composer: VideoComposer | None = None):
        self.settings = settings
        self._providers = {"image": images, "speech": speech, "sound": sound}
        self.renderer = renderer or BlenderRenderer(settings)
        self.composer = composer or VideoComposer(settings)
        self.store = JobStore(settings.media_dir)
        self._local_cancel: dict[str, threading.Event] = {}
        self._beat = 0.0

    def provider(self, kind: str) -> Any:
        if self._providers.get(kind) is None:
            self._providers[kind] = get_provider(kind, self.settings)
        return self._providers[kind]

    # ------------------------------------------------------------------ public API

    def start(self, story: Story, *, scenes: list[int] | None = None, version: int | None = None,
              video: Literal["stills", "blender"] = "stills", real: bool = False) -> MediaJob:
        """Create a job for committed scenes (1-based positions; default: the newest scene of the version) and
        freeze its input.
        Nothing runs yet; the story is only read."""
        if real and not self.settings.real:
            raise MediaGateError("A real run executes Blender, FFmpeg or paid providers: set STORY_MEDIA_REAL=true "
                                 "first (and check the assets and the budget).")
        if video not in ("stills", "blender"):
            raise MediaError(f"Unknown video mode {video!r} (stills or blender).")
        board = StoryboardGenerator(story).build(version=version, scenes=scenes)
        if not scenes:  # default: the newest scene of that version
            board.scenes = board.scenes[-1:]
        if len(board.scenes) > self.settings.max_scenes:
            raise MediaError(f"A job takes at most {self.settings.max_scenes} scenes (STORY_MEDIA_MAX_SCENES); "
                             f"{len(board.scenes)} were chosen.")
        long = [s.scene_id for s in board.scenes if s.duration > self.settings.max_scene_seconds]
        if long:
            raise MediaError(f"Scene {long[0]} is longer than {self.settings.max_scene_seconds:.0f} s "
                             "(STORY_MEDIA_MAX_SCENE_SECONDS).")
        problems = validate_storyboard(board.model_dump(mode="json"))
        if problems:
            raise MediaError("The storyboard failed its schema check: " + "; ".join(problems[:3]))
        job = MediaJob(job_id=f"job_{uuid4().hex[:12]}", story_id=story.id, branch_id=story.branch_id,
                       lineage_id=story.lineage_id or story.id, namespace=board.namespace,
                       story_version=board.story_version, scene_ids=[s.scene_id for s in board.scenes],
                       scene_indices=[s.segment_index for s in board.scenes], video=video, real=real,
                       steps=[JobStep(name=n) for n in STEPS])
        folder = self.store.folder(job)
        path = manifest_path(self.settings.media_dir, board.namespace)
        save_manifest(path, update_manifest(story, load_manifest(path), board))
        jdir = self.store.job_dir(job)
        write_json_atomic(jdir / "storyboard.json", board.model_dump(mode="json"))
        first = job.step("storyboard")
        first.status, first.started_at, first.finished_at = "done", utc_now(), utc_now()
        first.outputs = [self._rel(folder, jdir / "storyboard.json"), self._rel(folder, path)]
        self.store.save(job)
        return job

    def run(self, job: MediaJob | str) -> MediaJob:
        """Run the job's unfinished steps in order. Returns the job; a failure is recorded, not raised."""
        job = self.store.load(job) if isinstance(job, str) else job
        if job.status == "succeeded":
            return job
        if job.status == "running" and not self.is_stale(job):
            raise MediaError(f"Media job {job.job_id} is already running.")
        if job.status in ("failed", "cancelled"):
            raise MediaError(f"Media job {job.job_id} is {job.status}: retry it to continue.")
        if job.real and not self.settings.real:
            raise MediaGateError("This job was started as a real run: set STORY_MEDIA_REAL=true to run it.")
        jdir = self.store.job_dir(job)
        board = Storyboard.model_validate(json.loads((jdir / "storyboard.json").read_text(encoding="utf-8")))
        job.status, job.error = "running", ""
        job.attempts += 1
        self.store.save(job)
        step = None
        try:
            for step in job.steps:
                if step.status in FINISHED_STEP:
                    continue
                self._check(job)
                step.status, step.error, step.started_at = "running", "", utc_now()
                self.store.save(job)
                outputs, status, note = getattr(self, f"_step_{step.name}")(job, board, jdir)
                step.outputs, step.status, step.note, step.finished_at = outputs, status, note, utc_now()
                self.store.save(job)
        except (JobCancelled, KeyboardInterrupt) as exc:
            if step is not None and step.status == "running":
                step.status, step.finished_at = "cancelled", utc_now()
            job.status = "cancelled"
            self.store.save(job)
            if isinstance(exc, KeyboardInterrupt):
                raise
            return job
        except Exception as exc:  # noqa: BLE001 - recorded in the job; the story is never touched
            if step is not None:
                step.status, step.error, step.finished_at = "failed", safe_error(exc), utc_now()
            job.status, job.error = "failed", f"{step.name if step else 'start'}: {safe_error(exc)}"
            self.store.save(job)
            return job
        job.status = "succeeded"
        self.store.save(job)
        return job

    def cancel(self, job_id: str) -> MediaJob:
        """Ask a job to stop. A pending job is cancelled at once; a running one stops before its next file."""
        job = self.store.load(job_id)
        if job.status in ("succeeded", "failed", "cancelled"):
            return job
        write_bytes_atomic(self.store.job_dir(job) / "cancel.request", b"cancel\n")
        self._local_cancel.setdefault(job_id, threading.Event()).set()
        if job.status == "pending" or self.is_stale(job):
            job.status = "cancelled"
            self.store.save(job)
        return job

    def retry(self, job_id: str) -> MediaJob:
        """Continue a failed or cancelled job from the step that did not finish; finished files are kept."""
        job = self.store.load(job_id)
        if job.status == "succeeded":
            return job
        if job.status == "running" and not self.is_stale(job):
            raise MediaError(f"Media job {job.job_id} is still running; cancel it first.")
        for step in job.steps:
            if step.status not in FINISHED_STEP:
                step.status, step.error = "pending", ""
        job.status, job.error = "pending", ""
        (self.store.job_dir(job) / "cancel.request").unlink(missing_ok=True)
        self._local_cancel.pop(job_id, None)
        self.store.save(job)
        return self.run(job)

    def is_stale(self, job: MediaJob) -> bool:
        """A "running" job whose process stopped without saying so (no heartbeat for a long time)."""
        return job.status == "running" and _age_seconds(job.updated_at) > self.settings.timeout_s + 120

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _rel(folder: Path, path: Path) -> str:
        return path.relative_to(folder).as_posix()

    def _check(self, job: MediaJob) -> None:
        """Stop if asked to; otherwise keep the heartbeat fresh."""
        event = self._local_cancel.get(job.job_id)
        if (event is not None and event.is_set()) or (self.store.job_dir(job) / "cancel.request").exists():
            raise JobCancelled()
        if time.monotonic() - self._beat > 2.0:
            self._beat = time.monotonic()
            self.store.save(job)

    def _voices(self, job: MediaJob) -> dict[str, dict[str, str]]:
        manifest = load_manifest(manifest_path(self.settings.media_dir, job.namespace))
        return {a.asset_id: a.params for a in manifest.assets if a.kind == "voice"} if manifest else {}

    @staticmethod
    def _shot_prompt(scene: SceneSpec, shot: ShotSpec) -> str:
        names = {c.id: c.name for c in scene.characters}
        people = ", ".join(names.get(c, c) for c in shot.character_ids if c != "protagonist") or "no one else"
        return (f"{shot.camera.framing.replace('_', ' ')} shot, {shot.camera.angle} angle, at "
                f"{scene.location or 'an unknown place'}; {scene.lighting.preset} light, {scene.mood} mood; "
                f"on screen: {people}; action: {shot.action[:300]}")

    # ------------------------------------------------------------------ steps: (outputs, status, note)

    def _step_storyboard(self, job, board, jdir):  # done by start(); here only if its file was lost
        raise MediaError(f"The storyboard of job {job.job_id} is missing; start a new job.")

    def _step_assets(self, job: MediaJob, board: Storyboard, jdir: Path):
        folder = self.store.folder(job)
        path = manifest_path(self.settings.media_dir, job.namespace)
        manifest = load_manifest(path)
        if manifest is None:
            raise MediaError(f"No asset manifest at {path}; start a new job.")
        stop: list[bool] = []

        def should_stop() -> bool:
            try:
                self._check(job)
            except JobCancelled:
                stop.append(True)
                return True
            return False

        fill_placeholders(manifest, folder, self.provider("image"), should_stop)
        save_manifest(path, manifest)
        if stop:
            raise JobCancelled()
        files = [f.path for a in manifest.assets if not a.retired and a.source == "placeholder" for f in a.files]
        return [self._rel(folder, path)] + files, "done", f"{len(files)} placeholder picture(s)"

    def _step_images(self, job: MediaJob, board: Storyboard, jdir: Path):
        if job.video == "blender":
            return [], "skipped", "Blender mode renders frames instead of still pictures."
        folder, provider, out = self.store.folder(job), self.provider("image"), []
        for scene in board.scenes:
            for shot in scene.shots:
                target = jdir / "shots" / f"{shot.shot_id}.png"
                if not target.is_file():
                    self._check(job)
                    provider.generate(ImageRequest(key=shot.shot_id, prompt=self._shot_prompt(scene, shot),
                                                   width=self.settings.image_width,
                                                   height=self.settings.image_height), target)
                out.append(self._rel(folder, target))
        return out, "done", f"{len(out)} picture(s) by the {provider.name} provider"

    def _step_voice(self, job: MediaJob, board: Storyboard, jdir: Path):
        folder, provider, voices, out = self.store.folder(job), self.provider("speech"), self._voices(job), []
        for scene in board.scenes:
            clips = []
            for cue in scene.subtitles:
                voice = "voice_narrator" if cue.speaker_id in ("narrator", "unknown") else f"voice_{cue.speaker_id}"
                params = voices.get(voice) or {"pitch_hz": str(voice_pitch(voice))}
                target = jdir / "audio" / "voice" / f"{scene.scene_id}_{cue.index:03d}.wav"
                if not target.is_file():
                    self._check(job)
                    provider.synthesize(SpeechRequest(key=f"{scene.scene_id}-{cue.index}", text=cue.text,
                                                      voice_id=voice, voice_params=params,
                                                      duration=round(cue.end - cue.start, 3)), target)
                clips.append((cue.start, target))
            track = jdir / "audio" / f"{scene.scene_id}_narration.wav"
            if not track.is_file():
                self._check(job)
                place_clips(clips, scene.duration, track)
            out += [self._rel(folder, p) for _, p in clips] + [self._rel(folder, track)]
        return out, "done", f"{len(out)} file(s) by the {provider.name} provider"

    def _sound_file(self, jdir: Path, scene: SceneSpec, cue) -> Path:
        if cue.kind == "sfx":
            return jdir / "audio" / f"{cue.cue}_{int(round(cue.duration * 1000))}ms.wav"
        return jdir / "audio" / f"{scene.scene_id}_{cue.cue}.wav"

    def _step_sound(self, job: MediaJob, board: Storyboard, jdir: Path):
        folder, provider, out = self.store.folder(job), self.provider("sound"), []
        for scene in board.scenes:
            for cue in scene.sound:
                target = self._sound_file(jdir, scene, cue)
                if not target.is_file():
                    self._check(job)
                    provider.render(SoundRequest(kind=cue.kind, cue=cue.cue, duration=cue.duration), target)
                rel = self._rel(folder, target)
                if rel not in out:
                    out.append(rel)
        return out, "done", f"{len(out)} file(s) by the {provider.name} provider"

    def _step_subtitles(self, job: MediaJob, board: Storyboard, jdir: Path):
        folder, out = self.store.folder(job), []
        for scene in board.scenes:
            target = jdir / "subtitles" / f"{scene.scene_id}.srt"
            if not target.is_file():
                self._check(job)
                write_srt(scene.subtitles, target)
            out.append(self._rel(folder, target))
        return out, "done", ""

    def _step_render(self, job: MediaJob, board: Storyboard, jdir: Path):
        if job.video == "stills":
            return [], "skipped", "Stills mode: the pictures are the shots; no 3D render."
        template, template_dir = load_template(self.settings.blender_template)
        folder, out, statuses = self.store.folder(job), [], []
        for scene in board.scenes:
            self._check(job)
            work = jdir / "render" / scene.scene_id
            plan = self.renderer.plan(scene, template, template_dir, work)
            write_json_atomic(work / "render_plan.json", plan.model_dump(mode="json"))
            status = self.renderer.execute(plan, real=job.real, log_path=jdir / "logs" / f"render_{scene.scene_id}.log")
            statuses.append(status)
            out += [self._rel(folder, work / "render_plan.json"), self._rel(folder, Path(plan.spec_path))]
            if status == "done":
                out.append(self._rel(folder, Path(plan.frames_dir)))
        planned = "planned" in statuses
        return out, "planned" if planned else "done", \
            "Dry run: the Blender command is in render_plan.json and was not run." if planned else ""

    def _step_compose(self, job: MediaJob, board: Storyboard, jdir: Path):
        folder, out, statuses = self.store.folder(job), [], []
        for scene in board.scenes:
            self._check(job)
            if job.video == "stills":
                listing = jdir / f"{scene.scene_id}.ffconcat"
                write_ffconcat([(f"shots/{s.shot_id}.png", s.duration) for s in scene.shots], listing)
                video_input, mode, size = listing, "stills", (self.settings.image_width, self.settings.image_height)
            else:
                video_input, mode = jdir / "render" / scene.scene_id / "frames", "frames"
                spec = json.loads((jdir / "render" / scene.scene_id / "render_spec.json").read_text(encoding="utf-8"))
                size = (spec["width"], spec["height"])
            beds = [(c, self._sound_file(jdir, scene, c)) for c in scene.sound if c.kind != "sfx"]
            effects = [(c, self._sound_file(jdir, scene, c)) for c in scene.sound if c.kind == "sfx"]
            output = jdir / "video" / f"{scene.scene_id}.mp4"
            plan = self.composer.plan(scene, work_dir=jdir, mode=mode, video_input=video_input,
                                      narration=jdir / "audio" / f"{scene.scene_id}_narration.wav", beds=beds,
                                      effects=effects, subtitles=jdir / "subtitles" / f"{scene.scene_id}.srt",
                                      output=output, width=size[0], height=size[1])
            plan_path = jdir / "compose" / f"{scene.scene_id}.json"
            write_json_atomic(plan_path, plan.model_dump(mode="json"))
            status = self.composer.execute(plan, real=job.real, log_path=jdir / "logs" / f"compose_{scene.scene_id}.log")
            statuses.append(status)
            out.append(self._rel(folder, plan_path))
            if mode == "stills":
                out.append(self._rel(folder, video_input))
            if status == "done":
                out.append(self._rel(folder, output))
        planned = "planned" in statuses
        return out, "planned" if planned else "done", \
            "Dry run: the FFmpeg command is in compose/<scene>.json and was not run." if planned else ""


def describe(job: MediaJob) -> str:
    """A short, text-free summary of a job for the command line."""
    lines = [f"{job.job_id}  {job.status}  story {job.story_id} branch {job.branch_id} version {job.story_version}"
             f"  scenes {','.join(map(str, job.scene_indices))}  {job.video}  "
             f"{'real run' if job.real else 'dry run'}  attempts {job.attempts}"]
    for s in job.steps:
        extra = s.error or s.note
        lines.append(f"  {s.name:<10} {s.status:<9} {len(s.outputs):>3} file(s)" + (f"  {extra}" if extra else ""))
    return "\n".join(lines)
