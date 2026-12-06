"""Headless Blender rendering of one storyboard scene (roadmap 7.4, 7.5).

The first target is a simple, reproducible scene template: a prepared .blend file that already contains the
cameras, light rigs, location sets, character rigs with their actions, and marks (empties) where characters
stand. A template JSON (STORY_BLENDER_TEMPLATE) names those objects; see blender/template.example.json.

`BlenderRenderer.plan()` maps a SceneSpec onto the template (which camera per shot, which light and location
collection, which character object stands on which mark playing which existing action), writes the resolved
render_spec.json and builds the command as an argument list:

    <STORY_BLENDER_PATH> -b <scene.blend> --python-exit-code 1 -P blender/render_scene.py -- --spec ... --out ...

Blender does not invent models, rigs, lip sync or performances: whatever a scene needs that the template does
not provide is reported by name (MissingAssetsError) before anything runs. `execute()` runs Blender only when
STORY_MEDIA_REAL=true and the caller asks for a real run; otherwise the plan is the result (dry run).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .common import (MediaError, MediaSettings, MissingAssetsError, ProcessError, ToolNotFoundError,
                     write_json_atomic)
from .runner import run_process
from .storyboard import SceneSpec

TEMPLATE_FORMAT = "immersive-storyteller-blender-template"
SCRIPT = Path(__file__).resolve().parent / "blender" / "render_scene.py"
MAX_RESOLUTION = (3840, 2160)


class CharacterRig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    object: str = Field(min_length=1)  # the character's object (armature) in the .blend
    actions: dict[str, str] = Field(default_factory=dict)  # idle | talk | walk | gesture -> an existing action


class RenderTemplate(BaseModel):
    """What a prepared .blend contains, by name."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["immersive-storyteller-blender-template"] = TEMPLATE_FORMAT
    blend: str = Field(min_length=1)  # relative to the template file, or absolute
    width: int = Field(default=1280, ge=16, le=MAX_RESOLUTION[0])
    height: int = Field(default=720, ge=16, le=MAX_RESOLUTION[1])
    fps: int = Field(default=24, ge=1, le=60)
    engine: Literal["", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH", "CYCLES"] = ""  # "" = as saved
    cameras: dict[str, str] = Field(default_factory=dict)  # shot framing (or "default") -> camera object
    lights: dict[str, str] = Field(default_factory=dict)  # lighting preset (or "default") -> light collection
    locations: dict[str, str] = Field(default_factory=dict)  # location id (or "default") -> set collection
    characters: dict[str, CharacterRig] = Field(default_factory=dict)  # character id -> rig
    marks: list[str] = Field(default_factory=list)  # empties where characters stand, in order


class RenderCharacter(BaseModel):
    id: str
    object: str
    mark: str
    action: str


class RenderShot(BaseModel):
    shot_id: str
    frame_start: int
    frame_end: int
    camera: str
    light: str
    location: str
    characters: list[RenderCharacter]


class RenderPlan(BaseModel):
    scene_id: str
    blend: str
    script: str
    spec_path: str
    frames_dir: str
    frame_count: int
    width: int
    height: int
    fps: int
    engine: str
    shots: list[RenderShot]
    command: list[str]


def load_template(path: str | Path) -> tuple[RenderTemplate, Path]:
    """The template and the folder its relative paths start from."""
    if not str(path).strip():
        raise MissingAssetsError(["no Blender scene template (set STORY_BLENDER_TEMPLATE to its JSON file)"],
                                 what="The media settings")
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise MissingAssetsError([f"the scene template {p} does not exist"], what="The media settings")
    try:
        return RenderTemplate.model_validate(json.loads(p.read_text(encoding="utf-8"))), p.parent
    except (ValueError, ValidationError) as exc:
        raise MediaError(f"The scene template {p} is not valid ({type(exc).__name__}).") from None


class BlenderRenderer:
    def __init__(self, settings: MediaSettings):
        self.settings = settings

    def plan(self, scene: SceneSpec, template: RenderTemplate, template_dir: Path, work_dir: Path) -> RenderPlan:
        """Map the scene onto the template and write render_spec.json. Raises MissingAssetsError listing
        everything the template lacks; nothing is run."""
        missing: list[str] = []
        blend = Path(template.blend)
        blend = (blend if blend.is_absolute() else template_dir / blend).resolve()
        if not blend.is_file():
            missing.append(f"the .blend file {blend}")
        names = {c.id: c.name for c in scene.characters}
        fps = template.fps
        frame_count = 0
        shots: list[RenderShot] = []
        for shot in scene.shots:
            camera = template.cameras.get(shot.camera.framing) or template.cameras.get("default", "")
            if not camera:
                missing.append(f"a camera for {shot.camera.framing} shots (cameras.{shot.camera.framing})")
            light = template.lights.get(scene.lighting.preset) or template.lights.get("default", "")
            if not light:
                missing.append(f"a light rig for {scene.lighting.preset} (lights.{scene.lighting.preset})")
            location = template.locations.get(scene.location_id) or template.locations.get("default", "")
            if not location:
                missing.append(f"a set for {scene.location_id} (locations.{scene.location_id})")
            people: list[RenderCharacter] = []
            for cid in shot.character_ids:
                rig = template.characters.get(cid)
                if rig is None:
                    if cid != "protagonist":  # the protagonist may stay off screen (point of view)
                        missing.append(f"a rig for character {cid} ({names.get(cid, '')}) (characters.{cid})")
                    continue
                action = rig.actions.get(shot.animation) or rig.actions.get("idle", "")
                if not action:
                    missing.append(f"an action '{shot.animation}' or 'idle' for character {cid}")
                    continue
                if len(people) >= len(template.marks):
                    missing.append(f"a mark for character {cid} in shot {shot.shot_id} "
                                   f"(the template has {len(template.marks)} marks)")
                    continue
                people.append(RenderCharacter(id=cid, object=rig.object, mark=template.marks[len(people)],
                                              action=action))
            frames = max(1, round(shot.duration * fps))
            shots.append(RenderShot(shot_id=shot.shot_id, frame_start=frame_count + 1,
                                    frame_end=frame_count + frames, camera=camera, light=light, location=location,
                                    characters=people))
            frame_count += frames
        if missing:
            raise MissingAssetsError(list(dict.fromkeys(missing)))
        cap = int(self.settings.max_scene_seconds * fps)
        if frame_count > cap:
            raise MediaError(f"Scene {scene.scene_id} needs {frame_count} frames; the limit is {cap} "
                             "(STORY_MEDIA_MAX_SCENE_SECONDS x fps).")
        work_dir.mkdir(parents=True, exist_ok=True)
        frames_dir = work_dir / "frames"
        spec_path = work_dir / "render_spec.json"
        spec = {"scene_id": scene.scene_id, "width": template.width, "height": template.height, "fps": fps,
                "engine": template.engine, "frame_count": frame_count,
                "shots": [s.model_dump(mode="json") for s in shots]}
        write_json_atomic(spec_path, spec)
        command = [self.settings.blender_path or "blender", "-b", str(blend), "--python-exit-code", "1",
                   "-P", str(SCRIPT), "--", "--spec", str(spec_path), "--out", str(frames_dir)]
        return RenderPlan(scene_id=scene.scene_id, blend=str(blend), script=str(SCRIPT), spec_path=str(spec_path),
                          frames_dir=str(frames_dir), frame_count=frame_count, width=template.width,
                          height=template.height, fps=fps, engine=template.engine, shots=shots, command=command)

    def execute(self, plan: RenderPlan, *, real: bool, log_path: Path) -> str:
        """"planned" for a dry run; "done" after a real render that wrote every frame."""
        if not (real and self.settings.real):
            return "planned"
        blender = Path(self.settings.blender_path) if self.settings.blender_path else None
        if blender is None or not blender.is_file():
            raise ToolNotFoundError(f"Blender was not found at {self.settings.blender_path or '(not set)'}: set "
                                    "STORY_BLENDER_PATH to the full path of blender (blender.exe on Windows).")
        if not Path(plan.blend).is_file():
            raise MissingAssetsError([f"the .blend file {plan.blend}"])
        command = [str(blender)] + plan.command[1:]
        result = run_process(command, cwd=Path(plan.spec_path).parent, timeout=self.settings.timeout_s,
                             log_path=log_path)
        if result.timed_out:
            raise ProcessError(f"Blender ran out of time after {self.settings.timeout_s:.0f} s (log: {result.log}).")
        if result.returncode != 0:
            raise ProcessError(f"Blender exited with code {result.returncode} (log: {result.log}).")
        written = len(list(Path(plan.frames_dir).glob("frame_*.png")))
        if written != plan.frame_count:
            raise ProcessError(f"Blender wrote {written} of {plan.frame_count} frames (log: {result.log}).")
        return "done"
