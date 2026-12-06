"""Stage 7: the optional media plugin (storyboards, assets, providers, Blender and FFmpeg plans, media jobs).

Offline only: MockLLM stories, mock providers, dry runs. Blender is not installed and never needed; FFmpeg is
never run (one opt-in test runs it when STORY_MEDIA_FFMPEG_TEST=1). The roadmap's acceptance criteria:
  * committed scenes give storyboard JSON that matches the schema;
  * the text engine runs every test without Blender or other large software (and never imports the plugin);
  * without a real render, only interfaces and mock results are reported (the render and compose steps stop
    at a written plan);
  * a media failure never changes the story's state, its branches or its saves.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import wave
import zlib
from pathlib import Path

import pytest

from evaluations.scenarios import delta
from story_agent import branching
from story_agent.config import Settings
from story_agent.engine import StoryEngine
from story_agent.llm.mock_llm import MockLLM
from story_agent.multimedia import blender_renderer, cli as media_cli, providers, video_composer
from story_agent.multimedia.assets import load_manifest, manifest_path, provide_asset, update_manifest
from story_agent.multimedia.blender_renderer import BlenderRenderer, RenderTemplate, load_template
from story_agent.multimedia.common import (MediaError, MediaGateError, MediaSettings, MissingAssetsError,
                                           ProcessError, ToolNotFoundError, check_job_id, namespace_path)
from story_agent.multimedia.jobs import STEPS, MediaPipeline
from story_agent.multimedia.providers import (ImageRequest, MockImageProvider, MockSoundProvider,
                                              MockSpeechProvider, SoundRequest, SpeechRequest, get_provider)
from story_agent.multimedia.runner import ProcessResult, run_process
from story_agent.multimedia.storyboard import (MAX_SHOTS, MAX_SUBTITLE, MIN_SHOT_WORDS, Storyboard, StoryboardError,
                                               StoryboardGenerator, check_schema, group_paragraphs,
                                               storyboard_schema, validate_storyboard, word_count)
from story_agent.multimedia.video_composer import VideoComposer, place_clips, srt_text, srt_time, write_ffconcat
from story_agent.storage import JSONStorage

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "story_agent" / "multimedia"
SCHEMA_FILE = ROOT / "docs" / "schemas" / "storyboard.schema.json"
THEME = "A lamplighter keeps watch over a haunted harbour"
# Never in any media file: the cast's secrets and motivations, private knowledge, plans, scheduled world events
# and the description of beats that have not happened.
PRIVATE = ("He silenced the bell himself.", "She owes the fog a debt.", "Protect the town's secret.",
           "Keep everyone in the harbour forever.", "The bell's clapper is hidden under the tower stairs.",
           "A hidden channel runs under the Drowned Market.", "Marsh's secret comes out.", "Ilse offers a deal.")


def make_story(storage=None):
    """Three committed scenes: the opening, a talk at the Lamp Tower, a move to the Drowned Market at dawn."""
    llm = MockLLM()
    eng = StoryEngine(llm, Settings(provider="mock"), storage)
    story, _ = eng.start(THEME)
    story.pacing.target_turns = 200
    eng.play(story, "I ask Old Marsh about the bell")
    llm.fixed_delta = delta(location="The Drowned Market", time_label="Dawn", minutes_passed=60, tension=9)
    eng.play(story, "I walk down to the drowned market")
    llm.fixed_delta = None
    return eng, story


@pytest.fixture(scope="module")
def story():
    return make_story()[1]


def media(tmp_path, **kw) -> MediaSettings:
    return MediaSettings(media_dir=tmp_path / "media", sample_rate=2000, **kw)


def board_data(story, **kw) -> dict:
    return StoryboardGenerator(story).build(**kw).model_dump(mode="json")


def all_text(folder: Path) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in folder.rglob("*")
                     if p.is_file() and p.suffix in (".json", ".srt", ".ffconcat"))


class Counting(MockImageProvider):
    """A mock image provider that counts the pictures of shots and can fail or act on the n-th one (asset
    placeholders are made by the same provider and are not counted)."""

    def __init__(self, settings, fail_on=0, on_call=None):
        super().__init__(settings)
        self.fail_on, self.on_call, self.shot_calls = fail_on, on_call, 0

    def generate(self, request, out):
        if "-sh" in request.key:
            self.shot_calls += 1
            if self.on_call:
                self.on_call(self.shot_calls)
            if self.shot_calls == self.fail_on:
                raise RuntimeError("provider down: He silenced the bell himself.")
        return super().generate(request, out)

    def shots(self, story, scenes):
        return sum(len(s.shots) for s in StoryboardGenerator(story).build(scenes=scenes).scenes)


# --------------------------------------------------------------------------- storyboards (7.1)


def test_committed_scenes_give_storyboard_json_that_matches_the_schema(story):
    before = story.model_dump_json()
    data = board_data(story)
    assert validate_storyboard(data) == []
    assert check_schema(data, json.loads(SCHEMA_FILE.read_text(encoding="utf-8"))) == []
    assert len(data["scenes"]) == len(story.segments) == 3
    for scene in data["scenes"]:
        assert scene["shots"] and scene["subtitles"] and scene["duration"] > 0
        assert {"music", "ambience"} <= {c["kind"] for c in scene["sound"]}
        for shot in scene["shots"]:
            assert shot["camera"]["slot"] == f"cam_{shot['camera']['framing']}"
    assert data["namespace"] == branching.asset_namespace(story)
    assert story.model_dump_json() == before  # the story is only read


def test_the_schema_file_is_current():
    assert json.loads(SCHEMA_FILE.read_text(encoding="utf-8")) == storyboard_schema()


@pytest.mark.parametrize("mutate", [
    lambda d: d.pop("scenes"),
    lambda d: d["scenes"][0]["shots"][0].update(duration=-1),
    lambda d: d["scenes"][0]["shots"][0]["camera"].update(framing="dolly_zoom"),
    lambda d: d["scenes"][0].update(tension="high"),
    lambda d: d["scenes"][0].update(director_notes="x"),
    lambda d: d["scenes"][0]["shots"][1].update(start=d["scenes"][0]["shots"][1]["start"] + 1),
    lambda d: d["scenes"][0]["subtitles"][0].update(shot_id="nowhere"),
    lambda d: d["scenes"][0]["shots"][0]["character_ids"].append("npc_stranger"),
    lambda d: d["scenes"].append(dict(d["scenes"][0])),
    lambda d: d.update(format="something else"),
])
def test_the_schema_check_finds_broken_files(story, mutate):
    data = board_data(story)
    mutate(data)
    assert validate_storyboard(data)


def test_each_scene_uses_the_state_of_the_version_that_committed_it(story):
    scenes = board_data(story)["scenes"]
    first, second, third = scenes
    assert [s["story_version"] for s in scenes] == [1, 2, 3] and all(s["state_exact"] for s in scenes)
    assert (first["location"], first["lighting"]["preset"]) == ("The Lamp Tower", "night")
    assert (third["location_id"], third["lighting"]["preset"], third["mood"]) == \
        ("loc_the_drowned_market", "dawn", "climax")
    assert first["shots"][0]["camera"]["framing"] == "establishing"  # a new place opens on its set
    assert second["shots"][0]["camera"]["framing"] != "establishing"  # same place: no establishing shot
    assert third["shots"][0]["camera"]["framing"] == "establishing"
    assert any(c["cue"] == "music_climax" for c in third["sound"])


def test_an_earlier_version_gives_the_scenes_as_they_were(story):
    now, then = board_data(story), board_data(story, version=2)
    assert then["story_version"] == 2 and len(then["scenes"]) == 2
    assert then["scenes"] == now["scenes"][:2]
    assert board_data(story, scenes=[3])["scenes"] == now["scenes"][2:]
    with pytest.raises(StoryboardError):
        StoryboardGenerator(story).build(version=99)
    with pytest.raises(StoryboardError):
        StoryboardGenerator(story).build(scenes=[4])


def test_scene_ids_are_stable_and_change_with_the_text(story):
    assert board_data(story) == board_data(story)
    copy = story.model_copy(deep=True)
    copy.segments[1].text += " The rope creaks again."
    a, b = board_data(story)["scenes"], board_data(copy)["scenes"]
    assert [x["scene_id"] for x in a][::2] == [x["scene_id"] for x in b][::2]
    assert a[1]["scene_id"] != b[1]["scene_id"] and a[1]["scene_id"][:6] == b[1]["scene_id"][:6]


def test_dialogue_subtitles_and_sound_follow_the_scene(story):
    scene = board_data(story)["scenes"][0]
    talk = [s for s in scene["shots"] if s["dialogue"]]
    assert talk and all(d["speaker_id"] == "npc_old_marsh" for s in talk for d in s["dialogue"])
    assert talk[0]["animation"] == "talk" and talk[0]["camera"]["subject_id"] == "npc_old_marsh"
    assert scene["character_ids"][:2] == ["protagonist", "npc_old_marsh"]
    subs = scene["subtitles"]
    assert subs[0]["start"] == 0 and subs[-1]["end"] == scene["duration"]
    assert all(len(c["text"]) <= MAX_SUBTITLE and "**" not in c["text"] for c in subs)
    assert {"npc_old_marsh", "narrator"} <= {c["speaker_id"] for c in subs}
    cues = {c["cue"] for c in scene["sound"]}
    assert {"music_tense", "amb_sea", "sfx_bell"} <= cues


def test_paragraphs_become_at_most_twelve_balanced_shots():
    paras = [f"Paragraph {i} " + "word " * (3 if i % 3 else 30) for i in range(40)]
    groups = group_paragraphs(paras)
    assert len(groups) <= MAX_SHOTS and [p for g in groups for p in g] == paras  # nothing lost, order kept
    sizes = [sum(word_count(p) for p in g) for g in groups]
    assert min(sizes) >= MIN_SHOT_WORDS and max(sizes) < 3 * sum(sizes) / len(sizes)
    assert group_paragraphs(["One short line."]) == [["One short line."]]


def test_quoted_lines_go_to_a_likely_speaker(story):
    copy = story.model_copy(deep=True)
    copy.segments[0].text = (
        'Old Marsh turns from the railing, slow as the tide, and studies you for a long moment. "Go home," he says.'
        '\n\n"Not yet," you say, and you hold the lamp a little higher so the light reaches his face and the fog.'
        '\n\n"Then listen," comes the answer, low and rough, as the fog curls around the iron rail and the bell.')
    scene = board_data(copy, scenes=[1])["scenes"][0]
    lines = [(d["speaker_id"], d["text"]) for s in scene["shots"] for d in s["dialogue"]]
    assert lines == [("npc_old_marsh", "Go home,"), ("protagonist", "Not yet,"), ("npc_old_marsh", "Then listen,")]
    assert {"npc_old_marsh", "protagonist", "narrator"} == {c["speaker_id"] for c in scene["subtitles"]}


def test_saves_without_old_restore_points_still_get_a_storyboard(story):
    old = story.model_copy(deep=True)
    old.checkpoints = old.checkpoints[-1:]  # a save migrated from before stage 5
    data = board_data(old)
    assert validate_storyboard(data) == []
    assert [s["state_exact"] for s in data["scenes"]] == [False, False, True]
    assert [s["story_version"] for s in data["scenes"]] == [0, 0, 3]
    assert data["scenes"][0]["location"] == "The Lamp Tower"  # named in the scene text


def test_chinese_scenes_get_subtitles_that_fit(story):
    copy = story.model_copy(deep=True)
    copy.segments[0].text = ("雾从港口涌上来，你爬上灯塔最后的台阶。下面的大钟已经连续三夜没有响过，海鸥也安静了。" * 3
                             + "\n\nOld Marsh 站在栏杆边。「你也听见了，」他说。「三夜了，什么都没有。」")
    scene = board_data(copy, scenes=[1])["scenes"][0]
    assert validate_storyboard(board_data(copy, scenes=[1])) == []
    assert all(len(c["text"]) <= MAX_SUBTITLE for c in scene["subtitles"])
    assert scene["shots"][0]["duration"] > 10  # read time counts the characters, not the (missing) spaces
    assert [d["text"] for d in scene["shots"][1]["dialogue"]] == ["你也听见了，", "三夜了，什么都没有。"]


def test_storyboards_never_contain_private_context(story):
    text = json.dumps(board_data(story), ensure_ascii=False)
    assert not [p for p in PRIVATE if p in text] and "motivation" not in text


# --------------------------------------------------------------------------- assets (7.2)


def test_asset_ids_and_versions_stay_stable_and_cover_the_storyboard(story):
    board = StoryboardGenerator(story).build()
    first = update_manifest(story, None, board)
    again = update_manifest(story, first, board)
    assert [(a.asset_id, a.version) for a in first.assets] == [(a.asset_id, a.version) for a in again.assets]
    ids = first.active_ids()
    for scene in board.scenes:
        assert set(scene.character_ids) <= ids and scene.location_id in ids
        assert {c.cue for c in scene.sound} <= ids
        assert {f"voice_{c}" for c in scene.character_ids} <= ids
    assert "voice_narrator" in ids and all(a.license and a.source == "placeholder" for a in first.assets)
    assert not [p for p in PRIVATE if p in first.model_dump_json()]


def test_changed_assets_get_a_new_version_and_unused_ones_retire(story):
    manifest = update_manifest(story, None)
    copy = story.model_copy(deep=True)
    places = list(copy.world.locations)
    places[0] = places[0].model_copy(update={"description": "A lighthouse, now with a red door."})
    copy.world = copy.world.model_copy(update={"locations": tuple(places)})
    gone = copy.characters.pop()
    gone_id = next(c.id for c in story.state.characters if c.name == gone.name)
    copy.state.characters = [c for c in copy.state.characters if c.name != gone.name]
    after = update_manifest(copy, manifest)
    assert after.get("loc_the_lamp_tower").version == 2
    assert after.get("loc_the_drowned_market").version == 1
    assert after.get(gone_id).retired and after.get(f"voice_{gone_id}").retired  # kept, never removed
    assert len(after.assets) == len(manifest.assets)


def test_provided_assets_need_a_license_and_stay_local(story, tmp_path):
    manifest = update_manifest(story, None)
    rig = tmp_path / "marsh.blend"
    rig.write_bytes(b"BLENDER-v0 test rig")
    with pytest.raises(MediaError, match="license"):
        provide_asset(manifest, "npc_old_marsh", rig, license=" ")
    with pytest.raises(MediaError, match="local"):
        provide_asset(manifest, "npc_old_marsh", "https://example.com/rig.blend", license="CC0")
    with pytest.raises(MediaError, match="No file"):
        provide_asset(manifest, "npc_old_marsh", tmp_path / "missing.blend", license="CC0")
    with pytest.raises(MediaError, match="No asset"):
        provide_asset(manifest, "npc_nobody", rig, license="CC0")
    asset = provide_asset(manifest, "npc_old_marsh", rig, license="Own work", blend_object="Rig_OldMarsh")
    assert (asset.source, asset.version, asset.blend_object) == ("provided", 2, "Rig_OldMarsh")
    assert asset.files[0].sha256 and asset.files[0].bytes == rig.stat().st_size
    assert update_manifest(story, manifest).get("npc_old_marsh") == asset  # the generator never replaces it


def test_branches_never_share_media(story, tmp_path):
    branch = branching.fork(story, 2, label="other")
    assert branching.asset_namespace(branch) != branching.asset_namespace(story)
    with pytest.raises(MediaError, match="never share"):
        update_manifest(branch, update_manifest(story, None))
    pipe = MediaPipeline(media(tmp_path))
    a, b = pipe.start(story), pipe.start(branch)
    assert pipe.store.folder(a) != pipe.store.folder(b)
    assert b.story_version == 2 and b.branch_id == branch.branch_id


@pytest.mark.parametrize("bad", ["../x/y", "a/b", "a/../c", "a/b/c:d", "a/b/.."])
def test_namespace_parts_and_job_ids_are_checked(tmp_path, bad):
    with pytest.raises(MediaError):
        namespace_path(tmp_path, bad)
    with pytest.raises(MediaError):
        check_job_id("job_../../x")


# --------------------------------------------------------------------------- providers (7.3)


def _png_chunks(data: bytes):
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, chunks = 8, []
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        tag, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])
        assert crc == zlib.crc32(tag + body) & 0xFFFFFFFF
        chunks.append((tag, body))
        pos += 12 + n
    return chunks


def test_mock_pictures_are_valid_png_and_deterministic(tmp_path):
    p = MockImageProvider(media(tmp_path))
    made = p.generate(ImageRequest(key="sc001-sh01", prompt="wide shot", width=64, height=36), tmp_path / "a.png")
    data = made.path.read_bytes()
    chunks = dict(_png_chunks(data))
    assert struct.unpack(">II", chunks[b"IHDR"][:8]) == (64, 36)
    assert len(zlib.decompress(chunks[b"IDAT"])) == 36 * (1 + 3 * 64)
    again = p.generate(ImageRequest(key="sc001-sh01", prompt="other words", width=64, height=36), tmp_path / "b.png")
    other = p.generate(ImageRequest(key="sc001-sh02", prompt="wide shot", width=64, height=36), tmp_path / "c.png")
    assert again.sha256 == made.sha256 != other.sha256 and made.provider == "mock"


def test_mock_audio_is_valid_wav(tmp_path):
    settings = media(tmp_path)
    speech = MockSpeechProvider(settings).synthesize(
        SpeechRequest(key="k", text="Three nights of nothing.", voice_id="voice_x", voice_params={"pitch_hz": "180"},
                      duration=1.5), tmp_path / "s.wav")
    with wave.open(str(speech.path)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 2000)
        assert abs(w.getnframes() / w.getframerate() - 1.5) < 0.01
    sound = MockSoundProvider(settings)
    for kind in ("music", "ambience", "sfx"):
        made = sound.render(SoundRequest(kind=kind, cue=f"{kind}_x", duration=0.5), tmp_path / f"{kind}.wav")
        assert made.duration == 0.5 and made.media_type == "audio/wav"
    with pytest.raises(MediaError):
        sound.render(SoundRequest(kind="speech", cue="x", duration=1), tmp_path / "x.wav")


def test_real_providers_and_uploads_are_off_by_default(tmp_path, monkeypatch):
    class Remote:
        name, local = "remote", False

        def __init__(self, settings):
            pass

    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    providers.register("image", "remote", Remote)
    assert isinstance(get_provider("image", media(tmp_path)), MockImageProvider)
    with pytest.raises(MediaGateError, match="STORY_MEDIA_REAL"):
        get_provider("image", media(tmp_path), "remote")
    with pytest.raises(MediaGateError, match="STORY_MEDIA_ALLOW_UPLOAD"):
        get_provider("image", media(tmp_path, real=True), "remote")
    assert isinstance(get_provider("image", media(tmp_path, real=True, allow_upload=True), "remote"), Remote)
    with pytest.raises(MediaError, match="No speech provider"):
        get_provider("speech", media(tmp_path), "nobody")


# --------------------------------------------------------------------------- external programs (7.4-7.6)


def test_programs_run_from_argument_lists_with_a_timeout(tmp_path):
    with pytest.raises(ProcessError):
        run_process("ffmpeg -version", cwd=tmp_path, timeout=5)  # a shell string is refused
    with pytest.raises(ProcessError):
        run_process([sys.executable, "-c", "print(1)\x00"], cwd=tmp_path, timeout=5)
    slow = run_process([sys.executable, "-c", "import time; time.sleep(10)"], cwd=tmp_path, timeout=0.5,
                       log_path=tmp_path / "slow.log")
    assert slow.timed_out and slow.duration_s < 5
    ok = run_process([sys.executable, "-c", "import sys; print('hi'); sys.exit(3)"], cwd=tmp_path, timeout=20,
                     log_path=tmp_path / "ok.log")
    assert (ok.returncode, ok.timed_out) == (3, False) and b"hi" in (tmp_path / "ok.log").read_bytes()


def test_the_plugin_never_uses_a_shell_or_the_network():
    source = "\n".join(p.read_text(encoding="utf-8") for p in PLUGIN.rglob("*.py"))
    assert "shell=True" not in source and "os.system" not in source and "os.popen" not in source
    imports = set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", source, re.M))
    banned = {"urllib", "http", "socket", "requests", "httpx", "anthropic", "openai", "ftplib", "smtplib"}
    assert not {i.split(".")[0] for i in imports} & banned


def _template(tmp_path, **changes) -> Path:
    blend = tmp_path / "scene.blend"
    blend.write_bytes(b"BLENDER placeholder")
    data = {"blend": "scene.blend", "fps": 10, "width": 640, "height": 360,
            "cameras": {"default": "Cam_Wide", "establishing": "Cam_Est", "close_up": "Cam_Close"},
            "lights": {"night": "Lights_Night", "default": "Lights_Day"},
            "locations": {"default": "Set_Harbour"},
            "characters": {"npc_old_marsh": {"object": "Rig_Marsh", "actions": {"idle": "Marsh_Idle",
                                                                                 "talk": "Marsh_Talk"}}},
            "marks": ["Mark_A", "Mark_B"]}
    data.update(changes)
    path = tmp_path / "template.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_blender_plan_maps_the_scene_onto_the_prepared_template(story, tmp_path):
    scene = StoryboardGenerator(story).build(scenes=[1]).scenes[0]
    template, folder = load_template(_template(tmp_path))
    renderer = BlenderRenderer(media(tmp_path, blender_path=r"C:\Blender\blender.exe"))
    plan = renderer.plan(scene, template, folder, tmp_path / "work")
    cmd = plan.command
    assert isinstance(cmd, list) and cmd[:3] == [r"C:\Blender\blender.exe", "-b", str((tmp_path / "scene.blend").resolve())]
    assert cmd[cmd.index("-P") + 1] == str(blender_renderer.SCRIPT) and cmd.index("--python-exit-code") < cmd.index("-P")
    assert cmd[cmd.index("--"):] == ["--", "--spec", plan.spec_path, "--out", plan.frames_dir]
    assert plan.frame_count == sum(max(1, round(s.duration * 10)) for s in scene.shots)
    assert [s.frame_start for s in plan.shots] == [1] + [s.frame_end + 1 for s in plan.shots[:-1]]
    talk = next(s for s in plan.shots if s.characters)
    assert [(c.object, c.mark, c.action) for c in talk.characters] == [("Rig_Marsh", "Mark_A", "Marsh_Talk")]
    assert plan.shots[0].camera == "Cam_Est" and plan.shots[0].light == "Lights_Night"
    spec = json.loads(Path(plan.spec_path).read_text(encoding="utf-8"))
    assert spec["frame_count"] == plan.frame_count and spec["shots"][0]["location"] == "Set_Harbour"
    words = {w.strip(".,;!?") for c in scene.subtitles for w in c.text.split() if len(w.strip(".,;!?")) > 5}
    assert words and not [a for a in cmd if any(w in a for w in words)]  # no story text on the command line


def test_missing_blender_assets_are_named_before_anything_runs(story, tmp_path):
    scene = StoryboardGenerator(story).build(scenes=[1]).scenes[0]
    path = _template(tmp_path, blend="missing.blend", cameras={"wide": "Cam_Wide"}, lights={}, characters={})
    template, folder = load_template(path)
    with pytest.raises(MissingAssetsError) as err:
        BlenderRenderer(media(tmp_path)).plan(scene, template, folder, tmp_path / "work")
    text = str(err.value)
    for need in ("missing.blend", "establishing shots", "light rig for night", "rig for character npc_old_marsh"):
        assert need in text
    assert "protagonist" not in text  # the point-of-view character may stay off screen
    with pytest.raises(MissingAssetsError, match="STORY_BLENDER_TEMPLATE"):
        load_template("")


def test_blender_runs_only_when_allowed_and_checks_its_frames(story, tmp_path, monkeypatch):
    scene = StoryboardGenerator(story).build(scenes=[1]).scenes[0]
    template, folder = load_template(_template(tmp_path))
    fake = tmp_path / "blender.exe"
    fake.write_bytes(b"")
    calls = []

    def runner(command, *, cwd, timeout, log_path=None, frames=None, code=0, timed_out=False):
        calls.append(command)
        out = Path(command[command.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        for i in range(1, (frames if frames is not None else plan.frame_count) + 1):
            (out / f"frame_{i:04d}.png").write_bytes(b"x")
        return ProcessResult(returncode=code, duration_s=0.1, timed_out=timed_out, log=str(log_path))

    monkeypatch.setattr(blender_renderer, "run_process", runner)
    dry = BlenderRenderer(media(tmp_path, blender_path=str(fake)))
    plan = dry.plan(scene, template, folder, tmp_path / "work")
    assert dry.execute(plan, real=True, log_path=tmp_path / "r.log") == "planned" and not calls  # gate is off
    real = BlenderRenderer(media(tmp_path, real=True, blender_path=str(fake)))
    assert real.execute(plan, real=False, log_path=tmp_path / "r.log") == "planned" and not calls
    assert real.execute(plan, real=True, log_path=tmp_path / "r.log") == "done" and calls[0][0] == str(fake)
    with pytest.raises(ToolNotFoundError, match="STORY_BLENDER_PATH"):
        BlenderRenderer(media(tmp_path, real=True, blender_path=str(tmp_path / "nope.exe"))).execute(
            plan, real=True, log_path=tmp_path / "r.log")
    shutil.rmtree(plan.frames_dir)
    monkeypatch.setattr(blender_renderer, "run_process", lambda *a, **k: runner(*a, **k, frames=2))
    with pytest.raises(ProcessError, match="wrote 2 of"):
        real.execute(plan, real=True, log_path=tmp_path / "r.log")
    monkeypatch.setattr(blender_renderer, "run_process", lambda *a, **k: runner(*a, **k, code=1))
    with pytest.raises(ProcessError, match="code 1"):
        real.execute(plan, real=True, log_path=tmp_path / "r.log")
    monkeypatch.setattr(blender_renderer, "run_process", lambda *a, **k: runner(*a, **k, timed_out=True))
    with pytest.raises(ProcessError, match="out of time"):
        real.execute(plan, real=True, log_path=tmp_path / "r.log")


def test_the_blender_side_script_checks_names_and_reads_its_arguments():
    path = PLUGIN / "blender" / "render_scene.py"
    source = path.read_text(encoding="utf-8")
    assert re.search(r"^import bpy|^from bpy", source, re.M) is None  # bpy only inside main()
    spec = importlib.util.spec_from_file_location("render_scene_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.parse_args(["blender", "-b", "x.blend", "-P", "render_scene.py", "--", "--spec", "s.json",
                              "--out", "frames"])
    assert (args.spec, args.out) == ("s.json", "frames")
    shot = {"camera": "Cam", "light": "L", "location": "Set",
            "characters": [{"object": "Rig", "mark": "Mark_A", "action": "Talk"}]}
    available = {"objects": {"Cam", "Rig"}, "collections": {"L", "Set"}, "actions": set()}
    assert module.missing_names({"shots": [shot]}, available) == ["object Mark_A", "action Talk"]


def test_the_example_template_is_valid():
    data = json.loads((PLUGIN / "blender" / "template.example.json").read_text(encoding="utf-8"))
    assert RenderTemplate.model_validate(data).marks


def test_subtitle_and_picture_list_files(tmp_path):
    assert srt_time(3723.5) == "01:02:03,500" and srt_time(0) == "00:00:00,000"
    scene = StoryboardGenerator(make_story()[1]).build(scenes=[1]).scenes[0]
    text = srt_text(scene.subtitles)
    assert text.startswith("1\n00:00:00,000 --> ") and text.count(" --> ") == len(scene.subtitles)
    write_ffconcat([("shots/a.png", 2.0), ("shots/b.png", 3.5)], tmp_path / "x.ffconcat")
    lines = (tmp_path / "x.ffconcat").read_text().splitlines()
    assert lines == ["ffconcat version 1.0", "file shots/a.png", "duration 2.000", "file shots/b.png",
                     "duration 3.500", "file shots/b.png"]
    for bad in ("../a.png", "a b.png", "a'.png", "/abs.png", "C:/x.png"):
        with pytest.raises(MediaError):
            write_ffconcat([(bad, 1.0)], tmp_path / "y.ffconcat")


def test_speech_clips_are_placed_on_one_track(tmp_path):
    settings = media(tmp_path)
    speech = MockSpeechProvider(settings)
    a = speech.synthesize(SpeechRequest("a", "one two", "v", duration=0.5), tmp_path / "a.wav").path
    b = speech.synthesize(SpeechRequest("b", "three", "v", duration=0.5), tmp_path / "b.wav").path
    assert place_clips([(0.0, a), (1.0, b)], 2.0, tmp_path / "track.wav") == 2.0
    with wave.open(str(tmp_path / "track.wav")) as w:
        frames = w.readframes(w.getnframes())
    assert any(frames[:1000]) and any(frames[4000:5000])  # each clip where it starts
    assert frames[int(0.75 * 2000) * 2:int(0.95 * 2000) * 2] == bytes(int(0.2 * 2000) * 2)  # silence between
    other = MockSpeechProvider(MediaSettings(media_dir=tmp_path, sample_rate=4000)).synthesize(
        SpeechRequest("c", "x", "v", duration=0.2), tmp_path / "c.wav").path
    with pytest.raises(MediaError, match="sample rate"):
        place_clips([(0.0, a), (0.5, other)], 1.0, tmp_path / "bad.wav")


# --------------------------------------------------------------------------- media jobs (7.7, 7.8)


def test_a_dry_run_job_makes_mock_media_and_writes_the_plans(story, tmp_path):
    pipe = MediaPipeline(media(tmp_path))
    job = pipe.run(pipe.start(story, scenes=[1, 3]))
    status = {s.name: s.status for s in job.steps}
    assert job.status == "succeeded" and not job.real and job.attempts == 1
    assert status == {"storyboard": "done", "assets": "done", "images": "done", "voice": "done", "sound": "done",
                      "subtitles": "done", "render": "skipped", "compose": "planned"}
    assert (job.story_version, job.scene_indices) == (3, [1, 3])
    folder, jdir = pipe.store.folder(job), pipe.store.job_dir(job)
    assert all((folder / o).exists() for o in job.outputs)
    assert not list(jdir.rglob("*.mp4"))  # nothing was rendered or composed
    plan = json.loads((jdir / "compose" / f"{job.scene_ids[0]}.json").read_text(encoding="utf-8"))
    assert plan["command"][0] == "ffmpeg" and plan["mode"] == "stills"
    manifest = load_manifest(manifest_path(pipe.settings.media_dir, job.namespace))
    assert all(a.files for a in manifest.assets if a.kind in ("character", "location") and not a.retired)
    assert not [p for p in PRIVATE if p in all_text(folder)]
    record = (jdir / "job.json").read_text(encoding="utf-8")
    assert "Fog rolls" not in record and "Three nights" not in record  # job records hold no story text


def test_the_compose_plan_keeps_story_text_off_the_command_line(story, tmp_path):
    pipe = MediaPipeline(media(tmp_path))
    job = pipe.run(pipe.start(story, scenes=[1]))
    plan = json.loads((pipe.store.job_dir(job) / "compose" / f"{job.scene_ids[0]}.json").read_text(encoding="utf-8"))
    board = StoryboardGenerator(story).build(scenes=[1])
    words = {w.strip(".,;!?") for c in board.scenes[0].subtitles for w in c.text.split()
             if len(w.strip(".,;!?")) > 5}
    cmd = plan["command"]
    assert words and not [a for a in cmd if any(w in a for w in words)]
    assert re.fullmatch(r"[a-z0-9_:=,.;()/+*\[\]-]+", plan["filter_graph"])  # filter names and numbers only
    assert float(cmd[cmd.index("-t") + 1]) <= pipe.settings.max_scene_seconds
    maps = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-map"]
    assert maps == ["[vout]", "[aout]", f"{len(plan['inputs']) - 1}:s"]  # the subtitle file is the last input
    assert cmd[cmd.index("-i") + 1].endswith(".ffconcat") and "-safe" not in cmd  # the concat list stays safe


def test_ffmpeg_runs_only_when_allowed(story, tmp_path, monkeypatch):
    pipe = MediaPipeline(media(tmp_path))
    job = pipe.run(pipe.start(story, scenes=[1]))
    plan = video_composer.ComposePlan.model_validate_json(
        (pipe.store.job_dir(job) / "compose" / f"{job.scene_ids[0]}.json").read_text(encoding="utf-8"))
    calls = []

    def runner(command, *, cwd, timeout, log_path=None):
        calls.append(command)
        Path(command[-1]).write_bytes(b"mp4")
        return ProcessResult(0, 0.1, False, str(log_path))

    monkeypatch.setattr(video_composer, "run_process", runner)
    fake = tmp_path / "ffmpeg.exe"
    fake.write_bytes(b"")
    assert VideoComposer(media(tmp_path, ffmpeg_path=str(fake))).execute(plan, real=True, log_path=tmp_path / "l") \
        == "planned" and not calls
    real = VideoComposer(media(tmp_path, real=True, ffmpeg_path=str(fake)))
    assert real.execute(plan, real=True, log_path=tmp_path / "l") == "done" and calls[0][0] == str(fake)
    with pytest.raises(ToolNotFoundError, match="STORY_FFMPEG_PATH"):
        VideoComposer(media(tmp_path, real=True, ffmpeg_path=str(tmp_path / "no.exe"))).execute(
            plan, real=True, log_path=tmp_path / "l")
    Path(plan.inputs[1]).unlink()
    with pytest.raises(MediaError, match="inputs are missing"):
        real.execute(plan, real=True, log_path=tmp_path / "l")


@pytest.mark.skipif(os.getenv("STORY_MEDIA_FFMPEG_TEST") != "1" or not shutil.which("ffmpeg"),
                    reason="runs the real FFmpeg: opt in with STORY_MEDIA_FFMPEG_TEST=1")
def test_ffmpeg_composes_a_mock_scene(story, tmp_path):  # pragma: no cover - opt-in
    pipe = MediaPipeline(media(tmp_path, real=True, timeout_s=120))
    job = pipe.run(pipe.start(story, scenes=[1], real=True))
    assert job.status == "succeeded", job.error
    assert (pipe.store.job_dir(job) / "video" / f"{job.scene_ids[0]}.mp4").stat().st_size > 0


def test_a_media_failure_never_touches_the_story_its_branches_or_saves(tmp_path):
    storage = JSONStorage(tmp_path / "saves")
    eng, story = make_story(storage)
    branch = branching.create_branch(storage, story, 2, label="side")
    files = {p.name: p.read_bytes() for p in (tmp_path / "saves").glob("*.json")}
    listing = [(s.id, s.version, s.branch_id) for s in storage.list()]
    before = story.model_dump_json()
    settings = media(tmp_path)
    pipe = MediaPipeline(settings, images=Counting(settings, fail_on=2))
    job = pipe.run(pipe.start(story, scenes=[1, 2]))
    assert job.status == "failed" and job.step("images").status == "failed"
    assert job.error.startswith("images: RuntimeError") and "bell" not in job.error  # no story text kept
    assert {p.name: p.read_bytes() for p in (tmp_path / "saves").glob("*.json")} == files
    assert [(s.id, s.version, s.branch_id) for s in storage.list()] == listing
    assert story.model_dump_json() == before and storage.load(branch.id).version == branch.version
    eng.play(story, "I climb the tower")  # the story goes on as if nothing happened
    assert storage.load(story.id).version == 4


def test_retry_resumes_from_the_failed_step_with_the_frozen_scenes(tmp_path):
    eng, story = make_story()
    settings = media(tmp_path)
    flaky = Counting(settings, fail_on=2)
    pipe = MediaPipeline(settings, images=flaky)
    job = pipe.run(pipe.start(story, scenes=[1, 2]))
    assert job.status == "failed" and [s.name for s in job.steps if s.status == "done"] == ["storyboard", "assets"]
    shots = flaky.shots(story, [1, 2])
    eng.play(story, "I climb the tower")  # the story moves on; the job keeps the scenes it was started with
    flaky.fail_on, before = 0, flaky.shot_calls
    job = pipe.retry(job.job_id)
    assert job.status == "succeeded" and job.attempts == 2 and job.story_version == 3
    assert flaky.shot_calls - before == shots - 1  # the picture made before the failure is kept
    assert job.scene_indices == [1, 2] and story.version == 4
    assert pipe.retry(job.job_id).attempts == 2  # a finished job is left alone


def test_cancel_stops_between_files_and_retry_continues(story, tmp_path):
    settings = media(tmp_path)
    holder = {}

    def cancel_on(n):
        if n == 2:
            holder["pipe"].cancel(holder["job"].job_id)

    images = Counting(settings, on_call=cancel_on)
    pipe = holder["pipe"] = MediaPipeline(settings, images=images)
    job = holder["job"] = pipe.start(story, scenes=[1, 3])
    job = pipe.run(job)
    assert job.status == "cancelled" and job.step("images").status == "cancelled"
    jdir = pipe.store.job_dir(job)
    assert (jdir / "cancel.request").exists() and len(list((jdir / "shots").glob("*.png"))) == 2
    with pytest.raises(MediaError, match="retry"):
        pipe.run(job.job_id)
    images.on_call = None
    job = pipe.retry(job.job_id)
    assert job.status == "succeeded" and not (jdir / "cancel.request").exists()
    assert images.shot_calls == images.shots(story, [1, 3])  # each picture was made once
    pending = pipe.start(story)
    assert pipe.cancel(pending.job_id).status == "cancelled"
    assert pipe.cancel(job.job_id).status == "succeeded"  # a finished job stays as it is


def test_a_job_left_running_by_a_stopped_process_can_be_retried(story, tmp_path):
    pipe = MediaPipeline(media(tmp_path, timeout_s=5))
    job = pipe.start(story)
    job.status = "running"
    pipe.store.save(job)
    with pytest.raises(MediaError, match="still running"):
        pipe.retry(job.job_id)
    record = pipe.store.job_dir(job) / "job.json"
    data = json.loads(record.read_text(encoding="utf-8"))
    data["updated_at"] = "2020-01-01T00:00:00+00:00"
    record.write_text(json.dumps(data), encoding="utf-8")
    assert pipe.retry(job.job_id).status == "succeeded"


def test_job_gates_and_limits(story, tmp_path):
    pipe = MediaPipeline(media(tmp_path, max_scenes=2, max_scene_seconds=500))
    with pytest.raises(MediaGateError, match="STORY_MEDIA_REAL"):
        pipe.start(story, real=True)
    with pytest.raises(MediaError, match="at most 2 scenes"):
        pipe.start(story, scenes=[1, 2, 3])
    with pytest.raises(MediaError, match="longer than"):
        MediaPipeline(media(tmp_path, max_scene_seconds=5)).start(story)
    with pytest.raises(MediaError, match="stills or blender"):
        pipe.start(story, video="opengl")
    assert [s.name for s in pipe.start(story).steps] == list(STEPS)


def test_blender_mode_plans_a_render_or_names_what_is_missing(story, tmp_path):
    no_template = MediaPipeline(media(tmp_path))
    job = no_template.run(no_template.start(story, scenes=[1], video="blender"))
    assert job.status == "failed" and "STORY_BLENDER_TEMPLATE" in job.step("render").error
    pipe = MediaPipeline(media(tmp_path, blender_template=str(_template(tmp_path))))
    job = pipe.run(pipe.start(story, scenes=[1], video="blender"))
    status = {s.name: s.status for s in job.steps}
    assert job.status == "succeeded" and (status["images"], status["render"], status["compose"]) == \
        ("skipped", "planned", "planned")
    jdir = pipe.store.job_dir(job)
    plan = json.loads((jdir / "render" / job.scene_ids[0] / "render_plan.json").read_text(encoding="utf-8"))
    assert plan["command"][0] == "blender" and not (jdir / "render" / job.scene_ids[0] / "frames").exists()
    compose = json.loads((jdir / "compose" / f"{job.scene_ids[0]}.json").read_text(encoding="utf-8"))
    assert compose["mode"] == "frames" and "frame_%04d.png" in " ".join(compose["command"])


# --------------------------------------------------------------------------- independence and command line


def test_the_text_engine_never_imports_the_plugin():
    core = [p for p in (ROOT / "story_agent").rglob("*.py") if PLUGIN not in p.parents]
    assert not [p.name for p in core if "multimedia" in p.read_text(encoding="utf-8")]
    code = ("import sys, story_agent.engine, story_agent.cli, story_agent.web.app; "
            "print('story_agent.multimedia' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "False", out.stderr


def test_media_command_line(tmp_path, capsys):
    storage = JSONStorage(tmp_path / "saves")
    _, story = make_story(storage)
    settings = media(tmp_path)

    def run(*argv):
        code = media_cli.main(list(argv), settings=settings, storage=storage)
        return code, capsys.readouterr()

    code, out = run("doctor")
    assert code == 0 and "Nothing is run" in out.out and "real runs         off" in out.out
    code, out = run("schema")
    assert code == 0 and json.loads(out.out) == storyboard_schema()
    target = tmp_path / "board.json"
    code, out = run("storyboard", story.id, "--scenes", "1-2", "--out", str(target))
    assert code == 0 and "schema check passed" in out.out
    assert validate_storyboard(json.loads(target.read_text(encoding="utf-8"))) == []
    assert Storyboard.model_validate_json(target.read_text(encoding="utf-8")).story_id == story.id
    code, out = run("assets", story.id)
    assert code == 0 and "npc_old_marsh" in out.out
    rig = tmp_path / "rig.blend"
    rig.write_bytes(b"x")
    code, out = run("provide", story.id, "npc_old_marsh", "--file", str(rig), "--license", "Own work")
    assert code == 0 and "provided" in out.out
    code, out = run("start", story.id)
    assert code == 0 and "succeeded" in out.out and "dry run" in out.out
    job_id = re.search(r"job_[0-9a-f]{12}", out.out).group(0)
    for command in ("status", "cancel", "retry"):
        code, out = run(command, job_id)
        assert code == 0 and job_id in out.out
    code, out = run("jobs", story.id)
    assert code == 0 and job_id in out.out
    code, out = run("start", story.id, "--real")
    assert code == 1 and "STORY_MEDIA_REAL" in out.err
    code, out = run("storyboard", "nostory")
    assert code == 1 and "Cannot load story" in out.err
    code, out = run("status", "job_../../etc")
    assert code == 1


def test_media_settings_come_from_the_environment(monkeypatch, tmp_path):
    for name, value in {"STORY_MEDIA_DIR": str(tmp_path / "m"), "STORY_MEDIA_REAL": "true",
                        "STORY_BLENDER_PATH": r"D:\Blender\blender.exe", "STORY_MEDIA_TIMEOUT": "99999999",
                        "STORY_MEDIA_MAX_SCENES": "3", "STORY_TTS_PROVIDER": "Mock"}.items():
        monkeypatch.setenv(name, value)
    s = MediaSettings.from_env(tmp_path / "no.env")
    assert (s.media_dir, s.real, s.allow_upload, s.blender_path) == (tmp_path / "m", True, False,
                                                                     r"D:\Blender\blender.exe")
    assert s.timeout_s == 6 * 3600 and s.max_scenes == 3 and s.speech_provider == "mock"
    assert MediaSettings().real is False and MediaSettings().allow_upload is False
