"""Command line of the media plugin: python -m story_agent.multimedia <command>.

    doctor                         settings, gates, and whether Blender and FFmpeg are configured
    schema [--out FILE]            the storyboard JSON Schema
    storyboard STORY [--version N] [--scenes 1,3-4] [--out FILE]
    assets STORY                   update and list the branch's asset manifest
    provide STORY ASSET --file PATH --license TEXT [--blend-object NAME]
    start STORY [--version N] [--scenes ...] [--video stills|blender] [--real] [--no-run]
    run | cancel | retry | status JOB
    jobs [STORY]

Stories are read through the configured story store and never written. Media go to STORY_MEDIA_DIR.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from .. import branching
from .assets import load_manifest, manifest_path, provide_asset, save_manifest, update_manifest
from .common import MediaError, MediaSettings
from .jobs import MediaPipeline, describe
from .storyboard import StoryboardError, StoryboardGenerator, storyboard_schema, validate_storyboard


def parse_scenes(text: str | None) -> list[int] | None:
    """"1,3-5" -> [1, 3, 4, 5]."""
    if not text:
        return None
    out: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    if len(out) > 1000:
        raise ValueError("too many scenes")
    return out


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m story_agent.multimedia",
                                description="Storyboards and media for committed scenes (optional plugin).")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="settings, gates and tools")
    s = sub.add_parser("schema", help="print or write the storyboard JSON Schema")
    s.add_argument("--out")
    s = sub.add_parser("storyboard", help="the storyboard JSON of committed scenes")
    s.add_argument("story")
    s.add_argument("--version", type=int)
    s.add_argument("--scenes")
    s.add_argument("--out")
    s = sub.add_parser("assets", help="update and list the branch's asset manifest")
    s.add_argument("story")
    s = sub.add_parser("provide", help="record an owner-provided local file for an asset")
    s.add_argument("story")
    s.add_argument("asset")
    s.add_argument("--file", required=True)
    s.add_argument("--license", required=True)
    s.add_argument("--blend-object", default="")
    s = sub.add_parser("start", help="create a media job (and run it)")
    s.add_argument("story")
    s.add_argument("--version", type=int)
    s.add_argument("--scenes")
    s.add_argument("--video", choices=("stills", "blender"), default="stills")
    s.add_argument("--real", action="store_true", help="run Blender/FFmpeg/real providers (needs STORY_MEDIA_REAL)")
    s.add_argument("--no-run", action="store_true")
    for name in ("run", "cancel", "retry", "status"):
        sub.add_parser(name).add_argument("job")
    s = sub.add_parser("jobs", help="list media jobs")
    s.add_argument("story", nargs="?")
    return p


def _storage() -> Any:
    from ..config import Settings
    from ..storage import create_storage

    return create_storage(Settings.from_env())


def main(argv: list[str] | None = None, *, settings: MediaSettings | None = None, storage: Any = None,
         pipeline: MediaPipeline | None = None) -> int:
    args = _parser().parse_args(argv)
    settings = settings or MediaSettings.from_env()

    def story(story_id: str):
        try:
            return (storage or _storage()).load(story_id)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise MediaError(f"Cannot load story {story_id!r}: {exc}") from None

    try:
        if args.command == "doctor":
            print(f"media folder      {settings.media_dir}")
            print(f"real runs         {'on' if settings.real else 'off'} (STORY_MEDIA_REAL)")
            print(f"uploads           {'allowed' if settings.allow_upload else 'off'} (STORY_MEDIA_ALLOW_UPLOAD)")
            print(f"providers         image={settings.image_provider} speech={settings.speech_provider} "
                  f"sound={settings.sound_provider}")
            blender = settings.blender_path
            print(f"Blender           {blender or '(not set: STORY_BLENDER_PATH)'}"
                  + ("" if not blender else "  found" if Path(blender).is_file() else "  NOT FOUND"))
            template = settings.blender_template
            print(f"scene template    {template or '(not set: STORY_BLENDER_TEMPLATE)'}"
                  + ("" if not template else "  found" if Path(template).is_file() else "  NOT FOUND"))
            ffmpeg = settings.ffmpeg_path or shutil.which("ffmpeg") or ""
            print(f"FFmpeg            {ffmpeg or '(not found: STORY_FFMPEG_PATH)'}")
            print("Nothing is run by this command.")
            return 0
        if args.command == "schema":
            text = json.dumps(storyboard_schema(), indent=2, ensure_ascii=False) + "\n"
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
                print(f"Wrote {args.out}")
            else:
                print(text, end="")
            return 0
        if args.command == "storyboard":
            board = StoryboardGenerator(story(args.story)).build(version=args.version,
                                                                 scenes=parse_scenes(args.scenes))
            data = board.model_dump(mode="json")
            problems = validate_storyboard(data)
            if problems:
                raise MediaError("The storyboard failed its schema check: " + "; ".join(problems[:3]))
            text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
                print(f"Wrote {args.out}: {len(board.scenes)} scene(s), "
                      f"{sum(len(s.shots) for s in board.scenes)} shot(s); schema check passed.")
            else:
                print(text, end="")
            return 0
        if args.command in ("assets", "provide"):
            st = story(args.story)
            path = manifest_path(settings.media_dir, branching.asset_namespace(st))
            manifest = update_manifest(st, load_manifest(path))
            if args.command == "provide":
                asset = provide_asset(manifest, args.asset, args.file, license=args.license,
                                      blend_object=args.blend_object)
                print(f"Recorded {asset.asset_id} v{asset.version} ({asset.license}).")
            save_manifest(path, manifest)
            for a in manifest.assets:
                print(f"{a.asset_id:<28} {a.kind:<9} v{a.version:<3} {a.source:<11} "
                      f"{len(a.files)} file(s){'  retired' if a.retired else ''}")
            print(f"Manifest: {path}")
            return 0
        pipe = pipeline or MediaPipeline(settings)
        if args.command == "start":
            job = pipe.start(story(args.story), scenes=parse_scenes(args.scenes), version=args.version,
                             video=args.video, real=args.real)
            if not args.no_run:
                job = pipe.run(job)
        elif args.command == "run":
            job = pipe.run(args.job)
        elif args.command == "cancel":
            job = pipe.cancel(args.job)
        elif args.command == "retry":
            job = pipe.retry(args.job)
        elif args.command == "status":
            job = pipe.store.load(args.job)
        else:  # jobs
            namespace = branching.asset_namespace(story(args.story)) if args.story else None
            jobs = pipe.store.list(namespace)
            for j in jobs:
                print(describe(j).splitlines()[0])
            if not jobs:
                print("No media jobs.")
            return 0
        print(describe(job))
        print(f"Folder: {pipe.store.job_dir(job)}")
        return 1 if job.status == "failed" else 0
    except (MediaError, StoryboardError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
