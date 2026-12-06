"""Render one storyboard scene inside Blender, without a window (roadmap 7.4).

    blender -b <scene.blend> --python-exit-code 1 -P render_scene.py -- --spec render_spec.json --out <frames>

render_spec.json is written by story_agent.multimedia.blender_renderer from a SceneSpec and a scene template.
This script only arranges what the .blend already contains: it cuts between existing cameras with timeline
markers, shows one light collection and one set collection per shot, puts existing character objects on
existing marks and plays their existing actions. It never creates models, rigs or animation. Anything the spec
names that the .blend lacks stops the script with exit code 2 and the list of what is missing.

Only the standard library is used outside main(); `bpy` exists only inside Blender. This script is not run by
the test suite (Blender is not required); its pure functions are.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args(argv: list[str]) -> argparse.Namespace:
    """The arguments after "--" (Blender keeps everything before it for itself)."""
    args = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(prog="render_scene.py")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    return parser.parse_args(args)


def required_names(spec: dict) -> dict[str, set[str]]:
    """Every object, collection and action the spec uses, by kind."""
    need: dict[str, set[str]] = {"objects": set(), "collections": set(), "actions": set()}
    for shot in spec["shots"]:
        need["objects"].add(shot["camera"])
        need["collections"].update((shot["light"], shot["location"]))
        for c in shot["characters"]:
            need["objects"].update((c["object"], c["mark"]))
            need["actions"].add(c["action"])
    return need


def missing_names(spec: dict, available: dict[str, set[str]]) -> list[str]:
    need = required_names(spec)
    return [f"{kind[:-1]} {name}" for kind in ("objects", "collections", "actions")
            for name in sorted(need[kind] - available.get(kind, set()))]


def main(argv: list[str] | None = None) -> None:
    import bpy  # available only inside Blender

    args = parse_args(sys.argv if argv is None else argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    available = {"objects": set(bpy.data.objects.keys()), "collections": set(bpy.data.collections.keys()),
                 "actions": set(bpy.data.actions.keys())}
    missing = missing_names(spec, available)
    if missing:
        print("The .blend lacks: " + "; ".join(missing), file=sys.stderr)
        sys.exit(2)

    scene = bpy.context.scene
    render = scene.render
    render.resolution_x, render.resolution_y, render.resolution_percentage = spec["width"], spec["height"], 100
    render.fps = spec["fps"]
    if spec.get("engine"):
        render.engine = spec["engine"]
    render.image_settings.file_format = "PNG"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    render.filepath = str(out / "frame_")
    scene.frame_start, scene.frame_end = 1, spec["frame_count"]
    # Cuts, not slides: new keys hold their value until the next shot.
    bpy.context.preferences.edit.keyframe_new_interpolation_type = "CONSTANT"
    scene.timeline_markers.clear()

    switchable = {name for shot in spec["shots"] for name in (shot["light"], shot["location"])}
    actors = {c["object"] for shot in spec["shots"] for c in shot["characters"]}
    for shot in spec["shots"]:
        start = shot["frame_start"]
        marker = scene.timeline_markers.new(shot["shot_id"], frame=start)
        marker.camera = bpy.data.objects[shot["camera"]]
        for name in switchable:
            hidden = name not in (shot["light"], shot["location"])
            for ob in bpy.data.collections[name].all_objects:
                ob.hide_render = hidden
                ob.keyframe_insert("hide_render", frame=start)
        on_screen = {c["object"]: c for c in shot["characters"]}
        for name in actors:
            ob = bpy.data.objects[name]
            ob.hide_render = name not in on_screen
            ob.keyframe_insert("hide_render", frame=start)
            if name in on_screen:
                c = on_screen[name]
                ob.location = bpy.data.objects[c["mark"]].location.copy()
                ob.keyframe_insert("location", frame=start)
                data = ob.animation_data or ob.animation_data_create()
                track = data.nla_tracks.new()
                track.name = shot["shot_id"]
                action = bpy.data.actions[c["action"]]
                track.strips.new(action.name, start, action)
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
