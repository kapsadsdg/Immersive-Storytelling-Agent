"""The asset manifest of one branch: characters, locations, voices and sound cues (roadmap 7.2).

An asset's id never changes (characters use their stable state id, `protagonist` for the protagonist;
locations `loc_<slug>`; voices `voice_<character id>`; sound cues the storyboard's cue names). Its version
changes only when the public description it was made from changes; then its placeholder files must be made
again. Assets the story no longer uses are marked `retired`, never removed.

Only public information goes into the manifest (names, roles, public descriptions). Placeholder files are
made on this machine by a local provider. An owner-provided asset is a local file with a stated license; it is
recorded by path and checksum, never downloaded, copied off the machine or replaced by the generator.
"""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field

from .. import branching
from ..models import Story, npc_id, utc_now
from .common import MediaError, namespace_path, safe_name, sha256_bytes, sha256_file, write_json_atomic
from .storyboard import MUSIC_CUES, Storyboard, location_id

MANIFEST_FORMAT = "immersive-storyteller-assets"
PLACEHOLDER_LICENSE = "Placeholder made on this machine by a mock provider; contains no third-party material."

AssetKind = Literal["character", "location", "voice", "music", "ambience", "sfx"]
AssetSource = Literal["placeholder", "provided", "generated"]


class AssetFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str  # relative to the branch's media folder, or an absolute local path for an owner-provided file
    sha256: str
    bytes: int
    media_type: str
    provider: str


class Asset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str
    kind: AssetKind
    name: str
    version: int = Field(default=1, ge=1)
    fingerprint: str  # sha256 of the public description the asset is made from
    description: str = ""  # public description only
    source: AssetSource = "placeholder"
    license: str = PLACEHOLDER_LICENSE
    files: list[AssetFile] = Field(default_factory=list)
    blend_object: str = ""  # owner-provided character or location: its object or collection in the .blend
    params: dict[str, str] = Field(default_factory=dict)  # e.g. the pitch of a mock voice
    retired: bool = False
    updated_at: str = Field(default_factory=utc_now)


class AssetManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["immersive-storyteller-assets"] = MANIFEST_FORMAT
    format_version: Literal[1] = 1
    story_id: str
    branch_id: str
    lineage_id: str
    namespace: str
    story_version: int
    assets: list[Asset] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now)

    def get(self, asset_id: str) -> Asset | None:
        return next((a for a in self.assets if a.asset_id == asset_id), None)

    def active_ids(self) -> set[str]:
        return {a.asset_id for a in self.assets if not a.retired}


def _fingerprint(*parts: str) -> str:
    return sha256_bytes("\x1f".join(parts).encode("utf-8"))


def _asset(asset_id: str, kind: str, name: str, *public: str, description: str = "",
           params: dict[str, str] | None = None) -> Asset:
    safe_name(asset_id, "asset id")
    return Asset(asset_id=asset_id, kind=kind, name=name, description=description,
                 fingerprint=_fingerprint(kind, asset_id, name, *public), params=params or {})


def voice_pitch(asset_id: str) -> int:
    """A stable pitch for a mock voice, so each character sounds different and always the same."""
    return 110 + int(sha256_bytes(asset_id.encode("utf-8"))[:4], 16) % 160


def desired_assets(story: Story, storyboard: Storyboard | None = None) -> list[Asset]:
    """The assets the story needs now, each at version 1, in a fixed order."""
    out: list[Asset] = []
    p = story.protagonist
    out.append(_asset("protagonist", "character", p.name, p.role, p.description, description=p.description))
    ids = {c.name.casefold(): c.id for c in story.state.characters if c.id}
    taken = set(ids.values())
    people: list[tuple[str, str]] = [("protagonist", p.name)]
    for c in story.characters:
        cid = ids.get(c.name.casefold()) or npc_id(c.name, taken)
        taken.add(cid)
        people.append((cid, c.name))
        out.append(_asset(cid, "character", c.name, c.role, c.description, description=c.description))
    cast_names = {c.name.casefold() for c in story.characters} | {p.name.casefold()}
    for c in story.state.characters:  # met later: only the name is public and stable
        if c.name.casefold() not in cast_names and c.id:
            people.append((c.id, c.name))
            out.append(_asset(c.id, "character", c.name))
            cast_names.add(c.name.casefold())
    if storyboard is not None:
        for scene in storyboard.scenes:
            for ref in scene.characters:
                if ref.name.casefold() not in cast_names:
                    people.append((ref.id, ref.name))
                    out.append(_asset(ref.id, "character", ref.name))
                    cast_names.add(ref.name.casefold())
    out.append(_asset("voice_narrator", "voice", "Narrator", params={"pitch_hz": "150"}))
    for cid, name in people:
        vid = f"voice_{cid}"
        out.append(_asset(vid, "voice", f"Voice of {name}", params={"pitch_hz": str(voice_pitch(vid))}))
    places = {}
    for loc in story.world.locations:
        places[location_id(loc.name)] = _asset(location_id(loc.name), "location", loc.name, loc.description,
                                               description=loc.description)
    if storyboard is not None:
        for scene in storyboard.scenes:
            if scene.location_id not in places:
                places[scene.location_id] = _asset(scene.location_id, "location", scene.location or "Unknown place")
    out += list(places.values())
    cues: dict[str, str] = {c: "music" for c in MUSIC_CUES}
    if storyboard is not None:
        for scene in storyboard.scenes:
            for cue in scene.sound:
                cues.setdefault(cue.cue, cue.kind)
    out += [_asset(cue, kind, cue.split("_", 1)[1].replace("_", " ")) for cue, kind in cues.items()]
    return out


def update_manifest(story: Story, previous: AssetManifest | None = None,
                    storyboard: Storyboard | None = None) -> AssetManifest:
    """The manifest for the story now. Ids and versions of unchanged assets stay; a changed description bumps
    the version (and drops the old placeholder files); owner-provided assets are kept as they are; assets no
    longer needed are retired, never removed."""
    namespace = branching.asset_namespace(story)
    if previous is not None and previous.namespace != namespace:
        raise MediaError(f"The asset manifest belongs to {previous.namespace}, not to {namespace}: "
                         "branches never share media.")
    fresh = {a.asset_id: a for a in desired_assets(story, storyboard)}
    out: list[Asset] = []
    for old in (previous.assets if previous else []):
        new = fresh.pop(old.asset_id, None)
        if new is None:
            out.append(old if old.retired else old.model_copy(update={"retired": True, "updated_at": utc_now()}))
        elif old.source == "provided" or old.fingerprint == new.fingerprint:
            out.append(old.model_copy(update={"retired": False}) if old.retired else old)
        else:
            out.append(new.model_copy(update={"version": old.version + 1}))
    out += list(fresh.values())
    return AssetManifest(story_id=story.id, branch_id=story.branch_id, lineage_id=story.lineage_id or story.id,
                         namespace=namespace, story_version=story.version, assets=out)


def manifest_path(media_dir: Path, namespace: str) -> Path:
    return namespace_path(media_dir, namespace) / "assets.json"


def load_manifest(path: Path) -> AssetManifest | None:
    if not path.exists():
        return None
    try:
        return AssetManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (ValueError, TypeError) as exc:
        raise MediaError(f"The asset manifest {path} is not valid ({type(exc).__name__}).") from None


def save_manifest(path: Path, manifest: AssetManifest) -> None:
    write_json_atomic(path, manifest.model_dump(mode="json"))


def provide_asset(manifest: AssetManifest, asset_id: str, file: str | Path, *, license: str,
                  blend_object: str = "") -> Asset:
    """Record an owner-provided local file for an asset (a .blend rig, a portrait, a recorded voice). The file
    stays where it is; only its path, size and checksum are recorded."""
    asset = manifest.get(asset_id)
    if asset is None:
        known = ", ".join(sorted(manifest.active_ids())) or "none"
        raise MediaError(f"No asset {asset_id!r} in this branch's manifest (assets: {known}).")
    if not license.strip():
        raise MediaError("State the license of the asset (for example \"own work\" or \"CC BY 4.0, <author>\").")
    if "://" in str(file):
        raise MediaError("Assets are local files; nothing is downloaded.")
    path = Path(file).expanduser().resolve()
    if not path.is_file():
        raise MediaError(f"No file at {path}.")
    record = AssetFile(path=str(path), sha256=sha256_file(path), bytes=path.stat().st_size,
                       media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                       provider="owner")
    changed = asset.source != "provided" or [f.sha256 for f in asset.files] != [record.sha256]
    updated = asset.model_copy(update={
        "source": "provided", "license": license.strip(), "files": [record], "blend_object": blend_object.strip(),
        "version": asset.version + 1 if changed else asset.version, "retired": False, "updated_at": utc_now()})
    manifest.assets = [updated if a.asset_id == asset_id else a for a in manifest.assets]
    return updated


def fill_placeholders(manifest: AssetManifest, folder: Path, image_provider: Any,
                      should_stop: Callable[[], bool] = lambda: False) -> list[str]:
    """Make a placeholder picture for every character and location that has no file for its current version.
    Returns the relative paths written. Stops between files when asked to."""
    from .providers import ImageRequest

    written = []
    for i, asset in enumerate(manifest.assets):
        if asset.retired or asset.source != "placeholder" or asset.kind not in ("character", "location"):
            continue
        rel = f"assets/{asset.asset_id}/v{asset.version}.png"
        if asset.files and asset.files[0].path == rel and (folder / rel).is_file():
            continue
        if should_stop():
            break
        prompt = f"{asset.kind}: {asset.name}. {asset.description}".strip()
        produced = image_provider.generate(ImageRequest(key=f"{asset.asset_id}-v{asset.version}", prompt=prompt),
                                           folder / rel)
        manifest.assets[i] = asset.model_copy(update={"files": [AssetFile(
            path=rel, sha256=produced.sha256, bytes=produced.bytes, media_type=produced.media_type,
            provider=produced.provider)]})
        written.append(rel)
    return written
