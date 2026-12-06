"""Storyboards: committed scenes as structured SceneSpec / ShotSpec JSON (roadmap 7.1).

The StoryboardGenerator is deterministic (rules, no model call) and reads only what the player has already
seen: the committed scene text, the public cast (name, role), the public world (locations) and the state the
scene was committed in (location, time, who was present, tension). It never reads secrets, private
knowledge, memories, plans, the outline ahead, plot nodes or scheduled world events.

Each scene is taken from the version that committed it: the first restore point whose scene count includes it
(`Checkpoint.segments_len`), with the state rebuilt by replaying the event log to that point. Saves migrated
from before stage 5 have restore points only from their migration on; their earlier scenes are marked
`state_exact: false` and use only what the scene text itself names.

`storyboard_schema()` is the JSON Schema of the file (also in docs/schemas/storyboard.schema.json);
`validate_storyboard()` checks a file against it and against the rules a schema cannot express (timing,
unique ids, references).
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .. import branching
from ..models import Story, StoryState, npc_id
from ..state_reducer import apply_events
from .common import MediaError, sha256_bytes

FORMAT = "immersive-storyteller-storyboard"
FORMAT_VERSION = 1
GENERATOR = "rules-v1"

WORDS_PER_SECOND = 2.5  # a calm reading pace
SHOT_PAUSE_MS = 500
MIN_SHOT_MS, MAX_SHOT_MS = 2000, 90000  # a shot lasts as long as its reading (90 s is only a safety bound)
MAX_SHOTS = 12
MIN_SHOT_WORDS = 12  # shorter paragraphs join a neighbouring shot
MAX_SUBTITLE = 84  # characters per cue (two lines of 42)
SFX_MS = 1500

ShotKind = Literal["establishing", "wide", "medium", "close_up", "over_shoulder", "insert"]
LightingPreset = Literal["dawn", "day", "dusk", "night", "interior", "storm", "unknown"]
Mood = Literal["calm", "tense", "climax"]


class StoryboardError(MediaError):
    """The storyboard cannot be built (unknown version or scene)."""


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CastRef(_Spec):
    """A character in a scene: public information only."""

    id: str = Field(min_length=1)
    name: str
    role: str  # "protagonist", the cast role, or "" for someone met later


class Camera(_Spec):
    slot: str = Field(min_length=1)  # the camera of a scene template: cam_<framing>
    framing: ShotKind
    angle: Literal["eye", "high", "low"]
    movement: Literal["static", "pan", "push_in", "pull_out", "handheld"]
    subject_id: str  # a character id or the location id


class Lighting(_Spec):
    preset: LightingPreset
    key: Literal["soft", "hard", "low"]
    contrast: Literal["low", "medium", "high"]


class DialogueLine(_Spec):
    speaker_id: str = Field(min_length=1)  # a character id, or "unknown"
    speaker: str
    text: str = Field(min_length=1)


class ShotSpec(_Spec):
    shot_id: str = Field(min_length=1)
    index: int = Field(ge=1)
    start: float = Field(ge=0)  # seconds from the start of the scene
    duration: float = Field(gt=0)
    camera: Camera
    character_ids: list[str]
    action: str  # what happens on screen (narration without the spoken lines)
    animation: Literal["idle", "talk", "walk", "gesture"]  # an existing action of the template, by name
    narration: str
    dialogue: list[DialogueLine]
    key_moment: bool


class SoundCue(_Spec):
    kind: Literal["music", "ambience", "sfx"]
    cue: str = Field(min_length=1)  # an asset id of the manifest: music_calm, amb_sea, sfx_bell, ...
    start: float = Field(ge=0)
    duration: float = Field(gt=0)
    volume: float = Field(ge=0, le=1)
    shot_id: str  # "" for cues that span the scene


class SubtitleCue(_Spec):
    index: int = Field(ge=1)
    start: float = Field(ge=0)
    end: float = Field(gt=0)
    shot_id: str = Field(min_length=1)
    speaker_id: str = Field(min_length=1)  # "narrator" or a character id
    text: str = Field(min_length=1)


class SceneSpec(_Spec):
    scene_id: str = Field(min_length=1)  # sc<position>_<digest>: changes when the scene's text changes
    segment_index: int = Field(ge=1)  # the scene's position in the story (1 = the opening)
    kind: Literal["opening", "advance", "revision", "ending"]
    turn: int = Field(ge=0)
    story_version: int = Field(ge=0)  # the committed version that added this scene (0 = unknown)
    state_exact: bool  # false: no restore point of that version (an old save); only the text was used
    location_id: str = Field(min_length=1)
    location: str
    time: str
    lighting: Lighting
    mood: Mood
    tension: int = Field(ge=0, le=10)
    character_ids: list[str]
    characters: list[CastRef]
    shots: list[ShotSpec] = Field(min_length=1)
    duration: float = Field(gt=0)
    sound: list[SoundCue]
    subtitles: list[SubtitleCue]
    source_digest: str = Field(min_length=64, max_length=64)  # sha256 of the scene text


class Storyboard(_Spec):
    format: Literal["immersive-storyteller-storyboard"] = FORMAT
    format_version: Literal[1] = FORMAT_VERSION
    generator: str = GENERATOR
    story_id: str
    branch_id: str
    lineage_id: str
    namespace: str  # branching.asset_namespace: where this branch's media belong
    story_version: int = Field(ge=0)  # the version the storyboard was built from
    title: str
    language: str
    scenes: list[SceneSpec]


# --------------------------------------------------------------------------- rules

_QUOTE = re.compile(r'"([^"]+)"|“([^”]+)”|「([^」]+)」')
_CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")
_MOTION = re.compile(r"\b(walk|walks|walked|climb|climbs|climbed|run|runs|ran|step|steps|stepped|cross|crosses|"
                     r"crossed|hurry|hurries|follow|follows|enter|enters|entered|leave|leaves|left)\b", re.I)
_TIME = [("dawn", r"\b(dawn|sunrise|daybreak|first light)\b"),
         ("dusk", r"\b(dusk|sunset|twilight|evening)\b"),
         ("night", r"\b(night|midnight|dark|small hours)\b"),
         ("day", r"\b(day|morning|noon|midday|afternoon)\b")]
_YOU_SAY = re.compile(r"\b(you|I)\s+(say|said|ask|asked|whisper\w*|repl\w+|call\w*|shout\w*|answer\w*|"
                      r"murmur\w*|tell|told)\b", re.I)
_STORM = re.compile(r"\b(storm|thunder|lightning|gale)\b", re.I)
_INTERIOR = re.compile(r"\b(room|hall|house|inn|tavern|cellar|chamber|office|library|kitchen|cabin|shop|study|"
                       r"church|chapel|temple)\b", re.I)
_AMBIENCE = [("amb_rain", r"\b(rain|storm|downpour)\b"),
             ("amb_sea", r"\b(harbou?r|sea|dock|docks|ship|wave|waves|shore|beach|pier|port)\b"),
             ("amb_forest", r"\b(forest|wood|woods|tree|trees|grove)\b"),
             ("amb_town", r"\b(street|streets|city|market|town|square|village)\b"),
             ("amb_fire", r"\b(fire|hearth|fireplace|campfire)\b"),
             ("amb_wind", r"\b(wind|moor|cliff|mountain|tower)\b")]
_SFX = [("sfx_bell", r"\bbells?\b"), ("sfx_door", r"\bdoors?\b"), ("sfx_footsteps", r"\b(footsteps?|steps)\b"),
        ("sfx_thunder", r"\bthunder\b"), ("sfx_creak", r"\b(creaks?|creaking|rope)\b"),
        ("sfx_gulls", r"\bgulls?\b"), ("sfx_knock", r"\bknocks?\b"), ("sfx_glass", r"\b(glass|shatter\w*)\b"),
        ("sfx_splash", r"\b(splash\w*|water)\b"), ("sfx_blade", r"\b(sword|blade|knife)\b")]
MUSIC_CUES = ("music_calm", "music_tense", "music_climax")
AMBIENCE_CUES = tuple(c for c, _ in _AMBIENCE) + ("amb_room",)
SFX_CUES = tuple(c for c, _ in _SFX)


def mood_for(tension: int) -> Mood:
    """The same bands as the web page's music: calm below 4, tense from 4, climax from 8."""
    return "climax" if tension >= 8 else "tense" if tension >= 4 else "calm"


def slug(name: str) -> str:
    return re.sub(r"\W+", "_", name.strip().casefold()).strip("_")[:40] or "x"


def location_id(name: str) -> str:
    return f"loc_{slug(name)}"


def clean_text(text: str) -> str:
    return " ".join(text.replace("**", "").split())


def _seconds(ms: int) -> float:
    return round(ms / 1000, 3)


def _mentions(text: str, name: str) -> bool:
    return bool(name.strip()) and re.search(rf"(?<!\w){re.escape(name.strip())}(?!\w)", text, re.I) is not None


def word_count(text: str) -> float:
    """Words for timing; a CJK character counts as half a word (they are read about twice as fast)."""
    return len(_CJK.sub(" ", text).split()) + len(_CJK.findall(text)) / 2


def _chunks(text: str, limit: int = MAX_SUBTITLE) -> list[str]:
    """Split text into subtitle-sized pieces at sentence, then word, boundaries (long runs without spaces,
    as in Chinese, at the limit)."""
    out: list[str] = []
    for sentence in _SENTENCE.split(text.strip()):
        words, line = [], ""
        for word in sentence.split():
            words += [word[i:i + limit] for i in range(0, len(word), limit)]
        for word in words:
            if line and len(line) + 1 + len(word) > limit:
                out.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        if line:
            out.append(line)
    return out


def _pieces(paragraph: str) -> list[tuple[str, str]]:
    """The paragraph in reading order as (who, text): who is "" for narration, "q" for a quoted line."""
    out, pos = [], 0
    for m in _QUOTE.finditer(paragraph):
        before = paragraph[pos:m.start()].strip()
        if before:
            out.append(("", before))
        out.append(("q", next(g for g in m.groups() if g).strip()))
        pos = m.end()
    rest = paragraph[pos:].strip()
    if rest:
        out.append(("", rest))
    return [(who, clean_text(t)) for who, t in out if clean_text(t)]


def group_paragraphs(paragraphs: list[str], limit: int = MAX_SHOTS) -> list[list[str]]:
    """Paragraphs grouped into at most `limit` shots in reading order: very short paragraphs join their smaller
    neighbour, then the adjacent pair with the fewest words merges until the shots fit. No paragraph is lost."""
    groups = [[p] for p in paragraphs]
    words = [word_count(clean_text(p)) for p in paragraphs]

    def merge(i: int) -> None:
        groups[i] += groups.pop(i + 1)
        words[i] += words.pop(i + 1)

    while len(groups) > 1 and min(words) < MIN_SHOT_WORDS:
        j = words.index(min(words))
        merge(0 if j == 0 else j - 1 if j == len(groups) - 1 or words[j - 1] <= words[j + 1] else j)
    while len(groups) > limit:
        merge(min(range(len(groups) - 1), key=lambda i: words[i] + words[i + 1]))
    return groups


class StoryboardGenerator:
    """Builds a Storyboard from a committed story. Reads the story; never changes or saves it."""

    def __init__(self, story: Story):
        self.story = story

    # ------------------------------------------------------------------ public

    def build(self, *, version: int | None = None, scenes: list[int] | None = None) -> Storyboard:
        """The storyboard of the story as committed at `version` (default: the current version), for the
        scenes at the given 1-based positions (default: all)."""
        story = self.story
        if version is not None and version != story.version:
            try:
                story = branching.restore(story, version)
            except branching.BranchError as exc:
                raise StoryboardError(str(exc)) from None
        if not story.segments:
            raise StoryboardError(f"Story {story.id} has no committed scene yet.")
        wanted = sorted(set(scenes)) if scenes else list(range(1, len(story.segments) + 1))
        bad = [i for i in wanted if not 1 <= i <= len(story.segments)]
        if bad:
            raise StoryboardError(f"Story {story.id} has scenes 1-{len(story.segments)} at version "
                                  f"{story.version}; there is no scene {bad[0]}.")
        states = self._scene_states(story, max(wanted))
        specs, previous_location = [], None
        for i in range(1, max(wanted) + 1):
            version_i, state = states[i - 1]
            loc_id, loc_name = self._location(story, i, state)
            if i in wanted:
                specs.append(self._scene(story, i, version_i, state, loc_id, loc_name,
                                         new_location=loc_id != previous_location))
            previous_location = loc_id
        return Storyboard(story_id=story.id, branch_id=story.branch_id, lineage_id=story.lineage_id or story.id,
                          namespace=branching.asset_namespace(story), story_version=story.version,
                          title=story.world.title, language=story.world.language, scenes=specs)

    # ------------------------------------------------------------------ state per scene

    @staticmethod
    def _scene_states(story: Story, upto: int) -> list[tuple[int, StoryState | None]]:
        """(committing version, state after it) for scenes 1..upto, replaying the event log incrementally."""
        first_cp = {}
        for cp in story.checkpoints:
            first_cp.setdefault(cp.segments_len, cp)
        out: list[tuple[int, StoryState | None]] = []
        state, applied = story.initial_state, 0
        for i in range(1, upto + 1):
            cp = first_cp.get(i)
            if cp is None or state is None or cp.event_log_len < applied or cp.event_log_len > len(story.event_log):
                exact = i == len(story.segments) and story.checkpoints and \
                    story.checkpoints[-1].segments_len == i and story.version == story.checkpoints[-1].version
                out.append((story.version if exact else 0, story.state if exact else None))
                continue
            state = apply_events(state, story.event_log[applied:cp.event_log_len])
            applied = cp.event_log_len
            out.append((cp.version, state))
        return out

    @staticmethod
    def _location(story: Story, index: int, state: StoryState | None) -> tuple[str, str]:
        places = list(story.world.locations)
        if state is not None and state.location.strip():
            name = state.location.strip()
            for loc in places:
                if loc.name.casefold() == name.casefold():
                    return location_id(loc.name), loc.name
            for loc in places:
                if loc.name.casefold() in name.casefold() or name.casefold() in loc.name.casefold():
                    return location_id(loc.name), loc.name
            return location_id(name), name
        text = story.segments[index - 1].text
        for loc in places:
            if _mentions(text, loc.name):
                return location_id(loc.name), loc.name
        return "loc_unknown", ""

    # ------------------------------------------------------------------ one scene

    def _cast(self, story: Story, state: StoryState | None, text: str) -> list[CastRef]:
        roles = {c.name.casefold(): c.role for c in story.characters}
        ids = {c.name.casefold(): c.id for c in (state.characters if state else story.state.characters) if c.id}
        cast = [CastRef(id="protagonist", name=story.protagonist.name, role="protagonist")]
        names: list[str] = list(state.present_characters) if state else []
        known = [c.name for c in story.characters] + [c.name for c in (state or story.state).characters]
        names += [n for n in known if _mentions(text, n)]
        seen = {story.protagonist.name.casefold()}
        taken = set(ids.values())
        for name in names:
            key = name.strip().casefold()
            if not key or key in seen:
                continue
            seen.add(key)
            cid = ids.get(key) or npc_id(name, taken)
            cast.append(CastRef(id=cid, name=name.strip(), role=roles.get(key, "")))
        return cast

    @staticmethod
    def _lighting(state: StoryState | None, location: str, text: str) -> Lighting:
        tension = state.tension if state else 3
        when = state.time if state else ""
        preset: str = "unknown"
        if _STORM.search(text):
            preset = "storm"
        else:
            for name, pattern in _TIME:
                if re.search(pattern, when, re.I):
                    preset = name
                    break
            if preset == "unknown" and _INTERIOR.search(location):
                preset = "interior"
        key = "low" if preset in ("night", "storm") else "hard" if preset == "day" else "soft"
        contrast = "high" if tension >= 8 else "medium" if tension >= 4 else "low"
        return Lighting(preset=preset, key=key, contrast=contrast)

    def _scene(self, story: Story, index: int, version: int, state: StoryState | None, loc_id: str,
               loc_name: str, *, new_location: bool) -> SceneSpec:
        segment = story.segments[index - 1]
        raw = segment.text
        digest = sha256_bytes(raw.encode("utf-8"))
        scene_id = f"sc{index:03d}_{digest[:8]}"
        cast = self._cast(story, state, raw)
        tension = max(0, min(10, state.tension if state else 3))
        lighting = self._lighting(state, loc_name, raw)
        groups = group_paragraphs([p for p in re.split(r"\n\s*\n", raw) if clean_text(p)] or [raw])

        shots: list[ShotSpec] = []
        subtitles: list[SubtitleCue] = []
        sound: list[SoundCue] = []
        start_ms = 0
        last_speaker: CastRef | None = None
        for k, group in enumerate(groups):
            shot_id = f"{scene_id}-sh{k + 1:02d}"
            paragraph = "\n\n".join(group)
            # Who speaks a quoted line: the protagonist when the paragraph says "you say/ask...", else the first
            # character the paragraph names, else the last one who spoke. A best guess, made by rules.
            pieces: list[tuple[str, str, CastRef | None]] = []
            mentioned: list[CastRef] = []
            for part in group:
                named = [c for c in cast[1:] if _mentions(part, c.name)]
                mentioned += [c for c in named if c not in mentioned]
                who_speaks = cast[0] if _YOU_SAY.search(part) else named[0] if named else last_speaker
                for who, text in _pieces(part):
                    pieces.append((who, text, who_speaks if who else None))
                    if who and who_speaks is not None and who_speaks is not cast[0]:
                        last_speaker = who_speaks
            speakers = [sp for who, _, sp in pieces if who and sp is not None]
            speaker = speakers[0] if speakers else (mentioned[0] if mentioned else None)
            narration = " ".join(t for who, t, _ in pieces if not who)
            dialogue = [DialogueLine(speaker_id=sp.id if sp else "unknown", speaker=sp.name if sp else "", text=t)
                        for who, t, sp in pieces if who == "q"]
            key_moment = "**" in paragraph
            if k == 0 and new_location:
                framing = "establishing"
            elif dialogue:
                framing = "over_shoulder" if len(mentioned) >= 1 else "medium"
            elif key_moment:
                framing = "close_up"
            else:
                framing = "wide" if k % 2 == 0 else "medium"
            angle = "high" if framing == "establishing" else "low" if tension >= 8 else "eye"
            if key_moment:
                movement = "push_in"
            elif framing == "establishing":
                movement = "pan"
            elif segment.kind == "ending" and k == len(groups) - 1:
                movement = "pull_out"
            elif tension >= 8:
                movement = "handheld"
            else:
                movement = "static"
            animation = "talk" if dialogue else "walk" if _MOTION.search(paragraph) else \
                "gesture" if key_moment else "idle"
            words = sum(word_count(t) for _, t, _ in pieces)
            duration_ms = int(min(MAX_SHOT_MS, max(MIN_SHOT_MS, words / WORDS_PER_SECOND * 1000 + SHOT_PAUSE_MS)))
            on_screen = ["protagonist"] + [c.id for c in mentioned]
            if speaker is not None and speaker.id not in on_screen:
                on_screen.append(speaker.id)
            subject = speaker.id if speaker else (loc_id if framing in ("establishing", "wide") else "protagonist")
            shots.append(ShotSpec(
                shot_id=shot_id, index=k + 1, start=_seconds(start_ms), duration=_seconds(duration_ms),
                camera=Camera(slot=f"cam_{framing}", framing=framing, angle=angle, movement=movement,
                              subject_id=subject),
                character_ids=on_screen, action=narration, animation=animation, narration=narration,
                dialogue=dialogue, key_moment=key_moment))

            # Subtitles: every piece in reading order, timed by its share of the shot's words.
            cues = []
            for who, text, sp in pieces:
                speaker_id = "narrator" if not who else (sp.id if sp else "unknown")
                cues += [(speaker_id, c) for c in _chunks(text)]
            total_words = sum(word_count(c) for _, c in cues) or 1
            at = start_ms
            for n, (speaker_id, text) in enumerate(cues):
                share = int(duration_ms * word_count(text) / total_words)
                end = start_ms + duration_ms if n == len(cues) - 1 else at + max(share, 1)
                subtitles.append(SubtitleCue(index=len(subtitles) + 1, start=_seconds(at), end=_seconds(end),
                                             shot_id=shot_id, speaker_id=speaker_id, text=text))
                at = end

            found = [cue for cue, pattern in _SFX if re.search(pattern, paragraph, re.I)][:3]
            for n, cue in enumerate(found):
                at_ms = start_ms + 300 + n * 400
                sound.append(SoundCue(kind="sfx", cue=cue, start=_seconds(at_ms),
                                      duration=_seconds(min(SFX_MS, start_ms + duration_ms - at_ms)),
                                      volume=0.8, shot_id=shot_id))
            start_ms += duration_ms

        place = " ".join([loc_name] + [loc.description for loc in story.world.locations if loc.name == loc_name])
        ambience = next((cue for cue, pattern in _AMBIENCE if re.search(pattern, place, re.I)), None)
        if ambience is None and _STORM.search(raw):
            ambience = "amb_rain"
        sound[:0] = [SoundCue(kind="music", cue=f"music_{mood_for(tension)}", start=0.0,
                              duration=_seconds(start_ms), volume=0.3, shot_id=""),
                     SoundCue(kind="ambience", cue=ambience or "amb_room", start=0.0, duration=_seconds(start_ms),
                              volume=0.2, shot_id="")]
        return SceneSpec(
            scene_id=scene_id, segment_index=index, kind=segment.kind, turn=segment.turn, story_version=version,
            state_exact=state is not None, location_id=loc_id, location=loc_name,
            time=state.time if state else "", lighting=lighting, mood=mood_for(tension), tension=tension,
            character_ids=[c.id for c in cast], characters=cast, shots=shots, duration=_seconds(start_ms),
            sound=sound, subtitles=subtitles, source_digest=digest)


# --------------------------------------------------------------------------- schema and checks


def storyboard_schema() -> dict[str, Any]:
    """The JSON Schema of a storyboard file (Draft 2020-12, as produced by Pydantic)."""
    schema = Storyboard.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = "https://github.com/immersive-storytelling-agent/schemas/storyboard-v1.json"
    return schema


_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def check_schema(value: Any, schema: dict[str, Any], root: dict[str, Any] | None = None,
                 path: str = "$") -> list[str]:
    """Check a JSON value against the subset of JSON Schema the storyboard schema uses ($ref, type, const,
    enum, properties, required, additionalProperties, items, anyOf, min/max, length). Standard library only."""
    root = root or schema
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/$defs/"):
            return [f"{path}: unsupported reference {ref}"]
        return check_schema(value, root["$defs"][ref.split("/")[-1]], root, path)
    if "anyOf" in schema:
        options = [check_schema(value, s, root, path) for s in schema["anyOf"]]
        return [] if any(not o for o in options) else [f"{path}: matches none of the allowed forms"]
    problems: list[str] = []
    kind = schema.get("type")
    if kind == "integer":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif kind in _TYPES:
        ok = isinstance(value, _TYPES[kind])
    else:
        ok = True
    if not ok:
        return [f"{path}: expected {kind}, got {type(value).__name__}"]
    if "const" in schema and value != schema["const"]:
        problems.append(f"{path}: must be {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{path}: below the minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{path}: above the maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            problems.append(f"{path}: must be above {schema['exclusiveMinimum']}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            problems.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            problems.append(f"{path}: longer than {schema['maxLength']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            problems.append(f"{path}: fewer than {schema['minItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                problems += check_schema(item, schema["items"], root, f"{path}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in value:
                problems.append(f"{path}: missing {name}")
        if schema.get("additionalProperties") is False:
            problems += [f"{path}: unexpected field {name}" for name in value if name not in props]
        for name, sub in props.items():
            if name in value:
                problems += check_schema(value[name], sub, root, f"{path}.{name}")
    return problems


def validate_storyboard(data: dict[str, Any]) -> list[str]:
    """Every problem of a storyboard file: the JSON Schema, the model, then timing and references."""
    problems = check_schema(data, storyboard_schema())
    if problems:
        return problems
    try:
        board = Storyboard.model_validate(data)
    except ValidationError as exc:
        return [f"$: {e['loc']}: {e['msg']}" for e in exc.errors()]
    seen: set[str] = set()
    for scene in board.scenes:
        where = f"scene {scene.scene_id}"
        if scene.scene_id in seen:
            problems.append(f"{where}: duplicate scene id")
        seen.add(scene.scene_id)
        ids = set(scene.character_ids)
        if len(ids) != len(scene.character_ids) or ids != {c.id for c in scene.characters}:
            problems.append(f"{where}: character_ids and characters disagree")
        at = 0.0
        shot_ids = set()
        for shot in scene.shots:
            if abs(shot.start - at) > 0.002:
                problems.append(f"{where}: shot {shot.shot_id} starts at {shot.start}, not {round(at, 3)}")
            at = shot.start + shot.duration
            shot_ids.add(shot.shot_id)
            if not set(shot.character_ids) <= ids:
                problems.append(f"{where}: shot {shot.shot_id} shows someone who is not in the scene")
        if abs(at - scene.duration) > 0.002:
            problems.append(f"{where}: the shots last {round(at, 3)} s, the scene {scene.duration} s")
        last = 0.0
        for cue in scene.subtitles:
            if cue.start < last - 0.0005 or cue.end <= cue.start or cue.end > scene.duration + 0.002:
                problems.append(f"{where}: subtitle {cue.index} is out of order or outside the scene")
            if cue.shot_id not in shot_ids:
                problems.append(f"{where}: subtitle {cue.index} names an unknown shot")
            last = cue.end
        for cue in scene.sound:
            if cue.start + cue.duration > scene.duration + 0.002 or (cue.shot_id and cue.shot_id not in shot_ids):
                problems.append(f"{where}: sound cue {cue.cue} is outside the scene")
    return problems
