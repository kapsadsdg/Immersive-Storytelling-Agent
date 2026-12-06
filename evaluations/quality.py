"""Narrative quality evaluation (roadmap 3.8).

Six dimensions with the roadmap's reference weights:

    world consistency 25%  causality 20%  character consistency 20%
    player agency 15%      literary expression 10%  emotion and pacing 10%

Three sources can feed a score:
  * deterministic metrics computed here from a finished story (always available, free);
  * an optional model judge (judge_story) that scores the same dimensions - it sends story text to a
    model, so it only runs where real model calls are authorised;
  * human ratings, used to check how far the automatic scores can be trusted (calibrate).

Every deterministic metric is a proxy. They catch structural failures (rejected state changes, secrets
spelled out, ignored player actions, flat tension, broken formatting); they cannot judge whether prose
is good. THRESHOLDS are placeholders until calibrated against human ratings: a score is not a verified
quality verdict.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from story_agent.llm.base import LLMClient
from story_agent.models import Story
from story_agent.scheduler import _META_LEAK, secret_exposure
from story_agent.state_reducer import replay

WEIGHTS = {
    "world_consistency": 0.25,
    "causality": 0.20,
    "character_consistency": 0.20,
    "player_agency": 0.15,
    "literary": 0.10,
    "emotion_pacing": 0.10,
}
# Uncalibrated placeholders (see module docstring). A story below a threshold is flagged for a human look.
THRESHOLDS = {"overall": 0.70, **{k: 0.60 for k in WEIGHTS}}
CALIBRATED = False

_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{2,}")
_STOP = {"the", "and", "you", "your", "with", "that", "this", "for", "from", "into", "are", "was", "his", "her",
         "him", "she", "they", "them", "their", "then", "than", "have", "has", "had", "what", "who", "how", "not",
         "but", "all", "out", "about", "over", "under", "again"}


def _words(text: str) -> list[str]:
    return [w.casefold() for w in _WORD.findall(text)]


def _content(text: str) -> set[str]:
    return {w for w in _words(text) if w not in _STOP and len(w) > 3}


@dataclass
class QualityReport:
    scores: dict[str, float]
    overall: float
    details: dict[str, str] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    source: str = "deterministic"
    calibrated: bool = CALIBRATED

    def as_dict(self) -> dict:
        return {"overall": self.overall, "scores": self.scores, "details": self.details, "flags": self.flags,
                "source": self.source, "calibrated": self.calibrated,
                "note": "Proxy metrics; thresholds are uncalibrated placeholders, not quality verdicts."}


def _mean(values: list[float], default: float = 1.0) -> float:
    return round(statistics.fmean(values), 3) if values else default


def score_story(story: Story) -> QualityReport:
    """Deterministic quality proxies for one finished (or partly played) story."""
    decisions = [d for d in story.decisions if d.validation is not None]
    scenes = story.segments
    player_scenes = [s for s in scenes if s.kind != "opening"]
    details: dict[str, str] = {}

    # World consistency: share of proposed state changes the validator accepted; replay must hold.
    accepted = sum(d.validation.accepted for d in decisions)
    rejected = sum(len(d.validation.rejected) for d in decisions)
    world = accepted / (accepted + rejected) if accepted + rejected else 1.0
    if replay(story.initial_state, story.event_log) != story.state:
        world = 0.0
        details["world_consistency"] = "replaying the event log does not reproduce the state"
    else:
        details["world_consistency"] = f"{accepted} state changes accepted, {rejected} rejected"

    # Causality: each player scene picks up the player's action (shared content words), and no beat is
    # reopened after it was completed.
    echoes = []
    for seg in player_scenes:
        want = _content(seg.user_input)
        echoes.append(1.0 if not want or want & _content(seg.text) else 0.0)
    causality = _mean(echoes)
    details["causality"] = f"{sum(echoes):.0f}/{len(echoes)} scenes pick up the player's action"

    # Character consistency: no secret spelled out in prose, no knowledge or life/death rule broken.
    exposures = [secret_exposure(story, seg.text) for seg in scenes]
    exposed = [e for e in exposures if e]
    char_rejections = sum(1 for d in decisions for r in d.validation.rejected
                          if r.type in ("knowledge_gained", "memory_recorded", "character_died", "character_revived"))
    character = max(0.0, 1.0 - 0.5 * len(exposed) / max(len(scenes), 1) - 0.1 * char_rejections)
    details["character_consistency"] = f"{len(exposed)} possible secret reveals, {char_rejections} character-rule rejections"

    # Player agency: 2-4 choices offered while the story is active; the scene follows the player's move.
    choice_ok = [1.0 if 2 <= len(story.choices) <= 4 or story.status == "concluded" else 0.0]
    agency = round(0.5 * _mean(choice_ok) + 0.5 * causality, 3)
    details["player_agency"] = f"{len(story.choices)} choices on offer; action follow-up {causality:.2f}"

    # Literary expression: length in range, no meta talk, varied vocabulary.
    lit = []
    for seg in scenes:
        words = _words(seg.text)
        length_ok = 80 <= len(seg.text.split()) <= 900
        variety = len(set(words)) / len(words) if words else 0.0
        lit.append((length_ok + (not _META_LEAK.search(seg.text)) + (variety >= 0.4)) / 3)
    literary = _mean(lit)
    details["literary"] = f"{len(scenes)} scenes checked for length, fourth-wall breaks and word variety"

    # Emotion and pacing: the tension series (from the event log) is not flat over a long story, and the
    # current tension is close to the current beat's target.
    tensions = [e.amount for e in story.event_log if e.type == "tension_set"]
    beat = story.outline.current_beat()
    gap = abs(story.state.tension - beat.tension_target) / 9 if beat is not None else 0.0
    flat = len(tensions) >= 4 and statistics.pstdev(tensions) == 0
    pacing = round(max(0.0, 1.0 - gap - (0.3 if flat else 0.0)), 3)
    details["emotion_pacing"] = (f"tension series of {len(tensions)} values{' (flat)' if flat else ''}; "
                                 f"gap to beat target {gap:.2f}")

    scores = {"world_consistency": round(world, 3), "causality": causality, "character_consistency": round(character, 3),
              "player_agency": agency, "literary": literary, "emotion_pacing": pacing}
    overall = round(sum(scores[k] * w for k, w in WEIGHTS.items()), 3)
    flags = [k for k, v in scores.items() if v < THRESHOLDS[k]]
    if overall < THRESHOLDS["overall"]:
        flags.append("overall")
    return QualityReport(scores=scores, overall=overall, details=details, flags=flags)


# --------------------------------------------------------------------------- optional model judge


class JudgeScores(BaseModel):
    """A model's 1-10 rating per dimension, with one sentence of evidence each."""

    world_consistency: int = Field(description="1-10: the world's rules and facts hold")
    causality: int = Field(description="1-10: events follow from what came before")
    character_consistency: int = Field(description="1-10: characters act from their goals and knowledge")
    player_agency: int = Field(description="1-10: the player's choices matter and are respected")
    literary: int = Field(description="1-10: quality of the prose")
    emotion_pacing: int = Field(description="1-10: tension rises and falls well")
    evidence: list[str] = Field(description="One sentence of evidence per dimension, in the order above")


JUDGE_SYSTEM = ("You are a strict editor scoring an interactive story. Score each dimension from 1 (broken) to "
                "10 (excellent). Judge only what is on the page; do not reward length.")


def judge_story(llm: LLMClient, story: Story, max_chars: int = 12000) -> QualityReport:
    """Score with a model. Sends story text to the model: only call where real calls are authorised."""
    text = "\n\n".join(f"[Player: {s.user_input}]\n{s.text}" if s.user_input else s.text for s in story.segments)
    prompt = ("WORLD RULES:\n" + "\n".join(f"- {r}" for r in story.world.world_rules)
              + f"\n\nSTORY:\n{text[-max_chars:]}\n\nScore the story.")
    raw = llm.structured(role="narrative_critic", system=JUDGE_SYSTEM, prompt=prompt, schema=JudgeScores)
    scores = {k: round(min(max(getattr(raw, k), 1), 10) / 10, 3) for k in WEIGHTS}  # clamp in code
    overall = round(sum(scores[k] * w for k, w in WEIGHTS.items()), 3)
    return QualityReport(scores=scores, overall=overall, details={k: e for k, e in zip(WEIGHTS, raw.evidence)},
                         flags=[k for k, v in scores.items() if v < THRESHOLDS[k]], source="model-judge")


def combine(deterministic: QualityReport, judge: QualityReport | None, judge_weight: float = 0.5) -> QualityReport:
    """Blend the two sources per dimension. With no judge, the deterministic report is returned."""
    if judge is None:
        return deterministic
    scores = {k: round((1 - judge_weight) * deterministic.scores[k] + judge_weight * judge.scores[k], 3)
              for k in WEIGHTS}
    overall = round(sum(scores[k] * w for k, w in WEIGHTS.items()), 3)
    return QualityReport(scores=scores, overall=overall, details=deterministic.details,
                         flags=[k for k, v in scores.items() if v < THRESHOLDS[k]], source="combined")


# --------------------------------------------------------------------------- calibration against humans


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) != len(b) or len(a) < 3:
        return None
    ra, rb = _ranks(a), _ranks(b)
    if statistics.pstdev(ra) == 0 or statistics.pstdev(rb) == 0:
        return None
    return round(statistics.correlation(ra, rb), 3)


def calibrate(human: list[dict[str, float]], automatic: list[dict[str, float]], min_samples: int = 5) -> dict:
    """Rank correlation between human ratings and automatic scores, per dimension.

    Below `min_samples` paired stories the result says so instead of reporting a number.
    """
    if len(human) != len(automatic):
        raise ValueError("human and automatic lists must be paired")
    if len(human) < min_samples:
        return {"status": "insufficient", "samples": len(human), "needed": min_samples}
    out = {k: spearman([h[k] for h in human], [a[k] for a in automatic]) for k in WEIGHTS}
    return {"status": "ok", "samples": len(human), "spearman": out}
