"""100-turn long-memory evaluation (roadmap stage 2 acceptance).

A synthetic, labelled data set: a 100-turn mock story in which 50 facts are planted at known
turns - 20 items (some later handed to a character), 10 threads (half resolved later) and
20 key events. At the end every fact is queried through the same retrieval the agents use,
and recall@5 is measured. Item ownership is traced through the SQLite event store.

What this measures: whether storage and retrieval keep and find committed facts over a long
story. What it does not measure: whether a real model writes good long stories. Run with
    python -m evaluations.memory_eval
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from story_agent.config import Settings
from story_agent.engine import StoryEngine
from story_agent.llm.mock_llm import MockLLM
from story_agent.memory import recall
from story_agent.schemas import EventSpec, ItemMove
from story_agent.sqlite_storage import SQLiteStorage

from .scenarios import delta

TURNS = 100
ITEMS = [f"{a} {n}" for a, n in zip(
    ["amber", "silver", "cracked", "velvet", "iron", "glass", "copper", "ivory", "salt-stained", "brass",
     "jade", "obsidian", "faded", "gilded", "bone", "tin", "crimson", "oaken", "pearl", "smoky"],
    ["compass", "whistle", "lens", "pouch", "nail", "vial", "coin", "comb", "map", "bell",
     "ring", "mirror", "ribbon", "locket", "die", "spoon", "feather", "token", "button", "lantern"])]
CREATURES = ["heron", "fox", "moth", "eel", "raven", "hare", "crab", "owl", "seal", "wasp",
             "toad", "swan", "bat", "crow", "newt", "lynx", "gull", "mole", "stag", "wren-hawk"]
COLOURS = ["silver", "black", "white", "golden", "grey", "red", "blue", "green", "pale", "spotted",
           "striped", "copper", "dun", "violet", "ashen", "russet", "ivory", "inky", "amber", "rosy"]
THREADS = [f"Who sent the {o} letter?" for o in
           ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]]


def plan() -> tuple[list, list[dict]]:
    """Scripted Chronicler output for each turn, and the labelled facts with their queries."""
    deltas = [delta(minutes_passed=30, characters_entered=["Old Marsh"]) for _ in range(TURNS)]
    facts: list[dict] = []
    for i, item in enumerate(ITEMS):  # an item every 5 turns from turn 2
        t = 2 + 5 * i
        deltas[t - 1].item_moves.append(ItemMove(item=item, from_owner="world", to_owner="protagonist"))
        holder = "protagonist"
        if i % 2 == 0 and t + 3 <= TURNS:  # every other item is later given to Old Marsh
            deltas[t + 2].item_moves.append(ItemMove(item=item, from_owner="protagonist", to_owner="Old Marsh"))
            holder = "Old Marsh"
        facts.append({"kind": "item", "turn": t, "query": f"Where is the {item}?", "expect": f"holds:{holder}:{item}",
                      "item": item, "holder": holder})
    for i, thread in enumerate(THREADS):  # a thread every 9 turns; even ones are paid off 40 turns later
        t = 4 + 9 * i
        deltas[t - 1].threads_opened.append(thread)
        resolved = i % 2 == 0 and t + 40 <= TURNS
        if resolved:
            deltas[t + 39].threads_resolved.append(thread)
        facts.append({"kind": "thread", "turn": t, "query": thread, "expect": "thread_event" if resolved else f"thread:{thread}",
                      "thread": thread, "resolved": resolved})
    for i, (colour, creature) in enumerate(zip(COLOURS, CREATURES)):  # a key event every 5 turns from turn 3
        t = 3 + 5 * i
        deltas[t - 1].new_key_events.append(EventSpec(description=f"A {colour} {creature} was seen at the docks",
                                                      significance="major", consequences="An omen is remembered."))
        facts.append({"kind": "key_event", "turn": t, "query": f"the {colour} {creature} omen",
                      "expect": f"{colour} {creature}"})
    return deltas, facts


def run_memory_eval(workdir: Path) -> dict:
    deltas, facts = plan()
    llm = MockLLM(delta_script=[])
    storage = SQLiteStorage(workdir / "memory_eval.db")
    engine = StoryEngine(llm, Settings(provider="mock", save_dir=workdir), storage)
    story, _ = engine.start("A lamplighter keeps a long watch over a haunted harbour")
    story.pacing.target_turns = 400  # keep the pacing limit from ending the long story
    for b in story.outline.beats:
        b.status = "pending"
    story.outline.beats[0].status = "active"
    for t, d in enumerate(deltas, start=1):
        llm.delta_script = [d]
        engine.play(story, f"I keep watch, hour {t}")

    failures: list[str] = []
    hits = 0
    for f in facts:
        found = recall(story, f["query"], audience="author", role="plot_planner", k=5, exclude_recent_key_events=0)
        if f["kind"] == "item":
            ok = any(i.id == f["expect"] for i in found)
        elif f["kind"] == "thread" and f["resolved"]:
            ok = any(i.text == f"Resolved: {f['thread']}" for i in found)
        elif f["kind"] == "thread":
            ok = any(i.id == f["expect"] for i in found)
        else:
            ok = any(f["expect"] in i.text for i in found)
        hits += ok
        if not ok:
            failures.append(f"{f['kind']} from turn {f['turn']}: {f['query']!r} -> {[i.text for i in found][:3]}")

    ownership_errors = []
    for f in (x for x in facts if x["kind"] == "item"):
        history = storage.item_history(story.id, f["item"])
        final_holder = history[-1][2] if history else None
        held_by_state = ("protagonist" if f["item"] in story.state.inventory else
                         next((c.name for c in story.state.characters if f["item"] in c.inventory), None))
        if not (final_holder == f["holder"] == held_by_state):
            ownership_errors.append(f"{f['item']}: events say {final_holder}, state says {held_by_state}, "
                                    f"expected {f['holder']}")
    return {
        "turns": story.state.turn - 1,
        "samples": len(facts),
        "recall_at_5": round(hits / len(facts), 3),
        "failures": failures,
        "ownership_checked": sum(1 for f in facts if f["kind"] == "item"),
        "ownership_errors": ownership_errors,
        "unresolved_threads_in_db": storage.unresolved_threads(story.id),
        "integrity": storage.integrity_check(),
        "note": "Synthetic labelled set on the mock model; measures storage and retrieval, not story quality.",
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="memory-eval-") as tmp:
        report = run_memory_eval(Path(tmp))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["recall_at_5"] >= 0.95 and not report["ownership_errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
