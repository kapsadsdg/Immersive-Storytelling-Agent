"""Terminal interface: play a story in the console with streamed prose."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import modes
from .branching import (
    MAX_IMPORT_BYTES,
    BranchError,
    SaveImportError,
    create_branch,
    import_save,
    lineage,
    timeline,
)
from .config import AGENT_LABELS, Settings
from .context import render_events, render_outline, render_world
from .engine import EngineEvent, StoryEngine, TurnResult
from .llm import LLMError, create_llm
from .models import Story
from .scheduler import END_REQUEST
from .storage import StorageBackend, create_storage
from .telemetry import recent_turns
from .views import developer_view, player_view, save_export, transcript_export

HELP = """\
Type what you do or say, or a number to pick a suggested choice.
You can also talk to the storyteller directly, e.g. "rewrite that scene so the guard is asleep"
or "from now on, make the story more of a romance".

Commands:
  /world          fixed world settings        /state     current state
  /cast [all]     characters (all = secrets*) /outline   plot so far
  /events         key event record            /log       decisions, agents run
  /revise <text>  ask for a revision          /end       ask the story to conclude
  /timeline       committed versions          /branches  branches of this story
  /fork <version> [label]  start a new branch from a committed version and switch to it
  /switch <id>    continue another branch (story id or branch id)
  /say <name>: <words>     character mode: talk with one character in the scene (/say lists who)
  /direct <style|pacing|scene|plot> <text>   director mode, outside the story:
                  style "terse, present tense" | pacing slower|steady|faster|normal
                  scene "a storm breaks"  (played now)  | plot "the Warden is a ghost" (re-plan)
  /export [transcript|save]  write the story to the exports folder (save = full file, spoilers)
  /import <file>  import a save file as a new story and switch to it
  /dev            developer view: calls, latency, tokens, errors (STORY_DEBUG_VIEW only)
  /save           save now (auto-saved)       /quit      leave (progress is saved)

* Secrets and future plot are shown only with STORY_DEBUG_VIEW=true (developers).
"""

AGENT_COLORS = {
    "world_architect": "magenta", "plot_planner": "magenta", "intent_interpreter": "cyan", "scene_director": "cyan",
    "character_agent": "bright_red", "narrator": "green", "narrative_critic": "red", "chronicler": "yellow",
}


_BOLD_SPAN = re.compile(r"\*\*([^*\n]+?)\*\*")


def prose_text(text: str) -> Text:
    """Turn a stored segment into Rich text, rendering **phrase** as bold."""
    out = Text()
    last = 0
    for match in _BOLD_SPAN.finditer(text):
        out.append(text[last:match.start()])
        out.append(match.group(1), style="bold")
        last = match.end()
    out.append(text[last:])
    return out


class StreamPrinter:
    """Prints streamed prose with word wrapping and **bold** key moments, and shows a
    spinner while agents work. A pair of asterisks toggles bold and is never printed."""

    def __init__(self, console: Console):
        self.console = console
        self.width = min(100, shutil.get_terminal_size((100, 20)).columns - 2)
        self.column = 0
        self.pending: list[tuple[str, bool]] = []  # the current word, as (text, bold) runs
        self.bold = False
        self.star = False  # saw one '*' and is waiting to see if a second follows
        self.status = None

    def _stop_spinner(self) -> None:
        if self.status is not None:
            self.status.stop()
            self.status = None

    def _out(self, text: str, bold: bool = False) -> None:
        self.console.print(text, end="", style="bold" if bold else None,
                           soft_wrap=True, markup=False, highlight=False, emoji=False)

    def _add(self, ch: str) -> None:
        if self.pending and self.pending[-1][1] == self.bold:
            self.pending[-1] = (self.pending[-1][0] + ch, self.bold)
        else:
            self.pending.append((ch, self.bold))

    def _emit_word(self) -> None:
        runs, self.pending = self.pending, []
        length = sum(len(t) for t, _ in runs)
        if self.column and self.column + length > self.width:
            self._out("\n")
            self.column = 0
            if runs:
                runs[0] = (runs[0][0].lstrip(), runs[0][1])
        for text, bold in runs:
            self._out(text, bold)
            self.column += len(text)

    def write(self, text: str) -> None:
        self._stop_spinner()
        for ch in text:
            if ch == "*":
                if self.star:  # "**" toggles bold
                    self.star = False
                    self.bold = not self.bold
                else:
                    self.star = True
                continue
            if self.star:  # a lone asterisk is ordinary text
                self.star = False
                self._add("*")
            if ch == "\n":
                self._emit_word()
                self._out("\n")
                self.column = 0
            elif ch == " ":
                self._add(" ")
                self._emit_word()
            else:
                self._add(ch)
                # CJK text has no spaces: flush every character so it still wraps.
                if ord(ch) > 0x2E80:
                    self._emit_word()

    def finish(self) -> None:
        if self.star:
            self.star = False
            self._add("*")
        self._emit_word()
        self.bold = False  # never let bold leak past the end of a segment
        if self.column:
            self._out("\n")
        self.column = 0
        self._stop_spinner()

    def __call__(self, event: EngineEvent) -> None:
        if event.kind == "status":
            self.finish()
            agent = event.data.get("agent", "")
            color = AGENT_COLORS.get(agent, "white")
            label = event.data.get("label") or agent
            self.status = self.console.status(f"[{color}]{escape(label)}[/]: {escape(event.data['message'])}...")
            self.status.start()
            if agent == "narrator":
                self.console.print()
        elif event.kind == "delta":
            self.write(event.data["text"])
        elif event.kind == "reset":
            self.finish()
            self.console.print("[dim italic](The Narrative Critic sent the scene back. Rewriting it...)[/]\n")
        elif event.kind == "decision":
            self.finish()
            note = f" [dim]({escape(event.data['policy_note'])})[/]" if event.data.get("policy_note") else ""
            self.console.print(
                f"[cyan]Decision[/] -> [bold]{event.data['action'].upper()}[/] "
                f"[dim]{escape(event.data['rationale'])}[/]{note}"
            )
        elif event.kind == "trace":
            self.finish()
            skipped = f"  [dim]skipped: {escape(', '.join(event.data['skipped']))}[/]" if event.data["skipped"] else ""
            self.console.print(f"[dim]Agents: {escape(', '.join(event.data['ran']))}[/]{skipped}")


class StoryCLI:
    def __init__(self, engine: StoryEngine, storage: StorageBackend, console: Console):
        self.engine = engine
        self.storage = storage
        self.console = console

    # ------------------------------------------------------------------ rendering

    def show_turn(self, result: TurnResult) -> None:
        for note in result.notes:
            self.console.print(f"[dim]* {escape(note)}[/]")
        if result.action == "clarify":
            self.console.print(Panel(escape(result.text), title="The storyteller asks", border_style="cyan"))
        if result.status == "concluded":
            self.console.print(Panel("[bold]THE END[/]", border_style="magenta", expand=False))
            return
        if result.choices:
            self.console.print()
            for i, choice in enumerate(result.choices, 1):
                self.console.print(f"  [bold cyan]{i}.[/] {escape(choice)}")
        self.console.print("[dim]  ...or type anything. /help for commands.[/]")

    def show_world(self, story: Story) -> None:
        self.console.print(Panel(escape(render_world(story.world)), title="World (fixed)", border_style="magenta"))

    @property
    def debug(self) -> bool:
        return self.engine.settings.debug_view

    def show_cast(self, story: Story, secrets: bool) -> None:
        """The player sees who the cast are; motivations and secrets only in developer view."""
        if secrets and not self.debug:
            self.console.print("[dim]Secrets stay hidden. Set STORY_DEBUG_VIEW=true to see them (developers only).[/]")
            secrets = False
        full = self.debug
        cols = ("Name", "Role", "Description") + (("Motivation",) if full else ()) + (("Secret",) if secrets else ())
        table = Table(title="Cast", show_lines=True)
        for col in cols:
            table.add_column(col)
        p = story.protagonist
        table.add_row(p.name, "protagonist (you)", p.description, *([p.motivation] if full else []),
                      *([p.secret] if secrets else []))
        for c in story.characters:
            table.add_row(c.name, c.role, c.description, *([c.motivation] if full else []),
                          *([c.secret] if secrets else []))
        self.console.print(table)

    def show_outline(self, story: Story) -> None:
        """Completed beats and the current beat's title; future beats only in developer view."""
        if self.debug:
            self.console.print(Panel(escape(render_outline(story.outline)), title="Plot outline (developer view)"))
            return
        view = player_view(story)["outline"]
        lines = [f"[x] {b['title']} - {b['description']}" if b["status"] == "done" else f"[>] {b['title']}"
                 for b in view["beats"]]
        if view["upcoming_beats"]:
            lines.append(f"... {view['upcoming_beats']} more beat(s) ahead, hidden until you reach them.")
        self.console.print(Panel(escape("\n".join(lines) or "(nothing yet)"), title="Plot outline"))

    def show_state(self, story: Story) -> None:
        s = story.state
        table = Table(show_header=False, title=f"State after turn {s.turn}")
        table.add_column(style="bold")
        table.add_column()
        for key, value in [
            ("Location", s.location), ("Time", s.time), ("Situation", s.situation),
            ("You", s.protagonist_condition), ("Inventory", ", ".join(s.inventory) or "-"),
            ("Present", ", ".join(s.present_characters) or "-"), ("Tension", f"{s.tension}/10"),
            ("Open threads", "\n".join(s.open_threads) or "-"),
            ("Characters", "\n".join(f"{c.name}: {c.status} ({c.disposition})" for c in s.characters) or "-"),
            ("Story so far", s.summary or "-"),
        ]:
            table.add_row(key, escape(value))
        self.console.print(table)

    def show_log(self, story: Story) -> None:
        table = Table(title="Turn log: decisions and the agents that ran")
        for col in ("Turn", "Player", "Action", "Why", "Agents run"):
            table.add_column(col)
        for d in story.decisions[-12:]:
            why = d.rationale + (f" [{d.overridden_by_policy}]" if d.overridden_by_policy else "")
            ran = ", ".join(dict.fromkeys(AGENT_LABELS.get(s.agent, s.agent) for s in d.trace if s.ran)) or "-"
            action = d.action + (f"/{d.revision_scope}" if d.action == "revise" else "") \
                + (f" ({d.mode}{': ' + d.target if d.target else ''})" if d.mode != "reader" else "")
            table.add_row(str(d.turn), escape(d.user_input[:40]), action, escape(why), escape(ran))
        self.console.print(table)

    def show_timeline(self, story: Story) -> None:
        table = Table(title=f"Timeline of branch {story.branch_id}" + (f" ({story.branch_label})"
                                                                         if story.branch_label else ""))
        for col in ("Version", "Turn", "Action", "Your input", "Scene"):
            table.add_column(col)
        for entry in timeline(story, excerpt=60):
            mark = " *" if entry["current"] else ""
            action = entry["action"] + (f" ({entry['mode']})" if entry["mode"] not in ("", "reader") else "")
            table.add_row(f"{entry['version']}{mark}", str(entry["turn"]), escape(action),
                          escape(entry["input"][:40]), escape(entry["excerpt"]))
        self.console.print(table)
        self.console.print("[dim]/fork <version> [label] starts a new branch from any version listed here.[/]")

    def show_branches(self, story: Story) -> None:
        table = Table(title="Branches of this story")
        for col in ("Story id", "Branch", "Label", "From", "Turn", "Status"):
            table.add_column(col)
        for s in lineage(self.storage, story):
            origin = f"{s.parent_branch_id} @ {s.fork_turn_id}" if s.parent_branch_id else "-"
            current = " *" if s.id == story.id else ""
            table.add_row(s.id + current, s.branch_id, escape(s.branch_label or "-"), origin, str(s.turn), s.status)
        self.console.print(table)

    def fork(self, story: Story, arg: str) -> Story:
        version, _, label = arg.strip().partition(" ")
        if not version.isdigit():
            self.console.print("[red]Usage: /fork <version> [label][/] (see /timeline)")
            return story
        try:
            branch = create_branch(self.storage, story, int(version), label=label)
        except BranchError as exc:
            self.console.print(f"[red]{escape(str(exc))}[/]")
            return story
        self.console.print(f"[dim]New branch {branch.branch_id} ({escape(branch.branch_label)}), story id "
                           f"{branch.id}. The original branch is unchanged.[/]")
        return self.resume(branch)

    def switch(self, story: Story, arg: str) -> Story:
        key = arg.strip()
        match = next((s for s in lineage(self.storage, story) if key in (s.id, s.branch_id)), None)
        if match is None:
            self.console.print("[red]No such branch of this story.[/] /branches lists them.")
            return story
        return self.resume(self.storage.load(match.id))

    # ------------------------------------------------------------------ stage 6: modes, export, developer view

    def say(self, story: Story, arg: str) -> None:
        name, sep, words = arg.partition(":")
        targets = modes.talk_targets(story)
        if not sep or not words.strip():
            here = ", ".join(targets) or "no one"
            self.console.print(f"[dim]You can talk with: {escape(here)}. Usage: /say <name>: <words>[/]")
            return
        self.take_turn(story, words.strip(), mode="character", target=name.strip())

    def direct(self, story: Story, arg: str) -> None:
        command, _, text = arg.strip().partition(" ")
        text = text.strip().strip('"').strip()
        if command not in modes.DIRECTOR_COMMANDS or (not text and command in ("scene", "plot")):
            self.console.print("[red]Usage: /direct <style|pacing|scene|plot> <text>[/]")
            return
        self.take_turn(story, text or "clear", mode="director", command=command)  # no text: back to the default

    def export(self, story: Story, arg: str) -> None:
        kind = arg.strip() or "transcript"
        if kind not in ("transcript", "save"):
            self.console.print("[red]Usage: /export [transcript|save][/]")
            return
        if kind == "save" and not self.engine.settings.save_export:
            self.console.print("[red]Exporting save files is turned off (STORY_SAVE_EXPORT).[/]")
            return
        folder = Path(self.engine.settings.save_dir) / "exports"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"story-{story.id}-v{story.version}-{kind}.json"  # the id is checked by the store
        body = save_export(story) if kind == "save" else transcript_export(story)
        path.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        warning = " It holds every secret and the plans ahead: do not share it with players." if kind == "save" else ""
        self.console.print(f"[dim]Exported to {escape(str(path))}.{warning}[/]")

    def import_file(self, story: Story, arg: str) -> Story:
        path = Path(arg.strip().strip('"'))
        try:
            if path.stat().st_size > MAX_IMPORT_BYTES:
                raise SaveImportError("The file is too large to be a save file.")
            imported = import_save(path.read_bytes())
        except OSError as exc:
            self.console.print(f"[red]Cannot read {escape(str(path))}: {escape(exc.strerror or str(exc))}[/]")
            return story
        except SaveImportError as exc:
            self.console.print(f"[red]{escape(str(exc))}[/]")
            return story
        self.storage.save(imported, expected_version=0)
        self.console.print(f"[dim]Imported as a new story, id {imported.id}. Your other stories are unchanged.[/]")
        return self.resume(imported)

    def show_developer(self, story: Story) -> None:
        if not self.debug:
            self.console.print("[dim]The developer view needs STORY_DEBUG_VIEW=true.[/]")
            return
        view = developer_view(story, recent_turns(story.id), limit=10)
        table = Table(title="Developer view: committed versions (newest first)")
        for col in ("Ver", "Action", "Calls", "ms", "Tokens in/out", "Events", "Rejected", "Errors"):
            table.add_column(col)
        for t in view["turns"]:
            totals = t["totals"] or {}
            errors = [c["error"] for c in t["calls"] if c["error"]]
            rejected = len((t["validation"] or {}).get("rejected", []))
            tokens = f"{totals.get('input_tokens') or '-'}/{totals.get('output_tokens') or '-'}"
            table.add_row(str(t["version"]), escape(f"{t['action']} ({t['mode']})"), str(totals.get("calls", "-")),
                          str(totals.get("duration_ms", "-")), tokens, str(len(t["events"])), str(rejected),
                          escape(", ".join(errors) or "-"))
        self.console.print(table)
        failed = [r for r in view["recent"] if r["commit_status"] not in ("committed", "duplicate")]
        for r in failed[:5]:
            self.console.print(f"[yellow]Turn {r['turn']} {escape(r['commit_status'])} after {r['calls']} call(s), "
                               f"{r['duration_ms']} ms[/]")

    def resume(self, story: Story) -> Story:
        if story.segments:
            self.console.print(Panel(prose_text(story.segments[-1].text), title=escape(story.world.title)))
        if story.pending_question:
            self.console.print(Panel(escape(story.pending_question), title="The storyteller asks"))
        self.show_turn(TurnResult(action="resume", text="", choices=story.choices, status=story.status))
        return story

    # ------------------------------------------------------------------ flow

    def new_story(self, theme: str | None) -> Story | None:
        while not theme:
            theme = self.console.input("[bold]What should the story be about?[/] ").strip()
        printer = StreamPrinter(self.console)
        story, result = self.engine.start(theme, on_event=printer)
        printer.finish()
        self.console.print()
        self.console.print(Panel(f"[bold]{escape(story.world.title)}[/]\n{escape(story.world.logline)}\n\n"
                                 f"[dim]You are {escape(story.protagonist.name)}. {escape(story.protagonist.motivation)}[/]",
                                 border_style="magenta", expand=False))
        self.show_turn(result)
        return story

    def pick_saved(self) -> Story | None:
        saves = [s for s in self.storage.list() if s.status != "concluded"]
        if not saves:
            return None
        self.console.print("[bold]Unfinished stories:[/]")
        for i, s in enumerate(saves[:9], 1):
            branch = f", branch {escape(s.branch_label or s.branch_id)}" if s.branch_id != "main" else ""
            self.console.print(f"  [cyan]{i}.[/] {escape(s.title)} [dim](turn {s.turn}{branch}, "
                               f"{escape(s.theme[:40])})[/]")
        answer = self.console.input("Pick a number to continue, or press Enter for a new story: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= min(9, len(saves)):
            return self.resume(self.storage.load(saves[int(answer) - 1].id))
        return None

    def run(self, theme: str | None = None, story_id: str | None = None) -> None:
        story = self.storage.load(story_id) if story_id else None
        if story is None and not theme:
            story = self.pick_saved()
        if story is None:
            story = self.new_story(theme)

        while story.status != "concluded":
            try:
                raw = self.console.input("\n[bold green]> [/]").strip()
            except (EOFError, KeyboardInterrupt):
                raw = "/quit"
            if not raw:
                continue
            if raw.startswith("/"):
                cmd, _, arg = raw.partition(" ")
                cmd = cmd.lower()
                if cmd in ("/quit", "/exit"):
                    self.storage.save(story)
                    self.console.print(f"[dim]Saved as {story.id}. Resume with: python -m story_agent --load {story.id}[/]")
                    return
                if cmd == "/help":
                    self.console.print(HELP)
                elif cmd == "/world":
                    self.show_world(story)
                elif cmd == "/cast":
                    self.show_cast(story, secrets=arg.strip() == "all")
                elif cmd == "/state":
                    self.show_state(story)
                elif cmd == "/outline":
                    self.show_outline(story)
                elif cmd == "/events":
                    self.console.print(Panel(escape(render_events(story.events, limit=50)), title="Key events"))
                elif cmd == "/log":
                    self.show_log(story)
                elif cmd == "/save":
                    path = self.storage.save(story)
                    self.console.print(f"[dim]Saved to {path}[/]")
                elif cmd == "/revise" and arg.strip():
                    self.take_turn(story, f"Please revise the story: {arg.strip()}")
                elif cmd == "/end":
                    self.take_turn(story, END_REQUEST)
                elif cmd == "/timeline":
                    self.show_timeline(story)
                elif cmd == "/branches":
                    self.show_branches(story)
                elif cmd == "/fork":
                    story = self.fork(story, arg)
                elif cmd == "/switch" and arg.strip():
                    story = self.switch(story, arg)
                elif cmd in ("/say", "/talk"):
                    self.say(story, arg)
                elif cmd == "/direct":
                    self.direct(story, arg)
                elif cmd == "/export":
                    self.export(story, arg)
                elif cmd == "/import" and arg.strip():
                    story = self.import_file(story, arg)
                elif cmd == "/dev":
                    self.show_developer(story)
                else:
                    self.console.print("[red]Unknown command.[/] /help lists them.")
                continue
            if raw.isdigit() and 1 <= int(raw) <= len(story.choices):
                raw = story.choices[int(raw) - 1]
                self.console.print(f"[dim]> {escape(raw)}[/]")
            self.take_turn(story, raw)
        where = getattr(self.storage, "directory", None)
        place = where / f"{story.id}.json" if where is not None else getattr(self.storage, "path", "the database")
        self.console.print(f"[dim]The full story is saved in {place} (id {story.id}).[/]")

    def take_turn(self, story: Story, text: str, **mode) -> None:
        printer = StreamPrinter(self.console)
        try:
            result = self.engine.play(story, text, on_event=printer, **mode)
        except modes.ModeError as exc:
            printer.finish()
            self.console.print(f"[red]{escape(str(exc))}[/]")
            return
        except LLMError as exc:
            printer.finish()
            self.console.print(f"[red]The storyteller stumbled: {escape(str(exc))}[/] Try again.")
            return
        printer.finish()
        self.show_turn(result)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="story_agent", description="Immersive storytelling agent (terminal).")
    parser.add_argument("--theme", help="start a new story with this theme")
    parser.add_argument("--load", metavar="ID", help="continue a saved story")
    parser.add_argument("--provider", choices=["anthropic", "openai", "mock"], help="override LLM_PROVIDER")
    parser.add_argument("--check", action="store_true", help="check configuration and API access, then exit")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.provider:
        import os

        os.environ["LLM_PROVIDER"] = args.provider

    console = Console()
    if args.check:
        from .doctor import run_check

        sys.exit(run_check(console=console))
    settings = Settings.from_env()
    storage = create_storage(settings)
    engine = StoryEngine(create_llm(settings), settings, storage)
    console.print(Panel.fit("[bold magenta]Immersive Storytelling Agent[/]\n"
                            f"[dim]model: {settings.provider} / {settings.model_label}[/]"))
    for note in settings.diagnostics():
        console.print(f"[yellow]! {escape(note)}[/]")
    try:
        StoryCLI(engine, storage, console).run(theme=args.theme, story_id=args.load)
    except LLMError as exc:
        console.print(f"[red]Could not start the story: {escape(str(exc))}[/]")
        sys.exit(1)
