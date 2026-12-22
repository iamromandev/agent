"""`agent run`: one non-interactive turn. The engine (`engine.headless`) decides the turn; this module renders its events:
`--format text` prints the reply on stdout and the tool and notice lines on stderr, `--format json` prints one JSON
object per event on stdout."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import typer
from engine.events import AssistantText, Notice, TaskProgress, ToolFinished, ToolStarted, UsageUpdate
from engine.mode import Mode
from sdk.text import escape_display
from typer.core import TyperCommand

PICK = "__pick__"  # `--resume` with no value: the user picks from a list (the app's picker; refused here)


class RunCommand(TyperCommand):
    """`agent run`: `--resume` with no value (at the end, or before another option) becomes the picker marker, which the
    command refuses with a usage error, instead of Click's generic "requires an argument"."""

    def parse_args(self, ctx: Any, args: list[str]) -> list[str]:
        fixed: list[str] = []
        for index, arg in enumerate(args):
            if arg == "--":
                fixed.extend(args[index:])
                break
            following = args[index + 1] if index + 1 < len(args) else None
            if arg == "--resume" and (following is None or following.startswith("-")):
                fixed.append(f"--resume={PICK}")
            else:
                fixed.append(arg)
        return super().parse_args(ctx, fixed)


@dataclass(frozen=True)
class RootOptions:
    """The options given before the subcommand name (`agent --model m run ...`), handed to `run` through `ctx.obj`."""

    continue_: bool = False
    resume: str | None = None
    model: str | None = None
    shared: bool = False


class TextRenderer:
    """Plain text: the reply on `stdout`, one line per tool call and notice on `stderr`."""

    def __init__(self, stdout: TextIO, stderr: TextIO) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self._labels: dict[str, str] = {}
        self._wrote = False  # some reply text was written
        self._at_line_end = True  # the last reply character written was a newline

    def __call__(self, event: object) -> None:
        if isinstance(event, AssistantText):
            self._reply(event.delta)
        elif isinstance(event, ToolStarted):
            self._started(event, "")
        elif isinstance(event, ToolFinished):
            self._finished(event, "")
        elif isinstance(event, Notice):
            self._err(f"[{event.level}] {escape_display(event.text)}\n")
        elif isinstance(event, TaskProgress):  # a `task` child's tool calls and warnings, indented under the parent's
            child = event.event
            if isinstance(child, ToolStarted):
                self._started(child, "  ", key=f"{event.call_id}/{child.call_id}")
            elif isinstance(child, ToolFinished):
                self._finished(child, "  ", key=f"{event.call_id}/{child.call_id}")
            elif isinstance(child, Notice) and child.level == "warn":  # an error shows in the call's result
                self._err(f"  [warn] {escape_display(child.text)}\n")

    def end(self, status: str, session_id: str) -> None:
        """The turn is over: a reply that did not end with a newline gets one, so the shell prompt starts a line."""
        if self._wrote and not self._at_line_end:
            self._stdout.write("\n")
            self._stdout.flush()
            self._at_line_end = True

    def late(self, text: str) -> None:
        self._err(f"warning: {escape_display(text)}\n")

    def session(self, session_id: str, model: str, mode: str) -> None:
        """Text mode prints nothing for the session: stdout is the reply alone."""

    def _reply(self, delta: str) -> None:
        if not delta:
            return
        self._stdout.write(delta)
        self._stdout.flush()
        self._wrote = True
        self._at_line_end = delta.endswith("\n")

    def _started(self, event: ToolStarted, indent: str, key: str | None = None) -> None:
        self._labels[key or event.call_id] = event.label
        self._err(f"{indent}▸ {escape_display(event.label)}\n")

    def _finished(self, event: ToolFinished, indent: str, key: str | None = None) -> None:
        label = self._labels.get(key or event.call_id, "")
        mark = "✗" if event.result.is_error else "✓"
        summary = f" ({escape_display(event.result.summary)})" if event.result.summary else ""
        self._err(f"{indent}{mark} {escape_display(label)}{summary}\n")

    def _err(self, text: str) -> None:
        self._stderr.write(text)
        self._stderr.flush()


class JsonRenderer:
    """One JSON object per line on `stdout`; late warnings and nothing else go to `stderr`."""

    def __init__(self, stdout: TextIO, stderr: TextIO) -> None:
        self._stdout = stdout
        self._stderr = stderr

    def __call__(self, event: object) -> None:
        if isinstance(event, AssistantText):
            self._line({"type": "text", "delta": event.delta})
        elif isinstance(event, ToolStarted):
            self._line(_started(event, None))
        elif isinstance(event, ToolFinished):
            self._line(_finished(event, None))
        elif isinstance(event, UsageUpdate):
            self._line(
                {
                    "type": "usage",
                    "input_tokens": event.prompt_tokens,
                    "output_tokens": event.completion_tokens,
                    "used": event.used,
                    "window": event.window,
                }
            )
        elif isinstance(event, Notice):
            self._line(_notice(event, None))
        elif isinstance(event, TaskProgress):
            child = event.event
            if isinstance(child, ToolStarted):
                self._line(_started(child, event.call_id))
            elif isinstance(child, ToolFinished):
                self._line(_finished(child, event.call_id))
            elif isinstance(child, Notice) and child.level == "warn":
                self._line(_notice(child, event.call_id))

    def session(self, session_id: str, model: str, mode: str) -> None:
        self._line({"type": "session", "session_id": session_id, "model": model, "mode": mode})

    def end(self, status: str, session_id: str) -> None:
        self._line({"type": "turn_end", "status": status, "session_id": session_id})

    def late(self, text: str) -> None:
        self._stderr.write(f"warning: {text}\n")
        self._stderr.flush()

    def _line(self, obj: dict[str, object]) -> None:
        self._stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self._stdout.flush()


def _notice(event: Notice, parent: str | None) -> dict[str, object]:
    obj: dict[str, object] = {"type": "notice", "level": event.level, "text": event.text}
    if parent is not None:
        obj["parent_call_id"] = parent
    return obj


def _started(event: ToolStarted, parent: str | None) -> dict[str, object]:
    obj: dict[str, object] = {"type": "tool_start", "call_id": event.call_id, "name": event.name, "label": event.label}
    if parent is not None:
        obj["parent_call_id"] = parent
    return obj


def _finished(event: ToolFinished, parent: str | None) -> dict[str, object]:
    obj: dict[str, object] = {
        "type": "tool_finish",
        "call_id": event.call_id,
        "is_error": event.result.is_error,
        "summary": event.result.summary,
        "output": event.result.output,
    }
    if parent is not None:
        obj["parent_call_id"] = parent
    return obj


def run_command(
    ctx: typer.Context,
    prompt: list[str] | None = typer.Argument(None, help="The prompt, words joined by spaces; piped stdin is attached."),
    model: str | None = typer.Option(None, "--model", help="Ollama model for this run (overrides AGENT_MODEL and the project)."),
    mode: str = typer.Option("build", "--mode", help="build (every change asks, so it is denied here), edits or plan."),
    format_: str = typer.Option("text", "--format", help="text: the reply on stdout; json: one event per line on stdout."),
    continue_: bool = typer.Option(False, "--continue", help="Resume the latest session for this folder."),
    resume: str | None = typer.Option(None, "--resume", help="Resume a session by id or unique id prefix."),
    no_save: bool = typer.Option(False, "--no-save", help="Do not write the session to disk."),
) -> None:
    """Run one turn of the agent without the full-screen app. Tool calls are approved only by an allow rule or
    `--mode edits`; anything else is denied. Exit 0 when the turn is done, 1 on error or a blocked prompt, 130 on Ctrl+C."""
    from engine.headless import HeadlessCallbacks, HeadlessInputError, HeadlessOptions, run_headless

    root = ctx.obj if isinstance(ctx.obj, RootOptions) else RootOptions()
    if root.shared:
        raise typer.BadParameter("agent run cannot attach to --shared yet", param_hint="--shared")
    continue_ = continue_ or root.continue_
    resume = resume if resume is not None else root.resume
    model = model if model is not None else root.model
    if resume == PICK:
        raise typer.BadParameter("--resume requires a session id in agent run", param_hint="--resume")
    if continue_ and resume is not None:
        raise typer.BadParameter("use either --continue or --resume", param_hint="--continue")
    if no_save and (continue_ or resume is not None):
        raise typer.BadParameter("--no-save cannot be combined with --continue or --resume", param_hint="--no-save")
    chosen = _choice(mode, Mode, "--mode")
    fmt = _choice(format_, ("text", "json"), "--format")
    if model is not None and not model.strip():
        raise typer.BadParameter("give a model name", param_hint="--model")

    stdin = sys.stdin
    tty = stdin is None or stdin.isatty()
    buffer = None if tty else getattr(stdin, "buffer", None)
    options = HeadlessOptions(
        workspace=Path.cwd(),
        prompt=" ".join(prompt or []),
        stdin=buffer,
        stdin_is_tty=buffer is None,
        model=model.strip() if model else None,
        mode=chosen,
        continue_=continue_,
        resume=resume,
        no_save=no_save,
    )
    renderer: TextRenderer | JsonRenderer = (
        JsonRenderer(sys.stdout, sys.stderr) if fmt == "json" else TextRenderer(sys.stdout, sys.stderr)
    )
    started: list[str] = []  # session ids of the turns that began
    ended: list[str] = []  # the turns that reported their end

    def on_session(session_id: str, model: str, mode: str) -> None:
        started.append(session_id)
        renderer.session(session_id, model, mode)

    def on_end(status: str, session_id: str) -> None:
        ended.append(status)
        renderer.end(status, session_id)

    callbacks = HeadlessCallbacks(
        on_event=renderer,
        on_session=on_session,
        on_end=on_end,
        on_late_warning=renderer.late,
    )
    try:
        code = run_headless(options, callbacks)
    except HeadlessInputError as error:
        typer.echo(f"agent run: {error}", err=True)
        raise typer.Exit(1) from None
    except KeyboardInterrupt:
        if started and not ended:  # Ctrl+C past the engine's own end of the turn: the consumer still gets its last line
            renderer.end("interrupted", started[-1])
        raise typer.Exit(130) from None
    if code:
        raise typer.Exit(code)


def _choice(value: str, allowed: type[Mode] | tuple[str, ...], param: str) -> Any:
    """`value` lower-cased, as a member of `allowed` (an enum) or one of its words; anything else is a usage error."""
    folded = value.strip().lower()
    if isinstance(allowed, tuple):
        if folded in allowed:
            return folded
        words = ", ".join(allowed)
    else:
        try:
            return allowed(folded)
        except ValueError:
            words = ", ".join(m.value for m in allowed)
    raise typer.BadParameter(f"use {words}", param_hint=param)
