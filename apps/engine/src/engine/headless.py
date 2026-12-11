"""`agent run`: one non-interactive turn, UI-free. The CLI renders its events; this module decides what the turn is."""

from __future__ import annotations

import asyncio
import io
import os
import re
import select
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Literal

from sdk.guardrails.setup import Guardrails
from sdk.provider import Image

from engine.approval import NonInteractiveApprover
from engine.commands.builtins import BUILTINS
from engine.commands.loader import Commands
from engine.events import AgentEvent, EventSink, Notice, TurnEnded
from engine.loop import Agent, close_recorder
from engine.mentions import BLOCK_NOTE, apply_vision, expand_mentions, note_text
from engine.mode import Mode
from engine.runtime import Runtime, build_runtime
from engine.session import FileRecorder, NullRecorder
from engine.session.store import SessionError

if TYPE_CHECKING:
    from sdk.models import ModelCatalog
    from sdk.provider import SwitchableProvider

    from engine.mcp.contract import McpConnector

STDIN_LIMIT = 30_000  # characters of piped stdin, as the TUI's file attachments
MAX_UTF8_BYTES = 4 * STDIN_LIMIT  # no more bytes than this can hold STDIN_LIMIT characters
STDIN_WAIT = 10.0  # seconds a piped stdin may sit idle between writes before the run reads what it has
STDIN_TOTAL_WAIT = 300.0  # seconds the whole of a piped stdin may take in all
_COMMAND = re.compile(r"/([A-Za-z0-9_-]+)(?=\s|$)")
_BACKTICKS = re.compile(r"`+")
NO_PROMPT = "no prompt: give a prompt, or pipe text on stdin"


class HeadlessInputError(Exception):
    """A pre-turn user input, command, or session error that stops `agent run` with exit code 1."""


def read_stdin(
    stream: BinaryIO | None,
    *,
    is_tty: bool,
    prompt_given: bool = False,
    wait: float = STDIN_WAIT,
    on_incomplete: Callable[[], None] | None = None,
) -> str:
    """The piped stdin as text, not redacted, or "" when there is none (a terminal, or nothing piped). Reads at most
    `STDIN_LIMIT` characters: a NUL byte, invalid UTF-8 or more text is refused.

    With `prompt_given` the run has a prompt, so stdin is optional: a pipe is read only as far as it holds bytes now
    (up to `wait` seconds for the whole of it, then what it has: `on_incomplete` is called), so a writer that keeps the
    pipe open cannot hang the run. A stream with no file descriptor (in memory) is read whole."""
    if is_tty or stream is None:
        return ""
    fd = _descriptor(stream) if prompt_given else None
    if fd is None:
        raw = stream.read(MAX_UTF8_BYTES + 1)
    else:
        raw, incomplete = _read_ready(fd, wait)
        if incomplete and on_incomplete is not None:
            on_incomplete()
    if not raw:
        return ""
    if len(raw) > MAX_UTF8_BYTES:
        raise HeadlessInputError(f"stdin is more than {STDIN_LIMIT:,} characters")
    if b"\x00" in raw:
        raise HeadlessInputError("stdin contains a NUL byte: it is not text")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HeadlessInputError("stdin is not valid UTF-8") from None
    if len(text) > STDIN_LIMIT:
        raise HeadlessInputError(f"stdin is more than {STDIN_LIMIT:,} characters")
    return text if text.strip() else ""


def _descriptor(stream: BinaryIO) -> int | None:
    try:
        return stream.fileno()
    except (io.UnsupportedOperation, ValueError, OSError):  # an in-memory stream has none
        return None


def _read_ready(fd: int, wait: float = STDIN_WAIT) -> tuple[bytes, bool]:
    """The bytes a pipe delivers while it stays silent for at most `wait` seconds between writes (and `STDIN_TOTAL_WAIT`
    in all), and whether it timed out before its end of file. It stops at end of file at once."""
    deadline = time.monotonic() + max(wait, STDIN_TOTAL_WAIT)
    chunks: list[bytes] = []
    total = 0
    while total <= MAX_UTF8_BYTES:
        remaining = min(wait, deadline - time.monotonic())
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            return b"".join(chunks), True
        chunk = os.read(fd, min(65536, MAX_UTF8_BYTES + 1 - total))
        if not chunk:
            return b"".join(chunks), False
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks), False


def redact_stdin(text: str, guard: Guardrails) -> str:
    """`text` with its secrets replaced; fails closed (the run stops) when redaction fails."""
    if not text:
        return ""
    try:
        redacted, count = guard.redactor.redact(text)
    except Exception:
        raise HeadlessInputError("redaction failed: stdin withheld") from None
    guard.redactions += count
    return redacted


def read_piped_stdin(
    stream: BinaryIO | None,
    *,
    is_tty: bool,
    guard: Guardrails,
    prompt_given: bool = False,
    wait: float = STDIN_WAIT,
    on_incomplete: Callable[[], None] | None = None,
) -> str:
    """`read_stdin`, then `redact_stdin`."""
    text = read_stdin(stream, is_tty=is_tty, prompt_given=prompt_given, wait=wait, on_incomplete=on_incomplete)
    return redact_stdin(text, guard)


def command_prompt(prompt: str, commands: Commands, reserved: Collection[str]) -> str:
    """The prompt with a custom command expanded (`/name args`); anything else is returned as it is. A built-in or
    plugin command, or an unknown `/name`, is refused: `agent run` has no UI for them."""
    match = _COMMAND.match(prompt)
    if match is None:
        return prompt
    name = match.group(1)
    if name in reserved:
        raise HeadlessInputError(f"/{name} is not available in agent run")
    command = commands.get(name)
    if command is None:
        raise HeadlessInputError(f"unknown command: /{name}")
    return command.expand(prompt[match.end() :])


def attach_stdin(text: str, stdin_text: str) -> str:
    """`text`, then the piped stdin as an untrusted `<attached path="stdin">` block with a fence longer than any run of
    backticks in it (the same wrapper as the TUI's file mentions)."""
    if not stdin_text:
        return text
    longest = max((len(run) for run in _BACKTICKS.findall(stdin_text)), default=0)
    fence = "`" * max(3, longest + 1)
    block = f'<attached path="stdin">\n{BLOCK_NOTE}\n{fence}\n{stdin_text}\n{fence}\n</attached>'
    return f"{text}\n\n{block}"


def build_prompt(prompt: str, stdin_text: str, commands: Commands, reserved: Collection[str]) -> str:
    """The user message for a prompt and the piped stdin, without the `@path` mentions (`run_headless` adds them to
    the typed prompt only, never to the stdin text)."""
    if not prompt.strip():
        if not stdin_text.strip():
            raise HeadlessInputError(NO_PROMPT)
        return stdin_text  # the piped text is the prompt itself
    return attach_stdin(_typed(prompt, commands, reserved), stdin_text)


def _typed(prompt: str, commands: Commands, reserved: Collection[str]) -> str:
    """The typed prompt with its custom command expanded; refused when nothing is left to send."""
    typed = command_prompt(prompt, commands, reserved)
    if not typed.strip():
        raise HeadlessInputError(NO_PROMPT)
    return typed


def _reserved(rt: Runtime) -> set[str]:
    """Slash-command names a custom command may not use: the built-ins and the installed plugins' commands."""
    return {*BUILTINS, *(loaded.command.name for loaded in rt.plugins.commands)}


@dataclass(frozen=True)
class HeadlessOptions:
    workspace: Path
    prompt: str
    stdin: BinaryIO | None = None  # the piped stdin; None when there is none
    stdin_is_tty: bool = False
    stdin_wait: float = STDIN_WAIT  # seconds the piped stdin may take to end; then the run goes on with what it has
    model: str | None = None
    mode: Mode = Mode.BUILD
    continue_: bool = False
    resume: str | None = None
    no_save: bool = False


@dataclass(frozen=True)
class HeadlessCallbacks:
    on_event: EventSink
    on_session: Callable[[str, str, Mode], None] | None = None  # (session_id, model, mode)
    on_end: Callable[[str, str], None] | None = None  # (status, session_id)
    on_late_warning: Callable[[str], None] | None = None


EXIT = {"done": 0, "error": 1, "step_limit": 1, "interrupted": 130}
UNTRUSTED_PROJECT = (
    "project permissions and hooks are untrusted: their allow rules, hooks and plugin items stay inactive in this run; "
    "trust them in the agent app to enable them"
)
UNTRUSTED_MCP = (
    "project MCP servers are untrusted and not started in this run; trust them in the agent app to enable them: "
)
GLOBAL_HELD = (
    "the global config changed since it was last trusted: its allow rules, hooks and MCP servers are off in this run; "
    "trust it in the agent app to enable them"
)


class _Turn:
    """What one `run_headless` call has seen: the events it forwards, the statuses the loop ended with."""

    def __init__(self) -> None:
        self.live = True  # False once the run is over: late MCP and config warnings are dropped
        self.started = False  # the turn itself began (its `on_session` was given)
        self.ended: list[str] = []


def _check_options(options: HeadlessOptions) -> None:
    if options.continue_ and options.resume is not None:
        raise HeadlessInputError("use either --continue or --resume")
    if options.no_save and (options.continue_ or options.resume is not None):
        raise HeadlessInputError("--no-save cannot be combined with --continue or --resume")
    if options.resume is not None and not options.resume.strip():
        raise HeadlessInputError("--resume requires a session id in agent run")


def run_headless(
    options: HeadlessOptions,
    callbacks: HeadlessCallbacks,
    *,
    provider: SwitchableProvider | None = None,
    connector: McpConnector | None = None,
    catalog: ModelCatalog | None = None,
    plugins_found: list[Any] | None = None,
) -> int:
    """One turn of `agent run`; returns the exit code. Raises HeadlessInputError before the turn for a bad prompt,
    stdin, command or session. The runtime is closed and its processes killed however the turn ends."""
    _check_options(options)
    # Before the runtime exists: an empty prompt or unusable stdin must not contact Ollama (the launch model lookup).
    incomplete: list[bool] = []
    raw_stdin = read_stdin(
        options.stdin,
        is_tty=options.stdin_is_tty,
        prompt_given=bool(options.prompt.strip()),
        wait=options.stdin_wait,
        on_incomplete=lambda: incomplete.append(True),
    )
    if not options.prompt.strip() and not raw_stdin:
        raise HeadlessInputError(NO_PROMPT)
    rt = build_runtime(
        options.workspace,
        BUILTINS,
        model=options.model,
        terminals=False,
        checkpoints=False,
        images=True,
        tasks=False,
        provider=provider,
        connector=connector,
        catalog=catalog,
        plugins_found=plugins_found,
    )
    try:
        return asyncio.run(_run(rt, options, callbacks, raw_stdin, stdin_incomplete=bool(incomplete)))
    finally:
        rt.kill_all()
        if callbacks.on_late_warning is not None:
            for text in (*rt.config_guard.undelivered(), *rt.late_warnings):
                callbacks.on_late_warning(text)


async def _run(
    rt: Runtime,
    options: HeadlessOptions,
    callbacks: HeadlessCallbacks,
    raw_stdin: str,
    *,
    stdin_incomplete: bool = False,
) -> int:
    turn = _Turn()

    def emit(event: AgentEvent) -> None:
        if isinstance(event, TurnEnded):
            turn.ended.append(event.status)
        if turn.live:
            callbacks.on_event(event)

    if stdin_incomplete:
        emit(Notice("warn", f"stdin did not close within {options.stdin_wait:g} s: the piped text is incomplete"))

    def config_warning(text: str) -> None:
        emit(Notice("warn", text))

    def mcp_event(event: tuple[str, str, str]) -> None:
        kind, _, text = event
        if kind in ("failed", "exited", "warn"):
            emit(Notice("warn", text))

    _launch_notices(rt, emit)
    rt.config_guard.listen(config_warning)
    rt.mcp.listen(mcp_event)
    agent = rt.agent_factory(NonInteractiveApprover())
    session_id = ""
    status: str | None = None
    try:
        try:
            status = await _execute(rt, agent, options, callbacks, emit, turn, raw_stdin)
        except asyncio.CancelledError:  # Ctrl+C: the loop already said so when the turn was running
            if turn.started and not turn.ended:
                emit(TurnEnded("interrupted"))
            status = "interrupted"
        except HeadlessInputError:
            raise
        except Exception as error:  # a bug after the turn began: the turn still ends, as an error
            if not turn.started:
                raise
            emit(Notice("error", _internal_error(rt, error)))
            if not turn.ended:
                emit(TurnEnded("error"))
            status = "error"
        session_id = _session_id(agent)
    finally:
        turn.live = False
        rt.config_guard.unlisten(config_warning)
        agent.close()
        await rt.close()
    if status is None:  # a UserPromptSubmit hook blocked the prompt; its notice is already shown
        return 1
    if turn.started and callbacks.on_end is not None:
        callbacks.on_end(status, session_id)
    return EXIT.get(status, 1)


async def _execute(
    rt: Runtime,
    agent: Agent,
    options: HeadlessOptions,
    callbacks: HeadlessCallbacks,
    emit: EventSink,
    turn: _Turn,
    raw_stdin: str,
) -> str | None:
    """Everything up to and including the turn. The status the turn ended with, or None when a hook blocked it."""
    stdin_text = redact_stdin(raw_stdin, rt.guard)  # redacted with the run's own guardrails (keepEnv, secret values)
    prompt_text, images = await _prompt(rt, options, stdin_text, emit)
    source = _open_session(rt, agent, options, emit)
    rt.mcp.start()  # the trusted servers only; the untrusted ones wait for the user
    await rt.mcp.wait_started()
    await agent.session_started(source, emit)
    agent.set_mode(options.mode)
    decision = await agent.prompt_hooks(prompt_text, emit)
    if decision.blocked:
        return None
    turn.started = True
    if callbacks.on_session is not None:
        callbacks.on_session(_session_id(agent), rt.provider.model, options.mode)
    await agent.run_turn(prompt_text, emit, context=decision.context, images=images)
    return turn.ended[-1] if turn.ended else "error"


def _internal_error(rt: Runtime, error: Exception) -> str:
    """The notice for an unexpected error: redacted, since the error text can carry anything; withheld when redaction fails."""
    text = f"Internal error: {error}"
    try:
        redacted, count = rt.guard.redactor.redact(text)
    except Exception:
        return "Internal error: error text withheld (redaction failed)"
    rt.guard.redactions += count
    return redacted


def _launch_notices(rt: Runtime, emit: EventSink) -> None:
    for note in rt.model_notices:
        emit(Notice("info", note))
    for text in rt.warnings:
        emit(Notice("warn", text))
    if rt.permissions.rules.pending_trust:
        emit(Notice("warn", UNTRUSTED_PROJECT))
    if rt.setup.untrusted:
        emit(Notice("warn", UNTRUSTED_MCP + ", ".join(sorted(rt.setup.untrusted))))
    if rt.global_held:
        emit(Notice("warn", GLOBAL_HELD))
        for line in rt.held.notices():
            emit(Notice("warn", line))


async def _prompt(rt: Runtime, options: HeadlessOptions, stdin_text: str, emit: EventSink) -> tuple[str, tuple[Image, ...]]:
    """The user message and its images: a custom command expanded, `@path` mentions attached (the typed prompt only),
    then the piped stdin block. Without a typed prompt the stdin text is the prompt, with no mentions in it."""
    if not options.prompt.strip():  # checked before the runtime was built: the piped text is the prompt
        return build_prompt(options.prompt, stdin_text, rt.commands, _reserved(rt)), ()
    typed = _typed(options.prompt, rt.commands, _reserved(rt))
    expansion = expand_mentions(typed, rt.root, rt.guard)
    expansion, warnings = await apply_vision(expansion, rt.vision, rt.provider.model)
    for note in expansion.notes:
        emit(Notice("info" if note.attached else "warn", note_text(note)))
    for text in warnings:
        emit(Notice("warn", text))
    return attach_stdin(expansion.text, stdin_text), expansion.images


def _open_session(rt: Runtime, agent: Agent, options: HeadlessOptions, emit: EventSink) -> Literal["startup", "resume"]:
    """The session the turn runs in: a new one (saved, or not with --no-save), the latest, or the one `--resume` names."""
    if options.no_save:
        old = agent.reset(recorder=NullRecorder())
        if old is not None:
            close_recorder(old)
        return "startup"
    if options.resume is None and not options.continue_:
        return "startup"
    store = rt.store
    try:
        info = store.find(options.resume) if options.resume is not None else store.latest()
    except SessionError as error:
        raise HeadlessInputError(str(error)) from None
    finally:
        if store.skipped:
            emit(Notice("warn", f"Skipped {len(store.skipped)} unreadable session file(s)"))
    if info is None:
        emit(Notice("info", "No previous session for this folder"))
        return "startup"
    try:
        loaded = store.load(info.id)
        recorder = FileRecorder.resume(info.path, rt.root)  # takes the session's lock: SessionLocked when it is open
    except SessionError as error:
        raise HeadlessInputError(str(error)) from None
    old = agent.reset(
        recorder=recorder,
        history=loaded.history,
        tool_meta=loaded.tool_meta,
        todos=loaded.todos,
        usage=loaded.usage,
        unrecorded=loaded.unrecorded,
    )
    if old is not None:
        close_recorder(old)
    emit(Notice("info", f'Resumed "{info.title}" ({info.message_count} messages)'))
    return "resume"


def _session_id(agent: Agent) -> str:
    return getattr(agent.recorder, "session_id", "")
