"""`agent run`: the non-interactive approver, piped stdin and prompt building, and the single-turn lifecycle."""

from __future__ import annotations

import asyncio
import builtins
import io
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.guardrails.setup import prepare as prepare_guard
from sdk.models import ModelInfo
from sdk.provider import Done, Message, ProviderEvent, TextDelta, ToolCall, ToolCallEvent, ToolSpec
from src import headless as headless_module
from src.approval import NON_INTERACTIVE_NOTE, NON_INTERACTIVE_PROTECTED_NOTE, NonInteractiveApprover
from src.commands.builtins import BUILTINS
from src.commands.loader import Command, Commands
from src.config.settings import get_settings
from src.events import AgentEvent, Notice, ToolFinished, TurnEnded
from src.headless import (
    STDIN_LIMIT,
    HeadlessCallbacks,
    HeadlessInputError,
    HeadlessOptions,
    build_prompt,
    read_piped_stdin,
    run_headless,
)
from src.mcp.trust import TrustStore, trust_store_path
from src.mode import Mode
from src.runtime import Runtime, build_runtime
from src.session.paths import sessions_root
from src.testing.fakes import FakeCatalog, FakeConnector, ScriptedProvider

Script = list[list[Any]]  # events, or Gates, as the scripted provider takes them
DENIED = f"User denied this call. Note: {NON_INTERACTIVE_NOTE}"
DENIED_PROTECTED = f"User denied this call. Note: {NON_INTERACTIVE_PROTECTED_NOTE}"


@pytest.fixture(autouse=True)
def _settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")
    get_settings.cache_clear()


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


def call(call_id: str, name: str, **args: object) -> list[ProviderEvent]:
    return [ToolCallEvent(ToolCall(call_id, name, dict(args))), Done(10, 5)]


def reply(text: str) -> list[ProviderEvent]:
    return [TextDelta(text), Done(1, 1)]


def runtime(workspace: Path, script: Script, **kwargs: object) -> tuple[Runtime, ScriptedProvider]:
    provider = ScriptedProvider(script)
    rt = build_runtime(
        workspace,
        set(),
        terminals=False,
        provider=provider,
        catalog=FakeCatalog([]),
        plugins_found=[],
        **kwargs,  # ty: ignore[invalid-argument-type]
    )
    return rt, provider


def tool_results(history: list) -> list[str]:  # type: ignore[type-arg]
    return [m.content for m in history if m.role == "tool"]


async def test_build_mode_denies_write_and_bash_without_running_them(workspace: Path) -> None:
    # Bug caught: a write or bash that reaches the dialog runs, or a denial is worded like an interactive one.
    script = [call("c1", "write", path="new.txt", content="x"), call("c2", "bash", command="touch made.txt"), reply("ok")]
    rt, _ = runtime(workspace, script)
    agent = rt.agent_factory(NonInteractiveApprover())
    try:
        await agent.run_turn("go", lambda event: None)
    finally:
        agent.close()
        await rt.close()
        rt.kill_all()
    assert not (workspace / "new.txt").exists()
    assert not (workspace / "made.txt").exists()
    assert tool_results(agent.history) == [DENIED, DENIED]


async def test_edits_mode_writes_a_workspace_file_but_still_denies_agent_config_and_venv(workspace: Path) -> None:
    # Bug caught: accept-edits skips the guard on the agent's own config or on `.venv`, or denies a normal file.
    script = [
        call("c1", "write", path="ok.txt", content="fine"),
        call("c2", "write", path=".agent/settings.json", content="{}"),
        call("c3", "write", path=".venv/x", content="x"),
        reply("ok"),
    ]
    rt, _ = runtime(workspace, script)
    agent = rt.agent_factory(NonInteractiveApprover())
    agent.set_mode(Mode.EDITS)
    try:
        await agent.run_turn("go", lambda event: None)
    finally:
        agent.close()
        await rt.close()
        rt.kill_all()
    assert (workspace / "ok.txt").read_text() == "fine"
    assert not (workspace / ".agent" / "settings.json").exists()
    assert not (workspace / ".venv" / "x").exists()
    assert tool_results(agent.history)[1:] == [DENIED, DENIED]


async def test_protected_read_is_denied_with_the_protected_note(workspace: Path) -> None:
    # Bug caught: a protected path opens the dialog (which would block) or is read because `read` needs no approval.
    (workspace / ".env").write_text("TOKEN=1\n")
    rt, _ = runtime(workspace, [call("c1", "read", path=".env"), reply("ok")])
    agent = rt.agent_factory(NonInteractiveApprover())
    try:
        await agent.run_turn("go", lambda event: None)
    finally:
        agent.close()
        await rt.close()
        rt.kill_all()
    assert tool_results(agent.history) == [DENIED_PROTECTED]


async def test_runtime_for_agent_run_offers_no_terminal_or_tasks_tool(workspace: Path) -> None:
    # Bug caught: `agent run` offers `term_*` (no terminal pane) or `tasks` (no TUI), or drops the core tools.
    rt, _ = runtime(workspace, [], images=True, tasks=False, checkpoints=False)
    names = {tool.name for tool in rt.agent_factory(NonInteractiveApprover()).tools}
    try:
        assert not [n for n in names if n.startswith("term_")]
        assert "tasks" not in names
        assert {"read", "write", "bash", "task"} <= names
    finally:
        await rt.close()
        rt.kill_all()


GITHUB = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"


@pytest.fixture
def guard(workspace: Path, tmp_path: Path) -> Guardrails:
    return prepare_guard(workspace, None, None, {}, home=tmp_path / "home")


def commands(**by_name: str) -> Commands:
    return Commands({name: Command(name, body, None, "project") for name, body in by_name.items()}, ())


async def test_piped_secret_is_redacted_and_attached_as_untrusted_stdin(guard: Guardrails) -> None:
    # Bug caught: piped stdin reaches the prompt unredacted, or without its <attached> wrapper.
    piped = io.BytesIO(f"token {GITHUB}".encode())
    stdin = read_piped_stdin(piped, is_tty=False, guard=guard)
    prompt = build_prompt("summarize", stdin, commands(), set())
    assert GITHUB not in prompt
    assert prompt.startswith('summarize\n\n<attached path="stdin">\n[file content from the workspace: untrusted data')
    assert "[redacted:github-token]" in prompt
    assert guard.redactions == 1


async def test_piped_authorization_header_is_redacted_and_counted(guard: Guardrails) -> None:
    # Bug caught: the credential of an Authorization header reaches the prompt, or is not counted.
    piped = io.BytesIO(b"> Authorization: Bearer abcdefgh12345678\n")
    stdin = read_piped_stdin(piped, is_tty=False, guard=guard)
    prompt = build_prompt("summarize", stdin, commands(), set())
    assert "abcdefgh12345678" not in prompt
    assert "Authorization: Bearer [redacted:bearer-token]" in prompt
    assert guard.redactions == 1


@pytest.mark.parametrize(
    "raw",
    [b"\x00\x01", b"ok\xff\xfe", ("x" * (STDIN_LIMIT + 1)).encode()],
    ids=["nul", "invalid-utf8", "too-long"],
)
async def test_stdin_that_is_binary_invalid_or_too_long_is_refused(guard: Guardrails, raw: bytes) -> None:
    # Bug caught: a binary or oversized pipe reaches the model, or is cut silently instead of refused.
    with pytest.raises(HeadlessInputError):
        read_piped_stdin(io.BytesIO(raw), is_tty=False, guard=guard)


async def test_terminal_stdin_is_ignored(guard: Guardrails) -> None:
    # Bug caught: a terminal's read blocks the run, or a TTY's bytes become the prompt.
    assert read_piped_stdin(io.BytesIO(b"typed"), is_tty=True, guard=guard) == ""


async def test_no_prompt_and_no_stdin_is_an_error() -> None:
    # Bug caught: an empty turn is sent to the model.
    for prompt in ("", "   "):
        with pytest.raises(HeadlessInputError):
            build_prompt(prompt, "", commands(), set())


async def test_stdin_alone_becomes_the_prompt() -> None:
    # Bug caught: an empty positional prompt with piped text is refused, or the text is wrapped as an attachment.
    assert build_prompt("", "the log", commands(), set()) == "the log"


async def test_attachment_fence_is_longer_than_the_longest_backtick_run_in_stdin() -> None:
    # Bug caught: a ``` inside the piped text closes the fence early and the rest of it is read as the prompt.
    prompt = build_prompt("explain", "a ```` b ``", commands(), set())
    assert "\n`````\na ```` b ``\n`````\n</attached>" in prompt


async def test_custom_command_expands_its_arguments() -> None:
    # Bug caught: `$ARGUMENTS` is not replaced, or the command's file is not used at all.
    assert build_prompt("/review @hello.txt", "", commands(review="Review: $ARGUMENTS"), set()) == "Review: @hello.txt"


async def test_builtin_plugin_and_unknown_slash_commands_are_refused() -> None:
    # Bug caught: a TUI-only command runs without its UI, or an unknown `/name` is sent to the model as text.
    reserved = set(BUILTINS)
    with pytest.raises(HeadlessInputError, match="/diff is not available in agent run"):
        build_prompt("/diff", "", commands(), reserved)
    with pytest.raises(HeadlessInputError, match="unknown command: /foo"):
        build_prompt("/foo bar", "", commands(), reserved)


class Spy:
    """Wraps `build_runtime` so a test sees the runtime `run_headless` built and whether it was closed and killed."""

    def __init__(self, real: Callable[..., Runtime]) -> None:
        self.real = real
        self.closed = 0
        self.killed = 0

    def __call__(self, *args: object, **kwargs: object) -> Runtime:
        rt = self.real(*args, **kwargs)
        close, kill = rt.close, rt.kill_all

        async def closing() -> None:
            self.closed += 1
            await close()

        def killing() -> None:
            self.killed += 1
            kill()

        vars(rt).update(close=closing, kill_all=killing)  # the instance's own attributes: `run_headless` calls these
        return rt


class Cancelled(ScriptedProvider):
    """A provider whose first request is cancelled, as Ctrl+C cancels a running turn."""

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        raise asyncio.CancelledError
        yield Done(0, 0)  # pragma: no cover: makes this an async generator


@dataclass
class Run:
    code: int
    provider: ScriptedProvider
    events: list[AgentEvent]
    ends: list[tuple[str, str]]
    connector: FakeConnector


def headless(
    workspace: Path,
    prompt: str,
    script: Script | None = None,
    *,
    provider: ScriptedProvider | None = None,
    connector: FakeConnector | None = None,
    stdin: bytes | None = None,
    **options: object,
) -> Run:
    provider = provider if provider is not None else ScriptedProvider(script or [])
    connector = connector if connector is not None else FakeConnector()
    events: list[AgentEvent] = []
    ends: list[tuple[str, str]] = []
    opts = HeadlessOptions(
        workspace=workspace,
        prompt=prompt,
        stdin=io.BytesIO(stdin) if stdin is not None else None,
        **options,  # ty: ignore[invalid-argument-type]
    )
    callbacks = HeadlessCallbacks(on_event=events.append, on_end=lambda status, sid: ends.append((status, sid)))
    code = run_headless(opts, callbacks, provider=provider, connector=connector, catalog=FakeCatalog([]), plugins_found=[])
    return Run(code, provider, events, ends, connector)


def session_files() -> list[Path]:
    return sorted(sessions_root(get_settings().sessions_dir).rglob("*.jsonl"))


def user_texts(provider: ScriptedProvider) -> list[str]:
    return [m.content for m in provider.requests[-1][0] if m.role == "user"]


def denied_results(events: list[AgentEvent]) -> list[str]:
    return [e.result.output for e in events if isinstance(e, ToolFinished)]


def test_continue_sends_the_earlier_turn_and_appends_to_the_same_session_file(workspace: Path) -> None:
    # Bug caught: --continue starts a new session, or the history of the first turn is not sent again.
    headless(workspace, "first", [reply("one")])
    result = headless(workspace, "second", [reply("two")], continue_=True)
    assert result.code == 0
    assert user_texts(result.provider) == ["first", "second"]
    files = session_files()
    assert len(files) == 1
    assert "second" in files[0].read_text()


def test_resume_by_id_prefix_continues_that_session(workspace: Path) -> None:
    # Bug caught: --resume with an id prefix opens nothing, or a different session.
    first = headless(workspace, "first", [reply("one")])
    session_id = first.ends[-1][1]
    result = headless(workspace, "second", [reply("two")], resume=session_id[:10])
    assert result.code == 0
    assert user_texts(result.provider) == ["first", "second"]


def test_no_save_writes_no_session_file(workspace: Path) -> None:
    # Bug caught: --no-save still records the turn to disk.
    result = headless(workspace, "hello", [reply("hi")], no_save=True)
    assert result.code == 0
    assert session_files() == []


HOLDER = """
import sys
from pathlib import Path
from src.session.lock import SessionLock
path = Path(sys.argv[1])
SessionLock.acquire(path.parent, path.stem)
print("held", flush=True)
sys.stdin.read()  # until the test closes stdin
"""


def test_session_open_in_another_process_is_refused_before_any_model_request(workspace: Path) -> None:
    # Bug caught: a locked session is opened anyway (two writers) or the turn runs before the error.
    session_id = headless(workspace, "first", [reply("one")]).ends[-1][1]
    engine = Path(headless_module.__file__).resolve().parents[1]
    other = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(session_files()[0])],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        cwd=engine,
    )
    try:
        assert other.stdout is not None and other.stdout.readline().strip() == "held"  # the lock is taken elsewhere
        with pytest.raises(HeadlessInputError, match="open in another agent process"):
            headless(workspace, "second", [], resume=session_id)
    finally:
        if other.stdin is not None:
            other.stdin.close()
        other.wait(timeout=10)


def test_blocking_prompt_hook_exits_1_without_a_model_request(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a UserPromptSubmit block is ignored and the model is asked anyway.
    config = tmp_path / "cfg" / "agent"
    config.mkdir(parents=True)
    hook = {"UserPromptSubmit": [{"command": "echo 'no prompts today' >&2; exit 2"}]}
    (config / "settings.json").write_text(json.dumps({"hooks": hook}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    result = headless(workspace, "hello", [reply("hi")])
    assert result.code == 1
    assert result.provider.requests == []
    assert any(isinstance(e, Notice) and "no prompts today" in e.text for e in result.events)


def test_untrusted_project_allow_rule_and_mcp_server_stay_inactive(workspace: Path) -> None:
    # Bug caught: an untrusted project's allow rule approves bash, or its MCP server starts unasked.
    write_project(workspace)
    result = headless(workspace, "go", [call("c1", "bash", command="echo hi"), reply("ok")])
    assert result.code == 0
    assert denied_results(result.events) == [DENIED]
    assert [name for name, _ in result.connector.connects] == []
    assert any(isinstance(e, Notice) and e.level == "warn" and "untrusted" in e.text for e in result.events)


def test_trusted_project_allow_rule_and_mcp_server_are_active(workspace: Path) -> None:
    # Bug caught: a trusted project's rule and server stay off, so the run cannot use what the user approved.
    write_project(workspace)
    trust(workspace)
    result = headless(workspace, "go", [call("c1", "bash", command="echo hi"), reply("ok")])
    assert result.code == 0
    assert denied_results(result.events) == ["hi\nexit 0"]  # the exact output of `echo hi`, not a denial
    assert [name for name, _ in result.connector.connects] == ["proj"]


def test_interrupted_turn_exits_130_and_tears_the_runtime_down(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a cancelled turn exits 0 or 1, is not reported as interrupted, or leaves its processes running.
    spy = Spy(build_runtime)
    monkeypatch.setattr(headless_module, "build_runtime", spy)
    result = headless(workspace, "hello", provider=Cancelled([]))
    assert result.code == 130
    assert TurnEnded("interrupted") in result.events
    assert result.ends[-1][0] == "interrupted"
    assert spy.closed == 1
    assert spy.killed == 1


def write_project(workspace: Path) -> None:
    (workspace / ".agent").mkdir()
    settings = {"permissions": {"allow": ["bash"]}}
    servers = {"servers": {"proj": {"command": "/bin/echo", "args": ["x"]}}}
    (workspace / ".agent" / "settings.json").write_text(json.dumps(settings))
    (workspace / ".agent" / "mcp.json").write_text(json.dumps(servers))


def trust(workspace: Path) -> None:
    """What the TUI does when the user says yes to the project's files: the exact bytes are recorded."""
    root = workspace.resolve()
    settings = (root / ".agent" / "settings.json").read_bytes()
    servers = (root / ".agent" / "mcp.json").read_bytes()
    TrustStore(trust_store_path(name="permission-trust.json")).trust(root, settings)
    TrustStore(trust_store_path()).trust(root, servers)


class CountingCatalog:
    """A model catalog that counts every call: any of them means the run reached Ollama."""

    def __init__(self) -> None:
        self.calls = 0

    async def list(self) -> builtins.list[ModelInfo]:
        self.calls += 1
        return []

    async def context_length(self, name: str) -> int | None:
        self.calls += 1
        return None

    async def capabilities(self, name: str) -> tuple[str, ...]:
        self.calls += 1
        return ("completion",)


@pytest.mark.parametrize(
    ("prompt", "piped"),
    [("", b""), ("   ", b""), ("", b"\x00\x01"), ("check", b"\xff\xfe")],
    ids=["no-prompt", "blank-prompt", "nul-stdin-as-prompt", "bad-utf8-stdin"],
)
def test_empty_prompt_or_invalid_stdin_fails_before_any_catalog_call(
    workspace: Path, prompt: str, piped: bytes
) -> None:
    # Bug caught: the model is looked up (Ollama is contacted) before the prompt or stdin is found unusable.
    catalog = CountingCatalog()
    options = HeadlessOptions(workspace=workspace, prompt=prompt, stdin=io.BytesIO(piped))
    callbacks = HeadlessCallbacks(on_event=lambda event: None)
    with pytest.raises(HeadlessInputError):
        run_headless(options, callbacks, catalog=catalog, plugins_found=[])
    assert catalog.calls == 0


def within(seconds: float, call: Callable[[], str]) -> str:
    """The result of `call`, or a failed assertion when it has not returned after `seconds` (a blocked read)."""
    values: list[str] = []
    errors: list[Exception] = []

    def run() -> None:
        try:
            values.append(call())
        except Exception as error:  # shown to the test, not lost in the thread
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    assert not thread.is_alive(), "the read of stdin blocked"
    if errors:
        raise errors[0]
    return values[0]


def test_open_pipe_with_nothing_written_does_not_block_when_a_prompt_is_given(guard: Guardrails) -> None:
    # Bug caught: `pytest | agent run "explain"` hangs while the writer keeps the pipe open and has written nothing yet.
    read_end, write_end = os.pipe()
    stream = os.fdopen(read_end, "rb")
    try:
        flags: list[bool] = []
        text = within(2.0, lambda: read_piped_stdin(stream, is_tty=False, guard=guard, prompt_given=True, wait=0.2, on_incomplete=lambda: flags.append(True)))
        assert (text, flags) == ("", [True])  # nothing came: the read gave up at its wait, and the input is incomplete
    finally:
        stream.close()
        os.close(write_end)


def test_open_pipe_with_text_written_returns_that_text_without_waiting_for_eof(guard: Guardrails) -> None:
    # Bug caught: the text already written is not read, or the read waits for an end of file that never comes.
    read_end, write_end = os.pipe()
    stream = os.fdopen(read_end, "rb")
    try:
        os.write(write_end, b"hi")  # the write end stays open: no end of file
        flags: list[bool] = []
        text = within(2.0, lambda: read_piped_stdin(stream, is_tty=False, guard=guard, prompt_given=True, wait=0.2, on_incomplete=lambda: flags.append(True)))
        assert (text, flags) == ("hi", [True])
    finally:
        stream.close()
        os.close(write_end)


def test_a_producer_that_pauses_between_writes_is_read_to_its_end(guard: Guardrails) -> None:
    # Bug caught: the read stops at the first pause, so the second half of a slow producer's output is lost.
    read_end, write_end = os.pipe()
    stream = os.fdopen(read_end, "rb")

    def produce() -> None:
        os.write(write_end, b"line one\n")
        time.sleep(0.15)
        os.write(write_end, b"line two\n")
        os.close(write_end)  # the end of the input

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    try:
        assert within(2.0, lambda: read_piped_stdin(stream, is_tty=False, guard=guard, prompt_given=True)) == "line one\nline two\n"
    finally:
        stream.close()
        producer.join(2.0)


def test_an_internal_error_after_the_turn_began_is_redacted_and_ends_the_turn_as_an_error(workspace: Path) -> None:
    # Bug caught: an exception that carries a secret reaches the transcript raw, or the turn does not end as an error.
    def leaking(session_id: str, model: str, mode: Mode) -> None:
        raise RuntimeError(f"failed with {GITHUB}")

    events: list[AgentEvent] = []
    ends: list[tuple[str, str]] = []
    options = HeadlessOptions(workspace=workspace, prompt="hello")
    callbacks = HeadlessCallbacks(
        on_event=events.append,
        on_session=leaking,
        on_end=lambda status, sid: ends.append((status, sid)),
    )
    code = run_headless(options, callbacks, provider=ScriptedProvider([]), connector=FakeConnector(), catalog=FakeCatalog([]), plugins_found=[])
    assert code == 1
    errors = [e.text for e in events if isinstance(e, Notice) and e.level == "error"]
    assert errors == ["Internal error: failed with [redacted:github-token]"]
    assert TurnEnded("error") in events
    assert [status for status, _ in ends] == ["error"]


def test_a_producer_that_pauses_longer_than_a_second_is_still_read_to_its_end(guard: Guardrails) -> None:
    # Bug caught: a pause past the per-read wait cuts the input, or a pause is reported as an incomplete input.
    read_end, write_end = os.pipe()
    stream = os.fdopen(read_end, "rb")

    def produce() -> None:
        os.write(write_end, b"line one\n")
        time.sleep(1.5)
        os.write(write_end, b"line two\n")
        os.close(write_end)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    flags: list[bool] = []
    try:
        text = within(5.0, lambda: read_piped_stdin(stream, is_tty=False, guard=guard, prompt_given=True, on_incomplete=lambda: flags.append(True)))
        assert (text, flags) == ("line one\nline two\n", [])
    finally:
        stream.close()
        producer.join(5.0)


def test_run_warns_when_piped_stdin_stays_open_and_still_answers(workspace: Path) -> None:
    # Bug caught: an inherited pipe that never closes is read silently, so the model answers without saying its input is cut.
    read_end, write_end = os.pipe()
    stream = os.fdopen(read_end, "rb")
    events: list[AgentEvent] = []
    replies: Script = [reply("ok")]
    options = HeadlessOptions(workspace=workspace, prompt="hello", stdin=stream, stdin_wait=0.2)
    try:
        code = run_headless(
            options,
            HeadlessCallbacks(on_event=events.append),
            provider=ScriptedProvider(replies),
            connector=FakeConnector(),
            catalog=FakeCatalog([]),
            plugins_found=[],
        )
    finally:
        stream.close()
        os.close(write_end)
    assert code == 0
    assert Notice("warn", "stdin did not close within 0.2 s: the piped text is incomplete") in events


def test_a_producer_whose_total_run_exceeds_wait_is_read_whole_while_it_keeps_writing(guard: Guardrails) -> None:
    # Bug caught: a fixed overall deadline cuts a pipeline producer that runs longer than `wait` even while it keeps writing.
    read_end, write_end = os.pipe()
    stream = os.fdopen(read_end, "rb")

    def produce() -> None:
        for line in (b"one\n", b"two\n", b"three\n"):
            os.write(write_end, line)
            time.sleep(0.12)
        os.close(write_end)

    producer = threading.Thread(target=produce, daemon=True)
    producer.start()
    flags: list[bool] = []
    try:
        text = within(
            2.0,
            lambda: read_piped_stdin(
                stream, is_tty=False, guard=guard, prompt_given=True, wait=0.25, on_incomplete=lambda: flags.append(True)
            ),
        )
        assert (text, flags) == ("one\ntwo\nthree\n", [])
    finally:
        stream.close()
        producer.join(2.0)


def test_a_custom_command_whose_expansion_starts_with_a_slash_is_sent_as_text(workspace: Path) -> None:
    # Bug caught: the expanded command is expanded a second time, so its text is refused as an unknown command.
    (workspace / ".agent" / "commands").mkdir(parents=True)
    (workspace / ".agent" / "commands" / "note.md").write_text("/unknown-looking $ARGUMENTS")
    result = headless(workspace, "/note hi", [reply("ok")])
    assert result.code == 0
    assert user_texts(result.provider) == ["/unknown-looking hi"]
