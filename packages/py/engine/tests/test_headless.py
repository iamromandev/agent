"""`agent run`: the non-interactive approver, piped stdin and prompt building, and the single-turn lifecycle."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.guardrails.setup import prepare as prepare_guard
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent

from engine import headless as headless_module
from engine.approval import NON_INTERACTIVE_NOTE, NON_INTERACTIVE_PROTECTED_NOTE, NonInteractiveApprover
from engine.commands.loader import Command, Commands
from engine.config.settings import get_settings
from engine.events import AgentEvent, Notice, ToolFinished, TurnEnded
from engine.headless import (
    STDIN_LIMIT,
    HeadlessCallbacks,
    HeadlessInputError,
    HeadlessOptions,
    build_prompt,
    read_piped_stdin,
    run_headless,
)
from engine.mcp.trust import TrustStore, trust_store_path
from engine.mode import Mode
from engine.runtime import Runtime, build_runtime
from engine.session.paths import sessions_root
from engine.testing.fakes import FakeCatalog, FakeConnector, ScriptedProvider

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


def test_stdin_that_is_binary_invalid_or_too_long_is_refused(guard: Guardrails) -> None:
    # Bug caught: a binary or oversized pipe reaches the model, or is cut silently instead of refused.
    raws = {"nul": b"\x00\x01", "invalid-utf8": b"ok\xff\xfe", "too-long": ("x" * (STDIN_LIMIT + 1)).encode()}
    failures = []
    for name, raw in raws.items():
        try:
            read_piped_stdin(io.BytesIO(raw), is_tty=False, guard=guard)
        except HeadlessInputError:
            continue
        failures.append(name)
    assert not failures, failures


HOLDER = """
import sys
from pathlib import Path
from engine.session.lock import SessionLock
path = Path(sys.argv[1])
SessionLock.acquire(path.parent, path.stem)
print("held", flush=True)
sys.stdin.read()  # until the test closes stdin
"""


def test_continue_appends_to_one_session_file_and_a_session_open_elsewhere_is_refused(workspace: Path) -> None:
    # Bug caught: --continue starts a new session or drops the first turn; a locked session is opened anyway.
    first = headless(workspace, "first", [reply("one")])
    assert "web_fetch" in first.provider.requests[-1][1] and "web_search" not in first.provider.requests[-1][1]  # `agent run` has the web tools
    assert "memory" not in first.provider.requests[-1][1]  # and no memory
    result = headless(workspace, "second", [reply("two")], continue_=True)
    assert result.code == 0
    assert user_texts(result.provider) == ["first", "second"]
    files = session_files()
    assert len(files) == 1 and "second" in files[0].read_text()
    engine = Path(headless_module.__file__).resolve().parents[1]
    other = subprocess.Popen(
        [sys.executable, "-c", HOLDER, str(files[0])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=engine
    )
    try:
        assert other.stdout is not None and other.stdout.readline().strip() == "held"
        with pytest.raises(HeadlessInputError, match="open in another agent process"):
            headless(workspace, "third", [], resume=first.ends[-1][1])
    finally:
        if other.stdin is not None:
            other.stdin.close()
        other.wait(timeout=10)
