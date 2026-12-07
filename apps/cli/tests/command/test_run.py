"""`agent run`: the renderers that turn the engine's events into stdout and stderr, and the command that wires them."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from cli.command.run import JsonRenderer, TextRenderer
from cli.main import app
from sdk.provider import Done, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolResult
from src import headless
from src.config.settings import get_settings
from src.events import AssistantText, Notice, TaskProgress, ToolFinished, ToolStarted, UsageUpdate
from src.session.paths import sessions_root
from src.testing.fakes import FakeCatalog, FakeConnector, ScriptedProvider
from typer.testing import CliRunner


def streams() -> tuple[io.StringIO, io.StringIO]:
    return io.StringIO(), io.StringIO()


def finished(call_id: str, output: str = "ok", *, is_error: bool = False, summary: str = "") -> ToolFinished:
    return ToolFinished(call_id, ToolResult(output, is_error, summary), None, applied=False)


def test_text_renderer_streams_the_reply_and_adds_a_missing_final_newline() -> None:
    # Bug caught: stdout gets stray text, or a reply without a final newline leaves the shell prompt on the same line.
    out, err = streams()
    renderer = TextRenderer(out, err)
    renderer(AssistantText("All good"))
    renderer.end("done", "s1")
    assert out.getvalue() == "All good\n"
    assert err.getvalue() == ""


def test_text_renderer_writes_nothing_to_stdout_for_an_empty_reply() -> None:
    # Bug caught: a run whose model only called tools prints a blank line on stdout.
    out, err = streams()
    renderer = TextRenderer(out, err)
    renderer(ToolStarted("c1", "read a.txt", name="read"))
    renderer(finished("c1", "text"))
    renderer.end("done", "s1")
    assert out.getvalue() == ""


def test_text_renderer_puts_tool_and_notice_lines_on_stderr_with_control_characters_escaped() -> None:
    # Bug caught: a tool label or notice with an escape sequence reaches the terminal raw, or tool lines land on stdout.
    out, err = streams()
    renderer = TextRenderer(out, err)
    renderer(ToolStarted("c1", "read \x1b[31mred\x1b[0m", name="read"))
    renderer(finished("c1", "text", summary="3 lines"))
    renderer(Notice("warn", "careful\x1b"))
    assert out.getvalue() == ""
    assert "\x1b" not in err.getvalue()
    lines = err.getvalue().splitlines()
    assert lines[0].startswith("▸ read ")
    assert lines[1].startswith("✓ read ") and lines[1].endswith("(3 lines)")
    assert lines[2].startswith("[warn] careful")


def test_json_renderer_writes_one_typed_json_object_per_line_on_stdout() -> None:
    # Bug caught: a line is not JSON, a type is missing, or a non-ASCII character is escaped instead of kept.
    out, err = streams()
    renderer = JsonRenderer(out, err)
    renderer.session("s1", "fake", "build")
    renderer(Notice("info", "launch é"))
    renderer(ToolStarted("c1", "read a.txt", name="read"))
    renderer(finished("c1", "text", summary="1 line"))
    renderer(UsageUpdate(used=5, window=100, prompt_tokens=4, completion_tokens=1))
    renderer(AssistantText("done"))
    renderer.end("done", "s1")
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [line["type"] for line in lines] == ["session", "notice", "tool_start", "tool_finish", "usage", "text", "turn_end"]
    assert lines[1]["text"] == "launch é"
    assert "launch é" in out.getvalue()  # kept as UTF-8, not written as \u00e9
    assert lines[-1] == {"type": "turn_end", "status": "done", "session_id": "s1"}
    assert err.getvalue() == ""


def test_json_renderer_keeps_a_task_childs_tool_calls_under_the_parent_call() -> None:
    # Bug caught: a subagent's tool calls look like the main agent's, so a client cannot tell whose they are.
    out, err = streams()
    renderer = JsonRenderer(out, err)
    renderer(TaskProgress("t1", ToolStarted("k1", "grep x", name="grep")))
    renderer(TaskProgress("t1", AssistantText("the child's words, not the main reply")))
    renderer(TaskProgress("t1", finished("k1")))
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [line["type"] for line in lines] == ["tool_start", "tool_finish"]
    assert all(line["parent_call_id"] == "t1" for line in lines)


# The command itself: `agent run` through the real app, with the engine's model replaced by a scripted provider.

GITHUB = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"
runner = CliRunner()


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "hello.txt").write_text("hello from the file\n")
    monkeypatch.chdir(root)
    return root.resolve()


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Make `agent run` use a scripted provider, no MCP servers and no installed plugins."""
    real = headless.run_headless

    def install(script: list[list[Any]]) -> ScriptedProvider:
        provider = ScriptedProvider(script)

        def run(options: Any, callbacks: Any, **kwargs: Any) -> int:
            return real(options, callbacks, provider=provider, connector=FakeConnector(), catalog=FakeCatalog([]), plugins_found=[])

        monkeypatch.setattr(headless, "run_headless", run)
        return provider

    return install


def read_then_reply(path: str, text: str) -> list[list[Any]]:
    return [
        [ToolCallEvent(ToolCall("c1", "read", {"path": path})), Done(10, 5)],
        [TextDelta(text), Done(1, 1)],
    ]


def session_files() -> list[Path]:
    return sorted(sessions_root(get_settings().sessions_dir).rglob("*.jsonl"))


def test_text_run_prints_only_the_reply_on_stdout_and_saves_the_session(workspace: Path, scripted: Any) -> None:
    scripted(read_then_reply("hello.txt", "All good"))
    result = runner.invoke(app, ["run", "check the file"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "All good\n"
    assert "▸ read" in result.stderr and "✓ read" in result.stderr
    assert len(session_files()) == 1


def test_piped_stdin_is_attached_redacted_and_the_secret_never_reaches_the_model(workspace: Path, scripted: Any) -> None:
    # Bug caught: piped text reaches the model with its secret, or without the untrusted-data wrapper.
    provider = scripted([[TextDelta("ok"), Done(1, 1)]])
    result = runner.invoke(app, ["run", "summarize"], input=f"token {GITHUB}".encode())
    assert result.exit_code == 0, result.output
    user = next(m.content for m in provider.requests[0][0] if m.role == "user")
    assert user.startswith('summarize\n\n<attached path="stdin">')
    assert "[redacted:github-token]" in user
    assert GITHUB not in user


@pytest.mark.parametrize("piped", [b"\x00\x01", ("x" * 30_001).encode()], ids=["nul", "too-long"])
def test_bad_piped_stdin_fails_before_any_model_request(workspace: Path, scripted: Any, piped: bytes) -> None:
    # Bug caught: binary or oversized stdin starts a turn, or is written to a session file.
    provider = scripted([])
    result = runner.invoke(app, ["run", "check"], input=piped)
    assert result.exit_code == 1
    assert "stdin" in result.stderr
    assert provider.requests == []
    assert session_files() == []


def test_custom_command_expands_and_mentions_attach_while_builtins_are_refused(workspace: Path, scripted: Any) -> None:
    # Bug caught: a custom command is not expanded, `@path` is not attached, or `/diff` runs with no UI.
    (workspace / ".agent" / "commands").mkdir(parents=True)
    (workspace / ".agent" / "commands" / "review.md").write_text("Review: $ARGUMENTS")
    provider = scripted([[TextDelta("ok"), Done(1, 1)]])
    result = runner.invoke(app, ["run", "/review @hello.txt"])
    assert result.exit_code == 0, result.output
    user = next(m.content for m in provider.requests[0][0] if m.role == "user")
    assert user.startswith("Review: @hello.txt")
    assert "hello from the file" in user

    refused = runner.invoke(app, ["run", "/diff"])
    assert refused.exit_code == 1
    assert "/diff is not available in agent run" in refused.stderr


def test_json_run_prints_only_typed_json_lines_and_the_recorded_session_id(workspace: Path, scripted: Any) -> None:
    # Bug caught: a non-JSON line or a missing event type reaches stdout, or turn_end names no session.
    scripted(read_then_reply("hello.txt", "hi"))
    result = runner.invoke(app, ["run", "--format", "json", "hello"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    kinds = {line["type"] for line in lines}
    assert {"session", "tool_start", "tool_finish", "text", "usage", "turn_end"} <= kinds
    assert lines[-1]["type"] == "turn_end" and lines[-1]["status"] == "done"
    assert lines[-1]["session_id"] == session_files()[0].stem


def test_keyboard_interrupt_in_json_mode_exits_130_and_ends_the_turn_as_interrupted(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: Ctrl+C in JSON mode exits 130 without a final `turn_end`, so a consumer cannot tell the turn ended.
    from src import headless as engine

    def interrupted(options: Any, callbacks: Any, **kwargs: Any) -> int:
        callbacks.on_session("s1", "fake", "build")  # the turn had started when the user pressed Ctrl+C
        raise KeyboardInterrupt

    monkeypatch.setattr(engine, "run_headless", interrupted)
    result = runner.invoke(app, ["run", "--format", "json", "hello"])
    assert result.exit_code == 130
    last = json.loads(result.stdout.splitlines()[-1])
    assert last == {"type": "turn_end", "status": "interrupted", "session_id": "s1"}
