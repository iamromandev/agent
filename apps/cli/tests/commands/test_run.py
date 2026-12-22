"""`agent run`: the renderers that turn the engine's events into stdout and stderr, and the command that wires them."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from engine import headless
from engine.events import AssistantText, Notice, TaskProgress, ToolFinished, ToolStarted, UsageUpdate
from engine.testing.fakes import FakeCatalog, FakeConnector, ScriptedProvider
from sdk.provider import Done, ProviderError, TextDelta
from sdk.tools.base import ToolResult
from typer.testing import CliRunner

from src.commands.run import JsonRenderer, TextRenderer
from src.main import app


def streams() -> tuple[io.StringIO, io.StringIO]:
    return io.StringIO(), io.StringIO()


def finished(call_id: str, output: str = "ok", *, is_error: bool = False, summary: str = "") -> ToolFinished:
    return ToolFinished(call_id, ToolResult(output, is_error, summary), None, applied=False)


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


def test_json_renderer_writes_one_typed_json_object_per_line_and_marks_a_childs_calls() -> None:
    # Bug caught: a line is not JSON, a type is missing, a non-ASCII character is escaped instead of kept, or a
    # subagent's tool calls look like the main agent's.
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
    assert lines[1]["text"] == "launch é" and "launch é" in out.getvalue()  # kept as UTF-8, not written as \u00e9
    assert lines[-1] == {"type": "turn_end", "status": "done", "session_id": "s1"} and err.getvalue() == ""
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
    """Make `agent run` use a scripted provider, no MCP servers."""
    real = headless.run_headless

    def install(script: list[list[Any]]) -> ScriptedProvider:
        provider = ScriptedProvider(script)

        def run(options: Any, callbacks: Any, **kwargs: Any) -> int:
            return real(options, callbacks, provider=provider, connector=FakeConnector(), catalog=FakeCatalog([]))

        monkeypatch.setattr(headless, "run_headless", run)
        return provider

    return install


def test_piped_stdin_is_attached_redacted_and_the_secret_never_reaches_the_model(workspace: Path, scripted: Any) -> None:
    # Bug caught: piped text reaches the model with its secret, or without the untrusted-data wrapper.
    provider = scripted([[TextDelta("ok"), Done(1, 1)]])
    result = runner.invoke(app, ["run", "summarize"], input=f"token {GITHUB}".encode())
    assert result.exit_code == 0, result.output
    user = next(m.content for m in provider.requests[0][0] if m.role == "user")
    assert user.startswith('summarize\n\n<attached path="stdin">')
    assert "[redacted:github-token]" in user
    assert GITHUB not in user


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


def test_a_run_retries_a_busy_provider_and_prints_only_the_reply_on_stdout(workspace: Path, scripted: Any) -> None:
    # Bug caught: `agent run` fails on the first 503, or the retry notice lands in the piped reply.
    provider = scripted([[ProviderError("fake: HTTP 503", temporary=True)], [TextDelta("ok"), Done(1, 1)]])
    result = runner.invoke(app, ["run", "hi"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "ok\n"
    assert "[warn] fake: HTTP 503; retrying in " in result.stderr
    assert len(provider.requests) == 2


def test_a_subagents_warning_is_shown_by_both_renderers() -> None:
    # Bug caught: a subagent waiting to retry looks like a hang, or its failure is printed twice.
    events = [
        TaskProgress("t1", Notice("warn", "retrying\x1b")),
        TaskProgress("t1", Notice("error", "the call's result shows this")),
    ]
    out, err = streams()
    renderer = TextRenderer(out, err)
    for event in events:
        renderer(event)
    assert err.getvalue() == "  [warn] retrying\\x1b\n" and out.getvalue() == ""
    out, err = streams()
    renderer = JsonRenderer(out, err)
    for event in events:
        renderer(event)
    assert [json.loads(line) for line in out.getvalue().splitlines()] == [
        {"type": "notice", "level": "warn", "text": "retrying\x1b", "parent_call_id": "t1"}
    ]
