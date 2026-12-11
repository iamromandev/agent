"""`agent export`: selection, stdout versus `-o`, refusals, redaction, and that the session file is never touched."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from engine.export import document
from engine.export.document import RedactionFailed
from engine.session.paths import sessions_root, workspace_dir
from engine.session.recorder import FileRecorder
from engine.session.records import ToolMeta
from sdk.provider import Message, ToolCall
from typer.testing import CliRunner

from cli.main import app

runner = CliRunner()
TOKEN = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))  # never the real global settings
    return root.resolve()


def session(workspace: Path, *texts: str, title: str | None = None, mtime: float | None = None) -> Path:
    """A saved session of `workspace` with one user message per text, written by the real recorder."""
    from engine.config import get_settings

    directory = workspace_dir(sessions_root(get_settings().sessions_dir), workspace)
    directory.mkdir(parents=True, exist_ok=True)
    rec = FileRecorder(directory, workspace, lambda: datetime(2026, 12, 10, tzinfo=UTC))
    for text in texts:
        rec.message(Message("user", text), None)
    if title:
        rec.title(title)
    rec.close()
    assert rec.path is not None
    if mtime is not None:
        os.utime(rec.path, (mtime, mtime))
    return rec.path


def test_json_on_stdout_is_the_documented_document_and_secrets_are_redacted(workspace: Path) -> None:
    # Bug caught: a secret in the title or a tool argument reaches stdout; the JSON is not the v1 schema.
    path = session(workspace, f"use {TOKEN}", title=f"title {TOKEN}")
    rec = FileRecorder.resume(path, workspace)
    rec.message(Message("assistant", "", tool_calls=[ToolCall("c1", "bash", {"command": f"echo {TOKEN}"})]), None)
    rec.message(Message("tool", "done", tool_call_id="c1", name="bash"), ToolMeta("bash echo", "ok"))
    rec.close()
    result = runner.invoke(app, ["export", "--format", "json"])
    assert result.exit_code == 0, result.stderr
    assert TOKEN not in result.stdout and "[redacted:github-token]" in result.stdout
    obj = json.loads(result.stdout)
    assert obj["export"] == 1 and obj["session"]["workspace"] == str(workspace)
    assert [m["kind"] for m in obj["messages"]] == ["user", "assistant", "tool"]


def test_output_file_is_refused_when_it_exists_unless_forced_and_a_protected_path_is_refused(workspace: Path) -> None:
    # Bug caught: an export overwrites a file or .env silently.
    session(workspace, "hello")
    (workspace / "out.md").write_text("mine")
    refused = runner.invoke(app, ["export", "-o", "out.md"])
    assert refused.exit_code == 1 and refused.stderr.startswith("agent export: ")
    assert "out.md exists (use --force to overwrite)" in refused.stderr
    assert (workspace / "out.md").read_text() == "mine"
    forced = runner.invoke(app, ["export", "-o", "out.md", "--force"])
    assert forced.exit_code == 0 and forced.stdout == ""
    assert "hello" in (workspace / "out.md").read_text()
    protected = runner.invoke(app, ["export", "-o", ".env"])
    assert protected.exit_code == 1 and "is a protected path" in protected.stderr
    assert not (workspace / ".env").exists()


def test_a_failing_redactor_writes_nothing(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: redaction fails but a partial or unredacted file / stdout text is produced.
    session(workspace, "hello")

    def broken(guard: object) -> object:
        def redact(text: str) -> str:
            raise RedactionFailed("redaction failed")

        return redact

    monkeypatch.setattr(document, "guard_redact", broken)
    result = runner.invoke(app, ["export", "-o", "out.md"])
    assert result.exit_code == 1 and result.stdout == ""
    assert result.stderr == "agent export: redaction failed\n"
    assert not (workspace / "out.md").exists()
    to_stdout = runner.invoke(app, ["export"])
    assert to_stdout.exit_code == 1 and to_stdout.stdout == ""


def test_hostile_arguments_never_give_a_traceback(workspace: Path) -> None:
    # Bug caught: 1,500-deep or NaN arguments crash the export with a RecursionError traceback.
    path = session(workspace, "good one")
    deep = "[" * 1500 + "1" + "]" * 1500
    with path.open("ab") as f:
        for arguments in (f'{{"a":{deep}}}', '{"a":NaN}'):
            f.write(
                (
                    '{"type":"message","role":"assistant","content":"","tool_calls":[{"id":"c","name":"x","arguments":'
                    + arguments
                    + "}]}\n"
                ).encode()
            )
    for fmt in ("md", "json"):
        result = runner.invoke(app, ["export", "--format", fmt])
        assert result.exit_code == 0 and "good one" in result.stdout, result.stderr
        assert result.stderr == "agent export: 2 records could not be read and were left out\n"


def test_exporting_creates_no_lock_file_and_changes_none(workspace: Path) -> None:
    # Bug caught: export takes the session lock (or leaves a .lock), so it could block or be blocked by a live agent.
    path = session(workspace, "hello")
    lock = path.with_suffix(".lock")
    lock.write_text("")
    before = {p.name: p.stat().st_mtime_ns for p in path.parent.glob("*.lock")}
    assert runner.invoke(app, ["export"]).exit_code == 0
    assert {p.name: p.stat().st_mtime_ns for p in path.parent.glob("*.lock")} == before
    lock.unlink()
    assert runner.invoke(app, ["export"]).exit_code == 0
    assert list(path.parent.glob("*.lock")) == []
