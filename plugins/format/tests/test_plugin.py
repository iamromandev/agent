"""The plugin object: the after-write hook (notes, changed, off), /format, the timeout setting, kill and Esc."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from helpers import FakeHost, loaded, make_ctx, servers
from sdk.plugins import AfterWrite, Plugin
from sdk.testing.helpers import assert_all_gone, wait_until

from format_plugin.plugin import FormatPlugin
from format_plugin.testing import fake_formatter


def put(workspace: Path, text: str = "hello\n") -> Path:
    path = workspace / "a.txt"
    path.write_text(text)
    return path


def test_the_plugin_satisfies_the_contract() -> None:
    plugin = FormatPlugin()
    assert isinstance(plugin, Plugin) and plugin.name == "format"
    assert plugin.tool_types() == ()
    assert [c.name for c in plugin.commands()] == ["format"]


async def test_a_formatter_that_changes_the_file_adds_a_note_and_says_changed(tmp_path: Path, workspace: Path) -> None:
    plugin = loaded(tmp_path, workspace)
    path = put(workspace, "one\ntwo\n")
    assert await plugin.after_write(path, 1000) == AfterWrite(("[formatted by fmt: 4 lines changed]",), True)
    assert path.read_text() == "ONE\nTWO\n"


async def test_a_formatter_that_changes_nothing_adds_no_note(tmp_path: Path, workspace: Path) -> None:
    plugin = loaded(tmp_path, workspace, "same")
    result = await plugin.after_write(put(workspace), 1000)
    assert result is None or result == AfterWrite((), False)


async def test_a_failing_formatter_is_a_note_and_the_file_stays_as_written(tmp_path: Path, workspace: Path) -> None:
    plugin = loaded(tmp_path, workspace, "fail")
    path = put(workspace)
    result = await plugin.after_write(path, 1000)
    assert result == AfterWrite(("[format fmt failed: exit 1: boom: cannot format]",), False)
    assert path.read_text() == "hello\n"


async def test_a_failure_note_fits_the_loops_limit_and_keeps_its_closing_bracket(tmp_path: Path, workspace: Path) -> None:
    # Bug caught: the loop cuts notes at 200 characters, so a long error lost the `]` that closes the note.
    plugin = loaded(tmp_path, workspace, "longfail")
    result = await plugin.after_write(put(workspace), 1000)
    assert result is not None
    [note] = result.notes
    assert note.startswith("[format fmt failed: exit 1: ") and note.endswith("]") and len(note) <= 200


async def test_with_formatting_off_nothing_runs_and_format_says_so(workspace: Path) -> None:
    plugin = FormatPlugin()
    plugin.trust_needs(None, None, workspace)
    assert plugin.tools(make_ctx(workspace)) == []
    path = put(workspace)
    assert await plugin.after_write(path, 1000) is None and path.read_text() == "hello\n"
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert host.notices == [("info", 'formatting is off (set "format": true in settings)')]


async def test_format_lists_the_formatters_the_hub_knows(tmp_path: Path, workspace: Path) -> None:
    plugin = loaded(tmp_path, workspace)
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    [(level, text)] = host.notices
    assert level == "info" and text.splitlines()[0] == "fmt (global) found  .txt"


async def test_format_with_every_formatter_switched_off_says_so(workspace: Path) -> None:
    plugin = FormatPlugin()
    plugin.trust_needs({"format": {"servers": {name: False for name in ("prettier", "ruff", "gofmt", "rustfmt")}}}, None, workspace)
    plugin.tools(make_ctx(workspace))
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert host.notices == [("info", "No formatters found.")]


async def test_format_names_the_builtins_that_were_not_found(workspace: Path) -> None:
    plugin = FormatPlugin()
    plugin.trust_needs({"format": True}, None, workspace)  # PATH is empty in these tests
    plugin.tools(make_ctx(workspace))
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert host.notices[0][1].splitlines() == [f"{name} (builtin) not found" for name in ("prettier", "ruff", "gofmt", "rustfmt")]


async def test_tools_without_a_prior_trust_needs_leaves_formatting_off(workspace: Path) -> None:
    plugin = FormatPlugin()
    assert plugin.tools(make_ctx(workspace)) == []
    path = put(workspace)
    assert await plugin.after_write(path, 1000) is None and path.read_text() == "hello\n"
    plugin.kill()


async def test_the_timeout_comes_from_the_environment_and_a_bad_one_warns(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_FORMAT_TIMEOUT", "0.3")
    plugin = loaded(tmp_path, workspace, "sleep")
    result = await plugin.after_write(put(workspace), 1000)
    assert result is not None and "[format fmt failed: " in result.notes[0] and "timed out" in result.notes[0]
    monkeypatch.setenv("AGENT_FORMAT_TIMEOUT", "nope")
    warnings: list[str] = []
    other = FormatPlugin()
    other.trust_needs(servers(fake_formatter(tmp_path, "g")), None, workspace)
    other.tools(make_ctx(workspace, warnings))
    assert warnings == ["AGENT_FORMAT_TIMEOUT must be a number greater than 0; using 10"]


async def test_kill_stops_a_running_formatter_and_is_safe_twice(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setenv("FAKE_FORMAT_DUMP", str(dump))
    plugin = loaded(tmp_path, workspace, "sleep")
    task = asyncio.create_task(plugin.after_write(put(workspace), 1000))
    await wait_until(lambda: dump.exists() and dump.read_text().strip() != "")
    pgid = json.loads(dump.read_text().splitlines()[0])["pgid"]
    plugin.kill()
    await assert_all_gone(pgid)
    await asyncio.wait_for(task, 5)
    plugin.kill()
    FormatPlugin().kill()  # nothing built yet


async def test_close_stops_a_running_formatter(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: `Runtime.close` awaits `close()`; without it a formatter outlives the app until `kill_all`.
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setenv("FAKE_FORMAT_DUMP", str(dump))
    plugin = loaded(tmp_path, workspace, "sleep")
    task = asyncio.create_task(plugin.after_write(put(workspace), 1000))
    await wait_until(lambda: dump.exists() and dump.read_text().strip() != "")
    pgid = json.loads(dump.read_text().splitlines()[0])["pgid"]
    await plugin.close()
    await assert_all_gone(pgid)
    await asyncio.wait_for(task, 5)


async def test_esc_during_a_formatter_puts_the_written_bytes_back(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dump = tmp_path / "dump.jsonl"
    monkeypatch.setenv("FAKE_FORMAT_DUMP", str(dump))
    plugin = loaded(tmp_path, workspace, "sleep")
    path = put(workspace)
    task = asyncio.create_task(plugin.after_write(path, 1000))
    await wait_until(lambda: dump.exists() and dump.read_text().strip() != "")
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert path.read_text() == "hello\n"


def test_setup_warnings_reach_the_launch_warnings(workspace: Path) -> None:
    # Bug caught: a bad `format` value silently ignored once the engine no longer prints the formatters' warnings.
    plugin = FormatPlugin()
    plugin.trust_needs({"format": {"servers": 5}}, None, workspace)
    warnings: list[str] = []
    plugin.tools(make_ctx(workspace, warnings))
    assert warnings == ["format (global): servers must be an object; ignored"]
