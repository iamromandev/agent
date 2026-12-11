"""The optional plugin hooks: prompt section, session reset, watched folders and their reaction."""

from __future__ import annotations

import asyncio
import contextlib
from pathlib import Path
from typing import Any

from sdk.plugins import AfterWrite, WatchReply
from sdk.provider import Done, TextDelta
from sdk.tools.base import ToolContext

from engine.events import Notice
from engine.loop import Agent
from engine.plugins import Plugins
from engine.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider
from tests.test_plugins import Fake, ep, load


class Hooked(Fake):
    """A plugin with the new optional members; `fail` maps a hook name to the exception it raises."""

    def __init__(
        self,
        name: str,
        *,
        section: str | None = None,
        folders: Any = (),
        reply: WatchReply | None = None,
        fail: dict[str, Exception] | None = None,
        log: list[Any] | None = None,
    ) -> None:
        super().__init__(name)
        self.section = section
        self.folders = folders
        self.reply = reply
        self.fail = fail or {}
        self.log = log if log is not None else []

    def prompt_section(self, window: int, chars_per_token: int) -> str | None:
        self.log.append(("section", self.name, window, chars_per_token))
        if "prompt_section" in self.fail:
            raise self.fail["prompt_section"]
        return self.section

    def session_reset(self) -> None:
        self.log.append(("reset", self.name))
        if "session_reset" in self.fail:
            raise self.fail["session_reset"]

    def watch_folders(self) -> Any:
        if "watch_folders" in self.fail:
            raise self.fail["watch_folders"]
        return self.folders

    def watch_changed(self, paths: Any, cause: str) -> WatchReply | None:
        self.log.append(("changed", self.name, list(paths), cause))
        if "watch_changed" in self.fail:
            raise self.fail["watch_changed"]
        return self.reply


def _load(tmp_path: Path, *plugins: Fake, off: frozenset[str] = frozenset()) -> Plugins:
    return load(tmp_path, [ep(p.name, p) for p in plugins], off=off)


class Writer(Fake):
    """A plugin with `after_write`: upper-cases the file and says so, or raises."""

    def __init__(self, name: str, *, fail: Exception | None = None, notes: tuple[str, ...] = ("[upper]",), change: bool = True) -> None:
        super().__init__(name)
        self.fail = fail
        self.notes = notes
        self.change = change
        self.paths: list[Path] = []

    async def after_write(self, path: Path, room: int) -> AfterWrite | None:
        self.paths.append(path)
        if self.fail is not None:
            raise self.fail
        if self.change:
            path.write_text(path.read_text().upper())
        return AfterWrite(self.notes, self.change)


def _writes(tmp_path: Path, plugins: Plugins | None, name: str = "a.txt", **options: Any) -> Agent:
    from datetime import date

    from sdk.provider import ProviderEvent, ToolCall, ToolCallEvent

    from engine.approval import Choice, Decision
    from engine.testing.fakes import Gate
    from engine.tools import default_tools

    (tmp_path / "a.txt").write_text("hello\n")
    (tmp_path / ".agent").mkdir(exist_ok=True)
    script: list[list[ProviderEvent | Gate]] = [
        [ToolCallEvent(ToolCall("c1", "write", {"path": name, "content": "one\n"})), Done(1, 1)],
        [TextDelta("ok"), Done(1, 1)],
    ]
    return Agent(
        ScriptedProvider(script, context_window=100_000),
        default_tools(),
        RecordingApprover([Decision(Choice.ONCE)] * 3),
        ToolContext(tmp_path, 5.0),
        10,
        today=lambda: date(2026, 11, 14),
        recorder=MemoryRecorder(),
        plugins=plugins,
        **options,
    )


def _result(agent: Agent) -> str:
    return next(m.content for m in agent.history if m.role == "tool")


class Answers(Writer):
    """A plugin that answers with a fixed `AfterWrite` and records the room it was given."""

    def __init__(self, name: str, answer: Any) -> None:
        super().__init__(name, change=False)
        self.answer = answer
        self.rooms: list[int] = []

    async def after_write(self, path: Path, room: int) -> AfterWrite | None:
        self.rooms.append(room)
        return self.answer


def _warns(events: list[Any]) -> list[str]:
    return [e.text for e in events if isinstance(e, Notice) and e.level == "warn"]


async def test_a_block_goes_after_a_blank_line_escaped_per_line_and_warnings_are_notices(tmp_path: Path) -> None:
    # Bug caught: a block escaped as one string (newlines lost), unescaped, or warnings uncut / dropped.
    answer = AfterWrite(("[n]",), False, "line1\nbad\x1bline", ("w\x1bx" + "y" * 300,))
    agent = _writes(tmp_path, _load(tmp_path, Answers("a", answer)))
    events: list[Any] = []

    await agent.run_turn("go", events.append)

    out = _result(agent)
    assert out.endswith("\n[n]\n\nline1\nbad\\x1bline")
    [warn] = _warns(events)
    assert warn.startswith("w\\x1bx") and len(warn) == 200


async def _free(tmp_path: Path) -> int:
    from engine.loop import TOOL_OUTPUT_LIMIT

    probe = _writes(tmp_path, _load(tmp_path, Answers("a", None)))
    await probe.run_turn("go", [].append)
    return TOOL_OUTPUT_LIMIT - len(_result(probe)) - 2


async def test_a_cut_drops_the_partial_secret_word(tmp_path: Path) -> None:
    # Bug caught: a token cut to a short prefix that the redactor no longer recognises.
    free = await _free(tmp_path)
    block = "ok\n" + "w" * (free - 3 - 12) + " ghp_" + "A" * 40
    agent = _writes(tmp_path, _load(tmp_path, Answers("a", AfterWrite(block=block))))

    await agent.run_turn("go", [].append)

    assert "ghp_" not in _result(agent)


async def test_warnings_are_capped_and_secrets_in_them_are_redacted(tmp_path: Path) -> None:
    # Bug caught: unbounded warning notices and unredacted secret text in them.
    warns = tuple(f"w{i}" for i in range(30))
    secret = "token ghp_" + "B" * 40
    agent = _writes(tmp_path, _load(tmp_path, Answers("a", AfterWrite(warnings=(secret, *warns)))))
    events: list[Any] = []

    await agent.run_turn("go", events.append)

    shown = _warns(events)
    assert len(shown) == 21 and shown[-1].endswith("more warnings")
    assert "ghp_" not in shown[0] and "redacted" in shown[0]


async def test_a_diagnostics_block_of_a_multi_file_call_names_its_file(tmp_path: Path) -> None:
    # Bug caught: a diagnostics block from several files arriving with no file name, so the model cannot tell which file.
    from sdk.provider import ToolCall, ToolCallEvent

    from engine.approval import Choice, Decision
    from tests.test_loop_accept_edits import TwoFiles

    (tmp_path / "a.txt").write_text("old\n")
    (tmp_path / "b.txt").write_text("old\n")
    tool = TwoFiles(tmp_path / "a.txt", tmp_path / "b.txt")
    script: list[list[Any]] = [[ToolCallEvent(ToolCall("c1", "multi_edit", {})), Done(1, 1)], [TextDelta("ok"), Done(1, 1)]]
    plugin = Answers("w", AfterWrite(block="error at line 3"))
    agent = Agent(
        ScriptedProvider(script, context_window=100_000),
        [tool],
        RecordingApprover([Decision(Choice.ONCE)]),
        ToolContext(tmp_path, 5.0),
        10,
        recorder=MemoryRecorder(),
        plugins=_load(tmp_path, plugin),
    )

    await agent.run_turn("go", [].append)

    out = _result(agent)
    assert "a.txt: error at line 3" in out and "b.txt: error at line 3" in out


async def test_a_failing_or_malformed_after_write_is_one_warning_and_keeps_the_others_work(tmp_path: Path) -> None:
    # Bug caught: one plugin's exception or odd answer costs the later plugins' notes, the tool result or the undo digest.
    events: list[Any] = []
    agent = _writes(tmp_path, _load(tmp_path, Writer("a", fail=RuntimeError("x\x1by")), Writer("b", notes=("[b ran]",), change=False)))
    await agent.run_turn("go", events.append)
    assert _warns(events) == ["plugin a failed: RuntimeError: x\\x1by"]
    assert _result(agent).endswith("\n[b ran]") and (tmp_path / "a.txt").read_text() == "one\n"

    class Rewrites(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            path.write_text("REWRITTEN\n")
            raise RuntimeError("late")

    events = []
    agent = _writes(tmp_path, _load(tmp_path, Rewrites("a"), Writer("b", notes=("[b ran]",), change=False)))
    await agent.run_turn("go", events.append)
    assert "[b ran]" in _result(agent)
    await agent.undo(events.append)
    assert (tmp_path / "a.txt").read_text() == "hello\n"  # the undo log holds the digest of what the plugin left

    bad_block = Answers("a", AfterWrite(("[a]",), False, 5))  # ty: ignore[invalid-argument-type]
    bad_warns = Answers("b", AfterWrite(("[b]",), False, "", "oops"))  # ty: ignore[invalid-argument-type]
    good = Answers("c", AfterWrite(("[c]",), False, "blk"))
    events = []
    agent = _writes(tmp_path, _load(tmp_path, bad_block, bad_warns, good))
    await agent.run_turn("go", events.append)
    warns = _warns(events)
    assert len(warns) == 2 and warns[0].startswith("plugin a failed") and warns[1].startswith("plugin b failed")
    assert _result(agent).endswith("\n[a]\n[b]\n[c]\n\nblk")


async def test_a_cancel_in_a_later_plugin_keeps_the_earlier_notes_and_never_starts_the_next(tmp_path: Path) -> None:
    # Bug caught: Esc while a plugin waits drops the earlier plugin's note, or a plugin after it still runs and rewrites.
    entered = asyncio.Event()

    class Hangs(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            entered.set()
            await asyncio.sleep(3600)
            return None

    class Cancelling(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            raise asyncio.CancelledError

    later = Writer("c")
    agent = _writes(tmp_path, _load(tmp_path, Writer("a", notes=("[a]",)), Hangs("b"), later))
    task = asyncio.create_task(agent.run_turn("go", lambda e: None))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert _result(agent).endswith("\n[a]") and later.paths == []

    later = Writer("b")
    agent = _writes(tmp_path, _load(tmp_path, Cancelling("a"), later))
    with contextlib.suppress(asyncio.CancelledError):
        await agent.run_turn("go", lambda e: None)
    assert later.paths == [] and (tmp_path / "a.txt").read_text() == "one\n"
