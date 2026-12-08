"""The optional plugin hooks: prompt section, session reset, watched folders and their reaction."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import pytest
from sdk.plugins import AfterWrite, WatchReply
from sdk.provider import Done, TextDelta
from sdk.tools.base import ToolContext
from src.configwatch import Cause, NullWatch
from src.events import Notice
from src.instructions import Instructions
from src.loop import Agent
from src.mode import Mode
from src.plugins import Plugins
from src.prompt import build_system_prompt
from src.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider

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


def test_watch_folders_are_read_after_tools_and_bad_items_warn(tmp_path: Path) -> None:
    # Bug caught: a non-Path item or a raising hook breaking the load, or an off plugin being asked.
    good = tmp_path / "a"
    result = _load(
        tmp_path,
        Hooked("a", folders=[good]),
        Hooked("b", folders=["not-a-path", tmp_path / "b"]),
        Hooked("c", fail={"watch_folders": OSError("nope")}),
        Hooked("d", folders=[tmp_path / "d"]),
        off=frozenset({"d"}),
    )
    assert result.watch_roots == (("a", good), ("b", tmp_path / "b"))
    assert any(w.startswith("plugin b") and "watch folder" in w for w in result.warnings)
    assert "plugin c failed: OSError: nope" in result.warnings


def test_prompt_sections_in_load_order_skip_empty_and_pass_the_budget(tmp_path: Path) -> None:
    log: list[Any] = []
    plugins = _load(tmp_path, Hooked("a", section="A", log=log), Hooked("b", section=None), Hooked("c", section="", log=log), Hooked("d", section="D"))
    assert plugins.prompt_sections(1000, 4) == ["A", "D"]
    assert ("section", "a", 1000, 4) in log


def test_a_raising_prompt_section_is_no_section_and_one_warning_only(tmp_path: Path) -> None:
    # Bug caught: the failure repeating on every request, or the whole prompt failing.
    plugins = _load(tmp_path, Hooked("a", fail={"prompt_section": ValueError("\x1bbad")}), Hooked("b", section="B"))
    assert plugins.prompt_sections(10, 4) == ["B"]
    assert plugins.prompt_sections(10, 4) == ["B"]
    assert plugins.take_warnings() == ["plugin a failed: ValueError: \\x1bbad"]
    assert plugins.take_warnings() == []


def test_session_reset_calls_every_plugin_and_a_failure_is_one_warning(tmp_path: Path) -> None:
    log: list[Any] = []
    plugins = _load(tmp_path, Hooked("a", fail={"session_reset": RuntimeError("x")}, log=log), Hooked("b", log=log))
    plugins.session_reset()
    plugins.session_reset()
    assert [e for e in log if e[0] == "reset"] == [("reset", "a"), ("reset", "b")] * 2
    assert plugins.take_warnings() == ["plugin a failed: RuntimeError: x"]


def test_react_gives_each_plugin_only_its_own_paths_and_the_cause(tmp_path: Path) -> None:
    log: list[Any] = []
    a, b = tmp_path / "a", tmp_path / "b"
    plugins = _load(
        tmp_path,
        Hooked("a", folders=[a], reply=WatchReply("alone a", "clause a"), log=log),
        Hooked("b", folders=[b], reply=None, log=log),
    )
    owners = {a: "a", b: "b"}
    replies = plugins.react([a / "x.md", b / "y.md", a], "bash (ls)", owners)
    assert replies == [WatchReply("alone a", "clause a")]
    changed = {e[1]: e[2:] for e in log if e[0] == "changed"}
    assert changed == {"a": ([a / "x.md", a], "bash (ls)"), "b": ([b / "y.md"], "bash (ls)")}


def test_react_turns_a_raising_hook_into_a_failure_reply(tmp_path: Path) -> None:
    # Bug caught: a plugin bug silencing the change or crashing the guard.
    a = tmp_path / "a"
    plugins = _load(tmp_path, Hooked("a", folders=[a], fail={"watch_changed": KeyError("k")}))
    [reply] = plugins.react([a / "x.md"], "bash (ls)", {a: "a"})
    assert reply.clause == "plugin a failed: KeyError"
    assert reply.alone.endswith("changed by bash (ls); plugin a failed: KeyError")
    assert "x.md" in reply.alone


def test_a_plugin_without_the_hooks_is_unchanged(tmp_path: Path) -> None:
    plugins = _load(tmp_path, Fake("a"))
    assert plugins.watch_roots == () and plugins.prompt_sections(10, 4) == []
    plugins.session_reset()
    assert plugins.react([tmp_path], "x", {}) == [] and plugins.take_warnings() == []



# --- the agent -----------------------------------------------------------------------------------------------------


class LogWatch(NullWatch):
    def __init__(self, log: list[Any]) -> None:
        self.log = log

    def check(self, cause: Cause) -> None:
        self.log.append("check")
        return None


def _agent(tmp_path: Path, plugins: Plugins | None, **options: Any) -> Agent:
    return Agent(
        ScriptedProvider([[TextDelta("ok"), Done(1, 1)]], context_window=1000),
        [],
        RecordingApprover([]),
        ToolContext(tmp_path, 5.0),
        10,
        recorder=MemoryRecorder(),
        plugins=plugins,
        **options,
    )


def test_session_hook_runs_after_a_watch_check_at_init_and_on_reset(tmp_path: Path) -> None:
    # Bug caught: the plugin re-reading its files before the watch could hold a changed one out.
    log: list[Any] = []
    plugins = _load(tmp_path, Hooked("p", log=log))
    agent = _agent(tmp_path, plugins, watch=LogWatch(log))
    assert log == ["check", ("reset", "p")]
    log.clear()
    agent.reset(recorder=MemoryRecorder())
    assert log[-2:] == ["check", ("reset", "p")] and log.index(("reset", "p")) > log.index("check")


def test_section_goes_after_skills_and_before_agents() -> None:
    from datetime import date

    prompt = build_system_prompt(
        Path("/w"), Mode.BUILD, date(2026, 1, 2), "OS", Instructions("INSTR", (), None), skills="SKILLS", agents="AGENTS", sections=["S1", "S2"]
    )
    order = [prompt.index(x) for x in ("SKILLS", "S1", "S2", "AGENTS", "INSTR")]
    assert order == sorted(order)


def test_children_never_get_plugins_or_sections(tmp_path: Path) -> None:
    # Bug caught: a plugin's section (or reset) reaching the task child, custom agents or workflow children.
    plugins = _load(tmp_path, Hooked("p", section="SEC"))
    main = _agent(tmp_path, plugins)
    assert "SEC" in main._system(Mode.BUILD, Instructions("", (), None)).content
    for options in ({"role": "task"}, {"subagent": "custom"}):
        child = _agent(tmp_path, plugins, **options)
        assert child.plugins is None
        assert "SEC" not in child._system(Mode.BUILD, Instructions("", (), None)).content


async def test_a_raising_prompt_section_is_one_warn_notice_and_no_section(tmp_path: Path) -> None:
    plugins = _load(tmp_path, Hooked("p", fail={"prompt_section": ValueError("bad")}))
    agent = _agent(tmp_path, plugins)
    events: list[Any] = []
    await agent.run_turn("go", events.append)
    warns = [e.text for e in events if isinstance(e, Notice) and e.level == "warn"]
    assert warns == ["plugin p failed: ValueError: bad"]
    assert "bad" not in agent._system(Mode.BUILD, Instructions("", (), None)).content


# --- reply validation, the cheap path, threads ---------------------------------------------------------------------


def test_reply_text_is_escaped_and_bad_replies_become_the_failure_reply(tmp_path: Path) -> None:
    # Bug caught: a plugin writing terminal escapes or newlines into the transcript warning, or a non-str reply
    # crashing the guard.
    a = tmp_path / "a"
    plugins = _load(tmp_path, Hooked("a", folders=[a], reply=WatchReply("x\x1b[2J\nline", "c\x1b")))
    [reply] = plugins.react([a / "f"], "bash", {a: "a"})
    assert "\x1b" not in reply.alone + reply.clause and "\n" not in reply.alone
    assert reply.alone.startswith("x\\x1b[2J") and reply.clause == "c\\x1b"

    bad = _load(tmp_path, Hooked("a", folders=[a], reply=WatchReply(None, 3)))  # ty: ignore[invalid-argument-type]
    [failure] = bad.react([a / "f"], "bash", {a: "a"})
    assert failure.clause == "plugin a failed: invalid reply" and failure.alone.endswith("; plugin a failed: invalid reply")

    odd = _load(tmp_path, Hooked("a", folders=[a], reply="text"))  # ty: ignore[invalid-argument-type]
    assert odd.react([a / "f"], "bash", {a: "a"})[0].clause == "plugin a failed: invalid reply"


def test_a_long_alone_text_keeps_its_paths_up_to_a_bigger_limit(tmp_path: Path) -> None:
    a = tmp_path / "a"
    text = "p" * 1500
    plugins = _load(tmp_path, Hooked("a", folders=[a], reply=WatchReply(text, "c")))
    assert plugins.react([a / "f"], "bash", {a: "a"})[0].alone == text


class CountingWatch(NullWatch):
    def __init__(self) -> None:
        self.checks = 0

    def check(self, cause: Cause) -> None:
        self.checks += 1
        return None


def test_no_extra_watch_check_without_a_session_hook(tmp_path: Path) -> None:
    # Bug caught: every main agent (daemon sessions, memory off) running a check that steals another session's change.
    for plugins in (Plugins.empty(), _load(tmp_path, Fake("plain"))):
        watch = CountingWatch()
        agent = _agent(tmp_path, plugins, watch=watch)
        agent.reset(recorder=MemoryRecorder())
        assert watch.checks == 0 and not plugins.has_session_hook


def test_check_runs_for_a_session_hook_plugin(tmp_path: Path) -> None:
    watch = CountingWatch()
    agent = _agent(tmp_path, _load(tmp_path, Hooked("p")), watch=watch)
    agent.reset(recorder=MemoryRecorder())
    assert watch.checks == 2


def test_failures_recorded_from_many_threads_are_reported_once(tmp_path: Path) -> None:
    import threading

    plugins = _load(tmp_path, *(Hooked(f"p{i}", fail={"session_reset": RuntimeError("x")}) for i in range(4)))
    taken: list[str] = []
    go = threading.Barrier(8)

    def work() -> None:
        go.wait()
        for _ in range(50):
            plugins.session_reset()
            taken.extend(plugins.take_warnings())

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    taken.extend(plugins.take_warnings())
    assert sorted(taken) == [f"plugin p{i} failed: RuntimeError: x" for i in range(4)]


# --- after_write -----------------------------------------------------------------------------------------------------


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


class GuardWatch(NullWatch):
    def watches(self, path: Path) -> bool:
        return path.name == "settings.json"


def _writes(tmp_path: Path, plugins: Plugins | None, name: str = "a.txt", **options: Any) -> Agent:
    from datetime import date

    from sdk.provider import ProviderEvent, ToolCall, ToolCallEvent
    from src.approval import Choice, Decision
    from src.testing.fakes import Gate
    from src.tools import default_tools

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


async def test_after_write_notes_are_appended_and_undo_restores_the_pre_call_content(tmp_path: Path) -> None:
    # Bug caught: notes dropped, or the undo log keeping the pre-hook digest so /undo refuses the rewritten file.
    plugin = Writer("w")
    agent = _writes(tmp_path, _load(tmp_path, plugin))
    events: list[Any] = []

    await agent.run_turn("go", events.append)

    assert plugin.paths == [tmp_path / "a.txt"]
    assert (tmp_path / "a.txt").read_text() == "ONE\n"
    assert _result(agent).endswith("\n[upper]")
    await agent.undo(events.append)
    assert (tmp_path / "a.txt").read_text() == "hello\n"


async def test_a_two_file_call_runs_the_plugin_once_per_file_and_names_each_note(tmp_path: Path) -> None:
    # Bug caught: the plugin seeing only the call's first file, or its notes not saying which file they are about.
    from sdk.provider import ToolCall, ToolCallEvent
    from src.approval import Choice, Decision

    from tests.test_loop_accept_edits import TwoFiles

    (tmp_path / "a.txt").write_text("old\n")
    (tmp_path / "b.txt").write_text("old\n")
    plugin = Writer("w", change=False)
    tool = TwoFiles(tmp_path / "a.txt", tmp_path / "b.txt")
    script: list[list[Any]] = [[ToolCallEvent(ToolCall("c1", "multi_edit", {})), Done(1, 1)], [TextDelta("ok"), Done(1, 1)]]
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

    assert plugin.paths == [tmp_path / "a.txt", tmp_path / "b.txt"]
    out = _result(agent)
    assert "a.txt: [upper]" in out and "b.txt: [upper]" in out


async def test_a_raising_after_write_is_one_warn_notice_and_the_other_plugins_still_run(tmp_path: Path) -> None:
    bad = Writer("a", fail=RuntimeError("x\x1by"))
    good = Writer("b", notes=("[b ran]",), change=False)
    agent = _writes(tmp_path, _load(tmp_path, bad, good))
    events: list[Any] = []

    await agent.run_turn("go", events.append)

    warns = [e.text for e in events if isinstance(e, Notice) and e.level == "warn"]
    assert warns == ["plugin a failed: RuntimeError: x\\x1by"]
    assert _result(agent).endswith("\n[b ran]") and (tmp_path / "a.txt").read_text() == "one\n"


async def test_after_write_that_rewrites_then_raises_still_updates_the_undo_log(tmp_path: Path) -> None:
    # Bug caught: a plugin that changed the file and then raised leaves the undo log with the pre-hook digest.
    class Rewrites(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            path.write_text("REWRITTEN\n")
            raise RuntimeError("late")

    agent = _writes(tmp_path, _load(tmp_path, Rewrites("a"), Writer("b", notes=("[b ran]",), change=False)))
    events: list[Any] = []

    await agent.run_turn("go", events.append)
    assert "[b ran]" in _result(agent)  # the next plugin still ran
    await agent.undo(events.append)

    assert (tmp_path / "a.txt").read_text() == "hello\n"


async def test_after_write_with_non_iterable_notes_is_one_warning_and_later_plugins_run(tmp_path: Path) -> None:
    # Bug caught: notes=None aborting the loop and losing the later plugins' notes.
    class Odd(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            return AfterWrite(None, False)  # ty: ignore[invalid-argument-type]

    agent = _writes(tmp_path, _load(tmp_path, Odd("a"), Writer("b", notes=("[b ran]",), change=False)))
    events: list[Any] = []

    await agent.run_turn("go", events.append)

    warns = [e.text for e in events if isinstance(e, Notice) and e.level == "warn"]
    assert len(warns) == 1 and warns[0].startswith("plugin a failed")
    assert _result(agent).endswith("\n[b ran]")


async def test_a_bare_string_note_is_one_note_not_one_per_character(tmp_path: Path) -> None:
    # Bug caught: iterating a str gave one note line per character.
    class Bare(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            return AfterWrite("[bare]", False)  # ty: ignore[invalid-argument-type]

    agent = _writes(tmp_path, _load(tmp_path, Bare("a")))

    await agent.run_turn("go", [].append)

    assert _result(agent).split("\n")[1:] == ["[bare]"]


async def test_a_long_note_is_cut_to_200_characters(tmp_path: Path) -> None:
    # Bug caught: a plugin note of any length filling the tool result.
    agent = _writes(tmp_path, _load(tmp_path, Writer("a", notes=("x" * 5000,), change=False)))

    await agent.run_turn("go", [].append)

    assert "x" * 200 in _result(agent) and "x" * 201 not in _result(agent)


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


async def test_a_block_longer_than_the_room_is_cut_and_the_tool_text_stays_whole(tmp_path: Path) -> None:
    # Bug caught: a plugin block pushing the result past the limit and the cut eating the tool's own text.
    from src.loop import TOOL_OUTPUT_LIMIT

    agent = _writes(tmp_path, _load(tmp_path, Answers("a", AfterWrite(block="z\n" * TOOL_OUTPUT_LIMIT))))

    await agent.run_turn("go", [].append)

    out = _result(agent)
    assert len(out) <= TOOL_OUTPUT_LIMIT and "\n\nz\nz" in out


async def test_the_room_is_the_limit_minus_the_output_minus_two_for_each_plugin(tmp_path: Path) -> None:
    # Bug caught: room computed once from the tool text, so a later plugin overfills what an earlier one used.
    from src.loop import TOOL_OUTPUT_LIMIT

    first = Answers("a", AfterWrite(block="b" * 50))
    second = Answers("b", None)
    agent = _writes(tmp_path, _load(tmp_path, first, second))

    await agent.run_turn("go", [].append)

    out = _result(agent)
    base = len(out) - len("\n\n" + "b" * 50)
    assert first.rooms == [TOOL_OUTPUT_LIMIT - base - 2]
    assert second.rooms == [TOOL_OUTPUT_LIMIT - len(out) - 2]


async def test_a_malformed_block_or_warnings_is_one_failure_and_the_notes_are_kept(tmp_path: Path) -> None:
    # Bug caught: one odd answer costing the plugin's notes, the other plugins' output or the tool result.
    bad_block = Answers("a", AfterWrite(("[a]",), False, 5))  # ty: ignore[invalid-argument-type]
    bad_warns = Answers("b", AfterWrite(("[b]",), False, "", "oops"))  # ty: ignore[invalid-argument-type]
    good = Answers("c", AfterWrite(("[c]",), False, "blk"))
    agent = _writes(tmp_path, _load(tmp_path, bad_block, bad_warns, good))
    events: list[Any] = []

    await agent.run_turn("go", events.append)

    warns = _warns(events)
    assert len(warns) == 2 and warns[0].startswith("plugin a failed") and warns[1].startswith("plugin b failed")
    assert _result(agent).endswith("\n[a]\n[b]\n[c]\n\nblk")


async def test_plugins_run_in_name_order_and_each_sees_the_file_as_the_earlier_one_left_it(tmp_path: Path) -> None:
    # Bug caught: plugins run in load/other order, or all reading the file as the tool wrote it.
    seen: list[str] = []

    class Reads(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            seen.append(path.read_text())
            return None

    agent = _writes(tmp_path, _load(tmp_path, Reads("b"), Writer("a")))

    await agent.run_turn("go", [].append)

    assert seen == ["ONE\n"]


async def test_a_cancel_during_one_plugins_after_write_never_calls_the_next_one(tmp_path: Path) -> None:
    # Bug caught: a later plugin's after_write (and the LSP block) running, and rewriting, after Esc (the formatters
    # are such a plugin now: Esc while one runs must not start the next).
    import asyncio

    class Cancelling(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            raise asyncio.CancelledError

    later = Writer("b")
    agent = _writes(tmp_path, _load(tmp_path, Cancelling("a"), later))
    with contextlib.suppress(asyncio.CancelledError):
        await agent.run_turn("go", lambda e: None)

    assert later.paths == [] and (tmp_path / "a.txt").read_text() == "one\n"


async def test_a_cancel_in_a_later_plugin_keeps_the_earlier_plugins_notes_in_the_result(tmp_path: Path) -> None:
    # Bug caught: Esc while the second plugin waits drops the first plugin's note although it rewrote the file.
    import asyncio

    entered = asyncio.Event()

    class Hangs(Writer):
        async def after_write(self, path: Path, room: int) -> AfterWrite | None:
            entered.set()
            await asyncio.sleep(3600)
            return None

    agent = _writes(tmp_path, _load(tmp_path, Writer("a", notes=("[a]",)), Hangs("b")))
    task = asyncio.create_task(agent.run_turn("go", lambda e: None))
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task

    assert _result(agent).endswith("\n[a]")


async def test_a_guarded_config_file_never_reaches_after_write(tmp_path: Path) -> None:
    plugin = Writer("w")
    (tmp_path / ".agent").mkdir()
    agent = _writes(tmp_path, _load(tmp_path, plugin), name=".agent/settings.json", watch=GuardWatch())

    await agent.run_turn("go", lambda e: None)

    assert plugin.paths == [] and "[upper]" not in _result(agent)


async def test_a_custom_agent_never_calls_after_write(tmp_path: Path) -> None:
    plugin = Writer("w")
    agent = _writes(tmp_path, _load(tmp_path, plugin), subagent="custom")

    await agent.run_turn("go", lambda e: None)

    assert plugin.paths == [] and (tmp_path / "a.txt").read_text() == "one\n"


async def test_without_an_after_write_plugin_the_hook_path_is_not_entered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: every write paying a file read and a thread hop though no plugin asked for it.
    entered: list[Path] = []

    async def spy(self: Plugins, path: Path):
        entered.append(path)
        return
        yield

    monkeypatch.setattr(Plugins, "after_write", spy)
    for plugins in (None, Plugins.empty(), _load(tmp_path, Fake("plain"))):
        agent = _writes(tmp_path, plugins)
        await agent.run_turn("go", lambda e: None)
        assert plugins is None or not plugins.has_after_write
    assert entered == []


async def test_a_malformed_notes_value_keeps_the_block_and_is_one_failure(tmp_path: Path) -> None:
    # Bug caught: bad notes dropping the valid block or raising out of the hook step.
    agent = _writes(tmp_path, _load(tmp_path, Answers("a", AfterWrite(5, False, "blk"))))  # ty: ignore[invalid-argument-type]
    events: list[Any] = []

    await agent.run_turn("go", events.append)

    [warn] = _warns(events)
    assert warn.startswith("plugin a failed") and _result(agent).endswith("\n\nblk")


async def _free(tmp_path: Path) -> int:
    from src.loop import TOOL_OUTPUT_LIMIT

    probe = _writes(tmp_path, _load(tmp_path, Answers("a", None)))
    await probe.run_turn("go", [].append)
    return TOOL_OUTPUT_LIMIT - len(_result(probe)) - 2


async def test_a_cut_never_lands_inside_an_escape_and_drops_whole_lines(tmp_path: Path) -> None:
    # Bug caught: cutting the addition at a character, leaving half of `\x1b`.
    free = await _free(tmp_path)
    block = "a" * (free - 3) + "\n" + "\x1b" * 5
    agent = _writes(tmp_path, _load(tmp_path, Answers("a", AfterWrite(block=block))))

    await agent.run_turn("go", [].append)

    out = _result(agent)
    assert "\\x" not in out and out.endswith("a" * (free - 3))


async def test_a_cut_drops_the_partial_secret_word(tmp_path: Path) -> None:
    # Bug caught: a token cut to a short prefix that the redactor no longer recognises.
    free = await _free(tmp_path)
    block = "ok\n" + "w" * (free - 3 - 12) + " ghp_" + "A" * 40
    agent = _writes(tmp_path, _load(tmp_path, Answers("a", AfterWrite(block=block))))

    await agent.run_turn("go", [].append)

    assert "ghp_" not in _result(agent)


async def test_the_room_given_to_a_plugin_is_never_negative(tmp_path: Path) -> None:
    # Bug caught: a plugin handed a negative room when the output already fills the limit.
    plugin = Answers("a", None)
    plugins = _load(tmp_path, plugin)

    [_ async for _ in plugins.after_write(tmp_path / "a.txt", lambda: -5)]

    assert plugin.rooms == [0]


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
    from src.approval import Choice, Decision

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
