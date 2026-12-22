"""`/redo`: the redo helpers, and `Agent.redo` for file-log and checkpoint undo steps, its refusals and its clearing."""

from __future__ import annotations

import hashlib
import inspect
import os
import shutil
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from sdk.guardrails.setup import Guardrails
from sdk.provider import Done, Message, ProviderEvent, TextDelta, ToolCall, ToolCallEvent
from sdk.tools.base import ToolContext

from engine.approval import Choice, Decision
from engine.checkpoints.store import CheckpointStore
from engine.events import AgentEvent, Notice
from engine.loop import Agent
from engine.redo import apply_redo, capture_around, changed_since
from engine.session.paths import workspace_dir
from engine.session.recorder import FileRecorder
from engine.session.store import SessionStore
from engine.testing.fakes import Gate, MemoryRecorder, RecordingApprover, ScriptedProvider
from engine.tools import default_tools
from engine.undo import CHANGED, UndoResult

Script = list[list[ProviderEvent | Gate]]


class Events:
    def __init__(self) -> None:
        self.items: list[AgentEvent] = []

    def __call__(self, event: AgentEvent) -> None:
        self.items.append(event)

    def text(self) -> str:
        return "\n".join(e.text for e in self.items if isinstance(e, Notice))


def write_call(n: str, path: str, body: str) -> ToolCallEvent:
    return ToolCallEvent(ToolCall(f"w{n}", "write", {"path": path, "content": body}))


def turn(*calls: ToolCallEvent) -> Script:
    return [[*calls, Done(1, 1)], [TextDelta("ok"), Done(1, 1)]]


@pytest.fixture(autouse=True)
def _posix_sh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/sh")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


def make_agent(workspace: Path, script: Script, recorder: Any = None, **options: Any) -> Agent:
    return Agent(
        ScriptedProvider(script, context_window=100_000),
        default_tools(),
        RecordingApprover([Decision(Choice.ONCE)] * 30),
        ToolContext(workspace=workspace, bash_timeout=5.0),
        25,
        today=lambda: date(2026, 11, 12),
        recorder=recorder or MemoryRecorder(),
        **options,
    )


def test_redo_helpers_capture_apply_detect_edits_and_refuse_symlinks_and_oversize(tmp_path: Path) -> None:
    # Bug caught: a redo writing over an edited or symlinked path, losing a created folder, or holding an over-cap file.
    ws = (tmp_path / "ws").resolve()
    (ws / "d").mkdir(parents=True)
    (ws / "m.txt").write_text("after")
    (ws / "d" / "new.txt").write_text("created")
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")

    def restore() -> UndoResult:
        (ws / "m.txt").write_text("before")
        (ws / "d" / "new.txt").unlink()
        (ws / "d").rmdir()
        return UndoResult([("restored", "m.txt", None), ("deleted", "d/new.txt", None)])

    _, captured = capture_around(ws, ["m.txt", "d/new.txt"], restore)

    assert captured.redoable and captured.files == {"m.txt": b"after", "d/new.txt": b"created"}
    assert captured.left == {"m.txt": hashlib.sha256(b"before").hexdigest(), "d/new.txt": None}
    assert changed_since(ws, captured.left) == []
    (ws / "m.txt").write_text("edited")
    assert changed_since(ws, captured.left) == ["m.txt"]
    (ws / "m.txt").unlink()
    (ws / "m.txt").symlink_to(outside)
    assert changed_since(ws, captured.left) == ["m.txt"]
    assert [e[:2] for e in apply_redo(ws, {"m.txt": b"after"}).entries] == [("skipped", "m.txt")]
    assert outside.read_text() == "secret"
    (ws / "m.txt").unlink()
    (ws / "m.txt").write_text("before")
    assert [e[:2] for e in apply_redo(ws, captured.files).entries] == [("restored", "m.txt"), ("restored", "d/new.txt")]
    assert (ws / "m.txt").read_text() == "after" and (ws / "d" / "new.txt").read_text() == "created"
    (ws / "m.txt").write_text("edited after the pre-check")  # the TOCTOU: edited between the check and the write
    toctou = apply_redo(ws, captured.files, captured.left).entries
    assert [e[:3] for e in toctou if e[1] == "m.txt"] == [("skipped", "m.txt", CHANGED)]
    assert (ws / "m.txt").read_text() == "edited after the pre-check"
    (ws / "m.txt").write_text("before")
    # a folder at the target path and a symlinked parent folder are refused with the changed reason, nothing escapes
    (ws / "dirpath").mkdir()
    (ws / "linkdir").symlink_to(tmp_path)
    refused = apply_redo(ws, {"dirpath": b"x", "linkdir/escape.txt": b"x", "m.txt": b"after"}).entries
    assert [e[:3] for e in refused] == [
        ("skipped", "dirpath", CHANGED),
        ("skipped", "linkdir/escape.txt", CHANGED),
        ("restored", "m.txt", None),
    ]
    assert not (tmp_path / "escape.txt").exists() and (ws / "dirpath").is_dir()
    (ws / "m.txt").write_text("before")
    _, big = capture_around(ws, ["m.txt"], lambda: UndoResult([("restored", "m.txt", None)]), file_limit=2)
    assert not big.redoable and big.files == {}


@pytest.mark.parametrize("checkpoints", [False, True])
async def test_redo_brings_back_two_undone_turns_files_history_diff_and_the_session_file(
    tmp_path: Path, workspace: Path, checkpoints: bool
) -> None:
    # Bug caught: redo losing a level, the history or tool metadata, the undo step (/undo, /diff) or the session record.
    if checkpoints and shutil.which("git") is None:
        pytest.skip("needs git")
    store = CheckpointStore(workspace, tmp_path / "data", Guardrails.off(workspace), dict(os.environ)) if checkpoints else None
    root = tmp_path / "root"
    directory = workspace_dir(root, workspace)
    directory.mkdir(parents=True)
    recorder = FileRecorder(directory, workspace, lambda: datetime(2026, 12, 10, tzinfo=UTC))
    script = [*turn(write_call("1", "a.txt", "one")), *turn(write_call("2", "b.txt", "two"))]
    agent = make_agent(workspace, script, recorder, checkpoints=store)
    await agent.run_turn("first", Events())
    await agent.run_turn("second", Events())
    history, meta = list(agent.history), dict(agent.tool_meta)

    await agent.undo(Events())
    await agent.undo(Events())
    assert not (workspace / "a.txt").exists() and not (workspace / "b.txt").exists() and len(agent.history) < len(history)
    one = await agent.redo(Events())
    assert one.prompt == "first" and (workspace / "a.txt").exists() and not (workspace / "b.txt").exists()
    two = await agent.redo(Events())

    assert two.prompt == "second" and two.messages[0].content == "second"
    assert (workspace / "a.txt").read_text() == "one" and (workspace / "b.txt").read_text() == "two"
    assert agent.history == history and agent.tool_meta == meta
    diff = await agent.last_turn_diff()
    assert diff is not None and [item.path for item in diff.items] == ["b.txt"]
    assert recorder.path is not None
    loaded = SessionStore(root, workspace).load(recorder.path.stem)
    assert loaded.history == agent.history and loaded.tool_meta == agent.tool_meta
    await agent.undo(Events())  # the redone step is an undo step again
    assert not (workspace / "b.txt").exists() and (workspace / "a.txt").exists() and len(agent.history) < len(history)
    nothing = Events()
    await agent.redo(Events())
    await agent.redo(nothing)
    assert "Nothing to redo" in nothing.text()


async def test_redo_refuses_when_files_were_edited_naming_five_and_changes_nothing(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a redo overwriting files the user changed since the undo, or listing every file, or losing the step.
    names = [f"f{i}.txt" for i in range(7)]
    agent = make_agent(workspace, turn(*(write_call(str(i), n, "x") for i, n in enumerate(names))))
    await agent.run_turn("make files", Events())
    await agent.undo(Events())
    history = list(agent.history)
    for n in names:
        (workspace / n).write_text("mine")
    events = Events()

    outcome = await agent.redo(events)

    assert outcome.prompt is None and agent.history == history
    assert sum(n in events.text() for n in names) == 5
    assert all((workspace / n).read_text() == "mine" for n in names)
    for n in names:
        (workspace / n).unlink()
    assert (await agent.redo(Events())).prompt == "make files"  # the step was kept

    # the conversation changed after an undo: warn, change no file and no history
    await agent.undo(Events())
    agent.history.append(Message("user", "extra"))
    history, events = list(agent.history), Events()
    assert (await agent.redo(events)).prompt is None and agent.history == history
    assert "conversation changed" in events.text() and not any((workspace / n).exists() for n in names)

    # a file edited after the pre-check: it is skipped, kept as the user left it, and the warning says so
    monkeypatch.setattr("engine.loop.changed_since", lambda *_: [])
    other = make_agent(workspace, turn(write_call("1", "p.txt", "x"), write_call("2", "q.txt", "y")))
    await other.run_turn("two files", Events())
    await other.undo(Events())
    (workspace / "p.txt").write_text("mine")
    events = Events()
    assert (await other.redo(events)).prompt == "two files"
    assert (workspace / "p.txt").read_text() == "mine" and (workspace / "q.txt").read_text() == "y"
    assert "1 skipped: p.txt (they stay as the undo left them)" in events.text()


async def test_redo_is_cleared_by_a_new_prompt_a_shell_command_a_compaction_and_a_reset(workspace: Path) -> None:
    # Bug caught: a stale redo step surviving something that changes the history it was cut from.
    actions = {
        "prompt": lambda a: a.run_turn("next", Events()),
        "shell": lambda a: a.shell("true", Events()),
        "compact": lambda a: a.compact(Events()),
        "reset": lambda a: a.reset(recorder=MemoryRecorder()),
    }
    for name, act in actions.items():
        (workspace / "a.txt").unlink(missing_ok=True)
        agent = make_agent(workspace, [*turn(write_call("1", "a.txt", "one")), [TextDelta("again"), Done(1, 1)]])
        await agent.run_turn("first", Events())
        await agent.undo(Events())
        result = act(agent)
        if inspect.isawaitable(result):
            await result
        history, events = list(agent.history), Events()

        outcome = await agent.redo(events)

        assert outcome.prompt is None and agent.history == history, name
        assert "Nothing to redo" in events.text() and not (workspace / "a.txt").exists(), name
