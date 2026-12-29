from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Done, Message, TextDelta, ToolCall
from sdk.tools.base import ToolContext

from engine.loop import Agent
from engine.session import FileRecorder
from engine.session.paths import workspace_dir
from engine.session.records import RecordError, SessionHeader, ToolMeta, dumps, message_to_obj
from engine.session.store import SessionError, SessionStore
from engine.session.timeline import MessageEntry
from engine.testing.fakes import RecordingApprover, ScriptedProvider
from engine.usage import Cost, usage_from_obj

STAMP = "2026-11-12T15:03:18Z"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    return path


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "root"


@pytest.fixture
def store(root: Path, workspace: Path) -> SessionStore:
    return SessionStore(root, workspace)


def msg_obj(message: Message, meta: ToolMeta | None = None) -> dict[str, Any]:
    return {**message_to_obj(message, meta), "at": STAMP}


def write_session(
    root: Path,
    workspace: Path,
    session_id: str,
    records: Sequence[dict[str, Any]] = (),
    *,
    title: str | None = None,
    mtime: float | None = None,
    header: dict[str, Any] | None = None,
) -> Path:
    """Write a session file by hand, so ids and contents are exact."""
    directory = workspace_dir(root, workspace)
    directory.mkdir(parents=True, exist_ok=True)
    header_obj = header or SessionHeader(session_id, str(workspace.resolve()), STAMP).to_obj()
    objs = [header_obj]
    if title is not None:
        objs.append({"type": "title", "title": title, "at": STAMP})
    objs.extend(records)
    path = directory / f"{session_id}.jsonl"
    path.write_text("".join(dumps(o) + "\n" for o in objs))
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def user(text: str) -> dict[str, Any]:
    return msg_obj(Message("user", text))


def assistant(text: str, calls: list[ToolCall] | None = None) -> dict[str, Any]:
    return msg_obj(Message("assistant", text, tool_calls=calls or []))


def tool(call_id: str, name: str, content: str, meta: ToolMeta | None = None) -> dict[str, Any]:
    return msg_obj(Message("tool", content, tool_call_id=call_id, name=name), meta)


def compaction(history: list[dict[str, Any]], pruned: int = 1, summarized: int = 2) -> dict[str, Any]:
    return {
        "type": "compaction",
        "history": history,
        "pruned": pruned,
        "summarized": summarized,
        "before": 900,
        "after": 400,
        "at": STAMP,
    }


def embedded(message: Message, meta: ToolMeta | None = None) -> dict[str, Any]:
    return message_to_obj(message, meta, embedded=True)


# --- timeline -----------------------------------------------------------------------------------


def test_timeline_returns_info_entries_and_the_unrecorded_flag(store: SessionStore, root: Path, workspace: Path) -> None:
    # Bug caught: timeline() reads another file than load() would, or loses the unrecorded flag.
    write_session(root, workspace, "01AAAAAAAAAAAAAAAAAAAAAAAA", [user("one"), assistant("two")], title="T")
    info, timeline, unrecorded = store.timeline("01AAAAAAAAAAAAAAAAAAAAAAAA")
    assert info.title == "T"
    assert [e.message.content for e in timeline.entries if isinstance(e, MessageEntry)] == ["one", "two"]
    assert unrecorded is True  # a hand-written header has no usage marker


ORIGINAL = "01AAAAAAAAAAAAAAAAAAAAAAAA"


def folder_names(root: Path, workspace: Path) -> list[str]:
    return sorted(p.name for p in workspace_dir(root, workspace).iterdir())


def test_fork_copies_the_records_leaves_the_original_alone_and_a_failed_write_leaves_no_file(
    monkeypatch: pytest.MonkeyPatch, store: SessionStore, root: Path, workspace: Path
) -> None:
    # Bug caught: a fork rewrites or touches the original, drops records, or leaves a half-written session behind.
    header = SessionHeader(ORIGINAL, str(workspace.resolve()), STAMP, tracks_usage=True).to_obj()
    path = write_session(root, workspace, ORIGINAL, [user("q"), assistant("a")], title="payment bug", header=header)
    before = path.read_bytes()
    lines = path.read_text().splitlines()
    names = folder_names(root, workspace)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", broken)
        with pytest.raises(SessionError, match="No space left on device"):
            store.fork(ORIGINAL)
    assert folder_names(root, workspace) == names and path.read_bytes() == before  # no new and no temporary file

    info = store.fork(ORIGINAL)

    assert info is not None and info.id != ORIGINAL and info.title == "payment bug (fork)"
    fork_lines = info.path.read_text().splitlines()
    assert json.loads(fork_lines[0])["id"] == info.id and fork_lines[1:-1] == lines[1:]
    assert json.loads(fork_lines[-1])["title"] == "payment bug (fork)"
    assert [m.content for m in store.load(info.id).history] == ["q", "a"]
    assert path.read_bytes() == before


def test_a_turn_removed_by_undo_stays_removed_when_the_session_is_loaded(store: SessionStore, root: Path, workspace: Path) -> None:
    # Bug caught: resume replays a turn that /undo removed, so the model sees an undone request again.
    undo = {"type": "undo", "keep": 2, "at": STAMP}
    write_session(root, workspace, ORIGINAL, [user("q"), assistant("a"), user("q2"), assistant("a2"), undo])

    assert [m.content for m in store.load(ORIGINAL).history] == ["q", "a"]


def test_a_redo_record_puts_the_undone_messages_back_and_a_bad_one_is_skipped(store: SessionStore, root: Path, workspace: Path) -> None:
    # Bug caught: resume dropping a redone turn (or its tool metadata), or one bad redo record breaking the load.
    call = ToolCall("c1", "write", {"path": "a"})
    answer, meta = Message("tool", "ok", tool_call_id="c1", name="write"), ToolMeta("write a", "wrote")
    embedded = [message_to_obj(Message("user", "q2"), None, embedded=True), message_to_obj(Message("assistant", "", [call]), None, embedded=True), message_to_obj(answer, meta, embedded=True)]
    redo = {"type": "redo", "messages": embedded, "at": STAMP}
    bad = {"type": "redo", "messages": [{"role": "nope"}], "at": STAMP}
    undo = {"type": "undo", "keep": 2, "at": STAMP}
    write_session(root, workspace, ORIGINAL, [user("q"), assistant("a"), user("q2"), assistant("a2"), undo, redo, bad])

    loaded = store.load(ORIGINAL)

    assert [m.content for m in loaded.history] == ["q", "a", "q2", "", "ok"] and loaded.tool_meta == {"c1": meta}
    assert [i.kind for i in loaded.items] == ["user", "assistant", "user", "tool"] and loaded.skipped_lines == 1


def test_each_message_keeps_its_own_tool_meta_when_call_ids_repeat(store: SessionStore, root: Path, workspace: Path) -> None:
    # Bug caught: a call shows as a later one that reused its id, also after a compaction or redo record, which were
    # written from the by-id lookup and so hold the wrong meta.
    first, second, third = ToolMeta("bash rm", "exit 1"), ToolMeta("bash ls", "exit 0"), ToolMeta("bash pwd", "exit 0")

    def turn(text: str, meta: ToolMeta) -> list[tuple[Message, ToolMeta | None]]:
        call = ToolCall("c", "bash", {"command": "x"})
        return [(Message("user", text), None), (Message("assistant", "", [call]), None), (Message("tool", "ok", tool_call_id="c", name="bash"), meta)]

    def embedded(messages: list[tuple[Message, ToolMeta | None]], wrong: ToolMeta | None) -> list[dict[str, Any]]:
        return [message_to_obj(m, wrong if m.role == "tool" else None, embedded=True) for m, _ in messages]

    early, late = [*turn("q", first), *turn("q2", second)], turn("q3", third)
    records = [
        *(msg_obj(m, meta) for m, meta in early),
        {"type": "compaction", "history": embedded(early, second), "pruned": 0, "summarized": 0, "at": STAMP},
        *(msg_obj(m, meta) for m, meta in late),
        {"type": "undo", "keep": 6, "at": STAMP},
        {"type": "redo", "messages": embedded(late, None), "at": STAMP},
    ]
    write_session(root, workspace, ORIGINAL, records)

    loaded = store.load(ORIGINAL)

    assert [meta for m, meta in zip(loaded.history, loaded.metas, strict=True) if m.role == "tool"] == [first, second, third]


async def test_cached_counts_survive_a_resume_and_a_file_without_them_loads(
    store: SessionStore, root: Path, workspace: Path
) -> None:
    # Bug caught: a reply's or a summary's cached count is not recorded or not written, a resume loses it, or a record
    # without the field (or with a bad one) is read wrongly.
    provider = ScriptedProvider(
        [[TextDelta("a"), Done(1000, 5, cached_tokens=900)], [TextDelta("b"), Done(10, 1)], [TextDelta("sum"), Done(50, 1, 40)]],
        context_window=100_000,
    )
    recorder = FileRecorder(workspace_dir(root, workspace), workspace)
    agent = Agent(provider, [], RecordingApprover(), ToolContext(workspace, 5.0), 5, recorder=recorder, compact_keep_turns=1)
    await agent.run_turn("one", lambda event: None)
    await agent.run_turn("two", lambda event: None)
    await agent.compact(lambda event: None)
    agent.close()

    loaded = store.load(store.list()[0].id)

    assert loaded.usage == agent.usage and loaded.usage.total.cached_tokens == 940
    old = {"type": "usage", "model": "m", "input_tokens": 7, "output_tokens": 3, "duration_ms": 1, "compaction": False, "at": "t"}
    assert usage_from_obj(old).cached_tokens == 0
    with pytest.raises(RecordError, match="cached_tokens"):
        usage_from_obj({**old, "cached_tokens": "9"})


async def test_an_older_session_counts_its_calls_as_unknown_once_the_model_reports_a_cost(
    store: SessionStore, root: Path, workspace: Path
) -> None:
    # Bug caught: a session from before costs shows a total that looks complete, or shows a cost though none was ever
    # reported; or resuming the session again gives another total.
    def spent(model: str) -> dict[str, Any]:
        numbers = {"input_tokens": 7, "output_tokens": 3, "duration_ms": 1}
        return {"type": "usage", "model": model, **numbers, "compaction": False, "at": STAMP}

    session_id = "01AAAAAAAAAAAAAAAAAAAAAAAA"
    write_session(root, workspace, session_id, [user("one"), spent("router/x"), spent("router/x"), spent("local"), assistant("a")])
    loaded = store.load(session_id)
    assert loaded.usage.cost is None

    provider = ScriptedProvider(
        [[TextDelta("b"), Done(10, 1, cost=0.02)]], model="router/x", context_window=100_000, reports_cost=True
    )
    agent = Agent(provider, [], RecordingApprover(), ToolContext(workspace, 5.0), 5)
    recorder = FileRecorder.resume(loaded.info.path, workspace)
    agent.reset(history=loaded.history, recorder=recorder, tool_meta=loaded.tool_meta, usage=loaded.usage)
    await agent.run_turn("two", lambda event: None)
    agent.close()

    assert agent.usage.cost == Cost(0.02, known=True, missing=2, others=True)
    assert store.load(session_id).usage == agent.usage
