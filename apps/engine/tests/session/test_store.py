from __future__ import annotations

import json
import os
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Message, ToolCall
from src.session.paths import workspace_dir
from src.session.records import SessionHeader, ToolMeta, dumps, message_to_obj
from src.session.store import (
    UNTITLED,
    SessionError,
    SessionNotFound,
    SessionStore,
)
from src.session.timeline import MessageEntry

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


# --- list -------------------------------------------------------------------------------------


# --- find -------------------------------------------------------------------------------------


# --- load -------------------------------------------------------------------------------------


def test_load_ignores_blank_lines_and_unknown_record_types(
    store: SessionStore, root: Path, workspace: Path
) -> None:
    path = write_session(root, workspace, "01AAAAAAAAAAAAAAAAAAAAAAAA", [user("one")])
    with path.open("a") as f:
        f.write('\n{"type":"from-the-future","x":1}\n')
    loaded = store.load("01AAAAAAAAAAAAAAAAAAAAAAAA")
    assert [m.content for m in loaded.history] == ["one"]
    assert loaded.skipped_lines == 0


# --- crash safety (NFR1) ----------------------------------------------------------------------

CHILD = """
import sys
from pathlib import Path
from sdk.provider import Message
from src.session.recorder import FileRecorder

recorder = FileRecorder(Path(sys.argv[1]), Path(sys.argv[2]))
payload = "x" * 20_000
count = 0
while True:
    recorder.message(Message("user" if count % 2 == 0 else "assistant", f"{count} {payload}"), None)
    count += 1
    if count == 1:
        print("written", flush=True)
"""


# --- lone surrogates and non-UTF-8 workspace paths ----------------------------------------------


# --- resuming after a cut tail ------------------------------------------------------------------


# --- deeply nested JSON and absurd timestamps ---------------------------------------------------

DEEP = b"[" * 200_000


# --- the id is the file name --------------------------------------------------------------------


# --- symlinks and special files -----------------------------------------------------------------


# --- undo records ------------------------------------------------------------------------------


# --- todo list ---------------------------------------------------------------------------------


# --- model switches ---------------------------------------------------------------------------


def model_record(name: str, window: int) -> dict[str, Any]:
    return {"type": "model", "at": STAMP, "model": name, "window": window}


def test_an_undo_that_cuts_back_past_a_model_notice_removes_it(
    store: SessionStore, root: Path, workspace: Path
) -> None:
    write_session(
        root, workspace, "01AAAAAAAAAAAAAAAAAAAAAAAA",
        [user("q"), assistant("a"), model_record("m", 4096), user("q2"), assistant("a2"), {"type": "undo", "keep": 0, "at": STAMP}],
    )

    loaded = store.load("01AAAAAAAAAAAAAAAAAAAAAAAA")

    assert loaded.items == []
    assert loaded.history == []


# --- usage records -----------------------------------------------------------------------------


# --- images -----------------------------------------------------------------------------------

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"data"

# --- fork (R5, R6, R8, R12, NFR1, NFR2) ---------------------------------------------------------

ORIGINAL = "01AAAAAAAAAAAAAAAAAAAAAAAA"


def tracked_header(workspace: Path) -> dict[str, Any]:
    return SessionHeader(ORIGINAL, str(workspace.resolve()), STAMP, tracks_usage=True).to_obj()


def folder_names(root: Path, workspace: Path) -> list[str]:
    return sorted(p.name for p in workspace_dir(root, workspace).iterdir())


def test_fork_copies_the_records_under_a_new_id_with_a_fork_title(
    store: SessionStore, root: Path, workspace: Path
) -> None:
    path = write_session(
        root, workspace, ORIGINAL, [user("q"), assistant("a")], title="payment capture bug", header=tracked_header(workspace)
    )
    original_lines = path.read_text().splitlines()

    info = store.fork(ORIGINAL)

    assert info is not None
    assert info.id != ORIGINAL
    assert info.path == workspace_dir(root, workspace) / f"{info.id}.jsonl"
    assert info.title == "payment capture bug (fork)"
    assert info.message_count == 2
    fork_lines = info.path.read_text().splitlines()
    header = json.loads(fork_lines[0])
    assert header["id"] == info.id
    assert header["workspace"] == str(workspace.resolve())
    assert header["usage"] == 1  # the original's tracks_usage
    assert fork_lines[1:-1] == original_lines[1:]  # the original's records, byte for byte
    last = json.loads(fork_lines[-1])
    assert last["type"] == "title"
    assert last["title"] == "payment capture bug (fork)"
    loaded = store.load(info.id)
    assert [m.content for m in loaded.history] == ["q", "a"]


def test_fork_leaves_the_original_file_byte_identical(store: SessionStore, root: Path, workspace: Path) -> None:
    path = write_session(root, workspace, ORIGINAL, [user("q"), assistant("a")], title="t")
    before = path.read_bytes()

    store.fork(ORIGINAL)

    assert path.read_bytes() == before


def test_fork_of_an_untitled_session_is_untitled(store: SessionStore, root: Path, workspace: Path) -> None:
    write_session(root, workspace, ORIGINAL, [user("q")])

    info = store.fork(ORIGINAL)

    assert info is not None
    assert info.title == UNTITLED
    assert b'"type":"title"' not in info.path.read_bytes()


def test_fork_of_a_session_with_no_message_gives_none_and_writes_nothing(
    store: SessionStore, root: Path, workspace: Path
) -> None:
    write_session(root, workspace, ORIGINAL, [model_record("m", 4096)], title="t")
    before = folder_names(root, workspace)

    assert store.fork(ORIGINAL) is None
    assert folder_names(root, workspace) == before


def test_fork_of_an_unknown_id_raises_session_not_found(store: SessionStore, root: Path, workspace: Path) -> None:
    workspace_dir(root, workspace).mkdir(parents=True)
    with pytest.raises(SessionNotFound):
        store.fork("01ZZZZZZZZZZZZZZZZZZZZZZZZ")


def test_fork_file_is_mode_0600_and_is_not_named_like_a_session_while_written(
    monkeypatch: pytest.MonkeyPatch, store: SessionStore, root: Path, workspace: Path
) -> None:
    write_session(root, workspace, ORIGINAL, [user("q")], title="t")
    real_link = os.link
    sources: list[str] = []

    def spy(src: Any, dst: Any) -> None:
        sources.append(os.fspath(src))
        real_link(src, dst)

    monkeypatch.setattr(os, "link", spy)

    info = store.fork(ORIGINAL)

    assert info is not None
    assert stat.S_IMODE(info.path.stat().st_mode) == 0o600
    assert len(sources) == 1
    assert not sources[0].endswith(".jsonl")


def test_fork_does_not_copy_a_cut_last_line(store: SessionStore, root: Path, workspace: Path) -> None:
    path = write_session(root, workspace, ORIGINAL, [user("q")], title="t")
    with path.open("a") as f:
        f.write('{"type":"message","role":"user","content":"cut')

    info = store.fork(ORIGINAL)

    assert info is not None
    assert '"content":"cut' not in info.path.read_text()
    assert [m.content for m in store.load(info.id).history] == ["q"]


@pytest.mark.parametrize("failing", ["link", "write"])
def test_a_failed_fork_write_leaves_no_session_file(
    monkeypatch: pytest.MonkeyPatch, store: SessionStore, root: Path, workspace: Path, failing: str
) -> None:
    path = write_session(root, workspace, ORIGINAL, [user("q"), assistant("a")], title="t")
    before_bytes = path.read_bytes()
    before_names = folder_names(root, workspace)

    def broken(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, failing, broken)

    with pytest.raises(SessionError, match="No space left on device"):
        store.fork(ORIGINAL)

    assert folder_names(root, workspace) == before_names  # no new file and no temporary file
    assert path.read_bytes() == before_bytes


def test_a_fork_that_cannot_be_read_back_leaves_no_session_file(
    monkeypatch: pytest.MonkeyPatch, store: SessionStore, root: Path, workspace: Path
) -> None:
    path = write_session(root, workspace, ORIGINAL, [user("q"), assistant("a")], title="t")
    before_bytes = path.read_bytes()
    before_names = folder_names(root, workspace)
    real_read = SessionStore._read
    calls: list[str] = []

    def flaky(self: SessionStore, read_path: Path) -> Any:
        calls.append(read_path.name)
        if len(calls) == 2:  # the original read succeeded: the copy cannot be read back
            raise SessionError("boom read back")
        return real_read(self, read_path)

    monkeypatch.setattr(SessionStore, "_read", flaky)

    with pytest.raises(SessionError, match="boom read back"):
        store.fork(ORIGINAL)

    assert folder_names(root, workspace) == before_names
    assert path.read_bytes() == before_bytes


# --- timeline -----------------------------------------------------------------------------------


def test_timeline_returns_info_entries_and_the_unrecorded_flag(store: SessionStore, root: Path, workspace: Path) -> None:
    # Bug caught: timeline() reads another file than load() would, or loses the unrecorded flag.
    write_session(root, workspace, "01AAAAAAAAAAAAAAAAAAAAAAAA", [user("one"), assistant("two")], title="T")
    info, timeline, unrecorded = store.timeline("01AAAAAAAAAAAAAAAAAAAAAAAA")
    assert info.title == "T"
    assert [e.message.content for e in timeline.entries if isinstance(e, MessageEntry)] == ["one", "two"]
    assert unrecorded is True  # a hand-written header has no usage marker


def test_timeline_fails_like_load_for_an_unknown_or_unsafe_id(store: SessionStore) -> None:
    # Bug caught: export accepts an id (a path) that load() refuses.
    for bad in ("01MISSINGMISSINGMISSINGMIS", "../x"):
        with pytest.raises(SessionNotFound) as expected:
            store.load(bad)
        with pytest.raises(SessionNotFound) as got:
            store.timeline(bad)
        assert str(got.value) == str(expected.value)


def test_timeline_fails_like_load_for_a_wrong_workspace_file(store: SessionStore, root: Path, workspace: Path) -> None:
    # Bug caught: the header checks are not shared, so a foreign session file can be exported.
    header = SessionHeader("01BBBBBBBBBBBBBBBBBBBBBBBB", "/elsewhere", STAMP).to_obj()
    write_session(root, workspace, "01BBBBBBBBBBBBBBBBBBBBBBBB", [user("x")], header=header)
    with pytest.raises(SessionError) as expected:
        store.load("01BBBBBBBBBBBBBBBBBBBBBBBB")
    with pytest.raises(SessionError) as got:
        store.timeline("01BBBBBBBBBBBBBBBBBBBBBBBB")
    assert str(got.value) == str(expected.value)
