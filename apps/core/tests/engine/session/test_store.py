from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from core.engine.provider.base import Message, ToolCall
from core.engine.session.paths import workspace_dir
from core.engine.session.recorder import FileRecorder
from core.engine.session.records import SessionHeader, ToolMeta, dumps, message_to_obj
from core.engine.session.store import (
    LoadedSession,
    SessionStore,
)
from core.engine.usage import UsageRecord

CLI_DIR = Path(__file__).resolve().parents[3]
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


@pytest.fixture
def two_sessions(root: Path, workspace: Path) -> None:
    write_session(root, workspace, "01JF3KAAAAAAAAAAAAAAAAAAAA", [user("a")], mtime=1_000)
    write_session(root, workspace, "01JF3MBBBBBBBBBBBBBBBBBBBB", [user("b")], mtime=2_000)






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
from core.engine.provider.base import Message
from core.engine.session.recorder import FileRecorder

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

LONE = "bad \ud800 text \udfff end"


def record_and_load(root: Path, workspace: Path, messages: list[Message]) -> LoadedSession:
    recorder = FileRecorder(workspace_dir(root, workspace), workspace)
    try:
        for message in messages:
            recorder.message(message, None)
    finally:
        recorder.close()
    [info] = SessionStore(root, workspace).list()
    return SessionStore(root, workspace).load(info.id)


# --- resuming after a cut tail ------------------------------------------------------------------


def started_session(root: Path, workspace: Path, messages: list[Message]) -> Path:
    recorder = FileRecorder(workspace_dir(root, workspace), workspace)
    for message in messages:
        recorder.message(message, None)
    recorder.close()
    assert recorder.path is not None
    return recorder.path


# --- deeply nested JSON and absurd timestamps ---------------------------------------------------

DEEP = b"[" * 200_000
DEEP_ID = "01DDDDDDDDDDDDDDDDDDDDDDDD"




# --- the id is the file name --------------------------------------------------------------------

ORIGINAL_ID = "01OOOOOOOOOOOOOOOOOOOOOOOO"
COPY_ID = "01CCCCCCCCCCCCCCCCCCCCCCCC"






# --- symlinks and special files -----------------------------------------------------------------

LINK_ID = "01LLLLLLLLLLLLLLLLLLLLLLLL"


def symlinked_session(root: Path, workspace: Path, tmp_path: Path) -> tuple[Path, Path]:
    """A valid session file kept elsewhere, with a symlink to it where the store looks."""
    real = write_session(root, workspace, LINK_ID, [user("x")], title="t")
    target = real.rename(tmp_path / "elsewhere.jsonl")
    real.symlink_to(target)
    return real, target






# --- undo records ------------------------------------------------------------------------------


def undo_record(keep: object) -> dict[str, Any]:
    return {"type": "undo", "keep": keep, "at": STAMP}


def three_turns() -> list[dict[str, Any]]:
    return [user("one"), assistant("a1"), user("two"), assistant("a2"), user("three"), assistant("a3")]






# --- todo list ---------------------------------------------------------------------------------


def todo_turn(call_id: str, *pairs: tuple[str, str], ok: bool = True) -> list[dict[str, Any]]:
    items = [{"content": c, "status": s} for c, s in pairs]
    records = [assistant("", [ToolCall(call_id, "todo", {"items": items})])]
    if ok:
        records.append(tool(call_id, "todo", "Updated", ToolMeta("todo", "x")))
    return records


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


def usage_obj(model: str = "m", i: int = 100, o: int = 20, ms: int = 1000, compaction: bool = False) -> dict[str, Any]:
    return UsageRecord(model, i, o, ms, compaction, STAMP).to_obj()


def load_records(store: SessionStore, root: Path, workspace: Path, records: list[dict[str, Any]]) -> LoadedSession:
    write_session(root, workspace, "01AAAAAAAAAAAAAAAAAAAAAAAA", records)
    return store.load("01AAAAAAAAAAAAAAAAAAAAAAAA")






def new_header(workspace: Path) -> dict[str, Any]:
    return SessionHeader("01AAAAAAAAAAAAAAAAAAAAAAAA", str(workspace.resolve()), STAMP, tracks_usage=True).to_obj()


# --- images -----------------------------------------------------------------------------------

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"data"
















