from __future__ import annotations

import json
import os
import stat
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Message
from src.session.paths import workspace_dir
from src.session.recorder import FileRecorder, SessionWriteError
from src.testing.fakes import MemoryRecorder, RecordedTitle

NOW = datetime(2026, 11, 12, 15, 3, 18, tzinfo=UTC)
AC3_TEXT = "  Add   a --verbose\nflag to health check and also update the docs please  "


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    path = tmp_path / "work"
    path.mkdir()
    return path


@pytest.fixture
def directory(tmp_path: Path, workspace: Path) -> Path:
    return workspace_dir(tmp_path / "root", workspace)


@pytest.fixture
def recorder(directory: Path, workspace: Path) -> Iterator[FileRecorder]:
    rec = FileRecorder(directory, workspace, now=lambda: NOW)
    yield rec
    rec.close()


def lines(path: Path) -> list[dict[str, Any]]:
    text = path.read_text()
    assert text == "" or text.endswith("\n")
    return [json.loads(line) for line in text.splitlines()]


@contextmanager
def umask(value: int) -> Generator[None]:
    old = os.umask(value)
    try:
        yield
    finally:
        os.umask(old)


def mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def failing_write(
    monkeypatch: pytest.MonkeyPatch, fail_on: set[int], *, short: bool = False, zero: bool = False
) -> list[int]:
    """Make the n-th os.write call after this patch (1-based) fail. Returns the attempted call numbers."""
    real_write = os.write
    calls: list[int] = []

    def fake(fd: int, data: Any) -> int:
        calls.append(len(calls) + 1)
        if calls[-1] in fail_on:
            if zero:
                return 0
            if short:
                return real_write(fd, bytes(data)[: len(data) // 2])
            raise OSError(28, "No space left on device")
        return real_write(fd, data)

    monkeypatch.setattr(os, "write", fake)
    return calls


def test_a_short_write_is_an_error_and_the_line_is_completed_without_duplicates(
    monkeypatch: pytest.MonkeyPatch, recorder: FileRecorder
) -> None:
    recorder.message(Message("user", "one"), None)
    failing_write(monkeypatch, {1}, short=True)
    with pytest.raises(SessionWriteError):
        recorder.message(Message("assistant", "two\nlines of 日本語"), None)
    recorder.message(Message("user", "three"), None)

    assert recorder.path is not None
    records = lines(recorder.path)  # every line parses: no torn or doubled record
    assert [r["content"] for r in records if r["type"] == "message"] == [
        "one",
        "two\nlines of 日本語",
        "three",
    ]


# --- chosen titles (R4, AC14) -------------------------------------------------------------------


def test_a_title_on_a_started_session_appends_a_title_record(recorder: FileRecorder) -> None:
    recorder.message(Message("user", "why is test_capture failing"), None)
    recorder.title("payment capture bug")

    assert recorder.path is not None
    titles = [r for r in lines(recorder.path) if r["type"] == "title"]
    assert [t["title"] for t in titles] == ["why is test_capture failing", "payment capture bug"]
    assert titles[-1]["at"] == "2026-11-12T15:03:18Z"


def test_a_title_before_the_first_message_replaces_the_automatic_one(recorder: FileRecorder) -> None:
    recorder.title("empty plan work")
    assert recorder.path is None  # nothing is written before the first record

    recorder.message(Message("user", "hello"), None)

    assert recorder.path is not None
    records = lines(recorder.path)
    assert [r["type"] for r in records] == ["session", "title", "message"]
    assert records[1]["title"] == "empty plan work"


def test_a_title_before_the_first_message_goes_before_a_held_model_record(recorder: FileRecorder) -> None:
    recorder.title("empty plan work")
    recorder.model("qwen", 4096)
    recorder.message(Message("user", "hello"), None)

    assert recorder.path is not None
    assert [r["type"] for r in lines(recorder.path)] == ["session", "title", "model", "message"]


def test_a_failing_title_write_raises_and_adds_no_line(monkeypatch: pytest.MonkeyPatch, recorder: FileRecorder) -> None:
    recorder.message(Message("user", "one"), None)
    assert recorder.path is not None
    before = recorder.path.read_bytes()

    failing_write(monkeypatch, {1})
    with pytest.raises(SessionWriteError):
        recorder.title("payment capture bug")
    assert recorder.path.read_bytes() == before

    recorder.message(Message("user", "two"), None)  # the refused title is not written later
    assert all(r.get("title") != "payment capture bug" for r in lines(recorder.path))


def test_a_partly_written_title_is_rolled_back_and_not_completed_later(
    monkeypatch: pytest.MonkeyPatch, recorder: FileRecorder
) -> None:
    recorder.message(Message("user", "one"), None)
    assert recorder.path is not None
    before = recorder.path.read_bytes()

    failing_write(monkeypatch, {1}, short=True)
    with pytest.raises(SessionWriteError):
        recorder.title("payment capture bug")
    assert recorder.path.read_bytes() == before  # the part that was written is taken back
    assert recorder.saved_title == "one"

    recorder.message(Message("user", "two"), None)  # the refused title is not completed by this write
    assert [r["title"] for r in lines(recorder.path) if r["type"] == "title"] == ["one"]
    assert recorder.saved_title == "one"


def test_saved_title_is_the_automatic_one_until_a_title_is_chosen(recorder: FileRecorder) -> None:
    assert recorder.saved_title is None
    recorder.message(Message("user", "why is test_capture failing"), None)
    assert recorder.saved_title == "why is test_capture failing"

    recorder.title("payment capture bug")
    assert recorder.saved_title == "payment capture bug"


def test_saved_title_of_a_title_given_before_the_first_message(recorder: FileRecorder) -> None:
    recorder.title("empty plan work")
    assert recorder.saved_title == "empty plan work"

    recorder.message(Message("user", "hello"), None)
    assert recorder.saved_title == "empty plan work"


def test_memory_recorder_keeps_the_title() -> None:
    recorder = MemoryRecorder()
    recorder.title("payment capture bug")

    assert recorder.titles == ["payment capture bug"]
    assert recorder.records == [RecordedTitle("payment capture bug")]
    assert recorder.messages == []


# --- symlinks, ownership and folder modes -------------------------------------------------------


def snapshot(path: Path) -> tuple[int, list[str]]:
    return mode(path), sorted(p.name for p in path.iterdir())
