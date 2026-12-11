from __future__ import annotations

import json
import os
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from sdk.provider import Message

from engine.session.paths import workspace_dir
from engine.session.recorder import FileRecorder, SessionWriteError

NOW = datetime(2026, 11, 12, 15, 3, 18, tzinfo=UTC)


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


# --- chosen titles (R4, AC14) -------------------------------------------------------------------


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


