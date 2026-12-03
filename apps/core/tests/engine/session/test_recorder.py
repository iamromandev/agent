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
from core.engine.provider.base import Message
from core.engine.session.paths import workspace_dir
from core.engine.session.recorder import FileRecorder, SessionWriteError
from core.engine.usage import UsageRecord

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


def raw_lines(path: Path) -> list[str]:
    return path.read_bytes().decode().splitlines()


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














# --- symlinks, ownership and folder modes -------------------------------------------------------


def snapshot(path: Path) -> tuple[int, list[str]]:
    return mode(path), sorted(p.name for p in path.iterdir())














def _usage(model: str = "m", i: int = 100) -> UsageRecord:
    return UsageRecord(model, i, 20, 1500, False, "2026-11-18T10:00:00Z")




