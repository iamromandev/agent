"""The clipboard client: the subprocess is faked, the real clipboard is never touched."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest
from core.client import clipboard
from core.client.clipboard import ClipboardUnsupported, read_clipboard_image

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64


class FakeProc:
    def __init__(self, code: int = 0, err: bytes = b"", write: bytes | None = None, hang: bool = False) -> None:
        self.returncode: int | None = code
        self.pid = 999_999_999  # never a real group: the kill is faked too
        self._err, self._write, self._hang = err, write, hang
        self.dest: str | None = None

    async def communicate(self) -> tuple[bytes, bytes]:
        if self._hang:
            await asyncio.sleep(60)
        if self._write is not None and self.dest is not None:
            Path(self.dest).write_bytes(self._write)
        return b"", self._err

    async def wait(self) -> int:
        return 0


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch):
    state: dict = {"calls": [], "killed": 0, "proc": FakeProc(write=PNG)}
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(clipboard.shutil, "which", lambda name: None)

    async def create(*argv, **kwargs):
        state["calls"].append((argv, kwargs))
        proc = state["proc"]
        proc.dest = argv[-1]
        return proc

    async def kill(proc) -> None:
        state["killed"] += 1

    monkeypatch.setattr(clipboard.asyncio, "create_subprocess_exec", create)
    monkeypatch.setattr(clipboard, "kill_group", kill)
    return state


async def test_other_platforms_are_unsupported(fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ClipboardUnsupported):
        await read_clipboard_image(tmp_path)
    assert fake["calls"] == []




















# real processes: a fake `pngpaste` on PATH, nothing is mocked


def _fake_pngpaste(directory: Path, body: str) -> None:
    directory.mkdir(exist_ok=True)
    tool = directory / "pngpaste"
    tool.write_text("#!/bin/sh\n" + body + "\n")
    tool.chmod(0o755)


@pytest.fixture
def real(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    bin_dir = tmp_path / "bin"
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("PATH", f"{bin_dir}:/bin:/usr/bin")
    return bin_dir


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True










def test_stale_paste_folders_of_dead_pids_are_pruned(tmp_path: Path) -> None:
    old = time.time() - 3 * 86400
    dead = 2**22 + 12345 if not clipboard._alive(2**22 + 12345) else 0
    made = {
        "dead": tmp_path / f"agent-paste-{dead}-abc123",
        "live": tmp_path / f"agent-paste-{os.getpid()}-abc123",
        "fresh": tmp_path / f"agent-paste-{dead}-fresh1",
        "other": tmp_path / f"agent-paste-{dead}x-abc123",
        "cache": tmp_path / f"paste-{dead}-xyz789",
    }
    for folder in made.values():
        folder.mkdir()
    for name in ("dead", "live", "other", "cache"):
        os.utime(made[name], (old, old))
    (tmp_path / "target").mkdir()
    os.utime(tmp_path / "target", (old, old))
    link = tmp_path / f"agent-paste-{dead}-link12"
    link.symlink_to(tmp_path / "target")

    clipboard.prune_stale(tmp_path)

    assert not made["dead"].exists() and not made["cache"].exists()
    assert made["live"].exists() and made["fresh"].exists() and made["other"].exists()
    assert link.is_symlink() and (tmp_path / "target").exists()
