"""CheckpointStore.snapshot with the real git: contents, exclusions, isolation from the user's repository."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from core.engine.checkpoints.store import FILE_CAP, CheckpointStore
from core.engine.guardrails.setup import Guardrails

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return tmp_path / "data" / "agent" / "checkpoints"


def make_store(workspace: Path, data: Path, env: dict[str, str] | None = None, **kw: Any) -> CheckpointStore:
    return CheckpointStore(workspace, data, Guardrails.off(workspace), env or dict(os.environ), **kw)


def shadow(store: CheckpointStore, *args: str) -> str:
    done = subprocess.run(
        ["git", "--git-dir", str(store.folder), *args], capture_output=True, text=True, check=True, env={"PATH": os.environ["PATH"]}
    )
    return done.stdout


def files(store: CheckpointStore, commit: str) -> list[str]:
    return shadow(store, "ls-tree", "-r", "--name-only", commit).split()


async def test_gitignore_env_and_large_files_are_left_out(workspace: Path, data: Path) -> None:
    (workspace / ".gitignore").write_text("build/\n")
    (workspace / "build").mkdir()
    (workspace / "build" / "out.o").write_text("x")
    (workspace / ".env").write_text("SECRET=1")
    (workspace / "keep.txt").write_text("k")
    with (workspace / "big.bin").open("wb") as fh:
        fh.truncate(FILE_CAP + 1)
    store = make_store(workspace, data)

    snap = await store.snapshot()

    assert snap is not None
    assert files(store, snap.commit) == [".gitignore", "keep.txt"]
    assert snap.skipped_large == ("big.bin",)


















