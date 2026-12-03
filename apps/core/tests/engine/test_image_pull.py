"""ImagePuller against a fake mflux and a fake hf (AC3, AC4, AC8, AC9, AC11, AC12, AC14)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path

from core.engine.guardrails.setup import Guardrails
from core.engine.image_pull import ImagePuller, Role, free_space
from core.engine.imagegen import EDIT_EXTRA, MfluxGenerator
from core.testing.image_fakes import fake_mflux

HUB = "hub"


class Notes:
    def __init__(self) -> None:
        self.items: list[tuple[str, str]] = []
        self.progress: list[str] = []

    async def emit(self, level: str, text: str) -> None:
        self.items.append((level, text))

    def texts(self) -> list[str]:
        return [text for _, text in self.items]


def _cache(tmp_path: Path, model: str) -> None:
    folder = tmp_path / HUB / f"models--{model.replace('/', '--')}"
    (folder / "blobs").mkdir(parents=True)
    (folder / "snapshots" / "r").mkdir(parents=True)
    (folder / "blobs" / "b").write_bytes(b"x" * 1000)
    (folder / "snapshots" / "r" / "f").write_text("l")


def _puller(
    tmp_path: Path,
    guard: Guardrails | None = None,
    hf: Path | None = None,
    disk: Callable[[Path], tuple[int, Path]] | None = None,
    gen: bool = True,
    edit: bool = True,
) -> ImagePuller:
    guard = guard or Guardrails.off(tmp_path)
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    generators: dict[Role, MfluxGenerator | None] = {
        "generate": MfluxGenerator(fake_mflux(folder, "gen"), "org/gen", 5, guard) if gen else None,
        "edit": MfluxGenerator(fake_mflux(folder, "edit"), "org/edit", 5, guard, extra=EDIT_EXTRA) if edit else None,
    }
    return ImagePuller(generators, hf, guard, env={"HF_HUB_CACHE": str(tmp_path / HUB)}, disk=disk or free_space)


def _ignore(text: str) -> None:
    pass


async def _pull(puller: ImagePuller, roles: tuple[Role, ...], notes: Notes) -> None:
    await puller.pull(roles, notes.emit, _ignore)




























def test_release_frees_an_unused_reservation(tmp_path: Path) -> None:
    puller = _puller(tmp_path)
    puller.reserve()
    puller.release()
    assert not puller.busy














async def _pids(path: Path) -> list[int]:
    for _ in range(100):
        if path.exists() and path.read_text().count(" "):
            return [int(p) for p in path.read_text().split()]
        await asyncio.sleep(0.05)
    raise AssertionError("fake mflux never started")


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


async def _all_gone(pids: list[int]) -> None:
    for _ in range(100):
        if all(_gone(p) for p in pids):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("process still alive")








