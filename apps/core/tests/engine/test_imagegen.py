"""Discovery of mflux, the model cache check and the PNG check (AC1, AC2, AC8)."""

from __future__ import annotations

from pathlib import Path

from core.engine.imagegen import COMMAND, find_mflux


def _python(folder: Path) -> Path:
    python = folder / "python"
    python.write_text("")
    return python






def test_find_mflux_is_none_when_the_file_is_not_executable(tmp_path: Path) -> None:
    (tmp_path / COMMAND).write_text("")
    assert find_mflux("darwin", "arm64", _python(tmp_path)) is None








def _cache(root: Path, repo: str, snapshots: list[str]) -> None:
    folder = root / f"models--{repo.replace('/', '--')}" / "snapshots"
    folder.mkdir(parents=True)
    for name in snapshots:
        (folder / name).mkdir()
        (folder / name / "weights.bin").write_text("x")


















