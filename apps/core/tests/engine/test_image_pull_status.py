"""Model status, formatting and the warm-up PNG of `/images` (AC1, AC2, NFR2)."""

from __future__ import annotations

from pathlib import Path

from core.engine.image_pull import (
    ModelStatus,
    model_status,
    repo_folder,
)


def _env(tmp_path: Path) -> dict[str, str]:
    return {"HF_HUB_CACHE": str(tmp_path / "hub")}


def _snapshot(tmp_path: Path, model: str, blob_sizes: list[int], incomplete: bool = False) -> None:
    folder = repo_folder(model, _env(tmp_path))
    (folder / "blobs").mkdir(parents=True)
    (folder / "snapshots" / "abc").mkdir(parents=True)
    for index, size in enumerate(blob_sizes):
        blob = folder / "blobs" / f"b{index}"
        blob.write_bytes(b"x" * size)
        (folder / "snapshots" / "abc" / f"f{index}").write_text("link")
    if incomplete:
        (folder / "blobs" / "zz.incomplete").write_bytes(b"yy")












def test_a_folder_is_a_local_folder(tmp_path: Path) -> None:
    assert model_status("edit", str(tmp_path), _env(tmp_path)) == ModelStatus("edit", str(tmp_path), "local folder", None)














