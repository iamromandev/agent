"""The upscale role of `/images`: status from the known files, the dry-run rule and the warm-up (phase A: R9-R11)."""

from __future__ import annotations

from pathlib import Path

from core.engine.guardrails.setup import Guardrails
from core.engine.image_pull import ImagePuller, Role, free_space, model_status
from core.engine.imagegen import EDIT_EXTRA, UPSCALE_EXTRA, MfluxGenerator
from core.testing.image_fakes import fake_mflux

FILES = ("seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors")
REPO_DIR = "models--numz--SeedVR2_comfyUI"


def _env(tmp_path: Path) -> dict[str, str]:
    return {"HF_HUB_CACHE": str(tmp_path / "hub")}


REVISION = "09ced71023636e9bc8cdf9cdecfb2625d1e691e8"


def _nested(tmp_path: Path, sizes: dict[str, int], incomplete: str | None = None, rev: str = REVISION) -> None:
    """The shared-store layout: snapshot link -> repo blobs link -> hub-level blobs/<2>/<hash>."""
    hub = tmp_path / "hub"
    repo = hub / REPO_DIR
    (repo / "snapshots" / rev).mkdir(parents=True)
    (repo / "blobs").mkdir()
    (hub / "blobs" / "ab").mkdir(parents=True)
    for name, size in sizes.items():
        (hub / "blobs" / "ab" / name).write_bytes(b"x" * size)
        (repo / "blobs" / name).symlink_to(Path("..") / ".." / "blobs" / "ab" / name)
        (repo / "snapshots" / rev / name).symlink_to(Path("..") / ".." / "blobs" / name)
    if incomplete:
        (repo / "blobs" / incomplete).write_bytes(b"y")














def test_an_unrelated_stale_incomplete_does_not_make_a_complete_model_partial(tmp_path: Path) -> None:
    _nested(tmp_path, {FILES[0]: 700, FILES[1]: 90}, incomplete="zz.incomplete")
    assert model_status("upscale", "seedvr2-3b", _env(tmp_path)).state == "cached"
















def _puller(tmp_path: Path, hf: Path | None = None, disk: object = None, upscale: bool = True) -> ImagePuller:
    guard = Guardrails.off(tmp_path)
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    generators: dict[Role, MfluxGenerator | None] = {
        "generate": MfluxGenerator(fake_mflux(folder, "gen"), "org/gen", 5, guard),
        "edit": MfluxGenerator(fake_mflux(folder, "edit"), "org/edit", 5, guard, extra=EDIT_EXTRA),
        "upscale": (
            MfluxGenerator(fake_mflux(folder, "up"), "seedvr2-3b", 5, guard, extra=UPSCALE_EXTRA, kind="upscale")
            if upscale
            else None
        ),
    }
    return ImagePuller(generators, hf, guard, env=_env(tmp_path), disk=disk or free_space)  # ty: ignore[invalid-argument-type]












