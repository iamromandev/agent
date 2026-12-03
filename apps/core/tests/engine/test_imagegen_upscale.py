"""The upscale part of imagegen: output size rule, known-model table, cache check and argv (phase A: R2, R3, R8, R9)."""

from __future__ import annotations

from pathlib import Path

from core.engine.guardrails.setup import Guardrails
from core.engine.imagegen import (
    DEFAULT_UPSCALE_MODEL,
    MAX_UPSCALE_SIDE,
    UPSCALE_COMMAND,
    UPSCALE_EXTRA,
    UPSCALE_SCALES,
    ImageRequest,
    MfluxGenerator,
)

FILES = ("seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors")
FILES_7B = ("seedvr2_ema_7b_fp16.safetensors", "ema_vae_fp16.safetensors")
REPO = "numz/SeedVR2_comfyUI"
REVISION = "09ced71023636e9bc8cdf9cdecfb2625d1e691e8"




def test_the_constants_are_the_spiked_ones() -> None:
    assert UPSCALE_COMMAND == "mflux-upscale-seedvr2"
    assert DEFAULT_UPSCALE_MODEL == "seedvr2-3b"
    assert UPSCALE_EXTRA == ("--low-ram", "--quantize", "8")
    assert UPSCALE_SCALES == (2, 3, 4)
    assert MAX_UPSCALE_SIDE == 2048












def _snapshot(hub: Path, names: list[str], nested: bool = True, rev: str = REVISION) -> Path:
    """The new shared-store layout: snapshot link -> repo blobs link -> hub-level blobs/<2>/<hash>."""
    repo = hub / f"models--{REPO.replace('/', '--')}"
    snap = repo / "snapshots" / rev
    snap.mkdir(parents=True)
    (repo / "blobs").mkdir()
    for name in names:
        store = hub / "blobs" / "ab"
        store.mkdir(parents=True, exist_ok=True)
        (store / name).write_bytes(b"x" * 10)
        if nested:
            (repo / "blobs" / name).symlink_to(Path("..") / ".." / "blobs" / "ab" / name)
            (snap / name).symlink_to(Path("..") / ".." / "blobs" / name)
        else:
            (snap / name).write_bytes(b"x" * 10)
    return repo


















def _generator(tmp_path: Path, **kwargs: object) -> MfluxGenerator:
    return MfluxGenerator(tmp_path / "mflux", "m/x", 5, Guardrails.off(tmp_path), **kwargs)  # ty: ignore[invalid-argument-type]


def test_the_upscale_argv_is_one_item_per_value(tmp_path: Path) -> None:
    generator = _generator(tmp_path, extra=UPSCALE_EXTRA, kind="upscale")
    request = ImageRequest("", 1024, 1024, 1, 7, (tmp_path / "in-0.png",), scale=2, softness=0.5)
    out = tmp_path / "o"
    assert generator.argv(request, out) == [
        str(tmp_path / "mflux"),
        "--model", "m/x",
        "--image-path", str(tmp_path / "in-0.png"),
        "--resolution", "2x",
        "--seed", "7",
        "--softness", "0.5",
        "--low-ram", "--quantize", "8",
        "--output", str(out / "image.png"),
        "--no-exif",
    ]  # fmt: skip












