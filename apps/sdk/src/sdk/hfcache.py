"""The Hugging Face cache: where a model lives and whether it is downloaded. UI-free and stdlib only."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelFiles:
    """A model alias mflux resolves itself: the Hugging Face repo and the files it fetches from it."""

    repo: str
    files: tuple[str, ...]
    revision: str | None = None  # the snapshot mflux pins (`ModelRevisions`); None: any snapshot counts


_SEEDVR2_REVISION = "09ced71023636e9bc8cdf9cdecfb2625d1e691e8"
_SEEDVR2 = ModelFiles(
    "numz/SeedVR2_comfyUI", ("seedvr2_ema_3b_fp16.safetensors", "ema_vae_fp16.safetensors"), _SEEDVR2_REVISION
)
_SEEDVR2_7B = ModelFiles(
    "numz/SeedVR2_comfyUI", ("seedvr2_ema_7b_fp16.safetensors", "ema_vae_fp16.safetensors"), _SEEDVR2_REVISION
)
# mflux lower-cases the name before it looks an alias up, so keys are lower case and lookups use `.lower()`
KNOWN_MODELS: dict[str, ModelFiles] = {"seedvr2-3b": _SEEDVR2, "seedvr2": _SEEDVR2, "seedvr2-7b": _SEEDVR2_7B}


def is_alias(model: str) -> bool:
    """mflux's alias branch wins over a folder of the same name in the cwd."""
    return model.lower() in KNOWN_MODELS


def resolve_model(model: str) -> tuple[str, tuple[str, ...] | None]:
    """(repo id, the files mflux fetches) for a known alias; (model, None) for a repo id or a folder."""
    known = KNOWN_MODELS.get(model.lower())
    return (model, None) if known is None else (known.repo, known.files)


def hub_cache(env: Mapping[str, str]) -> Path:
    if env.get("HF_HUB_CACHE"):
        return Path(env["HF_HUB_CACHE"])
    if env.get("HF_HOME"):
        return Path(env["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def snapshot_files(
    repo: str, files: tuple[str, ...], env: Mapping[str, str], revision: str | None = None
) -> tuple[dict[str, int], bool]:
    """(size of each listed file found in some snapshot of `repo`, whether a link is dangling or a download is
    unfinished). `stat` follows links, so the shared-store layout (snapshot -> blobs -> hub-level blobs) works."""
    folder = hub_cache(env) / f"models--{repo.replace('/', '--')}"
    found: dict[str, int] = {}
    unfinished = False
    try:
        snapshots = [
            entry
            for entry in (folder / "snapshots").iterdir()
            if entry.is_dir() and (revision is None or entry.name == revision)
        ]
    except OSError:
        snapshots = []
    blobs = folder / "blobs"
    for snapshot in snapshots:
        for name in files:
            link = snapshot / name
            try:
                found[name] = max(found.get(name, 0), link.stat().st_size)
            except OSError:
                unfinished = unfinished or os.path.lexists(link)
            # huggingface_hub keeps a download as `blobs/<blob hash>.incomplete`; the link names the hash
            with contextlib.suppress(OSError):
                unfinished = unfinished or (blobs / f"{Path(os.readlink(link)).name}.incomplete").exists()
    # A listed file that is not there yet has no link, so no `.incomplete` can be tied to it. A stale `.incomplete`
    # of some other file must not make a complete model `partial`, so one counts only while a listed file is missing.
    if len(found) < len(files):
        with contextlib.suppress(OSError):
            unfinished = unfinished or any(blob.name.endswith(".incomplete") for blob in blobs.iterdir())
    return found, unfinished


def model_cached(model: str, env: Mapping[str, str] = os.environ) -> bool:
    """True when the model is in the local Hugging Face cache (or is a folder that exists). A known alias needs every
    file mflux fetches; other models need any file in a snapshot."""
    if not is_alias(model) and Path(model).is_dir():
        return True
    repo, files = resolve_model(model)
    if files is not None:
        found, _ = snapshot_files(repo, files, env, KNOWN_MODELS[model.lower()].revision)
        return len(found) == len(files)
    snapshots = hub_cache(env) / f"models--{model.replace('/', '--')}" / "snapshots"
    try:
        return any(any(entry.iterdir()) for entry in snapshots.iterdir() if entry.is_dir())
    except OSError:
        return False
