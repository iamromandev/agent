"""The plugin's own settings: the process environment, then `.env` in the launch folder."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

from sdk.envfile import read_env

from image.clients.mflux import DEFAULT_EDIT_MODEL, DEFAULT_MODEL, DEFAULT_UPSCALE_MODEL

DEFAULT_TIMEOUT = 900.0

_NAMES = ("AGENT_IMAGE_MODEL", "AGENT_IMAGE_EDIT_MODEL", "AGENT_IMAGE_UPSCALE_MODEL", "AGENT_IMAGE_TIMEOUT")


class ImageSettings(NamedTuple):
    model: str
    edit_model: str
    upscale_model: str
    timeout: float


def load(root: Path, warn: Callable[[str], None], environ: Mapping[str, str] | None = None) -> ImageSettings:
    """Settings with today's defaults; an invalid timeout is a warning and the default is used."""
    values = read_env(root, _NAMES, environ)
    timeout = DEFAULT_TIMEOUT
    raw = values.get("AGENT_IMAGE_TIMEOUT")
    if raw is not None:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = math.nan
        if math.isfinite(parsed) and parsed > 0:
            timeout = parsed
        else:
            warn(f"AGENT_IMAGE_TIMEOUT must be a number greater than 0; using {DEFAULT_TIMEOUT:g}")
    return ImageSettings(
        values.get("AGENT_IMAGE_MODEL", DEFAULT_MODEL).strip(),
        values.get("AGENT_IMAGE_EDIT_MODEL", DEFAULT_EDIT_MODEL).strip(),
        values.get("AGENT_IMAGE_UPSCALE_MODEL", DEFAULT_UPSCALE_MODEL).strip(),
        timeout,
    )
