"""The server's own settings: the process environment only (the mcp.json entry's `env`, then the agent's filtered
environment). The workspace `.env` is never read."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from typing import NamedTuple

from image.clients.mflux import DEFAULT_EDIT_MODEL, DEFAULT_MODEL, DEFAULT_UPSCALE_MODEL

DEFAULT_TIMEOUT = 900.0


class ImageSettings(NamedTuple):
    model: str
    edit_model: str
    upscale_model: str
    timeout: float


def _value(environ: Mapping[str, str], name: str, default: str) -> str:
    """The variable, or `default` when it is missing or blank."""
    return environ.get(name, "").strip() or default


def load(warn: Callable[[str], None], environ: Mapping[str, str] | None = None) -> ImageSettings:
    """Settings with today's defaults; an invalid timeout is a warning and the default is used."""
    environ = os.environ if environ is None else environ
    timeout = DEFAULT_TIMEOUT
    raw = environ.get("AGENT_IMAGE_TIMEOUT", "").strip()
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = math.nan
        if math.isfinite(parsed) and parsed > 0:
            timeout = parsed
        else:
            warn(f"AGENT_IMAGE_TIMEOUT must be a number greater than 0; using {DEFAULT_TIMEOUT:g}")
    return ImageSettings(
        _value(environ, "AGENT_IMAGE_MODEL", DEFAULT_MODEL),
        _value(environ, "AGENT_IMAGE_EDIT_MODEL", DEFAULT_EDIT_MODEL),
        _value(environ, "AGENT_IMAGE_UPSCALE_MODEL", DEFAULT_UPSCALE_MODEL),
        timeout,
    )
