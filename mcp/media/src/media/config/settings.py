"""The server's own settings: the process environment only (the mcp.json entry's `env`, then the agent's filtered
environment). The workspace `.env` is never read."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping
from typing import NamedTuple

DEFAULT_SPEECH_MODEL = "mlx-community/Kokoro-82M-bf16"
DEFAULT_SPEECH_TIMEOUT = 300.0
DEFAULT_VIDEO_TIMEOUT = 900.0


class MediaSettings(NamedTuple):
    speech_model: str
    speech_timeout: float
    video_timeout: float


def _seconds(environ: Mapping[str, str], name: str, default: float, warn: Callable[[str], None]) -> float:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and value > 0:
        return value
    warn(f"{name} must be a number greater than 0; using {default:g}")
    return default


def load(warn: Callable[[str], None], environ: Mapping[str, str] | None = None) -> MediaSettings:
    """Settings with the defaults; an invalid timeout is a warning and the default is used."""
    environ = os.environ if environ is None else environ
    return MediaSettings(
        environ.get("AGENT_SPEECH_MODEL", "").strip() or DEFAULT_SPEECH_MODEL,
        _seconds(environ, "AGENT_SPEECH_TIMEOUT", DEFAULT_SPEECH_TIMEOUT, warn),
        _seconds(environ, "AGENT_VIDEO_TIMEOUT", DEFAULT_VIDEO_TIMEOUT, warn),
    )
