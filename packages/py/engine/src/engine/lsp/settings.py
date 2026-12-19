"""The language servers' own settings: the process environment, then `.env` in the launch folder."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path

from sdk.envfile import read_env

DEFAULT_WAIT = 3.0
DEFAULT_START_WAIT = 10.0
DEFAULT_MAX_LINES = 20
WAIT = "AGENT_LSP_WAIT"
START_WAIT = "AGENT_LSP_START_WAIT"
MAX_LINES = "AGENT_LSP_MAX_DIAGNOSTICS"


def _seconds(raw: str | None, name: str, default: float, warn: Callable[[str], None]) -> float:
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and value > 0:
        return value
    warn(f"{name} must be a number greater than 0; using {default:g}")
    return default


def _count(raw: str | None, name: str, default: int, warn: Callable[[str], None]) -> int:
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value > 0:
        return value
    warn(f"{name} must be a whole number greater than 0; using {default}")
    return default


def load_settings(
    root: Path, warn: Callable[[str], None], environ: Mapping[str, str] | None = None
) -> tuple[float, float, int]:
    """(seconds a write/edit waits for diagnostics, seconds the first one waits for a server to start, diagnostics
    shown per file and server). An invalid value is a warning and the default."""
    env = read_env(root, [WAIT, START_WAIT, MAX_LINES], environ)
    return (
        _seconds(env.get(WAIT), WAIT, DEFAULT_WAIT, warn),
        _seconds(env.get(START_WAIT), START_WAIT, DEFAULT_START_WAIT, warn),
        _count(env.get(MAX_LINES), MAX_LINES, DEFAULT_MAX_LINES, warn),
    )
