"""The memory feature's own setting: the process environment, then `.env` in the launch folder."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path

from sdk.envfile import read_env

DEFAULT_SHARE = 0.05
MAX_SHARE = 0.5
NAME = "AGENT_MEMORY_SHARE"


def load_share(root: Path, warn: Callable[[str], None], environ: Mapping[str, str] | None = None) -> float:
    """The fraction of the context window the memory index may use (0 turns memory off). An invalid value is a
    warning and the default."""
    raw = read_env(root, [NAME], environ).get(NAME)
    if raw is None:
        return DEFAULT_SHARE
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and 0 <= value <= MAX_SHARE:
        return value
    warn(f"{NAME} must be a number from 0 to {MAX_SHARE:g}; using {DEFAULT_SHARE:g}")
    return DEFAULT_SHARE
