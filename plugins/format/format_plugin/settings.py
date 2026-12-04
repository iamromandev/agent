"""The plugin's own setting: the process environment, then `.env` in the launch folder."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path

from sdk.envfile import read_env

DEFAULT_TIMEOUT = 10.0
NAME = "AGENT_FORMAT_TIMEOUT"


def load_timeout(root: Path, warn: Callable[[str], None], environ: Mapping[str, str] | None = None) -> float:
    """Seconds a formatter may run on one file. A value that is not a finite number above 0 is a warning and the default."""
    raw = read_env(root, [NAME], environ).get(NAME)
    if raw is None:
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if math.isfinite(value) and value > 0:
        return value
    warn(f"{NAME} must be a number greater than 0; using {DEFAULT_TIMEOUT:g}")
    return DEFAULT_TIMEOUT
