"""The agent's own data and config folders. Only the process environment decides them, never a setting (settings can
come from a `.env` in the workspace, and a repository must not say where its own trust is kept). A relative
`XDG_*_HOME` is ignored, as the XDG spec says."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def _home(env: Mapping[str, str], name: str, fallback: tuple[str, ...]) -> Path:
    value = env.get(name)
    base = Path(value) if value and Path(value).is_absolute() else Path.home().joinpath(*fallback)
    return base / "agent"


def data_dir(env: Mapping[str, str] = os.environ) -> Path:
    """`$XDG_DATA_HOME/agent`, else `~/.local/share/agent`."""
    return _home(env, "XDG_DATA_HOME", (".local", "share"))


def config_dir(env: Mapping[str, str] = os.environ) -> Path:
    """`$XDG_CONFIG_HOME/agent`, else `~/.config/agent`."""
    return _home(env, "XDG_CONFIG_HOME", (".config",))
