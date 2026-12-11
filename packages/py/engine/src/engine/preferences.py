"""The user's saved TUI preferences (UI-free): `/theme` writes `tui.theme` into the global settings file."""

from __future__ import annotations

import re
from contextlib import nullcontext
from pathlib import Path

from engine.configwatch import ConfigWatch
from engine.permissions.config import global_settings_path, set_global_key

THEME_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def save_theme(name: str, *, watch: ConfigWatch | None, path: Path | None = None) -> None:
    """Save `name` as `tui.theme` in the global settings file, as the agent's own write for the config watch. The
    watch keys the file by its own path (a dotfile symlink's target is fingerprinted under the link), so that path
    is the one to name. Other agent processes do not see the save at all: the watch hashes settings files without
    their `tui` key. Raises `ValueError` for a bad name or a settings file that is not a JSON object, `OSError`
    when the file cannot be written."""
    if not THEME_NAME.fullmatch(name):
        raise ValueError("a theme name is 1 to 64 letters, digits, '_' or '-'")
    target = path if path is not None else global_settings_path()
    guard = watch.own_write([target]) if watch is not None else nullcontext()
    with guard:
        set_global_key(target, ("tui", "theme"), name)
