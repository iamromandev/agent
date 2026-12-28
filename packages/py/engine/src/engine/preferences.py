"""The user's saved TUI preferences (UI-free): `/theme` writes `tui.theme` into the global settings file."""

from __future__ import annotations

import re
from pathlib import Path

from engine.configwatch import ChangedWhileRead, NullWatch, Watch
from engine.permissions.config import global_settings_path, set_global_key

THEME_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _shown(path: Path) -> str:
    """The path as a message says it: below the home folder as `~/`. Not escaped: whoever shows the message does that."""
    try:
        return f"~/{path.relative_to(Path.home()).as_posix()}"
    except (ValueError, RuntimeError):  # elsewhere, or no home folder
        return str(path)


def save_theme(name: str, *, watch: Watch | None, path: Path | None = None) -> None:
    """Save `name` as `tui.theme` in the global settings file, as the agent's own write for the config watch. The
    watch keys the file by its own path (a dotfile symlink's target is fingerprinted under the link), so that path
    is the one to name. Other agent processes do not see the save at all: the watch hashes settings files without
    their `tui` key, and takes a global one that holds nothing else for no file (the first theme ever saved). Raises
    `ValueError` for a bad name or a settings file that is not a JSON object, `OSError` when the file cannot be
    written, and `ChangedWhileRead` (an `OSError`; nothing is written) when what was read is not what the watch last
    accepted. What another process puts there after the write is reported, not adopted."""
    if not THEME_NAME.fullmatch(name):
        raise ValueError("a theme name is 1 to 64 letters, digits, '_' or '-'")
    target = path if path is not None else global_settings_path()
    guard: Watch = watch if watch is not None else NullWatch()

    def verify(content: bytes | None) -> None:
        if not guard.knows(target, content):
            raise ChangedWhileRead(_shown(target))

    with guard.own_bytes(target) as wrote:
        wrote(set_global_key(target, ("tui", "theme"), name, verify))
