"""The `tui` key of the two settings files: the theme (and, later, the keys). Read here, with no runtime, so plain
`agent` and `agent --shared` get the same values. Read without trust: a project can only choose a theme."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from engine.permissions.config import RuleFile, global_settings_path, project_settings_path, read_rules
from sdk.text import escape_display

GLOBAL_FILE = "settings.json"
PROJECT_FILE = ".agent/settings.json"
NAME_SHOWN = 64


@dataclass(frozen=True)
class Prefs:
    global_theme: str | None
    project_theme: str | None
    global_keys: Mapping[str, object] | None  # the raw `tui.keys` object (validated where it is used)
    project_keys: Mapping[str, object] | None
    warnings: tuple[str, ...]  # escaped launch warnings
    notify: bool | Literal["bell"] = True  # `tui.notify`, from the global file only


def _read(file: RuleFile, label: str, warnings: list[str]) -> tuple[str | None, Mapping[str, object] | None]:
    data = file.data
    if data is None or "tui" not in data:
        return None, None
    tui = data["tui"]
    if not isinstance(tui, dict):
        warnings.append(f"{label}: tui must be an object; ignored")
        return None, None
    theme: str | None = None
    if "theme" in tui:
        value = tui["theme"]
        if isinstance(value, str) and value.strip():
            theme = value.strip()
        else:
            warnings.append(f"{label}: tui.theme must be a non-blank string; ignored")
    keys: Mapping[str, object] | None = None
    if "keys" in tui:
        if isinstance(tui["keys"], dict):
            keys = tui["keys"]
        else:
            warnings.append(f"{label}: tui.keys must be an object; ignored")
    return theme, keys


def _notify(file: RuleFile, warnings: list[str]) -> bool | Literal["bell"]:
    """`tui.notify` of the global file; a bad value is one warning and the default."""
    tui = (file.data or {}).get("tui")
    if not isinstance(tui, dict) or "notify" not in tui:
        return True
    value = tui["notify"]
    if value is True or value is False or value == "bell":  # by identity: 1 and 0 are not booleans
        return value
    warnings.append(f'{GLOBAL_FILE}: tui.notify must be true, false or "bell"; ignored')
    return True


def load_prefs(workspace: Path, *, report_unreadable: bool = False) -> Prefs:
    """Read `tui` from the global file (a symlink is followed) and the project file (a symlink is refused). A file
    that cannot be read gives no values; the engine already warns about it in a local run, so `report_unreadable`
    (`--shared`, where no engine runs here) adds one line."""
    warnings: list[str] = []
    global_file = read_rules(global_settings_path(), follow_symlink=True)
    project_file = read_rules(project_settings_path(workspace))
    if report_unreadable:
        for file in (global_file, project_file):
            if file.data is None and file.error is not None:
                warnings.append(f"settings.json could not be read ({escape_display(file.error)[:100]})")
    global_theme, global_keys = _read(global_file, GLOBAL_FILE, warnings)
    project_theme, project_keys = _read(project_file, PROJECT_FILE, warnings)
    notify = _notify(global_file, warnings)
    project_tui = (project_file.data or {}).get("tui")
    if isinstance(project_tui, dict) and "notify" in project_tui:
        warnings.append(f"{PROJECT_FILE}: tui.notify is read from the global settings only; ignored")
    return Prefs(global_theme, project_theme, global_keys, project_keys, tuple(warnings), notify)


def pick_theme(prefs: Prefs, available: Collection[str], default: str) -> tuple[str | None, list[str]]:
    """The theme to start with: the project's, else the global one, else None (keep Textual's default). Each name
    that is not available is one warning that names the theme used instead."""
    named = [(PROJECT_FILE, prefs.project_theme), (GLOBAL_FILE, prefs.global_theme)]
    bad: list[tuple[str, str]] = []
    chosen: str | None = None
    for label, name in named:
        if name is None:
            continue
        if name in available:
            chosen = name
            break
        bad.append((label, name))
    fallback = chosen or default
    warnings = [
        f"{label}: tui.theme: unknown theme '{escape_display(name[:NAME_SHOWN])}'; using {escape_display(fallback)}" for label, name in bad
    ]
    return chosen, warnings
