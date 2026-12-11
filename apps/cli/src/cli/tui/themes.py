"""Custom theme files: `*.json` in `~/.config/agent/themes/` and the launch folder's `.agent/themes/`. Read once at
launch. A file only names colours: they are parsed with Textual's own parser and never put into CSS text."""

from __future__ import annotations

import errno
import os
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sdk.fileio import parse_json, read_regular
from sdk.text import escape
from textual.color import Color, ColorParseError
from textual.theme import Theme

MAX_BYTES = 64 * 1024
MAX_WARNINGS = 20
NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
COLOURS = ("primary", "secondary", "accent", "foreground", "background", "surface", "panel", "warning", "error", "success")
KNOWN = {*COLOURS, "dark"}
_REFUSED = re.compile(r"[;{}\r\n]")
SHOWN = 200


@dataclass(frozen=True)
class CustomTheme:
    theme: Theme
    source: Literal["global", "project"]


def global_themes_dir(env: Mapping[str, str] = os.environ) -> Path:
    """`$XDG_CONFIG_HOME/agent/themes`, else `~/.config/agent/themes`. A relative XDG_CONFIG_HOME is ignored."""
    config_home = env.get("XDG_CONFIG_HOME")
    base = Path(config_home) if config_home and Path(config_home).is_absolute() else Path.home() / ".config"
    return base / "agent" / "themes"


def project_themes_dir(workspace: Path) -> Path:
    return workspace / ".agent" / "themes"


def _text(value: object) -> str:
    return escape(str(value)[:SHOWN])


def _colour(key: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a colour string")
    if _REFUSED.search(value):
        raise ValueError(f"{key}: not a colour")
    try:
        parsed = Color.parse(value)
    except ColorParseError:
        raise ValueError(f"{key}: not a colour") from None
    if parsed.a < 1:
        raise ValueError(f"{key}: a colour must be opaque")
    return value


def _theme(name: str, data: bytes, warnings: list[str], where: str) -> Theme | None:
    try:
        obj = parse_json(data.decode("utf-8"))
    except ValueError as exc:  # a UnicodeDecodeError is one too
        warnings.append(f"{where}: {_text(exc)}")
        return None
    if not isinstance(obj, dict):
        warnings.append(f"{where}: a theme file must be a JSON object")
        return None
    unknown = [k for k in obj if k not in KNOWN]
    if unknown:
        shown = ", ".join(_text(k) for k in unknown[:5])
        warnings.append(f"{where}: unknown keys ignored: {shown}")
    if "primary" not in obj:
        warnings.append(f"{where}: primary is required")
        return None
    dark = obj.get("dark", True)
    if not isinstance(dark, bool):
        warnings.append(f"{where}: dark must be true or false")
        return None
    try:
        colours: dict[str, Any] = {k: _colour(k, obj[k]) for k in COLOURS if k in obj}
    except ValueError as exc:
        warnings.append(f"{where}: {_text(exc)}")
        return None
    return Theme(name=name, dark=dark, **colours)


def _entries(directory: Path, source: str, warnings: list[str]) -> tuple[list[str], int | None]:
    """The sorted `*.json` names in `directory`, and (project) the folder's descriptor, opened without following a link:
    the workspace, then `.agent`, then `themes`, each relative to the one before."""
    parts = (directory.parent.name, directory.name)
    fds: list[int] = []
    try:
        if source != "project":
            return sorted(n for n in os.listdir(directory) if n.endswith(".json")), None
        current = os.open(directory.parent.parent, os.O_RDONLY | os.O_DIRECTORY)
        fds.append(current)
        for part in parts:
            current = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
            fds.append(current)
        return sorted(n for n in os.listdir(current) if n.endswith(".json")), fds.pop()
    except FileNotFoundError:
        return [], None
    except OSError as exc:
        if source == "project" and exc.errno in (errno.ELOOP, errno.ENOTDIR):
            warnings.append(f"{_text(directory)}: a symlink is not followed in the project folder; not loaded")
        elif not isinstance(exc, NotADirectoryError):
            warnings.append(f"{_text(directory)}: {_text(exc.strerror or exc)}")
        return [], None
    finally:
        for fd in fds:
            os.close(fd)


def _load_dir(directory: Path, source: Literal["global", "project"], builtin: set[str], warnings: list[str]) -> dict[str, CustomTheme]:
    names, fd = _entries(directory, source, warnings)
    found: dict[str, CustomTheme] = {}
    seen: set[str] = set()
    try:
        for file in names:
            stem = file.removesuffix(".json")
            where = f"{_text(directory)}/{_text(file)}"
            if not NAME.fullmatch(stem):
                warnings.append(f"{where}: not a valid theme name")
                continue
            if stem.lower() in seen:
                warnings.append(f"{where}: duplicate of another theme name (case-insensitive); skipped")
                continue
            seen.add(stem.lower())
            if stem.lower() in builtin:
                warnings.append(f"{where}: the name is a built-in theme's; skipped")
                continue
            try:
                if fd is not None:
                    data = read_regular(Path(file), MAX_BYTES, follow=False, dir_fd=fd)
                else:
                    data = read_regular(directory / file, MAX_BYTES)
            except OSError as exc:
                warnings.append(f"{where}: {_text(exc.strerror or exc)}")
                continue
            theme = _theme(stem, data, warnings, where)
            if theme is not None:
                found[stem] = CustomTheme(theme, source)
    finally:
        if fd is not None:
            os.close(fd)
    return found


def load_themes(global_dir: Path, project_dir: Path, builtin: Collection[str]) -> tuple[list[CustomTheme], list[str]]:
    """The custom themes (a project one replaces a global one of the same name) and the escaped launch warnings."""
    warnings: list[str] = []
    lower = {b.lower() for b in builtin}
    merged = _load_dir(global_dir, "global", lower, warnings)
    merged.update(_load_dir(project_dir, "project", lower, warnings))
    if len(warnings) > MAX_WARNINGS:
        warnings = [*warnings[:MAX_WARNINGS], f"and {len(warnings) - MAX_WARNINGS} more theme warnings"]
    return [merged[n] for n in sorted(merged)], warnings
