"""The `instructions` settings key: a list of files, globs and `https` URLs, read from both settings files."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from sdk.text import escape

from engine.permissions.config import read_rules

Origin = Literal["global", "project"]
KEY = "instructions"
_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://")


@dataclass(frozen=True)
class Entry:
    origin: Origin
    kind: Literal["file", "glob", "url"]
    value: str  # as written; a URL has only its scheme lowercased


def _bad(item: object) -> str:
    shown = f'"{escape(item)}"' if isinstance(item, str) else escape(repr(item))
    return f"{KEY}: {shown} is not a file, glob or https URL"


def _entry(item: object, origin: Origin) -> Entry | None:
    if not isinstance(item, str) or not item or "\x00" in item:  # a NUL byte cannot be in a path
        return None
    if _SCHEME.match(item):
        if item[:8].lower() != "https://":
            return None
        try:
            host = urlsplit(item).hostname
        except ValueError:
            return None
        return Entry(origin, "url", "https://" + item[8:]) if host else None
    return Entry(origin, "glob" if any(c in item for c in "*?[") else "file", item)


def parse_entries(data: Mapping[str, object], origin: Origin) -> tuple[list[Entry], list[str]]:
    """The entries of a settings object's `instructions` key and one warning per bad value or item (which is skipped)."""
    if KEY not in data:
        return [], []
    value = data[KEY]
    if not isinstance(value, list):
        return [], [f"{KEY} must be a list of strings"]
    entries: list[Entry] = []
    warnings: list[str] = []
    for item in value:
        entry = _entry(item, origin)
        if entry is None:
            warnings.append(_bad(item))
        else:
            entries.append(entry)
    return entries, warnings


class InstructionSources:
    """Where the extra instruction files are named. The settings files are read again on every call, so an edited list
    takes effect on the next turn."""

    def __init__(self, *, global_settings: Path, project_settings: Path) -> None:
        self._global = global_settings
        self._project = project_settings

    def entries(self) -> tuple[list[Entry], list[str]]:
        """Global entries, then project ones, and the warnings for bad values. A file that does not parse gives none
        (the launch already reports it); a symlinked project file is refused, as for its rules."""
        entries: list[Entry] = []
        warnings: list[str] = []
        sides: tuple[tuple[Path, Origin, bool], ...] = ((self._global, "global", True), (self._project, "project", False))
        for path, origin, follow in sides:
            rules = read_rules(path, follow_symlink=follow)
            if rules.error is not None or rules.data is None:
                continue
            found, bad = parse_entries(rules.data, origin)
            entries += found
            warnings += bad
        return entries, warnings
