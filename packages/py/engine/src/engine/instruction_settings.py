"""The `instructions` settings key: a list of files, globs and `https` URLs, read from both settings files."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit

from sdk.text import escape

from engine.client.fetch import fetch_text
from engine.permissions.config import read_rules

if TYPE_CHECKING:
    import httpx

Origin = Literal["global", "project"]
KEY = "instructions"
MAX_URLS = 10  # a session fetches at most this many URLs; the rest are named in one warning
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


@dataclass(frozen=True)
class FetchedText:
    label: str  # the URL, redacted: what the prompt and the notice call this source
    text: str  # redacted, at most 32 KB
    capped: bool  # the body was longer than that


class InstructionSources:
    """Where the extra instructions are named: files, globs and URLs. The settings files are read again on every call,
    so an edited list takes effect on the next turn. URLs are fetched once per session (`fetch_pending`, at the start of
    a turn) and their text is kept; a project's URLs only while `project_ok()` (the project is trusted)."""

    def __init__(
        self,
        *,
        global_settings: Path,
        project_settings: Path,
        project_ok: Callable[[], bool] = lambda: False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._global = global_settings
        self._project = project_settings
        self._project_ok = project_ok
        self._transport = transport
        self._tried: dict[str, FetchedText | None] = {}  # a key: fetched (or failed) this session, not tried again
        self._for_project: set[str] = set()  # the URLs fetched only because the project named them
        self._dropped = False  # the config watch withdrew the project's URLs: none is fetched until `reset`
        self._capped = False  # the "too many URLs" warning was given this session
        self._lock = asyncio.Lock()  # two sessions of the daemon share one cache: the second waits for the first fetch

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

    def _project_allowed(self) -> bool:
        return not self._dropped and self._project_ok()

    def fetched(self, url: str) -> FetchedText | None:
        """The kept text of a URL; None when it was not fetched, failed, or is a project's whose trust is gone."""
        found = self._tried.get(url)
        if found is not None and url in self._for_project and not self._project_allowed():
            return None
        return found

    def project_urls(self) -> list[str]:
        """The project's URLs that wait for its trust, for the trust prompt; none once it is trusted (they are fetched
        at the next turn) or withdrawn."""
        if self._dropped or self._project_ok():
            return []
        return list(dict.fromkeys(e.value for e in self.entries()[0] if e.origin == "project" and e.kind == "url" and e.value not in self._tried))

    def drop_project(self) -> bool:
        """The project settings changed: forget what the project's URLs gave and fetch none of them again (until `reset`).
        True when there was text to forget."""
        self._dropped = True
        had = any(self._tried.get(url) is not None for url in self._for_project)
        for url in self._for_project:
            self._tried.pop(url, None)
        self._for_project.clear()
        return had

    def reset(self) -> None:
        """A new session: every URL is fetched again, the project's too once it is trusted."""
        self._tried.clear()
        self._for_project.clear()
        self._dropped = False
        self._capped = False

    async def fetch_pending(self, warn: Callable[[str], None], redact: Callable[[str], str]) -> None:
        """Fetch the URLs not tried yet this session: global ones always, the project's only while it is trusted. A failure
        is one warning and is not retried. `redact` is the fail-closed redactor ("" when it fails): the text and the URL
        shown are what it returns. Never raises (cancellation excepted)."""
        entries = [e for e in self.entries()[0] if e.kind == "url"]
        if not entries:
            return
        async with self._lock:
            unique: dict[str, Entry] = {}
            for entry in entries:
                unique.setdefault(entry.value, entry)
            skipped = len(unique) - MAX_URLS
            if skipped > 0 and not self._capped:
                self._capped = True
                warn(f"instructions: {skipped} URLs beyond the first {MAX_URLS} were not fetched")
            todo: list[Entry] = []
            for entry in list(unique.values())[:MAX_URLS]:
                url = entry.value
                if url in self._tried:
                    if entry.origin == "global":
                        self._for_project.discard(url)  # the global file names it too: it does not wait for the project
                    continue
                if entry.origin == "project" and not self._project_allowed():
                    continue
                todo.append(entry)
            await asyncio.gather(*(self._fetch(entry, warn, redact) for entry in todo))

    async def _fetch(self, entry: Entry, warn: Callable[[str], None], redact: Callable[[str], str]) -> None:
        url = entry.value
        label = redact(url)
        if not label:
            self._tried[url] = None
            warn("instructions: a URL was withheld (redaction failed)")
            return
        got = await fetch_text(url, transport=self._transport)
        if entry.origin == "project" and not self._project_allowed():
            return  # the trust went while it was fetching: nothing is kept, and it is asked for again on trust
        if entry.origin == "project":
            self._for_project.add(url)
        shown = escape(label)
        if got.text is None:
            self._tried[url] = None
            warn(f"instructions {shown} could not be fetched ({escape(got.reason or '')})")
            return
        text = redact(got.text)
        if got.text.strip() and not text:
            self._tried[url] = None
            warn(f"instructions {shown} was withheld (redaction failed)")
            return
        self._tried[url] = FetchedText(label, text, got.capped)
