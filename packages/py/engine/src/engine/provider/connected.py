"""What `/connect` saved: the provider, its address and its key, in one private file of the agent's data folder.

`{"version": 1, "providers": {"<name>": {"baseURL", "key" | "keyEnv"}}}`, plain text, mode 0600. The file is used only
when nobody else can have read or written it, and one that is refused is never overwritten. An error never holds
anything of the file but a provider's name, and is raised outside the `except` that saw the cause, so that no traceback
leads to its content."""

from __future__ import annotations

import errno
import glob
import hashlib
import json
import os
import re
import stat
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path

from sdk.text import escape

from engine.fileio import parse_json, read_regular
from engine.mcp.trust import trust_store_path
from engine.privatefile import delete_copies, locked, write_private
from engine.provider.config import NAME, provider_entry
from engine.provider.keys import Secret, clean_key, key_label
from engine.provider.presets import PRESETS

STORE_NAME = "providers.json"
VERSION = 1
MAX_BYTES = 1 << 20
NAME_SHOWN = 32
MAX_REFUSED_KEYS = 100  # of a file that is refused: how many of its keys the redactor learns
START_OVER = "delete it and run /connect again"
_KEY_TEXT = re.compile(r'"key"\s*:\s*("(?:[^"\\]|\\.)*")')


@dataclass(frozen=True)
class Connected:
    name: str
    base_url: str
    key: Secret | None = None  # None: `key_env`, or no key at all
    key_env: str | None = None


class Saved(tuple[Connected, ...]):
    """The entries of one read, with the sha256 of the very bytes they were parsed from (None: there was no file)."""

    digest: str | None = None


class StoreRefused(Exception):
    """The file can't be used or written. The message is escaped, meant for the user and says what to do."""


def connected_store_path(env: Mapping[str, str] = os.environ) -> Path | None:
    """`$XDG_DATA_HOME/agent/providers.json`, else `~/.local/share/agent/providers.json`. A relative `XDG_DATA_HOME`
    gives a relative path, which the store refuses; None when there is no home folder."""
    data_home = env.get("XDG_DATA_HOME")
    if data_home and not Path(data_home).is_absolute():
        return Path(data_home) / "agent" / STORE_NAME
    try:
        return trust_store_path(env, STORE_NAME)
    except RuntimeError:
        return None


def protected_patterns(path: Path) -> tuple[str, ...]:
    """The file, and the temporary copies a write makes beside it, for the guard's protected paths: as given and with its
    folder resolved, since a tool's path is matched resolved."""
    folders = dict.fromkeys(glob.escape(str(folder)) for folder in (path.parent, path.parent.resolve()))
    return tuple(f"{folder}/{name}" for folder in folders for name in (path.name, f".{path.stem}-*.tmp"))


def _add_under(values: dict[str, str], label: str, secret: str, count: int = 1) -> int:
    """Add `secret` as `label`, or as `label_<n>` when another value has that name. Returns the number it got: a caller
    that adds many under one label passes it back, so the search doesn't start over."""
    unique = label if count == 1 else f"{label}_{count}"
    while unique in values:
        count += 1
        unique = f"{label}_{count}"
    values[unique] = secret
    return count


def add_secret(values: dict[str, str], label: str, secret: str) -> None:
    """Add a secret to the redactor's names, unless it is already one of them."""
    if secret not in values.values():
        _add_under(values, label, secret)


def with_saved_keys(known: Mapping[str, str], entries: Iterable[Connected]) -> dict[str, str]:
    """`known` (name -> secret value, for the redactor) and the entries' saved keys."""
    values = dict(known)
    for entry in entries:
        if entry.key is not None:
            add_secret(values, key_label(entry.name), entry.key.reveal())
    return values


def _entry_from(name: str, raw: object) -> Connected | str:
    """The entry, or what is wrong with it: the checks of the `providers` setting, and a preset's name goes to the
    preset's own address only."""
    if not isinstance(raw, dict):
        return "must be an object"
    key, key_env = raw.get("key"), raw.get("keyEnv")
    if key is not None and key_env is not None:
        return 'has both "key" and "keyEnv"'
    spec = provider_entry(name, {"baseURL": raw.get("baseURL"), "apiKeyEnv": key_env}, [])
    if isinstance(spec, str):
        return spec
    preset = PRESETS.get(name)
    if preset is not None and spec.base_url != preset.base_url:
        return f"the address is not {preset.title}'s"
    if key is None:
        return Connected(name, spec.base_url, None, spec.key_env)
    if not isinstance(key, str):
        return '"key" must be a string'
    try:
        return Connected(name, spec.base_url, clean_key(key))
    except ValueError as error:
        return str(error)


def _raw(entry: Connected) -> dict[str, str]:
    raw = {"baseURL": entry.base_url}
    if entry.key is not None:
        raw["key"] = entry.key.reveal()
    elif entry.key_env is not None:
        raw["keyEnv"] = entry.key_env
    return raw


def checked(entry: Connected) -> Connected | str:
    """The entry as it is saved, or why it may not be (escaped)."""
    found = _entry_from(entry.name, _raw(entry))
    return f"{escape(entry.name[:NAME_SHOWN])}: {escape(found)}" if isinstance(found, str) else found


def _parse(content: bytes) -> tuple[Connected, ...] | str:
    """The entries by name, or what is wrong and what to do."""
    try:
        data = parse_json(content.decode("utf-8"))
    except ValueError:
        data = None
    version = data.get("version") if isinstance(data, dict) else None
    if isinstance(version, int) and not isinstance(version, bool) and version > VERSION:
        return "was written by a newer version of agent; update this one"
    providers = data.get("providers") if isinstance(data, dict) else None
    if version is True or version != VERSION or not isinstance(providers, dict):
        return f"is not valid; {START_OVER}"
    entries: list[Connected] = []
    for name in sorted(providers):
        entry = _entry_from(name, providers[name])
        if isinstance(entry, str):
            return f"is not valid ({escape(name[:NAME_SHOWN])}: {escape(entry)}); {START_OVER}"
        entries.append(entry)
    return tuple(entries)


def _keys_in(text: str) -> Iterator[tuple[str, str]]:
    """Every `(label, key)` in a file that may be broken or of another version: by provider where its shape is known,
    then whatever is written as a `"key"`."""
    try:
        data = parse_json(text)
    except ValueError:
        data = None
    providers = data.get("providers") if isinstance(data, dict) else None
    for name, raw in providers.items() if isinstance(providers, dict) else ():
        if NAME.fullmatch(name) and isinstance(raw, dict) and isinstance(key := raw.get("key"), str):
            yield key_label(name), key
    for quoted in _KEY_TEXT.findall(text):
        with suppress(ValueError):
            yield key_label("connected"), json.loads(quoted)


def _code(error: OSError) -> str:
    return errno.errorcode.get(error.errno, type(error).__name__) if error.errno else type(error).__name__


class ConnectedStore:
    def __init__(
        self,
        path: Path | None,
        workspace: Path,
        own_bytes: Callable[[Path], AbstractContextManager[Callable[[bytes], None]]] = lambda path: nullcontext(lambda content: None),
        holds: Callable[[Path, str | None], bool] = lambda path, digest: True,
    ) -> None:
        self.path = path
        self._workspace = workspace
        self._own_bytes = own_bytes  # the config watch's, around a write: only what it is handed is not a command's
        self._holds = holds  # the config watch's: is what was read (its sha256, None: no file) what it last accepted?

    def _shown(self) -> str:
        return escape(str(self.path))

    def _inside(self) -> bool:
        """In the workspace a repository could ship it."""
        return self.path is not None and self.path.resolve().is_relative_to(self._workspace.resolve())

    def refusal(self) -> str | None:
        """Why nothing can be saved here, or None. Does not look into the file."""
        if self.path is None:
            return "there is no data folder to save a provider in"
        if not self.path.is_absolute():
            return f"the data folder {escape(str(self.path.parent))} is not an absolute path; set XDG_DATA_HOME to one"
        if self._inside():
            return f"{self._shown()} is inside the workspace; start agent in another folder"
        folder = next(p for p in self.path.parents if p.exists() or p == p.parent)
        if not folder.is_dir() or not os.access(folder, os.W_OK | os.X_OK):
            return f"agent can't write to {escape(str(folder))}, where a provider is saved"
        return None

    def read(self) -> Saved:
        """The saved providers by name; () when there is no file. Raises `StoreRefused`."""
        if self.path is None or not self.path.is_absolute():
            return Saved()
        if self._inside():
            if not os.path.lexists(self.path):
                return Saved()
            raise StoreRefused(f"{self._shown()} is inside the workspace, so it is not used")
        try:
            entries = self._entries(self.path)
        except FileNotFoundError:
            return Saved()
        except OSError as error:
            entries = "is a link; remove it" if error.errno == errno.ELOOP else f"can't be read ({_code(error)})"
        if isinstance(entries, str):
            raise StoreRefused(f"{self._shown()} {entries}")
        return entries

    def with_refused_keys(self, known: Mapping[str, str]) -> dict[str, str]:
        """`known` (name -> secret value) and the keys in a file that `read` refuses, whoever owns it or can read it: a
        command can still print it. For the redactor only, never to connect. What can't be read adds nothing, and past
        `MAX_REFUSED_KEYS` distinct keys the rest is left out, the providers' own coming first: a huge file must not
        hold up the start."""
        values = dict(known)
        if self.path is None or not self.path.is_absolute():
            return values
        seen = set(values.values())
        counts: dict[str, int] = {}
        limit = len(seen) + MAX_REFUSED_KEYS
        with suppress(OSError):
            for label, text in _keys_in(read_regular(self.path, MAX_BYTES, follow=False).decode("utf-8", "replace")):
                for part in text.split():  # a stray space: the key beside it is still one
                    with suppress(ValueError):  # nothing that could be a key: a short word would blank out every output
                        key = clean_key(part).reveal()
                        if key in seen:
                            continue
                        seen.add(key)
                        counts[label] = _add_under(values, label, key, counts.get(label, 1))
                        if len(seen) == limit:
                            return values
        return values

    def _entries(self, path: Path) -> Saved | str:
        """The entries, or why they are not used. Never raises with the content in reach."""
        content = self._content(path)
        if isinstance(content, str):
            return content
        found = _parse(content)
        if isinstance(found, str):
            return found
        saved = Saved(found)
        saved.digest = hashlib.sha256(content).hexdigest()
        return saved

    @staticmethod
    def _content(path: Path) -> bytes | str:
        """The bytes, or why they are not used. Everything is checked on the open file, so nothing can be swapped in
        between; NONBLOCK: opening a FIFO must not wait for a writer."""
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return "is not a regular file; remove it"
            if info.st_uid != os.getuid():
                return "belongs to another user; remove it"
            if info.st_mode & 0o077:
                return f"can be read or changed by others; run chmod 600 {escape(str(path))}, and replace its keys if others use this computer"
            content = handle.read(MAX_BYTES + 1)
        return content if len(content) <= MAX_BYTES else f"is larger than {MAX_BYTES} bytes; {START_OVER}"

    def save(self, entry: Connected, allowed: Callable[[], None]) -> None:
        """Add or replace one provider. Raises `StoreRefused`; the file is unchanged then. See `_change`."""
        found = checked(entry)
        if isinstance(found, str):
            raise StoreRefused(found)

        def add(entries: dict[str, Connected]) -> bool:
            entries[found.name] = found
            return True

        self._change(add, allowed)

    def remove(self, name: str, allowed: Callable[[], None]) -> bool:
        """Delete one provider with its key; False (and nothing is written) when it isn't in the file."""
        return self._change(lambda entries: entries.pop(name, None) is not None, allowed)

    def _change(self, change: Callable[[dict[str, Connected]], bool], allowed: Callable[[], None]) -> bool:
        """Read, change and write under the lock and the config watch's `own_bytes`. `allowed` raises when the watch saw
        a change that wasn't the agent's. It is asked before the file is read (the check that opens `own_bytes` has run)
        and again after: what a command wrote in between must not be merged and then written as the agent's own. One that
        put the old file back by then shows no difference, so what was read must also be what the watch last accepted
        (`holds`), asked before that second time: a check on another thread that accepted it since has reported it. What one
        writes later than that is not accepted either, also when this refuses or writes nothing: the watch reports it. A
        file changed after the write is left as it is, and this counts as done."""
        if (reason := self.refusal()) is not None:
            raise StoreRefused(reason)
        assert self.path is not None
        try:
            with locked(self.path), self._own_bytes(self.path) as wrote:
                allowed()
                saved = self.read()
                if not self._holds(self.path, saved.digest):
                    allowed()  # says so when the file is still another one
                    raise StoreRefused(f"{self._shown()} changed while it was read; nothing was changed; try again")
                entries = {entry.name: entry for entry in saved}
                delete_copies(self.path)
                if not change(entries):
                    return False
                allowed()
                wrote(self._write(self.path, entries))  # not kept in a variable here: an error is raised below
                return True
        except OSError as error:
            failed = _code(error)
        raise StoreRefused(f"could not write {self._shown()} ({failed}); nothing was changed")

    @staticmethod
    def _write(path: Path, entries: Mapping[str, Connected]) -> bytes:
        body = {"version": VERSION, "providers": {name: _raw(entries[name]) for name in sorted(entries)}}
        data = json.dumps(body, indent=2).encode()
        write_private(path, data)
        return data
