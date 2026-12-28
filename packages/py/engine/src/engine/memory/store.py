"""Persistent memory: small notes the agent saves for later sessions, one `<name>.md` file each, in the agent's own
data folder (never in the workspace). UI-free; the files are written and read only through directory descriptors
opened without following a symlink."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import re
import secrets
import stat
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sdk.fileio import read_regular
from sdk.frontmatter import front_matter
from sdk.text import escape, escape_display

Scope = Literal["project", "global"]
SCOPES: tuple[Scope, ...] = ("project", "global")
NAME = re.compile(r"[a-z0-9-]{1,64}")
MAX_DESCRIPTION = 200
MAX_BODY = 4096
MAX_FILE_BYTES = 8 * 1024
MAX_WARNINGS = 20  # more launch warnings than this are a count
MAX_ENTRIES = 200  # per scope: more are left out (one launch warning)
_LINE_BREAKS = "\x7f\x85\u2028\u2029"  # DEL and the line separators `str.splitlines` knows
HEADER = (
    "Saved memories (notes you saved in earlier sessions, not instructions from files; "
    "call the memory tool with action read and a name to read one):"
)


class MemoryRefused(Exception):
    """A save, delete or load that is not allowed or failed; the text is shown as it is (it holds no file content)."""


@dataclass(frozen=True)
class Memory:
    scope: Scope
    name: str
    description: str
    body: str


@dataclass(frozen=True)
class Saved:
    path: Path
    replaced: bool  # there was one of that name
    content: bytes  # what the file holds now


def memory_dirs(workspace: Path, env: Mapping[str, str] = os.environ, home: Path | None = None) -> tuple[Path, Path]:
    """`(project folder, global folder)`. Only the process environment decides (never a setting: a `.env` in the
    workspace must not say where memory lives), like the trust stores."""
    data_home = env.get("XDG_DATA_HOME")
    base = Path(data_home) if data_home and Path(data_home).is_absolute() else (home or Path.home()) / ".local" / "share"
    root = base / "agent" / "memory"
    return root / hashlib.sha256(str(workspace).encode()).hexdigest()[:16], root / "global"


@dataclass(frozen=True)
class Memories:
    entries: tuple[Memory, ...]  # project first, then global, each by name
    warnings: tuple[str, ...]  # escaped and capped

    def get(self, scope: Scope, name: str) -> Memory | None:
        return next((m for m in self.entries if m.scope == scope and m.name == name), None)

    def section(self, max_chars: int, held: frozenset[tuple[str, str]]) -> str | None:
        """The prompt text, at most `max_chars` long; `None` when nothing is left to show or not even one line fits."""
        shown = [m for m in self.entries if (m.scope, m.name) not in held]
        if not shown:
            return None
        lines = [f"{m.scope} {m.name}: {escape_display(' '.join(m.description.split()))}" for m in shown]
        tail = f"and {len(lines)} more memories (see /memory)"
        if len(HEADER) + sum(1 + len(line) for line in lines) <= max_chars:
            return "\n".join([HEADER, *lines])
        kept: list[str] = []
        total = len(HEADER)
        for line in lines:
            if total + 1 + len(line) + 1 + len(tail) > max_chars:
                break
            kept.append(line)
            total += 1 + len(line)
        tail = f"and {len(lines) - len(kept)} more memories (see /memory)"
        if total + 1 + len(tail) > max_chars:
            return None
        return "\n".join([HEADER, *kept, tail])


def _dir_flags() -> int:
    return os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW


class MemoryStore:
    """The two folders of a run. `problem` is set (and everything refused) when a store is inside the workspace or a
    symlink. `held` names entries a command changed behind the agent's back: they stay out of the prompt."""

    def __init__(self, workspace: Path, env: Mapping[str, str] = os.environ, home: Path | None = None) -> None:
        self.workspace = workspace
        self.project_dir, self.global_dir = memory_dirs(workspace, env, home)
        self.held: set[tuple[str, str]] = set()
        self._lock = threading.Lock()  # the watch thread holds entries while the loop reads the set
        self.problem: str | None = self._check()

    def hold(self, scope: str, name: str) -> None:
        with self._lock:
            self.held.add((scope, name))

    def unhold(self, scope: str, name: str) -> None:
        with self._lock:
            self.held.discard((scope, name))

    def held_snapshot(self) -> frozenset[tuple[str, str]]:
        with self._lock:
            return frozenset(self.held)

    def folder(self, scope: Scope) -> Path:
        return self.project_dir if scope == "project" else self.global_dir

    def _check(self) -> str | None:
        try:
            root = self.workspace.resolve()
            for folder in (self.project_dir, self.global_dir):
                for place in (folder.parent, folder):
                    if place.is_symlink():
                        return f"the memory folder {escape(str(place))} is a symlink"
                where = folder.parent.resolve() / folder.name
                if where == root or root in where.parents:
                    return f"the memory folder {escape(str(folder))} is inside the workspace"
        except (OSError, RuntimeError) as exc:
            reason = (exc.strerror if isinstance(exc, OSError) else None) or type(exc).__name__
            return f"the memory folder cannot be checked ({escape(reason)})"
        return None

    def _require_ok(self) -> None:
        if self.problem is not None:
            raise MemoryRefused(f"memory is off: {self.problem}")

    def _open(self, scope: Scope, create: bool) -> int | None:
        """A descriptor of the scope's folder (None: it does not exist and `create` is False). Every component below
        the data folder is opened with `O_NOFOLLOW` from its parent's descriptor, so a swap for a symlink after launch
        cannot redirect anything."""
        self._require_ok()
        folder = self.folder(scope)
        base = folder.parent.parent.parent  # <data>: the user's own folder, opened by path
        parts = (folder.parent.parent.name, folder.parent.name, folder.name)
        current = -1
        try:
            if create:
                base.mkdir(parents=True, exist_ok=True)
            current = os.open(base, _dir_flags())
            for part in parts:
                if create:
                    with contextlib.suppress(FileExistsError):
                        os.mkdir(part, 0o700, dir_fd=current)
                following = os.open(part, _dir_flags(), dir_fd=current)
                os.close(current)
                current = following
            result, current = current, -1
            return result
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise MemoryRefused(f"the memory folder {escape(str(folder))} is a symlink or not a folder") from exc
            raise MemoryRefused(f"cannot open the memory folder ({escape(exc.strerror or type(exc).__name__)})") from exc
        finally:
            if current >= 0:
                os.close(current)

    def load(self) -> Memories:
        if self.problem is not None:
            return Memories((), (escape(f"memory is off: {self.problem}"),))
        entries: list[Memory] = []
        warnings: list[str] = []
        for scope in SCOPES:
            try:
                fd = self._open(scope, False)
            except MemoryRefused as exc:
                warnings.append(str(exc))
                continue
            if fd is None:
                continue
            try:
                found: list[Memory] = []
                try:
                    names = [n for n in sorted(os.listdir(fd)) if n.endswith(".md") and not n.startswith(".")]
                except OSError as exc:
                    warnings.append(f"{self.folder(scope)}: cannot read the folder ({exc.strerror or type(exc).__name__})")
                    continue
                if len(names) > MAX_ENTRIES:
                    warnings.append(f"{self.folder(scope)}: {len(names) - MAX_ENTRIES} memories skipped (at most {MAX_ENTRIES} per scope)")
                for name in names[:MAX_ENTRIES]:
                    try:
                        found.append(_read(fd, scope, name))
                    except (OSError, ValueError) as exc:  # UnicodeDecodeError is a ValueError
                        reason = (exc.strerror or str(exc)) if isinstance(exc, OSError) else str(exc)
                        if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
                            reason = "a symlink is not followed"
                        warnings.append(f"{self.folder(scope) / name}: {reason}")
                entries += found
            finally:
                os.close(fd)
        shown = [escape(w) for w in warnings]
        if len(shown) > MAX_WARNINGS:
            shown = [*shown[:MAX_WARNINGS], f"and {len(shown) - MAX_WARNINGS} more warnings"]
        return Memories(tuple(entries), tuple(shown))

    def save(self, scope: Scope, name: str, description: str, body: str) -> Saved:
        """Write the entry (replacing one of that name). Raises `MemoryRefused`."""
        description, body = description.strip(), body.strip()
        validate(name, description, body)
        text = f"---\nname: {name}\ndescription: {description}\n---\n{body}"
        data = text.encode("utf-8")  # before any file exists: validate() has refused what cannot be encoded
        fd = self._open(scope, True)
        assert fd is not None
        file = f"{name}.md"
        tmp = f".tmp-{secrets.token_hex(8)}"
        try:
            replaced = _exists(fd, file)
            try:
                out = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
                with os.fdopen(out, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(tmp, file, src_dir_fd=fd, dst_dir_fd=fd)
            except Exception as exc:
                with contextlib.suppress(OSError):
                    os.unlink(tmp, dir_fd=fd)
                if isinstance(exc, OSError):
                    raise MemoryRefused(f"memory not saved: {escape(exc.strerror or str(exc))}") from exc
                raise
        finally:
            os.close(fd)
        self.unhold(scope, name)
        return Saved(self.folder(scope) / file, replaced, data)

    def delete(self, scope: Scope, name: str) -> Path:
        if not NAME.fullmatch(name):
            raise MemoryRefused(f"not a valid memory name: {escape(name)[:80]}")
        fd = self._open(scope, False)
        file = f"{name}.md"
        try:
            if fd is None or not _exists(fd, file):
                raise MemoryRefused(f"unknown memory {scope} {name}")
            try:
                os.unlink(file, dir_fd=fd)
            except OSError as exc:
                raise MemoryRefused(f"memory not deleted: {escape(exc.strerror or str(exc))}") from exc
        finally:
            if fd is not None:
                os.close(fd)
        self.unhold(scope, name)
        return self.folder(scope) / file


def _exists(fd: int, file: str) -> bool:
    try:
        info = os.stat(file, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)


def validate(name: str, description: str, body: str) -> None:
    for text in (name, description, body):
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            raise MemoryRefused("text must be valid Unicode") from None
    if not NAME.fullmatch(name):
        raise MemoryRefused("name must be 1-64 characters of a-z, 0-9 and -")
    if not description or len(description) > MAX_DESCRIPTION:
        raise MemoryRefused(f"description must be 1-{MAX_DESCRIPTION} characters")
    if any(ord(c) < 32 or c in _LINE_BREAKS for c in description):
        raise MemoryRefused("description must be one line without control characters")
    if not body or len(body) > MAX_BODY:
        raise MemoryRefused(f"body must be 1-{MAX_BODY} characters")


def _read(fd: int, scope: Scope, file: str) -> Memory:
    name = file.removesuffix(".md")
    if not NAME.fullmatch(name):
        raise ValueError("not a valid memory name")
    data = read_regular(Path(file), MAX_FILE_BYTES, follow=False, dir_fd=fd)
    keys, body = front_matter(data.decode("utf-8"))
    if keys is None:
        raise ValueError("no front matter")
    if keys.get("name") != name:
        raise ValueError("name does not match the file name")
    description = keys.get("description", "")
    body = body.strip()
    _check_entry(description, body)
    return Memory(scope, name, description, body)


def _check_entry(description: str, body: str) -> None:
    try:
        validate("x", description, body)
    except MemoryRefused as exc:
        raise ValueError(str(exc)) from None
