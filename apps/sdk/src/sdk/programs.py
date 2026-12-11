"""Finding and fingerprinting the programs a plugin or the engine runs (language servers, formatters), and reading
files without following symlinks. Stdlib only: the one copy that the engine's checkpoints, undo log and file index
and the format and lsp plugins share."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

MAX_PROGRAM_BYTES = 64 * 1024 * 1024  # a program is fingerprinted by reading it whole: at most this big


@dataclass(frozen=True)
class Fingerprint:
    """A program as it was at launch: the real file behind the path (symlinks resolved), its sha256 and
    `(st_dev, st_ino, st_size, st_mtime_ns)`."""

    path: str
    sha256: str
    stat: tuple[int, int, int, int]


def take_fingerprint(command: str) -> Fingerprint:
    """Read the file `command` names (through symlinks) once, bounded by `MAX_PROGRAM_BYTES`. Raises OSError (also
    for a file that is too big or not a regular file)."""
    real = os.path.realpath(command)
    fd = os.open(real, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError("not a regular file")
        if info.st_size > MAX_PROGRAM_BYTES:
            raise OSError("too big")
        digest = hashlib.sha256()
        total = 0
        while chunk := os.read(fd, 1 << 20):
            total += len(chunk)
            if total > MAX_PROGRAM_BYTES:
                raise OSError("too big")
            digest.update(chunk)
    finally:
        os.close(fd)
    return Fingerprint(real, digest.hexdigest(), (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))


def changed_since_launch(command: str, expected: Fingerprint) -> bool:
    """Is the program at `command` not the one that was fingerprinted? (blocking: reads the file)"""
    try:
        return take_fingerprint(command) != expected
    except OSError:
        return True


def read_nofollow(path: Path, limit: int | None = None) -> bytes:
    """The bytes of a regular file, never through a symlink. With `limit`, a file over it (by `fstat`, and by what is
    read if it grows meanwhile) is an OSError and nothing more than `limit` bytes is held."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise OSError("not a regular file")
        if limit is not None and info.st_size > limit:
            raise OSError("too large")
        chunks: list[bytes] = []
        total = 0
        while chunk := os.read(fd, 1 << 20):
            total += len(chunk)
            if limit is not None and total > limit:
                raise OSError("too large")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def read_prefix(path: Path, limit: int) -> bytes:
    """At most `limit` bytes of a regular file, never through a symlink (a longer file is cut, not refused)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        return os.read(fd, limit)
    finally:
        os.close(fd)


def find_on_path(name: str) -> str | None:
    """`name` on the absolute entries of PATH only (an empty or relative entry means the current folder)."""
    entries = [e for e in os.environ.get("PATH", "").split(os.pathsep) if e and os.path.isabs(e)]
    return shutil.which(name, path=os.pathsep.join(entries)) if entries else None


def inside(path: Path, workspace: Path) -> bool:
    """Does `path` lie in the workspace once symlinks are resolved on both sides?"""
    try:
        return path.resolve().is_relative_to(workspace.resolve())
    except (OSError, RuntimeError):
        return True  # cannot tell: treat it as the repository's


def find_git(env: Mapping[str, str], workspace: Path) -> str | None:
    """The absolute path of the `git` on `env`'s PATH, looking only at absolute entries (an empty or relative entry
    means the current folder, where a workspace could plant a `git`). None when there is none, or when it lies inside
    `workspace` (resolved)."""
    entries = [e for e in env.get("PATH", "").split(os.pathsep) if e and os.path.isabs(e)]
    found = shutil.which("git", path=os.pathsep.join(entries)) if entries else None
    if found is None:
        return None
    absolute = Path(found)
    try:
        real = absolute.resolve()
        root = workspace.resolve()
    except (OSError, RuntimeError):
        return None
    if real == root or root in real.parents or absolute == root or root in absolute.parents:
        return None
    return str(absolute)


def isolated_git_env() -> dict[str, str]:
    """The process environment without `GIT_*` variables and with no user or system git config, for read-only git."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0")
    return env
