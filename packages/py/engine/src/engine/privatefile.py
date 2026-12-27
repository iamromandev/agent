"""A file only its owner may read: written as a whole, and changed by one agent process at a time."""

from __future__ import annotations

import contextlib
import glob
import os
import stat
import tempfile
from collections.abc import Generator
from pathlib import Path

try:
    import fcntl
except ImportError:  # no flock: writes are still atomic, just not serialised
    fcntl = None  # type: ignore[assignment]


def write_private(path: Path, data: bytes) -> None:
    """Replace `path` with `data`: mode 0600 from the start, and the old file stays whole if this fails (OSError)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")  # mode 0600
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def delete_copies(path: Path) -> None:
    """Delete the temporary files a killed `write_private(path)` left beside it. Call it while holding `locked(path)`:
    then no write is under way. Without `flock` one may be, so nothing is deleted. A failure is not an error."""
    if fcntl is None:
        return
    for copy in path.parent.glob(f".{glob.escape(path.stem)}-*.tmp"):
        with contextlib.suppress(OSError):
            if stat.S_ISREG(copy.lstat().st_mode):
                copy.unlink()


@contextlib.contextmanager
def locked(path: Path) -> Generator[None]:
    """An exclusive `flock` on `<path>.lock` around a read-modify-write, so another agent process (or thread) cannot
    lose this one's update. Without `flock`, no lock."""
    if fcntl is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.with_name(path.name + ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # releases the lock
