"""Writing an export file: refusals first, then a temp file beside the target renamed (or linked) into place."""

from __future__ import annotations

import contextlib
import errno
import os
import secrets
import stat
from collections.abc import Callable
from pathlib import Path

from sdk.text import escape_display


class ExportWriteError(Exception):
    """A user-facing reason the export file was not written."""


_NO_LINKS = {errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK}


def _create_directly(path: Path, text: str) -> None:
    """Create `path` itself (`O_EXCL`, so an existing file or symlink is never followed or replaced) and write it."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        with os.fdopen(fd, "wb") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(text.encode("utf-8", "replace"))
            file.flush()
            os.fsync(file.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise


def write_export(path: Path, text: str, *, force: bool | None, is_protected: Callable[[Path], bool]) -> None:
    """Write `text` to `path` as UTF-8, mode 0600, whole or not at all.

    `force`: True replaces an existing regular file, False refuses one with the `--force` hint, None (the app) refuses
    it without. A symlink or any non-regular file is refused whatever `force` says, a protected path and a missing
    folder too. Without force the final step is a hard link, so a file that appears meanwhile is never replaced."""
    shown = escape_display(str(path))
    if is_protected(path):
        raise ExportWriteError(f"{shown} is a protected path")
    folder = path.parent
    if not folder.is_dir():
        raise ExportWriteError(f"{escape_display(str(folder))} does not exist")
    exists_message = (
        f"{shown} exists (use --force to overwrite)" if force is False else f"{shown} exists; choose another path"
    )
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        mode = None
    except OSError as error:
        raise ExportWriteError(f"could not check {shown}: {error.strerror or error}") from error
    if mode is not None:
        if not stat.S_ISREG(mode):
            raise ExportWriteError(f"{shown} is not a regular file")
        if not force:
            raise ExportWriteError(exists_message)
    temporary = folder / f".{path.name}.{secrets.token_hex(6)}.tmp"
    created = False
    try:
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        created = True
        with os.fdopen(fd, "wb") as file:
            os.fchmod(file.fileno(), 0o600)
            file.write(text.encode("utf-8", "replace"))
            file.flush()
            os.fsync(file.fileno())
        if force:
            os.replace(temporary, path)
            created = False
        else:
            try:
                os.link(temporary, path)
            except OSError as error:
                if error.errno not in _NO_LINKS:
                    raise
                _create_directly(path, text)  # no hard links here: still never replaces a file
    except FileExistsError:
        raise ExportWriteError(exists_message) from None
    except OSError as error:
        raise ExportWriteError(f"could not write {shown}: {error.strerror or error}") from error
    finally:
        if created:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
