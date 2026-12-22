"""Appending session records to a JSONL file, safely.

Crash safety (NFR1): every record is one `os.write` of the whole line on an `O_APPEND`
descriptor, so a kill leaves at most a cut last line, which loading skips.
Security (NFR3): the folder is 0700 and the file 0600 whatever the umask.
Failures (R2): records stay queued in order and are retried first on the next call.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import stat
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from sdk.provider import Message

from engine.session.lock import LockUnsupported, SessionLock, SessionLocked
from engine.session.records import (
    SessionHeader,
    ToolMeta,
    dumps,
    message_to_obj,
)
from engine.session.records import title_from as title_from
from engine.session.ulid import new_ulid
from engine.usage import UsageRecord

log = logging.getLogger("agent.session")
log.addHandler(logging.NullHandler())  # never Python's last-resort stderr handler: that would draw over the TUI
NO_LOCK_WARNING = "the sessions folder does not support file locks: sessions are saved without a lock"
_warned_no_lock = False  # said once per process


def _warn_no_lock() -> None:
    global _warned_no_lock
    if not _warned_no_lock:
        _warned_no_lock = True
        log.warning(NO_LOCK_WARNING)

DIR_MODE = 0o700
FILE_MODE = 0o600


class SessionWriteError(OSError):
    """A record could not be written; it stays queued and is retried on the next call."""


class Recorder(Protocol):
    def message(self, message: Message, meta: ToolMeta | None) -> None: ...

    def compaction(
        self,
        history: Sequence[Message],
        tool_meta: Mapping[str, ToolMeta],
        pruned: int,
        summarized: int,
        before: int,
        after: int,
    ) -> None: ...

    def undo(self, keep: int) -> None: ...

    def redo(self, messages: Sequence[Message], tool_meta: Mapping[str, ToolMeta]) -> None: ...

    def model(self, model: str, window: int) -> None: ...

    def usage(self, record: UsageRecord) -> None: ...

    def title(self, title: str) -> None: ...  # a title chosen with /rename

    # All raise SessionWriteError on I/O failure.


class NullRecorder:
    """Records nothing. The Agent's default."""

    def message(self, message: Message, meta: ToolMeta | None) -> None:
        return None

    def title(self, title: str) -> None:
        return None

    def compaction(
        self,
        history: Sequence[Message],
        tool_meta: Mapping[str, ToolMeta],
        pruned: int,
        summarized: int,
        before: int,
        after: int,
    ) -> None:
        return None

    def undo(self, keep: int) -> None:
        return None

    def redo(self, messages: Sequence[Message], tool_meta: Mapping[str, ToolMeta]) -> None:
        return None

    def model(self, model: str, window: int) -> None:
        return None

    def usage(self, record: UsageRecord) -> None:
        return None

    def close(self) -> None:
        return None


def _encode(obj: dict[str, Any]) -> bytes:
    return (dumps(obj) + "\n").encode()


def _terminate_last_line(fd: int) -> None:
    """Make the next record start on its own line: a cut tail would otherwise swallow it."""
    size = os.fstat(fd).st_size
    if size == 0 or os.pread(fd, 1, size - 1) == b"\n":
        return
    if os.write(fd, b"\n") != 1:
        raise SessionWriteError("could not end the last line")


def _make_missing_ancestors(path: Path) -> None:
    """Create the folders above the sessions root that don't exist, 0700. Existing ones are left alone."""
    missing: list[Path] = []
    while not os.path.lexists(path):
        missing.append(path)
        path = path.parent
    for folder in reversed(missing):
        with contextlib.suppress(FileExistsError):  # created meanwhile by another process
            os.mkdir(folder, DIR_MODE)


def _secure_dir(path: Path, *, create: bool) -> None:
    """Make `path` a real folder of ours with mode 0700, creating it first when `create`.

    A symlink or a folder of another user is refused: the recorder must not chmod or fill it.
    """
    if create:
        with contextlib.suppress(FileExistsError):
            os.mkdir(path, DIR_MODE)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode):
        raise SessionWriteError(errno.ENOTDIR, f"{path} is not a folder (a symlink is not followed)")
    if info.st_uid != os.getuid():
        raise SessionWriteError(errno.EPERM, f"{path} is not owned by the current user")
    os.chmod(path, DIR_MODE)  # whatever the umask, and retried on every open


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class FileRecorder:
    def __init__(
        self,
        directory: Path,
        workspace: Path,
        now: Callable[[], datetime] = _utc_now,
        *,
        session_id: str | None = None,
    ) -> None:
        """`session_id`: the id a new session gets (a fresh one when None), known before its first record (the daemon
        names a session's address by it)."""
        self._directory = directory
        self._chosen = session_id
        self._workspace = workspace.resolve()
        self._now = now
        self._path: Path | None = None
        self._started = False  # header (and title) queued
        self._creating = False  # a new session whose file does not exist yet
        self._fd: int | None = None
        self._pending: list[bytes] = []
        self._held: list[bytes] = []  # model switches and usage records made before the file started
        self._kept_title: tuple[str, str] | None = None  # (title, stamp) chosen before the file started
        self._titled: str | None = None  # the title the session has: chosen, or the automatic one (see `saved_title`)
        self._lock: SessionLock | None = None  # held while the recorder is open (from the file's creation, or resume)
        self._unlocked = False  # the folder has no `flock`: saved without a lock

    @classmethod
    def resume(cls, path: Path, workspace: Path) -> FileRecorder:
        """Append to an existing session file: no header, no title. Takes the session's lock: `SessionLocked` when
        another process has it open. A lock file that cannot be used now is tried again by the first write, which
        then fails like any other write (the folder checks come first)."""
        recorder = cls(path.parent, workspace)
        with contextlib.suppress(OSError):  # not SessionLocked: that one is the caller's to show
            recorder._lock = SessionLock.acquire(path.parent, path.stem)
        recorder._path = path
        recorder._started = True
        return recorder

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def session_id(self) -> str:
        """The session's id (its file name), or "" while nothing was recorded yet (the chosen id, when one was given)."""
        if self._path is not None:
            return self._path.stem
        return self._chosen or ""

    @property
    def saved_title(self) -> str | None:
        """The title this recorder gave the session: the one chosen with `title`, else the automatic one its first
        message made. None while there is none (and for a session resumed by `resume`, which does not know it)."""
        return self._titled

    def message(self, message: Message, meta: ToolMeta | None) -> None:
        stamp = _stamp(self._now())
        line = _encode({**message_to_obj(message, meta), "at": stamp})  # build everything before changing state
        self._start(message, stamp)
        self._pending.append(line)
        self._flush()

    def compaction(
        self,
        history: Sequence[Message],
        tool_meta: Mapping[str, ToolMeta],
        pruned: int,
        summarized: int,
        before: int,
        after: int,
    ) -> None:
        stamp = _stamp(self._now())
        line = _encode(
            {
                "type": "compaction",
                "history": [message_to_obj(m, tool_meta.get(m.tool_call_id or ""), embedded=True) for m in history],
                "pruned": pruned,
                "summarized": summarized,
                "before": before,
                "after": after,
                "at": stamp,
            }
        )
        self._start(None, stamp)
        self._pending.append(line)
        self._flush()

    def undo(self, keep: int) -> None:
        stamp = _stamp(self._now())
        line = _encode({"type": "undo", "keep": keep, "at": stamp})
        self._start(None, stamp)
        self._pending.append(line)
        self._flush()

    def redo(self, messages: Sequence[Message], tool_meta: Mapping[str, ToolMeta]) -> None:
        """Record that an undone turn was put back: its messages (with their tool metadata) are embedded, so replay
        appends them as if each had been written again. A reader that does not know the record ignores it."""
        stamp = _stamp(self._now())
        embedded = [message_to_obj(m, tool_meta.get(m.tool_call_id) if m.tool_call_id else None, embedded=True) for m in messages]
        line = _encode({"type": "redo", "messages": embedded, "at": stamp})
        self._start(None, stamp)
        self._pending.append(line)
        self._flush()

    def model(self, model: str, window: int) -> None:
        """Record a model switch: the model now in use and its context window.

        A switch before the session has a file is held and written right after the header (and title) when the first
        record comes, so `/model` alone never leaves a header-only file for `--continue` or the picker to find.
        """
        stamp = _stamp(self._now())
        line = _encode({"type": "model", "at": stamp, "model": model, "window": window})
        if not self._started:
            self._held.append(line)
            return
        self._pending.append(line)
        self._flush()

    def usage(self, record: UsageRecord) -> None:
        """Record one finished model call. Held like a model switch until the session file starts."""
        line = _encode(record.to_obj())
        if not self._started:
            self._held.append(line)
            return
        self._pending.append(line)
        self._flush()

    def title(self, title: str) -> None:
        """Record a title chosen with /rename, as one more title record (the last one counts).

        Before the file starts the title is kept and written right after the header, in place of the automatic
        one. A title that cannot be written is rolled back (the part of the line that reached the file is cut
        off and the rest is forgotten), so /rename reports the failure and no later write adds the title.
        """
        stamp = _stamp(self._now())
        if not self._started:
            self._kept_title = (title, stamp)
            self._titled = title
            return
        fd = self._open()  # the file (and its lock) are there before anything is measured
        self._flush()  # earlier records first: what is left to write then is only this title line
        size = os.fstat(fd).st_size
        self._pending.append(_encode({"type": "title", "title": title, "at": stamp}))
        try:
            self._flush()
        except SessionWriteError:
            del self._pending[0]  # the title line, or the unwritten rest of it after a short write
            try:
                os.ftruncate(fd, size)
            except OSError as error:  # the fragment stays: drop the descriptor so the next open ends its line
                with contextlib.suppress(OSError):
                    os.close(fd)
                if self._fd is fd:
                    self._fd = None
                raise SessionWriteError(
                    error.errno, f"could not roll back the title record: {error.strerror or error}"
                ) from error
            raise
        self._titled = title

    def close(self) -> None:
        """Make one last attempt to write queued records, then release the file. Never raises."""
        try:
            if self._pending:
                self._flush()
        except OSError:
            pass
        fd, self._fd = self._fd, None
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        lock, self._lock = self._lock, None
        if lock is not None:
            lock.release()  # another process may open the session now

    def _start(self, first: Message | None, stamp: str) -> None:
        """Queue the header, then the title: the one chosen with /rename, else the automatic one when the first message
        is the user's.

        The records are built first and the state changes after, so a failure here starts nothing.
        """
        if self._started:
            return
        session_id = self._chosen or new_ulid()
        lines = [_encode(SessionHeader(session_id, str(self._workspace), stamp, tracks_usage=True).to_obj())]
        titled = self._titled  # the chosen title, when one was given before the file started
        if self._kept_title is not None:
            kept, kept_stamp = self._kept_title
            lines.append(_encode({"type": "title", "title": kept, "at": kept_stamp}))
        elif first is not None and first.role == "user" and (title := title_from(first.content)):
            lines.append(_encode({"type": "title", "title": title, "at": stamp}))
            titled = title
        self._path = self._directory / f"{session_id}.jsonl"
        self._started = True
        self._creating = True
        self._titled = titled
        self._pending.extend(lines)
        self._pending.extend(self._held)
        self._held.clear()

    def _open(self) -> int:
        if self._fd is not None:
            return self._fd
        assert self._path is not None
        # Every open checks the folders again, so a failed chmod is retried and a swapped folder is caught.
        # Only a new session creates folders (and its file, and never over an existing one). Resuming or
        # reopening something that is gone must fail instead of leaving a headerless file listing skips forever.
        root = self._directory.parent
        if self._creating:
            _make_missing_ancestors(root.parent)
            _secure_dir(root, create=True)
        else:
            _secure_dir(root, create=False)
        _secure_dir(self._directory, create=self._creating)
        if self._lock is None and not self._unlocked:  # a new session (its folder exists now), or a reopen after `close`
            try:
                self._lock = SessionLock.acquire(self._directory, self._path.stem)
            except LockUnsupported:
                self._unlocked = True
                _warn_no_lock()
            except (SessionLocked, OSError) as error:
                raise SessionWriteError(errno.EBUSY, f"could not lock the session: {error}") from error
        flags =os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC  # RDWR: the tail is read
        if self._creating:
            flags |= os.O_CREAT | os.O_EXCL
        fd = os.open(self._path, flags, FILE_MODE)
        self._creating = False  # the file now exists: a later reopen must not create it
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise SessionWriteError(errno.EINVAL, f"{self._path} is not a regular file")
            if info.st_uid != os.getuid():
                raise SessionWriteError(errno.EPERM, f"{self._path} is not owned by the current user")
            os.fchmod(fd, FILE_MODE)
            _terminate_last_line(fd)
        except OSError:
            os.close(fd)
            raise
        self._fd = fd
        return fd

    def _flush(self) -> None:
        try:
            fd = self._open()
            while self._pending:
                data = self._pending[0]
                written = os.write(fd, data)
                if written != len(data):
                    # Keep the unwritten tail at the head of the queue, so that the retry
                    # completes this line instead of repeating its first part.
                    if written > 0:
                        self._pending[0] = data[written:]
                    raise SessionWriteError(f"short write ({written} of {len(data)} bytes)")
                self._pending.pop(0)
        except SessionWriteError:
            raise
        except OSError as error:
            raise SessionWriteError(error.errno, error.strerror or str(error)) from error
