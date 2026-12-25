"""The prompts the user sent, per folder: recalled with Up and Down, and kept in a file beside the sessions.

One JSON object per line, `{"v": 1, "at": "<ISO time>", "text": "<redacted>"}`. The file is 0600 and never followed
through a symlink; several apps of one folder append to it under an `flock`. Only the writer thread touches the disk
while the app runs, so Enter and Up never wait for it."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import queue
import stat
import threading
import time
from collections.abc import Callable, Generator
from datetime import UTC, datetime
from pathlib import Path

from engine.config.settings import get_settings
from engine.session import sessions_root, workspace_dir

KEEP = 200
MAX_BYTES = 16 * 1024  # UTF-8 bytes of the redacted text; a longer prompt is recalled in this run only
LOCK_WAIT = 1.0  # seconds another app may hold the lock before a write (or the load) gives up
# Only the end of a larger file is read. `json.dumps` escapes non-Latin text to several times its UTF-8 size, so this
# is far above KEEP * MAX_BYTES.
READ_LIMIT = 32 * 1024 * 1024
FILE_MODE = 0o600
DIR_MODE = 0o700


def history_path(workspace: Path) -> Path:
    """The folder's history file, beside its sessions (not `*.jsonl`: the session list must not see it)."""
    return workspace_dir(sessions_root(get_settings().sessions_dir), workspace) / "prompts.history"


def _secure_folder(folder: Path) -> None:
    """Make `folder` a real folder of ours with mode 0700, and the missing folders above it 0700 too."""
    missing: list[Path] = []
    above = folder
    while not os.path.lexists(above):
        missing.append(above)
        above = above.parent
    for part in reversed(missing):
        with contextlib.suppress(FileExistsError):  # made meanwhile by another app
            os.mkdir(part, DIR_MODE)
    info = os.lstat(folder)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise OSError("the history folder is not a folder of yours")
    os.chmod(folder, DIR_MODE)


@contextlib.contextmanager
def _locked(path: Path, flags: int) -> Generator[int]:
    """The history file opened and locked for this app alone. Refuses a symlink, a special file and another owner."""
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK, FILE_MODE)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
            raise OSError("the history file is not a file of yours")
        os.fchmod(fd, FILE_MODE)
        deadline = time.monotonic() + LOCK_WAIT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise OSError("the history file stayed locked") from None
                time.sleep(0.01)
        yield fd
    finally:
        os.close(fd)  # which also unlocks


def _write(fd: int, data: bytes) -> None:
    while data:
        data = data[os.write(fd, data) :]


def _read(fd: int) -> bytes:
    """The file's content, or the whole lines of its last `READ_LIMIT` bytes."""
    start = max(os.fstat(fd).st_size - READ_LIMIT, 0)
    parts: list[bytes] = []
    offset = start
    while part := os.pread(fd, 1024 * 1024, offset):
        parts.append(part)
        offset += len(part)
    data = b"".join(parts)
    return data.partition(b"\n")[2] if start else data


def _record(line: bytes) -> dict[str, object] | None:
    """The JSON object of one line; None for a broken line or one without a version."""
    try:
        record = json.loads(line)
    except (ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) and "v" in record else None


def _text_of(record: dict[str, object] | None) -> str | None:
    """The prompt of one line; None for a bad line, another version or a blank or non-string text."""
    if record is None or record["v"] != 1:
        return None
    text = record.get("text")
    return text if isinstance(text, str) and text.strip() else None


def _trim(fd: int, kept: bytes) -> None:
    """Replace the content in place. Written first and cut after, so a failure never leaves the file empty."""
    offset = 0
    while offset < len(kept):
        offset += os.pwrite(fd, kept[offset:], offset)
    os.ftruncate(fd, len(kept))


class PromptHistory:
    """The prompts to recall, oldest first. `path=None` keeps them in memory only. `redact` runs on the writer thread on
    exactly the text that is saved; when it raises, nothing is saved."""

    def __init__(self, path: Path | None, redact: Callable[[str], str]) -> None:
        self.path = path
        self._redact = redact
        self.on_problem: Callable[[str], None] | None = None  # the first write failure of the run, from the writer thread
        self._reported = False
        self._entries: list[str] = []
        self._lock = threading.Lock()  # the entries: `load` runs in its own thread
        self._back = 0  # steps back from the newest while browsing (0: not browsing)
        self._draft = ""
        self._queue: queue.SimpleQueue[str | None] = queue.SimpleQueue()
        self._writer: threading.Thread | None = None
        self._closed = False
        self._disk = threading.Lock()  # one of `load` and a write at a time, so `load` knows this run's own lines
        self._written: set[bytes] = set()

    @property
    def browsing(self) -> bool:
        return self._back > 0

    @property
    def draft(self) -> str:
        """What was in the box before the browsing began."""
        return self._draft

    def stop(self) -> None:
        """End the browsing: the next `older` starts at the newest again and keeps a new draft."""
        self._back, self._draft = 0, ""

    def add(self, text: str) -> None:
        """Remember a sent prompt (not a blank one or a repeat of the newest) and queue it for the file."""
        self.stop()
        with self._lock:
            if not text.strip() or (self._entries and self._entries[-1] == text):
                return
            self._entries.append(text)
        if self.path is None or self._closed:
            return
        if self._writer is None:
            self._writer = threading.Thread(target=self._write_queued, name="prompt-history", daemon=True)
            self._writer.start()
        self._queue.put(text)

    def older(self, draft: str) -> str | None:
        """The prompt before the one shown, or None at the oldest. The first step keeps `draft` for `newer`."""
        with self._lock:
            if self._back >= len(self._entries):
                return None
            if not self._back:
                self._draft = draft
            self._back += 1
            return self._entries[-self._back]

    def newer(self) -> str | None:
        """The prompt after the one shown; past the newest, the draft (and the browsing ends). None when not browsing."""
        with self._lock:
            if not self._back:
                return None
            self._back -= 1
            return self._entries[-self._back] if self._back else self._draft

    def close(self, timeout: float = 2.0) -> None:
        """Wait for the queued writes, never longer than `timeout`."""
        self._closed = True
        if self._writer is not None:
            self._queue.put(None)
            self._writer.join(timeout)

    def load(self) -> None:
        """Blocking. Put the file's prompts before those added in this run, and trim a file that has grown. A file that
        cannot be read gives nothing (a write then says what is wrong)."""
        if self.path is None:
            return
        try:
            with self._disk, _locked(self.path, os.O_RDWR) as fd:
                lines = _read(fd).split(b"\n")
                if lines and not lines[-1]:
                    lines.pop()
                records = [_record(line) for line in lines]
                found = [(n, text) for n, record in enumerate(records) if (text := _text_of(record)) is not None]
                texts = [text for n, text in found if lines[n] not in self._written][-KEEP:]
                if len(lines) > 2 * KEEP:  # in place: another app may be waiting for the lock of this very file
                    # Another version's lines are someone else's prompts: kept too, bounded in the same way.
                    other = [n for n, record in enumerate(records) if record is not None and record["v"] != 1]
                    keep = sorted([*(n for n, _ in found[-KEEP:]), *other[-KEEP:]])
                    with contextlib.suppress(OSError):  # the prompts are loaded all the same
                        _trim(fd, b"".join(lines[n] + b"\n" for n in keep))
        except OSError:
            return
        with self._lock:
            if texts and self._entries and texts[-1] == self._entries[0]:
                texts.pop()
            self._entries[:0] = texts

    def _write_queued(self) -> None:
        while (text := self._queue.get()) is not None:
            try:
                self._save(text)
            except Exception as exc:  # the app goes on without it
                self._report(exc)

    def _save(self, text: str) -> None:
        assert self.path is not None
        redacted = self._redact(text)
        if len(redacted.encode("utf-8", "surrogatepass")) > MAX_BYTES:
            return
        line = json.dumps({"v": 1, "at": datetime.now(UTC).isoformat(), "text": redacted}).encode("ascii")
        with self._disk:
            _secure_folder(self.path.parent)
            with _locked(self.path, os.O_RDWR | os.O_APPEND | os.O_CREAT) as fd:
                size = os.fstat(fd).st_size
                cut = size > 0 and os.pread(fd, 1, size - 1) != b"\n"  # a cut tail would swallow this line
                _write(fd, (b"\n" if cut else b"") + line + b"\n")
            self._written.add(line)

    def _report(self, exc: Exception) -> None:
        if self._reported or self.on_problem is None:
            return
        self._reported = True
        # Never the message of a redaction error: it could quote the prompt.
        reason = (exc.strerror or str(exc)) if isinstance(exc, OSError) else type(exc).__name__
        with contextlib.suppress(Exception):  # the app may be gone; the writer goes on
            self.on_problem(f"prompt history is not being saved ({reason})")
