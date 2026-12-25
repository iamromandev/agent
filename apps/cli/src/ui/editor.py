"""Edit the prompt in the user's own `$VISUAL` or `$EDITOR`: a private temporary file, the program on this terminal,
and the file's text back. It runs with the user's environment and no sandbox, because the user started it."""

from __future__ import annotations

import os
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

MAX_BYTES = 1024 * 1024
NAME = "prompt.md"


class EditorError(Exception):
    """Why there is no edited text. The caller escapes it (it can hold a program name or a path)."""


def command(env: Mapping[str, str]) -> list[str] | None:
    """The editor's program and arguments from `VISUAL`, else `EDITOR`; None when neither is set."""
    for name in ("VISUAL", "EDITOR"):
        value = env.get(name, "").strip()
        if value:
            try:
                return shlex.split(value)
            except ValueError as exc:
                raise EditorError(f"${name} cannot be read: {exc}") from None
    return None


def _ignore(signum: int, frame: object) -> None:
    pass


def _run(argv: list[str]) -> int:
    """Run `argv` on this terminal and wait. ctrl+c and ctrl+\\ are the editor's: a handler that does nothing here,
    not `SIG_IGN`, which the child would inherit."""
    before = {}
    try:
        for sig in (signal.SIGINT, signal.SIGQUIT):
            before[sig] = signal.signal(sig, _ignore)
        return subprocess.call(argv)
    finally:
        for sig, previous in before.items():
            signal.signal(sig, previous if previous is not None else signal.SIG_DFL)


def _read(file: Path) -> str:
    try:
        fd = os.open(file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
        with os.fdopen(fd, "rb") as handle:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise EditorError("could not read the edited file (not a regular file)")
            data = handle.read(MAX_BYTES + 1)
    except OSError as exc:
        raise EditorError(f"could not read the edited file ({exc.strerror})") from None
    if len(data) > MAX_BYTES:
        raise EditorError("the edited file is over 1 MB")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise EditorError("the edited file is not UTF-8") from None
    return text.replace("\r\n", "\n").removesuffix("\n")


def edit(text: str, argv: Sequence[str], run: Callable[[list[str]], int] = _run) -> str:
    """`text` as the editor left it, without the final newline. The file and its folder (with any swap or backup file)
    are removed whatever happens."""
    try:
        folder = Path(tempfile.mkdtemp(prefix="agent-prompt-"))
    except OSError as exc:
        raise EditorError(f"could not make a temporary file ({exc.strerror})") from None
    try:
        file = folder / NAME
        try:
            fd = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:  # with the newline an editor expects, taken off again by `_read`
                handle.write(f"{text}\n".encode("utf-8", "replace") if text else b"")
        except OSError as exc:
            raise EditorError(f"could not write a temporary file ({exc.strerror})") from None
        try:
            code = run([*argv, str(file)])
        except (OSError, ValueError) as exc:
            reason = exc.strerror if isinstance(exc, OSError) else str(exc)
            raise EditorError(f"could not start {argv[0]} ({reason})") from None
        if code < 0:
            raise EditorError(f"the editor was stopped by signal {-code}")
        if code:
            raise EditorError(f"the editor exited with status {code}")
        return _read(file)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
