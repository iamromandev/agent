"""Read a few settings from the process environment, then from `<root>/.env` (stdlib only)."""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterable, Mapping
from pathlib import Path

MAX_BYTES = 64 * 1024


KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _value(raw: str) -> str:
    value = raw.strip()
    if value[:1] in ("'", '"'):
        end = value.find(value[0], 1)
        return value[1:end] if end > 0 else value
    return value.split(" #", 1)[0].rstrip()


def _parse(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, _, value = line.partition("=")
        key = key.strip()
        if KEY.fullmatch(key):
            values[key] = _value(value)
    return values


def _read_file(root: Path) -> dict[str, str]:
    # Symlinks are followed on purpose: pydantic-settings, which reads the same file for the engine, follows them
    # and dotfile setups link `.env`. O_NONBLOCK keeps a FIFO from blocking the open; only a regular file is read.
    try:
        fd = os.open(root / ".env", os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return {}
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return {}
        with os.fdopen(fd, "rb", closefd=False) as f:
            data = f.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            return {}
        return _parse(data.decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError):
        return {}
    finally:
        os.close(fd)


def read_env(root: Path, names: Iterable[str], environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Each asked name: the environment first, then `.env`; a blank value is left out.

    A blank process-environment value falls back to `.env` deliberately (pydantic would use the blank)."""
    env = os.environ if environ is None else environ
    wanted = list(names)
    file_values: dict[str, str] | None = None
    result: dict[str, str] = {}
    for name in wanted:
        value = env.get(name)
        if value is None or not value.strip():
            if file_values is None:
                file_values = _read_file(root)
            value = file_values.get(name)
        if value is not None and value.strip():
            result[name] = value
    return result
