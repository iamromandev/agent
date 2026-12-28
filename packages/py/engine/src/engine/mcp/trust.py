"""Which project `mcp.json` files the user trusted: per folder, tied to the file's exact content."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path

from engine.fileio import MAX_FILE_BYTES, parse_json, read_regular


def trust_store_path(env: Mapping[str, str] = os.environ, name: str = "mcp-trust.json") -> Path:
    """`$XDG_DATA_HOME/agent/<name>`, else `~/.local/share/agent/<name>` (`mcp-trust.json` unless another feature asks).

    Only the process environment decides this, never `AGENT_SESSIONS_DIR` or any setting: settings can come
    from a `.env` in the workspace, and a repository must not be able to say where its own trust is kept.
    A relative `XDG_DATA_HOME` is ignored, as the XDG spec says.
    """
    data_home = env.get("XDG_DATA_HOME")
    base = Path(data_home) if data_home and Path(data_home).is_absolute() else Path.home() / ".local" / "share"
    return base / "agent" / name


def _digest(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _encoded(data: dict[str, str]) -> bytes:
    return json.dumps(data, indent=2).encode()


class TrustStore:
    """`{folder: sha256 of the trusted file's bytes}` in one JSON file. A file that cannot be read trusts nothing."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read(self) -> dict[str, str]:
        try:
            # read like the config watch reads it: what it takes for unreadable must not trust anything here
            data = parse_json(read_regular(self.path).decode("utf-8"))
        except (OSError, ValueError):  # missing, unreadable, too large, not a regular file, not text, not JSON
            return {}
        if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
            return {}
        return data

    def inside(self, workspace: Path) -> bool:
        """Is the store in the workspace (symlinks followed)? A repository could ship such a file: it is refused."""
        return self.path.resolve().is_relative_to(workspace.resolve())

    def is_trusted(self, workspace: Path, content: bytes) -> bool:
        if self.inside(workspace):
            return False
        return self._read().get(str(workspace)) == _digest(content)

    def trust(self, workspace: Path, content: bytes) -> bytes:
        """Remember `content` for `workspace`; returns the store's new bytes. Atomic: the old file stays whole if this
        fails (raises OSError). Refused, too, for a store over `MAX_FILE_BYTES` (it reads as empty: writing it would drop
        every other folder) or one that would be. Not in `_write`: `forget` must never fail for that."""
        if self.inside(workspace):
            raise OSError(f"the trust store {self.path} is inside the workspace")
        data = self._read()  # a corrupt file reads as empty, so it is overwritten here
        if self._size() > MAX_FILE_BYTES:  # looked at after the read: one that grew before it counts
            raise OSError(f"the trust store {self.path} is larger than {MAX_FILE_BYTES} bytes; not changing it")
        data[str(workspace)] = _digest(content)
        if len(_encoded(data)) > MAX_FILE_BYTES:
            raise OSError(f"the trust store {self.path} would be larger than {MAX_FILE_BYTES} bytes; not changing it")
        return self._write(data)

    def _size(self) -> int:
        try:
            return self.path.stat().st_size
        except OSError:  # missing, or not to be looked at: the write says what is wrong
            return 0

    def holds(self, workspace: Path) -> bool:
        """Does the store list `workspace` at all (whatever the digest)?"""
        return str(workspace) in self._read()

    def forget(self, workspace: Path) -> bool:
        """Remove `workspace` from the store (the config watch revoked it). Atomic like `trust`; nothing is written
        when there is nothing to remove. Returns whether it wrote; raises OSError if the write fails."""
        data = self._read()
        if str(workspace) not in data:
            return False
        del data[str(workspace)]
        self._write(data)
        return True

    def _write(self, data: dict[str, str]) -> bytes:
        content = _encoded(data)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=f".{self.path.stem}-", suffix=".tmp")  # mode 0600
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise
        return content
