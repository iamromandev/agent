"""Autouse fixtures shared by every suite: no network, per-test data and config folders. Load with
`pytest_plugins = ["core.testing.plugin"]`."""

from __future__ import annotations

import builtins
import io
import os
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from core.config import get_settings

# Resolved at import, before any test touches HOME or XDG_DATA_HOME.
REAL_DATA_DIRS = tuple(
    {
        (Path.home() / ".local" / "share").resolve(),
        *([Path(os.environ["XDG_DATA_HOME"]).resolve()] if os.environ.get("XDG_DATA_HOME") else []),
    }
)
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_WRITE_MODE_CHARS = frozenset("wax+")


class RealDataDirWriteError(AssertionError):
    """A test tried to write under the real user data folder."""


def _is_real_data_path(path: Any) -> bool:
    if isinstance(path, int):
        return False
    try:
        resolved = Path(os.fsdecode(path)).resolve()
    except (TypeError, ValueError):
        return False
    return any(resolved == real or real in resolved.parents for real in REAL_DATA_DIRS)


class NetworkAccessError(AssertionError):
    """A test tried to use a real network transport."""


@pytest.fixture(scope="session", autouse=True)
def _tmp_is_outside_any_git_repo(tmp_path_factory: pytest.TempPathFactory) -> None:
    """tmp_path must not sit inside a repo: a real AGENTS.md above it would be read as a parent file."""
    base = tmp_path_factory.getbasetemp().resolve()
    for folder in (base, *base.parents):
        if (folder / ".git").exists():
            pytest.fail(
                f"the pytest temp folder {base} is inside a git repo ({folder}): "
                "set TMPDIR (or --basetemp) to a folder outside any repo, "
                "or a real AGENTS.md would leak into the instruction tests",
                pytrace=False,
            )


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail any real HTTP call. Tests use httpx.MockTransport instead (NFR2). A Unix socket transport stays allowed:
    it never leaves the machine (the daemon tests talk to a daemon on a temp socket)."""
    real_async = httpx.AsyncHTTPTransport.handle_async_request
    real_sync = httpx.HTTPTransport.handle_request

    def _uds(transport: Any) -> bool:
        return getattr(getattr(transport, "_pool", None), "_uds", None) is not None

    async def deny_async(self: Any, request: httpx.Request) -> httpx.Response:
        if _uds(self):
            return await real_async(self, request)
        raise NetworkAccessError(f"real network call blocked: {request.url}")

    def deny_sync(self: Any, request: httpx.Request) -> httpx.Response:
        if _uds(self):
            return real_sync(self, request)
        raise NetworkAccessError(f"real network call blocked: {request.url}")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", deny_async)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", deny_sync)


@pytest.fixture(autouse=True)
def _sessions_dir(
    tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Point sessions at a per-test folder and refuse writes under the real data folder (NFR5, AC19)."""
    base = tmp_path_factory.mktemp("sessions-env")
    monkeypatch.setenv("AGENT_SESSIONS_DIR", str(base / "sessions"))
    monkeypatch.setenv("XDG_DATA_HOME", str(base / "xdg"))
    get_settings.cache_clear()

    real_open, real_mkdir = os.open, os.mkdir
    real_symlink, real_rename, real_replace, real_chmod = os.symlink, os.rename, os.replace, os.chmod
    real_builtin_open = builtins.open

    def refuse(path: Any, what: str) -> None:
        if _is_real_data_path(path):
            raise RealDataDirWriteError(f"test tried to {what} {path}")

    def guarded_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if flags & _WRITE_FLAGS:
            refuse(path, "write")
        return real_open(path, flags, *args, **kwargs)

    def guarded_mkdir(path: Any, *args: Any, **kwargs: Any) -> None:
        refuse(path, "create")
        real_mkdir(path, *args, **kwargs)

    def guarded_symlink(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        refuse(dst, "link")
        real_symlink(src, dst, *args, **kwargs)

    def guarded_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        refuse(src, "move")
        refuse(dst, "move to")
        real_rename(src, dst, *args, **kwargs)

    def guarded_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        refuse(src, "move")
        refuse(dst, "move to")
        real_replace(src, dst, *args, **kwargs)

    def guarded_chmod(path: Any, *args: Any, **kwargs: Any) -> None:
        refuse(path, "chmod")
        real_chmod(path, *args, **kwargs)

    def guarded_builtin_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if _WRITE_MODE_CHARS & set(mode):
            refuse(file, "write")
        return real_builtin_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(os, "open", guarded_open)
    monkeypatch.setattr(os, "mkdir", guarded_mkdir)
    monkeypatch.setattr(os, "symlink", guarded_symlink)
    monkeypatch.setattr(os, "rename", guarded_rename)
    monkeypatch.setattr(os, "replace", guarded_replace)
    monkeypatch.setattr(os, "chmod", guarded_chmod)
    monkeypatch.setattr(builtins, "open", guarded_builtin_open)
    monkeypatch.setattr(io, "open", guarded_builtin_open)  # pathlib opens files through io.open
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _config_dir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's own ~/.config/agent/mcp.json must never be read by a test."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config-env") / "config"))


def limit_from(env: Mapping[str, str]) -> int | None:
    """`AGENT_TEST_LIMIT` as a positive int, else None (run everything)."""
    try:
        limit = int(env.get("AGENT_TEST_LIMIT", ""))
    except ValueError:
        return None
    return limit if limit > 0 else None


def spread[T](items: Sequence[T], limit: int) -> list[T]:
    """At most `limit` items, evenly spread over the whole list in collection order (the same pick every run)."""
    if len(items) <= limit:
        return list(items)
    return [items[i * len(items) // limit] for i in range(limit)]


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """A quick run (`AGENT_TEST_LIMIT=200`, `make test-quick`) keeps a fixed, even spread of the collected tests."""
    limit = limit_from(os.environ)
    if limit is None or len(items) <= limit:
        return
    kept = spread(items, limit)
    keep = {id(item) for item in kept}
    config.hook.pytest_deselected(items=[item for item in items if id(item) not in keep])
    items[:] = kept
