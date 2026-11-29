"""OAuth for remote MCP servers, UI-free: the token store and the one-shot loopback callback.

The SDK does the protocol (discovery, client registration, PKCE, refresh); this module only keeps what it gets in a
0600 file under the data folder and receives the browser's redirect on `127.0.0.1`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from types import TracebackType
from typing import Any, Self
from urllib.parse import parse_qs, urlsplit

try:
    import fcntl
except ImportError:  # no flock: writes are still atomic, just not serialised
    fcntl = None  # type: ignore[assignment]

from mcp.client.auth.oauth2 import TokenStorage
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from core.engine.mcp.config import normalise_url
from core.engine.mcp.contract import McpError
from core.engine.mcp.trust import trust_store_path
from core.engine.text import escape

STORE_NAME = "mcp-oauth.json"


def oauth_store_path(env: Mapping[str, str] = os.environ) -> Path | None:
    """`$XDG_DATA_HOME/agent/mcp-oauth.json`, else `~/.local/share/agent/mcp-oauth.json` (like the trust stores: only
    the process environment decides). None only when there is no home folder to derive it from."""
    try:
        return trust_store_path(env, STORE_NAME)
    except RuntimeError:
        return None


class OAuthStore:
    """`{normalised url: {"tokens": ..., "client_info": ...}}` in one 0600 file, written atomically. A file that is a
    symlink or lies inside the workspace is refused (reads are empty, writes raise OSError); a corrupt one reads as
    empty. Each of these is one warning in `warnings`."""

    def __init__(
        self,
        path: Path | None,
        workspace: Path,
        own_write: Callable[[Sequence[Path]], AbstractContextManager[None]] = lambda paths: nullcontext(),
    ) -> None:
        self.path = path
        self._workspace = workspace
        self._own_write = own_write  # entered around a write, so the config watch does not take it for a child's
        self.warnings: list[str] = []

    def _warn(self, text: str) -> None:
        if text not in self.warnings:
            self.warnings.append(text)

    def _refusal(self) -> str | None:
        if self.path is None:
            return "no data folder for the MCP OAuth store"
        if self.path.is_symlink():
            return f"the MCP OAuth store {self.path} is a symlink"
        if self.path.resolve().is_relative_to(self._workspace.resolve()):
            return f"the MCP OAuth store {self.path} is inside the workspace"
        return None

    def _read(self) -> dict[str, dict[str, Any]]:
        if (reason := self._refusal()) is not None:
            self._warn(f"mcp: {reason}; no stored logins are used")
            return {}
        assert self.path is not None
        try:
            data = json.loads(self.path.read_bytes().decode("utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            self._warn(f"mcp: the MCP OAuth store {self.path} cannot be read; it is treated as empty")
            return {}
        if not isinstance(data, dict) or not all(isinstance(v, dict) for v in data.values()):
            self._warn(f"mcp: the MCP OAuth store {self.path} is not valid; it is treated as empty")
            return {}
        return data

    def _write(self, data: dict[str, dict[str, Any]]) -> None:
        if (reason := self._refusal()) is not None:
            raise OSError(reason)
        assert self.path is not None
        with self._own_write([self.path]):
            self._write_file(self.path, data)

    @staticmethod
    def _write_file(path: Path, data: dict[str, dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".tmp")  # mode 0600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    @contextlib.contextmanager
    def _locked(self) -> Generator[None]:
        """An exclusive `flock` on `<store>.lock` around a read-modify-write, so another agent instance (or thread)
        refreshing its tokens cannot lose this one's update. Without a usable store path or `flock`, no lock."""
        if self._refusal() is not None or fcntl is None:
            yield
            return
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path.with_name(self.path.name + ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)  # releases the lock

    def update(self, change: Callable[[dict[str, dict[str, Any]]], None]) -> None:
        """Read the store, let `change` edit it, write it back: all under the lock (OSError on failure)."""
        with self._locked():
            data = self._read()
            change(data)
            self._write(data)

    def _get(self, url: str, key: str) -> Any:
        return self._read().get(normalise_url(url), {}).get(key)

    def _set(self, url: str, key: str, value: Any) -> None:
        self.update(lambda data: data.setdefault(normalise_url(url), {}).__setitem__(key, value))

    def for_url(self, url: str) -> TokenStorage:
        return _UrlStorage(self, url)

    def has_tokens(self, url: str) -> bool:
        return self._get(url, "tokens") is not None

    def expiry(self, url: str) -> float | None:
        """When the stored access token expires (epoch seconds), if the server said."""
        value = self._get(url, "expires_at")
        return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None

    def urls(self) -> list[str]:
        return list(self._read())

    def forget(self, url: str) -> None:
        """Delete this server's tokens and client info. Nothing is written when there are none (OSError on failure)."""
        with self._locked():
            data = self._read()
            if data.pop(normalise_url(url), None) is not None:
                self._write(data)


class _UrlStorage:
    """The SDK's `TokenStorage` for one server."""

    def __init__(self, store: OAuthStore, url: str) -> None:
        self._store = store
        self._url = url

    async def get_tokens(self) -> OAuthToken | None:
        raw = self._store._get(self._url, "tokens")
        return _load(OAuthToken, raw)

    async def set_tokens(self, tokens: OAuthToken) -> None:
        def change(data: dict[str, dict[str, Any]]) -> None:
            entry = data.setdefault(normalise_url(self._url), {})
            entry["tokens"] = tokens.model_dump(mode="json", exclude_none=True)
            entry["expires_at"] = time.time() + tokens.expires_in if tokens.expires_in else None

        self._store.update(change)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        return _load(OAuthClientInformationFull, self._store._get(self._url, "client_info"))

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        self._store._set(self._url, "client_info", client_info.model_dump(mode="json", exclude_none=True))


def _load[T](model: type[T], raw: Any) -> T | None:
    if raw is None:
        return None
    try:
        return model(**raw)
    except (TypeError, ValueError):
        return None


_PAGE = b"<!doctype html><title>agent</title><p>Login finished. You can close this tab."
_FAILED = b"<!doctype html><title>agent</title><p>Login failed. You can close this tab and look at the agent."
_BAD = b"bad request"
_NOT_FOUND = b"not found"
_TOO_LONG = b"request line too long"
LINE_LIMIT = 8192  # bytes of the request line read; more is a 414 and the request does not count
ERROR_SHOWN = 100


class Callback:
    """One loopback request: binds `127.0.0.1` on a random port and serves one `GET /callback` that carries the `state`
    the login expects and a `code` (or `error`). Anything else (another path, no or another state, a line over
    `LINE_LIMIT`) is answered 404, 400 or 414, does not count and the listener stays open until the wait ends. The
    listener is closed as soon as the one good request was read, so a second one is refused by the OS."""

    def __init__(self) -> None:
        self._server: asyncio.Server | None = None
        self._result: asyncio.Future[str] | None = None
        self._state: str | None = None
        self.redirect_uri = ""

    async def __aenter__(self) -> Self:
        self._result = asyncio.get_running_loop().create_future()
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0, limit=LINE_LIMIT)
        port = self._server.sockets[0].getsockname()[1]
        self.redirect_uri = f"http://127.0.0.1:{port}/callback"
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self._close()

    async def _close(self) -> None:
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), 1)
            self._server = None

    def expect(self, state: str) -> None:
        """The `state` the one good request must carry. Set before the browser opens: until then nothing matches."""
        self._state = state

    def _accept(self, query: dict[str, str]) -> tuple[str, bytes] | None:
        """The status and page for a request with a matching state, after recording its outcome; None for no match."""
        if self._state is None or query.get("state") != self._state or not ("code" in query or "error" in query):
            return None
        assert self._result is not None
        if "error" in query:
            if not self._result.done():
                self._result.set_exception(McpError(f"the server refused the login: {escape(query['error'])[:ERROR_SHOWN]}"))
                self._result.exception()  # retrieved: a login that ended meanwhile must not warn about it
            page = _FAILED
        else:
            if not self._result.done():
                self._result.set_result(query["code"])
            page = _PAGE
        if self._server is not None:
            self._server.close()  # no second callback
        return "200 OK", page

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        status, body = "404 Not Found", _NOT_FOUND
        try:
            try:
                line = await asyncio.wait_for(reader.readline(), 5)
            except ValueError:  # over LINE_LIMIT
                status, body = "414 URI Too Long", _TOO_LONG
            else:
                parts = line.decode("latin-1").split()
                if len(parts) >= 2 and parts[0] == "GET":
                    url = urlsplit(parts[1])
                    if url.path == "/callback":
                        query = {k: v[0] for k, v in parse_qs(url.query).items()}
                        accepted = self._accept(query)
                        status, body = accepted if accepted is not None else ("400 Bad Request", _BAD)
            head = f"HTTP/1.1 {status}\r\nContent-Type: text/html\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n"
            writer.write(head.encode() + body)
            await writer.drain()
        except (TimeoutError, OSError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    async def wait(self, state: str, timeout: float) -> tuple[str, str]:
        """The `(code, state)` of the one good callback. Raises TimeoutError, or McpError when the server answered with
        an error. A request with another state never gets here."""
        assert self._result is not None
        self._state = state
        code = await asyncio.wait_for(asyncio.shield(self._result), timeout)
        return code, state
