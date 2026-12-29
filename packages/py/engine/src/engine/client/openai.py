"""Async client for OpenAI-compatible Chat Completions servers. Part of the only package that talks HTTP.

The key is read from the agent's own environment (or, for a provider of `/connect`, from its `SavedKey`) at each request
and lives only in the request's headers: every error text names the provider and the variable, never the value (the
server's own message is scrubbed of the key and of resolved header values before it is shown). Redirects are never
followed.

A crash screen prints the local variables of every frame of a traceback, also of the errors that led to it. So an error
is raised where no variable holds a key (or the server's answer, which may repeat it), and outside the `except` that saw
its cause: the HTTP library's own frames hold the headers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import AsyncGenerator, Mapping
from typing import Any, Literal

import httpx
from sdk.text import escape

from engine.client.failures import RETRY_STATUSES, parse_retry_after
from engine.provider.config import HEADER_NAME, ProviderSpec
from engine.provider.keys import SavedKey, Secret, key_label

# A request's headers carry the key: the HTTP library logs requests at DEBUG/INFO, and `agent serve` writes INFO to
# its log. Warnings only (as for remote MCP).
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
_LOST_ERRORS = (httpx.NetworkError, httpx.RemoteProtocolError)  # an established connection dropped
_NEVER_SENT = (httpx.PoolTimeout, httpx.ProxyError)  # no connection to the server was made
_RETRY_CODES = frozenset(str(status) for status in RETRY_STATUSES)
_CONTENT = ("content", "reasoning", "reasoning_content", "reasoning_details", "tool_calls")  # of a reply's `delta`
_QUOTA_USED_UP = "insufficient_quota"
_TEMPLATE = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)\}")
ERROR_BODY_LIMIT = 64 * 1024  # bytes of an error response read for its message
MODELS_BODY_LIMIT = 4 * 1024 * 1024  # bytes of a `/models` answer: past it the answer is unexpected
MESSAGE_SHOWN = 500  # characters of the server's own error message
SCRUBBED = "[redacted]"


class OpenAIError(Exception):
    """Talking to a provider failed. The message is meant for the user: escaped, and never holds the key."""

    def __init__(
        self,
        message: str,
        *,
        temporary: bool = False,
        retry_after: float | None = None,
        refused: bool = False,
        lost: bool = False,
    ) -> None:
        super().__init__(message)
        self.refused = refused  # the server didn't accept the key (401 or 403)
        self.temporary = temporary  # the same request may work in a moment
        self.retry_after = retry_after
        self.lost = lost  # it broke after the connection was made or the reply began: the server may have done the work


class OpenAIUnreachable(OpenAIError):
    """The provider could not be connected to at all."""


def _header_safe(value: str) -> bool:
    return all(" " <= char <= "~" or char == "\t" for char in value)


def _has_content(choices: object) -> bool:
    """Whether a chunk's `choices` hold a piece of the reply: text, reasoning or a tool call."""
    if not isinstance(choices, list):
        return False
    deltas = [choice.get("delta") for choice in choices if isinstance(choice, dict)]
    return any(isinstance(delta, dict) and any(delta.get(name) for name in _CONTENT) for delta in deltas)


def address_problem(url: str) -> str | None:
    """Why httpx can't send a request to the base URL `url`, or None. Never quotes it. Nothing is sent."""
    try:
        httpx.AsyncClient(base_url=url, trust_env=False, transport=httpx.AsyncBaseTransport()).build_request("GET", "/models")
    except (httpx.InvalidURL, ValueError):
        return "the HTTP client can't use this address"
    return None


class OpenAIClient:
    def __init__(
        self,
        spec: ProviderSpec,
        env: Mapping[str, str],
        *,
        key: SavedKey | None = None,
        timeout: httpx.Timeout | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self._key = key  # a provider of `/connect` with a saved key: used instead of a variable
        self._disconnected = False
        self._env = env  # the agent's own process environment: never the workspace `.env`
        http = self._connect(timeout or httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0), transport)
        if http is None:
            raise OpenAIError(f"{self.name}: the HTTP client can't use its address or this computer's proxy settings")
        self._http = http

    def _connect(self, timeout: httpx.Timeout, transport: httpx.AsyncBaseTransport | None) -> httpx.AsyncClient | None:
        """The HTTP client, or None when httpx refuses to build it. An `http` address is this computer (`check_url`): it
        is reached directly, so no proxy gets the key and the conversation."""
        try:
            return httpx.AsyncClient(
                base_url=self.spec.base_url,
                follow_redirects=False,
                timeout=timeout,
                transport=transport,
                trust_env=httpx.URL(self.spec.base_url).scheme != "http",
            )
        except (httpx.InvalidURL, ValueError, ImportError):  # ImportError: a SOCKS proxy without its package
            return None

    def secret_values(self) -> dict[str, str]:
        """`{variable: value}` of the key's and the headers' variables as set now, and of a saved key (for scrubbing the
        reply). Never shown."""
        values = {var: value for var in self.spec.env_names() if (value := self._env.get(var, ""))}
        if self._key is not None and (key := self._key.get()):
            values[key_label(self.name)] = key
        return values

    def disconnect(self) -> None:
        """No request is sent from now on, also for a subagent that still holds this client: the saved key is cleared."""
        self._disconnected = True
        if self._key is not None:
            self._key.clear()

    def _headers(self) -> tuple[dict[str, str], list[Secret]] | str:
        """The request headers and the secret values in them (for scrubbing), or what is wrong, naming the variable: not
        raised here, where the values are local variables."""
        headers: dict[str, str] = {}
        secrets: list[Secret] = []
        saved = self._key.get() if self._key is not None else ""
        if self._disconnected or (self.spec.saved_key and not saved):
            return "not connected any more (run /connect)"
        if saved:
            headers["Authorization"] = f"Bearer {saved}"
            secrets.append(Secret(saved))
        elif self.spec.key_env:
            key = self._env.get(self.spec.key_env, "")
            if not key:
                return f"environment variable {escape(self.spec.key_env)} is not set"
            if not _header_safe(key):
                return f"the value of {escape(self.spec.key_env)} is not valid in an HTTP header"
            headers["Authorization"] = f"Bearer {key}"
            secrets.append(Secret(key))
        for name, template in self.spec.headers:
            if not HEADER_NAME.fullmatch(name):  # the settings check refuses it; a spec built otherwise may not
                return f'header "{escape(name)}" is not a valid header name'
            for var in _TEMPLATE.findall(template):
                if not self._env.get(var, ""):  # empty counts as unset: an empty credential header is never sent
                    return f"environment variable {escape(var)} is not set"
                secrets.append(Secret(self._env[var]))
            value = _TEMPLATE.sub(lambda match: self._env[match.group(1)], template)
            if not _header_safe(value):
                return f'header "{escape(name)}": the value from the environment is not valid in an HTTP header'
            headers[name] = value
        return headers, secrets

    @staticmethod
    def _scrub(text: str, secrets: list[Secret]) -> str:
        for secret in sorted((secret.reveal() for secret in secrets), key=len, reverse=True):
            if secret:
                text = text.replace(secret, SCRUBBED)
        return text

    @staticmethod
    def _error_object(body: bytes) -> dict[str, Any]:
        """The body's `error` object; {} when there is none."""
        try:
            data = json.loads(body)
        except ValueError:
            return {}
        error = data.get("error") if isinstance(data, dict) else None
        return error if isinstance(error, dict) else {}

    def _server_message(self, body: bytes, secrets: list[Secret]) -> str:
        """The server's `error.message` (or `error` when it is a string), scrubbed, cut and escaped; "" when none."""
        try:
            data = json.loads(body)
        except ValueError:
            return ""
        error = data.get("error") if isinstance(data, dict) else None
        message = error.get("message") if isinstance(error, dict) else error
        if not isinstance(message, str) or not message.strip():
            return ""
        return escape(self._scrub(self._scrub(message.strip(), secrets)[:MESSAGE_SHOWN], secrets))

    def _status_error(
        self, status: int, body: bytes, secrets: list[Secret], model: str | None, retry_after: str | None = None
    ) -> OpenAIError:
        if 300 <= status < 400:
            return OpenAIError(f"{self.name}: HTTP {status} redirect not followed")
        if status in (401, 403):
            if self.spec.key_env:
                check = f"check {escape(self.spec.key_env)}"
            else:
                check = "run /connect again" if self.spec.connected else "set apiKeyEnv"
            text = f"{self.name}: the API key was refused ({check})"
        elif status == 404 and model is not None:
            text = f"{self.name}: model {escape(model)} not found"
        elif status == 429:
            text = f"{self.name}: rate limited"
        else:
            text = f"{self.name}: HTTP {status}"
        message = self._server_message(body, secrets)
        error = self._error_object(body)
        used_up = status == 429 and _QUOTA_USED_UP in (error.get("code"), error.get("type"))
        return OpenAIError(
            f"{text}: {message}" if message else text,
            temporary=status in RETRY_STATUSES and not used_up,
            retry_after=parse_retry_after(retry_after),
            refused=status in (401, 403),
        )

    def _unreachable(self) -> OpenAIUnreachable:
        return OpenAIUnreachable(f"cannot reach {self.name} at {self.spec.shown_url()}", temporary=True)

    def _unexpected(self, *, lost: bool = False) -> OpenAIError:
        return OpenAIError(f"{self.name} sent an unexpected response", lost=lost)

    @staticmethod
    async def _read_capped(response: httpx.Response, limit: int = ERROR_BODY_LIMIT) -> bytes:
        """At most `limit` bytes of the body; the rest is never read."""
        body = b""
        async for part in response.aiter_bytes():
            body += part
            if len(body) >= limit:
                return body[:limit]
        return body

    def _request(self, method: str, path: str, **options: Any) -> tuple[httpx.Request, list[Secret]]:
        """The request with its headers, and the secret values in them. Raises `OpenAIError` when a header has no value or
        one that HTTP doesn't allow; it never quotes the value."""
        built = self._built(method, path, options)
        if isinstance(built, str):
            raise OpenAIError(f"{self.name}: {built}")
        return built

    def _built(self, method: str, path: str, options: dict[str, Any]) -> tuple[httpx.Request, list[Secret]] | str:
        resolved = self._headers()
        if isinstance(resolved, str):
            return resolved
        headers, secrets = resolved
        try:
            return self._http.build_request(method, path, headers=headers, **options), secrets
        except httpx.InvalidURL:
            return "the request could not be built (the address can't be used)"
        except ValueError:
            return "the request could not be built (a header is not valid in HTTP)"

    def _stream_error(self, chunk: dict[str, Any], data: str, secrets: list[Secret]) -> OpenAIError | None:
        """The error a chunk reports: an `error` field (also beside `choices`, OpenRouter's mid-stream form) or a
        choice that finished with `"error"`; None for an ordinary chunk."""
        choices = chunk.get("choices")
        failed = isinstance(choices, list) and any(
            isinstance(choice, dict) and choice.get("finish_reason") == "error" for choice in choices
        )
        if chunk.get("error") is None and not failed:
            return None
        message = self._server_message(data.encode(), secrets)
        error = self._error_object(data.encode())
        code = error.get("code")
        temporary = isinstance(code, (int, str)) and str(code) in _RETRY_CODES and error.get("type") != _QUOTA_USED_UP
        return OpenAIError(
            f"{self.name}: {message}" if message else f"{self.name}: the server reported an error",
            temporary=temporary,
            lost=_has_content(choices),
        )

    async def _failed(self, response: httpx.Response, secrets: list[Secret], model: str | None = None) -> OpenAIError:
        """The error of an answer that is not a success."""
        body = b""
        with contextlib.suppress(httpx.HTTPError):  # the status is known: only the message is lost
            body = await self._read_capped(response)
        return self._status_error(response.status_code, body, secrets, model, response.headers.get("Retry-After"))

    def _chunk(self, line: str, secrets: list[Secret]) -> dict[str, Any] | OpenAIError | None:
        """The object of one line of the stream, or the error it reports; None for `[DONE]`."""
        data = line[5:].strip()
        if data == "[DONE]":
            return None
        try:
            chunk = json.loads(data)
        except ValueError:
            return self._unexpected(lost=True)
        if not isinstance(chunk, dict):
            return self._unexpected(lost=True)
        return self._stream_error(chunk, data, secrets) or chunk

    async def chat(self, payload: dict[str, Any]) -> AsyncGenerator[dict[str, Any]]:
        """One streaming `POST /chat/completions`: the parsed `data:` objects, up to `[DONE]` (or the end of a
        stream that had data). Raises `OpenAIError` with a user-facing text."""
        model = payload.get("model")
        seen = False
        alive = False  # a `:` comment came: the server is at work on the reply
        request, secrets = self._request("POST", "/chat/completions", json=payload)
        failure: OpenAIError | None = None
        try:
            response = await self._http.send(request, stream=True)
            try:
                if not response.is_success:
                    raise await self._failed(response, secrets, model if isinstance(model, str) else None)
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        alive = alive or line.startswith(":")
                        line = ""  # it may repeat the key
                        continue  # blank lines, `: keep-alive` comments, `event:`/`id:` fields
                    chunk = self._chunk(line, secrets)
                    line = ""  # so may this one
                    if chunk is None:
                        return
                    if isinstance(chunk, OpenAIError):
                        chunk.lost = chunk.lost or alive or seen
                        raise chunk
                    seen = True
                    yield chunk
                    chunk = None  # it may repeat the key, and a broken stream raises below
            finally:
                await response.aclose()  # also on Esc: the connection closes at once
        except _CONNECT_ERRORS:
            failure = self._unreachable()
        except httpx.HTTPError as error:
            failure = OpenAIError(
                f"connection to {self.name} lost",
                temporary=isinstance(error, _LOST_ERRORS),
                lost=not isinstance(error, _NEVER_SENT),
            )
        if failure is None and not seen:
            failure = self._unexpected(lost=alive)  # a 200 that was not a stream at all, or ended before the reply
        if failure is not None:
            raise failure

    async def _get(self, path: str, timeout: float) -> bytes | None:
        """The body of one GET, at most `MODELS_BODY_LIMIT` bytes (more is unexpected, and never read whole); None for a
        404."""
        request, secrets = self._request("GET", path, timeout=timeout)
        failure: OpenAIError
        try:
            response = await self._http.send(request, stream=True)
            try:
                if response.status_code == 404:
                    return None
                if not response.is_success:
                    raise await self._failed(response, secrets)
                body = await self._read_capped(response, MODELS_BODY_LIMIT + 1)
            finally:
                await response.aclose()
            if len(body) <= MODELS_BODY_LIMIT:
                return body
            del body
            failure = self._unexpected()
        except _CONNECT_ERRORS:
            failure = self._unreachable()
        except httpx.TimeoutException:
            failure = self._too_slow(timeout)
        except httpx.HTTPError:
            failure = OpenAIError(f"connection to {self.name} lost")
        raise failure

    def _too_slow(self, timeout: float) -> OpenAIError:
        return OpenAIError(f"{self.name} did not answer within {timeout:g} s")

    @staticmethod
    def _listed(body: bytes) -> list[dict[str, Any]] | None:
        """The `data` entries of a model list; None when it isn't one."""
        try:
            entries = json.loads(body)["data"]
        except (ValueError, KeyError, TypeError):
            return None
        if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("id"), str) for e in entries):
            return None
        return entries

    async def _models(self, timeout: float) -> list[dict[str, Any]] | None:
        """The entries of `GET /models`; None when the server has no such route."""
        body = await self._get("/models", timeout)
        if body is None:
            return None
        entries = self._listed(body)
        del body  # it may repeat the key
        if entries is None:
            raise OpenAIError(f"{self.name}: could not list models (unexpected response)")
        return entries

    async def models(self, timeout: float) -> list[dict[str, Any]]:
        """The `data` entries of `GET /models` (each a dict with a string `id`); [] when the server has no such route."""
        return await self._models(timeout) or []

    async def check(self, path: Literal["/key", "/models"], timeout: float) -> None:
        """Does the server accept the key? One GET that costs nothing, answered whole within `timeout` seconds. Raises
        `OpenAIError` (`refused`: it is the key)."""
        late = found = False
        try:
            async with asyncio.timeout(timeout):
                found = await (self._models(timeout) if path == "/models" else self._get(path, timeout)) is not None
        except TimeoutError:
            late = True
        if late:
            raise self._too_slow(timeout)
        if not found and path == "/models":
            raise OpenAIError(f"{self.name}: no model list at {self.spec.shown_url()} (does the address end in /v1?)")
        if not found:
            raise OpenAIError(f"{self.name}: HTTP 404")

    async def aclose(self) -> None:
        await self._http.aclose()
