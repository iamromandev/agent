"""Async client for OpenAI-compatible Chat Completions servers. Part of the only package that talks HTTP.

The key is read from the agent's own environment at each request and lives only in the request's headers: every
error text names the provider and the variable, never the value (the server's own message is scrubbed of the key
and of resolved header values before it is shown). Redirects are never followed."""

from __future__ import annotations

import contextlib
import json
import logging
import re
from collections.abc import AsyncGenerator, Mapping
from typing import Any

import httpx
from sdk.text import escape

from engine.client.failures import RETRY_STATUSES, parse_retry_after
from engine.provider.config import HEADER_NAME, ProviderSpec

# A request's headers carry the key: the HTTP library logs requests at DEBUG/INFO, and `agent serve` writes INFO to
# its log. Warnings only (as for remote MCP).
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
_LOST_ERRORS = (httpx.NetworkError, httpx.RemoteProtocolError)  # an established connection dropped
_RETRY_CODES = frozenset(str(status) for status in RETRY_STATUSES)
_QUOTA_USED_UP = "insufficient_quota"
_TEMPLATE = re.compile(r"\$\{env:([A-Za-z_][A-Za-z0-9_]*)\}")
ERROR_BODY_LIMIT = 64 * 1024  # bytes of an error response read for its message
MODELS_BODY_LIMIT = 4 * 1024 * 1024  # bytes of a `/models` answer: past it the answer is unexpected
MESSAGE_SHOWN = 500  # characters of the server's own error message
SCRUBBED = "[redacted]"


class OpenAIError(Exception):
    """Talking to a provider failed. The message is meant for the user: escaped, and never holds the key."""

    def __init__(self, message: str, *, temporary: bool = False, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.temporary = temporary  # the same request may work in a moment
        self.retry_after = retry_after


class OpenAIUnreachable(OpenAIError):
    """The provider could not be connected to at all."""


def _header_safe(value: str) -> bool:
    return all(" " <= char <= "~" or char == "\t" for char in value)


class OpenAIClient:
    def __init__(
        self,
        spec: ProviderSpec,
        env: Mapping[str, str],
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self._env = env  # the agent's own process environment: never the workspace `.env`
        self._http = httpx.AsyncClient(
            base_url=spec.base_url,
            follow_redirects=False,
            timeout=timeout or httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0),
            transport=transport,
        )

    def secret_values(self) -> dict[str, str]:
        """`{variable: value}` of the key's and the headers' variables as set now (for scrubbing the reply). Never shown."""
        return {var: value for var in self.spec.env_names() if (value := self._env.get(var, ""))}

    def _headers(self) -> tuple[dict[str, str], list[str]]:
        """The request headers and the secret values in them (for scrubbing). Raises `OpenAIError` naming the variable."""
        headers: dict[str, str] = {}
        secrets: list[str] = []
        if self.spec.key_env:
            key = self._env.get(self.spec.key_env, "")
            if not key:
                raise OpenAIError(f"{self.name}: environment variable {escape(self.spec.key_env)} is not set")
            if not _header_safe(key):
                raise OpenAIError(f"{self.name}: the value of {escape(self.spec.key_env)} is not valid in an HTTP header")
            headers["Authorization"] = f"Bearer {key}"
            secrets.append(key)
        for name, template in self.spec.headers:
            if not HEADER_NAME.fullmatch(name):  # the settings check refuses it; a spec built otherwise may not
                raise OpenAIError(f'{self.name}: header "{escape(name)}" is not a valid header name')

            def fill(match: re.Match[str]) -> str:
                var = match.group(1)
                value = self._env.get(var, "")
                if not value:  # empty counts as unset: an empty credential header is never sent
                    raise OpenAIError(f"{self.name}: environment variable {escape(var)} is not set")
                secrets.append(value)
                return value

            value = _TEMPLATE.sub(fill, template)
            if not _header_safe(value):
                raise OpenAIError(
                    f'{self.name}: header "{escape(name)}": the value from the environment is not valid in an HTTP header'
                )
            headers[name] = value
        return headers, secrets

    @staticmethod
    def _scrub(text: str, secrets: list[str]) -> str:
        for secret in sorted(secrets, key=len, reverse=True):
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

    def _server_message(self, body: bytes, secrets: list[str]) -> str:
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
        self, status: int, body: bytes, secrets: list[str], model: str | None, retry_after: str | None = None
    ) -> OpenAIError:
        if 300 <= status < 400:
            return OpenAIError(f"{self.name}: HTTP {status} redirect not followed")
        if status in (401, 403):
            check = f"check {escape(self.spec.key_env)}" if self.spec.key_env else "set apiKeyEnv"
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
        )

    def _unreachable(self) -> OpenAIUnreachable:
        return OpenAIUnreachable(f"cannot reach {self.name} at {self.spec.shown_url()}", temporary=True)

    def _unexpected(self) -> OpenAIError:
        return OpenAIError(f"{self.name} sent an unexpected response")

    @staticmethod
    async def _read_capped(response: httpx.Response, limit: int = ERROR_BODY_LIMIT) -> bytes:
        """At most `limit` bytes of the body; the rest is never read."""
        body = b""
        async for part in response.aiter_bytes():
            body += part
            if len(body) >= limit:
                return body[:limit]
        return body

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Request:
        """The request, or `OpenAIError` when httpx cannot encode it (a header name or value outside what HTTP
        allows). The error never quotes the value."""
        try:
            return self._http.build_request(method, path, **kwargs)
        except (UnicodeError, ValueError) as error:
            raise OpenAIError(f"{self.name}: the request could not be built (a header is not valid in HTTP)") from error

    def _stream_error(self, chunk: dict[str, Any], data: str, secrets: list[str]) -> OpenAIError | None:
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
            f"{self.name}: {message}" if message else f"{self.name}: the server reported an error", temporary=temporary
        )

    async def chat(self, payload: dict[str, Any]) -> AsyncGenerator[dict[str, Any]]:
        """One streaming `POST /chat/completions`: the parsed `data:` objects, up to `[DONE]` (or the end of a
        stream that had data). Raises `OpenAIError` with a user-facing text."""
        headers, secrets = self._headers()
        model = payload.get("model")
        seen = False
        request = self._request("POST", "/chat/completions", json=payload, headers=headers)
        try:
            response = await self._http.send(request, stream=True)
            try:
                if not response.is_success:
                    body = b""
                    with contextlib.suppress(httpx.HTTPError):  # the status is known: only the message is lost
                        body = await self._read_capped(response)
                    raise self._status_error(
                        response.status_code,
                        body,
                        secrets,
                        model if isinstance(model, str) else None,
                        response.headers.get("Retry-After"),
                    )
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # blank lines, `: keep-alive` comments, `event:`/`id:` fields
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except ValueError as error:
                        raise self._unexpected() from error
                    if not isinstance(chunk, dict):
                        raise self._unexpected()
                    if (error := self._stream_error(chunk, data, secrets)) is not None:
                        raise error
                    seen = True
                    yield chunk
            finally:
                await response.aclose()  # also on Esc: the connection closes at once
        except _CONNECT_ERRORS as error:
            raise self._unreachable() from error
        except httpx.HTTPError as error:
            raise OpenAIError(f"connection to {self.name} lost", temporary=isinstance(error, _LOST_ERRORS)) from error
        if not seen:
            raise self._unexpected()  # a 200 that was not a stream at all

    async def models(self, timeout: float) -> list[dict[str, Any]]:
        """The `data` entries of `GET /models` (each a dict with a string `id`); [] when the server has no such route.
        An answer over `MODELS_BODY_LIMIT` is unexpected (never read whole)."""
        headers, secrets = self._headers()
        request = self._request("GET", "/models", headers=headers, timeout=timeout)
        try:
            response = await self._http.send(request, stream=True)
            try:
                if response.status_code == 404:
                    return []
                if not response.is_success:
                    raise self._status_error(response.status_code, await self._read_capped(response), secrets, None)
                body = await self._read_capped(response, MODELS_BODY_LIMIT + 1)
            finally:
                await response.aclose()
        except _CONNECT_ERRORS as error:
            raise self._unreachable() from error
        except httpx.TimeoutException as error:
            raise OpenAIError(f"{self.name} did not answer within {timeout:g} s") from error
        except httpx.HTTPError as error:
            raise OpenAIError(f"connection to {self.name} lost") from error
        if len(body) > MODELS_BODY_LIMIT:
            raise self._unexpected()
        try:
            entries = json.loads(body)["data"]
            if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("id"), str) for e in entries):
                raise TypeError("entries")
            return list(entries)
        except (ValueError, KeyError, TypeError) as error:
            raise OpenAIError(f"{self.name}: could not list models (unexpected response)") from error

    async def aclose(self) -> None:
        await self._http.aclose()
