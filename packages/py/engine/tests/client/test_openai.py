"""The OpenAI-compatible HTTP client against a local fake server: SSE, errors, redirects, key secrecy, cancel."""

from __future__ import annotations

import json
from collections.abc import Callable

import httpx
import pytest
from sdk.provider import ProviderError

from engine.client.openai import OpenAIClient, OpenAIUnreachable
from engine.provider.config import ProviderSpec
from engine.provider.openai import OpenAIProvider
from engine.retry import stream_with_retries
from tests.fixtures.dropped import dropped_body
from tests.fixtures.openai_server import refused_url

KEY = "sk-test-0123456789abcdef"
ENV = {"FAKE_KEY": KEY, "ORG": "org-42"}


def _client(url: str, env: dict[str, str] | None = None, **spec: object) -> OpenAIClient:
    return OpenAIClient(ProviderSpec("fake", url, "FAKE_KEY", **spec), ENV if env is None else env)  # ty: ignore[invalid-argument-type]


async def _chat(client: OpenAIClient) -> list[dict]:
    try:
        return [chunk async for chunk in client.chat({"model": "m1", "messages": []})]
    finally:
        await client.aclose()


async def test_connection_refused_is_unreachable_with_the_shown_url() -> None:
    # Bug caught: a connect failure is a generic error, so the user is not told the server is down.
    with refused_url() as url, pytest.raises(OpenAIUnreachable) as info:
        await _chat(_client(url))

    assert str(info.value) == f"cannot reach fake at {url}"


def _provider(handler: Callable[[httpx.Request], httpx.Response], env: dict[str, str] | None = None) -> OpenAIProvider:
    spec = ProviderSpec("fake", "http://fake.test/v1", "FAKE_KEY")
    client = OpenAIClient(spec, ENV if env is None else env, transport=httpx.MockTransport(handler))
    return OpenAIProvider(client, spec, "m1", 1000)


def _answer(status: int, body: object = None, headers: dict[str, str] | None = None) -> Callable[..., httpx.Response]:
    return lambda request: httpx.Response(status, json=body or {}, headers=headers)


def _broken(kind: type[httpx.HTTPError]) -> Callable[..., httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        raise kind("boom")

    return handler


def _in_stream(error: dict[str, object]) -> Callable[..., httpx.Response]:
    return lambda request: httpx.Response(200, text=f"data: {json.dumps({'error': error})}\n\n")


async def test_only_temporary_failures_are_marked_for_a_retry() -> None:
    # Bug caught: a failure a retry can't fix is retried (a bad key, a used-up quota, a read timeout), or a passing
    # one is not; or a failure's text changes.
    lost, unreachable = "connection to fake lost", "cannot reach fake at http://fake.test/v1"
    quota = {"error": {"message": "no credit", "code": "insufficient_quota"}}
    closed: list[int] = []
    wait = {"Retry-After": "5"}
    table: list[tuple[str, Callable[..., httpx.Response], str, bool, float | None]] = [
        *((str(s), _answer(s), f"fake: HTTP {s}", True, None) for s in (408, 500, 502, 503, 504, 529)),
        ("429", _answer(429), "fake: rate limited", True, None),
        ("retry-after", _answer(429, headers={"Retry-After": "5"}), "fake: rate limited", True, 5.0),
        ("quota code", _answer(429, quota), "fake: rate limited: no credit", False, None),
        ("quota type", _answer(429, {"error": {"type": "insufficient_quota"}}), "fake: rate limited", False, None),
        ("400", _answer(400), "fake: HTTP 400", False, None),
        ("401", _answer(401), "fake: the API key was refused (check FAKE_KEY)", False, None),
        ("403", _answer(403), "fake: the API key was refused (check FAKE_KEY)", False, None),
        ("404", _answer(404), "fake: model m1 not found", False, None),
        ("redirect", _answer(302), "fake: HTTP 302 redirect not followed", False, None),
        ("unexpected", _answer(200), "fake sent an unexpected response", False, None),
        ("connect", _broken(httpx.ConnectError), unreachable, True, None),
        ("connect timeout", _broken(httpx.ConnectTimeout), unreachable, True, None),
        ("read error", _broken(httpx.ReadError), lost, True, None),
        ("write error", _broken(httpx.WriteError), lost, True, None),
        ("disconnected", _broken(httpx.RemoteProtocolError), lost, True, None),
        ("read timeout", _broken(httpx.ReadTimeout), lost, False, None),
        ("write timeout", _broken(httpx.WriteTimeout), lost, False, None),
        ("pool timeout", _broken(httpx.PoolTimeout), lost, False, None),
        ("decoding", _broken(httpx.DecodingError), lost, False, None),
        ("stream 502", _in_stream({"code": 502, "message": "bad"}), "fake: bad", True, None),
        ('stream "529"', _in_stream({"code": "529", "message": "busy"}), "fake: busy", True, None),
        ("stream 400", _in_stream({"code": 400, "message": "bad"}), "fake: bad", False, None),
        ("stream no code", _in_stream({"message": "bad"}), "fake: bad", False, None),
        ("stream list code", _in_stream({"code": [502], "message": "bad"}), "fake: bad", False, None),
        (
            "stream quota",
            _in_stream({"code": 429, "type": "insufficient_quota", "message": "no credit"}),
            "fake: no credit",
            False,
            None,
        ),
        ("401 dropped", dropped_body(401, closed), "fake: the API key was refused (check FAKE_KEY)", False, None),
        ("429 dropped", dropped_body(429, closed, wait), "fake: rate limited", True, 5.0),
        ("503 timed out", dropped_body(503, closed, kind=httpx.ReadTimeout), "fake: HTTP 503", True, None),
    ]
    wrong = []
    for name, handler, message, temporary, retry_after in table:
        events = [event async for event in _provider(handler).stream([], [])]
        if events != [ProviderError(message, temporary, retry_after)]:
            wrong.append((name, events))
    missing = [event async for event in _provider(_answer(200), env={}).stream([], [])]
    assert not wrong
    assert closed == [401, 429, 503]
    assert missing == [ProviderError("fake: environment variable FAKE_KEY is not set")]


async def test_a_temporary_error_shows_neither_the_key_nor_control_characters() -> None:
    # Bug caught: the text that now also reaches retry notices holds the key or a raw escape sequence.
    provider = _provider(_answer(503, {"error": {"message": f"\x1b[31mbad {KEY}"}}))

    notices: list[str] = []
    events = [event async for event in stream_with_retries(provider, [], [], notices.append)]

    shown = "fake: HTTP 503: \\x1b[31mbad [redacted]"
    assert events == [ProviderError(f"{shown} (after 4 retries)")]
    assert [notice.split("; retrying")[0] for notice in notices] == [shown] * 4
