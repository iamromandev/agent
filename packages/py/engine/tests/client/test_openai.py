"""The OpenAI-compatible HTTP client against a local fake server: SSE, errors, redirects, key secrecy, cancel."""

from __future__ import annotations

import json
import traceback
from collections.abc import Awaitable, Callable
from typing import Any, Literal

import httpx
import pytest
from sdk.provider import ProviderError

from engine.client.openai import MODELS_BODY_LIMIT, OpenAIClient, OpenAIError, OpenAIUnreachable
from engine.provider.config import ProviderSpec
from engine.provider.keys import SavedKey, Secret
from engine.provider.openai import OpenAIProvider
from engine.retry import stream_with_retries
from tests.fixtures.dropped import dropped_body
from tests.fixtures.openai_server import Reply, refused_url, serve_openai, status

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
        ("proxy", _broken(httpx.ProxyError), lost, False, None),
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
        charged = message == lost and name not in ("pool timeout", "proxy")  # else the server was reached: it may have answered
        if events != [ProviderError(message, temporary, retry_after, charged)]:
            wrong.append((name, events))
    missing = [event async for event in _provider(_answer(200), env={}).stream([], [])]
    assert not wrong
    assert closed == [401, 429, 503]
    assert missing == [ProviderError("fake: environment variable FAKE_KEY is not set")]
    # Short enough for the client to be built, too long once the path of a request is added.
    with pytest.raises(OpenAIError) as unusable:
        await _client("https://a.example/" + "\u00e9" * 10922).models(1)
    assert str(unusable.value) == "fake: the request could not be built (the address can't be used)"


async def test_a_temporary_error_shows_neither_the_key_nor_control_characters() -> None:
    # Bug caught: the text that now also reaches retry notices holds the key or a raw escape sequence.
    provider = _provider(_answer(503, {"error": {"message": f"\x1b[31mbad {KEY}"}}))

    notices: list[str] = []
    events = [event async for event in stream_with_retries(provider, [], [], notices.append)]

    shown = "fake: HTTP 503: \\x1b[31mbad [redacted]"
    assert events == [ProviderError(f"{shown} (after 4 retries)")]
    assert [notice.split("; retrying")[0] for notice in notices] == [shown] * 4


def _saved(url: str, **options: Any) -> tuple[OpenAIClient, SavedKey]:
    key = SavedKey(Secret(KEY))
    return OpenAIClient(ProviderSpec("mine", url, connected=True, saved_key=True), {}, key=key, **options), key


async def _refusal(client: OpenAIClient, path: Literal["/key", "/models"], timeout: float = 5) -> tuple[str, bool] | None:
    """What the check says and whether it is about the key; None when it passes."""
    try:
        await client.check(path, timeout)
    except OpenAIError as error:
        return str(error), error.refused
    return None


async def test_the_check_of_a_key_passes_only_on_a_good_answer() -> None:
    # Bug caught (R7, R12): a server that isn't an API counts as connected, a refused key looks like a passing failure,
    # or the server's echo of the key is shown.
    echo = {"error": {"message": f"bad {KEY}"}}
    models = "/v1/models"
    table: list[tuple[str, Reply, tuple[str, bool] | None]] = [
        (models, status(200, {"data": []}), None),
        ("/v1/key", status(200, {"data": {"label": "x"}}), None),
        (models, status(401, echo), ("mine: the API key was refused (run /connect again): bad [redacted]", True)),
        (models, status(403), ("mine: the API key was refused (run /connect again)", True)),
        (models, status(500, echo), ("mine: HTTP 500: bad [redacted]", False)),
        ("/v1/key", status(404), ("mine: HTTP 404", False)),
        (models, status(200, b"<html>hello"), ("mine: could not list models (unexpected response)", False)),
    ]
    with serve_openai() as fake:
        client, _ = _saved(fake.url)
        for path, reply, expected in table:
            fake.replies = {path: reply}
            assert await _refusal(client, "/key" if path == "/v1/key" else "/models") == expected, path
        fake.replies = {models: status(404)}
        no_list = f"mine: no model list at {fake.url} (does the address end in /v1?)"
        assert await _refusal(client, "/models") == (no_list, False)
        await client.aclose()
    assert {r.headers["authorization"] for r in fake.requests} == {f"Bearer {KEY}"}


async def test_the_check_never_follows_a_redirect_nor_waits_past_its_limit() -> None:
    # Bug caught (NFR2, AC23): the key is sent on to wherever the server points; or a server that never answers (or
    # sends a byte now and then) keeps the dialog waiting.
    with serve_openai() as target, serve_openai(models_hang=True) as fake:
        client, _ = _saved(fake.url)
        fake.replies = {"/v1/key": status(307, b"", (("location", f"{target.url}/key"),))}
        assert await _refusal(client, "/key") == ("mine: HTTP 307 redirect not followed", False)
        assert await _refusal(client, "/models", 0.2) == ("mine did not answer within 0.2 s", False)
        fake.replies = {"/v1/models": Reply(200, b"{", hang=True)}
        assert await _refusal(client, "/models", 0.2) == ("mine did not answer within 0.2 s", False)
        await client.aclose()
    assert target.requests == []


async def test_after_the_key_is_cleared_nothing_is_sent() -> None:
    # Bug caught (R19): a subagent that still holds the client goes on without a key, or with the old one.
    sent: list[httpx.Request] = []
    transport = httpx.MockTransport(lambda request: sent.append(request) or httpx.Response(200, json={"data": []}))
    client, key = _saved("http://fake.test/v1", transport=transport)
    assert client.secret_values() == {"MINE_API_KEY": KEY}
    await client.models(1)
    key.clear()
    keyless = OpenAIClient(ProviderSpec("local", "http://fake.test/v1", connected=True), {}, transport=transport)
    await keyless.models(1)
    keyless.disconnect()
    for gone in (client, keyless):
        assert (await _refusal(gone, "/models")) == (f"{gone.name}: not connected any more (run /connect)", False)
        with pytest.raises(OpenAIError, match="not connected any more"):
            await gone.models(1)
        assert gone.secret_values() == {}
    assert [r.headers.get("authorization") for r in sent] == [f"Bearer {KEY}", None]


@pytest.mark.parametrize("scheme", ["http", "HTTP"])
async def test_a_request_to_this_computer_never_goes_through_a_proxy(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    # Bug caught (R10): the key and the conversation for a local server are sent to the proxy of the user's environment.
    with serve_openai() as local, serve_openai() as proxy:
        for name in ("HTTP_PROXY", "ALL_PROXY"):
            monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
        for name in ("NO_PROXY", "no_proxy", "http_proxy", "all_proxy"):
            monkeypatch.delenv(name, raising=False)
        client, _ = _saved(local.url.replace("http", scheme))
        await client.models(5)
        await client.aclose()
    assert proxy.requests == [] and local.paths() == ["/v1/models"]
    remote, _ = _saved("https://api.example/v1")
    assert remote._http.trust_env  # a hosted provider keeps the user's proxy
    await remote.aclose()


async def test_no_error_shows_the_key_in_the_local_variables_of_its_traceback() -> None:
    # Bug caught (R21, NFR1): the app's crash screen prints local variables, of the errors that led to this one too.
    echo = {"error": {"message": f"bad {KEY}"}}
    entry = ("Authorization", "Bearer ${env:FAKE_KEY}")
    chat = "/v1/chat/completions"
    in_stream = Reply(200, f"data: {json.dumps(echo)}\n\n".encode())
    cut = Reply(200, f'data: {{"x": "{KEY}\n\n'.encode())
    dropped = Reply(200, f'data: {{"x": "{KEY}"}}\n\n'.encode(), drop=True)
    comment = Reply(200, f": {KEY}\n".encode(), drop=True)  # no blank line: it would take the comment's place

    def cannot_write(request: httpx.Request) -> httpx.Response:
        raise httpx.WriteError("broken pipe")  # in the HTTP library's frames the headers are local variables

    with serve_openai() as fake, refused_url() as down:
        table: list[tuple[str, OpenAIClient, dict[str, Reply], Callable[[OpenAIClient], Awaitable[object]]]] = [
            ("refused", _saved(fake.url)[0], {"/v1/key": status(401, echo)}, lambda c: c.check("/key", 5)),
            ("not a list", _saved(fake.url)[0], {"/v1/models": status(200, echo)}, lambda c: c.check("/models", 5)),
            ("not a list either", _saved(fake.url)[0], {"/v1/models": status(200, KEY.encode())}, lambda c: c.models(5)),
            ("too long", _saved(fake.url)[0], {"/v1/models": status(200, KEY.encode() + b" " * MODELS_BODY_LIMIT)}, lambda c: c.models(5)),
            ("slow", _saved(fake.url)[0], {"/v1/key": Reply(200, b"{", hang=True)}, lambda c: c.check("/key", 0.2)),
            ("unreachable", _saved(down)[0], {}, lambda c: c.check("/models", 5)),
            ("write", _saved(fake.url, transport=httpx.MockTransport(cannot_write))[0], {}, lambda c: c.models(5)),
            ("chat refused", _saved(fake.url)[0], {chat: status(500, echo)}, _chat),
            ("chat unreachable", _saved(down)[0], {}, _chat),
            ("in the stream", _saved(fake.url)[0], {chat: in_stream}, _chat),
            ("cut stream", _saved(fake.url)[0], {chat: cut}, _chat),
            ("cut after a piece that repeats the key", _saved(fake.url)[0], {chat: dropped}, _chat),
            ("cut after a comment that repeats the key", _saved(fake.url)[0], {chat: comment}, _chat),
            ("variable missing", _client(fake.url, headers=(entry, ("X-Org", "${env:NOT_SET}"))), {}, _chat),
            ("header", _client(fake.url, {"FAKE_KEY": KEY, "ORG": "a\nb"}, headers=(entry, ("X-Org", "${env:ORG}"))), {}, _chat),
        ]
        shown = []
        for name, client, fake.replies, use in table:
            with pytest.raises(OpenAIError) as info:
                await use(client)
            await client.aclose()
            assert info.value.__context__ is None, name
            told = traceback.TracebackException.from_exception(info.value, capture_locals=True)
            frames = [line for line in told.format() if "test_openai.py" not in line.split("\n")[0]]  # not the test's own
            shown += [(name, line) for line in "".join(frames).splitlines() if KEY in line]
    assert shown == []
