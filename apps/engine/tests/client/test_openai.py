"""The OpenAI-compatible HTTP client against a local fake server: SSE, errors, redirects, key secrecy, cancel."""

from __future__ import annotations

import asyncio
import logging
import time

import pytest
from src.client.openai import MODELS_BODY_LIMIT, OpenAIClient, OpenAIError, OpenAIUnreachable
from src.provider.config import ProviderSpec

from tests.fixtures.openai_server import Reply, refused_url, serve_openai, sse, status

KEY = "sk-test-0123456789abcdef"
ENV = {"FAKE_KEY": KEY, "ORG": "org-42"}


def _client(url: str, env: dict[str, str] | None = None, **spec: object) -> OpenAIClient:
    return OpenAIClient(ProviderSpec("fake", url, "FAKE_KEY", **spec), ENV if env is None else env)  # ty: ignore[invalid-argument-type]


async def _chat(client: OpenAIClient) -> list[dict]:
    try:
        return [chunk async for chunk in client.chat({"model": "m1", "messages": []})]
    finally:
        await client.aclose()


async def test_sse_skips_comments_and_other_fields_and_stops_at_done_with_the_key_and_headers_sent() -> None:
    # Bug caught: a `: keep-alive` or `event:` line is parsed as JSON, `data:` without a space is missed, or the
    # bearer key / `${env:NAME}` header does not reach the server.
    with serve_openai(chat=[sse("keepalive")]) as fake:
        chunks = await _chat(_client(fake.url, headers=(("X-Org", "${env:ORG}"),)))

    assert [c["choices"][0]["delta"] for c in chunks] == [{"role": "assistant", "content": "ok"}, {}]
    assert fake.requests[0].path == "/v1/chat/completions"
    assert fake.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert fake.requests[0].headers["x-org"] == "org-42"


@pytest.mark.parametrize(
    ("env", "var"),
    [({}, "FAKE_KEY"), ({"FAKE_KEY": KEY, "ORG": ""}, "ORG")],
)
async def test_an_unset_or_empty_variable_fails_before_any_request(env: dict[str, str], var: str) -> None:
    # Bug caught: the request goes out without a key (or with "Bearer "), an empty `${env:ORG}` sends an empty
    # header, or the error does not name the variable.
    with serve_openai() as fake, pytest.raises(OpenAIError) as info:
        await _chat(_client(fake.url, env=env, headers=(("X-Org", "${env:ORG}"),)))

    assert str(info.value) == f"fake: environment variable {var} is not set"
    assert fake.requests == []


async def test_a_header_httpx_cannot_send_is_an_openai_error_for_chat_and_models() -> None:
    # Bug caught: a header name outside the HTTP token set (a spec built without the settings check) raises
    # UnicodeEncodeError or h11's LocalProtocolError past the client, crashing the launch's model lookup.
    with serve_openai() as fake:
        for name in ("X-Tést", "Bad Name"):
            client = _client(fake.url, headers=((name, "v"),))
            with pytest.raises(OpenAIError):
                await client.models(5.0)
            with pytest.raises(OpenAIError):
                await _chat(client)

    assert fake.requests == []


async def test_a_key_that_is_not_a_valid_header_value_is_named_not_shown() -> None:
    # Bug caught: httpx raises its own error quoting the value, or a newline in the key injects a header.
    with serve_openai() as fake, pytest.raises(OpenAIError) as info:
        await _chat(_client(fake.url, env={"FAKE_KEY": "abc\ndef-secret"}))

    assert str(info.value) == "fake: the value of FAKE_KEY is not valid in an HTTP header"


async def test_ac5_a_401_that_echoes_the_key_names_the_variable_and_never_the_key(caplog: pytest.LogCaptureFixture) -> None:
    # Bug caught: the server's error message is passed on with the key in it, or httpx logs the request at DEBUG.
    caplog.set_level(logging.DEBUG)
    body = {"error": {"message": f"Incorrect API key provided: {KEY}. Get one at example.com"}}
    with serve_openai(chat=[status(401, body)]) as fake, pytest.raises(OpenAIError) as info:
        await _chat(_client(fake.url))

    text = str(info.value)
    assert text.startswith("fake: the API key was refused (check FAKE_KEY): Incorrect API key provided: ")
    assert KEY not in text and KEY not in caplog.text


async def test_a_401_that_echoes_a_resolved_header_value_never_shows_it() -> None:
    # Bug caught: only the key is scrubbed from the server's message, so an `${env:ORG}` header value is shown.
    body = {"error": {"message": "organization org-42 has no access"}}
    with serve_openai(chat=[status(401, body)]) as fake, pytest.raises(OpenAIError) as info:
        await _chat(_client(fake.url, headers=(("X-Org", "${env:ORG}"),)))

    assert "org-42" not in str(info.value)
    assert str(info.value).endswith("organization [redacted] has no access")


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (status(404, {"error": {"message": "no model"}}), "fake: model m1 not found: no model"),
        (status(429, b"slow down"), "fake: rate limited"),
        (status(500, {"error": {"message": "x" * 600}}), f"fake: HTTP 500: {'x' * 500}"),
        (status(400, {"error": {"message": "bad\x1b[31m"}}), "fake: HTTP 400: bad\\x1b[31m"),
    ],
)
async def test_http_errors_name_the_provider_and_status(reply: Reply, expected: str) -> None:
    # Bug caught: a status is reported without its fix, the server's text floods the notice or carries escapes.
    with serve_openai(chat=[reply]) as fake, pytest.raises(OpenAIError) as info:
        await _chat(_client(fake.url))

    assert str(info.value) == expected


async def test_ac14_a_redirect_is_not_followed() -> None:
    # Bug caught: httpx follows the 307 and sends the key to wherever the server pointed.
    with serve_openai() as target, serve_openai() as fake:
        fake.chat.append(status(307, headers=(("location", f"{target.url}/chat/completions"),)))
        with pytest.raises(OpenAIError) as info:
            await _chat(_client(fake.url))

    assert str(info.value) == "fake: HTTP 307 redirect not followed"
    assert target.requests == []


async def test_connection_refused_is_unreachable_with_the_shown_url() -> None:
    # Bug caught: a connect failure is a generic error, so the user is not told the server is down.
    with refused_url() as url, pytest.raises(OpenAIUnreachable) as info:
        await _chat(_client(url))

    assert str(info.value) == f"cannot reach fake at {url}"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (sse("malformed"), "fake sent an unexpected response"),
        (Reply(body=b"<html>not an API</html>", headers=(("content-type", "text/html"),)), "fake sent an unexpected response"),
        (sse("text", drop=True), "connection to fake lost"),
        (
            Reply(
                body=b'data: {"choices":[{"index":0,"delta":{"content":"a"}}]}\n\n'
                b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"error"}],'
                b'"error":{"message":"upstream failed for sk-test-0123456789abcdef"}}\n\n'
                b"data: [DONE]\n\n"
            ),
            "fake: upstream failed for [redacted]",
        ),
    ],
)
async def test_a_bad_stream_ends_in_one_error(reply: Reply, expected: str) -> None:
    # Bug caught: a malformed chunk or a dropped connection raises httpx/JSON errors, a non-SSE body passes as empty,
    # or an `error` chunk that also has `choices` (OpenRouter's mid-stream form) ends as a normal reply.
    with serve_openai(chat=[reply]) as fake, pytest.raises(OpenAIError) as info:
        await _chat(_client(fake.url))

    assert str(info.value) == expected


async def test_models_404_is_an_empty_list_and_a_bad_body_an_error() -> None:
    # Bug caught: a server without `/v1/models` counts as down, or a body without `data` is taken as no models.
    with serve_openai(models=None) as fake:
        client = _client(fake.url)
        assert await client.models(5.0) == []
        fake.models = {"object": "list"}
        with pytest.raises(OpenAIError) as info:
            await client.models(5.0)
        await client.aclose()

    assert str(info.value) == "fake: could not list models (unexpected response)"


async def test_a_models_body_over_the_cap_is_unexpected() -> None:
    # Bug caught: a server that answers `/models` with an endless body is read into memory whole.
    with serve_openai(models={"data": [{"id": "x" * (MODELS_BODY_LIMIT + 1)}]}) as fake:
        client = _client(fake.url)
        with pytest.raises(OpenAIError) as info:
            await client.models(5.0)
        await client.aclose()

    assert str(info.value) == "fake sent an unexpected response"


async def test_cancel_closes_the_response_within_a_second() -> None:
    # Bug caught (NFR6): Esc leaves the HTTP stream open until the server ends it.
    with serve_openai(chat=[sse("no_usage", hang=True)]) as fake:
        client = _client(fake.url)

        async def consume() -> None:
            async for _ in client.chat({"model": "m1", "messages": []}):
                pass

        task = asyncio.create_task(consume())
        for _ in range(100):
            if fake.requests:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.1)
        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        closed = await asyncio.to_thread(fake.disconnected.wait, 1.0)
        await client.aclose()

    assert closed and time.monotonic() - started < 1.0
