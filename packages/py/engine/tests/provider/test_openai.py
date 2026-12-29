"""OpenAIProvider and OpenAICatalog over the real client and a local fake server (R12-R20, AC13, AC17)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from sdk.provider import (
    Done,
    Image,
    Message,
    ProviderError,
    ProviderEvent,
    TextDelta,
    Thinking,
    ToolCall,
    ToolCallEvent,
)

from engine.client.openai import OpenAIClient
from engine.provider.config import ModelOverride, ProviderSpec
from engine.provider.openai import OpenAIProvider
from tests.fixtures.openai_server import Reply, refused_url, serve_openai, sse, status


def _spec(url: str, **kwargs: object) -> ProviderSpec:
    return ProviderSpec("fake", url, **kwargs)  # ty: ignore[invalid-argument-type]


async def test_nfr2_the_key_and_header_values_echoed_in_the_reply_are_redacted_also_across_chunks() -> None:
    # Bug caught: a server echoing the key (split over two deltas) or a resolved header value puts it into the
    # transcript and the session, which the loop never redacts for assistant text, or into a tool call's arguments.
    key, org = "sk-live-0123456789abcdef", "org-secret-42"
    chunks = [
        {"content": "key: sk-live-01234"},
        {"content": "56789abcdef, org "},
        {"content": f"{org}."},
        {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "read", "arguments": json.dumps({"path": key})}}]},
    ]
    body = b"".join(
        b"data: " + json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode() + b"\n\n" for delta in chunks
    ) + b"data: [DONE]\n\n"
    with serve_openai(chat=[Reply(body=body)]) as fake:
        spec = _spec(fake.url, key_env="FAKE_KEY", headers=(("X-Org", "${env:ORG}"),))
        client = OpenAIClient(spec, {"FAKE_KEY": key, "ORG": org})
        events = [e async for e in OpenAIProvider(client, spec, "m1", 4096).stream([Message("user", "hi")], [])]
        await client.aclose()

    text = "".join(e.text for e in events if isinstance(e, TextDelta))
    assert text == "key: [redacted:env:FAKE_KEY], org [redacted:env:ORG]."
    assert all(key[:8] not in e.text for e in events if isinstance(e, TextDelta))
    assert ToolCallEvent(ToolCall("c1", "read", {"path": "[redacted:env:FAKE_KEY]"})) in events


SHAPES = {
    "text": [TextDelta("Hello"), TextDelta(" world"), Done(12, 2)],
    "tool_split": [TextDelta("Let me look."), ToolCallEvent(ToolCall("call_abc", "read", {"path": "a.txt"})), Done(120, 30)],
    "tool_oneshot": [ToolCallEvent(ToolCall("call_1", "glob", {"pattern": "*.py"})), Done(50, 9)],
    "tool_interleaved": [
        ToolCallEvent(ToolCall("call_a", "read", {"path": "b.txt"})),
        ToolCallEvent(ToolCall("call_b", "glob", {"pattern": "*.md"})),
        Done(0, 0),
    ],
    "usage_only_chunk": [TextDelta("ok"), Done(7, 1)],
    "no_usage": [TextDelta("ok"), Done(0, 0)],
    "keepalive": [TextDelta("ok"), Done(3, 1)],
    "reasoning": [Thinking(), TextDelta("Answer"), Done(5, 20)],
    "malformed": [TextDelta("partial"), ProviderError("fake sent an unexpected response", charged=True)],
}


async def test_ac13_each_stream_shape_is_assembled_into_the_same_events() -> None:
    # Bug caught: split or interleaved arguments are not joined by index, reasoning reaches the transcript, a usage
    # chunk with empty `choices` crashes or is missed, or a malformed chunk raises.
    failures = {}
    for name, expected in SHAPES.items():
        with serve_openai(chat=[sse(name)]) as fake:
            spec = _spec(fake.url)
            client = OpenAIClient(spec, {})
            try:
                events = [e async for e in OpenAIProvider(client, spec, "m1", 4096).stream([Message("user", "hi")], [])]
            finally:
                await client.aclose()
        if events != expected:
            failures[name] = events
    assert not failures, failures


async def _body(
    base_url: str, model: str, cache: bool | None, messages: list[Message], effort: str | None = None
) -> dict[str, Any]:
    """The request body a provider configured with `base_url` sends (to the fake server, whatever that URL says)."""
    with serve_openai(chat=[sse("text")]) as fake:
        client = OpenAIClient(_spec(fake.url), {})
        spec = _spec(base_url, models={model: ModelOverride(cache=cache, effort=effort)})
        _ = [e async for e in OpenAIProvider(client, spec, model, 4096).stream(messages, [])]
        await client.aclose()
    return fake.chats()[0]


ROUTER, GATEWAY = "https://openrouter.ai/api/v1", "https://gateway.test/v1"


@pytest.mark.parametrize(
    ("base_url", "model", "cache", "marked"),
    [
        (ROUTER, "anthropic/claude-x", None, True),
        (ROUTER, "~anthropic/claude-x", None, True),
        (ROUTER, "anthropic/claude-x", False, False),
        (ROUTER, "openai/gpt-x", None, False),
        (GATEWAY, "anthropic/claude-x", None, False),
        ("https://openrouter.ai.gateway.test/v1", "anthropic/claude-x", None, False),
        (GATEWAY, "m1", True, True),
    ],
)
async def test_cache_markers_are_sent_only_where_caching_is_on(
    base_url: str, model: str, cache: bool | None, marked: bool
) -> None:
    # Bug caught: a strict server gets the new content shape, a Claude model on OpenRouter gets no marker, or a later
    # system message stays one (some models and servers refuse it), with caching on or off.
    png = Image("png", b"\x89PNG", "a.png")
    messages = [
        Message("system", "rules", cache_end=True),
        Message("user", "look", images=(png,), cache_end=True),
        Message("assistant", "", tool_calls=[ToolCall("c1", "read", {})]),
        Message("tool", "body", tool_call_id="c1", name="read", cache_end=True),
        Message("system", "note"),
    ]

    body = await _body(base_url, model, cache, messages)

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw=="}}
    call = {"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}

    def text(value: str) -> Any:
        return [{"type": "text", "text": value, "cache_control": {"type": "ephemeral"}}] if marked else value

    look = [*text("look"), image] if marked else [{"type": "text", "text": "look"}, image]
    assert body["messages"] == [
        {"role": "system", "content": text("rules")},
        {"role": "user", "content": look},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": text("body")},
        {"role": "user", "content": "note"},
    ]
    assert set(body) == {"model", "messages", "stream", "stream_options"}


@pytest.mark.parametrize(
    ("details", "cached"),
    [({"cached_tokens": 900}, 900), ({"cached_tokens": 5000}, 1000), ({"cached_tokens": -5}, 0), ({"cached_tokens": "9"}, 0), ({"cached_tokens": True}, 0), (7, 0)],
)
async def test_the_cached_part_of_the_prompt_is_reported(details: object, cached: int) -> None:
    # Bug caught: the count is ignored, is bigger than the prompt it is part of, or a wrong type breaks the reply.
    chunk = {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 2, "prompt_tokens_details": details}}
    with serve_openai(chat=[Reply(body=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())]) as fake:
        client = OpenAIClient(_spec(fake.url), {})
        events = [e async for e in OpenAIProvider(client, _spec(fake.url), "m1", 4096).stream([Message("user", "hi")], [])]
        await client.aclose()

    assert events == [Done(1000, 2, cached)]


def _stream(*chunks: object, **kwargs: Any) -> Reply:
    lines = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return Reply(body=lines.encode(), **kwargs)


async def _last(base_url: str, url: str) -> ProviderEvent:
    """The last event of one request to the server at `url` by a provider configured with `base_url`."""
    client = OpenAIClient(_spec(url), {})
    events = [e async for e in OpenAIProvider(client, _spec(base_url), "m1", 4096).stream([Message("user", "hi")], [])]
    await client.aclose()
    return events[-1]


async def test_the_cost_is_read_from_openrouter_only_and_a_bad_one_never_fails_the_reply() -> None:
    # Bug caught: a text, a boolean, NaN, a negative or an absurd cost breaks the turn or enters the total; a BYOK fee
    # passes for the whole price; another provider's `cost` field is taken for dollars; a free call becomes unknown.
    cases: list[tuple[str, dict[str, Any], float | None]] = [
        (ROUTER, {"cost": 0.25}, 0.25),
        (ROUTER, {"cost": 0}, 0.0),
        (ROUTER, {"cost": "0.3"}, None),
        (ROUTER, {"cost": True}, None),
        (ROUTER, {"cost": -1}, None),
        (ROUTER, {"cost": float("nan")}, None),
        (ROUTER, {"cost": 1e300}, None),
        (ROUTER, {"cost": 10**400}, None),
        (ROUTER, {}, None),
        (ROUTER, {"cost": 0.01, "is_byok": True}, None),
        (ROUTER, {"cost": 0.01, "is_byok": False}, 0.01),
        (GATEWAY, {"cost": 0.25}, None),
    ]
    usage = {"prompt_tokens": 10, "completion_tokens": 2}
    with serve_openai(chat=[_stream({"choices": [], "usage": {**usage, **extra}}) for _, extra, _ in cases]) as fake:
        for base_url, extra, cost in cases:
            assert await _last(base_url, fake.url) == Done(10, 2, cost=cost), (base_url, extra)
        client = OpenAIClient(_spec(fake.url), {})
        assert [OpenAIProvider(client, _spec(u), "m1", 1).reports_cost for u in (ROUTER, GATEWAY)] == [True, False]
        await client.aclose()


async def test_a_failure_says_whether_the_request_may_have_been_charged() -> None:
    # Bug caught: a refused request is counted as a call with an unknown cost, or one that broke while the model was
    # answering isn't: also when the error came in the first piece of the reply, or after a keep-alive line only.
    def piece(**delta: object) -> dict[str, Any]:
        return {"choices": [{"index": 0, "delta": delta}]}

    text = piece(content="par")
    error = {"error": {"code": 503, "message": "overloaded"}}
    alive = b": OPENROUTER PROCESSING\n\n"
    cases = {
        "refused by the server": (status(429), False),
        "error instead of a reply": (_stream(error), False),
        "error beside an empty delta": (_stream({**piece(role="assistant", content=""), **error}), False),
        "not a stream": (Reply(body=b"{}"), False),
        "a web page": (Reply(body=b"<html>\n<body>hello</body>\n</html>\n"), False),
        "error beside text": (_stream({**text, **error}), True),
        "error beside reasoning": (_stream({**piece(reasoning="hm"), **error}), True),
        "error beside a tool call": (_stream({**piece(tool_calls=[{"index": 0, "id": "c1"}]), **error}), True),
        "error after a keep-alive": (Reply(body=alive + _stream(error).body), True),
        "ended after a keep-alive": (Reply(body=alive), True),
        "ended after a broken line": (Reply(body=b"data: {\n\n"), True),
        "malformed chunk after text": (_stream(text, {"choices": 5}), True),
        "error after text": (_stream(text, error), True),
        "cut after text": (_stream(text, drop=True), True),
        "cut before the first text": (_stream(drop=True), True),
    }
    with serve_openai(chat=[reply for reply, _ in cases.values()]) as fake:
        for name, (_, charged) in cases.items():
            failure = await _last(ROUTER, fake.url)
            assert isinstance(failure, ProviderError) and failure.charged is charged, (name, failure)
    with refused_url() as url:
        failure = await _last(ROUTER, url)
        assert isinstance(failure, ProviderError) and not failure.charged


async def test_the_effort_is_asked_for_in_the_providers_own_form() -> None:
    # Bug caught: the field has the wrong shape for the server, is sent without the setting (a strict server refuses
    # it), or a refusal of it is swallowed or retried.
    asked: list[tuple[str, str | None, dict[str, Any]]] = [
        (ROUTER, "high", {"reasoning": {"effort": "high"}}),
        (GATEWAY, "high", {"reasoning_effort": "high"}),
        (GATEWAY, "none", {"reasoning_effort": "none"}),
        (ROUTER, None, {}),
        (GATEWAY, None, {}),
    ]
    for base_url, effort, expected in asked:
        body = await _body(base_url, "m1", None, [Message("user", "hi")], effort)
        sent = {k: v for k, v in body.items() if k not in ("model", "messages", "stream", "stream_options")}
        assert sent == expected, (base_url, effort)

    with serve_openai(chat=[status(400, {"error": {"message": "effort xhigh is not supported"}})]) as fake:
        spec = _spec(fake.url, models={"m1": ModelOverride(effort="xhigh")})
        client = OpenAIClient(spec, {})
        events = [e async for e in OpenAIProvider(client, spec, "m1", 4096).stream([Message("user", "hi")], [])]
        await client.aclose()

    [error] = events
    assert isinstance(error, ProviderError) and "effort xhigh is not supported" in error.message and not error.temporary
