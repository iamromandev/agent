"""OpenAIProvider and OpenAICatalog over the real client and a local fake server (R12-R20, AC13, AC17)."""

from __future__ import annotations

import json

import pytest
from sdk.models import CatalogError, ModelInfo
from sdk.provider import Done, Message, ProviderError, TextDelta, ToolCall, ToolCallEvent, ToolSpec
from src.client.openai import OpenAIClient
from src.provider.config import ModelOverride, ProviderSpec
from src.provider.openai import OpenAICatalog, OpenAIProvider

from tests.fixtures.openai_server import FakeOpenAI, Reply, refused_url, serve_openai, sse

READ = ToolSpec("read", "Read a file", {"type": "object", "properties": {"path": {"type": "string"}}})


def _spec(url: str, **kwargs: object) -> ProviderSpec:
    return ProviderSpec("fake", url, **kwargs)  # ty: ignore[invalid-argument-type]


async def _events(fake: FakeOpenAI, messages: list[Message] | None = None, tools=(), model: str = "m1") -> list:
    spec = _spec(fake.url)
    client = OpenAIClient(spec, {})
    try:
        provider = OpenAIProvider(client, spec, model, 4096)
        return [e async for e in provider.stream(messages or [Message("user", "hi")], list(tools))]
    finally:
        await client.aclose()


async def test_r12_r13_the_request_payload() -> None:
    # Bug caught: the window is sent, `tools: []` is sent, tool calls lose their id or carry a dict as arguments,
    # or a tool result is not tied to its call.
    history = [
        Message("system", "be brief"),
        Message("user", "read a.txt"),
        Message("assistant", "", tool_calls=[ToolCall("call_1", "read", {"path": "a.txt"})]),
        Message("tool", "hello", tool_call_id="call_1", name="read"),
    ]
    with serve_openai(chat=[sse("text"), sse("text")]) as fake:
        await _events(fake, history, [READ], model="org/m1")
        await _events(fake)

    with_tools, without = fake.chats()
    assert with_tools == {
        "model": "org/m1",
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "read a.txt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "hello"},
        ],
        "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": READ.parameters}}],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    assert "tools" not in without


@pytest.mark.parametrize(
    ("fixture", "expected"),
    [
        ("text", [TextDelta("Hello"), TextDelta(" world"), Done(12, 2)]),
        ("tool_split", [TextDelta("Let me look."), ToolCallEvent(ToolCall("call_abc", "read", {"path": "a.txt"})), Done(120, 30)]),
        ("tool_oneshot", [ToolCallEvent(ToolCall("call_1", "glob", {"pattern": "*.py"})), Done(50, 9)]),
        (
            "tool_interleaved",
            [
                ToolCallEvent(ToolCall("call_a", "read", {"path": "b.txt"})),
                ToolCallEvent(ToolCall("call_b", "glob", {"pattern": "*.md"})),
                Done(0, 0),
            ],
        ),
        ("usage_only_chunk", [TextDelta("ok"), Done(7, 1)]),
        ("no_usage", [TextDelta("ok"), Done(0, 0)]),
        ("keepalive", [TextDelta("ok"), Done(3, 1)]),
        ("reasoning", [TextDelta("Answer"), Done(5, 20)]),
        ("malformed", [TextDelta("partial"), ProviderError("fake sent an unexpected response")]),
    ],
)
async def test_ac13_each_stream_shape(fixture: str, expected: list) -> None:
    # Bug caught: split or interleaved arguments are not joined by index, reasoning reaches the transcript, a
    # usage chunk with empty `choices` crashes or is missed, or a malformed chunk raises.
    with serve_openai(chat=[sse(fixture)]) as fake:
        assert await _events(fake) == expected


async def test_ac13_a_dropped_connection_is_one_error_after_what_came() -> None:
    # Bug caught: a drop mid-stream raises out of `stream`, or ends as a normal `Done`.
    with serve_openai(chat=[sse("text", drop=True)]) as fake:
        events = await _events(fake)

    assert events[-1] == ProviderError("connection to fake lost")
    assert [e for e in events if isinstance(e, (Done, ProviderError))] == [events[-1]]


async def test_a_stream_that_closes_without_done_ends_normally() -> None:
    # Bug caught: a server that closes the stream cleanly without `data: [DONE]` (some local servers) is an error,
    # or its usage chunk is lost.
    body = sse("text").body.replace(b"data: [DONE]\n", b"")
    with serve_openai(chat=[Reply(body=body)]) as fake:
        assert await _events(fake) == [TextDelta("Hello"), TextDelta(" world"), Done(12, 2)]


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


async def test_a_call_without_id_gets_one_and_bad_arguments_are_invalid() -> None:
    # Bug caught: a missing id is sent back as "" (the follow-up is refused), or non-object arguments crash.
    body = (
        b'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"function":{"name":"read","arguments":"[1]"}}]}}]}\n\n'
        b"data: [DONE]\n\n"
    )
    with serve_openai(chat=[Reply(body=body)]) as fake:
        events = await _events(fake)

    call = events[0].call
    assert call.id.startswith("call_") and len(call.id) == 13
    assert call.arguments == {"__invalid__": "[1]"}


@pytest.mark.parametrize(
    ("models", "model", "overrides", "expected"),
    [
        ({"data": [{"id": "m1"}]}, "m1", {}, None),
        (None, "zzz", {}, None),  # no /models route: ready
        ({"data": [{"id": "m1"}]}, "zzz", {"zzz": ModelOverride(context=8)}, None),
        ({"data": [{"id": "m1"}]}, "zzz", {}, "fake: model zzz is not listed by {url}"),
    ],
)
async def test_ac17_check(models: object, model: str, overrides: dict, expected: str | None) -> None:
    # Bug caught: a typo'd model id passes the check and fails on the first prompt, or a server with no list is down.
    with serve_openai(models=models) as fake:
        spec = _spec(fake.url, models=overrides)
        client = OpenAIClient(spec, {})
        result = await OpenAIProvider(client, spec, model, 4096).check()
        await client.aclose()

    assert result == (expected.format(url=fake.url) if expected else None)


async def test_check_names_an_unreachable_provider_and_an_unset_key() -> None:
    # Bug caught: the check passes while the server is down, or the key error is lost.
    with refused_url() as url:
        spec = _spec(url)
        client = OpenAIClient(spec, {})
        assert await OpenAIProvider(client, spec, "m1", 4096).check() == f"cannot reach fake at {url}"
        await client.aclose()
        keyed = _spec(url, key_env="FAKE_KEY")
        client = OpenAIClient(keyed, {})
        assert await OpenAIProvider(client, keyed, "m1", 4096).check() == "fake: environment variable FAKE_KEY is not set"
        await client.aclose()


async def test_pinned_runs_another_model_on_the_same_client_and_window() -> None:
    # Bug caught: pinning changes the parent's model, or the child loses the parent's window.
    with serve_openai(chat=[sse("text")]) as fake:
        spec = _spec(fake.url)
        client = OpenAIClient(spec, {})
        parent = OpenAIProvider(client, spec, "m1", 4096)
        child = parent.pinned("m2")
        _ = [e async for e in child.stream([Message("user", "hi")], [])]
        await client.aclose()

    assert (parent.model, child.model, child.context_window) == ("m1", "m2", 4096)
    assert fake.chats()[0]["model"] == "m2"


async def test_r19_r20_catalog_lists_with_overrides_and_reads_window_and_vision() -> None:
    # Bug caught: an override-only model is not offered, a listed one is offered twice, the override does not win,
    # or a model is reported as having vision while the provider drops every image (Phase 3 sends them).
    models = {
        "data": [
            {"id": "m1", "context_length": 32768},
            {"id": "m2", "context_window": 1000},
            {"id": "m3", "max_model_len": 2048, "architecture": {"input_modalities": ["text", "image"]}},
            {"id": "m4"},
        ]
    }
    overrides = {"m2": ModelOverride(context=8000, vision=True), "extra": ModelOverride()}
    with serve_openai(models=models) as fake:
        client = OpenAIClient(_spec(fake.url, models=overrides), {})
        catalog = OpenAICatalog(client)
        listed = await catalog.list()
        lengths = [await catalog.context_length(n) for n in ("m1", "m2", "m3", "m4", "extra")]
        caps = [await catalog.capabilities(n) for n in ("m1", "m2", "m3")]
        await client.aclose()

    assert listed == [
        ModelInfo("m1", context_length=32768),
        ModelInfo("m2", context_length=8000),
        ModelInfo("m3", context_length=2048),
        ModelInfo("m4"),
        ModelInfo("extra"),
    ]
    assert lengths == [32768, 8000, 2048, None, None]
    assert caps == [(), (), ()]  # images are not sent until Phase 3, so no model counts as having vision yet


async def test_catalog_reuses_a_recent_listing_but_never_a_failed_one() -> None:
    # Bug caught: every lookup downloads `/models` again, or a failed download is kept and the next lookup fails too.
    with serve_openai(models="not a listing") as fake:
        client = OpenAIClient(_spec(fake.url), {})
        catalog = OpenAICatalog(client)
        try:
            with pytest.raises(CatalogError):
                await catalog.context_length("m1")
            fake.models = {"data": [{"id": "m1", "context_length": 5}]}
            first = await catalog.context_length("m1")
            again = await catalog.list()
        finally:
            await client.aclose()
    assert first == 5 and again == [ModelInfo("m1", context_length=5)]
    assert fake.paths().count("/v1/models") == 2


async def test_catalog_failures_are_catalog_errors() -> None:
    # Bug caught: a provider that is down raises an httpx or OpenAIError past the catalog contract.
    with refused_url() as url:
        client = OpenAIClient(_spec(url), {})
        with pytest.raises(CatalogError) as info:
            await OpenAICatalog(client).list()
        await client.aclose()

    assert str(info.value) == f"cannot reach fake at {url}"
