"""OpenAIProvider and OpenAICatalog over the real client and a local fake server (R12-R20, AC13, AC17)."""

from __future__ import annotations

import json

from sdk.provider import Done, Message, ProviderError, TextDelta, ToolCall, ToolCallEvent

from engine.client.openai import OpenAIClient
from engine.provider.config import ProviderSpec
from engine.provider.openai import OpenAIProvider
from tests.fixtures.openai_server import Reply, serve_openai, sse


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
    "reasoning": [TextDelta("Answer"), Done(5, 20)],
    "malformed": [TextDelta("partial"), ProviderError("fake sent an unexpected response")],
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
