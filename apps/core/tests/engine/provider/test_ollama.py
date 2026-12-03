from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from core.client import OllamaClient
from core.engine.provider.base import (
    Message,
    ToolCall,
    ToolCallEvent,
)
from core.engine.provider.ollama import OllamaProvider

URL = "http://ollama.test"


def _provider(handler, model: str = "foo", num_ctx: int = 4096) -> OllamaProvider:
    client = OllamaClient(URL, transport=httpx.MockTransport(handler))
    return OllamaProvider(client, model, num_ctx)


def _ndjson(*lines: dict[str, Any]) -> bytes:
    return "".join(json.dumps(line) + "\n" for line in lines).encode()


def _serving(body: bytes) -> Callable[[httpx.Request], Any]:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    return handler


async def _events(provider: OllamaProvider, messages: list[Message] | None = None, tools=()) -> list:
    return [e async for e in provider.stream(messages or [Message("user", "hi")], list(tools))]


def _call_line(call: Any) -> dict[str, Any]:
    return {"message": {"role": "assistant", "content": "", "tool_calls": [call]}, "done": False}


DONE_LINE = {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 7, "eval_count": 3}












def _tags(*names: str) -> Callable[[httpx.Request], Any]:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": n} for n in names]})

    return handler














@pytest.mark.parametrize("name", [["a"]])
async def test_non_string_or_empty_tool_name_becomes_an_empty_name(name: Any) -> None:
    body = _ndjson(_call_line({"id": "c1", "function": {"name": name, "arguments": {}}}), DONE_LINE)
    events = await _events(_provider(_serving(body)))
    assert events[0] == ToolCallEvent(ToolCall("c1", "", {}))






class _TrackedStream(httpx.AsyncByteStream):
    def __init__(self, first: bytes, hang: bool = True) -> None:
        self.first = first
        self.hang = hang
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.first
        if self.hang:
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True


def _tracked_provider(stream: _TrackedStream) -> OllamaProvider:
    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=stream)

    return _provider(handler)










def _sent(messages: list[Message]) -> list[dict[str, Any]]:
    from core.engine.provider.ollama import _message_payload

    return [_message_payload(m) for m in messages]






def _tool_run(*, images_on: int = 1) -> list[Message]:
    from core.engine.provider.base import Image

    png = Image("png", b"\x89PNG\r\n\x1a\n", "x.png")
    return [
        Message("user", "go"),
        Message("assistant", "", [ToolCall("c1", "read", {"path": "x.png"}), ToolCall("c2", "read", {"path": "t"})]),
        Message("tool", "image x.png", tool_call_id="c1", name="read", images=(png,) * images_on),
        Message("tool", "text", tool_call_id="c2", name="read"),
        Message("assistant", "done"),
    ]










