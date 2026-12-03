from __future__ import annotations

import json
from collections.abc import Callable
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


@pytest.mark.parametrize("name", [["a"]])
async def test_non_string_or_empty_tool_name_becomes_an_empty_name(name: Any) -> None:
    body = _ndjson(_call_line({"id": "c1", "function": {"name": name, "arguments": {}}}), DONE_LINE)
    events = await _events(_provider(_serving(body)))
    assert events[0] == ToolCallEvent(ToolCall("c1", "", {}))
