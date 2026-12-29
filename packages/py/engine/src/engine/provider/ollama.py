"""Ollama implementation of the provider contract."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
from collections.abc import AsyncGenerator, Sequence
from typing import Any
from uuid import uuid4

from sdk.provider import Done, Message, ProviderError, ProviderEvent, TextDelta, ToolCall, ToolCallEvent, ToolSpec
from sdk.text import escape

from engine.client.ollama import OllamaClient, OllamaError, OllamaUnreachable
from engine.provider.common import arguments, count, tool_images_note

# Whether images on a `tool` message stay on its payload. Tried on Ollama 0.40.16 with qwen2.5vl:7b: a `tool`
# message with `images` is refused (400 "Failed to tokenize prompt"), while the same image in a user message right
# after the tool results was read correctly (2 of 2 runs). So images from tool results go in a synthetic user
# message after the run of tool messages; retry the inline form on a newer Ollama before flipping this.
TOOL_IMAGES_INLINE = False


def _message_payload(message: Message) -> dict[str, Any]:
    if message.role == "tool":
        payload: dict[str, Any] = {"role": "tool", "content": message.content}
        if message.name is not None:
            payload["tool_name"] = message.name
    else:
        payload = {"role": message.role, "content": message.content}
        if message.role == "assistant" and message.tool_calls:
            payload["tool_calls"] = [
                {"function": {"name": call.name, "arguments": call.arguments}} for call in message.tool_calls
            ]
    if message.images:  # only when there are some: a request without images is as it always was
        payload["images"] = [base64.b64encode(image.data).decode("ascii") for image in message.images]
    return payload


def _messages_payload(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """The wire messages. Unless `TOOL_IMAGES_INLINE`, tool images move to one user message after each run of tools."""
    if TOOL_IMAGES_INLINE:
        return [_message_payload(m) for m in messages]
    out: list[dict[str, Any]] = []
    pending: list[Any] = []
    for message in messages:
        if pending and message.role != "tool":
            out.append(_tool_images_payload(pending))
            pending = []
        if message.role == "tool" and message.images:
            pending.extend(message.images)
            message = dataclasses.replace(message, images=())
        out.append(_message_payload(message))
    if pending:
        out.append(_tool_images_payload(pending))
    return out


def _tool_images_payload(images: Sequence[Any]) -> dict[str, Any]:
    return {
        "role": "user",
        "content": tool_images_note(images),
        "images": [base64.b64encode(image.data).decode("ascii") for image in images],
    }


def _tool_payload(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }


def _tool_call(raw: dict[str, Any]) -> ToolCall:
    function = raw.get("function")
    if not isinstance(function, dict):
        function = {}
    call_id = raw.get("id")
    name = function.get("name")
    return ToolCall(
        id=call_id if isinstance(call_id, str) and call_id else f"call_{uuid4().hex[:8]}",
        name=name if isinstance(name, str) else "",
        arguments=arguments(function.get("arguments")),
    )


class OllamaProvider:
    notes_stay = False  # a small local model needs the list beside the question in every request
    reports_cost = False

    def __init__(self, client: OllamaClient, model: str, num_ctx: int) -> None:
        self._client = client
        self.model = model
        self.context_window = num_ctx

    def pinned(self, model: str, window: int | None = None) -> OllamaProvider:
        """A provider for `model` on the same client with `window` (None: the current one); this one is unchanged."""
        return OllamaProvider(self._client, model, self.context_window if window is None else window)

    def switch(self, model: str, context_window: int) -> None:
        """Use `model` with `context_window` from the next request on."""
        self.model = model
        self.context_window = context_window

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        payload = {
            "model": self.model,
            "messages": _messages_payload(messages),
            "tools": [_tool_payload(t) for t in tools],
            "stream": True,
            "options": {"num_ctx": self.context_window},
        }
        try:
            async with contextlib.aclosing(self._client.chat(payload)) as chunks:
                async for chunk in chunks:
                    message = chunk.get("message")
                    if not isinstance(message, dict):
                        message = {}
                    content = message.get("content")
                    if content and isinstance(content, str):
                        yield TextDelta(content)
                    for raw in message.get("tool_calls") or []:
                        if isinstance(raw, dict):
                            yield ToolCallEvent(_tool_call(raw))
                    if chunk.get("done"):
                        yield Done(count(chunk.get("prompt_eval_count")), count(chunk.get("eval_count")))
                        return
        except OllamaError as error:
            yield ProviderError(escape(str(error)), error.temporary, error.retry_after)
        except (KeyError, TypeError, ValueError, AttributeError):
            yield ProviderError("Ollama sent an unexpected response")

    async def check(self) -> str | None:
        try:
            names = await self._client.models()
        except OllamaUnreachable:
            return f"Cannot reach Ollama at {self._client.base_url} — start it with `ollama serve`"
        except OllamaError as error:
            return str(error)
        tagged = ":" in self.model.rsplit("/", 1)[-1]
        wanted = self.model if tagged else f"{self.model}:latest"
        if self.model in names or wanted in names:
            return None
        return f"Model {self.model} is not pulled — run `ollama pull {self.model}`"
