"""OpenAI Chat Completions implementation of the provider contract (LM Studio, llama.cpp, vLLM, OpenRouter, ...)."""

from __future__ import annotations

import asyncio
import base64
import builtins
import contextlib
import hashlib
import json
import time
from collections.abc import AsyncGenerator, Callable, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

from sdk.guardrails.env import MIN_SECRET_LENGTH
from sdk.models import SHOW_TIMEOUT, CatalogError, ModelInfo
from sdk.provider import (
    Done,
    Image,
    Message,
    ProviderError,
    ProviderEvent,
    Reasoning,
    TextDelta,
    Thinking,
    ToolCall,
    ToolCallEvent,
    ToolSpec,
)
from sdk.text import escape

from engine.client.openai import OpenAIClient, OpenAIError
from engine.provider.common import arguments, count, tool_images_note
from engine.provider.config import ProviderSpec
from engine.provider.effort import ListedEfforts, listed_efforts
from engine.usage import usable_cost

DETAILS = "reasoning_details"  # OpenRouter's structured reasoning: a list of pieces, some of them signed
TEXT_REASONING = ("reasoning_content", "reasoning")  # plain text, under either name
LENGTH_FIELDS = ("context_length", "context_window", "max_model_len")  # OpenRouter, some gateways, vLLM
LISTING_KEPT_FOR = 30.0  # seconds a `/models` answer is reused by the catalog's lookups


def _image_part(image: Image) -> dict[str, Any]:
    data = base64.b64encode(image.data).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{image.format};base64,{data}"}}


def _with_images(text: str, images: Sequence[Image]) -> str | list[dict[str, Any]]:
    """Plain string content without images; a text part and one `image_url` part each with them."""
    if not images:
        return text
    return [{"type": "text", "text": text}, *(_image_part(image) for image in images)]


def is_openrouter(spec: ProviderSpec) -> bool:
    return urlsplit(spec.base_url).hostname == "openrouter.ai"


def is_claude(model: str) -> bool:
    """A Claude model by its OpenRouter id (`~` leads the alias ids)."""
    return model.removeprefix("~").startswith("anthropic/")


def _messages_payload(
    messages: Sequence[Message], tools: list[dict[str, Any]], cache: bool, model: str, source: str
) -> tuple[list[dict[str, Any]], str]:
    """The wire messages and the digest of what they ask (model, tools, messages). Tool images move to one user message after each run of tool messages (the same text and
    placement as Ollama's: servers refuse images on a `tool` message).

    A `system` message after the first is sent as `user`: some models and servers refuse one there, and moving it into
    the system prompt would break the prefix. With `cache`, a marked message's text is a part with `cache_control`.

    An assistant message gets its reasoning back when the same `source` wrote it and it is plain text, or when all that
    is sent before it is still what it answered (a signed piece is refused otherwise)."""
    out: list[dict[str, Any]] = []
    pending: list[Image] = []
    digest = hashlib.sha256(json.dumps([model, tools]).encode())

    def add(payload: dict[str, Any]) -> None:
        out.append(payload)
        digest.update(json.dumps(_unmarked(payload)).encode())

    for message in messages:
        if pending and message.role != "tool":
            add({"role": "user", "content": _with_images(tool_images_note(pending), pending)})
            pending = []
        if message.role == "tool":
            pending.extend(message.images)
        payload = _message_payload(message)
        if message.role == "system" and out:
            payload["role"] = "user"
        if cache and message.cache_end and message.content:
            _mark(payload)
        reasoning = message.reasoning
        if (
            reasoning is not None
            and message.role == "assistant"
            and reasoning.source == source
            and (isinstance(reasoning.value, str) or reasoning.prefix == digest.hexdigest())
        ):
            payload[reasoning.field] = reasoning.value
        add(payload)
    if pending:
        add({"role": "user", "content": _with_images(tool_images_note(pending), pending)})
    return out, digest.hexdigest()


def _unmarked(payload: dict[str, Any]) -> dict[str, Any]:
    """The message as the digest sees it: without cache markers, which move between requests (a marked text is one
    text part, the same one unmarked a string)."""
    content = payload["content"]
    if not isinstance(content, list):
        return payload
    parts = [{key: value for key, value in part.items() if key != "cache_control"} for part in content]
    return {**payload, "content": parts[0]["text"] if len(parts) == 1 and parts[0]["type"] == "text" else parts}


def _mark(payload: dict[str, Any]) -> None:
    """Put the cache marker on the payload's text, as a content part; image parts stay after it."""
    content = payload["content"]
    parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
    payload["content"] = [{**parts[0], "cache_control": {"type": "ephemeral"}}, *parts[1:]]


def _message_payload(message: Message) -> dict[str, Any]:
    """One wire message; a tool message never carries images (see `_messages_payload`)."""
    if message.role == "tool":
        return {"role": "tool", "tool_call_id": message.tool_call_id or "", "content": message.content}
    payload: dict[str, Any] = {"role": message.role, "content": _with_images(message.content, message.images)}
    if message.role == "assistant" and message.tool_calls:
        payload["content"] = message.content or None  # OpenAI: no content beside tool calls is null, not ""
        payload["tool_calls"] = [
            {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)}}
            for call in message.tool_calls
        ]
    return payload


def _tool_payload(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": tool.parameters},
    }


@dataclass
class _Partial:
    """A tool call being assembled from deltas: id and name from the first fragment that has them."""

    id: str = ""
    name: str = ""
    args: str = ""

    def add(self, raw: dict[str, Any]) -> None:
        if not self.id and isinstance(call_id := raw.get("id"), str):
            self.id = call_id
        function = raw.get("function")
        if not isinstance(function, dict):
            return
        if not self.name and isinstance(name := function.get("name"), str):
            self.name = name
        fragment = function.get("arguments")
        if isinstance(fragment, str):
            self.args += fragment
        elif isinstance(fragment, dict):  # a server that sends the object itself
            self.args += json.dumps(fragment)

    def call(self, scrub: Callable[[str], str]) -> ToolCall:
        return ToolCall(self.id or f"call_{uuid4().hex[:8]}", scrub(self.name), arguments(scrub(self.args)))


class _Scrubber:
    """Replaces the provider's own secrets (the key and resolved header values of at least `MIN_SECRET_LENGTH`
    characters) in reply text with `[redacted:env:<NAME>]`. The loop never redacts assistant text, so a server that
    echoes the key would otherwise put it into the transcript and the session. Streamed text is held back only while
    its end could be the start of a secret, so a secret split between two deltas is still caught."""

    def __init__(self, secrets: dict[str, str]) -> None:
        values = {value: name for name, value in secrets.items() if len(value) >= MIN_SECRET_LENGTH}
        self._secrets = sorted(values.items(), key=lambda item: len(item[0]), reverse=True)
        self._held = ""

    def scrub(self, text: str) -> str:
        for value, name in self._secrets:
            text = text.replace(value, f"[redacted:env:{name}]")
        return text

    def _partial(self, text: str) -> int:
        """How many trailing characters of `text` are the start of a secret."""
        longest = 0
        for value, _ in self._secrets:
            for size in range(min(len(value) - 1, len(text)), longest, -1):
                if text.endswith(value[:size]):
                    longest = size
                    break
        return longest

    def feed(self, text: str) -> str:
        """The text that can be shown now; the rest waits for the next delta or `flush`."""
        buffer = self.scrub(self._held + text)
        keep = self._partial(buffer)
        self._held = buffer[len(buffer) - keep :]
        return buffer[: len(buffer) - keep]

    def flush(self) -> str:
        """The held text at the end of a reply: a partial secret there is not a secret."""
        held, self._held = self._held, ""
        return held


class _Thoughts:
    """The reasoning of one attempt, collected from its deltas as sent (never scrubbed: a changed piece is invalid)."""

    def __init__(self) -> None:
        self._details: list[Any] = []
        self._field = ""  # the first text field seen
        self._text: list[str] = []

    def add(self, delta: dict[str, Any]) -> bool:
        """Whether the delta held any."""
        details = delta.get(DETAILS)
        if isinstance(details, list) and details:
            self._details.extend(details)
            return True
        for name in TEXT_REASONING:
            if isinstance(text := delta.get(name), str) and text:
                self._field = self._field or name
                self._text.append(text)
                return True
        return False

    def whole(self) -> tuple[str, Any] | None:
        """`(field, value)`: the details when there are any, else the text. None when there is nothing, or it can't be
        sent as UTF-8 (a lone surrogate would fail every later request)."""
        try:
            if self._details:
                json.dumps(self._details, ensure_ascii=False).encode()  # only checked: a changed piece is invalid
                return DETAILS, self._details
            # joins a surrogate pair that was split between two deltas into its character
            text = "".join(self._text).encode("utf-16", "surrogatepass").decode("utf-16")
        except UnicodeError:
            return None
        return (self._field, text) if text else None


def _cached(usage: dict[str, Any], prompt: int) -> int:
    """The cached part of the prompt, at most all of it; 0 when the server sent none or something else."""
    details = usage.get("prompt_tokens_details")
    value = details.get("cached_tokens") if isinstance(details, dict) else None
    if not isinstance(value, int) or isinstance(value, bool):
        return 0
    return max(min(value, prompt), 0)


def _index(raw: dict[str, Any]) -> int:
    index = raw.get("index", 0)
    return index if isinstance(index, int) and not isinstance(index, bool) else 0


class OpenAIProvider:

    notes_stay = True  # the server's prompt cache covers a request that extends the last one

    def __init__(self, client: OpenAIClient, spec: ProviderSpec, model: str, window: int) -> None:
        self._client = client
        self.spec = spec
        self.model = model  # the id on the wire, without the provider prefix
        self.context_window = window  # never sent: the server decides its own context
        self._efforts: dict[str, str] = {}  # what `/effort` chose, by wire id; shared with every `pinned` copy

    def pinned(self, model: str, window: int | None = None) -> OpenAIProvider:
        """A provider for `model` on the same client with `window` (None: the current one); this one is unchanged."""
        copy = OpenAIProvider(self._client, self.spec, model, self.context_window if window is None else window)
        copy._efforts = self._efforts
        return copy

    def switch(self, model: str, context_window: int) -> None:
        self.model = model
        self.context_window = context_window

    def effort(self) -> tuple[str | None, str | None]:
        """The current model's effort: what `/effort` chose and what the settings say."""
        override = self.spec.models.get(self.model)
        return self._efforts.get(self.model), override.effort if override is not None else None

    def choose_effort(self, level: str | None) -> None:
        """Send `level` with every later request to the current model, instead of the settings' (None: that one again)."""
        if level is None:
            self._efforts.pop(self.model, None)
        else:
            self._efforts[self.model] = level

    @property
    def reports_cost(self) -> bool:
        return is_openrouter(self.spec)

    def _cost(self, usage: dict[str, Any]) -> float | None:
        """What the reply cost. With the user's own provider key (BYOK) the amount is only OpenRouter's fee: unknown."""
        if not self.reports_cost or usage.get("is_byok") is True:
            return None
        return usable_cost(usage.get("cost"))

    def _caches(self, model: str) -> bool:
        """Whether requests carry cache markers: the model's `cache` setting, else only Claude on OpenRouter."""
        override = self.spec.models.get(model)
        if override is not None and override.cache is not None:
            return override.cache
        return is_openrouter(self.spec) and is_claude(model)

    def _returns(self, model: str, field: str) -> bool:
        """Whether `model`'s reasoning in `field` is sent back: its `reasoning` setting, else only OpenRouter's details."""
        override = self.spec.models.get(model)
        if override is not None and override.reasoning is not None:
            return override.reasoning
        return field == DETAILS and is_openrouter(self.spec)

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        model = self.model  # a switch may land while the reply streams
        source = f"{self.spec.name}/{model}"
        specs = [_tool_payload(t) for t in tools]
        wire, prefix = _messages_payload(messages, specs, self._caches(model), model, source)
        payload: dict[str, Any] = {"model": model, "messages": wire}
        if specs:
            payload["tools"] = specs
        chosen, configured = self.effort()
        if (effort := chosen or configured) is not None:
            if is_openrouter(self.spec):
                payload["reasoning"] = {"effort": effort}
            else:
                payload["reasoning_effort"] = effort
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
        calls: dict[int, _Partial] = {}
        usage: dict[str, Any] = {}
        scrubber = _Scrubber(self._client.secret_values())
        thoughts = _Thoughts()
        thinking = texted = began = False
        try:
            async with contextlib.aclosing(self._client.chat(payload)) as chunks:
                async for chunk in chunks:
                    began = True
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") if isinstance(choice, dict) else None
                        if not isinstance(delta, dict):
                            continue
                        if thoughts.add(delta) and not (thinking or texted):
                            thinking = True
                            yield Thinking()
                        content = delta.get("content")
                        if content and isinstance(content, str):
                            texted = True
                            if shown := scrubber.feed(content):
                                yield TextDelta(shown)
                        for raw in delta.get("tool_calls") or []:
                            if isinstance(raw, dict):
                                calls.setdefault(_index(raw), _Partial()).add(raw)
        except OpenAIError as error:
            yield ProviderError(str(error), error.temporary, error.retry_after, began or error.lost)
            return
        except (KeyError, TypeError, ValueError, AttributeError):
            yield ProviderError(f"{self.spec.name} sent an unexpected response", charged=began)
            return
        if tail := scrubber.flush():
            yield TextDelta(tail)
        for index in sorted(calls):
            yield ToolCallEvent(calls[index].call(scrubber.scrub))
        reasoning = None
        if (whole := thoughts.whole()) is not None and self._returns(model, whole[0]):
            reasoning = Reasoning(*whole, source, prefix)
        prompt = count(usage.get("prompt_tokens"))
        yield Done(prompt, count(usage.get("completion_tokens")), _cached(usage, prompt), reasoning, self._cost(usage))

    async def check(self) -> str | None:
        """None when the provider answers `/models` (a 404 counts as ready) and lists the model (or lists none);
        else what is wrong, naming the provider."""
        try:
            entries = await self._client.models(SHOW_TIMEOUT)
        except OpenAIError as error:
            return str(error)
        ids = {entry["id"] for entry in entries}
        if not ids or self.model in ids or self.model in self.spec.models:
            return None
        return f"{self.spec.name}: model {escape(self.model)} is not listed by {self.spec.shown_url()}"


def _length(entry: dict[str, Any]) -> int | None:
    for key in LENGTH_FIELDS:
        value = entry.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None


def _has_image_input(entry: dict[str, Any]) -> bool:
    arch = entry.get("architecture")
    modalities = arch.get("input_modalities") if isinstance(arch, dict) else None
    return isinstance(modalities, list) and "image" in modalities


def _calls_tools(entry: dict[str, Any]) -> bool | None:
    """Whether the model can call tools, where the server says so (OpenRouter's `supported_parameters`)."""
    parameters = entry.get("supported_parameters")
    return "tools" in parameters if isinstance(parameters, list) else None


class OpenAICatalog:
    """`ModelCatalog` over one provider; names are wire ids (the router adds the prefix). Every failure is a
    `CatalogError` with escaped text."""

    def __init__(self, client: OpenAIClient, timeout: float = SHOW_TIMEOUT, keep_for: float = LISTING_KEPT_FOR) -> None:
        self._client = client
        self._spec = client.spec
        self._timeout = timeout
        self._keep_for = keep_for
        self._inflight: asyncio.Task[builtins.list[dict[str, Any]]] | None = None  # shared by concurrent callers
        self._kept: tuple[float, builtins.list[dict[str, Any]]] | None = None  # (monotonic time, entries)

    async def _fetch(self) -> builtins.list[dict[str, Any]]:
        try:
            async with asyncio.timeout(self._timeout):
                return await self._client.models(self._timeout)
        except TimeoutError as error:
            raise CatalogError(f"{self._spec.name} did not answer within {self._timeout:g} s") from error
        except OpenAIError as error:
            raise CatalogError(str(error)) from error  # already escaped, never the key

    async def _entries(self) -> builtins.list[dict[str, Any]]:
        """`/models`, downloaded at most once per `keep_for` seconds (a picker asks once per row); a failure is never
        kept, so the next caller asks again. Concurrent callers share one download and its answer or error; one that
        is cancelled does not cancel it for the others."""
        if self._kept is not None and time.monotonic() - self._kept[0] < self._keep_for:
            return self._kept[1]
        task = self._inflight
        if task is None or task.done() or task.get_loop() is not asyncio.get_running_loop():
            task = self._inflight = asyncio.ensure_future(self._fetch_and_keep())
            task.add_done_callback(lambda done: done.cancelled() or done.exception())  # retrieved even if all left
        return await asyncio.shield(task)

    async def _fetch_and_keep(self) -> builtins.list[dict[str, Any]]:
        try:
            entries = await self._fetch()
            self._kept = (time.monotonic(), entries)
            return entries
        finally:
            if self._inflight is asyncio.current_task():
                self._inflight = None

    async def _entry(self, name: str) -> dict[str, Any]:
        return next((e for e in await self._entries() if e["id"] == name), {})

    def _override_length(self, name: str) -> int | None:
        override = self._spec.models.get(name)
        return override.context if override is not None else None

    async def list(self) -> builtins.list[ModelInfo]:
        """`/models` in the server's order, then the overrides it does not list (some gateways list nothing), each
        with its context length when known (the override's, else the entry's), so the picker need not ask per row, and
        whether it can call tools."""
        entries: dict[str, dict[str, Any]] = {}
        for entry in await self._entries():
            entries.setdefault(entry["id"], entry)  # the first entry of an id wins, as in `_entry`
        ids = [*entries, *(name for name in self._spec.models if name not in entries)]
        return [
            ModelInfo(name, context_length=self._length_of(name, entry), tools=_calls_tools(entry))
            for name, entry in ((name, entries.get(name, {})) for name in ids)
        ]

    def _length_of(self, name: str, entry: dict[str, Any]) -> int | None:
        override = self._override_length(name)
        return override if override is not None else _length(entry)

    async def context_length(self, name: str) -> int | None:
        override = self._override_length(name)
        if override is not None:
            return override
        return _length(await self._entry(name))

    async def capabilities(self, name: str) -> tuple[str, ...]:
        override = self._spec.models.get(name)
        if override is not None and override.vision is not None:
            return ("vision",) if override.vision else ()
        return ("vision",) if _has_image_input(await self._entry(name)) else ()

    async def efforts(self, name: str) -> ListedEfforts | None:
        """The levels of `name`; None: the provider doesn't say (only OpenRouter does, for the models it lists)."""
        if not is_openrouter(self._spec):
            return None
        entry = await self._entry(name)
        return listed_efforts(entry) if entry else None
