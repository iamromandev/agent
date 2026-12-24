"""Provider-neutral contract between the agent loop and a model backend."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant", "tool"]
ImageFormat = Literal["png", "jpeg", "gif", "webp"]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Image:
    format: ImageFormat
    data: bytes = field(repr=False)  # never in a repr
    name: str = ""  # display only: "screens/login.png", "clipboard"


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # assistant only
    tool_call_id: str | None = None  # tool only
    name: str | None = None  # tool only: tool name
    images: tuple[Image, ...] = ()  # user and tool messages only
    cache_end: bool = field(default=False, compare=False, repr=False)  # a reusable prefix of the request ends here


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCallEvent:
    call: ToolCall


@dataclass(frozen=True)
class Done:
    # prompt_tokens is the full size of the prompt that was sent, cached tokens included: a backend
    # that reports the cached part separately must add it. completion_tokens is the reply's size.
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0  # the part of prompt_tokens the backend read from its prompt cache


@dataclass(frozen=True)
class ProviderError:
    message: str
    temporary: bool = False  # the same request may work in a moment
    retry_after: float | None = None  # seconds the server asked to wait


ProviderEvent = TextDelta | ToolCallEvent | Done | ProviderError


class Provider(Protocol):
    model: str
    context_window: int

    @property
    def notes_stay(self) -> bool:
        """Whether the agent's request notes keep their place in later requests (so a prompt cache stays valid), or are
        placed beside the latest user message anew in each request."""
        ...

    def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        """Never raises (except CancelledError); ends with exactly one Done or ProviderError. A ProviderError says
        whether the failure is temporary, so the caller can ask again."""
        ...

    async def check(self) -> str | None:
        """None when ready, else a user-facing error that says how to fix it."""
        ...


class SwitchableProvider(Provider, Protocol):
    """A provider whose model and window can change between requests."""

    def switch(self, model: str, context_window: int) -> None:
        """Use `model` with `context_window` from the next request on."""
        ...
