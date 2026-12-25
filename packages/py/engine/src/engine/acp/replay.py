"""A saved conversation as ACP updates. Its file can be older than a redaction rule, so every text is redacted again."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from acp.schema import AgentMessageChunk, ToolCallStart, UserMessageChunk
from sdk.images import describe
from sdk.provider import Message

from engine.acp import updates as up
from engine.compaction import is_summary
from engine.session import ToolMeta, new_ulid


def replay(
    history: Sequence[Message], metas: Sequence[ToolMeta | None], clean: up.Clean
) -> Iterator[UserMessageChunk | AgentMessageChunk | ToolCallStart]:
    """The user's messages, the replies and the calls, in order. A call is one update where its result stands, with an
    id no live call has. An image is a line of text: what it shows cannot be redacted."""
    calls = 0
    for index, message in enumerate(history):
        if message.role == "user":
            lines = [message.content, *(f"[image {image.name} ({describe(image)})]" for image in message.images)]
            text = clean("\n".join(line for line in lines if line))
            if is_summary(history, index):  # ours, not something the user wrote
                yield up.message(text, new_ulid())
            elif text:
                yield up.user_message(text, new_ulid())
        elif message.role == "assistant" and message.content:
            yield up.message(clean(message.content), new_ulid())
        elif message.role == "tool":
            calls += 1
            meta = metas[index] or ToolMeta("", "")
            yield up.replayed_call(f"replay-{calls}", message.name or "", meta.label, meta.summary, message.content, clean)
