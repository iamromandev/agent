"""Ask a model again when a request failed for a reason that may pass."""

from __future__ import annotations

import asyncio
import contextlib
import math
import random
from collections.abc import AsyncGenerator, Callable, Sequence

from sdk.provider import (
    Done,
    Message,
    Provider,
    ProviderError,
    ProviderEvent,
    TextDelta,
    ToolCallEvent,
    ToolSpec,
)

WAITS = (2.0, 4.0, 8.0, 16.0)  # seconds before each retry
JITTER = 0.2  # each wait varies by this share, so parallel subagents don't retry in step
MAX_RETRY_AFTER = 60.0  # a server asking for longer is not waited for
_sleep = asyncio.sleep  # looked up at call time, so tests can replace them
_jitter = random.uniform


async def stream_with_retries(
    provider: Provider,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    notify: Callable[[str], None],
    lost: Callable[[], None] | None = None,
    started: Callable[[], None] | None = None,
) -> AsyncGenerator[ProviderEvent]:
    """`provider.stream`, asked again after a temporary failure for as long as no reply text was passed on. Tool
    calls sent before any text are held until the attempt succeeds, so a failed one leaves nothing behind.
    `notify` is told before each wait. A cancel ends a wait or a request at once. `lost` is told once for each attempt
    that may have been charged but passed on no `Done`: stopped, or broken after it was under way. `started` is told
    as each attempt begins, so a reply can be timed without the failed ones and the waits before it."""
    retries = 0
    while True:
        held: list[ToolCallEvent] = []
        shown = False
        failure: ProviderError | None = None
        done = False
        if started is not None:
            started()
        try:
            # aclosing: a cancel, or a failure that is waited out, closes the response now
            async with contextlib.aclosing(provider.stream(messages, tools)) as events:
                async for event in events:
                    match event:
                        case ProviderError():
                            failure = event
                            break
                        case TextDelta(text) if text and not shown:
                            shown = True
                            for call in held:
                                yield call
                            held.clear()
                            yield event
                        case ToolCallEvent() if not shown:
                            held.append(event)
                        case Done():
                            for call in held:
                                yield call
                            done = True
                            yield event
                            return
                        case _:
                            yield event
        finally:  # also when the caller stops the attempt; the wait below is outside
            if lost is not None and not done and (failure is None or failure.charged):
                lost()
        if failure is None:  # a provider breaking its contract: pass on what it sent, as without retries
            for call in held:
                yield call
            return
        if shown or not failure.temporary:
            yield failure
            return
        asked = failure.retry_after
        if asked is not None and asked > MAX_RETRY_AFTER:
            yield ProviderError(f"{failure.message}; the server asked to wait {math.ceil(asked)} s")
            return
        if retries == len(WAITS):
            yield ProviderError(f"{failure.message} (after {retries} retries)")
            return
        wait = asked if asked is not None else WAITS[retries] * _jitter(1 - JITTER, 1 + JITTER)
        retries += 1
        notify(f"{failure.message}; retrying in {max(1, round(wait))} s ({retries} of {len(WAITS)})")
        await _sleep(wait)
