"""How large a context window a model gets: an Ollama model at most `AGENT_NUM_CTX` (the window is sent to Ollama, which
allocates memory for it), a hosted one its own length unless `AGENT_NUM_CTX` is set."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from sdk.models import SHOW_TIMEOUT, CatalogError, ModelCatalog, resolve_window

UNKNOWN_HOSTED = 32_768  # tokens: a cautious guess for a provider that does not state a length


class Windows:
    def __init__(
        self,
        num_ctx: int,
        explicit: bool,
        hosted: Callable[[str], bool] = lambda name: False,
        catalog: ModelCatalog | None = None,
    ) -> None:
        """`explicit`: the user set `AGENT_NUM_CTX`, so it caps hosted models too. `hosted(name)`: does this full name
        go to a provider (asked at each use: `/connect` adds providers during a run)? `catalog` is asked for the length
        of a subagent's own model."""
        self._num_ctx = num_ctx
        self._explicit = explicit
        self._hosted = hosted
        self._catalog = catalog

    def resolve(self, name: str, length: int | None) -> int:
        """The window of `name`, whose context length is `length` (None: unknown)."""
        if not self._hosted(name):
            return resolve_window(length, self._num_ctx)
        own = length or UNKNOWN_HOSTED
        return min(own, self._num_ctx) if self._explicit else own

    def fallback(self, name: str) -> str:
        """What `resolve(name, None)` gives, as the warnings name it."""
        window = self.resolve(name, None)
        return f"AGENT_NUM_CTX ({window})" if window == self._num_ctx else f"{window} tokens"

    async def child(self, model: str, parent: str, current: int) -> int:
        """The window of a subagent's own `model` under a parent on `parent` with the window `current`. An Ollama model
        costs no request: under an Ollama parent it keeps the parent's window; under a hosted one it gets
        `AGENT_NUM_CTX`, never the parent's (Ollama would allocate it)."""
        if not self._hosted(model):
            return self._num_ctx if self._hosted(parent) else current
        length: int | None = None
        if self._catalog is not None:
            try:
                async with asyncio.timeout(SHOW_TIMEOUT):
                    length = await self._catalog.context_length(model)
            except (CatalogError, TimeoutError):
                length = None
        return self.resolve(model, length)
