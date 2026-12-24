"""Routes a model name to Ollama or a configured provider (`provider/model`, see `names.route`).

The loop, the session host, the app, the daemon and the subagents only see `Provider`/`ModelCatalog` with model-name
strings: `RoutedProvider.model` and every name in and out of `RoutedCatalog` is the full name (`fake/m1`, or the
Ollama name as typed, `ollama/x` normalised to `x`), so sessions, usage records and the vision cache name it."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import dataclasses
from collections.abc import AsyncGenerator, Mapping, Sequence
from typing import Any, Protocol

from sdk.models import SHOW_TIMEOUT, CatalogError, ModelCatalog, ModelInfo
from sdk.provider import Message, ProviderEvent, ToolSpec

from engine.provider.config import OLLAMA
from engine.provider.names import Route, route


class Backend(Protocol):
    """One backend's provider: Ollama's or an OpenAI-compatible one. `model` is the id on its wire."""

    model: str
    context_window: int

    @property
    def notes_stay(self) -> bool: ...

    def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]: ...

    async def check(self) -> str | None: ...

    def switch(self, model: str, context_window: int) -> None: ...

    def pinned(self, model: str) -> Any: ...


def full_name(backend: str, wire: str) -> str:
    return wire if backend == OLLAMA else f"{backend}/{wire}"


class RoutedProvider:
    """`SwitchableProvider` + `pinned` over Ollama and the loaded providers; requests go to the current backend."""

    def __init__(self, ollama: Backend, providers: Mapping[str, Backend], model: str, window: int) -> None:
        self._backends: dict[str, Backend] = {OLLAMA: ollama, **providers}
        self._current = OLLAMA
        self.switch(model, window)

    def _route(self, model: str) -> Route:
        return route(model, [name for name in self._backends if name != OLLAMA])

    @property
    def _backend(self) -> Backend:
        return self._backends[self._current]

    @property
    def model(self) -> str:
        return full_name(self._current, self._backend.model)

    @model.setter
    def model(self, value: str) -> None:
        self.switch(value, self.context_window)

    @property
    def context_window(self) -> int:
        return self._backend.context_window

    @context_window.setter
    def context_window(self, value: int) -> None:
        self._backend.context_window = value

    @property
    def notes_stay(self) -> bool:
        return self._backend.notes_stay

    def switch(self, model: str, context_window: int) -> None:
        """Use `model` (a full name) with `context_window` from the next request on, on whichever backend it names."""
        target = self._route(model)
        self._backends[target.backend].switch(target.wire, context_window)
        self._current = target.backend

    def pinned(self, model: str) -> RoutedProvider:
        """A provider for `model` with the current window; this one (and its backends) unchanged."""
        target = self._route(model)
        window = self.context_window
        backends = {name: backend.pinned(backend.model) for name, backend in self._backends.items()}
        backends[target.backend] = self._backends[target.backend].pinned(target.wire)
        backends[target.backend].context_window = window
        child = RoutedProvider.__new__(RoutedProvider)
        child._backends = backends
        child._current = target.backend
        return child

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        # closing this generator (Esc) closes the backend's at once, and with it its HTTP response
        async with contextlib.aclosing(self._backend.stream(messages, tools)) as events:
            async for event in events:
                yield event

    async def check(self) -> str | None:
        return await self._backend.check()


class _Scoped:
    """The router's catalog with `list()` asking one backend only (the launch: only the backend that decides is asked,
    NFR7); lookups route by full name like the router's."""

    def __init__(self, router: RoutedCatalog, backend: str) -> None:
        self._router = router
        self._backend = backend

    async def list(self) -> builtins.list[ModelInfo]:
        """The backend's models; Ollama's also as `ollama/<name>`, so a project key or an agent's `model:` written
        with the prefix passes the installed check (the router strips it again)."""
        models = await self._router.backend_list(self._backend)
        if self._backend != OLLAMA:
            return models
        return [*models, *(dataclasses.replace(m, name=f"{OLLAMA}/{m.name}") for m in models)]

    async def context_length(self, name: str) -> int | None:
        return await self._router.context_length(name)

    async def capabilities(self, name: str) -> tuple[str, ...]:
        return await self._router.capabilities(name)


class RoutedCatalog:
    """`ModelCatalog` over Ollama and the providers; every name in and out is the full name."""

    def __init__(self, ollama: ModelCatalog, providers: Mapping[str, ModelCatalog], timeout: float = SHOW_TIMEOUT) -> None:
        self._catalogs: dict[str, ModelCatalog] = {OLLAMA: ollama, **dict(sorted(providers.items()))}
        self._timeout = timeout

    def _route(self, name: str) -> Route:
        return route(name, [n for n in self._catalogs if n != OLLAMA])

    def backend_of(self, name: str) -> str:
        return self._route(name).backend

    async def backend_list(self, backend: str) -> builtins.list[ModelInfo]:
        """One backend's models with full names. Ollama's own time limits apply to it; a provider gets `timeout`."""
        catalog = self._catalogs[backend]
        if backend == OLLAMA:
            return await catalog.list()
        try:
            async with asyncio.timeout(self._timeout):
                models = await catalog.list()
        except TimeoutError as error:
            raise CatalogError(f"{backend} did not answer within {self._timeout:g} s") from error
        return [ModelInfo(full_name(backend, m.name), m.size, m.parameters, m.context_length) for m in models]

    async def listing(self) -> tuple[builtins.list[ModelInfo], builtins.list[str]]:
        """Ollama's models then each provider's (name order), asked concurrently, and one line per provider that
        failed: `<name>: could not list models (<reason>)`. Raises a `CatalogError` when Ollama failed and no provider
        answered: Ollama's own (so with no providers this is Ollama's listing, unchanged), followed by each provider's
        line, `; `-joined, when there are providers."""
        names = list(self._catalogs)
        results = await asyncio.gather(*(self.backend_list(n) for n in names), return_exceptions=True)
        models: list[ModelInfo] = []
        failures: list[str] = []
        answered = False
        for name, result in zip(names, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, CatalogError):
                    raise result
                failures.append(f"{name}: could not list models ({result})")
            else:
                answered = answered or name != OLLAMA
                models.extend(result)
        ollama_error = results[0]
        if isinstance(ollama_error, CatalogError) and not answered:
            if len(failures) == 1:
                raise ollama_error
            raise CatalogError("; ".join([str(ollama_error), *failures[1:]])) from ollama_error  # every provider too
        return models, failures

    async def list(self) -> builtins.list[ModelInfo]:
        return (await self.listing())[0]

    async def context_length(self, name: str) -> int | None:
        """Ollama's own time limits apply to an Ollama name; a provider gets `timeout`, and a lookup past it is a
        `CatalogError` naming the provider (so the user is never told that Ollama was slow)."""
        target = self._route(name)
        catalog = self._catalogs[target.backend]
        if target.backend == OLLAMA:
            return await catalog.context_length(target.wire)
        try:
            async with asyncio.timeout(self._timeout):
                return await catalog.context_length(target.wire)
        except TimeoutError as error:
            raise CatalogError(f"{target.backend} did not answer within {self._timeout:g} s") from error

    async def capabilities(self, name: str) -> tuple[str, ...]:
        target = self._route(name)
        return await self._catalogs[target.backend].capabilities(target.wire)

    def scoped(self, name: str) -> ModelCatalog:
        """This catalog with `list()` asking only `name`'s backend."""
        return _Scoped(self, self.backend_of(name))
