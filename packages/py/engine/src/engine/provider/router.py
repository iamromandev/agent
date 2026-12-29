"""Routes a model name to Ollama or a configured provider (`provider/model`, see `names.route`).

The loop, the session host, the app, the daemon and the subagents only see `Provider`/`ModelCatalog` with model-name
strings: `RoutedProvider.model` and every name in and out of `RoutedCatalog` is the full name (`fake/m1`, or the
Ollama name as typed, `ollama/x` normalised to `x`), so sessions, usage records and the vision cache name it."""

from __future__ import annotations

import asyncio
import builtins
import contextlib
import dataclasses
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from typing import Any, Protocol

from sdk.models import SHOW_TIMEOUT, CatalogError, ModelCatalog, ModelInfo
from sdk.provider import Message, ProviderEvent, ToolSpec
from sdk.text import escape

from engine.provider.config import OLLAMA
from engine.provider.effort import ListedEfforts
from engine.provider.names import Route, route


class Backend(Protocol):
    """One backend's provider: Ollama's or an OpenAI-compatible one. `model` is the id on its wire."""

    model: str
    context_window: int

    @property
    def notes_stay(self) -> bool: ...

    @property
    def reports_cost(self) -> bool: ...

    def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]: ...

    async def check(self) -> str | None: ...

    def switch(self, model: str, context_window: int) -> None: ...

    def pinned(self, model: str, window: int | None = None) -> Any: ...


def full_name(backend: str, wire: str) -> str:
    return wire if backend == OLLAMA else f"{backend}/{wire}"


def _target(name: str, backends: Collection[str], prefixed: bool) -> Route:
    """Where `name` goes. With no provider among `backends` it is Ollama's name as it is, `ollama/x` included: the
    prefix means something only beside a provider (`prefixed`: one is configured but held)."""
    providers = [backend for backend in backends if backend != OLLAMA]
    return route(name, providers) if providers or prefixed else Route(OLLAMA, name)


class RoutedProvider:
    """`SwitchableProvider` + `pinned` over Ollama and the loaded providers; requests go to the current backend. With no
    provider every name is Ollama's, unchanged; `/connect` adds and removes providers during a run."""

    def __init__(
        self, ollama: Backend, providers: Mapping[str, Backend], model: str, window: int, *, prefixed: bool = False
    ) -> None:
        self._backends: dict[str, Backend] = {OLLAMA: ollama, **providers}
        self._prefixed = prefixed
        self._current = OLLAMA
        self.switch(model, window)

    def _route(self, model: str) -> Route:
        return _target(model, self._backends, self._prefixed)

    def add(self, name: str, backend: Backend) -> None:
        """Route `name/...` to `backend` from the next request on. One that replaces the current backend goes on with
        its model and window."""
        if name == self._current:
            backend.switch(self._backend.model, self._backend.context_window)
        self._backends[name] = backend

    def remove(self, name: str) -> None:
        """Forget the provider `name`. Raises `ValueError` for the backend in use: switch away first."""
        if name in (OLLAMA, self._current):
            raise ValueError(f"{name} is in use")
        self._backends.pop(name, None)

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

    @property
    def reports_cost(self) -> bool:
        return self._backend.reports_cost

    def effort(self) -> tuple[str | None, str | None] | None:
        """The current model's effort (what `/effort` chose, what the settings say); None: Ollama has no such setting."""
        effort = getattr(self._backend, "effort", None)
        return effort() if effort is not None else None

    def choose_effort(self, level: str | None) -> None:
        """See `OpenAIProvider.choose_effort`; nothing for an Ollama model."""
        choose = getattr(self._backend, "choose_effort", None)
        if choose is not None:
            choose(level)

    def serves(self, model: str) -> bool:
        """Is the current backend the one `model` goes to now? Not when `model` was named before its provider was
        connected: Ollama has it then."""
        return self._route(model).backend == self._current

    def switch(self, model: str, context_window: int) -> None:
        """Use `model` (a full name) with `context_window` from the next request on, on whichever backend it names."""
        target = self._route(model)
        self._backends[target.backend].switch(target.wire, context_window)
        self._current = target.backend

    def pinned(self, model: str, window: int | None = None) -> RoutedProvider:
        """A provider for `model` with `window` (None: the current one); this one (and its backends) unchanged."""
        target = self._route(model)
        backends = {name: backend.pinned(backend.model) for name, backend in self._backends.items()}
        backends[target.backend] = self._backends[target.backend].pinned(target.wire)
        backends[target.backend].context_window = self.context_window if window is None else window
        child = RoutedProvider.__new__(RoutedProvider)
        child._backends = backends
        child._prefixed = self._prefixed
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
        """The backend's models; Ollama's also as `ollama/<name>` beside a provider, so a project key or an agent's
        `model:` written with the prefix passes the installed check (the router strips it again)."""
        models = await self._router.backend_list(self._backend)
        if self._backend != OLLAMA or not self._router.prefixed:
            return models
        return [*models, *(dataclasses.replace(m, name=f"{OLLAMA}/{m.name}") for m in models)]

    async def context_length(self, name: str) -> int | None:
        return await self._router.context_length(name)

    async def capabilities(self, name: str) -> tuple[str, ...]:
        return await self._router.capabilities(name)


class RoutedCatalog:
    """`ModelCatalog` over Ollama and the providers; every name in and out is the full name."""

    def __init__(
        self,
        ollama: ModelCatalog,
        providers: Mapping[str, ModelCatalog],
        timeout: float = SHOW_TIMEOUT,
        *,
        prefixed: bool = False,
    ) -> None:
        self._catalogs: dict[str, ModelCatalog] = {OLLAMA: ollama, **dict(sorted(providers.items()))}
        self._timeout = timeout
        self._prefixed = prefixed

    @property
    def prefixed(self) -> bool:
        """Is `ollama/x` another name of Ollama's `x`? Only beside a provider (see `_target`)."""
        return self._prefixed or len(self._catalogs) > 1

    def _route(self, name: str) -> Route:
        return _target(name, self._catalogs, self._prefixed)

    def add(self, name: str, catalog: ModelCatalog) -> None:
        providers = {n: c for n, c in self._catalogs.items() if n != OLLAMA} | {name: catalog}
        self._catalogs = {OLLAMA: self._catalogs[OLLAMA], **dict(sorted(providers.items()))}

    def remove(self, name: str) -> None:
        self._catalogs = {n: c for n, c in self._catalogs.items() if n == OLLAMA or n != name}

    def backend_of(self, name: str) -> str:
        return self._route(name).backend

    def canonical(self, name: str) -> str:
        """The full name `name` is an alias of (`ollama/x` beside a provider: `x`), else `name`."""
        target = self._route(name)
        return full_name(target.backend, target.wire)

    async def backend_list(self, backend: str) -> builtins.list[ModelInfo]:
        """One backend's models with full names. Ollama's own time limits apply to it; a provider gets `timeout`. One
        that was removed is a `CatalogError`."""
        catalog = self._catalogs.get(backend)
        if catalog is None:
            raise CatalogError(f"{escape(backend)} is not connected")
        if backend == OLLAMA:
            return await catalog.list()
        try:
            async with asyncio.timeout(self._timeout):
                models = await catalog.list()
        except TimeoutError as error:
            raise CatalogError(f"{backend} did not answer within {self._timeout:g} s") from error
        return [dataclasses.replace(m, name=full_name(backend, m.name)) for m in models]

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

    async def efforts(self, name: str) -> ListedEfforts | None:
        """The levels of `name`; None: its provider doesn't say. The same limit as `context_length`."""
        target = self._route(name)
        efforts = getattr(self._catalogs[target.backend], "efforts", None)
        if efforts is None:
            return None
        try:
            async with asyncio.timeout(self._timeout):
                return await efforts(target.wire)
        except TimeoutError as error:
            raise CatalogError(f"{target.backend} did not answer within {self._timeout:g} s") from error

    async def capabilities(self, name: str) -> tuple[str, ...]:
        target = self._route(name)
        return await self._catalogs[target.backend].capabilities(target.wire)

    def scoped(self, name: str) -> ModelCatalog:
        """This catalog with `list()` asking only `name`'s backend."""
        return _Scoped(self, self.backend_of(name))
