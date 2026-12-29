"""The router in front of Ollama and the providers: dispatch by name, switch, pinned, scoped catalogs (R8, R21, NFR4)."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence

import pytest
from sdk.provider import Done, Message, ProviderEvent, ToolSpec

from engine.provider.router import RoutedCatalog, RoutedProvider
from engine.testing.fakes import FakeCatalog


class Backend:
    """A provider that records which model each request used."""

    def __init__(self, label: str, model: str = "", window: int = 1000) -> None:
        self.label = label
        self.model = model
        self.context_window = window
        self.notes_stay = self.reports_cost = label != "ollama"
        self.used: list[tuple[str, str, int]] = []

    def pinned(self, model: str, window: int | None = None) -> Backend:
        child = Backend(self.label, model, self.context_window if window is None else window)
        child.used = self.used
        return child

    def switch(self, model: str, context_window: int) -> None:
        self.model, self.context_window = model, context_window

    async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
        self.used.append((self.label, self.model, self.context_window))
        yield Done(0, 0)

    async def check(self) -> str | None:
        return f"{self.label}:{self.model}"


async def _ask(provider: RoutedProvider) -> None:
    _ = [e async for e in provider.stream([Message("user", "hi")], [])]


def _router(model: str, window: int = 4096) -> tuple[RoutedProvider, Backend, Backend, Backend]:
    ollama, fake, other = Backend("ollama"), Backend("fake"), Backend("other")
    routed = RoutedProvider(ollama, {"fake": fake, "other": other}, model, window)
    return routed, ollama, fake, other


async def test_pinned_runs_on_its_backend_and_leaves_the_parent_unchanged() -> None:
    # Bug caught: pinning a child to `fake/m1` moves the parent (shared provider) to the provider too.
    routed, ollama, fake, _ = _router("qwen3:8b", 4096)
    child = routed.pinned("fake/m1")
    await _ask(child)
    await _ask(routed)

    assert child.model == "fake/m1" and routed.model == "qwen3:8b"
    assert child.notes_stay and not routed.notes_stay  # each follows the rule of its own backend
    assert child.reports_cost and not routed.reports_cost
    routed.switch("other/m2", 4096)
    assert routed.notes_stay
    assert fake.used == [("fake", "m1", 4096)] and ollama.used == [("ollama", "qwen3:8b", 4096)]


async def test_without_a_provider_names_go_out_unchanged_until_one_is_added() -> None:
    # Bug caught (NFR5): the router that is now always there strips `ollama/` from a real Ollama namespace, takes
    # `fake/m1` for a provider that isn't there, or a provider added during the run isn't reachable.
    ollama, fake = Backend("ollama"), Backend("fake")
    routed = RoutedProvider(ollama, {}, "ollama/x", 4096)
    await _ask(routed)
    routed.switch("fake/m1", 4096)
    await _ask(routed)
    routed.add("fake", fake)
    routed.switch("fake/m1", 9000)
    await _ask(routed)
    assert ollama.used == [("ollama", "ollama/x", 4096), ("ollama", "fake/m1", 4096)] and fake.used == [("fake", "m1", 9000)]

    again = Backend("fake")
    routed.add("fake", again)  # connected again while in use: the model and window stay
    await _ask(routed)
    assert again.used == [("fake", "m1", 9000)]
    with pytest.raises(ValueError, match="in use"):
        routed.remove("fake")
    routed.switch("qwen", 4096)
    routed.remove("fake")
    routed.switch("fake/m1", 4096)
    assert ollama.model == "fake/m1"


async def test_the_ollama_alias_exists_only_beside_a_provider() -> None:
    # Bug caught (NFR5): a run without providers lists every Ollama model twice, or a real `ollama/x` becomes `x`.
    catalog = RoutedCatalog(FakeCatalog(["ollama/x"]), {})
    assert [m.name for m in await catalog.scoped("q").list()] == ["ollama/x"] and catalog.canonical("ollama/x") == "ollama/x"
    catalog.add("fake", FakeCatalog(["m1"]))
    assert [m.name for m in await catalog.scoped("q").list()] == ["ollama/x", "ollama/ollama/x"]
    assert (catalog.canonical("ollama/x"), catalog.backend_of("fake/m1")) == ("x", "fake")
    catalog.remove("fake")
    assert catalog.backend_of("fake/m1") == "ollama"
