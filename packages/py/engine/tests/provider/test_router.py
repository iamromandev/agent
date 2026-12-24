"""The router in front of Ollama and the providers: dispatch by name, switch, pinned, scoped catalogs (R8, R21, NFR4)."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence

from sdk.provider import Done, Message, ProviderEvent, ToolSpec

from engine.provider.router import RoutedProvider


class Backend:
    """A provider that records which model each request used."""

    def __init__(self, label: str, model: str = "", window: int = 1000) -> None:
        self.label = label
        self.model = model
        self.context_window = window
        self.notes_stay = label != "ollama"
        self.used: list[tuple[str, str, int]] = []

    def pinned(self, model: str) -> Backend:
        child = Backend(self.label, model, self.context_window)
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
    routed.switch("other/m2", 4096)
    assert routed.notes_stay
    assert fake.used == [("fake", "m1", 4096)] and ollama.used == [("ollama", "qwen3:8b", 4096)]
