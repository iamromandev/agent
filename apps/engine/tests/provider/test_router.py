"""The router in front of Ollama and the providers: dispatch by name, switch, pinned, scoped catalogs (R8, R21, NFR4)."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Sequence

import httpx
from sdk.models import CatalogError, ModelInfo
from sdk.provider import Done, Message, ProviderEvent, TextDelta, ToolSpec
from src.client import OllamaClient
from src.provider.ollama import OllamaProvider
from src.provider.router import RoutedCatalog, RoutedProvider
from src.testing.fakes import FakeCatalog


class Backend:
    """A provider that records which model each request used."""

    def __init__(self, label: str, model: str = "", window: int = 1000) -> None:
        self.label = label
        self.model = model
        self.context_window = window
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


async def test_dispatch_by_name_and_the_full_name_is_the_model() -> None:
    # Bug caught: `fake/m1` goes to Ollama, `ollama/x` keeps its prefix on the wire, or `.model` drops the prefix
    # (so the session, usage and vision records would name the wrong model).
    routed, ollama, fake, _ = _router("fake/m1")
    await _ask(routed)
    assert fake.used == [("fake", "m1", 4096)] and routed.model == "fake/m1"
    assert await routed.check() == "fake:m1"

    routed, ollama, fake, _ = _router("ollama/qwen3")
    await _ask(routed)
    assert ollama.used == [("ollama", "qwen3", 4096)] and routed.model == "qwen3"


async def test_switch_ollama_to_provider_to_provider_and_back() -> None:
    # Bug caught: a switch keeps sending to the old backend, or the window does not follow.
    routed, ollama, fake, other = _router("qwen3:8b")
    routed.switch("fake/m2", 8000)
    await _ask(routed)
    routed.switch("other/x/y", 2000)
    await _ask(routed)
    routed.switch("qwen3:8b", 4096)
    await _ask(routed)

    assert fake.used == [("fake", "m2", 8000)] and other.used == [("other", "x/y", 2000)]
    assert ollama.used == [("ollama", "qwen3:8b", 4096)]
    assert (routed.model, routed.context_window) == ("qwen3:8b", 4096)


async def test_pinned_runs_on_its_backend_and_leaves_the_parent_unchanged() -> None:
    # Bug caught: pinning a child to `fake/m1` moves the parent (shared provider) to the provider too.
    routed, ollama, fake, _ = _router("qwen3:8b", 4096)
    child = routed.pinned("fake/m1")
    await _ask(child)
    await _ask(routed)

    assert child.model == "fake/m1" and routed.model == "qwen3:8b"
    assert fake.used == [("fake", "m1", 4096)] and ollama.used == [("ollama", "qwen3:8b", 4096)]


async def test_closing_the_routed_stream_closes_the_backend_stream_at_once() -> None:
    # Bug caught: Esc closes the router's generator but the backend's (and its HTTP response) stays open until GC.
    closed: list[bool] = []

    class Slow(Backend):
        async def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> AsyncGenerator[ProviderEvent]:
            try:
                yield TextDelta("a")
                yield TextDelta("b")
            finally:
                closed.append(True)

    routed = RoutedProvider(Slow("ollama"), {}, "qwen3", 4096)
    stream = routed.stream([Message("user", "hi")], [])
    assert await anext(stream) == TextDelta("a")
    await stream.aclose()

    assert closed == [True]


async def test_catalog_lists_full_names_routes_lookups_and_scopes_to_one_backend() -> None:
    # Bug caught: provider entries lack their prefix, a lookup asks the wrong backend, or the launch listing (scoped)
    # asks every provider (NFR7).
    ollama = FakeCatalog(["qwen3:8b"], lengths={"qwen3:8b": 40960})
    fake = FakeCatalog(["m1"], lengths={"m1": 32768}, capabilities={"m1": ["vision"]})
    other = FakeCatalog(["x"], fail=True)
    routed = RoutedCatalog(ollama, {"fake": fake, "other": other})

    models, failures = await routed.listing()
    assert [m.name for m in models] == ["qwen3:8b", "fake/m1"]
    assert failures == ["other: could not list models (Cannot reach Ollama)"]
    assert await routed.context_length("fake/m1") == 32768 and fake.length_calls == ["m1"]
    assert await routed.context_length("ollama/qwen3:8b") == 40960
    assert await routed.capabilities("fake/m1") == ("vision",)
    assert await routed.scoped("fake/zzz").list() == [ModelInfo("fake/m1")]
    # Ollama's launch listing also names each model with the `ollama/` prefix, so a project key or an agent's
    # `model:` written `ollama/qwen3:8b` passes the installed check
    assert await routed.scoped("qwen3:8b").list() == [ModelInfo("qwen3:8b"), ModelInfo("ollama/qwen3:8b")]


async def test_catalog_without_providers_is_ollamas_and_fails_like_it() -> None:
    # Bug caught (NFR4): with no providers the listing changes, or an Ollama failure is swallowed.
    routed = RoutedCatalog(FakeCatalog(["a", "b"]), {})
    assert [m.name for m in await routed.list()] == ["a", "b"]

    down = RoutedCatalog(FakeCatalog(fail=True), {})
    try:
        await down.list()
    except CatalogError as error:
        assert str(error) == "Cannot reach Ollama"
    else:
        raise AssertionError("no error")


async def test_when_every_backend_fails_the_error_names_the_providers_too() -> None:
    # Bug caught: only Ollama's failure is said, so a provider that is down as well stays hidden.
    routed = RoutedCatalog(FakeCatalog(fail=True), {"other": FakeCatalog(fail=True)})
    try:
        await routed.listing()
    except CatalogError as error:
        assert str(error) == "Cannot reach Ollama; other: could not list models (Cannot reach Ollama)"
    else:
        raise AssertionError("no error")


async def test_a_slow_provider_length_lookup_names_the_provider() -> None:
    # Bug caught: a provider that does not answer a length lookup is reported as Ollama (or never times out).
    routed = RoutedCatalog(FakeCatalog(["q"]), {"slow": FakeCatalog(["m"], delay=5)}, timeout=0.05)
    try:
        await routed.context_length("slow/m")
    except CatalogError as error:
        assert str(error) == "slow did not answer within 0.05 s"
    else:
        raise AssertionError("no error")


async def test_nfr4_the_ollama_payload_is_unchanged_through_the_router() -> None:
    # Bug caught: routing rewrites the Ollama request (another model name, a lost `num_ctx`, extra fields).
    bodies: list[dict] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        done = {"message": {"role": "assistant", "content": "ok"}, "done": True, "prompt_eval_count": 1, "eval_count": 1}
        return httpx.Response(200, content=json.dumps(done).encode() + b"\n")

    client = OllamaClient("http://ollama.test", transport=httpx.MockTransport(handler))
    messages = [Message("system", "s"), Message("user", "hi")]
    direct = [e async for e in OllamaProvider(client, "qwen3:8b", 4096).stream(messages, [])]
    routed = RoutedProvider(OllamaProvider(client, "qwen3:8b", 4096), {}, "qwen3:8b", 4096)
    through = [e async for e in routed.stream(messages, [])]

    assert direct == through == [TextDelta("ok"), Done(1, 1)]
    assert bodies[0] == bodies[1]
