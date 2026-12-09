"""`/model` across providers: the listing with failures, switching Ollama <-> provider, the backend named in a
timeout (AC7, AC8, R18, R21, NFR7)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from sdk.models import ModelInfo
from sdk.tools.base import ToolContext
from src import Agent
from src.approval import Approver
from src.client.openai import OpenAIClient
from src.host.session import SessionHost
from src.provider.config import ProviderSpec
from src.provider.openai import OpenAICatalog, OpenAIProvider
from src.provider.router import RoutedCatalog, RoutedProvider
from src.session import FileRecorder, SessionStore, sessions_root, workspace_dir
from src.testing.fakes import FakeCatalog, ScriptedProvider
from src.tools import default_tools

from tests.fixtures.openai_server import refused_url, serve_openai


class Saved:
    """A permissions stand-in that records the project key instead of writing a file."""

    def __init__(self) -> None:
        self.keys: list[tuple[str, str]] = []

    def save_project_key(self, key: str, value: str) -> None:
        self.keys.append((key, value))


def _host(tmp_path: Path, urls: dict[str, str], *, ollama: FakeCatalog, model: str = "qwen3", timeout: float = 0.4) -> tuple[SessionHost, Saved, list[OpenAIClient]]:
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    root = ws.resolve()
    clients = [OpenAIClient(ProviderSpec(name, url), {}) for name, url in urls.items()]
    catalog = RoutedCatalog(ollama, {c.spec.name: OpenAICatalog(c, timeout) for c in clients}, timeout)
    provider = RoutedProvider(
        ScriptedProvider([]),  # ty: ignore[invalid-argument-type]
        {c.spec.name: OpenAIProvider(c, c.spec, "", 4096) for c in clients},
        model,
        4096,
    )
    sessions = sessions_root(None)

    def factory(approver: Approver) -> Agent:
        return Agent(provider, default_tools(), approver, ToolContext(root, 5.0), 5, recorder=FileRecorder(workspace_dir(sessions, root), root))

    saved = Saved()
    host = SessionHost(
        factory,
        provider,
        root,
        window_cap=8192,
        store=SessionStore(sessions, root),
        recorder_factory=lambda: FileRecorder(workspace_dir(sessions, root), root),
        catalog=catalog,
        permissions=saved,  # ty: ignore[invalid-argument-type]
    )
    return host, saved, clients


async def _close(clients: list[OpenAIClient]) -> None:
    for client in clients:
        await client.aclose()


async def test_the_listing_names_a_failing_and_a_hanging_provider_within_the_limit(tmp_path: Path) -> None:
    # Bug caught (R18, NFR7): one dead or hanging provider hides the others' models or stalls `/model`.
    with serve_openai() as ok, serve_openai(models_hang=True) as slow, refused_url() as down:
        host, _, clients = _host(tmp_path, {"down": down, "ok": ok.url, "slow": slow.url}, ollama=FakeCatalog(["qwen3"]))
        started = time.monotonic()
        try:
            models, failures = await host.list_models_detailed()
        finally:
            await _close(clients)
    assert time.monotonic() - started < 3
    assert [m.name for m in models] == ["qwen3", "ok/m1"]
    assert sorted(f.split(" (")[0] for f in failures) == ["down: could not list models", "slow: could not list models"]
    assert any("slow did not answer within 0.4 s" in f for f in failures)


async def test_a_listing_without_a_router_has_no_failure_lines(tmp_path: Path) -> None:
    # Bug caught: the plain Ollama run (no `listing`) breaks the new detailed call.
    host, _, clients = _host(tmp_path, {}, ollama=FakeCatalog(["qwen3"]))
    host.catalog = FakeCatalog(["qwen3"])
    assert await host.list_models_detailed() == ([ModelInfo("qwen3")], [])
    await _close(clients)


async def test_ac8_switching_to_a_provider_model_reroutes_the_next_request_and_saves_the_full_name(tmp_path: Path) -> None:
    # Bug caught: `/model fake/m1` asks Ollama's list only (not installed), keeps the old route or saves `m1`.
    with serve_openai(models={"data": [{"id": "m1", "context_length": 3000}]}) as fake:
        host, saved, clients = _host(tmp_path, {"fake": fake.url}, ollama=FakeCatalog(["qwen3"], lengths={"qwen3": 9000}))
        try:
            result = await host.switch_model("fake/m1")
        finally:
            await _close(clients)
    assert result.model == "fake/m1" and result.window == 3000
    assert host.provider.model == "fake/m1" and host.provider.context_window == 3000
    assert saved.keys == [("model", "fake/m1")]
    assert fake.paths().count("/v1/models") >= 1


async def test_switching_back_to_ollama_with_a_prefix_uses_the_plain_name(tmp_path: Path) -> None:
    # Bug caught: `/model ollama/qwen3` is saved and recorded with the prefix, or reported "not installed" for `:latest`.
    with serve_openai() as fake:
        host, saved, clients = _host(tmp_path, {"fake": fake.url}, ollama=FakeCatalog(["qwen3:latest", "other"], lengths={"qwen3:latest": 9000}), model="fake/m1")
        try:
            result = await host.switch_model("ollama/qwen3")
            again = await host.switch_model("qwen3")
        finally:
            await _close(clients)
    assert result.model == "qwen3:latest" and host.provider.model == "qwen3:latest"
    assert saved.keys == [("model", "qwen3:latest")]
    assert [text for _, text in again.notices] == ["Already using qwen3:latest."]
    assert "/v1/models" not in fake.paths()  # an Ollama target asks only Ollama


async def test_a_timeout_names_the_backend_not_ollama(tmp_path: Path) -> None:
    # Bug caught: a provider's slow context lookup is reported as "Ollama did not answer".
    with serve_openai() as fake:
        host, _, clients = _host(tmp_path, {"fake": fake.url}, ollama=FakeCatalog(["qwen3"]))

        async def slow(name: str) -> int | None:
            await asyncio.sleep(60)

        setattr(host.catalog, "context_length", slow)  # noqa: B010
        import src.host.session as session

        original = session.SHOW_TIMEOUT
        session.SHOW_TIMEOUT = 0.05
        try:
            result = await host.switch_model("fake/m1")
        finally:
            session.SHOW_TIMEOUT = original
            await _close(clients)
    warns = [text for level, text in result.notices if level == "warn"]
    assert any("fake did not answer within 0.05 s" in w and "Ollama" not in w for w in warns)


@pytest.mark.parametrize("name", ["fake/zzz"])
async def test_an_unlisted_provider_model_is_not_installed_and_lists_only_that_backend(tmp_path: Path, name: str) -> None:
    # Bug caught (NFR7): a provider switch lists every backend, or accepts a model its provider does not list.
    ollama = FakeCatalog(["qwen3"])
    with serve_openai() as fake, serve_openai() as other:
        host, saved, clients = _host(tmp_path, {"fake": fake.url, "other": other.url}, ollama=ollama)
        try:
            result = await host.switch_model(name)
        finally:
            await _close(clients)
    assert result.model is None and "not installed" in result.notices[0][1] and saved.keys == []
    assert other.requests == []


async def test_the_not_installed_error_lists_each_ollama_model_once(tmp_path: Path) -> None:
    # Bug caught: the `ollama/<name>` aliases the installed check needs are shown too, so every model is listed twice.
    with serve_openai() as fake:
        host, _, clients = _host(tmp_path, {"fake": fake.url}, ollama=FakeCatalog(["qwen3", "other"]))
        try:
            result = await host.switch_model("nope")
        finally:
            await _close(clients)
    assert result.notices == [("error", "Model nope is not installed. Installed: qwen3, other")]


async def test_the_listing_and_every_length_lookup_share_one_models_request(tmp_path: Path) -> None:
    # Bug caught: each context lookup downloads `/models` again (one request per picker row, hundreds on OpenRouter),
    # or the listing carries no length so the picker has to ask per row.
    models = {"data": [{"id": f"m{i}", "context_length": 1000 + i} for i in range(20)]}
    with serve_openai(models=models) as fake:
        host, _, clients = _host(tmp_path, {"fake": fake.url}, ollama=FakeCatalog(["qwen3"]))
        try:
            lengths = await asyncio.gather(*(host.model_length(f"fake/m{i}") for i in range(20)))
            listed, _ = await host.list_models_detailed()
        finally:
            await _close(clients)
    assert lengths == [1000 + i for i in range(20)]
    assert [m.context_length for m in listed if m.name.startswith("fake/")] == [1000 + i for i in range(20)]
    assert fake.paths().count("/v1/models") == 1
