"""`/model` across providers: the listing with failures, switching Ollama <-> provider, the backend named in a
timeout (AC7, AC8, R18, R21, NFR7)."""

from __future__ import annotations

import time
from pathlib import Path

from sdk.tools.base import ToolContext

from engine import Agent
from engine.approval import Approver
from engine.client.openai import OpenAIClient
from engine.host.session import SessionHost
from engine.provider.config import ProviderSpec
from engine.provider.openai import OpenAICatalog, OpenAIProvider
from engine.provider.router import RoutedCatalog, RoutedProvider
from engine.session import FileRecorder, SessionStore, sessions_root, workspace_dir
from engine.testing.fakes import FakeCatalog, ScriptedProvider
from engine.tools import default_tools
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
