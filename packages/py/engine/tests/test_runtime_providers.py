"""Launch wiring of the providers: routing of the launch model, warnings, held providers, no needless requests,
secret names in the guardrails (AC4, AC6, AC16, AC18, NFR1, NFR7)."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from sdk.provider import Message, TextDelta
from sdk.tools.base import ToolContext, ToolResult

from engine.approval import NonInteractiveApprover
from engine.config.settings import get_settings
from engine.mcp.trust import trust_store_path
from engine.permissions.config import global_settings_path
from engine.provider.connected import Connected, ConnectedStore
from engine.provider.keys import Secret
from engine.runtime import Runtime, build_runtime
from engine.testing.fakes import FakeCatalog
from engine.tools.fs import EditTool, ReadTool, WriteTool
from engine.tools.search import GrepTool
from tests.fixtures.openai_server import FakeOpenAI, serve_openai, sse

DEFAULT = "qwen2.5:7b-instruct"
KEY = "fake-key-0123456789"


@pytest.fixture
def fake() -> Iterator[FakeOpenAI]:
    with serve_openai() as server:
        yield server


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    (root / ".agent").mkdir(parents=True)
    return root.resolve()


def _global(providers: dict) -> None:
    path = global_settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"providers": providers}))


def _launch(workspace: Path, catalog: FakeCatalog | None = None, **kwargs: object) -> Runtime:
    get_settings.cache_clear()
    rt = build_runtime(workspace, set(), terminals=False, catalog=catalog or FakeCatalog([DEFAULT]), **kwargs)  # ty: ignore[invalid-argument-type]
    return rt


def _close(rt: Runtime) -> None:
    asyncio.run(rt.close())
    rt.kill_all()


def test_nfr1_the_key_variable_is_stripped_from_children_and_redacted(
    workspace: Path, fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the runtime builds the guard without the providers' secret names, so `bash` sees the key.
    monkeypatch.setenv("MY_LLM", "s3cretvalue123")
    _global({"fake": {"baseURL": fake.url, "apiKeyEnv": "MY_LLM"}})
    rt = _launch(workspace)
    try:
        assert "MY_LLM" not in rt.guard.env.filter(os.environ)
        assert rt.guard.redactor.redact("s3cretvalue123")[0] == "[redacted:env:MY_LLM]"
    finally:
        _close(rt)


@pytest.mark.parametrize(("num_ctx", "windows"), [(None, [200_000, 32_768, 8192]), ("16000", [16_000, 16_000, 16_000])])
def test_the_launch_model_gets_the_window_of_its_kind(
    workspace: Path, fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch, num_ctx: str | None, windows: list[int]
) -> None:
    # Bug caught (AC15): the launch caps a hosted model at the 8,192 nobody asked for, or takes the default for a set
    # value and lifts the cap the user chose.
    monkeypatch.delenv("AGENT_NUM_CTX", raising=False)
    if num_ctx is not None:
        monkeypatch.setenv("AGENT_NUM_CTX", num_ctx)
    fake.models = {"data": [{"id": "big", "context_length": 200_000}, {"id": "bare"}]}
    _global({"fake": {"baseURL": fake.url}})
    found = []
    for model in ("fake/big", "fake/bare", "long"):
        rt = _launch(workspace, FakeCatalog(["long"], lengths={"long": 32_768}), model=model)
        found.append(rt.provider.context_window)
        agent = rt.agent_factory(NonInteractiveApprover())
        assert agent.windows is rt.windows  # what an agent file's own model is sized by
        agent.close()
        _close(rt)
    assert found == windows


@pytest.mark.parametrize("name", ["ollama/x", "mannix/llama3"])
def test_without_a_provider_the_launch_asks_ollama_for_the_name_as_written(workspace: Path, name: str) -> None:
    # Bug caught (NFR5): a run with no provider warns about a missing one, or strips a namespace from the name.
    catalog = FakeCatalog([name], lengths={name: 4096})
    rt = _launch(workspace, catalog, model=name)
    _close(rt)
    assert (rt.provider.model, rt.provider.context_window, catalog.length_calls) == (name, 4096, [name])
    assert rt.warnings == ()


def _connect(workspace: Path, name: str, url: str) -> Path:
    path = trust_store_path(name="providers.json")
    ConnectedStore(path, workspace).save(Connected(name, url, Secret(KEY)), lambda: None)
    return path


@pytest.mark.parametrize("hand_written", [False, True])
def test_a_connected_provider_works_at_launch_and_its_key_goes_only_to_its_own_address(
    workspace: Path, fake: FakeOpenAI, hand_written: bool
) -> None:
    # Bug caught (R10, R15, AC8): `--model` can't use a connected provider, its key is known only to the request, or a
    # hand-written entry of the same name gets the key.
    _connect(workspace, "mine", "https://c.example/v1" if hand_written else fake.url)
    _global({"mine": {"baseURL": fake.url} if hand_written else {"models": {"m1": {"context": 5000}}}})
    fake.chat = [sse("text")]
    rt = _launch(workspace, model="mine/m1")

    async def ask() -> str:
        events = [event async for event in rt.provider.stream([Message("user", "hi")], [])]
        await rt.close()
        return "".join(event.text for event in events if isinstance(event, TextDelta))

    try:
        assert asyncio.run(ask()) == "Hello world"
    finally:
        rt.kill_all()
    sent = {request.headers.get("authorization") for request in fake.requests}
    assert sent == ({None} if hand_written else {f"Bearer {KEY}"})
    assert rt.guard.redactor.redact(KEY)[0] == "[redacted:env:MINE_API_KEY]"
    assert len(rt.warnings) == hand_written and KEY not in repr(rt.providers)
    if not hand_written:
        assert rt.provider.context_window == 5000


def test_a_refused_file_is_one_warning_and_the_app_starts(workspace: Path) -> None:
    # Bug caught (R11, AC9): a file others can read stops the launch, is used anyway, or is refused without a word; or
    # its key, which a command can still read, is shown (R21).
    _connect(workspace, "mine", "https://c.example/v1").chmod(0o644)
    rt = _launch(workspace)
    _close(rt)
    assert rt.providers.specs == () and len(rt.warnings) == 1 and "chmod 600" in rt.warnings[0]
    assert rt.guard.redactor.redact(KEY)[0] == "[redacted:env:MINE_API_KEY]"


def test_an_address_that_cannot_be_used_is_a_warning_and_the_app_starts(workspace: Path) -> None:
    # Bug caught (R11): the HTTP library raises while the launch builds its clients, and the app never opens.
    path = _connect(workspace, "mine", "https://c.example/v1")
    path.write_text(path.read_text().replace("c.example", "\u200bc.example"))
    _global({"own": {"baseURL": "https://\u200bo.example/v1"}, "good": {"baseURL": "https://g.example/v1"}})
    rt = _launch(workspace)
    _close(rt)
    assert [spec.name for spec in rt.providers.specs] == ["good"]
    assert [("providers.own" in w, "mine: " in w, "invisible" in w) for w in rt.warnings] == [(True, False, True), (False, True, True)]


async def test_no_tool_reads_or_writes_the_file_of_the_connected_providers(workspace: Path) -> None:
    # Bug caught (R22, AC19): the model reads the keys, or the copy a write leaves for a moment.
    path = await asyncio.to_thread(_connect, workspace, "mine", "https://c.example/v1")
    copy = path.with_name(".providers-abc123.tmp")
    copy.write_text(KEY)
    rt = await asyncio.to_thread(_launch, workspace)
    try:
        ctx = ToolContext(workspace, 5.0, guard=rt.guard)
        ssh = Path.home() / ".ssh" / "id_rsa"
        for target in (path, copy):
            for tool, args in (
                (ReadTool(), {}),
                (GrepTool(), {"pattern": "key"}),
                (WriteTool(), {"content": "x"}),
                (EditTool(), {"old_string": "a", "new_string": "b"}),
            ):
                result = await tool.prepare({"path": str(target), **args}, ctx)
                known = await tool.prepare({"path": str(ssh), **args}, ctx)
                assert isinstance(result, ToolResult) and result.is_error and result == known, tool.name
            assert rt.guard.paths.is_protected(target)
    finally:
        await rt.close()
