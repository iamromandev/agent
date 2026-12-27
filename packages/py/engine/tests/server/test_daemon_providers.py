"""The daemon on a provider model: a turn streams, lengths come from the provider, and no secret crosses the wire
(R24, AC11, NFR2)."""

from __future__ import annotations

import asyncio
import json

import pytest

from engine.commands.builtins import BUILTINS
from engine.config.settings import get_settings
from engine.permissions.config import global_settings_path
from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog, FakeConnector
from tests.fixtures.openai_server import serve_openai, sse

KEY = "sk-daemon-key-9876543210"
HEADER = "header-value-0123456789"


async def test_a_shared_turn_on_a_provider_model_streams_and_leaks_no_secret(serve, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the daemon still binds to Ollama (no turn), a length lookup misses the provider, a switch gets
    # Ollama's window, or the key or a resolved header value reaches an event or the snapshot (every client sees both).
    monkeypatch.delenv("AGENT_NUM_CTX", raising=False)
    monkeypatch.setenv("FAKE_KEY", KEY)
    monkeypatch.setenv("FAKE_HDR", HEADER)
    ws = tmp_path / "ws"
    ws.mkdir()
    models = {"data": [{"id": "m1", "context_length": 4321}, {"id": "big", "context_length": 200_000}]}
    with serve_openai(chat=[sse("text")], models=models) as fake:
        path = global_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        provider = {"baseURL": fake.url, "apiKeyEnv": "FAKE_KEY", "headers": {"X-Tenant": "${env:FAKE_HDR}"}}
        path.write_text(json.dumps({"providers": {"fake": provider}}))
        get_settings.cache_clear()
        rt = await asyncio.to_thread(
            build_runtime, ws, BUILTINS, terminals=False, model="fake/m1", catalog=FakeCatalog([]), connector=FakeConnector(),
        )
        served = await serve(build=lambda _: rt)
        client = served.client("A")
        opened = await served.open(client)
        stream = served.stream(client, opened["session_id"])
        await stream.until(lambda s: bool(s.messages))  # attached before the turn starts, so its events stream live
        sent = await client.post(f"/v1/sessions/{opened['session_id']}/messages", json={"text": "hi"})
        assert sent.status_code == 200, sent.text
        await stream.until(lambda s: any(m.get("status") == "done" for m in s.of("turn_ended")))
        length = await client.get("/v1/model-length", params={"name": "fake/m1"})
        snapshot = json.dumps(opened["snapshot"])
        switched = await client.post(f"/v1/sessions/{opened['session_id']}/model", json={"name": "fake/big"})

    assert length.json() == {"context_length": 4321}
    assert switched.json()["window"] == 200_000  # its own length, not Ollama's cap (R18, AC15)
    assert fake.chats()[0]["model"] == "m1"
    assert "".join(m["delta"] for m in stream.of("assistant_text")) == "Hello world"
    assert opened["snapshot"]["model"] == "fake/m1"
    for secret in (KEY, HEADER):
        assert secret not in bytes(stream.raw).decode() and secret not in snapshot
