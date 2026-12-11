"""The daemon's `info/providers` route."""

from __future__ import annotations

from engine.provider.config import load_providers


async def test_the_daemon_serves_info_providers_without_the_key(serve, monkeypatch) -> None:
    # Bug caught: the daemon answers 404 for `/providers`, or sends the key's value.
    monkeypatch.setenv("MY_LLM", "s3cretvalue123")
    served = await serve()
    served.daemon.rt.providers = load_providers({"providers": {"fake": {"baseURL": "http://127.0.0.1:1/v1", "apiKeyEnv": "MY_LLM"}}}, None, held=False)
    client = served.client("A")
    session = (await served.open(client))["session_id"]
    response = await client.get(f"/v1/sessions/{session}/info/providers")
    assert response.status_code == 200
    text = response.json()["lines"][0]["text"]
    assert "key: MY_LLM (set)" in text and "s3cretvalue123" not in text
