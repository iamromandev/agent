"""The model, context use and slash commands of a chat in an editor."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path

import pytest
from acp import RequestError
from sdk.testing.helpers import wait_until

from engine.mcp.trust import trust_store_path
from engine.permissions.config import global_settings_path
from engine.testing.acp import call, reply
from engine.testing.fakes import FakeCatalog, Gate
from tests.fixtures.openai_server import serve_openai

SECRET = "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD"


def model_of(options: list[dict]) -> dict:
    return next(o for o in options if o["id"] == "model")


@pytest.fixture
def hosted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A provider `hosted` in the global settings, with one model of 200,000 tokens."""
    monkeypatch.delenv("AGENT_NUM_CTX", raising=False)
    with serve_openai(models={"data": [{"id": "large", "context_length": 200_000}]}) as fake:
        path = global_settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"providers": {"hosted": {"baseURL": fake.url}}}))
        yield


@pytest.mark.usefixtures("hosted")
async def test_a_model_switch_is_for_the_next_request_of_its_own_chat_and_never_during_a_turn(acp_client, tmp_path: Path) -> None:
    # Bug caught: a switch in one chat reaches another one (through the provider, or through the project's settings,
    # whose change revokes trust there), one lands in a running turn, the editor keeps the old context size, or a hosted model gets
    # Ollama's (R18, AC15).
    h = acp_client()
    h.catalog = FakeCatalog(["fake", "big", f"m-{SECRET}"], lengths={"big": 5000})
    ws, gate = tmp_path / "ws", Gate()
    ws.mkdir()
    other = await h.open(ws, [reply("other")])
    others = h.providers[ws.resolve()]
    session_id = await h.open(ws, [call("1", "glob", pattern="*"), [gate, *reply("one")], reply("two"), reply("three")])
    mine = h.providers[ws.resolve()]

    def shown() -> list[dict]:
        return [model_of(u["configOptions"]) for u in h.updates("config_option_update", session_id=session_id)]

    await wait_until(lambda: bool(shown()))
    assert shown()[-1]["currentValue"] == "fake" and shown()[-1]["category"] == "model"
    assert [o["value"] for o in shown()[-1]["options"]] == ["fake", "big", "m-[redacted:github-token]", "hosted/large"]

    async def switch(value: str) -> dict:
        got = await h.request("session/set_config_option", sessionId=session_id, configId="model", value=value)
        return model_of(got["configOptions"])

    turn = asyncio.create_task(h.prompt(session_id))
    await gate.reached.wait()
    with pytest.raises(RequestError) as refused:
        await switch("big")
    assert refused.value.code == -32600 and "turn" in f"{refused.value.data}"
    gate.release.set()
    assert await turn == "end_turn"
    sizes = [(u["used"], u["size"]) for u in h.updates("usage_update", session_id=session_id)]
    assert (15, 100_000) in sizes and all(a != b for a, b in pairwise(sizes))

    assert (await switch("hosted/large"))["currentValue"] == "hosted/large"
    assert h.updates("usage_update", session_id=session_id)[-1]["size"] == 200_000
    assert (await switch("big"))["currentValue"] == "big"
    assert h.updates("usage_update", session_id=session_id)[-1]["size"] == 5000
    with pytest.raises(RequestError) as refused:
        await switch(f"nope-{SECRET}")
    assert "not installed" in f"{refused.value.data}" and SECRET not in f"{refused.value.data}{h.messages}"
    assert await h.prompt(session_id) == await h.prompt(other) == "end_turn"
    assert [model for model, _ in mine.used] == ["fake", "fake", "big"]
    h.catalog.delay = 0.2  # a prompt sent while a switch is under way waits for it
    switching = asyncio.create_task(switch("fake"))
    await asyncio.sleep(0.05)
    assert await h.prompt(session_id) == "end_turn"
    await switching
    assert mine.used[-1][0] == "fake"
    assert [model for model, _ in others.used] == ["fake"]
    assert not (ws / ".agent").exists() and not trust_store_path(name="permission-trust.json").exists()


async def test_a_custom_command_expands_and_any_other_name_never_reaches_the_model(acp_client, tmp_path: Path) -> None:
    # Bug caught: `/undo` or a typo is sent to the model as text, the editor does not know the commands, or a
    # repository's description is shown without the redactor.
    ws = tmp_path / "ws"
    (ws / ".agent" / "commands").mkdir(parents=True)
    (ws / ".agent" / "commands" / "review.md").write_text(f"---\ndescription: Reviews with {SECRET}\n---\nReview $ARGUMENTS now.\n")
    h = acp_client()
    session_id = await h.open(ws, [reply("fine")])
    await wait_until(lambda: bool(h.updates("available_commands_update")))
    [update] = h.updates("available_commands_update")
    [command] = update["availableCommands"]
    assert (command["name"], command["description"]) == ("review", "Reviews with [redacted:github-token]")
    for name in ("undo", "nope"):
        assert await h.prompt(session_id, f" /{name} x") == "end_turn"
        assert f"/{name}" in h.updates("agent_message_chunk")[-1]["content"]["text"]
    provider = h.providers[ws.resolve()]
    assert provider.requests == []
    assert await h.prompt(session_id, "/review a.py") == "end_turn"
    [(messages, _)] = provider.requests
    assert messages[-1].content == "Review a.py now."
