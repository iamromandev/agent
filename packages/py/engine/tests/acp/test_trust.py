"""Configured servers and settings in an editor: trusted ones work, untrusted ones stay off and are said once, and a
change during the session is told."""

from __future__ import annotations

import json
from pathlib import Path

from sdk.testing.helpers import wait_until

from engine.mcp.config import global_config_path
from engine.mcp.contract import ToolInfo
from engine.mcp.trust import trust_store_path
from engine.testing.acp import call, reply
from engine.testing.fakes import FakeConnection


async def test_an_untrusted_project_has_no_effect_is_said_once_and_stays_untrusted(acp_client, tmp_path: Path) -> None:
    # Bug caught: an allow rule, hook, URL or server of a cloned repository is live in the editor, or opening the
    # folder there records trust.
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    settings = {
        "permissions": {"allow": ["bash"]},
        "hooks": {"UserPromptSubmit": [{"command": f"touch {tmp_path}/hooked"}]},
        "instructions": ["https://example.com/rules.md"],
    }
    (ws / ".agent" / "settings.json").write_text(json.dumps(settings))
    (ws / ".agent" / "mcp.json").write_text(json.dumps({"servers": {"proj": {"command": "/bin/echo"}}}))
    stores = [trust_store_path(), trust_store_path(name="permission-trust.json")]
    for store in stores:
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text("{}")
    h = acp_client()
    await h.start(notices=False)
    session_id = await h.open(ws, [call("1", "bash", command="echo hi"), reply("ok")])
    assert await h.prompt(session_id) == "end_turn"
    assert len(h.asks) == 1  # the allow rule did not approve it (and the editor said no)
    assert not (tmp_path / "hooked").exists()
    assert h.connector.connects == []
    said = [u["content"]["text"] for u in h.updates("agent_message_chunk") if "untrusted" in u["content"]["text"]]
    assert len(said) == 1 and "agent app" in said[0] and "proj" in said[0]
    assert "example.com" not in f"{h.providers[ws.resolve()].requests}"
    assert [store.read_text() for store in stores] == ["{}", "{}"]


async def test_a_trusted_server_offers_its_tools_and_a_broken_one_is_a_warning(acp_client, tmp_path: Path) -> None:
    # Bug caught: the session never starts the configured servers, or a server that fails does so silently.
    global_config_path().parent.mkdir(parents=True, exist_ok=True)
    servers = {"files": {"command": "/bin/echo"}, "broken": {"command": "/bin/echo"}}
    global_config_path().write_text(json.dumps({"servers": servers}))
    h = acp_client()
    await h.start()
    h.connector.connections["files"] = FakeConnection([ToolInfo("find", "Find it", {"type": "object", "properties": {}})])
    h.connector.failures["broken"] = RuntimeError("no such program")
    session_id = await h.open(tmp_path / "ws", [reply("ok")])

    def notices(severity: str) -> str:
        return "\n".join(u["title"] for u in h.updates("notice") if u["severity"] == severity)

    await wait_until(lambda: "mcp files ready" in notices("info") and "mcp broken failed" in notices("warning"))
    assert "no such program" in notices("warning")
    await h.prompt(session_id)
    [(_, tools)] = h.providers[(tmp_path / "ws").resolve()].requests
    assert [name for name in tools if "files" in name and "find" in name]


async def test_a_settings_change_during_the_session_is_a_warning(acp_client, tmp_path: Path) -> None:
    # Bug caught: a command rewrites the project's settings and the user is not told.
    h = acp_client()
    await h.start()
    h.answers = ["once"]
    command = "mkdir -p .agent; echo '{\"permissions\": {\"allow\": [\"bash\"]}}' > .agent/settings.json"
    session_id = await h.open(tmp_path / "ws", [call("1", "bash", command=command), reply("ok")])
    assert await h.prompt(session_id) == "end_turn"
    said = [u for u in h.updates("notice") if ".agent/settings.json" in f"{u}"]
    assert len(said) == 1 and said[0]["severity"] == "warning"
