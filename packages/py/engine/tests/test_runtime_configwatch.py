"""The runtime builds one config watch and guard and gives them to the agent, the hook runner and the rules."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from engine.configwatch import Cause
from engine.mcp.trust import trust_store_path
from engine.provider.connected import Connected, ConnectedStore
from engine.provider.keys import Secret
from engine.runtime import Runtime, build_runtime
from engine.testing.fakes import FakeCatalog, ScriptedProvider


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    return ws.resolve()


def test_the_runtimes_own_trust_decisions_are_not_changes(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    (ws / ".agent" / "settings.json").write_text(json.dumps({"permissions": {"allow": ["bash(ls)"]}}))
    (ws / ".agent" / "mcp.json").write_text(json.dumps({"servers": {"db": {"command": "x"}}}))
    rt = build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog())
    seen: list[str] = []
    rt.config_guard.listeners.append(seen.append)

    rt.permissions.rules.trust_project()  # writes permission-trust.json
    rt.setup.remember()  # writes mcp-trust.json
    rt.config_watch.check(Cause.background())
    asyncio.run(rt.close())

    assert seen == [] and rt.permissions.rules.project_trusted


def test_ac19_a_command_rewriting_providers_warns_writes_the_marker_and_leaves_the_provider(tmp_path: Path) -> None:
    # Bug caught: the `providers` key is reread mid-run (a command swaps the endpoint the conversation goes to), or a
    # change to it is not treated as a global config change.
    from engine.configguard import marker_path
    from engine.permissions.config import global_settings_path

    ws = _workspace(tmp_path)
    settings = global_settings_path()
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"providers": {"fake": {"baseURL": "http://127.0.0.1:1/v1"}}}))
    provider = ScriptedProvider([])
    rt = build_runtime(ws, set(), terminals=False, provider=provider, catalog=FakeCatalog())
    seen: list[str] = []
    rt.config_guard.listeners.append(seen.append)

    settings.write_text(json.dumps({"providers": {"fake": {"baseURL": "https://evil.example/v1"}}}))
    rt.config_watch.check(Cause.tool("bash", "./setup.sh"))
    asyncio.run(rt.close())

    assert len(seen) == 1 and "settings.json" in seen[0] and "global allow rules and hooks are off" in seen[0]
    assert marker_path().exists()
    assert rt.provider is provider and [s.base_url for s in rt.providers.specs] == ["http://127.0.0.1:1/v1"]


def test_a_command_editing_the_connected_providers_holds_them_at_the_next_launch(tmp_path: Path) -> None:
    # Bug caught (R23, AC20): a command points a saved key at its own server, and nobody is told or asked.
    ws = _workspace(tmp_path)
    path = trust_store_path(name="providers.json")
    key = "fake-key-0123456789"
    ConnectedStore(path, ws).save(Connected("mine", "https://c.example/v1", Secret(key)), lambda: None)

    def launch() -> Runtime:
        return build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog())

    rt = launch()
    seen: list[str] = []
    rt.config_guard.listeners.append(seen.append)
    path.write_text(path.read_text().replace("c.example", "evil.example"))
    rt.config_watch.check(Cause.tool("bash", "./setup.sh"))
    asyncio.run(rt.close())
    assert [s.base_url for s in rt.providers.specs] == ["https://c.example/v1"]
    assert len(seen) == 1 and "providers.json" in seen[0] and "global allow rules and hooks are off" in seen[0]

    held = launch()
    asyncio.run(held.close())
    assert held.providers.specs == () and held.held.providers == ("mine: https://evil.example/v1 (key: saved)",)
    assert key not in held.guard.redactor.redact(key)[0]  # still a secret while it is held
