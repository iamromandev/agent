"""The runtime builds one config watch and guard and gives them to the agent, the hook runner and the rules."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from core.engine.configwatch import Cause
from core.runtime import build_runtime
from core.testing.fakes import FakeCatalog, ScriptedProvider


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    return ws.resolve()














def _global_config(allow: list[str], servers: dict[str, object], hooks: dict[str, object] | None = None) -> Path:
    config = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
    config.mkdir(parents=True, exist_ok=True)
    body: dict[str, object] = {"permissions": {"allow": allow}}
    if hooks is not None:
        body["hooks"] = hooks
    (config / "settings.json").write_text(json.dumps(body))
    (config / "mcp.json").write_text(json.dumps({"servers": servers}))
    return config


def _set_marker() -> None:
    from core.engine.configguard import GlobalMarker, marker_path

    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])




def _global_extras(monkeypatch: pytest.MonkeyPatch) -> None:
    """A global keepEnv, a deny rule and one global command, skill, agent and workflow."""
    from core.engine.workflows.loader import builtin_dir

    config = _global_config(["bash(ls)"], {})
    body = {"permissions": {"allow": ["bash(ls)"], "deny": ["bash(rm*)"]}, "guardrails": {"keepEnv": ["MY_TOKEN"]}}
    (config / "settings.json").write_text(json.dumps(body))
    (config / "commands").mkdir()
    (config / "commands" / "gc.md").write_text("do it")
    (config / "skills" / "gs").mkdir(parents=True)
    (config / "skills" / "gs" / "SKILL.md").write_text("---\ndescription: a skill\n---\nbody")
    (config / "agents").mkdir()
    (config / "agents" / "ga.md").write_text("---\ndescription: an agent\n---\nYou are it.")
    (config / "workflows").mkdir()
    (config / "workflows" / "gw.json").write_bytes((builtin_dir() / "reel.json").read_bytes())
    monkeypatch.setenv("MY_TOKEN", "s3cr3t-value-123")








def test_the_runtimes_own_trust_decisions_are_not_changes(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    (ws / ".agent" / "settings.json").write_text(json.dumps({"permissions": {"allow": ["bash(ls)"]}}))
    rt = build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog())
    seen: list[str] = []
    rt.config_guard.listeners.append(seen.append)

    rt.permissions.rules.trust_project()  # writes permission-trust.json
    rt.config_watch.check(Cause.background())
    asyncio.run(rt.close())

    assert seen == [] and rt.permissions.rules.project_trusted
