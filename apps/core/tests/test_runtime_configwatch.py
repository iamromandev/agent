"""The runtime builds one config watch and guard and gives them to the agent, the hook runner and the rules."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from core.engine.configwatch import Cause
from core.runtime import build_runtime
from core.testing.fakes import FakeCatalog, ScriptedProvider


def _workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    return ws.resolve()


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
