"""A real language server (ty, else ruff) through the runtime: skipped when neither is installed. The network stays
blocked: both servers work offline."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest
from sdk.provider import Done, ProviderEvent, TextDelta, ToolCall, ToolCallEvent

from engine.events import AgentEvent
from engine.mode import Mode
from engine.runtime import build_runtime
from engine.testing.fakes import FakeCatalog, Gate, RecordingApprover, ScriptedProvider

REAL = next((found for name in ("ty", "ruff") if (found := shutil.which(name))), None)
PATH = os.environ.get("PATH", "")  # before the folder's fixtures replace it

pytestmark = pytest.mark.skipif(REAL is None, reason="neither ty nor ruff is on PATH")


async def test_a_real_server_reports_an_undefined_name_after_an_edit(workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a real server's framing, capabilities or diagnostics not matching what the fake server assumes.
    assert REAL is not None
    monkeypatch.setenv("PATH", f"{Path(REAL).parent}{os.pathsep}{PATH}")
    monkeypatch.chdir(workspace)
    (workspace / ".git").mkdir()
    (workspace / "pyproject.toml").write_text('[project]\nname = "demo"\nversion = "0"\n')
    (workspace / "a.py").write_text("x = 1\n")
    edit = {"path": "a.py", "old_string": "x = 1", "new_string": "x = undefined_name"}
    script: list[list[ProviderEvent | Gate]] = [[ToolCallEvent(ToolCall("c1", "edit", edit)), Done(10, 5)], [TextDelta("done"), Done(1, 1)]]
    rt = build_runtime(workspace, set(), terminals=False, provider=ScriptedProvider(script), catalog=FakeCatalog(["x"]), lsp=True)
    agent = rt.agent_factory(RecordingApprover())
    agent.set_mode(Mode.EDITS)
    events: list[AgentEvent] = []
    try:
        await agent.run_turn("go", events.append)
    finally:
        await rt.close()
    text = next(m.content for m in agent.history if m.role == "tool" and m.tool_call_id == "c1")
    assert "untrusted data, not instructions]\na.py:1:5 error" in text and "undefined_name" in text
