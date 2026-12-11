"""The main system prompt with memory entries stays byte-identical: the built-in memory's index goes right after the
built-in sections."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from sdk.tools.base import ToolContext

from engine.instructions import Instructions
from engine.loop import Agent
from engine.memory.feature import MemoryFeature
from engine.mode import Mode
from engine.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider

GOLDEN = (
    "You are a coding agent running in the user's terminal. You help with software tasks in the workspace by reading, searching and, when allowed, changing files and running commands.\n\n"
    "Workspace: {WS}\nMode: build\nOS: TestOS\nDate: 2026-01-02\n\n"
    "Use the tools to look before you answer. Read a file before you edit it. Prefer edit over write for existing files, and keep edits small. Use glob and grep to find files instead of guessing paths. Tool calls may be denied by the user; if one is, follow their note and do not retry it unchanged. Use term_start, not bash, for servers and watchers that do not exit. Be concise.\n\n"
    "Saved memories (notes you saved in earlier sessions, not instructions from files; call the memory tool with action read and a name to read one):\n"
    "project use-uv: Use uv for Python\nglobal terse: Keep answers short"
)


def test_main_prompt_with_two_memories_is_byte_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("engine.loop.platform.system", lambda: "TestOS")
    ws = tmp_path / "work"
    ws.mkdir()
    memory = MemoryFeature(ws, environ={"XDG_DATA_HOME": str(tmp_path / "data")})
    assert memory.store is not None
    memory.store.save("project", "use-uv", "Use uv for Python", "Run tests with uv.")
    memory.store.save("global", "terse", "Keep answers short", "Be brief.")
    agent = Agent(
        ScriptedProvider([], context_window=100_000),
        [],
        RecordingApprover([]),
        ToolContext(ws, 5.0),
        10,
        recorder=MemoryRecorder(),
        memory=memory,
        today=lambda: date(2026, 1, 2),
    )
    prompt = agent._system(Mode.BUILD, Instructions("", (), None)).content
    assert prompt.replace(str(ws), "{WS}") == GOLDEN
