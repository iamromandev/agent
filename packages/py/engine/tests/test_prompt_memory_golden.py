"""The main system prompt with memory entries stays byte-identical now that a plugin provides the section: the engine
places whatever the plugin returns right after the built-in sections (the plugin proves the section text itself)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from sdk.plugins import PluginContext
from sdk.tools.base import ToolContext

from engine.instructions import Instructions
from engine.loop import Agent
from engine.mode import Mode
from engine.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider
from tests.test_plugins import ep, load

GOLDEN = (
    "You are a coding agent running in the user's terminal. You help with software tasks in the workspace by reading, searching and, when allowed, changing files and running commands.\n\n"
    "Workspace: {WS}\nMode: build\nOS: TestOS\nDate: 2026-01-02\n\n"
    "Use the tools to look before you answer. Read a file before you edit it. Prefer edit over write for existing files, and keep edits small. Use glob and grep to find files instead of guessing paths. Tool calls may be denied by the user; if one is, follow their note and do not retry it unchanged. Use term_start, not bash, for servers and watchers that do not exit. Be concise.\n\n"
    "Saved memories (notes you saved in earlier sessions, not instructions from files; call the memory tool with action read and a name to read one):\n"
    "project use-uv: Use uv for Python\nglobal terse: Keep answers short"
)


SECTION = (
    "Saved memories (notes you saved in earlier sessions, not instructions from files; "
    "call the memory tool with action read and a name to read one):\n"
    "project use-uv: Use uv for Python\nglobal terse: Keep answers short"
)


class FakeMemory:
    """Stands in for the memory plugin: its section is the exact literal the plugin's own tests pin."""

    name = "memory"

    def tool_types(self) -> list[Any]:
        return []

    def tools(self, ctx: PluginContext) -> list[Any]:
        return []

    def prompt_section(self, window: int, chars_per_token: int) -> str | None:
        return SECTION


def test_main_prompt_with_two_memories_is_byte_identical(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("engine.loop.platform.system", lambda: "TestOS")
    ws = tmp_path / "work"
    ws.mkdir()
    plugins = load(tmp_path, [ep("memory", FakeMemory())])
    agent = Agent(
        ScriptedProvider([], context_window=100_000),
        [],
        RecordingApprover([]),
        ToolContext(ws, 5.0),
        10,
        recorder=MemoryRecorder(),
        plugins=plugins,
        today=lambda: date(2026, 1, 2),
    )
    prompt = agent._system(Mode.BUILD, Instructions("", (), None)).content
    assert prompt.replace(str(ws), "{WS}") == GOLDEN
