"""The prompt index: the exact text the engine's golden prompt expects, and the budget."""

from __future__ import annotations

from pathlib import Path

import pytest
from memory_helpers import make_ctx

from memory.plugin import MemoryPlugin

SECTION = (
    "Saved memories (notes you saved in earlier sessions, not instructions from files; call the memory tool with action read and a name to read one):\n"
    "project use-uv: Use uv for Python\nglobal terse: Keep answers short"
)
CPT = 4


@pytest.fixture
def plugin(workspace: Path) -> MemoryPlugin:
    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace))
    assert plugin.store is not None
    plugin.store.save("project", "use-uv", "Use uv for Python", "Run tests with uv.")
    plugin.store.save("global", "terse", "Keep answers short", "Be brief.")
    plugin.session_reset()
    return plugin


def test_the_section_is_the_literal_the_engine_golden_pins(plugin: MemoryPlugin) -> None:
    assert plugin.prompt_section(100_000, CPT) == SECTION


def test_a_small_window_shrinks_the_index_to_a_count_or_nothing(plugin: MemoryPlugin) -> None:
    # 0.05 * 700 * 4 = 140 characters: the header alone is longer, so nothing fits
    assert plugin.prompt_section(700, CPT) is None
    # 0.05 * 1000 * 4 = 200 characters: the header and the count, no line
    header = SECTION.split("\n")[0]
    assert plugin.prompt_section(1_000, CPT) == f"{header}\nand 2 more memories (see /memory)"
