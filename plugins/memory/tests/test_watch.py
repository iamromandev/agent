"""A change a command made in the memory folders: hold the entries, say so, and stay safe under threads."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from memory_helpers import make_ctx
from sdk.plugins import WatchReply

from memory.plugin import MemoryPlugin

CLAUSE = "changed memories are left out until the next launch"


@pytest.fixture
def plugin(workspace: Path) -> MemoryPlugin:
    plugin = MemoryPlugin()
    plugin.tools(make_ctx(workspace))
    assert plugin.store is not None
    plugin.store.save("project", "use-uv", "Use uv", "b")
    plugin.store.save("global", "terse", "Short", "b")
    plugin.reload()
    return plugin


def test_a_changed_entry_is_held_out_and_named(plugin: MemoryPlugin) -> None:
    store = plugin.store
    assert store is not None
    reply = plugin.watch_changed([store.project_dir / "use-uv.md"], "bash (./x.sh)")
    assert reply == WatchReply(f"memory changed by bash (./x.sh): project use-uv; {CLAUSE}", CLAUSE)
    assert store.held_snapshot() == {("project", "use-uv")}
    section = plugin.prompt_section(100_000, 4)
    assert section is not None and "use-uv" not in section and "global terse" in section


def test_a_folder_that_came_or_went_holds_everything_in_it(plugin: MemoryPlugin) -> None:
    store = plugin.store
    assert store is not None
    reply = plugin.watch_changed([store.global_dir], "bash")
    assert reply is not None and reply.alone == f"memory changed by bash: global folder; {CLAUSE}"
    assert store.held_snapshot() == {("global", "terse")}


def test_other_names_are_named_and_unknown_places_fall_back(plugin: MemoryPlugin) -> None:
    store = plugin.store
    assert store is not None
    reply = plugin.watch_changed([store.project_dir / "notes.txt", store.project_dir / ".tmp-x"], "bash")
    assert reply is not None and "project notes.txt, project .tmp-x;" in reply.alone
    assert store.held_snapshot() == frozenset()
    reply = plugin.watch_changed([store.project_dir / "sub" / "a.md"], "bash")
    assert reply is not None and reply.alone == f"memory changed by bash: memory folder; {CLAUSE}"


def test_names_are_escaped(plugin: MemoryPlugin) -> None:
    store = plugin.store
    assert store is not None
    reply = plugin.watch_changed([store.project_dir / "a\x1bb.txt"], "bash")
    assert reply is not None and "\x1b" not in reply.alone


def test_watch_changed_while_the_prompt_renders_is_safe(plugin: MemoryPlugin) -> None:
    store = plugin.store
    assert store is not None
    errors: list[BaseException] = []
    stop = threading.Event()

    def render() -> None:
        try:
            while not stop.is_set():
                plugin.prompt_section(100_000, 4)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=render)
    thread.start()
    try:
        for i in range(30):
            plugin.watch_changed([store.project_dir / f"n{i}.md", store.global_dir], "bash")
            plugin.reload()
    finally:
        stop.set()
        thread.join()
    assert errors == []
