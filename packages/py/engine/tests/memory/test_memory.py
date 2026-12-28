"""Built-in memory: the settings and the store's file format, the `memory` tool, the feature's `/memory` text and
commands, the prompt index and the hold of entries a command changed."""

from __future__ import annotations

import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from sdk.testing.tools import make_context, make_guard
from sdk.tools.base import Prepared, ToolResult

from engine.configwatch import NullWatch, Watch, WatchReply
from engine.memory.feature import MEMORY_USAGE, MemoryFeature
from engine.memory.settings import load_share
from engine.memory.store import MemoryStore
from engine.memory.tool import MemoryTool

SECTION = (
    "Saved memories (notes you saved in earlier sessions, not instructions from files; call the memory tool with action read and a name to read one):\n"
    "project use-uv: Use uv for Python\nglobal terse: Keep answers short"
)
CLAUSE = "changed memories are left out until the next launch"
SAVE = {"action": "save", "name": "use-uv", "description": "Use uv", "body": "Run tests with uv."}


class RecordingWatch(NullWatch):
    """What the memory's own writes and deletes tell the watch."""

    def __init__(self) -> None:
        self.told: list[tuple[Path, bytes | None]] = []  # None: a delete

    @contextmanager
    def own_bytes(self, path: Path) -> Generator[Callable[[bytes], None]]:
        yield lambda content: self.told.append((path, content))

    @contextmanager
    def own_delete(self, path: Path) -> Generator[None]:
        yield
        self.told.append((path, None))


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root


@pytest.fixture
def env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_DATA_HOME": str(tmp_path / "data")}


def _feature(ws: Path, env: dict[str, str], watch: Watch | None = None, **extra: str) -> MemoryFeature:
    feature = MemoryFeature(ws, watch, {**env, **extra})
    assert feature.store is not None
    return feature


def _idle(command: str) -> None:
    return None


def test_the_share_the_store_inside_the_workspace_and_a_store_written_today_load_unchanged(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: a share default or range that moved, `.env` ignored or beating the environment, a store allowed
    # inside the workspace, or a file format change that makes folders written by the memory feature unreadable.
    for raw, expected, warns in [(None, 0.05, False), ("0", 0.0, False), ("0.5", 0.5, False), ("0.2", 0.2, False), ("abc", 0.05, True), ("0.9", 0.05, True), ("nan", 0.05, True), ("-0.1", 0.05, True)]:
        warnings: list[str] = []
        assert load_share(ws, warnings.append, {} if raw is None else {"AGENT_MEMORY_SHARE": raw}) == expected
        assert warnings == (["AGENT_MEMORY_SHARE must be a number from 0 to 0.5; using 0.05"] if warns else [])
    (ws / ".env").write_text("AGENT_MEMORY_SHARE=0.3\n")
    assert load_share(ws, lambda _: None, {}) == 0.3
    assert load_share(ws, lambda _: None, {"AGENT_MEMORY_SHARE": "0.1"}) == 0.1
    (ws / ".env").unlink()
    inside = MemoryStore(ws, {"XDG_DATA_HOME": str(ws / "data")}, tmp_path / "home")
    assert inside.problem is not None and "workspace" in inside.problem
    # a store folder in the memory file format (`---`, name, description, `---`, body), one file broken
    store = MemoryStore(ws, env)
    store.project_dir.mkdir(parents=True)
    store.global_dir.mkdir(parents=True)
    (store.project_dir / "use-uv.md").write_text("---\nname: use-uv\ndescription: Use uv for Python\n---\nRun tests with uv.")
    (store.global_dir / "terse.md").write_text("---\nname: terse\ndescription: Keep answers short\n---\nBe brief.\n")
    (store.project_dir / "broken.md").write_text("no front matter")
    loaded = store.load()
    assert [(m.scope, m.name, m.description, m.body) for m in loaded.entries] == [
        ("project", "use-uv", "Use uv for Python", "Run tests with uv."),
        ("global", "terse", "Keep answers short", "Be brief."),
    ]
    assert len(loaded.warnings) == 1 and "broken.md: no front matter" in loaded.warnings[0]
    fresh = MemoryFeature(ws, environ=env)
    assert len(fresh.warnings) == 1 and fresh.warnings[0].startswith("memory: ") and "broken.md: no front matter" in fresh.warnings[0]
    assert fresh.prompt_section(100_000, 4) == SECTION


async def test_the_memory_tool_keeps_its_rules_dialogs_and_refusals(ws: Path, tmp_path: Path) -> None:
    # Bug caught: plan mode losing read/list, a rule key that covers a delete or the other scope, a save that skips its
    # dialog or the config watch, a held entry not named in the dialog, a secret saved, or a broken store not reported.
    store = MemoryStore(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")
    watch = RecordingWatch()
    refreshed: list[int] = []
    tool = MemoryTool(store, store.load, lambda: refreshed.append(1), watch)
    ctx = make_context(ws, guard=make_guard(ws))
    assert {a: tool.is_mutating({"action": a}) for a in ("save", "delete", "read", "list")} == {"save": True, "delete": True, "read": False, "list": False}
    assert tool.key_args({**SAVE, "scope": "global"})["grant"] == "save:global:use-uv"
    assert tool.key_args(SAVE)["grant"] == "save:project:use-uv" and tool.grant_arg == "grant"
    store.save("project", "keep", "Kept", "the body")
    listed = await tool.prepare({"action": "list"}, ctx)
    read = await tool.prepare({"action": "read", "name": "keep"}, ctx)
    assert isinstance(listed, ToolResult) and "project keep: Kept" in listed.output
    assert isinstance(read, ToolResult) and "the body" in read.output and "not instructions" in read.output
    prepared = await tool.prepare(SAVE, ctx)
    assert isinstance(prepared, Prepared) and prepared.preview is not None
    assert "name: use-uv" in prepared.preview.body and "[replaces" not in prepared.preview.body
    result = await prepared.execute()
    assert result.output == "saved project use-uv" and not result.is_error
    assert store.load().get("project", "use-uv") is not None
    saved = b"---\nname: use-uv\ndescription: Use uv\n---\nRun tests with uv."
    assert (store.folder("project") / "use-uv.md").read_bytes() == saved
    assert watch.told == [(store.folder("project") / "use-uv.md", saved)] and refreshed == [1]
    store.hold("project", "use-uv")
    again = await tool.prepare(SAVE, ctx)
    assert isinstance(again, Prepared) and again.preview is not None
    assert "[replaces the existing memory, which a command changed and is held out; the save un-holds it]" in again.preview.body
    secret = await tool.prepare({**SAVE, "name": "other", "body": "key ghp_" + "a" * 40}, ctx)
    assert isinstance(secret, ToolResult) and secret.is_error
    assert secret.output.startswith("memory not saved: it contains a secret (github-token)")
    assert store.load().get("project", "other") is None
    store.save("global", "old", "Old", "body")
    gone = await tool.prepare({"action": "delete", "scope": "global", "name": "old"}, ctx)
    assert isinstance(gone, Prepared) and (await gone.execute()).output == "deleted global old"
    assert watch.told[1:] == [(store.folder("global") / "old.md", None)]
    broken = MemoryStore(ws, {"XDG_DATA_HOME": str(ws / "data")}, tmp_path / "home")
    off = await MemoryTool(broken, broken.load, lambda: None, watch).prepare({"action": "list"}, ctx)
    assert isinstance(off, ToolResult) and off.is_error and off.summary == "memory off"


async def test_the_feature_off_the_commands_and_the_launch_warnings(ws: Path, env: dict[str, str], tmp_path: Path) -> None:
    # Bug caught: share 0 still offering memory, a store problem that is silent or crashes /memory, a usage line that
    # moved, a delete that skips the config watch, the busy refusal or the reload, or a long listing cut at the notice limit.
    off = MemoryFeature(ws, environ={**env, "AGENT_MEMORY_SHARE": "0"})
    assert not off.active and off.tools == () and off.watch_folders() == () and off.prompt_section(100_000, 4) is None
    broken = MemoryFeature(ws, environ={"XDG_DATA_HOME": str(ws / "data")})
    assert broken.active and broken.store is None and broken.tools == () and broken.watch_folders() == ()
    assert len(broken.warnings) == 1 and broken.warnings[0].startswith("memory: memory is off: the memory folder ")
    assert len(broken.warnings[0]) <= 200 + len("memory: ") and broken.prompt_section(100_000, 4) is None
    assert await broken.command("", _idle) == [("info", "memory is off in this run")]
    assert await broken.command("delete x", _idle) == [("warn", "memory is off in this run")]
    watch = RecordingWatch()
    feature = _feature(ws, env, watch)
    store = feature.store
    assert store is not None and [t.name for t in feature.tools] == ["memory"] and len(feature.watch_folders()) == 2
    empty = await feature.command("", _idle)
    assert empty[0][0] == "info" and empty[0][1].startswith("No memories.\nproject folder: ")
    store.save("project", "use-uv", "Use uv", "b")
    feature.reload()
    store.hold("project", "use-uv")
    assert (await feature.command("", _idle))[0][1].startswith("project use-uv: Use uv (changed by a command; left out of the prompt)\nproject folder: ")
    store.unhold("project", "use-uv")
    store.save("global", "terse", "Short", "b")
    store.save("project", "terse", "Short too", "b")
    feature.reload()
    assert await feature.command("delete global:terse", _idle) == [("info", "deleted global terse")]
    assert watch.told == [(store.global_dir / "terse.md", None)]
    assert [(m.scope, m.name) for m in feature.memories.entries] == [("project", "terse"), ("project", "use-uv")]
    assert await feature.command("delete nope", _idle) == [("error", "unknown memory project nope")]
    for rest in ("delete", "remove x", "delete a b", "delete other:x", "delete Bad_Name"):
        assert await feature.command(rest, _idle) == [("warn", MEMORY_USAGE)]
    busy = "busy — press Esc to interrupt, then /memory delete"
    assert await feature.command("delete use-uv", lambda command: busy) == [("warn", busy)]
    assert (store.project_dir / "use-uv.md").exists()
    assert (await feature.command("", lambda command: busy))[0][0] == "info"
    assert await feature.command("delete use-uv", _idle) == [("info", "deleted project use-uv")]
    for i in range(60):
        store.save("project", f"note-{i:02d}", "d" * 150, "b")
    feature.reload()
    pieces = await feature.command("", _idle)
    assert len(pieces) > 1 and all(len(text) <= 4_000 for _, text in pieces)
    joined = "\n".join(text for _, text in pieces)
    assert all(f"project note-{i:02d}:" in joined for i in range(60)) and "global folder: " in joined


def test_the_prompt_index_and_the_hold_of_entries_a_command_changed(ws: Path, env: dict[str, str]) -> None:
    # Bug caught: an index text that drifts from the golden prompt, a window budget that is ignored, an entry a command
    # changed that still reaches the prompt, unescaped names in the warning, or a data race between the watch thread
    # that holds entries and the request thread that renders the prompt.
    feature = _feature(ws, env)
    store = feature.store
    assert store is not None
    store.save("project", "use-uv", "Use uv for Python", "Run tests with uv.")
    store.save("global", "terse", "Keep answers short", "Be brief.")
    feature.session_reset()
    assert feature.prompt_section(100_000, 4) == SECTION
    assert feature.prompt_section(700, 4) is None  # 0.05 * 700 * 4 = 140 characters: the header alone is longer
    header = SECTION.split("\n")[0]
    assert feature.prompt_section(1_000, 4) == f"{header}\nand 2 more memories (see /memory)"  # the header and the count
    reply = feature.watch_changed([store.project_dir / "use-uv.md"], "bash (./x.sh)")
    assert reply == WatchReply(f"memory changed by bash (./x.sh): project use-uv; {CLAUSE}", CLAUSE)
    assert store.held_snapshot() == {("project", "use-uv")}
    section = feature.prompt_section(100_000, 4)
    assert section is not None and "use-uv" not in section and "global terse" in section
    reply = feature.watch_changed([store.global_dir], "bash")  # the folder came or went: everything in it is suspect
    assert reply is not None and reply.alone == f"memory changed by bash: global folder; {CLAUSE}"
    assert ("global", "terse") in store.held_snapshot()
    store.unhold("global", "terse")
    reply = feature.watch_changed([store.project_dir / "notes.txt", store.project_dir / ".tmp-x"], "bash")
    assert reply is not None and "project notes.txt, project .tmp-x;" in reply.alone
    assert store.held_snapshot() == {("project", "use-uv")}
    reply = feature.watch_changed([store.project_dir / "sub" / "a.md"], "bash")
    assert reply is not None and reply.alone == f"memory changed by bash: memory folder; {CLAUSE}"
    reply = feature.watch_changed([store.project_dir / "a\x1bb.txt"], "bash")
    assert reply is not None and "\x1b" not in reply.alone
    errors: list[BaseException] = []
    stop = threading.Event()

    def render() -> None:
        try:
            while not stop.is_set():
                feature.prompt_section(100_000, 4)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=render)
    thread.start()
    try:
        for i in range(30):
            feature.watch_changed([store.project_dir / f"n{i}.md", store.global_dir], "bash")
            feature.reload()
    finally:
        stop.set()
        thread.join()
    assert errors == []
    # An unreadable folder is a warning and loads no entries; a raising reload or index is one warning, not an error.
    import os as _os

    real = _os.listdir

    def boom(fd: Any) -> list[str]:
        raise OSError(5, "Input/output error")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("engine.memory.store.os.listdir", boom)
        loaded = store.load()
    assert loaded.entries == () and len(loaded.warnings) == 2 and "Input/output error" in loaded.warnings[0]
    assert real is _os.listdir

    def raising(*_: Any) -> Any:
        raise RuntimeError("disk\x1b gone")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(feature, "reload", raising)
        feature.session_reset()
        feature.session_reset()
        mp.setattr(feature, "_index", raising)
        assert feature.prompt_section(100_000, 4) is None
    assert feature.take_warnings() == ["memory failed: RuntimeError: disk\\x1b gone", "memory failed: RuntimeError: disk\\x1b gone"]
    assert feature.take_warnings() == []
