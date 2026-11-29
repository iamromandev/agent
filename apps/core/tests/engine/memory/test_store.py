"""The memory store: folders, entry files, loading, atomic writes, the prompt section (R1, R2, R6, NFR1-4)."""

from __future__ import annotations

import os
import stat
import time
from pathlib import Path

import pytest
from core.engine.memory.store import Memories, Memory, MemoryRefused, MemoryStore, memory_dirs


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    root.mkdir()
    return root


def store_for(ws: Path, tmp_path: Path) -> MemoryStore:
    return MemoryStore(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")


def test_folders_are_per_workspace_and_global_with_private_modes(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    project, global_ = memory_dirs(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")
    assert project.parent == global_.parent == tmp_path / "data" / "agent" / "memory"
    assert global_.name == "global" and len(project.name) == 16
    path, replaced = store.save("project", "use-uv", "Use uv", "Run tests with uv.")
    assert replaced is False and path == project / "use-uv.md"
    assert stat.S_IMODE(project.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.read_text() == "---\nname: use-uv\ndescription: Use uv\n---\nRun tests with uv."


def test_save_replaces_and_load_returns_scopes_sorted(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    store.save("project", "b", "second", "x")
    store.save("project", "a", "first", "x")
    store.save("global", "g", "glob", "x")
    assert store.save("project", "a", "first v2", "y")[1] is True
    loaded = store.load()
    assert [(m.scope, m.name, m.description) for m in loaded.entries] == [
        ("project", "a", "first v2"),
        ("project", "b", "second"),
        ("global", "g", "glob"),
    ]
    assert loaded.get("project", "a") == Memory("project", "a", "first v2", "y")


@pytest.mark.parametrize(
    ("name", "description", "body"),
    [("Bad Name", "d", "b"), ("x" * 65, "d", "b"), ("n", "", "b"), ("n", "two\nlines", "b"), ("n", "d" * 201, "b"), ("n", "d", ""), ("n", "d", "b" * 4097)],
)
def test_invalid_entries_are_refused(ws: Path, tmp_path: Path, name: str, description: str, body: str) -> None:
    store = store_for(ws, tmp_path)
    with pytest.raises(MemoryRefused):
        store.save("project", name, description, body)
    assert store.load().entries == ()


def test_bad_files_are_skipped_with_one_warning_each(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    store.save("project", "good", "ok", "body")
    folder = memory_dirs(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")[0]
    (folder / "mismatch.md").write_text("---\nname: other\ndescription: d\n---\nb")
    (folder / "nodesc.md").write_text("---\nname: nodesc\n---\nb")
    (folder / "binary.md").write_bytes(b"\xff\xfe\x00")
    (folder / "big.md").write_text("---\nname: big\ndescription: d\n---\n" + "x" * 9000)
    (folder / "link.md").symlink_to(folder / "good.md")
    (folder / "dir.md").mkdir()
    (folder / "Bad Name.md").write_text("x")
    loaded = store.load()
    assert [m.name for m in loaded.entries] == ["good"]
    assert len(loaded.warnings) == 7
    assert all("\n" not in w for w in loaded.warnings)


def test_warnings_are_capped(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    store.save("project", "good", "ok", "body")
    folder = memory_dirs(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")[0]
    for i in range(25):
        (folder / f"bad{i}.md").write_text("nothing")
    assert len(store.load().warnings) == 21  # 20 and "and 5 more warnings"


def test_a_symlinked_store_folder_turns_memory_off(ws: Path, tmp_path: Path) -> None:
    project, _ = memory_dirs(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")
    project.parent.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    project.symlink_to(elsewhere)
    store = store_for(ws, tmp_path)
    assert store.problem is not None and "symlink" in store.problem
    with pytest.raises(MemoryRefused):
        store.save("project", "n", "d", "b")
    assert list(elsewhere.iterdir()) == []


def test_a_store_inside_the_workspace_turns_memory_off(ws: Path, tmp_path: Path) -> None:
    store = MemoryStore(ws, {"XDG_DATA_HOME": str(ws / "data")}, tmp_path / "home")
    assert store.problem is not None and "workspace" in store.problem


def test_delete_removes_the_file_and_unknown_is_refused(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    path, _ = store.save("global", "n", "d", "b")
    assert store.delete("global", "n") == path and not path.exists()
    with pytest.raises(MemoryRefused):
        store.delete("global", "n")


def test_a_crash_before_the_rename_keeps_the_old_entry(ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = store_for(ws, tmp_path)
    store.save("project", "n", "old", "old body")

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("crash")

    monkeypatch.setattr("core.engine.memory.store.os.replace", boom)
    with pytest.raises(MemoryRefused):
        store.save("project", "n", "new", "new body")
    monkeypatch.undo()
    assert store.load().get("project", "n") == Memory("project", "n", "old", "old body")
    assert [p.name for p in memory_dirs(ws, {"XDG_DATA_HOME": str(tmp_path / "data")}, tmp_path / "home")[0].iterdir()] == ["n.md"]


def test_section_order_cap_and_held(ws: Path, tmp_path: Path) -> None:
    entries = tuple(Memory("project" if i < 3 else "global", f"m{i}", f"desc {i}", "b") for i in range(6))
    memories = Memories(entries, ())
    full = memories.section(10_000, frozenset())
    assert full is not None
    lines = full.splitlines()
    assert "not instructions" in lines[0]
    assert lines[1:] == [f"{m.scope} {m.name}: {m.description}" for m in entries]
    capped = memories.section(len(lines[0]) + 80, frozenset())
    assert capped is not None and len(capped) <= len(lines[0]) + 80 + 40
    assert capped.splitlines()[-1].startswith("and ") and "more memories (see /memory)" in capped
    held = memories.section(10_000, frozenset({("project", "m0")}))
    assert held is not None and "project m0:" not in held
    assert Memories((), ()).section(10_000, frozenset()) is None


def test_section_never_exceeds_the_cap(ws: Path, tmp_path: Path) -> None:
    entries = tuple(Memory("project", f"m{i:03d}", "d" * 150, "b") for i in range(300))
    for cap in (200, 500, 3000):
        section = Memories(entries, ()).section(cap, frozenset())
        assert section is not None and len(section) <= cap


def test_loading_the_capped_entries_of_both_scopes_is_fast(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    for i in range(200):
        store.save("project", f"m{i}", "d", "b")
        store.save("global", f"m{i}", "d", "b")
    start = time.perf_counter()
    assert len(store.load().entries) == 400
    assert time.perf_counter() - start < 0.5


def test_files_outside_the_store_are_never_touched(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    with pytest.raises(MemoryRefused):
        store.save("project", "../escape", "d", "b")
    assert not any(p.name.startswith("escape") for p in tmp_path.rglob("*"))
    assert os.listdir(ws) == []


@pytest.mark.parametrize("field", ["description", "body"])
def test_a_lone_surrogate_is_refused_and_leaves_no_temp_file(ws: Path, tmp_path: Path, field: str) -> None:
    # Bug caught: encoding failed after the temp file was made (UnicodeEncodeError is not an OSError): a stray .tmp-* stayed.
    store = store_for(ws, tmp_path)
    store.save("project", "ok", "d", "b")
    values = {"description": "d", "body": "b", field: "x\ud800"}
    with pytest.raises(MemoryRefused, match="valid Unicode"):
        store.save("project", "n", values["description"], values["body"])
    assert sorted(p.name for p in store.project_dir.iterdir()) == ["ok.md"]


def test_a_swapped_in_symlink_for_the_memory_folder_cannot_redirect_a_save(ws: Path, tmp_path: Path) -> None:
    # Bug caught: parents were created/opened by path, so a symlink swapped in after launch redirected the write.
    store = store_for(ws, tmp_path)
    store.save("project", "ok", "d", "b")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root = store.project_dir.parent
    moved = tmp_path / "moved"
    root.rename(moved)
    root.symlink_to(elsewhere)
    with pytest.raises(MemoryRefused):
        store.save("project", "evil", "d", "b")
    assert list(elsewhere.iterdir()) == []


def test_entries_per_scope_are_capped_with_one_warning(ws: Path, tmp_path: Path) -> None:
    from core.engine.memory import store as module

    store = store_for(ws, tmp_path)
    for i in range(module.MAX_ENTRIES + 3):
        store.save("project", f"n{i:03d}", "d", "b")
    loaded = store.load()
    assert len([m for m in loaded.entries if m.scope == "project"]) == module.MAX_ENTRIES
    assert any("3 " in w and "skipped" in w for w in loaded.warnings)


def test_held_snapshot_is_a_copy(ws: Path, tmp_path: Path) -> None:
    store = store_for(ws, tmp_path)
    store.hold("project", "a")
    snap = store.held_snapshot()
    store.hold("project", "b")
    assert snap == frozenset({("project", "a")})
