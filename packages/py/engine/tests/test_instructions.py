"""Finding, reading and fitting AGENTS.md files (spec R1-R6, AC1-AC7, AC17)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from sdk.tools.base import ToolContext

from engine import instructions as instructions_module
from engine.instruction_settings import Entry, InstructionSources
from engine.instructions import (
    PRECEDENCE,
    config_dir,
    levels,
    load_instructions,
)
from engine.loop import Agent
from engine.testing.fakes import MemoryRecorder, RecordingApprover, ScriptedProvider


def _root(path: Path) -> Path:
    (path / ".git").mkdir(parents=True)
    return path


def _write(folder: Path, text: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "AGENTS.md").write_text(text)


def _repo_with_cli(tmp_path: Path, root_text: str, cli_text: str) -> Path:
    root = _root(tmp_path / "repo")
    _write(root, root_text)
    _write(root / "cli", cli_text)
    return root / "cli"


# --- loading without a budget (R1-R3, AC1, AC2, AC4) ---


def test_the_refusals_are_part_of_the_key_and_the_notice_follows_the_files(tmp_path: Path) -> None:
    ws = _repo_with_cli(tmp_path, "root", "cli")
    (ws.parent / "AGENTS.md").unlink()
    (ws.parent / "real.md").write_text("x")
    (ws.parent / "AGENTS.md").symlink_to("real.md")
    result = load_instructions(ws, None)
    assert result.key == (("cli/AGENTS.md", "whole"), ("AGENTS.md (symlink)", "refused"))
    level, text = result.notice() or ("", "")
    assert level == "warn"
    assert text.startswith("Instructions: cli/AGENTS.md (~") and text.endswith("; refused: AGENTS.md (symlink)")


def _kept(budget: int) -> int:
    return budget * 4 - len("## AGENTS.md\n") - len("\n[AGENTS.md cut to fit the instruction budget]") - 2


SIZES = [0, 1, 199, 200, 1024, 8 * 1024, 32 * 1024, 100 * 1024]


def _tree(tmp_path: Path, sizes: list[int]) -> Path:
    root = _root(tmp_path / "repo")
    folder = root
    for index, size in enumerate(sizes):
        if index:
            folder = folder / f"d{index}"
        _write(folder, "é" * size if size % 2 else "y" * size)
    return folder




# --- more sources: CLAUDE.md, the global file, the `instructions` list (spec R1-R11) ---


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(folder / ".config"))
    return folder


def _sources(ws: Path, *, project: object = None, glob: object = None) -> InstructionSources:
    """Sources over a workspace whose settings files hold the given `instructions` lists."""
    settings = ws / ".agent" / "settings.json"
    global_settings = config_dir() / "settings.json"
    for path, entries in ((settings, project), (global_settings, glob)):
        if entries is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"instructions": entries}))
    return InstructionSources(global_settings=global_settings, project_settings=settings)


def _labels(ws: Path, sources: InstructionSources | None = None, budget: int | None = None) -> list[str]:
    return [f.label for f in load_instructions(ws, budget, sources=sources).files]


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"CLAUDE.md": "c", "sub/AGENTS.md": "a"}, ["CLAUDE.md", "sub/AGENTS.md"]),
        ({"CLAUDE.md": "c", "AGENTS.md": "a"}, ["AGENTS.md"]),
        ({"sub/CLAUDE.md": "c"}, ["sub/CLAUDE.md"]),
    ],
    ids=["root fallback", "both: AGENTS.md only", "workspace fallback"],
)
def test_claude_md_is_read_only_where_a_folder_has_no_agents_md(tmp_path: Path, home: Path, files: dict[str, str], expected: list[str]) -> None:
    root = _root(tmp_path / "repo")
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    ws = root / "sub"
    ws.mkdir(exist_ok=True)
    assert _labels(ws) == expected
    assert [label for label, _ in levels(ws)] == ["AGENTS.md", "sub/AGENTS.md"]  # /init keeps pointing at AGENTS.md


def test_the_global_agents_md_comes_first_with_a_home_relative_label(tmp_path: Path, home: Path) -> None:
    (home / ".config" / "agent").mkdir(parents=True)
    (home / ".config" / "agent" / "AGENTS.md").write_text("be british")
    ws = _root(tmp_path / "repo")
    _write(ws, "repo rules")
    result = load_instructions(ws, None)
    assert [f.label for f in result.files] == ["~/.config/agent/AGENTS.md", "AGENTS.md"]
    assert result.text.startswith(PRECEDENCE + "\n\n## ~/.config/agent/AGENTS.md\nbe british")


def test_project_entries_follow_the_repo_files_and_a_glob_reads_at_most_twenty(tmp_path: Path, home: Path) -> None:
    ws = _root(tmp_path / "repo")
    _write(ws, "repo")
    for name in ("docs/a.md", "rules/b.md", "rules/c.md", "rules/x.txt"):
        (ws / name).parent.mkdir(exist_ok=True)
        (ws / name).write_text(name)
    sources = _sources(ws, project=["docs/a.md", "rules/*.md", "https://example.com/r.md"])  # a URL is phase 2: skipped
    assert _labels(ws, sources) == ["AGENTS.md", "docs/a.md", "rules/b.md", "rules/c.md"]
    for index in range(25):
        (ws / "many").mkdir(exist_ok=True)
        (ws / "many" / f"f{index:02}.md").write_text("m")
    result = load_instructions(ws, None, sources=_sources(ws, project=["many/*.md"]))
    assert len(result.files) == 21
    assert result.warnings == ('instructions: "many/*.md" matched 25 files; the first 20 are read',)
    assert "matched 25 files" in (result.notice() or ("", ""))[1]


def test_project_entries_outside_the_workspace_symlinks_and_protected_files_are_refused(tmp_path: Path, home: Path) -> None:
    ws = _root(tmp_path / "repo")
    (tmp_path / "out.md").write_text("outside")
    (ws / "real.md").write_text("real")
    (ws / "link.md").symlink_to(ws / "real.md")
    (ws / ".env").write_text("TOKEN=1")
    (ws / "ok.md").write_text("ok")
    (tmp_path / "o2.md").write_text("outside too")
    (ws / "dirlink").symlink_to(tmp_path)
    (ws / "d").mkdir()
    (ws / "d" / "in.md").write_text("in")
    entries = ["../out.md", "/etc/hosts", "link.md", ".env", "dirlink/out.md", "dirlink/o2*.md", "../*.md", "d/../ok.md", "x/../../out*.md", "lnk/../*"]
    result = load_instructions(ws, None, sources=_sources(ws, project=entries))
    assert [f.label for f in result.files] == ["ok.md"]
    assert result.refused == (
        "../out.md (outside the workspace)",
        "/etc/hosts (outside the workspace)",
        "link.md (symlink)",
        ".env (protected path)",
        "dirlink/out.md (symlink)",
        "dirlink/o2.md (symlink)",
        "../*.md (outside the workspace)",
        "x/../../out*.md (outside the workspace)",
        "lnk/../* (outside the workspace)",
    )
    assert "outside" not in result.text


def test_global_entries_may_be_anywhere_except_protected_files(tmp_path: Path, home: Path) -> None:
    (home / "notes").mkdir()
    (home / "notes" / "rules.md").write_text("mine")
    (tmp_path / "abs.md").write_text("absolute")
    (tmp_path / ".env").write_text("TOKEN=1")
    ws = _root(tmp_path / "repo")
    sources = _sources(ws, glob=["~/notes/rules.md", str(tmp_path / "abs.md"), str(tmp_path / ".env"), str(tmp_path / "ab*.md")])
    result = load_instructions(ws, None, sources=sources)
    assert [f.label for f in result.files] == ["~/notes/rules.md", str(tmp_path / "abs.md")]
    assert result.refused == (f"{tmp_path / '.env'} (protected path)",)


def test_a_small_budget_omits_the_global_sources_first_and_keeps_the_workspace_whole(tmp_path: Path, home: Path) -> None:
    (home / ".config" / "agent").mkdir(parents=True)
    (home / ".config" / "agent" / "AGENTS.md").write_text("g" * 400)
    ws = _root(tmp_path / "repo")
    _write(ws, "w" * 400)
    (ws / "p.md").write_text("p" * 400)
    (ws / "gl.md").write_text("e" * 400)
    sources = _sources(ws, project=["p.md"], glob=[str(ws / "gl.md")])
    result = load_instructions(ws, 260, sources=sources)  # room for about two of the four sections
    states = {f.label: f.state for f in result.files}
    assert states == {"~/.config/agent/AGENTS.md": "omitted", str(ws / "gl.md"): "omitted", "AGENTS.md": "whole", "p.md": "whole"}


@pytest.mark.parametrize(
    ("sizes", "budget", "text_hash", "notice_hash"),
    [
        ([300, 500, 700], None, "e58954c7f8ac611a", "fefb4c68a1000f01"),
        ([300, 500, 700], 400, "c770906c74e6015b", "90a11c37d7fbfabf"),
        ([300, 500, 700], 60, "9db56c7c8067c7cd", "bca1537a6a8f1329"),
        (SIZES, None, "d50929194111f1f8", "de3fe87c4c5e9852"),
        (SIZES, 3000, "b201fd8e39bf3d82", "7e2d7cc4c14e587b"),
        (SIZES, 400, "8f6af1f1f02582ba", "80994ff7d0b159d6"),
    ],
)
def test_only_agents_md_files_give_the_same_text_and_notice_as_before(
    tmp_path: Path, home: Path, sizes: list[int], budget: int | None, text_hash: str, notice_hash: str
) -> None:
    """Hashes taken from the loader before the new sources existed (cut, omitted and whole sections)."""
    result = load_instructions(_tree(tmp_path, sizes), budget)
    _, notice = result.notice() or ("", "")
    assert hashlib.sha256(result.text.encode()).hexdigest()[:16] == text_hash
    assert hashlib.sha256(notice.encode()).hexdigest()[:16] == notice_hash


def test_an_edited_entry_file_and_an_edited_list_show_in_the_next_turns_instructions(tmp_path: Path, home: Path) -> None:
    ws = _root(tmp_path / "repo")
    (ws / "a.md").write_text("first")
    (ws / "b.md").write_text("other")
    agent = Agent(
        ScriptedProvider([], context_window=100_000),
        [],
        RecordingApprover([]),
        ToolContext(ws, 5.0),
        10,
        recorder=MemoryRecorder(),
        today=lambda: date(2026, 1, 2),
        instruction_sources=_sources(ws, project=["a.md"]),
    )
    assert "first" in agent.instructions().text
    (ws / "a.md").write_text("second")
    assert "second" in agent.instructions().text
    _sources(ws, project=["b.md"])
    assert "other" in agent.instructions().text and "second" not in agent.instructions().text


class _Listed(InstructionSources):
    """Sources whose entries skip the parser, so a value it would reject reaches the loader."""

    def __init__(self, entries: Sequence[Entry]) -> None:
        self._listed = list(entries)

    def entries(self) -> tuple[list[Entry], list[str]]:
        return list(self._listed), []


@pytest.mark.parametrize(
    "entry",
    [
        Entry("project", "file", "a\x00b.md"),
        Entry("project", "glob", "a\x00*.md"),
        Entry("global", "file", "a\x00b.md"),
        Entry("global", "file", "~\x00/x"),
        Entry("global", "glob", "~\x00/*.md"),
        Entry("global", "glob", "/a\x00/*.md"),
    ],
    ids=["project file", "project glob", "global file", "global tilde", "global tilde glob", "global absolute glob"],
)
def test_a_nul_byte_in_an_entry_never_raises_the_loader(tmp_path: Path, home: Path, entry: Entry) -> None:
    ws = _root(tmp_path / "repo")
    _write(ws, "repo")
    result = load_instructions(ws, None, sources=_Listed([entry]))
    assert [f.label for f in result.files] == ["AGENTS.md"]


def test_a_nul_byte_in_the_settings_is_a_warning_and_the_turn_still_builds_its_instructions(tmp_path: Path, home: Path) -> None:
    ws = _root(tmp_path / "repo")
    _write(ws, "repo")
    agent = Agent(
        ScriptedProvider([], context_window=100_000),
        [],
        RecordingApprover([]),
        ToolContext(ws, 5.0),
        10,
        recorder=MemoryRecorder(),
        today=lambda: date(2026, 1, 2),
        instruction_sources=_sources(ws, project=["a\u0000b.md"], glob=["~\u0000/x"]),
    )
    loaded = agent.instructions()
    assert [f.label for f in loaded.files] == ["AGENTS.md"]
    assert len(loaded.warnings) == 2


def test_a_glob_scan_stops_at_its_bound_and_says_so(tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(instructions_module, "MAX_GLOB_SCAN", 5)
    ws = _root(tmp_path / "repo")
    for index in range(8):
        (ws / f"f{index}.md").write_text("m")
    result = load_instructions(ws, None, sources=_sources(ws, project=["*.md"]))
    assert result.warnings == ('instructions: "*.md" matched more than 5 paths; only the first are considered',)
    assert len(result.files) == 5


def test_a_glob_skips_node_modules_and_git_folders_and_directories_take_no_slot(tmp_path: Path, home: Path) -> None:
    ws = _root(tmp_path / "repo")
    for name in ("a/r.md", "node_modules/p/r.md", "a/node_modules/r.md", ".git/r.md"):
        (ws / name).parent.mkdir(parents=True, exist_ok=True)
        (ws / name).write_text("m")
    assert _labels(ws, _sources(ws, project=["**/*.md"])) == ["a/r.md"]
    for index in range(25):
        (ws / "dirs" / f"d{index:02}.md").mkdir(parents=True)
    (ws / "dirs" / "z.md").write_text("m")
    result = load_instructions(ws, None, sources=_sources(ws, project=["dirs/*.md"]))
    assert [f.label for f in result.files] == ["dirs/z.md"] and result.warnings == ()


@pytest.mark.parametrize("budget", [None, 30], ids=["whole", "omitted"])
def test_a_file_name_with_control_characters_is_escaped_in_the_notice_and_the_text(tmp_path: Path, home: Path, budget: int | None) -> None:
    ws = _root(tmp_path / "repo")
    (ws / "a\x1b[2Jb.md").write_text("r" * 400)
    result = load_instructions(ws, budget, sources=_sources(ws, project=["*.md"]))
    notice = (result.notice() or ("", ""))[1]
    assert "a\\x1b[2Jb.md" in notice + result.text
    assert "\x1b" not in notice and "\x1b" not in result.text
