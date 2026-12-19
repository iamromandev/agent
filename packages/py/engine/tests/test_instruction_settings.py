"""The `instructions` settings key: parsing its entries and reading them from both settings files (spec R3, R7, AC6)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.instruction_settings import Entry, InstructionSources, parse_entries


@pytest.mark.parametrize(
    ("data", "entries", "warnings"),
    [
        ({}, [], []),
        ({"instructions": "x"}, [], ["instructions must be a list of strings"]),
        (
            {"instructions": [1, "http://a", "", "ftp://h/x", "https://", "ok.md"]},
            [Entry("project", "file", "ok.md")],
            [
                'instructions: 1 is not a file, glob or https URL',
                'instructions: "http://a" is not a file, glob or https URL',
                'instructions: "" is not a file, glob or https URL',
                'instructions: "ftp://h/x" is not a file, glob or https URL',
                'instructions: "https://" is not a file, glob or https URL',
            ],
        ),
        (
            {"instructions": ["docs/a.md", "rules/*.md", "HTTPS://Example.com/r.md", "a\x1b.md"]},
            [
                Entry("project", "file", "docs/a.md"),
                Entry("project", "glob", "rules/*.md"),
                Entry("project", "url", "https://Example.com/r.md"),
                Entry("project", "file", "a\x1b.md"),
            ],
            [],
        ),
        (
            {"instructions": ["a\x00b.md", "~\x00/x", "a\x00*.md"]},
            [],
            [
                'instructions: "a\\x00b.md" is not a file, glob or https URL',
                'instructions: "~\\x00/x" is not a file, glob or https URL',
                'instructions: "a\\x00*.md" is not a file, glob or https URL',
            ],
        ),
    ],
    ids=["no key", "not a list", "bad items", "good items", "NUL bytes"],
)
def test_parse_entries_keeps_the_good_and_warns_once_per_bad_value(
    data: dict[str, object], entries: list[Entry], warnings: list[str]
) -> None:
    assert parse_entries(data, "project") == (entries, warnings)


@pytest.mark.parametrize("project_is_symlink", [False, True], ids=["plain", "symlinked project file"])
def test_entries_read_global_then_project_and_refuse_a_project_symlink(tmp_path: Path, project_is_symlink: bool) -> None:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True)
    glob = tmp_path / "cfg" / "settings.json"
    glob.parent.mkdir()
    glob.write_text(json.dumps({"instructions": ["g.md"]}))
    target = tmp_path / "elsewhere.json" if project_is_symlink else ws / ".agent" / "settings.json"
    target.write_text(json.dumps({"instructions": ["p.md"]}))
    if project_is_symlink:
        (ws / ".agent" / "settings.json").symlink_to(target)
    entries, _ = InstructionSources(global_settings=glob, project_settings=ws / ".agent" / "settings.json").entries()
    assert entries == [Entry("global", "file", "g.md")] + ([] if project_is_symlink else [Entry("project", "file", "p.md")])


def test_a_symlinked_global_settings_file_is_followed(tmp_path: Path) -> None:
    real = tmp_path / "dotfiles.json"
    real.write_text(json.dumps({"instructions": ["g.md"]}))
    glob = tmp_path / "cfg" / "settings.json"
    glob.parent.mkdir()
    glob.symlink_to(real)
    entries, _ = InstructionSources(global_settings=glob, project_settings=tmp_path / "none.json").entries()
    assert entries == [Entry("global", "file", "g.md")]


def test_entries_ignore_a_settings_file_that_does_not_parse(tmp_path: Path) -> None:
    glob = tmp_path / "settings.json"
    glob.write_text("{nope")
    sources = InstructionSources(global_settings=glob, project_settings=tmp_path / ".agent" / "settings.json")
    assert sources.entries() == ([], [])
