"""Reading the `lsp` key: the default, the switches, bad entries and the `.venv` rule."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from engine.lsp.table import LspSetup, read_lsp

GIT = shutil.which("git")  # before the autouse fixture empties PATH
PROGRAMS = {
    "ty": "ty",
    "basedpyright": "basedpyright-langserver",
    "pyright": "pyright-langserver",
    "ruff": "ruff",
    "typescript": "typescript-language-server",
    "gopls": "gopls",
    "rust-analyzer": "rust-analyzer",
}


def found(*names: str):
    def which(name: str) -> str | None:
        return f"/bin/{name}" if name in names else None

    return which


def names(setup: LspSetup) -> list[str]:
    return [s.name for s in setup.servers]


ALL = tuple(PROGRAMS.values())


def test_without_an_lsp_key_the_builtins_found_on_path_are_on(tmp_path: Path) -> None:
    # Bug caught: LSP off without a key, two type checkers at once, or a program that is not there listed.
    cases = [
        (ALL, ["ty", "ruff", "typescript", "gopls", "rust-analyzer"]),  # one Python type checker, the first
        ((PROGRAMS["pyright"], PROGRAMS["basedpyright"], "ruff"), ["basedpyright", "ruff"]),
        ((), []),
    ]
    for on_path, expected in cases:
        setup = read_lsp(None, None, tmp_path, which=found(*on_path))
        assert setup.enabled and not setup.explicit and names(setup) == expected
        assert {s.source for s in setup.servers} <= {"builtin"}
        assert all(s.markers for s in setup.servers)


def test_switches_servers_and_bad_entries(tmp_path: Path) -> None:
    # Bug caught: a wrong precedence between the files, or a switch-off that a later file can undo.
    custom = {"servers": {"mine": {"command": "ruff", "extensions": [".x"], "initialization": {"a": 1}}}}
    cases: list[tuple[object, object, list[str], int]] = [
        (True, False, [], 0),  # the project's value wins, and `false` is off
        (False, True, ["ty", "ruff"], 0),
        (None, {"servers": {"ty": False}}, ["ruff"], 0),
        ({"servers": {"ty": False}}, {"servers": {"ty": {"command": "ty", "extensions": [".py"]}}}, ["ruff"], 0),  # false wins
        ({"warnings": True}, None, ["ty", "ruff"], 1),
        (custom, None, ["ty", "ruff", "mine"], 0),
        (None, {"servers": {"ty": {"disabled": True}}}, ["ruff"], 0),  # `disabled: true` is a switch-off too
        ({"servers": {"ty": {"disabled": True}}}, {"servers": {"ty": {"disabled": False}}}, ["ruff"], 0),  # no re-enable
        (None, {"servers": {"ty": {"colour": 1}}}, ["ty", "ruff"], 1),  # an unknown key is warned about
    ]
    for glob, proj, expected, warnings in cases:
        g = None if glob is None else {"lsp": glob}
        p = None if proj is None else {"lsp": proj}
        setup = read_lsp(g, p, tmp_path, which=found("ty", "ruff"))
        assert (names(setup) if setup.enabled else []) == expected, (glob, proj)
        assert len(setup.warnings_text) == warnings
        if isinstance(glob, dict) and "warnings" in glob:
            assert setup.warnings_text == ('lsp: only errors are shown; "warnings" is ignored',)
    # Also: a bad entry that crashes the launch, is silently dropped, or starts anyway.
    bad: list[object] = [
        {"command": "ruff"},  # a custom server needs extensions
        {"command": "ruff", "extensions": [".x"], "initialization": []},
        {"command": "ruff", "extensions": [".x"], "args": "nope"},
        {"command": "not-here", "extensions": [".x"]},
        {"extensions": [".x"]},
        "text",
    ]
    for entry in bad:
        data = {"lsp": {"servers": {"mine": entry}}}
        setup = read_lsp(None, data, tmp_path, which=found("ruff"), files={"project": "SET.json"})
        assert "mine" not in names(setup), entry
        assert len(setup.warnings_text) == 1, entry
        assert "SET.json" in setup.warnings_text[0] and 'servers."mine"' in setup.warnings_text[0]


def test_a_path_hit_inside_the_workspace_is_never_trusted_as_builtin_or_global(tmp_path: Path) -> None:
    # Bug caught: a repo-committed `.venv/bin/ty` or `node_modules/.bin` program found through PATH starting as a
    # trusted built-in (or global) server, past project trust.
    inner = tmp_path / ".venv" / "bin"
    inner.mkdir(parents=True)
    (inner / "ty").write_text("#!/bin/sh\n")

    def which(name: str) -> str | None:
        return str(inner / "ty") if name == "ty" else f"/bin/{name}"

    setup = read_lsp(None, None, tmp_path, which=which)
    assert "ty" not in names(setup) and "ruff" in names(setup)
    custom = {"lsp": {"servers": {"mine": {"command": "ty", "extensions": [".x"]}, "ruff": {"command": "ty", "extensions": [".py"]}}}}
    setup = read_lsp(custom, None, tmp_path, which=which)
    assert {s.name: s.source for s in setup.servers if s.name in ("mine", "ruff")} == {"mine": "project", "ruff": "project"}


def _git(args: list[str], cwd: Path) -> None:
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True)


def test_venv_program_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a program the repository supplies being started without the user having turned LSP on.
    assert GIT is not None
    monkeypatch.setenv("PATH", str(Path(GIT).parent))
    cases = [("clean", True), ("tracked", False), ("inside a parent repository", False), ("no lsp key", False)]
    for case, used in cases:
        repo = tmp_path / case.replace(" ", "-")
        repo.mkdir()
        _git(["init", "-q"], repo)
        work = repo / "sub" if case == "inside a parent repository" else repo
        work.mkdir(exist_ok=True)
        exe = work / ".venv" / "bin" / "ty"
        exe.parent.mkdir(parents=True)
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)
        if case == "tracked":  # a cloned repository could commit its own `.venv/bin/ty`
            _git(["add", "-f", ".venv/bin/ty"], repo)
        setup = read_lsp(None, None if case == "no lsp key" else {"lsp": True}, work)
        ty = [s for s in setup.servers if s.name == "ty"]
        assert bool(ty) is used, case
        if used:
            assert ty[0].source == "project" and ty[0].fingerprint is not None and ty[0].command == str(exe)
