"""Reading the `lsp` key: the switch, the built-in table, overrides, bad entries, and the `.venv` rule."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from core.engine.lsp.config import LspSetup, find_on_path, read_lsp


def found(*names: str):
    def which(name: str) -> str | None:
        return f"/bin/{name}" if name in names else None

    return which


def names(setup: LspSetup) -> list[str]:
    return [s.name for s in setup.servers]






@pytest.mark.parametrize("value", [False])
def test_false_or_a_disabled_object_is_off(tmp_path: Path, value: object) -> None:
    assert not read_lsp({"lsp": value}, None, tmp_path, which=found("ty")).enabled






def program(folder: Path, name: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("#!/bin/sh\n")
    path.chmod(0o755)
    return str(path)














GIT = shutil.which("git")


def venv_with(tmp_path: Path, tracked: bool) -> Path:
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    exe = tmp_path / ".venv" / "bin" / "ty"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    if tracked is not None:
        subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
        if tracked:
            subprocess.run(["git", "add", "-f", ".venv/bin/ty"], cwd=tmp_path, check=True)
    return tmp_path












def test_a_configured_command_must_exist_and_be_executable_or_be_found_on_an_absolute_path_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = tmp_path / "plain"
    plain.write_text("x")
    good = program(tmp_path / "bin", "good")
    monkeypatch.setenv("PATH", f"relative{os.pathsep}{tmp_path / 'bin'}")
    servers = {
        "gone": {"command": str(tmp_path / "nope"), "extensions": [".a"]},
        "plain": {"command": str(plain), "extensions": [".b"]},
        "bare": {"command": "good", "extensions": [".c"]},
        "missing": {"command": "not-on-path", "extensions": [".d"]},
        "rel": {"command": "bin/good", "extensions": [".e"]},
    }
    setup = read_lsp({"lsp": {"servers": servers}}, None, tmp_path, which=find_on_path)
    assert {s.name: s.command for s in setup.servers} == {"bare": good, "rel": good}
    assert len(setup.warnings_text) == 3
    assert all(f'servers."{n}"' in w for n, w in zip(("gone", "plain", "missing"), setup.warnings_text, strict=True))










