"""Protected paths (R3): built-in patterns, names anywhere, settings patterns, matching after resolution."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from core.engine.guardrails.paths import ProtectedPaths


@pytest.fixture
def home(tmp_path: Path) -> Path:
    folder = tmp_path / "home"
    folder.mkdir()
    return folder.resolve()


def protected(home: Path, *extra: str) -> ProtectedPaths:
    return ProtectedPaths(home, extra)








# --- the same file under another spelling (firmlinks, hard links, Unicode forms) -------






# --- settings patterns that name a folder ----------------------------------------------




# --- the open file itself (a path can change between a check and the open) --------------




# --- scan bounds, workspace names, trimmed patterns, second home -----------------------




@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    folder = tmp_path / "ws"
    (folder / "config" / "deep").mkdir(parents=True)
    return folder


def test_a_hard_link_to_a_workspace_file_matching_a_settings_name_pattern_is_protected(
    home: Path, workspace: Path, tmp_path: Path
) -> None:
    (workspace / "a.token").write_text("t\n")
    paths = ProtectedPaths(home, ("*.token",), workspace)
    link = tmp_path / "copy.txt"
    os.link(workspace / "a.token", link)

    assert paths.is_protected(link)



