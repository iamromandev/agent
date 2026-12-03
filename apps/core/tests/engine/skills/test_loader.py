"""Loading skills from the global and project folders: names, front matter, limits, symlinks, warnings."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.skills.loader import load_skills


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root


@pytest.fixture
def home(tmp_path: Path) -> Path:
    return tmp_path / "cfg"


def env(home: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(home)}


def make(base: Path, name: str, text: str | bytes | None = None, description: str = "does x") -> Path:
    folder = base / name
    folder.mkdir(parents=True)
    if text is None:
        text = f"---\ndescription: {description}\n---\nbody of {name}\n"
    (folder / "SKILL.md").write_bytes(text if isinstance(text, bytes) else text.encode())
    return folder


def gdir(home: Path) -> Path:
    return home / "agent" / "skills"


def pdir(ws: Path) -> Path:
    return ws / ".agent" / "skills"










def test_ac5_symlinked_project_skills_dir_is_refused(ws: Path, home: Path, tmp_path: Path) -> None:
    make(tmp_path / "other", "x")
    (ws / ".agent").mkdir()
    (ws / ".agent" / "skills").symlink_to(tmp_path / "other")
    skills = load_skills(ws, env(home))
    assert not skills.by_name and len(skills.warnings) == 1




