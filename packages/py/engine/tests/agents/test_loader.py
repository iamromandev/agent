"""Agent files: where they are found, what is refused, and how `tools:` and `model:` resolve."""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.agents.loader import load_agents


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    config = tmp_path / "config"
    glob = config / "agent" / "agents"
    glob.mkdir(parents=True)
    ws = tmp_path / "ws"
    proj = ws / ".agent" / "agents"
    proj.mkdir(parents=True)
    return glob, proj, {"XDG_CONFIG_HOME": str(config)}


def test_a_blank_model_warns_and_is_dropped(dirs, tmp_path: Path) -> None:
    glob, _, env = dirs
    (glob / "a.md").write_text("---\ndescription: d\nmodel:  \n---\nb")
    agents = load_agents(tmp_path / "ws", env)
    assert agents.get("a").model is None  # ty: ignore[unresolved-attribute]
    assert len(agents.warnings) == 1 and "model is empty" in agents.warnings[0]
