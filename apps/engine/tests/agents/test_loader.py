"""Agent files: where they are found, what is refused, and how `tools:` and `model:` resolve."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.agents.loader import load_agents

GOOD = "---\ndescription: Reviews code\n---\nYou review.\n"


@pytest.fixture
def dirs(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    config = tmp_path / "config"
    glob = config / "agent" / "agents"
    glob.mkdir(parents=True)
    ws = tmp_path / "ws"
    proj = ws / ".agent" / "agents"
    proj.mkdir(parents=True)
    return glob, proj, {"XDG_CONFIG_HOME": str(config)}


def test_ac1_a_global_agent_is_loaded(dirs, tmp_path: Path) -> None:
    glob, _, env = dirs
    (glob / "reviewer.md").write_text(GOOD)
    agents = load_agents(tmp_path / "ws", env)
    agent = agents.get("reviewer")
    assert agent is not None
    assert (agent.source, agent.description, agent.prompt) == ("global", "Reviews code", "You review.\n")
    assert agent.tools is None and agent.model is None and agent.resolved_model is None
    assert agents.warnings == ()
    assert agents.names() == ["reviewer"]


def test_a_blank_model_warns_and_is_dropped(dirs, tmp_path: Path) -> None:
    glob, _, env = dirs
    (glob / "a.md").write_text("---\ndescription: d\nmodel:  \n---\nb")
    agents = load_agents(tmp_path / "ws", env)
    assert agents.get("a").model is None  # ty: ignore[unresolved-attribute]
    assert len(agents.warnings) == 1 and "model is empty" in agents.warnings[0]


def test_an_agent_file_listing_multi_edit_gets_the_unknown_tool_warning(dirs, tmp_path: Path) -> None:
    # Bug caught: multi_edit offered to custom agents, which the tools list must not do.
    glob, _, env = dirs
    (glob / "editor.md").write_text("---\ndescription: d\ntools: read, multi_edit\n---\nb")
    agents = load_agents(tmp_path / "ws", env)
    assert agents.get("editor").tools == ("read",)  # ty: ignore[unresolved-attribute]
    assert any("'multi_edit' is not allowed" in warning for warning in agents.warnings)
