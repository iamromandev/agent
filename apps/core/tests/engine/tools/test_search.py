from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from core.engine.guardrails.setup import Guardrails, prepare
from core.engine.tools.base import Prepared, ToolContext, ToolResult
from core.engine.tools.search import GlobTool, GrepTool


def prepare_guard(home: Path) -> Guardrails:
    return prepare(home / "ws", None, None, {}, home=home)


async def _run(tool: GlobTool | GrepTool, ctx: ToolContext, **args: object) -> ToolResult:
    result = await tool.prepare(dict(args), ctx)
    assert not isinstance(result, Prepared)
    return result


@pytest.fixture
def tree(workspace: Path) -> Path:
    """src/main.py, a .git/ folder and a .gitignore listing build/ (real git repo)."""
    (workspace / "src").mkdir()
    (workspace / "src" / "main.py").write_text("import os\n\ndef main() -> None:\n    pass\n")
    (workspace / "src" / "util.txt").write_text("def main is mentioned here\n")
    (workspace / "build").mkdir()
    (workspace / "build" / "gen.py").write_text("def main() -> None: ...\n")
    (workspace / ".gitignore").write_text("build/\n")
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    (workspace / ".git" / "hooks" / "hook.py").write_text("def main(): ...\n")
    return workspace


async def test_glob_outside_the_workspace_returns_absolute_paths(
    workspace: Path, ctx: ToolContext
) -> None:
    outside = workspace.parent / "elsewhere"
    outside.mkdir()
    (outside / "x.py").write_text("x\n")

    result = await _run(GlobTool(), ctx, pattern="*.py", path=str(outside))

    assert result.output.splitlines() == [str(outside / "x.py")]


















def _git_init(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)


@pytest.fixture
def nested_repo(workspace: Path) -> Path:
    (workspace / "top.py").write_text("top\n")
    _git_init(workspace)
    nested = workspace / "nested"
    nested.mkdir()
    _git_init(nested)
    (nested / "in.py").write_text("inner\n")
    return workspace


# --- protected paths (guardrails AC6) -------------------------------------------------


@pytest.fixture
def secrets(workspace: Path) -> Path:
    (workspace / ".env").write_text("password=hunter2\n")
    (workspace / "app.py").write_text("password = os.environ['P']\n")
    (workspace / "server.pem").write_text("password\n")
    (workspace / ".env.example").write_text("password=\n")
    return workspace








