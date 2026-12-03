"""The static project scan: what it finds, what it skips, and that it stays inside the workspace."""

from __future__ import annotations

from pathlib import Path

from core.engine.facts import scan

# makefile (R2, AC1)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


# manifests (R3, R4, AC2, AC3)

PYPROJECT = """
[project]
name = "agent-cli"
requires-python = "==3.15.0"

[project.scripts]
agent = "src.main:app"

[tool.pytest.ini_options]
asyncio_mode = "auto"
"""


PACKAGE = '{"name": "web", "scripts": {"web:test": "bun test", "dev": "vite", "web:format": "prettier"}}'


# workflows (R5, AC4)


def test_run_under_defaults_alone_yields_no_command(tmp_path: Path) -> None:
    text = """jobs:
  a:
    defaults:
      run:
        shell: bash
    steps:
      - uses: x
"""
    _write(tmp_path / ".github" / "workflows" / "ci.yml", text)
    (workflow,) = scan(tmp_path).workflows
    assert workflow.commands == ()
    assert scan(tmp_path).empty


# safety and speed (R7, NFR1-NFR3, AC5, AC6, AC14)


# review fixes: odd names, makefile directives, help comments, workflow reader
