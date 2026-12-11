"""The static project scan: what it finds, what it skips, and that it stays inside the workspace."""

from __future__ import annotations

from pathlib import Path


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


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
