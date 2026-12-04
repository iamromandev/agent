"""The CLI's image and media extras only forward to their plugins; the web plugin is a regular dependency."""

from __future__ import annotations

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _data() -> dict:
    return tomllib.loads(PYPROJECT.read_text())


def test_the_extras_forward() -> None:
    extras = _data()["project"]["optional-dependencies"]
    assert extras["image"] == ["agent-plugin-image"]
    assert extras["media"] == ["agent-plugin-media"]


def test_the_web_plugin_is_a_default_dependency() -> None:
    project = _data()["project"]
    assert "agent-plugin-web" in project["dependencies"]
    assert "agent-plugin-web" in _data()["tool"]["uv"]["sources"]
