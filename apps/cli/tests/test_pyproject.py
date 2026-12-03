"""The CLI's image and media extras only forward: image to agent-engine, media to the media plugin."""

from __future__ import annotations

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def _data() -> dict:
    return tomllib.loads(PYPROJECT.read_text())


def test_the_extras_forward() -> None:
    extras = _data()["project"]["optional-dependencies"]
    assert extras["image"] == ["agent-engine[image]"]
    assert extras["media"] == ["agent-plugin-media"]
