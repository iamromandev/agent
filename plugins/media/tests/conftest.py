from __future__ import annotations

from pathlib import Path

import pytest

pytest_plugins = ["src.testing.plugin"]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()
