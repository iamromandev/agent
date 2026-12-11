from __future__ import annotations

import os
from pathlib import Path

import pytest

from lsp_plugin.clients import server as server_module


@pytest.fixture(autouse=True)
def _own_folders(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The developer's own agent data and config folders, and any real language server on PATH, are never touched."""
    base = tmp_path_factory.mktemp("env")
    monkeypatch.setenv("XDG_DATA_HOME", str(base / "xdg"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(base / "config"))
    empty = base / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("FAKE_LSP_DUMP", str(base / "dump.jsonl"))
    monkeypatch.setattr(server_module, "QUIET", 0.1)
    for name in ("AGENT_LSP_WAIT", "AGENT_LSP_START_WAIT", "AGENT_LSP_MAX_DIAGNOSTICS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()


@pytest.fixture
def dump(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return Path(os.environ["FAKE_LSP_DUMP"])
