from __future__ import annotations

import os
from pathlib import Path

import pytest

from engine.lsp import server as server_module


@pytest.fixture(autouse=True)
def _fake_lsp_env(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """No real language server on PATH, the fake one's dump in a test folder, and a short push quiet period."""
    base = tmp_path_factory.mktemp("lsp")
    empty = base / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("FAKE_LSP_DUMP", str(base / "dump.jsonl"))
    monkeypatch.setattr(server_module, "QUIET", 0.1)
    for name in ("AGENT_LSP_WAIT", "AGENT_LSP_START_WAIT", "AGENT_LSP_MAX_DIAGNOSTICS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def dump() -> Path:
    return Path(os.environ["FAKE_LSP_DUMP"])


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root.resolve()
