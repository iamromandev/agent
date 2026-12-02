"""`/lsp`: the text of `info.lsp_summary`."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from core.engine.lsp.config import LspSetup, ServerSpec
from core.engine.lsp.hub import LspHub
from core.info import lsp_summary
from core.testing.lsp_fakes import fake_lsp


def hub(*specs: ServerSpec, warnings: tuple[str, ...] = ()) -> LspHub:
    return LspHub(LspSetup(True, False, specs, warnings), Path("."), dict(os.environ), wait=1, start_wait=1, max_lines=20)


def test_without_a_hub_it_says_how_to_turn_lsp_on() -> None:
    assert lsp_summary(None) == 'LSP is off (set "lsp": true in settings)'


def test_a_hub_with_no_server_says_so() -> None:
    assert lsp_summary(hub()) == "No language servers found."


def test_each_server_is_one_escaped_line_idle_until_a_file_matches_and_warnings_follow() -> None:
    spec = ServerSpec("ty\x1b", "/bin/ty", (), frozenset({".py"}), {}, "global")
    other = ServerSpec("ruff", "/bin/ruff", (), frozenset({".py"}), {}, "project")
    text = lsp_summary(hub(spec, other, warnings=("lsp: something odd",)))
    assert text.splitlines() == ["ty\\x1b (global) idle", "ruff (project) idle", "lsp: something odd"]


async def test_a_running_server_shows_its_navigation_capabilities(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    monkeypatch.setenv("FAKE_LSP_NONAV", "")
    spec = ServerSpec("ty", str(fake_lsp(tmp_path, "ty")), (), frozenset({".py"}), {}, "global")
    found = LspHub(LspSetup(True, False, (spec,), ()), tmp_path, dict(os.environ), wait=3, start_wait=5, max_lines=20)
    params = {"textDocument": {"uri": (tmp_path / "a.py").as_uri()}, "position": {"line": 0, "character": 0}}
    await found.navigate("def", tmp_path / "a.py", "x = 1\n", "textDocument/definition", params, lambda event: None)
    assert lsp_summary(found) == "ty (global) running (def, refs, symbols)"
    await found.close()
