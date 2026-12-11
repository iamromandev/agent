"""The `--shared` daemon loads no plugin, but its trust prompts still list the lsp plugin's servers (via `trust_needs`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

from engine.configguard import GlobalMarker, marker_path
from engine.permissions.config import project_settings_path
from engine.plugins import discover
from engine.testing.daemon import data_home, serve
from lsp_plugin.config.table import BUILTINS
from lsp_plugin.main import LspPlugin
from lsp_plugin.testing import fake_lsp

__all__ = ["data_home", "serve"]


def _plugin():
    return discover([SimpleNamespace(name="lsp", load=LspPlugin, dist=SimpleNamespace(name="agent-plugin-lsp"))])


def _settings(tmp_path: Path) -> tuple[dict[str, object], str]:
    (tmp_path / "bin").mkdir(exist_ok=True)
    program = fake_lsp(tmp_path / "bin", "mine")
    # the built-ins are switched off: which of them is on PATH is not this test's business
    off: dict[str, object] = {b.name: False for b in BUILTINS}
    return {"lsp": {"servers": {**off, "mine": {"command": str(program), "extensions": [".m"], "env": {"NODE_OPTIONS": "-r y"}}}}}, str(program)


async def test_the_daemons_project_ask_lists_the_project_lsp_server(serve, tmp_path: Path) -> None:
    data, program = _settings(tmp_path)

    def setup(ws: Path) -> None:
        (ws / ".agent").mkdir(parents=True, exist_ok=True)
        project_settings_path(ws).write_text(json.dumps(data))

    served = await serve(setup=setup, plugins_found=_plugin(), plugin_evidence=True)
    asks = (await served.open(served.client("A")))["snapshot"]["asks"]
    (ask,) = [a for a in asks if a["kind"] == "permission_trust"]
    assert f"lsp mine: {program}  (env: NODE_OPTIONS)" in ask["request"]["lines"]
    assert "1 language server" in ask["request"]["title"]
    assert ask["request"]["header"] == [".agent/settings.json in this folder wants to start these language servers on your machine:"]


async def test_the_daemons_global_ask_lists_the_held_global_lsp_server(serve, tmp_path: Path) -> None:
    data, program = _settings(tmp_path)

    def setup(ws: Path) -> None:
        folder = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "settings.json").write_text(json.dumps(data))
        GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])

    served = await serve(setup=setup, plugins_found=_plugin(), plugin_evidence=True)
    asks = (await served.open(served.client("A")))["snapshot"]["asks"]
    (ask,) = [a for a in asks if a["kind"] == "global_trust"]
    assert f"lsp mine: {program}  (env: NODE_OPTIONS)" in ask["request"]["lines"]
