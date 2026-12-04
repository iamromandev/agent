"""The daemon's trust asks list what plugins put in the hash (`plugin_evidence=True`), like the app's prompts."""

from __future__ import annotations

import json
import os
from pathlib import Path

from sdk.plugins import TrustItems, TrustNeeds
from src.configguard import GlobalMarker, marker_path
from src.permissions.config import project_settings_path
from src.plugins import discover

from tests.test_plugin_trust import GLOBAL_ITEMS, ITEMS, Trusty
from tests.test_plugins import ep


def _project(ws: Path) -> None:
    (ws / ".agent").mkdir(parents=True, exist_ok=True)
    project_settings_path(ws).write_bytes(json.dumps({"widgets": True}).encode())


def _held_global(ws: Path) -> None:
    _project(ws)
    folder = Path(os.environ["XDG_CONFIG_HOME"]) / "agent"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text("{}")
    GlobalMarker(marker_path()).write(["~/.config/agent/settings.json"])


def _plugin(items: TrustItems | None, global_items: TrustItems | None = None):
    return discover([ep("w", Trusty("w", TrustNeeds(items, global_items, b"EV")))])


async def test_the_daemons_project_ask_lists_the_plugin_items_and_their_count(serve) -> None:
    # Bug caught: the daemon asking about allow rules only while the stored hash also covers plugin evidence.
    served = await serve(setup=_project, plugins_found=_plugin(ITEMS), plugin_evidence=True)

    asks = (await served.open(served.client("A")))["snapshot"]["asks"]

    (ask,) = [a for a in asks if a["kind"] == "permission_trust"]
    request = ask["request"]
    assert "widget a" in request["lines"] and "1 widget" in request["title"]
    assert "H" in request["header"] and "F" in request["footer"] and "widgets" in request["accept"]


async def test_the_daemons_global_ask_lists_the_plugins_global_items(serve) -> None:
    served = await serve(setup=_held_global, plugins_found=_plugin(ITEMS, GLOBAL_ITEMS), plugin_evidence=True)

    asks = (await served.open(served.client("A")))["snapshot"]["asks"]

    (ask,) = [a for a in asks if a["kind"] == "global_trust"]
    assert "widget g" in ask["request"]["lines"] and "1 widget" in ask["request"]["title"]
