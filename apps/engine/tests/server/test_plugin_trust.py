"""The daemon's trust asks list what plugins put in the hash (`plugin_evidence=True`), like the app's prompts."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from sdk.plugins import TrustItems, TrustNeeds

from engine.configguard import NEXT_LAUNCH, GlobalMarker, marker_path
from engine.permissions.config import project_settings_path
from engine.plugins import discover
from tests.test_plugin_trust import Trusty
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


@pytest.mark.parametrize("later", [True])
async def test_the_daemons_global_trust_notice_says_when_items_return_at_the_next_launch(serve, later: bool) -> None:
    # Bug caught: the daemon not forwarding `next_launch` from plugin global items, so the notice lacks the suffix.
    items = TrustItems(("widget g",), ("widget", "widgets"), "widgets", next_launch=later)
    served = await serve(setup=_held_global, plugins_found=_plugin(None, items), plugin_evidence=True)
    client = served.client("A")
    opened = await served.open(client)
    (ask,) = [a for a in opened["snapshot"]["asks"] if a["kind"] == "global_trust"]
    stream = served.stream(client, opened["session_id"])
    await stream.until(lambda s: bool(s.messages))  # attached before the answer, so the notice streams live

    resp = await client.post(f"/v1/asks/{ask['ask_id']}", json={"trust": True})

    assert resp.status_code == 200
    await stream.until(lambda s: any("global config trusted" in m["text"] for m in s.of("notice")))
    text = next(m["text"] for m in stream.of("notice") if "global config trusted" in m["text"])
    assert text.endswith(NEXT_LAUNCH) is later
