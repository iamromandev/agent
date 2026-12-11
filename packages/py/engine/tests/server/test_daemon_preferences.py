"""`POST /v1/preferences/theme`: in `--shared` the daemon saves the theme, under its own config watch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.configwatch import Cause


async def test_the_route_saves_the_theme_and_the_daemons_guard_sees_no_change(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the daemon writes without own_write, so its guard revokes the global rules and writes the marker.
    config = tmp_path / "config"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    settings = config / "agent" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"permissions": {"allow": ["read"]}}))
    served = await serve()
    http = served.client("A")

    response = await http.post("/v1/preferences/theme", json={"theme": "nord"})
    served.daemon.rt.config_watch.check(Cause.background())

    assert response.status_code == 204
    assert json.loads(settings.read_text()) == {"permissions": {"allow": ["read"]}, "tui": {"theme": "nord"}}
    assert served.daemon.rt.config_guard.changes == []
