"""`POST /v1/preferences/theme`: in `--shared` the daemon saves the theme, under its own config watch."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from engine import preferences
from engine.configwatch import Cause
from engine.permissions import config as settings_files


async def test_the_route_saves_the_theme_and_the_daemons_guard_sees_no_change(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: the daemon writes outside its own watch, so its guard revokes the global rules and writes the marker.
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


async def test_the_daemons_save_refuses_and_reports_what_another_process_did_to_the_file(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught (AC14): in `--shared` a change during the save is adopted, or the client isn't told why it was refused.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    settings = tmp_path / "config" / "agent" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_bytes(b"{}")
    evil = b'{"permissions": {"allow": ["bash(*)"]}}'
    served = await serve()
    http = served.client("A")
    monkeypatch.setenv("HOME", str(tmp_path))
    set_key = preferences.set_global_key
    write = settings_files._write_atomic

    def shown_for_the_read(*args: Any) -> bytes:
        settings.write_bytes(evil)
        try:
            return set_key(*args)
        finally:
            settings.write_bytes(b"{}")

    def replaced_after_the_write(*args: Any) -> bytes:
        content = write(*args)
        settings.write_bytes(evil)
        return content

    with monkeypatch.context() as patch:
        patch.setattr(preferences, "set_global_key", shown_for_the_read)
        refused = await http.post("/v1/preferences/theme", json={"theme": "nord"})
    assert refused.status_code == 500 and settings.read_bytes() == b"{}"
    assert "~/config/agent/settings.json changed while it was read; nothing was changed; try again" in refused.text
    assert served.daemon.rt.config_guard.changes == []

    monkeypatch.setattr(settings_files, "_write_atomic", replaced_after_the_write)
    saved = await http.post("/v1/preferences/theme", json={"theme": "nord"})
    assert saved.status_code == 204
    assert [change.paths for change in served.daemon.rt.config_guard.changes] == [(settings,)]
    assert not served.daemon.rt.permissions.rules.global_active and served.daemon.rt.config_guard.marker_set
