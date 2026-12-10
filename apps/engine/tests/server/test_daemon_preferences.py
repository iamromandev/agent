"""`POST /v1/preferences/theme`: in `--shared` the daemon saves the theme, under its own config watch."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from src.client.daemon import DaemonClient, DaemonError
from src.configwatch import Cause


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


async def test_a_bad_name_is_400_and_an_unwritable_file_is_500_with_a_reason(
    serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bug caught: a bad name is written, or a failed write is a crash instead of a reason the client can show, or
    # that reason carries the path's raw control characters to the client's screen.
    config = tmp_path / "con\x1b[31mfig"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    settings = config / "agent" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text("{}")
    settings.chmod(0o400)  # read-only: the reason names the path
    served = await serve()
    http = served.client("A")

    bad = await http.post("/v1/preferences/theme", json={"theme": "a b"})
    broken = await http.post("/v1/preferences/theme", json={"theme": "nord"})

    assert bad.status_code == 400
    assert broken.status_code == 500 and broken.json()["error"]
    assert "fig" in broken.json()["error"] and not any(ord(c) < 32 for c in broken.json()["error"])


async def test_the_client_saves_through_the_route(serve, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: the client method posts to the wrong path or ignores the answer.
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    served = await serve()
    client = DaemonClient(served.socket, "A")
    try:
        await client.save_theme("nord")
    finally:
        await client.aclose()

    assert json.loads((tmp_path / "config" / "agent" / "settings.json").read_text())["tui"] == {"theme": "nord"}


async def test_an_old_daemon_without_the_route_gives_a_clear_error(serve, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a 404 from an older daemon surfaces as a raw DaemonError instead of the advice.
    served = await serve()
    client = DaemonClient(served.socket, "A")

    async def not_found(method: str, path: str, **kwargs: object) -> None:
        raise DaemonError(404, "Not Found")

    monkeypatch.setattr(client, "_call", not_found)
    try:
        with pytest.raises(OSError, match="agent stop"):
            await client.save_theme("nord")
    finally:
        await client.aclose()
