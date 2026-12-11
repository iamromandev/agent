"""/images in the app: status, pull, cancel, and what stays out of the way (AC5, AC6, AC8, AC10, AC13)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from workflows_plugin.testing import reel_data, workflow

from cli.tui.widgets.status import StatusBar
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, ImagePluginFactory, WorkflowPluginFactory, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _cache(tmp_path: Path, model: str, incomplete: bool = False) -> None:
    folder = tmp_path / "hub" / f"models--{model.replace('/', '--')}"
    (folder / "blobs").mkdir(parents=True)
    (folder / "snapshots" / "r").mkdir(parents=True)
    (folder / "blobs" / "b").write_bytes(b"x" * 1000)
    (folder / "snapshots" / "r" / "f").write_text("l")
    if incomplete:
        (folder / "blobs" / "z.incomplete").write_bytes(b"y")


pytest.importorskip("image.plugin")  # the image extra (Apple Silicon only); the fixture loads the plugin by name


@pytest.fixture(autouse=True)
def _hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))


async def test_a_pull_failure_is_shown_and_nothing_is_saved_to_the_session(
    make_app: AppFactory, image_plugins: ImagePluginFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MFLUX_MODE", "fail")
    monkeypatch.setenv("FAKE_MFLUX_LINES", "1")
    monkeypatch.setenv("AGENT_SESSIONS_DIR", str(tmp_path / "sess"))
    _cache(tmp_path, "org/edit")
    app = make_app(plugins=image_plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images pull edit")
        await until(pilot, lambda: any("edit model pull failed: mflux failed (exit 1)" in n for n in _notices(app)))
        assert app.agent.history == []
    assert not list((tmp_path / "sess").rglob("*.jsonl"))


async def test_pull_upscale_warms_only_the_upscaler(make_app: AppFactory, image_plugins: ImagePluginFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dump = tmp_path / "dump.json"
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(dump))
    app = make_app(plugins=image_plugins())
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images pull upscale")
        await until(pilot, lambda: any("upscale model ready" in n for n in _notices(app)))
        assert [n for n in _notices(app) if ("model ready" in n and "generate" in n) or "edit model" in n] == []
    argv = json.loads(dump.read_text())["argv"]
    assert argv[argv.index("--resolution") + 1] == "2x"


async def test_a_running_pull_refuses_workflows_and_shows_the_status_line(
    make_app: AppFactory,
    image_plugins: ImagePluginFactory,
    workflow_plugins: WorkflowPluginFactory,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_MFLUX_MODE", "sleep")
    monkeypatch.setenv("FAKE_MFLUX_PIDS", str(tmp_path / "pids"))
    app = make_app(plugins=workflow_plugins({"reel": workflow(reel_data())}, also=image_plugins()))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images pull gen")
        await until(pilot, lambda: app.query_one(StatusBar).background.startswith("images:"))
        await type_and_send(pilot, "/workflow run reel x")
        await until(pilot, lambda: any("an image pull is running (/images cancel stops it)" in n for n in _notices(app)))
        await type_and_send(pilot, "/images cancel")
        await until(pilot, lambda: any("image pull cancelled" in n for n in _notices(app)))
        await until(pilot, lambda: app.query_one(StatusBar).background == "")
