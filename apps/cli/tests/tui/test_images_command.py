"""/images in the app: status, pull, cancel, and what stays out of the way (AC5, AC6, AC8, AC10, AC13)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from core.engine.guardrails.setup import Guardrails
from core.engine.image_pull import ImagePuller, Role
from core.engine.imagegen import EDIT_EXTRA, UPSCALE_EXTRA, MfluxGenerator
from core.testing.image_fakes import fake_mflux
from src.tui.widgets.status import StatusBar
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, type_and_send, until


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


def _puller(tmp_path: Path, edit: bool = True, gen: bool = True, upscale: bool = True) -> ImagePuller:
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    guard = Guardrails.off(tmp_path)
    generators: dict[Role, MfluxGenerator | None] = {
        "generate": MfluxGenerator(fake_mflux(folder, "g"), "org/gen", None, guard) if gen else None,
        "edit": MfluxGenerator(fake_mflux(folder, "e"), "org/edit", None, guard, extra=EDIT_EXTRA) if edit else None,
        "upscale": (
            MfluxGenerator(fake_mflux(folder, "u"), "seedvr2-3b", None, guard, extra=UPSCALE_EXTRA, kind="upscale")
            if upscale
            else None
        ),
    }
    return ImagePuller(generators, None, guard, env={"HF_HUB_CACHE": str(tmp_path / "hub")})


@pytest.fixture(autouse=True)
def _hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))






async def test_status_shows_partial_and_a_local_folder(make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _cache(tmp_path, "org/edit", incomplete=True)
    local = tmp_path / "weights"
    local.mkdir()
    guard = Guardrails.off(tmp_path)
    folder = tmp_path / "bin"
    folder.mkdir()
    puller = ImagePuller(
        {"generate": MfluxGenerator(fake_mflux(folder, "g"), str(local), None, guard), "edit": MfluxGenerator(fake_mflux(folder, "e"), "org/edit", None, guard)},
        None, guard, env={"HF_HUB_CACHE": str(tmp_path / "hub")},
    )
    app = make_app(images=puller)
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images")
        await until(pilot, lambda: any("local folder" in n for n in _notices(app)))
        text = next(n for n in _notices(app) if "local folder" in n)
    assert "edit: org/edit - partial" in text






async def test_pull_runs_generate_then_edit_then_upscale(make_app: AppFactory, tmp_path: Path) -> None:
    _cache(tmp_path, "org/gen")
    _cache(tmp_path, "org/edit")
    app = make_app(images=_puller(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images pull")
        await until(pilot, lambda: any("upscale model ready" in n for n in _notices(app)))
        ready = [n for n in _notices(app) if "model ready" in n]
        assert [n.split()[1] for n in ready] == ["generate", "edit", "upscale"]
        assert app.query_one(StatusBar).background == ""






async def test_pull_gen_runs_only_generate(make_app: AppFactory, tmp_path: Path) -> None:
    _cache(tmp_path, "org/gen")
    app = make_app(images=_puller(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images pull gen")
        await until(pilot, lambda: any("generate model ready" in n for n in _notices(app)))
        await pilot.pause(0.2)
        assert not any("edit model" in n for n in _notices(app))






def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


async def test_a_pull_failure_is_shown_and_nothing_is_saved_to_the_session(
    make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_MFLUX_MODE", "fail")
    monkeypatch.setenv("FAKE_MFLUX_LINES", "1")
    monkeypatch.setenv("AGENT_SESSIONS_DIR", str(tmp_path / "sess"))
    _cache(tmp_path, "org/edit")
    app = make_app(images=_puller(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images pull edit")
        await until(pilot, lambda: any("edit model pull failed: mflux failed (exit 1)" in n for n in _notices(app)))
        assert app.agent.history == []
    assert not list((tmp_path / "sess").rglob("*.jsonl"))






async def test_pull_upscale_warms_only_the_upscaler(make_app: AppFactory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dump = tmp_path / "dump.json"
    monkeypatch.setenv("FAKE_MFLUX_DUMP", str(dump))
    app = make_app(images=_puller(tmp_path))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/images pull upscale")
        await until(pilot, lambda: any("upscale model ready" in n for n in _notices(app)))
        assert [n for n in _notices(app) if ("model ready" in n and "generate" in n) or "edit model" in n] == []
    argv = json.loads(dump.read_text())["argv"]
    assert argv[argv.index("--resolution") + 1] == "2x"
