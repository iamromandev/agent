"""Who gets generate_image: the app's main agent only, and only when mflux is found (AC1, AC2, AC3)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from pathlib import Path

import pytest
from core.config.settings import get_settings
from core.engine.imagegen import COMMAND, EDIT_COMMAND, UPSCALE_COMMAND
from core.engine.tools.image import EditImageTool, GenerateImageTool, UpscaleImageTool
from core.runtime import Runtime, build_runtime
from core.testing.fakes import FakeCatalog, ScriptedProvider
from core.testing.image_fakes import fake_mflux


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENT_IMAGE_MODEL", "a/b")
    monkeypatch.setenv("AGENT_IMAGE_EDIT_MODEL", "e/m")
    monkeypatch.setenv("AGENT_IMAGE_UPSCALE_MODEL", "u/m")
    monkeypatch.setenv("AGENT_IMAGE_TIMEOUT", "42")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    folder = tmp_path / "ws"
    folder.mkdir()
    return folder


class _NoApprover:
    async def ask(self, request):  # pragma: no cover
        raise AssertionError


def _build(ws: Path, **kwargs: object) -> Runtime:
    rt = build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), **kwargs)  # ty: ignore[invalid-argument-type]
    asyncio.run(rt.close())
    return rt


def _image_tools(rt: Runtime) -> list[GenerateImageTool]:
    agent = rt.agent_factory(_NoApprover())
    return [t for t in agent.tools if isinstance(t, GenerateImageTool)]


def _edit_tools(rt: Runtime) -> list[EditImageTool]:
    agent = rt.agent_factory(_NoApprover())
    return [t for t in agent.tools if isinstance(t, EditImageTool)]


def _upscale_tools(rt: Runtime) -> list[UpscaleImageTool]:
    agent = rt.agent_factory(_NoApprover())
    return [t for t in agent.tools if isinstance(t, UpscaleImageTool)]


def _finder(generate: Path | None, edit: Path | str | None = "same", upscale: Path | None = None):
    """A `find_mflux` stand-in: one answer per command name."""
    answers = {COMMAND: generate, EDIT_COMMAND: generate if edit == "same" else edit, UPSCALE_COMMAND: upscale}
    return lambda command=COMMAND: answers.get(command)






















def test_close_cancels_a_running_pull_and_kill_all_reaches_the_puller(
    ws: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("core.engine.imagegen.find_mflux", _finder(fake_mflux(tmp_path)))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("FAKE_MFLUX_MODE", "sleep")
    monkeypatch.setenv("FAKE_MFLUX_PIDS", str(tmp_path / "pids"))
    rt = build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), images=True)
    assert rt.images is not None
    puller = rt.images
    notes: list[tuple[str, str]] = []

    async def emit(level: str, text: str) -> None:
        notes.append((level, text))

    async def scenario() -> None:
        task = asyncio.create_task(puller.pull(("generate",), emit, lambda text: None))
        for _ in range(100):
            if (tmp_path / "pids").exists() and (tmp_path / "pids").read_text().count(" "):
                break
            await asyncio.sleep(0.05)
        assert puller.busy
        await rt.close()
        assert not puller.busy
        assert task.cancelled() or task.done()

    asyncio.run(scenario())
    assert notes[-1] == ("warn", "image pull cancelled")
    called: list[bool] = []
    monkeypatch.setattr(puller, "kill_all", lambda: called.append(True))
    rt.kill_all()
    assert called == [True]






def _speak_tools(rt: Runtime) -> list:
    from core.engine.tools.media import SpeakTool

    agent = rt.agent_factory(_NoApprover())
    return [t for t in agent.tools if isinstance(t, SpeakTool)]






def _video_tools(rt: Runtime) -> list:
    from core.engine.tools.media import AssembleVideoTool

    agent = rt.agent_factory(_NoApprover())
    return [t for t in agent.tools if isinstance(t, AssembleVideoTool)]




