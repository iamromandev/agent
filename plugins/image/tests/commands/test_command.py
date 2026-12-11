"""The `/images` handler against a fake `CommandHost` (R17, R21, NFR2)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from sdk.guardrails.setup import Guardrails

from image.clients.mflux import MfluxGenerator
from image.commands import images as command
from image.commands.pull import NOT_INSTALLED, ImagePuller, Role
from image.testing import fake_mflux


class FakeHost:
    def __init__(self, workflow: bool = False, accept: bool = True) -> None:
        self.notices: list[tuple[str, str]] = []
        self.statuses: list[str | None] = []
        self.jobs: list[Callable[[], Awaitable[None]]] = []
        self.tasks: list[asyncio.Task[None]] = []
        self.workflow = workflow
        self.accept = accept

    async def notice(self, level: str, text: str) -> None:
        self.notices.append((level, text))

    def start(self, job: Callable[[], Awaitable[None]]) -> bool:
        self.jobs.append(job)
        if self.accept:
            self.tasks.append(asyncio.ensure_future(job()))
        return self.accept

    def status(self, text: str | None) -> None:
        self.statuses.append(text)

    def turn_active(self) -> bool:
        return False

    def workflow_active(self) -> bool:
        return self.workflow


def _puller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str = "") -> ImagePuller:
    monkeypatch.setenv("FAKE_MFLUX_MODE", mode) if mode else None
    guard = Guardrails.off(tmp_path)
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    generators: dict[Role, MfluxGenerator | None] = {"generate": MfluxGenerator(fake_mflux(folder), "org/gen", 5, guard)}
    return ImagePuller(generators, None, guard, env={"HF_HUB_CACHE": str(tmp_path / "hub")})


async def test_no_puller_or_no_generator_says_not_installed(tmp_path: Path) -> None:
    host = FakeHost()
    await command.run(None, "", host)
    empty = ImagePuller({}, None, Guardrails.off(tmp_path))
    await command.run(empty, "pull", host)
    assert host.notices == [("info", NOT_INSTALLED)] * 2


async def test_bare_images_shows_the_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost()
    await command.run(_puller(tmp_path, monkeypatch), "", host)
    assert host.notices[0][0] == "info"
    assert "org/gen" in host.notices[0][1]


@pytest.mark.parametrize("text", ["pull all", "pull gen edit", "cancel now", "bogus"])
async def test_wrong_arguments_give_the_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    host = FakeHost()
    await command.run(_puller(tmp_path, monkeypatch), text, host)
    assert host.notices == [("warn", "usage: /images [pull [gen|edit|upscale] | cancel]")]
    assert host.jobs == []


async def test_cancel_with_no_pull(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost()
    await command.run(_puller(tmp_path, monkeypatch), "cancel", host)
    assert host.notices == [("info", "no image pull is running")]


async def test_pull_is_refused_while_a_workflow_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost(workflow=True)
    puller = _puller(tmp_path, monkeypatch)
    await command.run(puller, "pull", host)
    assert host.notices == [("warn", command.WORKFLOW_RUNNING)]
    assert not puller.busy


async def test_a_second_pull_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost(accept=False)
    puller = _puller(tmp_path, monkeypatch)
    puller.reserve()
    await command.run(puller, "pull gen", host)
    assert host.notices == [("warn", "an image pull is already running")]


async def test_a_refused_start_releases_the_claim(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost(accept=False)
    puller = _puller(tmp_path, monkeypatch)
    await command.run(puller, "pull", host)
    assert not puller.busy
    assert host.notices == [("warn", "an image pull is already running")]


async def test_a_pull_reports_progress_then_clears_the_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost()
    puller = _puller(tmp_path, monkeypatch)
    await command.run(puller, "pull gen", host)
    await asyncio.gather(*host.tasks)
    assert any(s and s.startswith("images: ") for s in host.statuses)
    assert host.statuses[-1] is None
    assert any("model ready" in text for _, text in host.notices)
    assert not puller.busy


async def test_a_crashing_pull_is_a_warn_notice_and_clears_the_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = FakeHost()
    puller = _puller(tmp_path, monkeypatch)

    async def boom(roles, emit, progress) -> None:
        raise ValueError("kaput " + "x" * 300)

    monkeypatch.setattr(puller, "pull", boom)
    await command.run(puller, "pull", host)
    await asyncio.gather(*host.tasks)
    level, text = host.notices[-1]
    assert level == "warn"
    assert text.startswith("image pull failed: ValueError") is False
    assert text.startswith("image pull failed: kaput ")
    assert len(text) <= len("image pull failed: ") + 200
    assert host.statuses[-1] is None
