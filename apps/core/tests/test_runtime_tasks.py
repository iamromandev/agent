"""Who gets `tasks`: the app's main agent in a git repository, nobody else."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from core.config.settings import get_settings
from core.engine.task import TaskTool
from core.engine.tasks.runner import TasksTool
from core.runtime import Runtime, build_runtime
from core.testing.fakes import FakeCatalog, ScriptedProvider

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("AGENT_TASKS_MAX_PARALLEL", "3")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class _NoApprover:
    async def ask(self, request):  # pragma: no cover
        raise AssertionError


def _repo(tmp_path: Path) -> Path:
    folder = tmp_path / "ws"
    folder.mkdir()
    subprocess.run(["git", "-C", str(folder), "init", "-q"], check=True, capture_output=True)
    return folder


def _build(ws: Path, **kwargs: object) -> Runtime:
    rt = build_runtime(ws, set(), terminals=False, provider=ScriptedProvider([]), catalog=FakeCatalog([]), **kwargs)  # ty: ignore[invalid-argument-type]
    asyncio.run(rt.close())
    return rt


def _tools(rt: Runtime) -> list[TasksTool]:
    return [t for t in rt.agent_factory(_NoApprover()).tools if isinstance(t, TasksTool)]


def test_the_app_main_agent_in_a_git_repository_gets_tasks_with_the_setting(tmp_path: Path) -> None:
    tools = _tools(_build(_repo(tmp_path), images=True))

    assert len(tools) == 1
    assert tools[0].max_parallel == 3


def test_no_tasks_without_images_flag_or_outside_a_repository(tmp_path: Path) -> None:
    assert _tools(_build(_repo(tmp_path))) == []
    plain = tmp_path / "plain"
    plain.mkdir()
    assert _tools(_build(plain, images=True)) == []


def test_a_child_never_gets_tasks(tmp_path: Path) -> None:
    rt = _build(_repo(tmp_path), images=True)
    agent = rt.agent_factory(_NoApprover())
    task = next(t for t in agent.tools if isinstance(t, TaskTool))

    assert not any(isinstance(t, TasksTool) for t in task._tools)


def test_launch_prunes_task_folders_of_dead_runs_after_seven_days_not_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = tmp_path / "data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    pid = 4_000_000
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            pass
        pid += 1
    root = data / "agent" / "tasks"
    stale, kept = root / f"0123456789abcdef-{pid}", root / f"1123456789abcdef-{pid}"
    for folder, days in ((stale, 8), (kept, 6)):
        folder.mkdir(parents=True)
        old = time.time() - days * 24 * 3600
        os.utime(folder, (old, old))

    _build(_repo(tmp_path), images=True)

    assert not stale.exists()
    assert kept.exists()
