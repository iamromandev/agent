from __future__ import annotations

from pathlib import Path

import pytest
import src.tui
import typer.rich_utils
from src.main import app
from src.tui import StartChoice
from typer.testing import CliRunner

runner = CliRunner()


@pytest.fixture(autouse=True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Typer forces colour at import when GITHUB_ACTIONS/FORCE_COLOR is set, which splits the
    text the tests look for with ANSI codes; render plain so the tests read the same everywhere."""
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


class Opened(list):
    """What `src.tui.run` was called with: `(workspace, start)` items, and the `--model` values in `models`."""

    models: list[str | None]
    shared: list[bool]


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[Path, StartChoice]]:
    """What `src.tui.run` was called with."""
    calls = Opened()
    calls.models = []
    calls.shared = []

    def fake_run(workspace: Path, start: StartChoice, model: str | None = None, shared: bool = False) -> None:
        calls.append((workspace, start))
        calls.models.append(model)
        calls.shared.append(shared)

    monkeypatch.setattr(src.tui, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    return calls




def test_resume_without_a_value_opens_the_picker(opened: list[tuple[Path, StartChoice]]) -> None:
    result = runner.invoke(app, ["--resume"])

    assert result.exit_code == 0
    assert opened == [(Path.cwd(), StartChoice("pick"))]






def test_without_model_run_gets_none(opened: Opened) -> None:
    runner.invoke(app, [])

    assert opened.models == [None]






@pytest.mark.parametrize(
    "args",
    [["-p", "hi"]],
)
def test_the_removed_headless_options_are_unknown_options(opened: Opened, args: list[str]) -> None:
    result = runner.invoke(app, args)

    assert result.exit_code == 2
    assert "No such option" in result.output
    assert opened == []


class DaemonCalls(list):
    """What `core.server.serve.serve` and `stop` were called with, as `(name, workspace)`; `running` is what `stop`
    answers."""

    running = True


@pytest.fixture
def daemon_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> DaemonCalls:
    import core.server.serve as served

    calls = DaemonCalls()

    def fake_serve(workspace: Path) -> int:
        calls.append(("serve", workspace))
        return 1

    def fake_stop(workspace: Path) -> bool:
        calls.append(("stop", workspace))
        return calls.running

    monkeypatch.setattr(served, "serve", fake_serve)
    monkeypatch.setattr(served, "stop", fake_stop)
    monkeypatch.chdir(tmp_path)
    return calls


def test_serve_runs_the_daemon_for_this_folder_and_passes_its_exit_code(
    daemon_calls: DaemonCalls, opened: Opened, tmp_path: Path
) -> None:
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 1 and daemon_calls == [("serve", tmp_path)] and opened == []

    other = tmp_path / "other"
    other.mkdir()
    runner.invoke(app, ["serve", "--workspace", str(other)])
    assert daemon_calls[-1] == ("serve", other)






def test_stop_reports_an_unusable_run_folder_in_one_line_and_exits_1(
    daemon_calls: DaemonCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    import core.server.serve as served
    from core.server.paths import RunDirError

    def refused(workspace: Path) -> bool:
        raise RunDirError("/x/agent/run is not owned by the current user")

    monkeypatch.setattr(served, "stop", refused)
    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 1
    assert result.output.strip() == "agent stop: /x/agent/run is not owned by the current user"




