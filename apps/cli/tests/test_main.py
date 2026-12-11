from __future__ import annotations

from pathlib import Path

import pytest
import typer.rich_utils
from typer.testing import CliRunner

from cli.main import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Typer forces colour at import when GITHUB_ACTIONS/FORCE_COLOR is set, which splits the
    text the tests look for with ANSI codes; render plain so the tests read the same everywhere."""
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


class DaemonCalls(list):
    """What `engine.server.serve.serve` and `stop` were called with, as `(name, workspace)`; `running` is what `stop`
    answers."""

    running = True


@pytest.fixture
def daemon_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> DaemonCalls:
    import engine.server.serve as served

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


def test_stop_reports_an_unusable_run_folder_in_one_line_and_exits_1(
    daemon_calls: DaemonCalls, monkeypatch: pytest.MonkeyPatch
) -> None:
    import engine.server.serve as served
    from engine.server.paths import RunDirError

    def refused(workspace: Path) -> bool:
        raise RunDirError("/x/agent/run is not owned by the current user")

    monkeypatch.setattr(served, "stop", refused)
    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 1
    assert result.output.strip() == "agent stop: /x/agent/run is not owned by the current user"


class Seen:
    """The options `agent run` handed to the engine, recorded instead of running a turn."""

    def __init__(self) -> None:
        self.options: list[object] = []


@pytest.fixture
def seen_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Seen:
    from engine import headless

    recorded = Seen()

    def fake(options: object, callbacks: object, **kwargs: object) -> int:
        recorded.options.append(options)
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(headless, "run_headless", fake)
    return recorded


@pytest.mark.parametrize("argv", [["run", "--resume"], ["run", "hi", "--resume"]], ids=["bare", "after-prompt"])
def test_bare_resume_after_run_is_refused_as_a_usage_error(seen_run: Seen, argv: list[str]) -> None:
    # Bug caught: `agent run --resume` fails with Click's generic "requires an argument", or starts a turn.
    result = runner.invoke(app, argv)
    assert result.exit_code == 2
    assert "--resume requires a session id in agent run" in result.output
    assert seen_run.options == []
