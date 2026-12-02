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


def test_version_prints_the_version() -> None:
    result = runner.invoke(app, ["--version"])

    assert result.stdout.strip() == "0.0.1"


def test_resume_without_a_value_opens_the_picker(opened: list[tuple[Path, StartChoice]]) -> None:
    result = runner.invoke(app, ["--resume"])

    assert result.exit_code == 0
    assert opened == [(Path.cwd(), StartChoice("pick"))]


def test_resume_with_an_id_prefix_resumes_that_session(opened: list[tuple[Path, StartChoice]]) -> None:
    result = runner.invoke(app, ["--resume", "01JF3K"])

    assert result.exit_code == 0
    assert opened == [(Path.cwd(), StartChoice("resume", "01JF3K"))]


def test_resume_without_a_value_before_another_option_still_conflicts(
    opened: list[tuple[Path, StartChoice]],
) -> None:
    result = runner.invoke(app, ["--resume", "--continue"])

    assert result.exit_code == 2
    assert opened == []


def test_without_model_run_gets_none(opened: Opened) -> None:
    runner.invoke(app, [])

    assert opened.models == [None]


def test_a_blank_model_is_a_usage_error(opened: Opened) -> None:
    result = runner.invoke(app, ["--model", "  "])

    assert result.exit_code != 0
    assert opened == []


def test_model_before_a_subcommand_runs_the_subcommand_not_the_agent(opened: Opened) -> None:
    result = runner.invoke(app, ["--model", "x", "health", "check"])

    assert "No such command" not in result.output
    assert opened == []
    assert opened.models == []


@pytest.mark.parametrize(
    "args",
    [["-p", "hi"], ["--print", "x"], ["--allow", "bash"], ["--quiet"], ["--trust-project"], ["--output", "json"]],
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


def test_stop_says_when_no_daemon_runs_and_exits_0(daemon_calls: DaemonCalls, tmp_path: Path) -> None:
    daemon_calls.running = False
    result = runner.invoke(app, ["stop"])
    assert result.exit_code == 0 and "no agent daemon for this folder" in result.output
    assert daemon_calls == [("stop", tmp_path)]


def test_a_word_after_resume_is_its_value_even_when_it_is_serve(daemon_calls: DaemonCalls, opened: Opened) -> None:
    runner.invoke(app, ["--resume", "serve"])
    assert daemon_calls == [] and opened  # `serve` is the session id here: the agent opened, no daemon started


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


def test_shared_opens_the_agent_on_the_daemon_with_the_start_choice(opened: Opened, tmp_path: Path) -> None:
    result = runner.invoke(app, ["--shared", "--continue", "--model", "m"])
    assert result.exit_code == 0
    assert opened == [(tmp_path, StartChoice("continue"))] and opened.shared == [True] and opened.models == ["m"]
    runner.invoke(app, [])
    assert opened.shared[-1] is False  # plain `agent` never touches the daemon


def test_run_shared_opens_the_app_on_the_daemon_and_says_why_when_it_cannot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import core.server.serve as served
    from src.tui import run_shared
    from src.tui.app import AgentApp
    from src.tui.remote import RemotePort

    ran: list[AgentApp] = []
    monkeypatch.setattr(AgentApp, "run", lambda self: ran.append(self))
    models: list[str | None] = []
    monkeypatch.setattr(served, "ensure_daemon", lambda ws, model=None: models.append(model) or tmp_path / "d.sock")
    assert run_shared(tmp_path, StartChoice("continue"), "m") == 0
    assert models == ["m"]  # a daemon started now runs it
    (app,) = ran
    assert isinstance(app.port, RemotePort) and app.port.socket == tmp_path / "d.sock" and app.start.kind == "continue"

    def down(ws: Path, model: str | None = None) -> Path:
        raise TimeoutError("the agent daemon did not start within 10 s (see x.log)")

    monkeypatch.setattr(served, "ensure_daemon", down)
    assert run_shared(tmp_path) == 1
    assert "agent --shared: the agent daemon did not start" in capsys.readouterr().err
