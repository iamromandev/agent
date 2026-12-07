from __future__ import annotations

from pathlib import Path

import cli.tui
import pytest
import typer.rich_utils
from cli.main import app
from cli.tui import StartChoice
from typer.testing import CliRunner

runner = CliRunner()


@pytest.fixture(autouse=True)
def plain_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """Typer forces colour at import when GITHUB_ACTIONS/FORCE_COLOR is set, which splits the
    text the tests look for with ANSI codes; render plain so the tests read the same everywhere."""
    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)


class Opened(list):
    """What `cli.tui.run` was called with: `(workspace, start)` items, and the `--model` values in `models`."""

    models: list[str | None]
    shared: list[bool]


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[Path, StartChoice]]:
    """What `cli.tui.run` was called with."""
    calls = Opened()
    calls.models = []
    calls.shared = []

    def fake_run(workspace: Path, start: StartChoice, model: str | None = None, shared: bool = False) -> None:
        calls.append((workspace, start))
        calls.models.append(model)
        calls.shared.append(shared)

    monkeypatch.setattr(cli.tui, "run", fake_run)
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
    """What `src.server.serve.serve` and `stop` were called with, as `(name, workspace)`; `running` is what `stop`
    answers."""

    running = True


@pytest.fixture
def daemon_calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> DaemonCalls:
    import src.server.serve as served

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
    import src.server.serve as served
    from src.server.paths import RunDirError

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
    from src import headless

    recorded = Seen()

    def fake(options: object, callbacks: object, **kwargs: object) -> int:
        recorded.options.append(options)
        return 0

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(headless, "run_headless", fake)
    return recorded


@pytest.mark.parametrize(
    "argv",
    [["--model", "qwen", "--continue", "run", "hi"], ["run", "--model", "qwen", "--continue", "hi"]],
    ids=["before-run", "after-run"],
)
def test_model_and_continue_work_before_or_after_run(seen_run: Seen, argv: list[str]) -> None:
    # Bug caught: a root option placed before `run` is dropped, or one placed after it is not read.
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    options = seen_run.options[0]
    assert (options.model, options.continue_, options.prompt) == ("qwen", True, "hi")  # ty: ignore[unresolved-attribute]


def test_resume_without_a_value_before_run_is_not_taken_as_the_session_id(seen_run: Seen) -> None:
    # Bug caught: `agent --resume run "hi"` reads "run" as the session id, so the subcommand is never run.
    result = runner.invoke(app, ["--resume", "run", "hi"])
    assert result.exit_code == 2
    assert "--resume requires a session id in agent run" in result.output
    assert seen_run.options == []


def test_resume_with_an_id_before_run_names_that_session(seen_run: Seen) -> None:
    # Bug caught: the id given before `run` is lost, or swallowed as the prompt.
    result = runner.invoke(app, ["--resume", "01ABC", "run", "hi"])
    assert result.exit_code == 0, result.output
    options = seen_run.options[0]
    assert (options.resume, options.prompt) == ("01ABC", "hi")  # ty: ignore[unresolved-attribute]


@pytest.mark.parametrize("argv", [["run", "--resume"], ["run", "hi", "--resume"]], ids=["bare", "after-prompt"])
def test_bare_resume_after_run_is_refused_as_a_usage_error(seen_run: Seen, argv: list[str]) -> None:
    # Bug caught: `agent run --resume` fails with Click's generic "requires an argument", or starts a turn.
    result = runner.invoke(app, argv)
    assert result.exit_code == 2
    assert "--resume requires a session id in agent run" in result.output
    assert seen_run.options == []
