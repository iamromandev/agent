"""`agent acp`: its options, and that no other command pays for the protocol's library."""

from __future__ import annotations

import subprocess
import sys

import pytest
import typer.rich_utils
from typer.testing import CliRunner

from src.main import app

runner = CliRunner()


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """The model of every `serve` call, recorded instead of serving."""
    import engine.acp.serve as acp_serve

    models: list[str | None] = []

    def fake(model: str | None = None) -> int:
        models.append(model)
        return 0

    monkeypatch.setattr(typer.rich_utils, "FORCE_TERMINAL", False)
    monkeypatch.setattr(acp_serve, "serve", fake)
    return models


def test_the_model_can_be_given_before_or_after_acp(served: list[str | None]) -> None:
    # Bug caught: `agent --model x acp` ignores the model silently.
    for argv in (["acp"], ["acp", "--model", " m1 "], ["--model", "m2", "acp"], ["--model", "m2", "acp", "--model", "m1"]):
        assert runner.invoke(app, argv).exit_code == 0
    assert served == [None, "m1", "m2", "m1"]


def test_options_that_make_no_sense_for_an_editor_are_usage_errors(served: list[str | None]) -> None:
    # Bug caught: `agent --resume x acp` starts and the option is silently dropped.
    for argv in (["--shared", "acp"], ["--continue", "acp"], ["--resume", "x", "acp"], ["--resume", "acp"], ["acp", "--model", " "]):
        result = runner.invoke(app, argv)
        assert result.exit_code == 2, argv
    assert served == []


def test_the_other_commands_do_not_import_the_protocol_library() -> None:
    # Bug caught: a top-level import makes `agent`, `agent run` and `agent --help` load it (NFR6).
    code = "import sys, src.main, src.ui, engine.headless; sys.exit('acp' in sys.modules or 'engine.acp' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], timeout=60).returncode == 0
