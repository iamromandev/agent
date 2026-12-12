"""What the server found and why it serves what it serves: tool listings and the `--check` report."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest
from entry import fakes
from sdk.guardrails.setup import prepare

from image import main
from image.clients import mflux as gen


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for item in value.values() for s in _strings(item)]
    if isinstance(value, list):
        return [s for item in value for s in _strings(item)]
    return []


def test_no_listed_text_holds_an_unfilled_placeholder(
    tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = fakes(tmp_path)
    monkeypatch.setattr(gen, "find_mflux", lambda *a, command=gen.COMMAND, **k: folder / command)
    tools = main.build_tools(prepare(workspace, None, None, {}), os.environ)
    assert len(tools) == 3
    for tool in tools:
        for text in [tool.description, *_strings(tool.parameters)]:
            assert re.search(r"\{[A-Z_]+\}", text) is None, (tool.name, text)


def test_check_reports_each_missing_command_the_settings_and_the_workspace(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gen, "find_mflux", lambda *a, **k: None)
    report = main.check_text({"AGENT_IMAGE_TIMEOUT": "42"}, workspace)
    for name in (gen.COMMAND, gen.EDIT_COMMAND, gen.UPSCALE_COMMAND):
        assert f"{name}: not found" in report
    assert "serving no tools" in report
    assert str(workspace) in report and "timeout: 42" in report
