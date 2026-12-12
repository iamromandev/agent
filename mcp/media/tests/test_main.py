"""What the server found and why it serves what it serves: tool listings and the `--check` report."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest
from entry import fakes
from sdk.guardrails.setup import prepare

from media import main
from media.tools import core
from media.tools import media as tools_media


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
    monkeypatch.setattr(core, "find_speech", lambda *a, **k: folder / "speech_helper.py")
    monkeypatch.setattr(core, "find_ffmpeg", lambda *a, **k: folder / "ffmpeg-fake")
    monkeypatch.setattr(core, "MEDIA_HELPER", folder / "media_helper.py")
    monkeypatch.setattr(tools_media, "MEDIA_HELPER", folder / "media_helper.py")
    tools = main.build_tools(prepare(workspace, None, None, {}), os.environ)
    assert [tool.name for tool in tools] == ["speak", "assemble_video"]
    for tool in tools:
        for text in [tool.description, *_strings(tool.parameters)]:
            assert re.search(r"\{[A-Z_]+\}", text) is None, (tool.name, text)


def test_check_reports_each_missing_engine_the_settings_and_the_workspace(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(core, "find_speech", lambda *a, **k: None)
    monkeypatch.setattr(core, "find_ffmpeg", lambda *a, **k: None)
    report = main.check_text({"AGENT_VIDEO_TIMEOUT": "42"}, workspace)
    assert "speak: not offered" in report and "assemble_video: not offered" in report
    assert "serving no tools" in report
    assert str(workspace) in report and "video timeout: 42" in report
