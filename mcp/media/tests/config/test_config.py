"""The server reads its own settings from the process environment only."""

from __future__ import annotations

from pathlib import Path

import pytest

from media.config.settings import MediaSettings, load


def _load(environ: dict[str, str]) -> tuple[MediaSettings, list[str]]:
    warnings: list[str] = []
    return load(warnings.append, environ), warnings


def test_defaults() -> None:
    assert _load({}) == (MediaSettings("mlx-community/Kokoro-82M-bf16", 300.0, 900.0), [])


def test_the_environment_sets_the_model_and_timeouts() -> None:
    env = {"AGENT_SPEECH_MODEL": "a/b", "AGENT_SPEECH_TIMEOUT": "5", "AGENT_VIDEO_TIMEOUT": "7.5"}
    assert _load(env) == (MediaSettings("a/b", 5.0, 7.5), [])


def test_the_workspace_env_file_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("AGENT_SPEECH_TIMEOUT=7\nAGENT_SPEECH_MODEL=file/model\n")
    monkeypatch.chdir(tmp_path)
    settings, _ = _load({})
    assert settings == MediaSettings("mlx-community/Kokoro-82M-bf16", 300.0, 900.0)


@pytest.mark.parametrize("name", ["AGENT_SPEECH_TIMEOUT", "AGENT_VIDEO_TIMEOUT"])
def test_an_invalid_timeout_warns_by_name_and_uses_the_default(name: str) -> None:
    for bad in ("0", "-3", "abc", "nan", "inf"):
        settings, warnings = _load({name: bad})
        assert settings.speech_timeout == 300.0 and settings.video_timeout == 900.0
        assert warnings == [f"{name} must be a number greater than 0; using {300 if 'SPEECH' in name else 900}"]
