"""The server reads its own settings from the process environment only."""

from __future__ import annotations

from pathlib import Path

import pytest

from image.config.settings import ImageSettings, load


def _load(environ: dict[str, str]) -> tuple[ImageSettings, list[str]]:
    warnings: list[str] = []
    return load(warnings.append, environ), warnings


def test_defaults() -> None:
    settings, warnings = _load({})
    assert settings == ImageSettings(
        "filipstrand/Z-Image-Turbo-mflux-4bit", "black-forest-labs/FLUX.2-klein-4B", "seedvr2-3b", 900.0
    )
    assert warnings == []


def test_the_environment_sets_the_timeout_and_models() -> None:
    env = {"AGENT_IMAGE_TIMEOUT": "5", "AGENT_IMAGE_MODEL": "a/b", "AGENT_IMAGE_EDIT_MODEL": "e/m", "AGENT_IMAGE_UPSCALE_MODEL": "u"}
    settings, warnings = _load(env)
    assert settings == ImageSettings("a/b", "e/m", "u", 5.0)
    assert warnings == []


def test_the_workspace_env_file_is_not_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".env").write_text("AGENT_IMAGE_TIMEOUT=7\nAGENT_IMAGE_MODEL=file/model\n")
    monkeypatch.chdir(tmp_path)
    settings, _ = _load({})
    assert settings.timeout == 900.0
    assert settings.model != "file/model"


def test_an_invalid_timeout_warns_by_name_and_uses_the_default() -> None:
    for bad in ("0", "-3", "abc", "nan", "inf"):
        settings, warnings = _load({"AGENT_IMAGE_TIMEOUT": bad})
        assert settings.timeout == 900.0
        assert warnings == ["AGENT_IMAGE_TIMEOUT must be a number greater than 0; using 900"]
