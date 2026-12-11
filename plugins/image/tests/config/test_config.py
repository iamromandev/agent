"""The plugin reads its own settings: environment, then `.env` in the launch folder (AC11)."""

from __future__ import annotations

from pathlib import Path

from image.config.settings import ImageSettings, load


def _load(root: Path, environ: dict[str, str]) -> tuple[ImageSettings, list[str]]:
    warnings: list[str] = []
    return load(root, warnings.append, environ), warnings


def test_defaults(tmp_path: Path) -> None:
    settings, warnings = _load(tmp_path, {})
    assert settings == ImageSettings(
        "filipstrand/Z-Image-Turbo-mflux-4bit", "black-forest-labs/FLUX.2-klein-4B", "seedvr2-3b", 900.0
    )
    assert warnings == []


def test_the_environment_sets_the_timeout_and_models(tmp_path: Path) -> None:
    env = {"AGENT_IMAGE_TIMEOUT": "5", "AGENT_IMAGE_MODEL": "a/b", "AGENT_IMAGE_EDIT_MODEL": "e/m", "AGENT_IMAGE_UPSCALE_MODEL": "u"}
    settings, warnings = _load(tmp_path, env)
    assert settings == ImageSettings("a/b", "e/m", "u", 5.0)
    assert warnings == []


def test_env_file_is_used_when_the_environment_has_none_and_loses_to_it(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("AGENT_IMAGE_TIMEOUT=7\nAGENT_IMAGE_MODEL=file/model\n")
    assert _load(tmp_path, {})[0].timeout == 7.0
    settings, _ = _load(tmp_path, {"AGENT_IMAGE_TIMEOUT": "5"})
    assert settings.timeout == 5.0
    assert settings.model == "file/model"


def test_an_invalid_timeout_warns_by_name_and_uses_the_default(tmp_path: Path) -> None:
    for bad in ("0", "-3", "abc", "nan", "inf"):
        settings, warnings = _load(tmp_path, {"AGENT_IMAGE_TIMEOUT": bad})
        assert settings.timeout == 900.0
        assert warnings == ["AGENT_IMAGE_TIMEOUT must be a number greater than 0; using 900"]
