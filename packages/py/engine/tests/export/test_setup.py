"""`export_guard`: the light guard the CLI redacts with (settings files, marker, provider key names; no runtime)."""

from __future__ import annotations

import json
from pathlib import Path

from engine.export.setup import export_guard

TOKEN_VALUE = "tok-value-0123456789"


def env_for(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "XDG_DATA_HOME": str(tmp_path / "data"),
        "GITHUB_TOKEN": TOKEN_VALUE,
        **extra,
    }


def write_global(tmp_path: Path, data: dict[str, object]) -> None:
    path = tmp_path / "config" / "agent" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data))


def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir(exist_ok=True)
    return root


def test_a_secret_environment_value_is_redacted(tmp_path: Path) -> None:
    # Bug caught: the export guard has no env filter, so secret env values pass through.
    guard = export_guard(workspace(tmp_path), env_for(tmp_path))
    assert guard.redactor.redact(f"x {TOKEN_VALUE} y")[0] == "x [redacted:env:GITHUB_TOKEN] y"


def test_keep_env_exempts_a_name_but_not_while_the_marker_holds_the_global_config(tmp_path: Path) -> None:
    # Bug caught: keepEnv ignored (over-redacts) or honoured although the marker says the global config is untrusted.
    write_global(tmp_path, {"guardrails": {"keepEnv": ["GITHUB_TOKEN"]}})
    env = env_for(tmp_path)
    assert export_guard(workspace(tmp_path), env).redactor.redact(TOKEN_VALUE)[0] == TOKEN_VALUE
    marker = tmp_path / "data" / "agent" / "config-changed.json"
    marker.parent.mkdir(parents=True)
    marker.write_text('{"marker": 1}')
    assert "redacted" in export_guard(workspace(tmp_path), env).redactor.redact(TOKEN_VALUE)[0]


def test_a_provider_key_is_redacted_even_when_keep_env_lists_it(tmp_path: Path) -> None:
    # Bug caught: a provider's apiKeyEnv value (a name the filter does not match) is not known to the exporter.
    write_global(
        tmp_path,
        {
            "providers": {"p": {"baseURL": "https://api.example.com/v1", "apiKeyEnv": "PROVIDER_PASS_THROUGH"}},
            "guardrails": {"keepEnv": ["PROVIDER_PASS_THROUGH"]},
        },
    )
    env = env_for(tmp_path, PROVIDER_PASS_THROUGH="provider-key-0123456789")
    out = export_guard(workspace(tmp_path), env).redactor.redact("k provider-key-0123456789")[0]
    assert out == "k [redacted:env:PROVIDER_PASS_THROUGH]"
