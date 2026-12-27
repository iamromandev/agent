"""`export_guard`: the light guard the CLI redacts with (settings files, marker, provider key names; no runtime)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from engine.export.setup import export_guard
from engine.export.write import ExportWriteError, write_export
from engine.provider.connected import Connected, ConnectedStore
from engine.provider.keys import Secret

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


def test_a_connected_providers_saved_key_is_redacted(tmp_path: Path) -> None:
    # Bug caught (R21): `agent export` builds its own guard, which knows nothing of the keys `/connect` saved.
    root, env, key = workspace(tmp_path), env_for(tmp_path), "fake-key-0123456789"
    store = ConnectedStore(tmp_path / "data" / "agent" / "providers.json", root)
    store.save(Connected("mine", "https://c.example/v1", Secret(key)), lambda: None)
    assert export_guard(root, env).redactor.redact(f"k {key}")[0] == "k [redacted:env:MINE_API_KEY]"
    assert store.path is not None
    store.path.chmod(0o644)  # one that is refused is no reason to fail, and its key may be in the session all the same
    guard = export_guard(root, env)
    assert guard.redactor.redact(f"{key} {TOKEN_VALUE}")[0] == "[redacted:env:MINE_API_KEY] [redacted:env:GITHUB_TOKEN]"


def test_an_export_never_replaces_the_file_of_the_connected_providers(tmp_path: Path) -> None:
    # Bug caught (R22): `agent export -o .../providers.json --force` overwrites the saved keys.
    root, env = workspace(tmp_path), env_for(tmp_path)
    path = tmp_path / "data" / "agent" / "providers.json"
    ConnectedStore(path, root).save(Connected("mine", "https://c.example/v1"), lambda: None)
    before = path.read_bytes()
    with pytest.raises(ExportWriteError, match="protected"):
        write_export(path, "text", force=True, is_protected=export_guard(root, env).paths.is_protected)
    assert path.read_bytes() == before
