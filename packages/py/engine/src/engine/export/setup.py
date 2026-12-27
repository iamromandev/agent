"""The guard an export redacts with, built from the settings files alone (no runtime, no model, no process)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from sdk.guardrails.redact import Redactor
from sdk.guardrails.setup import Guardrails
from sdk.guardrails.setup import prepare as prepare_guardrails

from engine.config import get_settings
from engine.configguard import GlobalMarker, marker_path
from engine.mcp.trust import trust_store_path
from engine.permissions.config import global_settings_path, project_settings_path, read_rules
from engine.provider.config import load_providers
from engine.provider.connected import (
    STORE_NAME,
    Connected,
    ConnectedStore,
    StoreRefused,
    connected_store_path,
    protected_patterns,
    with_saved_keys,
)
from engine.session.paths import sessions_root


def export_guard(root: Path, env: Mapping[str, str] = os.environ) -> Guardrails:
    """The `Guardrails` a launch would build, without the launch: the same protected paths, secret environment values,
    `keepEnv` (ignored while the global-config marker is set), provider key names and saved provider keys. No warning is shown: an
    export is not a launch, and a broken settings file only means fewer exemptions."""
    global_path, project_path = global_settings_path(env), project_settings_path(root)
    global_data = read_rules(global_path, follow_symlink=True).data
    project_data = read_rules(project_path).data
    held = GlobalMarker(marker_path(env)).active
    store = ConnectedStore(connected_store_path(env), root)
    connected: tuple[Connected, ...] = ()
    refused = False
    try:
        connected = store.read()
    except StoreRefused:  # a launch would not use it either
        refused = True
    providers = load_providers(global_data, project_data, held=held, connected=connected)
    guard = prepare_guardrails(
        root,
        global_data,
        project_data,
        env,
        global_path=global_path,
        project_path=project_path,
        sessions=sessions_root(get_settings().sessions_dir, env),
        hold_keep_env=held,
        secret_names=providers.secret_names,
        protected=protected_patterns(trust_store_path(env, STORE_NAME)),
    )
    known = with_saved_keys(guard.redactor.env_values, connected)
    guard.redactor = Redactor(store.with_refused_keys(known) if refused else known)
    return guard
