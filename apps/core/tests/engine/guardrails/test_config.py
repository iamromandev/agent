"""`guardrails` in the settings files: what each file may set, and what is ignored with a warning (R1, R2)."""

from __future__ import annotations

from pathlib import Path

import pytest
from core.engine.guardrails.config import GuardConfig, read_guardrails

GLOBAL = Path("/cfg/settings.json")
PROJECT = Path("/ws/.agent/settings.json")


def read(global_data: dict | None, project_data: dict | None) -> tuple[GuardConfig, list[str]]:
    return read_guardrails(global_data, project_data, global_path=GLOBAL, project_path=PROJECT)


UNSUPPORTED = "guardrails.sandbox is no longer supported and is ignored"
SANDBOX_SHAPES = [{"enabled": False, "network": False, "write": ["~/x"]}, "x", {"enabled": [1]}, 1, None, []]






@pytest.mark.parametrize("shape", SANDBOX_SHAPES)
def test_a_sandbox_key_in_each_file_gives_one_warning_and_other_keys_still_apply(shape: object) -> None:
    config, warnings = read(
        {"guardrails": {"sandbox": shape, "protected": ["g/**"], "keepEnv": ["tok"]}},
        {"guardrails": {"sandbox": shape, "protected": ["p/**"]}},
    )

    assert warnings == [f"{GLOBAL}: {UNSUPPORTED}", f"{PROJECT}: {UNSUPPORTED}"]
    assert config == GuardConfig(extra_protected=("g/**", "p/**"), keep_env=frozenset({"TOK"}))




















