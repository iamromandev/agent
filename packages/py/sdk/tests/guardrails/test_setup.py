"""`prepare` and `Guardrails`: the launch value that tools, the loop and the spawn sites share."""

from __future__ import annotations

from pathlib import Path

from sdk.guardrails import setup as guard_setup
from sdk.guardrails.setup import Guardrails, prepare
from sdk.tools.base import Preview


def make(tmp_path: Path, global_data: dict | None = None, project_data: dict | None = None, env: dict | None = None) -> Guardrails:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    return prepare(tmp_path / "ws", global_data, project_data, env or {}, home=home)


GITHUB = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"


def test_redact_preview_of_a_huge_diff_does_not_leave_the_start_of_a_token_at_the_cut(tmp_path: Path) -> None:
    guard = make(tmp_path)
    body = "+x\n" * 50_000
    body = body[: guard_setup.PREVIEW_WINDOW - 10] + " " + GITHUB + "\n" + body

    shown = guard.redact_preview(Preview("diff", "edit a", body))

    assert shown is not None
    assert "ghp_" not in shown.body


def test_a_fixed_protected_path_does_not_depend_on_the_settings(tmp_path: Path) -> None:
    # Bug caught: a setting unprotects the agent's own key file, or the listing counts it as one of the user's patterns.
    folder = tmp_path / "data [1]"
    guard = prepare(
        tmp_path / "ws", {"guardrails": {"protected": ["mine.txt"]}}, None, {}, home=tmp_path / "home",
        protected=[f"{str(folder).replace('[', '[[]')}/keys.json"],
    )  # fmt: skip
    assert guard.paths.is_protected(folder / "keys.json") and not guard.paths.is_protected(folder / "other.json")
    assert guard.paths.extra_count == 1
