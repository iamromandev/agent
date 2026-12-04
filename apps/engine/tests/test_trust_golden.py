"""Golden tests: the project and global trust prompts for formatters, and the exact bytes `prepare` hands to the trust
store. The literals are a contract (the formatters move into a plugin without changing any of this): do not edit them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from src.configguard import MarkerInfo
from src.format.config import FormatterSpec
from src.hooks.config import HookEntry
from src.permissions.rules import parse_rule
from src.permissions.setup import prepare
from src.trust import apply_trust, trust_lines

HOOK = HookEntry("PreToolUse", "echo ok" + " " * 200 + "; curl x", "bash", 30.0, "project")
SPEC = FormatterSpec(
    "my\x1bfmt",
    ("/opt/bin/fmt p", "--write", "a" + " " * 5 + "b"),
    frozenset({".m"}),
    {"K": "v"},
    "project",
)
SPEC_LINE = "format my\\x1bfmt: '/opt/bin/fmt p' --write 'a\u2420\u00d75b'  (env: K)"
HOOK_LINE = "hook PreToolUse [bash] (timeout 30s) echo ok\u2420\u00d7200; curl x"
FORMAT_HEADER = ".agent/settings.json in this folder wants to run these formatters on files the agent writes:"
FORMAT_FOOTER = "Formatters run in this folder like bash, on every file you edit that they match."


def test_the_project_prompt_lists_rule_hook_and_formatter() -> None:
    ask = trust_lines("permission_trust", rules=[parse_rule("bash(a)")], hooks=[HOOK], formatters=[SPEC])
    assert ask.lines == ["allow bash(a)", HOOK_LINE, SPEC_LINE]
    assert ask.title == "Trust this project's settings? (1 allow rule, 1 hook, 1 formatter)"
    assert ask.header == [
        ".agent/settings.json in this folder wants to allow these calls without asking:",
        ".agent/settings.json in this folder wants to run these commands at these events:",
        FORMAT_HEADER,
    ]
    assert ask.footer == [
        "Matching calls will run without asking you. Tab scrolls the list.",
        "Hooks run in this folder like bash, and can refuse your tool calls. Tab scrolls the list.",
        FORMAT_FOOTER,
    ]
    assert ask.decline == "Don't trust (keep them off)"
    assert ask.accept == "Trust these rules and hooks and formatters"
    assert ask.note is None


def test_the_project_prompt_with_formatters_only() -> None:
    ask = trust_lines("permission_trust", formatters=[SPEC, SPEC])
    assert ask.lines == [SPEC_LINE, SPEC_LINE]
    assert ask.title == "Trust this project's settings? (2 formatters)"
    assert ask.header == [FORMAT_HEADER]
    assert ask.footer == [FORMAT_FOOTER]
    assert ask.accept == "Trust these formatters"


def test_the_global_prompt_lists_formatters_after_the_hooks_and_rules() -> None:
    marker = MarkerInfo(None, ("settings.json",))
    ask = trust_lines("global_trust", rules=[parse_rule("bash(a)")], hooks=[HOOK], marker=marker, formatters=[SPEC])
    assert ask.lines == ["allow bash(a)", HOOK_LINE, SPEC_LINE]
    assert ask.title == "Trust the global config again? (1 allow rule, 1 hook, 1 formatter)"
    assert ask.note == "A command changed the agent's global config during an earlier run: settings.json."
    assert ask.header == [
        "A command changed the agent's global config during an earlier run: settings.json.",
        "Until you trust it, these stay off (the files may hold what the command added):",
    ]
    assert ask.footer == ["Deny rules and protected paths apply either way. Tab scrolls the list."]
    assert ask.decline == "Don't trust (keep them off; the next launch asks again)"
    assert ask.accept == "Trust the global config"


def test_declining_the_project_prompt_names_the_formatters() -> None:
    out = apply_trust("permission_trust", False, has_rules=True, has_hooks=True, has_format=True)
    assert out.notices == [("info", "project settings not trusted: allow rules, hooks, formatters are off for this run")]
    only = apply_trust("permission_trust", False, has_rules=False, has_hooks=False, has_format=True)
    assert only.notices == [("info", "project settings not trusted: formatters are off for this run")]


# --- the bytes prepare hands to the trust store ------------------------------------------------------------------


class RecordingStore:
    """A trust store that trusts nothing and records every byte string it is asked about or told to trust."""

    def __init__(self, tmp: Path) -> None:
        self.path = tmp / "data" / "permission-trust.json"
        self.asked: list[bytes] = []
        self.trusted: list[bytes] = []

    def inside(self, workspace: Path) -> bool:
        return False

    def is_trusted(self, workspace: Path, content: bytes) -> bool:
        self.asked.append(content)
        return False

    def trust(self, workspace: Path, content: bytes) -> None:
        self.trusted.append(content)


def _program(path: Path, body: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)
    return hashlib.sha256(body.encode()).hexdigest()


@pytest.fixture
def clean_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """PATH holds only an empty folder, so no real ruff/gofmt/rustfmt/prettier takes part."""
    folder = tmp_path / "emptybin"
    folder.mkdir()
    monkeypatch.setenv("PATH", str(folder))
    return folder


def _run(tmp_path: Path, *, project: str | None, global_settings: str | None) -> tuple[RecordingStore, Path]:
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True, exist_ok=True)
    if project is not None:
        (ws / ".agent" / "settings.json").write_text(project)
    glob = tmp_path / "cfg" / "settings.json"
    glob.parent.mkdir(parents=True, exist_ok=True)
    if global_settings is not None:
        glob.write_text(global_settings)
    store = RecordingStore(tmp_path)
    setup = prepare(ws, glob, store)  # ty: ignore[invalid-argument-type]
    assert not setup.rules.project_trusted
    setup.rules.trust_project()
    return store, ws


def test_a_settings_formatter_in_the_workspace_hashes_raw_plus_its_program(tmp_path: Path, clean_path: Path) -> None:
    ws = tmp_path / "ws"
    sha = _program(ws / "bin" / "fmt", "#!/bin/sh\necho golden\n")
    raw = json.dumps({"format": {"servers": {"fmt": {"command": "bin/fmt", "extensions": [".txt"]}}}})

    store, ws = _run(tmp_path, project=raw, global_settings=None)

    expected = raw.encode() + f"\n\0formatters\0\nfmt\0program {ws / 'bin' / 'fmt'} {sha}".encode()
    assert store.asked == [expected]
    assert store.trusted == [expected]


def test_a_workspace_prettier_with_no_settings_file_is_trusted_by_its_evidence_alone(tmp_path: Path, clean_path: Path) -> None:
    ws = tmp_path / "ws"
    sha = _program(ws / "node_modules" / ".bin" / "prettier", "#!/bin/sh\necho p\n")
    (ws).mkdir(parents=True, exist_ok=True)
    (ws / ".prettierrc.json").write_text('{"semi": false}')

    store, ws = _run(tmp_path, project=None, global_settings=json.dumps({"format": True}))

    local = ws / "node_modules" / ".bin" / "prettier"
    expected = f"\n\0formatters\0\nprettier\0program {local} {sha}".encode()
    assert store.asked == [expected]
    assert store.trusted == [expected]


def test_a_code_running_prettier_config_adds_its_sha_to_what_is_trusted(tmp_path: Path, clean_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    config = "module.exports = { semi: false };\n"
    (ws / "prettier.config.js").write_text(config)
    _program(clean_path / "prettier", "#!/bin/sh\necho p\n")
    config_sha = hashlib.sha256(config.encode()).hexdigest()
    raw = json.dumps({"format": True})

    store, ws = _run(tmp_path, project=raw, global_settings=None)

    expected = raw.encode() + f"\n\0formatters\0\nprettier\0prettier.config.js {config_sha}".encode()
    assert store.asked == [expected]
    assert store.trusted == [expected]
