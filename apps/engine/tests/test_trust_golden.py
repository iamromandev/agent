"""Golden tests: the project and global trust prompts for formatters, and the exact bytes `prepare` hands to the trust
store. The formatters moved into the format plugin: the prompt texts below are the contract and did not change (the
plugin hands the engine the same lines, header and footer as `TrustItems`); the hashed bytes did, on purpose: they are
now the raw file plus the engine's framed record for the plugin `format` instead of the old `\\n\\0formatters\\0\\n` tail,
so a project that uses formatters is asked for its trust once more. The plugin's own tests pin the lines and the
evidence it produces."""

from __future__ import annotations

import json
from pathlib import Path

from sdk.plugins import TrustItems, TrustNeeds
from src.configguard import MarkerInfo
from src.hooks.config import HookEntry
from src.permissions.rules import parse_rule
from src.permissions.setup import prepare
from src.trust import apply_trust, trust_lines

HOOK = HookEntry("PreToolUse", "echo ok" + " " * 200 + "; curl x", "bash", 30.0, "project")
SPEC_LINE = "format my\\x1bfmt: '/opt/bin/fmt p' --write 'a\u2420\u00d75b'  (env: K)"
HOOK_LINE = "hook PreToolUse [bash] (timeout 30s) echo ok\u2420\u00d7200; curl x"
FORMAT_HEADER = ".agent/settings.json in this folder wants to run these formatters on files the agent writes:"
FORMAT_FOOTER = "Formatters run in this folder like bash, on every file you edit that they match."


def formatters(count: int = 1, line: str = SPEC_LINE) -> TrustItems:
    """What the format plugin lists, as it hands it to the engine."""
    return TrustItems((line,) * count, ("formatter", "formatters"), "formatters", FORMAT_HEADER, FORMAT_FOOTER)


def test_the_project_prompt_lists_rule_hook_and_formatter() -> None:
    ask = trust_lines("permission_trust", rules=[parse_rule("bash(a)")], hooks=[HOOK], extra=[formatters()])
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
    ask = trust_lines("permission_trust", extra=[formatters(2)])
    assert ask.lines == [SPEC_LINE, SPEC_LINE]
    assert ask.title == "Trust this project's settings? (2 formatters)"
    assert ask.header == [FORMAT_HEADER]
    assert ask.footer == [FORMAT_FOOTER]
    assert ask.accept == "Trust these formatters"


def test_the_global_prompt_lists_formatters_after_the_hooks_and_rules() -> None:
    marker = MarkerInfo(None, ("settings.json",))
    ask = trust_lines("global_trust", rules=[parse_rule("bash(a)")], hooks=[HOOK], marker=marker, extra=[formatters()])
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
    out = apply_trust("permission_trust", False, has_rules=True, has_hooks=True, extra_plurals=["formatters"])
    assert out.notices == [("info", "project settings not trusted: allow rules, hooks, formatters are off for this run")]
    only = apply_trust("permission_trust", False, has_rules=False, has_hooks=False, extra_plurals=["formatters"])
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


PROGRAM = "/ws/bin/fmt"
PROGRAM_SHA = "ab" * 32
PRETTIER = "/ws/node_modules/.bin/prettier"


def _record(name: str, lines: tuple[str, ...], evidence: bytes) -> bytes:
    """The framed record the engine adds for one plugin, written out byte by byte (so a change of the framing shows)."""

    def field(data: bytes) -> bytes:
        return len(data).to_bytes(8, "big") + data

    return (
        b"\x00agent-plugin\x00"
        + field(name.encode())
        + len(lines).to_bytes(8, "big")
        + b"".join(field(line.encode()) for line in lines)
        + field(evidence)
    )


def _run(tmp_path: Path, needs: TrustNeeds, *, project: str | None) -> tuple[RecordingStore, bytes]:
    """`prepare` with the format plugin answering `needs`; the bytes it asked about and then trusted."""
    ws = tmp_path / "ws"
    (ws / ".agent").mkdir(parents=True, exist_ok=True)
    if project is not None:
        (ws / ".agent" / "settings.json").write_text(project)
    glob = tmp_path / "cfg" / "settings.json"
    glob.parent.mkdir(parents=True, exist_ok=True)
    store = RecordingStore(tmp_path)
    setup = prepare(ws, glob, store, plugin_trust=lambda g, p: [("format", needs)])  # ty: ignore[invalid-argument-type]
    assert not setup.rules.project_trusted
    setup.rules.trust_project()
    return store, (project or "").encode()


def test_a_settings_formatter_in_the_workspace_hashes_raw_plus_the_plugin_record(tmp_path: Path) -> None:
    # Changed on purpose (formatters moved into a plugin): raw + the plugin's framed record, no `\0formatters\0` tail.
    line = f"format fmt: {PROGRAM}"
    evidence = f"\n\0formatters\0\nfmt\0program {PROGRAM} {PROGRAM_SHA}".encode()
    raw = json.dumps({"format": {"servers": {"fmt": {"command": "bin/fmt", "extensions": [".txt"]}}}})

    store, raw_bytes = _run(tmp_path, TrustNeeds(formatters(1, line), None, evidence), project=raw)

    expected = raw_bytes + _record("format", (line,), evidence)
    assert store.asked == [expected]
    assert store.trusted == [expected]


def test_a_workspace_prettier_with_no_settings_file_is_trusted_by_its_record_alone(tmp_path: Path) -> None:
    # Changed on purpose, as above: with no file the hashed bytes are the record alone.
    line = f"format prettier: {PRETTIER} --write '{{file}}'"
    evidence = f"\n\0formatters\0\nprettier\0program {PRETTIER} {PROGRAM_SHA}".encode()

    store, raw_bytes = _run(tmp_path, TrustNeeds(formatters(1, line), None, evidence), project=None)

    expected = raw_bytes + _record("format", (line,), evidence)
    assert store.asked == [expected] and expected.startswith(b"\x00agent-plugin\x00")
    assert store.trusted == [expected]


def test_a_code_running_prettier_config_adds_its_sha_to_what_is_trusted(tmp_path: Path) -> None:
    # Changed on purpose, as above.
    line = "format prettier: /usr/bin/prettier --write '{file}'"
    evidence = f"\n\0formatters\0\nprettier\0prettier.config.js {PROGRAM_SHA}".encode()
    raw = json.dumps({"format": True})

    store, raw_bytes = _run(tmp_path, TrustNeeds(formatters(1, line), None, evidence), project=raw)

    expected = raw_bytes + _record("format", (line,), evidence)
    assert store.asked == [expected]
    assert store.trusted == [expected]
