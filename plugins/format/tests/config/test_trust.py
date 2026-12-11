"""What the plugin asks the user to trust (items and evidence) and how it gates the formatters on that trust."""

from __future__ import annotations

import hashlib
import shlex
from collections.abc import Mapping
from pathlib import Path

import pytest
from helpers import FakeHost, Switch, loaded, servers
from sdk.plugins import PluginContext, TrustItems
from sdk.testing.tools import make_guard
from sdk.text import visible

from format_plugin.config.lines import format_line
from format_plugin.config.table import FormatterSpec
from format_plugin.main import FormatPlugin
from format_plugin.testing import fake_formatter

HEADER = ".agent/settings.json in this folder wants to run these formatters on files the agent writes:"
FOOTER = "Formatters run in this folder like bash, on every file you edit that they match."


def program(path: Path, body: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(0o755)
    return hashlib.sha256(body.encode()).hexdigest()


def test_the_line_is_the_command_as_a_shell_sees_it_with_odd_characters_written_out() -> None:
    spec = FormatterSpec("my\x1bfmt", ("/opt/bin/fmt p", "--write", "a" + " " * 5 + "b"), frozenset({".m"}), {"K": "v"}, "project")
    assert format_line(spec) == "format my\\x1bfmt: '/opt/bin/fmt p' --write 'a␠×5b'  (env: K)"  # noqa: RUF001
    plain = FormatterSpec("fmt", ("/bin/fmt", "{file}"), frozenset({".m"}), {}, "global")
    assert format_line(plain) == f"format fmt: {visible(shlex.join(['/bin/fmt', '{file}']))}"


def test_off_asks_for_nothing(workspace: Path) -> None:
    assert FormatPlugin().trust_needs(None, None, workspace) is None
    assert FormatPlugin().trust_needs({"format": False}, None, workspace) is None


def test_a_project_settings_formatter_is_listed_with_its_header_footer_and_program_evidence(tmp_path: Path, workspace: Path) -> None:
    sha = program(workspace / "bin" / "fmt", "#!/bin/sh\necho golden\n")
    needs = FormatPlugin().trust_needs(None, servers(workspace / "bin" / "fmt"), workspace)
    assert needs is not None and needs.global_items is None
    assert needs.project == TrustItems(
        (format_line(FormatterSpec("fmt", (str(workspace / "bin" / "fmt"), "{file}"), frozenset({".txt"}), {}, "project")),),
        ("formatter", "formatters"),
        "formatters",
        HEADER,
        FOOTER,
        ("format fmt: bin/fmt '{file}'",),
    )
    assert needs.evidence == f"\n\0formatters\0\nfmt\0program {workspace / 'bin' / 'fmt'} {sha}".encode()


def test_a_workspace_prettier_with_no_settings_file_is_listed_and_its_program_is_the_evidence(workspace: Path) -> None:
    local = workspace / "node_modules" / ".bin" / "prettier"
    sha = program(local, "#!/bin/sh\necho p\n")
    (workspace / ".prettierrc.json").write_text('{"semi": false}')
    needs = FormatPlugin().trust_needs({"format": True}, None, workspace)
    assert needs is not None and needs.project is not None
    assert [line.split(":")[0] for line in needs.project.lines] == ["format prettier"]
    assert needs.global_items is None  # the program is the repository's, so it waits for project trust whoever switched it on
    assert needs.evidence == f"\n\0formatters\0\nprettier\0program {local} {sha}".encode()


def test_a_code_running_prettier_config_adds_its_sha(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_ = tmp_path / "pathbin"
    program(bin_ / "prettier", "#!/bin/sh\necho p\n")
    monkeypatch.setenv("PATH", str(bin_))
    config = "module.exports = { semi: false };\n"
    (workspace / "prettier.config.js").write_text(config)
    needs = FormatPlugin().trust_needs({"format": True}, None, workspace)
    assert needs is not None and needs.project is not None and len(needs.project.lines) == 1
    sha = hashlib.sha256(config.encode()).hexdigest()
    assert needs.evidence == f"\n\0formatters\0\nprettier\0prettier.config.js {sha}".encode()


def test_a_global_formatter_is_listed_for_the_global_prompt_only(tmp_path: Path, workspace: Path) -> None:
    program_ = fake_formatter(tmp_path, "gfmt")
    needs = FormatPlugin().trust_needs(servers(program_), None, workspace)
    assert needs is not None and needs.project is None and needs.evidence == b""
    assert needs.global_items is not None and len(needs.global_items.lines) == 1
    assert needs.global_items.lines[0].startswith("format fmt: ")


async def test_an_untrusted_project_formatter_never_runs_until_trust_is_given_and_stops_after_a_withdrawal(tmp_path: Path, workspace: Path) -> None:
    trusted = Switch(False)
    plugin = loaded(tmp_path, workspace, where="project", project=trusted)
    path = workspace / "a.txt"
    path.write_text("hello\n")
    assert await plugin.after_write(path, 1000) is None and path.read_text() == "hello\n"
    trusted.on = True
    result = await plugin.after_write(path, 1000)
    assert result is not None and result.changed and path.read_text() == "HELLO\n"
    assert plugin.trust_withdraw("global") is None  # nothing global to stop
    assert plugin.trust_withdraw("project") == "formatters stopped"
    path.write_text("again\n")
    assert await plugin.after_write(path, 1000) is None and path.read_text() == "again\n"
    host = FakeHost()
    await plugin.commands()[0].run("", host)
    assert host.notices[0][1].splitlines()[0] == "fmt (project) off: config changed  .txt"
    assert plugin.trust_withdraw("project") == "formatters stopped"  # a later change is told again, as before


async def test_a_global_formatter_is_held_while_the_global_config_is_not_active(tmp_path: Path, workspace: Path) -> None:
    active = Switch(False)
    plugin = loaded(tmp_path, workspace, where="global", global_active=active)
    path = workspace / "a.txt"
    path.write_text("hello\n")
    assert await plugin.after_write(path, 1000) is None and path.read_text() == "hello\n"
    active.on = True
    assert await plugin.after_write(path, 1000) is not None and path.read_text() == "HELLO\n"
    assert plugin.trust_withdraw("project") is None
    assert plugin.trust_withdraw("global") == "formatters stopped"


async def test_a_bare_context_fails_closed(tmp_path: Path, workspace: Path) -> None:
    # Bug caught: formatters running on a context that never said trust was given (PluginContext's defaults are False).
    plugin = FormatPlugin()
    program_ = fake_formatter(tmp_path, "fmt")
    plugin.trust_needs(servers(program_), None, workspace)
    plugin.tools(PluginContext(None, make_guard(workspace), workspace))
    path = workspace / "a.txt"
    path.write_text("hello\n")
    assert await plugin.after_write(path, 1000) is None and path.read_text() == "hello\n"


def _path_with(tmp_path: Path, name: str, *programs: str) -> str:
    folder = tmp_path / name
    for program_name in programs:
        program(folder / program_name, "#!/bin/sh\n")
    return str(folder)


def _project_needs(workspace: Path, data: Mapping[str, object]):
    needs = FormatPlugin().trust_needs(None, data, workspace)
    assert needs is not None and needs.project is not None and needs.project.keys is not None
    return needs


def test_what_is_hashed_does_not_depend_on_path(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: hashing the PATH-resolved program path, so another venv or shell asks for trust again.
    data = {"format": True}
    monkeypatch.setenv("PATH", _path_with(tmp_path, "one", "ruff"))
    first = _project_needs(workspace, data)
    monkeypatch.setenv("PATH", _path_with(tmp_path, "two", "ruff"))
    second = _project_needs(workspace, data)
    assert first.project is not None and second.project is not None
    assert first.project.lines != second.project.lines  # the prompt shows where it runs from
    assert first.project.keys == second.project.keys == ("format ruff: ruff format '{file}'",)
    assert first.evidence == second.evidence


def _custom(program_: str, **entry: object) -> dict[str, object]:
    return {"format": {"servers": {"fmt": {"command": program_, "args": ["{file}"], "extensions": [".txt"], **entry}}}}


@pytest.mark.parametrize(
    "change",
    [{"args": ["--x", "{file}"]}, {"env": {"K": "v"}}, {"command": "other"}],
)
def test_a_changed_command_args_or_env_keys_change_what_is_hashed(change: dict[str, object], tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", _path_with(tmp_path, "bin", "fmt", "other"))
    base = _project_needs(workspace, _custom("fmt"))
    changed = _project_needs(workspace, _custom("fmt", **change))
    assert base.project is not None and changed.project is not None
    assert base.project.keys != changed.project.keys


def test_a_changed_formatter_list_changes_what_is_hashed(tmp_path: Path, workspace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", _path_with(tmp_path, "bin", "ruff", "gofmt"))
    one = _project_needs(workspace, {"format": True})
    two = _project_needs(workspace, {"format": {"servers": {"ruff": False}}})
    assert one.project is not None and two.project is not None and one.project.keys != two.project.keys


def test_an_in_workspace_program_is_keyed_by_its_relative_path_and_its_change_is_in_the_evidence(workspace: Path) -> None:
    program(workspace / "bin" / "fmt", "#!/bin/sh\necho one\n")
    first = _project_needs(workspace, _custom(str(workspace / "bin" / "fmt")))
    program(workspace / "bin" / "fmt", "#!/bin/sh\necho two\n")
    second = _project_needs(workspace, _custom(str(workspace / "bin" / "fmt")))
    assert first.project is not None and first.project.keys == ("format fmt: bin/fmt '{file}'",)
    assert first.project.keys == second.project.keys and first.evidence != second.evidence


def test_a_changed_in_workspace_prettier_changes_the_evidence(workspace: Path) -> None:
    (workspace / ".prettierrc.json").write_text('{"semi": false}')
    local = workspace / "node_modules" / ".bin" / "prettier"
    program(local, "#!/bin/sh\necho one\n")
    first = FormatPlugin().trust_needs({"format": True}, None, workspace)
    program(local, "#!/bin/sh\necho two\n")
    second = FormatPlugin().trust_needs({"format": True}, None, workspace)
    assert first is not None and second is not None and first.evidence != second.evidence
    assert first.project is not None and first.project.keys == ("format prettier: node_modules/.bin/prettier --write '{file}'",)
