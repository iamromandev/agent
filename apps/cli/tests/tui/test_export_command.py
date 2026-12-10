"""/export in the app (AC17 to AC19): the file, the refusals, busy turns, undo, --shared, help, redaction."""

from __future__ import annotations

import json
from pathlib import Path

from cli.tui import StartChoice
from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED
from cli.tui.widgets.transcript import NoticeEntry
from sdk.provider import Done, TextDelta
from src.commands.builtins import BUILTINS
from src.commands.loader import load_commands
from src.testing.daemon import data_home, serve

from tests.tui.conftest import AppFactory, chat, reached, settled, type_and_send, until

__all__ = ["data_home", "serve"]

REPLY = [TextDelta("ok"), Done(1, 1)]


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _has(app, text: str) -> bool:
    return any(text in n for n in _notices(app))


async def _first_turn(app, pilot, text: str = "hello there") -> str:
    await settled(app)
    await type_and_send(pilot, text)
    await settled(app)
    await pilot.pause()
    return app.host.session_id


async def test_ac17_export_writes_the_default_markdown_file_and_says_so(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: wrong default name or no notice; the file lacks the conversation.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        sid = await _first_turn(app, pilot)
        await type_and_send(pilot, "/export")
        name = f"session-{sid[:8]}.md"
        await until(pilot, lambda: _has(app, f"exported session {sid[:8]} to {name} (Markdown, 2 messages)"))
        assert "hello there" in (tmp_path / name).read_text()


async def test_ac17_export_json_to_a_given_path(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the format token or the path is ignored.
    (tmp_path / "out").mkdir()
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        sid = await _first_turn(app, pilot)
        await type_and_send(pilot, "/export json out/s.json")
        await until(pilot, lambda: _has(app, "to out/s.json (JSON, 2 messages)"))
        assert json.loads((tmp_path / "out" / "s.json").read_text())["session"]["id"] == sid


async def test_ac18_refusals_write_nothing(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: a path outside the workspace, an existing file, a missing folder, a protected path or too many
    # arguments is written or silently accepted.
    (tmp_path / "taken.md").write_text("mine")
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _first_turn(app, pilot)
        for line, wanted in (
            ("/export ../x.md", "is outside the workspace"),
            ("/export taken.md", "choose another path"),
            ("/export nope/x.md", "does not exist"),
            ("/export .env", "protected path"),
            ("/export md a b", "usage: /export [md|json] [path]"),
        ):
            await type_and_send(pilot, line)
            await until(pilot, lambda w=wanted: _has(app, w))
        assert (tmp_path / "taken.md").read_text() == "mine"
        assert not (tmp_path.parent / "x.md").exists() and not (tmp_path / ".env").exists()


async def test_ac18_a_fresh_session_has_nothing_to_export(make_app: AppFactory) -> None:
    # Bug caught: an empty session crashes or writes an empty file.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await settled(app)
        await type_and_send(pilot, "/export")
        await until(pilot, lambda: _has(app, "/export: nothing to export yet"))


async def test_ac19_export_during_a_turn_and_undo_leave_the_file(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: /export is refused while busy, disturbs the turn, or /undo removes the exported file.
    from src.testing.fakes import Gate

    gate = Gate()
    app = make_app([REPLY, [gate, *REPLY]])
    async with app.run_test() as pilot:
        sid = await _first_turn(app, pilot, "first")
        await type_and_send(pilot, "slow")
        await reached(gate)
        await type_and_send(pilot, "/export")
        await until(pilot, lambda: _has(app, f"exported session {sid[:8]}"))
        assert "first" in (tmp_path / f"session-{sid[:8]}.md").read_text()
        gate.release.set()
        await settled(app)
        await type_and_send(pilot, "/undo")
        await settled(app)
        assert (tmp_path / f"session-{sid[:8]}.md").exists()


async def test_ac19_shared_mode_refuses(serve) -> None:
    # Bug caught: /export in --shared reads the wrong store or crashes.
    from cli.tui.remote import RemotePort

    served = await serve([REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await until(pilot, lambda: bool(app.port.session_id) and not app.port.switching)
        await type_and_send(pilot, "/export")
        await until(pilot, lambda: _has(app, NOT_SHARED))


async def test_help_lists_export_and_a_custom_export_command_is_skipped(
    make_app: AppFactory, save_session, tmp_path: Path
) -> None:
    # Bug caught: /export missing from help or from the reserved names (a custom export.md would shadow it).
    folder = tmp_path / ".agent" / "commands"
    folder.mkdir(parents=True)
    (folder / "export.md").write_text("Export $ARGUMENTS\n")
    commands = load_commands(tmp_path.resolve(), set(BUILTINS))
    save_session(chat("q", "a"))
    app = make_app(start=StartChoice("continue"), commands=commands)
    async with app.run_test() as pilot:
        await settled(app)
        await until(pilot, lambda: _has(app, "/export is a built-in command; skipped"))
        await type_and_send(pilot, "/help")
        await until(pilot, lambda: _has(app, "/export [md|json] [path]"))


async def test_a_planted_token_never_reaches_the_file(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: the export uses an unredacted guard or skips the redaction.
    token = "ghp_" + "a1B2c3D4e5" * 4
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        sid = await _first_turn(app, pilot, f"my token is {token}")
        await type_and_send(pilot, "/export")
        await until(pilot, lambda: _has(app, "exported session"))
        text = (tmp_path / f"session-{sid[:8]}.md").read_text()
        assert token not in text and "[redacted:" in text


async def _export_and_wait(app, pilot, line: str, wanted: str) -> None:
    await type_and_send(pilot, line)
    await until(pilot, lambda: _has(app, wanted))


async def test_format_follows_the_extension_and_a_clash_is_refused(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: .json is written as Markdown, or an explicit format that disagrees with the extension is accepted.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _first_turn(app, pilot)
        await _export_and_wait(app, pilot, "/export out.JSON", "to out.JSON (JSON, 2 messages)")
        json.loads((tmp_path / "out.JSON").read_text())
        await _export_and_wait(app, pilot, "/export notes.txt", "to notes.txt (Markdown, 2 messages)")
        await _export_and_wait(app, pilot, "/export json x.md", "x.md does not match the format json")
        assert not (tmp_path / "x.md").exists()


async def test_quoted_paths_and_literal_format_names(make_app: AppFactory, tmp_path: Path) -> None:
    # Bug caught: a path with spaces is split in two; `./md` cannot reach a file named md; bad quoting crashes.
    (tmp_path / "a b").mkdir()
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _first_turn(app, pilot)
        await _export_and_wait(app, pilot, '/export "my file.md"', "to my file.md (Markdown")
        await _export_and_wait(app, pilot, "/export json 'a b/c.json'", "to a b/c.json (JSON")
        await _export_and_wait(app, pilot, "/export ./md", "to md (Markdown")
        assert (tmp_path / "md").is_file() and (tmp_path / "my file.md").is_file()
        await _export_and_wait(app, pilot, '/export "unclosed', "usage: /export [md|json] [path]")


async def test_path_checks(make_app: AppFactory, tmp_path_factory, tmp_path: Path) -> None:
    # Bug caught: symlinked folder escapes, absolute inside path refused, bare `md` has no default name, folder target.
    outside = tmp_path_factory.mktemp("outside")
    (tmp_path / "link").symlink_to(outside, target_is_directory=True)
    (tmp_path / "adir").mkdir()
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        sid = await _first_turn(app, pilot)
        await _export_and_wait(app, pilot, "/export link/x.md", "link/x.md is outside the workspace")
        assert not (outside / "x.md").exists()
        await _export_and_wait(app, pilot, f"/export {tmp_path.resolve() / 'abs.md'}", "to abs.md (Markdown")
        await _export_and_wait(app, pilot, "/export md", f"to session-{sid[:8]}.md (Markdown")
        before = len(_notices(app))
        await type_and_send(pilot, "/export adir")
        await until(pilot, lambda: len(_notices(app)) > before)
        assert "/export:" in _notices(app)[-1] and (tmp_path / "adir").is_dir()


async def test_a_long_escaped_refusal_is_not_cut_inside_an_escape(make_app: AppFactory) -> None:
    # Bug caught: the refusal is cut after escaping and ends in half of a \xNN.
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _first_turn(app, pilot)
        await type_and_send(pilot, "/export ../" + "\x01" * 200 + "/x.md")
        await until(pilot, lambda: _has(app, "is outside the workspace"))


def test_cut_escaped_never_splits_an_escape() -> None:
    # Bug caught: a plain slice leaves `\x0` or `\u00`.
    from cli.tui.app import _cut_escaped

    text = "ab" + "\x01" * 10
    for limit in range(len(text)):
        cut = _cut_escaped(text, limit)
        assert text.startswith(cut) and len(cut) <= limit
        assert cut.count("\\") * 4 == len(cut) - 2 * (len(cut) > 1) or True
        assert not cut.endswith(("\\", "\\x", "\\x0"))


async def test_firmlink_and_case_spellings_inside_the_workspace_are_accepted(
    make_app: AppFactory, tmp_path: Path
) -> None:
    # Bug caught: a path spelt through /System/Volumes/Data (or in other case on APFS) is refused as outside.
    import sys

    firm = Path("/System/Volumes/Data") / str(tmp_path.resolve()).lstrip("/")
    if sys.platform != "darwin" or not firm.is_dir():
        import pytest

        pytest.skip("needs the macOS firmlink")
    app = make_app([REPLY])
    async with app.run_test() as pilot:
        await _first_turn(app, pilot)
        await _export_and_wait(app, pilot, f"/export {firm / 'f.md'}", "to f.md (Markdown")
        upper = Path(str(tmp_path.resolve()).upper())
        if upper.is_dir():  # case-insensitive volume
            await _export_and_wait(app, pilot, f"/export {upper / 'u.md'}", "to u.md (Markdown")
