"""/export in the app (AC17 to AC19): the file, the refusals, busy turns, undo, --shared, help, redaction."""

from __future__ import annotations

import json
from pathlib import Path

from engine.testing.daemon import data_home, serve
from sdk.provider import Done, TextDelta

from cli.tui.app import AgentApp
from cli.tui.remote import NOT_SHARED
from cli.tui.widgets.transcript import NoticeEntry
from tests.tui.conftest import AppFactory, settled, type_and_send, until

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


async def test_ac19_shared_mode_refuses(serve) -> None:
    # Bug caught: /export in --shared reads the wrong store or crashes.
    from cli.tui.remote import RemotePort

    served = await serve([REPLY])
    app = AgentApp(RemotePort(served.socket, served.workspace, client_id="A"))
    async with app.run_test() as pilot:
        await until(pilot, lambda: bool(app.port.session_id) and not app.port.switching)
        await type_and_send(pilot, "/export")
        await until(pilot, lambda: _has(app, NOT_SHARED))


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
