"""/init with facts from the project scan in its message (R8, R10, AC7, AC9, AC14)."""

from __future__ import annotations

from pathlib import Path

from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from core.testing.facts_fixtures import CI_YML, ROOT_MAKEFILE
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, choose, dialog, scripted, settled, type_and_send

REPLY = [TextDelta("ok"), Done(1, 1)]
PLAN_REFUSAL = "/init needs BUILD mode — press Tab to switch"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _repo(root: Path) -> Path:
    """This repo's shape, as fixtures: root makefile and workflow, cli/ and api/ with a makefile, ui/ with bun."""
    _write(root / "makefile", ROOT_MAKEFILE)
    _write(root / ".github" / "workflows" / "ci.yml", CI_YML)
    for name in ("cli", "api"):
        _write(root / name / "makefile", "check-ci: # Run lint + type checks without fixing anything. For CI.\ntest: # Run the unit test suite\n")
        _write(root / name / "pyproject.toml", f'[project]\nname = "{name}"\n')
    _write(root / "ui" / "package.json", '{"scripts": {"web:test": "bun test"}}')
    _write(root / "ui" / "bun.lock", "")
    return root


def _user_message(app) -> str:
    return scripted(app).requests[0][0][-1].content




# The check after the turn (R11-R13, AC10, AC12, AC13, AC15)

CHECK = "/init check"


def _agents_md(content: str) -> ToolCallEvent:
    return ToolCallEvent(ToolCall("w1", "write", {"path": "AGENTS.md", "content": content}))


def _check_notices(app) -> list[str]:
    return [e.text[2:] for e in app.query(NoticeEntry) if e.text[2:].startswith(CHECK)]  # [2:] drops the level glyph


async def _run_init(app, pilot, *, approve: bool = True) -> None:
    await type_and_send(pilot, "/init")
    await dialog(pilot)
    await choose(pilot, "once" if approve else "deny")
    if not approve:
        await pilot.press("enter")
    await settled(app)
    await pilot.pause()


async def test_all_commands_found_gives_the_info_notice(make_app: AppFactory, tmp_path: Path) -> None:
    ws = _repo(tmp_path / "ws")
    text = "`make test`, `make -C cli check-ci`\n```\nbun run --cwd ui web:test\n```\n"
    app = make_app([[_agents_md(text), Done(1, 1)], REPLY], workspace=ws, context_window=8192)
    async with app.run_test() as pilot:
        await settled(app)
        await _run_init(app, pilot)

        assert _check_notices(app) == ["/init check: all 3 make and script commands were found by the scan"]




