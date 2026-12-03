from __future__ import annotations

from pathlib import Path

from core.engine.provider.base import Done, TextDelta, ToolCall, ToolCallEvent
from src.tui.screens.approval import ApprovalScreen
from textual.widgets import OptionList, Static

from tests.tui.conftest import AppFactory, dialog, scripted, settled, type_and_send


def _edit_script() -> list[list]:
    call = ToolCall("e1", "edit", {"path": "a.py", "old_string": "old", "new_string": "new"})
    return [[ToolCallEvent(call), Done(1, 1)], [TextDelta("done"), Done(1, 1)]]


def _option_ids(screen: ApprovalScreen) -> list[str | None]:
    options = screen.query_one(OptionList)
    return [options.get_option_at_index(i).id for i in range(options.option_count)]


async def _open_dialog(app, pilot) -> ApprovalScreen:
    await type_and_send(pilot, "go")
    await dialog(pilot)
    assert isinstance(app.screen, ApprovalScreen)
    return app.screen


async def test_deny_with_a_note_tells_the_model_and_leaves_the_file(make_app: AppFactory, tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("old\n")
    app = make_app(_edit_script())
    async with app.run_test() as pilot:
        await _open_dialog(app, pilot)
        await pilot.press("enter")
        await pilot.press(*["space" if c == " " else c for c in "use pathlib"])
        await pilot.press("enter")
        await settled(app)

        assert (tmp_path / "a.py").read_text() == "old\n"
        tool_message = scripted(app).requests[1][0][-1]
        assert tool_message.role == "tool"
        assert "denied" in tool_message.content
        assert "use pathlib" in tool_message.content


async def test_deny_is_highlighted_when_the_dialog_is_built_not_only_once_it_is_mounted(
    make_app: AppFactory, tmp_path: Path
) -> None:
    # A highlight set between compose and mount (a fast key, a test's `choose`) must not be reset to Deny afterwards.
    from textual.compose import compose

    (tmp_path / "a.py").write_text("old\n")
    app = make_app(_edit_script())
    async with app.run_test() as pilot:
        screen = await _open_dialog(app, pilot)
        fresh = ApprovalScreen(screen.request)
        built = compose(fresh)  # what is yielded, not yet mounted: children wait in `_pending_children`
        found: list[OptionList] = []
        while built:
            widget = built.pop()
            found += [widget] if isinstance(widget, OptionList) else []
            built += widget._pending_children
        (options,) = found
        assert options.highlighted is not None
        assert options.get_option_at_index(options.highlighted).id == "deny"


async def test_an_ask_that_arrives_while_the_app_shuts_down_is_denied_without_a_dialog(make_app: AppFactory) -> None:
    import asyncio

    from core.engine.approval import ApprovalRequest, Choice, Decision

    app = make_app([])
    async with app.run_test() as pilot:
        app._shutting_down = True
        try:
            answer = await asyncio.wait_for(app.host.asks.ask("approval", ApprovalRequest("bash", "bash ls", None, False)), 2)
        finally:
            app._shutting_down = False
        await pilot.pause()

        assert answer == Decision(Choice.DENY, "shutting down")
        assert not any(isinstance(s, ApprovalScreen) for s in app.screen_stack)


# "Always here"


def _rules(tmp_path: Path):
    from core.engine.mcp.trust import TrustStore
    from core.engine.permissions.setup import prepare

    workspace = tmp_path.resolve()
    return prepare(workspace, tmp_path / "global.json", TrustStore(tmp_path.parent / f"{tmp_path.name}-store.json")).rules


async def test_a_protected_read_dialog_names_the_path_and_offers_only_allow_once_and_deny(
    make_app: AppFactory, tmp_path: Path
) -> None:
    from core.engine.guardrails.setup import prepare as prepare_guard

    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".ssh" / "config").write_text("Host x\n")
    guard = prepare_guard(tmp_path, None, None, {}, home=home.resolve())
    call = ToolCall("r1", "read", {"path": str(home / ".ssh" / "config")})
    app = make_app([[ToolCallEvent(call), Done(1, 1)], [TextDelta("done"), Done(1, 1)]], guard=guard)
    async with app.run_test() as pilot:
        screen = await _open_dialog(app, pilot)

        assert _option_ids(screen) == ["once", "deny"]
        line = str(screen.query_one("#protected", Static).visual)
        assert line == f"Protected path: {(home / '.ssh' / 'config').resolve()}"
