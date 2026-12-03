"""/agents, its launch warnings, and its place among the built-in commands."""

from __future__ import annotations

from pathlib import Path

from core.engine.agents.loader import AgentDef, Agents
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, type_and_send, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _agent(
    name: str,
    description: str,
    source: str = "global",
    tools: tuple[str, ...] | None = None,
    model: str | None = None,
    resolved: str | None = None,
) -> AgentDef:
    return AgentDef(name, description, "body", tools, model, resolved, source, Path("/x") / f"{name}.md")  # ty: ignore[invalid-argument-type]


def _agents(*items: AgentDef, warnings: tuple[str, ...] = ()) -> Agents:
    return Agents({a.name: a for a in items}, warnings)


async def test_launch_warnings_about_agents_are_shown(make_app: AppFactory) -> None:
    app = make_app(permission_warnings=("a.md: no front matter",))
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("a.md: no front matter" in n for n in _notices(app)))








async def test_agents_marks_a_model_that_is_not_installed(make_app: AppFactory) -> None:
    import dataclasses

    gone = dataclasses.replace(_agent("g", "d", model="m:9"), missing=True)
    app = make_app(agents=_agents(gone))
    async with app.run_test() as pilot:
        await type_and_send(pilot, "/agents")
        await pilot.pause()
        (text,) = [n for n in _notices(app) if "(global)" in n]
    assert "g (global) model m:9 (not installed): d" in text
