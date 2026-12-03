"""The "Available agents" prompt section."""

from __future__ import annotations

from pathlib import Path

from core.engine.agents.loader import SECTION_CHARS, AgentDef, Agents


def agent(name: str, description: str) -> AgentDef:
    return AgentDef(name, description, "body", None, None, None, "global", Path("/x") / f"{name}.md")


def agents(*items: AgentDef) -> Agents:
    return Agents({a.name: a for a in items}, ())








def test_ac11_many_long_agents_stay_in_budget_and_say_how_many_are_left() -> None:
    items = [agent(f"a{i:03}", "d" * 200) for i in range(500)]
    text = agents(*items).section()
    assert text is not None
    assert len(text) <= SECTION_CHARS
    last = text.splitlines()[-1]
    shown = len(text.splitlines()) - 2
    assert last == f"and {500 - shown} more agents (see /agents)"
