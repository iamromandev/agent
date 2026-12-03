"""/skills, its launch warnings, and its place among the built-in commands."""

from __future__ import annotations

from pathlib import Path

from core.engine.skills.loader import Skill, Skills
from src.tui.widgets.transcript import NoticeEntry

from tests.tui.conftest import AppFactory, until


def _notices(app) -> list[str]:
    return [e.text for e in app.query(NoticeEntry)]


def _skills(*items: Skill, warnings: tuple[str, ...] = ()) -> Skills:
    return Skills({s.name: s for s in items}, warnings)


def _skill(name: str, description: str, source: str = "global") -> Skill:
    return Skill(name, description, "body", source, Path("/x") / name)  # ty: ignore[invalid-argument-type]


async def test_launch_warnings_about_skills_are_shown(make_app: AppFactory) -> None:
    app = make_app(skills=_skills(warnings=("a/SKILL.md: no front matter",)))
    async with app.run_test() as pilot:
        await until(pilot, lambda: any("a/SKILL.md: no front matter" in n for n in _notices(app)))
        assert any(n.startswith("⚠") and "no front matter" in n for n in _notices(app))




