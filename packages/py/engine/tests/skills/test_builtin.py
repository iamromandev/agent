"""The skills shipped with the agent: they parse, stay short and keep to the tools the agent has."""

from __future__ import annotations

import re
from pathlib import Path

from engine.skills.loader import FILE, builtin_skills_dir, parse_skill

NAMES = ["commit", "debug", "tdd"]


def body_of(name: str) -> str:
    return parse_skill((builtin_skills_dir() / name / FILE).read_text("utf-8"))[1]


def env(tmp_path: Path) -> dict[str, str]:
    return {"XDG_CONFIG_HOME": str(tmp_path / "cfg")}


TOOLS = {"read", "glob", "grep", "edit", "write", "bash", "todo"}
KNOWN = {
    # commit: types, git flags and file names named in the text
    "feat", "fix", "docs", "refactor", "perf", "test", "build", "ci", "chore",
    "--force", "--no-verify", ".env",
    # commit: command words and placeholders
    "$", "type(scope):", "'\\''",
}


def test_ac6_bodies_name_only_known_words_in_backticks() -> None:
    unknown = {name: bad for name in NAMES if (bad := set(re.findall(r"`(\S+)`", body_of(name))) - TOOLS - KNOWN)}
    assert not unknown, unknown
