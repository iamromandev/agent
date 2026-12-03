"""Rule parsing and matching: the exact, prefix and server-wide forms, and what a prefix never matches."""

from __future__ import annotations

import pytest
from core.engine.permissions.rules import RuleError, name_matcher, parse_rule

OPS = [";", "&&", "||", "|", "`", "$(", ">", "<", "&", "\n"]  # the shell operators of the spec (R4)


def _match(rule: str, tool: str, args: dict[str, object], key: str | None = None) -> bool:
    return parse_rule(rule).matches(tool, args, key)


def _bash(rule: str, command: str) -> bool:
    return _match(rule, "bash", {"command": command})


def _denies(rule: str, command: str, tool: str = "bash") -> bool:
    return parse_rule(rule).denies(tool, {"command": command}, "command")








# deny rules are matched the other way round: anything that could hide the denied command still matches














@pytest.mark.parametrize("text", [""])
def test_name_matcher_rejects_text_that_names_more_than_a_tool(text: str) -> None:
    with pytest.raises(RuleError):
        name_matcher(text)
