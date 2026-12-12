from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from sdk.tools.base import Tool

from .fs import EditTool, MultiEditTool, ReadTool, WriteTool
from .search import GlobTool, GrepTool
from .shell import BashTool
from .skill import SkillTool
from .terminal import TermRead, TermStart, TermStop
from .todo import TodoTool

if TYPE_CHECKING:
    from engine.skills.loader import Skills
    from engine.terminal.manager import TerminalManager


def child_capable(tool: Tool | type[Tool]) -> bool:
    """Whether a tool (the web tools) opted in to read-only children: `for_children`, and it never changes files (`mutating`
    False and no `is_mutating` override, which may say yes for some calls)."""
    cls = tool if isinstance(tool, type) else type(tool)
    return cls.for_children and not cls.mutating and cls.is_mutating is Tool.is_mutating


def read_only_tools(
    skills: Skills | None = None,
    extra: Sequence[Tool] = (),
) -> list[Tool]:
    """What a `task` child may use: reading and searching, then `extra` (tools that opted in, the web tools), then skill."""
    tools: list[Tool] = [ReadTool(), GlobTool(), GrepTool()]
    tools += extra
    if skills is not None and skills.by_name:
        tools.append(SkillTool(skills))
    return tools


def default_tools(
    terminals: TerminalManager | None = None,
    skills: Skills | None = None,
    extra: Sequence[Tool] = (),
) -> list[Tool]:
    """The built-in tools; the terminal and skill tools only when there is a manager or skills to use, then `extra` (the web and memory tools) last."""
    tools: list[Tool] = [ReadTool(), GlobTool(), GrepTool(), WriteTool(), EditTool(), MultiEditTool(), BashTool(), TodoTool()]
    if terminals is not None:
        tools += [TermStart(terminals), TermRead(terminals), TermStop(terminals)]
    if skills is not None and skills.by_name:
        tools.append(SkillTool(skills))
    tools.extend(extra)
    return tools
