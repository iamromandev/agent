from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from sdk.tools.base import Tool

from .fs import EditTool, ReadTool, WriteTool
from .search import GlobTool, GrepTool
from .shell import BashTool
from .skill import SkillTool
from .terminal import TermRead, TermStart, TermStop
from .todo import TodoTool
from .web import WebFetch
from .web_search import WebSearch

if TYPE_CHECKING:
    from src.search_web import Searcher
    from src.skills.loader import Skills
    from src.terminal.manager import TerminalManager
    from src.web import Fetcher


def child_capable(tool: Tool | type[Tool]) -> bool:
    """Whether a plugin tool opted in to read-only children: `for_children`, and it never changes files (`mutating`
    False and no `is_mutating` override, which may say yes for some calls)."""
    cls = tool if isinstance(tool, type) else type(tool)
    return cls.for_children and not cls.mutating and cls.is_mutating is Tool.is_mutating


def read_only_tools(
    fetcher: Fetcher | None = None,
    searcher: Searcher | None = None,
    skills: Skills | None = None,
    extra: Sequence[Tool] = (),
) -> list[Tool]:
    """What a `task` child may use: reading and searching, and web_fetch and web_search when there is a fetcher or searcher."""
    tools: list[Tool] = [ReadTool(), GlobTool(), GrepTool()]
    if fetcher is not None:
        tools.append(WebFetch(fetcher))
    if searcher is not None:
        tools.append(WebSearch(searcher))
    tools += extra
    if skills is not None and skills.by_name:
        tools.append(SkillTool(skills))
    return tools


def default_tools(
    terminals: TerminalManager | None = None,
    fetcher: Fetcher | None = None,
    searcher: Searcher | None = None,
    skills: Skills | None = None,
    extra: Sequence[Tool] = (),
) -> list[Tool]:
    """The built-in tools; the terminal, web and skill tools only when there is a manager, fetcher or searcher to
    use, then `extra` (plugin tools) last."""
    tools: list[Tool] = [ReadTool(), GlobTool(), GrepTool(), WriteTool(), EditTool(), BashTool(), TodoTool()]
    if terminals is not None:
        tools += [TermStart(terminals), TermRead(terminals), TermStop(terminals)]
    if fetcher is not None:
        tools.append(WebFetch(fetcher))
    if searcher is not None:
        tools.append(WebSearch(searcher))
    if skills is not None and skills.by_name:
        tools.append(SkillTool(skills))
    tools.extend(extra)
    return tools
