"""Events that tools emit through the tool context."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToolProgress:
    """A display-only status line of a running tool call (inside `TaskProgress`); never recorded."""

    text: str
