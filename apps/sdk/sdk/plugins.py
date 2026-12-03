"""The plugin contract: what a tools-only plugin implements and what it is given.

Discovery and loading live in the engine; this module only holds the types, so a plugin depends on nothing else.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple, Protocol, runtime_checkable

from sdk.guardrails.setup import Guardrails
from sdk.tools.base import Tool


class PluginContext(NamedTuple):
    settings: Any  # the engine's `Settings` (typed loosely: the SDK never imports the engine)
    guard: Guardrails
    root: Path


@runtime_checkable
class Plugin(Protocol):
    name: str

    def tool_types(self) -> Sequence[type[Tool]]:
        """The tool classes the plugin may offer (side-effect free; used for the rules probe before settings are read)."""
        ...

    def tools(self, ctx: PluginContext) -> Sequence[Tool]:
        """The tool instances for this run; none (an extra is missing) is not an error."""
        ...
