"""Builders for tool tests: a `Guardrails`, a `ToolContext` and a recorder for progress events."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from sdk.events import ToolProgress
from sdk.guardrails.setup import Guardrails, prepare
from sdk.provider import Image
from sdk.tools.base import ToolContext


def make_guard(root: Path, home: Path | None = None) -> Guardrails:
    """Guardrails for `root` with no settings files, scanning `home` (a fresh empty folder beside `root` by default)."""
    if home is None:
        home = root.parent / "home"
        home.mkdir(exist_ok=True)
    return prepare(root, None, None, {}, home=home)


def make_context(
    root: Path,
    *,
    guard: Guardrails | None = None,
    progress: Callable[[Any], None] | None = None,
    pasted: tuple[Image, ...] = (),
) -> ToolContext:
    """A `ToolContext` for `root` (a 5 s bash timeout) with the given guard, progress sink and pasted images."""
    return ToolContext(workspace=root, bash_timeout=5.0, guard=guard, progress=progress, pasted=pasted)


class ProgressRecorder:
    """A `ToolContext.progress` callable that keeps every event it is given."""

    def __init__(self) -> None:
        self.events: list[ToolProgress] = []

    def __call__(self, event: Any) -> None:
        self.events.append(event)
