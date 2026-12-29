"""How hard a hosted model thinks: the levels its provider lists for it, and what `/effort` offers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from engine.provider.config import EFFORTS

DEFAULT = "default"  # what is typed or picked to take a choice back
STRONGEST_FIRST = tuple(reversed(EFFORTS))


@dataclass(frozen=True)
class ListedEfforts:
    levels: tuple[str, ...]  # strongest first; (): the model has no effort setting
    default: str | None  # the model's own
    stated: bool = True  # False: the entry's levels can't be read, so `levels` are all it could have


def listed_efforts(entry: Mapping[str, Any]) -> ListedEfforts:
    """The levels in a model's entry of OpenRouter's list. Only known ones are kept: nothing of the entry's own text is
    shown or sent."""
    reasoning = entry.get("reasoning")
    if not isinstance(reasoning, dict) or "supported_efforts" not in reasoning:
        return ListedEfforts((), None)
    found = reasoning["supported_efforts"]
    known = [level for level in STRONGEST_FIRST if level in found] if isinstance(found, list) else []
    levels = tuple(
        level for level in known or STRONGEST_FIRST if level != "none" or reasoning.get("mandatory") is not True
    )
    default = reasoning.get("default_effort")
    return ListedEfforts(levels, default if default in EFFORTS else None, stated=bool(known) or found is None)


@dataclass(frozen=True)
class EffortMenu:
    """What `/effort` offers for `model`."""

    model: str
    levels: tuple[str, ...]  # strongest first
    listed: bool  # the provider said which levels the model accepts
    current: str | None  # the level that is sent: the chosen one, else the settings' (it may be none of `levels`)
    chosen: bool  # `current` was chosen with `/effort`
    configured: str | None  # the settings' level
    default: str | None  # the model's own, where the provider says so

    @property
    def default_name(self) -> str:
        """`default` with what it means for this model."""
        if self.configured is not None:
            return f"{DEFAULT} (settings: {self.configured})"
        return f"{DEFAULT} (the model's own: {self.default})" if self.default is not None else DEFAULT
