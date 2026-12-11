"""Seconds a workflow's calls are expected to take, for the plan's total: the median of what this machine recorded,
else a default measured on an M1."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from typing import Any

from sdk.tools.base import Work

from workflows_plugin.recipes.model import PlannedCall
from workflows_plugin.runs.timings import TimingStore

OTHER_RATE = 30.0  # seconds for a call whose tool gives no estimate
GUESS = "a rough guess"
WorkOf = Callable[[str, dict[str, Any], bool], Work | None]  # (tool, args, done): the tool's own estimate


def unit(tool: str, args: dict[str, Any], work_of: WorkOf, done: bool = False) -> tuple[str, float, float]:
    """`(key, amount, default rate)`: a call takes about `rate * amount` seconds, `rate` being the median of what this
    machine recorded under `key` (the tool's name) else the default. A tool with no usable estimate (none, an error, or
    a result of the wrong shape, or a number that is not finite and positive) counts as one call at `OTHER_RATE`."""
    try:  # the tool's own code and whatever it returned: nothing in here may raise out of a plan
        work = work_of(tool, args, done)
        if work is not None:
            amount, rate = float(work.amount), float(work.rate)
            if math.isfinite(amount) and math.isfinite(rate) and amount > 0 and rate > 0:
                return tool, amount, rate
    except Exception:
        pass
    return tool, 1.0, OTHER_RATE


def estimate_plan(
    calls: Sequence[PlannedCall], timings: TimingStore, work_of: WorkOf
) -> tuple[int, str]:
    """`(seconds, source)`: the source says whether the rates were learned, partly learned or a rough guess."""
    medians: dict[str, tuple[float, int] | None] = {}
    total = 0.0
    learned = 0
    for call in calls:
        key, amount, rate = unit(call.tool, call.args, work_of)
        if key not in medians:
            values = timings.values(key)
            medians[key] = (statistics.median(values), len(values)) if values else None
        found = medians[key]
        if found is not None:
            learned += 1
            total += found[0] * amount
        else:
            total += rate * amount
    seconds = round(total)
    used = sum(found[1] for found in medians.values() if found is not None)
    if calls and learned == len(calls):
        return seconds, f"learned from {used} calls"
    if learned:
        return seconds, f"partly learned ({learned} of {len(calls)} calls)"
    return seconds, GUESS
