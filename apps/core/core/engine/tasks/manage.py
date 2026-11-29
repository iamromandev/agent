"""`/tasks`: how kept copies are listed and found (UI-free)."""

from __future__ import annotations

import math
from collections.abc import Sequence

from core.engine.tasks.apply import ApplyReport
from core.engine.tasks.worktree import KeptCopy
from core.engine.text import escape, escape_display
from core.engine.turn_diff import DiffItem

DESCRIPTION_SHOWN = 80
NO_COPIES = "No kept task copies."


def age_text(seconds: float) -> str:
    """`3m`, `2h` or `1d`."""
    seconds = max(0.0, seconds) if math.isfinite(seconds) else 0.0
    if seconds < 3600:
        return f"{int(seconds // 60)}m"
    if seconds < 86400:
        return f"{int(seconds // 3600)}h"
    return f"{int(seconds // 86400)}d"


def summarize(items: Sequence[DiffItem]) -> str:
    """`2 files, +10 -3` with U+2212 for the minus (git could not count a binary file, so it adds nothing)."""
    if not items:
        return "no files"
    text = f"{len(items)} file{'' if len(items) == 1 else 's'}"
    if any(i.added is not None or i.removed is not None for i in items):
        added = sum(i.added or 0 for i in items)
        removed = sum(i.removed or 0 for i in items)
        text += f", +{added} \u2212{removed}"
    return text


def format_copy(kept: KeptCopy, summary: str, now: float) -> str:
    """One row: `<id>  job <n>  <description>  <status>  <age>  <diff summary>[  (cannot apply: <reason>)]`. The
    description and status come from a file: shown through `escape_display`."""
    wt = kept.wt
    description = escape_display(" ".join(wt.description.split())[:DESCRIPTION_SHOWN])
    parts = [escape_display(wt.id)]
    if wt.job is not None:
        parts.append(f"job {wt.job}")
    parts += [description, escape_display(kept.status), age_text(now - wt.created), summary]
    if kept.problem is not None:
        parts.append(f"(cannot apply: {kept.problem})")
    return "  ".join(parts)


def match_copies(copies: Sequence[KeptCopy], key: str) -> list[KeptCopy]:
    """The copy whose id is `key`, else the copies whose id starts with it."""
    key = key.lower()
    exact = [c for c in copies if c.wt.id.lower() == key]
    return exact or [c for c in copies if c.wt.id.lower().startswith(key)]


MAX_SKIPS_LISTED = 20


def render_applied(ident: str, report: ApplyReport, job: int = 1) -> str:
    """`applied N files from <id>[; skipped: <path> (<reason>), ... at most 20, then and N more]`."""
    text = f"applied {len(report.applied.get(job, []))} files from {escape_display(ident)}"
    if report.skipped:
        shown = [f"{escape_display(path)[:100]} ({escape(reason)})" for _, path, reason in report.skipped[:MAX_SKIPS_LISTED]]
        more = len(report.skipped) - len(shown)
        text += "; skipped: " + ", ".join(shown) + (f", and {more} more" if more > 0 else "")
    return text
