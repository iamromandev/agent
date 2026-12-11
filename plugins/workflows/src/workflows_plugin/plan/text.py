"""The text of the plan dialog: what a run is about to do, as the user approves it once."""

from __future__ import annotations

from collections.abc import Mapping

from sdk.text import escape_display, one_line

from workflows_plugin.recipes.model import PlanSummary

PLAN_ARG_SHOWN = 60  # characters of a call's key argument (prompt, text) in the plan dialog
PLAN_NOTE_SHOWN = 200
PLAN_LINES = 40  # calls listed in the plan dialog; the counts above them cover the rest


def plan_title(workflow: str, folder: str) -> str:
    return f"workflow {escape_display(workflow)} → {escape_display(folder)}"


def plan_text(plan: PlanSummary, grant: Mapping[str, str | None]) -> str:
    """The dialog body. `grant` maps a tool's name to its key argument (`Tool.grant_arg`). Every piece is already
    written out (control characters), so the host's own escaping leaves it as it is."""
    counts = ", ".join(f"{n} {escape_display(tool)}" for tool, n in plan.counts.items())
    minutes = max(1, round(plan.estimate_s / 60))
    lines = [f"{len(plan.calls)} calls: {counts}"]
    if plan.reused:
        lines.append(f"reused {plan.reused} calls")
    lines.extend(one_line(note, PLAN_NOTE_SHOWN) for note in plan.notes)
    lines += [
        f"about {minutes} min ({escape_display(plan.estimate_source)})",
        f"files go to {escape_display(plan.folder)}",
        "",
    ]
    for call in plan.calls[:PLAN_LINES]:
        path = call.args.get("path")
        key = next(
            (
                call.args[name]
                for name in (grant.get(call.tool), "prompt", "text")
                if name and name != "path" and isinstance(call.args.get(name), str)
            ),
            None,
        )
        line = f"{escape_display(call.key)}  {escape_display(call.tool)}  {escape_display(str(path)) if path else ''}"
        if key is not None:
            line += f"  {one_line(key, PLAN_ARG_SHOWN)}"
        lines.append(line)
    if len(plan.calls) > PLAN_LINES:
        lines.append(f"and {len(plan.calls) - PLAN_LINES} more calls")
    return "\n".join(lines)
