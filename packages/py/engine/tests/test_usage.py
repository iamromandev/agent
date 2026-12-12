from __future__ import annotations

from typing import Any

from engine.usage import UsageRecord, UsageTotals, summary


def rec(model="m", i=100, o=20, ms=1000, compaction=False) -> UsageRecord:
    return UsageRecord(model, i, o, ms, compaction, "2026-11-18T10:00:00Z")


def make(*records: UsageRecord, **kw):
    totals = UsageTotals()
    for r in records:
        totals = totals.add(r)
    args: dict[str, Any] = dict(session_id="S1", model="m", context_used=500, window=1000, turns=2, unrecorded=False)
    args.update(kw)
    return summary(totals, **args)


def rows(s) -> dict[str, str]:
    return dict(s.lines)




def test_a_record_written_by_a_workflow_run_loads_as_an_ordinary_call() -> None:
    # Bug caught: an old session file with `"workflow": true` usage records failing to load, or /usage still showing
    # a "Workflow calls" row for a feature that no longer exists.
    from engine.usage import usage_from_obj

    old = {"type": "usage", "model": "m", "input_tokens": 7, "output_tokens": 3, "duration_ms": 10, "compaction": False, "at": "t", "workflow": True}
    record = usage_from_obj(old)
    s = make(record)
    assert rows(s)["Model calls"] == "1" and rows(s)["Total"] == "10"
    assert "Workflow calls" not in rows(s)
    assert "workflow" not in record.to_obj()
