from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from engine.server.snapshot import usage as snapshot_usage
from engine.usage import UsageAccumulator, UsageRecord, UsageTotals, summary


def rec(model="m", i=100, o=20, ms=1000, compaction=False, cached=0) -> UsageRecord:
    return UsageRecord(model, i, o, ms, compaction, "2026-11-18T10:00:00Z", cached)


def make_totals(records) -> UsageTotals:
    totals = UsageTotals()
    for r in records:
        totals = totals.add(r)
    return totals


def make(*records: UsageRecord, **kw):
    totals = make_totals(records)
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


def test_cached_input_tokens_are_summed_and_shown_beside_the_input() -> None:
    # Bug caught: the cached count is lost in the live totals or the replay's sums, or shown when there is none.
    records = [rec(i=412_000, cached=365_000), rec(i=100), rec(i=50, cached=50, compaction=True)]
    replayed = UsageAccumulator()
    for record in records:
        replayed.add(record)

    assert rows(make(*records))["Input tokens"] == "412,150 (365,050 from cache)"
    assert replayed.totals() == make_totals(records)
    host: Any = SimpleNamespace(agent=SimpleNamespace(usage=replayed.totals(), usage_unrecorded=False))
    assert "cached_tokens" not in snapshot_usage(host, str)["by_model"][0]  # not a wire field
    assert rows(make(rec()))["Input tokens"] == "100"
    assert "cached_tokens" not in rec().to_obj() and rec(cached=5).to_obj()["cached_tokens"] == 5
