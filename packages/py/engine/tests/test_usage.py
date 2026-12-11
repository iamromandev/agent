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


