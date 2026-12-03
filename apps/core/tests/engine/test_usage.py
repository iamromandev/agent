from __future__ import annotations

from typing import Any

import pytest
from core.engine.session.records import RecordError
from core.engine.usage import UsageRecord, UsageTotals, summary, usage_from_obj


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










# --- workflow calls ---------------------------------------------------------------------------


def wf_rec(i=40, o=10) -> UsageRecord:
    return UsageRecord("m", i, o, 500, False, "2026-11-18T10:00:00Z", workflow=True)






def test_workflow_flag_must_be_a_bool():
    with pytest.raises(RecordError):
        usage_from_obj({**rec().to_obj(), "workflow": 1})




