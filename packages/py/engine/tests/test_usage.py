from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from engine.server.snapshot import usage as snapshot_usage
from engine.usage import Cost, UsageAccumulator, UsageRecord, UsageTotals, short_cost, summary, usage_from_obj

NO_COST = object()  # a record of a provider that reports none


def rec(model="m", i=100, o=20, ms=1000, compaction=False, cached=0, cost: Any = NO_COST) -> UsageRecord:
    reported = cost is not NO_COST
    return UsageRecord(model, i, o, ms, compaction, "2026-11-18T10:00:00Z", cached, reported, cost if reported else None)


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
    replayed.add(rec(cost=0.25))
    replayed.add(rec(cost=None))
    host.agent.usage = replayed.totals()
    assert set(snapshot_usage(host, str)["by_model"][0]) == {  # the wire's fields: no cached count, no cost
        "model", "calls", "input_tokens", "output_tokens", "duration_ms", "out_for_rate", "rate_ms", "compactions",
        "compaction_tokens", "all_duration_ms",
    }  # fmt: skip
    assert rows(make(rec()))["Input tokens"] == "100"
    assert "cached_tokens" not in rec().to_obj() and rec(cached=5).to_obj()["cached_tokens"] == 5


def test_costs_add_up_the_same_live_and_from_a_file() -> None:
    # Bug caught: a resumed session shows another total than the live one, thousands of small amounts drift, an unknown
    # cost becomes $0 (or the other way round), or a model without costs is counted as unknown calls.
    records = [rec(cost=0.0001 * (n % 7)) for n in range(10_000)]
    records += [rec(cost=None), rec(cost=0.0, compaction=True), rec("older"), rec("local")]
    replayed = UsageAccumulator()
    for record in records:
        replayed.add(usage_from_obj(json.loads(json.dumps(record.to_obj()))))

    totals = make_totals(records)
    assert replayed.totals() == totals
    assert totals.cost is not None
    assert abs(totals.cost.amount - sum(n % 7 for n in range(10_000)) / 10_000) < 1e-6
    assert totals.cost == Cost(totals.cost.amount, known=True, missing=1, others=True)
    assert make_totals([rec("local")]).cost is None  # neither $0 nor unknown
    assert "cost" not in rec().to_obj() and rec(cost=None).to_obj()["cost"] is None


def test_a_bad_cost_in_a_session_file_is_unknown_and_keeps_the_tokens() -> None:
    # Bug caught: a damaged amount drops the whole record (its tokens vanish), or enters the total.
    for text in ('"0.3"', "true", "-1", "NaN", "Infinity", "1e300", "[]"):
        loaded = usage_from_obj(json.loads(json.dumps({**rec().to_obj(), "cost": 0}).replace('"cost": 0', f'"cost": {text}')))
        totals = make_totals([loaded])
        assert totals.cost == Cost(0.0, known=False, missing=1, others=False), text
        assert totals.total.input_tokens == 100, text


NOT_INCLUDED = "models without a reported cost are not included"


def test_the_cost_line_the_model_rows_and_the_status_line_say_what_is_known() -> None:
    # Bug caught: a total that lacks a call or a model looks complete, an amount is rounded to nothing, a session
    # without costs shows $0, or one stopped reply is taken for a model that reports no token counts.
    paid, unknown, local = rec("p", cost=0.4213), rec("q", i=0, o=0, ms=0, cost=None), rec("l")
    cases: list[tuple[list[UsageRecord], str | None, str, tuple[str, ...]]] = [
        ([rec(cost=0)], "$0", "$0.00", ()),
        ([rec(cost=0.00004)], "<$0.0001", "<$0.01", ()),
        ([rec(cost=0.004)], "$0.0040", "<$0.01", ()),
        ([rec(cost=0.42)], "$0.4200", "$0.42", ()),
        ([rec(cost=1234.5)], "$1,234.5000", "$1,234.50", ()),
        ([rec(cost=0.25), rec(cost=0.1713)], "$0.4213", "$0.42", ()),
        ([paid, rec("p", cost=None)], "$0.4213+ (1 call without a known cost)", "$0.42+", ()),
        ([unknown], "unknown (1 call without a known cost)", "$0.00+", ()),
        ([unknown, unknown], "unknown (2 calls without a known cost)", "$0.00+", ()),
        ([paid, local], f"$0.4213 ({NOT_INCLUDED})", "$0.42", ("$0.4213", "no cost reported")),
        (
            [paid, unknown, unknown, local],
            f"$0.4213+ (2 calls without a known cost; {NOT_INCLUDED})",
            "$0.42+",
            ("$0.4213", "unknown (2 calls without a known cost)", "no cost reported"),
        ),
        ([local], None, "", ()),
        ([local, rec("other")], None, "", ()),
    ]
    for records, line, short, costs in cases:
        shown, totals = make(*records), make_totals(records)
        assert rows(shown).get("Cost") == line, records
        assert (short_cost(totals.cost) if totals.cost else "") == short, records
        assert shown.costs == costs, records
    labels = [label for label, _ in make(paid).lines]
    assert labels.index("Cost") == labels.index("Total") + 1
    silent = rec("l", i=0, o=0)
    for shown, why in (
        (make(unknown), "no counts were reported"),
        (make(unknown, cost=False), "the model reports no counts"),
        (make(silent), "the model reports no counts"),
    ):
        assert [rows(shown)[label] for label in ("Input tokens", "Output tokens", "Total")] == [f"unknown ({why})"] * 3
    assert "Cost" not in rows(make(paid, local, cost=False)) and not make(paid, local, cost=False).costs
