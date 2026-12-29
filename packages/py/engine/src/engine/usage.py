"""Token usage of a session: the records, their running totals and what `/usage` shows. UI-free."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from sdk.text import escape_display

from engine.session.records import RecordError

MODEL_LIMIT = 1_000
UNKNOWN_COUNTS = "unknown (the model reports no counts)"
NO_COUNTS = "unknown (no counts were reported)"  # in a session with a cost: a stopped reply has no counts either
NO_RECORDS_NOTE = "some of this session has no usage records"
EMPTY_TEXT = "No model calls yet"
NO_MODEL = "unknown model"
NO_COST = "no cost reported"
OTHERS_NOTE = "models without a reported cost are not included"
MAX_COST = 1_000_000  # US dollars for one call: more is a mistake of the server


def usable_cost(value: object) -> float | None:
    """`value` as an amount in US dollars; None when it is not a number, negative, not finite or absurdly high."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return float(value) if 0 <= value <= MAX_COST else None  # NaN fails the comparison


@dataclass(frozen=True)
class UsageRecord:
    model: str
    input_tokens: int
    output_tokens: int
    duration_ms: int
    compaction: bool
    at: str  # ISO 8601 UTC
    cached_tokens: int = 0  # part of input_tokens
    reports_cost: bool = False  # the provider says what a call cost
    cost: float | None = None  # US dollars; None with `reports_cost`: the call may have cost something, unknown what

    def to_obj(self) -> dict[str, object]:
        obj: dict[str, object] = {
            "type": "usage",
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "duration_ms": self.duration_ms,
            "compaction": self.compaction,
            "at": self.at,
        }
        if self.cached_tokens > 0:
            obj["cached_tokens"] = self.cached_tokens
        if self.reports_cost:
            obj["cost"] = self.cost  # null: unknown
        return obj


@dataclass(frozen=True)
class ModelUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    duration_ms: int = 0  # non-compaction calls only
    out_for_rate: int = 0  # output tokens of non-compaction calls with duration > 0
    rate_ms: int = 0  # their durations
    compactions: int = 0
    compaction_tokens: int = 0  # input + output of compaction calls
    all_duration_ms: int = 0  # every call (model time)
    cached_tokens: int = 0  # part of input_tokens
    cost: float = 0.0  # US dollars: the sum of the known costs
    priced: int = 0  # calls with a known cost
    unpriced: int = 0  # calls recorded with an unknown cost

    def add(self, record: UsageRecord) -> ModelUsage:
        compaction = record.compaction
        timed = not compaction and record.duration_ms > 0
        return ModelUsage(
            calls=self.calls + 1,
            input_tokens=self.input_tokens + record.input_tokens,
            output_tokens=self.output_tokens + record.output_tokens,
            duration_ms=self.duration_ms + (0 if compaction else record.duration_ms),
            out_for_rate=self.out_for_rate + (record.output_tokens if timed else 0),
            rate_ms=self.rate_ms + (record.duration_ms if timed else 0),
            compactions=self.compactions + (1 if compaction else 0),
            compaction_tokens=self.compaction_tokens + (record.input_tokens + record.output_tokens if compaction else 0),
            all_duration_ms=self.all_duration_ms + record.duration_ms,
            cached_tokens=self.cached_tokens + record.cached_tokens,
            cost=self.cost + (record.cost or 0.0),
            priced=self.priced + (1 if record.cost is not None else 0),
            unpriced=self.unpriced + (1 if record.reports_cost and record.cost is None else 0),
        )

    def merged(self, other: ModelUsage) -> ModelUsage:
        fields = ModelUsage.__dataclass_fields__
        return ModelUsage(**{f: getattr(self, f) + getattr(other, f) for f in fields})

    @property
    def reported(self) -> Cost | None:
        """What this model's calls cost; None when none has a known or an unknown cost. Calls recorded before costs were
        (older sessions) then count as unknown too."""
        if not (self.priced or self.unpriced):
            return None
        return Cost(self.cost, known=self.priced > 0, missing=self.calls - self.priced, others=False)


@dataclass(frozen=True)
class Cost:
    amount: float  # US dollars: the sum of the known costs
    known: bool  # some call has a known cost
    missing: int  # calls without one, in the models that report costs
    others: bool  # some model has no reported cost at all


@dataclass(frozen=True)
class UsageTotals:
    by_model: tuple[tuple[str, ModelUsage], ...] = ()  # first-use order

    def add(self, record: UsageRecord) -> UsageTotals:
        for n, (name, usage) in enumerate(self.by_model):
            if name == record.model:
                updated = (*self.by_model[:n], (name, usage.add(record)), *self.by_model[n + 1 :])
                return replace(self, by_model=updated)
        return replace(self, by_model=(*self.by_model, (record.model, ModelUsage().add(record))))

    @property
    def total(self) -> ModelUsage:
        result = ModelUsage()
        for _, usage in self.by_model:
            result = result.merged(usage)
        return result

    @property
    def cost(self) -> Cost | None:
        """What the session cost; None when no call has a known or an unknown cost. Summed by model, never from `total`:
        calls of a model without costs are not missing ones."""
        reported = [usage.reported for _, usage in self.by_model]
        costs = [cost for cost in reported if cost is not None]
        if not costs:
            return None
        return Cost(
            sum((cost.amount for cost in costs), 0.0),
            known=any(cost.known for cost in costs),
            missing=sum(cost.missing for cost in costs),
            others=len(costs) < len(reported),
        )

    @property
    def calls(self) -> int:
        return sum(usage.calls for _, usage in self.by_model)


class _Sums:
    """Mutable counters named like `ModelUsage`'s fields, so a field reorder cannot misplace one."""

    __slots__ = (
        "all_duration_ms",
        "cached_tokens",
        "calls",
        "compaction_tokens",
        "compactions",
        "cost",
        "duration_ms",
        "input_tokens",
        "out_for_rate",
        "output_tokens",
        "priced",
        "rate_ms",
        "unpriced",
    )

    def __init__(self) -> None:
        self.calls = self.input_tokens = self.output_tokens = self.duration_ms = 0
        self.out_for_rate = self.rate_ms = self.compactions = self.compaction_tokens = self.all_duration_ms = 0
        self.cached_tokens = self.priced = self.unpriced = 0
        self.cost = 0.0


class UsageAccumulator:
    """Sums many records without building a new frozen value for each: the replay of a long session uses it."""

    def __init__(self) -> None:
        self._sums: dict[str, _Sums] = {}

    def add(self, record: UsageRecord) -> None:
        sums = self._sums.get(record.model)
        if sums is None:
            sums = self._sums[record.model] = _Sums()
        tokens = record.input_tokens + record.output_tokens
        sums.calls += 1
        sums.input_tokens += record.input_tokens
        sums.cached_tokens += record.cached_tokens
        sums.output_tokens += record.output_tokens
        sums.all_duration_ms += record.duration_ms
        if record.reports_cost:  # one check for the records without a cost, which are most of them
            if record.cost is None:
                sums.unpriced += 1
            else:
                sums.cost += record.cost
                sums.priced += 1
        if record.compaction:
            sums.compactions += 1
            sums.compaction_tokens += tokens
        else:
            sums.duration_ms += record.duration_ms
            if record.duration_ms > 0:
                sums.out_for_rate += record.output_tokens
                sums.rate_ms += record.duration_ms

    def totals(self) -> UsageTotals:
        fields = ModelUsage.__dataclass_fields__
        return UsageTotals(
            tuple((name, ModelUsage(**{f: getattr(sums, f) for f in fields})) for name, sums in self._sums.items())
        )


def _count(obj: Mapping[str, object], key: str) -> int:
    value = obj.get(key)
    if type(value) is not int or value < 0:  # exact type: a bool is not a count
        raise RecordError(f"bad usage record: {key}")
    return value


def usage_from_obj(obj: Mapping[str, object]) -> UsageRecord:
    model, compaction, at = obj.get("model"), obj.get("compaction"), obj.get("at")
    if not isinstance(model, str) or len(model) > MODEL_LIMIT:
        raise RecordError("bad usage record: model")
    if not isinstance(compaction, bool):
        raise RecordError("bad usage record: compaction")
    if not isinstance(at, str):
        raise RecordError("bad usage record: at")
    reports_cost = "cost" in obj
    # Files written while workflows existed may carry `"workflow": true`: those calls are ordinary calls now.
    return UsageRecord(
        model,
        _count(obj, "input_tokens"),
        _count(obj, "output_tokens"),
        _count(obj, "duration_ms"),
        compaction,
        at,
        _count(obj, "cached_tokens") if "cached_tokens" in obj else 0,
        reports_cost,
        usable_cost(obj["cost"]) if reports_cost else None,  # a bad one is an unknown cost: the tokens still count
    )


def format_duration(ms: int) -> str:
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f}s"
    whole = int(seconds)
    if whole < 3600:
        return f"{whole // 60}m {whole % 60}s"
    return f"{whole // 3600}h {whole % 3600 // 60}m"


def cost_text(cost: Cost) -> str:
    """The `/usage` form: `$0.4213+ (2 calls without a known cost)`."""
    if not cost.known:
        text = "unknown"
    elif cost.amount == 0:
        text = "$0"
    else:
        text = "<$0.0001" if cost.amount < 0.0001 else f"${cost.amount:,.4f}"
    notes = []
    if cost.missing:
        text += "+" if cost.known else ""
        notes.append(f"{cost.missing:,} {'call' if cost.missing == 1 else 'calls'} without a known cost")
    if cost.others:
        notes.append(OTHERS_NOTE)
    return f"{text} ({'; '.join(notes)})" if notes else text


def short_cost(cost: Cost) -> str:
    """The status line's form: `$0.42+`, the `+` when some call's cost is unknown."""
    text = "<$0.01" if 0 < cost.amount < 0.01 else f"${cost.amount:,.2f}"
    return f"{text}+" if cost.missing else text


@dataclass(frozen=True)
class UsageSummary:
    lines: tuple[tuple[str, str], ...]  # (label, value) rows, plain text, names escaped
    models: tuple[tuple[str, str, str, str], ...]  # (name, input, output, calls) when more than one model
    note: str | None
    empty: bool
    costs: tuple[str, ...] = ()  # one per row of `models`, when the session has a cost


def _name(model: str) -> str:
    return escape_display(model) if model else NO_MODEL


def summary(
    totals: UsageTotals,
    *,
    session_id: str,
    model: str,
    context_used: int,
    window: int,
    turns: int,
    unrecorded: bool,
    estimated: bool = False,
    cost: bool = True,
) -> UsageSummary:
    """What `/usage` shows. `cost=False`: as if no cost was reported (the daemon's answer has none)."""
    total = totals.total
    shown_id = escape_display(session_id) if session_id else "new session"
    lines: list[tuple[str, str]] = [("Session", f"{shown_id} · {_name(model)}")]
    pct = f"{context_used * 100 // window}%" if window > 0 else "?"
    context = ("Context", f"{'~' if estimated else ''}{context_used:,} / {window:,} ({pct})")
    note = NO_RECORDS_NOTE if unrecorded else None
    if total.calls == 0:
        return UsageSummary((*lines, context), (), note, True)
    spent = totals.cost if cost else None
    if total.input_tokens == 0 and total.output_tokens == 0:
        unknown = UNKNOWN_COUNTS if spent is None else NO_COUNTS
        lines += [(label, unknown) for label in ("Input tokens", "Output tokens", "Total")]
    else:
        cached = f" ({total.cached_tokens:,} from cache)" if total.cached_tokens else ""
        lines += [
            ("Input tokens", f"{total.input_tokens:,}" + cached),
            ("Output tokens", f"{total.output_tokens:,}"),
            ("Total", f"{total.input_tokens + total.output_tokens:,}"),
        ]
    if spent is not None:
        lines.append(("Cost", cost_text(spent)))
    calls = f"{total.calls:,}"
    if total.compactions:
        word = "compaction" if total.compactions == 1 else "compactions"
        calls += f" ({total.compactions} {word}: {total.compaction_tokens:,} tokens)"
    rate = f"{total.out_for_rate * 1000 // total.rate_ms:,}" if total.rate_ms > 0 else "—"
    lines += [
        ("Model calls", calls),
        ("Turns in context", f"{turns:,}"),
        ("Model time", format_duration(total.all_duration_ms)),
        ("Tokens/s (replies)", rate),
        context,
    ]
    models: tuple[tuple[str, str, str, str], ...] = ()
    costs: tuple[str, ...] = ()
    if len(totals.by_model) > 1:
        models = tuple(
            (_name(n), f"{u.input_tokens:,}", f"{u.output_tokens:,}", f"{u.calls:,}") for n, u in totals.by_model
        )
        if spent is not None:
            costs = tuple(cost_text(u.reported) if u.reported is not None else NO_COST for _, u in totals.by_model)
    return UsageSummary(tuple(lines), models, note, False, costs)
