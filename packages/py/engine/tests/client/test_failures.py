"""Reading the `Retry-After` header of a failed model request."""

from __future__ import annotations

import time
from email.utils import formatdate

import pytest

from engine.client.failures import parse_retry_after

NOW = 1_800_000_000.0


def test_retry_after_is_seconds_or_an_http_date_and_anything_else_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    # Bug caught: a date is not understood, a past or zero wait is used, or a hostile value raises.
    table: list[tuple[str | None, float | None]] = [
        ("5", 5.0),
        (" 120 ", 120.0),
        (formatdate(NOW + 5, usegmt=True), 5.0),
        ("9" * 10_000, 1e9),
        (None, None),
        ("", None),
        ("abc", None),
        ("0", None),
        ("-1", None),
        ("1.5", None),
        ("\u00b2", None),  # a digit to `isdigit`, not to `float`
        (formatdate(NOW - 5, usegmt=True), None),
    ]
    wrong = [(value[:40] if value else value, got) for value, want in table if (got := parse_retry_after(value, NOW)) != want]
    assert not wrong
    with monkeypatch.context() as patch:  # an HTTP date with no zone is GMT, not the machine's local time
        patch.setenv("TZ", "Etc/GMT+5")
        time.tzset()
        zoneless = parse_retry_after(formatdate(NOW + 5), NOW)  # "... -0000"
    time.tzset()
    assert zoneless == 5.0
