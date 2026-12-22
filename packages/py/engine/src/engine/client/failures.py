"""Which failed model requests may work in a moment, and how long the server asked to wait."""

from __future__ import annotations

import time
from datetime import UTC
from email.utils import parsedate_to_datetime

RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
_LONGEST = 1e9  # seconds: a larger (or endless) number is no more useful than this


def parse_retry_after(value: str | None, now: float | None = None) -> float | None:
    """The seconds a `Retry-After` header asks for: a number or an HTTP date. None when it is missing, invalid,
    zero or in the past."""
    value = (value or "").strip()
    if value.isascii() and value.isdigit():
        seconds = float(value)  # never raises, however long
    else:
        try:
            moment = parsedate_to_datetime(value)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=UTC)  # an HTTP date is GMT
            seconds = moment.timestamp() - (time.time() if now is None else now)
        except (TypeError, ValueError, OverflowError):
            return None
    return min(seconds, _LONGEST) if seconds > 0 else None
