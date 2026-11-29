"""`AGENT_TEST_LIMIT`: a quick run keeps an even, fixed spread of at most N collected tests."""

from __future__ import annotations

import pytest
from core.testing.plugin import limit_from, spread


def test_spread_keeps_at_most_the_limit_evenly() -> None:
    items = list(range(10))

    assert spread(items, 5) == [0, 2, 4, 6, 8]
    assert spread(items, 3) == [0, 3, 6]


def test_spread_keeps_everything_under_the_limit() -> None:
    assert spread([1, 2, 3], 500) == [1, 2, 3]


def test_spread_is_deterministic() -> None:
    items = list(range(3145))

    assert spread(items, 500) == spread(items, 500)
    assert len(spread(items, 500)) == 500


@pytest.mark.parametrize(("value", "expected"), [(None, None), ("", None), ("500", 500), ("0", None), ("x", None), ("-3", None)])
def test_limit_is_read_from_the_environment(value: str | None, expected: int | None) -> None:
    env = {} if value is None else {"AGENT_TEST_LIMIT": value}

    assert limit_from(env) == expected
