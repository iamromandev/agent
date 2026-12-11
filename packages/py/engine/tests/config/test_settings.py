from __future__ import annotations

from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from engine.config import Settings, get_settings


@pytest.fixture(autouse=True)
def _fresh_settings() -> Iterator[None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("value", ["0"])
def test_compact_at_outside_the_range_is_rejected(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("AGENT_COMPACT_AT", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
