from __future__ import annotations

from collections.abc import Iterator

import pytest
from core.config import Settings, get_settings
from pydantic import ValidationError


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




















@pytest.mark.parametrize("value", ["searx.local:8888"])
def test_search_url_needs_an_http_scheme_and_a_host(value: str) -> None:
    with pytest.raises(ValidationError, match="AGENT_SEARCH_URL"):
        Settings(_env_file=None, search_url=value)




















