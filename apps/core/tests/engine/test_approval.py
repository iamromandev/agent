from __future__ import annotations

from core.engine.approval import Grants
from core.engine.mode import Mode


def test_a_keyed_grant_is_not_covered_in_plan_mode() -> None:
    grants = Grants()
    grants.add("web_fetch", {"url": "u"}, key="url")
    assert not grants.covers("web_fetch", {"url": "u"}, Mode.PLAN, key="url")




