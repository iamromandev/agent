"""`trust_lines`: the prompt's lines, title and header/footer for the items plugins contribute."""

from __future__ import annotations

from sdk.plugins import TrustItems

from engine.trust import trust_lines


def test_extra_items_keep_their_order_with_their_own_noun_and_plural() -> None:
    from tests.test_trust_golden import SPEC_LINE, formatters

    other = TrustItems(("thing a",), ("widget", "widgets"), "widgets", "H2", "F2")
    ask = trust_lines("permission_trust", extra=[formatters(), other])
    assert ask.lines == [SPEC_LINE, "thing a"]
    assert ask.title == "Trust this project's settings? (1 formatter, 1 widget)"
    assert ask.header[-1] == "H2" and ask.footer[-1] == "F2"
    assert ask.accept == "Trust these formatters and widgets"
    glob = trust_lines("global_trust", extra=[formatters(), other], marker=None)
    assert glob.lines == [SPEC_LINE, "thing a"] and "1 formatter, 1 widget" in glob.title
