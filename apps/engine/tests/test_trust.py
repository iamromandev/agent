
from sdk.plugins import TrustItems
from src.hooks.config import HookEntry
from src.trust import apply_trust, trust_lines

HOOK = HookEntry("PreToolUse", "echo ok" + " " * 200 + "; curl x", "bash", 30.0, "project")


# --- plugin items (`extra`) ---------------------------------------------------------------------------------------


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


def test_declining_names_the_extra_plurals_in_order() -> None:
    out = apply_trust("permission_trust", False, has_rules=True, extra_plurals=["widgets"])
    assert out.notices == [("info", "project settings not trusted: allow rules, widgets are off for this run")]
    both = apply_trust("permission_trust", False, has_rules=False, extra_plurals=["formatters", "widgets"])
    assert both.notices == [("info", "project settings not trusted: formatters, widgets are off for this run")]


def test_the_dead_pending_trust_helper_is_gone() -> None:
    import src.trust

    assert not hasattr(src.trust, "pending_trust")


def test_a_plugins_next_launch_items_add_the_footer_and_the_notice_suffix() -> None:
    from src.configguard import NEXT_LAUNCH

    now = TrustItems(("widget g",), ("widget", "widgets"), "widgets")
    later = TrustItems(("workflow g",), ("workflow", "workflows"), "workflows", next_launch=True)
    assert not any(NEXT_LAUNCH in line for line in trust_lines("global_trust", extra=[now], marker=None).footer)
    assert any(NEXT_LAUNCH in line for line in trust_lines("global_trust", extra=[now, later], marker=None).footer)

    class Guard:
        def trust_global(self) -> None:
            return None

    plain = apply_trust("global_trust", True, guard=Guard())
    assert not plain.notices[0][1].endswith(NEXT_LAUNCH)
    assert apply_trust("global_trust", True, guard=Guard(), next_launch=True).notices[0][1].endswith(NEXT_LAUNCH)
