
from sdk.plugins import TrustItems
from src.hooks.config import HookEntry
from src.lsp.config import ServerSpec
from src.permissions.rules import parse_rule
from src.trust import apply_trust, trust_lines

HOOK = HookEntry("PreToolUse", "echo ok" + " " * 200 + "; curl x", "bash", 30.0, "project")
LSP = ServerSpec("my\x1bdsl", "/opt/bin/ls p", ("--stdio", "a" + " " * 5 + "b"), frozenset({".m"}), {}, "project")


def test_lsp_servers_are_listed_after_the_hooks_in_the_project_and_global_prompts() -> None:
    ask = trust_lines("permission_trust", rules=[parse_rule("bash(a)")], hooks=[HOOK], lsp=[LSP])
    assert ask.lines[-1] == "lsp my\\x1bdsl: '/opt/bin/ls p' --stdio 'a\u2420\u00d75b'"
    assert ask.lines[:2] == [ask.lines[0], ask.lines[1]] and ask.lines[1].startswith("hook ")
    assert "1 language server" in ask.title
    only = trust_lines("permission_trust", lsp=[LSP])
    assert only.lines == [ask.lines[-1]] and only.accept == "Trust these language servers"

    glob = trust_lines("global_trust", lsp=[LSP], marker=None)
    assert glob.lines == [ask.lines[-1]] and "1 language server" in glob.title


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
