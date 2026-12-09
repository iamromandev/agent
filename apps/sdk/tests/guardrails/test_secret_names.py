"""Extra secret names (a provider's `apiKeyEnv`): stripped from child environments and redacted, whatever the name."""

from __future__ import annotations

from pathlib import Path

from sdk.guardrails.setup import prepare

ENV = {"MY_LLM": "s3cretvalue123", "SHORT": "abc", "PATH": "/bin"}


def _guard(tmp_path: Path, keep: list[str] | None = None):
    data = {"guardrails": {"keepEnv": keep}} if keep else None
    return prepare(tmp_path, data, None, ENV, home=tmp_path, secret_names=("my_llm", "SHORT"))


def test_a_secret_name_the_filter_does_not_match_is_removed_and_its_value_redacted(tmp_path: Path) -> None:
    # Bug caught: `MY_LLM` (no TOKEN/KEY in its name) reaches `bash`, or its value shows in a tool result.
    guard = _guard(tmp_path)

    assert guard.env.filter(ENV) == {"PATH": "/bin"}
    assert guard.redactor.redact("key=s3cretvalue123 short=abc")[0] == "key=[redacted:env:MY_LLM] short=abc"


def test_keep_env_keeps_a_secret_name_in_children_but_its_value_is_still_redacted(tmp_path: Path) -> None:
    # Bug caught: the extra names beat the user's explicit global `keepEnv`, or listing the key variable there
    # (so a child can use it) stops it being redacted from tool output (NFR1: redacted whatever its name).
    guard = _guard(tmp_path, keep=["MY_LLM"])

    assert "MY_LLM" in guard.env.filter(ENV)
    assert guard.redactor.redact("s3cretvalue123")[0] == "[redacted:env:MY_LLM]"


def test_keep_env_still_stops_redaction_of_an_ordinary_secret_looking_variable(tmp_path: Path) -> None:
    # Bug caught: the extra names' rule leaks to every kept variable, changing keepEnv's existing meaning.
    env = {**ENV, "GITHUB_TOKEN": "ghtokenvalue99"}
    guard = prepare(tmp_path, {"guardrails": {"keepEnv": ["GITHUB_TOKEN"]}}, None, env, home=tmp_path, secret_names=("MY_LLM",))

    assert guard.redactor.redact("ghtokenvalue99")[0] == "ghtokenvalue99"
