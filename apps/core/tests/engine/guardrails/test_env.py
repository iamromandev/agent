"""The child environment (R8-R10): secret-looking variables are removed unless kept on purpose."""

from __future__ import annotations

from core.engine.guardrails.env import EnvFilter


def test_ac9_the_example_environment() -> None:
    env = {"GITHUB_TOKEN": "ghp_x", "MY_API_KEY": "k", "AWS_REGION": "eu-west-1", "PATH": "/bin"}

    assert EnvFilter(frozenset()).filter(env) == {"AWS_REGION": "eu-west-1", "PATH": "/bin"}
