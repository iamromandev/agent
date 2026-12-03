"""The child environment (R8-R10): secret-looking variables are removed unless kept on purpose."""

from __future__ import annotations

from core.engine.guardrails.env import EnvFilter

SECRET_NAMES = [
    "GITHUB_TOKEN",
    "NPM_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SESSION_TOKEN",
    "AWS_WHATEVER",
    "MY_API_KEY",
    "STRIPE_KEY",
    "SOME_KEY_ID",
    "OPENAI_APIKEY",
    "DB_PASSWORD",
    "DB_PASSWD",
    "GOOGLE_CREDENTIALS",
    "client_secret",
    "github_token",
]






def test_ac9_the_example_environment() -> None:
    env = {"GITHUB_TOKEN": "ghp_x", "MY_API_KEY": "k", "AWS_REGION": "eu-west-1", "PATH": "/bin"}

    assert EnvFilter(frozenset()).filter(env) == {"AWS_REGION": "eu-west-1", "PATH": "/bin"}














