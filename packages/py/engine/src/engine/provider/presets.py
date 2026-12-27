"""The providers `/connect` knows by name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

CUSTOM = "custom"  # the choice of an own name and URL


@dataclass(frozen=True)
class Preset:
    name: str
    title: str
    base_url: str
    key: Literal["needed", "if_asked", "optional"]
    env: str | None  # the variable that usually holds its key
    keys_page: str | None  # where its keys are made
    check: Literal["key", "models"]  # the request that tells whether a key works


OPENROUTER = Preset(
    name="openrouter",
    title="OpenRouter",
    base_url="https://openrouter.ai/api/v1",
    key="needed",
    env="OPENROUTER_API_KEY",
    keys_page="https://openrouter.ai/keys",
    check="key",  # its model list answers without a key
)
OPENAI = Preset(
    name="openai",
    title="OpenAI",
    base_url="https://api.openai.com/v1",
    key="needed",
    env="OPENAI_API_KEY",
    keys_page="https://platform.openai.com/api-keys",
    check="models",
)
LM_STUDIO = Preset(
    name="lmstudio",
    title="LM Studio",
    base_url="http://localhost:1234/v1",
    key="if_asked",
    env=None,
    keys_page=None,
    check="models",
)
PRESETS: dict[str, Preset] = {preset.name: preset for preset in (OPENROUTER, OPENAI, LM_STUDIO)}
