"""The environment handed to child processes: secret-looking variables are left out (R8)."""

from __future__ import annotations

import copy
import re
from collections.abc import Collection, Mapping

SECRET_NAME = re.compile(r"(TOKEN|SECRET|PASSWORD|PASSWD|APIKEY|CREDENTIAL)|(_KEY|_KEY_ID)$|^AWS_", re.IGNORECASE)
AWS_KEEP = frozenset({"AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE"})
MIN_SECRET_LENGTH = 8  # a shorter value is too likely to be an ordinary word to redact it from output


class EnvFilter:
    def __init__(self, keep: frozenset[str], extra: frozenset[str] = frozenset()) -> None:
        """`keep`: upper-cased names that stay (global `keepEnv`); one ending in `*` is a prefix (`AWS_*`).
        `extra`: names that are secrets whatever they look like (a provider's `apiKeyEnv`), compared case-insensitively."""
        self._keep = frozenset(name for name in keep if not name.endswith("*"))
        self._keep_prefixes = tuple(name[:-1] for name in keep if name.endswith("*"))
        self._extra = frozenset(name.upper() for name in extra)

    def also(self, names: Collection[str]) -> EnvFilter:
        """This filter with more `extra` names (a provider connected during the run)."""
        new = copy.copy(self)
        new._extra = self._extra | {name.upper() for name in names}
        return new

    def _kept(self, upper: str) -> bool:
        return upper in self._keep or upper in AWS_KEEP or upper.startswith(self._keep_prefixes)

    def _removes(self, name: str) -> bool:
        upper = name.upper()
        return (SECRET_NAME.search(name) is not None or upper in self._extra) and not self._kept(upper)

    def filter(self, env: Mapping[str, str]) -> dict[str, str]:
        return {name: value for name, value in env.items() if not self._removes(name)}

    def removed(self, env: Mapping[str, str]) -> list[str]:
        """The names `filter` leaves out, sorted. Never a value."""
        return sorted(name for name in env if self._removes(name))

    def secret_values(self, env: Mapping[str, str]) -> dict[str, str]:
        """`{name: value}` of the variables to redact from output whose value is long enough to look for: the removed
        ones, plus the `extra` names even when `keepEnv` keeps them (keepEnv decides only what children see)."""
        names = {*self.removed(env), *(name for name in env if name.upper() in self._extra)}
        return {name: env[name] for name in sorted(names) if len(env[name]) >= MIN_SECRET_LENGTH}
