"""How a language server is listed in a trust prompt."""

from __future__ import annotations

import shlex

from sdk.text import escape, visible

from lsp_plugin.config.table import ServerSpec


def _line(spec: ServerSpec, argv: tuple[str, ...]) -> str:
    env = f"  (env: {', '.join(escape(key) for key in spec.env)})" if spec.env else ""
    return f"lsp {visible(spec.name)}: {visible(shlex.join(argv))}{env}"


def lsp_line(spec: ServerSpec) -> str:
    """`lsp <name>: <command line>  (env: KEYS)` as the shell would see it, odd characters escaped, space runs written
    out; only the env keys are shown (the server gets the env unfiltered: `PATH`, `LD_PRELOAD`)."""
    return _line(spec, (spec.command, *spec.args))


def lsp_key(spec: ServerSpec) -> str:
    """What the trust hash holds for this server: the line with the program as configured (`ident`: the bare name for
    one found on PATH, `.venv/bin/<name>` for the workspace's own) in place of its resolved path, so another PATH or
    venv hashes the same."""
    return _line(spec, (spec.ident or spec.command, *spec.args))
