"""How a formatter is listed in a trust prompt."""

from __future__ import annotations

import shlex

from sdk.text import escape, visible

from format_plugin.config.table import FormatterSpec


def _line(spec: FormatterSpec, argv: tuple[str, ...]) -> str:
    env = f"  (env: {', '.join(escape(key) for key in spec.env)})" if spec.env else ""
    return f"format {visible(spec.name)}: {visible(shlex.join(argv))}{env}"


def format_line(spec: FormatterSpec) -> str:
    """`format <name>: <command line>  (env: KEYS)`: the command as a shell would see it, odd characters written out and
    runs of spaces shown as a count, so padding cannot push the rest of a command out of sight."""
    return _line(spec, spec.argv)


def format_key(spec: FormatterSpec) -> str:
    """What the trust hash holds for this formatter: the line with the program as configured (`ident`: the bare name for
    one found on PATH, a workspace-relative path for the repository's own) in place of its resolved path, so another
    PATH, venv or shell hashes the same. An in-workspace program's bytes are covered by the evidence."""
    return _line(spec, (spec.ident or spec.argv[0], *spec.argv[1:]))
