"""How a language server is listed in a trust prompt."""

from __future__ import annotations

import json
import shlex

from sdk.text import escape, visible

from engine.lsp.table import ServerSpec


def lsp_line(spec: ServerSpec) -> str:
    """`lsp <name>: <command line>  (env: KEYS)  (initialization: JSON)` as the shell would see it, odd characters
    escaped, space runs written out. Only the env keys are shown (the server gets the env unfiltered: `PATH`,
    `LD_PRELOAD`); the initialization options are shown whole (a `tsserver.path` or a Python path there makes an
    approved server run the repository's code)."""
    env = f"  (env: {', '.join(escape(key) for key in spec.env)})" if spec.env else ""
    init = ""
    if spec.initialization:
        init = f"  (initialization: {visible(json.dumps(spec.initialization, separators=(',', ':'), sort_keys=True))})"
    return f"lsp {visible(spec.name)}: {visible(shlex.join((spec.command, *spec.args)))}{env}{init}"
