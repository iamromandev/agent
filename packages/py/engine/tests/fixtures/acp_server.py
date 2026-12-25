"""`agent acp` in a process of its own over a scripted model: `argv[1]` is a JSON list of bash commands, one tool call
each, for the first prompt. Opening a folder named `stuck` never ends."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from engine.acp.serve import runtime, serve


def factory(cwd: Path, **options: Any) -> Any:
    print("a stray print while a session opens", flush=True)
    from engine.testing.acp import call, reply, scripted
    from engine.testing.fakes import FakeCatalog, FakeConnector

    if cwd.name == "stuck":
        time.sleep(60)
    calls = [call(str(i), "bash", command=command) for i, command in enumerate(json.loads(sys.argv[1]))]
    provider = scripted([*calls, reply("done")])
    return runtime(cwd, provider=provider, catalog=FakeCatalog(["fake"]), connector=FakeConnector(), **options)


if __name__ == "__main__":
    sys.exit(serve(factory=factory))
