"""A fake language server for the LSP tests: a stdlib-only script that speaks enough JSON-RPC over stdio.

`FAKE_LSP_MODE`: `pull` (offers `diagnosticProvider`), `push` (publishes with the version it was sent), `silent` (push
capable, never publishes), `crash` (exits on `initialize`), `garbage` (answers `initialize`, then writes a bad frame),
`flood` (a header past the 16 MiB limit), `hostile` (push: stale version, other files and a file outside the
workspace first), `late` (pull, answers after `FAKE_LSP_DELAY` seconds, default 30), `initerror` (answers `initialize`
with a JSON-RPC error), `slowinit` (answers `initialize` after `FAKE_LSP_DELAY` seconds), `spray` (push; right after each open, and then until it exits,
non-stop re-publications of the latest file, so the push never goes quiet), `nover` (push, publishes without a `version`), `eof` (closes stdout after `initialize`
but keeps running).
Navigation: `initialize` advertises `definitionProvider`, `referencesProvider` and `workspaceSymbolProvider` unless
`FAKE_LSP_NONAV` (comma list of `def`, `refs`, `symbols`) removes some; `textDocument/definition`,
`textDocument/references` and `workspace/symbol` answer the JSON in the file `FAKE_LSP_NAV` (else `[]`); mode `navslow`
(pull) sleeps `FAKE_LSP_DELAY` seconds (default 30) on those requests; `FAKE_LSP_NAVERR` makes them an RPC error.
`FAKE_LSP_REPORT` is a JSON list of `{line, character, severity, message, code}` (0-based position, as on the wire) or
`{"repeat": N, "item": {...}}`; the default is one error and one warning. `FAKE_LSP_DUMP` is a file that gets one
`{pid, cwd, pgid, method, params}` JSON line per message received (and a `start` line).
`FAKE_LSP_INIT_OPTIONS_FILE` gets the `initializationOptions` it was sent, as JSON. `FAKE_LSP_OTHERS` is a JSON object
`{uri-or-path: [report items]}`: after each open or change (push modes) it also publishes those files' diagnostics.
`FAKE_LSP_MARKER` is a file it creates when it starts."""

from __future__ import annotations

import stat
import sys
from pathlib import Path

SCRIPT = r'''#!{python} -I
import json, os, sys, threading, time

mode = os.environ.get("FAKE_LSP_MODE", "pull")
dump = os.environ.get("FAKE_LSP_DUMP")
out = sys.stdout.buffer
inp = sys.stdin.buffer


def note(method, params=True):
    if dump:
        with open(dump, "a") as handle:
            handle.write(json.dumps({"pid": os.getpid(), "cwd": os.getcwd(), "pgid": os.getpgid(0), "method": method, "params": params}) + "\n")


lock = threading.Lock()


def send(obj):
    body = json.dumps(obj).encode()
    try:
        with lock:
            out.write(b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            out.flush()
    except Exception:
        pass  # the eof mode closed stdout


def read():
    length = None
    while True:
        line = inp.readline()
        if not line:
            return None
        line = line.strip()
        if not line:
            break
        name, _, value = line.partition(b":")
        if name.lower() == b"content-length":
            length = int(value)
    return json.loads(inp.read(length))


def report(raw=None):
    raw = raw if raw is not None else json.loads(os.environ.get("FAKE_LSP_REPORT") or "null")
    if raw is None:
        raw = [
            {"line": 0, "character": 4, "severity": 1, "message": "bad thing", "code": "E1"},
            {"line": 1, "character": 0, "severity": 2, "message": "meh"},
        ]
    if isinstance(raw, dict):
        raw = [raw["item"]] * raw["repeat"]
    items = []
    for d in raw:
        item = {
            "range": {"start": {"line": d["line"], "character": d["character"]}, "end": {"line": d["line"], "character": d["character"] + 1}},
            "severity": d["severity"], "message": d["message"],
        }
        if d.get("code") is not None:
            item["code"] = d["code"]
        items.append(item)
    return items


note("start")
if os.environ.get("FAKE_LSP_MARKER"):
    open(os.environ["FAKE_LSP_MARKER"], "w").close()
pull = mode in ("pull", "late", "navslow")
current = {}  # uri -> version
spraying = []
last = [None, None]  # the latest uri and version opened
waiting = []  # pull requests held until workspace/configuration is answered
configured = False
while True:
    msg = read()
    if msg is None:
        break
    method = msg.get("method")
    if method is not None:
        note(method, "params" in msg)
    if method == "initialize":
        note("init", msg["params"]["capabilities"])
        if os.environ.get("FAKE_LSP_INIT_OPTIONS_FILE"):
            with open(os.environ["FAKE_LSP_INIT_OPTIONS_FILE"], "w") as handle:
                json.dump(msg["params"].get("initializationOptions"), handle)
        if mode == "crash":
            sys.exit(3)
        if mode == "initerror":
            send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": "boom"}})
            continue
        if mode == "slowinit":
            time.sleep(float(os.environ.get("FAKE_LSP_DELAY", "30")))
        caps = {"textDocumentSync": 1}
        if pull:
            caps["diagnosticProvider"] = {"interFileDependencies": False, "workspaceDiagnostics": False}
        removed = os.environ.get("FAKE_LSP_NONAV", "").split(",")
        for short, key in (("def", "definitionProvider"), ("refs", "referencesProvider"), ("symbols", "workspaceSymbolProvider")):
            if short not in removed:
                caps[key] = True
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": caps}})
        if mode == "garbage":
            out.write(b"Content-Length: 5\r\n\r\nnope!")
            out.flush()
        if mode == "flood":
            out.write(b"Content-Length: 99999999999\r\n\r\n")
            out.flush()
        if mode == "eof":
            os.close(1)  # the interpreter's stdout does not own fd 1, so close the descriptor itself
    elif method == "initialized":
        send({"jsonrpc": "2.0", "id": "cfg", "method": "workspace/configuration", "params": {"items": [{"section": "x"}]}})
        send({"jsonrpc": "2.0", "id": "prog", "method": "window/workDoneProgress/create", "params": {"token": "t"}})
    elif method in ("textDocument/didOpen", "textDocument/didChange"):
        params = msg["params"]
        doc = params["textDocument"]
        uri, version = doc["uri"], doc["version"]
        note("doc:" + method, {"uri": uri, "version": version, "text": doc.get("text", (params.get("contentChanges") or [{}])[0].get("text"))})
        current[uri] = version
        last[:] = [uri, version]
        if mode in ("push", "hostile", "spray", "nover"):
            if mode == "spray" and not spraying:
                spraying.append(1)

                def spray():
                    n = 0
                    while True:
                        n += 1
                        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": last[0], "version": last[1], "diagnostics": report()}})
                        time.sleep(0.02)

                threading.Thread(target=spray, daemon=True).start()
            if mode == "nover":
                send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "diagnostics": report()}})
                continue
            if mode == "hostile":
                send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "version": version - 1, "diagnostics": [{"range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}}, "severity": 1, "message": "stale"}]}})
                for other in ("file:///etc/passwd", uri + ".other.py"):
                    send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": other, "version": version, "diagnostics": report()}})
            send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": uri, "version": version, "diagnostics": report()}})
            for other, items in json.loads(os.environ.get("FAKE_LSP_OTHERS") or "{}").items():
                send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {"uri": other if "://" in other else "file://" + other, "version": current.get(other if "://" in other else "file://" + other, 1), "diagnostics": report(items)}})
    elif method == "textDocument/diagnostic":
        if mode == "late":
            time.sleep(float(os.environ.get("FAKE_LSP_DELAY", "30")))
        if configured:
            send({"jsonrpc": "2.0", "id": msg["id"], "result": {"kind": "full", "items": report()}})
        else:
            waiting.append(msg["id"])
    elif method in ("textDocument/definition", "textDocument/references", "workspace/symbol"):
        note("nav:" + method, msg["params"])
        if mode == "navslow":
            time.sleep(float(os.environ.get("FAKE_LSP_DELAY", "30")))
        if os.environ.get("FAKE_LSP_NAVERR"):
            send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": "nav boom"}})
            continue
        nav = os.environ.get("FAKE_LSP_NAV")
        send({"jsonrpc": "2.0", "id": msg["id"], "result": json.load(open(nav)) if nav else []})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif method == "exit":
        break
    elif method is None and msg.get("id") == "cfg":
        configured = True
        for pending in waiting:
            send({"jsonrpc": "2.0", "id": pending, "result": {"kind": "full", "items": report()}})
        waiting.clear()
    elif method is not None and "id" in msg:
        send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "no"}})
'''


def fake_lsp(folder: Path, name: str = "ty") -> Path:
    """An executable fake server called `name` in `folder` (put the folder on PATH, or pass the path as the command)."""
    path = folder / name
    path.write_text(SCRIPT.replace("{python}", sys.executable))
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path
