"""Python outlines for the repo map: top-level classes, functions, constants and methods. Parses with `ast`, never
imports or runs the code."""

from __future__ import annotations

import ast
import re
import warnings
from dataclasses import dataclass

MAX_SYMBOLS = 500  # top-level symbols kept per file, so one pathological file cannot dominate time or memory
MAX_CHILDREN = 100  # members kept per class
MAX_IMPORTS = 500

# `ast.parse` warns about things like an invalid escape sequence. `warnings.catch_warnings` is not thread-safe (it
# swaps the process-wide filter list), and this runs in a worker thread, so instead one process-wide filter is
# added once, here, and it matches only the made-up file name that every parse below passes.
PARSE_NAME = "<repomap>"
warnings.filterwarnings("ignore", category=SyntaxWarning, module=re.escape(PARSE_NAME))
warnings.filterwarnings("ignore", category=DeprecationWarning, module=re.escape(PARSE_NAME))


@dataclass(frozen=True)
class Symbol:
    kind: str
    text: str
    children: tuple[Symbol, ...] = ()


@dataclass(frozen=True)
class Outline:
    path: str
    symbols: tuple[Symbol, ...]
    imports: tuple[str, ...]


def _arg(a: ast.arg, default: ast.expr | None) -> str:
    text = a.arg
    if a.annotation is not None:
        text += f": {ast.unparse(a.annotation)}"
    if default is not None:
        text += "=…"
    return text


def _params(args: ast.arguments) -> str:
    out: list[str] = []
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    for i, (a, d) in enumerate(zip(positional, defaults, strict=True)):
        out.append(_arg(a, d))
        if args.posonlyargs and i == len(args.posonlyargs) - 1:
            out.append("/")
    if args.vararg is not None:
        out.append("*" + _arg(args.vararg, None))
    elif args.kwonlyargs:
        out.append("*")
    for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        out.append(_arg(a, d))
    if args.kwarg is not None:
        out.append("**" + _arg(args.kwarg, None))
    return ", ".join(out)


def _function(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Symbol:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    text = f"{prefix} {node.name}({_params(node.args)})"
    if node.returns is not None:
        text += f" -> {ast.unparse(node.returns)}"
    return Symbol("function", text)


def _class(node: ast.ClassDef, depth: int) -> Symbol:
    children: list[Symbol] = []
    for item in node.body:
        if len(children) >= MAX_CHILDREN:
            break
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
            children.append(_function(item))
        elif isinstance(item, ast.ClassDef) and depth < 1:
            children.append(_class(item, depth + 1))
    return Symbol("class", f"class {node.name}", tuple(children))


def _constants(node: ast.stmt) -> list[Symbol]:
    targets: list[ast.expr] = []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    return [
        Symbol("constant", t.id)
        for t in targets
        if isinstance(t, ast.Name) and t.id.isupper() and any(c.isalpha() for c in t.id)
    ]


def extract_python(path: str, source: str) -> Outline:
    """The outline of `source`; any failure to parse (a syntax error, a too deeply nested file) is a name-only file."""
    try:
        tree = ast.parse(source, filename=PARSE_NAME)
        symbols: list[Symbol] = []
        imports: list[str] = []
        for node in tree.body:
            if len(symbols) >= MAX_SYMBOLS and len(imports) >= MAX_IMPORTS:
                break
            full = len(symbols) >= MAX_SYMBOLS
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Assign | ast.AnnAssign) and full:
                continue
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                symbols.append(_function(node))
            elif isinstance(node, ast.ClassDef):
                symbols.append(_class(node, 0))
            elif isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = "." * node.level + (node.module or "")
                imports.append(base)
                # `from pkg import mod` may name a submodule: also offer `pkg.mod` (it counts only when the file exists)
                imports.extend(f"{base}.{a.name}" if node.module else f"{base}{a.name}" for a in node.names if a.name != "*")
            else:
                symbols.extend(_constants(node))
        result = tuple(symbols[:MAX_SYMBOLS])
        return Outline(path, result, tuple(dict.fromkeys(imports))[:MAX_IMPORTS])
    except Exception:  # SyntaxError, ValueError (NUL), RecursionError, MemoryError: the file is listed by name only
        return Outline(path, (), ())


# --- TypeScript / JavaScript, Go and Rust: a linear scanner blanks comments and strings (keeping every offset and line),
# then line-anchored regexes read the blanked text. No grammar: a best-effort outline, never run or imported. ---

LINE_CAP = 2000  # characters of one line the regexes look at, so one huge line costs a bounded time
_NOT_NL = re.compile(r"[^\n]")
_C_TOKEN = re.compile(r"//|/\*|[\"'`]")
_RUST_TOKEN = re.compile(r"//|/\*|(?<!\w)b?r(#*)\"|\"|'")
_RUST_CHAR = re.compile(r"'(?:\\[^'\n]{1,10}|[^'\\\n])'")
_LINE_STRING = re.compile(r"(?s)\\.|[\"'\n]")
_RUST_STRING = re.compile(r'(?s)\\.|"')
_COMMENT_EDGE = re.compile(r"/\*|\*/")
_TEMPLATE = re.compile(r"(?s)\\.|`|\$\{|[{}\"']")


def _blank(piece: str) -> str:
    return _NOT_NL.sub(" ", piece)


def _line_string_end(src: str, pos: int, quote: str) -> int:
    """Index after the string that opened at `pos - 1`; an unterminated one ends at its line."""
    for m in _LINE_STRING.finditer(src, pos):
        text = m.group()
        if text == "\n":
            return m.start()
        if text == quote:
            return m.end()
    return len(src)


def _template_end(src: str, pos: int) -> int:
    stack = [-1]  # -1: template text; n >= 0: inside `${ }` with n open braces
    i = pos
    while stack:
        m = _TEMPLATE.search(src, i)
        if m is None:
            return len(src)
        text, i = m.group(), m.end()
        if text[0] == "\\":
            continue
        if stack[-1] == -1:
            if text == "`":
                stack.pop()
            elif text == "${":
                stack.append(0)
        elif text == "`":
            stack.append(-1)
        elif text in ("{", "${"):
            stack[-1] += 1
        elif text == "}":
            if stack[-1] == 0:
                stack.pop()
            else:
                stack[-1] -= 1
        elif text in ("'", '"'):
            i = _line_string_end(src, i, text)
            if i < len(src) and src[i] == text:
                i += 1
    return i


def _block_comment_end(src: str, pos: int, nested: bool) -> int:
    if not nested:
        end = src.find("*/", pos)
        return len(src) if end < 0 else end + 2
    depth = 1
    i = pos
    while depth:
        m = _COMMENT_EDGE.search(src, i)
        if m is None:
            return len(src)
        depth += 1 if m.group() == "/*" else -1
        i = m.end()
    return i


def scan(src: str, lang: str, *, keep_strings: bool = False) -> str:
    """`src` with comments (and, unless `keep_strings`, the insides of string literals) replaced by spaces. Offsets and
    newlines are kept, so a line of the result is the same line of `src`. One pass, linear."""
    token = _RUST_TOKEN if lang == "rust" else _C_TOKEN
    out: list[str] = []
    n = len(src)
    last = pos = 0
    while pos < n:
        m = token.search(src, pos)
        if m is None:
            break
        start, kind = m.start(), m.group()
        closing = kind[-1:]
        if kind == "//":
            nl = src.find("\n", start)
            end = n if nl < 0 else nl
            blank = True
        elif kind == "/*":
            end = _block_comment_end(src, m.end(), lang == "rust")
            blank = True
        else:
            blank = not keep_strings
            if lang == "rust" and kind != '"' and kind != "'":
                close = '"' + m.group(1)  # r#"..."#
                closing = close[-1]
                found = src.find(close, m.end())
                end = n if found < 0 else found + len(close)
            elif lang == "rust" and kind == "'":
                c = _RUST_CHAR.match(src, start)
                if c is None:  # a lifetime
                    pos = m.end()
                    continue
                end = c.end()
            elif lang == "rust":
                end = n
                for sm in _RUST_STRING.finditer(src, m.end()):
                    if sm.group() == '"':
                        end = sm.end()
                        break
            elif kind == "`":
                if lang == "go":
                    found = src.find("`", m.end())
                    end = n if found < 0 else found + 1
                else:
                    end = _template_end(src, m.end())
            else:
                end = _line_string_end(src, m.end(), kind)
                if end < n and src[end] == kind:
                    end += 1
        if blank:
            out.append(src[last:start])
            if kind in ("//", "/*") or end - start < 2:
                out.append(_blank(src[start:end]))
            elif src[end - 1] == closing:  # a string keeps its quotes
                out.append(src[start] + _blank(src[start + 1 : end - 1]) + src[end - 1])
            else:  # an unterminated one has no closing quote to keep: its last character may be a brace
                out.append(src[start] + _blank(src[start + 1 : end]))
            last = end
        pos = max(end, m.end())
    out.append(src[last:])
    return "".join(out)


def _depths(blanked: str) -> list[int]:
    """Brace depth at the start of each line of blanked text."""
    depths: list[int] = []
    depth = 0
    for line in blanked.split("\n"):
        depths.append(depth)
        depth = max(0, depth + line.count("{") - line.count("}"))
    return depths


def _signature(original: str, blanked: str, *, cut_arrow: bool = True) -> str:
    """The declaration as written, cut at its body (`{` or `=>`) in the blanked line, so a brace in a string stays."""
    cuts = [i for i in (blanked.find("{"), blanked.find("=>") if cut_arrow else -1) if i >= 0]
    text = original[: min(cuts)] if cuts else original
    return " ".join(text.split()).rstrip(" ;{=,")


_TS_FUNCTION = re.compile(r"\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?function\b[\s*]*(\w+)")
_TS_CLASS = re.compile(r"\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?class\s+(\w+)")
_TS_TYPE = re.compile(r"\s*(?:export\s+)?(?:declare\s+)?(interface|type|(?:const\s+)?enum)\s+(\w+)")
_TS_CONST = re.compile(r"\s*(?:export\s+)?(?:const|let)\s+(\w+)\s*(?::[^=]*)?=\s*(.*)")
_TS_MEMBER = re.compile(
    r"\s*(?:(?:public|private|protected|static|readonly|abstract|override|async|get|set|declare)\s+)*(#?\w+)\s*(?:<[^>(]*>\s*)?\("
)
_TS_NOT_MEMBER = frozenset({"if", "for", "while", "switch", "catch", "return", "function", "with"})
_ARROW_START = re.compile(r"(?:async\s+)?(?:\(|\w+\s*=>|function\b)")
_TS_IMPORT = re.compile(r"\b(?:from|import|require)\s*(?:\(\s*)?[\"'](\.[^\"'\n]*)[\"']")


_SPACE_RUN = re.compile(r"\s+")


def _squeeze(blank: str) -> str:
    """A blanked line with each run of whitespace as one space. Blanked comments and strings are long space runs, and a
    regex with two neighbouring whitespace-tolerant parts costs the square of a run: the line regexes read this copy
    (only `_signature` needs the offset-preserving one)."""
    return _SPACE_RUN.sub(" ", blank)


_TS_FUNCTION = re.compile(r"\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:async\s+)?function\b[\s*]*(\w+)")
_TS_CLASS = re.compile(r"\s*(?:export\s+(?:default\s+)?)?(?:declare\s+)?(?:abstract\s+)?class\s+(\w+)")
_TS_TYPE = re.compile(r"\s*(?:export\s+)?(?:declare\s+)?(interface|type|(?:const\s+)?enum)\s+(\w+)")
_TS_CONST = re.compile(r"\s*(?:export\s+)?(?:const|let)\s+(\w+)\s*(?::[^=]*)?=\s*(.*)")
_TS_MEMBER = re.compile(
    r"\s*(?:(?:public|private|protected|static|readonly|abstract|override|async|get|set|declare)\s+)*(#?\w+)\s*(?:<[^>(]*>\s*)?\("
)
_TS_NOT_MEMBER = frozenset({"if", "for", "while", "switch", "catch", "return", "function", "with"})
_ARROW_START = re.compile(r"(?:async\s+)?(?:<[^>]*>\s*)?(?:\(|\w+\s*=>|function\b)")
# The keyword is looked for in text whose strings are blanked (so `"import './x'"` is no import), the specifier is read
# from the same offset of the text that keeps them. `[\s(]*` is one class: no two neighbouring parts take the same run.
_TS_IMPORT = re.compile(r"\b(?:from|import|require)[\s(]*[\"']")
_TS_SPEC = re.compile(r"(\.[^\"'\n]*)[\"']")


def _ts_imports(source: str) -> list[str]:
    blanked = scan(source, "ts")
    kept = scan(source, "ts", keep_strings=True)
    found = (_TS_SPEC.match(kept, m.end()) for m in _TS_IMPORT.finditer(blanked))
    return [m.group(1) for m in found if m is not None]


def _lines(source: str, blanked: str) -> list[tuple[str, str]]:
    return list(zip((x[:LINE_CAP] for x in source.split("\n")), (x[:LINE_CAP] for x in blanked.split("\n")), strict=False))


def _finish(path: str, symbols: list[Symbol], imports: list[str]) -> Outline:
    return Outline(path, tuple(symbols[:MAX_SYMBOLS]), tuple(dict.fromkeys(imports))[:MAX_IMPORTS])


def _members(lines, depths, start: int, member) -> list[Symbol]:
    out: list[Symbol] = []
    first = start + 1
    while first < len(lines) and depths[first] < 1 and not lines[first][1].strip():
        first += 1
    if first < len(lines) and depths[first] < 1 and lines[first][1].strip() == "{":  # Allman style: the brace has its own line
        first += 1
    for j in range(first, len(lines)):
        if depths[j] < 1:
            break
        if depths[j] != 1 or len(out) >= MAX_CHILDREN:
            continue
        found = member(*lines[j])
        if found is not None:
            out.append(found)
    return out


def extract_ts(path: str, source: str) -> Outline:
    """Top-level functions, classes (with methods), interfaces, types, enums and const/let; relative imports."""
    name_only = _finish(path, [], [])
    try:
        blanked = scan(source, "ts")
        lines = _lines(source, blanked)
        depths = _depths(blanked)
        symbols: list[Symbol] = []

        def method(orig: str, blank: str) -> Symbol | None:
            m = _TS_MEMBER.match(_squeeze(blank))
            if m is None or m.group(1) in _TS_NOT_MEMBER:
                return None
            return Symbol("method", _signature(orig, blank).strip())

        for i, (orig, blank) in enumerate(lines):
            if depths[i] != 0 or len(symbols) >= MAX_SYMBOLS:
                continue
            squeezed = _squeeze(blank)
            text = _signature(orig, blank)
            text = re.sub(r"^\s*export\s+(default\s+)?", "", text)
            if _TS_FUNCTION.match(squeezed):
                symbols.append(Symbol("function", re.sub(r"^declare\s+", "", text)))
            elif _TS_CLASS.match(squeezed):
                symbols.append(Symbol("class", re.sub(r"^declare\s+", "", text), tuple(_members(lines, depths, i, method))))
            elif m := _TS_TYPE.match(squeezed):
                symbols.append(Symbol(m.group(1), f"{' '.join(m.group(1).split())} {m.group(2)}"))
            elif m := _TS_CONST.match(squeezed):
                rest = m.group(2)
                keyword = "let" if re.match(r"\s*(?:export\s+)?let\b", squeezed) else "const"
                if _ARROW_START.match(rest):
                    arrow = _signature(orig, blank)
                    symbols.append(Symbol("function", re.sub(r"^export\s+", "", arrow)))
                else:
                    symbols.append(Symbol("constant", f"{keyword} {m.group(1)}"))
        return _finish(path, symbols, _ts_imports(source))
    except Exception:
        return name_only


_GO_FUNC = re.compile(r"func\s+(?:\([^)]*\)\s*)?(\w+)")
_GO_TYPE = re.compile(r"type\s+(\w+)(?:\[[^\]]*\])?\s+(?:struct|interface)\b")


def extract_go(path: str, source: str) -> Outline:
    """Top-level funcs, methods, struct and interface types."""
    name_only = _finish(path, [], [])
    try:
        blanked = scan(source, "go")
        lines = _lines(source, blanked)
        depths = _depths(blanked)
        symbols: list[Symbol] = []
        for i, (orig, blank) in enumerate(lines):
            if depths[i] != 0 or len(symbols) >= MAX_SYMBOLS:
                continue
            squeezed = _squeeze(blank)
            if _GO_FUNC.match(squeezed):
                symbols.append(Symbol("function", _signature(orig, blank)))
            elif _GO_TYPE.match(squeezed):
                symbols.append(Symbol("type", _signature(orig, blank)))
        return _finish(path, symbols, [])
    except Exception:
        return name_only


_RS_VIS = r"(?:pub(?:\([^)]*\))?\s+)?"
_RS_FN = re.compile(rf"\s*{_RS_VIS}(?:(?:const|async|unsafe|extern)\s+)*(?:extern\s*\"[^\"]*\"\s*)?fn\s+(\w+)")
_RS_ITEM = re.compile(rf"{_RS_VIS}(?:unsafe\s+)?(struct|enum|trait|mod)\s+(\w+)")
_RS_IMPL = re.compile(r"(?:unsafe\s+)?impl\b")


def extract_rust(path: str, source: str) -> Outline:
    """Top-level fns, structs, enums, traits, mods and impl blocks (with their fns)."""
    name_only = _finish(path, [], [])
    try:
        blanked = scan(source, "rust")
        lines = _lines(source, blanked)
        depths = _depths(blanked)
        symbols: list[Symbol] = []

        def method(orig: str, blank: str) -> Symbol | None:
            return Symbol("function", _signature(orig, blank)) if _RS_FN.match(_squeeze(blank)) else None

        for i, (orig, blank) in enumerate(lines):
            if depths[i] != 0 or len(symbols) >= MAX_SYMBOLS:
                continue
            squeezed = _squeeze(blank)
            if _RS_FN.match(squeezed):
                symbols.append(Symbol("function", _signature(orig, blank)))
            elif _RS_ITEM.match(squeezed):
                symbols.append(Symbol("type", _signature(orig, blank).removesuffix(";")))
            elif _RS_IMPL.match(squeezed):
                head = _signature(orig, blank)
                head = re.split(r"\swhere\b", head, maxsplit=1)[0]
                symbols.append(Symbol("impl", head, tuple(_members(lines, depths, i, method))))
        return _finish(path, symbols, [])
    except Exception:
        return name_only
