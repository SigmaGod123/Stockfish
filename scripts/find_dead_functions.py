#!/usr/bin/env python3
"""Find lightly referenced functions declared in a Stockfish source file.

Reads a .h or .cpp from ./src, collects the functions declared or defined
there, then searches a second .cpp for references. Functions with fewer
than 10 references are printed with their name, reference count, and the
line numbers of those references. The function's own declaration or
definition is not counted, so a zero-reference name is a dead-function
candidate.

References are matched with namespace and class context, so Eval::trace
is not confused with NNUE::trace, and a free function such as
Eval::evaluate is not confused with a method call like network.evaluate().

Usage:
    python3 scripts/find_dead_functions.py evaluate.h evaluate.cpp
    python3 scripts/find_dead_functions.py src/search.h src/search.cpp
    python3 scripts/find_dead_functions.py evaluate.h --all
    python3 scripts/find_dead_functions.py nnue/nnue_misc.h nnue/nnue_misc.cpp
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

MAX_REFS_TO_PRINT = 10

# Keywords / builtin types that can be followed by '(' but are not function names.
NON_FUNCTION_KEYWORDS = {
    "alignas",
    "alignof",
    "and",
    "and_eq",
    "asm",
    "auto",
    "bitand",
    "bitor",
    "bool",
    "case",
    "catch",
    "char",
    "char8_t",
    "char16_t",
    "char32_t",
    "compl",
    "concept",
    "const_cast",
    "decltype",
    "delete",
    "double",
    "dynamic_cast",
    "else",
    "explicit",
    "export",
    "float",
    "for",
    "goto",
    "if",
    "int",
    "long",
    "new",
    "noexcept",
    "not",
    "not_eq",
    "or",
    "or_eq",
    "reinterpret_cast",
    "requires",
    "return",
    "short",
    "signed",
    "sizeof",
    "static_assert",
    "static_cast",
    "switch",
    "throw",
    "try",
    "typeid",
    "typename",
    "unsigned",
    "void",
    "wchar_t",
    "while",
    "xor",
    "xor_eq",
}

FUNCTION_PREFIXES = {
    "constexpr",
    "consteval",
    "constinit",
    "explicit",
    "extern",
    "friend",
    "inline",
    "mutable",
    "static",
    "thread_local",
    "virtual",
    "volatile",
    "sf_always_inline",
}

CLASS_KEYWORDS = {"class", "struct", "union"}

IDENT_RE = re.compile(r"[A-Za-z_]\w*")
OPERATOR_RE = re.compile(
    r"operator\s*(?:\(\)|\[\]|<=>|<<=|>>=|->\*|<<|>>|<=|>=|==|!=|&&|\|\||"
    r"\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|->|[+\-*/%^&|~!<>=,])"
)
NAMESPACE_ALIAS_RE = re.compile(
    r"\bnamespace\s+([A-Za-z_]\w*)\s*=\s*((?:[A-Za-z_]\w*\s*::\s*)*[A-Za-z_]\w*)\s*;"
)
TYPE_ALIAS_RE = re.compile(
    r"\busing\s+([A-Za-z_]\w*)\s*=\s*((?:[A-Za-z_]\w*\s*::\s*)*[A-Za-z_]\w*)\s*;"
)
USING_NAMESPACE_RE = re.compile(
    r"\busing\s+namespace\s+((?:[A-Za-z_]\w*\s*::\s*)*[A-Za-z_]\w*)\s*;"
)
CLASS_BASE_RE = re.compile(r"\b(?:class|struct)\s+([A-Za-z_]\w*)\s*:\s*([^{;]+)")

# Characters that mean the preceding token is part of an expression, not a declaration.
# Pointer/reference return types ('*', '&'), template closers ('>'), and access
# labels (':') are intentionally excluded.
EXPR_PREFIX_CHARS = set(".(,[=?")


@dataclass
class FunctionDecl:
    name: str
    line: int
    name_start: int
    name_end: int
    scope: tuple[str, ...] = ()
    is_method: bool = False
    body_start: int | None = None
    body_end: int | None = None

    @property
    def qualified_name(self) -> str:
        if not self.scope:
            return self.name
        return "::".join((*self.scope, self.name))


@dataclass
class ReferenceReport:
    name: str
    lines: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.lines)


@dataclass
class FileIndex:
    path: Path
    stripped: str
    functions: list[FunctionDecl]
    class_names: set[str]
    aliases: dict[str, tuple[str, ...]]
    using_namespaces: list[tuple[str, ...]]
    class_bases: dict[str, set[str]]
    scope_at: list[tuple[str, ...]]


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_src_path(raw: str, *, expect_cpp: bool = False) -> Path:
    """Resolve a user path against the repo and ./src."""
    given = Path(raw)
    candidates: list[Path] = []

    if given.is_absolute():
        candidates.append(given)
    else:
        candidates.append(Path.cwd() / given)
        candidates.append(repo_root() / given)
        candidates.append(repo_root() / "src" / given)
        if given.parts and given.parts[0] == "src":
            candidates.append(repo_root() / given)

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            suffix = resolved.suffix.lower()
            if expect_cpp and suffix != ".cpp":
                raise SystemExit(f"error: search file must be a .cpp file: {resolved}")
            if not expect_cpp and suffix not in {".h", ".cpp", ".hpp"}:
                raise SystemExit(
                    f"error: declaration file must be a .h or .cpp file: {resolved}"
                )
            return resolved

    kind = ".cpp" if expect_cpp else ".h or .cpp"
    raise SystemExit(f"error: could not find {kind} file {raw!r} (looked in ./src)")


def src_search_files() -> list[Path]:
    root = repo_root() / "src"
    files = [
        path
        for path in root.rglob("*")
        if path.suffix.lower() in {".h", ".cpp", ".hpp"}
        and "incbin" not in path.parts
    ]
    return sorted(files)


def strip_comments_and_strings(source: str) -> str:
    """Replace comments and string/char literals with spaces, keep newlines."""
    out: list[str] = []
    i = 0
    n = len(source)

    def peek(offset: int = 0) -> str:
        j = i + offset
        return source[j] if j < n else ""

    while i < n:
        ch = source[i]
        nxt = peek(1)

        if ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if source[i] == "*" and peek(1) == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            continue

        if ch == "R" and nxt == '"':
            start = i
            i += 2
            delim_chars: list[str] = []
            while i < n and source[i] != "(":
                delim_chars.append(source[i])
                i += 1
            if i >= n:
                out.extend(" " * (n - start))
                break
            delim = "".join(delim_chars)
            terminator = ")" + delim + '"'
            i += 1
            end = source.find(terminator, i)
            if end == -1:
                chunk = source[start:]
                out.extend("\n" if c == "\n" else " " for c in chunk)
                break
            end += len(terminator)
            chunk = source[start:end]
            out.extend("\n" if c == "\n" else " " for c in chunk)
            i = end
            continue

        if ch in {'"', "'"}:
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                c = source[i]
                if c == "\\":
                    out.append(" ")
                    i += 1
                    if i < n:
                        out.append("\n" if source[i] == "\n" else " ")
                        i += 1
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == quote:
                    break
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def line_of(source: str, index: int) -> int:
    return source.count("\n", 0, index) + 1


def skip_ws(source: str, i: int) -> int:
    n = len(source)
    while i < n and source[i].isspace():
        i += 1
    return i


def skip_preprocessor_line(source: str, i: int) -> int:
    n = len(source)
    while i < n:
        if source[i] == "\\" and i + 1 < n and source[i + 1] == "\n":
            i += 2
            continue
        if source[i] == "\n":
            return i + 1
        i += 1
    return n


def match_pair(source: str, i: int, open_ch: str, close_ch: str) -> int:
    n = len(source)
    if i >= n or source[i] != open_ch:
        return -1
    depth = 0
    while i < n:
        ch = source[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def read_identifier(source: str, i: int) -> tuple[str, int] | None:
    m = IDENT_RE.match(source, i)
    if not m:
        return None
    return m.group(0), m.end()


def skip_attributes(source: str, i: int) -> int:
    n = len(source)
    while True:
        i = skip_ws(source, i)
        if source.startswith("[[", i):
            end = source.find("]]", i + 2)
            if end == -1:
                return i
            i = end + 2
            continue
        if source.startswith("__attribute__", i):
            j = skip_ws(source, i + len("__attribute__"))
            if j < n and source[j] == "(":
                end = match_pair(source, j, "(", ")")
                if end == -1:
                    return i
                i = end
                continue
        break
    return i


def skip_template_prefix(source: str, i: int) -> int:
    i = skip_ws(source, i)
    ident = read_identifier(source, i)
    if not ident or ident[0] != "template":
        return i
    j = skip_ws(source, ident[1])
    if j < len(source) and source[j] == "<":
        end = match_pair(source, j, "<", ">")
        if end != -1:
            return end
    return i


def is_keyword_at(source: str, i: int, word: str) -> bool:
    if not source.startswith(word, i):
        return False
    end = i + len(word)
    return end >= len(source) or not (source[end].isalnum() or source[end] == "_")


def skip_balanced_until(source: str, i: int, stop_chars: str) -> int:
    n = len(source)
    depth = 0
    while i < n:
        ch = source[i]
        if ch in stop_chars and depth == 0:
            return i
        # Track (), [], and {} only. Treating '<' / '>' as brackets breaks
        # shifts such as '<<' in constructor initializer lists.
        if ch in "([{":
            depth += 1
        elif ch in ")]}" and depth:
            depth -= 1
        i += 1
    return n


def looks_like_function_trailer(source: str, i: int) -> tuple[bool, int, bool]:
    """After ')', accept qualifiers then ';', '{', or '= default/delete/0'.

    Returns (ok, index, opens_body). If opens_body, index points at '{'.
    Otherwise index is the position after the terminating ';'.
    """
    n = len(source)
    i = skip_ws(source, i)

    while i < n:
        i = skip_attributes(source, i)
        i = skip_ws(source, i)
        if i >= n:
            return False, i, False

        if is_keyword_at(source, i, "const"):
            i += 5
            continue
        if is_keyword_at(source, i, "volatile"):
            i += 8
            continue
        if is_keyword_at(source, i, "noexcept"):
            i += 8
            i = skip_ws(source, i)
            if i < n and source[i] == "(":
                end = match_pair(source, i, "(", ")")
                if end == -1:
                    return False, i, False
                i = end
            continue
        if is_keyword_at(source, i, "override"):
            i += 8
            continue
        if is_keyword_at(source, i, "final"):
            i += 5
            continue
        if source.startswith("&&", i):
            i += 2
            continue
        if source[i] == "&":
            i += 1
            continue
        if source.startswith("->", i):
            i = skip_balanced_until(source, i + 2, ";{=")
            continue
        if is_keyword_at(source, i, "requires"):
            i = skip_balanced_until(source, i + 8, ";{=")
            continue
        break

    i = skip_ws(source, i)
    if i >= n:
        return False, i, False

    if source[i] == ";":
        return True, i + 1, False
    if source[i] == "{":
        return True, i, True

    # Constructor initializer list: Foo() : bar(1), x{2} {
    # Brace-init '{...}' is not the function body.
    if source[i] == ":":
        j = i + 1
        depth = 0
        while j < n:
            ch = source[j]
            if ch in "([":
                depth += 1
            elif ch in ")]" and depth:
                depth -= 1
            elif ch == "{":
                if depth == 0:
                    prev = previous_non_ws(source, j)
                    if prev in {")", "}"}:
                        return True, j, True
                    # Brace initializer: skip the balanced block.
                    end = match_pair(source, j, "{", "}")
                    if end == -1:
                        return False, i, False
                    j = end
                    continue
                depth += 1
            elif ch == "}" and depth:
                depth -= 1
            elif ch == ";" and depth == 0:
                return False, j, False
            j += 1
        return False, i, False

    if source[i] == "=":
        j = skip_ws(source, i + 1)
        for token in ("default", "delete", "0"):
            if source.startswith(token, j) and (
                j + len(token) >= n
                or not (source[j + len(token)].isalnum() or source[j + len(token)] == "_")
            ):
                k = skip_ws(source, j + len(token))
                if k < n and source[k] == ";":
                    return True, k + 1, False
        return False, i, False

    return False, i, False


def parse_operator_name(source: str, i: int) -> tuple[str, int] | None:
    m = OPERATOR_RE.match(source, i)
    if m:
        raw = re.sub(r"\s+", "", m.group(0))
        return raw, m.end()

    if is_keyword_at(source, i, "operator"):
        j = skip_ws(source, i + 8)
        start_type = j
        while j < len(source) and source[j] != "(":
            j += 1
        type_text = " ".join(source[start_type:j].split())
        if type_text:
            return "operator " + type_text, j
    return None


def previous_non_ws_index(source: str, i: int) -> int:
    j = i - 1
    while j >= 0 and source[j].isspace():
        j -= 1
    return j


def previous_non_ws(source: str, i: int) -> str:
    j = previous_non_ws_index(source, i)
    return source[j] if j >= 0 else ""


def read_identifier_ending_at(source: str, end_inclusive: int) -> tuple[str, int] | None:
    if end_inclusive < 0:
        return None
    j = end_inclusive
    if not (source[j].isalnum() or source[j] == "_"):
        return None
    while j >= 0 and (source[j].isalnum() or source[j] == "_"):
        j -= 1
    start = j + 1
    if start > end_inclusive or not (source[start].isalpha() or source[start] == "_"):
        return None
    return source[start : end_inclusive + 1], start


def split_qualified(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in text.split("::") if part.strip())


def skip_template_args_backward(source: str, end_exclusive: int) -> int:
    """If end_exclusive is just after '>', return the index of the matching '<'."""
    j = previous_non_ws_index(source, end_exclusive)
    if j < 0 or source[j] != ">":
        return end_exclusive
    depth = 0
    while j >= 0:
        if source[j] == ">":
            depth += 1
        elif source[j] == "<":
            depth -= 1
            if depth == 0:
                return j
        j -= 1
    return end_exclusive


def read_qualifier_chain_before(source: str, name_start: int) -> tuple[str, ...]:
    """Return Qualifier::Qualifier for a name, or () if unqualified."""
    parts: list[str] = []
    j = name_start
    while True:
        k = previous_non_ws_index(source, j)
        if k >= 1 and source[k - 1 : k + 1] == "::":
            before = skip_template_args_backward(source, k - 1)
            ident = read_identifier_ending_at(source, previous_non_ws_index(source, before))
            if not ident:
                break
            parts.append(ident[0])
            j = ident[1]
            continue
        break
    parts.reverse()
    return tuple(parts)


def qualifier_start(source: str, name_start: int) -> int:
    """Walk back over Qualifier::Qualifier:: before a function name."""
    j = name_start
    while True:
        k = previous_non_ws_index(source, j)
        if k >= 1 and source[k - 1 : k + 1] == "::":
            before = skip_template_args_backward(source, k - 1)
            ident = read_identifier_ending_at(source, previous_non_ws_index(source, before))
            if not ident:
                return j
            j = ident[1]
            continue
        return j


def member_access_before(source: str, name_start: int) -> bool:
    k = previous_non_ws_index(source, name_start)
    if k < 0:
        return False
    if source[k] == ".":
        return True
    return k >= 1 and source[k - 1 : k + 1] == "->"


def at_declaration_scope(scope_stack: list[tuple[str, str]]) -> bool:
    return all(kind in {"file", "namespace", "class"} for kind, _ in scope_stack)


def current_scope_names(scope_stack: list[tuple[str, str]]) -> tuple[str, ...]:
    return tuple(name for kind, name in scope_stack if kind in {"namespace", "class"} and name)


def current_class_name(scope_stack: list[tuple[str, str]]) -> str | None:
    for kind, name in reversed(scope_stack):
        if kind == "class" and name:
            return name
        if kind == "namespace":
            break
    return None


def is_plausible_declaration(stripped: str, name_start: int, name: str) -> bool:
    if name in FUNCTION_PREFIXES or name in NON_FUNCTION_KEYWORDS:
        return False

    start = qualifier_start(stripped, name_start)
    prev_idx = previous_non_ws_index(stripped, start)
    if prev_idx < 0:
        return True

    prev = stripped[prev_idx]
    if prev in EXPR_PREFIX_CHARS:
        return False
    if prev_idx >= 1 and stripped[prev_idx - 1 : prev_idx + 1] == "->":
        return False

    prev_ident = read_identifier_ending_at(stripped, prev_idx)
    if prev_ident and prev_ident[0] in {"return", "case", "goto", "throw", "else"}:
        return False
    return True


def read_namespace_name(source: str, i: int) -> tuple[tuple[str, ...], int, bool]:
    """After 'namespace', read a name, alias, or anonymous namespace.

    Returns (parts, next_index, is_alias).
    """
    i = skip_ws(source, i)
    ident = read_identifier(source, i)
    if not ident:
        return (), i, False
    parts = [ident[0]]
    i = ident[1]
    while True:
        j = skip_ws(source, i)
        if source.startswith("::", j):
            k = skip_ws(source, j + 2)
            nxt = read_identifier(source, k)
            if not nxt:
                break
            parts.append(nxt[0])
            i = nxt[1]
            continue
        break
    j = skip_ws(source, i)
    is_alias = j < len(source) and source[j] == "="
    return tuple(parts), i, is_alias


def read_class_name(source: str, i: int) -> tuple[str | None, int]:
    i = skip_ws(source, i)
    # Skip optional attributes / alignas between struct and the name.
    while True:
        i = skip_attributes(source, i)
        ident = read_identifier(source, i)
        if not ident:
            return None, i
        if ident[0] in {"alignas", "final"}:
            i = ident[1]
            if ident[0] == "alignas":
                j = skip_ws(source, i)
                if j < len(source) and source[j] == "(":
                    end = match_pair(source, j, "(", ")")
                    i = end if end != -1 else i
            continue
        # Accept qualified names such as 'friend class Stockfish::ThreadPool'.
        name = ident[0]
        i = ident[1]
        while True:
            j = skip_ws(source, i)
            if source.startswith("::", j):
                k = skip_ws(source, j + 2)
                nxt = read_identifier(source, k)
                if not nxt:
                    break
                name = nxt[0]
                i = nxt[1]
                continue
            break
        return name, i


def extract_functions(stripped: str) -> tuple[list[FunctionDecl], set[str]]:
    """Collect function declarations/definitions from stripped C++ source."""
    functions: list[FunctionDecl] = []
    class_names: set[str] = set()
    n = len(stripped)
    i = 0
    scope_stack: list[tuple[str, str]] = [("file", "")]
    pending_class_name: str | None = None
    pending_namespace: tuple[str, ...] | None = None
    brace_opens_scope: list[tuple[str, str] | None] = []

    def open_brace() -> None:
        nonlocal pending_class_name, pending_namespace
        if pending_class_name is not None:
            scope_stack.append(("class", pending_class_name))
            brace_opens_scope.append(("class", pending_class_name))
            pending_class_name = None
            pending_namespace = None
        elif pending_namespace is not None:
            opened: list[tuple[str, str]] = []
            if pending_namespace:
                for part in pending_namespace:
                    scope_stack.append(("namespace", part))
                    opened.append(("namespace", part))
            else:
                scope_stack.append(("namespace", ""))
                opened.append(("namespace", ""))
            brace_opens_scope.append(("multi", str(len(opened))))
            pending_namespace = None
        else:
            kind = "function" if at_declaration_scope(scope_stack) else "block"
            scope_stack.append((kind, ""))
            brace_opens_scope.append((kind, ""))

    def close_brace() -> None:
        nonlocal pending_class_name, pending_namespace
        if brace_opens_scope:
            opened = brace_opens_scope.pop()
            if opened and opened[0] == "multi":
                count = int(opened[1])
                for _ in range(count):
                    if len(scope_stack) > 1:
                        scope_stack.pop()
            elif len(scope_stack) > 1:
                scope_stack.pop()
        pending_class_name = None
        pending_namespace = None

    while i < n:
        ch = stripped[i]

        if ch.isspace():
            i += 1
            continue

        if ch == "#":
            line_start = stripped.rfind("\n", 0, i) + 1
            if stripped[line_start:i].strip() == "":
                i = skip_preprocessor_line(stripped, i)
                continue

        if not at_declaration_scope(scope_stack):
            if ch == "{":
                scope_stack.append(("block", ""))
                brace_opens_scope.append(("block", ""))
            elif ch == "}":
                close_brace()
            i += 1
            continue

        if ch == "{":
            open_brace()
            i += 1
            continue
        if ch == "}":
            close_brace()
            i += 1
            continue
        if ch == ";":
            pending_class_name = None
            pending_namespace = None
            i += 1
            continue

        i = skip_attributes(stripped, i)
        if i >= n:
            break

        if is_keyword_at(stripped, i, "template"):
            after = skip_template_prefix(stripped, i)
            if after != i:
                i = after
                continue

        ident = read_identifier(stripped, i)
        if not ident:
            i += 1
            continue

        name, end = ident

        if name in CLASS_KEYWORDS:
            class_name, after_class = read_class_name(stripped, end)
            if class_name:
                class_names.add(class_name)
                pending_class_name = class_name
                i = after_class
            else:
                pending_class_name = ""
                i = end
            continue
        if name == "namespace":
            parts, after_ns, is_alias = read_namespace_name(stripped, end)
            if is_alias:
                i = after_ns
                continue
            pending_namespace = parts
            i = after_ns
            continue
        if name == "enum":
            pending_class_name = None
            i = end
            continue

        name_start = i
        parsed_name = name
        after_name = end

        if name == "operator":
            parsed = parse_operator_name(stripped, i)
            if parsed:
                parsed_name, after_name = parsed
        elif previous_non_ws(stripped, i) == "~":
            parsed_name = "~" + name
            name_start = previous_non_ws_index(stripped, i)

        j = skip_ws(stripped, after_name)
        if j < n and stripped[j] == "<" and parsed_name not in NON_FUNCTION_KEYWORDS:
            tmpl_end = match_pair(stripped, j, "<", ">")
            if tmpl_end != -1:
                k = skip_ws(stripped, tmpl_end)
                if k < n and stripped[k] == "(":
                    j = k

        if (
            j < n
            and stripped[j] == "("
            and parsed_name not in NON_FUNCTION_KEYWORDS
            and parsed_name not in CLASS_KEYWORDS
            and parsed_name != "namespace"
        ):
            params_end = match_pair(stripped, j, "(", ")")
            if params_end != -1:
                ok, trailer_end, opens_body = looks_like_function_trailer(stripped, params_end)
                friend_decl = False
                look = qualifier_start(stripped, name_start)
                for _ in range(6):
                    prev_idx = previous_non_ws_index(stripped, look)
                    prev_ident = read_identifier_ending_at(stripped, prev_idx)
                    if not prev_ident:
                        break
                    if prev_ident[0] == "friend":
                        friend_decl = True
                        break
                    if prev_ident[0] in {"class", "struct", "namespace"}:
                        break
                    look = prev_ident[1]
                if (
                    ok
                    and is_plausible_declaration(stripped, name_start, parsed_name)
                    and not friend_decl
                ):
                    qualifier = read_qualifier_chain_before(stripped, name_start)
                    enclosing = current_scope_names(scope_stack)
                    class_name = current_class_name(scope_stack)
                    scope = enclosing + qualifier
                    is_method = bool(class_name) or (
                        bool(qualifier) and qualifier[-1] in class_names
                    )
                    body_start = body_end = None
                    if opens_body:
                        body_start = trailer_end
                        close = match_pair(stripped, trailer_end, "{", "}")
                        body_end = close if close != -1 else n
                    functions.append(
                        FunctionDecl(
                            name=parsed_name,
                            line=line_of(stripped, name_start),
                            name_start=name_start,
                            name_end=after_name,
                            scope=scope,
                            is_method=is_method,
                            body_start=body_start,
                            body_end=body_end,
                        )
                    )
                    if opens_body:
                        open_brace()
                        i = trailer_end + 1
                    else:
                        i = trailer_end
                    continue

        i = end

    return functions, class_names


def unique_functions(functions: list[FunctionDecl]) -> list[FunctionDecl]:
    seen: set[tuple[tuple[str, ...], str]] = set()
    unique: list[FunctionDecl] = []
    for fn in functions:
        key = (fn.scope, fn.name)
        if key in seen:
            continue
        seen.add(key)
        unique.append(fn)
    return unique


def collect_aliases(stripped: str) -> dict[str, tuple[str, ...]]:
    aliases: dict[str, tuple[str, ...]] = {}
    for match in NAMESPACE_ALIAS_RE.finditer(stripped):
        aliases[match.group(1)] = split_qualified(match.group(2))
    for match in TYPE_ALIAS_RE.finditer(stripped):
        aliases[match.group(1)] = split_qualified(match.group(2))
    return aliases


def collect_using_namespaces(stripped: str) -> list[tuple[str, ...]]:
    return [split_qualified(match.group(1)) for match in USING_NAMESPACE_RE.finditer(stripped)]


def collect_class_bases(stripped: str) -> dict[str, set[str]]:
    bases: dict[str, set[str]] = {}
    skip = {"public", "private", "protected", "virtual"}
    for match in CLASS_BASE_RE.finditer(stripped):
        derived = match.group(1)
        names: set[str] = set()
        text = match.group(2)
        depth = 0
        i = 0
        last_ident: str | None = None
        while i < len(text):
            ch = text[i]
            if ch == "<":
                depth += 1
                i += 1
                continue
            if ch == ">" and depth:
                depth -= 1
                i += 1
                continue
            if depth == 0:
                ident = IDENT_RE.match(text, i)
                if ident:
                    last_ident = ident.group(0)
                    i = ident.end()
                    continue
                if ch == ",":
                    if last_ident and last_ident not in skip:
                        names.add(last_ident)
                    last_ident = None
            i += 1
        if last_ident and last_ident not in skip:
            names.add(last_ident)
        if names:
            bases.setdefault(derived, set()).update(names)
    return bases


def derives_from(derived: str, base: str, class_bases: dict[str, set[str]]) -> bool:
    seen: set[str] = set()
    stack = [derived]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        parents = class_bases.get(current, set())
        if base in parents:
            return True
        stack.extend(parents)
    return False


def build_scope_at(stripped: str) -> list[tuple[str, ...]]:
    """Return the enclosing namespace/class path at every character index."""
    n = len(stripped)
    scope_at: list[tuple[str, ...]] = [()] * n
    scope_stack: list[tuple[str, str]] = [("file", "")]
    pending_class_name: str | None = None
    pending_namespace: tuple[str, ...] | None = None
    brace_opens_scope: list[tuple[str, str] | None] = []
    i = 0

    def snapshot() -> tuple[str, ...]:
        return current_scope_names(scope_stack)

    def open_brace() -> None:
        nonlocal pending_class_name, pending_namespace
        if pending_class_name is not None:
            scope_stack.append(("class", pending_class_name))
            brace_opens_scope.append(("class", pending_class_name))
            pending_class_name = None
            pending_namespace = None
        elif pending_namespace is not None:
            opened = 0
            if pending_namespace:
                for part in pending_namespace:
                    scope_stack.append(("namespace", part))
                    opened += 1
            else:
                scope_stack.append(("namespace", ""))
                opened = 1
            brace_opens_scope.append(("multi", str(opened)))
            pending_namespace = None
        else:
            scope_stack.append(("block", ""))
            brace_opens_scope.append(("block", ""))

    def close_brace() -> None:
        nonlocal pending_class_name, pending_namespace
        if brace_opens_scope:
            opened = brace_opens_scope.pop()
            if opened and opened[0] == "multi":
                for _ in range(int(opened[1])):
                    if len(scope_stack) > 1:
                        scope_stack.pop()
            elif len(scope_stack) > 1:
                scope_stack.pop()
        pending_class_name = None
        pending_namespace = None

    while i < n:
        scope_at[i] = snapshot()
        ch = stripped[i]

        if ch == "#":
            line_start = stripped.rfind("\n", 0, i) + 1
            if stripped[line_start:i].strip() == "":
                end = skip_preprocessor_line(stripped, i)
                for j in range(i, min(end, n)):
                    scope_at[j] = snapshot()
                i = end
                continue

        if ch == "{":
            open_brace()
            i += 1
            continue
        if ch == "}":
            close_brace()
            i += 1
            continue
        if ch == ";":
            pending_class_name = None
            pending_namespace = None
            i += 1
            continue

        if is_keyword_at(stripped, i, "template"):
            after = skip_template_prefix(stripped, i)
            if after != i:
                for j in range(i, min(after, n)):
                    scope_at[j] = snapshot()
                i = after
                continue

        ident = read_identifier(stripped, i)
        if ident:
            name, end = ident
            if name in CLASS_KEYWORDS:
                class_name, after_class = read_class_name(stripped, end)
                pending_class_name = class_name or ""
                for j in range(i, min(after_class, n)):
                    scope_at[j] = snapshot()
                i = after_class
                continue
            if name == "namespace":
                parts, after_ns, is_alias = read_namespace_name(stripped, end)
                if not is_alias:
                    pending_namespace = parts
                for j in range(i, min(after_ns, n)):
                    scope_at[j] = snapshot()
                i = after_ns
                continue
            for j in range(i, min(end, n)):
                scope_at[j] = snapshot()
            i = end
            continue

        i += 1

    return scope_at


def index_file(path: Path) -> FileIndex:
    source = path.read_text(encoding="utf-8", errors="replace")
    stripped = strip_comments_and_strings(source)
    functions, class_names = extract_functions(stripped)
    scope_at = build_scope_at(stripped)
    # Out-of-line definitions such as Search::Worker::clear() are written in
    # namespace Stockfish, so the method body must inherit the class scope.
    for fn in functions:
        if fn.body_start is None or fn.body_end is None:
            continue
        # Include the initializer list so constructor calls such as
        # network(load_default_network()) inherit the class scope.
        start = fn.name_start
        for i in range(start, min(fn.body_end, len(scope_at))):
            scope_at[i] = fn.scope
    return FileIndex(
        path=path,
        stripped=stripped,
        functions=functions,
        class_names=class_names,
        aliases=collect_aliases(stripped),
        using_namespaces=collect_using_namespaces(stripped),
        class_bases=collect_class_bases(stripped),
        scope_at=scope_at,
    )


def resolve_alias(parts: tuple[str, ...], aliases: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    if not parts:
        return parts
    seen: set[str] = set()
    head = parts[0]
    resolved = parts
    while head in aliases and head not in seen:
        seen.add(head)
        resolved = aliases[head] + resolved[1:]
        head = resolved[0] if resolved else ""
    return resolved


def scope_endswith(scope: tuple[str, ...], suffix: tuple[str, ...]) -> bool:
    if not suffix:
        return True
    return len(scope) >= len(suffix) and scope[-len(suffix) :] == suffix


def qualifier_matches_scope(fn_scope: tuple[str, ...], qualifier: tuple[str, ...]) -> bool:
    if not qualifier:
        return False
    if scope_endswith(fn_scope, qualifier):
        return True
    # Allow a trailing class/namespace name even when outer namespaces are omitted.
    return qualifier[-1] == fn_scope[-1] if fn_scope else False


def declared_in_scope(
    declared: set[tuple[tuple[str, ...], str]], scope: tuple[str, ...], name: str
) -> bool:
    return (scope, name) in declared


def unqualified_matches(
    fn: FunctionDecl,
    call_scope: tuple[str, ...],
    declared: set[tuple[tuple[str, ...], str]],
    using_namespaces: list[tuple[str, ...]],
    class_bases: dict[str, set[str]],
) -> bool:
    if fn.is_method:
        # Nested classes can call an enclosing class method without qualification.
        # Derived classes can also call inherited methods such as ValueList::append.
        if not fn.scope:
            return False
        class_name = fn.scope[-1]
        if class_name in call_scope:
            return True
        return any(derives_from(part, class_name, class_bases) for part in call_scope)

    # Walk from the call site outward. The first scope that declares this name wins.
    for depth in range(len(call_scope), -1, -1):
        candidate = call_scope[:depth]
        if declared_in_scope(declared, candidate, fn.name):
            return candidate == fn.scope
        # Also accept a declaration whose scope ends with this candidate path.
        for scope, name in declared:
            if name == fn.name and scope_endswith(scope, candidate) and candidate:
                return scope == fn.scope

    for used in using_namespaces:
        if declared_in_scope(declared, used, fn.name) or any(
            name == fn.name and scope_endswith(scope, used) for scope, name in declared
        ):
            return scope_endswith(fn.scope, used) or fn.scope == used

    # If nothing else declares the name, an unqualified use may still be this function.
    owners = {scope for scope, name in declared if name == fn.name}
    return owners == {fn.scope} or not owners


def reference_matches(
    fn: FunctionDecl,
    index: FileIndex,
    start: int,
    declared: set[tuple[tuple[str, ...], str]],
) -> bool:
    qualifier = resolve_alias(read_qualifier_chain_before(index.stripped, start), index.aliases)
    if qualifier:
        return qualifier_matches_scope(fn.scope, qualifier)

    if member_access_before(index.stripped, start):
        return fn.is_method

    call_scope = index.scope_at[start] if start < len(index.scope_at) else ()
    return unqualified_matches(
        fn, call_scope, declared, index.using_namespaces, index.class_bases
    )


def declaration_spans_for(
    fn: FunctionDecl, search_functions: list[FunctionDecl]
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for other in search_functions:
        if other.name != fn.name:
            continue
        if other.scope == fn.scope or scope_endswith(other.scope, fn.scope) or scope_endswith(
            fn.scope, other.scope
        ):
            spans.append((other.name_start, other.name_end))
    return spans


def reference_pattern(name: str) -> re.Pattern[str]:
    if name.startswith("operator"):
        escaped = re.escape(name)
        # Do not let operator= match operator==, operator+ match operator++, etc.
        return re.compile(rf"(?<!\w){escaped}(?![\w=<>!+\-*/%^&|~])")
    if name.startswith("~"):
        return re.compile(rf"{re.escape(name)}\b")
    return re.compile(rf"\b{re.escape(name)}\b")


def find_references(
    fn: FunctionDecl,
    indexes: list[FileIndex],
    declared: set[tuple[tuple[str, ...], str]],
    *,
    show_file: bool,
) -> ReferenceReport:
    report = ReferenceReport(name=fn.qualified_name)
    pattern = reference_pattern(fn.name)

    for index in indexes:
        skip = declaration_spans_for(fn, index.functions)
        for match in pattern.finditer(index.stripped):
            start, end = match.start(), match.end()
            if any(start >= a and end <= b for a, b in skip):
                continue
            if not reference_matches(fn, index, start, declared):
                continue
            line = line_of(index.stripped, start)
            if show_file:
                report.lines.append(f"{format_path(index.path)}:{line}")
            else:
                report.lines.append(str(line))

    return report


def format_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root()))
    except ValueError:
        return str(path)


def print_reports(
    decl_path: Path,
    search_label: str,
    reports: list[ReferenceReport],
    *,
    max_refs: int,
) -> None:
    shown = [r for r in reports if r.count < max_refs]
    print(
        f"Functions declared in {format_path(decl_path)} "
        f"with fewer than {max_refs} references in {search_label}"
    )
    print("Declaration/definition lines are not counted.")
    print()

    if not shown:
        print(f"No functions with fewer than {max_refs} references.")
        return

    name_width = max(len("function"), max(len(r.name) for r in shown))
    print(f"{'function':<{name_width}}  refs  lines")
    print(f"{'-' * name_width}  ----  -----")
    for report in shown:
        unique_lines = list(dict.fromkeys(report.lines))
        lines = ", ".join(unique_lines) if unique_lines else "(none)"
        print(f"{report.name:<{name_width}}  {report.count:>4}  {lines}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract functions from a Stockfish .h/.cpp and print those with "
            f"fewer than {MAX_REFS_TO_PRINT} references in another .cpp or in all of src."
        )
    )
    parser.add_argument(
        "decl_file",
        help="Declaration file (.h or .cpp), resolved against ./src if needed",
    )
    parser.add_argument(
        "cpp_file",
        nargs="?",
        help=".cpp file to search for references, resolved against ./src if needed",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="search every .h/.cpp under ./src instead of a single .cpp",
    )
    parser.add_argument(
        "--max-refs",
        type=int,
        default=MAX_REFS_TO_PRINT,
        help=(
            "only print functions with fewer than this many references "
            f"(default: {MAX_REFS_TO_PRINT})"
        ),
    )
    parser.add_argument(
        "--list-functions",
        action="store_true",
        help="also print every function extracted from the declaration file",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.max_refs < 1:
        raise SystemExit("error: --max-refs must be at least 1")
    if bool(args.cpp_file) == bool(args.all):
        raise SystemExit("error: provide either a .cpp file or --all")

    decl_path = resolve_src_path(args.decl_file, expect_cpp=False)
    decl_index = index_file(decl_path)

    declared_fns = unique_functions(decl_index.functions)
    if not declared_fns:
        print(f"No functions found in {format_path(decl_path)}", file=sys.stderr)
        return 1

    if args.all:
        search_paths = src_search_files()
        search_label = "src/"
        show_file = True
    else:
        cpp_path = resolve_src_path(args.cpp_file, expect_cpp=True)
        search_paths = [cpp_path]
        search_label = format_path(cpp_path)
        show_file = False

    indexes = [index_file(path) for path in search_paths]
    # Include the declaration file so unqualified lookup can see its names.
    if decl_path not in search_paths:
        indexes.append(decl_index)

    declared: set[tuple[tuple[str, ...], str]] = set()
    class_names: set[str] = set(decl_index.class_names)
    global_aliases: dict[str, tuple[str, ...]] = dict(decl_index.aliases)
    global_bases: dict[str, set[str]] = {
        name: set(bases) for name, bases in decl_index.class_bases.items()
    }
    for index in indexes:
        class_names.update(index.class_names)
        global_aliases.update(index.aliases)
        for name, bases in index.class_bases.items():
            global_bases.setdefault(name, set()).update(bases)
        for fn in index.functions:
            declared.add((fn.scope, fn.name))
    for index in indexes:
        index.aliases = global_aliases
        index.class_bases = global_bases

    # Refresh method flags now that every class name is known.
    for fn in declared_fns:
        if fn.scope and fn.scope[-1] in class_names:
            fn.is_method = True

    if args.list_functions:
        print(f"Functions extracted from {format_path(decl_path)}:")
        for fn in declared_fns:
            print(f"  {fn.qualified_name}  (declared at line {fn.line})")
        print()

    reports = [
        find_references(fn, indexes if args.all else indexes[:1], declared, show_file=show_file)
        for fn in declared_fns
    ]
    reports.sort(key=lambda r: (r.count, r.name))

    print_reports(decl_path, search_label, reports, max_refs=args.max_refs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
