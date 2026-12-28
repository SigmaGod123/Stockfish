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

Member calls are matched against the inferred type of the object they are
called on, so methods that share a name across classes are counted
separately. When that type cannot be inferred, the call counts for every
method with that name. Constructors, destructors, operators, and main are
left out of the report because they are called implicitly.

Usage:
    python3 scripts/find_dead_functions.py evaluate.h evaluate.cpp
    python3 scripts/find_dead_functions.py src/search.h src/search.cpp
    python3 scripts/find_dead_functions.py evaluate.h --all
    python3 scripts/find_dead_functions.py nnue/nnue_misc.h nnue/nnue_misc.cpp
"""

from __future__ import annotations

import argparse
import bisect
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
CLASS_BASE_RE = re.compile(r"\b(?:class|struct)\s+([A-Za-z_]\w*)\s*(?:final\s*)?:(?!:)\s*([^{;]+)")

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
                # Keep line continuations so a comment inside a macro does not end it.
                keep = source[i] == "\n" or (source[i] == "\\" and peek(1) == "\n")
                out.append(source[i] if keep else " ")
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
                    not opens_body
                    and parsed_name in class_names
                    and not current_class_name(scope_stack)
                    and not read_qualifier_chain_before(stripped, name_start)
                    and stripped[params_end:trailer_end].lstrip().startswith("->")
                ):
                    ok = False  # Deduction guide.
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


def is_variable_init(source: str, stripped: str, fn: FunctionDecl) -> bool:
    """True for variables initialized with a literal, such as std::string_view s("x")."""
    if fn.body_start is not None:
        return False
    o = skip_ws(stripped, fn.name_end)
    if o >= len(stripped) or stripped[o] != "(":
        return False
    close = match_pair(stripped, o, "(", ")")
    if close == -1 or stripped[o + 1 : close - 1].strip():
        return False
    return source[o + 1 : close - 1].lstrip().startswith(('"', "'"))


def index_file(path: Path) -> FileIndex:
    source = path.read_text(encoding="utf-8", errors="replace")
    stripped = strip_comments_and_strings(source)
    functions, class_names = extract_functions(stripped)
    functions = [fn for fn in functions if not is_variable_init(source, stripped, fn)]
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


# ---------------------------------------------------------------------------
# Receiver type inference for member calls
# ---------------------------------------------------------------------------

PRIMITIVE_TYPES = {
    "bool", "char", "char8_t", "char16_t", "char32_t", "double", "float", "int",
    "long", "short", "signed", "unsigned", "void", "wchar_t",
}

DECL_QUALIFIERS = {
    "alignas", "const", "constexpr", "consteval", "constinit", "extern", "inline",
    "mutable", "register", "static", "thread_local", "typename", "volatile",
    "struct", "class", "enum",
}

POINTER_WRAPPERS = {"unique_ptr", "shared_ptr", "optional", "LargePagePtr", "AlignedPtr"}
SEQUENCE_CONTAINERS = {
    "vector", "array", "deque", "list", "span", "set", "unordered_set", "initializer_list",
    "ValueList", "DynStats",
}
MAP_CONTAINERS = {"map", "unordered_map", "multimap"}
STD_TYPES = POINTER_WRAPPERS | SEQUENCE_CONTAINERS | MAP_CONTAINERS | {
    "string", "string_view", "wstring", "wstring_view", "pair", "tuple", "variant",
    "function", "atomic", "atomic_bool", "atomic_int", "mutex", "recursive_mutex",
    "condition_variable", "thread", "unique_lock", "lock_guard", "scoped_lock",
    "ifstream", "ofstream", "fstream", "istream", "ostream", "iostream",
    "istringstream", "ostringstream", "stringstream", "streambuf", "path",
    "filesystem", "bitset", "queue", "stack", "priority_queue", "future", "promise",
    "duration", "time_point", "once_flag", "monostate", "nullptr_t", "byte",
    "size_t", "ptrdiff_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "int8_t", "int16_t", "int32_t", "int64_t", "uintptr_t", "intptr_t",
    "directory_iterator", "directory_entry", "error_code", "filebuf",
    "milliseconds", "microseconds", "nanoseconds", "seconds", "minutes", "hours",
    "basic_streambuf", "runtime_error", "exception", "true_type", "false_type",
}

USING_DECL_RE = re.compile(r"\busing\s+([A-Za-z_]\w*)\s*=\s*([^;]+);")
ENUM_RE = re.compile(r"\benum\s+(?:class\s+|struct\s+)?([A-Za-z_]\w*)")
TEMPLATE_PARAM_RE = re.compile(r"\b(?:typename|class)\s+(?:\.\.\.\s*)?([A-Za-z_]\w*)")
LAMBDA_RE = re.compile(
    r"\[[^\[\]\n]*\]\s*(?:\([^)]*\))?\s*(?:mutable\s*|constexpr\s*)?(?:->[^{;]+)?\{"
)
GENERIC_LAMBDA_RE = re.compile(r"\[[^\[\]]*\]\s*\(\s*(?:const\s+)?auto\s*&{0,2}\s*([A-Za-z_]\w*)\s*\)")


@dataclass(frozen=True)
class TypeRef:
    name: str
    args: tuple["TypeRef", ...] = ()
    arrays: int = 0
    std: bool = False
    owner: str = ""


UNKNOWN = TypeRef("?")


def split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "<([{":
            depth += 1
        elif ch in ">)]}":
            depth -= 1
        elif ch == sep and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return [p.strip() for p in parts if p.strip()]


def parse_type(text: str) -> TypeRef | None:
    """Parse a type expression such as 'const std::vector<RootMove>&'."""
    text = text.strip()
    if not text:
        return None
    arrays = text.count("[")
    text = re.sub(r"\[[^\]]*\]", "", text)
    pos = 0
    # Skip leading qualifiers.
    while True:
        pos = skip_ws(text, pos)
        ident = read_identifier(text, pos)
        if not ident:
            return None
        if ident[0] in DECL_QUALIFIERS or ident[0] in FUNCTION_PREFIXES:
            pos = ident[1]
            if ident[0] == "alignas":
                j = skip_ws(text, pos)
                if j < len(text) and text[j] == "(":
                    end = match_pair(text, j, "(", ")")
                    pos = end if end != -1 else pos
            continue
        break
    parts = [ident[0]]
    pos = ident[1]
    args: tuple[TypeRef, ...] = ()
    while True:
        j = skip_ws(text, pos)
        if j < len(text) and text[j] == "<":
            end = match_pair(text, j, "<", ">")
            if end == -1:
                return None
            args = tuple(parse_type(a) or UNKNOWN for a in split_top_level(text[j + 1 : end - 1]))
            pos = end
            j = skip_ws(text, pos)
        if text.startswith("::", j):
            nxt = read_identifier(text, skip_ws(text, j + 2))
            if not nxt:
                return None
            parts.append(nxt[0])
            pos = nxt[1]
            args = ()
            continue
        break
    rest = text[pos:]
    if re.sub(r"\b(const|volatile)\b|\.\.\.|[\s*&]", "", rest):
        return None
    return TypeRef(parts[-1], args, arrays, parts[0] == "std", parts[-2] if len(parts) > 1 else "")


@dataclass
class VarDecl:
    name: str
    type: TypeRef
    pos: int
    scope: tuple[str, ...]
    body: tuple[int, int] | None
    init: tuple[int, int] | None = None
    range_of: tuple[int, int] | None = None
    binding: tuple[int, int, int, int] | None = None
    choices: tuple[TypeRef, ...] = ()


class TypeIndex:
    def __init__(self, indexes: list["FileIndex"], class_names: set[str],
                 class_bases: dict[str, set[str]]):
        self.indexes = indexes
        self.classes = set(class_names)
        self.bases = class_bases
        self.enums: set[str] = set()
        self.aliases: dict[str, TypeRef] = {}
        self.template_params: set[str] = set()
        self.members: dict[str, dict[str, TypeRef]] = {}
        self.globals: dict[str, TypeRef] = {}
        self.returns: dict[tuple[str, str], TypeRef] = {}
        self.methods: dict[str, set[str]] = {}
        self.locals: dict[Path, dict[str, list[VarDecl]]] = {}
        self.overridden: set[tuple[str, str]] = set()
        self.auto_returns: dict[tuple[str, str], tuple["FileIndex", FunctionDecl]] = {}

        alias_texts: dict[str, list[str]] = {}
        self.scoped_aliases: dict[tuple[str, str], TypeRef] = {}
        self.container_bases: dict[str, TypeRef] = {}
        self.alias_params: dict[str, list[tuple[str, bool]]] = {}
        for index in indexes:
            s = index.stripped
            self.enums.update(ENUM_RE.findall(s))
            for m in CLASS_BASE_RE.finditer(s):
                for part in split_top_level(m.group(2)):
                    part = re.sub(r"\b(?:public|private|protected|virtual)\b", "", part)
                    base = parse_type(part)
                    if base is not None and base.name in SEQUENCE_CONTAINERS | MAP_CONTAINERS:
                        self.container_bases[m.group(1)] = base
            for m in USING_DECL_RE.finditer(s):
                alias_texts.setdefault(m.group(1), []).append(m.group(2))
                head = s[max(0, m.start() - 200) : m.start()]
                tm = re.search(r"\btemplate\s*<([^;{}]*)>\s*$", head)
                if tm:
                    params = []
                    for p in split_top_level(tm.group(1)):
                        ids = IDENT_RE.findall(p.split("=")[0])
                        if ids:
                            params.append((ids[-1], "..." in p))
                    self.alias_params[m.group(1)] = params
                scope = index.scope_at[m.start()]
                if scope and scope[-1] in self.classes:
                    self.scoped_aliases[(scope[-1], m.group(1))] = parse_type(m.group(2)) or UNKNOWN
            for m in re.finditer(r"\btemplate\s*<", s):
                end = match_pair(s, m.end() - 1, "<", ">")
                if end != -1:
                    self.template_params.update(TEMPLATE_PARAM_RE.findall(s[m.end() : end]))
        for name, texts in alias_texts.items():
            parsed = {parse_type(t) or UNKNOWN for t in texts}
            self.aliases[name] = parsed.pop() if len(parsed) == 1 else UNKNOWN
        self.template_params -= self.classes
        self.namespaces = {part for index in indexes for fn in index.functions for part in fn.scope}

        for index in indexes:
            for fn in index.functions:
                owner = fn.scope[-1] if fn.scope else ""
                if owner in self.classes:
                    self.methods.setdefault(owner, set()).add(fn.name)
                    trailer_end = fn.body_start
                    if trailer_end is None:
                        trailer_end = skip_balanced_until(index.stripped, fn.name_end, ";{")
                    if re.search(r"\boverride\b", index.stripped[fn.name_end : trailer_end]):
                        self.overridden.add((owner, fn.name))
                ret = self._return_type(index.stripped, fn)
                key = (owner if owner in self.classes else "", fn.name)
                if ret is not None and ret.name == "auto" and fn.body_start is not None:
                    self.auto_returns.setdefault(key, (index, fn))
                    continue
                if ret is not None:
                    prev = self.returns.get(key)
                    self.returns[key] = ret if prev is None or prev == ret else UNKNOWN

        self.deferred: list[tuple["FileIndex", VarDecl]] = []
        for index in indexes:
            self._collect_vars(index)
        for index, d in self.deferred:
            s = index.stripped
            j = skip_ws(s, d.init[0])
            if j < len(s) and s[j] == "[":
                t = self._lambda_result(index, d.init[0])
            else:
                t = self.resolve(self.expr_type(index, d.init[1]))
            if not self.is_known(t):
                continue
            if d.scope and d.scope[-1] in self.classes:
                self.members[d.scope[-1]][d.name] = t
            else:
                self.globals[d.name] = t
        for _ in range(3):
            if not self._bind_template_params():
                break
        self._bind_nontype_template_params()
        self._bind_visitor_lambdas()
        self.ranges: dict[Path, list[tuple[int, TypeRef]]] = {}

    def range_loops(self, index: "FileIndex") -> list[tuple[int, TypeRef]]:
        """Positions and container types of range-for loops, which call begin() and end()."""
        cached = self.ranges.get(index.path)
        if cached is not None:
            return cached
        s = index.stripped
        loops: list[tuple[int, TypeRef]] = []
        for m in re.finditer(r"\bfor\s*\(", s):
            o = m.end() - 1
            close = match_pair(s, o, "(", ")")
            if close == -1:
                continue
            parts = split_top_level(s[o + 1 : close - 1], ";")
            if not parts or len(parts) > 2 or "?" in parts[0]:
                continue
            colon = o + 1
            while True:
                colon = skip_balanced_until(s, colon, ":)")
                if colon >= close - 1 or not s.startswith("::", colon):
                    break
                colon += 2
            if colon >= close - 1:
                continue
            start = skip_ws(s, colon + 1)
            if start < close - 1 and s[start] == "{":
                continue
            loops.append((start, self.resolve(self.expr_type(index, close - 1))))
        self.ranges[index.path] = loops
        return loops

    def _variant_choices(self, t: TypeRef) -> tuple[TypeRef, ...]:
        t = self.resolve(t)
        if t.name != "variant":
            return ()
        choices = tuple(self.resolve(a) for a in t.args)
        choices = tuple(c for c in choices if c.name != "monostate")
        return choices if choices and all(self.is_known(c) for c in choices) else ()

    def _bind_visitor_lambdas(self) -> None:
        """Infer generic lambda parameters from the std::variant they visit."""
        wrappers: dict[tuple[str, str], tuple[int, tuple[TypeRef, ...]]] = {}
        for index in self.indexes:
            s = index.stripped
            if "std::visit" not in s:
                continue
            fns = [fn for fn in index.functions if fn.body_end is not None]
            for m in re.finditer(r"\bstd::visit\s*\(", s):
                close = match_pair(s, m.end() - 1, "(", ")")
                if close == -1:
                    continue
                args = split_top_level(s[m.end() : close - 1])
                if len(args) != 2:
                    continue
                choices = self._variant_choices(self.expr_type(index, close - 1))
                if not choices:
                    continue
                visitor_end = s.find(args[0], m.end()) + len(args[0])
                self._set_lambda_choices(index, m.end(), visitor_end, choices)
                for fn in fns:
                    if fn.body_start <= m.start() < fn.body_end and fn.scope and fn.scope[-1] in self.classes:
                        o = skip_ws(s, fn.name_end)
                        pc = match_pair(s, o, "(", ")") if o < len(s) and s[o] == "(" else -1
                        if pc == -1:
                            continue
                        for pi, p in enumerate(split_top_level(s[o + 1 : pc - 1])):
                            ids = IDENT_RE.findall(p)
                            if ids and re.search(rf"\b{ids[-1]}\s*\(\s*[A-Za-z_]", args[0]):
                                wrappers[(fn.scope[-1], fn.name)] = (pi, choices)
        for (owner, name), (pi, choices) in wrappers.items():
            for index in self.indexes:
                s = index.stripped
                for m in re.finditer(rf"\b{name}\s*\(", s):
                    if owner not in index.scope_at[m.start()]:
                        continue
                    close = match_pair(s, m.end() - 1, "(", ")")
                    if close == -1:
                        continue
                    args = split_top_level(s[m.end() : close - 1])
                    if pi < len(args):
                        off = s.find(args[pi], m.end())
                        self._set_lambda_choices(index, off, off + len(args[pi]), choices)

    def _set_lambda_choices(self, index: "FileIndex", a: int, b: int, choices: tuple[TypeRef, ...]) -> None:
        s = index.stripped
        m = GENERIC_LAMBDA_RE.search(s, a, b)
        if not m:
            return
        for d in self.locals[index.path].get(m.group(1), ()):
            if d.pos == m.end(1):
                d.choices = choices

    def _bind_nontype_template_params(self) -> None:
        """Infer `template<const auto& X>` parameters from explicit template arguments."""
        for index in self.indexes:
            s = index.stripped
            local = self.locals[index.path]
            for fn in index.functions:
                if fn.body_end is None or fn.name.startswith(("operator", "~")):
                    continue
                head = s[max(0, fn.name_start - 300) : fn.name_start]
                t_at = head.rfind("template")
                if t_at < 0:
                    continue
                t_open = head.find("<", t_at)
                if t_open < 0:
                    continue
                t_close = match_pair(head, t_open, "<", ">")
                if t_close == -1 or any(c in head[t_close:] for c in ";{}"):
                    continue
                tparams = split_top_level(head[t_open + 1 : t_close - 1])
                for ti, text in enumerate(tparams):
                    m = re.fullmatch(r"(?:const\s+)?auto\s*&{0,2}\s*([A-Za-z_]\w*)", text)
                    if not m:
                        continue
                    found: dict[str, TypeRef] = {}
                    for call in re.finditer(rf"\b{re.escape(fn.name)}\s*<", s):
                        if call.start() == fn.name_start:
                            continue
                        c = match_pair(s, call.end() - 1, "<", ">")
                        if c == -1:
                            continue
                        args = split_top_level(s[call.end() : c - 1])
                        if ti >= len(args):
                            continue
                        off = s.find(args[ti], call.end())
                        t = self.resolve(self.expr_type(index, off + len(args[ti])))
                        found[t.name if self.is_known(t) else "?"] = t
                    if len(found) == 1 and "?" not in found:
                        d = VarDecl(m.group(1), next(iter(found.values())), fn.name_end,
                                    fn.scope, (fn.name_end, fn.body_end))
                        local.setdefault(m.group(1), []).append(d)

    def _bind_template_params(self) -> bool:
        """Infer template-typed parameters from the arguments at their call sites."""
        changed = False
        declared = {(fn.scope, fn.name) for index in self.indexes for fn in index.functions}
        for index in self.indexes:
            s = index.stripped
            local = self.locals[index.path]
            for fn in index.functions:
                if fn.body_end is None or fn.name.startswith(("operator", "~")):
                    continue
                o = skip_ws(s, fn.name_end)
                if o >= len(s) or s[o] != "(":
                    continue
                close = match_pair(s, o, "(", ")")
                params = split_top_level(s[o + 1 : close - 1])
                pending: list[tuple[int, VarDecl]] = []
                for pi, text in enumerate(params):
                    idents = IDENT_RE.findall(text.split("=")[0])
                    if not idents:
                        continue
                    for d in local.get(idents[-1], ()):
                        if o < d.pos <= close and d.type.name in self.template_params:
                            pending.append((pi, d))
                if not pending:
                    continue
                calls = []
                is_method = bool(fn.scope) and fn.scope[-1] in self.classes
                call_re = re.compile(rf"\b{re.escape(fn.name)}\s*(?:<[^;(){{}}]*>)?\s*\(")
                for other in self.indexes:
                    os_ = other.stripped
                    if fn.name not in os_:
                        continue
                    for m in call_re.finditer(os_):
                        if other is index and m.start() == fn.name_start:
                            continue
                        if member_access_before(os_, m.start()):
                            if not is_method:
                                continue
                            recv = self.resolve(self.receiver(other, m.start())[0])
                            if self.is_known(recv) and self.method_owner(recv.name, fn.name) != fn.scope[-1]:
                                continue
                        elif is_method:
                            scope = other.scope_at[m.start()]
                            if fn.scope[-1] not in scope:
                                continue
                        else:
                            scope = other.scope_at[m.start()]
                            q = read_qualifier_chain_before(os_, m.start())
                            if q:
                                if not qualifier_matches_scope(fn.scope, q):
                                    continue
                            elif any(self.method_owner(c, fn.name) for c in scope if c in self.classes):
                                continue
                            elif not unqualified_matches(
                                fn, scope, declared, other.using_namespaces, self.bases
                            ):
                                continue
                        c = match_pair(os_, m.end() - 1, "(", ")")
                        if c != -1:
                            calls.append((other, m.end(), c - 1))
                for pi, d in pending:
                    found: dict[str, TypeRef] = {}
                    for other, a, b in calls:
                        os_ = other.stripped
                        args = split_top_level(os_[a:b])
                        if pi >= len(args):
                            continue
                        off = os_.find(args[pi], a)
                        if off < 0:
                            continue
                        t = self.resolve(self.expr_type(other, off + len(args[pi])))
                        if not self.is_known(t):
                            found["?"] = UNKNOWN
                            break
                        prev = found.get(t.name)
                        if prev is not None and prev != t:
                            t = TypeRef(t.name, (), t.arrays, t.std)
                        found[t.name] = t
                    if len(found) == 1 and "?" not in found:
                        d.type = next(iter(found.values()))
                        d.choices = ()
                        changed = True
                    elif found and "?" not in found:
                        d.choices = tuple(found.values())
        return changed

    # -- type helpers -------------------------------------------------------

    def resolve(self, t: TypeRef | None, depth: int = 0) -> TypeRef:
        if t is None or depth > 8:
            return UNKNOWN
        if t.name in POINTER_WRAPPERS and t.name in {"LargePagePtr", "AlignedPtr"}:
            return t
        if not t.std and t.name in self.aliases and t.name not in self.classes:
            target = self.aliases[t.name]
            if t.owner:
                owner = self.resolve(TypeRef(t.owner), depth + 1).name
                target = self.scoped_aliases.get((owner, t.name), target)
            if target == UNKNOWN:
                return UNKNOWN
            if t.args and target.args:
                # Template alias such as Stats<...> = MultiArray<...>.
                params = self.alias_params.get(t.name, [])
                subst = {p: t.args[i] for i, (p, pack) in enumerate(params) if not pack and i < len(t.args)}
                packs = {p: t.args[i:] for i, (p, pack) in enumerate(params) if pack}
                new_args: list[TypeRef] = []
                for a in target.args:
                    if a.name in packs:
                        new_args.extend(packs[a.name])
                    elif a.name in subst:
                        new_args.append(subst[a.name])
                    else:
                        new_args.append(a)
                target = TypeRef(target.name, tuple(new_args), target.arrays, target.std, target.owner)
            if t.owner and not target.owner and not target.std:
                target = TypeRef(target.name, target.args, target.arrays, target.std, t.owner)
            resolved = self.resolve(target, depth + 1)
            return TypeRef(resolved.name, resolved.args, resolved.arrays + t.arrays, resolved.std)
        return t

    def is_known(self, t: TypeRef) -> bool:
        if t == UNKNOWN or t.name == "auto":
            return False
        if t.name in self.classes:
            return True
        if t.std:
            return t.name in STD_TYPES
        return t.name in PRIMITIVE_TYPES or t.name in self.enums or t.name in POINTER_WRAPPERS

    def element(self, t: TypeRef) -> TypeRef:
        t = self.resolve(t)
        if t.arrays:
            return TypeRef(t.name, t.args, t.arrays - 1, t.std)
        if t.name in self.container_bases:
            return self.element(self.container_bases[t.name])
        if t.name in SEQUENCE_CONTAINERS and t.args:
            return self.resolve(t.args[0])
        if t.name in MAP_CONTAINERS and len(t.args) >= 2:
            return self.resolve(t.args[1])
        if t.name in POINTER_WRAPPERS and t.args:
            return self.resolve(t.args[0])
        if t.name == "MultiArray":
            if len(t.args) > 2:
                return TypeRef("MultiArray", (t.args[0], *t.args[2:]))
            return self.resolve(t.args[0]) if t.args else UNKNOWN
        if t.name in self.classes:
            owner = self.method_owner(t.name, "operator[]")
            if owner is not None:
                ret = self.return_of(owner, "operator[]")
                if ret.name in self.template_params and t.args:
                    return self.resolve(t.args[0])
                if self.is_known(ret):
                    return ret
                return UNKNOWN
            # Pointer arithmetic or a raw pointer to a class instance.
            return t
        return UNKNOWN

    def pointee(self, t: TypeRef) -> TypeRef:
        t = self.resolve(t)
        if t.name in POINTER_WRAPPERS and t.args:
            return self.resolve(t.args[0])
        if t.name in self.classes and (t.name, "operator->") in self.returns and t.args:
            return self.resolve(t.args[0])
        return t

    def hierarchy(self, cls: str) -> list[str]:
        out: list[str] = []
        stack = [cls]
        while stack:
            c = stack.pop(0)
            if c in out:
                continue
            out.append(c)
            for b in self.bases.get(c, ()):
                rb = self.resolve(TypeRef(b)).name
                stack.append(rb if rb != "?" else b)
        return out

    def method_owner(self, cls: str, name: str) -> str | None:
        for c in self.hierarchy(cls):
            if name in self.methods.get(c, ()):
                return c
        return None

    def member_type(self, cls: str, name: str) -> TypeRef | None:
        for c in self.hierarchy(cls):
            t = self.members.get(c, {}).get(name)
            if t is not None:
                return t
        return None

    def return_of(self, owner: str, name: str) -> TypeRef:
        if owner:
            o = self.method_owner(owner, name)
            if o is None:
                return UNKNOWN
            key = (o, name)
        else:
            key = ("", name)
        if key not in self.returns and key in self.auto_returns:
            index, fn = self.auto_returns.pop(key)
            body = index.stripped[fn.body_start : fn.body_end]
            m = re.search(r"\breturn\b", body)
            if m:
                end = skip_balanced_until(index.stripped, fn.body_start + m.end(), ";")
                self.returns[key] = self.expr_type(index, end)
        return self.resolve(self.returns.get(key))

    def _return_type(self, s: str, fn: FunctionDecl) -> TypeRef | None:
        start = qualifier_start(s, fn.name_start)
        j = start
        depth = 0
        while j > 0:
            ch = s[j - 1]
            if ch == ">":
                depth += 1
            elif ch == "<":
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and ch in ";{}()=,]":
                break
            elif depth == 0 and ch == ":" and s[j - 2 : j] != "::" and s[j - 1 : j + 1] != "::":
                break
            elif depth == 0 and ch == "\n" and s[j:start].strip() and j < start - 200:
                break
            j -= 1
        text = s[j:start].strip()
        text = re.sub(r"^\s*#.*$", "", text, flags=re.M).strip()
        if not text:
            return None
        return parse_type(text)

    # -- declarations -------------------------------------------------------

    def _type_start_ok(self, name: str, std: bool) -> bool:
        if std:
            return name in STD_TYPES
        return (
            name in self.classes or name in self.aliases or name in self.enums
            or name in PRIMITIVE_TYPES or name in self.template_params or name == "auto"
        )

    def _collect_vars(self, index: "FileIndex") -> None:
        s = index.stripped
        n = len(s)
        bodies = sorted(
            (fn.name_end, fn.body_end) for fn in index.functions
            if fn.body_end is not None
        )
        starts = [b[0] for b in bodies]
        lambdas: list[tuple[int, int]] = []
        for lm in LAMBDA_RE.finditer(s):
            close = match_pair(s, lm.end() - 1, "{", "}")
            if close == -1:
                continue
            if self._body_at(starts, bodies, lm.start()) is None:
                bodies.append((lm.start(), close))
            else:
                lambdas.append((lm.start(), close))
        bodies.sort()
        local: dict[str, list[VarDecl]] = {}
        self.locals[index.path] = local
        body_starts = [b[0] for b in bodies]
        imported_std = set(re.findall(r"\busing\s+std::([A-Za-z_]\w*)\s*;", s))

        for m in IDENT_RE.finditer(s):
            i = m.start()
            word = m.group(0)
            std = False
            prev = previous_non_ws_index(s, i)
            if prev >= 1 and s[prev - 1 : prev + 1] == "::":
                continue
            # Read a qualified type name.
            parts = [word]
            pos = m.end()
            while True:
                j = skip_ws(s, pos)
                if s.startswith("::", j):
                    nxt = read_identifier(s, skip_ws(s, j + 2))
                    if not nxt:
                        break
                    parts.append(nxt[0])
                    pos = nxt[1]
                    continue
                break
            std = parts[0] == "std" or (len(parts) == 1 and parts[0] in imported_std)
            tname = parts[-1]
            if not self._type_start_ok(tname, std):
                continue
            if prev >= 0 and (s[prev] == "." or s[prev - 1 : prev + 1] == "->"):
                continue
            pident = read_identifier_ending_at(s, prev) if prev >= 0 else None
            if pident and pident[0] in {"class", "struct", "enum", "union", "namespace", "using",
                                        "return", "new", "typename", "operator", "friend"}:
                if pident[0] != "typename":
                    continue
            j = skip_ws(s, pos)
            if j < n and s[j] == "<":
                end = match_pair(s, j, "<", ">")
                if end == -1 or end - j > 300:
                    continue
                pos = end
            t = parse_type(s[i:pos])
            if t is None:
                continue
            if std and not t.std:
                t = TypeRef(t.name, t.args, t.arrays, True)
            elif not t.owner and t.name in self.aliases and i < len(index.scope_at):
                enclosing = index.scope_at[i]
                if enclosing and (enclosing[-1], t.name) in self.scoped_aliases:
                    t = TypeRef(t.name, t.args, t.arrays, t.std, enclosing[-1])
            # Pointers, references, trailing const.
            k = pos
            while True:
                k2 = skip_ws(s, k)
                if k2 < n and s[k2] in "*&":
                    k = k2 + 1
                    continue
                if is_keyword_at(s, k2, "const"):
                    k = k2 + 5
                    continue
                break
            k2 = skip_ws(s, k)
            if k2 < n and s[k2] == "(":
                # Reference to an array, such as T* const (&out)[N].
                am = re.match(r"\(\s*[&*]\s*([A-Za-z_]\w*)\s*\)\s*\[", s[k2 : k2 + 80])
                if am:
                    body = self._body_at(body_starts, bodies, i)
                    scope = index.scope_at[i] if i < len(index.scope_at) else ()
                    self._add_decl(index, local, am.group(1), k2 + am.end() - 1, t, scope, body)
                    continue
            if k2 == pos:
                continue
            ident = read_identifier(s, k2)
            if not ident:
                continue
            vname, vend = ident
            if (vname in NON_FUNCTION_KEYWORDS or vname in FUNCTION_PREFIXES
                    or vname in DECL_QUALIFIERS or vname == "operator"):
                continue
            after = skip_ws(s, vend)
            if after >= n:
                continue
            nxt = s[after]
            if nxt == "(":
                # Constructor-style local variable, e.g. MovePicker mp(pos, ...).
                if tname not in self.classes and not std:
                    continue
                if self._body_at(body_starts, bodies, i) is None:
                    continue
            elif nxt not in "=;,):[{":
                continue
            if nxt == ":" and s.startswith("::", after):
                continue

            body = self._body_at(body_starts, bodies, i)
            if body is not None:
                for la, lb in lambdas:
                    if la <= i < lb and lb - la < body[1] - body[0]:
                        body = (la, lb)
            scope = index.scope_at[i] if i < len(index.scope_at) else ()
            self._add_decl(index, local, vname, vend, t, scope, body)

        for bm in re.finditer(r"\bauto\s*&{0,2}\s*\[([^\]]+)\]\s*([:=])\s*", s):
            body = self._body_at(body_starts, bodies, bm.start())
            if body is None:
                continue
            names = [x.strip() for x in bm.group(1).split(",")]
            ranged = bm.group(2) == ":"
            end = skip_balanced_until(s, bm.end(), ")" if ranged else ";")
            scope = index.scope_at[bm.start()]
            for bi, bname in enumerate(names):
                d = VarDecl(bname, TypeRef("auto"), bm.end(), scope, body)
                d.binding = (1 if ranged else 0, end, bi, len(names))
                local.setdefault(bname, []).append(d)

    @staticmethod
    def _body_at(starts: list[int], bodies: list[tuple[int, int]], pos: int) -> tuple[int, int] | None:
        k = bisect.bisect_right(starts, pos) - 1
        while k >= 0:
            a, b = bodies[k]
            if a <= pos < b:
                return bodies[k]
            if b <= pos:
                return None
            k -= 1
        return None

    def _add_decl(self, index, local, vname, vend, t, scope, body) -> None:
        s = index.stripped
        n = len(s)
        while True:
            after = skip_ws(s, vend)
            arrays = 0
            while after < n and s[after] == "[":
                end = match_pair(s, after, "[", "]")
                if end == -1:
                    break
                arrays += 1
                after = skip_ws(s, end)
            vt = TypeRef(t.name, t.args, t.arrays + arrays, t.std, t.owner)
            decl = VarDecl(vname, vt, vend, scope, body)
            if after < n and s[after] == "=" and not s.startswith("==", after):
                end = skip_balanced_until(s, after + 1, ";,)")
                decl.init = (after + 1, end)
            elif after < n and s[after] == ":" and not s.startswith("::", after):
                end = skip_balanced_until(s, after + 1, ")")
                decl.range_of = (after + 1, end)
            if vt.name == "auto" and decl.init and body is None:
                self.deferred.append((index, decl))
            if body is not None:
                local.setdefault(vname, []).append(decl)
            elif scope and scope[-1] in self.classes:
                table = self.members.setdefault(scope[-1], {})
                prev = table.get(vname)
                table[vname] = vt if prev is None or prev == vt else UNKNOWN
            else:
                prev = self.globals.get(vname)
                self.globals[vname] = vt if prev is None or prev == vt else UNKNOWN

            # Further declarators: T a, b[2], *c;
            if after < n and s[after] == "=":
                after = skip_balanced_until(s, after + 1, ";,)")
            if after < n and s[after] == ",":
                k = skip_ws(s, after + 1)
                while k < n and s[k] in "*&":
                    k = skip_ws(s, k + 1)
                ident = read_identifier(s, k)
                if ident:
                    follow = skip_ws(s, ident[1])
                    if follow < n and s[follow] in "=;,[" and not self._in_params(s, k):
                        vname, vend = ident
                        continue
            break

    def _lambda_result(self, index: "FileIndex", pos: int, depth: int = 0) -> TypeRef:
        """Type returned by an immediately invoked lambda initializer."""
        s = index.stripped
        j = skip_ws(s, pos)
        if j >= len(s) or s[j] != "[":
            return UNKNOWN
        o = s.find("{", j)
        close = match_pair(s, o, "{", "}") if o != -1 else -1
        if close == -1:
            return UNKNOWN
        after = skip_ws(s, close)
        if after >= len(s) or s[after] != "(":
            return UNKNOWN
        header = s[j:o]
        arrow = header.find("->")
        if arrow >= 0:
            return self.resolve(parse_type(header[arrow + 2 :]))
        returns = list(re.finditer(r"\breturn\b", s[o:close]))
        if not returns:
            return UNKNOWN
        end = skip_balanced_until(s, o + returns[-1].end(), ";")
        return self.resolve(self.expr_type(index, end, depth + 1))

    @staticmethod
    def _in_params(s: str, pos: int) -> bool:
        depth = 0
        j = pos - 1
        while j >= 0:
            ch = s[j]
            if ch == ")":
                depth += 1
            elif ch == "(":
                if depth == 0:
                    return True
                depth -= 1
            elif ch in ";{}" and depth == 0:
                return False
            j -= 1
        return False

    # -- lookup -------------------------------------------------------------

    def local_decl(self, index: "FileIndex", name: str, pos: int) -> VarDecl | None:
        best = None
        for d in self.locals.get(index.path, {}).get(name, ()):
            if d.pos <= pos and d.body and d.body[0] <= pos < d.body[1]:
                if best is None or d.pos > best.pos:
                    best = d
        return best

    def lookup(self, index: "FileIndex", name: str, pos: int, depth: int = 0) -> TypeRef:
        if depth > 20:
            return UNKNOWN
        scope = index.scope_at[pos] if pos < len(index.scope_at) else ()
        if name == "this":
            for c in reversed(scope):
                if c in self.classes:
                    return TypeRef(c)
            return UNKNOWN
        best = self.local_decl(index, name, pos)
        if best is not None:
            t = best.type
            if t.name == "auto":
                if best.binding:
                    ranged, end, bi, count = best.binding
                    r = self.resolve(self.expr_type(index, end, depth + 1))
                    if ranged:
                        if r.name in MAP_CONTAINERS and count == 2 and len(r.args) >= 2:
                            return self.resolve(r.args[bi])
                        r = self.element(r)
                    if r.name in {"tuple", "pair"} and len(r.args) == count:
                        return self.resolve(r.args[bi])
                    return UNKNOWN
                if best.init:
                    j = skip_ws(index.stripped, best.init[0])
                    if j < len(index.stripped) and index.stripped[j] == "[":
                        return self._lambda_result(index, j, depth)
                    return self.expr_type(index, best.init[1], depth + 1)
                if best.range_of:
                    r = self.expr_type(index, best.range_of[1], depth + 1)
                    r = self.resolve(r)
                    if r.name in MAP_CONTAINERS:
                        return UNKNOWN
                    if r.name == "MultiArray":
                        return self.element(r)
                    if (r.name in self.classes and r.name not in SEQUENCE_CONTAINERS
                            and r.name not in self.container_bases and not r.arrays):
                        begin = self.return_of(r.name, "begin")
                        if self.is_known(begin):
                            return begin
                        return UNKNOWN
                    return self.element(r)
                return UNKNOWN
            return self.resolve(t)
        for c in reversed(scope):
            if c in self.classes:
                t = self.member_type(c, name)
                if t is not None:
                    return self.resolve(t)
        g = self.globals.get(name)
        if g is not None:
            return self.resolve(g)
        return UNKNOWN

    def has_local(self, index: "FileIndex", name: str, pos: int) -> bool:
        for d in self.locals.get(index.path, {}).get(name, ()):
            if d.pos <= pos and d.body and d.body[0] <= pos < d.body[1]:
                return True
        scope = index.scope_at[pos] if pos < len(index.scope_at) else ()
        return any(c in self.classes and self.member_type(c, name) is not None for c in scope)

    def expr_type(self, index: "FileIndex", end: int, depth: int = 0) -> TypeRef:
        t, _ = self._expr(index, end, depth)
        return t

    def _expr(self, index: "FileIndex", end: int, depth: int) -> tuple[TypeRef, int]:
        """Return the type of the postfix expression ending at `end` and its start."""
        s = index.stripped
        if depth > 20:
            return UNKNOWN, end
        k = previous_non_ws_index(s, end)
        if k < 0:
            return UNKNOWN, 0
        ch = s[k]
        if ch == "}":
            o = self._back_pair(s, k, "{", "}")
            before = previous_non_ws_index(s, o) if o > 0 else -1
            if before < 0:
                return UNKNOWN, k
            targs: tuple[TypeRef, ...] = ()
            if s[before] == ">":
                lt = skip_template_args_backward(s, before + 1)
                if lt == before + 1:
                    return UNKNOWN, k
                targs = tuple(parse_type(a) or UNKNOWN for a in split_top_level(s[lt + 1 : before]))
                before = previous_non_ws_index(s, lt)
            ident = read_identifier_ending_at(s, before) if before >= 0 else None
            if not ident:
                return UNKNOWN, k
            q = read_qualifier_chain_before(s, ident[1])
            t = self.resolve(TypeRef(ident[0], targs, 0, bool(q) and q[0] == "std", q[-1] if q else ""))
            return (t if self.is_known(t) else UNKNOWN), qualifier_start(s, ident[1])
        if ch == "]":
            o = self._back_pair(s, k, "[", "]")
            if o < 0:
                return UNKNOWN, k
            base, start = self._expr(index, o, depth + 1)
            return self.element(base), start
        if ch == ")":
            o = self._back_pair(s, k, "(", ")")
            if o < 0:
                return UNKNOWN, k
            before = previous_non_ws_index(s, o)
            if before < 0:
                return UNKNOWN, o
            targs_end = None
            if s[before] == ">" and s[before - 1 : before + 1] != "->":
                lt = skip_template_args_backward(s, before + 1)
                if lt != before + 1:
                    targs_end = before
                    before = previous_non_ws_index(s, lt)
            ident = read_identifier_ending_at(s, before)
            if not ident or ident[0] in NON_FUNCTION_KEYWORDS and ident[0] not in {
                "static_cast", "reinterpret_cast", "const_cast", "dynamic_cast"
            }:
                # Parenthesized expression such as (*p) or (ss - 1).
                inner = s[o + 1 : k].strip()
                if inner.startswith("*"):
                    return self.pointee(self.expr_type(index, k, depth + 1)), o
                m = re.match(r"([A-Za-z_]\w*)\s*[-+]", inner)
                if m:
                    return self.lookup(index, m.group(1), o, depth + 1), o
                if re.fullmatch(r"[\w.\->]+", inner):
                    return self.expr_type(index, k, depth + 1), o
                qmark = skip_balanced_until(s, o + 1, "?)")
                if qmark < k and s[qmark] == "?":
                    colon = skip_balanced_until(s, qmark + 1, ":)")
                    if colon < k and s[colon] == ":":
                        left = self.resolve(self.expr_type(index, colon, depth + 1))
                        right = self.resolve(self.expr_type(index, k, depth + 1))
                        if left.name == right.name:
                            return left, o
                return UNKNOWN, o
            fname, fstart = ident
            targs: tuple[TypeRef, ...] = ()
            if targs_end is not None:
                lt = skip_template_args_backward(s, targs_end + 1)
                targs = tuple(parse_type(a) or UNKNOWN for a in split_top_level(s[lt + 1 : targs_end]))
            if fname in {"static_cast", "reinterpret_cast", "const_cast", "dynamic_cast"} and targs:
                return self.resolve(targs[0]), fstart
            if fname in {"make_unique", "make_shared"} and targs:
                wrapper = "unique_ptr" if fname == "make_unique" else "shared_ptr"
                return TypeRef(wrapper, targs[:1], 0, True), fstart
            if fname == "make_unique_large_page" and targs:
                return TypeRef("LargePagePtr", targs[:1]), fstart
            if fname == "make_unique_aligned" and targs:
                return TypeRef("AlignedPtr", targs[:1]), fstart
            if fname in {"move", "as_const", "forward"} and (
                read_qualifier_chain_before(s, fstart) == ("std",)
            ):
                return self.expr_type(index, k, depth + 1), qualifier_start(s, fstart)
            if fname in self.classes or fname in self.aliases:
                return self.resolve(TypeRef(fname, targs)), qualifier_start(s, fstart)
            q = read_qualifier_chain_before(s, fstart)
            if q:
                owner = self.resolve(TypeRef(q[-1])).name
                if owner in self.classes:
                    return self.return_of(owner, fname), qualifier_start(s, fstart)
                if q[0] == "std":
                    if fname in STD_TYPES:
                        return TypeRef(fname, targs, 0, True), qualifier_start(s, fstart)
                    if fname == "duration_cast" and targs:
                        return self.resolve(targs[0]), qualifier_start(s, fstart)
                    if q[-1].endswith("_clock") and fname == "now":
                        return TypeRef("time_point", (), 0, True), qualifier_start(s, fstart)
                    return UNKNOWN, qualifier_start(s, fstart)
                return self.return_of("", fname), qualifier_start(s, fstart)
            recv, op, rstart = self.receiver(index, fstart, depth)
            if op:
                recv = self.resolve(recv)
                if recv.name in POINTER_WRAPPERS and fname == "get" and recv.args:
                    return self.resolve(recv.args[0]), rstart
                if recv.std and recv.name == "time_point" and fname == "time_since_epoch":
                    return TypeRef("duration", (), 0, True), rstart
                if recv.std and recv.name in {"string", "string_view", "path"} and fname in {
                    "substr", "parent_path", "filename", "stem", "extension", "replace",
                    "append", "insert", "erase", "assign",
                }:
                    return recv, rstart
                container = self.container_bases.get(recv.name, recv)
                if container.name in SEQUENCE_CONTAINERS | MAP_CONTAINERS and fname in {
                    "front", "back", "at", "value", "begin", "end", "data", "cbegin", "cend"
                }:
                    return self.element(container), rstart
                if recv.name in self.classes:
                    return self.return_of(recv.name, fname), rstart
                return UNKNOWN, rstart
            scope = index.scope_at[fstart] if fstart < len(index.scope_at) else ()
            for c in reversed(scope):
                if c in self.classes and self.method_owner(c, fname):
                    return self.return_of(c, fname), fstart
            return self.return_of("", fname), fstart
        ident = read_identifier_ending_at(s, k)
        if not ident:
            return UNKNOWN, k
        name, start = ident
        q = read_qualifier_chain_before(s, start)
        if q:
            owner = self.resolve(TypeRef(q[-1])).name
            if owner in self.classes:
                return self.resolve(self.member_type(owner, name)), qualifier_start(s, start)
            return self.resolve(self.globals.get(name)), qualifier_start(s, start)
        recv, op, rstart = self.receiver(index, start, depth)
        if op:
            recv = self.resolve(recv)
            if recv.name in self.classes:
                return self.resolve(self.member_type(recv.name, name)), rstart
            if recv.name == "pair" and len(recv.args) == 2 and name in {"first", "second"}:
                return self.resolve(recv.args[0 if name == "first" else 1]), rstart
            return UNKNOWN, rstart
        prev = previous_non_ws_index(s, start)
        if prev >= 0 and s[prev] == "*" and self._unary(s, prev):
            return self.pointee(self.lookup(index, name, start, depth + 1)), prev
        return self.lookup(index, name, start, depth + 1), start

    @staticmethod
    def _unary(s: str, op: int) -> bool:
        p = previous_non_ws_index(s, op)
        return p < 0 or s[p] in "=(,{[;:!&|?<>"

    def receiver(self, index: "FileIndex", name_start: int, depth: int = 0) -> tuple[TypeRef, str, int]:
        s = index.stripped
        k = previous_non_ws_index(s, name_start)
        if k < 0:
            return UNKNOWN, "", name_start
        if s[k] == "." and not self._numeric_dot(s, k):
            t, start = self._expr(index, k, depth + 1)
            return t, ".", start
        if k >= 1 and s[k - 1 : k + 1] == "->":
            t, start = self._expr(index, k - 1, depth + 1)
            return self.pointee(t), "->", start
        return UNKNOWN, "", name_start

    @staticmethod
    def _numeric_dot(s: str, dot: int) -> bool:
        j = dot - 1
        while j >= 0 and (s[j].isalnum() or s[j] == "_"):
            j -= 1
        return j < dot - 1 and s[j + 1].isdigit()

    @staticmethod
    def _back_pair(s: str, close: int, open_ch: str, close_ch: str) -> int:
        depth = 0
        j = close
        while j >= 0:
            if s[j] == close_ch:
                depth += 1
            elif s[j] == open_ch:
                depth -= 1
                if depth == 0:
                    return j
            j -= 1
        return -1

    def method_matches(self, fn: FunctionDecl, recv: TypeRef) -> bool | None:
        """Whether a member call on `recv` can reach `fn`. None if unknown."""
        recv = self.resolve(recv)
        if recv.arrays or not self.is_known(recv):
            return None
        owner = fn.scope[-1]
        if recv.name not in self.classes:
            return False
        target = self.method_owner(recv.name, fn.name)
        if target is None:
            # The receiver type may be wrong or the method may come from elsewhere.
            return False
        if target == owner:
            return True
        # A call through a base class can dispatch to an override.
        return (owner, fn.name) in self.overridden and derives_from(owner, recv.name, self.bases)


def is_function_use(index: FileIndex, start: int, end: int, types: TypeIndex | None) -> bool:
    """Accept calls and function-pointer uses, and reject same-named variables."""
    s = index.stripped
    j = skip_ws(s, end)
    if j >= len(s):
        return False
    if s[j] == "(":
        return True
    if s[j] == "<" and not s.startswith("<<", j) and not s.startswith("<=", j):
        close = match_pair(s, j, "<", ">")
        if close != -1 and close - j < 200:
            k = skip_ws(s, close)
            if k < len(s) and s[k] == "(":
                return True
    line_start = s.rfind("\n", 0, start) + 1
    if s[line_start:start].lstrip().startswith("#"):
        return True
    qstart = qualifier_start(s, start)
    if qstart != start:
        return s[j] in ",);}]"
    if member_access_before(s, start):
        return False
    prev = previous_non_ws_index(s, start)
    if prev < 0:
        return False
    name = s[start:end]
    if types is not None and types.has_local(index, name, start):
        return False
    if s[prev] == "&" and TypeIndex._unary(s, prev):
        return True
    return s[prev] in "(,=" and s[j] in ",)"


def decltype_receiver(index: FileIndex, start: int, types: TypeIndex) -> TypeRef | None:
    s = index.stripped
    k = previous_non_ws_index(s, start)
    if k < 1 or s[k - 1 : k + 1] != "::":
        return None
    close = previous_non_ws_index(s, k - 1)
    if close < 0 or s[close] != ")":
        return None
    o = TypeIndex._back_pair(s, close, "(", ")")
    ident = read_identifier_ending_at(s, previous_non_ws_index(s, o)) if o >= 0 else None
    if not ident or ident[0] != "decltype":
        return None
    return types.expr_type(index, close)


def reference_matches(
    fn: FunctionDecl,
    index: FileIndex,
    start: int,
    declared: set[tuple[tuple[str, ...], str]],
    types: TypeIndex | None = None,
) -> bool:
    s = index.stripped
    if types is not None:
        dt = decltype_receiver(index, start, types)
        if dt is not None:
            if not fn.is_method:
                return False
            hit = types.method_matches(fn, dt)
            return True if hit is None else hit

    qualifier = resolve_alias(read_qualifier_chain_before(s, start), index.aliases)
    if qualifier:
        if qualifier_matches_scope(fn.scope, qualifier):
            return True
        if types is not None and fn.is_method and fn.scope:
            owner = types.resolve(TypeRef(qualifier[-1])).name
            if owner in types.classes:
                return types.method_owner(owner, fn.name) == fn.scope[-1]
            if (
                len(qualifier) == 1
                and qualifier[0] in types.template_params
                and qualifier[0] not in types.namespaces
            ):
                # T::method() may name any class that declares this method.
                return True
        return False

    if member_access_before(s, start):
        if not fn.is_method:
            return False
        if types is None or not fn.scope:
            return True
        recv, op, rstart = types.receiver(index, start)
        hit = types.method_matches(fn, recv)
        if hit is None and op == ".":
            ident = read_identifier(s, rstart)
            if ident and ident[0] and not s[ident[1] : start].strip(" \t\n."):
                d = types.local_decl(index, ident[0], start)
                if d is not None and d.choices:
                    hits = [types.method_matches(fn, c) for c in d.choices]
                    return any(h is None or h for h in hits)
        return True if hit is None else hit

    call_scope = index.scope_at[start] if start < len(index.scope_at) else ()
    if types is not None and fn.is_method and fn.scope:
        for c in reversed(call_scope):
            if c in types.classes:
                owner = types.method_owner(c, fn.name)
                if owner is not None:
                    return owner == fn.scope[-1]
        return False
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
    types: TypeIndex | None = None,
) -> ReferenceReport:
    report = ReferenceReport(name=fn.qualified_name)
    pattern = reference_pattern(fn.name)
    special = fn.name.startswith("operator") or fn.name.startswith("~")

    for index in indexes:
        skip = declaration_spans_for(fn, index.functions)
        own_bodies = [
            (other.name_end, other.body_end)
            for other in index.functions
            if other.body_end is not None and (other.name_start, other.name_end) in skip
        ]
        for match in pattern.finditer(index.stripped):
            start, end = match.start(), match.end()
            if any(start >= a and end <= b for a, b in skip):
                continue
            if not special:
                # Recursive calls and calls between overloads do not make a function live.
                if any(a <= start < b for a, b in own_bodies):
                    continue
                if not is_function_use(index, start, end, types):
                    continue
            if not reference_matches(fn, index, start, declared, types):
                continue
            line = line_of(index.stripped, start)
            if show_file:
                report.lines.append(f"{format_path(index.path)}:{line}")
            else:
                report.lines.append(str(line))

        if types is not None and fn.is_method and fn.scope:
            for start in implicit_uses(fn, index, types):
                line = line_of(index.stripped, start)
                report.lines.append(f"{format_path(index.path)}:{line}" if show_file else str(line))

    return report


STD_CONTAINER_ACCESSORS = {"begin", "end", "cbegin", "cend", "rbegin", "rend", "size", "empty", "data"}


def implicit_uses(fn: FunctionDecl, index: FileIndex, types: TypeIndex) -> list[int]:
    """Find uses that do not name the method directly."""
    s = index.stripped
    uses: list[int] = []
    if fn.name in {"begin", "end"}:
        for pos, t in types.range_loops(index):
            if types.is_known(t) and types.method_matches(fn, t):
                uses.append(pos)
    if fn.name in STD_CONTAINER_ACCESSORS:
        for m in re.finditer(rf"\bstd::{fn.name}\s*\(", s):
            close = match_pair(s, m.end() - 1, "(", ")")
            if close != -1 and types.method_matches(fn, types.expr_type(index, close - 1)):
                uses.append(m.start())
    owner = fn.scope[-1]
    if (owner, fn.name) in types.overridden:
        bases = types.hierarchy(owner)[1:]
        if bases and not any(fn.name in types.methods.get(b, ()) for b in bases):
            # Overrides of library virtual methods are called by that library.
            uses.extend(other.name_start for other in index.functions
                        if other.name == fn.name and other.scope == fn.scope)
    return uses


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


def is_reportable(fn: FunctionDecl) -> bool:
    """Skip functions that are called implicitly or by the runtime."""
    if fn.name.startswith(("operator", "~")):
        return False
    if fn.is_method:
        return not (fn.scope and fn.scope[-1] == fn.name)
    return fn.name != "main"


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

    # Member types are often declared in other headers, so type inference reads all of src.
    indexed = {index.path for index in indexes}
    type_indexes = indexes + [index_file(path) for path in src_search_files() if path not in indexed]

    declared: set[tuple[tuple[str, ...], str]] = set()
    class_names: set[str] = set(decl_index.class_names)
    global_aliases: dict[str, tuple[str, ...]] = dict(decl_index.aliases)
    global_bases: dict[str, set[str]] = {
        name: set(bases) for name, bases in decl_index.class_bases.items()
    }
    for index in type_indexes:
        class_names.update(index.class_names)
        global_aliases.update(index.aliases)
        for name, bases in index.class_bases.items():
            global_bases.setdefault(name, set()).update(bases)
        for fn in index.functions:
            declared.add((fn.scope, fn.name))
    for index in type_indexes:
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

    types = TypeIndex(type_indexes, class_names, global_bases)
    reports = [
        find_references(
            fn, indexes if args.all else indexes[:1], declared, show_file=show_file, types=types
        )
        for fn in declared_fns
        if is_reportable(fn)
    ]
    reports.sort(key=lambda r: (r.count, r.name))

    print_reports(decl_path, search_label, reports, max_refs=args.max_refs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
