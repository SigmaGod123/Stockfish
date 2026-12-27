#!/usr/bin/env python3
"""Find lightly referenced functions declared in a Stockfish source file.

Reads a .h or .cpp from ./src, collects the functions declared or defined
there, then searches a second .cpp for identifier references. Functions
with fewer than 10 references are printed with their name, reference
count, and the line numbers of those references. The function's own
declaration or definition in the searched .cpp is not counted, so a
zero-reference name is a dead-function candidate in that file.

Usage:
    python3 scripts/find_dead_functions.py evaluate.h evaluate.cpp
    python3 scripts/find_dead_functions.py src/search.h src/search.cpp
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


@dataclass
class ReferenceReport:
    name: str
    lines: list[int] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.lines)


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

    # Constructor initializer list: Foo() : bar(1) {
    if source[i] == ":":
        j = skip_balanced_until(source, i + 1, ";{")
        if j < n and source[j] == "{":
            return True, j, True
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


def qualifier_start(source: str, name_start: int) -> int:
    """Walk back over Qualifier::Qualifier:: before a function name."""
    j = name_start
    while True:
        k = previous_non_ws_index(source, j)
        if k >= 1 and source[k - 1 : k + 1] == "::":
            ident = read_identifier_ending_at(source, previous_non_ws_index(source, k - 1))
            if not ident:
                return j
            j = ident[1]
            continue
        return j


def at_declaration_scope(scope_stack: list[str]) -> bool:
    return all(kind in {"file", "namespace", "class"} for kind in scope_stack)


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


def extract_functions(stripped: str) -> list[FunctionDecl]:
    """Collect function declarations/definitions from stripped C++ source."""
    functions: list[FunctionDecl] = []
    n = len(stripped)
    i = 0
    scope_stack = ["file"]
    pending_class = False
    pending_namespace = False
    brace_opens_scope: list[str] = []

    def open_brace() -> None:
        nonlocal pending_class, pending_namespace
        if pending_class:
            scope_stack.append("class")
            brace_opens_scope.append("class")
            pending_class = False
            pending_namespace = False
        elif pending_namespace:
            scope_stack.append("namespace")
            brace_opens_scope.append("namespace")
            pending_namespace = False
        else:
            kind = "function" if at_declaration_scope(scope_stack) else "block"
            scope_stack.append(kind)
            brace_opens_scope.append(kind)

    def close_brace() -> None:
        nonlocal pending_class, pending_namespace
        if brace_opens_scope:
            brace_opens_scope.pop()
            if len(scope_stack) > 1:
                scope_stack.pop()
        pending_class = False
        pending_namespace = False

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
                scope_stack.append("block")
                brace_opens_scope.append("block")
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
            pending_class = False
            pending_namespace = False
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
            pending_class = True
            i = end
            continue
        if name == "namespace":
            pending_namespace = True
            i = end
            continue
        if name == "enum":
            pending_class = False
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
                if ok and is_plausible_declaration(stripped, name_start, parsed_name):
                    functions.append(
                        FunctionDecl(
                            name=parsed_name,
                            line=line_of(stripped, name_start),
                            name_start=name_start,
                            name_end=after_name,
                        )
                    )
                    if opens_body:
                        open_brace()
                        i = trailer_end + 1
                    else:
                        i = trailer_end
                    continue

        i = end

    return functions


def unique_functions(functions: list[FunctionDecl]) -> list[FunctionDecl]:
    seen: set[str] = set()
    unique: list[FunctionDecl] = []
    for fn in functions:
        if fn.name in seen:
            continue
        seen.add(fn.name)
        unique.append(fn)
    return unique


def declaration_spans_in_search_file(
    search_functions: list[FunctionDecl],
) -> dict[str, list[tuple[int, int]]]:
    spans: dict[str, list[tuple[int, int]]] = {}
    for fn in search_functions:
        spans.setdefault(fn.name, []).append((fn.name_start, fn.name_end))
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
    stripped_cpp: str,
    function_names: list[str],
    skip_spans: dict[str, list[tuple[int, int]]],
) -> dict[str, ReferenceReport]:
    reports = {name: ReferenceReport(name=name) for name in function_names}

    for name in function_names:
        pattern = reference_pattern(name)
        skip = skip_spans.get(name, [])
        for match in pattern.finditer(stripped_cpp):
            start, end = match.start(), match.end()
            if any(start >= a and end <= b for a, b in skip):
                continue
            reports[name].lines.append(line_of(stripped_cpp, start))

    return reports


def format_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root()))
    except ValueError:
        return str(path)


def print_reports(
    decl_path: Path,
    cpp_path: Path,
    reports: list[ReferenceReport],
    *,
    max_refs: int,
) -> None:
    shown = [r for r in reports if r.count < max_refs]
    print(
        f"Functions declared in {format_path(decl_path)} "
        f"with fewer than {max_refs} references in {format_path(cpp_path)}"
    )
    print("Declaration/definition lines in the searched .cpp are not counted.")
    print()

    if not shown:
        print(f"No functions with fewer than {max_refs} references.")
        return

    name_width = max(len("function"), max(len(r.name) for r in shown))
    print(f"{'function':<{name_width}}  refs  lines")
    print(f"{'-' * name_width}  ----  -----")
    for report in shown:
        unique_lines = list(dict.fromkeys(report.lines))
        lines = ", ".join(str(n) for n in unique_lines) if unique_lines else "(none)"
        print(f"{report.name:<{name_width}}  {report.count:>4}  {lines}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract functions from a Stockfish .h/.cpp and print those with "
            f"fewer than {MAX_REFS_TO_PRINT} references in another .cpp."
        )
    )
    parser.add_argument(
        "decl_file",
        help="Declaration file (.h or .cpp), resolved against ./src if needed",
    )
    parser.add_argument(
        "cpp_file",
        help=".cpp file to search for references, resolved against ./src if needed",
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

    decl_path = resolve_src_path(args.decl_file, expect_cpp=False)
    cpp_path = resolve_src_path(args.cpp_file, expect_cpp=True)

    decl_src = decl_path.read_text(encoding="utf-8", errors="replace")
    cpp_src = cpp_path.read_text(encoding="utf-8", errors="replace")

    stripped_decl = strip_comments_and_strings(decl_src)
    stripped_cpp = strip_comments_and_strings(cpp_src)

    declared = unique_functions(extract_functions(stripped_decl))
    if not declared:
        print(f"No functions found in {format_path(decl_path)}", file=sys.stderr)
        return 1

    if args.list_functions:
        print(f"Functions extracted from {format_path(decl_path)}:")
        for fn in declared:
            print(f"  {fn.name}  (declared at line {fn.line})")
        print()

    search_decls = extract_functions(stripped_cpp)
    skip_spans = declaration_spans_in_search_file(search_decls)

    reports_by_name = find_references(
        stripped_cpp, [fn.name for fn in declared], skip_spans
    )
    reports = [reports_by_name[fn.name] for fn in declared]
    reports.sort(key=lambda r: (r.count, r.name))

    print_reports(decl_path, cpp_path, reports, max_refs=args.max_refs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
