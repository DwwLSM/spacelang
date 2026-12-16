"""Guardrail verifying Python 3.10+ syntax compatibility across spacelang/, tests/, tools/, and benchmarks/."""

from __future__ import annotations

import ast
import io
from pathlib import Path
import sys
import tokenize


REPO_ROOT = Path(__file__).resolve().parents[1]


def _iter_python_sources() -> list[Path]:
    files: list[Path] = []
    for root_name in ("spacelang", "tests", "tools", "benchmarks"):
        root = REPO_ROOT / root_name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            # Skip vendored/generated static copies under opt_sp/static/spacelang_pkg.
            if "spacelang_pkg" in path.parts:
                continue
            files.append(path)
    return files


def _find_pep701_violations(src: str) -> list[str]:
    """Detect Python 3.12+ PEP 701 f-string constructs that fail on Python 3.10/3.11.

    On Python 3.10/3.11, `ast.parse` already rejects these natively. On Python 3.12+,
    `ast.parse(..., feature_version=(3, 10))` does not reject PEP 701 tokenizer changes,
    so we inspect FSTRING_START..FSTRING_END tokens directly.
    """
    if sys.version_info < (3, 12):
        return []

    violations: list[str] = []
    # Each entry: [quote_delim, brace_depth]
    fstack: list[list[object]] = []

    tokens = tokenize.generate_tokens(io.StringIO(src).readline)
    for tok in tokens:
        ttype = tok.type
        tstr = tok.string
        line = tok.start[0]

        if ttype == tokenize.FSTRING_START:
            # Extract quote delimiter (`'`, `"`, `'''`, `"""`).
            quote_idx = 0
            while quote_idx < len(tstr) and tstr[quote_idx] not in ("'", '"'):
                quote_idx += 1
            delim = tstr[quote_idx:]
            if fstack:
                parent_delim = str(fstack[-1][0])
                if delim == parent_delim and len(delim) == 1:
                    violations.append(
                        f"line {line}: nested f-string reuses outer quote {delim!r} (PEP 701, fails on Python <3.12)"
                    )
            fstack.append([delim, 0])
            continue

        if ttype == tokenize.FSTRING_END:
            if fstack:
                fstack.pop()
            continue

        if not fstack:
            continue

        if ttype == tokenize.FSTRING_MIDDLE:
            # A backslash inside a *nested* f-string's literal text is still inside
            # the enclosing f-string's `{...}` expression (forbidden on Python <3.12).
            if len(fstack) > 1 and "\\" in tstr:
                violations.append(
                    f"line {line}: backslash inside nested f-string expression {tstr!r} (PEP 701, fails on Python <3.12)"
                )
            continue

        if ttype == tokenize.OP and tstr == "{":
            fstack[-1][1] = int(fstack[-1][1]) + 1
            continue
        if ttype == tokenize.OP and tstr == "}":
            fstack[-1][1] = max(0, int(fstack[-1][1]) - 1)
            continue

        # Inside an f-string `{...}` expression: Python 3.10/3.11 forbids any backslash
        # and forbids reusing the outer single-char quote delimiter.
        if int(fstack[-1][1]) > 0:
            if "\\" in tstr:
                violations.append(
                    f"line {line}: backslash inside f-string expression {tstr!r} (PEP 701, fails on Python <3.12)"
                )
            if ttype == tokenize.STRING:
                outer_delim = str(fstack[-1][0])
                # Single-char outer quote cannot appear inside inner string delimiter on <3.12.
                inner_q_idx = 0
                while inner_q_idx < len(tstr) and tstr[inner_q_idx] not in ("'", '"'):
                    inner_q_idx += 1
                inner_delim = tstr[inner_q_idx : inner_q_idx + 3]
                if inner_delim not in ("'''", '"""'):
                    inner_delim = tstr[inner_q_idx : inner_q_idx + 1]
                if len(outer_delim) == 1 and outer_delim == inner_delim:
                    violations.append(
                        f"line {line}: f-string expression reuses outer quote {outer_delim!r} in {tstr!r} (PEP 701)"
                    )

    return violations


def test_all_python_sources_compatible_with_python_310():
    failures: list[str] = []
    for path in _iter_python_sources():
        src = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            ast.parse(src, filename=rel, feature_version=(3, 10))
        except SyntaxError as exc:
            failures.append(f"{rel}:{exc.lineno}: Python 3.10 SyntaxError: {exc.msg}")
            continue
        for msg in _find_pep701_violations(src):
            failures.append(f"{rel}: {msg}")
    assert not failures, "Python 3.10/3.11 syntax compatibility violations:\n" + "\n".join(failures)


def test_pep701_detector_catches_backslash_and_same_quote():
    if sys.version_info < (3, 12):
        return
    # Exact pattern that broke Python 3.10/3.11 in codegen_cpp.py:1053:
    assert _find_pep701_violations(r'''x = f'{foo(f"bar(\"{c}\")")}' ''' + "\n")
    assert _find_pep701_violations(r'''x = f"{'\n'.join(a)}"''' + "\n")
    assert _find_pep701_violations('x = f"{d["k"]}"\n')
    assert not _find_pep701_violations("x = f\"{d['k']}\"\n")
    assert not _find_pep701_violations(r'''x = f"hello\n{d['k']}"''' + "\n")

