from __future__ import annotations

import os

from .errors import LexError

try:
    from ._spacelang_std import tokenize_sp as _native_tokenize_sp  # type: ignore[attr-defined]
except ImportError:
    _native_tokenize_sp = None


def _native_disabled() -> bool:
    return os.environ.get("SPACELANG_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def tokenize(src: str) -> list[tuple[int, int]]:
    """Split a SpaceLang source into (value, line) tokens.

    Each newline terminates a token; CRLF is normalized to LF, and stray CR raises
    LexError with the offending line and byte offset.
    Uses the native C++20 `_spacelang_std.tokenize_sp` scanner when available and
    `SPACELANG_DISABLE_NATIVE` is not set, falling back cleanly to pure Python for
    Stage 0 parity and exact `LexError` diagnostics.
    """
    if src == "":
        return []

    if _native_tokenize_sp is not None and not _native_disabled():
        fast = _native_tokenize_sp(src)
        if fast is not None:
            return fast

    if "\r" in src:
        if "\r\n" in src:
            src = src.replace("\r\n", "\n")
        bad = src.find("\r")
        if bad != -1:
            line = src.count("\n", 0, bad) + 1
            raise LexError(line=line, ip=bad, msg="stray carriage return")

    tokens: list[tuple[int, int]] = []
    current = 0
    line = 1
    for idx, ch in enumerate(src):
        if ch == " ":
            current += 1
        elif ch == "\n":
            tokens.append((current, line))
            current = 0
            line += 1
        else:
            raise LexError(line=line, ip=idx, msg=f"invalid character: {ord(ch)!r}")
    if src.endswith("\n"):
        return tokens
    tokens.append((current, line))
    return tokens
