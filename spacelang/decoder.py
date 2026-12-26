from __future__ import annotations

import os

from .ir import Program
from .lexer import tokenize
from .parser import parse

try:
    from ._spacelang_cpp import (
        NativeFallbackError as _NativeFallbackError,
        decode_sp as _native_decode_sp,
    )
except ImportError:
    _native_decode_sp = None
    _NativeFallbackError = ()


def _native_disabled() -> bool:
    return os.environ.get("SPACELANG_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _decode_python(source: str) -> Program:
    return parse(tokenize(source))


def decode(source: str) -> Program:
    if _native_decode_sp is not None and not _native_disabled():
        try:
            return _native_decode_sp(source)
        except (_NativeFallbackError, UnicodeEncodeError):
            pass
    return _decode_python(source)


__all__ = ["decode"]
