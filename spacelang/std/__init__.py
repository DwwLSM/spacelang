"""SpaceLang standard acceleration library (`spacelang.std`).

Backends:
- Native C++20 extension (`spacelang._spacelang_std`, backed by `csrc/std_kernels.hpp`)
  used automatically when installed and `SPACELANG_DISABLE_NATIVE` is not set.
- Pure-Python 1:1 semantic fallback (`spacelang.std._pyfallback`) for Pyodide
  `/studio` and Stage 0 (`SPACELANG_DISABLE_NATIVE=1`) verification.
"""

from __future__ import annotations

import os

from . import _pyfallback, hints


def _native_disabled() -> bool:
    return os.environ.get("SPACELANG_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


_impl = _pyfallback
USING_NATIVE = False

if not _native_disabled():
    try:
        from .. import _spacelang_std as _native  # type: ignore[attr-defined]
    except ImportError:
        _impl = _pyfallback
        USING_NATIVE = False
    else:
        _impl = _native
        USING_NATIVE = True

IntArray = _impl.IntArray
FloatArray = _impl.FloatArray
ByteBuffer = _impl.ByteBuffer
IntView = _impl.IntView
FloatView = _impl.FloatView
ByteView = _impl.ByteView
FastRng = _impl.FastRng

view = _impl.view
sum = _impl.sum  # noqa: A001
dot = _impl.dot
min = _impl.min  # noqa: A001
max = _impl.max  # noqa: A001
argmin = _impl.argmin
argmax = _impl.argmax
sort = _impl.sort
lower_bound = _impl.lower_bound
prefix_sum = _impl.prefix_sum
fill = _impl.fill

popcount = _impl.popcount
clz = _impl.clz
ctz = _impl.ctz
rotl64 = _impl.rotl64
rotr64 = _impl.rotr64
gcd = _impl.gcd
isqrt = _impl.isqrt
powmod = _impl.powmod
is_prime = _impl.is_prime

__all__ = [
    "USING_NATIVE",
    "hints",
    "IntArray",
    "FloatArray",
    "ByteBuffer",
    "IntView",
    "FloatView",
    "ByteView",
    "FastRng",
    "view",
    "sum",
    "dot",
    "min",
    "max",
    "argmin",
    "argmax",
    "sort",
    "lower_bound",
    "prefix_sum",
    "fill",
    "popcount",
    "clz",
    "ctz",
    "rotl64",
    "rotr64",
    "gcd",
    "isqrt",
    "powmod",
    "is_prime",
]
