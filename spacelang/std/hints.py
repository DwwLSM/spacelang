"""Explicit compiler-hint intrinsics for SpaceLang AOT and `@spacelang.jit`.

Usage rules:
1. Pure-Python transparency: every hint has zero side effects and matches normal
   Python semantics (`bool(cond)` / `range(n)`) when executed without AOT/JIT.
2. Rely on automatic compiler optimization by default: SpaceLang's AOT lowering
   and downstream C++20 `-O2`/`-O3` compilers already own BCE, inlining, and SIMD.
3. Opt-in only on proven hotspots: apply `likely`, `unlikely`, or `unroll` only
   after `fn.report()` or benchmarks confirm a real branch/loop bottleneck.
"""

from __future__ import annotations

from typing import Annotated, Any, TypeAlias, TypeVar

_T = TypeVar("_T")

unmut: TypeAlias = Annotated[_T, "unmut"]
mut: TypeAlias = Annotated[_T, "mut"]


def freeze(value: _T) -> _T:
    """Seal a locally constructed value into an immutable binding.

    At runtime in pure Python / Pyodide this is a zero-copy identity function.
    In SpaceLang's frontend and `@spacelang.jit` / AOT compiler, it transitions
    a binding to `unmut` and lowers away with zero IR or runtime overhead.
    """
    return value


def likely(cond: Any) -> bool:
    """Hint that `cond` is almost always True on the hot path."""
    return bool(cond)


def unlikely(cond: Any) -> bool:
    """Hint that `cond` is almost always False on the hot path."""
    return bool(cond)


def unroll(n: int) -> range:
    """Hint that a tiny fixed-count loop `for i in unroll(n):` should be unrolled."""
    return range(n)


__all__ = ["likely", "unlikely", "unroll", "unmut", "mut", "freeze"]
