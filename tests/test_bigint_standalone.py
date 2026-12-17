"""Differential tests verifying standalone C++20 AOT arbitrary-precision BigInt parity with CPython."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from spacelang import compile_py
from spacelang.aot import AOTOptions, build_aot, find_cxx_compiler

_HAS_CXX = find_cxx_compiler() is not None
_NEED_CXX = pytest.mark.skipif(not _HAS_CXX, reason="no C++20 compiler available")

pytestmark = pytest.mark.slow


def _run_standalone(
    src: str, tmp_path: Path, name: str, int_mode: str = "checked", builder=build_aot
) -> subprocess.CompletedProcess:
    exe = tmp_path / (f"{name}.exe" if sys.platform == "win32" else name)
    res = builder(
        compile_py(src),
        AOTOptions(target="standalone", int_mode=int_mode, std="c++20", opt_level=2, output_path=exe),
    )
    assert res.warnings == [], f"unexpected C++20 warnings: {res.warnings}"
    return subprocess.run(
        [str(exe)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )


def _run_cpython(src: str) -> str:
    proc = subprocess.run(
        [sys.executable, "-c", src],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=30,
    )
    return proc.stdout


@_NEED_CXX
def test_standalone_aot_bigint_differential_full_parity(tmp_path: Path, aot_builder) -> None:
    """Arbitrary-precision BigInt arithmetic, bitwise, comparisons, dicts, math, and std match CPython 1:1."""
    src = """
import math
from spacelang import std

# 1. Exact int64 boundary promotions: -INT64_MIN, abs(INT64_MIN), INT64_MIN // -1, INT64_MIN % -1
imin = -(1 << 63)
imax = (1 << 63) - 1
print(-imin, abs(imin), imin // -1, imin % -1, imax + 1, imin - 1)
print((imax + 1) - 1 == imax, (-imin) - 1 == imax, type(imax + 1) == type(1))

# 2. Large literals, Fibonacci(150), factorial(60), power & Karatsuba multiplication
lit = 1234567890123456789012345678901234567890
def fib_iter(n):
    a = 0
    b = 1
    for _ in range(n):
        a, b = b, a + b
    return a
print(fib_iter(150))
print(math.factorial(60))
print(lit * lit)
print((1 << 100) + (1 << 80), 2 ** 200, (-1) ** (1 << 100), (-1) ** ((1 << 100) + 1))

# 3. Signed floor division & modulo across all 4 sign quadrants
a = 10 ** 35 + 123456789
b = 10 ** 18 + 7
print(a // b, a % b)
print((-a) // b, (-a) % b)
print(a // (-b), a % (-b))
print((-a) // (-b), (-a) % (-b))

# 4. Exact infinite two's complement bitwise ops on negative BigInts
nx = -(1 << 80) - 13
ny = -(1 << 70) - 55
print(~nx, nx & ny, nx | ny, nx ^ ny, nx >> 10, nx >> 100, nx << 5)
print(((1 << 100) + 5) & 7)

# 5. Exact BigInt <-> float comparisons, truediv above DBL_MAX, int(1e30), floor/ceil
b100 = 1 << 100
f100 = float(b100)
print(b100 == f100, (b100 + 1) == f100, (b100 + 1) > f100, (b100 - 1) < f100)
print((10 ** 400) / (10 ** 399))
print(int(1e30), math.floor(1e30), math.ceil(1e30))
print(int("123456789012345678901234567890"), int("0x1_0000_0000_0000_0001", 0))

# 6. Dict/Set keys spanning Int, BigInt, and exact integer Float
d = {1 << 60: "i60", 1 << 100: "b100"}
print(d[float(1 << 60)], d[float(1 << 100)], (1 << 100) in d, float(1 << 100) in d)
d[float(1 << 100)] = "updated"
print(len(d), d[1 << 100])

# 7. math BigInt kernels + spacelang.std FastRng unsigned next_u64 (values >= 2^63)
print(math.gcd(1 << 100, 1 << 80), math.isqrt(1 << 100))
print(std.popcount((1 << 62) - 1), std.powmod(2, 60, 1000000007))
rng = std.FastRng(42)
print(rng.next_u64(), rng.next_u64(), rng.next_u64())
"""
    expected = _run_cpython(src)
    proc = _run_standalone(src, tmp_path, "bigint_diff", int_mode="checked", builder=aot_builder)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected


@_NEED_CXX
def test_standalone_aot_checked_keeps_buf_and_range_loops_unboxed_and_random_works(
    tmp_path: Path, aot_builder
) -> None:
    """Under standalone --int-mode=checked, IntArray + range loops still unbox & BCE, and random module works."""
    src = """
import random
from spacelang.std import IntArray

random.seed(12345)
r1 = random.randint(1, 100)
r2 = random.random()

def sum_arr():
    xs = IntArray(100, 3)
    acc = 0
    for i in range(len(xs)):
        acc = acc + xs[i]
    return acc

print(sum_arr(), 1 <= r1 <= 100, 0.0 <= r2 < 1.0)
"""
    exe = tmp_path / ("checked_buf_rng.exe" if sys.platform == "win32" else "checked_buf_rng")
    res = aot_builder(
        compile_py(src),
        AOTOptions(target="standalone", int_mode="checked", std="c++20", opt_level=2, output_path=exe),
    )
    assert res.warnings == []
    assert res.unboxed_range_loops >= 1
    assert "sp::buf_get_unchecked" in res.cpp_source
    proc = subprocess.run(
        [str(exe)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=30,
    )
    assert proc.stdout.strip() == "300 True True"
