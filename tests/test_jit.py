"""Tests for @spacelang.jit (Milestone 3A): specialization, overflow fallback, BCE, hints, caching & D2 contract."""

from __future__ import annotations

import array
import math
import warnings

import pytest

import spacelang
from spacelang import jit
from spacelang.aot.cfg_ir import AOTError
from spacelang.aot.driver import find_cxx_compiler
from spacelang import std as sp_std
from spacelang.std import (
    ByteBuffer,
    FloatArray,
    IntArray,
    dot as my_dot,
    popcount as my_popcount,
)
from spacelang.std.hints import likely, unlikely, unroll


def _has_cxx() -> bool:
    try:
        find_cxx_compiler()
        return True
    except AOTError:
        return False


_NEED_CXX = pytest.mark.skipif(not _has_cxx(), reason="C++20 compiler not available")

_MOD_SCALE = 2.5
_MOD_OFFSET = 7
_MOD_FLAG = True
_NON_CONST_LIST = [1, 2, 3]


def dot(a, b):
    """User-defined module function named `dot` — must NEVER be hijacked as spacelang.std.dot."""
    return 999.0


# ------------------------------------------------------------------ 1. Core Parity, Specialization & PEP 3118 Buffers


@pytest.mark.slow
@_NEED_CXX
def test_jit_annotated_and_unannotated_parity(jit_cache_dir):
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def sum_floats(xs: FloatArray) -> float:
        total = 0.0
        for x in xs:
            total = total + x
        return total

    @jit(lazy=True, cache_dir=cache)
    def axpy_sum(a: FloatArray, b: FloatArray, alpha: float) -> float:
        total = 0.0
        for i in range(len(a)):
            v = a[i] * alpha + b[i]
            b[i] = v
            total = total + v
        return total

    @jit(lazy=True, cache_dir=cache)
    def poly_add(x, y):
        return x + y

    @jit(lazy=False, cache_dir=cache)
    def byte_checksum(buf: ByteBuffer) -> int:
        acc = 0
        for b in buf:
            acc = acc + b
        return acc

    fa = FloatArray([1.5, -2.0, 3.25, 4.75])
    fb = FloatArray([0.5, 1.0, 2.0, 3.0])
    fb_py = FloatArray([0.5, 1.0, 2.0, 3.0])

    assert sum_floats(fa) == pytest.approx(sum_floats.__wrapped__(fa))
    assert sum_floats(fa[1:3]) == pytest.approx(sum_floats.__wrapped__(fa[1:3]))
    rep_sf = sum_floats.report()
    assert rep_sf["compiled"] is True
    assert rep_sf["unboxed"] is True
    assert rep_sf["unboxed_buf_loops"] == 1
    assert rep_sf["bce_active"] is True
    assert rep_sf["warnings"] == []
    assert rep_sf["boxed_locals"] == []

    # PEP 3118 memoryview & array.array interop!
    arr_d = array.array("d", [1.5, -2.0, 3.25, 4.75])
    assert sum_floats(arr_d) == pytest.approx(7.5)
    assert sum_floats(memoryview(arr_d)) == pytest.approx(7.5)
    # Non-contiguous slice must be rejected safely (never silently read wrong stride).
    with pytest.raises((BufferError, ValueError, TypeError)):
        sum_floats(memoryview(arr_d)[::2])

    # In-place mutation via axpy_sum matches pure Python.
    res_jit = axpy_sum(fa, fb, 2.0)
    res_py = axpy_sum.__wrapped__(fa, fb_py, 2.0)
    assert res_jit == pytest.approx(res_py)
    assert list(fb) == pytest.approx(list(fb_py))
    rep_ax = axpy_sum.report()
    assert rep_ax["unboxed"] is True
    assert rep_ax["bce_elided_count"] >= 1
    assert rep_ax["warnings"] == []

    # ByteBuffer, ByteView, bytes, bytearray, and read-only memoryview(bytes).
    bb = ByteBuffer(b"ABCD")
    assert byte_checksum(bb) == 65 + 66 + 67 + 68
    assert byte_checksum(bb[1:3]) == 66 + 67
    assert byte_checksum(b"ABCD") == 65 + 66 + 67 + 68
    assert byte_checksum(bytearray(b"ABCD")) == 65 + 66 + 67 + 68
    assert byte_checksum(memoryview(b"ABCD")) == 65 + 66 + 67 + 68

    # Dynamic multi-specialization on unannotated function.
    assert poly_add(3, 4) == 7
    assert poly_add(1.5, 2.5) == pytest.approx(4.0)
    assert poly_add("hi ", "jit") == "hi jit"
    assert len(poly_add.report()["specializations"]) == 3


@pytest.mark.slow
@_NEED_CXX
def test_jit_readonly_buffer_write_rejected_and_defaults_and_recursion(jit_cache_dir):
    cache = jit_cache_dir

    @jit(cache_dir=cache)
    def write_first_byte(buf: ByteBuffer, val: int) -> int:
        buf[0] = val
        return buf[0]

    ba = bytearray(b"xyz")
    assert write_first_byte(ba, 65) == 65
    assert ba[0] == 65

    with pytest.raises(TypeError, match="read-only"):
        write_first_byte(b"xyz", 65)
    with pytest.raises(TypeError, match="read-only"):
        write_first_byte(memoryview(b"xyz"), 65)
    with pytest.raises(ValueError):
        write_first_byte(ba, 300)

    # Defaults + kwargs + recursion.
    @jit(cache_dir=cache)
    def fib(n: int) -> int:
        if n <= 1:
            return n
        return fib(n - 1) + fib(n - 2)

    @jit(cache_dir=cache)
    def scale_add(x: int, factor: int = 3, bias: int = 1) -> int:
        return x * factor + bias

    assert fib(12) == 144
    assert fib.report()["unboxed"] is True
    assert scale_add(10) == 31
    assert scale_add(10, 5) == 51
    assert scale_add(10, bias=4) == 34


# ------------------------------------------------------------------ 2. checked-i64 Overflow Fallback vs fast-i64


@pytest.mark.slow
@_NEED_CXX
def test_jit_checked_i64_overflow_fallback_entry_and_mid_loop(jit_cache_dir):
    cache = jit_cache_dir

    @jit(cache_dir=cache)
    def mul(a, b):
        return a * b

    @jit(cache_dir=cache)
    def sum_arr(xs: IntArray) -> int:
        return sp_std.sum(xs)

    @jit(cache_dir=cache)
    def shift_left(a: int, b: int) -> int:
        return a << b

    @jit(int_mode="fast-i64", cache_dir=cache)
    def mul_fast(a: int, b: int) -> int:
        return a * b

    @jit(int_mode="checked", cache_dir=cache)
    def mul_boxed(a: int, b: int) -> int:
        return a * b

    # Normal 64-bit path runs compiled C++20.
    assert mul(6, 7) == 42
    assert mul.report()["int_mode"] == "checked-i64"
    assert mul.report()["unboxed"] is True

    # Entry overflow (args exceed int64) -> transparent Python fallback!
    assert mul(10**30, 10**30) == 10**60
    # Mid-body overflow (args fit int64, product exceeds int64) -> transparent Python fallback!
    assert mul(10**12, 10**12) == 10**24
    assert shift_left(1, 100) == (1 << 100)

    # std.sum overflow inside IntArray -> transparent Python fallback!
    big_arr = IntArray([1 << 62, 1 << 62, 5])
    assert sum_arr(big_arr) == (1 << 63) + 5

    # fast-i64 wraps 64-bit arithmetic without falling back.
    wrapped = mul_fast(1 << 40, 1 << 40)
    assert wrapped == 0

    # int_mode="checked" keeps exact Python ints natively without overflow fallback.
    assert mul_boxed(10**30, 10**30) == 10**60


# ------------------------------------------------------------------ 3. Identity-Based Intrinsics & Captured Constants


@pytest.mark.slow
@_NEED_CXX
def test_jit_identity_intrinsics_non_hijack_and_const_globals(jit_cache_dir):
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def kernel(a: FloatArray, b: FloatArray, x: int) -> float:
        d = my_dot(a, b)
        bits = my_popcount(x)
        root = math.sqrt(d if d > 0.0 else 0.0)
        if _MOD_FLAG:
            return root * _MOD_SCALE + float(bits + _MOD_OFFSET)
        return 0.0

    a = FloatArray([3.0, 4.0])
    b = FloatArray([3.0, 4.0])
    assert kernel(a, b, 0b101101) == pytest.approx(kernel.__wrapped__(a, b, 0b101101))
    rep = kernel.report()
    assert rep["unboxed"] is True
    assert rep["warnings"] == []
    assert "std.dot" in rep["intrinsics"]
    assert "std.popcount" in rep["intrinsics"]
    assert "math.sqrt" in rep["intrinsics"]
    assert rep["const_globals"] == {"_MOD_FLAG": True, "_MOD_OFFSET": 7, "_MOD_SCALE": 2.5}

    # All core std numeric intrinsics via module access.
    @jit(lazy=False, cache_dir=cache)
    def std_ops(xs: IntArray, target: int) -> int:
        sp_std.sort(xs)
        lb = sp_std.lower_bound(xs, target)
        g = sp_std.gcd(48, 18)
        r = sp_std.isqrt(1000)
        p = sp_std.powmod(2, 10, 1000)
        pr = 1 if sp_std.is_prime(97) else 0
        return lb + g + r + p + pr + sp_std.min(xs) + sp_std.max(xs) + sp_std.argmin(xs) + sp_std.argmax(xs)

    arr1 = IntArray([50, 10, 30, 20, 40])
    arr2 = IntArray([50, 10, 30, 20, 40])
    assert std_ops(arr1, 25) == std_ops.__wrapped__(arr2, 25)
    assert list(arr1) == list(arr2)

    # Non-hijacking 1: module-level user `def dot` must NOT be resolved as spacelang.std.dot!
    @jit(lazy=True, cache_dir=cache)
    def calls_user_dot(a: FloatArray, b: FloatArray) -> float:
        return dot(a, b)

    with pytest.raises(AOTError, match="unsupported non-constant global 'dot'"):
        calls_user_dot(a, b)

    # Non-hijacking 2: nested `def dot` inside @jit must call user's local `dot`, never spacelang.std.dot!
    @jit(lazy=False, cache_dir=cache)
    def nested_dot(a: FloatArray, b: FloatArray) -> float:
        def dot(u, v):
            return 999.0
        return dot(a, b)

    assert nested_dot(a, b) == pytest.approx(999.0)


# ------------------------------------------------------------------ 4. Sound Automatic BCE & bounds_check=False


@pytest.mark.slow
@_NEED_CXX
def test_jit_sound_bce_and_resizing_safety(jit_cache_dir):
    cache = jit_cache_dir

    # Safe pattern 1: `for i in range(len(arr) - 1):` + `n = len(arr); for i in range(n):`
    @jit(lazy=False, cache_dir=cache)
    def diff_sum(xs: FloatArray) -> float:
        total = 0.0
        n = len(xs)
        for i in range(n - 1):
            total = total + xs[i]
        return total

    xs = FloatArray([1.0, 2.0, 3.0, 4.0])
    assert diff_sum(xs) == pytest.approx(6.0)
    rep_ds = diff_sum.report()
    assert rep_ds["bce_elided_count"] >= 1
    assert "sp::buf_get_unchecked" in diff_sum.inspect_cpp()

    # Unsound pattern 1: resizing via `.append()` inside loop MUST skip BCE and refresh span safely!
    @jit(lazy=False, cache_dir=cache)
    def grow_and_read(a: IntArray) -> int:
        s = 0
        for i in range(len(a)):
            a.append(i * 10)
            s = s + a[i]
        return s

    ga_jit = IntArray([1, 2, 3, 4])
    ga_py = IntArray([1, 2, 3, 4])
    assert grow_and_read(ga_jit) == grow_and_read.__wrapped__(ga_py)
    assert list(ga_jit) == list(ga_py)
    rep_gr = grow_and_read.report()
    assert rep_gr["bce_elided_count"] == 0
    assert any(".append()" in note for note in rep_gr["bce_notes"])
    assert "sp::refresh_buf_span" in grow_and_read.inspect_cpp()

    # Unsound pattern 2: shrinking via `.pop()` inside loop MUST raise IndexError cleanly (no OOB!).
    @jit(lazy=False, cache_dir=cache)
    def shrink_oob(a: IntArray) -> int:
        s = 0
        for i in range(len(a)):
            a.pop()
            s = s + a[i]
        return s

    assert shrink_oob.report()["bce_elided_count"] == 0
    with pytest.raises(IndexError):
        shrink_oob(IntArray([10, 20, 30]))

    # Aliasing safety: `b.append(...)` when called with `f(arr, arr)` must NOT UAF `a`!
    @jit(lazy=False, cache_dir=cache)
    def aliased_append(a: IntArray, b: IntArray) -> int:
        s = 0
        for i in range(len(a)):
            b.append(i)
            s = s + a[i]
        return s

    al_jit = IntArray([5, 6, 7, 8])
    al_py = IntArray([5, 6, 7, 8])
    assert aliased_append(al_jit, al_jit) == aliased_append.__wrapped__(al_py, al_py)
    assert list(al_jit) == list(al_py)
    assert aliased_append.report()["bce_elided_count"] == 0

    # Explicit opt-out `@jit(bounds_check=False)` for indirect / stencil indexing.
    @jit(bounds_check=False, lazy=False, cache_dir=cache)
    def stencil(xs: FloatArray, idx: IntArray) -> float:
        s = 0.0
        for i in range(len(idx)):
            k = idx[i]
            s = s + xs[k]
        return s

    st_xs = FloatArray([10.0, 20.0, 30.0, 40.0])
    st_idx = IntArray([3, 1, 0, 2])
    assert stencil(st_xs, st_idx) == pytest.approx(100.0)
    rep_st = stencil.report()
    assert rep_st["bce_elided_count"] == 2
    assert "sp::buf_get_checked" not in stencil.inspect_cpp()


# ------------------------------------------------------------------ 5. Compiler Hints (`likely`, `unlikely`, `unroll`)


@pytest.mark.slow
@_NEED_CXX
def test_jit_compiler_hints_lowering(jit_cache_dir):
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def unroll_straight(xs: IntArray) -> int:
        acc = 0
        for i in unroll(4):
            acc = acc + xs[i]
        return acc

    @jit(lazy=False, cache_dir=cache)
    def hinted_kernel(xs: IntArray) -> int:
        acc = 0
        for i in unroll(4):
            v = xs[i]
            if likely(v > 0):
                acc = acc + v
            elif unlikely(v < -100):
                acc = acc - v
        return acc

    arr = IntArray([10, -200, 30, -5])
    assert unroll_straight(arr) == unroll_straight.__wrapped__(arr)
    cpp_u = unroll_straight.inspect_cpp()
    assert "#pragma GCC unroll 4" in cpp_u
    assert "#pragma clang loop unroll_count(4)" in cpp_u
    assert unroll_straight.report()["warnings"] == []

    assert hinted_kernel(arr) == hinted_kernel.__wrapped__(arr)
    cpp = hinted_kernel.inspect_cpp()
    assert "SP_LIKELY" in cpp
    assert "SP_UNLIKELY" in cpp
    assert "sp::hints::unroll(4)" in cpp
    assert hinted_kernel.report()["warnings"] == []


# ------------------------------------------------------------------ 6. Decision D2 Contract & Disk Cache


def test_jit_d2_invalid_code_always_raises_even_without_native(monkeypatch):
    monkeypatch.setenv("SPACELANG_DISABLE_NATIVE", "1")

    # Unsupported syntax (`yield`) ALWAYS raises AOTError even when native is disabled and strict=False!
    with pytest.raises(AOTError):
        @jit(strict=False, fallback="silent")
        def bad_gen(n: int):
            yield n

    # Unsupported `*args` ALWAYS raises AOTError.
    with pytest.raises(AOTError):
        @jit(strict=False, fallback="silent")
        def bad_varargs(*args):
            return len(args)

    # Mutable closure / non-constant captured free variable ALWAYS raises AOTError.
    captured_list = [1, 2, 3]
    with pytest.raises(AOTError, match="closures"):
        @jit(strict=False, fallback="silent")
        def bad_closure(x: int) -> int:
            return x + len(captured_list)

    # Unsupported non-constant external global raises AOTError even when SPACELANG_DISABLE_NATIVE=1!
    @jit(strict=False, fallback="silent")
    def bad_ext_global(x: int) -> int:
        return x + len(_NON_CONST_LIST)

    with pytest.raises(AOTError, match="unsupported non-constant global"):
        bad_ext_global(1)


def test_jit_env_fallback_warn_silent_and_strict(monkeypatch):
    monkeypatch.setenv("SPACELANG_DISABLE_NATIVE", "1")

    # Default fallback="warn" emits a one-time UserWarning and executes pure Python.
    @jit(lazy=True)
    def add_warn(a: int, b: int) -> int:
        return a + b

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert add_warn(3, 4) == 7
        assert add_warn(10, 20) == 30
    assert len(caught) == 1
    assert issubclass(caught[0].category, UserWarning)
    rep = add_warn.report()
    assert rep["compiled"] is False
    assert rep["fallback"] is True
    assert "SPACELANG_DISABLE_NATIVE=1" in rep["fallback_reason"]

    # fallback="silent" suppresses warning.
    @jit(lazy=True, fallback="silent")
    def add_silent(a: int, b: int) -> int:
        return a + b

    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        assert add_silent(5, 6) == 11
    assert caught2 == []

    # strict=True raises AOTError on unavailable native toolchain.
    with pytest.raises(AOTError, match="strict"):
        @jit(lazy=False, strict=True)
        def add_strict(a: int, b: int) -> int:
            return a + b

    # SPACELANG_JIT_STRICT=1 also forces hard failure.
    monkeypatch.setenv("SPACELANG_JIT_STRICT", "1")
    with pytest.raises(AOTError, match="strict"):
        @jit(lazy=False)
        def add_env_strict(a: int, b: int) -> int:
            return a + b


@pytest.mark.slow
@_NEED_CXX
def test_jit_disk_cache_hit_and_invalidation(tmp_path):
    cache = tmp_path / "jit_disk_cache"
    src = "def compute(x: int) -> int:\n    return x * FACTOR + 1\n"

    ns1: dict = {"FACTOR": 10}
    exec(src, ns1)
    fn1 = jit(ns1["compute"], lazy=False, source=src, cache_dir=cache)
    assert fn1(5) == 51
    assert fn1.report()["cache_hit"] is False

    # Identical AST + identical captured constant -> disk cache HIT!
    ns2: dict = {"FACTOR": 10}
    exec(src, ns2)
    fn2 = jit(ns2["compute"], lazy=False, source=src, cache_dir=cache)
    assert fn2(5) == 51
    assert fn2.report()["cache_hit"] is True
    assert fn2.report()["compile_seconds"] == 0.0

    # Changed captured constant -> disk cache MISS and new result!
    ns3: dict = {"FACTOR": 20}
    exec(src, ns3)
    fn3 = jit(ns3["compute"], lazy=False, source=src, cache_dir=cache)
    assert fn3(5) == 101
    assert fn3.report()["cache_hit"] is False
    assert spacelang.jit is jit


# ------------------------------------------------------------------ 7. Milestone 2: Owned Containers, `[val] * n` & Overflow Safety


@pytest.mark.slow
@_NEED_CXX
def test_jit_m2_owned_std_containers_and_returning_buffers(jit_cache_dir):
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def build_int_array(n: int, fill: int) -> IntArray:
        a = IntArray(n, fill)
        for i in range(n):
            a[i] = a[i] + i * 2
        return a

    @jit(lazy=False, cache_dir=cache)
    def scratchpad_pipeline(n: int) -> float:
        fa = sp_std.FloatArray(n, 1.0)
        for i in range(len(fa)):
            fa[i] = fa[i] + i * 0.5
        bb = ByteBuffer(4, 10)
        bb[0] = 20
        bb.append(30)
        b_last = bb.pop()
        bb.clear()
        acc = 0.0
        for x in fa:
            acc = acc + x
        return acc + b_last + len(bb)

    # Repeated calls verify Rule-of-Five BufSpan ownership (zero leaks / zero UAF).
    out = None
    for _ in range(30):
        out = build_int_array(8, 5)
    assert type(out) is IntArray
    assert list(out) == [5 + i * 2 for i in range(8)]
    rep_i = build_int_array.report()
    assert rep_i["warnings"] == []
    assert rep_i["return_type"] == "int_buf"
    assert rep_i["bce_active"] is True
    assert len(rep_i["unboxed_buffers"]) >= 1
    cpp_i = build_int_array.inspect_cpp()
    assert "sp::make_owned_buf_fill<std::int64_t>" in cpp_i
    assert "sp::buf_set_unchecked" in cpp_i
    assert "jres.release_or_incref()" in cpp_i

    assert scratchpad_pipeline(10) == pytest.approx(scratchpad_pipeline.__wrapped__(10))
    rep_f = scratchpad_pipeline.report()
    assert rep_f["warnings"] == []
    assert rep_f["bce_active"] is True
    assert rep_f["unboxed_buf_loops"] >= 1
    assert len(rep_f["unboxed_buffers"]) >= 2

    # Constructor validation parity: negative length & out-of-range byte raise ValueError.
    with pytest.raises(ValueError):
        build_int_array(-1, 0)

    @jit(lazy=False, cache_dir=cache)
    def bad_byte(v: int) -> ByteBuffer:
        return ByteBuffer(2, v)

    with pytest.raises(ValueError):
        bad_byte(300)


@pytest.mark.slow
@_NEED_CXX
def test_jit_m2_local_list_repeat_fast_path_and_report_guidance(jit_cache_dir):
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def sieve_primes(n: int) -> int:
        is_prime = [1] * (n + 1)
        is_prime[0] = 0
        is_prime[1] = 0
        p = 2
        while p * p <= n:
            if is_prime[p]:
                m = p * p
                while m <= n:
                    is_prime[m] = 0
                    m = m + p
            p = p + 1
        total = 0
        for x in is_prime:
            total = total + x
        return total

    @jit(lazy=False, cache_dir=cache)
    def dp_prefix_and_float(n: int) -> float:
        dp = n * [0]
        dp[0] = 1
        for i in range(1, n):
            dp[i] = dp[i - 1] + i
        dp.append(10)
        popped = dp.pop()
        last = dp[-1]
        dp.clear()
        empty = [0] * -3
        acc = [0.5] * n
        for i in range(n):
            acc[i] = acc[i] + i * 0.25
        ftot = 0.0
        for v in acc:
            ftot = ftot + v
        return ftot + popped + last + len(dp) + len(empty)

    assert sieve_primes(200) == sieve_primes.__wrapped__(200)
    rep_s = sieve_primes.report()
    assert rep_s["warnings"] == []
    assert rep_s["unboxed_lists"] == 1
    assert rep_s["unboxed_buf_loops"] >= 1
    assert rep_s["list_demotions"] == []
    cpp_s = sieve_primes.inspect_cpp()
    assert "std::vector<std::int64_t>" in cpp_s
    assert "sp::list_make_fill<std::int64_t>" in cpp_s
    assert "sp::make_list" not in cpp_s

    assert dp_prefix_and_float(12) == pytest.approx(dp_prefix_and_float.__wrapped__(12))
    rep_d = dp_prefix_and_float.report()
    assert rep_d["warnings"] == []
    assert rep_d["unboxed_lists"] == 3
    assert rep_d["bce_active"] is True
    assert "sp::list_make_fill<double>" in dp_prefix_and_float.inspect_cpp()

    # Empty pop() raises IndexError cleanly.
    @jit(lazy=False, cache_dir=cache)
    def pop_empty(n: int) -> int:
        a = [0] * n
        return a.pop()

    with pytest.raises(IndexError):
        pop_empty(0)
    with pytest.raises(IndexError):
        pop_empty(-4)

    # Conservative demotions + actionable IntArray/FloatArray upgrade hints in fn.report():
    @jit(lazy=False, cache_dir=cache)
    def demote_return(n: int):
        a = [0] * n
        return a

    assert demote_return(4) == [0, 0, 0, 0]
    rep_ret = demote_return.report()
    assert rep_ret["unboxed_lists"] == 0
    assert any("returned" in msg and "IntArray(n, val)" in msg for msg in rep_ret["list_demotions"])

    @jit(lazy=False, cache_dir=cache)
    def demote_alias(n: int) -> int:
        a = [0] * n
        b = a
        b[0] = 77
        return a[0]

    assert demote_alias(3) == 77
    rep_al = demote_alias.report()
    assert rep_al["unboxed_lists"] == 0
    assert any("aliased" in msg and "IntArray(n, val)" in msg for msg in rep_al["list_demotions"])

    @jit(lazy=False, cache_dir=cache)
    def demote_pop_idx(n: int) -> int:
        a = [5] * n
        a[0] = 99
        return a.pop(0)

    assert demote_pop_idx(3) == 99
    rep_pi = demote_pop_idx.report()
    assert rep_pi["unboxed_lists"] == 0
    assert any("pop(i)" in msg and "IntArray(n, val)" in msg for msg in rep_pi["list_demotions"])

    @jit(lazy=False, cache_dir=cache)
    def demote_bool_and_hetero(n: int):
        bs = [True] * n
        fs = [0.0] * n
        fs[0] = 1
        return (bs[0], fs[0], fs[1])

    bh_res = demote_bool_and_hetero(3)
    assert bh_res == (True, 1, 0.0)
    assert type(bh_res[0]) is bool
    assert type(bh_res[1]) is int
    assert type(bh_res[2]) is float
    rep_bh = demote_bool_and_hetero.report()
    assert rep_bh["unboxed_lists"] == 0
    assert len(rep_bh["list_demotions"]) >= 2

    @jit(lazy=False, cache_dir=cache)
    def demote_opaque_call(n: int) -> int:
        a = [1] * n
        return len(str(a))

    assert demote_opaque_call(3) == len(str([1, 1, 1]))
    rep_op = demote_opaque_call.report()
    assert rep_op["unboxed_lists"] == 0
    assert any("IntArray(n, val)" in msg for msg in rep_op["list_demotions"])

    @jit(lazy=False, cache_dir=cache)
    def demote_closure_capture(n: int) -> int:
        a = [7] * n
        def read_first():
            return a[0]
        return read_first()

    assert demote_closure_capture(3) == 7
    rep_cl = demote_closure_capture.report()
    assert rep_cl["unboxed_lists"] == 0
    assert any("closure cell" in msg and "IntArray(n, val)" in msg for msg in rep_cl["list_demotions"])


@pytest.mark.slow
@_NEED_CXX
def test_jit_m2_checked_i64_post_mutation_overflow_safety(jit_cache_dir):
    cache = jit_cache_dir

    # 1. Direct in-place mutation before int64 overflow MUST raise OverflowError (no double mutation!).
    @jit(int_mode="checked-i64", lazy=False, cache_dir=cache)
    def mutate_then_overflow(arr: IntArray, big: int) -> int:
        arr[0] = arr[0] + 10
        return big * big

    a1 = IntArray([5, 6, 7])
    with pytest.raises(OverflowError, match="in-place buffer mutation"):
        mutate_then_overflow(a1, 1 << 40)
    assert list(a1) == [15, 6, 7]  # Mutated ONCE, never re-executed in pure Python!

    # 2. Mutating via std.fill / .append before int64 overflow also raises OverflowError cleanly.
    @jit(int_mode="checked-i64", lazy=False, cache_dir=cache)
    def fill_then_overflow(arr: IntArray, big: int) -> int:
        sp_std.fill(arr, 7)
        return big * big

    a2 = IntArray([1, 2, 3])
    with pytest.raises(OverflowError, match="in-place buffer mutation"):
        fill_then_overflow(a2, 1 << 40)
    assert list(a2) == [7, 7, 7]

    @jit(int_mode="checked-i64", lazy=False, cache_dir=cache)
    def append_then_overflow(arr: IntArray, big: int) -> int:
        arr.append(42)
        return big * big

    a3 = IntArray([1, 2])
    with pytest.raises(OverflowError, match="in-place buffer mutation"):
        append_then_overflow(a3, 1 << 40)
    assert list(a3) == [1, 2, 42]

    # 3. Read-only buffer access before overflow STILL falls back seamlessly to exact Python bigint.
    @jit(int_mode="checked-i64", lazy=False, cache_dir=cache)
    def readonly_then_overflow(arr: IntArray, big: int) -> int:
        return arr[0] + big * big

    a4 = IntArray([5, 6])
    assert readonly_then_overflow(a4, 1 << 40) == 5 + (1 << 80)
    assert list(a4) == [5, 6]

    # 4. Mutating ONLY a locally allocated IntArray scratchpad (not a caller buffer) STILL falls back safely!
    @jit(int_mode="checked-i64", lazy=False, cache_dir=cache)
    def local_scratchpad_then_overflow(arr: IntArray, big: int) -> int:
        tmp = IntArray(4, 1)
        tmp[0] = arr[0] + 10
        return tmp[0] + big * big

    a5 = IntArray([5, 6])
    assert local_scratchpad_then_overflow(a5, 1 << 40) == 15 + (1 << 80)
    assert list(a5) == [5, 6]

    # 5. Mutating caller buffer inside a nested helper before overflow ALSO raises OverflowError!
    @jit(int_mode="checked-i64", lazy=False, cache_dir=cache)
    def helper_mutate_then_overflow(arr: IntArray, big: int) -> int:
        def bump(b):
            b[0] = b[0] + 10
            return b[0]
        bump(arr)
        return big * big

    a6 = IntArray([5, 6])
    with pytest.raises(OverflowError, match="in-place buffer mutation"):
        helper_mutate_then_overflow(a6, 1 << 40)
    assert list(a6) == [15, 6]


@pytest.mark.slow
@_NEED_CXX
def test_jit_inplace_augassign_aliasing_and_unboxed_scalars(jit_cache_dir):
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def mutate_containers():
        a = [1, 2]
        b = a
        a += [3]
        a *= 2
        d = {"x": 1}
        e = d
        d |= {"y": 2}
        s = {1, 2}
        t = s
        s |= {3}
        s &= {2, 3}
        s -= {2}
        s ^= {4}
        s_list = [x for x in s]
        s_list.sort()
        return (a, a is b, d, d is e, s_list, s is t)

    @jit(lazy=False, cache_dir=cache)
    def scalar_aug_sum(n: int) -> int:
        acc = 0
        i = 0
        while i < n:
            acc += i
            i += 1
        return acc

    a, a_same, d, d_same, s_sorted, s_same = mutate_containers()
    assert a == [1, 2, 3, 1, 2, 3] and a_same is True
    assert d == {"x": 1, "y": 2} and d_same is True
    assert s_sorted == [3, 4] and s_same is True

    assert scalar_aug_sum(100) == 4950
    cpp_src = scalar_aug_sum.inspect_cpp()
    assert "sp::binop(" not in cpp_src


@pytest.mark.slow
@_NEED_CXX
def test_jit_comprehension_lambda_capture(jit_cache_dir):
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def comp_lambdas(base: int):
        fs_late = [lambda: base + x for x in range(3)]
        fs_early = [lambda x=x: base + x for x in range(3)]
        return ([g() for g in fs_late], [g() for g in fs_early])

    assert comp_lambdas(10) == ([12, 12, 12], [10, 11, 12])



