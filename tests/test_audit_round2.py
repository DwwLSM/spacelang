"""Adversarial regression tests for Round 2 (@jit exceptions/fallback, recursion/SIGINT, cache, sandbox)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import stat
import sys

import pytest

from spacelang import assemble, compile_py, jit
from spacelang import std as sp_std
from spacelang.aot import AOTError, AOTOptions, build_aot, find_cxx_compiler, load_pyext_module
from spacelang.aot import driver as aot_driver
from spacelang.aot.types import ValType
from spacelang.equivalence import select_backend
from spacelang.std import IntArray

_HAS_CXX = find_cxx_compiler() is not None
_NEED_CXX = pytest.mark.skipif(not _HAS_CXX, reason="no C++20 compiler available")

_INF_CONST = float("inf")
_NEG_INF_CONST = float("-inf")
_NAN_CONST = float("nan")
_GLOBAL_COUNTER = 0


# ------------------------------------------------------------------ P0 #9: FinallyGuard & Int64OverflowFallback


@pytest.mark.slow
@_NEED_CXX
def test_p0_9_try_finally_overflow_no_double_finally_and_no_tls_leak(tmp_path, jit_cache_dir, aot_builder) -> None:
    """Overflow inside try/finally must NOT run finally twice, must NOT leak tls flag, and must handle post-mutation."""
    cache = jit_cache_dir

    # Assemble a function try_fin(xs: IntArray, mut_flag: int, a: int, b: int) -> int
    # with TRY 0 fin_lbl:
    #   if mut_flag != 0: xs[0] = 10
    #   return a * b
    # fin_lbl:
    #   xs[0] = xs[0] + 5
    prog_tf = assemble(
        """
        HALT
        DEF 0 4
            TRY 0 fin_lbl
                LOAD_LOCAL 1
                JZ skip_mut
                PUSH_INT 10
                LOAD_LOCAL 0
                PUSH_INT 0
                STORE_INDEX
            .label skip_mut
                LOAD_LOCAL 2
                LOAD_LOCAL 3
                OP 3
                RET
                END_TRY
            .label fin_lbl
                LOAD_LOCAL 0
                PUSH_INT 0
                INDEX
                PUSH_INT 5
                OP 1
                LOAD_LOCAL 0
                PUSH_INT 0
                STORE_INDEX
                END_TRY
            PUSH_INT 0
            RET
        .enddef
        """
    )
    jit_res = aot_driver.build_jit_pyext(
        prog_tf,
        entry_func_id=0,
        param_types=[ValType.INT_BUF, ValType.INT64, ValType.INT64, ValType.INT64],
        cache_payload=b"test_p0_9_try_fin",
        int_mode="checked-i64",
        optimize_ir=False,
        cache_dir=cache,
    )
    fn = jit_res.module.jit_call
    sentinel = jit_res.module._OVERFLOW_FALLBACK

    # 1. Fast path (no overflow): returns 42 and finally runs once -> xs[0] == 5.
    buf_fast = IntArray([0])
    assert fn(buf_fast, 0, 6, 7) == 42
    assert buf_fast[0] == 5

    # 2. Clean overflow fallback (mut_flag == 0): MUST skip FinallyGuard (no double finally, no RuntimeError!)
    #    and return _OVERFLOW_FALLBACK sentinel cleanly without modifying buf_ov.
    buf_ov = IntArray([0])
    assert fn(buf_ov, 0, 10**12, 10**12) is sentinel
    assert buf_ov[0] == 0

    # 3. Subsequent fast-path call on the SAME thread MUST still run finally normally (proves tls flag reset!).
    buf_after = IntArray([0])
    assert fn(buf_after, 0, 5, 5) == 25
    assert buf_after[0] == 5

    # 4. Post-mutation overflow (mut_flag == 1): mutates xs[0] = 10, overflows a * b -> raises OverflowError
    #    AND executes FinallyGuard once (10 + 5 == 15).
    buf_mut = IntArray([0])
    with pytest.raises(OverflowError):
        fn(buf_mut, 1, 10**12, 10**12)
    assert buf_mut[0] == 15

    # 5. Subsequent fast-path call after post-mutation OverflowError still runs finally cleanly.
    buf_after2 = IntArray([0])
    assert fn(buf_after2, 0, 2, 3) == 6
    assert buf_after2[0] == 5

    # 6. py_sp_run / py_sp_call_fn / aot_closure_tp_call catching Int64OverflowFallback (never SIGABRT!).
    src = """
def make_ov():
    def inner(flag):
        v = 1000000000000
        if flag:
            return v * v
        return 49
    return inner

def run_ov(flag):
    v = 1000000000000
    if flag:
        return v * v
    return 7

_seed_closure = make_ov()
_seed_ok = run_ov(0)
"""
    prog = compile_py(src)
    ext_path = tmp_path / ("mod_ov.pyd" if sys.platform == "win32" else "mod_ov.so")
    aot_builder(
        prog,
        AOTOptions(
            target="pyext",
            int_mode="checked-i64",
            std="c++20",
            optimize_ir=False,
            output_path=ext_path,
            module_name="mod_ov",
        ),
    )
    mod = load_pyext_module(ext_path, "mod_ov")
    _ret, globs = mod.run()
    assert globs["_seed_ok"] == 7
    # Calling via call_fn (run_ov) and via AOT closure object (inner) must raise OverflowError, never SIGABRT.
    run_ov_fid = max(prog.funcs.keys())
    with pytest.raises(OverflowError):
        mod.call_fn(run_ov_fid, 1)
    closure = globs["_seed_closure"]
    with pytest.raises(OverflowError):
        closure(1)
    assert closure(0) == 49

    # Top-level py_sp_run overflow must also catch Int64OverflowFallback -> OverflowError.
    prog_top = compile_py("a = 1000000000000\nb = a * a\n")
    ext_top = tmp_path / ("mod_top_ov.pyd" if sys.platform == "win32" else "mod_top_ov.so")
    aot_builder(
        prog_top,
        AOTOptions(
            target="pyext",
            int_mode="checked-i64",
            std="c++20",
            optimize_ir=False,
            output_path=ext_top,
            module_name="mod_top_ov",
        ),
    )
    mod_top = load_pyext_module(ext_top, "mod_top_ov")
    with pytest.raises(OverflowError):
        mod_top.run()


# ------------------------------------------------------------------ P0 #11: Expanded JitMutationGuard


@pytest.mark.slow
@_NEED_CXX
def test_p0_11_post_side_effect_overflow_raises_instead_of_double_exec(jit_cache_dir, capsys) -> None:
    """Overflow after print(), list/dict mutation, slice assign, boxed IntArray, or dynamic std.fill raises OverflowError."""
    cache = jit_cache_dir

    # 1. After print()
    @jit(lazy=False, cache_dir=cache)
    def print_then_ov(a: int, b: int) -> int:
        print("ONCE")
        return a * b

    with pytest.raises(OverflowError):
        print_then_ov(10**12, 10**12)
    assert capsys.readouterr().out == "ONCE\n"

    # 2. After Python list.append() (`ANY` mutation)
    @jit(lazy=False, cache_dir=cache)
    def list_mut_then_ov(lst, a: int, b: int) -> int:
        lst.append(1)
        return a * b

    out_list: list[int] = []
    with pytest.raises(OverflowError):
        list_mut_then_ov(out_list, 10**12, 10**12)
    assert out_list == [1]

    # 3. After dict item assignment (`index_set` fallback)
    @jit(lazy=False, cache_dir=cache)
    def dict_mut_then_ov(d, a: int, b: int) -> int:
        d["k"] = 99
        return a * b

    out_dict: dict[str, int] = {}
    with pytest.raises(OverflowError):
        dict_mut_then_ov(out_dict, 10**12, 10**12)
    assert out_dict == {"k": 99}

    # 4. After IntArray slice assignment (`a[0:1] = [99]`)
    @jit(lazy=False, cache_dir=cache)
    def slice_mut_then_ov(arr: IntArray, a: int, b: int) -> int:
        arr[0:1] = [99]
        return a * b

    arr_s = IntArray([1, 2, 3])
    with pytest.raises(OverflowError):
        slice_mut_then_ov(arr_s, 10**12, 10**12)
    assert arr_s.to_list() == [99, 2, 3]

    # 5. After boxed/aliased IntArray mutation (`box[0].append(77)`)
    @jit(lazy=False, cache_dir=cache)
    def boxed_arr_mut_then_ov(box, a: int, b: int) -> int:
        box[0].append(77)
        return a * b

    inner = IntArray([1])
    with pytest.raises(OverflowError):
        boxed_arr_mut_then_ov([inner], 10**12, 10**12)
    assert inner.to_list() == [1, 77]

    # 6. After dynamic std.fill fallback (`call_std_py("fill")`)
    @jit(lazy=False, cache_dir=cache)
    def dyn_fill_then_ov(arr: IntArray, fill_v, a: int, b: int) -> int:
        sp_std.fill(arr, fill_v)
        return a * b

    arr_f = IntArray([1, 2])
    with pytest.raises(OverflowError):
        dyn_fill_then_ov(arr_f, 8, 10**12, 10**12)
    assert arr_f.to_list() == [8, 8]

    # 7. Pure local scratchpad IntArray still transparently falls back!
    @jit(lazy=False, cache_dir=cache)
    def local_scratch_then_ov(a: int, b: int) -> int:
        tmp = IntArray(4, 0)
        tmp[0] = 7
        return tmp[0] + a * b

    assert local_scratch_then_ov(10**12, 10**12) == 10**24 + 7


# ------------------------------------------------------------------ P0 #12 & P1: Recursion Depth Guard & SIGINT


@pytest.mark.slow
@_NEED_CXX
def test_p0_12_direct_and_indirect_recursion_raises_recursion_error(jit_cache_dir) -> None:
    """Direct, mutual, and indirect (closure) deep recursion in @jit must raise RecursionError, never SIGSEGV."""
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def deep_direct(n: int) -> int:
        if n <= 0:
            return 0
        return 1 + deep_direct(n - 1)

    assert deep_direct(50) == 50
    with pytest.raises(RecursionError):
        deep_direct(5000)

    @jit(lazy=False, cache_dir=cache)
    def deep_mutual(n: int) -> int:
        def ping(k: int) -> int:
            if k <= 0:
                return 0
            return 1 + pong(k - 1)

        def pong(k: int) -> int:
            if k <= 0:
                return 0
            return 1 + ping(k - 1)

        return ping(n)

    assert deep_mutual(20) == 20
    with pytest.raises(RecursionError):
        deep_mutual(5000)

    # Indirect recursion via closure `call_obj`
    @jit(lazy=False, cache_dir=cache)
    def deep_indirect(n: int) -> int:
        def helper(f, k):
            if k <= 0:
                return 0
            return 1 + f(f, k - 1)

        return helper(helper, n)

    assert deep_indirect(20) == 20
    with pytest.raises(RecursionError):
        deep_indirect(5000)


@pytest.mark.slow
@_NEED_CXX
def test_p1_sigint_interrupts_tight_jit_loop(jit_cache_dir) -> None:
    """Tight unboxed @jit loops poll PyErr_CheckSignals() and abort early with KeyboardInterrupt."""
    import ctypes

    cache = jit_cache_dir

    @jit(int_mode="fast-i64", lazy=False, cache_dir=cache)
    def spin_loop(progress: IntArray, n: int, arm_fn) -> int:
        acc = 0
        i = 0
        while i < n:
            if i == 1:
                arm_fn()
            acc = acc + (i & 1)
            progress[0] = i
            i = i + 1
        return acc

    def noop() -> None:
        return None

    prog = IntArray([0])
    assert spin_loop(prog, 100, noop) == 50
    assert prog[0] == 99
    assert "check_signals_cold" in spin_loop.inspect_cpp()

    # Pass CPython's C-level PyErr_SetInterrupt directly: it sets the pending SIGINT tripwire
    # inside the C++ loop at i == 1 without executing Python bytecode, so the loop keeps running
    # until the 2^20 poll boundary (`check_signals_cold`) raises KeyboardInterrupt!
    prog[0] = 0
    set_interrupt = ctypes.pythonapi.PyErr_SetInterrupt
    set_interrupt.restype = None
    with pytest.raises(KeyboardInterrupt):
        spin_loop(prog, 10_000_000, set_interrupt)
    assert 1_000_000 <= prog[0] < 5_000_000


# ------------------------------------------------------------------ P1/P2: global rejection, non-finite consts, scopes, locks, symlinks


def test_p1_jit_rejects_global_statements_even_without_native(monkeypatch) -> None:
    monkeypatch.setenv("SPACELANG_DISABLE_NATIVE", "1")
    with pytest.raises(AOTError, match="global"):
        @jit(strict=False, fallback="silent")
        def bad_global(x: int) -> int:
            global _GLOBAL_COUNTER
            _GLOBAL_COUNTER = x
            return x


@pytest.mark.slow
@_NEED_CXX
def test_p2_non_finite_const_globals_nested_scope_annotations_and_method_binding(jit_cache_dir) -> None:
    """Non-finite float const_globals, nested function param isolation, dotted string anns, and __get__ work cleanly."""
    cache = jit_cache_dir

    # 1. Non-finite float const_globals (inf, -inf, nan) compile without syntax errors.
    @jit(lazy=False, cache_dir=cache)
    def check_nonfinite(x: float) -> bool:
        return x < _INF_CONST and x > _NEG_INF_CONST and not (x == _NAN_CONST)

    assert check_nonfinite(1.0) is True
    assert "infinity()" in check_nonfinite.inspect_cpp()
    assert "quiet_NaN()" in check_nonfinite.inspect_cpp()

    # 2. Nested def parameter does not pollute outer readonly global collection.
    @jit(lazy=False, cache_dir=cache)
    def with_nested_param(a: int) -> int:
        def inner(z: int) -> int:
            return z + 1

        return inner(a)

    assert with_nested_param(41) == 42

    # 3. Dotted stringified annotation (`sp_std.IntArray` under `from __future__ import annotations`).
    @jit(lazy=False, cache_dir=cache)
    def dotted_ann(xs: "sp_std.IntArray") -> int:
        return sp_std.sum(xs)

    assert dotted_ann(IntArray([1, 2, 3])) == 6
    assert dotted_ann.report()["signature"] == ["int_buf"]

    # 4. Descriptor __get__ binds method cleanly on a class instance.
    class Acc:
        @jit(cache_dir=cache)
        def add_two(self, x: int) -> int:
            return x + 2

    assert Acc().add_two(40) == 42


@pytest.mark.slow
@_NEED_CXX
def test_p1_concurrent_jit_compile_and_cache_security(tmp_path, monkeypatch) -> None:
    """Concurrent threads compiling the same @jit function must not race; symlinked cache entries must be rejected."""
    cache = tmp_path / "jit_cache"

    @jit(lazy=True, cache_dir=cache)
    def concurrent_sq(x: int) -> int:
        return x * x

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(concurrent_sq, [3, 4, 5, 6, 7, 8]))
    assert results == [9, 16, 25, 36, 49, 64]

    # Symlink rejection via _verify_cached_extension_file
    fake_ext = tmp_path / "fake.pyd"
    fake_ext.write_bytes(b"")

    class _FakeSymlinkStat:
        st_mode = stat.S_IFLNK | 0o777
        st_uid = 0

    monkeypatch.setattr(aot_driver.os, "lstat", lambda _p: _FakeSymlinkStat())
    with pytest.raises(AOTError, match="not a regular file"):
        aot_driver._verify_cached_extension_file(fake_ext)


def test_p1_toolchain_fingerprint_covers_frontend_and_optimizer() -> None:
    """_aot_toolchain_fingerprint hashes pyfront/peephole/ir/jit and build_jit_pyext keys optimize_ir."""
    import inspect

    src_fp = inspect.getsource(aot_driver._aot_toolchain_fingerprint)
    for fname in ("pyfront.py", "pyfront_desugar.py", "peephole.py", "ir.py", "jit.py"):
        assert fname in src_fp
    src_jit = inspect.getsource(aot_driver.build_jit_pyext)
    assert "opt_ir=" in src_jit


# ------------------------------------------------------------------ P0 #13: Sandbox pre-allocation DoS bypasses


@pytest.mark.parametrize("engine", ["py", "cpp"])
def test_p0_13_sandbox_blocks_type_ctor_and_kwarg_std_allocations(engine: str) -> None:
    """Sandbox must reject type(std.IntArray())(10**9) and kwarg resize/extend pre-allocations in both engines."""
    if engine == "cpp":
        try:
            from spacelang import vm_cpp  # noqa: F401
        except ImportError:
            pytest.skip("native C++ VM not built")

    backend = select_backend(engine)

    # 1. type(std.IntArray())(10**9) and kwarg init=10**9 bypass _make_bounded_ctor unless guarded in type ctor check!
    prog_ctor = compile_py(
        "import spacelang.std as s\n"
        "cls = type(s.IntArray())\n"
        "big = cls(1000000000)\n"
    )
    out = backend.run_toplevel(prog_ctor)
    assert out.ok is False
    assert out.abort_code == "resource_limit"

    prog_ctor_kw = compile_py(
        "import spacelang.std as s\n"
        "cls = type(s.IntArray())\n"
        "big = cls(init=1000000000)\n"
    )
    out_kw = backend.run_toplevel(prog_ctor_kw)
    assert out_kw.ok is False
    assert out_kw.abort_code == "resource_limit"

    # 2. _pyfallback-style keyword arguments on resize(new_len=...) and extend(iterable=...)
    prog_kw_resize = compile_py(
        "import spacelang.std as s\n"
        "a = s.IntArray([1, 2])\n"
        "a.resize(new_len=1000000000)\n"
    )
    out_r = backend.run_toplevel(prog_kw_resize)
    assert out_r.ok is False
    assert out_r.abort_code == "resource_limit"

    prog_kw_extend = compile_py(
        "import spacelang.std as s\n"
        "a = s.IntArray([1, 2])\n"
        "a.extend(iterable=range(1000000000))\n"
    )
    out_e = backend.run_toplevel(prog_kw_extend)
    assert out_e.ok is False
    assert out_e.abort_code == "resource_limit"
