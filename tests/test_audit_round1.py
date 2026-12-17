"""Adversarial regression tests for Round 1 (memory safety, re-entrancy, ABI, BCE & closure pinning)."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest

from spacelang import compile_py, jit
from spacelang import std as sp_std
from spacelang.aot import AOTOptions, build_aot, find_cxx_compiler, load_pyext_module
from spacelang.std import ByteBuffer, FloatArray, IntArray, view

_HAS_CXX = find_cxx_compiler() is not None
_NEED_CXX = pytest.mark.skipif(not _HAS_CXX, reason="no C++20 compiler available")


# ------------------------------------------------------------------ P0 #1-#5: std_binding.cpp re-entrancy & length_error


def test_p0_1_reentrant_fill_and_lower_bound_resizing() -> None:
    """Re-entrant __index__/__float__ resizing container during fill() / lower_bound() must not UAF."""
    ia = IntArray([1, 2, 3, 4])

    class ResizeOnIndex:
        def __init__(self, arr: IntArray, target: int, new_n: int) -> None:
            self.arr = arr
            self.target = target
            self.new_n = new_n

        def __index__(self) -> int:
            self.arr.resize(self.new_n, 0)
            return self.target

    sp_std.fill(ia, ResizeOnIndex(ia, 77, 10_000))
    assert len(ia) == 10_000
    assert ia[0] == 77 and ia[-1] == 77

    ia2 = IntArray([10, 20, 30, 40])
    pos = sp_std.lower_bound(ia2, ResizeOnIndex(ia2, 25, 2))
    # After shrinking to [10, 20], lower_bound for 25 is 2.
    assert pos == 2

    fa = FloatArray([1.0, 2.0, 3.0])

    class ResizeOnFloat:
        def __float__(self) -> float:
            fa.resize(5000, 0.0)
            return 3.5

    sp_std.fill(fa, ResizeOnFloat())
    assert len(fa) == 5000
    assert fa[0] == 3.5 and fa[-1] == 3.5

    bb = ByteBuffer([1, 2, 3])

    class ResizeByte:
        def __index__(self) -> int:
            bb.resize(4096, 0)
            return 42

    sp_std.fill(bb, ResizeByte())
    assert len(bb) == 4096
    assert bb[0] == 42 and bb[-1] == 42


def test_p0_2_export_count_toctou_append_extend_pop_resize() -> None:
    """Exporting a view/memoryview inside a re-entrant callback MUST raise BufferError before mutation."""
    held_views: list[object] = []

    class ExportOnIndex:
        def __init__(self, arr: IntArray, val: int) -> None:
            self.arr = arr
            self.val = val

        def __index__(self) -> int:
            held_views.append(view(self.arr))
            return self.val

    # append()
    a1 = IntArray([1, 2, 3])
    with pytest.raises(BufferError):
        a1.append(ExportOnIndex(a1, 99))
    assert a1.to_list() == [1, 2, 3]
    held_views.clear()

    # extend() via generator exporting view mid-iteration
    a2 = IntArray([1, 2, 3])

    def evil_gen():
        yield 10
        held_views.append(view(a2))
        yield 20

    with pytest.raises(BufferError):
        a2.extend(evil_gen())
    assert a2.to_list() == [1, 2, 3]
    held_views.clear()

    # pop(idx)
    a3 = IntArray([10, 20, 30])
    with pytest.raises(BufferError):
        a3.pop(ExportOnIndex(a3, 0))
    assert a3.to_list() == [10, 20, 30]
    held_views.clear()

    # resize(n, fill)
    a4 = IntArray([1, 2, 3])
    with pytest.raises(BufferError):
        a4.resize(1000, ExportOnIndex(a4, 5))
    assert a4.to_list() == [1, 2, 3]
    held_views.clear()


def test_p0_3_reentrant_stale_length_subscript_pop_and_view() -> None:
    """Shrinking self inside __index__ / generator must never trigger negative-size memmove or OOB view."""
    # pop() shrinking self in __index__
    a = IntArray([10, 20, 30, 40])

    class ClearOnIndex:
        def __init__(self, arr: IntArray, ret: int) -> None:
            self.arr = arr
            self.ret = ret

        def __index__(self) -> int:
            self.arr.clear()
            return self.ret

    with pytest.raises(IndexError):
        a.pop(ClearOnIndex(a, 2))
    assert len(a) == 0

    # __getitem__ shrinking self in __index__
    a2 = IntArray([1, 2, 3, 4])
    with pytest.raises(IndexError):
        _ = a2[ClearOnIndex(a2, 2)]

    # __setitem__ shrinking self in value.__index__
    a3 = IntArray([1, 2, 3, 4])
    with pytest.raises(IndexError):
        a3[2] = ClearOnIndex(a3, 99)

    # slice assignment shrinking self mid-generator
    a4 = IntArray([1, 2, 3, 4, 5, 6])

    def shrink_gen():
        a4.clear()
        yield 77
        yield 88

    a4[2:5] = shrink_gen()
    assert a4.to_list() == [77, 88]

    # view() shrinking self inside start.__index__ must never produce an OOB view
    a5 = IntArray([1, 2, 3, 4, 5])
    v = view(a5, ClearOnIndex(a5, 0), 4)
    assert len(v) == 0
    assert v.to_list() == []

    # Huge slice bounds in view() clamp cleanly (matching Python slice semantics)
    a6 = IntArray([10, 20, 30])
    v_huge = view(a6, -(10**30), 10**30)
    assert v_huge.to_list() == [10, 20, 30]


def test_p0_4_reentrant_list_clear_during_extend() -> None:
    """Clearing the source Python list inside an element's __index__ must not segfault PyList_GET_ITEM."""
    dst = IntArray()
    src: list[object] = []

    class ClearListOnIndex:
        def __index__(self) -> int:
            src.clear()
            return 42

    src.extend([1, ClearListOnIndex(), 3, 4, 5])
    dst.extend(src)
    assert dst.to_list() == [1, 42]


def test_p0_5_huge_allocation_raises_memory_error_not_sigabrt() -> None:
    """Oversized IntArray / resize must raise MemoryError (catching std::length_error cleanly)."""
    with pytest.raises((MemoryError, OverflowError)):
        IntArray(1 << 61)
    a = IntArray([1, 2])
    with pytest.raises((MemoryError, OverflowError)):
        a.resize(1 << 61)
    assert a.to_list() == [1, 2]


def test_std_nan_lower_bound_parity() -> None:
    """lower_bound on FloatArray(NaN) matches sort_f64 tail partitioning."""
    fa = FloatArray([3.0, float("nan"), 1.0, float("nan"), 2.0])
    fa.sort()
    idx = sp_std.lower_bound(fa, float("nan"))
    assert idx == 3
    assert math.isnan(fa[3]) and math.isnan(fa[4])


# ------------------------------------------------------------------ P0 #6, #7, #8, #10: @jit / AOT memory safety


@pytest.mark.slow
@_NEED_CXX
def test_p0_6_and_p0_7_slice_resize_bce_and_vk_refresh(jit_cache_dir) -> None:
    """Slice resizing and nested pop/resize in index expressions must refresh l_k/v_k/s_k and skip BCE."""
    cache = jit_cache_dir

    # 1. Slice reallocation followed by read: must refresh span, never read freed heap memory.
    @jit(lazy=False, cache_dir=cache)
    def slice_grow_read(a: IntArray) -> int:
        a[:] = [99] * 50000
        return a[0] + a[49999]

    arr = IntArray([1, 2, 3])
    assert slice_grow_read(arr) == 198
    assert len(arr) == 50000

    # 2. Slice shrink inside range(len(a)) loop MUST disable BCE and raise IndexError cleanly.
    @jit(lazy=False, cache_dir=cache)
    def slice_shrink_loop(a: IntArray) -> int:
        s = 0
        for i in range(len(a)):
            a[:] = []
            s = s + a[i]
        return s

    assert slice_shrink_loop.report()["bce_elided_count"] == 0
    with pytest.raises(IndexError):
        slice_shrink_loop(IntArray([10, 20, 30]))

    # 3. Slice shrink inside `for x in a:` must disable unboxed pointer loop.
    @jit(lazy=False, cache_dir=cache)
    def slice_shrink_for_buf(a: IntArray) -> int:
        s = 0
        for x in a:
            s = s + x
            a[:] = []
        return s

    assert slice_shrink_for_buf.report()["unboxed_buf_loops"] == 0
    arr_fb = IntArray([5, 6, 7])
    assert slice_shrink_for_buf(arr_fb) == 5
    assert len(arr_fb) == 0

    # 4. P0 #7: `a[a.pop()] = 777` loads `a` into virtual reg v_k BEFORE `a.pop()` shrinks `a`.
    @jit(lazy=False, cache_dir=cache)
    def pop_in_index(a: IntArray) -> int:
        a[a.pop()] = 777
        return a[0]

    with pytest.raises(IndexError):
        pop_in_index(IntArray([1]))
    arr_ok = IntArray([10, 20, 0])
    assert pop_in_index(arr_ok) == 777
    assert arr_ok.to_list() == [777, 20]

    # 5. P0 #7: Reallocation inside index expression `a[0 if a.resize(50000) is None else 0] = 777`.
    @jit(lazy=False, cache_dir=cache)
    def resize_in_index(a: IntArray) -> int:
        a[0 if a.resize(50000) is None else 0] = 777
        return a[0]

    arr_r = IntArray([1, 2])
    assert resize_in_index(arr_r) == 777
    assert len(arr_r) == 50000 and arr_r[0] == 777

    # 6. Scoped SpExportGuard: unlocks immediately after BCE / pointer loop (normal exit & break)
    #    so subsequent a.append() succeeds cleanly!
    @jit(lazy=False, cache_dir=cache)
    def loop_then_append(a: IntArray, stop_at: int) -> int:
        total = 0
        for x in a:
            total = total + x
            if x == stop_at:
                break
        for i in range(len(a)):
            total = total + a[i]
        a.append(total)
        return len(a)

    arr_la = IntArray([1, 2, 3, 4])
    assert loop_then_append(arr_la, 2) == 5
    assert arr_la[-1] == 13
    assert loop_then_append.report()["bce_active"] is True


@pytest.mark.slow
@_NEED_CXX
def test_p0_10_misaligned_pep3118_buffer_rejected(jit_cache_dir) -> None:
    """Misaligned memoryview(bytearray(17))[1:].cast('q') must raise BufferError, never UB."""
    cache = jit_cache_dir

    @jit(lazy=False, cache_dir=cache)
    def sum_first(a: IntArray) -> int:
        return a[0]

    raw = bytearray(17)
    misaligned = memoryview(raw)[1:].cast("q")
    try:
        with pytest.raises(BufferError, match="misaligned"):
            sum_first(misaligned)
    finally:
        misaligned.release()


@pytest.mark.slow
@_NEED_CXX
def test_p0_8_closure_self_drop_mid_call_pyext_and_standalone(tmp_path, aot_builder) -> None:
    """Dropping the last reference to an AOT closure mid-call must not UAF captured cells."""
    src = """
holder = []

def make(secret):
    def f():
        holder.clear()
        return secret + 1
    return f

holder.append(make(41))
res = holder[0]()
print(res)
"""
    prog = compile_py(src)

    # 1. pyext target
    ext_path = tmp_path / "mod_selfdrop.pyd" if sys.platform == "win32" else tmp_path / "mod_selfdrop.so"
    aot_builder(
        prog,
        AOTOptions(target="pyext", int_mode="checked", std="c++20", output_path=ext_path, module_name="mod_selfdrop"),
    )
    mod = load_pyext_module(ext_path, "mod_selfdrop")
    _ret, globs = mod.run()
    assert globs["res"] == 42

    # 2. standalone target
    exe_path = tmp_path / ("selfdrop.exe" if sys.platform == "win32" else "selfdrop")
    aot_builder(
        prog,
        AOTOptions(target="standalone", int_mode="checked", std="c++20", output_path=exe_path),
    )
    proc = subprocess.run([str(exe_path)], capture_output=True, text=True, encoding="utf-8", check=True, timeout=30)
    assert proc.stdout.strip() == "42"
