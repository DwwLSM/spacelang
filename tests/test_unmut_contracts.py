"""Tests for pure-Python transparent `unmut[T]`, `mut[T]`, and `freeze(expr)` contracts."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import typing

import pytest

from spacelang import jit
from spacelang import std as sp_std
from spacelang.aot import AOTError, AOTOptions, build_aot, emit_cpp
from spacelang.aot.driver import find_cxx_compiler
from spacelang.equivalence import verify_behavioral
from spacelang.errors import ParseError
from spacelang.ir import OP
from spacelang.peephole import optimize as optimize_program
from spacelang.pyfront import compile_py
from spacelang.std import ByteBuffer, FloatArray, IntArray, view
from spacelang.std import hints as sp_hints
from spacelang.std.hints import freeze, mut, unmut
from spacelang.vm_py import VM


def _cpp_sandbox_available() -> bool:
    try:
        from spacelang.vm_cpp import SUPPORTS_SANDBOX
    except ImportError:
        return False
    return bool(SUPPORTS_SANDBOX)


def _has_cxx() -> bool:
    try:
        find_cxx_compiler()
        return True
    except AOTError:
        return False


def _native_disabled() -> bool:
    return os.environ.get("SPACELANG_DISABLE_NATIVE", "").strip().lower() in ("1", "true", "yes")


_NEED_NATIVE_JIT = pytest.mark.skipif(
    not _has_cxx() or _native_disabled(),
    reason="C++20 compiler unavailable or SPACELANG_DISABLE_NATIVE=1",
)

# Module-level aliases and type aliases (tested under PEP 563 `from __future__ import annotations`)
RO_ALIAS = sp_hints.unmut
SEAL_ALIAS = sp_hints.freeze
ReadOnlyInts = unmut[IntArray]


# ------------------------------------------------------------------ 1. CPython & PEP 563 Transparency


def test_hints_runtime_transparency_and_type_hints() -> None:
    assert unmut[IntArray] == typing.Annotated[IntArray, "unmut"]
    assert mut[IntArray] == typing.Annotated[IntArray, "mut"]
    assert typing.get_origin(unmut[int]) is typing.Annotated
    assert typing.get_args(unmut[int]) == (int, "unmut")

    arr = IntArray([1, 2, 3])
    assert freeze(arr) is arr

    def sample(src: unmut[IntArray], out: mut[IntArray], scale: unmut[int] = 1) -> int:
        n: unmut[int] = len(src)
        return n * scale + len(out)

    hints = typing.get_type_hints(sample, include_extras=True)
    assert hints["src"] == typing.Annotated[IntArray, "unmut"]
    assert hints["out"] == typing.Annotated[IntArray, "mut"]
    assert hints["scale"] == typing.Annotated[int, "unmut"]
    assert sample(arr, IntArray(), 2) == 6


def test_hints_disable_native_transparency() -> None:
    code = (
        "import typing\n"
        "from spacelang.std import IntArray\n"
        "from spacelang.std.hints import unmut, mut, freeze\n"
        "assert unmut[IntArray] == typing.Annotated[IntArray, 'unmut']\n"
        "assert mut[IntArray] == typing.Annotated[IntArray, 'mut']\n"
        "a = IntArray([4, 5])\n"
        "assert freeze(a) is a\n"
        "def f(src: unmut[IntArray], out: mut[IntArray]) -> int:\n"
        "    for x in src:\n"
        "        out.append(x)\n"
        "    return len(out)\n"
        "out = IntArray()\n"
        "assert f(a, out) == 2 and list(out) == [4, 5]\n"
    )
    env = dict(os.environ)
    env["SPACELANG_DISABLE_NATIVE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


# ------------------------------------------------------------------ 2. Static Frontend Diagnostics


@pytest.mark.parametrize(
    ("src", "expected_fragment", "expected_line"),
    [
        (
            """
            from spacelang.std.hints import unmut
            def f():
                x: unmut[int]
                return 0
            """,
            "uninitialized 'unmut' binding 'x'",
            4,
        ),
        (
            """
            from spacelang.std.hints import unmut, mut
            def f(x: unmut[mut[int]]):
                return x
            """,
            "conflicting 'unmut' and 'mut'",
            3,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f(x: unmut[int]):
                x = x + 1
                return x
            """,
            "cannot reassign unmut binding 'x'",
            4,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f():
                n: unmut[int] = 5
                n += 1
                return n
            """,
            "cannot reassign unmut binding 'n'",
            5,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f():
                n: unmut[int] = 5
                for n in range(3):
                    pass
                return n
            """,
            "cannot reassign unmut binding 'n'",
            5,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f():
                n: unmut[int] = 5
                if (n := 6):
                    return n
                return 0
            """,
            "cannot reassign unmut binding 'n'",
            5,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f():
                n: unmut[int] = 5
                n, m = 1, 2
                return m
            """,
            "cannot reassign unmut binding 'n'",
            5,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f():
                n: unmut[int] = 5
                del n
                return 0
            """,
            "cannot delete unmut binding 'n'",
            5,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f(src: unmut[list]):
                src[0] = 99
                return src
            """,
            "cannot mutate element of unmut container 'src'",
            4,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f(src: unmut[list]):
                src.append(1)
                return src
            """,
            "cannot call mutating method '.append()' on unmut container 'src'",
            4,
        ),
        (
            """
            from spacelang.std.hints import unmut
            def f(src: unmut[list]):
                alias = src
                alias[0] = 7
                return alias
            """,
            "cannot mutate element of unmut container 'src'",
            5,
        ),
        (
            """
            from spacelang.std import view
            from spacelang.std.hints import unmut
            def f(src: unmut[list]):
                v = view(src, 0, 2)
                v[0] = 7
                return v
            """,
            "cannot mutate element of unmut container 'src'",
            6,
        ),
        (
            """
            from spacelang import std
            from spacelang.std.hints import unmut
            def f(src: unmut[list]):
                std.sort(src)
                return src
            """,
            "cannot pass unmut container 'src' to mutating helper 'std.sort'",
            5,
        ),
        (
            """
            from spacelang import std
            from spacelang.std.hints import unmut
            def f(src: unmut[list]):
                std.fill(src, 0)
                return src
            """,
            "cannot pass unmut container 'src' to mutating helper 'std.fill'",
            5,
        ),
        (
            """
            from spacelang.std.hints import unmut, mut
            def mutate(dst: mut[list]):
                dst.append(1)
            def caller(src: unmut[list]):
                mutate(src)
            """,
            "cannot pass unmut value 'src' to mut parameter 'dst' of mutate()",
            6,
        ),
        (
            """
            from spacelang.std.hints import freeze
            def f():
                buf = [1, 2, 3]
                buf = freeze(buf)
                buf.append(4)
                return buf
            """,
            "cannot call mutating method '.append()' on unmut container 'buf'",
            6,
        ),
        (
            """
            from spacelang.std.hints import freeze
            def f():
                buf = [1, 2, 3]
                buf = freeze(buf)
                buf = [4]
                return buf
            """,
            "cannot reassign unmut binding 'buf'",
            6,
        ),
    ],
)
def test_compile_py_static_contract_errors(src: str, expected_fragment: str, expected_line: int) -> None:
    with pytest.raises(ParseError) as exc_info:
        compile_py(src)
    assert expected_fragment in str(exc_info.value)
    assert exc_info.value.line == expected_line


def test_compile_py_annassign_and_per_iteration_unmut_and_user_freeze() -> None:
    # Plain AnnAssign + per-iteration `v: unmut[int] = ...` + rebinding a mutable alias away from `src`
    prog = compile_py(
        """
        from __future__ import annotations
        from spacelang.std.hints import unmut, mut, freeze

        def run_case(src: unmut[list], out: mut[list]) -> int:
            placeholder: int
            n: unmut[int] = len(src)
            alias = src
            alias = [10, 20]
            alias[0] = 99
            buf = [1, 2]
            buf.append(3)
            buf = freeze(buf)
            total = 0
            for i in range(n):
                v: unmut[int] = src[i]
                if v > 0:
                    out.append(v + buf[0])
                total = total + v
            return total + alias[0]

        res_out = []
        ans = run_case([-1, 2, 5], res_out)
        """
    )
    vm = VM(prog)
    vm.run()
    assert vm.globals_["ans"] == (-1 + 2 + 5 + 99)
    assert vm.globals_["res_out"] == [3, 6]

    # `freeze(buf)` lowers away with zero runtime calls to any `freeze` symbol
    assert "freeze" not in prog.names
    assert "unmut" not in prog.names
    assert "mut" not in prog.names

    # User-defined `def freeze(x): return x + 1` must NOT be hijacked
    user_prog = compile_py(
        """
        def freeze(x):
            return x + 10
        y = freeze(5)
        """
    )
    user_vm = VM(user_prog)
    user_vm.run()
    assert user_vm.globals_["y"] == 15


def test_peephole_preserves_mutability_metadata_and_5_engine_equivalence() -> None:
    src = """
from spacelang.std import IntArray
from spacelang.std.hints import unmut, mut, freeze

def compute(src: unmut[IntArray], out: mut[IntArray]) -> int:
    tbl = IntArray([10, 20, 30])
    tbl = freeze(tbl)
    n: unmut[int] = len(src)
    acc = 0
    for i in range(n):
        v = src[i]
        if v > 0:
            out.append(v + tbl[i % 3])
            acc = acc + v
    return acc

a = IntArray([1, -2, 3, 4])
b = IntArray()
ans = compute(a, b)
print(ans, len(b), b[0], b[1], b[2])
"""
    prog = compile_py(src)
    assert 0 in prog.mutability_meta
    meta = prog.mutability_meta[0]
    assert 0 in meta.unmut_params
    assert 1 in meta.mut_params
    assert 0 in meta.deep_unmut_locals

    opt = optimize_program(prog, constant_pool=False)
    assert opt.mutability_meta == prog.mutability_meta

    # Behavioral equivalence against unannotated version across Python & C++20 VM engines (zero VM drift)
    plain_src = """
from spacelang.std import IntArray

def compute(src, out):
    tbl = IntArray([10, 20, 30])
    n = len(src)
    acc = 0
    for i in range(n):
        v = src[i]
        if v > 0:
            out.append(v + tbl[i % 3])
            acc = acc + v
    return acc

a = IntArray([1, -2, 3, 4])
b = IntArray()
ans = compute(a, b)
print(ans, len(b), b[0], b[1], b[2])
"""
    plain_prog = compile_py(plain_src)
    engines = ("py", "cpp") if _cpp_sandbox_available() else ("py",)
    for eng in engines:
        ver = verify_behavioral(plain_prog, prog, engine=eng)
        assert ver["ok"] is True, f"engine={eng}: {ver}"


def test_freeze_distinct_alias_mutation_withholds_deep_unmut() -> None:
    prog = compile_py(
        """
        from spacelang.std import IntArray
        from spacelang.std.hints import freeze

        def f():
            buf = IntArray([1, 2, 3])
            table = freeze(buf)
            buf.append(4)
            return len(table)
        """
    )
    meta = prog.mutability_meta[0]
    # `table` is still an immutable binding (in unmut_locals), but NOT in deep_unmut_locals
    assert len(meta.unmut_locals) == 1
    assert len(meta.deep_unmut_locals) == 0


# ------------------------------------------------------------------ 3. @spacelang.jit Integration & AOT Uplift


def test_jit_rejects_static_contract_violations_with_aliases(tmp_path: Path) -> None:
    seal = sp_hints.freeze

    with pytest.raises(AOTError, match="cannot mutate element of unmut container"):
        @jit(lazy=True, cache_dir=tmp_path)
        def bad_write(src: RO_ALIAS[IntArray]) -> int:
            src[0] = 42
            return src[0]

    with pytest.raises(AOTError, match="cannot mutate element of unmut container"):
        @jit(lazy=True, cache_dir=tmp_path)
        def bad_type_alias_write(src: ReadOnlyInts) -> int:
            src[0] = 42
            return src[0]

    with pytest.raises(AOTError, match="cannot reassign unmut binding"):
        @jit(lazy=True, cache_dir=tmp_path)
        def bad_rebind(n: RO_ALIAS[int]) -> int:
            n = n + 1
            return n

    with pytest.raises(AOTError, match="cannot call mutating method"):
        @jit(lazy=True, cache_dir=tmp_path)
        def bad_freeze_mutate() -> int:
            b = IntArray(3, 1)
            b = seal(b)
            b.append(2)
            return len(b)

    with pytest.raises(AOTError, match="cannot call mutating method"):
        @jit(lazy=True, cache_dir=tmp_path)
        def bad_mod_freeze_mutate() -> int:
            b = IntArray(3, 1)
            b = SEAL_ALIAS(b)
            b.append(2)
            return len(b)

    with pytest.raises(AOTError, match="conflicting 'unmut' and 'mut'"):
        @jit(lazy=True, cache_dir=tmp_path)
        def bad_conflict(src: unmut[mut[IntArray]]) -> int:
            return len(src)


def test_jit_mutability_cache_key_invalidation(tmp_path: Path) -> None:
    # Pure-Python / Stage 0 portable: toggling `unmut` on identical bodies must produce distinct cache payloads.
    @jit(lazy=True, cache_dir=tmp_path)
    def same_mut(src: IntArray, out: IntArray) -> int:
        for i in range(len(src)):
            v = src[i]
            if v > 0:
                out.append(v)
        return len(out)

    @jit(lazy=True, cache_dir=tmp_path)
    def same_unmut(src: unmut[IntArray], out: mut[IntArray]) -> int:
        for i in range(len(src)):
            v = src[i]
            if v > 0:
                out.append(v)
        return len(out)

    sig = tuple(same_mut._annotated_types)
    assert sig == tuple(same_unmut._annotated_types)
    assert same_mut._build_cache_payload(sig) != same_unmut._build_cache_payload(sig)


@pytest.mark.slow
@_NEED_NATIVE_JIT
def test_jit_pep563_specialization_and_cache_invalidation(jit_cache_dir: Path) -> None:
    # Because this test module has `from __future__ import annotations`, annotations are strings!
    @jit(lazy=False, strict=True, cache_dir=jit_cache_dir)
    def sum_ro(src: unmut[IntArray], scale: unmut[int]) -> int:
        acc = 0
        for i in range(len(src)):
            acc = acc + src[i] * scale
        return acc

    rep = sum_ro.report()
    assert rep["compiled"] is True
    assert rep["signature"] == ["int_buf", "int64"]
    assert rep["unboxed"] is True
    assert rep["bce_active"] is True
    assert rep["unmut_params"] == [0, 1]
    assert rep["readonly_pure"] is True
    assert rep["alias_guard_active"] is False

    cpp = sum_ro.inspect_cpp()
    assert "const std::int64_t* SP_RESTRICT" in cpp
    assert "sp::JitMutationGuard" not in cpp

    if sp_std.USING_NATIVE:
        xs = IntArray([1, 2, 3, 4, 5])
        assert sum_ro(xs, 3) == 45
        # Verify checked-i64 overflow fallback still works cleanly on readonly_pure functions!
        big_xs = IntArray([1 << 62, 1 << 62])
        assert sum_ro(big_xs, 4) == (1 << 62) * 8


@pytest.mark.slow
@_NEED_NATIVE_JIT
def test_jit_multibuffer_bce_hoisting_refresh_elision_and_dynamic_aliasing(jit_cache_dir: Path) -> None:
    @jit(lazy=False, strict=True, cache_dir=jit_cache_dir)
    def filter_pos_plain(src: IntArray, out: IntArray) -> int:
        for i in range(len(src)):
            v = src[i]
            if v > 0:
                out.append(v)
        return len(out)

    @jit(lazy=False, strict=True, cache_dir=jit_cache_dir)
    def filter_pos_unmut(src: unmut[IntArray], out: mut[IntArray]) -> int:
        for i in range(len(src)):
            v = src[i]
            if v > 0:
                out.append(v)
        return len(out)

    rep_plain = filter_pos_plain.report()
    rep_unmut = filter_pos_unmut.report()
    assert rep_plain["bce_active"] is False
    assert rep_unmut["bce_active"] is True
    assert rep_unmut["bce_elided_count"] >= 1
    assert rep_unmut["alias_guard_active"] is True
    assert rep_unmut["readonly_pure"] is False

    cpp_unmut = filter_pos_unmut.inspect_cpp()
    assert "template <bool SpNoAlias" in cpp_unmut
    assert "sp::bufs_may_alias(" in cpp_unmut
    assert "const std::int64_t* SP_RESTRICT" in cpp_unmut
    assert "if constexpr (!SpNoAlias) sp::refresh_buf_span(g_std_capi, l_0);" in cpp_unmut

    if sp_std.USING_NATIVE:
        # 1. Disjoint fast path
        src = IntArray([-3, 1, 0, 4, -2, 9])
        out = IntArray()
        assert filter_pos_unmut(src, out) == 3
        assert out.to_list() == [1, 4, 9]

        # 2. Identical-buffer dynamic aliasing `f(a, a)` with resizing `out.append(...)`:
        #    must match CPython with ZERO spurious BufferError!
        alias_py = IntArray([-3, 1, 0, 4, -2, 9])
        alias_jit = IntArray([-3, 1, 0, 4, -2, 9])
        assert filter_pos_unmut(alias_jit, alias_jit) == filter_pos_unmut.__wrapped__(alias_py, alias_py)
        assert alias_jit.to_list() == alias_py.to_list()

        # 3. Empty identical buffer `f(empty, empty)` (tests py_obj identity check when len == 0)
        empty_a = IntArray()
        assert filter_pos_unmut(empty_a, empty_a) == 0
        assert empty_a.to_list() == []

        # 4. Overlapping sliced views (`IntView`) at -O3 where `out` writes in place over overlapping range!
        @jit(lazy=False, strict=True, opt_level=3, cache_dir=jit_cache_dir)
        def shift_add(src: unmut[IntArray], dst: mut[IntArray]) -> int:
            n: unmut[int] = len(src)
            for i in range(n):
                dst[i] = src[i] + 1
            return n

        assert shift_add.report()["alias_guard_active"] is True
        base_py = IntArray([10, 20, 30, 40, 50])
        base_jit = IntArray([10, 20, 30, 40, 50])
        v_src_py = view(base_py, 0, 4)
        v_dst_py = view(base_py, 1, 5)
        v_src_jit = view(base_jit, 0, 4)
        v_dst_jit = view(base_jit, 1, 5)
        assert shift_add(v_src_jit, v_dst_jit) == shift_add.__wrapped__(v_src_py, v_dst_py)
        assert base_jit.to_list() == base_py.to_list()

    # 5. Overlapping PEP 3118 `memoryview` slices on a bytearray (`ByteBuffer` / `BYTE_BUF`)
    #    (uses stdlib bytearray + memoryview, so it runs even when USING_NATIVE is False)
    @jit(lazy=False, strict=True, cache_dir=jit_cache_dir)
    def shift_bytes(src: unmut[ByteBuffer], dst: mut[ByteBuffer]) -> int:
        n: unmut[int] = len(src)
        for i in range(n):
            dst[i] = (src[i] + 1) & 255
        return n

    ba_py = bytearray([1, 2, 3, 4, 5])
    ba_jit = bytearray([1, 2, 3, 4, 5])
    mv_src_py, mv_dst_py = memoryview(ba_py)[0:4], memoryview(ba_py)[1:5]
    mv_src_jit, mv_dst_jit = memoryview(ba_jit)[0:4], memoryview(ba_jit)[1:5]
    try:
        assert shift_bytes(mv_src_jit, mv_dst_jit) == shift_bytes.__wrapped__(mv_src_py, mv_dst_py)
        assert ba_jit == ba_py
    finally:
        mv_src_py.release()
        mv_dst_py.release()
        mv_src_jit.release()
        mv_dst_jit.release()


@pytest.mark.slow
@_NEED_NATIVE_JIT
def test_jit_for_x_in_unmut_buf_with_out_append_and_freeze_lut(jit_cache_dir: Path) -> None:
    @jit(lazy=False, strict=True, cache_dir=jit_cache_dir)
    def filter_iter_unmut(src: unmut[IntArray], out: mut[IntArray]) -> int:
        for x in src:
            if x > 0:
                out.append(x * 2)
        return len(out)

    rep = filter_iter_unmut.report()
    assert rep["unboxed_buf_loops"] == 1
    assert rep["bce_active"] is True
    assert rep["alias_guard_active"] is True

    @jit(lazy=False, strict=True, cache_dir=jit_cache_dir)
    def copy_neg_as_pos(src: unmut[IntArray], out: mut[IntArray]) -> int:
        for x in src:
            if x < 0:
                out.append(-x)
        return len(out)

    # Locally frozen lookup table: unconditionally disjoint from `out` (zero runtime alias guard needed!)
    @jit(lazy=False, strict=True, cache_dir=jit_cache_dir)
    def lut_transform(n: int, out: mut[IntArray]) -> int:
        tbl = IntArray(8, 0)
        for k in range(8):
            tbl[k] = k * k + 1
        tbl = freeze(tbl)
        for i in range(n):
            out.append(tbl[i & 7])
        return len(out)

    lut_rep = lut_transform.report()
    assert lut_rep["compiled"] is True
    assert lut_rep["alias_guard_active"] is False
    lut_cpp = lut_transform.inspect_cpp()
    assert "sp::refresh_buf_span(g_std_capi, l_2);" not in lut_cpp

    if sp_std.USING_NATIVE:
        # Disjoint call
        out = IntArray()
        assert filter_iter_unmut(IntArray([-1, 3, 0, 5]), out) == 2
        assert out.to_list() == [6, 10]

        # Aliasing call `f(a, a)`: exercises SpNoAlias=false safely without spurious BufferError
        b_py = IntArray([-5, 1, -2])
        b_jit = IntArray([-5, 1, -2])
        assert copy_neg_as_pos(b_jit, b_jit) == copy_neg_as_pos.__wrapped__(b_py, b_py)
        assert b_jit.to_list() == b_py.to_list()

        lut_out = IntArray()
        assert lut_transform(10, lut_out) == 10
        assert lut_out.to_list() == [(i & 7) ** 2 + 1 for i in range(10)]


def test_standalone_aot_emits_const_restrict_for_unmut() -> None:
    prog = compile_py(
        """
        from spacelang.std import IntArray
        from spacelang.std.hints import unmut, mut

        def filter_pos(src: unmut[IntArray], out: mut[IntArray]) -> int:
            for i in range(len(src)):
                v = src[i]
                if v > 0:
                    out.append(v)
            return len(out)

        a = IntArray([-2, 3, 5, -1])
        b = IntArray()
        print(filter_pos(a, b))
        """
    )
    cg = emit_cpp(prog, AOTOptions(target="standalone", int_mode="checked"))
    assert "const std::int64_t* SP_RESTRICT" in cg.cpp_source
    assert "sp::bufs_may_alias(" in cg.cpp_source


def test_call_user_alias_guard_single_evaluation_codegen() -> None:
    # Two CALL_USER sites in the same function with coerced arguments (float/int -> ValType.ANY)
    # and alias-guarded IntArray params: each argument expression must be bound once into a
    # scoped `sp_ca_<i>` temporary before `sp::bufs_may_alias(...)` and `sp_fn_<id><true/false>(...)`.
    prog = compile_py(
        """
        from spacelang.std import IntArray
        from spacelang.std.hints import unmut, mut

        def filter_pos(src: unmut[IntArray], out: mut[IntArray], bias: unmut[float]) -> int:
            for i in range(len(src)):
                v = src[i]
                if v > 0:
                    out.append(v + int(bias))
            return len(out)

        def driver():
            a = IntArray([-2, 3, 5, -1])
            b = IntArray()
            r1 = filter_pos(a, b, 1.5)
            r2 = filter_pos(a, b, 2)
            return r1 + r2

        print(driver())
        """
    )

    cg_standalone = emit_cpp(prog, AOTOptions(target="standalone", int_mode="checked"))
    cpp_standalone = cg_standalone.cpp_source
    assert "sp::Rc<sp::IntArrayObj> sp_ca_0 = " in cpp_standalone
    assert "sp::Rc<sp::IntArrayObj> sp_ca_1 = " in cpp_standalone
    assert "sp::Value sp_ca_2 = sp::Value::from_float(" in cpp_standalone
    assert "sp::Value sp_ca_2 = sp::Value::from_int(" in cpp_standalone
    assert cpp_standalone.count("sp::Value::from_float(") == 1
    assert "sp::bufs_may_alias(sp_ca_0, sp_ca_1)" in cpp_standalone
    assert "sp_fn_0<true>(std::move(sp_ca_0), std::move(sp_ca_1), std::move(sp_ca_2))" in cpp_standalone
    assert "sp_fn_0<false>(std::move(sp_ca_0), std::move(sp_ca_1), std::move(sp_ca_2))" in cpp_standalone

    if sp_std.USING_NATIVE:
        cg_pyext = emit_cpp(prog, AOTOptions(target="pyext", int_mode="checked"))
        cpp_pyext = cg_pyext.cpp_source
        assert "sp::BufSpan<std::int64_t> sp_ca_0 = " in cpp_pyext
        assert "sp::BufSpan<std::int64_t> sp_ca_1 = " in cpp_pyext
        assert "sp::Value sp_ca_2 = sp::Value::from_float(" in cpp_pyext
        assert "sp::Value sp_ca_2 = sp::Value::from_int(" in cpp_pyext
        assert cpp_pyext.count("sp::Value::from_float(") == 1
        assert "sp::bufs_may_alias(sp_ca_0, sp_ca_1)" in cpp_pyext
        assert "sp_fn_0<true>(std::move(sp_ca_0), std::move(sp_ca_1), std::move(sp_ca_2))" in cpp_pyext
        assert "sp_fn_0<false>(std::move(sp_ca_0), std::move(sp_ca_1), std::move(sp_ca_2))" in cpp_pyext


@pytest.mark.slow
@_NEED_NATIVE_JIT
def test_call_user_alias_guard_builds_and_runs_cleanly(tmp_path: Path) -> None:
    if not sp_std.USING_NATIVE:
        pytest.skip("requires native spacelang._spacelang_std")
    from spacelang.aot import default_output_path, load_pyext_module

    prog = compile_py(
        """
        from spacelang.std import IntArray
        from spacelang.std.hints import unmut, mut

        def filter_pos(src: unmut[IntArray], out: mut[IntArray], bias: unmut[float]) -> int:
            for i in range(len(src)):
                v = src[i]
                if v > 0:
                    out.append(v + int(bias))
            return len(out)

        def driver():
            a = IntArray([-2, 3, 5, -1])
            b = IntArray()
            disjoint_count = filter_pos(a, b, 1.5)
            same = IntArray([-4, 1, 2])
            aliased_count = filter_pos(same, same, 2)
            return (disjoint_count, b.to_list(), aliased_count, same.to_list())

        result = driver()
        """
    )
    out_path = default_output_path("sp_unmut_call_user_guard", "pyext", tmp_path)
    res = build_aot(
        prog,
        AOTOptions(
            target="pyext",
            int_mode="checked",
            output_path=out_path,
            module_name="sp_unmut_call_user_guard",
        ),
    )
    assert res.warnings == [], f"unexpected warnings: {res.warnings}"
    assert "sp::bufs_may_alias(sp_ca_0, sp_ca_1)" in res.cpp_source
    mod = load_pyext_module(out_path, "sp_unmut_call_user_guard")
    _, globs = mod.run()
    assert globs["result"] == (2, [4, 6], 5, [-4, 1, 2, 3, 4])
