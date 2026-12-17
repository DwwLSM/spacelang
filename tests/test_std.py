"""Tests for Milestone 3B: `spacelang.std`, `_spacelang_std`, `_pyfallback`, `ModuleID.STD`, and AOT parity."""

from __future__ import annotations

import gc
import io
import math
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from spacelang import compile_py
from spacelang.aot.driver import AOTOptions, build_aot
from spacelang.equivalence import SandboxConfig, select_backend, verify_behavioral
from spacelang.errors import ParseError, SandboxAbort
from spacelang.std import _pyfallback, hints
import spacelang.std as sp_std
from spacelang.vm_py import VM as PyVM

try:
    from spacelang import _spacelang_std as _native_std  # type: ignore[attr-defined]
    HAS_NATIVE_STD = True
except ImportError:
    _native_std = None
    HAS_NATIVE_STD = False

try:
    from spacelang.vm_cpp import VM as CppVM
    HAS_CPP_VM = True
except ImportError:
    CppVM = None  # type: ignore[assignment]
    HAS_CPP_VM = False


def _has_cxx() -> bool:
    from spacelang.aot.driver import _resolve_cxx_argv
    try:
        _resolve_cxx_argv()
        return True
    except Exception:
        return False


BACKENDS = [pytest.param(_pyfallback, id="pyfallback")]
if HAS_NATIVE_STD:
    BACKENDS.append(pytest.param(_native_std, id="native"))


@pytest.mark.parametrize("mod", BACKENDS)
def test_std_containers_views_and_export_count_guard(mod) -> None:
    ia = mod.IntArray([3, 1, 4, 1, 5])
    assert len(ia) == 5
    assert ia[0] == 3 and ia[-1] == 5
    assert ia[1:4].to_list() == [1, 4, 1]
    ia[2] = 9
    assert ia.to_list() == [3, 1, 9, 1, 5]

    # Zero-copy view mutates parent and locks resizing with BufferError.
    v = mod.view(ia, 1, 4)
    assert len(v) == 3
    assert v.to_list() == [1, 9, 1]
    v[1] = 2
    assert ia[2] == 2
    assert v == mod.IntArray([1, 2, 1])

    with pytest.raises(BufferError):
        ia.append(7)
    with pytest.raises(BufferError):
        ia.extend([7, 8])
    with pytest.raises(BufferError):
        ia.pop()
    with pytest.raises(BufferError):
        ia.clear()
    with pytest.raises(BufferError):
        ia.resize(10)

    # Sub-view shares the same owner lock.
    sv = mod.view(v, 1, 3)
    assert sv.to_list() == [2, 1]
    del v
    gc.collect()
    with pytest.raises(BufferError):
        ia.append(7)
    del sv
    gc.collect()

    # Once all views are released, resizing succeeds again.
    ia.append(7)
    assert ia.to_list() == [3, 1, 2, 1, 5, 7]
    assert ia.pop() == 7
    ia.resize(3)
    assert ia.to_list() == [3, 1, 2]
    ia.resize(5, 9)
    assert ia.to_list() == [3, 1, 2, 9, 9]
    ia.extend(ia)
    assert len(ia) == 10

    # FloatArray & ByteBuffer basics.
    fa = mod.FloatArray([2.5, 0.5, 1.5])
    assert fa.copy() == fa
    mod.sort(fa)
    assert fa.to_list() == [0.5, 1.5, 2.5]

    bb = mod.ByteBuffer(b"abc")
    assert bb.to_bytes() == b"abc"
    bv = mod.view(bb, 1, 3)
    assert bv.to_bytes() == b"bc"
    bv[0] = ord("Z")
    assert bb.to_bytes() == b"aZc"
    del bv
    gc.collect()


@pytest.mark.skipif(not HAS_NATIVE_STD, reason="_spacelang_std extension not built")
def test_std_native_pep3118_memoryview_and_pycapsule() -> None:
    ia = _native_std.IntArray([10, 20, 30, 40])
    mv = memoryview(ia)
    assert mv.format == "q"
    assert mv.shape == (4,)
    assert mv.itemsize == 8
    assert mv.tolist() == [10, 20, 30, 40]
    mv[1] = 99
    assert ia[1] == 99

    # Active memoryview must prevent resizing via BufferError.
    with pytest.raises(BufferError):
        ia.append(50)
    mv.release()
    ia.append(50)
    assert ia.to_list() == [10, 99, 30, 40, 50]

    # View also exports PEP 3118 buffer.
    v = _native_std.view(ia, 1, 4)
    mv2 = memoryview(v)
    assert mv2.shape == (3,)
    assert mv2.tolist() == [99, 30, 40]
    mv2.release()
    del v

    # PyCapsule C-API is exported under the documented name.
    assert hasattr(_native_std, "_C_API")
    assert type(_native_std._C_API).__name__ == "PyCapsule"


@pytest.mark.parametrize("mod", BACKENDS)
def test_std_kernels_bits_math_and_rng_parity(mod) -> None:
    ia = mod.IntArray([5, -2, 10, -2, 7])
    ib = mod.IntArray([1, 2, 3, 4, 5])
    assert mod.sum(ia) == 18
    assert mod.dot(ia, ib) == 58
    assert mod.min(ia) == -2
    assert mod.max(ia) == 10
    assert mod.argmin(ia) == 1
    assert mod.argmax(ia) == 2
    assert mod.prefix_sum(ia).to_list() == [5, 3, 13, 11, 18]
    mod.sort(ia)
    assert ia.to_list() == [-2, -2, 5, 7, 10]
    assert mod.lower_bound(ia, 5) == 2
    assert mod.lower_bound(ia, 6) == 3
    mod.fill(ia, 4)
    assert ia.to_list() == [4, 4, 4, 4, 4]

    # Overflow promotion on Python sum() / dot() for IntArray.
    big = mod.IntArray([(1 << 63) - 1, (1 << 63) - 1])
    assert mod.sum(big) == 2 * ((1 << 63) - 1)

    # Float kernels + NaN-safe sort.
    fa = mod.FloatArray([3.0, float("nan"), 1.0, 2.0])
    mod.sort(fa)
    assert fa[0] == 1.0 and fa[1] == 2.0 and fa[2] == 3.0 and math.isnan(fa[3])
    assert mod.dot(mod.FloatArray([1.5, 2.0]), mod.FloatArray([4.0, 3.0])) == pytest.approx(12.0)

    # Bit primitives (D3: popcount raises ValueError on negative).
    assert mod.popcount(0) == 0
    assert mod.popcount(0xF0F0) == 8
    assert mod.popcount((1 << 100) - 1) == 100
    with pytest.raises(ValueError):
        mod.popcount(-1)
    assert mod.clz(0) == 64
    assert mod.clz(1) == 63
    assert mod.clz(1 << 63) == 0
    assert mod.ctz(0) == 64
    assert mod.ctz(1) == 0
    assert mod.ctz(1 << 63) == 63
    assert mod.rotl64(0x8000000000000001, 1) == 3
    assert mod.rotr64(3, 1) == 0x8000000000000001

    # Math primitives.
    assert mod.gcd(48, 18) == 6
    assert mod.gcd(-48, 18) == 6
    assert mod.isqrt(0) == 0
    assert mod.isqrt((1 << 64) - 1) == 4294967295
    assert mod.powmod(2, 10, 1000) == 24
    assert mod.powmod(-2, 3, 5) == 2
    assert mod.powmod(5, 0, 1) == 0
    assert mod.is_prime(2) is True
    assert mod.is_prime(561) is False
    assert mod.is_prime(1000000007) is True
    assert mod.is_prime((1 << 64) - 59) is True
    assert mod.is_prime(-7) is False

    # Empty errors.
    with pytest.raises(ValueError):
        mod.min(mod.IntArray())
    with pytest.raises(ValueError):
        mod.dot(mod.IntArray([1, 2]), mod.IntArray([1]))

    # Hints transparency.
    assert hints.likely(1) is True
    assert hints.unlikely(0) is False
    assert list(hints.unroll(4)) == [0, 1, 2, 3]


@pytest.mark.skipif(not HAS_NATIVE_STD, reason="_spacelang_std extension not built")
def test_std_native_vs_pyfallback_fastrng_bit_identical() -> None:
    r_nat = _native_std.FastRng(123456789)
    r_py = _pyfallback.FastRng(123456789)
    for _ in range(32):
        assert r_nat.next_u64() == r_py.next_u64()
    for _ in range(16):
        assert r_nat.next_f64() == r_py.next_f64()
    for _ in range(32):
        assert r_nat.randint(-100, 100) == r_py.randint(-100, 100)


_STD_MODULE_ID_5_DEMO_SRC = (
    "import spacelang.std as std\n"
    "from spacelang.std import IntArray, FloatArray, dot, view, powmod, is_prime, clz, ctz, popcount\n"
    "from spacelang.std.hints import likely, unlikely, unroll\n"
    "a = IntArray([5, 1, 4, 2, 3])\n"
    "v = view(a, 1, 4)\n"
    "std.sort(v)\n"
    "s = std.sum(a)\n"
    "b = IntArray([1, 2, 3, 4, 5])\n"
    "d = dot(a, b)\n"
    "fa = FloatArray([1.5, 2.5, 3.5])\n"
    "ps = std.prefix_sum(fa)\n"
    "acc = 0\n"
    "for i in unroll(4):\n"
    "    if likely(i < 3):\n"
    "        acc = acc + i\n"
    "    if unlikely(i == 3):\n"
    "        acc = acc + 10\n"
    "rng = std.FastRng(42)\n"
    "r0 = rng.randint(1, 100)\n"
    "r1 = rng.randint(1, 100)\n"
    "print(a.to_list(), s, d, ps.to_list(), acc, powmod(2, 10, 1000), is_prime(1000000007), clz(0), ctz(8), popcount(255), r0, r1)\n"
)


def test_std_module_id_5_across_vms_and_sandbox() -> None:
    prog = compile_py(_STD_MODULE_ID_5_DEMO_SRC)

    # 1. PyVM
    buf_py = io.StringIO()
    with redirect_stdout(buf_py):
        PyVM(prog).run()
    expected = buf_py.getvalue()
    assert expected.startswith("[5, 1, 2, 4, 3] 15 44 [1.5, 4.0, 7.5] 13 24 True 64 3 8 ")

    # 2. CppVM
    if HAS_CPP_VM:
        buf_cpp = io.StringIO()
        with redirect_stdout(buf_cpp):
            CppVM(prog).run()
        assert buf_cpp.getvalue() == expected

    # 3. Dual-engine sandbox + verify_behavioral parity
    for eng in (["py", "cpp"] if HAS_CPP_VM else ["py"]):
        backend = select_backend(eng)
        out = backend.run_toplevel(prog, config=SandboxConfig(max_steps=50_000, max_seq_len=1000))
        assert out.ok is True, (eng, out)
        assert out.stdout == expected

        # Sandbox resource limits must block huge IntArray / resize / unroll allocations.
        for bomb in (
            "import spacelang.std as std\nx = std.IntArray(100000)\n",
            "import spacelang.std as std\nx = std.IntArray(5)\nx.resize(100000)\n",
            "from spacelang.std.hints import unroll\nx = unroll(100000)\n",
        ):
            out_b = backend.run_toplevel(compile_py(bomb), config=SandboxConfig(max_seq_len=500))
            assert out_b.ok is False and out_b.abort_code == "resource_limit", (eng, bomb, out_b)

    # 4. Bare `import spacelang.std` without alias gives helpful ParseError.
    with pytest.raises(ParseError, match="import spacelang.std as"):
        compile_py("import spacelang.std\n")

    # 5. verify_behavioral accepts equivalent spacelang.std programs on both backends.
    cand_src = (
        "def dot_sum(n):\n"
        "    if n < 0:\n"
        "        return 0\n"
        "    from spacelang import std\n"
        "    a = std.IntArray(n, 2)\n"
        "    b = std.IntArray(n, 3)\n"
        "    return std.dot(a, b)\n"
        "print(dot_sum(5))\n"
    )
    ref_src = (
        "def dot_sum(n):\n"
        "    if n < 0:\n"
        "        return 0\n"
        "    return 6 * n\n"
        "print(dot_sum(5))\n"
    )
    verdict = verify_behavioral(compile_py(ref_src), compile_py(cand_src))
    assert verdict["ok"] is True, verdict


@pytest.mark.slow
@pytest.mark.skipif(not _has_cxx(), reason="C++20 compiler not available")
def test_std_module_id_5_aot_standalone_and_pyext(tmp_path: Path, aot_builder) -> None:
    prog = compile_py(_STD_MODULE_ID_5_DEMO_SRC)
    buf_py = io.StringIO()
    with redirect_stdout(buf_py):
        PyVM(prog).run()
    expected = buf_py.getvalue()

    # 1. Standalone AOT parity
    out_exe = tmp_path / ("std_demo.exe" if os.name == "nt" else "std_demo")
    res = aot_builder(prog, AOTOptions(target="standalone", output_path=out_exe))
    assert res.output_path == out_exe
    proc = subprocess.run(
        [str(out_exe)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == expected

    # 2. pyext AOT also runs ModuleID.STD = 5 cleanly.
    from spacelang.aot.driver import default_output_path, load_pyext_module

    pyext_out = default_output_path("std_pyext", "pyext", tmp_path)
    pyext_res = aot_builder(prog, AOTOptions(target="pyext", output_path=pyext_out))
    assert pyext_res.output_path is not None
    ext_mod = load_pyext_module(pyext_res.output_path, pyext_res.module_name)
    buf_ext = io.StringIO()
    with redirect_stdout(buf_ext):
        ext_mod.run()
    assert buf_ext.getvalue() == expected


def test_std_disable_native_env_switch() -> None:
    env = dict(os.environ)
    env["SPACELANG_DISABLE_NATIVE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", "import spacelang.std as s; assert s.USING_NATIVE is False; print(s.popcount(7))"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "3"
    if HAS_NATIVE_STD:
        assert sp_std.USING_NATIVE is True


def test_m5_lexer_native_vs_stage0_parity_and_errors(monkeypatch) -> None:
    from spacelang.encoder import encode
    from spacelang.errors import LexError
    from spacelang.lexer import tokenize
    from spacelang.pyfront import compile_py

    spc_path = Path(__file__).resolve().parents[1] / "native" / "spc.py"
    spc_sp = encode(compile_py(spc_path.read_text(encoding="utf-8")))

    valid_cases = [
        "",
        "\n",
        "\r\n",
        "   ",
        "  \n   \n",
        "  \n   ",
        " \r\n\r\n   \r\n",
        " \r\n  ",
        spc_sp,
    ]
    for src in valid_cases:
        monkeypatch.delenv("SPACELANG_DISABLE_NATIVE", raising=False)
        nat = tokenize(src)
        monkeypatch.setenv("SPACELANG_DISABLE_NATIVE", "1")
        py = tokenize(src)
        assert nat == py

    bad_cases = [
        "\r",
        " \r ",
        " \r\n\r",
        " \t\n",
        "  \na\n",
        "x\r",
        " \r\n 世\n",
    ]
    for bad in bad_cases:
        monkeypatch.delenv("SPACELANG_DISABLE_NATIVE", raising=False)
        with pytest.raises(LexError) as exc_nat:
            tokenize(bad)
        monkeypatch.setenv("SPACELANG_DISABLE_NATIVE", "1")
        with pytest.raises(LexError) as exc_py:
            tokenize(bad)
        assert (exc_nat.value.line, exc_nat.value.ip, exc_nat.value.msg) == (
            exc_py.value.line,
            exc_py.value.ip,
            exc_py.value.msg,
        )
