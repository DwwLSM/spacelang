from __future__ import annotations

import io
from pathlib import Path
import sys
from contextlib import redirect_stdout

import pytest

from spacelang.aot import (
    AOTError,
    AOTOptions,
    build_aot,
    default_output_path,
    emit_cpp,
    find_cxx_compiler,
    load_pyext_module,
    run_aot_cached,
)
from spacelang.asm import assemble
from spacelang.encoder import encode
from spacelang.main import main as cli_main
from spacelang.pyfront import compile_py
from spacelang.vm_py import VM as PythonVM

try:
    from spacelang.vm_cpp import VM as CppVM
except ImportError:  # pragma: no cover
    CppVM = None


def _has_cxx() -> bool:
    try:
        find_cxx_compiler()
        return True
    except AOTError:
        return False


needs_cxx = pytest.mark.skipif(not _has_cxx(), reason="no C++ compiler available")


def _build_and_load_pyext(
    program,
    tmp_path: Path,
    *,
    mod_name: str,
    int_mode: str = "checked",
    std: str = "c++17",
):
    out_path = default_output_path(mod_name, "pyext", tmp_path)
    res = build_aot(
        program,
        AOTOptions(
            target="pyext",
            int_mode=int_mode,
            std=std,
            output_path=out_path,
            emit_cpp_path=tmp_path / f"{mod_name}.cpp",
            module_name=mod_name,
        ),
    )
    assert res.warnings == [], f"unexpected pyext C++ warnings: {res.warnings}"
    return load_pyext_module(out_path, mod_name), res


def test_aot_pyext_rejects_unstructured_jump_into_try():
    bad_try = assemble(
        """
        PUSH_INT 0
        JZ inside
        TRY catch_l 0
        .label inside
        PUSH_INT 1
        END_TRY
        .label catch_l
        PUSH_INT 2
        END_TRY
        HALT
        """
    )
    with pytest.raises(AOTError, match="unstructured jump"):
        emit_cpp(bad_try, AOTOptions(target="pyext", optimize_ir=False))


@needs_cxx
def test_aot_pyext_bigints_checked_vs_fast_i64(tmp_path: Path):
    big_src = (
        "a = 1 << 100\n"
        "b = 2 ** 100\n"
        "c = (1 << 62) * (1 << 62)\n"
        "d = int('9' * 40) + 1\n"
        "e = (9223372036854775807 + 1) * 3\n"
        "total = 0\n"
        "for i in range(100):\n"
        "    total = total + i\n"
        "result = (a == b, a, c, d, e, total)\n"
    )
    program = compile_py(big_src)
    py_vm = PythonVM(program)
    py_vm.run()
    expected = py_vm.globals_["result"]

    mod, res = _build_and_load_pyext(program, tmp_path, mod_name="sp_test_bigints", int_mode="checked")
    # Checked pyext still unboxes bounded range loops!
    assert res.unboxed_range_loops >= 1
    _, aot_globals = mod.run()
    assert aot_globals["result"] == expected

    # fast-i64 pyext unboxes recursive fib to raw std::int64_t and exposes call_fn!
    fib_src = (
        "def fib(n):\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
        "result = fib(25)\n"
    )
    fib_prog = compile_py(fib_src)
    fib_mod, fib_res = _build_and_load_pyext(fib_prog, tmp_path, mod_name="sp_test_fib_fast", int_mode="fast-i64")
    assert "static std::int64_t sp_fn_0(std::int64_t p_0)" in fib_res.cpp_source
    _, fib_globals = fib_mod.run()
    assert fib_globals["result"] == 75025
    assert fib_mod.call_fn(0, 20) == 6765


@needs_cxx
def test_aot_pyext_modules_decorators_walrus_and_closures(tmp_path: Path):
    src = (
        "import math\n"
        "import re\n"
        "\n"
        "def memoize(fn):\n"
        "    cache = {}\n"
        "    def wrapped(n):\n"
        "        if n in cache:\n"
        "            return cache[n]\n"
        "        val = fn(n)\n"
        "        cache[n] = val\n"
        "        return val\n"
        "    return wrapped\n"
        "\n"
        "@memoize\n"
        "def fib(n):\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
        "\n"
        "def pack(a, b=10, *args, **kwargs):\n"
        "    return (a, b, args, kwargs)\n"
        "\n"
        "vals = [y for x in range(6) if (y := x * x) > 5]\n"
        "pat = re.compile('[0-9]+')\n"
        "matched = pat.findall('a12b345c')\n"
        "mod_sum = 0.0\n"
        "for i in range(1, 20):\n"
        "    mod_sum = mod_sum + math.sqrt(i)\n"
        "result = (fib(30), pack(1, 2, 3, 4, k=9), vals, matched, int(mod_sum * 1000), callable(fib))\n"
    )
    program = compile_py(src)
    py_vm = PythonVM(program)
    py_vm.run()
    expected = py_vm.globals_["result"]
    if CppVM is not None:
        cpp_vm = CppVM(program)
        cpp_vm.run()
        assert cpp_vm.globals_["result"] == expected

    mod, _ = _build_and_load_pyext(program, tmp_path, mod_name="sp_test_full_py")
    _, aot_globals = mod.run()
    assert aot_globals["result"] == expected
    # Returned SpaceLang AOT closure is directly callable from CPython!
    assert callable(aot_globals["fib"])
    assert aot_globals["fib"](15) == 610


@needs_cxx
def test_aot_pyext_try_except_finally_and_return_unwinding(tmp_path: Path):
    # 1. Exact parity on normal END_TRY + caught exception + uncaught try/finally.
    parity_prog = assemble(
        """
        PUSH_INT 0
        STORE_GLOBAL fin_count
        PUSH_INT 0
        STORE_GLOBAL caught
        TRY catch_a fin_a
            PUSH_INT 1
            PUSH_INT 0
            OP 16
            STACK 3
            END_TRY
        .label catch_a
            PUSH_INT 1
            STORE_GLOBAL caught
            END_TRY
        .label fin_a
            LOAD_GLOBAL fin_count
            PUSH_INT 1
            OP 1
            STORE_GLOBAL fin_count
            END_TRY
        TRY 0 fin_b
            PUSH_INT 42
            STORE_GLOBAL ok_val
            END_TRY
        .label fin_b
            LOAD_GLOBAL fin_count
            PUSH_INT 10
            OP 1
            STORE_GLOBAL fin_count
            END_TRY
        LOAD_GLOBAL caught
        LOAD_GLOBAL ok_val
        LOAD_GLOBAL fin_count
        BUILD_TUPLE 3
        STORE_GLOBAL result
        HALT
        """
    )
    py_vm = PythonVM(parity_prog)
    py_vm.run()
    expected = py_vm.globals_["result"]
    if CppVM is not None:
        cpp_vm = CppVM(parity_prog)
        cpp_vm.run()
        assert cpp_vm.globals_["result"] == expected

    parity_mod, _ = _build_and_load_pyext(parity_prog, tmp_path, mod_name="sp_test_try_parity")
    _, parity_globals = parity_mod.run()
    assert parity_globals["result"] == expected == (1, 42, 11)

    # 2. RAII FinallyGuard triggers finally on early return AND on caught exception inside a function.
    raii_prog = assemble(
        """
        PUSH_INT 0
        STORE_GLOBAL fin_count
        PUSH_INT 0
        CALL_USER 0 1
        STORE_GLOBAL r_ret
        PUSH_INT 1
        CALL_USER 0 1
        STORE_GLOBAL r_catch
        LOAD_GLOBAL r_ret
        LOAD_GLOBAL r_catch
        LOAD_GLOBAL fin_count
        BUILD_TUPLE 3
        STORE_GLOBAL result
        HALT

        DEF 0 1
            PUSH_INT 0
            STORE_LOCAL 1
            TRY catch_fn fin_fn
                LOAD_LOCAL 0
                JZ do_ret
                PUSH_INT 1
                PUSH_INT 0
                OP 16
                STACK 3
                .label do_ret
                LOAD_LOCAL 1
                PUSH_INT 10
                OP 1
                STORE_LOCAL 1
                LOAD_LOCAL 1
                RET
                END_TRY
            .label catch_fn
                LOAD_LOCAL 1
                PUSH_INT 100
                OP 1
                STORE_LOCAL 1
                END_TRY
            .label fin_fn
                LOAD_GLOBAL fin_count
                PUSH_INT 1
                OP 1
                STORE_GLOBAL fin_count
                END_TRY
            LOAD_LOCAL 1
            RET
        .enddef
        """
    )
    raii_mod, _ = _build_and_load_pyext(raii_prog, tmp_path, mod_name="sp_test_try_raii")
    _, raii_globals = raii_mod.run()
    assert raii_globals["result"] == (10, 100, 2)


@needs_cxx
def test_aot_run_engine_aot_cli_and_cache(tmp_path: Path, capsys, monkeypatch):
    monkeypatch.setenv("SPACELANG_AOT_CACHE_DIR", str(tmp_path / "cli_cache"))
    src = (
        "def sq(n):\n"
        "    return n * n\n"
        "print(sq(9), __argv__[1])\n"
    )
    prog = compile_py(src)
    sp_path = tmp_path / "demo.sp"
    sp_path.write_bytes(encode(prog, include_names=True).encode("ascii"))

    # First run compiles & caches; second run hits cache.
    rc1 = cli_main(["run", "--engine", "aot", str(sp_path), "hello_arg"])
    assert rc1 == 0
    assert capsys.readouterr().out.strip() == "81 hello_arg"

    rc2 = cli_main(["run", "--engine", "aot", str(sp_path), "second_arg"])
    assert rc2 == 0
    assert capsys.readouterr().out.strip() == "81 second_arg"

    # Also test direct run_aot_cached API with custom cache dir.
    _, g = run_aot_cached(
        compile_py("x = 2 ** 80\n"),
        cache_dir=tmp_path / "cache",
    )
    assert g["x"] == 2**80
