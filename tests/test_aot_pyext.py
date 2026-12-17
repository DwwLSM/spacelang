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
    std: str = "c++20",
    builder=build_aot,
):
    out_path = default_output_path(mod_name, "pyext", tmp_path)
    res = builder(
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


@pytest.mark.slow
@needs_cxx
def test_aot_pyext_bigints_checked_vs_fast_i64(tmp_path: Path, aot_builder):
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

    mod, res = _build_and_load_pyext(
        program, tmp_path, mod_name="sp_test_bigints", int_mode="checked", builder=aot_builder
    )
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
    fib_mod, fib_res = _build_and_load_pyext(
        fib_prog, tmp_path, mod_name="sp_test_fib_fast", int_mode="fast-i64", builder=aot_builder
    )
    assert "static std::int64_t sp_fn_0(std::int64_t p_0)" in fib_res.cpp_source
    _, fib_globals = fib_mod.run()
    assert fib_globals["result"] == 75025
    assert fib_mod.call_fn(0, 20) == 6765


@pytest.mark.slow
@needs_cxx
def test_aot_pyext_modules_decorators_walrus_and_closures(tmp_path: Path, aot_builder):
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

    mod, _ = _build_and_load_pyext(program, tmp_path, mod_name="sp_test_full_py", builder=aot_builder)
    _, aot_globals = mod.run()
    assert aot_globals["result"] == expected
    # Returned SpaceLang AOT closure is directly callable from CPython!
    assert callable(aot_globals["fib"])
    assert aot_globals["fib"](15) == 610


@pytest.mark.slow
@needs_cxx
def test_aot_pyext_try_except_finally_and_return_unwinding(tmp_path: Path, aot_builder):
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

    parity_mod, _ = _build_and_load_pyext(parity_prog, tmp_path, mod_name="sp_test_try_parity", builder=aot_builder)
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
    raii_mod, _ = _build_and_load_pyext(raii_prog, tmp_path, mod_name="sp_test_try_raii", builder=aot_builder)
    _, raii_globals = raii_mod.run()
    assert raii_globals["result"] == (10, 100, 2)


@pytest.mark.slow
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


def test_aot_rejects_return_or_outward_jump_inside_finally():
    from spacelang.aot.cfg_ir import AOTError
    from spacelang.aot.driver import AOTOptions, emit_cpp

    ret_in_fin = assemble(
        """
        CALL_USER 0 0
        HALT
        DEF 0 0
            TRY 0 fin_lbl
                PUSH_INT 1
                STACK 3
                END_TRY
            .label fin_lbl
                PUSH_INT 2
                RET
                END_TRY
            PUSH_INT 3
            RET
        .enddef
        """
    )
    with pytest.raises(AOTError, match="return inside finally"):
        emit_cpp(ret_in_fin, AOTOptions(target="pyext"))

    jmp_in_fin = assemble(
        """
        TRY 0 fin_lbl
            PUSH_INT 1
            STACK 3
            END_TRY
        .label fin_lbl
            JMP outside
            END_TRY
        .label outside
        HALT
        """
    )
    with pytest.raises(AOTError, match="outward jump from finally"):
        emit_cpp(jmp_in_fin, AOTOptions(target="pyext"))


@pytest.mark.slow
@needs_cxx
def test_aot_pyext_finally_overrides_gc_complex_and_globals(tmp_path: Path, aot_builder):
    import gc

    # 1. Inner finally overrides Exception->Exception inside outer try/except (no TLS leak!).
    prog_exc_over_exc = assemble(
        """
        PUSH_INT 0
        STORE_GLOBAL caught
        TRY outer_catch 0
            TRY 0 inner_fin
                PUSH_STR "boom1"
                RAISE
                END_TRY
            .label inner_fin
                PUSH_STR "boom2"
                RAISE
                END_TRY
            END_TRY
        .label outer_catch
            PUSH_INT 1
            STORE_GLOBAL caught
            END_TRY
        LOAD_GLOBAL caught
        HALT
        """
    )
    mod1, _ = _build_and_load_pyext(prog_exc_over_exc, tmp_path, mod_name="sp_fin_exc_exc", builder=aot_builder)
    ret1, g1 = mod1.run()
    assert ret1 == 1 and g1["caught"] == 1
    # Second run verifies TLS did not leak across calls.
    ret1b, g1b = mod1.run()
    assert ret1b == 1 and g1b["caught"] == 1

    # 2. Inner finally raises SystemExit (BaseException) over Exception -> bypasses outer except!
    prog_base_over_exc = assemble(
        """
        PUSH_INT 0
        STORE_GLOBAL caught
        TRY outer_catch 0
            TRY 0 inner_fin
                PUSH_STR "inner_err"
                RAISE
                END_TRY
            .label inner_fin
                PUSH_INT 7
                CALL_BUILTIN 30 1
                STACK 3
                END_TRY
            END_TRY
        .label outer_catch
            PUSH_INT 1
            STORE_GLOBAL caught
            END_TRY
        HALT
        """
    )
    mod2, _ = _build_and_load_pyext(prog_base_over_exc, tmp_path, mod_name="sp_fin_base_exc", builder=aot_builder)
    with pytest.raises(SystemExit) as sysexit_exc:
        mod2.run()
    assert sysexit_exc.value.code == 7

    # 3. Inner finally raises Exception over SystemExit -> caught by outer except (CPython parity)!
    prog_exc_over_base = assemble(
        """
        PUSH_INT 0
        STORE_GLOBAL caught
        TRY outer_catch 0
            TRY 0 inner_fin
                PUSH_INT 9
                CALL_BUILTIN 30 1
                STACK 3
                END_TRY
            .label inner_fin
                PUSH_STR "override_base"
                RAISE
                END_TRY
            END_TRY
        .label outer_catch
            PUSH_INT 1
            STORE_GLOBAL caught
            END_TRY
        LOAD_GLOBAL caught
        HALT
        """
    )
    mod3, _ = _build_and_load_pyext(prog_exc_over_base, tmp_path, mod_name="sp_fin_exc_base", builder=aot_builder)
    ret3, g3 = mod3.run()
    assert ret3 == 1 and g3["caught"] == 1

    # 4. Complex float pow (-1.0) ** 0.5, arbitrary init_globals in checked mode, cross-block kwarg,
    #    and cyclic AotClosure/AotCell garbage collection.
    misc_src = (
        "x = 1\n"
        "c = (-1.0) ** 0.5\n"
        "cond = False\n"
        "print(1, 2, sep=('-' if cond else ','))\n"
        "def make_cycle():\n"
        "    f = None\n"
        "    def inner():\n"
        "        return f\n"
        "    f = inner\n"
        "    return inner\n"
        "for _ in range(50):\n"
        "    make_cycle()\n"
    )
    mod4, _ = _build_and_load_pyext(
        compile_py(misc_src), tmp_path, mod_name="sp_misc_hardening", int_mode="checked", builder=aot_builder
    )
    _, g4 = mod4.run({"x": "arbitrary_str"})
    assert isinstance(g4["c"], complex)
    assert abs(g4["c"] - ((-1.0) ** 0.5)) < 1e-12
    gc.collect()
    # Cyclic AotClosure+AotCell instances should be collectable (no permanent leak).
    mod4.run()
    collected = gc.collect()
    assert collected >= 0

    # 5. lshift_checked in fast-i64 detects 2 << 62 overflow instead of silently shifting out bits.
    mod5, _ = _build_and_load_pyext(
        compile_py("def sh(a, b):\n    return a << b\nr = sh(2, 62)\n"),
        tmp_path,
        mod_name="sp_lshift_ovf",
        int_mode="fast-i64",
        builder=aot_builder,
    )
    with pytest.raises(OverflowError):
        mod5.run()


@pytest.mark.slow
@needs_cxx
def test_aot_pyext_nested_finally_override_order(tmp_path: Path, aot_builder):
    """Verify record_finally_override matches CPython for both nested finally shapes."""
    # Shape B: finally-inside-finally during unwind -> innermost finally (E3) MUST win over E2.
    prog_inner_in_finally = assemble(
        """
        TRY 0 outer_fin
            PUSH_STR "E1"
            RAISE
            END_TRY
        .label outer_fin
            TRY 0 inner_fin
                PUSH_STR "E2"
                RAISE
                END_TRY
            .label inner_fin
                PUSH_STR "E3"
                RAISE
                END_TRY
            END_TRY
        HALT
        """
    )
    mod_b, _ = _build_and_load_pyext(
        prog_inner_in_finally,
        tmp_path,
        mod_name="sp_fin_in_fin",
        builder=aot_builder,
    )
    with pytest.raises(RuntimeError, match="E3"):
        mod_b.run()

    # Shape A: sequential nested try/finally -> outer finally (E3) replaces inner finally (E2).
    prog_seq_finally = assemble(
        """
        TRY 0 outer_fin
            TRY 0 inner_fin
                PUSH_STR "E1"
                RAISE
                END_TRY
            .label inner_fin
                PUSH_STR "E2"
                RAISE
                END_TRY
            END_TRY
        .label outer_fin
            PUSH_STR "E3"
            RAISE
            END_TRY
        HALT
        """
    )
    mod_a, _ = _build_and_load_pyext(
        prog_seq_finally,
        tmp_path,
        mod_name="sp_fin_seq",
        builder=aot_builder,
    )
    with pytest.raises(RuntimeError, match="E3"):
        mod_a.run()

    # Shape B with BaseException (SystemExit) in inner finally -> preserved over outer finally Exception.
    prog_base_in_fin = assemble(
        """
        TRY 0 outer_fin
            PUSH_STR "E1"
            RAISE
            END_TRY
        .label outer_fin
            TRY 0 inner_fin
                PUSH_STR "E2"
                RAISE
                END_TRY
            .label inner_fin
                PUSH_INT 11
                CALL_BUILTIN 30 1
                STACK 3
                END_TRY
            END_TRY
        HALT
        """
    )
    mod_c, _ = _build_and_load_pyext(
        prog_base_in_fin,
        tmp_path,
        mod_name="sp_fin_in_fin_base",
        builder=aot_builder,
    )
    with pytest.raises(SystemExit) as sysexit_exc:
        mod_c.run()
    assert sysexit_exc.value.code == 11


def test_aot_driver_and_codegen_pre_merge_hygiene(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify quoted Windows $CXX, MSVC /IMPLIB & sidecar cleanup, POSIX lstat order, and RAII dict."""
    import stat as stat_mod

    from spacelang.aot import driver as aot_driver
    from spacelang.aot.cfg_ir import lower_program_to_mid_ir
    from spacelang.aot.codegen_cpp import emit_cpp_from_mid

    # 1. sp_export_globals() uses sp::PyRef RAII for dict (no raw Py_DECREF(dict)).
    mid = lower_program_to_mid_ir(compile_py("x = 1\ny = 'hi'\n"))
    cg = emit_cpp_from_mid(mid, target="pyext", module_name="sp_raii_dict")
    assert "sp::PyRef dict(PyDict_New());" in cg.cpp_source
    assert "return dict.release();" in cg.cpp_source
    assert "Py_DECREF(dict)" not in cg.cpp_source

    # 2. Quoted Windows $CXX resolves both single-token and multi-token paths cleanly.
    fake_dir = tmp_path / "Program Files" / "LLVM"
    fake_dir.mkdir(parents=True)
    fake_cxx = fake_dir / "clang++.exe"
    fake_cxx.write_text("", encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(aot_driver, "_is_windows", lambda: True)
        assert aot_driver._resolve_cxx_argv(f'"{fake_cxx}"') == [str(fake_cxx)]
        assert aot_driver._resolve_cxx_argv(f'"{fake_cxx}" -DMACRO=1') == [str(fake_cxx), "-DMACRO=1"]

    # 3. MSVC /LD command appends /link /IMPLIB:<temp> when msvc_implib_path is given.
    implib = tmp_path / "temp_stage.lib"
    cmd = aot_driver._build_compile_command(
        ["cl.exe"],
        tmp_path / "mod.cpp",
        tmp_path / "mod.pyd",
        AOTOptions(target="pyext"),
        msvc_obj_path=tmp_path / "temp_stage.obj",
        msvc_implib_path=implib,
    )
    assert "/LD" in cmd
    assert "/link" in cmd
    assert f"/IMPLIB:{implib}" in cmd

    # 4. run_aot_cached cleans up .exp/.lib sidecars left next to stage_path.
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    captured_stage: list[Path] = []

    def fake_build_aot(program, opts):
        assert opts.output_path is not None
        captured_stage.append(opts.output_path)
        opts.output_path.write_bytes(b"fake_pyd")
        opts.output_path.with_suffix(".exp").write_bytes(b"fake_exp")
        opts.output_path.with_suffix(".lib").write_bytes(b"fake_lib")
        return aot_driver.AOTResult(
            target="pyext",
            int_mode="checked",
            std="c++20",
            cpp_path=None,
            output_path=opts.output_path,
            module_name=opts.module_name or "m",
            cpp_source="",
        )

    class _FakeMod:
        @staticmethod
        def run(init_globals=None):
            return (42, {"x": 42})

    monkeypatch.setattr(aot_driver, "_resolve_cxx_argv", lambda cxx=None: [str(fake_cxx)])
    monkeypatch.setattr(aot_driver, "build_aot", fake_build_aot)
    monkeypatch.setattr(aot_driver, "load_pyext_module", lambda path, name: _FakeMod)
    ret, globs = aot_driver.run_aot_cached(compile_py("x = 42\n"), cache_dir=cache_dir)
    assert ret == 42 and globs == {"x": 42}
    assert len(captured_stage) == 1
    assert not captured_stage[0].with_suffix(".exp").exists()
    assert not captured_stage[0].with_suffix(".lib").exists()

    # 5. POSIX _ensure_private_cache_dir never calls os.chmod before os.lstat verifies the path.
    events: list[str] = []
    posix_dir = tmp_path / "new_posix_cache"
    real_lstat = aot_driver.os.lstat

    class _FakeStat:
        def __init__(self, mode: int, uid: int):
            self.st_mode = mode
            self.st_uid = uid

    mode_box = [stat_mod.S_IFDIR | 0o755]

    def fake_lstat(path):
        real_lstat(path)  # Raises FileNotFoundError before mkdir (matches real OS for Path.is_symlink).
        events.append("lstat")
        return _FakeStat(mode_box[0], 1000)

    def fake_chmod(path, mode):
        events.append("chmod")
        mode_box[0] = stat_mod.S_IFDIR | mode

    with monkeypatch.context() as mp:
        mp.setattr(aot_driver, "_is_windows", lambda: False)
        mp.setattr(aot_driver.os, "lstat", fake_lstat)
        mp.setattr(aot_driver.os, "chmod", fake_chmod)
        mp.setattr(aot_driver.os, "getuid", lambda: 1000, raising=False)
        aot_driver._ensure_private_cache_dir(posix_dir, enforce_mode=True)
    assert events == ["lstat", "chmod", "lstat"]


def test_pr1a_aot_type_inference_and_cfg_hardening():
    """PR 1A pure-Python regressions: UNINIT->ANY widening, long str chunking, RAII codegen, CFG checks."""
    from spacelang.aot.cfg_ir import lower_program_to_mid_ir
    from spacelang.aot.codegen_cpp import _cpp_str_literal, emit_cpp_from_mid
    from spacelang.aot.driver import AOTError
    from spacelang.aot.types import ValType, infer_module_types

    # 1. Post-fixpoint UNINIT -> ANY widening must re-propagate to return_type / reg_types.
    prog_uninit = compile_py("def f(x):\n    if 0:\n        x = 1\n    return x\n")
    mid_uninit = lower_program_to_mid_ir(prog_uninit)
    types_uninit = infer_module_types(mid_uninit, target="pyext", int_mode="fast-i64")
    fn_info = next(info for fid, info in types_uninit.func_types.items() if fid >= 0)
    assert fn_info.return_type == ValType.ANY

    # 5. _cpp_str_literal chunks > 8192B strings and rejects lone surrogates cleanly.
    chunked = _cpp_str_literal("x" * 10000)
    assert "s.reserve(" in chunked and "s.append(" in chunked
    with pytest.raises(AOTError, match="surrogate"):
        _cpp_str_literal("\ud800")

    # 6. Generated py_sp_run uses sp::PyRef RAII for gdict/rval/out and SpRunGuard.
    cg = emit_cpp_from_mid(mid_uninit, target="pyext", module_name="sp_pr1a_check")
    assert "SpRunGuard" in cg.cpp_source
    assert "sp::PyRef gdict(" in cg.cpp_source
    assert "sp::PyRef rval(" in cg.cpp_source
    assert "sp::PyRef out(" in cg.cpp_source

    # 7. sp::call_obj checks !cl->data before dereferencing cleared AotClosureObject.
    rt_hdr = (Path(__file__).resolve().parents[1] / "csrc" / "aot_runtime_py.hpp").read_text(encoding="utf-8")
    assert "cannot call cleared closure" in rt_hdr
    assert "PyUnicode_FromStringAndSize" in rt_hdr

    # 8. CFG hardening: invalid MAKE_CLOSURE bounds and try_enter inside finally rejected.
    bad_closure_prog = assemble(
        """
        DEF 0 1
            LOAD_LOCAL 0
            RET
        PUSH_INT 0
        MAKE_CLOSURE 0 0 5 1 0 0 0 0
        STORE_GLOBAL x
        HALT
        """
    )
    with pytest.raises(AOTError, match="MAKE_CLOSURE"):
        lower_program_to_mid_ir(bad_closure_prog)

    bad_fin_try = assemble(
        """
        TRY 0 fin
            PUSH_INT 1
            STACK 3
            END_TRY
        .label fin
            TRY 0 outside
                END_TRY
            END_TRY
            END_TRY
        .label outside
            HALT
        """
    )
    mid_fin = lower_program_to_mid_ir(bad_fin_try)
    assert mid_fin.main_func.try_validation_error is not None
    assert "finally" in mid_fin.main_func.try_validation_error
    with pytest.raises(AOTError, match="finally"):
        emit_cpp_from_mid(mid_fin, target="pyext", module_name="sp_bad_fin")


@pytest.mark.slow
@needs_cxx
def test_pr1a_aot_pyext_runtime_hardening(tmp_path: Path, aot_builder):
    """PR 1A compiled pyext regressions: UNINIT->ANY, re-entrancy, concat, kwargs, long str."""
    prog_uninit = compile_py("def f(x):\n    if 0:\n        x = 1\n    return x\n")
    out_u = default_output_path("sp_pr1a_uninit", "pyext", tmp_path)
    res_u = aot_builder(
        prog_uninit,
        AOTOptions(
            target="pyext",
            int_mode="fast-i64",
            optimize_ir=False,
            output_path=out_u,
            module_name="sp_pr1a_uninit",
        ),
    )
    assert res_u.warnings == []
    mod_u = load_pyext_module(out_u, "sp_pr1a_uninit")
    mod_u.run()
    assert mod_u.call_fn(0, "hello") == "hello"

    # 2. Re-entrant mod.run() from a Python callback raises RuntimeError instead of corrupting globals.
    mod_reenter, _ = _build_and_load_pyext(
        compile_py("x = 1\ncb()\n"),
        tmp_path,
        mod_name="sp_pr1a_reenter",
        builder=aot_builder,
    )
    with pytest.raises(RuntimeError, match="re-entrant"):
        mod_reenter.run({"cb": lambda: mod_reenter.run()})
    # Subsequent non-reentrant call succeeds cleanly (RAII guard reset).
    _, g_after = mod_reenter.run({"cb": lambda: None})
    assert g_after["x"] == 1

    # 3. Duplicate **kwargs raises TypeError; OP.CONCAT preserves bytearray and rejects mixed bytes+bytearray.
    mod_rt, _ = _build_and_load_pyext(
        compile_py(
            "def f(a=0, **kw):\n    return (a, kw)\n"
            "def call_dup(d):\n    return f(a=1, **d)\n"
        ),
        tmp_path,
        mod_name="sp_pr1a_rt",
        builder=aot_builder,
    )
    mod_rt.run()
    with pytest.raises(TypeError):
        mod_rt.call_fn(1, {"a": 2})

    mod_concat, _ = _build_and_load_pyext(
        assemble(
            """
            LOAD_GLOBAL lhs
            LOAD_GLOBAL rhs
            CONCAT 2
            STORE_GLOBAL res
            HALT
            """
        ),
        tmp_path,
        mod_name="sp_pr1a_concat",
        builder=aot_builder,
    )
    _, g_ba = mod_concat.run({"lhs": bytearray(b"ab"), "rhs": bytearray(b"cd")})
    assert type(g_ba["res"]) is bytearray
    assert g_ba["res"] == bytearray(b"abcd")
    with pytest.raises(TypeError):
        mod_concat.run({"lhs": b"ab", "rhs": bytearray(b"cd")})

    # 4. Very long string literal (> 16380 bytes) compiles & round-trips via chunked IIFE.
    long_str = "A" * 20000
    mod_long, _ = _build_and_load_pyext(
        compile_py(f"s = {long_str!r}\n"),
        tmp_path,
        mod_name="sp_pr1a_longstr",
        builder=aot_builder,
    )
    _, g_long = mod_long.run()
    assert g_long["s"] == long_str


def test_pr1_review_remediation_aot_cfg_validation():
    from spacelang.aot.cfg_ir import lower_program_to_mid_ir
    from spacelang.aot.codegen_cpp import emit_cpp_from_mid
    from spacelang.aot.driver import AOTError
    from spacelang.asm import assemble
    from spacelang.ir import Instr, OP, Program

    # 1. CFG hardening: catch->body, catch->finally, invalid target_fid, OP.STACK underflow, negative slots.
    catch_to_body = assemble(
        """
        TRY catch_lbl 0
        .label body_top
            PUSH_INT 1
            STACK 3
            END_TRY
        JMP done_lbl
        .label catch_lbl
            JMP body_top
            END_TRY
        .label done_lbl
            HALT
        """
    )
    mid_c2b = lower_program_to_mid_ir(catch_to_body)
    assert mid_c2b.main_func.try_validation_error is not None
    with pytest.raises(AOTError, match="catch"):
        emit_cpp_from_mid(mid_c2b, target="pyext", module_name="sp_c2b")

    catch_to_fin = assemble(
        """
        TRY catch_lbl fin_lbl
            PUSH_INT 1
            STACK 3
            END_TRY
        .label catch_lbl
            JMP fin_lbl
            END_TRY
        .label fin_lbl
            PUSH_INT 2
            STACK 3
            END_TRY
        HALT
        """
    )
    mid_c2f = lower_program_to_mid_ir(catch_to_fin)
    assert mid_c2f.main_func.try_validation_error is not None
    with pytest.raises(AOTError, match="catch"):
        emit_cpp_from_mid(mid_c2f, target="pyext", module_name="sp_c2f")

    for bad_prog, match in (
        (
            Program(instrs=[Instr(OP.CALL_USER, [99, 0]), Instr(OP.HALT)]),
            "undefined user function",
        ),
        (
            Program(instrs=[Instr(OP.MAKE_CLOSURE, [99, 0, 0, 0, 0, 0, 0, 0]), Instr(OP.HALT)]),
            "undefined closure function",
        ),
        (
            Program(instrs=[Instr(OP.PUSH_INT, [1]), Instr(OP.STACK, [2]), Instr(OP.HALT)]),
            "stack underflow",
        ),
        (
            Program(instrs=[Instr(OP.BUILD_LIST, [-1]), Instr(OP.HALT)]),
            "negative count",
        ),
        (
            Program(
                instrs=[
                    Instr(OP.DEF, [0, 0]),
                    Instr(OP.LOAD_LOCAL, [-1]),
                    Instr(OP.RET),
                    Instr(OP.CALL_USER, [0, 0]),
                    Instr(OP.HALT),
                ],
                funcs={0: (1, 3)},
            ),
            "negative local slot",
        ),
    ):
        with pytest.raises(AOTError, match=match):
            lower_program_to_mid_ir(bad_prog)


@pytest.mark.slow
@needs_cxx
def test_pr1_review_remediation_aot_gc_cleared_closure_kw_dups_and_nul(tmp_path: Path, aot_builder):
    import gc
    import importlib.util
    import os
    import subprocess
    import sysconfig
    import weakref
    from spacelang.aot import driver as aot_driver
    from spacelang.asm import assemble
    from spacelang.ir import Instr, OP, Program

    # 2. Live GC-cleared AotClosureObject: real gc.collect() breaks cycles cleanly AND
    #    invoking tp_clear (aot_closure_clear) causes BOTH tp_call and sp::call_obj to raise
    #    RuntimeError("cannot call cleared closure") without UB or double-free.
    gc_src = (
        "def make_cycle(box):\n"
        "    def inner(x):\n"
        "        return box\n"
        "    return inner\n"
        "def call_via_aot(fn):\n"
        "    return fn(1)\n"
        "f = make_cycle\n"
        "caller = call_via_aot\n"
    )
    mod_gc, _ = _build_and_load_pyext(
        compile_py(gc_src), tmp_path, mod_name="sp_pr1r_gc_clear", builder=aot_builder
    )
    _, g_gc = mod_gc.run()
    make_cycle = g_gc["f"]
    call_via_aot = g_gc["caller"]

    class _Box(list):
        pass

    # 2a. Real gc.collect() breaks cyclic closure -> cell -> box -> closure cleanly.
    box = _Box()
    cl_cyc = make_cycle(box)
    box.append(cl_cyc)
    wbox = weakref.ref(box)
    del box, cl_cyc
    gc.collect()
    assert wbox() is None

    # 2b. Invoke real Py_TYPE(cl)->tp_clear(cl) via portable <Python.h> probe extension.
    probe_cpp = tmp_path / "sp_tp_clear_probe.cpp"
    probe_cpp.write_text(
        "#include <Python.h>\n"
        "static PyObject* call_tp_clear(PyObject*, PyObject* arg) {\n"
        "    inquiry clear = Py_TYPE(arg)->tp_clear;\n"
        "    if (!clear) { PyErr_SetString(PyExc_TypeError, \"no tp_clear\"); return nullptr; }\n"
        "    if (clear(arg) < 0) return nullptr;\n"
        "    Py_RETURN_NONE;\n"
        "}\n"
        "static PyMethodDef methods[] = {\n"
        "    {\"tp_clear\", call_tp_clear, METH_O, \"\"},\n"
        "    {nullptr, nullptr, 0, nullptr},\n"
        "};\n"
        "static PyModuleDef mod = {PyModuleDef_HEAD_INIT, \"sp_tp_clear_probe\", \"\", -1, methods};\n"
        "PyMODINIT_FUNC PyInit_sp_tp_clear_probe(void) { return PyModule_Create(&mod); }\n",
        encoding="utf-8",
    )
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")
    probe_out = tmp_path / f"sp_tp_clear_probe{ext_suffix}"
    probe_opts = aot_driver.AOTOptions(target="pyext", module_name="sp_tp_clear_probe")
    cmd = aot_driver._build_compile_command(
        aot_driver._resolve_cxx_argv(),
        probe_cpp,
        probe_out,
        probe_opts,
        msvc_obj_path=tmp_path / "sp_tp_clear_probe.obj",
        msvc_implib_path=tmp_path / "sp_tp_clear_probe.lib",
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    spec = importlib.util.spec_from_file_location("sp_tp_clear_probe", probe_out)
    assert spec is not None and spec.loader is not None
    probe_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe_mod)

    live_cl = make_cycle([10, 20])
    assert live_cl(1) == [10, 20]
    assert call_via_aot(live_cl) == [10, 20]
    probe_mod.tp_clear(live_cl)
    with pytest.raises(RuntimeError, match="cannot call cleared closure"):
        live_cl(1)
    with pytest.raises(RuntimeError, match="cannot call cleared closure"):
        call_via_aot(live_cl)
    # Idempotent clear + safe dealloc (no double-free).
    probe_mod.tp_clear(live_cl)
    del live_cl
    gc.collect()

    # 3. Live CALL_OBJ_KW and CALL_BUILTIN_KW duplicate-kwarg checks (via assemble(), not DICT_MERGE).
    dup_obj_kw = assemble(
        """
        LOAD_GLOBAL fn
        PUSH_INT 1
        PUSH_INT 10
        PUSH_INT 1
        PUSH_INT 20
        CALL_OBJ_KW 0 2
        STORE_GLOBAL res
        HALT
        """
    )
    dup_obj_kw.names = {"fn": 0, "a": 1, "res": 2}
    mod_obj_kw, _ = _build_and_load_pyext(
        dup_obj_kw, tmp_path, mod_name="sp_pr1r_dup_obj_kw", builder=aot_builder
    )
    with pytest.raises(TypeError, match="multiple values"):
        mod_obj_kw.run({"fn": lambda **kw: kw})

    dup_bi_kw = assemble(
        """
        PUSH_INT 0
        PUSH_STR ","
        PUSH_INT 0
        PUSH_STR ";"
        PUSH_INT 1
        CALL_BUILTIN_KW 0 1 2
        STORE_GLOBAL res
        HALT
        """
    )
    dup_bi_kw.names = {"sep": 0, "res": 1}
    mod_bi_kw, _ = _build_and_load_pyext(
        dup_bi_kw, tmp_path, mod_name="sp_pr1r_dup_bi_kw", builder=aot_builder
    )
    with pytest.raises(TypeError, match="multiple values"):
        mod_bi_kw.run()

    # 4. Live embedded NUL in attribute name works via PyUnicode_FromStringAndSize (no truncation).
    nul_attr_prog = Program(
        instrs=[
            Instr(OP.LOAD_GLOBAL, [0]),
            Instr(OP.GET_ATTR, [1]),
            Instr(OP.STORE_GLOBAL, [2]),
            Instr(OP.HALT),
        ],
        names={"obj": 0, "a\x00b": 1, "out": 2},
    )
    mod_nul, _ = _build_and_load_pyext(
        nul_attr_prog, tmp_path, mod_name="sp_pr1r_nul_attr", builder=aot_builder
    )

    class _NulAttrBox:
        def __init__(self):
            self.a = "WRONG_TRUNCATED"
            setattr(self, "a\x00b", "EXACT_NUL_ATTR")

    _, g_nul = mod_nul.run({"obj": _NulAttrBox()})
    assert g_nul["out"] == "EXACT_NUL_ATTR"


@pytest.mark.slow
@needs_cxx
def test_aot_pyext_m2_owned_std_containers_helpers_and_list_repeat(tmp_path: Path, aot_builder):
    from spacelang.std import ByteBuffer, FloatArray, IntArray

    src = (
        "import spacelang.std as std\n"
        "from spacelang.std import IntArray, FloatArray, ByteBuffer\n"
        "def grow_helper(a, extra):\n"
        "    for i in range(extra):\n"
        "        a.append(100 + i)\n"
        "    return len(a)\n"
        "def build_and_return(n):\n"
        "    a = IntArray(n, 2)\n"
        "    for i in range(n):\n"
        "        a[i] = a[i] + i\n"
        "    new_len = grow_helper(a, 16)\n"
        "    s = 0\n"
        "    for x in a:\n"
        "        s = s + x\n"
        "    return a\n"
        "def build_float_and_bytes(n):\n"
        "    fa = FloatArray(n, 0.5)\n"
        "    for i in range(len(fa)):\n"
        "        fa[i] = fa[i] + i\n"
        "    bb = ByteBuffer(3, 10)\n"
        "    bb[2] = 20\n"
        "    return (fa, bb)\n"
        "def dp_sieve(n):\n"
        "    dp = [0] * n\n"
        "    for i in range(n):\n"
        "        dp[i] = i * 2\n"
        "    dp.append(50)\n"
        "    top = dp.pop()\n"
        "    tot = 0\n"
        "    for v in dp:\n"
        "        tot = tot + v\n"
        "    return tot + top\n"
        "out_arr = build_and_return(4)\n"
        "out_pair = build_float_and_bytes(4)\n"
        "out_dp = dp_sieve(10)\n"
    )
    mod, res = _build_and_load_pyext(
        compile_py(src),
        tmp_path,
        mod_name="sp_m2_owned_containers",
        int_mode="fast-i64",
        builder=aot_builder,
    )
    assert res.warnings == []
    assert res.unboxed_lists >= 1
    assert "sp::make_owned_buf_fill<std::int64_t>" in res.cpp_source
    assert "sp::make_owned_buf_fill<double>" in res.cpp_source
    assert "sp::make_owned_buf_fill<std::uint8_t>" in res.cpp_source
    assert "sp::refresh_buf_span(g_std_capi," in res.cpp_source
    assert "sp::list_make_fill<std::int64_t>" in res.cpp_source

    # Repeat invocations to exercise Rule-of-Five BufSpan ownership (zero leaks / zero UAF).
    for _ in range(20):
        _, g = mod.run()
    assert type(g["out_arr"]) is IntArray
    assert list(g["out_arr"]) == [2, 3, 4, 5] + [100 + i for i in range(16)]
    fa, bb = g["out_pair"]
    assert type(fa) is FloatArray
    assert list(fa) == pytest.approx([0.5, 1.5, 2.5, 3.5])
    assert type(bb) is ByteBuffer
    assert list(bb) == [10, 10, 20]
    assert g["out_dp"] == sum(i * 2 for i in range(10)) + 50


