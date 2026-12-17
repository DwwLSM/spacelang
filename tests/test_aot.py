from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from contextlib import redirect_stdout

import pytest

from spacelang.aot import AOTError, AOTOptions, build_aot, emit_cpp, find_cxx_compiler
from spacelang.asm import assemble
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

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_py_and_vms(source: str) -> str:
    program = compile_py(source)
    py_buf = io.StringIO()
    with redirect_stdout(py_buf):
        PythonVM(program).run()
    py_out = py_buf.getvalue()

    if CppVM is not None:
        cpp_buf = io.StringIO()
        with redirect_stdout(cpp_buf):
            CppVM(program).run()
        assert cpp_buf.getvalue() == py_out

    return py_out


def _build_and_run_standalone(
    source: str,
    tmp_path: Path,
    *,
    name: str = "prog",
    int_mode: str = "checked",
    std: str = "c++20",
    expect_zero_warnings: bool = True,
    builder=build_aot,
) -> tuple[subprocess.CompletedProcess[str], object]:
    program = compile_py(source)
    exe_suffix = ".exe" if os.name == "nt" else ""
    out_exe = tmp_path / f"{name}{exe_suffix}"
    result = builder(
        program,
        AOTOptions(
            target="standalone",
            int_mode=int_mode,
            std=std,
            output_path=out_exe,
            emit_cpp_path=tmp_path / f"{name}.cpp",
        ),
    )
    if expect_zero_warnings:
        assert result.warnings == [], f"unexpected C++ compiler warnings: {result.warnings}"
    proc = subprocess.run(
        [str(out_exe)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    return proc, result


def test_aot_recursive_fib_and_loop_unboxing_in_generated_cpp():
    src = (
        "def fib(n):\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return fib(n - 1) + fib(n - 2)\n"
        "total = 0\n"
        "for i in range(10):\n"
        "    total = total + i\n"
        "print(fib(10), total)\n"
    )
    cg = emit_cpp(compile_py(src), AOTOptions(target="standalone", int_mode="checked-i64"))
    # Recursive fib(n) must converge to unboxed std::int64_t(std::int64_t) under checked-i64!
    assert "static std::int64_t sp_fn_0(std::int64_t p_0)" in cg.cpp_source
    # Native range loop must emit sp::make_range_state / sp::range_next!
    assert "sp::make_range_state(" in cg.cpp_source
    assert "sp::range_next(" in cg.cpp_source

    # Under --int-mode=checked (arbitrary-precision BigInt), range loop still stays unboxed!
    cg_bi = emit_cpp(compile_py(src), AOTOptions(target="standalone", int_mode="checked"))
    assert "sp::make_range_state(" in cg_bi.cpp_source
    assert "sp::range_next(" in cg_bi.cpp_source


def test_aot_standalone_rejects_pyext_only_features():
    try_prog = assemble("TRY catch_l 0\nPUSH_INT 1\nEND_TRY\n.label catch_l\nPUSH_INT 2\nEND_TRY\nHALT\n")
    with pytest.raises(AOTError, match="--target=pyext"):
        emit_cpp(try_prog, AOTOptions(target="standalone"))

    os_prog = compile_py("import os\n")
    with pytest.raises(AOTError, match="--target=pyext"):
        emit_cpp(os_prog, AOTOptions(target="standalone"))

    # Large integer literals (>64-bit) are now natively supported in standalone AOT via sp::BigInt!
    big_prog = compile_py(f"x = {1 << 80}\n")
    cg_big = emit_cpp(big_prog, AOTOptions(target="standalone", int_mode="checked"))
    assert f'sp::make_bigint_from_str("{1 << 80}")' in cg_big.cpp_source


@pytest.mark.slow
@needs_cxx
@pytest.mark.parametrize(
    "name,source",
    [
        (
            "fib25",
            "def fib(n):\n"
            "    if n < 2:\n"
            "        return n\n"
            "    return fib(n - 1) + fib(n - 2)\n"
            "print(fib(25))\n",
        ),
        (
            "arithmetic_loop",
            "result = 0\n"
            "for i in range(5000):\n"
            "    result = result + i * 3 - (i // 2) + (i % 7)\n"
            "print(result)\n",
        ),
        (
            "lists_and_slices",
            "xs = [1, 2, 3, 4, 5]\n"
            "xs.append(6)\n"
            "xs[1:3] = [20, 30, 40]\n"
            "print(len(xs), xs, xs[::-2], xs.pop())\n",
        ),
        (
            "utf8_strings",
            "s = 'hello 世界!'\n"
            "print(len(s), s[6], s[-2], s[6:8], s.find('世'), s.find('界'), s.replace('世界', 'SpaceLang'))\n",
        ),
        (
            "closures_and_higher_order",
            "def make_counter(start):\n"
            "    value = start\n"
            "    def inc(step=1):\n"
            "        nonlocal value\n"
            "        value = value + step\n"
            "        return value\n"
            "    return inc\n"
            "c = make_counter(10)\n"
            "print(c(), c(5), c(step=2))\n"
            "def apply_all(fn, xs):\n"
            "    out = []\n"
            "    for x in xs:\n"
            "        out.append(fn(x))\n"
            "    return out\n"
            "print(apply_all(lambda v: v * v, [1, 2, 3, 4]))\n",
        ),
        (
            "chained_cmp_and_for_return",
            "def find_mid(xs):\n"
            "    for x in xs:\n"
            "        if 10 < x <= 20:\n"
            "            return x\n"
            "    return -1\n"
            "print(find_mid([5, 10, 15, 25]), find_mid([1, 2, 30]))\n",
        ),
        (
            "bitwise_and_math",
            "import math\n"
            "print(~0, ~5, (1 << 10) | 7, 255 & 15, 15 ^ 6, -7 >> 1)\n"
            "print(int(math.sqrt(144)), math.floor(3.7), math.ceil(3.2))\n",
        ),
        (
            "dicts_sets_and_unpack",
            "d = {'a': 1, 'b': 2}\n"
            "d['c'] = 3\n"
            "s = {1, 2, 3} | {3, 4}\n"
            "a, b, c = (10, 20, 30)\n"
            "print(d['b'], 'c' in d, len(s), 4 in s, a + b + c)\n",
        ),
    ],
)
def test_aot_standalone_differential_matches_vms(name: str, source: str, tmp_path: Path, aot_builder):
    expected = _run_py_and_vms(source)
    proc, _ = _build_and_run_standalone(source, tmp_path, name=name, builder=aot_builder)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_examples_tour_and_flow(tmp_path: Path, aot_builder):
    for example_name in ("tour.py", "flow.py"):
        src = (REPO_ROOT / "native" / "examples" / example_name).read_text(encoding="utf-8")
        expected = _run_py_and_vms(src)
        proc, _ = _build_and_run_standalone(src, tmp_path, name=example_name.replace(".py", ""), builder=aot_builder)
        assert proc.returncode == 0, f"{example_name} stderr: {proc.stderr}"
        assert proc.stdout == expected


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_nan_and_large_int64_comparisons(tmp_path: Path, aot_builder):
    src = (
        "nan = float('nan')\n"
        "print(nan < 1.0, nan <= 1.0, nan > 1.0, nan >= 1.0, nan == nan, nan != nan)\n"
        "a = (1 << 53) + 1\n"
        "b = 1 << 53\n"
        "f = float(b)\n"
        "print(a > b, a == b, a > f, a == f, b == f)\n"
    )
    expected = _run_py_and_vms(src)
    proc, _ = _build_and_run_standalone(src, tmp_path, name="nan_cmp", builder=aot_builder)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_checked_overflow_and_fast_i64_and_cpp20(tmp_path: Path, aot_builder):
    overflow_src = (
        "x = 9223372036854775807\n"
        "y = x + 1\n"
        "print(y)\n"
    )
    proc_checked_bi, _ = _build_and_run_standalone(
        overflow_src, tmp_path, name="ovf_checked_bi", int_mode="checked", builder=aot_builder
    )
    assert proc_checked_bi.returncode == 0, proc_checked_bi.stderr
    assert proc_checked_bi.stdout.strip() == "9223372036854775808"

    proc_checked_i64, _ = _build_and_run_standalone(
        overflow_src, tmp_path, name="ovf_checked_i64", int_mode="checked-i64", builder=aot_builder
    )
    assert proc_checked_i64.returncode != 0
    assert "overflow" in proc_checked_i64.stderr.lower()

    fast_src = (
        "total = 0\n"
        "for i in range(1000):\n"
        "    total = total + i * 2\n"
        "print(total)\n"
    )
    expected = _run_py_and_vms(fast_src)
    proc_fast, res_fast = _build_and_run_standalone(
        fast_src,
        tmp_path,
        name="fast_i64",
        int_mode="fast-i64",
        std="c++20",
        builder=aot_builder,
    )
    assert proc_fast.returncode == 0, f"stderr: {proc_fast.stderr}"
    assert proc_fast.stdout == expected
    assert res_fast.unboxed_range_loops >= 1


@pytest.mark.slow
@needs_cxx
def test_aot_cli_json_and_executable(tmp_path: Path, capsys):
    src_file = tmp_path / "hello.py"
    src_file.write_text("print(6 * 7)\n", encoding="utf-8")
    exe_suffix = ".exe" if os.name == "nt" else ""
    out_exe = tmp_path / f"hello{exe_suffix}"

    rc = cli_main(["aot", str(src_file), "-o", str(out_exe), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == 1
    assert payload["ok"] is True
    assert payload["target"] == "standalone"
    assert Path(payload["output_path"]) == out_exe

    run_proc = subprocess.run(
        [str(out_exe)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    assert run_proc.stdout.strip() == "42"


def test_aot_codegen_escapes_malicious_global_and_module_names():
    from spacelang.aot.cfg_ir import lower_program_to_mid_ir
    from spacelang.aot.codegen_cpp import emit_cpp_from_mid
    from spacelang.ir import Instr, OP, Program

    evil_name = 'foo"); abort(); //'
    prog = Program(
        instrs=[Instr(OP.LOAD_GLOBAL, [0]), Instr(OP.HALT)],
        names={evil_name: 0},
    )
    mid = lower_program_to_mid_ir(prog)
    cg = emit_cpp_from_mid(mid, target="pyext", module_name='bad"); system("x"); //')
    assert 'abort(); //' not in cg.cpp_source or '\\"' in cg.cpp_source
    assert 'sp::throw_error("undefined global foo")' not in cg.cpp_source
    assert 'PyInit_bad____system__x______' in cg.cpp_source
    assert cg.module_name == "bad____system__x______"


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_hardening_edge_cases(tmp_path: Path, aot_builder):
    src = (
        "a = [1, 2, 3]\n"
        "a.extend(a)\n"
        "s1 = [1, 2, 3][1::9223372036854775807]\n"
        "d = {'a': 1, 'b': 2}\n"
        "d.update(d)\n"
        "u1 = '\u00e9'.strip('\u00e8')\n"
        "sp1 = '  a  b  c  '.split(None, 1)\n"
        "cyc = []\n"
        "cyc.append(cyc)\n"
        "cyc_eq = (cyc == cyc)\n"
        "cond = True\n"
        "print(1, 2, sep=('-' if cond else ','))\n"
        "e_str = '' * (1 << 62)\n"
        "e_lst = [] * (1 << 62)\n"
        "e_tup = () * (1 << 62)\n"
        "print(a, s1, len(d), u1, sp1, cyc_eq, (-1) << 63, len(e_str), len(e_lst), len(e_tup))\n"
    )
    expected = _run_py_and_vms(src)
    proc, _ = _build_and_run_standalone(src, tmp_path, name="hardening_ok", builder=aot_builder)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected

    # Runtime errors must fail cleanly (no UB/crash/silent coercion).
    for idx, bad_src in enumerate(
        (
            "x = 'a,b'.split(123)\n",
            "x = [1, 2][1.5]\n",
            "x = 0.0 ** -1.0\n",
            "import math\nx = math.sqrt(-1)\n",
            "import math\nx = math.log(0)\n",
            "x = int('')\n",
            "x = float('')\n",
        )
    ):
        err_proc, _ = _build_and_run_standalone(bad_src, tmp_path, name=f"hardening_err_{idx}", builder=aot_builder)
        assert err_proc.returncode != 0, (idx, bad_src, err_proc.stdout)

    # 2 << 62 overflows under checked-i64 and promotes to BigInt under checked.
    sh_ovf, _ = _build_and_run_standalone(
        "x = 2 << 62\n", tmp_path, name="hardening_sh_i64", int_mode="checked-i64", builder=aot_builder
    )
    assert sh_ovf.returncode != 0
    sh_bi, _ = _build_and_run_standalone(
        "print(2 << 62)\n", tmp_path, name="hardening_sh_bi", int_mode="checked", builder=aot_builder
    )
    assert sh_bi.returncode == 0 and sh_bi.stdout.strip() == str(2 << 62)


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_m1_intrusive_rc_and_cycles(tmp_path: Path, aot_builder):
    src = (
        "def make_fact():\n"
        "    def f(n):\n"
        "        if n <= 1:\n"
        "            return 1\n"
        "        return n * f(n - 1)\n"
        "    return f\n"
        "fact = make_fact()\n"
        "a = []\n"
        "t = (a,)\n"
        "a.append(t)\n"
        "d = {}\n"
        "d['self'] = d\n"
        "v = [[['ok']]]\n"
        "v = v[0]\n"
        "v = v[0]\n"
        "v = v[0]\n"
        "print(fact(6), v, a is t[0], d['self'] is d)\n"
    )
    expected = _run_py_and_vms(src)
    proc, res = _build_and_run_standalone(src, tmp_path, name="m1_rc_cycles", builder=aot_builder)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected
    assert "sp::break_all_cycles();" in res.cpp_source
    assert "sp_reset_globals();" in res.cpp_source


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_m2_owned_std_containers_and_views(tmp_path: Path, aot_builder):
    src = (
        "import spacelang.std as std\n"
        "from spacelang.std import FloatArray, ByteBuffer\n"
        "def make_squares(n):\n"
        "    a = std.IntArray(n, 0)\n"
        "    for i in range(n):\n"
        "        a[i] = i * i\n"
        "    return a\n"
        "def sum_and_mutate(a):\n"
        "    total = 0\n"
        "    for x in a:\n"
        "        total = total + x\n"
        "    a.append(99)\n"
        "    last = a.pop()\n"
        "    return total + last + a[-1]\n"
        "def work(n):\n"
        "    ints = make_squares(n)\n"
        "    s1 = sum_and_mutate(ints)\n"
        "    s2 = std.sum(ints)\n"
        "    floats = FloatArray(n, 1.5)\n"
        "    for i in range(len(floats)):\n"
        "        floats[i] = floats[i] + i\n"
        "    fsum = std.sum(floats)\n"
        "    buf = ByteBuffer(4, 65)\n"
        "    buf[1] = 66\n"
        "    buf.append(67)\n"
        "    bpop = buf.pop()\n"
        "    bsum = 0\n"
        "    for b in buf:\n"
        "        bsum = bsum + b\n"
        "    buf.clear()\n"
        "    return (s1, s2, fsum, bpop, bsum, len(buf))\n"
        "print(work(6))\n"
    )
    expected = _run_py_and_vms(src)
    proc, res = _build_and_run_standalone(src, tmp_path, name="m2_std_containers", builder=aot_builder)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected
    assert res.warnings == []
    assert "sp::Rc<sp::IntArrayObj>" in res.cpp_source
    assert "sp::Rc<sp::FloatArrayObj>" in res.cpp_source
    assert "sp::Rc<sp::ByteBufferObj>" in res.cpp_source
    assert "sp::buf_set_unchecked" in res.cpp_source
    assert "sp::buf_append" in res.cpp_source
    assert "sp::buf_pop" in res.cpp_source
    assert "sp::buf_clear" in res.cpp_source
    assert "sp::jit_sum_buf" in res.cpp_source
    assert res.unboxed_buf_loops >= 2

    # Standalone export_count safety: mutating an unboxed IntArray while a view is live MUST raise BufferError!
    view_err_src = (
        "import spacelang.std as std\n"
        "def f():\n"
        "    a = std.IntArray(4, 1)\n"
        "    v = std.view(a, 0, 2)\n"
        "    a.append(5)\n"
        "    return len(v)\n"
        "print(f())\n"
    )
    err_proc, err_res = _build_and_run_standalone(
        view_err_src, tmp_path, name="m2_view_export_guard", builder=aot_builder
    )
    assert err_proc.returncode != 0
    assert "BufferError" in err_proc.stderr
    assert "sp::buf_append" in err_res.cpp_source


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_m2_local_list_repeat_fast_path_and_demotions(tmp_path: Path, aot_builder):
    src = (
        "def sieve_count(n):\n"
        "    is_prime = [1] * (n + 1)\n"
        "    is_prime[0] = 0\n"
        "    is_prime[1] = 0\n"
        "    p = 2\n"
        "    while p * p <= n:\n"
        "        if is_prime[p]:\n"
        "            m = p * p\n"
        "            while m <= n:\n"
        "                is_prime[m] = 0\n"
        "                m = m + p\n"
        "        p = p + 1\n"
        "    cnt = 0\n"
        "    for x in is_prime:\n"
        "        cnt = cnt + x\n"
        "    return cnt\n"
        "def dp_and_float(n):\n"
        "    dp = n * [0]\n"
        "    dp[0] = 1\n"
        "    for i in range(1, n):\n"
        "        dp[i] = dp[i - 1] + i\n"
        "    dp.append(100)\n"
        "    popped = dp.pop()\n"
        "    last = dp[-1]\n"
        "    dp.clear()\n"
        "    neg = [0] * -5\n"
        "    zero = [0] * 0\n"
        "    fl = [1.5] * n\n"
        "    for i in range(n):\n"
        "        fl[i] = fl[i] + i * 0.5\n"
        "    ftot = 0.0\n"
        "    for v in fl:\n"
        "        ftot = ftot + v\n"
        "    return (popped, last, len(dp), len(neg), len(zero), ftot)\n"
        "def demotion_checks():\n"
        "    b = [True] * 3\n"
        "    a = [0] * 3\n"
        "    alias = a\n"
        "    alias[1] = 42\n"
        "    p = [10] * 3\n"
        "    p[1] = 20\n"
        "    first = p.pop(0)\n"
        "    mix = [0.0] * 2\n"
        "    mix[0] = 7\n"
        "    return (str(b[0]), a[1], first, len(p), str(mix[0]))\n"
        "print(sieve_count(50), dp_and_float(8), demotion_checks())\n"
    )
    expected = _run_py_and_vms(src)
    proc, res = _build_and_run_standalone(
        src, tmp_path, name="m2_local_lists", int_mode="checked-i64", builder=aot_builder
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected
    assert res.warnings == []
    assert res.unboxed_lists >= 4
    assert res.to_dict()["unboxed_lists"] >= 4
    assert "std::vector<std::int64_t>" in res.cpp_source
    assert "std::vector<double>" in res.cpp_source
    assert "sp::list_make_fill<std::int64_t>" in res.cpp_source
    assert "sp::list_make_fill<double>" in res.cpp_source
    assert "sp::buf_set_unchecked" in res.cpp_source


@pytest.mark.slow
@needs_cxx
def test_aot_standalone_m5_argv_file_and_native_spc_selfhost(tmp_path: Path, aot_builder):
    # 1. Standalone executables populate `__argv__` and `__file__` from `main(argc, argv)`.
    argv_src = "print(len(__argv__), __argv__[1], __argv__[2], len(__file__) > 0)\n"
    argv_exe = tmp_path / ("argv_check.exe" if sys.platform == "win32" else "argv_check")
    argv_res = aot_builder(
        compile_py(argv_src),
        AOTOptions(target="standalone", int_mode="checked", std="c++20", opt_level=2, output_path=argv_exe),
    )
    assert argv_res.warnings == []
    argv_proc = subprocess.run(
        [str(argv_exe), "alpha", "beta"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    assert argv_proc.returncode == 0, argv_proc.stderr
    assert argv_proc.stdout.strip() == "3 alpha beta True"

    # 2. Compile `native/spc.py` into a standalone native C++20 `spc_aot` binary and verify
    #    byte-identical self-hosting output against SpaceLang's C++ VM!
    spc_py = Path(__file__).resolve().parents[1] / "native" / "spc.py"
    spc_prog = compile_py(spc_py.read_text(encoding="utf-8"))
    spc_aot_exe = tmp_path / ("spc_aot.exe" if sys.platform == "win32" else "spc_aot")
    spc_res = aot_builder(
        spc_prog,
        AOTOptions(target="standalone", int_mode="checked", std="c++20", opt_level=2, output_path=spc_aot_exe),
    )
    assert spc_res.warnings == []

    aot_out = tmp_path / "spc_aot.sp"
    proc = subprocess.run(
        [str(spc_aot_exe), str(spc_py), str(aot_out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert aot_out.is_file()

    vm_out = tmp_path / "spc_vm.sp"
    vm_cls = CppVM if CppVM is not None else PythonVM
    vm = vm_cls(spc_prog)
    vm.globals_["__argv__"] = ["spc.py", str(spc_py), str(vm_out)]
    vm.run()
    aot_bytes = aot_out.read_bytes()
    vm_bytes_lf = vm_out.read_bytes().replace(b"\r\n", b"\n")
    assert b"\r" not in aot_bytes
    assert aot_bytes == vm_bytes_lf

    # 3. Verify `spc_aot` compiles a user Python script to runnable `.sp` matching CPython.
    from spacelang.lexer import tokenize
    from spacelang.parser import parse

    sample_py = tmp_path / "sample.py"
    sample_sp = tmp_path / "sample.sp"
    sample_py.write_text(
        "def fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\nprint(fib(10))\n",
        encoding="utf-8",
    )
    p_comp = subprocess.run(
        [str(spc_aot_exe), str(sample_py), str(sample_sp)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )
    assert p_comp.returncode == 0, p_comp.stderr
    sample_prog = parse(tokenize(sample_sp.read_text(encoding="ascii")))
    buf = io.StringIO()
    with redirect_stdout(buf):
        vm_cls(sample_prog).run()
    assert buf.getvalue().strip() == "55"


