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
) -> tuple[subprocess.CompletedProcess[str], object]:
    program = compile_py(source)
    exe_suffix = ".exe" if os.name == "nt" else ""
    out_exe = tmp_path / f"{name}{exe_suffix}"
    result = build_aot(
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
    cg = emit_cpp(compile_py(src), AOTOptions(target="standalone", int_mode="checked"))
    # Recursive fib(n) must converge to unboxed std::int64_t(std::int64_t)!
    assert "static std::int64_t sp_fn_0(std::int64_t p_0)" in cg.cpp_source
    # Native range loop must emit sp::make_range_state / sp::range_next!
    assert "sp::make_range_state(" in cg.cpp_source
    assert "sp::range_next(" in cg.cpp_source


def test_aot_standalone_rejects_pyext_only_features():
    try_prog = assemble("TRY catch_l 0\nPUSH_INT 1\nEND_TRY\n.label catch_l\nPUSH_INT 2\nEND_TRY\nHALT\n")
    with pytest.raises(AOTError, match="--target=pyext"):
        emit_cpp(try_prog, AOTOptions(target="standalone"))

    os_prog = compile_py("import os\n")
    with pytest.raises(AOTError, match="--target=pyext"):
        emit_cpp(os_prog, AOTOptions(target="standalone"))

    big_prog = compile_py(f"x = {1 << 80}\n")
    with pytest.raises(AOTError, match="--target=pyext"):
        emit_cpp(big_prog, AOTOptions(target="standalone"))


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
def test_aot_standalone_differential_matches_vms(name: str, source: str, tmp_path: Path):
    expected = _run_py_and_vms(source)
    proc, _ = _build_and_run_standalone(source, tmp_path, name=name)
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected


@needs_cxx
def test_aot_standalone_examples_tour_and_flow(tmp_path: Path):
    for example_name in ("tour.py", "flow.py"):
        src = (REPO_ROOT / "native" / "examples" / example_name).read_text(encoding="utf-8")
        expected = _run_py_and_vms(src)
        proc, _ = _build_and_run_standalone(src, tmp_path, name=example_name.replace(".py", ""))
        assert proc.returncode == 0, f"{example_name} stderr: {proc.stderr}"
        assert proc.stdout == expected


@needs_cxx
def test_aot_standalone_nan_and_large_int64_comparisons(tmp_path: Path):
    src = (
        "nan = float('nan')\n"
        "print(nan < 1.0, nan <= 1.0, nan > 1.0, nan >= 1.0, nan == nan, nan != nan)\n"
        "a = (1 << 53) + 1\n"
        "b = 1 << 53\n"
        "f = float(b)\n"
        "print(a > b, a == b, a > f, a == f, b == f)\n"
    )
    expected = _run_py_and_vms(src)
    proc, _ = _build_and_run_standalone(src, tmp_path, name="nan_cmp")
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected


@needs_cxx
def test_aot_standalone_checked_overflow_and_fast_i64_and_cpp20(tmp_path: Path):
    overflow_src = (
        "x = 9223372036854775807\n"
        "y = x + 1\n"
        "print(y)\n"
    )
    proc_checked, _ = _build_and_run_standalone(overflow_src, tmp_path, name="ovf_checked", int_mode="checked")
    assert proc_checked.returncode != 0
    assert "overflow" in proc_checked.stderr.lower()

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
    )
    assert proc_fast.returncode == 0, f"stderr: {proc_fast.stderr}"
    assert proc_fast.stdout == expected
    assert res_fast.unboxed_range_loops >= 1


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


@needs_cxx
def test_aot_standalone_hardening_edge_cases(tmp_path: Path):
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
    proc, _ = _build_and_run_standalone(src, tmp_path, name="hardening_ok")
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
            "x = 2 << 62\n",
        )
    ):
        err_proc, _ = _build_and_run_standalone(bad_src, tmp_path, name=f"hardening_err_{idx}")
        assert err_proc.returncode != 0, (idx, bad_src, err_proc.stdout)


@needs_cxx
def test_aot_standalone_m1_intrusive_rc_and_cycles(tmp_path: Path):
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
    proc, res = _build_and_run_standalone(src, tmp_path, name="m1_rc_cycles")
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    assert proc.stdout == expected
    assert "sp::break_all_cycles();" in res.cpp_source
    assert "sp_reset_globals();" in res.cpp_source

