"""Bootstrap and fixed-point tests for the SpaceLang compiler (native/spc.py).

The chain these tests guard is the classic three-stage one:

    stage0:  python -m spacelang compile-py native/spc.py build/spc1.sp
    stage1:  compiler1.exe native/spc.py build/spc2.sp
    stage2:  compiler2.exe native/spc.py build/spc3.sp
    fixed point <=> sha256(spc2.sp) == sha256(spc3.sp)

Stage 0 is the only step that needs Python.  The heavier tests skip unless a
local ``native/compiler.exe`` and a C++ compiler are available (both are build
outputs, so CI without a native build skips them).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
CSRC = ROOT / "csrc"
SPC = NATIVE / "spc.py"
COMPILER = NATIVE / ("compiler.exe" if os.name == "nt" else "compiler")
SPVM = NATIVE / ("spvm.exe" if os.name == "nt" else "spvm")
CXX = os.environ.get("CXX") or "g++"
PYTHON = sys.executable

needs_compiler = pytest.mark.skipif(not COMPILER.is_file(), reason="native/compiler.exe is not built")
needs_cxx = pytest.mark.skipif(shutil.which(CXX) is None, reason=f"no C++ compiler ({CXX}) on PATH")

pytestmark = pytest.mark.slow


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _run(command: list[str], cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(
        command,
        cwd=str(cwd),
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_audit_reports_no_missing_constructs(tmp_path: Path) -> None:
    """The audit must not find any construct spc.py uses that spc.py rejects."""
    report = tmp_path / "audit.json"
    result = _run([PYTHON, "-S", str(ROOT / "tools" / "bootstrap_audit.py"), "--json", str(report)])
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["missing"] == [], data["missing"]
    assert data["first_failure"] is None, data["first_failure"]


def test_stage0_is_deterministic(tmp_path: Path) -> None:
    """Stage 0 must be byte-stable across runs and PYTHONHASHSEED values."""
    outputs = []
    for index, seed in enumerate(("0", None)):
        env = _env()
        env.pop("PYTHONHASHSEED", None)
        if seed is not None:
            env["PYTHONHASHSEED"] = seed
        output = tmp_path / f"spc1_{index}.sp"
        result = subprocess.run(
            [PYTHON, "-S", "-m", "spacelang.main", "compile-py", str(SPC), str(output)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert output.is_file()
        outputs.append(output.read_bytes())
    assert outputs[0] == outputs[1]


@needs_compiler
def test_compiler_compiles_its_own_source(tmp_path: Path) -> None:
    """Milestone 1: compiler.exe compiles native/spc.py itself."""
    output = tmp_path / "spc2.sp"
    result = _run([str(COMPILER), str(SPC), str(output)])
    assert result.returncode == 0, result.stdout + result.stderr
    assert output.is_file()
    # A self-compiled v1 compiler is ~500 KB of whitespace tokens, not a tiny stub.
    assert output.stat().st_size > 100_000


@needs_compiler
@needs_cxx
def test_three_stage_fixed_point(tmp_path: Path) -> None:
    """Milestone 2: stage2 == stage3, byte for byte, and stage2 behaves."""
    report_path = tmp_path / "bootstrap.json"
    result = _run(
        [
            PYTHON,
            "-S",
            str(ROOT / "tools" / "bootstrap_check.py"),
            "--skip-determinism",
            "--json",
            str(report_path),
        ]
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["fixed_point"] is True
    assert report["stage1"]["sha256"] == report["stage2"]["sha256"]
    assert report["stage1"]["bytes"] == report["stage2"]["bytes"]
    assert report["examples_ok"] is True


@needs_compiler
@needs_cxx
def test_spc2_is_a_working_compiler(tmp_path: Path) -> None:
    """The stage-1 artifact runs: spc2.sp compiles a program and it executes.

    This uses the standalone VM instead of rebuilding compiler2.exe, so the
    assertion is "the self-compiled artifact works", not just "it exists".
    """
    if not SPVM.is_file():
        pytest.skip("native/spvm.exe is not built")
    spc2 = tmp_path / "spc2.sp"
    result = _run([str(COMPILER), str(SPC), str(spc2)])
    assert result.returncode == 0, result.stdout + result.stderr

    program = tmp_path / "add.py"
    program.write_text("def add(a, b):\n    return a + b\n\nprint(add(2, 3))\n", encoding="utf-8")
    compiled = tmp_path / "add.sp"
    result = _run([str(SPVM), str(spc2), str(program), str(compiled)])
    assert result.returncode == 0, result.stdout + result.stderr
    assert compiled.is_file()

    result = _run([str(SPVM), str(compiled)])
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "5"


def test_spc_power_precedence_slice_step_and_none_return(tmp_path: Path) -> None:
    """Verify native/spc.py compiles ** precedence, slice steps, and None returns accurately."""
    spc_sp = tmp_path / "spc.sp"
    comp = _run([PYTHON, "-S", "-m", "spacelang.main", "compile-py", str(SPC), str(spc_sp)])
    assert comp.returncode == 0, comp.stdout + comp.stderr

    src = tmp_path / "prog.py"
    src.write_text(
        "def noop():\n"
        "    x = 1\n"
        "def bare():\n"
        "    return\n"
        "xs = [1, 2, 3, 4]\n"
        "print(2 * 3 ** 2, 2 ** 3 ** 2, -2 ** 2, xs[::-1], noop() is None, bare() is None)\n",
        encoding="utf-8",
    )
    out_sp = tmp_path / "prog.sp"
    res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(spc_sp), str(src), str(out_sp)])
    assert res.returncode == 0, res.stdout + res.stderr
    run_res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(out_sp)])
    assert run_res.returncode == 0, run_res.stdout + run_res.stderr
    assert run_res.stdout.strip() == "18 512 -4 [4, 3, 2, 1] True True"

    bad_str = tmp_path / "bad_str.py"
    bad_str.write_text('x = "unterminated\n', encoding="utf-8")
    bad_out = tmp_path / "bad_str.sp"
    bad_res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(spc_sp), str(bad_str), str(bad_out)])
    assert "unterminated string literal" in bad_res.stdout

    nested_def = tmp_path / "nested.py"
    nested_def.write_text("def outer():\n    def inner():\n        return 1\n    return 2\n", encoding="utf-8")
    nested_out = tmp_path / "nested.sp"
    nested_res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(spc_sp), str(nested_def), str(nested_out)])
    assert "nested functions are not supported" in nested_res.stdout


def test_spc_compiles_bitwise_precedence_and_unary_invert(tmp_path: Path) -> None:
    """Verify native/spc.py supports bitwise ops (18..22), unary +, and ~ (OP 54)."""
    spc_sp = tmp_path / "spc.sp"
    comp = _run([PYTHON, "-S", "-m", "spacelang.main", "compile-py", str(SPC), str(spc_sp)])
    assert comp.returncode == 0, comp.stdout + comp.stderr

    src = tmp_path / "bitwise.py"
    src.write_text(
        "print(1 | 2 ^ 3 & 4 << 1 + 1)\n"
        "print(~0, ~5, ~(-1), ~2 ** 2, 2 ** ~1, +7)\n"
        "print(32 >> 2, -8 >> 1, 6 & 3, 6 | 3, 6 ^ 3)\n",
        encoding="utf-8",
    )
    out_sp = tmp_path / "bitwise.sp"
    res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(spc_sp), str(src), str(out_sp)])
    assert res.returncode == 0, res.stdout + res.stderr
    run_res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(out_sp)])
    assert run_res.returncode == 0, run_res.stdout + run_res.stderr
    assert run_res.stdout.splitlines() == [
        "3",
        "-1 -6 0 -5 0.25 7",
        "8 -4 2 7 5",
    ]


@needs_cxx
def test_native_spvm_bitwise_and_runtime_fixes(tmp_path: Path) -> None:
    """Compile native/spvm.cpp and verify bitwise ops, UNARY_INVERT, and audit bug fixes."""
    from spacelang.encoder import encode
    from spacelang.ir import Instr, OP, Program
    from spacelang.pyfront import compile_py

    spvm_exe = tmp_path / ("spvm_test.exe" if os.name == "nt" else "spvm_test")
    build = _run([CXX, "-O2", "-std=c++20", f"-I{CSRC}", str(NATIVE / "spvm.cpp"), "-o", str(spvm_exe)])
    assert build.returncode == 0, build.stdout + build.stderr

    src = (
        "def make(base):\n"
        "    def f(a, b=10, *, c=100):\n"
        "        return base + a + b + c\n"
        "    return f\n"
        "fn = make(1)\n"
        "print(fn(2, c=300, b=20))\n"
        "print('a' in 'abc', 'abc' in 'a', 3 in range(5), 5 in range(5))\n"
        "print({1, 2} == {2, 1}, ({1, 2, 3} & {2, 3, 4}) == {2, 3}, ({1, 2} | {3}) == {1, 2, 3})\n"
        "print(0.0 is -0.0, int('08'), int('ff', 16), 1 << 4, -7 >> 1, ~5, ~True)\n"
    )
    prog_sp = tmp_path / "prog.sp"
    prog_sp.write_text(encode(compile_py(src), include_names=True), encoding="utf-8")
    run_res = _run([str(spvm_exe), str(prog_sp)])
    assert run_res.returncode == 0, run_res.stdout + run_res.stderr
    assert run_res.stdout.splitlines() == [
        "323",
        "True False True False",
        "True True True",
        "False 8 255 16 -4 -6 -2",
    ]

    concat0_sp = tmp_path / "concat0.sp"
    concat0_sp.write_text(
        encode(Program(instrs=[Instr(OP.CONCAT, [0]), Instr(OP.CALL_BUILTIN, [0, 1]), Instr(OP.HALT)]), include_names=True),
        encoding="utf-8",
    )
    c0_res = _run([str(spvm_exe), str(concat0_sp)])
    assert c0_res.returncode == 0 and c0_res.stdout == "\n", c0_res.stderr


def test_spc_for_return_chained_comparison_and_parser_guards(tmp_path: Path) -> None:
    """Verify native/spc.py handles for-return unwinding, chained comparisons, and malformed headers."""
    spc_sp = tmp_path / "spc.sp"
    comp = _run([PYTHON, "-S", "-m", "spacelang.main", "compile-py", str(SPC), str(spc_sp)])
    assert comp.returncode == 0, comp.stdout + comp.stderr

    src = tmp_path / "prog.py"
    src.write_text(
        "CALLS = 0\n"
        "def bump(x):\n"
        "    global CALLS\n"
        "    CALLS = CALLS + 1\n"
        "    return x\n"
        "def find_first(xs, target):\n"
        "    for x in xs:\n"
        "        for y in [10, 20]:\n"
        "            if x + y == target:\n"
        "                return x * 100 + y\n"
        "    return -1\n"
        "print(find_first([1, 2, 3], 22) + find_first([1, 2, 3], 13))\n"
        "print(1 < 2 < 3, 3 > 2 > 1, 1 < 2 > 1, 1 < 3 < 2, 1 == 1 == 1)\n"
        "print(0 < bump(2) < 5, CALLS)\n"
        "print(5 < bump(2) < bump(9), CALLS)\n",
        encoding="utf-8",
    )
    out_sp = tmp_path / "prog.sp"
    res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(spc_sp), str(src), str(out_sp)])
    assert res.returncode == 0, res.stdout + res.stderr
    run_res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(out_sp)])
    assert run_res.returncode == 0, run_res.stdout + run_res.stderr
    assert run_res.stdout.splitlines() == [
        "530",
        "True True True False True",
        "True 1",
        "False 2",
    ]

    bad_else = tmp_path / "bad_else.py"
    bad_else.write_text("if 1:\n    x = 1\nelse bogus:\n    x = 2\n", encoding="utf-8")
    bad_out = tmp_path / "bad_else.sp"
    bad_res = _run([PYTHON, "-S", "-m", "spacelang.main", "run", str(spc_sp), str(bad_else), str(bad_out)])
    assert "spc:" in bad_res.stdout
    assert not bad_out.is_file()


@needs_cxx
def test_compiler_propagates_stage1_failure_with_stale_output(tmp_path: Path) -> None:
    """compiler.exe must fail non-zero and never run a stale .sp when stage-1 compilation fails."""
    spc1 = tmp_path / "spc1.sp"
    comp = _run([PYTHON, "-S", "-m", "spacelang.main", "compile-py", str(SPC), str(spc1)])
    assert comp.returncode == 0, comp.stdout + comp.stderr

    src_dir = tmp_path / "src"
    src_dir.mkdir()
    shutil.copyfile(NATIVE / "compiler.cpp", src_dir / "compiler_main.cpp")
    shutil.copyfile(NATIVE / "spvm.cpp", src_dir / "spvm.cpp")
    blob = src_dir / "spc_blob.h"
    mk = _run([PYTHON, "-S", str(NATIVE / "make_blob.py"), str(spc1), str(blob)])
    assert mk.returncode == 0, mk.stdout + mk.stderr

    compiler_exe = tmp_path / ("compiler_test.exe" if os.name == "nt" else "compiler_test")
    build = _run(
        [CXX, "-O2", "-std=c++20", f"-I{CSRC}", "-Wall", "-Wextra", str(src_dir / "compiler_main.cpp"), "-o", str(compiler_exe)]
    )
    assert build.returncode == 0, build.stdout + build.stderr
    assert build.stderr.strip() == "", f"unexpected compiler warnings:\n{build.stderr}"

    prog = tmp_path / "stale_case.py"
    prog.write_text('print("STALE_OUTPUT")\n', encoding="utf-8")
    ok = _run([str(compiler_exe), str(prog)])
    assert ok.returncode == 0, ok.stdout + ok.stderr
    assert ok.stdout.strip() == "STALE_OUTPUT"
    stale_sp = tmp_path / "stale_case.sp"
    assert stale_sp.is_file()

    # Overwrite with unsupported syntax while stale_case.sp still exists on disk.
    prog.write_text("class Unsupported:\n    pass\n", encoding="utf-8")
    fail_run = _run([str(compiler_exe), str(prog)])
    assert fail_run.returncode != 0
    assert "STALE_OUTPUT" not in fail_run.stdout
    assert "spc:" in fail_run.stdout

    fail_compile_only = _run([str(compiler_exe), str(prog), str(stale_sp)])
    assert fail_compile_only.returncode != 0
    assert "spc:" in fail_compile_only.stdout


@needs_cxx
def test_native_spvm_c4_memory_and_utf8_safety(tmp_path: Path) -> None:
    """Verify C4 fixes in native/spvm.cpp: UTF-8 codepoint indexing/find, UAF, overflow, and checked casts."""
    from spacelang.encoder import encode
    from spacelang.ir import Instr, OP, Program
    from spacelang.pyfront import compile_py

    spvm_exe = tmp_path / ("spvm_c4.exe" if os.name == "nt" else "spvm_c4")
    build = _run([CXX, "-O2", "-std=c++20", f"-I{CSRC}", "-Wall", "-Wextra", str(NATIVE / "spvm.cpp"), "-o", str(spvm_exe)])
    assert build.returncode == 0, build.stdout + build.stderr
    assert build.stderr.strip() == "", f"unexpected spvm warnings:\n{build.stderr}"

    ok_src = (
        'import sys\n'
        's = "中"\n'
        't = "你好a"\n'
        'e = "Hello 🚀😀 你好"\n'
        'print(len(s), len(t), s[0], s[-1], t[1], t[-1], t[::-1])\n'
        'print(len(e), e[6], e[7], e[-1])\n'
        'print("中a".find("a"), "你好世界".find("世界"), "你好世界".find("好", 2))\n'
        'n = float("nan")\n'
        'd = {n: 1}\n'
        'd.update(d)\n'
        'd2 = {**d, **d}\n'
        'print(len(d), len(d2))\n'
        'xs = [10, 20, 30]\n'
        'big = 1 << 62\n'
        'print(xs[::big], xs[::-big], xs[-big:big:1])\n'
        'print(range(5)[-1], range(5)[-5], range(10, 0, -2)[-1], 1e100 in range(5))\n'
        'def fn():\n'
        '    return 1\n'
        'print(callable(range(3)), callable(fn), (1 << 32) ** 1 == (1 << 32))\n'
        'm = -(1 << 62) * 2\n'
        'print(m // -1, abs(m), 2 ** 63)\n'
        'print(sys.argv[1:], __argv__[1:])\n'
    )
    ok_sp = tmp_path / "ok.sp"
    ok_sp.write_text(encode(compile_py(ok_src), include_names=True), encoding="utf-8")
    ok_res = _run([str(spvm_exe), str(ok_sp), "alpha", "beta"])
    assert ok_res.returncode == 0, ok_res.stdout + ok_res.stderr
    assert ok_res.stdout.splitlines() == [
        "1 3 中 中 好 a a好你",
        "11 🚀 😀 好",
        "1 2 -1",
        "1 1",
        "[10] [30] [10, 20, 30]",
        "4 0 2 False",
        "False True True",
        "9223372036854775808 9223372036854775808 9223372036854775808",
        "['alpha', 'beta'] ['alpha', 'beta']",
    ]

    # Backward compatibility: v1 [55, 1] raw codepoint PUSH_STR still executes on spvm.cpp,
    # while malformed v2 UTF-8 payloads are rejected cleanly.
    v1_tokens = [55, 1, 15, 2, ord("H"), ord("中"), 8, 0, 1, 13, 3, 48]
    v1_sp = tmp_path / "compat_v1.sp"
    v1_sp.write_text("".join(" " * t + "\n" for t in v1_tokens), encoding="ascii")
    v1_res = _run([str(spvm_exe), str(v1_sp)])
    assert v1_res.returncode == 0, v1_res.stdout + v1_res.stderr
    assert v1_res.stdout.strip() == "H中"

    bad_utf8_tokens = [55, 2, 15, 3, 0xED, 0xA0, 0x80, 48]
    bad_utf8_sp = tmp_path / "bad_utf8_v2.sp"
    bad_utf8_sp.write_text("".join(" " * t + "\n" for t in bad_utf8_tokens), encoding="ascii")
    bad_utf8_res = _run([str(spvm_exe), str(bad_utf8_sp)])
    assert bad_utf8_res.returncode != 0

    # Frame::stack_depth unwinds leaked values left on stack before RET.
    leak_prog = Program(
        instrs=[
            Instr(OP.DEF, [0, 0]),
            Instr(OP.PUSH_INT, [999]),
            Instr(OP.PUSH_INT, [7]),
            Instr(OP.RET),
            Instr(OP.CALL_USER, [0, 0]),
            Instr(OP.CALL_USER, [0, 0]),
            Instr(OP.OP, [1]),
            Instr(OP.CALL_BUILTIN, [0, 1]),
            Instr(OP.HALT),
        ],
    )
    leak_sp = tmp_path / "leak.sp"
    leak_sp.write_text(encode(leak_prog, include_names=True), encoding="utf-8")
    leak_res = _run([str(spvm_exe), str(leak_sp)])
    assert leak_res.returncode == 0 and leak_res.stdout.strip() == "14", leak_res.stderr

    # Every error case below must fail cleanly with exit code 1 and "spvm:" on stderr (no crash/UB).
    error_sources = [
        ("utf8_oob", 'print("中"[1])\n', "index out of range"),
        ("range_oob_hi", "print(range(5)[5])\n", "range object index out of range"),
        ("range_oob_lo", "print(range(5)[-6])\n", "range object index out of range"),
        ("int_nan", 'print(int(float("nan")))\n', "non-finite float"),
        ("int_inf", 'print(int(float("inf")))\n', "non-finite float"),
        ("open_non_str", "open(123)\n", "open() expects a path string"),
        ("empty_split", 'print("abc".split(""))\n', "empty separator"),
        ("bad_format", 'print("{!".format(1))\n', "bad format()"),
    ]
    for label, source, expected_msg in error_sources:
        sp_path = tmp_path / f"{label}.sp"
        sp_path.write_text(encode(compile_py(source), include_names=True), encoding="utf-8")
        res = _run([str(spvm_exe), str(sp_path)])
        assert res.returncode == 1, f"{label}: expected exit 1, got {res.returncode} ({res.stdout!r}, {res.stderr!r})"
        assert expected_msg in res.stderr, f"{label}: expected {expected_msg!r} in {res.stderr!r}"

    # Hand-crafted invalid bytecode: non-iter FOR_ITER, OOB MAKE_CLOSURE, non-dict CALL_OBJ_EX.
    crafted_programs = [
        (
            "bad_for_iter",
            Program(instrs=[Instr(OP.PUSH_INT, [1]), Instr(OP.FOR_ITER, [2]), Instr(OP.HALT)]),
            "not an iterator",
        ),
        (
            "bad_make_closure",
            Program(instrs=[Instr(OP.MAKE_CLOSURE, [0, 0, 0, 1, 0, 5, 0, 0]), Instr(OP.HALT)]),
            "invalid closure signature",
        ),
        (
            "bad_call_obj_ex",
            Program(
                instrs=[
                    Instr(OP.PUSH_INT, [1]),
                    Instr(OP.BUILD_LIST, [0]),
                    Instr(OP.PUSH_INT, [42]),
                    Instr(OP.CALL_OBJ_EX),
                    Instr(OP.HALT),
                ]
            ),
            "invalid expanded call arguments",
        ),
    ]
    for label, prog, expected_msg in crafted_programs:
        sp_path = tmp_path / f"{label}.sp"
        sp_path.write_text(encode(prog, include_names=True), encoding="utf-8")
        res = _run([str(spvm_exe), str(sp_path)])
        assert res.returncode == 1, f"{label}: expected exit 1, got {res.returncode} ({res.stderr!r})"
        assert expected_msg in res.stderr, f"{label}: expected {expected_msg!r} in {res.stderr!r}"
