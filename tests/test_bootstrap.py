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
SPC = NATIVE / "spc.py"
COMPILER = NATIVE / ("compiler.exe" if os.name == "nt" else "compiler")
SPVM = NATIVE / ("spvm.exe" if os.name == "nt" else "spvm")
CXX = os.environ.get("CXX") or "g++"
PYTHON = sys.executable

needs_compiler = pytest.mark.skipif(not COMPILER.is_file(), reason="native/compiler.exe is not built")
needs_cxx = pytest.mark.skipif(shutil.which(CXX) is None, reason=f"no C++ compiler ({CXX}) on PATH")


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
    # A self-compiled compiler is a multi-megabyte .sp artifact (function ids
    # are encoded unary, so ~5 MB), not a tiny stub.
    assert output.stat().st_size > 4_000_000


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
    build = _run([CXX, "-O2", "-std=c++17", str(NATIVE / "spvm.cpp"), "-o", str(spvm_exe)])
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
