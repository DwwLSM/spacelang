"""Tests for two-tier (exact + sandboxed differential behavioral) equivalence."""

from __future__ import annotations

import pytest

from spacelang.asm import assemble
from spacelang.equivalence import check_verifiable, select_backend, verify_behavioral
from spacelang.pyfront import compile_py
from spacelang.web_bridge import convert, verify_py


def _cpp_sandbox_available() -> bool:
    try:
        from spacelang.vm_cpp import SUPPORTS_SANDBOX
    except ImportError:
        return False
    return bool(SUPPORTS_SANDBOX)


ENGINES = [
    "py",
    pytest.param(
        "cpp",
        marks=pytest.mark.skipif(
            not _cpp_sandbox_available(),
            reason="native _spacelang_cpp sandbox kernel is not built",
        ),
    ),
]


def _asm(py_source: str) -> str:
    res = convert(py_source, "py")
    assert res["ok"] is True, res
    return res["texts"]["spasm"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("original", "refactored"),
    [
        (
            "def add(a, b):\n    return a + b\nprint(add(3, 4))\n",
            "def add(a, b):\n    return b + a\nprint(add(3, 4))\n",
        ),
        (
            "def double(value):\n    return value * 2\nprint(double(21))\n",
            "def double(value):\n    return value + value\nprint(double(21))\n",
        ),
        (
            "def sum_to(n):\n    total = 0\n    i = 0\n    while i < n:\n        total = total + i\n        i = i + 1\n    return total\nprint(sum_to(5))\n",
            "def sum_to(n):\n    total = 0\n    for i in range(n):\n        total = total + i\n    return total\nprint(sum_to(5))\n",
        ),
        (
            "def quad(x):\n    return x * x + 1\nprint(quad(4))\n",
            "def quad(x):\n    sq = x * x\n    out = sq + 1\n    return out\nprint(quad(4))\n",
        ),
        (
            "def double(value):\n    return value * 2\nprint(double(21))\n",
            "def add(a, b):\n    return a + b\ndef double(value):\n    return add(value, value)\nprint(double(21))\n",
        ),
        (
            "def inc(x):\n    return x + 1\ndef main(x):\n    return inc(x) * 2\nprint(main(3))\n",
            "def main(x):\n    return (x + 1) * 2\nprint(main(3))\n",
        ),
        (
            "def make_adder(base):\n    def inner(x):\n        return base + x\n    return inner\nfn = make_adder(5)\nprint(fn(3))\n",
            "def make_adder(base):\n    def inner(x):\n        return x + base\n    return inner\nfn = make_adder(5)\nprint(fn(3))\n",
        ),
        (
            "a = input()\nb = input()\nprint(a + '-' + b)\n",
            "first = input()\nsecond = input()\njoined = first + '-'\nprint(joined + second)\n",
        ),
        (
            "import math\ndef mag(x):\n    return math.fabs(x)\nprint(mag(-9))\n",
            "def mag(x):\n    return float(abs(x))\nprint(mag(-9))\n",
        ),
    ],
)
def test_behavioral_accepts_refactors_that_exact_rejects(engine: str, original: str, refactored: str) -> None:
    asm = _asm(original)
    exact = verify_py(refactored, asm, mode="exact", engine=engine)
    assert exact["ok"] is False
    assert exact["error"] == "not_equivalent"

    behavioral = verify_py(refactored, asm, mode="behavioral", engine=engine)
    assert behavioral["ok"] is True, behavioral
    assert behavioral["verification"] == "behavioral"
    assert behavioral["behavioral"]["engine"] == engine
    assert behavioral["behavioral"]["cases_passed"] >= 1


@pytest.mark.parametrize("engine", ENGINES)
def test_exact_fast_path_succeeds_without_running_vm(engine: str) -> None:
    source = "def double(value):\n    return value * 2\nprint(double(21))\n"
    result = verify_py(source, _asm(source), mode="behavioral", engine=engine)
    assert result["ok"] is True
    assert result["verification"] == "exact"
    assert result["behavioral"] is None


@pytest.mark.parametrize("engine", ENGINES)
def test_behavioral_catches_hardcoded_constant_cheat(engine: str) -> None:
    original = "def double(value):\n    return value * 2\nprint(double(21))\n"
    cheated = "def double(value):\n    return 42\nprint(double(21))\n"
    result = verify_py(cheated, _asm(original), mode="behavioral", engine=engine)
    assert result["ok"] is False
    assert result["error"] == "not_equivalent"
    assert result["counterexample"] is not None
    assert result["counterexample"]["target"] == "func#10000"


@pytest.mark.parametrize("engine", ENGINES)
def test_behavioral_catches_off_by_one_loop_bug(engine: str) -> None:
    original = (
        "def sum_to(n):\n    total = 0\n    for i in range(n):\n        total = total + i\n    return total\n"
        "print(sum_to(0))\n"
    )
    buggy = (
        "def sum_to(n):\n    total = 0\n    i = 0\n    while i <= n:\n        total = total + i\n        i = i + 1\n    return total\n"
        "print(sum_to(0))\n"
    )
    result = verify_py(buggy, _asm(original), mode="behavioral", engine=engine)
    assert result["ok"] is False
    assert result["error"] == "not_equivalent"
    assert result["counterexample"] is not None


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("original", "candidate"),
    [
        ("def f(x):\n    return 1\nprint(f(0))\n", "def f(x):\n    return True\nprint(f(0))\n"),
        ("def f(x):\n    return 1\nprint(f(0))\n", "def f(x):\n    return 1.0\nprint(f(0))\n"),
        ("def div(x):\n    return 10 // x\nprint(div(2))\n", "def div(x):\n    return 10 // (x + 1)\nprint(div(2))\n"),
        ("import math\ndef root(x):\n    return math.sqrt(x)\nprint(root(9))\n", "def root(x):\n    return x ** 0.5\nprint(root(9))\n"),
    ],
)
def test_behavioral_catches_type_and_exception_divergences(engine: str, original: str, candidate: str) -> None:
    result = verify_py(candidate, _asm(original), mode="behavioral", engine=engine)
    assert result["ok"] is False
    assert result["error"] == "not_equivalent"
    assert result["counterexample"] is not None


@pytest.mark.parametrize("engine", ENGINES)
def test_behavioral_rejects_stack_vs_global_mismatch(engine: str) -> None:
    listing = "PUSH_INT 2\nPUSH_INT 3\nOP 1\nHALT"
    result = verify_py("result = 2 + 3\n", listing, mode="behavioral", engine=engine)
    assert result["ok"] is False
    assert result["error"] == "not_equivalent"
    assert result["counterexample"] is not None


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "impure_source",
    [
        "f = open('should_not_exist.txt', 'w')\n",
        "import os\nprint(1)\n",
        "import random\nprint(1)\n",
        "x = 1\nprint(getattr(x, '__class__'))\n",
    ],
)
def test_sandbox_rejects_impure_programs(engine: str, impure_source: str, tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    original = "print(1)\n"
    result = verify_py(impure_source, _asm(original), mode="behavioral", engine=engine)
    assert result["ok"] is False
    assert result["error"] == "not_verifiable_impure"
    assert not (tmp_path / "should_not_exist.txt").exists()


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_aborts_infinite_loop_even_inside_try(engine: str) -> None:
    # Assemble a TRY block that tries to catch errors around an infinite loop.
    loop_asm = (
        "TRY 4 0\n"
        "JMP 1\n"
        "END_TRY\n"
        "HALT\n"
        "PUSH_INT 99\n"
        "END_TRY\n"
        "HALT\n"
    )
    want_prog = assemble(loop_asm)
    got_prog = compile_py("while True:\n    x = 1\n")
    report = verify_behavioral(want_prog, got_prog, engine=engine, max_steps=500)
    assert report["ok"] is False
    assert report["error"] == "not_verifiable_timeout"

    # When only the candidate loops forever, it is caught as not_equivalent.
    good_asm = _asm("x = 1\n")
    mismatch = verify_py("while True:\n    x = 1\n", good_asm, mode="behavioral", engine=engine)
    assert mismatch["ok"] is False
    assert mismatch["error"] == "not_equivalent"
    assert mismatch["counterexample"]["got"] == "abort:step_limit"


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_guards_huge_exponent_and_sequence_repeat(engine: str) -> None:
    good_asm = _asm("x = 4\n")
    big_pow = verify_py("x = 2 ** 1000000\n", good_asm, mode="behavioral", engine=engine)
    assert big_pow["ok"] is False
    assert big_pow["error"] == "not_verifiable_timeout"

    big_seq = verify_py("x = 'a' * 1000000\n", good_asm, mode="behavioral", engine=engine)
    assert big_seq["ok"] is False
    assert big_seq["error"] == "not_verifiable_timeout"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("original", "refactored"),
    [
        ("x = 1 ** (10 ** 30)\n", "x = 1 ** (10 ** 30) + 0\n"),
        ("x = 0 ** (10 ** 30)\n", "x = 0 * 1\n"),
        ("s = 'abc' * (-5 * 10000)\n", "s = ''\n"),
        ("s = 'abc' * (-2 * 30000)\n", "s = '' + ''\n"),
    ],
)
def test_unit_power_and_negative_repeat_match_across_engines(
    engine: str,
    original: str,
    refactored: str,
) -> None:
    result = verify_py(refactored, _asm(original), mode="behavioral", engine=engine)
    assert result["ok"] is True, result
    assert result["verification"] == "behavioral"


@pytest.mark.parametrize("engine", ENGINES)
def test_huge_negative_repeat_raises_runtime_error_not_resource_limit(engine: str) -> None:
    # CPython rejects multipliers outside Py_ssize_t with OverflowError (RuntimeError);
    # both backends must agree on RuntimeError rather than C++ aborting with resource_limit.
    prog = compile_py("s = 'abc' * (-(10 ** 30))\n")
    out = select_backend(engine).run_toplevel(prog)
    assert out.ok is False
    assert out.abort_code is None
    assert out.error_type == "RuntimeError"


@pytest.mark.skipif(not _cpp_sandbox_available(), reason="native _spacelang_cpp sandbox kernel is not built")
def test_cpp_run_sandboxed_resets_state_and_reports_abort_steps() -> None:
    from spacelang.vm_cpp import VM as NativeVM

    loop_prog = compile_py("x = 1\nwhile True:\n    x = x + 1\n")
    py_out = select_backend("py").run_toplevel(loop_prog, max_steps=100)
    cpp_out = select_backend("cpp").run_toplevel(loop_prog, max_steps=100)
    assert py_out.abort_code == "step_limit"
    assert cpp_out.abort_code == "step_limit"
    assert cpp_out.steps == py_out.steps
    assert cpp_out.steps > 0

    # Reusing a single NativeVM instance after an abort clears stale stack/frames.
    simple = compile_py("x = 2 + 3\nprint(x)\n")
    vm = NativeVM(simple)
    with pytest.raises(BaseException) as exc:
        vm.run_sandboxed(max_steps=2)
    assert getattr(exc.value, "code", None) == "step_limit"
    assert vm.last_steps > 0
    printed: list[str] = []
    res = vm.run_sandboxed(max_steps=100, builtin_overrides={0: lambda *a: printed.append(" ".join(map(str, a)))})
    assert printed == ["5"]
    assert vm.stack == []
    assert res["steps"] == vm.last_steps


def test_static_check_detects_dunder_and_input() -> None:
    assert check_verifiable(compile_py("x = input()\nprint(x)\n")).uses_input is True
    assert check_verifiable(compile_py("x = open('a', 'r')\n")).ok is False
    dunder_prog = assemble(".name __class__=0\nPUSH_INT 1\nGET_ATTR __class__\nHALT\n")
    assert check_verifiable(dunder_prog).ok is False


@pytest.mark.skipif(not _cpp_sandbox_available(), reason="native _spacelang_cpp sandbox kernel is not built")
def test_cpp_and_python_sandbox_backends_agree() -> None:
    assert select_backend("auto").name == "cpp"
    pairs = [
        (
            "def double(v):\n    return v * 2\nprint(double(21))\n",
            "def double(v):\n    return v + v\nprint(double(21))\n",
        ),
        (
            "def double(v):\n    return v * 2\nprint(double(21))\n",
            "def double(v):\n    return 42\nprint(double(21))\n",
        ),
        (
            "x = 1 ** (10 ** 30)\n",
            "x = 1 ** (10 ** 30) + 0\n",
        ),
        (
            "s = 'abc' * (-5 * 10000)\n",
            "s = ''\n",
        ),
        (
            "x = 4\n",
            "x = 2 ** 1000000\n",
        ),
        (
            "print(1)\n",
            "import os\nprint(1)\n",
        ),
        (
            "x = 1\n",
            "while True:\n    x = 1\n",
        ),
        (
            "def make_adder(base):\n    def inner(x):\n        return base + x\n    return inner\nfn = make_adder(5)\nprint(fn(3))\n",
            "def make_adder(base):\n    def inner(x):\n        return x + base\n    return inner\nfn = make_adder(5)\nprint(fn(3))\n",
        ),
    ]
    for original, candidate in pairs:
        asm = _asm(original)
        py_res = verify_py(candidate, asm, mode="behavioral", engine="py")
        cpp_res = verify_py(candidate, asm, mode="behavioral", engine="cpp")
        auto_res = verify_py(candidate, asm, mode="behavioral", engine="auto")
        for other in (cpp_res, auto_res):
            assert py_res["ok"] == other["ok"], (original, candidate, py_res, other)
            assert py_res["error"] == other["error"], (original, candidate, py_res, other)
            assert py_res["verification"] == other["verification"]
            assert py_res["counterexample"] == other["counterexample"]
