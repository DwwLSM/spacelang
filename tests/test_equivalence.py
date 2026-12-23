"""Tests for two-tier (exact + sandboxed differential behavioral) equivalence."""

from __future__ import annotations

import time

import pytest

from spacelang.asm import assemble
from spacelang.equivalence import (
    SandboxConfig,
    _values_equal,
    check_verifiable,
    select_backend,
    verify_behavioral,
)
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
    assert result["counterexample"]["target"] == "func#0"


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


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_blocks_re_module_and_re_compile_builtin(engine: str) -> None:
    good_asm = _asm("print(1)\n")
    res = verify_py("import re\nprint(1)\n", good_asm, mode="behavioral", engine=engine)
    assert res["ok"] is False
    assert res["error"] == "not_verifiable_impure"

    raw_re_call = assemble('PUSH_STR "a+"\nCALL 4000 1\nHALT\n')
    assert check_verifiable(raw_re_call).ok is False
    out = select_backend(engine).run_toplevel(raw_re_call)
    assert out.ok is False
    assert out.abort_code == "unsafe_operation"


@pytest.mark.skipif(not _cpp_sandbox_available(), reason="native _spacelang_cpp sandbox kernel is not built")
def test_cpp_standalone_sandbox_blocks_re_import_and_builtin_without_overrides() -> None:
    from spacelang.errors import SandboxAbort
    from spacelang.vm_cpp import VM as NativeVM

    raw_re_call = assemble('PUSH_STR "a+"\nCALL 4000 1\nHALT\n')
    with pytest.raises(SandboxAbort) as exc1:
        NativeVM(raw_re_call).run_sandboxed(max_steps=100)
    assert exc1.value.code == "unsafe_operation"

    raw_re_import = assemble("IMPORT 3\nHALT\n")
    with pytest.raises(SandboxAbort) as exc2:
        NativeVM(raw_re_import).run_sandboxed(max_steps=100)
    assert exc2.value.code == "unsafe_operation"


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_safe_math_module_blocks_factorial_and_mutation(engine: str) -> None:
    backend = select_backend(engine)
    # Huge math.factorial aborts immediately via pre-call resource_limit check.
    t0 = time.monotonic()
    out_fact = backend.run_toplevel(compile_py("import math\nx = math.factorial(10000000)\n"))
    assert time.monotonic() - t0 < 1.0
    assert out_fact.ok is False
    assert out_fact.abort_code == "resource_limit"

    # Small bounded combinatorial helpers work safely and match across engines.
    out_ok = backend.run_toplevel(
        compile_py(
            "import math\n"
            "res = (math.factorial(10), math.comb(10, 3), math.perm(6, 3), math.lcm(12, 18), math.prod([2, 3, 4]))\n"
        )
    )
    assert out_ok.ok is True
    assert out_ok.globals_["res"] == (3628800, 120, 120, 36, 24)

    # Mutating module attributes is blocked via STORE_ATTR and setattr.
    out_mut = backend.run_toplevel(compile_py("import math\nmath.sqrt = 1\n"))
    assert out_mut.ok is False
    assert out_mut.abort_code == "unsafe_operation"

    out_setattr = backend.run_toplevel(compile_py("import math\nsetattr(math, 'sqrt', 1)\n"))
    assert out_setattr.ok is False
    assert out_setattr.abort_code == "unsafe_operation"

    # Safe math helpers still work cleanly across repeated runs.
    res = verify_py(
        "import math\nprint(math.fabs(-9), math.sqrt(9))\n",
        _asm("print(9.0, 3.0)\n"),
        mode="behavioral",
        engine=engine,
    )
    assert res["ok"] is True, res


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_enforces_in_loop_wall_clock_time_limit(engine: str) -> None:
    loop_prog = compile_py("x = 0\nwhile True:\n    x = x + 1\n")
    t0 = time.monotonic()
    out = select_backend(engine).run_toplevel(loop_prog, max_steps=10_000_000, max_seconds=0.05)
    elapsed = time.monotonic() - t0
    assert out.ok is False
    assert out.abort_code == "time_limit"
    assert elapsed < 1.0

    t1 = time.monotonic()
    report = verify_behavioral(loop_prog, loop_prog, engine=engine, max_steps=10_000_000, max_seconds=0.05)
    assert time.monotonic() - t1 < 1.0
    assert report["ok"] is False
    assert report["error"] == "not_verifiable_timeout"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "source",
    [
        "s = 'a' * 100000\ns = s + s\n",
        "s = 'a' * 60000\nx = f'{s}{s}'\n",
        "def f(*a):\n    return len(a)\nxs = [1] * 60000\ny = f(*xs, *xs)\n",
        "x = (1).to_bytes(10 ** 8, 'big')\n",
        "f = (1).to_bytes\nx = f(length=10 ** 8, byteorder='big')\n",
        "f = (1).to_bytes\nx = f(10 ** 8, 'big')\n",
        "x = type(1).to_bytes(1, 10 ** 8, 'big')\n",
        "s = 'a' * 60000\ns = s.replace('a', 'aa')\n",
        "s = 'a' * 60000\nx = ''.join([s, s])\n",
        "s = 'a' * 60000\nx = s.join('abc')\n",
        "x = 'a'.zfill(200000)\n",
        "xs = [1] * 60000\nxs.extend(xs)\n",
        "x = 2 ** 1000\ny = x ** 1000\n",
        "x = 2 ** 1000\nx = x * x\nx = x * x\nx = x * x\nx = x * x\ny = x * x\n",
    ],
)
def test_sandbox_caps_oom_allocators_and_bignums(engine: str, source: str) -> None:
    out = select_backend(engine).run_toplevel(compile_py(source))
    assert out.ok is False, (engine, source, out)
    assert out.abort_code == "resource_limit", (engine, source, out)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("original", "refactored"),
    [
        ("x = (1).to_bytes(1, 'big')\nprint(len(x))\n", "print(1)\n"),
        ("x = 2 ** 1000\ny = x + x\nprint(y == x * 2)\n", "print(True)\n"),
        ("print('hi', end='!')\n", "print('hi!', end='')\n"),
    ],
)
def test_sandbox_allows_benign_allocators_bignum_add_and_print_kw(
    engine: str,
    original: str,
    refactored: str,
) -> None:
    res = verify_py(refactored, _asm(original), mode="behavioral", engine=engine)
    assert res["ok"] is True, res


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_blocks_print_file_kwarg(engine: str) -> None:
    out = select_backend(engine).run_toplevel(compile_py("print('hi', file=1)\n"))
    assert out.ok is False
    assert out.abort_code == "unsafe_operation"


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "source",
    [
        "s = '%*s' % (200000, 'a')\n",
        "s = '%.*f' % (200000, 1.5)\n",
        "s = '%% %*s' % (200000, 'a')\n",
        "s = '%d %*s' % (1000000, 200000, 'a')\n",
    ],
)
def test_sandbox_blocks_oversized_percent_star_format(engine: str, source: str) -> None:
    out = select_backend(engine).run_toplevel(compile_py(source))
    assert out.ok is False, (engine, source, out)
    assert out.abort_code == "resource_limit", (engine, source, out)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("original", "refactored"),
    [
        ("print('%*d' % (5, 1000 * 1000))\n", "print('1000000')\n"),
        ("print('%% %*d' % (5, 1000 * 1000))\n", "print('% 1000000')\n"),
        ("print('%d %*s' % (1000 * 1000, 5, 'a'))\n", "print('1000000     a')\n"),
    ],
)
def test_sandbox_allows_benign_percent_star_with_large_value_arg(
    engine: str,
    original: str,
    refactored: str,
) -> None:
    res = verify_py(refactored, _asm(original), mode="behavioral", engine=engine)
    assert res["ok"] is True, res


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("original", "refactored"),
    [
        ("print('{} + {} = {}'.format(1, 2, 3))\n", "print('1 + 2 = 3')\n"),
        ("f = '{name:.2f}'.format\nprint(f(name=1.5))\n", "print('1.50')\n"),
        ("print('{name:.2f}'.format_map({'name': 1.5}))\n", "print('1.50')\n"),
    ],
)
def test_sandbox_allows_safe_str_format(engine: str, original: str, refactored: str) -> None:
    res = verify_py(refactored, _asm(original), mode="behavioral", engine=engine)
    assert res["ok"] is True, res


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("source", "expected_code"),
    [
        ("import math\nx = '{0.__self__}'.format(math.sqrt)\n", "unsafe_operation"),
        ("import math\nfmt = '{' + '0.__self__' + '}'\nx = fmt.format(math.sqrt)\n", "unsafe_operation"),
        ("import math\nf = '{0.__self__}'.format\nx = f(math.sqrt)\n", "unsafe_operation"),
        ("import math\nf = getattr('{0.__self__}', 'format')\nx = f(math.sqrt)\n", "unsafe_operation"),
        ("x = type('').format('{0}', 1)\n", "unsafe_operation"),
        ("x = '{0:{1}}'.format('a', 10)\n", "unsafe_operation"),
        ("x = '{0:200000}'.format('a')\n", "resource_limit"),
    ],
)
def test_sandbox_blocks_unsafe_or_oversized_str_format(
    engine: str,
    source: str,
    expected_code: str,
) -> None:
    out = select_backend(engine).run_toplevel(compile_py(source))
    assert out.ok is False, (engine, source, out)
    assert out.abort_code == expected_code, (engine, source, out)


def test_values_equal_does_not_poison_memo_on_backtracking() -> None:
    # A speculative mismatch inside a dict/set comparison must not poison later
    # comparisons of the same object-id pair.
    shared_a = [1]
    shared_b = [2]
    dict_left = {"first": shared_a, "second": shared_a}
    dict_right = {"other": shared_b, "second": shared_b}
    assert _values_equal(dict_left, dict_right) is False

    # Genuine backtracking where key "x" fails against "y" then succeeds against "x",
    # followed by a distinct pair that must NOT be falsely treated as equal.
    box_l = [10]
    box_r = [20]
    left = {"k1": box_l, "k2": [10]}
    right = {"k1": box_r, "k2": box_r}
    assert _values_equal(left, right) is False

    # Cyclic structures: equal cycles match, unequal cycles (even with wrappers) do not.
    cyc_a: list = [1]
    cyc_a.append(cyc_a)
    cyc_b: list = [1]
    cyc_b.append(cyc_b)
    cyc_c: list = [2]
    cyc_c.append(cyc_c)
    assert _values_equal(cyc_a, cyc_b) is True
    assert _values_equal(cyc_a, cyc_c) is False

    wrap_a: list = [None, 1]
    wrap_a[0] = [wrap_a]
    wrap_b: list = [None, 2]
    wrap_b[0] = [wrap_b]
    assert _values_equal({"w": wrap_a, "inner": wrap_a[0]}, {"w": wrap_b, "inner": wrap_b[0]}) is False


@pytest.mark.parametrize("engine", ENGINES)
def test_behavioral_compares_globals_when_assembly_leaves_stack_value(engine: str) -> None:
    want = assemble(
        ".name x=0\n"
        "PUSH_INT 1\n"
        "STORE_GLOBAL x\n"
        "PUSH_INT 2\n"
        "HALT\n"
    )
    got = assemble(
        ".name x=0\n"
        "PUSH_INT 99\n"
        "STORE_GLOBAL x\n"
        "PUSH_INT 2\n"
        "HALT\n"
    )
    report = verify_behavioral(want, got, engine=engine)
    assert report["ok"] is False
    assert report["error"] == "not_equivalent"
    assert report["counterexample"] is not None
    assert "globals=" in report["counterexample"]["want"]


@pytest.mark.parametrize("engine", ENGINES)
def test_uses_input_rejects_unmatched_uncalled_function_but_allows_called_helper_refactor(engine: str) -> None:
    # An uncalled function in an input() program that disappears/changes arity cannot be verified.
    want_uncalled = (
        "def unused_api(a, b):\n    return a + b\n"
        "s = input()\nprint(s)\n"
    )
    got_uncalled = (
        "def unused_api(a):\n    return a\n"
        "s = input()\nprint(s)\n"
    )
    res_uncalled = verify_py(got_uncalled, _asm(want_uncalled), mode="behavioral", engine=engine)
    assert res_uncalled["ok"] is False
    assert res_uncalled["error"] == "not_verifiable"

    # A helper that IS exercised during stdin runs can still be refactored/inlined cleanly.
    want_called = (
        "def fmt(a, b):\n    return a + '-' + b\n"
        "x = input()\ny = input()\nprint(fmt(x, y))\n"
    )
    got_called = (
        "def join_pair(a, b, sep):\n    return a + sep + b\n"
        "x = input()\ny = input()\nprint(join_pair(x, y, '-'))\n"
    )
    res_called = verify_py(got_called, _asm(want_called), mode="behavioral", engine=engine)
    assert res_called["ok"] is True, res_called


def test_values_equal_large_dicts_and_sets_are_linear_time() -> None:
    n = 20_000
    d1 = {f"k{i}": i for i in range(n)}
    d2 = {f"k{i}": i for i in range(n)}
    d3 = {f"k{i}": i for i in range(n)}
    d3[f"k{n - 1}"] = -1

    s1 = set(range(n))
    s2 = set(range(n))
    s3 = set(range(n))
    s3.remove(n - 1)
    s3.add(-1)

    t0 = time.monotonic()
    assert _values_equal(d1, d2) is True
    assert _values_equal(d1, d3) is False
    assert _values_equal(s1, s2) is True
    assert _values_equal(s1, s3) is False
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0, f"expected linear-time dict/set comparison, took {elapsed:.2f}s"


def test_values_equal_bucketed_nan_and_strict_types() -> None:
    nan1 = float("nan")
    nan2 = float("nan")
    assert _values_equal({nan1: 1}, {nan2: 1}) is True
    assert _values_equal({nan1: 1}, {nan2: 2}) is False
    assert _values_equal({(1, nan1)}, {(1, nan2)}) is True
    assert _values_equal({(1, nan1)}, {(True, nan2)}) is False
    assert _values_equal({frozenset({1, nan1}): "ok"}, {frozenset({nan2, 1}): "ok"}) is True
    assert _values_equal(frozenset({1}), frozenset({True})) is False

    assert _values_equal({1: "a"}, {True: "a"}) is False
    assert _values_equal({1: "a"}, {1.0: "a"}) is False
    assert _values_equal({(1,): "a"}, {(True,): "a"}) is False
    assert _values_equal({1}, {True}) is False
    assert _values_equal({1}, {1.0}) is False


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_config_propagates_custom_limits(engine: str) -> None:
    backend = select_backend(engine)
    small_seq_cfg = SandboxConfig(max_seq_len=20)
    out_seq = backend.run_toplevel(compile_py("s = 'a' * 25\n"), config=small_seq_cfg)
    assert out_seq.ok is False
    assert out_seq.abort_code == "resource_limit"

    out_ok = backend.run_toplevel(compile_py("s = 'a' * 20\n"), config=small_seq_cfg)
    assert out_ok.ok is True

    tiny_step_cfg = SandboxConfig(max_steps=5)
    out_steps = backend.run_toplevel(compile_py("x = 0\nfor i in range(10):\n    x = x + i\n"), config=tiny_step_cfg)
    assert out_steps.ok is False
    assert out_steps.abort_code == "step_limit"


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_blocks_store_index_slice_and_dict_bombs(engine: str) -> None:
    backend = select_backend(engine)
    # Exponential doubling via slice assignment a[0:0] = a.
    out_slice = backend.run_toplevel(compile_py("a = [1]\nfor i in range(30):\n    a[0:0] = a\n"))
    assert out_slice.ok is False
    assert out_slice.abort_code == "resource_limit"

    # Unsized iterator slice assignment (step == 1) via raw GET_ITER -> STORE_INDEX:
    # range(15) passes safe_range (<= 20), then 15 + 15 > 20 must be caught by STORE_INDEX.
    unsized_step1 = assemble(
        "PUSH_INT 15\n"
        "CALL 8 1\n"
        "GET_ITER\n"
        "PUSH_INT 1\n"
        "BUILD_LIST 1\n"
        "PUSH_INT 15\n"
        "OP 3\n"
        "PUSH_INT 0\n"
        "PUSH_INT 0\n"
        "PUSH_NONE\n"
        "BUILD_SLICE\n"
        "STORE_INDEX\n"
        "HALT\n"
    )
    out_unsized = backend.run_toplevel(unsized_step1, config=SandboxConfig(max_seq_len=20))
    assert out_unsized.ok is False
    assert out_unsized.abort_code == "resource_limit"
    assert "slice assignment" in (out_unsized.error_msg or "")

    # Benign unsized iterator slice assignment must preserve elements (not exhaust the iterator).
    unsized_benign = assemble(
        ".name target=0\n"
        "PUSH_INT 10\n"
        "PUSH_INT 20\n"
        "BUILD_LIST 2\n"
        "STORE_GLOBAL target\n"
        "PUSH_INT 3\n"
        "CALL 8 1\n"
        "GET_ITER\n"
        "LOAD_GLOBAL target\n"
        "PUSH_INT 0\n"
        "PUSH_INT 0\n"
        "PUSH_NONE\n"
        "BUILD_SLICE\n"
        "STORE_INDEX\n"
        "LOAD_GLOBAL target\n"
        "HALT\n"
    )
    out_benign = backend.run_toplevel(unsized_benign, config=SandboxConfig(max_seq_len=20))
    assert out_benign.ok is True, out_benign
    assert out_benign.return_value == [0, 1, 2, 10, 20]

    # Unsized iterator on extended slice (step != 1) preserves ValueError without unbounded allocation.
    unsized_step2 = assemble(
        "PUSH_INT 15\n"
        "CALL 8 1\n"
        "GET_ITER\n"
        "PUSH_INT 1\n"
        "PUSH_INT 2\n"
        "PUSH_INT 3\n"
        "PUSH_INT 4\n"
        "BUILD_LIST 4\n"
        "PUSH_NONE\n"
        "PUSH_NONE\n"
        "PUSH_INT 2\n"
        "BUILD_SLICE\n"
        "STORE_INDEX\n"
        "HALT\n"
    )
    out_ext = backend.run_toplevel(unsized_step2, config=SandboxConfig(max_seq_len=20))
    assert out_ext.ok is False
    assert out_ext.abort_code is None
    assert out_ext.error_type == "RuntimeError"

    # Dict growth via STORE_INDEX respects max_seq_len.
    out_dict = backend.run_toplevel(
        compile_py("d = {}\nfor i in range(25):\n    d[i] = i\n"),
        config=SandboxConfig(max_seq_len=20),
    )
    assert out_dict.ok is False
    assert out_dict.abort_code == "resource_limit"


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_str_replace_preguard_blocks_bomb_without_false_rejects(engine: str) -> None:
    backend = select_backend(engine)
    for src in (
        "s = 'a' * 100000\nb = 'b' * 100000\nx = s.replace('a', b)\n",
        "s = 'a' * 100000\nb = 'b' * 100000\nx = s.replace('a', b, -1)\n",
        "s = 'a' * 100000\nb = 'b' * 100000\nx = s.replace('', b)\n",
    ):
        t0 = time.monotonic()
        out = backend.run_toplevel(compile_py(src))
        assert time.monotonic() - t0 < 1.0
        assert out.ok is False, (engine, src, out)
        assert out.abort_code == "resource_limit", (engine, src, out)

    # Zero false rejects: pattern absent, count == 0, or small bounded count.
    for src in (
        "s = 'a' * 50000\nb = 'b' * 100000\nx = s.replace('z', b)\n",
        "s = 'a' * 50000\nb = 'b' * 100000\nx = s.replace('a', b, 0)\n",
        "s = 'a' * 50000\nx = s.replace('a', 'bb', 1)\n",
    ):
        out = backend.run_toplevel(compile_py(src))
        assert out.ok is True, (engine, src, out)


@pytest.mark.skipif(not _cpp_sandbox_available(), reason="native _spacelang_cpp sandbox kernel is not built")
def test_cpp_standalone_sandbox_blocks_getattr_and_setattr_without_overrides() -> None:
    from spacelang.errors import SandboxAbort
    from spacelang.vm_cpp import VM as NativeVM

    raw_getattr = assemble('PUSH_INT 1\nPUSH_STR "__class__"\nCALL 11 2\nHALT\n')
    with pytest.raises(SandboxAbort) as exc1:
        NativeVM(raw_getattr).run_sandboxed(max_steps=100)
    assert exc1.value.code == "unsafe_operation"

    raw_setattr = assemble('PUSH_INT 1\nPUSH_STR "x"\nPUSH_INT 2\nCALL 12 3\nHALT\n')
    with pytest.raises(SandboxAbort) as exc2:
        NativeVM(raw_setattr).run_sandboxed(max_steps=100)
    assert exc2.value.code == "unsafe_operation"


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_left_shift_guard_and_bitwise_behavioral_equivalence(engine: str) -> None:
    backend = select_backend(engine)
    for src in (
        "x = 1 << 100000000\n",
        "x = True << 100000\n",
        "x = (-1) << 100000\n",
        "x = 1 << (1 << 80)\n",
    ):
        t0 = time.monotonic()
        out = backend.run_toplevel(compile_py(src))
        assert time.monotonic() - t0 < 1.0
        assert out.ok is False, (engine, src, out)
        assert out.abort_code == "resource_limit", (engine, src, out)

    # Zero left-shift and negative shift count are not falsely blocked.
    for src in ("x = 0 << 100000000\n", "x = False << 100000000\n"):
        out = backend.run_toplevel(compile_py(src))
        assert out.ok is True, (engine, src, out)
        assert out.globals_["x"] == 0

    out_neg = backend.run_toplevel(compile_py("x = 1 << -1\n"))
    assert out_neg.ok is False
    assert out_neg.abort_code is None
    assert out_neg.error_type == "RuntimeError"

    # Unary invert preserves float TypeError distinction against (-x - 1).
    eq_same = verify_behavioral(
        compile_py("def f(x):\n    return ~x\n"),
        compile_py("def f(x):\n    return ~(x ^ 0)\n"),
        engine=engine,
    )
    assert eq_same["ok"] is True, eq_same
    eq_diff = verify_behavioral(
        compile_py("def f(x):\n    return ~x\n"),
        compile_py("def f(x):\n    return -x - 1\n"),
        engine=engine,
    )
    assert eq_diff["ok"] is False, eq_diff
    assert eq_diff["error"] == "not_equivalent", eq_diff


def test_standalone_sandbox_dense_builtin_parity_across_all_call_opcodes() -> None:
    from spacelang.errors import SandboxAbort
    from spacelang.equivalence import SafeVM, check_verifiable
    from spacelang.ir import BuiltinID, Instr, OP, Program

    runners: list[tuple[str, object]] = [
        ("py", lambda prog: SafeVM(prog, max_steps=200).run()),
    ]
    if _cpp_sandbox_available():
        from spacelang.vm_cpp import VM as NativeVM

        runners.append(("cpp", lambda prog: NativeVM(prog).run_sandboxed(max_steps=200)["result"]))

    # 1. Static check_verifiable still accepts safe getattr/setattr (not in FORBIDDEN_BUILTINS).
    assert check_verifiable(compile_py("x = getattr('abc', 'upper')\n")).ok is True

    # 2. Standalone mode without overrides: math (17..25) allowed via CALL_BUILTIN & CALL_BUILTIN_EX.
    math_direct = Program(instrs=[Instr(OP.PUSH_INT, [9]), Instr(OP.CALL_BUILTIN, [int(BuiltinID.MATH_SQRT), 1]), Instr(OP.HALT)])
    math_ex = Program(
        instrs=[
            Instr(OP.PUSH_INT, [9]),
            Instr(OP.BUILD_LIST, [1]),
            Instr(OP.BUILD_DICT, [0]),
            Instr(OP.CALL_BUILTIN_EX, [int(BuiltinID.MATH_SQRT)]),
            Instr(OP.HALT),
        ]
    )
    for name, run_fn in runners:
        assert run_fn(math_direct) == 3.0, name
        assert run_fn(math_ex) == 3.0, name

    # 3. Standalone mode without overrides: 10 (open), 11 (getattr), 12 (setattr), and 26..30 blocked
    #    across CALL_BUILTIN, CALL_BUILTIN_KW, and CALL_BUILTIN_EX on BOTH engines.
    blocked_ids = (
        int(BuiltinID.OPEN),
        int(BuiltinID.GETATTR),
        int(BuiltinID.SETATTR),
        int(BuiltinID.RANDOM_RANDOM),
        int(BuiltinID.RANDOM_RANDINT),
        int(BuiltinID.OS_SYSTEM),
        int(BuiltinID.RE_COMPILE),
        int(BuiltinID.SYS_EXIT),
    )
    for bid in blocked_ids:
        variants = [
            Program(instrs=[Instr(OP.CALL_BUILTIN, [bid, 0]), Instr(OP.HALT)]),
            Program(
                instrs=[
                    Instr(OP.PUSH_INT, [0]),
                    Instr(OP.PUSH_INT, [1]),
                    Instr(OP.CALL_BUILTIN_KW, [bid, 0, 1]),
                    Instr(OP.HALT),
                ],
                names={"k": 0},
            ),
            Program(
                instrs=[
                    Instr(OP.BUILD_LIST, [0]),
                    Instr(OP.BUILD_DICT, [0]),
                    Instr(OP.CALL_BUILTIN_EX, [bid]),
                    Instr(OP.HALT),
                ]
            ),
        ]
        for prog in variants:
            for name, run_fn in runners:
                with pytest.raises(SandboxAbort) as exc:
                    run_fn(prog)
                assert exc.value.code == "unsafe_operation", (name, bid, exc.value)


@pytest.mark.parametrize("engine", ENGINES)
def test_behavioral_equivalence_for_walrus_decorators_and_lambdas(engine: str) -> None:
    # 1. Walrus refactor matches non-walrus equivalent (and catches divergence).
    eq_walrus = verify_behavioral(
        compile_py("def f(xs):\n    out = [y * 2 for x in xs if (y := x + 1) > 2]\n    return out\n"),
        compile_py("def f(xs):\n    out = []\n    for x in xs:\n        y = x + 1\n        if y > 2:\n            out.append(y * 2)\n    return out\n"),
        engine=engine,
    )
    assert eq_walrus["ok"] is True, eq_walrus

    diff_walrus = verify_behavioral(
        compile_py("def f(xs):\n    return [y * 2 for x in xs if (y := x + 1) > 2]\n"),
        compile_py("def f(xs):\n    return [y * 3 for x in xs if (y := x + 1) > 2]\n"),
        engine=engine,
    )
    assert diff_walrus["ok"] is False and diff_walrus["error"] == "not_equivalent", diff_walrus

    # 2. Nested @memoize recursion inside solve(n) matches iterative solve(n) across probed inputs.
    memo_fib = (
        "def solve(n):\n"
        "    if n < 0:\n"
        "        return 0\n"
        "    def memo(fn):\n"
        "        cache = {}\n"
        "        def wrap(k):\n"
        "            if k in cache:\n"
        "                return cache[k]\n"
        "            val = fn(k)\n"
        "            cache[k] = val\n"
        "            return val\n"
        "        return wrap\n"
        "    @memo\n"
        "    def fib(k):\n"
        "        return k if k < 2 else fib(k - 1) + fib(k - 2)\n"
        "    return fib(n)\n"
        "print(solve(10))\n"
    )
    iter_fib = (
        "def solve(n):\n"
        "    if n < 0:\n"
        "        return 0\n"
        "    a = 0\n"
        "    b = 1\n"
        "    for _ in range(n):\n"
        "        a, b = b, a + b\n"
        "    return a\n"
        "print(solve(10))\n"
    )
    eq_dec = verify_behavioral(compile_py(memo_fib), compile_py(iter_fib), engine=engine)
    assert eq_dec["ok"] is True, eq_dec

    # 3. Non-callable decorator return (@lambda f: 42) matches constant refactor
    #    with zero leaked __spacelang_temp_* globals.
    eq_const = verify_behavioral(
        compile_py("def f(x):\n    @lambda fn: 42\n    def answer():\n        return 0\n    return answer + x\nresult = f(8)\n"),
        compile_py("def f(x):\n    return 42 + x\nresult = f(8)\n"),
        engine=engine,
    )
    assert eq_const["ok"] is True, eq_const

    # 4. Lambda closure refactor matches nested def closure.
    eq_lam = verify_behavioral(
        compile_py("def make(x):\n    return lambda y=5: x + y\nresult = (make(3)(), make(3)(7))\n"),
        compile_py("def make(x):\n    def add(y=5):\n        return x + y\n    return add\nresult = (make(3)(), make(3)(7))\n"),
        engine=engine,
    )
    assert eq_lam["ok"] is True, eq_lam

    # 5. Module-level decorated refactor aligns cleanly and leaks zero __spacelang_temp_* globals.
    mod_dec_a = (
        "def double(fn):\n"
        "    return lambda x: fn(x) * 2\n"
        "@double\n"
        "def inc(x):\n"
        "    return x + 1\n"
        "result = inc(5)\n"
    )
    mod_dec_b = (
        "def double(fn):\n"
        "    return lambda x: fn(x) + fn(x)\n"
        "@double\n"
        "def inc(x):\n"
        "    return 1 + x\n"
        "result = inc(5)\n"
    )
    eq_mod_dec = verify_behavioral(compile_py(mod_dec_a), compile_py(mod_dec_b), engine=engine)
    assert eq_mod_dec["ok"] is True, eq_mod_dec


@pytest.mark.parametrize("engine", ENGINES)
def test_batch1_sandbox_escape_type_mro_and_single_step_dos_blocked(engine: str) -> None:
    from spacelang.equivalence import select_backend
    from spacelang.ir import Instr, OP, Program

    backend = select_backend(engine)

    # C1: 3-arg type() class creation + str subclass startswith bypass must be blocked.
    escape_src = (
        "S = type('S', (type(''),), {'startswith': ''.endswith})\n"
        "mro = getattr(type(1), S('__mro__'))\n"
        "res = getattr(mro[1], S('__subclasses__'))()\n"
    )
    out = backend.run_toplevel(compile_py(escape_src))
    assert out.ok is False and out.abort_code == "unsafe_operation", (engine, out)

    # 1-arg type(x) still works.
    ok_type = backend.run_toplevel(compile_py("x = type(1) == type(2)\n"))
    assert ok_type.ok is True and ok_type.globals_["x"] is True, (engine, ok_type)

    # type.mro blocked via getattr, GET_ATTR, and CALL_METHOD.
    for src in (
        "x = getattr(type(1), 'mro')\n",
        "x = type(1).mro\n",
        "x = type(1).mro()\n",
    ):
        mro_out = backend.run_toplevel(compile_py(src))
        assert mro_out.ok is False and mro_out.abort_code == "unsafe_operation", (engine, src, mro_out)

    # type(x)(...) constructor bypasses (bytes/range) blocked before allocation.
    for src in (
        "b = type((0).to_bytes(1, 'big'))(100000000)\n",
        "r = type(range(0))(100000000)\n",
    ):
        ctor_out = backend.run_toplevel(compile_py(src))
        assert ctor_out.ok is False and ctor_out.abort_code == "resource_limit", (engine, src, ctor_out)

    # Surrogate printf width bypass blocked on both engines (runtime-created & host-supplied).
    surrogate_runtime_src = (
        "s = (0xD800).to_bytes(2, 'little').decode('utf-16-le', 'surrogatepass')\n"
        "x = (s + '%100000000s') % 'a'\n"
    )
    surrogate_out = backend.run_toplevel(compile_py(surrogate_runtime_src))
    assert surrogate_out.ok is False and surrogate_out.abort_code == "resource_limit", (engine, surrogate_out)

    surrogate_fn_out = backend.call_function(
        compile_py("def f(fmt):\n    return fmt % 'a'\n"),
        0,
        ["\ud800%100000000s"],
    )
    assert surrogate_fn_out.ok is False and surrogate_fn_out.abort_code == "resource_limit", (
        engine,
        surrogate_fn_out,
    )

    # str.translate pre-check and variadic set.update pre-check.
    translate_out = backend.run_toplevel(
        compile_py("x = ('a' * 1000).translate({97: 'b' * 200})\n"),
    )
    assert translate_out.ok is False and translate_out.abort_code == "resource_limit", (engine, translate_out)

    set_upd = backend.run_toplevel(
        compile_py("s = set()\ns.update(range(60000), range(60000, 120000))\n"),
        max_steps=50000,
    )
    assert set_upd.ok is False and set_upd.abort_code == "resource_limit", (engine, set_upd)

    # Call-stack depth cap and STORE_LOCAL slot cap.
    rec_out = backend.run_toplevel(
        compile_py("def f(n):\n    return f(n + 1)\nf(0)\n"),
    )
    assert rec_out.ok is False and rec_out.abort_code == "resource_limit", (engine, rec_out)

    big_slot = Program(
        instrs=[
            Instr(OP.DEF, [0, 0]),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.STORE_LOCAL, [5000]),
            Instr(OP.RET),
            Instr(OP.CALL_USER, [0, 0]),
            Instr(OP.HALT),
        ],
        funcs={0: (1, 4)},
    )
    slot_out = backend.run_toplevel(big_slot)
    assert slot_out.ok is False and slot_out.abort_code == "resource_limit", (engine, slot_out)


@pytest.mark.skipif(
    not _cpp_sandbox_available(),
    reason="native _spacelang_cpp sandbox kernel is not built",
)
def test_cpp_vm_rejects_lone_surrogates_in_push_str() -> None:
    """csrc/lowering.cpp must reject lone UTF-16 surrogates in PUSH_STR IR with ValueError."""
    from spacelang.ir import Instr, OP, Program
    from spacelang.vm_cpp import VM as CppVM

    for cp in (0xD800, 0xDBFF, 0xDC00, 0xDFFF):
        prog = Program(
            instrs=[
                Instr(OP.PUSH_STR, [1, cp]),
                Instr(OP.HALT),
            ]
        )
        with pytest.raises(ValueError, match="Unicode scalar"):
            CppVM(prog)


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_list_iadd_bounds_unsized_and_infinite_iterables(engine: str) -> None:
    """`list +=` on unsized/infinite iterables must enforce max_seq_len before unbounded growth."""
    from spacelang.equivalence import SandboxConfig, select_backend

    backend = select_backend(engine)
    prog = compile_py("def f(it):\n    a = [1, 2]\n    a += it\n    return a\n")
    cfg = SandboxConfig(max_seq_len=16, max_steps=10_000, max_seconds=1.0)

    def infinite_gen():
        while True:
            yield 1

    # Infinite generator must abort with resource_limit immediately without OOM/hang.
    inf_out = backend.call_function(prog, 0, [infinite_gen()], config=cfg)
    assert inf_out.ok is False and inf_out.abort_code == "resource_limit", (engine, inf_out)

    # Unsized range_iterator exceeding remaining budget (14) must abort with resource_limit.
    iter_out = backend.call_function(prog, 0, [iter(range(10**9))], config=cfg)
    assert iter_out.ok is False and iter_out.abort_code == "resource_limit", (engine, iter_out)

    # Generator fitting within remaining budget succeeds with exact elements.
    ok_out = backend.call_function(prog, 0, [(i for i in range(5))], config=cfg)
    assert ok_out.ok is True and ok_out.return_value == [1, 2, 0, 1, 2, 3, 4], (engine, ok_out)

    # Non-iterable RHS still raises CPython TypeError cleanly (wrapped by VM with error_cause='TypeError').
    bad_out = backend.call_function(prog, 0, [42], config=cfg)
    assert bad_out.ok is False and bad_out.abort_code is None and bad_out.error_cause == "TypeError", (
        engine,
        bad_out,
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_batch1_immutable_closure_and_for_iter_non_iterator_safety(engine: str) -> None:
    from spacelang.equivalence import select_backend
    from spacelang.ir import Instr, OP, Program

    backend = select_backend(engine)

    # C2: Mutating Closure.positional_count must be blocked (never heap OOB).
    mut_src = (
        "def make():\n"
        "    def inner(a, b=1):\n"
        "        return a + b\n"
        "    return inner\n"
        "fn = make()\n"
        "fn.positional_count = 100\n"
        "res = fn(1, 2)\n"
    )
    mut_out = backend.run_toplevel(compile_py(mut_src))
    assert mut_out.ok is False and mut_out.abort_code == "unsafe_operation", (engine, mut_out)

    # Direct setattr on Closure also raises AttributeError even outside sandbox.
    from spacelang.vm_py import Closure

    c = Closure(0, [], ["a"], {"a": 1})
    assert isinstance(c.parameter_names, tuple)
    assert isinstance(c.cells, tuple)
    with pytest.raises(AttributeError):
        c.positional_count = 99
    with pytest.raises(TypeError):
        c.defaults["a"] = 2

    # C3: FOR_ITER on non-iterator raises RuntimeError (wrapping TypeError) cleanly instead of segfaulting.
    bad_iter = Program(
        instrs=[
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.FOR_ITER, [2]),
            Instr(OP.HALT),
        ]
    )
    iter_out = backend.run_toplevel(bad_iter)
    assert iter_out.ok is False and iter_out.abort_code is None, (engine, iter_out)
    assert iter_out.error_type == "RuntimeError", (engine, iter_out)
    assert "not an iterator" in iter_out.error_msg, (engine, iter_out)


def test_batch1_cpp_vm_reentrancy_guard() -> None:
    if not _cpp_sandbox_available():
        pytest.skip("C++ VM extension unavailable")
    from spacelang.ir import BuiltinID, Instr, OP, Program
    from spacelang.vm_cpp import VM as NativeVM

    prog = Program(
        instrs=[
            Instr(OP.CALL_BUILTIN, [int(BuiltinID.PRINT), 0]),
            Instr(OP.HALT),
        ]
    )
    vm = NativeVM(prog)
    caught: list[str] = []

    def _reenter(*_args):
        try:
            vm.run_sandboxed(max_steps=10)
        except Exception as exc:  # noqa: BLE001
            caught.append(str(exc))
        return None

    vm.run_sandboxed(max_steps=50, builtin_overrides={int(BuiltinID.PRINT): _reenter})
    assert caught and "already executing" in caught[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_batch2_equivalence_soundness_mutations_defaults_causes_and_closures(engine: str) -> None:
    # 1. In-place argument mutation must be detected as not_equivalent.
    mut_want = "def f(xs):\n    xs.append(1)\n    return 0\n"
    mut_got = "def f(xs):\n    return 0\n"
    res_mut = verify_behavioral(compile_py(mut_want), compile_py(mut_got), engine=engine)
    assert res_mut["ok"] is False and res_mut["error"] == "not_equivalent", (engine, res_mut)

    # 2. Top-level default-argument change must be detected even when function body is unchanged.
    def_want = "def f(x, y=1):\n    return x + y\n"
    def_got = "def f(x, y=2):\n    return x + y\n"
    res_def = verify_behavioral(compile_py(def_want), compile_py(def_got), engine=engine)
    assert res_def["ok"] is False and res_def["error"] == "not_equivalent", (engine, res_def)

    # Parameter renaming with same default value must still pass.
    def_rename = "def f(a, b=1):\n    return a + b\n"
    res_rename = verify_behavioral(compile_py(def_want), compile_py(def_rename), engine=engine)
    assert res_rename["ok"] is True, (engine, res_rename)

    # 3. Closure default-argument change must be detected.
    cdef_want = "fn = lambda x, y=1: x + y\n"
    cdef_got = "fn = lambda x, y=2: x + y\n"
    res_cdef = verify_behavioral(compile_py(cdef_want), compile_py(cdef_got), engine=engine)
    assert res_cdef["ok"] is False and res_cdef["error"] == "not_equivalent", (engine, res_cdef)

    # 4. Distinct runtime exception causes (ZeroDivisionError vs KeyError / ValueError) must NOT match.
    div_zero = "def f(x):\n    if x == 0:\n        return 1 / 0\n    return x\n"
    key_err = "def f(x):\n    if x == 0:\n        return {}['k']\n    return x\n"
    unpack_err = "def f(x):\n    if x == 0:\n        a, b = [1]\n        return a\n    return x\n"
    res_err1 = verify_behavioral(compile_py(div_zero), compile_py(key_err), engine=engine)
    assert res_err1["ok"] is False and res_err1["error"] == "not_equivalent", (engine, res_err1)
    res_err2 = verify_behavioral(compile_py(div_zero), compile_py(unpack_err), engine=engine)
    assert res_err2["ok"] is False and res_err2["error"] == "not_equivalent", (engine, res_err2)

    # 5. Stdout before identical exception must match.
    out_a = "def f(x):\n    if x == 0:\n        print('a')\n        return 1 / 0\n    return x\n"
    out_b = "def f(x):\n    if x == 0:\n        print('b')\n        return 1 / 0\n    return x\n"
    res_out = verify_behavioral(compile_py(out_a), compile_py(out_b), engine=engine)
    assert res_out["ok"] is False and res_out["error"] == "not_equivalent", (engine, res_out)

    # 6. Required keyword-only closures and depth >= 2 curried closures must fail closed (never ok=True).
    kw_want = "fn = lambda *, k: k\n"
    kw_got = "fn = lambda *, k: k + 1\n"
    res_kw = verify_behavioral(compile_py(kw_want), compile_py(kw_got), engine=engine)
    assert res_kw["ok"] is False, (engine, res_kw)

    curry_want = "def f(a):\n    return lambda b: lambda c: lambda d: a + b + c + d\n"
    curry_got = "def f(a):\n    return lambda b: lambda c: lambda d: a + b + c + d + 1\n"
    res_curry = verify_behavioral(compile_py(curry_want), compile_py(curry_got), engine=engine)
    assert res_curry["ok"] is False, (engine, res_curry)

    # 7. strict_globals=True catches global divergence even when stdout is non-empty.
    sg_want = "x = 1\nprint('hi')\n"
    sg_got = "x = 2\nprint('hi')\n"
    assert verify_behavioral(compile_py(sg_want), compile_py(sg_got), engine=engine, strict_globals=False)["ok"] is True
    res_sg = verify_behavioral(compile_py(sg_want), compile_py(sg_got), engine=engine, strict_globals=True)
    assert res_sg["ok"] is False and res_sg["error"] == "not_equivalent", (engine, res_sg)


def test_batch2_typed_key_cycle_guard_and_comparison_node_budget() -> None:
    from spacelang.equivalence import _ComparisonLimitExceeded, _short_repr, _typed_key

    # Cyclic containers must not crash _typed_key with RecursionError.
    cyclic: list = []
    cyclic.append(cyclic)
    key = _typed_key(cyclic)
    assert key == ("list", (("<cycle>", "list"),))

    # Structures exceeding the comparison node budget raise _ComparisonLimitExceeded.
    big1 = list(range(260_000))
    big2 = list(range(260_000))
    with pytest.raises(_ComparisonLimitExceeded):
        _values_equal(big1, big2)

    # _short_repr stays bounded and fast even on huge containers.
    huge = list(range(100_000))
    rendered = _short_repr(huge)
    assert len(rendered) <= 80 and "..." in rendered

    # R11: 25-level shared-reference binary DAG in _typed_key must hit node budget fast.
    dag: list = [1, 2]
    for _ in range(25):
        dag = [dag, dag]
    t0 = time.monotonic()
    dag_key = _typed_key(dag)
    assert time.monotonic() - t0 < 0.5
    assert "<budget>" in repr(dag_key)


@pytest.mark.parametrize("engine", ENGINES)
def test_batch25_r3_r4_r5_r8_r11_parity_and_compat(engine: str) -> None:
    from spacelang.equivalence import SandboxConfig, select_backend
    from spacelang.ir import Instr, OP, Program

    backend = select_backend(engine)
    small_cfg = SandboxConfig(max_seq_len=1000, max_int_bits=16_384)

    # R3: str.translate with list/tuple table must be caught by pre-check on both engines.
    for expr in ("('a' * 500).translate(['b' * 20] * 100)", "('a' * 500).translate(('b' * 20,) * 100)"):
        out = backend.run_toplevel(compile_py(f"x = {expr}\n"), config=small_cfg)
        assert out.ok is False and out.abort_code == "resource_limit", (engine, expr, out)
        assert "translate" in (out.error_msg or "").lower(), (engine, expr, out)

    # R4: range(0, 10**100) and type(range(0))(0, 10**100) -> SandboxAbort(resource_limit) on both engines.
    for src in ("r = range(0, 10 ** 100)\n", "r = type(range(0))(0, 10 ** 100)\n"):
        out = backend.run_toplevel(compile_py(src))
        assert out.ok is False and out.abort_code == "resource_limit", (engine, src, out)

    # R4: range(1, 2, 0) via type(range(0)) raises ValueError cleanly; bytes(-200000) raises ValueError on both.
    step0 = backend.run_toplevel(compile_py("r = type(range(0))(1, 2, 0)\n"))
    assert step0.ok is False and step0.abort_code is None and step0.error_cause == "ValueError", (engine, step0)
    neg_bytes = backend.run_toplevel(compile_py("b = type((0).to_bytes(1, 'big'))(-200000)\n"))
    assert neg_bytes.ok is False and neg_bytes.abort_code is None and neg_bytes.error_cause == "ValueError", (engine, neg_bytes)

    # R4: Valid 6000-bit binary string succeeds via int() and type(0)() on both engines.
    bin_ok = backend.run_toplevel(
        compile_py("a = int('1' * 6000, 2)\nb = type(0)('1' * 6000, 2)\nok = (a == b)\n")
    )
    assert bin_ok.ok is True and bin_ok.globals_["ok"] is True, (engine, bin_ok)

    # R8: Mutating Cell attributes inside a closure is blocked on both engines.
    cell_src = (
        "def make():\n"
        "    x = 1\n"
        "    def inner():\n"
        "        return x\n"
        "    return inner\n"
        "f = make()\n"
        "f.cells[0].value = 999\n"
    )
    cell_out = backend.run_toplevel(compile_py(cell_src))
    assert cell_out.ok is False and cell_out.abort_code == "unsafe_operation", (engine, cell_out)

    # R5: Pre-Batch-2 legacy __spacelang_temp_0 default temp remains compatible with newly compiled Python,
    # whereas genuinely adding a default to a no-default function still fails.
    new_prog = compile_py("def f(a, b=10):\n    return a + b\nres = f(1)\n")
    legacy_names = {
        ("__spacelang_temp_99" if k.startswith("__spacelang_temp_default_") else k): v
        for k, v in new_prog.names.items()
    }
    legacy_prog = Program(
        instrs=list(new_prog.instrs),
        names=legacy_names,
        labels=dict(new_prog.labels),
        funcs=dict(new_prog.funcs),
        try_table=list(new_prog.try_table),
    )
    legacy_res = verify_behavioral(legacy_prog, new_prog, engine=engine)
    assert legacy_res["ok"] is True, (engine, legacy_res)

    no_default_prog = compile_py("tmp = [i for i in range(3)]\ndef f(a, b):\n    return a + b\nres = f(1, 2)\n")
    added_default_prog = compile_py("tmp = [i for i in range(3)]\ndef f(a, b=10):\n    return a + b\nres = f(1, 2)\n")
    added_res = verify_behavioral(no_default_prog, added_default_prog, engine=engine)
    assert added_res["ok"] is False and added_res["error"] == "not_equivalent", (engine, added_res)

    # R11: Returned kw-only closure and depth >= 2 curried closure report not_verifiable (not timeout).
    ret_kw_want = compile_py("def make():\n    return lambda *, k: k\n")
    ret_kw_got = compile_py("def make():\n    return lambda *, k: k + 1\n")
    ret_kw_res = verify_behavioral(ret_kw_want, ret_kw_got, engine=engine)
    assert ret_kw_res["ok"] is False and ret_kw_res["error"] == "not_verifiable", (engine, ret_kw_res)

    curry_want = compile_py("def f(a):\n    return lambda b: lambda c: lambda d: a + b + c + d\n")
    curry_got = compile_py("def f(a):\n    return lambda b: lambda c: lambda d: a + b + c + d + 1\n")
    curry_res = verify_behavioral(curry_want, curry_got, engine=engine)
    assert curry_res["ok"] is False and curry_res["error"] == "not_verifiable", (engine, curry_res)


def test_batch25_r9_negative_local_and_deref_slots_rejected() -> None:
    from spacelang.errors import SandboxAbort, UndefinedName
    from spacelang.equivalence import SafeVM
    from spacelang.ir import Instr, OP, Program
    from spacelang.vm_py import VM as PythonVM

    for bad_op, setup in (
        (Instr(OP.STORE_LOCAL, [-1]), [Instr(OP.PUSH_INT, [99])]),
        (Instr(OP.CELLIFY, [-1]), []),
        (Instr(OP.LOAD_CELL_REF, [-1]), []),
        (Instr(OP.LOAD_DEREF, [-1]), []),
    ):
        prog = Program(
            instrs=[
                Instr(OP.DEF, [0, 1]),
                *setup,
                bad_op,
                Instr(OP.PUSH_NONE),
                Instr(OP.RET),
                Instr(OP.PUSH_INT, [1]),
                Instr(OP.CALL_USER, [0, 1]),
                Instr(OP.HALT),
            ],
            funcs={0: (1, 4 + len(setup))},
        )
        with pytest.raises(UndefinedName):
            PythonVM(prog).run()
        with pytest.raises((SandboxAbort, UndefinedName)):
            SafeVM(prog).run()


@pytest.mark.parametrize("engine", ENGINES)
def test_deep_review_b2_sandbox_parity_and_unsized_iterators(engine: str) -> None:
    from spacelang.errors import SandboxAbort
    from spacelang.equivalence import SafeVM, SandboxEnv

    backend = select_backend(engine)
    small_cfg = SandboxConfig(max_seq_len=500, max_steps=10_000, max_seconds=2.0)

    # 1. Pure compiled Python bombs (set(range), range OverflowError, cumulative %, descriptor dict.setdefault).
    for src in (
        "s = set(range(10 ** 9))\n",
        "s = type(set())(range(0, 10 ** 30))\n",
        "s = ('%(a)200s' * 10) % {'a': ''}\n",
        "d = {i: i for i in range(500)}\ntype({}).setdefault(d, 'extra', 1)\n",
        "d = {i: i for i in range(500)}\nfn = type({}).setdefault\nfn(d, 'extra', 1)\n",
    ):
        out = backend.run_toplevel(compile_py(src), config=small_cfg)
        assert out.ok is False and out.abort_code == "resource_limit", (engine, src, out)

    # 2. Unsized generator bombs tested directly on BOTH SafeVM and CppVM (injected via globals_).
    def run_with_gen(src: str, gen_factory, *, extra_globals: dict | None = None, use_env: bool = True):
        prog = compile_py(src)
        env = SandboxEnv.create(config=small_cfg) if use_env else None
        if engine == "py":
            vm = SafeVM(
                prog,
                config=small_cfg,
                builtin_overrides=env.builtin_overrides if env else None,
                import_override=env.import_override if env else None,
                format_validator=env.format_validator if env else None,
            )
            vm.globals_["gen"] = gen_factory()
            if extra_globals:
                vm.globals_.update(extra_globals)
            vm.run()
            return vm.globals_
        from spacelang.vm_cpp import VM as CppVM

        vm = CppVM(prog)
        vm.globals_["gen"] = gen_factory()
        if extra_globals:
            vm.globals_.update(extra_globals)
        vm.run_sandboxed(
            max_steps=small_cfg.max_steps,
            builtin_overrides=env.builtin_overrides if env else None,
            max_power_exp=small_cfg.max_power_exp,
            max_seq_len=small_cfg.max_seq_len,
            max_seconds=small_cfg.max_seconds,
            max_int_bits=small_cfg.max_int_bits,
            import_override=env.import_override if env else None,
            format_validator=env.format_validator if env else None,
        )
        return vm.globals_

    gen_bombs = (
        ("s = set(gen)\n", lambda: (i for i in range(10**9)), None),
        ("def f(*args):\n    return args\nxs = f(*gen)\n", lambda: (i for i in range(10**9)), None),
        ("s = ''.join(gen)\n", lambda: (str(i) for i in range(10**9)), None),
        ("s = ''.join(gen)\n", lambda: ("" for _ in range(10**9)), None),
        ("ba[0:0] = gen\n", lambda: (0 for _ in range(10**9)), lambda: {"ba": bytearray()}),
        ("xs = []\nxs.extend(gen)\n", lambda: (i for i in range(10**9)), None),
        ("s = set()\ns.symmetric_difference_update(gen)\n", lambda: (i for i in range(10**9)), None),
        ("s = set()\nr = s.symmetric_difference(gen)\n", lambda: (i for i in range(10**9)), None),
        ("r = fs.symmetric_difference(gen)\n", lambda: (i for i in range(10**9)), lambda: {"fs": frozenset()}),
        ("d = type({})(gen)\n", lambda: ((i, i) for i in range(10**9)), None),
        ("b = type((0).to_bytes(1, 'big'))(gen)\n", lambda: (0 for _ in range(10**9)), None),
    )
    for src, factory, extra_fn in gen_bombs:
        with pytest.raises(SandboxAbort) as exc:
            run_with_gen(src, factory, extra_globals=extra_fn() if extra_fn else None)
        assert exc.value.code == "resource_limit", (engine, src, exc.value)

    # 3. Benign small unsized iterators succeed without double-consuming generators;
    #    and str(gen) does NOT consume an infinite generator.
    g_set = run_with_gen("s = set(gen)\n", lambda: (i * 2 for i in range(5)))
    assert g_set["s"] == {0, 2, 4, 6, 8}
    g_ext = run_with_gen("def f(*args):\n    return args\nxs = f(10, *gen)\n", lambda: (i for i in range(4)))
    assert g_ext["xs"] == (10, 0, 1, 2, 3)
    g_join = run_with_gen("j = ','.join(gen)\n", lambda: (str(i) for i in range(4)))
    assert g_join["j"] == "0,1,2,3"
    g_ba = run_with_gen(
        "ba[1:1] = gen\n",
        lambda: (67 for _ in range(2)),
        extra_globals={"ba": bytearray(b"ab")},
    )
    assert bytes(g_ba["ba"]) == b"aCCb"
    g_str = run_with_gen("g_repr = str(gen)\n", lambda: (i for i in range(10**9)))
    assert "generator" in g_str["g_repr"]
    g_symdiff = run_with_gen(
        "s = {1, 2}\nr = s.symmetric_difference(gen)\n",
        lambda: (i for i in range(2, 5)),
    )
    assert g_symdiff["r"] == {1, 3, 4}


@pytest.mark.parametrize("engine", ENGINES)
def test_pr1b_superlinear_sandbox_and_closure_lockdown(engine: str) -> None:
    """PR 1B regressions: math bombs, DAG repr/str/print/==, %, .format, fromkeys, from_bytes, Closure/Cell, stack cap."""
    from spacelang.equivalence import SafeVM
    from spacelang.errors import SandboxAbort
    from spacelang.ir import Instr, OP, Program

    backend = select_backend(engine)
    small_cfg = SandboxConfig(max_steps=5000, max_seq_len=1000, max_int_bits=512, max_seconds=2.0)

    # 1. Superlinear DoS vectors must abort quickly with resource_limit on BOTH py and cpp.
    resource_bombs = (
        "import math\nx = math.factorial(500)\n",
        "import math\nx = math.comb(10000, 5000)\n",
        "import math\nx = math.perm(10000, 5000)\n",
        "import math\nx = math.lcm(*range(1, 500))\n",
        "import math\nx = math.prod([2] * 600)\n",
        "s = 'a' * 300\nx = ('%s' * 10) % (s, s, s, s, s, s, s, s, s, s)\n",
        "s = 'a' * 300\nx = ('%(k)s' * 10) % {'k': s}\n",
        "s = 'a' * 300\nx = ('{0}' * 10).format(s)\n",
        "s = 'a' * 300\nx = ('{k}' * 10).format_map({'k': s})\n",
        "x = (1).from_bytes((255).to_bytes(1, 'big') * 100, 'big')\n",
        "x = type(1).from_bytes((255).to_bytes(1, 'big') * 100, 'big')\n",
        "x = int('9' * 400, 0)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nx = repr(a)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nx = str(a)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nprint(a)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nx = '%r' % (a,)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nx = '{}'.format(a)\n",
        "a = [0]\nb = [0]\nfor _ in range(25):\n    a = [a, a]\n    b = [b, b]\nx = (a == b)\n",
        "a = [0]\nb = [0]\nfor _ in range(25):\n    a = [a, a]\n    b = [b, b]\nx = (a < b)\n",
    )
    for src in resource_bombs:
        t0 = time.monotonic()
        out = backend.run_toplevel(compile_py(src), config=small_cfg)
        assert time.monotonic() - t0 < 2.0, (engine, src)
        assert out.ok is False, (engine, src, out)
        assert out.abort_code == "resource_limit", (engine, src, out)

    # 1b. bytearray % formatting & dict.fromkeys(gen) abort with resource_limit on both engines.
    ba_prog = compile_py("x = ba % 'a'.encode('ascii')\n")
    fk_prog = compile_py("x = type({}).fromkeys(gen)\n")
    fk_inst_prog = compile_py("x = {}.fromkeys(gen)\n")
    if engine == "py":
        vm_ba = SafeVM(ba_prog, config=small_cfg)
        vm_ba.globals_["ba"] = bytearray(b"%5000s")
        with pytest.raises(SandboxAbort) as exc_ba:
            vm_ba.run()
        assert exc_ba.value.code == "resource_limit"
        for prog_fk in (fk_prog, fk_inst_prog):
            vm_fk = SafeVM(prog_fk, config=small_cfg)
            vm_fk.globals_["gen"] = (i for i in range(10**9))
            with pytest.raises(SandboxAbort) as exc_fk:
                vm_fk.run()
            assert exc_fk.value.code == "resource_limit"
    else:
        from spacelang.vm_cpp import VM as CppVM

        vm_ba = CppVM(ba_prog)
        vm_ba.globals_["ba"] = bytearray(b"%5000s")
        with pytest.raises(SandboxAbort) as exc_ba:
            vm_ba.run_sandboxed(max_seq_len=small_cfg.max_seq_len, max_int_bits=small_cfg.max_int_bits)
        assert exc_ba.value.code == "resource_limit"
        for prog_fk in (fk_prog, fk_inst_prog):
            vm_fk = CppVM(prog_fk)
            vm_fk.globals_["gen"] = (i for i in range(10**9))
            with pytest.raises(SandboxAbort) as exc_fk:
                vm_fk.run_sandboxed(max_seq_len=small_cfg.max_seq_len, max_int_bits=small_cfg.max_int_bits)
            assert exc_fk.value.code == "resource_limit"

    # 2. Direct cyclic list repr still succeeds cleanly ('[[...]]').
    out_cyc = backend.run_toplevel(compile_py("a = []\na.append(a)\nr = repr(a)\n"), config=small_cfg)
    assert out_cyc.ok is True
    assert out_cyc.globals_["r"] == "[[...]]"

    # 3. Closure/Cell attribute access and method calls are blocked in sandbox.
    for src in (
        "def make():\n    x = 1\n    def f():\n        return x\n    return f\nf = make()\nc = f.cells\n",
        "def make():\n    x = 1\n    def f():\n        return x\n    return f\nf = make()\nc = getattr(f, 'cells')\n",
        "def make():\n    x = 1\n    def f():\n        return x\n    return f\nf = make()\nc = f.defaults\n",
    ):
        out = backend.run_toplevel(compile_py(src), config=small_cfg)
        assert out.ok is False
        assert out.abort_code == "unsafe_operation", (engine, src, out)

    # 4. Standalone SafeVM / CppVM.run_sandboxed (no overrides) blocks input() and raw math.factorial.
    input_prog = compile_py("x = input()\n")
    fact_prog = compile_py("import math\nx = math.factorial(10000000)\n")
    if engine == "py":
        with pytest.raises(SandboxAbort) as exc_in:
            SafeVM(input_prog).run()
        assert exc_in.value.code == "unsafe_operation"
        with pytest.raises(SandboxAbort) as exc_mf:
            SafeVM(fact_prog).run()
        assert exc_mf.value.code == "resource_limit"
    else:
        from spacelang.vm_cpp import VM as CppVM

        with pytest.raises(SandboxAbort) as exc_in:
            CppVM(input_prog).run_sandboxed()
        assert exc_in.value.code == "unsafe_operation"
        with pytest.raises(SandboxAbort) as exc_mf:
            CppVM(fact_prog).run_sandboxed()
        assert exc_mf.value.code == "resource_limit"

    # 5. Operand stack depth ceiling enforced on UNPACK_SEQUENCE.
    deep_unpack = Program(
        instrs=[
            Instr(OP.BUILD_LIST, [0]),
            Instr(OP.UNPACK_SEQUENCE, [20000]),
            Instr(OP.HALT),
        ]
    )
    out_unpack = backend.run_toplevel(deep_unpack, config=SandboxConfig(max_seq_len=50000))
    assert out_unpack.ok is False
    assert out_unpack.abort_code == "resource_limit"

    # 6. range() calls __index__ at most ONCE in standalone sandboxed VM (no double probe side effect).
    class _CountingIndex:
        def __init__(self):
            self.calls = 0

        def __index__(self):
            self.calls += 1
            return 3

    idx_obj = _CountingIndex()
    range_prog = compile_py("r = [i for i in range(counter)]\n")
    if engine == "py":
        vm = SafeVM(range_prog)
        vm.globals_["counter"] = idx_obj
        vm.run()
        assert vm.globals_["r"] == [0, 1, 2]
    else:
        from spacelang.vm_cpp import VM as CppVM

        vm = CppVM(range_prog)
        vm.globals_["counter"] = idx_obj
        vm.run_sandboxed()
        assert vm.globals_["r"] == [0, 1, 2]
    assert idx_obj.calls == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_pr1_review_remediation_sandbox_parity_bypasses_and_regressions(engine: str) -> None:
    from spacelang.equivalence import SafeVM, SandboxConfig, SandboxEnv, select_backend
    from spacelang.errors import SandboxAbort

    backend = select_backend(engine)
    small_cfg = SandboxConfig(max_steps=10_000, max_seq_len=1000, max_int_bits=512, max_seconds=2.0)

    # 1. Unicode isdigit() format bypass ("{²}{0}".format(dag, **{"²": ""})) blocked on both engines.
    uni_fmt_src = (
        "a = [0]\n"
        "for _ in range(25):\n"
        "    a = [a, a]\n"
        "x = '{\\u00b2}{0}'.format(a, **{'\\u00b2': ''})\n"
    )
    out_uni = backend.run_toplevel(compile_py(uni_fmt_src), config=small_cfg)
    assert out_uni.ok is False and out_uni.abort_code == "resource_limit", (engine, out_uni)

    # 2. Multi-arg print(*xs) OOM bomb blocked before formatting; standalone print(1, file=...) blocked.
    multi_print_src = "xs = ['a' * 100] * 50\nprint(*xs)\n"
    out_mp = backend.run_toplevel(compile_py(multi_print_src), config=small_cfg)
    assert out_mp.ok is False and out_mp.abort_code == "resource_limit", (engine, out_mp)

    import io

    file_print_prog = compile_py("print(1, file=buf)\n")
    if engine == "py":
        vm_fp = SafeVM(file_print_prog, config=small_cfg)
        vm_fp.globals_["buf"] = io.StringIO()
        with pytest.raises(SandboxAbort) as exc_fp:
            vm_fp.run()
        assert exc_fp.value.code == "unsafe_operation"
    else:
        from spacelang.vm_cpp import VM as CppVM

        vm_fp = CppVM(file_print_prog)
        vm_fp.globals_["buf"] = io.StringIO()
        with pytest.raises(SandboxAbort) as exc_fp:
            vm_fp.run_sandboxed(max_seq_len=small_cfg.max_seq_len)
        assert exc_fp.value.code == "unsafe_operation"

    # 3. k in dict / k in set does NOT false-reject large dicts/sets under max_seq_len=1000.
    in_dict_src = "d = {i: i for i in range(600)}\nfound = (0 in d)\nmissing = (999 not in d)\n"
    out_in = backend.run_toplevel(compile_py(in_dict_src), config=small_cfg)
    assert out_in.ok is True and out_in.globals_["found"] is True and out_in.globals_["missing"] is True, (engine, out_in)

    # 4. Keyword-arg constructors, DAG list/tuple methods, tuple_dag hashing, %.0r DAG bomb all abort.
    dag_bombs = (
        "x = type((0).to_bytes(1, 'big'))(source=10 ** 9)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nx = str(object=a)\n",
        "a = [0]\nb = [0]\nfor _ in range(25):\n    a = [a, a]\n    b = [b, b]\nx = [a].count(b)\n",
        "a = [0]\nb = [0]\nfor _ in range(25):\n    a = [a, a]\n    b = [b, b]\nx = [a].index(b)\n",
        "a = [0]\nb = [0]\nfor _ in range(25):\n    a = [a, a]\n    b = [b, b]\nxs = [a]\nxs.remove(b)\n",
        "a = [0]\nb = [0]\nfor _ in range(25):\n    a = [a, a]\n    b = [b, b]\nxs = [a, b]\nxs.sort()\n",
        "t = (0,)\nfor _ in range(25):\n    t = (t, t)\nd = {t: 1}\n",
        "t = (0,)\nfor _ in range(25):\n    t = (t, t)\ns = {t}\n",
        "t = (0,)\nfor _ in range(25):\n    t = (t, t)\nd = {}\nd[t] = 1\n",
        "t = (0,)\nfor _ in range(25):\n    t = (t, t)\ns = set()\ns.add(t)\n",
        "a = [0]\nfor _ in range(10):\n    a = [a, a]\nx = ('%.0r' * 20) % type(())([a] * 20)\n",
    )
    for src in dag_bombs:
        t0 = time.monotonic()
        out = backend.run_toplevel(compile_py(src), config=small_cfg)
        assert time.monotonic() - t0 < 2.0, (engine, src)
        assert out.ok is False and out.abort_code == "resource_limit", (engine, src, out)

    # 5. Non-underscore generator introspection blocked via attr and getattr on both engines.
    for src in ("x = g.gi_frame\n", "x = getattr(g, 'gi_frame')\n"):
        prog = compile_py(src)
        env = SandboxEnv.create(config=small_cfg)
        if engine == "py":
            vm_g = SafeVM(prog, config=small_cfg, builtin_overrides=env.builtin_overrides, import_override=env.import_override, format_validator=env.format_validator)
            vm_g.globals_["g"] = (i for i in range(3))
            with pytest.raises(SandboxAbort) as exc_g:
                vm_g.run()
            assert exc_g.value.code == "unsafe_operation"
        else:
            from spacelang.vm_cpp import VM as CppVM

            vm_g = CppVM(prog)
            vm_g.globals_["g"] = (i for i in range(3))
            with pytest.raises(SandboxAbort) as exc_g:
                vm_g.run_sandboxed(builtin_overrides=env.builtin_overrides, import_override=env.import_override, format_validator=env.format_validator)
            assert exc_g.value.code == "unsafe_operation"

    # 6. comb/perm float precision threshold: comb((1<<60)-65, 1) succeeds while comb(1<<60, 64) aborts.
    comb_ok = backend.run_toplevel(
        compile_py("import math\na = math.comb((1 << 60) - 65, 1)\nb = math.perm((1 << 60) - 65, 1)\n"),
        config=small_cfg,
    )
    assert comb_ok.ok is True and comb_ok.globals_["a"] == (1 << 60) - 65 and comb_ok.globals_["b"] == (1 << 60) - 65
    for bomb_math in (
        "import math\nx = math.comb(1 << 60, 64)\n",
        "import math\nx = math.perm(1 << 60, 64)\n",
    ):
        out_m = backend.run_toplevel(compile_py(bomb_math), config=small_cfg)
        assert out_m.ok is False and out_m.abort_code == "resource_limit", (engine, bomb_math, out_m)

    # 7. int.from_bytes(bytes=gen) works identically on py & cpp (no silent 0 from exhausted generator)
    #    and does NOT mutate caller **kw dict.
    for src in (
        "res = type(1).from_bytes(bytes=gen, byteorder='big')\n",
        "kw = {'bytes': gen, 'byteorder': 'big'}\nres = type(1).from_bytes(**kw)\nmutated = (type(kw['bytes']) is type([]))\n",
    ):
        prog = compile_py(src)
        env = SandboxEnv.create(config=small_cfg)
        if engine == "py":
            vm_fb = SafeVM(prog, config=small_cfg, builtin_overrides=env.builtin_overrides, import_override=env.import_override, format_validator=env.format_validator)
            vm_fb.globals_["gen"] = (b for b in (1, 2))
            vm_fb.run()
            g_out = vm_fb.globals_
        else:
            from spacelang.vm_cpp import VM as CppVM

            vm_fb = CppVM(prog)
            vm_fb.globals_["gen"] = (b for b in (1, 2))
            vm_fb.run_sandboxed(builtin_overrides=env.builtin_overrides, import_override=env.import_override, format_validator=env.format_validator)
            g_out = vm_fb.globals_
        assert g_out["res"] == 258, (engine, src, g_out)
        if "mutated" in g_out:
            assert g_out["mutated"] is False, (engine, src)


@pytest.mark.parametrize("engine", ENGINES)
def test_pr1_round2_sandbox_parity_polish(engine: str) -> None:
    """Round 2 polish regressions across both py and cpp sandboxes."""
    from spacelang.equivalence import SafeVM, SandboxConfig, SandboxEnv, select_backend
    from spacelang.errors import SandboxAbort

    backend = select_backend(engine)
    small_cfg = SandboxConfig(max_steps=20_000, max_seq_len=1000, max_int_bits=512, max_seconds=2.0)

    # 1.1 print(*args, sep=...) quadratic amplification blocked; sep="" and sep=None work cleanly.
    t0 = time.monotonic()
    out_sep_bomb = backend.run_toplevel(
        compile_py("print(*([1] * 400), sep='a' * 50)\n"),
        config=small_cfg,
    )
    assert time.monotonic() - t0 < 1.0, engine
    assert out_sep_bomb.ok is False and out_sep_bomb.abort_code == "resource_limit", (engine, out_sep_bomb)

    # Standalone (no overrides) print sep bomb also aborts with resource_limit.
    sep_prog = compile_py("print(*([1] * 400), sep='a' * 50)\n")
    if engine == "py":
        with pytest.raises(SandboxAbort) as exc_sp:
            SafeVM(sep_prog, config=small_cfg).run()
        assert exc_sp.value.code == "resource_limit"
    else:
        from spacelang.vm_cpp import VM as CppVM

        with pytest.raises(SandboxAbort) as exc_sp:
            CppVM(sep_prog).run_sandboxed(max_seq_len=small_cfg.max_seq_len, max_int_bits=small_cfg.max_int_bits)
        assert exc_sp.value.code == "resource_limit"

    out_empty_sep = backend.run_toplevel(
        compile_py("print(*([1] * 100), sep='')\n"),
        config=small_cfg,
    )
    assert out_empty_sep.ok is True and out_empty_sep.stdout == ("1" * 100 + "\n"), (engine, out_empty_sep)

    out_none_sep = backend.run_toplevel(
        compile_py("print(1, 2, sep=None, end=None)\n"),
        config=small_cfg,
    )
    assert out_none_sep.ok is True and out_none_sep.stdout == "1 2\n", (engine, out_none_sep)

    # 1.2 Shared hash-key budget blocks O(N^2) repeated tuple hashing in O(1) while allowing small
    #     distinct tuples and repeated frozenset keys (which cache their hash in CPython).
    for hash_bomb in (
        "t = type(())(range(400))\ns = set([t] * 400)\n",
        "t = type(())(range(400))\nd = {}.fromkeys([t] * 400)\n",
        "t = type(())(range(400))\nd = type({})([(t, 1)] * 400)\n",
    ):
        t0 = time.monotonic()
        out_hb = backend.run_toplevel(compile_py(hash_bomb), config=small_cfg)
        assert time.monotonic() - t0 < 0.5, (engine, hash_bomb)
        assert out_hb.ok is False and out_hb.abort_code == "resource_limit", (engine, hash_bomb, out_hb)

    out_small_tuples = backend.run_toplevel(
        compile_py("r = len(set([(i, i + 1) for i in range(100)]))\n"),
        config=small_cfg,
    )
    assert out_small_tuples.ok is True and out_small_tuples.globals_["r"] == 100, (engine, out_small_tuples)

    fs_prog = compile_py("r = len(set([fs] * 100))\n")
    env_fs = SandboxEnv.create(config=small_cfg)
    if engine == "py":
        vm_fs = SafeVM(
            fs_prog,
            config=small_cfg,
            builtin_overrides=env_fs.builtin_overrides,
            import_override=env_fs.import_override,
            format_validator=env_fs.format_validator,
        )
        vm_fs.globals_["fs"] = frozenset(range(300))
        vm_fs.run()
        assert vm_fs.globals_["r"] == 1
    else:
        from spacelang.vm_cpp import VM as CppVM

        vm_fs = CppVM(fs_prog)
        vm_fs.globals_["fs"] = frozenset(range(300))
        vm_fs.run_sandboxed(
            max_seq_len=small_cfg.max_seq_len,
            max_int_bits=small_cfg.max_int_bits,
            builtin_overrides=env_fs.builtin_overrides,
            import_override=env_fs.import_override,
            format_validator=env_fs.format_validator,
        )
        assert vm_fs.globals_["r"] == 1

    # 1.3 All 7 set/frozenset algebra methods + dict.update block tuple DAGs and huge generators,
    #     while non-growing operations on large sets (600 + 600 > 1000) do NOT false-reject.
    for method in (
        "intersection",
        "intersection_update",
        "difference",
        "difference_update",
        "issubset",
        "issuperset",
        "isdisjoint",
    ):
        dag_src = f"t = (0,)\nfor _ in range(25):\n    t = (t, t)\ns = {{1}}\nr = s.{method}([t])\n"
        t0 = time.monotonic()
        out_m = backend.run_toplevel(compile_py(dag_src), config=small_cfg)
        assert time.monotonic() - t0 < 1.0, (engine, method)
        assert out_m.ok is False and out_m.abort_code == "resource_limit", (engine, method, out_m)

        gen_prog = compile_py(f"s = {{1}}\nr = s.{method}(gen)\n")
        if engine == "py":
            vm_g = SafeVM(gen_prog, config=small_cfg)
            vm_g.globals_["gen"] = (i for i in range(10**9))
            with pytest.raises(SandboxAbort) as exc_g:
                vm_g.run()
            assert exc_g.value.code == "resource_limit", (engine, method)
        else:
            from spacelang.vm_cpp import VM as CppVM

            vm_g = CppVM(gen_prog)
            vm_g.globals_["gen"] = (i for i in range(10**9))
            with pytest.raises(SandboxAbort) as exc_g:
                vm_g.run_sandboxed(max_seq_len=small_cfg.max_seq_len, max_int_bits=small_cfg.max_int_bits)
            assert exc_g.value.code == "resource_limit", (engine, method)

    out_diff_ok = backend.run_toplevel(
        compile_py("a = {i for i in range(600)}\nb = {i for i in range(600)}\nr = len(a.difference(b))\n"),
        config=small_cfg,
    )
    assert out_diff_ok.ok is True and out_diff_ok.globals_["r"] == 0, (engine, out_diff_ok)

    out_du = backend.run_toplevel(
        compile_py("t = (0,)\nfor _ in range(25):\n    t = (t, t)\nd = {}\nd.update([(t, 1)])\n"),
        config=small_cfg,
    )
    assert out_du.ok is False and out_du.abort_code == "resource_limit", (engine, out_du)

    # 2.1 >4300-digit ASCII format field index does not crash with int-str-digits ValueError.
    wide_cfg = SandboxConfig(max_steps=10_000, max_seq_len=10_000, max_int_bits=512, max_seconds=2.0)
    out_zeros = backend.run_toplevel(
        compile_py("x = ('{' + '0' * 5000 + '}').format(42)\n"),
        config=wide_cfg,
    )
    assert out_zeros.ok is True and out_zeros.globals_["x"] == "42", (engine, out_zeros)

    out_big_idx = backend.run_toplevel(
        compile_py("x = ('{' + '1' + '0' * 5000 + '}').format(42)\n"),
        config=wide_cfg,
    )
    assert out_big_idx.ok is False and out_big_idx.abort_code is None, (engine, out_big_idx)

    # 2.2 Native Python types.CellType is locked down on both py and cpp.
    py_cell = (lambda val: (lambda: val))(99).__closure__[0]
    for cell_src in (
        "x = c.cell_contents\n",
        "x = getattr(c, 'cell_contents')\n",
        "c.cell_contents = 1\n",
        "setattr(c, 'cell_contents', 1)\n",
    ):
        c_prog = compile_py(cell_src)
        env_c = SandboxEnv.create(config=small_cfg)
        if engine == "py":
            vm_c = SafeVM(
                c_prog,
                config=small_cfg,
                builtin_overrides=env_c.builtin_overrides,
                import_override=env_c.import_override,
                format_validator=env_c.format_validator,
            )
            vm_c.globals_["c"] = py_cell
            with pytest.raises(SandboxAbort) as exc_c:
                vm_c.run()
            assert exc_c.value.code == "unsafe_operation", (engine, cell_src)
        else:
            from spacelang.vm_cpp import VM as CppVM

            vm_c = CppVM(c_prog)
            vm_c.globals_["c"] = py_cell
            with pytest.raises(SandboxAbort) as exc_c:
                vm_c.run_sandboxed(
                    builtin_overrides=env_c.builtin_overrides,
                    import_override=env_c.import_override,
                    format_validator=env_c.format_validator,
                )
            assert exc_c.value.code == "unsafe_operation", (engine, cell_src)


def test_clone_closure_readonly_cells_cycles_and_shared_cells() -> None:
    import copy
    from spacelang.equivalence import _clone_closure, _safe_deepcopy, _snapshot_globals
    from spacelang.vm_py import Cell, Closure

    # 1. Standard closure with read-only cells & defaults clones cleanly (direct and via copy.deepcopy).
    base_cell = Cell([1, 2], True)
    base_closure = Closure(7, [base_cell], ("x", "y"), defaults={"y": [10]})
    with pytest.raises(AttributeError):
        base_closure.cells = ()  # type: ignore[misc]

    c1 = _clone_closure(base_closure)
    assert c1 is not base_closure
    assert isinstance(c1.cells, tuple) and c1.cells[0] is not base_cell
    assert c1.cells[0].value == [1, 2] and c1.cells[0].value is not base_cell.value
    assert c1.defaults["y"] == [10] and c1.defaults["y"] is not base_closure.defaults["y"]

    # Nested inside list/dict/tuple and via copy.deepcopy must not raise AttributeError.
    nested = {"items": [base_closure, (base_closure,)]}
    nested_clone = _safe_deepcopy(nested)
    assert nested_clone["items"][0] is nested_clone["items"][1][0]
    assert nested_clone["items"][0] is not base_closure
    deep_clone = copy.deepcopy(nested)
    assert deep_clone["items"][0] is deep_clone["items"][1][0]
    assert deep_clone["items"][0] is not base_closure

    # 2. Self-referential closure (direct cycle through Cell) clones without RecursionError.
    self_cell = Cell(None, True)
    self_closure = Closure(11, [self_cell], ("n",))
    self_cell.value = self_closure

    cloned_self = _clone_closure(self_closure)
    assert cloned_self is not self_closure
    assert cloned_self.cells[0] is not self_cell
    assert cloned_self.cells[0].value is cloned_self

    deep_self = copy.deepcopy(self_closure)
    assert deep_self is not self_closure
    assert deep_self.cells[0].value is deep_self

    # 3. Mutually recursive closures + shared nonlocal Cell identity across sibling globals.
    shared_count = Cell(0, True)
    cell_a = Cell(None, True)
    cell_b = Cell(None, True)
    fn_a = Closure(20, [cell_b, shared_count], ("n",))
    fn_b = Closure(21, [cell_a, shared_count], ("n",))
    cell_a.value = fn_a
    cell_b.value = fn_b

    snap = _snapshot_globals({"a": fn_a, "b": fn_b, "pair": [fn_a, fn_b]})
    assert snap["a"] is not fn_a and snap["b"] is not fn_b
    assert snap["a"].cells[0].value is snap["b"]
    assert snap["b"].cells[0].value is snap["a"]
    assert snap["a"].cells[1] is snap["b"].cells[1]
    assert snap["a"].cells[1] is not shared_count
    assert snap["pair"][0] is snap["a"] and snap["pair"][1] is snap["b"]
    snap["a"].cells[1].value = 99
    assert shared_count.value == 0 and snap["b"].cells[1].value == 99


@pytest.mark.parametrize("engine", ENGINES)
def test_behavioral_equivalence_with_self_referential_and_shared_closures(engine: str) -> None:
    # Self-referential nested closure exposed in module globals exercises _snapshot_globals + _clone_closure.
    src_a = (
        "def make_rec():\n"
        "    def fact(n):\n"
        "        if n <= 1:\n"
        "            return 1\n"
        "        return n * fact(n - 1)\n"
        "    return fact\n"
        "f = make_rec()\n"
        "ans = f(6)\n"
    )
    src_b = (
        "def make_rec():\n"
        "    def fact(k):\n"
        "        return 1 if k <= 1 else k * fact(k - 1)\n"
        "    return fact\n"
        "f = make_rec()\n"
        "ans = f(6)\n"
    )
    rep = verify_behavioral(compile_py(src_a), compile_py(src_b), engine=engine)
    assert rep["ok"] is True, (engine, rep)

    # Mutually recursive nested closures + stateful nonlocal closure tested across probed inputs.
    mut_a = (
        "def check_parity(x):\n"
        "    if x < 0:\n"
        "        x = -x\n"
        "    if x > 20:\n"
        "        x = x % 20\n"
        "    def is_even(n):\n"
        "        return True if n == 0 else is_odd(n - 1)\n"
        "    def is_odd(n):\n"
        "        return False if n == 0 else is_even(n - 1)\n"
        "    return (is_even(x), is_odd(x))\n"
        "res = check_parity(6)\n"
    )
    mut_b = (
        "def check_parity(x):\n"
        "    if x < 0:\n"
        "        x = -x\n"
        "    if x > 20:\n"
        "        x = x % 20\n"
        "    def ev(k):\n"
        "        if k == 0:\n"
        "            return True\n"
        "        return od(k - 1)\n"
        "    def od(k):\n"
        "        if k == 0:\n"
        "            return False\n"
        "        return ev(k - 1)\n"
        "    return (ev(x), od(x))\n"
        "res = check_parity(6)\n"
    )
    rep_mut = verify_behavioral(compile_py(mut_a), compile_py(mut_b), engine=engine)
    assert rep_mut["ok"] is True, (engine, rep_mut)

    # Stateful nonlocal counter closure returned and probed across multiple calls.
    cnt_a = (
        "def make_counter(start):\n"
        "    val = start\n"
        "    def bump(step=1):\n"
        "        nonlocal val\n"
        "        val += step\n"
        "        return val\n"
        "    return bump\n"
        "c = make_counter(10)\n"
        "out = (c(), c(4))\n"
    )
    cnt_b = (
        "def make_counter(start):\n"
        "    acc = start\n"
        "    def bump(step=1):\n"
        "        nonlocal acc\n"
        "        acc = acc + step\n"
        "        return acc\n"
        "    return bump\n"
        "c = make_counter(10)\n"
        "out = (c(), c(4))\n"
    )
    rep_cnt = verify_behavioral(compile_py(cnt_a), compile_py(cnt_b), engine=engine)
    assert rep_cnt["ok"] is True, (engine, rep_cnt)


@pytest.mark.parametrize("engine", ENGINES)
def test_sandbox_inplace_binop_preallocation_limits(engine):
    from spacelang.equivalence import select_backend

    backend = select_backend(engine)
    cfg = SandboxConfig(
        max_steps=50_000,
        max_seq_len=64,
        max_int_bits=128,
        max_power_exp=64,
        max_seconds=2.0,
    )
    cases = [
        ("imul_list", "lst = [1]\nlst *= 10**9\n"),
        ("imul_str", "s = 'a'\ns *= 10**9\n"),
        ("iadd_list_self", "lst = [1] * 40\nlst += lst\n"),
        ("iadd_list_range", "lst = [1]\nlst += range(10**9)\n"),
        ("iadd_str", "s = 'a' * 40\ns += 'b' * 40\n"),
        ("ipow_exp", "x = 2\nx **= 10**9\n"),
        ("ipow_bits", "x = 1 << 50\nx **= 5\n"),
        ("ilshift_bits", "x = 1\nx <<= 10**9\n"),
        ("ior_dict", "d1 = {i: i for i in range(40)}\nd2 = {i + 40: i for i in range(40)}\nd1 |= d2\n"),
        ("ior_set", "s1 = {i for i in range(40)}\ns2 = {i + 40 for i in range(40)}\ns1 |= s2\n"),
        ("ixor_set", "s1 = {i for i in range(40)}\ns2 = {i + 40 for i in range(40)}\ns1 ^= s2\n"),
    ]
    for label, src in cases:
        out = backend.run_toplevel(compile_py(src), config=cfg)
        assert out.ok is False and out.abort_code == "resource_limit", (engine, label, out)

    # Safe in-place mutations within ceiling succeed and preserve aliasing.
    ok_src = (
        "a = [1, 2]\nb = a\na += [3]\na *= 2\n"
        "d = {'x': 1}\ne = d\nd |= {'y': 2}\n"
        "s = {1, 2}\nt = s\ns |= {3}\ns &= {2, 3}\ns -= {2}\ns ^= {4}\n"
        "ok = (a is b) and (d is e) and (s is t)\n"
    )
    ok_out = backend.run_toplevel(compile_py(ok_src), config=cfg)
    assert ok_out.ok is True, (engine, ok_out)
    assert ok_out.globals_["ok"] is True
    assert ok_out.globals_["a"] == [1, 2, 3, 1, 2, 3]
    assert ok_out.globals_["d"] == {"x": 1, "y": 2}
    assert ok_out.globals_["s"] == {3, 4}







