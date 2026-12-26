"""Differential parity tests for `csrc/sp_standalone_vm.hpp` vs `vm_py.py`, `vm_trace.py`, and `web_bridge.py`."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from spacelang.aot.driver import _resolve_cxx_argv
from spacelang.asm import assemble
from spacelang.disasm import disassemble
from spacelang.encoder import encode
from spacelang.pyfront import compile_py
from spacelang.vm_py import VM
from spacelang.web_bridge import annotate, convert, trace_program

from conftest import cached_build_spvm_probe

REPO_ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def spvm_probe(aot_cache_dir: Path) -> Path:
    return cached_build_spvm_probe(aot_cache_dir)


def _probe(exe: Path, cmd: str, mode: str, source: str, max_steps: int = 0) -> dict:
    argv = [str(exe), cmd, mode]
    if max_steps > 0:
        argv.append(str(max_steps))
    proc = subprocess.run(
        argv,
        input=source,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"spvm_probe failed ({proc.returncode}): {proc.stderr}"
    return json.loads(proc.stdout)


def _run_py_vm(py_src: str) -> tuple[str, str]:
    prog = compile_py(py_src)
    buf = StringIO()
    vm = VM(prog)
    with redirect_stdout(buf):
        ret = vm.run()
    return buf.getvalue(), repr(ret)


DIFFERENTIAL_CASES = [
    (
        "arithmetic_and_bitwise",
        """
a = 42
b = -17
print(a + b, a - b, a * b, a // b, a % b, 2 ** 10)
print(a & b, a | b, a ^ b, ~a, ~True, ~False, 1 << 12, (-100) >> 3)
print(a < b, a <= b, a > b, a >= b, a == 42, a != 42)
print(None is None, True is not False, 1000 is 1000)
""",
    ),
    (
        "bigint_full_parity",
        """
import math
x = 1 << 100
y = (1 << 100) + 12345678901234567890
print(x + y)
print(y - x)
print(x * 3)
print(y // 7, y % 7)
print((-y) // 7, (-y) % 7)
print(~x, (x & y) == x, (x | y) == y, (x ^ y) == 12345678901234567890)
print(x.bit_length(), (x + 7).bit_count())
m = -(1 << 63)
print(-m, abs(m), m // -1)
print(math.factorial(40))
print(math.gcd(x * 3, x * 5))
print(math.isqrt(x))
print(x is (1 << 100))
d = {1 << 70: "big"}
print(d[float(1 << 70)], (1 << 70) in d)
""",
    ),
    (
        "closures_decorators_walrus_kwargs",
        """
def make_acc(start, /, scale=1, *, bias=0):
    total = start
    def step(x, *extra, mult=1, **kw):
        nonlocal total
        s = x
        for e in extra:
            s += e
        total += (s * scale + bias) * mult + kw.get("bonus", 0)
        return total
    return step

acc = make_acc(10, 2, bias=1)
print(acc(3), acc(1, 2, 3, mult=2, bonus=5))

def double_result(fn):
    def wrapped(*args, **kwargs):
        return fn(*args, **kwargs) * 2
    return wrapped

@double_result
def fib(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

print(fib(8))
vals = [y := i * i for i in range(5) if (i % 2 == 0)]
print(vals, y)
""",
    ),
    (
        "containers_slices_splats_strings",
        r"""
xs = [1, 2, 3]
ys = xs + [4, 5]
ys[1:4] = [20, 30]
ys.append(99)
ys.remove(30)
print(ys, ys[::-1], len(ys))

d1 = {"a": 1, "b": 2}
d2 = {"a": 1, "b": 20, "c": 3}
print(d2["a"], d2.get("z", 7), d2.setdefault("k", 11), d2["k"])

s = {1, 2, 3}
s.add(4)
print(sorted_ok := (3 in s and 9 not in s), len(s | {5}), len(s & {2, 3, 9}), len(s - {1, 2}))

txt = "  Hello, 世界 🚀!  "
print(txt.strip(), "a,b,c".split(","), "-".join(["x", "y", "z"]))
print("abcabc".find("bc"), "abcabc".rfind("bc"), "12345".isdigit(), "42".zfill(5))
fn = xs.append
fn(77)
print(xs, callable(fn), getattr(range(2, 10, 3), "step"), getattr(xs, "nope", "fallback"))
""",
    ),
    (
        "print_kwargs_and_expanded_calls",
        r"""
print(1, 2, 3, sep="-", end="!\n")
args = [10, 20, 30]
kw = {"sep": ":", "end": "|\n"}
print(*args, **kw)
""",
    ),
    (
        "math_and_random_deterministic",
        r"""
import math
import random
print(math.floor(3.7), math.ceil(3.2), int(math.sqrt(81)), math.gcd(1071, 462), math.isqrt(999999))
random.seed(42)
a = random.randint(1, 1000)
random.seed(42)
b = random.randint(1, 1000)
print(a == b, 1 <= a <= 1000)
""",
    ),
    (
        "spacelang_std_and_hints",
        """
import spacelang.std as std
from spacelang.std import hints

a = std.IntArray([5, 1, 4, 2, 3])
std.sort(a)
v = std.view(a, 1, 4)
print(std.sum(a), std.min(a), std.max(a), std.argmin(a), std.argmax(a))
print(std.lower_bound(a, 3), std.sum(v), std.dot(v, v))
ps = std.prefix_sum(a)
print(ps[0], ps[4], len(ps))

f = std.FloatArray(4, 1.5)
print(std.sum(f), std.dot(f, f))

b = std.ByteBuffer([10, 20, 30])
b.append(40)
print(std.sum(b), len(b), b[3])

print(std.popcount(255), std.clz(1), std.ctz(16), std.gcd(48, 18), std.isqrt(10000), std.powmod(2, 10, 1000), std.is_prime(97))
rng = std.FastRng(12345)
print(rng.next_u64(), rng.randint(1, 100))

acc = 0
for i in hints.unroll(4):
    if hints.likely(i < 3):
        acc += i
print(acc)
""",
    ),
    (
        "inplace_augassign_aliasing",
        """
a = [1, 2]
b = a
a += [3]
a += (4,)
a += range(5, 7)
print(a, b, a is b)

c = [1, 2]
d = c
c *= 3
print(c, d, c is d)

e = [7, 8]
f = e
e *= 0
print(e, f, e is f)

sa = [1, 2]
sb = sa
sa += sa
print(sa, sa is sb)

dm = {"x": 1}
dm_alias = dm
dm |= {"y": 2}
print(dm["x"], dm["y"], dm is dm_alias)
du = {"a": 1} | {"b": 2, "a": 9}
print(du["a"], du["b"])

s = {1, 2}
t = s
s |= {3}
s &= {2, 3}
s -= {2}
s ^= {4}
print(3 in s, 4 in s, 2 in s, len(s), s is t)

s2 = {1, 2}
s2_a = s2
s2 -= s2
s3 = {1, 2}
s3_a = s3
s3 ^= s3
print(len(s2), s2 is s2_a, len(s3), s3 is s3_a)

n = 10
n += 5
n -= 3
n *= 4
n //= 3
n %= 7
n **= 3
n <<= 2
n >>= 1
n &= 15
n |= 16
n ^= 3
fv = 9.0
fv /= 2.0
print(n, fv)
""",
    ),
    (
        "comprehension_lambda_capture",
        """
def f_late():
    fs = [lambda: x for x in range(3)]
    return [g() for g in fs]

def f_early():
    fs = [lambda x=x: x for x in range(3)]
    return [g() for g in fs]

def f_nested_and_loop(base):
    groups = []
    for k in range(2):
        groups.append([lambda: base + x for x in range(k + 2)])
    grid = [[lambda: (i, j) for j in range(i + 1)] for i in range(3)]
    return (
        [[g() for g in grp] for grp in groups],
        [[g() for g in row] for row in grid],
    )

top_fs = [lambda: x for x in range(3)]
d = {k: (lambda: k + 1) for k in range(3)}
print(f_late(), f_early(), [g() for g in top_fs], [d[0](), d[1](), d[2]()])
print(f_nested_and_loop(10))
""",
    ),
    (
        "nan_container_parity",
        """
x = float("nan")
print(x == x, x != x)
print([x] == [x], [x] != [x], (x,) == (x,), {"a": x} == {"a": x})
print({x} == {x}, {x: 1} == {x: 1}, [[x], (x,)] == [[x], (x,)])
print(x in [x], x in (x,), x in {x}, x not in {x}, x in {x: 1}, (x,) in {(x,)})
print([x].count(x), [x].index(x), (x,).count(x), (x,).index(x))
lst = [x, 42]
lst.remove(x)
print(lst)
""",
    ),
    (
        "conditional_and_rebound_nested_defs",
        """
def cond_arity(flag):
    if flag:
        def f(x):
            return x + 10
        return f(5)
    else:
        def f(x, y):
            return x * y
        return f(3, 4)

def seq_redef():
    def f(x):
        return x + 1
    a = f(10)
    def f(x, y, z=100):
        return x + y + z
    return a, f(2, 3), f(2, 3, z=50)

def nonlocal_rebind():
    def f(x):
        return x + 1
    def mid():
        def swap():
            nonlocal f
            f = lambda a, b: a * 10 + b
        swap()
    r1 = f(4)
    mid()
    return r1, f(4, 5)

def self_rebound():
    def f(n):
        if n > 0:
            return f(n - 1, 10)
        return 0
    def g(n, k):
        return n + k
    first = f
    f = g
    return first(1)

print(cond_arity(True), cond_arity(False))
print(seq_redef())
print(nonlocal_rebind())
print(self_rebound())
""",
    ),
]


@pytest.mark.parametrize(("name", "py_src"), DIFFERENTIAL_CASES, ids=[c[0] for c in DIFFERENTIAL_CASES])
def test_standalone_vm_differential_matches_vm_py(spvm_probe: Path, name: str, py_src: str) -> None:
    expected_out, expected_ret = _run_py_vm(py_src)

    conv = convert(py_src, "py")
    assert conv["ok"], f"{name} compile/convert failed: {conv['error']}"
    spasm_src = conv["texts"]["spasm"]
    sp_src = conv["texts"]["sp"]

    res_asm = _probe(spvm_probe, "run", "asm", spasm_src)
    assert res_asm["ok"], f"{name} asm run failed: {res_asm}"
    assert res_asm["output"] == expected_out, f"{name} asm stdout mismatch"
    assert res_asm["result"] == expected_ret, f"{name} asm result mismatch"
    assert res_asm["steps"] > 0

    res_sp = _probe(spvm_probe, "run", "sp", sp_src)
    assert res_sp["ok"], f"{name} sp run failed: {res_sp}"
    assert res_sp["output"] == expected_out, f"{name} sp stdout mismatch"
    assert res_sp["result"] == expected_ret, f"{name} sp result mismatch"


def test_convert_and_annotate_parity(spvm_probe: Path) -> None:
    py_src = """
msg = "hello 世界 🚀"
big = 123456789012345678901234567890
print(msg, big)
"""
    conv_py = convert(py_src, "py")
    assert conv_py["ok"]
    sp_src = conv_py["texts"]["sp"]
    spasm_src = conv_py["texts"]["spasm"]
    assert "; line=" not in spasm_src and "spaces=" not in spasm_src

    # sp -> spasm matches Python web_bridge.convert(..., "sp")
    cpp_sp_to_spasm = _probe(spvm_probe, "convert", "sp", sp_src)
    py_sp_to_spasm = convert(sp_src, "sp")
    assert cpp_sp_to_spasm["ok"]
    assert cpp_sp_to_spasm["texts"]["spasm"] == py_sp_to_spasm["texts"]["spasm"]

    # spasm -> sp round-trips back to identical execution & disassembly
    cpp_spasm_to_sp = _probe(spvm_probe, "convert", "spasm", spasm_src)
    assert cpp_spasm_to_sp["ok"]
    run_roundtrip = _probe(spvm_probe, "run", "sp", cpp_spasm_to_sp["texts"]["sp"])
    assert run_roundtrip["ok"]
    assert run_roundtrip["output"] == "hello 世界 🚀 123456789012345678901234567890\n"

    # annotate matches web_bridge.annotate (clean .spasm input, annotations opt-in)
    stripped = spasm_src
    assert "; line=" not in stripped
    cpp_ann = _probe(spvm_probe, "annotate", "asm", stripped)
    py_ann = annotate(stripped)
    assert cpp_ann["ok"] and py_ann["ok"]
    assert cpp_ann["text"] == py_ann["text"]


def test_trace_schema_parity_with_vm_trace(spvm_probe: Path) -> None:
    py_src = """
def add(a, b):
    c = a + b
    return c

xs = [1, 2]
xs.append(add(3, 4))
print(xs)
"""
    conv = convert(py_src, "py")
    assert conv["ok"]
    spasm_src = conv["texts"]["spasm"]

    py_tr = trace_program(spasm_src, is_asm=True, is_sp=False, max_steps=1000)
    cpp_tr = _probe(spvm_probe, "trace", "asm", spasm_src, max_steps=1000)

    assert py_tr["ok"] and cpp_tr["ok"]
    assert cpp_tr["truncated"] == py_tr["truncated"] == False
    assert len(cpp_tr["trace"]) == len(py_tr["trace"])

    for py_s, cpp_s in zip(py_tr["trace"], cpp_tr["trace"]):
        assert cpp_s["step"] == py_s["step"]
        assert cpp_s["ip"] == py_s["ip"]
        assert cpp_s["opcode"] == py_s["opcode"]
        assert cpp_s["arg"] == py_s["arg"]
        assert cpp_s["source_line"] == py_s["source_line"]
        assert cpp_s["output"] == py_s["output"]
        assert cpp_s["error"] == py_s["error"]
        assert [v["type"] for v in cpp_s["operand_stack"]] == [v["type"] for v in py_s["operand_stack"]]
        assert [f["func"] for f in cpp_s["call_stack"]] == [f["func"] for f in py_s["call_stack"]]
        assert list(cpp_s["globals"].keys()) == list(py_s["globals"].keys())

    # Final step has xs in globals and non-empty heap entry referenced by xs.ref
    last = cpp_tr["trace"][-1]
    assert last["globals"]["xs"]["repr"] == "[1, 2, 7]"
    xs_ref = last["globals"]["xs"]["ref"]
    assert xs_ref is not None
    assert xs_ref in last["heap"]
    assert last["heap"][xs_ref]["type"] == "list"


def test_v1_wire_format_and_fallback_signals_and_limits(spvm_probe: Path) -> None:
    # Legacy v0 fixture -> fallback_reason == "legacy_v0"
    quine_sp = (REPO_ROOT / "tests" / "fixtures" / "v0" / "quine.sp").read_text(encoding="utf-8")
    v0_res = _probe(spvm_probe, "run", "sp", quine_sp)
    assert not v0_res["ok"]
    assert v0_res["fallback_reason"] == "legacy_v0"

    v0_conv = _probe(spvm_probe, "convert", "sp", quine_sp)
    assert not v0_conv["ok"]
    assert v0_conv["fallback_reason"] == "legacy_v0"

    # Legacy v0 .spasm mnemonic -> fallback_reason == "legacy_v0"
    v0_asm = _probe(spvm_probe, "run", "asm", "LOAD_ARG 0\nHALT\n")
    assert not v0_asm["ok"]
    assert v0_asm["fallback_reason"] == "legacy_v0"

    # import re -> unsupported_module:re
    re_spasm = disassemble(compile_py("import re\nprint(re.findall('a', 'aba'))\n"))
    re_res = _probe(spvm_probe, "run", "asm", re_spasm)
    assert not re_res["ok"]
    assert re_res["fallback_reason"] == "unsupported_module:re"

    # import os -> unsupported_module:os
    os_spasm = disassemble(compile_py("import os\n"))
    os_res = _probe(spvm_probe, "trace", "asm", os_spasm, max_steps=100)
    assert not os_res["ok"]
    assert os_res["fallback_reason"] == "unsupported_module:os"

    # Infinite loop bounded cleanly in both run and trace
    loop_spasm = disassemble(compile_py("while True:\n    pass\n"))
    loop_run = _probe(spvm_probe, "run", "asm", loop_spasm, max_steps=500)
    assert not loop_run["ok"]
    assert "StepLimitError" in loop_run["error"]
    assert loop_run["fallback_reason"] is None

    loop_trace = _probe(spvm_probe, "trace", "asm", loop_spasm, max_steps=20)
    assert loop_trace["ok"]
    assert loop_trace["truncated"] is True
    assert len(loop_trace["trace"]) == 20

    # Resource ceiling on sequence repetition & recursion
    bomb_spasm = disassemble(compile_py("x = 'a' * 5000000\n"))
    bomb_res = _probe(spvm_probe, "run", "asm", bomb_spasm)
    assert not bomb_res["ok"]
    assert "resource_limit" in bomb_res["error"]

    rec_spasm = disassemble(compile_py("def f(n):\n    return f(n + 1)\nf(0)\n"))
    rec_res = _probe(spvm_probe, "run", "asm", rec_spasm)
    assert not rec_res["ok"]
    assert "RecursionError" in rec_res["error"]

    # v1 wire format ([55, 1]) still decodes cleanly (including CJK codepoint 0x4E16 = '世')
    v1_tokens = [55, 1, 15, 1, 0x4E16, 8, 0, 1, 48]
    v1_sp = "".join(" " * t + "\n" for t in v1_tokens)
    v1_res = _probe(spvm_probe, "run", "sp", v1_sp)
    assert v1_res["ok"]
    assert v1_res["output"] == "世\n"


def test_raw_spasm_try_raise_splats_and_stack_ops_parity(spvm_probe: Path) -> None:
    """Exercise IR opcodes (TRY/END_TRY/RAISE, LIST_EXTEND, DICT_MERGE, DICT_UPDATE, STACK 1..5, CONCAT) directly."""
    spasm_src = """
.name log=0
BUILD_LIST 0
STORE_GLOBAL log

# LIST_EXTEND
BUILD_LIST 0
PUSH_INT 1
PUSH_INT 2
BUILD_LIST 2
LIST_EXTEND
PUSH_INT 3
BUILD_LIST 1
LIST_EXTEND
CALL_BUILTIN 0 1
STACK 3

# DICT_UPDATE & DICT_MERGE
BUILD_DICT 0
PUSH_STR "a"
PUSH_INT 1
BUILD_DICT 1
DICT_UPDATE
PUSH_STR "b"
PUSH_INT 2
BUILD_DICT 1
DICT_MERGE
CALL_BUILTIN 0 1
STACK 3

# CONCAT strings and lists
PUSH_STR "sp"
PUSH_STR "ace"
CONCAT 2
CALL_BUILTIN 0 1
STACK 3

# STACK 1..5 (DUP, SWAP, DROP, OVER, ROT)
PUSH_INT 10
PUSH_INT 20
STACK 4
STACK 5
OP 1
OP 1
CALL_BUILTIN 0 1
STACK 3

# TRY / RAISE / catch / finally
TRY L_catch L_fin
LOAD_GLOBAL log
PUSH_STR "body"
CALL_METHOD append 1
STACK 3
PUSH_STR "boom"
RAISE
END_TRY
.label L_catch
LOAD_GLOBAL log
PUSH_STR "catch"
CALL_METHOD append 1
STACK 3
END_TRY
.label L_fin
LOAD_GLOBAL log
PUSH_STR "fin"
CALL_METHOD append 1
STACK 3
END_TRY

LOAD_GLOBAL log
CALL_BUILTIN 0 1
STACK 3
HALT
"""
    prog = assemble(spasm_src)
    buf = StringIO()
    with redirect_stdout(buf):
        VM(prog).run()
    expected_out = buf.getvalue()

    res_asm = _probe(spvm_probe, "run", "asm", spasm_src)
    assert res_asm["ok"], res_asm
    assert res_asm["output"] == expected_out

    sp_src = encode(prog, include_names=True)
    res_sp = _probe(spvm_probe, "run", "sp", sp_src)
    assert res_sp["ok"], res_sp
    assert res_sp["output"] == expected_out

    py_tr = trace_program(spasm_src, is_asm=True, is_sp=False, max_steps=1000)
    cpp_tr = _probe(spvm_probe, "trace", "asm", spasm_src, max_steps=1000)
    assert py_tr["ok"] and cpp_tr["ok"]
    assert len(cpp_tr["trace"]) == len(py_tr["trace"])
    assert [s["opcode"] for s in cpp_tr["trace"]] == [s["opcode"] for s in py_tr["trace"]]
    assert cpp_tr["trace"][-1]["output"] == expected_out

