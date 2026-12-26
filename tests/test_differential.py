from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import pytest

pytest.importorskip("spacelang._spacelang_cpp")

from spacelang.errors import SpaceError
from spacelang.encoder import encode
from spacelang.ir import OP
from spacelang.lexer import tokenize
from spacelang.parser import parse
from spacelang.pyfront import compile_py
from spacelang.peephole import optimize
from spacelang.vm_cpp import VM as CppVM
from spacelang.vm_py import Closure, VM as PythonVM


@pytest.mark.parametrize(
    "source",
    [
        "print(1 + 2 * 3)",
        "def square(value): return value * value\nresult = square(9)\nprint(result)",
        "def factorial(value):\n    if value < 2:\n        return 1\n    return value * factorial(value - 1)\nprint(factorial(5))",
        "def make_counter(start):\n    value = start\n    def increment():\n        nonlocal value\n        value = value + 1\n        return value\n    return increment\ncounter = make_counter(4)\nprint(counter(), counter())",
        "def make_factorial(limit):\n    def wrapper():\n        def factorial(value):\n            if value < 2:\n                return 1\n            return value * factorial(value - 1)\n        return factorial(limit)\n    return wrapper\nfactorial = make_factorial(5)\nprint(factorial())",
        "def outer(base):\n    def combine(left, right=3, suffix=\"!\"):\n        return base + left + right\n    return combine(left=2, suffix=\"?\", right=4)\nprint(outer(10))",
        "def factorial():\n    def calculate(value, result=1):\n        if value < 2:\n            return result\n        return calculate(value=value - 1, result=result * value)\n    return calculate(value=5)\nprint(factorial())",
        "def make_adder(base):\n    def add(value, extra=2): return base + value + extra\n    return add\nfn = make_adder(5)\nprint(fn(extra=4, value=3))",
        "def make_formatter(prefix):\n    def format_value(value, *, suffix, mark='!'): return prefix + str(value) + suffix + mark\n    return format_value\nformat_value = make_formatter('<')\nprint(format_value(3, suffix='>', mark='?'), format_value(4, suffix=']'))",
        "def make_formatter(prefix):\n    def format_value(value=3, *, mark='!', suffix, end='.'): return prefix + str(value) + mark + suffix + end\n    return format_value\nformat_value = make_formatter('<')\nprint(format_value(suffix=']'))",
        "def format_value(value, *, prefix, suffix='!'): return prefix + str(value) + suffix\nprint(format_value(3, prefix='v='), format_value(4, suffix='?', prefix='x='))",
        "def outer():\n    def inner(value, *, suffix): return str(value) + suffix\n    return inner(2, suffix='!')\nprint(outer())",
        "def collect(first, *rest): return (first, rest)\nprint(collect(1), collect(1, 2, 3))",
        "def make_collector(prefix):\n    def collect(first, *rest, marker='!'): return (prefix, first, rest, marker)\n    return collect\ncollect = make_collector('<')\nprint(collect(1), collect(1, 2, 3, marker='?'))",
        "def make_formatter(prefix):\n    def format_value(first=3, *rest, marker='!', suffix, end='.'): return (prefix, first, rest, marker, suffix, end)\n    return format_value\nformat_value = make_formatter('<')\nprint(format_value(4, 5, 6, suffix=']'), format_value(suffix='>'))",
        "def outer(*values):\n    def inner(): return values\n    return inner\ninner = outer(1, 2, 3)\nprint(inner())",
        "def collect(*values): return values\nprint(collect(), collect(1, 2, 3))",
        "def collect(value, **options): return (value, options)\nprint(collect(1, color='blue', size=3))",
        "def make_options(**options): return options\n"
        "def collect(first, second=2, *rest, marker='!', **options): return (first, second, rest, marker, options)\n"
        "values = [1, 4, 5]\noptions = make_options(marker='?', color='blue')\n"
        "print(collect(*values, **options), collect(**make_options(first=7)))",
        "def make_options(**options): return options\n"
        "def outer():\n"
        "    def inner(value, **options): return (value, options)\n"
        "    values = [3]\n"
        "    options = make_options(label='nested')\n"
        "    return inner(*values, **options)\n"
        "print(outer())",
        "values = [[1, 2, 3]]\nprint(len(*values))\nprint(*['left', 'right'], sep=':')",
        "def f(value, /, prefix='v=', *, suffix='!'): return prefix + str(value) + suffix\n"
        "def collect(value, /, **options): return value, options\n"
        "def make(**options): return options\n"
        "print(f(3), collect(1, value='extra'), f(*[4], **make(prefix='x=')))",
        "counter = 0\ndef next_value():\n"
        "    global counter\n    counter += 1\n    return counter\n"
        "base = 4\ndef f(value=next_value(), *, suffix=str(base)): return value, suffix\n"
        "base = 9\nprint(f(), f(), counter)",
        "def outer(start):\n"
        "    def inner(value=start + 2): return value\n"
        "    return inner\nfirst = outer(3)\nsecond = outer(8)\nprint(first(), second())",
        "def make_collector(prefix):\n    def collect(value, *rest, marker='!', **options): return (prefix, value, rest, marker, options)\n    return collect\ncollect = make_collector('<')\nprint(collect(1, 2, 3, marker='?', color='red', size=4))",
        "def outer():\n    def inner(value, **options): return (value, options)\n    return inner(2, flag=True)\nprint(outer())",
        "counter = 4\ndef update():\n    global counter\n    counter = counter + 1\n    return counter\nprint(update(), counter)",
        "item = 9\ndef values():\n    result = [item for item in [1, 2]]\n    empty = None\n    return item, empty\nprint(values())",
        "def empty():\n    return None\nprint(empty(), None)",
        'def render(value, prefix="v="): return prefix + str(value)\nprint(render(3))\nprint(render(value=4, prefix="x="))',
        "values = [1, 2, 3]\nresult = values[1]\nprint(result)",
        "key = 'name'\ndata = {}\ndata[key] = 'Ada'\ndata['count'] = 1\n"
        "data['count'] += 2\ndata.update({'active': True})\n"
        "print(data, data['name'], data['count'], data['active'])",
        "first = {'value': 1, 'keep': 2}\nsecond = {'value': 3, 4: 'number'}\n"
        "result = {**first, 'extra': 5, **second, 'last': 6}\nprint(result)",
        "offset = 10\nresult = {x: x + offset for x in range(5) if x > 1}\n"
        "pairs = {x: y for x in [1, 2, 3] for y in range(x) if y > 0}\n"
        "overwritten = {x % 2: x for x in range(5)}\n"
        "print(result, pairs, overwritten)",
        "values = {1, 2, 2}\nempty = set()\nvalues.add(3)\n"
        "lookup = {value for value in range(6) if value % 2 == 0}\n"
        "pairs = {x + y for x in range(3) for y in range(x) if y > 0}\n"
        "print(values, empty, lookup, pairs)\n"
        "print(2 in values, 4 not in values, 'a' in {'a': 1})",
        "values = [0, 1, 2, 3, 4, 5]\n"
        "middle = values[1:5:2]\nreverse = values[::-1]\n"
        "values[1:3] = [8, 9]\nvalues[::2] = [20, 21, 22]\n"
        "values[1:2] += [30]\nprint(middle, reverse, values)\n"
        "print('abcdef'[1:5:2], (0, 1, 2, 3)[::-1])",
        "integer_looking = 1.\nexponential = 1.25e2\nnegative = -2.5\n"
        "sum_value = 0.1 + 0.2\nproduct = 1.5 * 2\n"
        "print(integer_looking, exponential, negative, sum_value, product)\n"
        "print(2.5 > 2, 3 == 3.0)",
        "print(7 // 3, -7 // 3, 7.5 // 2, -7.5 // 2)\n"
        "print(2 ** 3 ** 2, (2 ** 3) ** 2, 2 ** -2)\n"
        "print(-2 ** 2, (-2) ** 2, 2 + 3 * 2 ** 2)",
        "first = []\nalias = first\nother = []\n"
        "print(None is None, None is not False)\n"
        "print(first is alias, first is not other)\n"
        "print(1 is 1, 1 is not True, 1 is not 1.0)\n"
        "print(None is None is not other)",
        "import math\nresult = math.sqrt(81)\nprint(result)",
        'print("left", "right", sep="-")',
        "result = 0\nfor value in range(5):\n    result = result + value\nprint(result)",
        "pairs = [('a', (2, 3)), ('b', (4, 5))]\n"
        "result = []\n"
        "for key, (left, right) in pairs:\n"
        "    result.append(key)\n"
        "    result.append(left + right)\n"
        "values = [left + right for left, right in [(1, 2), (3, 4), (5, 6)] if left > 1]\n"
        "mapping = {left: right for left, right in [(1, 2), (3, 4)]}\n"
        "selected = {left for left, right in [(1, 2), (3, 6)] if right > 4}\n"
        "print(result, values, mapping, selected)",
        "for value in [1, 2, 3, 4]:\n    if value == 2:\n        continue\n    if value == 4:\n        break\n    print(value)",
        'print([value for value in (1, 2, 3)])\nprint([letter for letter in "ab"])',
        "print([value for value in range(8) if value % 2 == 0 if value > 2])",
        "print([(x, y) for x in range(3) if x > 0 for x in [x, x + 10] if x < 10 for y in range(x)])",
        "print(1 < 2 < 3)",
    ],
)
def test_python_and_cpp_engines_match_supported_programs(source):
    program = compile_py(source)
    outputs = []
    machines = []
    for vm_type in (PythonVM, CppVM):
        output = StringIO()
        vm = vm_type(program)
        with redirect_stdout(output):
            vm.run()
        outputs.append(output.getvalue())
        machines.append(vm)

    assert outputs[0] == outputs[1]
    assert {
        name: value
        for name, value in machines[0].globals_.items()
        if not hasattr(value, "__spec__") and not isinstance(value, Closure)
    } == {
        name: value
        for name, value in machines[1].globals_.items()
        if not hasattr(value, "__spec__") and not isinstance(value, Closure)
    }


def test_python_and_cpp_engines_match_assignment_targets():
    program = compile_py(
        "box.value += 2\n"
        "items[0], items[1] = items[1], items[0]\n"
    )
    machines = []
    for vm_type in (PythonVM, CppVM):
        vm = vm_type(program)
        vm.globals_["box"] = SimpleNamespace(value=3)
        vm.globals_["items"] = [1, 2]
        vm.run()
        machines.append(vm)

    for vm in machines:
        assert vm.globals_["box"].value == 5
        assert vm.globals_["items"] == [2, 1]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("fn(1, unknown=2)", "unexpected keyword argument 'unknown'"),
        ("fn(1, value=2)", "multiple values for argument 'value'"),
        ("fn()", "missing required argument 'value'"),
    ],
)
def test_python_and_cpp_engines_validate_saved_closure_keywords(call, message):
    source = (
        "def outer():\n"
        "    def inner(value): return value\n"
        "    return inner\n"
        "fn = outer()\n"
        f"{call}\n"
    )
    program = compile_py(source)

    for vm_type in (PythonVM, CppVM):
        with pytest.raises(SpaceError, match=message):
            vm_type(program).run()


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("fn(1, 'x')", "expected at most 1 positional arguments"),
        ("fn(1)", "missing required argument 'suffix'"),
    ],
)
def test_python_and_cpp_engines_validate_saved_closure_keyword_only_arguments(call, message):
    source = (
        "def outer():\n"
        "    def inner(value, *, suffix): return value\n"
        "    return inner\n"
        "fn = outer()\n"
        f"{call}\n"
    )
    program = compile_py(source)

    for vm_type in (PythonVM, CppVM):
        with pytest.raises(SpaceError, match=message):
            vm_type(program).run()


def test_python_and_cpp_engines_still_run_legacy_closure_bytecode():
    # Raw legacy v0 bytecode: DEF 10000 1; LOAD_ARG 0; RET; MAKE_CLOSURE 10000 0 1;
    # PUSH_INT 6 (zigzag 12); CALL_OBJ 1; HALT
    program = parse(
        [
            17, 10000, 1,
            19, 0,
            18,
            36, 10000, 0, 1,
            7, 12,
            3, 1,
            29,
        ]
    )

    for vm_type in (PythonVM, CppVM):
        assert vm_type(program).run() == 6


def test_python_and_cpp_engines_match_optimized_closures():
    program = optimize(
        compile_py(
            "def make_counter(value):\n"
            "    def increment():\n"
            "        nonlocal value\n"
            "        value = value + 1\n"
            "        return value\n"
            "    return increment\n"
            "counter = make_counter(10)\n"
            "print(counter(), counter())\n"
        )
    )
    serialized = parse(tokenize(encode(program)))
    assert serialized.funcs == program.funcs
    serialized.names = program.names
    outputs = []
    for vm_type in (PythonVM, CppVM):
        output = StringIO()
        with redirect_stdout(output):
            vm_type(serialized).run()
        outputs.append(output.getvalue())

    assert outputs == ["11 12\n", "11 12\n"]


@pytest.mark.parametrize(
    "source",
    [
        "print(1 << 4, 32 >> 2, -8 >> 1, 0 << 10, True << 3)",
        "print(6 & 3, 6 | 3, 6 ^ 3, -5 & 3, -5 | 2, -5 ^ 3)",
        "print(True & False, True | False, True ^ True, True ^ False)",
        "print((1 << 70) >> 68, ((1 << 70) | 7) & 15, (1 << 70) ^ (1 << 70))",
        "print({1, 2, 3} & {2, 3, 4}, {1, 2} | {2, 3}, {1, 2, 3} ^ {2, 3, 4})",
        "x = 3\nx <<= 4\nx >>= 1\nx |= 5\nx &= 31\nx ^= 12\nprint(x)",
        "print(~0, ~5, ~(-1), ~(-6), ~True, ~False, ~(1 << 70), ~(-(1 << 70)))",
    ],
)
def test_python_and_cpp_engines_match_bitwise_and_unary_invert(source):
    program = compile_py(source)
    outputs = []
    for vm_type in (PythonVM, CppVM):
        output = StringIO()
        with redirect_stdout(output):
            vm_type(program).run()
        outputs.append(output.getvalue())
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("source", ["~1.5\n", "~None\n", "1 << -1\n", "1 >> -1\n"])
def test_python_and_cpp_engines_match_bitwise_errors(source):
    program = compile_py(source)
    errors = []
    for vm_type in (PythonVM, CppVM):
        with pytest.raises(SpaceError) as exc:
            vm_type(program).run()
        errors.append(exc.value)
    assert type(errors[0]) is type(errors[1])
    assert errors[0].msg == errors[1].msg


def test_unary_invert_opcode_54_coexists_with_embedded_name_table_53():
    from spacelang.asm import assemble
    from spacelang.disasm import disassemble

    program = compile_py("x = 42\nresult = ~x\n")
    assert any(instr.op == OP.UNARY_INVERT for instr in program.instrs)
    sp_text = encode(program, include_names=True)
    decoded = parse(tokenize(sp_text))
    assert decoded.names == program.names
    reassembled = assemble(disassemble(decoded))
    for vm_type in (PythonVM, CppVM):
        vm = vm_type(reassembled)
        vm.run()
        assert vm.globals_["result"] == -43


@pytest.mark.parametrize(
    "source",
    [
        # Walrus: nested, left-to-right, short-circuit, comprehension outer-scope + closure
        (
            "a = (b := (c := 2) + 3)\n"
            "xs = [w := 1, w + 2]\n"
            "s = (False and (no1 := 1), True or (no2 := 2), 9 if True else (no3 := 3))\n"
            "def comp_fn(items):\n"
            "    ys = [last := x * 2 for x in items if (kept := x) > 1]\n"
            "    def get():\n"
            "        return (last, kept)\n"
            "    return (ys, get())\n"
            "print(a, b, c, xs, s, comp_fn([1, 2, 3]))\n"
        ),
        # Decorators: top-down eval, bottom-up wrap, recursive @memoize, @lambda f: 42, nested
        (
            "order = []\n"
            "def tag(t):\n"
            "    order.append('e:' + t)\n"
            "    def dec(fn):\n"
            "        order.append('a:' + t)\n"
            "        return lambda x: t + ':' + str(fn(x))\n"
            "    return dec\n"
            "@tag('A')\n"
            "@tag('B')\n"
            "def f(x):\n"
            "    return x + 1\n"
            "calls = [0]\n"
            "def memo(fn):\n"
            "    cache = {}\n"
            "    def wrap(n):\n"
            "        if n in cache:\n"
            "            return cache[n]\n"
            "        calls[0] = calls[0] + 1\n"
            "        r = fn(n)\n"
            "        cache[n] = r\n"
            "        return r\n"
            "    return wrap\n"
            "@memo\n"
            "def fib(n):\n"
            "    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
            "@lambda fn: 42\n"
            "def const_val():\n"
            "    return 0\n"
            "print(order, f(5), fib(10), calls[0], const_val)\n"
        ),
        # Lambdas: defaults, nested closures, walrus inside lambda, top-level def rebind
        (
            "f1 = lambda x, y=10: x + y\n"
            "f2 = lambda x: lambda y: x * y\n"
            "f3 = lambda x: (t := x + 2) * t\n"
            "def r():\n"
            "    return 1\n"
            "v1 = r()\n"
            "r = lambda: 2\n"
            "v2 = r()\n"
            "print(f1(3), f1(3, 4), f2(6)(7), f3(3), v1, v2)\n"
        ),
    ],
)
def test_python_and_cpp_engines_match_walrus_decorators_and_lambdas(source):
    program = compile_py(source)
    sp_text = encode(program, include_names=True)
    decoded = parse(tokenize(sp_text))
    outputs = []
    for vm_type in (PythonVM, CppVM):
        output = StringIO()
        with redirect_stdout(output):
            vm_type(decoded).run()
        outputs.append(output.getvalue())
    assert outputs[0] == outputs[1]
    assert outputs[0] != ""


def test_batch2_c9_for_return_unwinds_iterators_and_frame_stack():
    from spacelang.ir import Instr, Program

    source = (
        "def find_first(items, target):\n"
        "    for x in items:\n"
        "        if x == target:\n"
        "            return x * 10\n"
        "    return -1\n"
        "def find_pair(rows, target):\n"
        "    for row in rows:\n"
        "        for cell in row:\n"
        "            if cell == target:\n"
        "                return cell + 100\n"
        "    return -1\n"
        "out = []\n"
        "for k in [1, 2, 3, 4]:\n"
        "    out.append(find_first([1, 2, 3], k))\n"
        "    out.append(find_pair([[1, 2], [3, 4]], k))\n"
        "print(out)\n"
    )
    program = compile_py(source)
    expected = "[10, 101, 20, 102, 30, 103, -1, 104]\n"
    for vm_type in (PythonVM, CppVM):
        buf = StringIO()
        with redirect_stdout(buf):
            vm = vm_type(program)
            vm.run()
        assert buf.getvalue() == expected
        assert vm.stack == []

    # Hand-crafted bytecode where callee leaks extra values on operand stack before RET.
    leaking = Program(
        instrs=[
            Instr(OP.DEF, [0, 0]),
            Instr(OP.PUSH_INT, [999]),
            Instr(OP.PUSH_INT, [888]),
            Instr(OP.PUSH_INT, [42]),
            Instr(OP.RET),
            Instr(OP.PUSH_INT, [7]),
            Instr(OP.CALL_USER, [0, 0]),
            Instr(OP.OP, [1]),
            Instr(OP.HALT),
        ],
        funcs={0: (1, 5)},
    )
    for vm_type in (PythonVM, CppVM):
        vm = vm_type(leaking)
        assert vm.run() == 49
        assert vm.stack == []


def test_batch2_c10_monotonic_labels_nested_not_bool_ternary_compare():
    source = (
        "a = not (not 0)\n"
        "b = not (not 5)\n"
        "c = (0 and 1) or 2\n"
        "d = (1 or 0) and 3\n"
        "e = (10 if (0 if 0 else 1) else 20)\n"
        "f = (1 < 2 < 3)\n"
        "g = (1 < 3 < 2)\n"
        "h = not (not (not False))\n"
        "print(a, b, c, d, e, f, g, h)\n"
    )
    program = compile_py(source)
    for vm_type in (PythonVM, CppVM):
        buf = StringIO()
        with redirect_stdout(buf):
            vm_type(program).run()
        assert buf.getvalue() == "False True 2 3 10 True False True\n"


def test_batch2_callable_builtin_on_closures_and_lambdas():
    source = (
        "def make():\n"
        "    def inner(x):\n"
        "        return x + 1\n"
        "    return inner\n"
        "fn = make()\n"
        "lam = lambda y: y * 2\n"
        "print(callable(fn), callable(lam), callable('hi'.upper), callable(42))\n"
    )
    program = compile_py(source)
    for vm_type in (PythonVM, CppVM):
        buf = StringIO()
        with redirect_stdout(buf):
            vm_type(program).run()
        assert buf.getvalue() == "True True True False\n"


@pytest.mark.parametrize(
    "source",
    [
        # 1. Conditional if/else nested def with differing signatures
        (
            "def outer(flag):\n"
            "    if flag:\n"
            "        def f(x):\n"
            "            return x + 10\n"
            "        return f(5)\n"
            "    else:\n"
            "        def f(x, y):\n"
            "            return x * y\n"
            "        return f(3, 4)\n"
            "print(outer(True), outer(False))\n"
        ),
        # 2. Sequential nested redefinition with differing arities and kwargs
        (
            "def outer():\n"
            "    def f(x):\n"
            "        return x + 1\n"
            "    a = f(10)\n"
            "    def f(x, y, z=100):\n"
            "        return x + y + z\n"
            "    b = f(2, 3)\n"
            "    c = f(2, 3, z=50)\n"
            "    return a, b, c\n"
            "print(outer())\n"
        ),
        # 3. Local assignment rebinding a nested def to a lambda with different arity
        (
            "def outer(flag):\n"
            "    def f(x):\n"
            "        return x + 1\n"
            "    if flag:\n"
            "        f = lambda a, b: a * b\n"
            "        return f(6, 7)\n"
            "    return f(6)\n"
            "print(outer(False), outer(True))\n"
        ),
        # 4. Parameter shadowed by conditional nested def
        (
            "def outer(f=None):\n"
            "    if f is None:\n"
            "        def f(x):\n"
            "            return x * 2\n"
            "        return f(9)\n"
            "    return f(4, 5)\n"
            "print(outer(), outer(lambda a, b: a + b))\n"
        ),
        # 5. Rebinding via nonlocal from child and grandchild scopes
        (
            "def outer():\n"
            "    def f(x):\n"
            "        return x + 1\n"
            "    def mid():\n"
            "        def swap():\n"
            "            nonlocal f\n"
            "            f = lambda a, b: a * 10 + b\n"
            "        swap()\n"
            "    r1 = f(4)\n"
            "    mid()\n"
            "    r2 = f(4, 5)\n"
            "    return r1, r2\n"
            "print(outer())\n"
        ),
        # 6. Self-referential nested def rebound before recursive call
        (
            "def outer():\n"
            "    def f(n):\n"
            "        if n > 0:\n"
            "            return f(n - 1, 10)\n"
            "        return 0\n"
            "    def g(n, k):\n"
            "        return n + k\n"
            "    first = f\n"
            "    f = g\n"
            "    return first(1)\n"
            "print(outer())\n"
        ),
        # 7. Conditional nested def inside loop and try/except
        (
            "def outer(mode):\n"
            "    for i in range(2):\n"
            "        if i == 0:\n"
            "            def h(x):\n"
            "                return x + mode\n"
            "        else:\n"
            "            def h(x, y):\n"
            "                return x + y + mode\n"
            "    return h(2, 3)\n"
            "print(outer(10))\n"
        ),
    ],
)
def test_wave3_conditional_and_rebound_nested_functions_match_cpython(source: str):
    py_buf = StringIO()
    with redirect_stdout(py_buf):
        exec(compile(source, "<test>", "exec"), {})
    expected = py_buf.getvalue()

    program = compile_py(source)
    for vm_type in (PythonVM, CppVM):
        vm_buf = StringIO()
        with redirect_stdout(vm_buf):
            vm_type(program).run()
        assert vm_buf.getvalue() == expected



