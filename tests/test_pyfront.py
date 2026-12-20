from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import textwrap

import pytest

from spacelang.errors import ParseError, SpaceError
from spacelang.pyfront import compile_py
from spacelang.vm_py import VM


def run_source(src: str) -> str:
    program = compile_py(src)
    buf = StringIO()
    with redirect_stdout(buf):
        VM(program).run()
    return buf.getvalue()


def test_pyfront_print_math_and_function_call():
    assert run_source("print(1+2*3)") == "7\n"
    assert run_source("def add(a,b): return a+b\nprint(add(2,3))") == "5\n"
    assert run_source("def subtract(a,b): return a-b\nprint(subtract(7,2))") == "5\n"
    assert run_source("print(later(3))\ndef later(value): return value + 1") == "4\n"


def test_pyfront_floating_point_literals_and_arithmetic():
    source = (
        "integer_looking = 1.\n"
        "exponential = 1.25e2\n"
        "negative = -2.5\n"
        "sum_value = 0.1 + 0.2\n"
        "product = 1.5 * 2\n"
        "print(integer_looking, exponential, negative, sum_value, product)\n"
        "print(2.5 > 2, 3 == 3.0)\n"
    )
    assert run_source(source) == (
        "1.0 125.0 -2.5 0.30000000000000004 3.0\n"
        "True True\n"
    )


def test_pyfront_floor_division_and_exponentiation():
    source = (
        "print(7 // 3, -7 // 3, 7.5 // 2, -7.5 // 2)\n"
        "print(2 ** 3 ** 2, (2 ** 3) ** 2, 2 ** -2)\n"
        "print(-2 ** 2, (-2) ** 2, 2 + 3 * 2 ** 2)\n"
    )
    assert run_source(source) == (
        "2 -3 3.0 -4.0\n"
        "512 64 0.25\n"
        "-4 4 14\n"
    )


def test_pyfront_identity_comparisons():
    source = (
        "first = []\n"
        "alias = first\n"
        "other = []\n"
        "print(None is None, None is not False)\n"
        "print(first is alias, first is not other)\n"
        "print(1 is 1, 1 is not True, 1 is not 1.0)\n"
        "print(None is None is not other)\n"
    )
    assert run_source(source) == (
        "True True\n"
        "True True\n"
        "True True True\n"
        "True\n"
    )


def test_pyfront_drops_expression_results_and_preserves_none_call_results():
    assert run_source('print(print("inner"))') == "inner\nNone\n"
    assert run_source("def value(): return 7\nvalue()\nprint(1)") == "1\n"


def test_pyfront_while_and_if():
    src = textwrap.dedent("""
    i = 0
    while i < 3:
        print(i)
        i = i + 1
    """)
    assert run_source(src) == "0\n1\n2\n"

    src = textwrap.dedent("""
    x = 5
    if x > 3:
        print(1)
    else:
        print(0)
    """)
    assert run_source(src) == "1\n"


def test_pyfront_conditional_expression_selects_one_branch():
    source = "print(7 if True else 1 / 0)\nprint(1 if False else 9)"
    assert run_source(source) == "7\n9\n"


def test_pyfront_for_range_and_sequence_indexing():
    src = textwrap.dedent("""
    for i in range(2, 8, 2):
        print(i)
    print([1, 2, 3][1])
    """)
    assert run_source(src) == "2\n4\n6\n2\n"


def test_pyfront_for_loops_support_nested_unpacking_targets():
    source = textwrap.dedent("""
    pairs = [("a", (2, 3)), ("b", (4, 5))]
    result = []
    for key, (left, right) in pairs:
        result.append(key)
        result.append(left + right)
    print(result)
    """)
    assert run_source(source) == "['a', 5, 'b', 9]\n"


def test_pyfront_comprehensions_support_unpacking_targets_without_leaking_names():
    source = textwrap.dedent("""
    pairs = [(1, 2), (3, 4), (5, 6)]
    left = 99
    right = 88
    values = [left + right for left, right in pairs if left > 1]
    mapping = {left: right for left, right in pairs}
    selected = {left for left, right in pairs if right > 4}
    print(values, mapping, selected, left, right)
    """)
    assert run_source(source) == "[7, 11] {1: 2, 3: 4, 5: 6} {5} 99 88\n"


@pytest.mark.parametrize(
    "source",
    [
        "for first, *rest in [(1, 2)]:\n    pass",
        "[first for first, *rest in [(1, 2)]]",
    ],
)
def test_pyfront_rejects_starred_loop_and_comprehension_targets(source):
    with pytest.raises(ParseError, match="starred"):
        compile_py(source)


def test_pyfront_for_loops_use_general_iterators_and_support_loop_control():
    source = textwrap.dedent("""
    for value in [1, 2, 3, 4]:
        if value == 2:
            continue
        if value == 4:
            break
        print(value)

    for character in "ab":
        print(character)

    for value in (5, 6):
        print(value)

    for value in [7, 8]:
        while True:
            break
        print(value)
    """)
    assert run_source(source) == "1\n3\na\nb\n5\n6\n7\n8\n"


def test_pyfront_nested_loop_control_and_loop_else():
    source = textwrap.dedent("""
    for outer in [1, 2]:
        for inner in [1, 2, 3]:
            if inner == 2:
                continue
            if outer == 2:
                break
            print(outer, inner)
    else:
        print("outer done")

    for value in []:
        print(value)
    else:
        print("empty done")

    while True:
        break
    else:
        print("unreachable")
    """)
    assert run_source(source) == "1 1\n1 3\nouter done\nempty done\n"


def test_pyfront_rejects_loop_control_outside_loops():
    for statement in ("break", "continue"):
        with pytest.raises(ParseError, match="outside loop"):
            compile_py(statement)
    with pytest.raises(ParseError, match="outside loop"):
        compile_py("while True:\n    def invalid():\n        break")


def test_pyfront_function_locals_and_range_loop():
    src = textwrap.dedent("""
    def sum_range(n):
        total = 0
        for i in range(n):
            total = total + i
        return total

    print(sum_range(5))
    """)
    program = compile_py(src)
    vm = VM(program)
    buf = StringIO()
    with redirect_stdout(buf):
        vm.run()

    assert buf.getvalue() == "10\n"
    assert "total" not in vm.globals_
    assert "i" not in vm.globals_


def test_pyfront_global_declarations_and_local_shadowing():
    source = textwrap.dedent("""
    value = 10
    def update():
        global value
        value = value + 1
        return value

    def shadow(value):
        value = value + 2
        return value

    print(update(), value, shadow(3), value)
    """)
    assert run_source(source) == "11 11 5 11\n"


def test_pyfront_none_locals_and_comprehension_targets_have_correct_scope():
    source = textwrap.dedent("""
    item = 99
    def get_item():
        values = [item for item in [1, 2]]
        empty = None
        return item, empty

    print(get_item())
    """)
    assert run_source(source) == "(99, None)\n"


@pytest.mark.parametrize("engine", ["py", "cpp"])
def test_pyfront_uninitialized_local_reports_source_line(engine):
    from spacelang.vm_cpp import VM as CppVM

    vm_type = VM if engine == "py" else CppVM
    with pytest.raises(SpaceError, match="undefined local slot") as error:
        vm_type(compile_py("def read():\n    print(value)\n    value = 1\nread()")).run()
    assert error.value.line == 2


def test_pyfront_chained_and_nested_unpacking_assignments():
    source = textwrap.dedent("""
    first = second = 8
    (left, (middle, right)) = [1, (2, 3)]
    print(first, second, left, middle, right)
    """)
    assert run_source(source) == "8 8 1 2 3\n"


def test_pyfront_attribute_index_and_augmented_assignments():
    program = compile_py(
        "box.value = 4\n"
        "box.value += 3\n"
        "items[1] = box.value\n"
        "items[0] += 2\n"
        "print(box.value, items)\n"
    )
    vm = VM(program)
    vm.globals_["box"] = SimpleNamespace(value=0)
    vm.globals_["items"] = [5, 0]
    output = StringIO()
    with redirect_stdout(output):
        vm.run()
    assert output.getvalue() == "7 [7, 7]\n"


def test_pyfront_dictionary_literals_lookup_assignment_and_update():
    source = textwrap.dedent("""
    key = "name"
    data = {}
    data[key] = "Ada"
    data["count"] = 1
    data["count"] += 2
    data.update({"active": True})
    print(data, data["name"], data["count"], data["active"])
    """)
    assert run_source(source) == "{'name': 'Ada', 'count': 3, 'active': True} Ada 3 True\n"


def test_pyfront_dictionary_comprehensions_support_filters_and_multiple_generators():
    source = (
        "offset = 10\n"
        "result = {x: x + offset for x in range(5) if x > 1}\n"
        "pairs = {x: y for x in [1, 2, 3] for y in range(x) if y > 0}\n"
        "overwritten = {x % 2: x for x in range(5)}\n"
        "print(result, pairs, overwritten)\n"
    )
    assert run_source(source) == (
        "{2: 12, 3: 13, 4: 14} {2: 1, 3: 2} {0: 4, 1: 3}\n"
    )


def test_pyfront_dictionary_unpacking_overwrites_in_order():
    source = (
        "first = {'value': 1, 'keep': 2}\n"
        "second = {'value': 3, 4: 'number'}\n"
        "result = {**first, 'extra': 5, **second, 'last': 6}\n"
        "print(result)\n"
    )
    assert run_source(source) == "{'value': 3, 'keep': 2, 'extra': 5, 4: 'number', 'last': 6}\n"


def test_pyfront_assignment_targets_work_inside_functions():
    program = compile_py(
        "def update(box, values):\n"
        "    box.value += 2\n"
        "    values[0], values[1] = values[1], values[0]\n"
        "    return box.value\n"
        "result = update(box, values)\n"
    )
    vm = VM(program)
    box = SimpleNamespace(value=3)
    values = [1, 2]
    vm.globals_.update(box=box, values=values)
    vm.run()
    assert vm.globals_["result"] == 5
    assert box.value == 5
    assert values == [2, 1]


@pytest.mark.parametrize(
    "source",
    ["left, right = [1]", "left, right = [1, 2, 3]"],
)
def test_pyfront_unpacking_requires_exact_number_of_values(source):
    with pytest.raises(SpaceError, match="unpack"):
        VM(compile_py(source)).run()


def test_pyfront_imports_booleans_and_builtin_keywords():
    src = textwrap.dedent("""
    import math
    from math import sqrt
    print(math.sqrt(16), sqrt(9), sep=":")
    print(not False and True)
    """)
    assert run_source(src) == "4.0:3.0\nTrue\n"


def test_pyfront_long_string_is_split_into_encodable_chunks():
    value = "x" * 2001
    program = compile_py(f"print({value!r})")
    string_lengths = [instr.args[0] for instr in program.instrs if instr.op.name == "PUSH_STR"]

    assert string_lengths == [1000, 1000, 1]
    assert run_source(f"print({value!r})") == f"{value}\n"


def test_pyfront_user_functions_support_defaults_and_keyword_arguments():
    source = textwrap.dedent("""
    def format_value(value, prefix="item", suffix="!"):
        return prefix + str(value) + suffix

    print(format_value(3))
    print(format_value(4, suffix="?"))
    print(format_value(value=5, prefix="value:"))
    print(format_value(suffix=".", value=6, prefix="n="))
    """)
    assert run_source(source) == "item3!\nitem4?\nvalue:5!\nn=6.\n"


def test_pyfront_expands_call_arguments_for_top_level_and_nested_functions():
    source = textwrap.dedent("""
    def make_options(**options):
        return options

    def collect(first, second=2, *rest, marker="!", **options):
        return (first, second, rest, marker, options)

    def outer():
        def inner(value, **options):
            return (value, options)
        values = [3]
        options = make_options(label="nested")
        return inner(*values, **options)

    values = [1, 4, 5]
    options = make_options(marker="?", color="blue")
    print(collect(*values, **options))
    print(collect(**make_options(first=7)))
    print(outer())
    """)
    assert run_source(source) == (
        "(1, 4, (5,), '?', {'color': 'blue'})\n"
        "(7, 2, (), '!', {})\n"
        "(3, {'label': 'nested'})\n"
    )


def test_pyfront_expands_builtin_call_arguments():
    source = textwrap.dedent("""
    values = [[1, 2, 3]]
    print(len(*values))
    print(*["left", "right"], sep=":")
    """)
    assert run_source(source) == "3\nleft:right\n"


def test_pyfront_sets_support_literals_membership_add_and_comprehensions():
    source = (
        "values = {1, 2, 2}\n"
        "empty = set()\n"
        "values.add(3)\n"
        "lookup = {value for value in range(6) if value % 2 == 0}\n"
        "pairs = {x + y for x in range(3) for y in range(x) if y > 0}\n"
        "print(values, empty, lookup, pairs)\n"
        "print(2 in values, 4 not in values, 'a' in {'a': 1})\n"
    )
    assert run_source(source) == (
        "{1, 2, 3} set() {0, 2, 4} {3}\n"
        "True True True\n"
    )


def test_pyfront_slicing_and_slice_assignment():
    source = (
        "values = [0, 1, 2, 3, 4, 5]\n"
        "middle = values[1:5:2]\n"
        "reverse = values[::-1]\n"
        "values[1:3] = [8, 9]\n"
        "values[::2] = [20, 21, 22]\n"
        "values[1:2] += [30]\n"
        "print(middle, reverse, values)\n"
        "print('abcdef'[1:5:2], (0, 1, 2, 3)[::-1])\n"
    )
    assert run_source(source) == (
        "[1, 3] [5, 4, 3, 2, 1, 0] [20, 8, 30, 21, 3, 22, 5]\n"
        "bd (3, 2, 1, 0)\n"
    )


def test_pyfront_set_comprehension_does_not_leak_target_name():
    source = (
        "def collect():\n"
        "    value = 99\n"
        "    result = {value for value in [1, 2]}\n"
        "    return value, result\n"
        "print(collect())\n"
    )
    assert run_source(source) == "(99, {1, 2})\n"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            "def collect(**options): return options\n"
            "def make(**options): return options\n"
            "collect(**make(value=1), **make(value=2))",
            "multiple values for keyword argument 'value'",
        ),
        (
            "def collect(**options): return options\n"
            "collect(**[1, 2])",
            r"argument after \*\* must be a mapping",
        ),
    ],
)


@pytest.mark.parametrize("engine", ["py", "cpp"])
def test_pyfront_expanded_keyword_arguments_validate_mapping(source, message, engine):
    from spacelang.vm_cpp import VM as CppVM

    vm_type = VM if engine == "py" else CppVM
    with pytest.raises(SpaceError, match=message):
        vm_type(compile_py(source)).run()


@pytest.mark.parametrize(
    "source",
    [
        "def f(value, /): return value\nf(value=1)",
    ],
)
def test_pyfront_rejects_keyword_binding_for_positional_only_parameters(source):
    with pytest.raises(ParseError):
        compile_py(source)


@pytest.mark.parametrize(
    "source",
    [
        "def f(a): return a\nf()",
        "def f(a): return a\nf(1, 2)",
        "def f(a): return a\nf(a=1, a=2)",
        "def f(a): return a\nf(1, a=2)",
        "def f(a): return a\nf(b=1)",
        "def f(a, /, **options): return options\nf(1, a=2, a=3)",
    ],
)
def test_pyfront_rejects_invalid_user_function_bindings(source):
    with pytest.raises(ParseError):
        compile_py(source)


@pytest.mark.parametrize("engine", ["py", "cpp"])
def test_pyfront_positional_only_parameters_and_kwargs(engine):
    from spacelang.vm_cpp import VM as CppVM

    source = textwrap.dedent("""
    def format_value(value, /, prefix="v=", *, suffix="!"):
        return prefix + str(value) + suffix

    def plain(value, /):
        return value

    def collect(value, /, **options):
        return value, options

    def make_options(**options):
        return options

    def make_collector():
        def inner(value, /, *, suffix="!", **options):
            return value, suffix, options
        return inner

    def call_nested():
        def inner(value, /, **options):
            return value, options
        return inner(2, value="nested")

    collector = make_collector()
    print(plain(*[6]))
    print(format_value(3), format_value(4, "x=", suffix="?"))
    print(collect(1, value="extra"))
    print(collector(*[2], **make_options(suffix="?", value="extra")))
    print(call_nested())
    """)
    vm_type = VM if engine == "py" else CppVM
    output = StringIO()
    with redirect_stdout(output):
        vm_type(compile_py(source)).run()
    assert output.getvalue() == (
        "6\n"
        "v=3! x=4?\n"
        "(1, {'value': 'extra'})\n"
        "(2, '?', {'value': 'extra'})\n"
        "(2, {'value': 'nested'})\n"
    )


@pytest.mark.parametrize("engine", ["py", "cpp"])
def test_pyfront_expanded_keyword_cannot_bind_positional_only_parameter(engine):
    from spacelang.vm_cpp import VM as CppVM

    source = (
        "def f(value, /): return value\n"
        "def make(**options): return options\n"
        "f(**make(value=1))"
    )
    vm_type = VM if engine == "py" else CppVM
    with pytest.raises(SpaceError, match="positional-only argument 'value'"):
        vm_type(compile_py(source)).run()


@pytest.mark.parametrize("engine", ["py", "cpp"])
def test_pyfront_default_expressions_evaluate_at_definition_time(engine):
    from spacelang.vm_cpp import VM as CppVM

    source = textwrap.dedent("""
    counter = 0
    def next_value():
        global counter
        counter += 1
        return counter

    base = 4
    def top_level(value=next_value(), *, suffix=str(base)):
        return value, suffix
    base = 9

    def outer(start):
        def nested(value=start + 2):
            return value
        return nested

    def mutable_default(values=[1]):
        return values

    first = mutable_default()
    first[0] = 7
    print(top_level(), top_level(), counter)
    first_nested = outer(3)
    second_nested = outer(8)
    print(first_nested(), second_nested())
    print(mutable_default())
    """)
    vm_type = VM if engine == "py" else CppVM
    output = StringIO()
    with redirect_stdout(output):
        vm_type(compile_py(source)).run()
    assert output.getvalue() == "(1, '4') (1, '4') 1\n5 10\n[7]\n"


def test_pyfront_nested_functions_capture_and_update_enclosing_locals():
    source = textwrap.dedent("""
    def make_counter(start):
        value = start
        def increment():
            nonlocal value
            value = value + 1
            return value
        return increment

    counter = make_counter(4)
    print(counter(), counter())
    """)
    assert run_source(source) == "5 6\n"


def test_pyfront_nested_function_closures_forward_cells_and_recurse():
    source = textwrap.dedent("""
    def make_factorial(limit):
        def wrapper():
            def factorial(value):
                if value < 2:
                    return 1
                return value * factorial(value - 1)
            return factorial(limit)
        return wrapper

    factorial = make_factorial(5)
    print(factorial())
    """)
    assert run_source(source) == "120\n"


def test_pyfront_nested_functions_support_defaults_and_keyword_arguments():
    source = textwrap.dedent("""
    def outer(base):
        def combine(left, right=3, suffix="!"):
            return base + left + right
        return combine(left=2, suffix="?", right=4)

    def with_default():
        def answer(value=42):
            return value
        return answer()

    print(outer(10), with_default())
    """)
    assert run_source(source) == "16 42\n"


def test_pyfront_nested_recursive_function_supports_keyword_arguments():
    source = textwrap.dedent("""
    def factorial():
        def calculate(value, result=1):
            if value < 2:
                return result
            return calculate(value=value - 1, result=result * value)
        return calculate(value=5)

    print(factorial())
    """)
    assert run_source(source) == "120\n"


def test_pyfront_nested_functions_without_captured_variables():
    source = "def outer():\n    def inner(value): return value + 1\n    return inner\nf = outer()\nprint(f(4))"
    assert run_source(source) == "5\n"


def test_pyfront_rejects_nonlocal_without_enclosing_binding():
    with pytest.raises(ParseError, match="no binding for nonlocal"):
        compile_py("def invalid():\n    nonlocal missing")


def test_pyfront_nested_function_calls_validate_argument_count():
    source = "def outer():\n    def inner(value): return value\n    return inner()\nouter()"
    with pytest.raises(ParseError, match="missing required argument 'value'"):
        compile_py(source)


def test_pyfront_saved_closures_support_keyword_arguments_and_defaults():
    source = textwrap.dedent("""
    def outer(base):
        def combine(left, right=3, suffix="!"):
            return base + left + right
        return combine

    fn = outer(10)
    print(fn(2), fn(2, right=4), fn(left=3, suffix="?", right=5))
    """)
    assert run_source(source) == "15 16 18\n"


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ("fn(1, unknown=2)", "unexpected keyword argument 'unknown'"),
        ("fn(1, value=2)", "multiple values for argument 'value'"),
        ("fn()", "missing required argument 'value'"),
    ],
)
def test_pyfront_saved_closures_validate_keyword_bindings(call, message):
    source = f"def outer():\n    def inner(value): return value\n    return inner\nfn = outer()\n{call}"
    with pytest.raises(SpaceError, match=message):
        run_source(source)


def test_pyfront_keyword_only_parameters_on_top_level_functions():
    source = textwrap.dedent("""
    def format_value(value, *, prefix, suffix="!"):
        return prefix + str(value) + suffix

    print(format_value(3, prefix="v="), format_value(4, suffix="?", prefix="x="))
    """)
    assert run_source(source) == "v=3! x=4?\n"


def test_pyfront_saved_closures_support_keyword_only_parameters():
    source = textwrap.dedent("""
    def make_renderer(prefix):
        def render(value=3, *, marker="!", suffix, end="."):
            return prefix + str(value) + marker + suffix + end
        return render

    render = make_renderer("<")
    print(render(3, suffix=">", marker="?"), render(4, suffix="]"), render(suffix=")"))
    """)
    assert run_source(source) == "<3?>. <4!]. <3!).\n"


def test_pyfront_nested_function_direct_call_accepts_keyword_only_arguments():
    source = textwrap.dedent("""
    def outer():
        def inner(value, *, suffix):
            return str(value) + suffix
        return inner(2, suffix="!")

    print(outer())
    """)
    assert run_source(source) == "2!\n"


def test_pyfront_collects_extra_positional_arguments():
    source = textwrap.dedent("""
    def collect(first, *rest):
        return (first, rest)

    def format_values(first=1, *rest, label, suffix="!"):
        return (first, rest, label, suffix)

    print(collect(1), collect(1, 2, 3))
    print(format_values(label="x"), format_values(5, 6, 7, label="y"))
    """)
    assert run_source(source) == "(1, ()) (1, (2, 3))\n(1, (), 'x', '!') (5, (6, 7), 'y', '!')\n"


def test_pyfront_saved_closure_collects_extra_positional_arguments():
    source = textwrap.dedent("""
    def make_collector(prefix):
        def collect(first, *rest, marker="!"):
            return (prefix, first, rest, marker)
        return collect

    collect = make_collector("<")
    print(collect(1), collect(1, 2, 3, marker="?"))
    """)
    assert run_source(source) == "('<', 1, (), '!') ('<', 1, (2, 3), '?')\n"


def test_pyfront_nested_closure_can_capture_varargs():
    source = textwrap.dedent("""
    def outer(*values):
        def inner():
            return values
        return inner

    inner = outer(1, 2, 3)
    print(inner())
    """)
    assert run_source(source) == "(1, 2, 3)\n"


def test_pyfront_collects_extra_keyword_arguments():
    source = textwrap.dedent("""
    def collect(value, **options):
        return (value, options)

    def collect_all(first, *rest, **options):
        return (first, rest, options)

    def collect_keyword_only(*, label, **options):
        return (label, options)

    print(collect(1, color="blue", size=3))
    print(collect_all(1, 2, 3, color="green"))
    print(collect_all(1))
    print(collect_keyword_only(label="item", active=True))
    """)
    assert run_source(source) == (
        "(1, {'color': 'blue', 'size': 3})\n"
        "(1, (2, 3), {'color': 'green'})\n"
        "(1, (), {})\n"
        "('item', {'active': True})\n"
    )


def test_pyfront_saved_closure_collects_extra_keyword_arguments():
    source = textwrap.dedent("""
    def make_collector(prefix):
        def collect(value, *rest, marker="!", **options):
            return (prefix, value, rest, marker, options)
        return collect

    collect = make_collector("<")
    print(collect(1, 2, 3, marker="?", color="red", size=4))
    """)
    assert run_source(source) == "('<', 1, (2, 3), '?', {'color': 'red', 'size': 4})\n"


def test_pyfront_nested_function_direct_call_passes_extra_keywords():
    source = textwrap.dedent("""
    def outer():
        def inner(value, **options):
            return (value, options)
        return inner(2, flag=True)

    print(outer())
    """)
    assert run_source(source) == "(2, {'flag': True})\n"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("def f(*, name): return name\nf('x')", "too many positional arguments"),
        ("def f(*, name): return name\nf()", "missing required argument 'name'"),
        ("def f(value, *, name): return name\nf(1, name=2, value=3)", "multiple values for argument 'value'"),
    ],
)
def test_pyfront_keyword_only_parameter_binding_errors(source, message):
    with pytest.raises(ParseError, match=message):
        compile_py(source)


def test_pyfront_supports_simple_f_strings_and_list_comprehensions():
    source = textwrap.dedent("""
    def main(text):
        for i in range(3):
            print(f"Hello: {i}, {text}", sep=" ,  ")
        values = [i for i in range(5)]
        print(values)

    main("test")
    """)
    assert run_source(source) == (
        "Hello: 0, test\n"
        "Hello: 1, test\n"
        "Hello: 2, test\n"
        "[0, 1, 2, 3, 4]\n"
    )


def test_pyfront_list_comprehensions_accept_general_iterables():
    assert run_source(
        'print([value for value in (1, 2)])\n'
        'print([character for character in "xy"])'
    ) == "[1, 2]\n['x', 'y']\n"


def test_pyfront_list_comprehensions_support_filters():
    source = textwrap.dedent("""
    value = 99
    def selected():
        return [value for value in range(8) if value % 2 == 0 if value > 2]

    print(selected(), value)
    """)
    assert run_source(source) == "[4, 6] 99\n"


def test_pyfront_list_comprehensions_support_nested_generators():
    source = textwrap.dedent("""
    outer = 99
    result = [(outer, inner) for outer in range(3) if outer > 0
              for outer in [outer, outer + 10] if outer < 10
              for inner in range(outer)]
    print(result, outer)
    """)
    assert run_source(source) == "[(1, 0), (2, 0), (2, 1)] 99\n"


def test_pyfront_chained_comparisons_short_circuit_correctly():
    assert run_source("print(1 < 2 < 3)\nprint(1 < 2 > 3)") == "True\nFalse\n"


def test_pyfront_function_without_return_returns_none():
    source = textwrap.dedent("""
    def no_return(x):
        y = x + 1

    def bare_return():
        return

    print(no_return(5) is None, bare_return() is None)
    """)
    assert run_source(source) == "True True\n"


def test_pyfront_local_imports_do_not_leak_to_globals():
    source = textwrap.dedent("""
    def calc(v):
        import math as m
        from math import sqrt as s
        return m.floor(s(v))

    result = calc(10)
    """)
    program = compile_py(source)
    vm = VM(program)
    vm.run()
    assert vm.globals_["result"] == 3
    assert "m" not in vm.globals_
    assert "s" not in vm.globals_


def test_pyfront_comprehension_target_does_not_falsely_capture_outer_local():
    source = textwrap.dedent("""
    def outer():
        x = 99
        def inner():
            return [x for x in range(3)]
        return inner

    def outer_uses_iter():
        x = 4
        def inner():
            return [x for x in range(x)]
        return inner

    fn1 = outer()
    fn2 = outer_uses_iter()
    print(fn1(), fn2())
    """)
    program = compile_py(source)
    vm = VM(program)
    # fn1 should have zero captured cells (no false capture of outer x).
    vm.run()
    assert len(vm.globals_["fn1"].cells) == 0
    assert len(vm.globals_["fn2"].cells) == 1
    assert run_source(source) == "[0, 1, 2] [0, 1, 2, 3]\n"


def test_pyfront_supports_chained_calls_and_method_keyword_args():
    source = textwrap.dedent("""
    def make_adder(base):
        def add(x, scale=1):
            return base + x * scale
        return add

    print(make_adder(10)(3))
    print(make_adder(10)(3, scale=2))
    print("{name:.2f}".format(name=1.5))
    print(len((1).to_bytes(length=2, byteorder="big")))
    """)
    assert run_source(source) == "13\n16\n1.50\n2\n"


def test_vm_py_float_zero_identity_distinguishes_negative_zero():
    assert run_source("a = 0.0\nb = -0.0\nprint(a == b, a is b)\n") == "True False\n"


def test_pyfront_walrus_scopes_short_circuit_and_comprehensions():
    source = textwrap.dedent("""
    # Nested walrus and left-to-right order
    nested = (a := (b := 2) + 3)
    ordered = [x := 1, x + 2]

    # Short-circuit protection: untaken branches must NOT bind
    sc1 = False and (never1 := 1)
    sc2 = True or (never2 := 2)
    sc3 = 10 if True else (never3 := 3)
    sc4 = 10 < 5 < (never4 := 4)

    # Module-level comprehension outer-scope binding (PEP 572)
    doubled = [last_mod := n * 2 for n in [1, 2, 3]]
    iter_bound = [k for k in (src_list := [7, 8])]

    # Function-local, global, nonlocal, and closure-captured comprehension walrus
    g_val = 0
    def run_all(xs):
        local_vals = [last_loc := v * 3 for v in xs if (filt := v) > 1]
        def capture_last():
            return (last_loc, filt)

        def set_global():
            global g_val
            return (g_val := 55)

        counter = 10
        def bump_nonlocal():
            nonlocal counter
            return (counter := counter + 5)

        # Lambda inside comprehension capturing walrus variable
        getters = [lambda: seen for v in xs if (seen := v) >= 2]
        return (local_vals, last_loc, capture_last(), set_global(), bump_nonlocal(), counter, getters[0]())

    out = run_all([1, 2, 3])
    print(nested, a, b, ordered, sc1, sc2, sc3, sc4, last_mod, doubled, src_list, iter_bound, g_val, out)
    """)
    program = compile_py(source)
    vm = VM(program)
    buf = StringIO()
    with redirect_stdout(buf):
        vm.run()
    assert buf.getvalue() == (
        "5 5 2 [1, 3] False True 10 False 6 [2, 4, 6] [7, 8] [7, 8] 55 "
        "([6, 9], 9, (9, 3), 55, 15, 15, 3)\n"
    )
    for never_name in ("never1", "never2", "never3", "never4"):
        assert never_name not in vm.globals_


@pytest.mark.parametrize(
    "source",
    [
        "[x := 1 for x in [2]]\n",
        "[[x := 1 for y in [2]] for x in [3]]\n",
        "[y for x in [1] if (y := x) for y in [2]]\n",
        "{x: (x := 1) for x in [2]}\n",
        "{x := 1 for x in [2]}\n",
    ],
)
def test_pyfront_walrus_rejects_rebinding_comprehension_target(source):
    with pytest.raises(ParseError, match="comprehension iteration variable"):
        compile_py(source)


def test_pyfront_walrus_inside_lambda_in_comprehension_is_allowed():
    source = "fns = [lambda: (x := 42) for x in [1, 2]]\nprint(fns[0](), fns[1]())\n"
    assert run_source(source) == "42 42\n"


def test_pyfront_decorators_order_recursion_non_callable_and_nested():
    source = textwrap.dedent("""
    log = []

    def make_dec(label):
        log.append("eval:" + label)
        def dec(fn):
            log.append("apply:" + label)
            def wrapper(x):
                return label + "(" + str(fn(x)) + ")"
            return wrapper
        return dec

    def default_marker():
        log.append("default")
        return 1

    @make_dec("outer")
    @make_dec("inner")
    def target(x, y=default_marker()):
        return x + y

    # Module-level recursive @memoize must route recursive self-calls through wrapper
    mod_calls = [0]
    def memoize(fn):
        cache = {}
        def wrapper(n):
            if n in cache:
                return cache[n]
            mod_calls[0] = mod_calls[0] + 1
            val = fn(n)
            cache[n] = val
            return val
        return wrapper

    @memoize
    def fib(n):
        if n < 2:
            return n
        return fib(n - 1) + fib(n - 2)

    # Decorator returning a non-callable value
    @lambda f: 42
    def answer():
        return 0

    # Nested & closure-capturing decorated recursive function
    def make_nested(bonus):
        nested_calls = [0]
        def local_memo(fn):
            cache = {}
            def wrap(n):
                if n in cache:
                    return cache[n]
                nested_calls[0] = nested_calls[0] + 1
                res = fn(n)
                cache[n] = res
                return res
            return wrap

        @local_memo
        def nfib(n):
            if n < 2:
                return n + bonus
            return nfib(n - 1) + nfib(n - 2)

        return (nfib(8), nested_calls[0])

    print(log)
    print(target(5))
    print(fib(10), mod_calls[0])
    print(answer)
    print(make_nested(0))
    """)
    assert run_source(source) == (
        "['eval:outer', 'eval:inner', 'default', 'apply:inner', 'apply:outer']\n"
        "outer(inner(6))\n"
        "55 11\n"
        "42\n"
        "(21, 9)\n"
    )


def test_pyfront_lambda_defaults_nested_closures_and_walrus():
    source = textwrap.dedent("""
    add_def = lambda x, y=10: x + y
    curry = lambda x: lambda y: x + y
    walrus_lam = lambda x: (y := x + 1) + y
    short_lam = False and (lambda x: 1 / 0)

    def outer_default(a):
        def middle():
            return lambda x=a: x * 2
        return middle()

    print(add_def(3), add_def(3, 4), curry(5)(7), walrus_lam(4), short_lam, outer_default(6)())
    """)
    program = compile_py(source)
    vm = VM(program)
    buf = StringIO()
    with redirect_stdout(buf):
        vm.run()
    assert buf.getvalue() == "13 7 12 10 False 12\n"
    assert "y" not in vm.globals_


def test_pyfront_toplevel_def_first_class_identity_shadowing_and_rebinding():
    source = textwrap.dedent("""
    def inc(x):
        return x + 1

    def shadow_param(inc):
        return inc * 10

    def shadow_closure():
        inc = 7
        def inner():
            return inc
        return inner()

    alias = inc
    same_id = inc is alias

    # Rebound top-level def must follow Python dynamic binding semantics
    def dyn():
        return 1
    first = dyn()
    dyn = 42

    # Redefined top-level def
    def redef():
        return 10
    r1 = redef()
    def redef():
        return 20
    r2 = redef()

    # Rebound via global inside function
    def gfn():
        return "old"
    g1 = gfn()
    def swap_gfn():
        global gfn
        gfn = lambda: "new"
    swap_gfn()
    g2 = gfn()

    print(alias(4), same_id, shadow_param(3), shadow_closure(), first, dyn, r1, r2, g1, g2)
    """)
    assert run_source(source) == "5 True 30 7 1 42 10 20 old new\n"

    # Reading a top-level def as a value BEFORE its def statement must fail with UndefinedName.
    from spacelang.errors import UndefinedName

    before_def = compile_py("x = later\ndef later():\n    return 1\n")
    with pytest.raises(UndefinedName):
        VM(before_def).run()


def test_pyfront_inplace_augassign_opcodes_and_aliasing():
    from spacelang.ir import BinOp, OP

    assert len(OP) == 49

    # Regular BinOp must emit non-in-place BinOp.ADD; AugAssign must emit BinOp.IADD.
    prog_add = compile_py("x = a + b\n")
    prog_iadd = compile_py("a += b\n")
    assert any(ins.op == OP.OP and ins.args == [int(BinOp.ADD)] for ins in prog_add.instrs)
    assert any(ins.op == OP.OP and ins.args == [int(BinOp.IADD)] for ins in prog_iadd.instrs)
    assert not any(ins.op == OP.OP and ins.args == [int(BinOp.ADD)] for ins in prog_iadd.instrs)

    source = textwrap.dedent("""
    # List += and *= preserve identity and handle iterables + self-aliasing + count <= 0
    a = [1, 2]
    b = a
    a += [3]
    a += (4, 5)
    a += range(6, 8)
    list_add_same = (a is b)

    c = [1, 2]
    d = c
    c *= 3
    list_mul_same = (c is d)

    z = [9, 8]
    z_alias = z
    z *= 0
    list_zero_same = (z is z_alias)

    sa = [1, 2]
    sb = sa
    sa += sa
    list_self_same = (sa is sb)

    # Dict | and |= preserve identity
    dm = {"x": 1}
    dm_alias = dm
    dm |= {"y": 2}
    dm |= {"x": 10}
    dict_same = (dm is dm_alias)
    dict_union = {"a": 1} | {"b": 2, "a": 3}

    # Set |=, &=, -=, ^= preserve identity including self-aliasing
    s = {1, 2}
    t = s
    s |= {3}
    s &= {2, 3}
    s -= {2}
    s ^= {3, 4}
    set_same = (s is t)

    s_sub = {1, 2}
    s_sub_a = s_sub
    s_sub -= s_sub
    s_xor = {1, 2}
    s_xor_a = s_xor
    s_xor ^= s_xor
    s_and = {1, 2}
    s_and_a = s_and
    s_and &= s_and
    s_or = {1, 2}
    s_or_a = s_or
    s_or |= s_or

    # All numeric/immutable augmented assignments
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
    f = 9.0
    f /= 2.0
    txt = "ab"
    txt += "cd"
    txt *= 2
    tup = (1,)
    tup += (2,)
    tup *= 2

    # Subscript augmented assignment evaluates container and index exactly once
    evals = []
    def get_box():
        evals.append("box")
        return box
    def get_idx():
        evals.append("idx")
        return 0
    box = [[10]]
    inner_alias = box[0]
    get_box()[get_idx()] += [20]
    sub_same = (box[0] is inner_alias)

    def set_sorted(val):
        out = [item for item in val]
        out.sort()
        return out

    print(
        a, list_add_same,
        c, list_mul_same,
        z, list_zero_same,
        sa, list_self_same,
        dm, dict_same, dict_union,
        set_sorted(s), set_same,
        len(s_sub), s_sub is s_sub_a,
        len(s_xor), s_xor is s_xor_a,
        set_sorted(s_and), s_and is s_and_a,
        set_sorted(s_or), s_or is s_or_a,
        n, f, txt, tup,
        evals, box, sub_same,
    )
    """)
    expected = (
        "[1, 2, 3, 4, 5, 6, 7] True "
        "[1, 2, 1, 2, 1, 2] True "
        "[] True "
        "[1, 2, 1, 2] True "
        "{'x': 10, 'y': 2} True {'a': 3, 'b': 2} "
        "[4] True "
        "0 True 0 True [1, 2] True [1, 2] True "
        "19 4.5 abcdabcd (1, 2, 1, 2) "
        "['box', 'idx'] [[10, 20]] True\n"
    )
    assert run_source(source) == expected
    try:
        from spacelang.vm_cpp import VM as CppVM
    except ImportError:
        return
    cpp_buf = StringIO()
    with redirect_stdout(cpp_buf):
        CppVM(compile_py(source)).run()
    assert cpp_buf.getvalue() == expected


def test_pyfront_comprehension_lambda_capture_matches_cpython():
    from spacelang.ir import OP

    # Ordinary non-capturing comprehension stays inline with zero helper functions or closures.
    plain_prog = compile_py("res = [x * 2 for x in range(5)]\n")
    assert not any(ins.op in (OP.DEF, OP.MAKE_CLOSURE, OP.CELLIFY) for ins in plain_prog.instrs)

    source = textwrap.dedent("""
    # 1. Module top-level late-binding, early-binding, shadowing & outer iterable evaluation
    x = 99
    top_late = [lambda: x for x in range(3)]
    top_early = [lambda x=x: x for x in range(3)]
    top_mixed = [lambda y=x: (x, y) for x in range(3)]
    top_shadow_iter = [lambda: x for x in range(x - 96)]
    top_x_after = x

    # 2. Function-local late & early binding + outer local capture
    def fn_basic():
        fs_late = [lambda: x for x in range(3)]
        fs_early = [lambda x=x: x for x in range(3)]
        return ([g() for g in fs_late], [g() for g in fs_early])

    def fn_outer_capture(base):
        x = 77
        fs = [lambda: base + x for x in range(3)]
        return (x, [g() for g in fs])

    # 3. Fresh cell per comprehension evaluation inside a loop
    def fn_in_loop():
        groups = []
        for k in range(2):
            groups.append([lambda: x for x in range(k + 2)])
        return [[g() for g in grp] for grp in groups]

    # 4. Multi-for, if-filter, and unpacking targets
    def fn_multi_filter_unpack():
        fs = [lambda: (a, b) for a, b in [(1, 2), (3, 4)] for c in range(2) if (a + c) % 2 == 1]
        fs2 = [lambda: (i, j) for i in range(2) for j in range(2) if i != j]
        return ([g() for g in fs], [g() for g in fs2])

    # 5. Nested comprehensions with lambdas
    def fn_nested():
        grid = [[lambda: (i, j) for j in range(i + 1)] for i in range(3)]
        return [[g() for g in row] for row in grid]

    # 6. Dict & set comprehensions (even with `set` shadowed)
    def fn_dict_set():
        set = 123
        d = {k: (lambda: k * 10) for k in range(3)}
        s = {lambda: v for v in range(2)}
        vals = [fn() for fn in s]
        vals.sort()
        return ([d[0](), d[1](), d[2]()], vals, set)

    # 7. Lambda returning a capturing comprehension
    make_funcs = lambda n: [lambda: x for x in range(n)]

    # 8. Walrus := inside capturing comprehension (local & module global)
    top_walrus = [(top_last := w, lambda: (w, top_last)) for w in range(3)]
    def fn_walrus():
        pairs = [(loc_last := w * 2, lambda: (w, loc_last)) for w in range(3)]
        return (loc_last, [(v, g()) for v, g in pairs])

    print(
        [g() for g in top_late],
        [g() for g in top_early],
        [g() for g in top_mixed],
        [g() for g in top_shadow_iter],
        top_x_after,
    )
    print(fn_basic())
    print(fn_outer_capture(10))
    print(fn_in_loop())
    print(fn_multi_filter_unpack())
    print(fn_nested())
    print(fn_dict_set())
    print([g() for g in make_funcs(4)])
    print(top_last, [(v, g()) for v, g in top_walrus])
    print(fn_walrus())
    """)

    # Compare directly against CPython exec() as ground truth.
    py_buf = StringIO()
    with redirect_stdout(py_buf):
        exec(compile(source, "<comp_lambda_test>", "exec"), {})
    expected = py_buf.getvalue()

    assert run_source(source) == expected
    try:
        from spacelang.vm_cpp import VM as CppVM
    except ImportError:
        return
    cpp_buf = StringIO()
    with redirect_stdout(cpp_buf):
        CppVM(compile_py(source)).run()
    assert cpp_buf.getvalue() == expected



