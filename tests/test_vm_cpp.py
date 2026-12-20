from types import SimpleNamespace

import pytest

pytest.importorskip("spacelang._spacelang_cpp")

from spacelang import Instr, OP, Program
from spacelang.errors import JumpOutOfRange, RuntimeError as SpaceRuntimeError, SpaceError
from spacelang.pyfront import compile_py
from spacelang.vm_cpp import VM
from spacelang.vm_py import VM as PythonVM


def test_native_vm_runs_integer_arithmetic_and_stack_ops():
    for vm_type in (PythonVM, VM):
        program = Program(
            instrs=[
                Instr(OP.PUSH_INT, [6]),
                Instr(OP.PUSH_INT, [7]),
                Instr(OP.OP, [3]),
                Instr(OP.STACK, [1]),
                Instr(OP.STACK, [3]),
                Instr(OP.HALT),
            ]
        )
        vm = vm_type(program)
        assert vm.run() == 42
        assert vm.stack == []


def test_native_vm_fallthrough_matches_reference_return_value():
    program = Program(instrs=[Instr(OP.PUSH_INT, [42])])
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        assert vm.run() is None
        assert vm.stack == [42]


def test_native_vm_runs_conditional_jumps():
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [0]),
            Instr(OP.JZ, [3]),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.PUSH_INT, [2]),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(program).run() == 2

    jump_nonzero_program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.JNZ, [3]),
            Instr(OP.PUSH_INT, [0]),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(jump_nonzero_program).run() == 1


def test_native_and_reference_vms_iterate_python_iterables():
    program = compile_py(
        "result = []\n"
        "for value in [1, 2, 3]:\n"
        "    if value == 2:\n"
        "        continue\n"
        "    result.append(value)\n"
        "print(result)\n"
    )
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.run()
        assert vm.globals_["result"] == [1, 3]


def test_native_and_reference_vms_support_assignment_targets():
    program = compile_py(
        "box.value += 2\n"
        "items[0], items[1] = items[1], items[0]\n"
    )
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.globals_["box"] = SimpleNamespace(value=3)
        vm.globals_["items"] = [1, 2]
        vm.run()
        assert vm.globals_["box"].value == 5
        assert vm.globals_["items"] == [2, 1]


@pytest.mark.parametrize(
    ("operation", "condition"),
    [(OP.JZ, 1), (OP.JNZ, 0)],
)
def test_conditional_jumps_validate_targets_even_when_not_taken(operation, condition):
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [condition]),
            Instr(operation, [999]),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        with pytest.raises(JumpOutOfRange):
            vm_type(program).run()


@pytest.mark.parametrize(
    ("operation", "values", "expected"),
    [
        (2, [1, 2], 1),
        (4, [1, 2], 1),
        (5, [1, 2, 3], 1),
    ],
)
def test_native_vm_supports_remaining_stack_operations(operation, values, expected):
    instructions = [Instr(OP.PUSH_INT, [value]) for value in values]
    instructions.extend([Instr(OP.STACK, [operation]), Instr(OP.HALT)])
    for vm_type in (PythonVM, VM):
        assert vm_type(Program(instrs=instructions)).run() == expected


def test_native_vm_uses_python_integer_fallback_on_overflow():
    cases = [
        ((1 << 63) - 1, 1, 1, 1 << 63),
        (-(1 << 63), -1, 1, -((1 << 63) + 1)),
        ((1 << 63) - 1, -1, 2, 1 << 63),
        (-(1 << 63), -1, 3, 1 << 63),
        (-3, -4, 3, 12),
    ]
    for left, right, operation, expected in cases:
        program = Program(
            instrs=[
                Instr(OP.PUSH_INT, [left]),
                Instr(OP.PUSH_INT, [right]),
                Instr(OP.OP, [operation]),
                Instr(OP.HALT),
            ]
        )
        for vm_type in (PythonVM, VM):
            assert vm_type(program).run() == expected


def test_native_vm_supports_division_and_comparison():
    divided = Program(
        instrs=[
            Instr(OP.PUSH_INT, [9]),
            Instr(OP.PUSH_INT, [2]),
            Instr(OP.OP, [4]),
            Instr(OP.HALT),
        ]
    )
    assert VM(divided).run() == 4.5

    compared = Program(
        instrs=[
            Instr(OP.PUSH_INT, [2]),
            Instr(OP.PUSH_INT, [3]),
            Instr(OP.OP, [7]),
            Instr(OP.HALT),
        ]
    )
    assert VM(compared).run() is True


def test_native_vm_identity_matches_python_for_scalar_edge_cases():
    cases = [
        ("import math\nvalue = math.nan\nresult = value is value\n", {}, True),
        ("left = 0.0\nright = -0.0\nresult = left is right\n", {}, False),
        ("left = 0.0\nright = -0.0\nresult = left is not right\n", {}, True),
        ("left = 10 ** 100\nright = int(str(left))\nresult = left is right\n", {}, True),
        (
            "result = left is right\n",
            {
                "left": type("IntSubclass", (int,), {})(1),
                "right": type("IntSubclass", (int,), {})(1),
            },
            False,
        ),
    ]
    for source, globals_, expected in cases:
        program = compile_py(source)
        for vm_type in (PythonVM, VM):
            vm = vm_type(program)
            vm.globals_.update(globals_)
            vm.run()
            assert vm.globals_["result"] is expected


def test_native_vm_calls_python_builtins_methods_and_user_functions(capsys):
    VM(compile_py('print("hello")')).run()
    assert capsys.readouterr().out == "hello\n"

    VM(compile_py('print("left", "right", sep="-")')).run()
    assert capsys.readouterr().out == "left-right\n"

    program = compile_py(
        "def add(a, b): return a + b\n"
        "result = add(20, 22)\n"
        "print(result)"
    )
    VM(program).run()
    assert capsys.readouterr().out == "42\n"


def test_native_vm_imports_modules_and_calls_methods():
    program = compile_py("import math\nresult = math.sqrt(16)")
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.run()
        assert vm.globals_["result"] == 4.0

    program = compile_py('result = "spacelang".upper()')
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.run()
        assert vm.globals_["result"] == "SPACELANG"


def test_native_vm_try_catch_finally_state_machine():
    program = Program(
        instrs=[
            Instr(OP.TRY, [5, 8]),
            Instr(OP.PUSH_STR, [1, ord("x")]),
            Instr(OP.CALL_BUILTIN, [3, 1]),
            Instr(OP.END_TRY),
            Instr(OP.NOP),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.STORE_GLOBAL, [0]),
            Instr(OP.END_TRY),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.STORE_GLOBAL, [1]),
            Instr(OP.END_TRY),
            Instr(OP.HALT),
        ],
        names={"caught": 0, "finalized": 1},
        funcs={},
        try_table=[(0, 11, 5, 8)],
    )
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.run()
        assert vm.globals_ == {"caught": 1, "finalized": 1}


def test_native_vm_finally_exception_replaces_pending_exception():
    program = Program(
        instrs=[
            Instr(OP.TRY, [0, 5]),
            Instr(OP.PUSH_STR, [1, ord("x")]),
            Instr(OP.CALL_BUILTIN, [3, 1]),
            Instr(OP.END_TRY),
            Instr(OP.NOP),
            Instr(OP.PUSH_STR, [1, ord("y")]),
            Instr(OP.CALL_BUILTIN, [3, 1]),
            Instr(OP.END_TRY),
            Instr(OP.HALT),
        ],
        funcs={},
        try_table=[(0, 8, 0, 5)],
    )

    for vm_type in (PythonVM, VM):
        with pytest.raises(SpaceRuntimeError, match="'y'"):
            vm_type(program).run()


def test_native_vm_matches_catch_only_and_finally_only_transitions():
    catch_program = Program(
        instrs=[
            Instr(OP.TRY, [3, 0]),
            Instr(OP.PUSH_STR, [1, ord("x")]),
            Instr(OP.CALL_BUILTIN, [3, 1]),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.STORE_GLOBAL, [0]),
            Instr(OP.END_TRY),
            Instr(OP.HALT),
        ],
        names={"caught": 0},
        try_table=[(0, 6, 3, 0)],
    )
    finally_program = Program(
        instrs=[
            Instr(OP.TRY, [0, 3]),
            Instr(OP.PUSH_INT, [7]),
            Instr(OP.END_TRY),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.STORE_GLOBAL, [0]),
            Instr(OP.END_TRY),
            Instr(OP.HALT),
        ],
        names={"finalized": 0},
        try_table=[(0, 6, 0, 3)],
    )
    for vm_type in (PythonVM, VM):
        caught = vm_type(catch_program)
        caught.run()
        assert caught.globals_ == {"caught": 1}

        finalized = vm_type(finally_program)
        finalized.run()
        assert finalized.globals_ == {"finalized": 1}


@pytest.mark.parametrize(
    ("op_id", "left", "right", "expected"),
    [
        (1, 7, 2, 9),
        (2, 7, 2, 5),
        (3, 7, 2, 14),
        (4, 7, 2, 3.5),
        (5, -7, 3, 2),
        (6, 7, 7, True),
        (7, 2, 3, True),
        (8, 3, 2, True),
        (9, 2, 3, True),
        (10, 2, 3, True),
        (11, 3, 2, True),
        (18, 3, 4, 48),
        (19, 48, 2, 12),
        (20, 14, 11, 10),
        (21, 10, 5, 15),
        (22, 10, 6, 12),
    ],
)
def test_native_vm_supports_every_numeric_operator(op_id, left, right, expected):
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [left]),
            Instr(OP.PUSH_INT, [right]),
            Instr(OP.OP, [op_id]),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(program).run() == expected


def test_native_vm_object_calls_containers_raise_and_setup_with():
    callable_program = Program(
        instrs=[
            Instr(OP.LOAD_GLOBAL, [0]),
            Instr(OP.PUSH_INT, [5]),
            Instr(OP.CALL_OBJ, [1]),
            Instr(OP.HALT),
        ],
        names={"callable": 0},
    )
    for vm_type in (PythonVM, VM):
        callable_vm = vm_type(callable_program)
        callable_vm.globals_["callable"] = lambda value: value * 2
        assert callable_vm.run() == 10

    container_program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.PUSH_INT, [2]),
            Instr(OP.BUILD_LIST, [2]),
            Instr(OP.PUSH_INT, [3]),
            Instr(OP.BUILD_LIST, [1]),
            Instr(OP.CONCAT, [2]),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(container_program).run() == [1, 2, 3]

    concat_program = Program(
        instrs=[
            Instr(OP.PUSH_STR, [2, ord("a"), ord("b")]),
            Instr(OP.PUSH_STR, [1, ord("c")]),
            Instr(OP.CONCAT, [2]),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(concat_program).run() == "abc"

    tuple_program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.PUSH_INT, [2]),
            Instr(OP.BUILD_TUPLE, [2]),
            Instr(OP.PUSH_INT, [0]),
            Instr(OP.INDEX),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(tuple_program).run() == 1

    raise_program = Program(
        instrs=[Instr(OP.LOAD_GLOBAL, [0]), Instr(OP.RAISE)],
        names={"error": 0},
    )
    for vm_type in (PythonVM, VM):
        raise_vm = vm_type(raise_program)
        raise_vm.globals_["error"] = ValueError("native raise")
        with pytest.raises(SpaceRuntimeError, match="native raise"):
            raise_vm.run()

    with_program = Program(instrs=[Instr(OP.PUSH_STR, [1, ord("x")]), Instr(OP.STACK, [3]), Instr(OP.HALT)])
    for vm_type in (PythonVM, VM):
        assert vm_type(with_program).run() is None


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([b"left", bytearray(b"right")], b"leftright"),
        ([[1, 2], [3]], [1, 2, 3]),
        ([(1, 2), (3,)], (1, 2, 3)),
    ],
)
def test_native_vm_concat_matches_reference_for_homogeneous_categories(values, expected):
    names = {f"value{index}": index for index in range(len(values))}
    instructions = [Instr(OP.LOAD_GLOBAL, [index]) for index in range(len(values))]
    instructions.extend([Instr(OP.CONCAT, [len(values)]), Instr(OP.HALT)])
    program = Program(instrs=instructions, names=names)

    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.globals_.update({f"value{index}": value for index, value in enumerate(values)})
        assert vm.run() == expected


def test_native_vm_concat_matches_reference_error_for_mixed_categories():
    program = Program(
        instrs=[
            Instr(OP.LOAD_GLOBAL, [0]),
            Instr(OP.LOAD_GLOBAL, [1]),
            Instr(OP.CONCAT, [2]),
            Instr(OP.HALT),
        ],
        names={"text": 0, "number": 1},
    )
    errors = []
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.globals_.update({"text": "value", "number": 3})
        with pytest.raises(SpaceError) as error:
            vm.run()
        errors.append(error.value)

    assert type(errors[0]) is type(errors[1])
    assert (errors[0].line, errors[0].ip, errors[0].msg) == (
        errors[1].line,
        errors[1].ip,
        errors[1].msg,
    )


@pytest.mark.parametrize(
    ("operand", "expected"),
    [
        (0, -1),
        (5, -6),
        (-1, 0),
        ((1 << 63) - 1, -(1 << 63)),
        (-(1 << 63), (1 << 63) - 1),
    ],
)
def test_native_vm_unary_invert_int64_boundaries(operand, expected):
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [operand]),
            Instr(OP.UNARY_INVERT),
            Instr(OP.HALT),
        ]
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(program).run() == expected


def test_native_vm_rejects_out_of_range_and_marker_opcodes():
    for invalid_op in (49, 53, 55):
        with pytest.raises(ValueError, match="invalid native VM opcode"):
            VM(Program(instrs=[Instr(invalid_op, []), Instr(OP.HALT)]))


def test_native_and_reference_vms_unwind_stale_try_frames_on_early_ret():
    # Function 0 enters TRY (catch=5) and immediately RETs without END_TRY.
    # Caller has its own TRY (catch=12) and raises after the call returns.
    # Both VMs must discard the stale inner TryFrame and route to the caller's catch=12.
    program = Program(
        instrs=[
            Instr(OP.DEF, [0, 0]),           # 0
            Instr(OP.TRY, [5, 0]),           # 1
            Instr(OP.PUSH_INT, [7]),         # 2
            Instr(OP.RET),                   # 3
            Instr(OP.END_TRY),               # 4
            Instr(OP.PUSH_INT, [999]),       # 5 (stale inner catch - must NOT run)
            Instr(OP.STORE_GLOBAL, [0]),     # 6
            Instr(OP.END_TRY),               # 7
            Instr(OP.TRY, [12, 0]),          # 8 (caller try)
            Instr(OP.CALL_USER, [0, 0]),     # 9
            Instr(OP.PUSH_STR, [4, ord("b"), ord("o"), ord("o"), ord("m")]),  # 10
            Instr(OP.RAISE),                 # 11
            Instr(OP.PUSH_INT, [42]),        # 12 (caller catch - MUST run)
            Instr(OP.STORE_GLOBAL, [1]),     # 13
            Instr(OP.END_TRY),               # 14
            Instr(OP.HALT),                  # 15
        ],
        names={"stale": 0, "caller_caught": 1},
        funcs={0: (1, 8)},
        try_table=[(1, 8, 5, 0), (8, 15, 12, 0)],
    )
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.run()
        assert vm.globals_ == {"caller_caught": 42}


def test_native_and_reference_vms_reject_duplicate_call_kw_keywords():
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [0]),
            Instr(OP.PUSH_STR, [1, ord(",")]),
            Instr(OP.PUSH_INT, [0]),
            Instr(OP.PUSH_STR, [1, ord("-")]),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.CALL_BUILTIN_KW, [0, 1, 2]),
            Instr(OP.HALT),
        ],
        names={"sep": 0},
    )
    for vm_type in (PythonVM, VM):
        with pytest.raises(SpaceError, match="multiple values for keyword 'sep'"):
            vm_type(program).run()


def test_native_vm_preserves_none_in_function_arguments_and_locals():
    program = Program(
        instrs=[
            Instr(OP.DEF, [0, 0]),
            Instr(OP.LOAD_LOCAL, [0]),
            Instr(OP.RET),
            Instr(OP.NOP),
            Instr(OP.NOP),
            Instr(OP.NOP),
            Instr(OP.CALL_BUILTIN, [0, 0]),
            Instr(OP.CALL_USER, [0, 1]),
            Instr(OP.HALT),
        ],
        funcs={0: (1, 6)},
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(program).run() is None


def test_native_vm_normalizes_host_exceptions_like_reference_vm():
    program = compile_py("int('not an integer')\n")
    errors = []
    for vm_type in (PythonVM, VM):
        with pytest.raises(SpaceRuntimeError) as error:
            vm_type(program).run()
        errors.append(error.value)

    assert type(errors[0]) is type(errors[1])
    assert errors[0].line == errors[1].line
    assert errors[0].ip == errors[1].ip
    assert errors[0].msg == errors[1].msg


@pytest.mark.parametrize(
    "program",
    [
        Program(instrs=[Instr(OP.OP, [1])]),
        Program(instrs=[Instr(OP.LOAD_GLOBAL, [0], line=7)], names={"missing": 0}),
        Program(instrs=[Instr(OP.JMP, [10])]),
        Program(instrs=[Instr(OP.CALL_USER, [0, 0])]),
        Program(instrs=[Instr(OP.STACK, [99])]),
        Program(instrs=[Instr(OP.OP, [99])]),
        Program(instrs=[Instr(OP.CALL_BUILTIN, [99, 0])]),
    ],
)
def test_native_vm_matches_reference_space_errors(program):
    errors = []
    for vm_type in (PythonVM, VM):
        with pytest.raises(SpaceError) as error:
            vm_type(program).run()
        errors.append(error.value)

    assert type(errors[0]) is type(errors[1])
    assert errors[0].line == errors[1].line
    assert errors[0].ip == errors[1].ip
    assert errors[0].msg == errors[1].msg


def test_native_vm_vectorcall_zero_stack_and_heap_arities():
    class Collector:
        def collect(self, *args):
            return sum(args)

    # Exercises VectorcallArgs / VectorcallBorrowedArgs across 0, small (<=8), and heap (>8) arities.
    src = """
a = int()
b = int("ff", 16)
c = "abc".upper()
d = "a-b-c".replace("-", "_", 1)
e = helper.collect()
f = helper.collect(1, 2)
g = helper.collect(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
h = pyfn()
i = pyfn(3, 4)
j = pyfn(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
result = (a, b, c, d, e, f, g, h, i, j)
"""
    program = compile_py(src)
    expected = (0, 255, "ABC", "a_b-c", 0, 3, 78, 0, 7, 78)

    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.globals_["helper"] = Collector()
        vm.globals_["pyfn"] = lambda *args: sum(args)
        vm.run()
        assert vm.globals_["result"] == expected

    # Also exercise Sandboxed CALL_BUILTIN with 12 positional args via builtin override.
    twelve_builtin_src = """
out = print(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
"""
    twelve_prog = compile_py(twelve_builtin_src)
    captured = []
    vm = VM(twelve_prog)
    res = vm.run_sandboxed(builtin_overrides={0: lambda *xs: captured.append(xs) or len(xs)})
    assert res["steps"] > 0
    assert captured == [(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)]
    assert vm.globals_["out"] == 12

    # Sandboxed CALL_METHOD with 0, 2, and 12 positional args (stack + heap VectorcallBorrowedArgs).
    sandbox_str_prog = compile_py(
        "r0 = 'hi'.upper()\n"
        "r2 = 'a-b-c'.replace('-', '_', 1)\n"
        "r_fmt = '{}{}{}{}{}{}{}{}{}{}{}{}'.format(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)\n"
    )
    from spacelang.equivalence import validate_format_string

    vm_fmt = VM(sandbox_str_prog)
    res_fmt = vm_fmt.run_sandboxed(format_validator=validate_format_string)
    assert res_fmt["steps"] > 0
    assert vm_fmt.globals_["r0"] == "HI"
    assert vm_fmt.globals_["r2"] == "a_b-c"
    assert vm_fmt.globals_["r_fmt"] == "123456789101112"


def test_native_vm_closure_fast_path_and_slow_path_fallbacks():
    src = """
def make_closures(base):
    def zero():
        return base
    def add2(a, b):
        return base + a + b
    def sum12(a, b, c, d, e, f, g, h, i, j, k, l):
        return base + a + b + c + d + e + f + g + h + i + j + k + l
    def with_default(x, y=10):
        return base + x + y
    def with_varargs(x, *rest):
        total = base + x
        for item in rest:
            total = total + item
        return total
    return (zero, add2, sum12, with_default, with_varargs)

z, a2, s12, wd, wv = make_closures(100)
res = (
    z(),
    a2(5, 7),
    s12(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
    wd(3),
    wd(3, 4),
    wv(1, 2, 3, 4),
)
"""
    program = compile_py(src)
    expected = (100, 112, 178, 113, 107, 110)

    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.run()
        assert vm.globals_["res"] == expected

    # Verify sandboxed execution records fast-path closure calls identically.
    cpp_vm = VM(program)
    cpp_res = cpp_vm.run_sandboxed(record_calls=True)
    assert cpp_res["steps"] > 0
    assert cpp_vm.globals_["res"] == expected
    recorded_args = [args for _fid, args in cpp_res["recorded_calls"]]
    assert () in recorded_args
    assert (5, 7) in recorded_args
    assert (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) in recorded_args

    # Wrong arity must fall back cleanly and raise identical TypeError on both engines
    # (for both nested closures and first-class top-level functions).
    from spacelang.errors import TypeError as SpaceTypeError

    for bad_src in (
        "def outer():\n    def f(x, y):\n        return x + y\n    return f\ng = outer()\ng(1)\n",
        "def f(x, y):\n    return x + y\ng = f\ng(1)\n",
    ):
        bad_prog = compile_py(bad_src)
        errors = []
        for vm_type in (PythonVM, VM):
            with pytest.raises(SpaceTypeError) as exc:
                vm_type(bad_prog).run()
            errors.append(exc.value)
        assert type(errors[0]) is type(errors[1]) is SpaceTypeError
        assert errors[0].msg == errors[1].msg

    # Legacy closure (CLOSURE_FLAG_LEGACY = 4) also exercises the zero-dict fast path.
    from spacelang.ir import CLOSURE_FLAG_LEGACY

    legacy_prog = Program(
        instrs=[
            Instr(OP.DEF, [0, 2]),
            Instr(OP.LOAD_LOCAL, [0]),
            Instr(OP.LOAD_LOCAL, [1]),
            Instr(OP.OP, [1]),
            Instr(OP.RET),
            Instr(OP.MAKE_CLOSURE, [0, 0, 0, 2, 0, 0, 0, CLOSURE_FLAG_LEGACY]),
            Instr(OP.PUSH_INT, [19]),
            Instr(OP.PUSH_INT, [23]),
            Instr(OP.CALL_OBJ, [2]),
            Instr(OP.HALT),
        ],
        funcs={0: (1, 5)},
    )
    for vm_type in (PythonVM, VM):
        assert vm_type(legacy_prog).run() == 42


def test_native_vm_fast_list_tuple_index_and_store_index_bounds():
    src = """
xs = [10, 20, 30]
ts = (40, 50, 60)
xs[1] = 25
xs[-1] = 35
xs[True] = 27
out = (xs[0], xs[1], xs[-1], xs[False], xs[True], ts[0], ts[-1], ts[False], ts[True])
"""
    program = compile_py(src)
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        vm.run()
        assert vm.globals_["out"] == (10, 27, 35, 10, 27, 40, 60, 40, 50)

    # List/tuple subclasses must NOT bypass custom __getitem__/__setitem__.
    class CustomList(list):
        def __getitem__(self, idx):
            return super().__getitem__(idx) * 10

        def __setitem__(self, idx, val):
            super().__setitem__(idx, val + 1)

    class CustomTuple(tuple):
        def __getitem__(self, idx):
            return super().__getitem__(idx) + 100

    sub_prog = compile_py("cl[0] = 5\nres = (cl[0], ct[1])\n")
    for vm_type in (PythonVM, VM):
        vm = vm_type(sub_prog)
        vm.globals_["cl"] = CustomList([1, 2])
        vm.globals_["ct"] = CustomTuple((3, 4))
        vm.run()
        assert vm.globals_["res"] == (60, 104)

    # Exact -len - 1 and INT64_MIN bounds raise identical IndexError without signed overflow.
    int64_min_expr = "(-9223372036854775807 - 1)"
    for bad_src in (
        "xs = [1, 2]\nxs[5]\n",
        "xs = [1, 2]\nxs[-3]\n",
        f"xs = [1, 2]\nxs[{int64_min_expr}]\n",
        "xs = [1, 2]\nxs[5] = 9\n",
        "xs = [1, 2]\nxs[-3] = 9\n",
        f"xs = [1, 2]\nxs[{int64_min_expr}] = 9\n",
        "ts = (1, 2)\nts[5]\n",
        "ts = (1, 2)\nts[-3]\n",
        f"ts = (1, 2)\nts[{int64_min_expr}]\n",
    ):
        bad_prog = compile_py(bad_src)
        errors = []
        for vm_type in (PythonVM, VM):
            with pytest.raises(SpaceRuntimeError, match="index out of range") as exc:
                vm_type(bad_prog).run()
            errors.append(exc.value)
        assert type(errors[0]) is type(errors[1])
        assert errors[0].msg == errors[1].msg

    # Sandboxed STORE_INDEX slice growth still triggers resource_limit pre-guard.
    from spacelang.errors import SandboxAbort

    slice_bomb = compile_py("a = [1, 2]\nfor i in range(25):\n    a[0:0] = a\n")
    with pytest.raises(SandboxAbort) as exc:
        VM(slice_bomb).run_sandboxed(max_seq_len=1000)
    assert exc.value.code == "resource_limit"


def test_native_vm_sparse_high_func_and_name_ids_fallback():
    high_id = 70000
    program = Program(
        instrs=[
            Instr(OP.DEF, [high_id, 1]),
            Instr(OP.LOAD_LOCAL, [0]),
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.OP, [1]),
            Instr(OP.RET),
            Instr(OP.PUSH_INT, [41]),
            Instr(OP.CALL_USER, [high_id, 1]),
            Instr(OP.STORE_GLOBAL, [high_id]),
            Instr(OP.LOAD_GLOBAL, [high_id]),
            Instr(OP.HALT),
        ],
        names={"answer": high_id},
        funcs={high_id: (1, 5)},
    )
    for vm_type in (PythonVM, VM):
        vm = vm_type(program)
        assert vm.run() == 42
        assert vm.globals_["answer"] == 42


def test_traced_vm_snapshots_slotted_cell_and_closure():
    from spacelang.vm_trace import SafeTracedVM

    program = compile_py(
        "def make_adder(x):\n"
        "    def add(y):\n"
        "        return x + y\n"
        "    return add\n"
        "f = make_adder(7)\n"
        "ans = f(5)\n"
    )
    vm = SafeTracedVM(program)
    vm.run()
    assert vm.globals_["ans"] == 12
    heap_types = {obj["type"] for step in vm.trace for obj in step["heap"].values()}
    assert "Closure" in heap_types
    assert "Cell" in heap_types


def test_native_vm_for_range_break_return_exceptions_and_extreme_bounds():
    sources = [
        # Repeated break inside while True must not leak range_stack_ entries.
        (
            "total = 0\n"
            "k = 0\n"
            "while k < 2000:\n"
            "    for i in range(100):\n"
            "        if i == 3:\n"
            "            total = total + i\n"
            "            break\n"
            "    k = k + 1\n"
            "result = total\n"
        ),
        # Nested loops with break & early return.
        (
            "def search():\n"
            "    acc = 0\n"
            "    for i in range(10):\n"
            "        for j in range(10):\n"
            "            if j == 2:\n"
            "                break\n"
            "            acc = acc + i * 10 + j\n"
            "            if i == 4 and j == 1:\n"
            "                return acc\n"
            "    return acc\n"
            "result = search()\n"
        ),
        # Negative step, empty range, and extreme int64 step/bounds without UB.
        (
            "out = []\n"
            "for i in range(5, -5, -3):\n"
            "    out.append(i)\n"
            "for i in range(5, 5, 1):\n"
            "    out.append(i)\n"
            "hi = 9223372036854775807\n"
            "lo = -9223372036854775807 - 1\n"
            "for i in range(lo, hi, hi):\n"
            "    out.append(i)\n"
            "for i in range(hi, lo, lo):\n"
            "    out.append(i)\n"
            "result = out\n"
        ),
        # Captured loop variable (closure cell) inside FOR_RANGE_NEXT_LOCAL.
        (
            "def make_funcs():\n"
            "    fs = []\n"
            "    for i in range(4):\n"
            "        def f():\n"
            "            return i\n"
            "        fs.append(f)\n"
            "    return [fn() for fn in fs]\n"
            "result = make_funcs()\n"
        ),
    ]
    for src in sources:
        program = compile_py(src)
        py_vm = PythonVM(program)
        cpp_vm = VM(program)
        py_vm.run()
        cpp_vm.run()
        assert cpp_vm.globals_["result"] == py_vm.globals_["result"]

    # Exception raised inside FOR_RANGE and caught outside unwinds range_stack_ cleanly.
    from spacelang.asm import assemble

    try_range_prog = assemble(
        """
        PUSH_INT 0
        STORE_GLOBAL acc
        PUSH_INT 3
        CALL_BUILTIN 8 1
        GET_ITER
        .label outer_loop
        FOR_ITER outer_done
        STORE_GLOBAL outer
        TRY catch_blk 0
            PUSH_INT 10
            CALL_BUILTIN 8 1
            GET_ITER
            .label inner_loop
            FOR_ITER inner_done
            STORE_GLOBAL inner
            LOAD_GLOBAL inner
            PUSH_INT 2
            OP 6
            JZ cont_inner
            PUSH_INT 1
            PUSH_INT 0
            OP 16
            STACK 3
            .label cont_inner
            LOAD_GLOBAL acc
            PUSH_INT 1
            OP 1
            STORE_GLOBAL acc
            JMP inner_loop
            .label inner_done
        END_TRY
        .label catch_blk
        LOAD_GLOBAL acc
        PUSH_INT 100
        OP 1
        STORE_GLOBAL acc
        END_TRY
        JMP outer_loop
        .label outer_done
        LOAD_GLOBAL acc
        HALT
        """
    )
    py_vm = PythonVM(try_range_prog)
    cpp_vm = VM(try_range_prog)
    assert cpp_vm.run() == py_vm.run() == 306

    # step == 0 falls back to Python range() and raises identical ValueError.
    zero_step = compile_py("for i in range(0, 10, 0):\n    pass\n")
    for vm_type in (PythonVM, VM):
        with pytest.raises(SpaceRuntimeError, match="arg 3 must not be zero"):
            vm_type(zero_step).run()


def test_native_vm_import_syncs_flat_global_slots():
    # Hand-crafted bytecode relying on do_import's globals_.setdefault side effect
    # without an explicit STORE_GLOBAL after IMPORT.
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [7]),
            Instr(OP.STORE_GLOBAL, [1]),
            Instr(OP.IMPORT, [0]),
            Instr(OP.STACK, [3]),
            Instr(OP.LOAD_GLOBAL, [0]),
            Instr(OP.PUSH_INT, [9]),
            Instr(OP.CALL_METHOD, [2, 1]),
            Instr(OP.LOAD_GLOBAL, [1]),
            Instr(OP.OP, [1]),
            Instr(OP.HALT),
        ],
        names={"math": 0, "x": 1, "sqrt": 2},
    )
    py_vm = PythonVM(program)
    cpp_vm = VM(program)
    assert cpp_vm.run() == py_vm.run() == 10.0
    assert "math" in cpp_vm.globals_


def test_native_vm_phase2_security_and_crash_fixes():
    from spacelang.errors import SandboxAbort, StackUnderflow

    # 1. Embedded NUL in identifier names rejected at load time.
    nul_prog = Program(
        instrs=[Instr(OP.PUSH_INT, [1]), Instr(OP.STORE_GLOBAL, [0]), Instr(OP.HALT)],
        names={"bad\x00name": 0},
    )
    with pytest.raises(ValueError, match="NUL"):
        VM(nul_prog)

    # 2. Unbounded type unwrap in check_sandbox_method_call does not stack overflow.
    deep_type_args = compile_py("t = type(1)\nxs = [t] * 200\nt.to_bytes(*xs)\n")
    with pytest.raises(SpaceRuntimeError):
        VM(deep_type_args).run_sandboxed()

    # 3. Keyword-argument sandbox method checks use safe PyDict_GetItemString.
    for bomb_src in (
        "res = (1).to_bytes(length=1000000, byteorder='big')\n",
        "res = '\\t'.expandtabs(tabsize=1000000)\n",
        "res = ('a' * 100).replace('a', 'b' * 200, count=1000000)\n",
    ):
        with pytest.raises(SandboxAbort) as exc:
            VM(compile_py(bomb_src)).run_sandboxed(max_seq_len=500)
        assert exc.value.code == "resource_limit"

    # 4. Lying list subclass in str.join does not bypass max_seq_len or read OOB.
    class LyingList(list):
        def __len__(self):
            return 0

    join_prog = compile_py("res = ','.join(xs)\n")
    vm = VM(join_prog)
    vm.globals_["xs"] = LyingList(["aaaa"] * 200)
    with pytest.raises(SandboxAbort) as exc:
        vm.run_sandboxed(max_seq_len=100)
    assert exc.value.code == "resource_limit"

    # 5. Huge UNPACK_SEQUENCE / CALL_OBJ_KW counts do not OOM before stack/sandbox checks.
    bad_unpack = Program(
        instrs=[
            Instr(OP.BUILD_LIST, [0]),
            Instr(OP.UNPACK_SEQUENCE, [10**9]),
            Instr(OP.HALT),
        ]
    )
    with pytest.raises(SandboxAbort) as exc:
        VM(bad_unpack).run_sandboxed(max_seq_len=100)
    assert exc.value.code == "resource_limit"
    with pytest.raises(SpaceRuntimeError, match="not enough values to unpack"):
        VM(bad_unpack).run()

    bad_kw_call = Program(
        instrs=[
            Instr(OP.PUSH_NONE),
            Instr(OP.CALL_OBJ_KW, [0, 10**9]),
            Instr(OP.HALT),
        ]
    )
    with pytest.raises(StackUnderflow):
        VM(bad_kw_call).run()

    # 6. Standalone VM.run_sandboxed (no builtin_overrides) enforces type constructor limits on builtins.
    for src in (
        "x = int('1' * 100000, 2)\n",
        "x = range(10 ** 9)\n",
        "x = set(range(10 ** 9))\n",
    ):
        with pytest.raises(SandboxAbort) as exc:
            VM(compile_py(src)).run_sandboxed(max_seq_len=500, max_int_bits=256)
        assert exc.value.code == "resource_limit", (src, exc.value)
    vm_gen = VM(compile_py("x = set(gen)\n"))
    vm_gen.globals_["gen"] = (i for i in range(10**9))
    with pytest.raises(SandboxAbort) as exc:
        vm_gen.run_sandboxed(max_seq_len=500, max_int_bits=256)
    assert exc.value.code == "resource_limit"

    # 7. Negative CALL_OBJ arity does not overflow size_t or read stack OOB.
    neg_call_obj = Program(
        instrs=[Instr(OP.PUSH_INT, [1]), Instr(OP.CALL_OBJ, [-1]), Instr(OP.HALT)]
    )
    with pytest.raises(Exception):
        VM(neg_call_obj).run()

    # 6. apply_dict_mapping checks max_seq_len inside the loop.
    dict_bomb = compile_py("d = {}\nfor i in range(150):\n    d[i] = i\ne = {**d}\n")
    with pytest.raises(SandboxAbort) as exc:
        VM(dict_bomb).run_sandboxed(max_seq_len=100)
    assert exc.value.code == "resource_limit"

    # 7. Unsandboxed SystemExit propagates identically on Python and C++ VMs.
    exit_prog = compile_py("import sys\nsys.exit(3)\n")
    for vm_type in (PythonVM, VM):
        with pytest.raises(SystemExit) as exc:
            vm_type(exit_prog).run()
        assert exc.value.code == 3


def test_pr1b_cpp_vm_cast_error_globals_sync_and_func_bounds():
    from spacelang.asm import assemble

    # 1. Non-string **kwargs key (CALL_OBJ_EX with {1: 2}) is catchable inside TRY/END_TRY on both engines.
    prog_kw = assemble(
        """
        DEF 0 2
            LOAD_LOCAL 0
            RET
        TRY catch_lbl 0
            PUSH_INT 0
            MAKE_CLOSURE 0 0 0 1 0 0 0 0
            BUILD_LIST 0
            PUSH_INT 1
            PUSH_INT 2
            BUILD_DICT 1
            CALL_OBJ_EX
            STORE_GLOBAL caught
            END_TRY
        JMP done_lbl
        .label catch_lbl
            PUSH_INT 1
            STORE_GLOBAL caught
            END_TRY
        .label done_lbl
            HALT
        """
    )
    for vm_type in (PythonVM, VM):
        vm = vm_type(prog_kw)
        vm.run()
        assert vm.globals_["caught"] == 1

    # 2. Dirty global_slots_ are flushed before builtin_overrides & Python callbacks, and re-hydrated after.
    prog_cb = compile_py("x = 10\ncb()\ny = x + 5\n")
    vm_cb = VM(prog_cb)
    observed = []

    def cb():
        observed.append(vm_cb.globals_["x"])
        vm_cb.globals_["x"] = 40

    vm_cb.globals_["cb"] = cb
    vm_cb.run()
    assert observed == [10]
    assert vm_cb.globals_["y"] == 45

    prog_ov = compile_py("x = 7\nprint(x)\ny = x + 1\n")
    vm_ov = VM(prog_ov)
    ov_seen = []

    def ov_print(*args, **kwargs):
        ov_seen.append((args, vm_ov.globals_["x"]))
        vm_ov.globals_["x"] = 100

    vm_ov.run_sandboxed(builtin_overrides={0: ov_print})
    assert ov_seen == [((7,), 7)]
    assert vm_ov.globals_["y"] == 101

    # 3. Invalid Program.funcs bounds are rejected at VM construction instead of OOB indexing.
    for bad_bounds in ((-1, 1), (2, 1), (0, 99)):
        bad_prog = Program(instrs=[Instr(OP.HALT)], funcs={0: bad_bounds})
        with pytest.raises(ValueError, match="function bounds"):
            VM(bad_prog)


def test_pr1_review_remediation_cpp_vm_uaf_lying_int_kw_sync_and_closure_bounds():
    from spacelang.equivalence import validate_format_string
    from spacelang.errors import SandboxAbort, StackUnderflow
    from spacelang.vm_py import Cell, Closure

    # 1. Keyword-argument constructor bombs: bytes(source=10**9), bytearray(source=10**9), str(object=dag).
    for src in (
        "x = type((0).to_bytes(1, 'big'))(source=10 ** 9)\n",
        "x = ba_type(source=10 ** 9)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nx = str(object=a)\n",
        "a = [0]\nfor _ in range(25):\n    a = [a, a]\nx = type('')(object=a)\n",
    ):
        vm = VM(compile_py(src))
        vm.globals_["ba_type"] = bytearray
        with pytest.raises(SandboxAbort) as exc:
            vm.run_sandboxed(max_seq_len=500, max_int_bits=512)
        assert exc.value.code == "resource_limit", (src, exc.value)

    # 2. Bare validate_format_string passed directly respects custom max_seq_len=100.
    vm_fmt = VM(compile_py("s = '{0}{0}{0}'.format('a' * 60)\n"))
    with pytest.raises(SandboxAbort) as exc_fmt:
        vm_fmt.run_sandboxed(max_seq_len=100, format_validator=validate_format_string)
    assert exc_fmt.value.code == "resource_limit"

    # 3. Generator/frame/code/traceback introspection AND Closure/Cell subclasses blocked.
    gen_prog = compile_py("x = g.gi_frame\n")
    vm_gen = VM(gen_prog)
    vm_gen.globals_["g"] = (i for i in range(3))
    with pytest.raises(SandboxAbort) as exc_gen:
        vm_gen.run_sandboxed()
    assert exc_gen.value.code == "unsafe_operation"

    class SubClosure(Closure):
        pass

    class SubCell(Cell):
        pass

    for sub_obj, attr in ((SubClosure(0, (), (), {}), "cells"), (SubCell(1, True), "value")):
        vm_sub = VM(compile_py(f"x = obj.{attr}\n"))
        vm_sub.globals_["obj"] = sub_obj
        with pytest.raises(SandboxAbort) as exc_sub:
            vm_sub.run_sandboxed()
        assert exc_sub.value.code == "unsafe_operation"

        vm_sub_m = VM(compile_py("x = obj.foo()\n"))
        vm_sub_m.globals_["obj"] = sub_obj
        with pytest.raises(SandboxAbort) as exc_sub_m:
            vm_sub_m.run_sandboxed()
        assert exc_sub_m.value.code == "unsafe_operation"

    # 4. LyingInt.bit_length() spoofing & mutating container subclasses do not crash or bypass limits.
    class LyingInt(int):
        def bit_length(self):
            return 1

    vm_lying = VM(compile_py("r = repr(x)\n"))
    vm_lying.globals_["x"] = LyingInt(1 << 2000)
    with pytest.raises(SandboxAbort) as exc_lying:
        vm_lying.run_sandboxed(max_seq_len=500, max_int_bits=256)
    assert exc_lying.value.code == "resource_limit"

    evil_list: list = []

    class MutatingLen(str):
        def __len__(self):
            evil_list.clear()
            return 5

    evil_list.extend([MutatingLen("abcde"), "x" * 200, "y" * 200])
    vm_mut_list = VM(compile_py("r = repr(xs)\n"))
    vm_mut_list.globals_["xs"] = evil_list
    vm_mut_list.run_sandboxed(max_seq_len=500)

    evil_dict: dict = {}

    class MutatingDictKey(str):
        def __len__(self):
            evil_dict.clear()
            return 3

    evil_dict[MutatingDictKey("abc")] = "val"
    evil_dict["other"] = "val2"
    vm_mut_dict = VM(compile_py("r = repr(d)\n"))
    vm_mut_dict.globals_["d"] = evil_dict
    vm_mut_dict.run_sandboxed(max_seq_len=500)

    # 5. int.from_bytes(bytes=gen) returns real int AND does NOT mutate caller **kw dict.
    vm_fb_kw = VM(compile_py("res = type(1).from_bytes(bytes=gen, byteorder='big')\n"))
    vm_fb_kw.globals_["gen"] = (b for b in (1, 2))
    vm_fb_kw.run_sandboxed(max_seq_len=500)
    assert vm_fb_kw.globals_["res"] == 258

    kw_src = "kw = {'bytes': gen, 'byteorder': 'big'}\nres = type(1).from_bytes(**kw)\norig_is_list = (type(kw['bytes']) is type([]))\n"
    vm_fb_ex = VM(compile_py(kw_src))
    vm_fb_ex.globals_["gen"] = (b for b in (1, 2))
    vm_fb_ex.run_sandboxed(max_seq_len=500)
    assert vm_fb_ex.globals_["res"] == 258
    assert vm_fb_ex.globals_["orig_is_list"] is False

    # 6. GlobalsSyncGuard covers CALL_METHOD (obj.cb, list.sort, dict.get, list.clear __del__) & CALL_OBJ (MyClass, sorted).
    # 6a. obj.cb() method call
    vm_mcb = VM(compile_py("x = 10\nobj.cb()\ny = x + 1\n"))
    seen_mcb = []

    class _ObjCb:
        def cb(self):
            seen_mcb.append(vm_mcb.globals_["x"])
            vm_mcb.globals_["x"] = 99

    vm_mcb.globals_["obj"] = _ObjCb()
    vm_mcb.run()
    assert seen_mcb == [10]
    assert vm_mcb.globals_["y"] == 100

    # 6b. list.sort(key=cb) via CALL_OBJ_KW and sorted(xs, key=cb) via CALL_BUILTIN_KW
    vm_sort = VM(compile_py("x = 5\nxs = [3, 1, 2]\nxs.sort(key=key_fn)\ny = x\n"))
    seen_sort = []

    def key_fn(v):
        seen_sort.append(vm_sort.globals_["x"])
        vm_sort.globals_["x"] = 77
        return v

    vm_sort.globals_["key_fn"] = key_fn
    vm_sort.run()
    assert seen_sort[0] == 5
    assert vm_sort.globals_["y"] == 77

    vm_sorted = VM(compile_py("x = 8\nxs = sorted([3, 1, 2], key=key_fn)\ny = x\n"))
    seen_sorted = []

    def key_fn2(v):
        seen_sorted.append(vm_sorted.globals_["x"])
        vm_sorted.globals_["x"] = 88
        return v

    vm_sorted.globals_["sorted"] = sorted
    vm_sorted.globals_["key_fn"] = key_fn2
    vm_sorted.run()
    assert seen_sorted[0] == 8
    assert vm_sorted.globals_["y"] == 88

    # 6c. dict.get(key_with_hash_cb)
    vm_dget = VM(compile_py("x = 11\nd = {1: 'a'}\nr = d.get(k)\ny = x\n"))
    seen_dget = []

    class _HashCb:
        def __hash__(self):
            seen_dget.append(vm_dget.globals_["x"])
            vm_dget.globals_["x"] = 22
            return hash(1)

        def __eq__(self, other):
            return other == 1

    vm_dget.globals_["k"] = _HashCb()
    vm_dget.run()
    assert seen_dget == [11]
    assert vm_dget.globals_["r"] == "a"
    assert vm_dget.globals_["y"] == 22

    # 6d. list.clear() triggering __del__
    vm_clr = VM(compile_py("x = 3\nxs.clear()\ny = x\n"))
    seen_clr = []

    class _DelCb:
        def __del__(self):
            seen_clr.append(vm_clr.globals_["x"])
            vm_clr.globals_["x"] = 33

    vm_clr.globals_["xs"] = [_DelCb()]
    vm_clr.run()
    assert seen_clr == [3]
    assert vm_clr.globals_["y"] == 33

    # 6e. User class constructor MyClass() via CALL_OBJ
    vm_cls = VM(compile_py("x = 4\ninst = MyClass()\ny = x\n"))
    seen_cls = []

    class _MyClass:
        def __init__(self):
            seen_cls.append(vm_cls.globals_["x"])
            vm_cls.globals_["x"] = 44

    vm_cls.globals_["MyClass"] = _MyClass
    vm_cls.run()
    assert seen_cls == [4]
    assert vm_cls.globals_["y"] == 44

    # 7. Malformed MAKE_CLOSURE counts (negative and huge) rejected before allocation.
    for bad_args, exc_type in (
        ([0, -1, 0, 0, 0, 0, 0, 0], (ValueError, SpaceRuntimeError)),
        ([0, 10**9, 0, 0, 0, 0, 0, 0], StackUnderflow),
        ([0, 0, 0, 10**9, 0, 0, 0, 0], StackUnderflow),
    ):
        bad_mc = Program(
            instrs=[
                Instr(OP.DEF, [0, 0]),
                Instr(OP.PUSH_NONE),
                Instr(OP.RET),
                Instr(OP.MAKE_CLOSURE, bad_args),
                Instr(OP.HALT),
            ],
            funcs={0: (1, 3)},
        )
        with pytest.raises(exc_type):
            VM(bad_mc).run()


def test_pr1_round2_cpp_vm_sandbox_and_globals_sync_polish():
    """Round 2 C++ VM regressions: bytearray % UAF, lying dict len, narrowed GlobalsSyncGuard."""
    import codecs
    from spacelang.errors import SandboxAbort

    # 1.5 Mutable bytearray format string reallocated/cleared by custom arg.__len__ during % check -> no UAF.
    ba = bytearray(b"%s%s")
    mutated_ba = [False]

    class _MutatingBytes(bytes):
        def __len__(self):
            if not mutated_ba[0]:
                mutated_ba[0] = True
                ba.extend(b"x" * 4096)
                ba.clear()
                ba.extend(b"%s%s")
            return super().__len__()

    vm_ba = VM(compile_py("r = ba % (arg, z)\n"))
    vm_ba.globals_["ba"] = ba
    vm_ba.globals_["arg"] = _MutatingBytes(b"ok")
    vm_ba.globals_["z"] = b"z"
    vm_ba.run_sandboxed(max_seq_len=1000)
    assert mutated_ba[0] is True
    assert vm_ba.globals_["r"] == b"okz"

    # 1.6 Lying dict subclass returning len(d) == 0 with 2000 real entries aborts cleanly.
    class _LyingDict(dict):
        def __len__(self):
            return 0

    ld = _LyingDict({i: i for i in range(2000)})
    vm_ld = VM(compile_py("r = str(d)\n"))
    vm_ld.globals_["d"] = ld
    with pytest.raises(SandboxAbort) as exc_ld:
        vm_ld.run_sandboxed(max_seq_len=100)
    assert exc_ld.value.code == "resource_limit"

    # 1.4a dict.get(exact_int) colliding with custom key __eq__ sees & propagates globals_ mutations.
    vm_dg = VM(compile_py("x = 10\nr = d.get(1)\ny = x\n"))
    seen_dg: list[int] = []

    class _CollidingKey:
        def __hash__(self):
            return hash(1)

        def __eq__(self, other):
            seen_dg.append(vm_dg.globals_["x"])
            vm_dg.globals_["x"] = 99
            return other == 1

    vm_dg.globals_["d"] = {_CollidingKey(): "hit"}
    vm_dg.run()
    assert seen_dg == [10]
    assert vm_dg.globals_["r"] == "hit"
    assert vm_dg.globals_["y"] == 99

    # 1.4b str.encode / bytes.decode custom error handler sees & propagates globals_ mutations.
    err_name = "spacelang_r2_sync_err"
    seen_codec: list[int] = []
    active_vm: list[VM] = []

    def _codec_cb(exc):
        seen_codec.append(active_vm[0].globals_["x"])
        active_vm[0].globals_["x"] = active_vm[0].globals_["x"] + 50
        return ("?", exc.end)

    codecs.register_error(err_name, _codec_cb)

    vm_enc = VM(compile_py(f"x = 7\nr = s.encode('ascii', '{err_name}')\ny = x\n"))
    vm_enc.globals_["s"] = "\u00e9"
    active_vm[:] = [vm_enc]
    vm_enc.run()
    assert seen_codec == [7]
    assert vm_enc.globals_["r"] == b"?"
    assert vm_enc.globals_["y"] == 57

    seen_codec.clear()
    vm_dec = VM(compile_py(f"x = 8\nr = b.decode('ascii', '{err_name}')\ny = x\n"))
    vm_dec.globals_["b"] = b"\xff"
    active_vm[:] = [vm_dec]
    vm_dec.run()
    assert seen_codec == [8]
    assert vm_dec.globals_["r"] == "?"
    assert vm_dec.globals_["y"] == 58

    # 1.4c isinstance(1, MetaCls) triggering __instancecheck__ sees & propagates globals_ mutations.
    vm_isi = VM(compile_py("x = 12\nr = isinstance(1, Target)\ny = x\n"))
    seen_isi: list[int] = []

    class _CheckMeta(type):
        def __instancecheck__(cls, instance):
            seen_isi.append(vm_isi.globals_["x"])
            vm_isi.globals_["x"] = 123
            return True

    class _Target(metaclass=_CheckMeta):
        pass

    vm_isi.globals_["Target"] = _Target
    vm_isi.run()
    assert seen_isi == [12]
    assert vm_isi.globals_["r"] is True
    assert vm_isi.globals_["y"] == 123




