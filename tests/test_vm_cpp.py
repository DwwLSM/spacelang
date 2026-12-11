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
    from spacelang.vm_trace import TracedVM

    program = compile_py(
        "def make_adder(x):\n"
        "    def add(y):\n"
        "        return x + y\n"
        "    return add\n"
        "f = make_adder(7)\n"
        "ans = f(5)\n"
    )
    vm = TracedVM(program)
    vm.run()
    assert vm.globals_["ans"] == 12
    heap_types = {obj["type"] for step in vm.trace for obj in step["heap"].values()}
    assert "Closure" in heap_types
    assert "Cell" in heap_types

