from spacelang.ir import Instr, OP, Program
from spacelang.encoder import encode
from spacelang.peephole import optimize
from spacelang.pyfront import compile_py
from spacelang.vm_py import VM


def test_constant_folding_runs_arithmetic_program_correctly():
    program = compile_py("print(1 + 1)")
    optimized = optimize(program, constant_pool=False)
    assert [(instr.op, instr.args) for instr in optimized.instrs] == [
        (OP.PUSH_INT, [2]),
        (OP.CALL_BUILTIN, [0, 1]),
        (OP.STACK, [3]),
        (OP.HALT, []),
    ]


def test_string_folding_preserves_runtime_output(capsys):
    program = compile_py('print("hello " + "world")')
    optimized = optimize(program, constant_pool=False)
    assert sum(instr.op == OP.PUSH_STR for instr in optimized.instrs) == 1
    VM(optimized).run()
    assert capsys.readouterr().out == "hello world\n"


def test_dead_code_after_jump_is_removed_and_target_remapped():
    program = Program(
        instrs=[
            Instr(OP.JMP, [3]),
            Instr(OP.PUSH_INT, [99]),
            Instr(OP.PUSH_INT, [98]),
            Instr(OP.PUSH_INT, [7]),
            Instr(OP.HALT),
        ]
    )
    optimized = optimize(program, constant_pool=False)
    assert [(instr.op, instr.args) for instr in optimized.instrs] == [
        (OP.JMP, [1]),
        (OP.PUSH_INT, [7]),
        (OP.HALT, []),
    ]
    assert VM(optimized).run() == 7


def test_iterator_loop_targets_survive_optimization():
    program = compile_py(
        "result = 0\n"
        "for value in [1, 2, 3]:\n"
        "    result = result + value\n"
    )
    optimized = optimize(program, constant_pool=False)
    vm = VM(optimized)
    vm.run()
    assert vm.globals_["result"] == 6


def test_constant_pool_emits_each_repeated_integer_once():
    optimized = optimize(compile_py("print(10000)\nprint(10000)"))
    assert sum(instr.op == OP.PUSH_INT and instr.args == [10000] for instr in optimized.instrs) == 1
    vm = VM(optimized)
    vm.run()
    assert vm.globals_["__const0"] == 10000


def test_constant_pool_initializes_before_control_flow_can_skip_its_first_use(capsys):
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [1]),
            Instr(OP.JNZ, [4]),
            Instr(OP.PUSH_INT, [42]),
            Instr(OP.CALL_BUILTIN, [0, 1]),
            Instr(OP.PUSH_INT, [42]),
            Instr(OP.CALL_BUILTIN, [0, 1]),
            Instr(OP.HALT),
        ],
        names={},
        funcs={},
        try_table=[],
    )
    optimized = optimize(program)

    VM(optimized).run()

    assert capsys.readouterr().out == "42\n"


def test_compress_source_factors_large_single_use_integer():
    for value in (
        1_000_000,
        1_000_000_007,
        -1_000_000_007,
        -(1 << 63),
        400_012,
        -400_012,
        3 * 5 * 65_537,
    ):
        program = Program(
            instrs=[Instr(OP.PUSH_INT, [value]), Instr(OP.HALT)],
            names={},
            funcs={},
            try_table=[],
        )
        optimized = optimize(
            program,
            constant_pool=False,
            dead_code=False,
            compress_source=True,
        )

        assert all(
            instr.op != OP.PUSH_INT or abs(instr.args[0]) <= 32767
            for instr in optimized.instrs
        )
        assert VM(optimized).run() == value
        if value == 1_000_000:
            compressed_length = len(encode(optimized))
            canonical_length = 7 + 2 * 1_000_000 + 29 + 4
            assert compressed_length * 50 < canonical_length


def test_compress_source_preserves_repeated_integer_with_large_prime_factor(capsys):
    program = compile_py("print(400012)\nprint(400012)\n")
    optimized = optimize(program, constant_pool=True, compress_source=True)
    VM(optimized).run()
    assert capsys.readouterr().out == "400012\n400012\n"


def test_constant_folding_converges_on_chained_expressions():
    program = compile_py("print(1 + 2 + 3 + 4)\n")
    optimized = optimize(program, constant_pool=False)
    assert [(instr.op, instr.args) for instr in optimized.instrs] == [
        (OP.PUSH_INT, [10]),
        (OP.CALL_BUILTIN, [0, 1]),
        (OP.STACK, [3]),
        (OP.HALT, []),
    ]


def test_constant_pool_skips_small_integers():
    optimized = optimize(compile_py("x = 0 + 1 + 0 + 1\n"))
    assert not any(name.startswith("__const") for name in optimized.names)


def test_dead_code_preserves_uncalled_toplevel_def_and_closures_but_strips_unreachable():
    # Uncalled top-level function stays live (direct entrypoints / verify_behavioral),
    # while dead instructions after return inside it are stripped.
    prog = compile_py(
        "def helper(x):\n"
        "    return x + 1\n"
        "    y = 999\n"
        "    return y\n"
        "print(42)\n"
    )
    optimized = optimize(prog, constant_pool=False)
    assert 0 in optimized.funcs
    assert not any(instr.op == OP.PUSH_INT and instr.args == [999] for instr in optimized.instrs)

    # Nested closures referenced via MAKE_CLOSURE* remain reachable and executable.
    closure_prog = compile_py(
        "def make(a):\n"
        "    def inner(b):\n"
        "        return a + b\n"
        "    return inner\n"
        "res = make(3)(4)\n"
    )
    opt_closure = optimize(closure_prog, constant_pool=False)
    vm = VM(opt_closure)
    vm.run()
    assert vm.globals_["res"] == 7

    # Unreachable OP.DEF after HALT is eliminated.
    dead_fn_prog = Program(
        instrs=[
            Instr(OP.PUSH_INT, [7]),
            Instr(OP.HALT),
            Instr(OP.DEF, [0, 0]),
            Instr(OP.PUSH_INT, [999]),
            Instr(OP.RET),
        ],
        funcs={0: (3, 5)},
    )
    opt_dead = optimize(dead_fn_prog, constant_pool=False)
    assert 0 not in opt_dead.funcs
    assert VM(opt_dead).run() == 7


def test_constant_folding_bitwise_and_shift_overflow_guards():
    # Small bitwise expressions and chained unary ~ fold cleanly.
    folded = optimize(compile_py("print(~(1 << 4), 1024 >> 3, 6 & 3, 6 | 3, 6 ^ 3)\n"), constant_pool=False)
    pushed = [instr.args[0] for instr in folded.instrs if instr.op == OP.PUSH_INT]
    assert pushed == [-17, 128, 2, 7, 5]
    assert not any(instr.op in (OP.OP, OP.UNARY_INVERT) for instr in folded.instrs)

    # Huge shift does NOT OOM the compiler and stays unfolded for runtime/sandbox handling.
    huge_shift = optimize(compile_py("x = 1 << 100000000\n"), constant_pool=False)
    assert any(instr.op == OP.OP and instr.args == [18] for instr in huge_shift.instrs)

    # Shift exceeding int64 stays unfolded so C++ VM and encoder remain valid.
    bigint_shift = optimize(compile_py("x = 1 << 100\n"), constant_pool=False)
    assert any(instr.op == OP.OP and instr.args == [18] for instr in bigint_shift.instrs)
    vm = VM(bigint_shift)
    vm.run()
    assert vm.globals_["x"] == 1 << 100
    assert encode(bigint_shift)

    # Negative shift counts are not folded so runtime ValueError is preserved.
    neg_shift = optimize(compile_py("x = 1 << -1\n"), constant_pool=False)
    assert any(instr.op == OP.OP and instr.args == [18] for instr in neg_shift.instrs)


def test_batch2_c11_c12_try_finally_def_fallthrough_and_repeated_large_ints():
    from spacelang.decoder import decode
    from spacelang.ir import build_program_tables

    # C11: TRY with catch_ip == 0 (finally-only) preserves catch_ip == 0 and post-TRY code,
    # and round-trips through encode/decode cleanly.
    try_instrs = [
        Instr(OP.PUSH_INT, [1]),
        Instr(OP.TRY, [0, 4]),      # ip=1: catch=0 (none), finally=4
        Instr(OP.PUSH_INT, [10]),
        Instr(OP.END_TRY),          # ip=3: end of body -> finally
        Instr(OP.PUSH_INT, [20]),   # ip=4: finally
        Instr(OP.END_TRY),          # ip=5: end of finally -> ip=6
        Instr(OP.OP, [1]),          # ip=6: 10 + 20 = 30
        Instr(OP.OP, [1]),          # ip=7: 1 + 30 = 31
        Instr(OP.HALT),
        # Unreachable dead TRY block after HALT should be pruned along with its try_table entry.
        Instr(OP.TRY, [12, 0]),
        Instr(OP.PUSH_INT, [99]),
        Instr(OP.END_TRY),
        Instr(OP.PUSH_INT, [88]),
        Instr(OP.END_TRY),
    ]
    funcs, try_table = build_program_tables(try_instrs)
    try_prog = Program(instrs=try_instrs, funcs=funcs, try_table=try_table)
    opt_try = optimize(try_prog, constant_pool=False)
    assert len(opt_try.try_table) == 1
    assert opt_try.instrs[1].op == OP.TRY
    assert opt_try.instrs[1].args[0] == 0
    assert VM(opt_try).run() == 31
    assert VM(decode(encode(opt_try))).run() == 31

    # R13: Exercise C11 with constant_pool=True so IP 0 actually shifts by prepended initializers.
    try_shift_instrs = [
        Instr(OP.PUSH_INT, [77]),
        Instr(OP.TRY, [0, 4]),      # ip=1: catch=0 (none), finally=4
        Instr(OP.PUSH_INT, [77]),   # repeated int > 5 triggers constant_pool shifting ip 0 -> 2
        Instr(OP.END_TRY),
        Instr(OP.PUSH_INT, [20]),   # ip=4: finally
        Instr(OP.END_TRY),
        Instr(OP.OP, [1]),          # 77 + 20 = 97
        Instr(OP.OP, [1]),          # 77 + 97 = 174
        Instr(OP.HALT),
    ]
    shift_funcs, shift_tries = build_program_tables(try_shift_instrs)
    opt_shift = optimize(
        Program(instrs=try_shift_instrs, funcs=shift_funcs, try_table=shift_tries),
        constant_pool=True,
    )
    try_ops = [ins for ins in opt_shift.instrs if ins.op == OP.TRY]
    assert len(try_ops) == 1 and try_ops[0].args[0] == 0
    assert opt_shift.try_table[0][0] > 1 and opt_shift.try_table[0][2] == 0
    assert VM(opt_shift).run() == 174
    assert VM(decode(encode(opt_shift, include_names=True))).run() == 174

    # C12: CALL_USER before DEF fallthrough must NOT drop code after DEF's body.
    def_fallthrough = Program(
        instrs=[
            Instr(OP.CALL_USER, [0, 0]),
            Instr(OP.DEF, [0, 0]),
            Instr(OP.PUSH_INT, [40]),
            Instr(OP.RET),
            Instr(OP.PUSH_INT, [2]),
            Instr(OP.OP, [1]),
            Instr(OP.HALT),
        ],
        funcs={0: (2, 4)},
    )
    opt_fall = optimize(def_fallthrough, constant_pool=False)
    assert VM(opt_fall).run() == 42

    # Repeated integers > 32767 with constant_pool=False must still be compressed by compress_source=True.
    repeated_big = compile_py("a = 100000\nb = 100000\nresult = a + b\n")
    opt_big = optimize(repeated_big, constant_pool=False, compress_source=True)
    sp = encode(opt_big, include_names=True)
    vm = VM(decode(sp))
    vm.run()
    assert vm.globals_["result"] == 200000


def test_peephole_does_not_fold_inplace_binops():
    from spacelang.ir import BinOp

    for inplace_op in (BinOp.IADD, BinOp.ISUB, BinOp.IMUL, BinOp.ILSHIFT, BinOp.IOR, BinOp.IXOR):
        prog = Program(
            instrs=[
                Instr(OP.PUSH_INT, [2]),
                Instr(OP.PUSH_INT, [3]),
                Instr(OP.OP, [int(inplace_op)]),
                Instr(OP.HALT),
            ]
        )
        opt = optimize(prog, fold=True, constant_pool=False, dead_code=True)
        assert any(ins.op == OP.OP and ins.args == [int(inplace_op)] for ins in opt.instrs)
        assert VM(opt).run() == VM(prog).run()

    str_iadd = Program(
        instrs=[
            Instr(OP.PUSH_STR, [1, ord("a")]),
            Instr(OP.PUSH_STR, [1, ord("b")]),
            Instr(OP.OP, [int(BinOp.IADD)]),
            Instr(OP.HALT),
        ]
    )
    opt_str = optimize(str_iadd, fold=True, constant_pool=False, dead_code=True)
    assert any(ins.op == OP.OP and ins.args == [int(BinOp.IADD)] for ins in opt_str.instrs)
    assert VM(opt_str).run() == "ab"

