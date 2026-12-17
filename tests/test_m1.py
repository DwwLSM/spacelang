import pytest

from spacelang import (
    Instr,
    OP,
    Program,
    SpaceError,
    TypeError as SpaceTypeError,
    compile_py,
    decode,
    encode,
    pack_bytes,
    parse,
    quine,
    tokenize,
)
from spacelang.errors import EncodingError, LexError, ParseError
from spacelang.ir import (
    CLOSURE_FLAG_KWARGS,
    CLOSURE_FLAG_LEGACY,
    CLOSURE_FLAG_VARARGS,
    NAME_TABLE_MARKER,
    OPCODE_SPECS,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
)
from spacelang.names import NameTable


def test_tokenize_basic_and_crlf():
    assert tokenize("   \n  \n\n") == [(3, 1), (2, 2), (0, 3)]
    assert tokenize("\r\n  \n") == [(0, 1), (2, 2)]


def test_tokenize_invalid_character():
    with pytest.raises(LexError):
        tokenize(" \tx\n")


def test_parser_preserves_instruction_lines_and_reports_them_on_errors():
    program = parse(
        [
            (SP_MAGIC_PREFIX, 1),
            (SP_FORMAT_VERSION, 2),
            (OP.PUSH_INT, 4),
            (2, 5),
            (OP.NOP, 6),
            (OP.HALT, 7),
        ]
    )
    assert [instr.line for instr in program.instrs] == [4, 6, 7]

    with pytest.raises(ParseError) as error:
        parse([(SP_MAGIC_PREFIX, 1), (SP_FORMAT_VERSION, 2), (OP.PUSH_INT, 8)])
    assert error.value.line == 8


def test_parse_simple_v0_program():
    # Raw legacy v0 stream without magic header: 7=PUSH_INT, 4->2, 5=OP, 3=MUL
    program = parse([7, 4, 5, 3])
    assert len(program.instrs) == 2
    assert program.instrs[0].op == OP.PUSH_INT
    assert program.instrs[0].args == [2]
    assert program.instrs[1].op == OP.OP
    assert program.instrs[1].args == [3]


def test_parse_and_encode_roundtrip():
    # Legacy v0 stream lifts CALL 2 1 -> CALL_BUILTIN 2 1
    source = [7, 10, 1, 2, 1]
    program = parse(source)
    encoded = encode(program)
    reparsed = parse(tokenize(encoded))
    assert [(instr.op, instr.args) for instr in program.instrs] == [
        (OP.PUSH_INT, [5]),
        (OP.CALL_BUILTIN, [2, 1]),
    ]
    assert [(instr.op, instr.args) for instr in reparsed.instrs] == [
        (OP.PUSH_INT, [5]),
        (OP.CALL_BUILTIN, [2, 1]),
        (OP.HALT, []),
    ]


def test_decode_accepts_canonical_source():
    program = decode(encode(parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.PUSH_INT, 2, OP.HALT])))
    assert [(instr.op, instr.args) for instr in program.instrs] == [
        (OP.PUSH_INT, [1]),
        (OP.HALT, []),
    ]


def test_call_builtin_kw_roundtrip_has_three_operands():
    program = parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.CALL_BUILTIN_KW, 0, 2, 1])
    assert program.instrs[0].args == [0, 2, 1]
    reparsed = parse(tokenize(encode(program)))
    assert reparsed.instrs[0].op == OP.CALL_BUILTIN_KW
    assert reparsed.instrs[0].args == [0, 2, 1]


def test_iterator_and_closure_opcodes_roundtrip():
    program = Program(
        instrs=[
            Instr(OP.GET_ITER),
            Instr(OP.FOR_ITER, [2]),
            Instr(OP.UNPACK_SEQUENCE, [2]),
            Instr(OP.PUSH_NONE),
            Instr(OP.STORE_ATTR, [0]),
            Instr(OP.STORE_INDEX),
            Instr(OP.MAKE_CLOSURE, [0, 2, 0, 3, 0, 0, 0, CLOSURE_FLAG_LEGACY]),
            Instr(OP.MAKE_CLOSURE, [0, 2, 0, 3, 0, 1, 0, 0]),
            Instr(OP.MAKE_CLOSURE, [0, 2, 0, 2, 1, 1, 1, 0]),
            Instr(
                OP.MAKE_CLOSURE,
                [0, 2, 0, 2, 1, 1, 1, CLOSURE_FLAG_VARARGS | CLOSURE_FLAG_KWARGS],
            ),
            Instr(OP.BUILD_DICT, [2]),
            Instr(OP.CALL_OBJ_KW, [2, 1]),
            Instr(OP.CALL_OBJ_EX),
            Instr(OP.CALL_BUILTIN_EX, [2]),
            Instr(OP.LIST_EXTEND),
            Instr(OP.DICT_MERGE),
            Instr(OP.BUILD_SET, [3]),
            Instr(OP.BUILD_SLICE),
            Instr(
                OP.MAKE_CLOSURE,
                [0, 2, 1, 2, 1, 1, 1, CLOSURE_FLAG_VARARGS | CLOSURE_FLAG_KWARGS],
            ),
            Instr(OP.CELLIFY, [3]),
            Instr(OP.LOAD_CELL_REF, [4]),
            Instr(OP.LOAD_DEREF, [5]),
            Instr(OP.HALT),
        ]
    )
    expected = [(instr.op, instr.args) for instr in program.instrs]
    reparsed = parse(tokenize(encode(program)))
    assert [(instr.op, instr.args) for instr in reparsed.instrs] == expected


def test_parser_matches_try_catch_finally_end_markers():
    # v1 TRY uses zigzag relative offsets: ip=0, catch=3 (+3 -> 6), finally=5 (+5 -> 10)
    program = parse(
        [
            SP_MAGIC_PREFIX,
            SP_FORMAT_VERSION,
            OP.TRY,
            6,
            10,
            OP.NOP,
            OP.END_TRY,
            OP.NOP,
            OP.END_TRY,
            OP.NOP,
            OP.END_TRY,
            OP.HALT,
        ]
    )
    assert program.try_table == [(0, 7, 3, 5)]

    # Legacy v0 bare DEF inserts implicit PUSH_INT 0; RET and compacts func_id 10000 -> 0
    function = parse([17, 10000, 0, 7, 14, 29])
    assert [(instr.op, instr.args) for instr in function.instrs] == [
        (OP.DEF, [0, 0]),
        (OP.PUSH_INT, [7]),
        (OP.PUSH_INT, [0]),
        (OP.RET, []),
        (OP.HALT, []),
    ]
    assert function.funcs[0] == (1, 4)

    with pytest.raises(ParseError):
        parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.TRY, 0, 0, OP.NOP])
    with pytest.raises(ParseError):
        parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.END_TRY])

    # Nested TRY: ip=0 catch=6 (+6 -> 12), ip=2 catch=0 finally=0
    nested = parse(
        [
            SP_MAGIC_PREFIX,
            SP_FORMAT_VERSION,
            OP.TRY,
            12,
            0,
            OP.NOP,
            OP.TRY,
            0,
            0,
            OP.NOP,
            OP.END_TRY,
            OP.END_TRY,
            OP.NOP,
            OP.END_TRY,
            OP.HALT,
        ]
    )
    assert nested.try_table == [(2, 5, 0, 0), (0, 8, 6, 0)]


def test_unknown_opcode_and_missing_arg():
    with pytest.raises(ParseError):
        parse([99])
    with pytest.raises(ParseError):
        parse([7])
    with pytest.raises(ParseError, match="truncated"):
        parse([SP_MAGIC_PREFIX])
    with pytest.raises(ParseError, match="unsupported SpaceLang format version"):
        parse([SP_MAGIC_PREFIX, 3])


def test_encoder_appends_halt_and_enforces_token_limits():
    parsed = parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.PUSH_INT, 0])
    assert encode(parsed).endswith("\n" + " " * int(OP.HALT) + "\n")

    with pytest.raises(EncodingError):
        encode(Program(instrs=[Instr(OP.PUSH_INT, [32768])]))
    with pytest.raises(EncodingError):
        encode(Program(instrs=[Instr(OP.PUSH_STR, [1, 0x110000])]))
    with pytest.raises(EncodingError, match="surrogate"):
        encode(Program(instrs=[Instr(OP.PUSH_STR, [1, 0xD800])]))
    with pytest.raises(EncodingError, match="surrogate"):
        encode(Program(instrs=[Instr(OP.PUSH_STR, [1, 0xDFFF])]))
    with pytest.raises(EncodingError):
        encode(Program(instrs=[Instr(OP.OP, [1.5])]))

    with pytest.raises(EncodingError, match="TRY handler target"):
        encode(Program(instrs=[Instr(OP.NOP), Instr(OP.TRY, [1, 0]), Instr(OP.HALT)]))


def test_v2_utf8_push_str_emoji_cjk_and_v1_compat():
    from spacelang import assemble, compile_py
    from spacelang.vm_py import VM as PythonVM

    try:
        from spacelang.vm_cpp import VM as CppVM
    except ImportError:
        CppVM = None  # type: ignore[assignment]

    # 1. Astral emoji, CJK, and U+10FFFF round-trip cleanly through encode -> decode -> VMs.
    sample = "Hello 🚀😀 你好" + chr(0x10FFFF)
    prog = compile_py(f"s = {sample!r}\n")
    encoded = encode(prog, include_names=True)
    assert encoded.startswith(" " * SP_MAGIC_PREFIX + "\n" + " " * 2 + "\n")
    # CJK/emoji wire tokens are UTF-8 bytes (<= 255 spaces), dramatically smaller than raw code points.
    max_token = max(val for val, _ in tokenize(encoded))
    assert max_token <= 255
    assert len(encode(compile_py('s = "你好世界"\n'))) < 4000

    reparsed = decode(encoded)
    vms = (PythonVM, CppVM) if CppVM is not None else (PythonVM,)
    for vm_cls in vms:
        vm = vm_cls(reparsed)
        vm.run()
        assert vm.globals_["s"] == sample

    # 2. .spasm \UHHHHHHHH escape round-trips astral code points cleanly.
    asm_prog = assemble('PUSH_STR "Hi \\U0001F680\\U0010FFFF"\nHALT\n')
    asm_roundtrip = decode(encode(asm_prog))
    for vm_cls in vms:
        assert vm_cls(asm_roundtrip).run() == "Hi \U0001F680\U0010FFFF"

    # 3. C++ VM rejects code points > 0x10FFFF directly in Core IR (matching Python chr()).
    if CppVM is not None:
        with pytest.raises(ValueError):
            CppVM(Program(instrs=[Instr(OP.PUSH_STR, [1, 0x110000]), Instr(OP.HALT)]))

    # 4. v2 parser strictly rejects bytes > 255 and malformed UTF-8 sequences.
    bad_v2_payloads = (
        [256],  # byte > 255
        [0x80],  # orphan continuation byte
        [0xC3],  # truncated 2-byte sequence
        [0xE4, 0xB8],  # truncated 3-byte sequence
        [0xF0, 0x9F, 0x9A],  # truncated 4-byte sequence
        [0xC0, 0xAF],  # overlong '/'
        [0xED, 0xA0, 0x80],  # UTF-8 encoded surrogate U+D800
        [0xF4, 0x90, 0x80, 0x80],  # > U+10FFFF
    )
    for bad in bad_v2_payloads:
        with pytest.raises(ParseError):
            parse([SP_MAGIC_PREFIX, 2, OP.PUSH_STR, len(bad), *bad, OP.HALT])

    # 5. v1 [55, 1] raw code-point streams remain backward compatible.
    v1_chars = [ord(ch) for ch in "Hi 中"]
    v1_prog = parse([SP_MAGIC_PREFIX, 1, OP.PUSH_STR, len(v1_chars), *v1_chars, OP.HALT])
    for vm_cls in vms:
        assert vm_cls(v1_prog).run() == "Hi 中"


def test_import_and_ir_basics():
    assert OP.PUSH_INT == 1
    assert OP.HALT == 48
    assert OP.UNARY_INVERT == 34
    assert NAME_TABLE_MARKER == 49
    assert SP_MAGIC_PREFIX == 55
    assert SP_FORMAT_VERSION == 2
    assert NAME_TABLE_MARKER not in {int(op) for op in OP}
    assert SP_MAGIC_PREFIX not in {int(op) for op in OP}
    assert len(OP) == 49
    assert len(OPCODE_SPECS) == len(OP)


def test_error_types_have_line_and_ip():
    err = SpaceTypeError(line=3, ip=4, msg="bad")
    assert err.line == 3
    assert err.ip == 4
    assert "TypeError" in str(err)


def test_program_dataclass_fields():
    program = Program(
        instrs=[Instr(OP.PUSH_INT, [42], line=1)],
        names={"x": 1},
        labels={"start": 0},
        funcs={0: (0, 1)},
        try_table=[(0, 1, 2, 3)],
    )
    assert program.funcs[0] == (0, 1)
    assert program.try_table == [(0, 1, 2, 3)]


def test_module_exports():
    assert SpaceError is not None
    assert EncodingError is not None
    assert compile_py is not None
    assert pack_bytes is not None
    assert quine is not None


def test_name_table_roundtrip_and_interning():
    names = NameTable({"known": 4})
    assert names.intern("known") == 4
    assert names.intern("next") == 5
    assert names.lookup(5) == "next"
    assert NameTable.from_dict(names.to_dict()).to_dict() == names.to_dict()
