import pytest

from spacelang import Instr, OP, Program, decode, encode, parse, tokenize
from spacelang.encoder import encode_v1
from spacelang.errors import EncodingError, LexError, ParseError
from spacelang.ir import (
    CLOSURE_FLAG_KWARGS,
    CLOSURE_FLAG_LEGACY,
    CLOSURE_FLAG_VARARGS,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
)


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
    for encoder in (encode, encode_v1):
        reparsed = parse(tokenize(encoder(program)))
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
    for encoder in (encode, encode_v1):
        reparsed = parse(tokenize(encoder(program)))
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
        parse([SP_MAGIC_PREFIX, 2])


def test_encoder_appends_halt_and_enforces_token_limits():
    parsed = parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.PUSH_INT, 0])
    assert decode(encode(parsed)).instrs[-1].op == OP.HALT
    assert encode_v1(parsed).endswith("\n" + " " * int(OP.HALT) + "\n")

    for encoder in (encode, encode_v1):
        with pytest.raises(EncodingError):
            encoder(Program(instrs=[Instr(OP.PUSH_INT, [32768])]))
        with pytest.raises(EncodingError):
            encoder(Program(instrs=[Instr(OP.PUSH_STR, [1, 65536])]))
        with pytest.raises(EncodingError):
            encoder(Program(instrs=[Instr(OP.OP, [1.5])]))

    with pytest.raises(EncodingError, match="TRY handler target"):
        encode_v1(Program(instrs=[Instr(OP.NOP), Instr(OP.TRY, [1, 0]), Instr(OP.HALT)]))
