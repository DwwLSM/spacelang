from spacelang import OP, Program, SpaceError, TypeError, compile_py, pack_bytes, quine
from spacelang.errors import EncodingError
from spacelang.ir import (
    Instr,
    NAME_TABLE_MARKER,
    OPCODE_SPECS,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
)
from spacelang.names import NameTable


def test_import_and_ir_basics():
    assert OP.PUSH_INT == 1
    assert OP.HALT == 48
    assert OP.UNARY_INVERT == 34
    assert NAME_TABLE_MARKER == 49
    assert SP_MAGIC_PREFIX == 55
    assert SP_FORMAT_VERSION == 1
    assert NAME_TABLE_MARKER not in {int(op) for op in OP}
    assert SP_MAGIC_PREFIX not in {int(op) for op in OP}
    assert len(OP) == 49
    assert len(OPCODE_SPECS) == len(OP)


def test_error_types_have_line_and_ip():
    err = TypeError(line=3, ip=4, msg="bad")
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
