import pytest

from spacelang import Instr, OP, Program, assemble, disasm
from spacelang.errors import ParseError


def test_assemble_labels_and_jumps():
    program = assemble(
        """
        .label start
        PUSH_INT 1
        JMP end
        .label end
        HALT
        """
    )
    assert program.labels["start"] == 0
    assert program.labels["end"] == 2
    assert program.instrs[1].op == OP.JMP
    assert program.instrs[1].args == [2]


def test_disasm_roundtrip_for_mnemonics():
    program = assemble(
        """
        .label loop
        PUSH_INT 2
        LOAD_GLOBAL sqrt
        CALL 1 1
        HALT
        """
    )
    text = disasm(program)
    assert ".label loop" in text
    assert "PUSH_INT 2" in text
    assert "HALT" in text
    assert "; line=" not in text and "spaces=" not in text


def test_disassembly_preserves_source_lines_spaces_names_and_labels():
    program = Program(
        instrs=[
            Instr(OP.PUSH_INT, [-1], line=7),
            Instr(OP.STORE_GLOBAL, [4], line=8),
            Instr(OP.JMP, [3], line=9),
            Instr(OP.HALT, line=10),
        ],
        names={"result": 4},
        labels={"start": 0},
    )

    clean = disasm(program)
    assert "; line=" not in clean and "spaces=" not in clean
    restored_clean = assemble(clean)
    assert restored_clean.names == program.names
    assert restored_clean.labels == program.labels
    assert [(int(instr.op), list(instr.args)) for instr in restored_clean.instrs] == [
        (int(instr.op), list(instr.args)) for instr in program.instrs
    ]

    listing = disasm(program, annotate=True)
    restored = assemble(listing)
    assert restored.names == program.names
    assert restored.labels == program.labels
    assert [(instr.op, instr.args, instr.line) for instr in restored.instrs] == [
        (instr.op, instr.args, instr.line) for instr in program.instrs
    ]
    assert "; line=7 spaces=1,1" in listing


def test_assemble_call_kw_operands():
    program = assemble("CALL_KW 0 2 1\n")
    assert program.instrs[0].args == [0, 2, 1]


def test_assemble_and_disassemble_iterator_branch():
    program = assemble(
        """
        PUSH_STR "ab"
        GET_ITER
        .label loop
        FOR_ITER done
        STACK 3
        JMP loop
        .label done
        HALT
        """
    )
    assert (program.instrs[2].op, program.instrs[2].args) == (OP.FOR_ITER, [5])
    restored = assemble(disasm(program))
    assert [(instr.op, instr.args) for instr in restored.instrs] == [
        (instr.op, instr.args) for instr in program.instrs
    ]


def test_assemble_and_disassemble_assignment_opcodes():
    program = assemble(
        """
        STORE_ATTR value
        STORE_INDEX
        UNPACK_SEQUENCE 2
        PUSH_NONE
        HALT
        """
    )
    assert [(instr.op, instr.args) for instr in assemble(disasm(program)).instrs] == [
        (instr.op, instr.args) for instr in program.instrs
    ]


def test_assemble_and_disassemble_closure_opcodes():
    program = assemble(
        """
        MAKE_CLOSURE 10000 2 3
        MAKE_CLOSURE_SIG 10000 2 3 1
        MAKE_CLOSURE_KWONLY 10000 2 2 1 1 1
        MAKE_CLOSURE_ARGS 10000 2 2 1 1 1 1 1
        BUILD_DICT 2
        CALL_OBJ_KW 2 1
        CALL_OBJ_EX
        CALL_BUILTIN_EX 2
        LIST_EXTEND
        DICT_MERGE
        MAKE_CLOSURE_POSONLY 10000 2 1 2 1 1 1 1 1
        CELLIFY 3
        LOAD_CELL_REF 4
        LOAD_DEREF 5
        HALT
        """
    )
    assert [(instr.op, instr.args) for instr in assemble(disasm(program)).instrs] == [
        (instr.op, instr.args) for instr in program.instrs
    ]


def test_assembler_supports_quoted_strings_inline_comments_and_name_declarations():
    program = assemble(
        """
        .name greeting=9
        PUSH_STR "hello world" ; preserve quoted spaces
        STORE_GLOBAL greeting # inline comment
        HALT
        """
    )

    assert program.names == {"greeting": 9}
    assert program.instrs[0].args == [11, *map(ord, "hello world")]
    assert program.instrs[1].args == [9]


def test_enddef_must_match_function_boundary():
    program = assemble(
        """
        DEF 10000 0
        PUSH_INT 1
        RET
        .enddef
        HALT
        """
    )
    assert len(program.instrs) == 4
    assert program.funcs == {0: (1, 3)}
    restored = assemble(disasm(program, annotate=True))
    assert restored.funcs == program.funcs
    assert [(instr.op, instr.args, instr.line) for instr in restored.instrs] == [
        (instr.op, instr.args, instr.line) for instr in program.instrs
    ]

    with pytest.raises(ParseError, match="does not match"):
        assemble("DEF 10000 0\n.enddef\nPUSH_INT 1\nHALT\n")


def test_assemble_rejects_mixing_v0_and_v1_mnemonics():
    with pytest.raises(ParseError, match="cannot mix legacy v0 and v1"):
        assemble("DEF 10000 0\nRET\nCALL_USER 0 0\nHALT\n")
    with pytest.raises(ParseError, match="cannot mix legacy v0 and v1"):
        assemble("PUSH_INT 1\nCALL 0 1\nINDEX\nHALT\n")


def test_assemble_allows_large_push_int_without_wire_roundtrip():
    program = assemble("PUSH_INT 100000\nHALT\n")
    assert program.instrs[0].args == [100000]


@pytest.mark.parametrize(
    "text",
    [
        "",
        'a"b c',
        "semi;hash#inside",
        "line1\r\nline2\tindented",
        "trailing\\",
        'mix "quotes" and \'apostrophes\' ; # ok',
        "a\x0bb\x0cc\x1cd\x85e\u2028f\u2029g",
        "\x00null\x7fdel",
    ],
)
def test_batch2_asm_disasm_roundtrip_special_strings(text):
    from spacelang.pyfront import compile_py
    from spacelang.vm_py import VM

    prog = compile_py(f"x = {text!r}\n")
    asm_text = disasm(prog)
    assert "\x0b" not in asm_text and "\x0c" not in asm_text and "\u2028" not in asm_text and "\u2029" not in asm_text
    restored = assemble(asm_text)
    vm = VM(restored)
    vm.run()
    assert vm.globals_["x"] == text


def test_batch2_asm_rejects_unterminated_string():
    with pytest.raises(ParseError, match="unterminated"):
        assemble('PUSH_STR "unterminated\nHALT\n')
    with pytest.raises(ParseError, match=r"invalid \\x escape"):
        assemble('PUSH_STR "\\xZZ"\nHALT\n')
    with pytest.raises(ParseError, match=r"invalid \\u escape"):
        assemble('PUSH_STR "\\u12"\nHALT\n')
