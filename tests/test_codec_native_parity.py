from __future__ import annotations

import importlib
from pathlib import Path

import pytest

pytest.importorskip("spacelang._spacelang_cpp")

import spacelang._spacelang_cpp as native  # noqa: E402

from spacelang.errors import ParseError  # noqa: E402
from spacelang.ir import ArgKind, Instr, OP, OPCODE_SPECS, Program  # noqa: E402
from spacelang.pyfront import compile_py  # noqa: E402
from training import common as training_common  # noqa: E402

asm = importlib.import_module("spacelang.asm")
disasm = importlib.import_module("spacelang.disasm")
encoder = importlib.import_module("spacelang.encoder")
decoder = importlib.import_module("spacelang.decoder")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _program_signature(program: Program):
    return (
        [(int(instr.op), list(instr.args), instr.line) for instr in program.instrs],
        list(program.names.items()),
        list(program.labels.items()),
        list(program.funcs.items()),
        list(program.try_table),
    )


def _outcome(fn, *args, as_program: bool = False, **kwargs):
    try:
        value = fn(*args, **kwargs)
    except BaseException as exc:  # noqa: BLE001 - tests compare exact diagnostics
        return ("error", type(exc).__name__, str(exc))
    return ("ok", _program_signature(value) if as_program else value)


def _sp_text(tokens: list[int]) -> str:
    return "".join(" " * value + "\n" for value in tokens)


ASM_SAMPLES = [
    "PUSH_INT 1\nPUSH_INT 2\nOP 1\nHALT\n",
    ".name zeta=7\n.name alpha=2\nLOAD_GLOBAL zeta\nSTORE_GLOBAL alpha\nLOAD_GLOBAL beta\nHALT\n",
    ".label start\nPUSH_STR \"hello\" ; line=9 spaces=15,5,104,101,108,108,111\nJMP start\n",
    ".label first\n.label second\nPUSH_INT 1\nJMP first\nHALT\n",
    "DEF 0 1\nPUSH_INT 1\nRET\n.enddef\nHALT\n",
    "TRY catch 0\nPUSH_INT 1\nEND_TRY\n.label catch\nPUSH_INT 2\nEND_TRY\nHALT\n",
    "PUSH_INT 100000000000000000000000000000\nHALT\n",
    "PUSH_INT -100000000000000000000000000000\nHALT\n",
    ".name greet=9\nPUSH_STR \"héllo 😀\" 0x2028\nSTORE_GLOBAL greet\nHALT\n",
    "MAKE_CLOSURE 1 2 3 4 5 6 7 3\nHALT\n",
    "PUSH_STR \"\\x00\\x7f\\u2028\\U0001F680\"\nHALT\n",
    ".name café=3\nLOAD_GLOBAL café\nHALT\n",
    "\u00a0PUSH_INT\u20031\u00a0\nHALT\n",
    "",
]

PY_SOURCES = [
    "print(1 + 2 * 3)",
    "def f(x): return x * x\nprint(f(9))",
    "s = \"你好世界 😀\"\nprint(s)",
    "for i in range(4):\n    print(i)",
    "d = {\"a\": 1, \"b\": 2}\nprint(d)",
    "def g(a=1, *, b=2): return a + b\nprint(g(b=4))",
]


def test_public_codec_fast_path_invokes_native_and_honors_opt_out(monkeypatch) -> None:
    calls: list[str] = []
    orig_asm = asm._native_assemble_spasm
    orig_disasm = disasm._native_disassemble_spasm
    orig_encode = encoder._native_encode_sp
    orig_decode = decoder._native_decode_sp

    def wrapped_asm(src):
        calls.append("asm")
        return orig_asm(src)

    def wrapped_disasm(program, *, annotate=False):
        calls.append("disasm")
        return orig_disasm(program, annotate=annotate)

    def wrapped_encode(program, *, include_names=False):
        calls.append("encode")
        return orig_encode(program, include_names=include_names)

    def wrapped_decode(src):
        calls.append("decode")
        return orig_decode(src)

    monkeypatch.setattr(asm, "_native_assemble_spasm", wrapped_asm)
    monkeypatch.setattr(disasm, "_native_disassemble_spasm", wrapped_disasm)
    monkeypatch.setattr(encoder, "_native_encode_sp", wrapped_encode)
    monkeypatch.setattr(decoder, "_native_decode_sp", wrapped_decode)

    program = asm.assemble("PUSH_INT 7\nHALT\n")
    listing = disasm.disassemble(program)
    annotated = disasm.disassemble(program, annotate=True)
    sp_text = encoder.encode(program, include_names=True)
    decoded = decoder.decode(sp_text)
    assert [(int(i.op), list(i.args)) for i in decoded.instrs] == [
        (int(i.op), list(i.args)) for i in program.instrs
    ]
    assert calls == ["asm", "disasm", "disasm", "encode", "decode"]
    assert "PUSH_INT 7" in listing
    assert "; line=" not in listing
    assert "; line=" in annotated

    calls.clear()
    monkeypatch.setenv("SPACELANG_DISABLE_NATIVE", "1")
    program2 = asm.assemble("PUSH_INT 8\nHALT\n")
    disasm.disassemble(program2)
    encoder.encode(program2)
    decoder.decode(encoder._encode_python(program2))
    assert calls == []

    monkeypatch.delenv("SPACELANG_DISABLE_NATIVE", raising=False)

    def fail_fallback(*_args, **_kwargs):
        calls.append("native")
        raise native.NativeFallbackError("legacy_v0 simulated")

    monkeypatch.setattr(asm, "_native_assemble_spasm", fail_fallback)
    monkeypatch.setattr(disasm, "_native_disassemble_spasm", fail_fallback)
    monkeypatch.setattr(encoder, "_native_encode_sp", fail_fallback)
    monkeypatch.setattr(decoder, "_native_decode_sp", fail_fallback)
    fallback_program = asm.assemble("CALL 0 1\nHALT\n")
    assert fallback_program.instrs
    disasm.disassemble(fallback_program)
    disasm.disassemble(fallback_program, annotate=True)
    encoder.encode(fallback_program)
    decoder.decode(_sp_text([17, 10000, 1, 29]))
    assert calls == ["native"] * 5

    # Unexpected runtime bugs in native codecs must propagate, never be masked by fallback.
    def fail_unexpected(*_args, **_kwargs):
        raise RuntimeError("unexpected native parity regression")

    monkeypatch.setattr(asm, "_native_assemble_spasm", fail_unexpected)
    monkeypatch.setattr(disasm, "_native_disassemble_spasm", fail_unexpected)
    monkeypatch.setattr(encoder, "_native_encode_sp", fail_unexpected)
    monkeypatch.setattr(decoder, "_native_decode_sp", fail_unexpected)
    with pytest.raises(RuntimeError, match="unexpected native parity regression"):
        asm.assemble("PUSH_INT 1\nHALT\n")
    with pytest.raises(RuntimeError, match="unexpected native parity regression"):
        disasm.disassemble(fallback_program)
    with pytest.raises(RuntimeError, match="unexpected native parity regression"):
        encoder.encode(fallback_program)
    with pytest.raises(RuntimeError, match="unexpected native parity regression"):
        decoder.decode(_sp_text([55, 2, 48]))


def test_assemble_disassemble_encode_decode_corpus_parity() -> None:
    samples = list(ASM_SAMPLES)
    for source in PY_SOURCES:
        program = compile_py(source)
        samples.append(disasm._disassemble_python(program))

    for idx, src in enumerate(samples):
        pure = _outcome(asm._assemble_python, src, as_program=True)
        public = _outcome(asm.assemble, src, as_program=True)
        assert public == pure, f"assemble mismatch for sample {idx}: {src!r}"
        native_raw = _outcome(native.assemble_spasm, src, as_program=True)
        assert native_raw == pure, f"native assemble mismatch for sample {idx}"
        if pure[0] != "ok":
            continue
        program = asm._assemble_python(src)
        for include_names in (False, True):
            pure_enc = _outcome(encoder._encode_python, program, include_names=include_names)
            assert _outcome(encoder.encode, program, include_names=include_names) == pure_enc
            raw_enc = _outcome(native.encode_sp, program, include_names=include_names)
            if pure_enc[0] == "ok":
                assert raw_enc == pure_enc
            else:
                assert raw_enc[0] == "error"
        for annotate in (False, True):
            pure_dis = _outcome(disasm._disassemble_python, program, annotate=annotate)
            assert _outcome(disasm.disassemble, program, annotate=annotate) == pure_dis
            raw_dis = _outcome(native.disassemble_spasm, program, annotate=annotate)
            if pure_dis[0] == "ok":
                assert raw_dis == pure_dis
                if not annotate:
                    assert "; line=" not in pure_dis[1] and "spaces=" not in pure_dis[1]
                elif program.instrs:
                    assert "; line=" in pure_dis[1] and "spaces=" in pure_dis[1]
            else:
                assert raw_dis[0] == "error"
        sp_out = _outcome(encoder._encode_python, program, include_names=True)
        if sp_out[0] != "ok":
            continue
        sp_text = sp_out[1]
        pure_dec = _outcome(decoder._decode_python, sp_text, as_program=True)
        assert _outcome(decoder.decode, sp_text, as_program=True) == pure_dec
        assert _outcome(native.decode_sp, sp_text, as_program=True) == pure_dec


def test_wave2_binops_and_bigint_parity() -> None:
    for binop_id in range(1, 35):
        src = f"PUSH_INT 2\nPUSH_INT 3\nOP {binop_id}\nHALT\n"
        pure = asm._assemble_python(src)
        assert _program_signature(asm.assemble(src)) == _program_signature(pure)
        assert _program_signature(native.assemble_spasm(src)) == _program_signature(pure)
        assert pure.instrs[2].args == [binop_id]
        assert encoder.encode(pure) == encoder._encode_python(pure)
        assert disasm.disassemble(pure) == disasm._disassemble_python(pure)
        assert disasm.disassemble(pure, annotate=True) == disasm._disassemble_python(
            pure, annotate=True
        )

    for literal in (
        "1234567890123456789012345678901234567890",
        "-1234567890123456789012345678901234567890",
    ):
        src = f"PUSH_INT {literal}\nHALT\n"
        pure = asm._assemble_python(src)
        public = asm.assemble(src)
        assert public.instrs[0].args == [int(literal)]
        assert _program_signature(public) == _program_signature(pure)
        assert _program_signature(native.assemble_spasm(src)) == _program_signature(pure)
        assert _outcome(encoder.encode, pure) == _outcome(encoder._encode_python, pure)
        for annotate in (False, True):
            assert _outcome(disasm.disassemble, pure, annotate=annotate) == _outcome(
                disasm._disassemble_python, pure, annotate=annotate
            )


def test_decode_corpus_and_v1_v2_name_tables_parity() -> None:
    corpus_paths = [
        *sorted((REPO_ROOT / "tests" / "fixtures" / "v0").glob("*.sp")),
        REPO_ROOT / "spacelang" / "opt_sp" / "static" / "examples" / "fibonacci.sp",
        REPO_ROOT / "bootstrap" / "sp_vm.sp",
    ]
    for path in corpus_paths:
        source = path.read_text(encoding="utf-8")
        pure = _outcome(decoder._decode_python, source, as_program=True)
        assert _outcome(decoder.decode, source, as_program=True) == pure, path
        if pure[0] == "ok":
            program = decoder._decode_python(source)
            assert disasm.disassemble(program) == disasm._disassemble_python(program)
            assert disasm.disassemble(program, annotate=True) == disasm._disassemble_python(
                program, annotate=True
            )
            assert encoder.encode(program, include_names=True) == encoder._encode_python(
                program, include_names=True
            )

    v1_text = _sp_text([55, 1, 1, 6, 15, 2, 233, 128640, 48])
    pure_v1 = _outcome(decoder._decode_python, v1_text, as_program=True)
    assert pure_v1[0] == "ok"
    assert _outcome(decoder.decode, v1_text, as_program=True) == pure_v1
    assert _outcome(native.decode_sp, v1_text, as_program=True) == pure_v1

    names_program = Program(
        instrs=[
            Instr(OP.LOAD_GLOBAL, [7], line=1),
            Instr(OP.STORE_GLOBAL, [2], line=2),
            Instr(OP.HALT, [], 3),
        ],
        names={"zeta": 7, "alpha": 2, "名字": 0},
    )
    encoded = encoder._encode_python(names_program, include_names=True)
    assert encoder.encode(names_program, include_names=True) == encoded
    assert _outcome(decoder.decode, encoded, as_program=True) == _outcome(
        decoder._decode_python, encoded, as_program=True
    )
    decoded_named = decoder.decode(encoded)
    assert list(decoded_named.names.items()) == list(names_program.names.items())


def test_unicode_edge_cases_and_surrogate_rejection_parity() -> None:
    strings = [
        "hello",
        "héllo 😀 世界",
        "a;b;c",
        "trailing\\",
        "line\nbreak\ttab",
        "\x00\x7f\x85\u2028\u2029",
        "\U0010FFFF\U0001F680",
    ]
    for text in strings:
        # Build a direct PUSH_STR instruction to cover every formatting branch.
        codes = [ord(ch) for ch in text]
        program = Program(
            instrs=[Instr(OP.PUSH_STR, [len(codes), *codes], line=3), Instr(OP.HALT, [], 4)]
        )
        asm_text = disasm._disassemble_python(program)
        assert "; line=" not in asm_text
        assert disasm.disassemble(program) == asm_text
        restored_clean = asm.assemble(asm_text)
        assert [(int(i.op), list(i.args)) for i in restored_clean.instrs] == [
            (int(i.op), list(i.args)) for i in program.instrs
        ]
        annotated_text = disasm._disassemble_python(program, annotate=True)
        assert "; line=" in annotated_text
        assert disasm.disassemble(program, annotate=True) == annotated_text
        assert _program_signature(asm.assemble(annotated_text)) == _program_signature(program)
        sp_text = encoder._encode_python(program)
        assert encoder.encode(program) == sp_text
        assert _outcome(decoder.decode, sp_text, as_program=True) == _outcome(
            decoder._decode_python, sp_text, as_program=True
        )

    for escape in (r'PUSH_STR "\ud800"\nHALT\n', r'PUSH_STR "\udfff"\nHALT\n'):
        pure = _outcome(asm._assemble_python, escape)
        public = _outcome(asm.assemble, escape)
        assert pure == public
        assert pure[0] == "error" and pure[1] == "ParseError" and "Unicode scalar" in pure[2]


MALFORMED_ASM = [
    "BOGUS\n",
    "PUSH_INT\n",
    "PUSH_INT 1 extra\n",
    "JMP missing\n",
    ".label a\n.label a\nHALT\n",
    ".name a=0\n.name a=1\nHALT\n",
    ".name a=-1\nHALT\n",
    ".name a=0\n.name b=0\nHALT\n",
    ".name bad\nHALT\n",
    "DEF 0 0\n.enddef\nPUSH_INT 1\nHALT\n",
    'PUSH_STR "unterminated\nHALT\n',
    'PUSH_STR "\\xZZ"\nHALT\n',
    'PUSH_STR "\\u12"\nHALT\n',
    'PUSH_STR "\\ud800"\nHALT\n',
    'PUSH_STR "\\U00110000"\nHALT\n',
    "PUSH_INT 1\nLOAD_LOCAL -1\nHALT\n",
    "DEF 10000 0\nRET\nCALL_USER 0 0\nHALT\n",
    "PUSH_INT 1\nCALL 0 1\nINDEX\nHALT\n",
]


def test_malformed_assembly_and_decode_exception_parity(monkeypatch) -> None:
    def _assert_domain_error_parity(public_out, pure_out, label):
        assert pure_out[0] == "error", label
        assert public_out[0] == "error", label
        assert public_out[1] == pure_out[1], (label, public_out, pure_out)
        # Allow CPython stdlib sub-exception suffixes (e.g. UnicodeDecodeError detail)
        # while verifying identical line/ip prefix and core error phrase.
        if public_out[2] != pure_out[2]:
            assert pure_out[2].startswith(public_out[2].rstrip(")")), (label, public_out, pure_out)

    for src in MALFORMED_ASM:
        pure = _outcome(asm._assemble_python, src)
        public = _outcome(asm.assemble, src)
        _assert_domain_error_parity(public, pure, src)
        assert _outcome(native.assemble_spasm, src)[0] == "error", src

    # Real v1/v2 assembly domain errors must be raised directly by C++ without Python fallback.
    def _forbid_py_asm(_src):
        raise AssertionError("Python fallback must not run for v1/v2 assembly domain errors")

    monkeypatch.setattr(asm, "_assemble_python", _forbid_py_asm)
    for src in ("BOGUS\n", "PUSH_INT\n", "JMP missing\n", 'PUSH_STR "\\ud800"\nHALT\n', "DEF 0 0\n.enddef\nPUSH_INT 1\nHALT\n"):
        with pytest.raises(ParseError):
            asm.assemble(src)
    monkeypatch.undo()

    malformed_sp = [
        "abc",
        " " * 55,
        " " * 55 + "\r",
        _sp_text([55, 3]),
        _sp_text([55, 2, 99, 48]),
        _sp_text([55, 2, 15, 2]),
        _sp_text([55, 2, 15, 1, 255, 48]),
        _sp_text([55, 2, 15, 1, 256, 48]),
        _sp_text([55, 2, 15, 1, 0xD800, 48]),
        _sp_text([55, 1, 15, 1, 0xD800, 48]),
        _sp_text([55, 2, 48, 49, 3, 123, 125]),
        _sp_text([55, 2, 49, 2, 123, 125]),
        _sp_text([55, 2, 45, 0, 0, 48]),
        _sp_text([55, 2, 46]),
    ]
    for src in malformed_sp:
        pure = _outcome(decoder._decode_python, src, as_program=True)
        public = _outcome(decoder.decode, src, as_program=True)
        _assert_domain_error_parity(public, pure, repr(src))
        assert _outcome(native.decode_sp, src, as_program=True)[0] == "error", repr(src)

    # Real v1/v2 decode domain errors must surface directly from C++ without Python fallback.
    def _forbid_py_decode(_src):
        raise AssertionError("Python fallback must not run for v1/v2 decode domain errors")

    monkeypatch.setattr(decoder, "_decode_python", _forbid_py_decode)
    for src in ("abc", " " * 55 + "\r", _sp_text([55, 3]), _sp_text([55, 2, 99, 48])):
        assert _outcome(decoder.decode, src, as_program=True)[0] == "error", repr(src)


def _bad_encode_programs() -> list[Program]:
    programs = [
        Program(instrs=[Instr(OP.PUSH_INT, [32768], 0)]),
        Program(instrs=[Instr(OP.PUSH_INT, [1 << 64], 0)]),
        Program(instrs=[Instr(OP.PUSH_STR, [1, 0x110000], 0)]),
        Program(instrs=[Instr(OP.PUSH_STR, [1, 0xD800], 0)]),
        Program(instrs=[Instr(OP.PUSH_STR, [2, 65], 0)]),
        Program(instrs=[Instr(OP.PUSH_STR, [-1], 0)]),
        Program(instrs=[Instr(OP.PUSH_STR, [True, 65], 0)]),
        Program(instrs=[Instr(OP.PUSH_STR, [1, 1.5], 0)]),
        Program(instrs=[Instr(OP.PUSH_STR, [1001, *([65] * 1001)], 0)]),
        Program(instrs=[Instr(99, [], 0)]),
        Program(instrs=[Instr(OP.OP, [1.5], 0)]),
        Program(instrs=[Instr(OP.LOAD_LOCAL, [], 0)]),
        Program(instrs=[Instr(OP.LOAD_LOCAL, [-1], 0)]),
        Program(instrs=[Instr(OP.JMP, [-1], 0)]),
        Program(instrs=[Instr(OP.NOP, [], 0), Instr(OP.TRY, [1, 0], 0)]),
        Program(instrs=[Instr(OP.HALT)], names={"a": 0, "b": 0}),
        Program(instrs=[Instr(OP.HALT)], names={"a": -1}),
        Program(instrs=[Instr(OP.HALT)], names={"a": True}),
    ]
    return programs


def _bad_disasm_programs() -> list[Program]:
    programs = _bad_encode_programs() + [
        Program(instrs=[Instr(OP.HALT)], names={bad: 0})
        for bad in ("", "a b", "foo;comment", "bad=name", 'q"uote', "x=0\nHALT")
    ]
    programs.extend(
        [
            Program(instrs=[Instr(OP.HALT)], labels={"ok\nHALT": 0}),
            Program(instrs=[Instr(OP.HALT)], labels={"": 0}),
            Program(instrs=[Instr(OP.HALT)], names={"\ud800": 0}),
        ]
    )
    return programs


def test_malformed_encode_disassemble_exception_parity(monkeypatch) -> None:
    for program in _bad_encode_programs():
        for include_names in (False, True):
            pure = _outcome(encoder._encode_python, program, include_names=include_names)
            public = _outcome(encoder.encode, program, include_names=include_names)
            assert public == pure, (program, include_names)

    for program in _bad_disasm_programs():
        for annotate in (False, True):
            pure = _outcome(disasm._disassemble_python, program, annotate=annotate)
            public = _outcome(disasm.disassemble, program, annotate=annotate)
            assert public[0] == pure[0], (program, annotate, public, pure)
            if pure[0] == "ok":
                assert public == pure, (program, annotate)
            else:
                assert public[1] == pure[1], (program, annotate, public, pure)

    # Real EncodingError / ValueError domain failures must come straight from C++ (no Python fallback).
    from spacelang.errors import EncodingError

    def _forbid_py_encode(*_a, **_kw):
        raise AssertionError("Python fallback must not run for encode domain errors")

    def _forbid_py_disasm(*_a, **_kw):
        raise AssertionError("Python fallback must not run for disasm ValueError")

    monkeypatch.setattr(encoder, "_encode_python", _forbid_py_encode)
    with pytest.raises(EncodingError, match="surrogate"):
        encoder.encode(Program(instrs=[Instr(OP.PUSH_STR, [1, 0xD800], 0)]))
    with pytest.raises(EncodingError, match="unique"):
        encoder.encode(Program(instrs=[Instr(OP.HALT)], names={"a": 0, "b": 0}), include_names=True)

    monkeypatch.setattr(disasm, "_disassemble_python", _forbid_py_disasm)
    with pytest.raises(ValueError, match="unsafe .name"):
        disasm.disassemble(Program(instrs=[Instr(OP.HALT)], names={"a b": 0}))
    with pytest.raises(ValueError, match="unsafe .name"):
        disasm.disassemble(Program(instrs=[Instr(OP.HALT)], names={"\ud800": 0}))


def test_legacy_v0_fallback_parity() -> None:
    v0_sources = [
        "CALL 0 1\nHALT\n",
        "CALL_KW 0 2 1\nHALT\n",
        "LOAD_ARG 0\nRET\n",
        "SETUP_WITH\nHALT\n",
        'PUSH_STR "a+"\nCALL 4000 1\nHALT\n',
        "DEF 10000 0\nPUSH_INT 1\nRET\nHALT\n",
        "CALL_BUILTIN_EX 1000\nHALT\n",
        "INDEX 1\nHALT\n",
        "MAKE_CLOSURE 10000 0 1\nHALT\n",
    ]
    for src in v0_sources:
        pure = _outcome(asm._assemble_python, src, as_program=True)
        public = _outcome(asm.assemble, src, as_program=True)
        assert public == pure, src
        assert pure[0] == "ok", src
        assert _outcome(native.assemble_spasm, src)[0] == "error"

    v0_stream = _sp_text([17, 10000, 1, 19, 0, 18, 36, 10000, 0, 1, 7, 12, 3, 1, 29])
    pure = _outcome(decoder._decode_python, v0_stream, as_program=True)
    assert pure[0] == "ok"
    assert _outcome(decoder.decode, v0_stream, as_program=True) == pure
    assert _outcome(native.decode_sp, v0_stream, as_program=True)[0] == "error"

    for path in sorted((REPO_ROOT / "tests" / "fixtures" / "v0").glob("*.sp")):
        source = path.read_text(encoding="utf-8")
        pure_fixture = _outcome(decoder._decode_python, source, as_program=True)
        assert _outcome(decoder.decode, source, as_program=True) == pure_fixture, path


def test_clean_disassembly_default_and_annotation_opt_in() -> None:
    program = compile_py("print(1 + 2)\n")
    clean = disasm._disassemble_python(program)
    annotated = disasm._disassemble_python(program, annotate=True)
    assert clean and "; line=" not in clean and "spaces=" not in clean
    assert "; line=" in annotated and "spaces=" in annotated

    assert disasm.disassemble(program) == clean
    assert disasm.disassemble(program, annotate=True) == annotated
    assert disasm.disasm(program) == clean
    assert disasm.disasm(program, annotate=True) == annotated
    assert native.disassemble_spasm(program) == clean
    assert native.disassemble_spasm(program, annotate=True) == annotated
    assert native.annotate_spasm(clean) == disasm._disassemble_python(
        asm.assemble(clean), annotate=True
    )

    line_src = (
        "PUSH_INT 42 ; line=99999999999999999999999 spaces=1,84\n"
        "HALT ; line=7 spaces=48   \t\n"
        "PUSH_INT 1 ; line=2147483647 spaces=1,2\n"
        "PUSH_INT 2 ; line=2147483648 spaces=1,4\n"
    )
    pure_lines = [instr.line for instr in asm._assemble_python(line_src).instrs]
    assert pure_lines == [1, 7, 2147483647, 4, 0]
    public_program = asm.assemble(line_src)
    assert [instr.line for instr in public_program.instrs] == pure_lines
    native_program = native.assemble_spasm(line_src)
    assert [instr.line for instr in native_program.instrs] == pure_lines

    # Bare CR / Unicode line separators match between assemble_spasm and strip_spasm_annotations.
    cr_asm = "PUSH_INT 1 ; line=5 spaces=1,2\rPUSH_INT 2\rOP 1\rHALT\r"
    assert _program_signature(asm.assemble(cr_asm)) == _program_signature(asm._assemble_python(cr_asm))
    assert _program_signature(native.assemble_spasm(cr_asm)) == _program_signature(asm._assemble_python(cr_asm))
    assert [i.line for i in asm.assemble(cr_asm).instrs] == [5, 2, 3, 4]
    assert native.strip_spasm_annotations(cr_asm) == "PUSH_INT 1\nPUSH_INT 2\nOP 1\nHALT"


def test_strip_spasm_annotations_native_python_parity(monkeypatch) -> None:
    cases = [
        "; leading comment\n.name s=0 ; name\nPUSH_STR \"a;b;c\" ; line=1 spaces=15\nHALT ; line=2 spaces=48\n",
        'PUSH_STR "quoted \\";semi" ; line=2\r\nPUSH_STR \'single;semi\' ; x\r\n',
        'PUSH_STR "trailing_slash\\\\" ; line=3\nHALT ; line=4\n',
        "a\x0bb\x0cc\u2028d\u2029e\x85f ; tail\n",
        "   \n\t\n; only comment\n",
        "",
    ]
    for src in cases:
        expected = training_common._strip_spasm_annotations_python(src)
        assert native.strip_spasm_annotations(src) == expected, repr(src)
        assert training_common.strip_spasm_annotations(src) == expected, repr(src)

    monkeypatch.setenv("SPACELANG_DISABLE_NATIVE", "1")
    for src in cases:
        assert training_common.strip_spasm_annotations(src) == training_common._strip_spasm_annotations_python(src)

    monkeypatch.delenv("SPACELANG_DISABLE_NATIVE", raising=False)
    assert training_common._get_native_strip_spasm() is not None


def test_wave4_symbol_validation_int64_name_fallback_and_huge_push_int_encoding() -> None:
    """[CPP2-02..05] Disasm quote/backslash parity, >INT64_MAX .name fallback, and huge PUSH_INT EncodingError."""
    from spacelang.errors import EncodingError

    # 1. Single quote rejected, backslash permitted — exact parity between C++ and Python disasm.
    prog_quote = Program(instrs=[Instr(OP.HALT)], names={"bad'name": 0})
    pub_q = _outcome(disasm.disassemble, prog_quote)
    pure_q = _outcome(disasm._disassemble_python, prog_quote)
    assert pub_q[:2] == pure_q[:2] == ("error", "ValueError")
    assert "unsafe" in pub_q[2] and "unsafe" in pure_q[2]
    assert _outcome(native.disassemble_spasm, prog_quote)[:2] == ("error", "ValueError")
    with pytest.raises(ValueError, match="unsafe"):
        disasm.disassemble(prog_quote)

    prog_backslash = Program(instrs=[Instr(OP.HALT)], names={"ok\\name": 0})
    pure_bs = disasm._disassemble_python(prog_backslash)
    assert disasm.disassemble(prog_backslash) == pure_bs
    assert native.disassemble_spasm(prog_backslash) == pure_bs

    # 2. .name IDs exceeding INT64_MAX (explicit or auto-assigned after INT64_MAX) fall back cleanly
    #    to pure Python in assemble(), encode(include_names=True), and disassemble().
    for src in (
        ".name a=9223372036854775807\nLOAD_GLOBAL b\nHALT\n",
        ".name a=9223372036854775808\nLOAD_GLOBAL a\nHALT\n",
    ):
        pure_prog = asm._assemble_python(src)
        pub_prog = asm.assemble(src)
        assert _program_signature(pub_prog) == _program_signature(pure_prog)
        assert _outcome(encoder.encode, pub_prog, include_names=True) == _outcome(
            encoder._encode_python, pure_prog, include_names=True
        )
        assert disasm.disassemble(pub_prog) == disasm._disassemble_python(pure_prog)

    # Embedded name table containing a valid positive ID > INT64_MAX encodes identically to Python.
    big_name_prog = Program(instrs=[Instr(OP.HALT)], names={"huge": (1 << 70)})
    assert encoder.encode(big_name_prog, include_names=True) == encoder._encode_python(
        big_name_prog, include_names=True
    )
    assert disasm.disassemble(big_name_prog) == disasm._disassemble_python(big_name_prog)

    # Negative name IDs beyond INT64_MIN still raise EncodingError (not fallback).
    bad_neg_names = Program(instrs=[Instr(OP.HALT)], names={"neg": -(1 << 80)})
    with pytest.raises(EncodingError, match="invalid name table"):
        encoder.encode(bad_neg_names, include_names=True)

    # 3. Huge PUSH_INT exceeding CPython's 4300-digit int_max_str_digits raises EncodingError,
    #    never ValueError from PyObject_Str.
    huge_prog = Program(instrs=[Instr(OP.PUSH_INT, [10**5000]), Instr(OP.HALT)])
    with pytest.raises(EncodingError, match="outside int64 range"):
        encoder.encode(huge_prog)
    with pytest.raises(EncodingError, match="outside int64 range"):
        native.encode_sp(huge_prog)

    # 4. [W4-CPP-01] Non-strict disassembly on >4300-digit PUSH_INT falls back cleanly via NativeFallbackError
    #    (never leaking raw CPython ValueError from the C++ fast path) and preserves exact Python parity.
    import sys

    orig_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(4300)
        with pytest.raises(native.NativeFallbackError, match="int_max_str_digits"):
            native.disassemble_spasm(huge_prog)
        with pytest.raises(native.NativeFallbackError, match="int_max_str_digits"):
            native.disassemble_spasm(huge_prog, annotate=True)
        assert _outcome(disasm.disassemble, huge_prog) == _outcome(disasm._disassemble_python, huge_prog)
        assert _outcome(disasm.disassemble, huge_prog, annotate=True) == _outcome(
            disasm._disassemble_python, huge_prog, annotate=True
        )

        # When Python allows formatting 5001 digits, both native and public disasm produce identical output.
        sys.set_int_max_str_digits(10000)
        expected_huge = disasm._disassemble_python(huge_prog)
        assert disasm.disassemble(huge_prog) == expected_huge
        assert native.disassemble_spasm(huge_prog) == expected_huge
    finally:
        sys.set_int_max_str_digits(orig_limit)
