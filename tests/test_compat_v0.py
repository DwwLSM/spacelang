"""Compatibility tests for frozen v0 .sp fixtures, v0 lifting, and v1 wire edge cases."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

import pytest

from spacelang import (
    Instr,
    OP,
    Program,
    assemble,
    compile_py,
    decode,
    encode,
    optimize,
    parse,
    quine,
    tokenize,
)
from spacelang.equivalence import check_verifiable, verify_behavioral
from spacelang.errors import EncodingError, ParseError, UndefinedFunc
from spacelang.ir import (
    CLOSURE_FLAG_LEGACY,
    NAME_TABLE_MARKER,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
)
from spacelang.main import main as spacelang_main
from spacelang.vm_py import VM as PythonVM

try:
    from spacelang.vm_cpp import VM as CppVM
except ImportError:
    CppVM = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
V0_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "v0"


def _vm_types():
    return (PythonVM, CppVM) if CppVM is not None else (PythonVM,)


def _run_captured(vm_cls, program: Program, *, file_path: str | None = None) -> tuple[object, str]:
    vm = vm_cls(program)
    if file_path is not None:
        vm.globals_["__file__"] = file_path
        vm.globals_["__argv__"] = [file_path]
    buf = StringIO()
    with redirect_stdout(buf):
        result = vm.run()
    return result, buf.getvalue()


@pytest.mark.parametrize("name", ["hello", "fib", "collections", "closure"])
def test_frozen_v0_demo_fixtures_lift_and_match_v1_on_both_vms(name: str) -> None:
    v0_path = V0_FIXTURES / f"{name}.sp"
    v0_text = v0_path.read_text(encoding="ascii")
    assert set(v0_text) <= {" ", "\n", "\r"}
    assert not v0_text.startswith(" " * SP_MAGIC_PREFIX + "\n")

    lifted = decode(v0_text)
    v1_program = compile_py((ROOT / "bootstrap" / "demos" / f"{name}.py").read_text(encoding="utf-8"))
    _, expected_out = _run_captured(PythonVM, v1_program)

    for vm_cls in _vm_types():
        _, out = _run_captured(vm_cls, lifted)
        assert out == expected_out


def test_frozen_v0_quine_with_sidecar_runs_on_cli_and_both_vms() -> None:
    quine_path = ROOT / "tests" / "test_quine" / "quine.sp"
    sidecar = json.loads(quine_path.with_suffix(".names.json").read_text(encoding="utf-8"))
    lifted = decode(quine_path.read_text(encoding="ascii"))
    lifted.names = sidecar

    outputs = []
    for vm_cls in _vm_types():
        _, out = _run_captured(vm_cls, lifted, file_path=str(quine_path))
        assert out.startswith("source = ")
        outputs.append(out)
    assert len(set(outputs)) == 1

    cli_out = StringIO()
    with redirect_stdout(cli_out):
        assert spacelang_main(["run", str(quine_path)]) == 0
    assert cli_out.getvalue() == outputs[0]


def test_v0_lifter_handles_legacy_opcodes_and_dense_builtins() -> None:
    # Raw v0 token stream exercising:
    # - DEF 10005 1, DEF 10002 1 (out-of-order sparse func IDs -> compacted deterministically 0, 1)
    # - LOAD_ARG (19) -> LOAD_LOCAL
    # - SETUP_WITH (28) -> STACK 3 (drop)
    # - INDEX 0 (13, 0) -> 0-arg INDEX
    # - CALL 1000 (math.sqrt) -> dense CALL_BUILTIN 17
    # - UNARY_INVERT (54) -> v1 UNARY_INVERT (34)
    # - legacy MAKE_CLOSURE (36) -> unified MAKE_CLOSURE with CLOSURE_FLAG_LEGACY
    # - embedded name table (53)
    names_json = '{"out":0}'
    v0_tokens = [
        # ip 0: DEF 10005 1 -> compacted to func_id 1
        17, 10005, 1,
        # ip 1: LOAD_ARG 0 -> LOAD_LOCAL 0
        19, 0,
        # ip 2: UNARY_INVERT -> ~arg
        54,
        # ip 3: RET
        18,
        # ip 4: DEF 10002 1 -> compacted to func_id 0
        17, 10002, 1,
        # ip 5: LOAD_ARG 0
        19, 0,
        # ip 6: CALL 1000 1 (math.sqrt)
        1, 1000, 1,
        # ip 7: RET
        18,
        # ip 8: PUSH_INT 9 (zigzag 18)
        7, 18,
        # ip 9: CALL 10002 1 -> sqrt(9) = 3.0
        1, 10002, 1,
        # ip 10: SETUP_WITH (drops 3.0)
        28,
        # ip 11: PUSH_INT 10 (zigzag 20)
        7, 20,
        # ip 12: PUSH_INT 20 (zigzag 40)
        7, 40,
        # ip 13: BUILD_LIST 2
        14, 2,
        # ip 14: PUSH_INT 1 (zigzag 2)
        7, 2,
        # ip 15: INDEX 0 -> 20
        13, 0,
        # ip 16: MAKE_CLOSURE 10005 0 1 (legacy closure for ~x)
        36, 10005, 0, 1,
        # ip 17: STACK 2 (swap -> closure, 20)
        6, 2,
        # ip 18: CALL_OBJ 1 -> ~20 = -21
        3, 1,
        # ip 19: STORE_GLOBAL 0 ("out")
        10, 0,
        # ip 20: LOAD_GLOBAL 0
        9, 0,
        # ip 21: HALT
        29,
        # Embedded v0 name table marker 53
        53, len(names_json), *(ord(c) for c in names_json),
    ]
    lifted = parse(v0_tokens)
    assert lifted.names == {"out": 0}
    assert sorted(lifted.funcs.keys()) == [0, 1]
    closure_instr = next(ins for ins in lifted.instrs if ins.op == OP.MAKE_CLOSURE)
    assert closure_instr.args[-1] == CLOSURE_FLAG_LEGACY
    assert not any(ins.op == OP.INDEX and ins.args for ins in lifted.instrs)

    for vm_cls in _vm_types():
        vm = vm_cls(lifted)
        assert vm.run() == -21
        assert vm.globals_["out"] == -21


def test_v0_unknown_builtin_17_does_not_alias_dense_math_sqrt() -> None:
    # In v0, builtin 17 did not exist (only 0..16 and 1000..5000).
    # Lifting must NOT alias v0 CALL 17 1 to v1 BuiltinID.MATH_SQRT (17).
    lifted = parse([7, 18, 1, 17, 1, 29])
    for vm_cls in _vm_types():
        with pytest.raises(UndefinedFunc):
            vm_cls(lifted).run()


def test_v0_compacted_functions_align_with_verify_behavioral() -> None:
    # v0 assembly with sparse func_id 10007 vs v1 compiled Python equivalent.
    v0_prog = assemble(
        "DEF 10007 1\n"
        "LOAD_ARG 0\n"
        "PUSH_INT 1\n"
        "OP 1\n"
        "RET\n"
        "HALT\n"
    )
    v1_prog = compile_py("def inc(x):\n    return x + 1\n")
    assert check_verifiable(v0_prog).ok
    assert sorted(v0_prog.funcs.keys()) == [0]
    report = verify_behavioral(v1_prog, v0_prog)
    assert report["ok"] is True, report
    assert report["cases_passed"] >= 1


def test_malformed_and_future_magic_headers_fail_strictly() -> None:
    with pytest.raises(ParseError, match="truncated"):
        parse([SP_MAGIC_PREFIX])
    for bad_version in (0, 2, 99):
        with pytest.raises(ParseError, match="unsupported SpaceLang format version"):
            parse([SP_MAGIC_PREFIX, bad_version, OP.HALT])


def test_v1_relative_jump_and_try_wire_guards() -> None:
    # Relative jump decoding to negative IP must raise ParseError.
    # At ip=0, zigzag(1) == -1 -> target = -1.
    with pytest.raises(ParseError, match="negative"):
        parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.JMP, 1, OP.HALT])

    # TRY handler pointing to TRY's own IP must fail at encode time so it cannot encode as 0.
    with pytest.raises(EncodingError, match="TRY handler target"):
        encode(Program(instrs=[Instr(OP.NOP), Instr(OP.TRY, [1, 0]), Instr(OP.HALT)]))
    with pytest.raises(EncodingError, match="TRY handler target"):
        encode(Program(instrs=[Instr(OP.NOP), Instr(OP.TRY, [0, 1]), Instr(OP.HALT)]))

    # Name table marker 49 is strictly after HALT.
    with pytest.raises(ParseError, match="must follow HALT"):
        parse([SP_MAGIC_PREFIX, SP_FORMAT_VERSION, OP.NOP, NAME_TABLE_MARKER, 2, ord("{"), ord("}")])


def test_v1_quine_and_compress_source_with_relative_jumps(tmp_path: Path) -> None:
    # --compress-source with loops (backward relative jumps) and large ints.
    src = (
        "total = 0\n"
        "for i in range(5):\n"
        "    total = total + 100000 + i\n"
        "print(total)\n"
    )
    optimized = optimize(compile_py(src), compress_source=True)
    encoded = encode(optimized, include_names=True)
    assert encoded.startswith(" " * SP_MAGIC_PREFIX + "\n" + " " * SP_FORMAT_VERSION + "\n")
    assert set(encoded) <= {" ", "\n"}
    roundtripped = decode(encoded)
    for vm_cls in _vm_types():
        _, out = _run_captured(vm_cls, roundtripped)
        assert out == "500010\n"

    # quine.py works cleanly on v1 .sp files with [55, 1] and relative jumps.
    src_sp = tmp_path / "loop.sp"
    dst_sp = tmp_path / "loop_quine.sp"
    src_sp.write_text(encoded, encoding="ascii")
    quine(src_sp, dst_sp)

    quine_text = dst_sp.read_text(encoding="ascii")
    assert quine_text.startswith(" " * SP_MAGIC_PREFIX + "\n" + " " * SP_FORMAT_VERSION + "\n")
    cli_out = StringIO()
    with redirect_stdout(cli_out):
        assert spacelang_main(["run", str(dst_sp)]) == 0
    assert cli_out.getvalue() == "500010\n"
    copy_sp = tmp_path / "loop_quine.copy.sp"
    assert copy_sp.read_bytes() == dst_sp.read_bytes()
