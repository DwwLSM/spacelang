import pytest

from spacelang.asm import assemble
from spacelang.decoder import decode
from spacelang.web_bridge import annotate, canon, convert, trace_program, verify_py

PY_SOURCE = """\
def double(value):
    return value * 2


print(double(21))
"""


def _asm(source=PY_SOURCE):
    result = convert(source, "py")
    assert result["ok"] is True, result
    return result["texts"]["spasm"]


def test_py_to_spasm_and_sp_roundtrip():
    result = convert(PY_SOURCE, "py")
    assert result["ok"] is True
    texts = result["texts"]
    assert texts["spasm"].strip()
    assert "; line=" not in texts["spasm"] and "spaces=" not in texts["spasm"]
    # .sp is whitespace by definition: runs of spaces, one token per line.
    assert texts["sp"]
    assert set(texts["sp"]) <= {" ", "\n"}

    back = convert(texts["spasm"], "spasm")
    assert back["ok"] is True
    assert canon(decode(back["texts"]["sp"])) == canon(assemble(texts["spasm"]))


def test_spasm_to_sp_roundtrip():
    asm = _asm()
    result = convert(asm, "spasm")
    assert result["ok"] is True
    encoded = result["texts"]["sp"]
    assert set(result["texts"]) == {"sp"}
    again = convert(encoded, "sp")
    assert again["ok"] is True
    assert canon(assemble(again["texts"]["spasm"])) == canon(assemble(asm))


def test_convert_never_returns_python():
    for source, kind in ((PY_SOURCE, "py"), (_asm(), "spasm")):
        result = convert(source, kind)
        assert "py" not in result["texts"]


def test_convert_reports_unknown_source():
    result = convert(PY_SOURCE, "javascript")
    assert result["ok"] is False
    assert "unknown source kind" in result["error"]


def test_convert_reports_syntax_error():
    result = convert("def (", "py")
    assert result["ok"] is False
    assert result["texts"] == {}
    assert result["error"]


def test_convert_preserves_name_table():
    # Without include_names the assembly would come back with numeric slots.
    encoded = convert(PY_SOURCE, "py")["texts"]["sp"]
    assert ".name" in convert(encoded, "sp")["texts"]["spasm"]


def test_verify_py_accepts_equivalent_rewrite():
    asm = _asm()
    reformatted = """\
def double(value):
    return value*2


print(double(21))
"""
    result = verify_py(reformatted, asm)
    assert result["ok"] is True, result
    assert result["verification"] == "exact"
    assert result["error"] is None


def test_verify_py_accepts_behavioral_refactor_and_respects_exact_mode():
    asm = _asm()
    refactored = """\
def double(value):
    return value + value


print(double(21))
"""
    behavioral = verify_py(refactored, asm, mode="behavioral")
    assert behavioral["ok"] is True, behavioral
    assert behavioral["verification"] == "behavioral"
    assert behavioral["behavioral"]["cases_passed"] >= 1

    exact = verify_py(refactored, asm, mode="exact")
    assert exact["ok"] is False
    assert exact["error"] == "not_equivalent"


def test_verify_py_rejects_semantic_change():
    asm = _asm()
    changed = PY_SOURCE.replace("* 2", "* 3")
    result = verify_py(changed, asm)
    assert result["ok"] is False
    assert result["error"] == "not_equivalent"
    assert result["counterexample"] is not None


def test_verify_py_reports_unparsable_python():
    result = verify_py("def (", _asm())
    assert result["ok"] is False
    assert result["error"] == "python_unparsable"


def test_verify_py_reports_unparsable_assembly():
    result = verify_py(PY_SOURCE, "NOT_AN_OPCODE")
    assert result["ok"] is False
    assert result["error"] == "assembly_unparsable"


def test_canon_ignores_line_numbers():
    program = assemble(_asm())
    shifted = type(program)(
        instrs=[type(program.instrs[0])(i.op, list(i.args), 999) for i in program.instrs],
        names=dict(program.names),
        labels=dict(program.labels),
        funcs=dict(program.funcs),
        try_table=list(program.try_table),
    )
    assert canon(program) == canon(shifted)


def test_annotate_restores_encoder_comments():
    clean = _asm()
    assert clean.strip()
    assert "; line=" not in clean and "spaces=" not in clean

    result = annotate(clean)
    assert result["ok"] is True
    assert "; line=" in result["text"] and "spaces=" in result["text"]
    assert canon(assemble(result["text"])) == canon(assemble(clean))

    explicit = convert(PY_SOURCE, "py", annotate=True)
    assert explicit["ok"] is True
    assert "; line=" in explicit["texts"]["spasm"]
    assert canon(assemble(explicit["texts"]["spasm"])) == canon(assemble(clean))


def test_annotate_reports_bad_assembly():
    result = annotate("BOGUS")
    assert result["ok"] is False
    assert result["text"] is None


def test_trace_program_still_works():
    result = trace_program("PUSH_INT 2\nHALT", is_asm=True)
    assert result["ok"] is True


def test_trace_program_enforces_sandbox_and_rejects_unsafe_imports(capsys):
    import inspect

    sig = inspect.signature(trace_program)
    assert "allow_unsafe" not in sig.parameters
    assert "unsafe" not in sig.parameters

    res = trace_program("import os\nprint(os.name)\n", is_asm=False, max_steps=1000)
    captured = capsys.readouterr()
    assert res["ok"] is False
    assert res["trace"] == []
    assert res["truncated"] is False
    assert "SandboxAbort" in (res["error"] or "")
    assert "unsafe_operation" in (res["error"] or "")
    assert captured.out == ""

    # Runaway sequence allocation and integer bit-width bombs also abort cleanly.
    res_seq = trace_program("xs = [0] * 500000\n", is_asm=False, max_steps=1000)
    assert res_seq["ok"] is False
    assert "resource_limit" in (res_seq["error"] or "")

    res_int = trace_program("x = 1 << 50000\n", is_asm=False, max_steps=1000)
    assert res_int["ok"] is False
    assert "resource_limit" in (res_int["error"] or "")

    # Valid safe programs still trace identically.
    ok_res = trace_program("xs = [1, 2]\nxs.append(3)\nprint(xs)\n", is_asm=False, max_steps=1000)
    assert ok_res["ok"] is True
    assert ok_res["truncated"] is False
    assert ok_res["trace"][-1]["output"] == "[1, 2, 3]\n"


@pytest.mark.parametrize("kind", ["py", "spasm", "sp"])
def test_every_source_kind_is_accepted(kind):
    source = {"py": PY_SOURCE, "spasm": _asm(), "sp": convert(PY_SOURCE, "py")["texts"]["sp"]}[kind]
    assert convert(source, kind)["ok"] is True


def test_batch2_c8_canon_and_verify_py_preserve_names_and_stack_names():
    from spacelang.pyfront import compile_py

    # Attribute name difference: math.cos(0) vs math.sin(0)
    cos_src = "import math\nprint(math.cos(0))\n"
    sin_src = "import math\nprint(math.sin(0))\n"
    assert canon(compile_py(cos_src)) != canon(compile_py(sin_src))
    for mode in ("exact", "behavioral"):
        res = verify_py(sin_src, _asm(cos_src), mode=mode)
        assert res["ok"] is False and res["error"] == "not_equivalent", (mode, res)

    # Stack-carried keyword name difference: sep vs end
    sep_src = 'print(1, 2, sep=",")\n'
    end_src = 'print(1, 2, end=",")\n'
    assert canon(compile_py(sep_src)) != canon(compile_py(end_src))
    for mode in ("exact", "behavioral"):
        res = verify_py(end_src, _asm(sep_src), mode=mode)
        assert res["ok"] is False and res["error"] == "not_equivalent", (mode, res)

    # Stack-carried closure parameter name difference: lambda a vs lambda b
    lam_a = "fn = lambda a: a\n"
    lam_b = "fn = lambda b: b\n"
    assert canon(compile_py(lam_a)) != canon(compile_py(lam_b))
    res_exact = verify_py(lam_b, _asm(lam_a), mode="exact")
    assert res_exact["ok"] is False and res_exact["error"] == "not_equivalent"


def test_batch2_first_difference_labels_and_convert_large_int():
    from spacelang.vm_py import VM
    from spacelang.web_bridge import _first_difference

    diff_longer_got = _first_difference([(0, ())], [(0, ()), (1, (2,))])
    assert diff_longer_got == {"index": 1, "want": "assembly ends", "got": "python continues"}
    diff_longer_want = _first_difference([(0, ()), (1, (2,))], [(0, ())])
    assert diff_longer_want == {"index": 1, "want": "assembly continues", "got": "python ends"}

    res = convert("x = 100000\n", "py")
    assert res["ok"] is True, res
    vm = VM(decode(res["texts"]["sp"]))
    vm.run()
    assert vm.globals_["x"] == 100000
    vm_asm = VM(assemble(res["texts"]["spasm"]))
    vm_asm.run()
    assert vm_asm.globals_["x"] == 100000

    # R7: Large-int fallback does not fold unrelated arithmetic (2 + 3) or inject __const0,
    # and spasm -> sp conversion also compresses large ints cleanly.
    res_no_fold = convert("a = 100000\nb = 100000\nc = 2 + 3\n", "py")
    assert res_no_fold["ok"] is True, res_no_fold
    assert "__const0" not in res_no_fold["texts"]["spasm"]
    assert "PUSH_INT 2" in res_no_fold["texts"]["spasm"]
    assert "PUSH_INT 3" in res_no_fold["texts"]["spasm"]

    res_spasm = convert("PUSH_INT 100000\nHALT\n", "spasm")
    assert res_spasm["ok"] is True, res_spasm
    assert VM(decode(res_spasm["texts"]["sp"])).run() == 100000

    # R12: _first_difference / _describe must never dump the full stack_names symbol-table tuple.
    diff_res = verify_py('print(1, 2, end=",")\n', _asm('print(1, 2, sep=",")\n'), mode="exact")
    assert diff_res["ok"] is False and diff_res["first"] is not None
    assert "((" not in diff_res["first"]["want"] and "((" not in diff_res["first"]["got"]
    assert "sep" in diff_res["first"]["want"] and "end" in diff_res["first"]["got"]
