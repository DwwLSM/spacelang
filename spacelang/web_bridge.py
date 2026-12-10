"""Bridge between source text and the traced SpaceLang VM.

Also hosts the source-to-source conversions used by the studio page. Only the
forward direction is deterministic: ``py`` compiles to a Program, a Program
disassembles to ``spasm`` and encodes to ``sp``. There is no Program-to-Python
lowering, so the readable mirror can only be produced by the model and verified
against the assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
import traceback
from typing import Any

from .asm import assemble
from .decoder import decode
from .disasm import disassemble
from .encoder import encode
from .equivalence import verify_behavioral
from .ir import OP
from .pyfront import compile_py
from .vm_trace import TracedVM

_SOURCE_KINDS = ("py", "spasm", "sp")
VERIFY_MODES = ("behavioral", "exact")


@dataclass(slots=True)
class VerifyReport:
    """Structured result returned (as a dict) by ``verify_py``."""

    ok: bool
    verification: str | None = None
    error: str | None = None
    detail: str | None = None
    want_len: int | None = None
    got_len: int | None = None
    first: dict[str, Any] | None = None
    behavioral: dict[str, Any] | None = None
    counterexample: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "verification": self.verification,
            "error": self.error,
            "detail": self.detail,
            "want_len": self.want_len,
            "got_len": self.got_len,
            "first": self.first,
            "behavioral": self.behavioral,
            "counterexample": self.counterexample,
        }


def trace_program(
    source: str,
    is_asm: bool = True,
    is_sp: bool = False,
) -> dict[str, Any]:
    try:
        if is_sp:
            program = decode(source)
        elif is_asm:
            program = assemble(source)
        else:
            program = compile_py(source)
        vm = TracedVM(program)
        vm.run()
        return {"ok": True, "trace": vm.get_trace(), "error": None}
    except Exception:
        return {"ok": False, "trace": [], "error": traceback.format_exc()}


def canon(program) -> list[tuple[int, tuple]]:
    """Semantic fingerprint of a Program.

    ``Instr.line`` and the Program's name/label/debug tables are deliberately
    excluded: they legitimately differ between the two front ends.
    """
    return [(int(instr.op), tuple(instr.args)) for instr in program.instrs]


def convert(source: str, src: str) -> dict[str, Any]:
    """Convert one representation into every deterministically derivable one.

    Returns ``{"ok": bool, "texts": {kind: text}, "error": str | None}``. A
    ``py`` destination never appears: it has no rule-based implementation.
    """
    if src not in _SOURCE_KINDS:
        return {"ok": False, "texts": {}, "error": f"unknown source kind {src!r}"}
    try:
        if src == "py":
            program = compile_py(source)
        elif src == "spasm":
            program = assemble(source)
        else:
            program = decode(source)
    except Exception:
        return {"ok": False, "texts": {}, "error": traceback.format_exc()}

    texts: dict[str, str] = {}
    try:
        if src != "spasm":
            texts["spasm"] = disassemble(program)
        if src != "sp":
            # The name table must be embedded, otherwise the assembly loses
            # every symbol on the way back.
            texts["sp"] = encode(program, include_names=True)
    except Exception:
        return {"ok": False, "texts": {}, "error": traceback.format_exc()}
    return {"ok": True, "texts": texts, "error": None}


def annotate(spasm_src: str) -> dict[str, Any]:
    """Re-render assembly with the ``; line=... spaces=...`` annotations.

    ``disassemble`` always appends the encoded token values as a trailing
    comment; the studio can hide them, and needs a way to bring them back
    without recompiling from a higher-level source.
    """
    try:
        text = disassemble(assemble(spasm_src))
    except Exception:
        return {"ok": False, "text": None, "error": traceback.format_exc()}
    return {"ok": True, "text": text, "error": None}


def _describe(entry: tuple[int, tuple]) -> str:
    try:
        name = OP(entry[0]).name
    except ValueError:
        name = str(entry[0])
    return name if not entry[1] else f"{name} " + " ".join(str(arg) for arg in entry[1])


def _first_difference(want, got) -> dict | None:
    for index, (left, right) in enumerate(zip(want, got)):
        if left != right:
            return {"index": index, "want": _describe(left), "got": _describe(right)}
    if len(want) != len(got):
        longer, shorter = ("assembly", "python") if len(want) > len(got) else ("python", "assembly")
        return {"index": min(len(want), len(got)), "want": f"{longer} continues", "got": f"{shorter} ends"}
    return None


def verify_py(
    py_src: str,
    spasm_src: str,
    *,
    mode: str = "behavioral",
    engine: str = "auto",
) -> dict[str, Any]:
    """Check that a proposed Python mirror matches the target assembly.

    Always runs fast-path canonical instruction equality first. When
    ``mode == "exact"``, any instruction difference is rejected. When
    ``mode == "behavioral"`` (default), differing instructions are checked
    with sandboxed differential execution across top-level runs, scripted
    ``input()`` feeds, and generated function arguments.
    """
    if mode not in VERIFY_MODES:
        return VerifyReport(
            ok=False,
            error="bad_config",
            detail=f"unsupported verify mode {mode!r}",
        ).to_dict()
    try:
        want_program = assemble(spasm_src)
        want = canon(want_program)
    except Exception:
        return VerifyReport(
            ok=False,
            error="assembly_unparsable",
            detail=traceback.format_exc(),
        ).to_dict()
    try:
        got_program = compile_py(py_src)
        got = canon(got_program)
    except Exception:
        return VerifyReport(
            ok=False,
            error="python_unparsable",
            detail=traceback.format_exc(),
        ).to_dict()

    if want == got:
        return VerifyReport(
            ok=True,
            verification="exact",
            want_len=len(want),
            got_len=len(got),
        ).to_dict()

    first = _first_difference(want, got)
    if mode == "exact":
        return VerifyReport(
            ok=False,
            want_len=len(want),
            got_len=len(got),
            first=first,
            error="not_equivalent",
        ).to_dict()

    report = verify_behavioral(want_program, got_program, engine=engine)
    summary = {
        "engine": report.get("engine"),
        "cases_run": report.get("cases_run", 0),
        "cases_passed": report.get("cases_passed", 0),
        "io_cases": report.get("io_cases", 0),
        "functions_tested": report.get("functions_tested", []),
    }
    if report.get("ok"):
        return VerifyReport(
            ok=True,
            verification="behavioral",
            want_len=len(want),
            got_len=len(got),
            first=first,
            behavioral=summary,
        ).to_dict()
    return VerifyReport(
        ok=False,
        want_len=len(want),
        got_len=len(got),
        first=first,
        error=report.get("error") or "not_equivalent",
        detail=report.get("detail"),
        behavioral=summary,
        counterexample=report.get("counterexample"),
    ).to_dict()


__all__ = [
    "VERIFY_MODES",
    "VerifyReport",
    "trace_program",
    "convert",
    "annotate",
    "verify_py",
    "canon",
]
