"""Bridge between source text and the traced SpaceLang VM.

Also hosts the source-to-source conversions used by the studio page. Only the
forward direction is deterministic: ``py`` compiles to a Program, a Program
disassembles to ``spasm`` and encodes to ``sp``. There is no Program-to-Python
lowering, so the readable mirror can only be produced by the model and verified
against the assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .asm import assemble
from .decoder import decode
from .disasm import disassemble
from .encoder import encode
from .equivalence import SandboxConfig, verify_behavioral
from .errors import EncodingError, SandboxAbort
from .ir import NAME_ARG_OPS, OP
from .peephole import optimize
from .pyfront import compile_py
from .vm_trace import SafeTracedVM

_SOURCE_KINDS = ("py", "spasm", "sp")
VERIFY_MODES = ("behavioral", "exact")
_STACK_NAME_OPS = frozenset({OP.CALL_BUILTIN_KW, OP.CALL_OBJ_KW, OP.MAKE_CLOSURE})
_TRACE_MAX_SECONDS = 5.0


def _format_error(exc: BaseException) -> str:
    """Return a concise, path-free error summary instead of a raw Python traceback."""
    if isinstance(exc, SandboxAbort):
        return str(exc)
    msg = str(exc).strip()
    name = type(exc).__name__
    return f"{name}: {msg}" if msg else name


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
    *,
    max_steps: int = 10_000,
) -> dict[str, Any]:
    """Trace a SpaceLang program exclusively inside ``SafeTracedVM``."""
    try:
        if max_steps < 0:
            raise ValueError("max_steps must be non-negative")
        if is_sp:
            program = decode(source)
        elif is_asm:
            program = assemble(source)
        else:
            program = compile_py(source)
        config = SandboxConfig(
            max_steps=max(max_steps, 1),
            max_seconds=_TRACE_MAX_SECONDS,
        )
        vm = SafeTracedVM(program, max_steps=max_steps, config=config)
        vm.run()
        return {
            "ok": True,
            "trace": vm.get_trace(),
            "truncated": vm.truncated,
            "error": None,
        }
    except (Exception, SandboxAbort) as exc:
        return {
            "ok": False,
            "trace": [],
            "truncated": False,
            "error": _format_error(exc),
        }


def canon(program) -> list[tuple[int, tuple]]:
    """Semantic fingerprint of a Program.

    ``Instr.line`` and label tables are excluded, while symbol names referenced
    directly by ``NAME_ARG_OPS`` or indirectly via stack-carried name IDs
    (``CALL_BUILTIN_KW``, ``CALL_OBJ_KW``, ``MAKE_CLOSURE``) are preserved so
    distinct attributes, globals, keyword names, or closure parameter names
    never collide as exact matches.
    """
    reverse_names = {int(name_id): name for name, name_id in program.names.items()}
    stack_names = tuple(sorted(reverse_names.items()))
    result: list[tuple[int, tuple]] = []
    for instr in program.instrs:
        op_int = int(instr.op)
        try:
            op = OP(op_int)
        except ValueError:
            result.append((op_int, tuple(instr.args)))
            continue
        if op in NAME_ARG_OPS and instr.args:
            name_id = int(instr.args[0])
            resolved_name = reverse_names.get(name_id, name_id)
            result.append((op_int, (resolved_name, *instr.args[1:])))
        elif op in _STACK_NAME_OPS:
            result.append((op_int, (*instr.args, stack_names)))
        else:
            result.append((op_int, tuple(instr.args)))
    return result


def convert(source: str, src: str, *, annotate: bool = False) -> dict[str, Any]:
    """Convert one representation into every deterministically derivable one.

    Returns ``{"ok": bool, "texts": {kind: text}, "error": str | None}``. A
    ``py`` destination never appears: it has no rule-based implementation.
    Disassembly is clean `.spasm` by default; pass ``annotate=True`` (or use
    :func:`annotate`) to emit ``; line=... spaces=...`` comments.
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
    except Exception as exc:
        return {"ok": False, "texts": {}, "error": _format_error(exc)}

    texts: dict[str, str] = {}
    try:
        if src != "sp":
            # The name table must be embedded, otherwise the assembly loses
            # every symbol on the way back. Fall back to integer-only source
            # compression (without folding/constant-pooling/DCE) when an
            # integer literal exceeds MAX_LINE.
            try:
                texts["sp"] = encode(program, include_names=True)
            except EncodingError:
                if src not in ("py", "spasm"):
                    raise
                compressed = optimize(
                    program,
                    fold=False,
                    constant_pool=False,
                    dead_code=False,
                    compress_source=True,
                )
                texts["sp"] = encode(compressed, include_names=True)
                program = compressed
        if src != "spasm":
            texts["spasm"] = disassemble(program, annotate=annotate)
    except Exception as exc:
        return {"ok": False, "texts": {}, "error": _format_error(exc)}
    return {"ok": True, "texts": texts, "error": None}


def annotate(spasm_src: str) -> dict[str, Any]:
    """Re-render assembly with the ``; line=... spaces=...`` annotations.

    ``disassemble`` is clean by default; the studio's explicit Annotations
    toggle uses this helper to re-render annotated listings without
    recompiling from a higher-level source.
    """
    try:
        text = disassemble(assemble(spasm_src), annotate=True)
    except Exception as exc:
        return {"ok": False, "text": None, "error": _format_error(exc)}
    return {"ok": True, "text": text, "error": None}


def _describe(entry: tuple[int, tuple]) -> str:
    try:
        op: OP | None = OP(entry[0])
        name = op.name
    except ValueError:
        op = None
        name = str(entry[0])
    args = entry[1]
    if op in _STACK_NAME_OPS and args and isinstance(args[-1], tuple):
        args = args[:-1]
    return name if not args else f"{name} " + " ".join(str(arg) for arg in args)


def _first_difference(want, got) -> dict | None:
    for index, (left, right) in enumerate(zip(want, got)):
        if left != right:
            want_desc = _describe(left)
            got_desc = _describe(right)
            if want_desc == got_desc and left[0] == right[0] and left[1] and right[1]:
                left_names = dict(left[1][-1]) if isinstance(left[1][-1], tuple) else {}
                right_names = dict(right[1][-1]) if isinstance(right[1][-1], tuple) else {}
                diff_ids = sorted(
                    key for key in (set(left_names) | set(right_names))
                    if left_names.get(key) != right_names.get(key)
                )[:4]
                if diff_ids:
                    w_diff = ", ".join(f"{k}={left_names.get(k)!r}" for k in diff_ids)
                    g_diff = ", ".join(f"{k}={right_names.get(k)!r}" for k in diff_ids)
                    want_desc = f"{want_desc} [names: {w_diff}]"
                    got_desc = f"{got_desc} [names: {g_diff}]"
            return {"index": index, "want": want_desc, "got": got_desc}
    if len(want) != len(got):
        if len(want) > len(got):
            return {"index": len(got), "want": "assembly continues", "got": "python ends"}
        return {"index": len(want), "want": "assembly ends", "got": "python continues"}
    return None


def verify_programs(
    want_program,
    got_program,
    *,
    mode: str = "behavioral",
    engine: str = "auto",
    max_steps: int | None = None,
    max_seconds: float | None = None,
    strict_globals: bool = False,
) -> dict[str, Any]:
    """Compare two compiled Programs using exact canonical equality and optional behavioral tests."""
    if mode not in VERIFY_MODES:
        return VerifyReport(
            ok=False,
            error="bad_config",
            detail=f"unsupported verify mode {mode!r}",
        ).to_dict()

    want = canon(want_program)
    got = canon(got_program)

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

    kwargs: dict[str, Any] = {"engine": engine, "strict_globals": strict_globals}
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
    if max_seconds is not None:
        kwargs["max_seconds"] = max_seconds
    report = verify_behavioral(want_program, got_program, **kwargs)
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


def verify_py(
    py_src: str,
    spasm_src: str,
    *,
    mode: str = "behavioral",
    engine: str = "auto",
    max_steps: int | None = None,
    max_seconds: float | None = None,
    strict_globals: bool = False,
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
    except Exception as exc:
        return VerifyReport(
            ok=False,
            error="assembly_unparsable",
            detail=_format_error(exc),
        ).to_dict()
    try:
        got_program = compile_py(py_src)
    except Exception as exc:
        return VerifyReport(
            ok=False,
            error="python_unparsable",
            detail=_format_error(exc),
        ).to_dict()

    return verify_programs(
        want_program,
        got_program,
        mode=mode,
        engine=engine,
        max_steps=max_steps,
        max_seconds=max_seconds,
        strict_globals=strict_globals,
    )


__all__ = [
    "VERIFY_MODES",
    "VerifyReport",
    "trace_program",
    "convert",
    "annotate",
    "verify_programs",
    "verify_py",
    "canon",
]
