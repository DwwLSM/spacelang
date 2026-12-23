"""Headless CLI helpers for AI-driven automated testing and inspection.

Provides structured JSON output (``schema_version: 1``) and semantic exit codes
for ``spacelang verify``, ``spacelang trace``, ``spacelang opt-report``, and
``spacelang convert``.

Exit code contract:
    0  Success / verified equivalent
    1  Semantic mismatch / runtime error / optimizer verification divergence
    2  CLI usage, invalid arguments, or missing file
    3  Parse, compile, assembly, or decode error
    4  Unverifiable, sandbox resource/time limit, or trace step limit exceeded
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import difflib
from io import StringIO
import json
from pathlib import Path
import sys
from typing import Any

from .asm import assemble
from .compress import unpack_bytes
from .disasm import disassemble
from .encoder import encode
from .equivalence import DEFAULT_MAX_SECONDS, DEFAULT_MAX_STEPS, select_backend
from .errors import EncodingError, SandboxAbort
from .ir import Program
from .lexer import tokenize
from .parser import parse
from .peephole import optimize
from .pyfront import compile_py
from .vm_trace import SafeTracedVM, _UnsafeTracedVM
from .web_bridge import annotate, convert, verify_programs

SCHEMA_VERSION = 1

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2
EXIT_PARSE = 3
EXIT_LIMIT = 4

_EXT_TO_FORMAT = {
    ".py": "py",
    ".spasm": "asm",
    ".asm": "asm",
    ".sp": "sp",
    ".spz": "spz",
}


class CLIUsageError(Exception):
    """Raised on invalid CLI arguments or unreadable input paths (exit 2)."""


class CLIParseError(Exception):
    """Raised when input source cannot be compiled, assembled, or decoded (exit 3)."""


def _emit_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def _detect_format(path_str: str, fmt: str) -> str:
    if fmt != "auto":
        if fmt not in ("py", "asm", "sp", "spz"):
            raise CLIUsageError(f"unsupported format {fmt!r}")
        return fmt
    if path_str == "-":
        raise CLIUsageError("explicit format is required when reading from stdin ('-')")
    suffix = Path(path_str).suffix.lower()
    detected = _EXT_TO_FORMAT.get(suffix)
    if detected is None:
        raise CLIUsageError(
            f"cannot infer source format from extension {suffix!r}; pass an explicit format flag"
        )
    return detected


def _read_text_and_program(path_str: str, fmt: str = "auto") -> tuple[Program, str, str]:
    """Load a SpaceLang source (``.py``, ``.spasm``, ``.sp``, ``.spz``, or ``-``).

    Returns ``(program, normalized_format, raw_text)``.
    """
    resolved_fmt = _detect_format(path_str, fmt)
    sidecar_path: Path | None = None

    if path_str == "-":
        try:
            if resolved_fmt == "spz":
                raw_bytes = sys.stdin.buffer.read()
                text = unpack_bytes(raw_bytes).decode("ascii")
            else:
                text = sys.stdin.read()
        except UnicodeDecodeError as exc:
            raise CLIParseError(f"failed to decode stdin: {exc}") from exc
        except OSError as exc:
            raise CLIUsageError(f"cannot read stdin: {exc}") from exc
        except Exception as exc:
            raise CLIParseError(f"failed to unpack stdin: {exc}") from exc
    else:
        path = Path(path_str)
        if not path.is_file():
            raise CLIUsageError(f"file not found: {path}")
        try:
            if resolved_fmt == "spz":
                text = unpack_bytes(path.read_bytes()).decode("ascii")
                sidecar_path = path.with_suffix(".names.json")
            elif resolved_fmt == "sp":
                text = path.read_bytes().decode("ascii")
                sidecar_path = path.with_suffix(".names.json")
            else:
                text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise CLIParseError(f"failed to decode {path}: {exc}") from exc
        except OSError as exc:
            raise CLIUsageError(f"cannot read {path}: {exc}") from exc
        except Exception as exc:
            raise CLIParseError(f"failed to unpack {path}: {exc}") from exc

    try:
        if resolved_fmt == "py":
            program = compile_py(text, path_str)
        elif resolved_fmt == "asm":
            program = assemble(text)
        else:
            program = parse(tokenize(text))
            if sidecar_path is not None and sidecar_path.is_file() and not program.names:
                names = json.loads(sidecar_path.read_text(encoding="utf-8"))
                if not isinstance(names, dict) or any(
                    not isinstance(k, str) or not isinstance(v, int)
                    for k, v in names.items()
                ):
                    raise CLIParseError(f"invalid sidecar name table: {sidecar_path}")
                program.names = names
    except CLIParseError:
        raise
    except Exception as exc:
        raise CLIParseError(f"{type(exc).__name__}: {exc}") from exc

    normalized = "sp" if resolved_fmt == "spz" else resolved_fmt
    return program, normalized, text


@contextmanager
def _redirect_stdin_text(text: str | None):
    if text is None:
        yield
        return
    original = sys.stdin
    sys.stdin = StringIO(text)
    try:
        yield
    finally:
        sys.stdin = original


def _parse_slice(spec: str) -> tuple[int | None, int | None]:
    parts = spec.split(":")
    if len(parts) != 2:
        raise CLIUsageError(f"invalid --slice {spec!r}; expected START:END")
    try:
        start = int(parts[0]) if parts[0].strip() else None
        end = int(parts[1]) if parts[1].strip() else None
    except ValueError as exc:
        raise CLIUsageError(f"invalid --slice {spec!r}; indices must be integers") from exc
    return start, end


def _verify_exit_code(report: dict[str, Any]) -> int:
    if report.get("ok"):
        return EXIT_OK
    err = str(report.get("error") or "")
    if err == "bad_config":
        return EXIT_USAGE
    if err.endswith("_unparsable"):
        return EXIT_PARSE
    if err.startswith("not_verifiable"):
        return EXIT_LIMIT
    return EXIT_FAIL


def run_verify(args: argparse.Namespace) -> int:
    """Handle ``spacelang verify <candidate> <target>``."""
    if args.candidate == "-" and args.target == "-":
        msg = "candidate and target cannot both be stdin ('-')"
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
        else:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_USAGE

    try:
        cand_prog, cand_fmt, _ = _read_text_and_program(args.candidate, args.cand_format)
    except CLIUsageError as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CLIParseError as exc:
        if args.json:
            _emit_json({
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": "candidate_unparsable",
                "detail": str(exc),
                "candidate": args.candidate,
                "target": args.target,
            })
        else:
            print(f"candidate parse error: {exc}", file=sys.stderr)
        return EXIT_PARSE

    try:
        target_prog, target_fmt, _ = _read_text_and_program(args.target, args.target_format)
    except CLIUsageError as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CLIParseError as exc:
        if args.json:
            _emit_json({
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": "target_unparsable",
                "detail": str(exc),
                "candidate": args.candidate,
                "target": args.target,
            })
        else:
            print(f"target parse error: {exc}", file=sys.stderr)
        return EXIT_PARSE

    try:
        report = verify_programs(
            target_prog,
            cand_prog,
            mode=args.mode,
            engine=args.engine,
            max_steps=args.max_steps,
            max_seconds=args.max_seconds,
            strict_globals=args.strict_globals,
        )
    except (ImportError, ValueError) as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    payload = {
        "schema_version": SCHEMA_VERSION,
        "mode": args.mode,
        "candidate": args.candidate,
        "candidate_format": cand_fmt,
        "target": args.target,
        "target_format": target_fmt,
        **report,
    }
    code = _verify_exit_code(report)

    if args.json:
        _emit_json(payload)
    else:
        if report.get("ok"):
            kind = report.get("verification")
            beh = report.get("behavioral") or {}
            extra = (
                f" ({beh.get('cases_passed', 0)}/{beh.get('cases_run', 0)} cases, engine={beh.get('engine')})"
                if kind == "behavioral"
                else ""
            )
            print(f"OK [{kind}]{extra}")
        else:
            print(f"FAIL [{report.get('error')}]: {report.get('detail') or 'mismatch'}")
            if report.get("counterexample"):
                print(f"  counterexample: {json.dumps(report['counterexample'], ensure_ascii=False)}")
            elif report.get("first"):
                first = report["first"]
                print(f"  first diff @ ip {first['index']}: want {first['want']!r}, got {first['got']!r}")
    return code


def run_trace(args: argparse.Namespace) -> int:
    """Handle ``spacelang trace <source>``."""
    selectors = sum(
        1 for opt in (args.step is not None, args.slice is not None, args.tail is not None) if opt
    )
    if selectors > 1:
        msg = "--step, --slice, and --tail are mutually exclusive"
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
        else:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_USAGE
    if args.max_steps < 0:
        msg = "--max-steps must be non-negative"
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
        else:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_USAGE
    if args.tail is not None and args.tail < 0:
        msg = "--tail must be non-negative"
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
        else:
            print(f"error: {msg}", file=sys.stderr)
        return EXIT_USAGE

    slice_bounds: tuple[int | None, int | None] | None = None
    if args.slice is not None:
        try:
            slice_bounds = _parse_slice(args.slice)
        except CLIUsageError as exc:
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
            else:
                print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE

    stdin_text: str | None = None
    if args.stdin is not None:
        stdin_path = Path(args.stdin)
        if not stdin_path.is_file():
            msg = f"stdin file not found: {stdin_path}"
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
            else:
                print(f"error: {msg}", file=sys.stderr)
            return EXIT_USAGE
        try:
            stdin_text = stdin_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            msg = f"failed to decode stdin file {stdin_path}: {exc}"
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "parse_error", "detail": msg})
            else:
                print(f"parse error: {msg}", file=sys.stderr)
            return EXIT_PARSE
        except OSError as exc:
            msg = f"cannot read stdin file {stdin_path}: {exc}"
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
            else:
                print(f"error: {msg}", file=sys.stderr)
            return EXIT_USAGE

    try:
        program, fmt, _ = _read_text_and_program(args.source, args.format)
    except CLIUsageError as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CLIParseError as exc:
        if args.json:
            _emit_json({
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": "parse_error",
                "detail": str(exc),
                "source": args.source,
            })
        else:
            print(f"parse error: {exc}", file=sys.stderr)
        return EXIT_PARSE

    allow_unsafe = bool(getattr(args, "allow_unsafe", False))
    if allow_unsafe:
        vm: _UnsafeTracedVM | SafeTracedVM = _UnsafeTracedVM(
            program,
            max_steps=args.max_steps,
            include_heap=not args.compact,
        )
    else:
        stdin_lines = tuple(stdin_text.splitlines()) if stdin_text is not None else ()
        vm = SafeTracedVM(
            program,
            max_steps=args.max_steps,
            include_heap=not args.compact,
            stdin_lines=stdin_lines,
        )
    vm.globals_["__file__"] = args.source
    vm.globals_["__argv__"] = [args.source]
    runtime_error: str | None = None
    abort_code: str | None = None
    with _redirect_stdin_text(stdin_text if allow_unsafe else None):
        try:
            vm.run()
        except SandboxAbort as abort:
            abort_code = abort.code
            runtime_error = f"SandboxAbort({abort.code}): {abort}"
        except SystemExit as exc:
            runtime_error = f"SystemExit: {exc.code}"
        except Exception as exc:
            runtime_error = f"{type(exc).__name__}: {exc}"

    full_trace = vm.get_trace()
    total_steps = len(full_trace)
    if args.step is not None:
        if -total_steps <= args.step < total_steps:
            selected = [full_trace[args.step]]
        else:
            selected = []
    elif slice_bounds is not None:
        selected = full_trace[slice(slice_bounds[0], slice_bounds[1])]
    elif args.tail is not None:
        selected = full_trace[-args.tail:] if args.tail > 0 else []
    else:
        selected = full_trace

    if args.compact:
        selected = [
            {key: value for key, value in entry.items() if key != "heap"}
            for entry in selected
        ]

    ok = (not vm.truncated) and (runtime_error is None)
    if vm.truncated or abort_code is not None:
        exit_code = EXIT_LIMIT
    elif runtime_error is not None:
        exit_code = EXIT_FAIL
    else:
        exit_code = EXIT_OK

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ok": ok,
        "source": args.source,
        "format": fmt,
        "sandboxed": not allow_unsafe,
        "total_steps": total_steps,
        "shown_steps": len(selected),
        "truncated": vm.truncated,
        "max_steps": args.max_steps,
        "output": vm.get_output(),
        "error": runtime_error,
        "trace": selected,
    }
    if abort_code is not None:
        payload["abort_code"] = abort_code
    if args.json:
        _emit_json(payload)
    else:
        for entry in selected:
            arg_str = "" if entry["arg"] is None else f" {entry['arg']}"
            stack_repr = ", ".join(item["repr"] for item in entry["operand_stack"][-6:])
            err_part = f"  ERROR: {entry['error']}" if entry["error"] else ""
            print(
                f"#{entry['step']:<5} ip={entry['ip']:<4} {entry['opcode']}{arg_str:<10} "
                f"stack=[{stack_repr}]{err_part}"
            )
        if vm.truncated:
            print(f"[truncated at max_steps={args.max_steps}]", file=sys.stderr)
        elif runtime_error is not None:
            print(f"[runtime error] {runtime_error}", file=sys.stderr)
    return exit_code


def _measure_sp_bytes(program: Program) -> tuple[int | None, str | None]:
    try:
        return len(encode(program, include_names=True).encode("ascii")), None
    except EncodingError as exc:
        return None, str(exc)


def _pct_change(before: int | None, after: int | None) -> float | None:
    if before is None or after is None or before == 0:
        return None
    return round((after - before) * 100.0 / before, 2)


def run_opt_report(args: argparse.Namespace) -> int:
    """Handle ``spacelang opt-report <source>``."""
    try:
        initial, fmt, _ = _read_text_and_program(args.source, args.format)
    except CLIUsageError as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CLIParseError as exc:
        if args.json:
            _emit_json({
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": "parse_error",
                "detail": str(exc),
                "source": args.source,
            })
        else:
            print(f"parse error: {exc}", file=sys.stderr)
        return EXIT_PARSE

    initial_instrs = len(initial.instrs)
    initial_bytes, initial_enc_err = _measure_sp_bytes(initial)

    pass_plan = [
        ("fold", not args.no_fold, {"fold": True, "dead_code": False, "constant_pool": False, "compress_source": False}),
        ("dead_code", not args.no_dce, {"fold": False, "dead_code": True, "constant_pool": False, "compress_source": False}),
        ("constant_pool", not args.no_const_pool, {"fold": False, "dead_code": False, "constant_pool": True, "compress_source": False}),
        ("compress_source", bool(args.compress_source), {"fold": False, "dead_code": False, "constant_pool": False, "compress_source": True}),
    ]

    current = initial
    cur_instrs = initial_instrs
    cur_bytes = initial_bytes
    passes: list[dict[str, Any]] = []
    for name, enabled, flags in pass_plan:
        if not enabled:
            continue
        nxt = optimize(current, **flags)
        nxt_instrs = len(nxt.instrs)
        nxt_bytes, nxt_enc_err = _measure_sp_bytes(nxt)
        passes.append({
            "pass": name,
            "instrs_before": cur_instrs,
            "instrs_after": nxt_instrs,
            "instrs_delta": nxt_instrs - cur_instrs,
            "sp_bytes_before": cur_bytes,
            "sp_bytes_after": nxt_bytes,
            "sp_bytes_delta": (nxt_bytes - cur_bytes) if (cur_bytes is not None and nxt_bytes is not None) else None,
            "sp_encoding_error": nxt_enc_err,
        })
        current = nxt
        cur_instrs = nxt_instrs
        cur_bytes = nxt_bytes

    final_bytes, final_enc_err = _measure_sp_bytes(current)

    bench_steps: dict[str, Any] | None = None
    exit_code = EXIT_OK
    if args.bench_steps:
        try:
            backend = select_backend(args.engine)
            before_out = backend.run_toplevel(initial, max_steps=args.max_steps, max_seconds=args.max_seconds)
            after_out = backend.run_toplevel(current, max_steps=args.max_steps, max_seconds=args.max_seconds)
        except (ImportError, ValueError) as exc:
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
            else:
                print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        bench_steps = {
            "engine": backend.name,
            "before_ok": before_out.ok,
            "after_ok": after_out.ok,
            "steps_before": before_out.steps,
            "steps_after": after_out.steps,
            "steps_delta": after_out.steps - before_out.steps,
            "steps_pct": _pct_change(before_out.steps, after_out.steps),
            "before_abort": before_out.abort_code,
            "after_abort": after_out.abort_code,
        }
        if not before_out.ok or not after_out.ok:
            if before_out.abort_code or after_out.abort_code:
                exit_code = EXIT_LIMIT
            else:
                exit_code = EXIT_FAIL

    verification: dict[str, Any] | None = None
    if args.verify:
        try:
            verification = verify_programs(
                initial,
                current,
                mode="behavioral",
                engine=args.engine,
                max_steps=args.max_steps,
                max_seconds=args.max_seconds,
            )
        except (ImportError, ValueError) as exc:
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
            else:
                print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        verify_rc = _verify_exit_code(verification)
        if verify_rc != EXIT_OK:
            exit_code = verify_rc

    diff_text: str | None = None
    if args.diff:
        annotate_diff = bool(getattr(args, "annotate", False))
        before_lines = disassemble(initial, annotate=annotate_diff).splitlines()
        after_lines = disassemble(current, annotate=annotate_diff).splitlines()
        diff_text = "\n".join(
            difflib.unified_diff(
                before_lines,
                after_lines,
                fromfile="before.spasm",
                tofile="after.spasm",
                lineterm="",
            )
        )

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ok": exit_code == EXIT_OK,
        "source": args.source,
        "format": fmt,
        "before": {
            "instructions": initial_instrs,
            "sp_bytes": initial_bytes,
            "sp_encoding_error": initial_enc_err,
        },
        "after": {
            "instructions": len(current.instrs),
            "sp_bytes": final_bytes,
            "sp_encoding_error": final_enc_err,
        },
        "summary": {
            "instrs_delta": len(current.instrs) - initial_instrs,
            "instrs_pct": _pct_change(initial_instrs, len(current.instrs)),
            "sp_bytes_delta": (final_bytes - initial_bytes) if (initial_bytes is not None and final_bytes is not None) else None,
            "sp_bytes_pct": _pct_change(initial_bytes, final_bytes),
        },
        "passes": passes,
    }
    if bench_steps is not None:
        payload["bench_steps"] = bench_steps
    if verification is not None:
        payload["verification"] = verification
    if diff_text is not None:
        payload["diff"] = diff_text

    if args.json:
        _emit_json(payload)
    else:
        pct_val = payload["summary"]["instrs_pct"]
        pct_str = f"{pct_val}%" if pct_val is not None else "n/a"
        print(
            f"opt-report ({args.source}): "
            f"instrs {initial_instrs} -> {len(current.instrs)} ({pct_str}), "
            f"sp_bytes {initial_bytes} -> {final_bytes}"
        )
        for item in passes:
            print(
                f"  {item['pass']:<16} instrs {item['instrs_before']} -> {item['instrs_after']} "
                f"({item['instrs_delta']:+d})  sp_bytes {item['sp_bytes_before']} -> {item['sp_bytes_after']}"
            )
        if bench_steps is not None:
            print(
                f"  dynamic steps    {bench_steps['steps_before']} -> {bench_steps['steps_after']} "
                f"({bench_steps['steps_delta']:+d}, engine={bench_steps['engine']})"
            )
        if verification is not None:
            status = f"OK ({verification['verification']})" if verification["ok"] else f"FAIL ({verification['error']})"
            print(f"  verify           {status}")
        if diff_text:
            print(diff_text)
    return exit_code


def run_convert(args: argparse.Namespace) -> int:
    """Handle ``spacelang convert <source>``."""
    try:
        _, fmt, text = _read_text_and_program(args.source, args.src_format)
    except CLIUsageError as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CLIParseError as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "parse_error", "detail": str(exc)})
        else:
            print(f"parse error: {exc}", file=sys.stderr)
        return EXIT_PARSE

    src_kind = "spasm" if fmt == "asm" else fmt
    if args.annotate and src_kind == "spasm" and args.to == "spasm":
        ann = annotate(text)
        if not ann["ok"]:
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "parse_error", "detail": ann["error"]})
            else:
                print(ann["error"], file=sys.stderr)
            return EXIT_PARSE
        texts = {"spasm": ann["text"]}
    else:
        res = convert(text, src_kind, annotate=args.annotate)
        if not res["ok"]:
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "convert_error", "detail": res["error"]})
            else:
                print(res["error"], file=sys.stderr)
            return EXIT_PARSE
        all_texts = dict(res["texts"])
        if src_kind == "spasm" and args.to in ("spasm", "all"):
            if args.annotate:
                ann = annotate(text)
                all_texts["spasm"] = ann["text"] if ann["ok"] else text
            else:
                all_texts["spasm"] = text
        elif src_kind == "sp" and args.to in ("sp", "all"):
            all_texts["sp"] = text
        if args.to == "all":
            texts = all_texts
        else:
            if args.to not in all_texts:
                msg = f"cannot convert {src_kind!r} to {args.to!r}"
                if args.json:
                    _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
                else:
                    print(f"error: {msg}", file=sys.stderr)
                return EXIT_USAGE
            texts = {args.to: all_texts[args.to]}

    if args.output is not None:
        if len(texts) != 1:
            msg = "-o/--output requires --to sp or --to spasm (not --to all)"
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
            else:
                print(f"error: {msg}", file=sys.stderr)
            return EXIT_USAGE
        only_text = next(iter(texts.values()))
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(only_text, encoding="utf-8")
        except OSError as exc:
            msg = f"cannot write {args.output}: {exc}"
            if args.json:
                _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": msg})
            else:
                print(f"error: {msg}", file=sys.stderr)
            return EXIT_USAGE

    if args.json:
        _emit_json({
            "schema_version": SCHEMA_VERSION,
            "ok": True,
            "source": args.source,
            "from": src_kind,
            "texts": texts,
            "output": str(args.output) if args.output is not None else None,
        })
    elif args.output is None:
        if len(texts) == 1:
            sys.stdout.write(next(iter(texts.values())))
        else:
            for kind, body in texts.items():
                sys.stdout.write(f"=== {kind} ===\n{body}\n")
    return EXIT_OK


def register_subcommands(commands: argparse._SubParsersAction) -> None:
    """Attach headless AI-ready subcommands to the root CLI parser."""
    verify_cmd = commands.add_parser(
        "verify",
        help="verify semantic equivalence between two SpaceLang programs (.py/.spasm/.sp/.spz)",
    )
    verify_cmd.add_argument("candidate", help="candidate program path (or '-' for stdin)")
    verify_cmd.add_argument("target", help="reference/target program path (or '-' for stdin)")
    verify_cmd.add_argument("--mode", choices=("behavioral", "exact"), default="behavioral")
    verify_cmd.add_argument("--engine", choices=("auto", "py", "cpp"), default="auto")
    verify_cmd.add_argument("--cand-format", choices=("auto", "py", "asm", "sp", "spz"), default="auto")
    verify_cmd.add_argument("--target-format", choices=("auto", "py", "asm", "sp", "spz"), default="auto")
    verify_cmd.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    verify_cmd.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS)
    verify_cmd.add_argument("--strict-globals", action="store_true")
    verify_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    trace_cmd = commands.add_parser(
        "trace",
        help="run step-by-step execution trace on a SpaceLang program",
    )
    trace_cmd.add_argument("source", help="program path (or '-' for stdin)")
    trace_cmd.add_argument("--format", choices=("auto", "py", "asm", "sp", "spz"), default="auto")
    trace_cmd.add_argument("--max-steps", type=int, default=10_000)
    trace_cmd.add_argument("--step", type=int, default=None, help="emit only step K (supports negative index)")
    trace_cmd.add_argument("--slice", default=None, help="emit steps START:END")
    trace_cmd.add_argument("--tail", type=int, default=None, help="emit only the last N steps")
    trace_cmd.add_argument("--compact", action="store_true", help="omit heap snapshots from trace steps")
    trace_cmd.add_argument("--stdin", default=None, help="file supplying deterministic stdin lines")
    trace_cmd.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="run trace on the unsandboxed VM (trusted local debugging only)",
    )
    trace_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    opt_cmd = commands.add_parser(
        "opt-report",
        help="report per-pass peephole optimization metrics and optional equivalence check",
    )
    opt_cmd.add_argument("source", help="program path (or '-' for stdin)")
    opt_cmd.add_argument("--format", choices=("auto", "py", "asm", "sp", "spz"), default="auto")
    opt_cmd.add_argument("--no-fold", action="store_true")
    opt_cmd.add_argument("--no-dce", action="store_true")
    opt_cmd.add_argument("--no-const-pool", action="store_true")
    opt_cmd.add_argument("--compress-source", action="store_true")
    opt_cmd.add_argument("--diff", action="store_true", help="include unified .spasm diff")
    opt_cmd.add_argument("--annotate", action="store_true", help="include ; line=... spaces=... annotations in --diff")
    opt_cmd.add_argument("--verify", action="store_true", help="verify before/after semantic equivalence")
    opt_cmd.add_argument("--bench-steps", action="store_true", help="measure dynamic executed steps before/after")
    opt_cmd.add_argument("--engine", choices=("auto", "py", "cpp"), default="auto")
    opt_cmd.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    opt_cmd.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS)
    opt_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    conv_cmd = commands.add_parser(
        "convert",
        help="convert deterministically between .py, .spasm, and .sp",
    )
    conv_cmd.add_argument("source", help="program path (or '-' for stdin)")
    conv_cmd.add_argument("--from", dest="src_format", choices=("auto", "py", "asm", "sp", "spz"), default="auto")
    conv_cmd.add_argument("--to", choices=("sp", "spasm", "all"), default="all")
    conv_cmd.add_argument("--annotate", action="store_true", help="emit ; line=... spaces=... annotations in .spasm output")
    conv_cmd.add_argument("-o", "--output", type=Path, default=None)
    conv_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")

    aot_cmd = commands.add_parser(
        "aot",
        help="ahead-of-time compile a SpaceLang program to C++ / native executable / CPython extension",
    )
    aot_cmd.add_argument("source", help="program path (or '-' for stdin)")
    aot_cmd.add_argument("-o", "--output", type=Path, default=None, help="output executable or extension path")
    aot_cmd.add_argument("--format", choices=("auto", "py", "asm", "sp", "spz"), default="auto")
    aot_cmd.add_argument("--target", choices=("standalone", "pyext"), default="standalone")
    aot_cmd.add_argument("--int-mode", choices=("checked", "fast-i64"), default="checked")
    aot_cmd.add_argument("--std", choices=("c++20", "c++23"), default="c++20")
    aot_cmd.add_argument("--O", dest="opt_level", type=int, choices=(0, 1, 2, 3), default=2)
    aot_cmd.add_argument("--emit-cpp", type=Path, default=None, help="write generated C++ source to PATH")
    aot_cmd.add_argument("--no-optimize", action="store_true", help="skip Core IR peephole optimization")
    aot_cmd.add_argument("--module-name", default=None, help="extension module name for --target=pyext")
    aot_cmd.add_argument("--cxx", default=None, help="explicit C++ compiler executable path")
    aot_cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")


def run_aot(args: argparse.Namespace) -> int:
    from .aot import AOTError, AOTOptions, build_aot, default_output_path

    try:
        program, fmt, _ = _read_text_and_program(args.source, args.format)
    except CLIUsageError as exc:
        if args.json:
            _emit_json({"schema_version": SCHEMA_VERSION, "ok": False, "error": "bad_config", "detail": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except CLIParseError as exc:
        if args.json:
            _emit_json({
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": "parse_error",
                "detail": str(exc),
                "source": args.source,
            })
        else:
            print(f"parse error: {exc}", file=sys.stderr)
        return EXIT_PARSE

    out_path = args.output
    if out_path is None and args.emit_cpp is None:
        stem = "a_out" if args.source == "-" else Path(args.source).stem
        out_dir = Path.cwd() if args.source == "-" else Path(args.source).resolve().parent
        out_path = default_output_path(stem, args.target, out_dir)

    opts = AOTOptions(
        target=args.target,
        int_mode=args.int_mode,
        std=args.std,
        opt_level=args.opt_level,
        optimize_ir=not args.no_optimize,
        emit_cpp_path=args.emit_cpp,
        output_path=out_path,
        module_name=args.module_name,
        cxx=args.cxx,
    )
    try:
        result = build_aot(program, opts)
    except AOTError as exc:
        if args.json:
            _emit_json({
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": "aot_error",
                "detail": str(exc),
                "source": args.source,
                "target": args.target,
            })
        else:
            print(f"aot error: {exc}", file=sys.stderr)
        return EXIT_FAIL
    except OSError as exc:
        if args.json:
            _emit_json({
                "schema_version": SCHEMA_VERSION,
                "ok": False,
                "error": "bad_config",
                "detail": str(exc),
                "source": args.source,
                "target": args.target,
            })
        else:
            print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    payload = {
        "schema_version": SCHEMA_VERSION,
        "ok": True,
        "source": args.source,
        "format": fmt,
        **result.to_dict(),
    }
    if args.json:
        _emit_json(payload)
    else:
        if result.output_path is not None:
            print(
                f"built {result.output_path} ({result.target}, {result.int_mode}, {result.std}) "
                f"in {result.compile_seconds:.2f}s "
                f"[unboxed_funcs={result.unboxed_functions}, unboxed_loops={result.unboxed_range_loops}]"
            )
        elif result.cpp_path is not None:
            print(f"emitted {result.cpp_path} ({result.target}, {result.int_mode}, {result.std})")
    return EXIT_OK


def dispatch_subcommand(args: argparse.Namespace) -> int | None:
    if args.command == "verify":
        return run_verify(args)
    if args.command == "trace":
        return run_trace(args)
    if args.command == "opt-report":
        return run_opt_report(args)
    if args.command == "convert":
        return run_convert(args)
    if args.command == "aot":
        return run_aot(args)
    return None


__all__ = [
    "EXIT_FAIL",
    "EXIT_LIMIT",
    "EXIT_OK",
    "EXIT_PARSE",
    "EXIT_USAGE",
    "SCHEMA_VERSION",
    "dispatch_subcommand",
    "register_subcommands",
    "run_aot",
    "run_convert",
    "run_opt_report",
    "run_trace",
    "run_verify",
]
