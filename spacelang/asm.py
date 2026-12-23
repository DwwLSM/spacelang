from __future__ import annotations

import os
import re

from .compat_v0 import (
    V0_ARITY,
    V0_BUILTIN_REMAP,
    V0_MNEMONICS,
    V0_ONLY_MNEMONICS,
    V0_OP,
    V0_USER_FUNC_BASE,
    lift_v0_instructions,
)
from .errors import ParseError
from .ir import (
    Instr,
    NAME_ARG_OPS,
    OP,
    OPCODE_BY_NAME,
    Program,
    build_program_tables,
)

try:
    from ._spacelang_cpp import assemble_spasm as _native_assemble_spasm
except ImportError:
    _native_assemble_spasm = None


def _native_disabled() -> bool:
    return os.environ.get("SPACELANG_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


MNEMONICS = {name: spec.op for name, spec in OPCODE_BY_NAME.items()}

_NAME_MNEMONICS = frozenset(op.name for op in NAME_ARG_OPS)
_V1_ONLY_MNEMONICS = frozenset({"CALL_USER", "CALL_BUILTIN", "CALL_BUILTIN_KW"})


def _as_int(token: str, line: int) -> int:
    try:
        return int(token, 0)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ParseError(line=line, ip=0, msg=f"invalid integer literal: {token}") from exc


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _parse_string_literal(token: str, line: int) -> list[int]:
    if len(token) < 2 or token[0] != token[-1] or token[0] not in {'"', "'"}:
        raise ParseError(line=line, ip=0, msg=f"invalid string literal: {token}")
    value = token[1:-1]
    out: list[int] = []
    i = 0
    n = len(value)
    while i < n:
        ch = value[i]
        if ch != "\\":
            out.append(ord(ch))
            i += 1
            continue
        if i + 1 >= n:
            raise ParseError(line=line, ip=0, msg=f"unterminated escape in string literal: {token}")
        esc = value[i + 1]
        if esc == "n":
            out.append(0x0A)
            i += 2
        elif esc == "r":
            out.append(0x0D)
            i += 2
        elif esc == "t":
            out.append(0x09)
            i += 2
        elif esc == "\\":
            out.append(0x5C)
            i += 2
        elif esc in {'"', "'"}:
            out.append(ord(esc))
            i += 2
        elif esc == "x":
            hex_part = value[i + 2 : i + 4]
            if len(hex_part) != 2 or not all(c in _HEX_DIGITS for c in hex_part):
                raise ParseError(line=line, ip=0, msg=f"invalid \\x escape in string literal: {token}")
            out.append(int(hex_part, 16))
            i += 4
        elif esc == "u":
            hex_part = value[i + 2 : i + 6]
            if len(hex_part) != 4 or not all(c in _HEX_DIGITS for c in hex_part):
                raise ParseError(line=line, ip=0, msg=f"invalid \\u escape in string literal: {token}")
            cp = int(hex_part, 16)
            if 0xD800 <= cp <= 0xDFFF:
                raise ParseError(line=line, ip=0, msg=f"invalid Unicode scalar value in \\u escape: {token}")
            out.append(cp)
            i += 6
        elif esc == "U":
            hex_part = value[i + 2 : i + 10]
            if len(hex_part) != 8 or not all(c in _HEX_DIGITS for c in hex_part):
                raise ParseError(line=line, ip=0, msg=f"invalid \\U escape in string literal: {token}")
            cp = int(hex_part, 16)
            if cp > 0x10FFFF or 0xD800 <= cp <= 0xDFFF:
                raise ParseError(line=line, ip=0, msg=f"invalid Unicode scalar value in \\U escape: {token}")
            out.append(cp)
            i += 10
        else:
            out.append(ord(esc))
            i += 2
    return out


def _register_name(names: dict[str, int], name: str) -> int:
    existing = names.get(name)
    if existing is not None:
        return existing
    next_id = max(names.values(), default=-1) + 1
    names[name] = next_id
    return next_id


def _split_tokens(text: str, line: int = 0) -> list[str]:
    tokens: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n or text[i] in "#;":
            break
        if text[i] in {'"', "'"}:
            quote = text[i]
            start = i
            i += 1
            closed = False
            while i < n:
                ch = text[i]
                if ch == "\\":
                    if i + 1 >= n:
                        raise ParseError(line=line, ip=0, msg="unterminated string literal")
                    i += 2
                    continue
                if ch == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ParseError(line=line, ip=0, msg="unterminated string literal")
            tokens.append(text[start:i])
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] not in "#;":
            i += 1
        tokens.append(text[start:i])
    return tokens


def _annotated_line(raw: str, fallback: int) -> int:
    match = re.search(r";\s*line=(\d+)\s+spaces=[0-9,]+\s*$", raw)
    if not match:
        return fallback
    digits = match.group(1).lstrip("0") or "0"
    if len(digits) > 10:
        return fallback
    value = int(digits)
    return value if value <= 0x7FFFFFFF else fallback


def _assemble_python(src: str) -> Program:
    names: dict[str, int] = {}
    labels: dict[str, int] = {}
    parsed_lines: list[tuple[str, list[int | str], int, int]] = []
    enddef_markers: list[tuple[int, int]] = []
    saw_v0 = False
    saw_v1 = False
    lines = [line[:-1] if line.endswith("\r") else line for line in src.split("\n")]

    for line_no, raw in enumerate(lines, start=1):
        tokens = _split_tokens(raw.strip(), line_no)
        if not tokens or tokens[0].lower() != ".name":
            continue
        if len(tokens) != 2 or "=" not in tokens[1]:
            raise ParseError(line=line_no, ip=0, msg="invalid .name syntax; expected .name NAME=ID")
        name, separator, raw_id = tokens[1].partition("=")
        if not name or not separator:
            raise ParseError(line=line_no, ip=0, msg="invalid .name syntax; expected .name NAME=ID")
        name_id = _as_int(raw_id, line_no)
        if name_id < 0 or name in names or name_id in names.values():
            raise ParseError(line=line_no, ip=0, msg="duplicate or negative .name entry")
        names[name] = name_id

    for line_no, raw in enumerate(lines, start=1):
        source_line = _annotated_line(raw, line_no)
        text = raw.strip()
        if not text:
            continue
        tokens = _split_tokens(text, line_no)
        if not tokens:
            continue
        directive = tokens[0].lower()
        if directive == ".label":
            if len(tokens) != 2:
                raise ParseError(line=line_no, ip=0, msg="invalid label syntax")
            if tokens[1] in labels:
                raise ParseError(line=line_no, ip=len(parsed_lines), msg=f"duplicate label: {tokens[1]}")
            labels[tokens[1]] = len(parsed_lines)
            continue
        if directive == ".name":
            continue
        if directive == ".enddef":
            if len(tokens) != 1:
                raise ParseError(line=line_no, ip=len(parsed_lines), msg="invalid .enddef syntax")
            enddef_markers.append((len(parsed_lines), line_no))
            continue

        mnemonic = tokens[0].upper()
        if mnemonic not in OPCODE_BY_NAME and mnemonic not in V0_MNEMONICS:
            raise ParseError(line=line_no, ip=0, msg=f"unknown mnemonic: {mnemonic}")

        args: list[int | str] = []
        has_string_literal = False
        for token in tokens[1:]:
            if len(token) >= 2 and token[0] in {"'", '"'} and token[-1] == token[0]:
                if mnemonic != "PUSH_STR":
                    raise ParseError(line=line_no, ip=0, msg="string literal allowed only for PUSH_STR")
                args.extend(_parse_string_literal(token, line_no))
                has_string_literal = True
                continue
            try:
                value: int | str = int(token, 0)
            except ValueError:
                if mnemonic in _NAME_MNEMONICS:
                    value = _register_name(names, token)
                else:
                    value = token
            args.append(value)

        if mnemonic == "PUSH_STR":
            if not has_string_literal and not args:
                raise ParseError(line=line_no, ip=0, msg="PUSH_STR requires a string literal")
            args = [len(args), *args]
        elif mnemonic in V0_ONLY_MNEMONICS:
            saw_v0 = True
            expected = V0_ARITY[V0_MNEMONICS[mnemonic]]
            if len(args) != expected:
                raise ParseError(line=line_no, ip=0, msg=f"invalid argument count for {mnemonic}")
        elif mnemonic in _V1_ONLY_MNEMONICS:
            saw_v1 = True
            expected = len(OPCODE_BY_NAME[mnemonic].arg_kinds)
            if len(args) != expected:
                raise ParseError(line=line_no, ip=0, msg=f"invalid argument count for {mnemonic}")
        elif mnemonic == "INDEX":
            if len(args) == 0:
                saw_v1 = True
            elif len(args) == 1:
                saw_v0 = True
            else:
                raise ParseError(line=line_no, ip=0, msg="invalid argument count for INDEX")
        elif mnemonic == "MAKE_CLOSURE":
            if len(args) == 8:
                saw_v1 = True
            elif len(args) == 3:
                saw_v0 = True
            else:
                raise ParseError(line=line_no, ip=0, msg="invalid argument count for MAKE_CLOSURE")
        else:
            expected = len(OPCODE_BY_NAME[mnemonic].arg_kinds)
            if len(args) != expected:
                raise ParseError(line=line_no, ip=0, msg=f"invalid argument count for {mnemonic}")
            if mnemonic == "DEF" and isinstance(args[0], int):
                if args[0] >= V0_USER_FUNC_BASE:
                    saw_v0 = True
                else:
                    saw_v1 = True
            elif (
                mnemonic == "CALL_BUILTIN_EX"
                and isinstance(args[0], int)
                and args[0] in V0_BUILTIN_REMAP
            ):
                saw_v0 = True

        parsed_lines.append((mnemonic, args, source_line, line_no))

    if saw_v0 and saw_v1:
        raise ParseError(
            line=0,
            ip=0,
            msg="cannot mix legacy v0 and v1 mnemonics in the same assembly file",
        )

    resolved: list[tuple[str, list[int], int]] = []
    for ip, (mnemonic, raw_args, source_line, _raw_line) in enumerate(parsed_lines):
        int_args: list[int] = []
        for arg in raw_args:
            if isinstance(arg, str):
                if arg not in labels:
                    raise ParseError(line=source_line, ip=ip, msg=f"undefined label: {arg}")
                int_args.append(labels[arg])
            else:
                if arg < 0 and mnemonic != "PUSH_INT":
                    raise ParseError(
                        line=source_line,
                        ip=ip,
                        msg=f"negative argument {arg!r} not allowed for {mnemonic}",
                    )
                int_args.append(arg)
        resolved.append((mnemonic, int_args, source_line))

    definitions = [idx for idx, (mnemonic, _, _) in enumerate(resolved) if mnemonic == "DEF"]
    valid_enddef_positions: set[int] = set()
    for position, def_ip in enumerate(definitions):
        next_def = definitions[position + 1] if position + 1 < len(definitions) else len(resolved)
        end_ip = next(
            (idx for idx in range(def_ip + 1, next_def) if resolved[idx][0] == "HALT"),
            next_def,
        )
        valid_enddef_positions.add(end_ip)
    seen_enddefs: set[int] = set()
    for marker_ip, line_no in enddef_markers:
        if marker_ip not in valid_enddef_positions or marker_ip in seen_enddefs:
            raise ParseError(line=line_no, ip=marker_ip, msg=".enddef does not match a DEF boundary")
        seen_enddefs.add(marker_ip)

    if saw_v0:
        raw_v0 = [
            (V0_MNEMONICS[mnemonic], args, source_line)
            for mnemonic, args, source_line in resolved
        ]
        if raw_v0 and raw_v0[-1][0] != V0_OP.HALT:
            raw_v0.append((V0_OP.HALT, [], 0))
        return lift_v0_instructions(raw_v0, names=names, labels=labels)

    instrs = [
        Instr(OPCODE_BY_NAME[mnemonic].op, args, line=source_line)
        for mnemonic, args, source_line in resolved
    ]
    if instrs and instrs[-1].op != OP.HALT:
        instrs.append(Instr(OP.HALT))
    funcs, try_table = build_program_tables(instrs, min_func_id=0)
    return Program(
        instrs=instrs,
        names=names,
        labels=labels,
        funcs=funcs,
        try_table=try_table,
    )


def assemble(src: str) -> Program:
    if _native_assemble_spasm is not None and not _native_disabled():
        try:
            return _native_assemble_spasm(src)
        except Exception as exc:  # noqa: BLE001 - transparent fallback to reference impl
            if isinstance(exc, MemoryError):
                raise
    return _assemble_python(src)


__all__ = ["assemble", "MNEMONICS"]
