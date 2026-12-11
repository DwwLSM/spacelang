from __future__ import annotations

import json

from .compat_v0 import parse_v0_tokens
from .errors import ParseError
from .ir import (
    ArgKind,
    Instr,
    NAME_TABLE_MARKER,
    OP,
    OPCODE_BY_ID,
    Program,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
    build_program_tables,
    decode_zigzag,
)
from .names import NameTable


def _decode_zigzag(value: int) -> int:
    return decode_zigzag(value)


def _parse_int_value(token_stream: list[int], idx: int, line: int = 0) -> tuple[int, int]:
    if idx >= len(token_stream):
        raise ParseError(line=line, ip=idx, msg="missing integer argument")
    value = token_stream[idx]
    if not isinstance(value, int) or value < 0:
        raise ParseError(line=line, ip=idx, msg="arguments must be non-negative integers")
    return value, idx + 1


def _normalize_tokens(token_stream):
    values: list[int] = []
    lines: list[int] = []
    for token in token_stream:
        if isinstance(token, tuple):
            values.append(token[0])
            lines.append(token[1])
        elif isinstance(token, list):
            values.append(token[0])
            lines.append(token[1] if len(token) > 1 else 0)
        else:
            values.append(token)
            lines.append(0)
    return values, lines


def _parse_v1_tokens(values: list[int], lines: list[int]) -> Program:
    if len(values) < 2:
        raise ParseError(line=lines[0], ip=0, msg="truncated SpaceLang format header")
    version = values[1]
    if version != SP_FORMAT_VERSION:
        raise ParseError(
            line=lines[1],
            ip=1,
            msg=f"unsupported SpaceLang format version {version}",
        )

    instrs: list[Instr] = []
    names: dict[str, int] = {}
    i = 2

    while i < len(values):
        op_index = i
        op_code = values[i]
        op_line = lines[i]
        i += 1
        if op_code == NAME_TABLE_MARKER:
            if not instrs or instrs[-1].op != OP.HALT:
                raise ParseError(
                    line=op_line,
                    ip=op_index,
                    msg="embedded name table must follow HALT",
                )
            length, i = _parse_int_value(values, i, op_line)
            if length != len(values) - i:
                raise ParseError(
                    line=op_line,
                    ip=op_index,
                    msg="invalid embedded name table length",
                )
            try:
                name_data = "".join(chr(value) for value in values[i:])
                parsed_names = json.loads(name_data)
                if not isinstance(parsed_names, dict):
                    raise ValueError("name table must be an object")
                names = NameTable.from_dict(parsed_names).to_dict()
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ParseError(
                    line=op_line,
                    ip=op_index,
                    msg=f"invalid embedded name table: {exc}",
                ) from exc
            break

        spec = OPCODE_BY_ID.get(op_code)
        if spec is None:
            raise ParseError(line=op_line, ip=op_index, msg=f"unknown opcode {op_code}")

        ip = len(instrs)
        args: list[int | str] = []
        if spec.is_varlen_str:
            length, i = _parse_int_value(values, i, op_line)
            chars: list[int] = []
            for _ in range(length):
                if i >= len(values):
                    raise ParseError(line=op_line, ip=op_index, msg="incomplete PUSH_STR payload")
                chars.append(values[i])
                i += 1
            args = [length, *chars]
        else:
            for kind in spec.arg_kinds:
                raw_value, i = _parse_int_value(values, i, op_line)
                if kind == ArgKind.ZIGZAG_INT:
                    args.append(decode_zigzag(raw_value))
                elif kind == ArgKind.JUMP:
                    target = ip + decode_zigzag(raw_value)
                    if target < 0:
                        raise ParseError(
                            line=op_line,
                            ip=op_index,
                            msg=f"relative jump target {target} cannot be negative",
                        )
                    args.append(target)
                elif kind == ArgKind.OPT_JUMP:
                    if raw_value == 0:
                        args.append(0)
                    else:
                        target = ip + decode_zigzag(raw_value)
                        if target <= 0:
                            raise ParseError(
                                line=op_line,
                                ip=op_index,
                                msg=f"relative TRY handler target {target} must be positive",
                            )
                        args.append(target)
                else:
                    args.append(raw_value)

        instrs.append(Instr(spec.op, args, line=op_line))

    funcs, try_table = build_program_tables(instrs, min_func_id=0)
    return Program(instrs=instrs, names=names, labels={}, funcs=funcs, try_table=try_table)


def parse(token_stream) -> Program:
    """Parse SpaceLang tokens (v1 or legacy v0) into a v1 Core IR Program.

    Streams starting with ``SP_MAGIC_PREFIX`` (55) are decoded strictly as the
    versioned wire format (rejecting truncated or unknown versions). All other
    non-empty streams are parsed as legacy v0 and lifted cleanly into v1 Core IR.
    """
    values, lines = _normalize_tokens(token_stream)
    if not values:
        return Program(instrs=[], names={}, labels={}, funcs={}, try_table=[])
    if values[0] == SP_MAGIC_PREFIX:
        return _parse_v1_tokens(values, lines)
    return parse_v0_tokens(values, lines)


__all__ = ["parse"]
