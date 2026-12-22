from __future__ import annotations

import json
import os

from .errors import EncodingError
from .ir import (
    ArgKind,
    Instr,
    NAME_TABLE_MARKER,
    OP,
    OPCODE_BY_ID,
    Program,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
    decode_zigzag,
    encode_zigzag,
)
from .names import NameTable

try:
    from ._spacelang_cpp import encode_sp as _native_encode_sp
except ImportError:
    _native_encode_sp = None


def _native_disabled() -> bool:
    return os.environ.get("SPACELANG_DISABLE_NATIVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )


MAX_LINE = 65535
MAX_STRING_CHUNK = 1000
MAX_UNICODE_SCALAR = 0x10FFFF
SURROGATE_MIN = 0xD800
SURROGATE_MAX = 0xDFFF


def _encode_zigzag(value: int) -> int:
    return encode_zigzag(value)


def decode(value: int) -> int:
    return decode_zigzag(value)


def encode_v1_instruction(instr: Instr, ip: int) -> list[int]:
    """Encode a single Core IR instruction at ``ip`` into canonical v2 wire tokens.

    Kept under the historical name ``encode_v1_instruction`` (aliased as
    ``encode_instruction``) for compatibility with existing callers.
    """
    try:
        op = OP(instr.op)
    except ValueError as exc:
        raise EncodingError(line=instr.line, ip=ip, msg=f"unknown opcode {instr.op}") from exc

    spec = OPCODE_BY_ID[int(op)]
    if not spec.is_varlen_str and len(instr.args) != len(spec.arg_kinds):
        raise EncodingError(line=instr.line, ip=ip, msg=f"invalid argument count for {op.name}")

    op_value = int(op)
    if spec.is_varlen_str:
        if not instr.args:
            raise EncodingError(line=instr.line, ip=ip, msg="PUSH_STR requires a length")
        if type(instr.args[0]) is not int:
            raise EncodingError(line=instr.line, ip=ip, msg="PUSH_STR length must be an integer")
        count = int(instr.args[0])
        if count < 0:
            raise EncodingError(line=instr.line, ip=ip, msg="PUSH_STR length may not be negative")
        chars = instr.args[1:]
        if len(chars) != count:
            raise EncodingError(line=instr.line, ip=ip, msg="PUSH_STR payload length mismatch")
        if count > MAX_STRING_CHUNK:
            raise EncodingError(line=instr.line, ip=ip, msg=f"PUSH_STR length exceeds {MAX_STRING_CHUNK}")
        for char in chars:
            if type(char) is not int or char < 0 or char > MAX_UNICODE_SCALAR:
                raise EncodingError(
                    line=instr.line,
                    ip=ip,
                    msg=f"PUSH_STR code points must be between 0 and {MAX_UNICODE_SCALAR}",
                )
            if SURROGATE_MIN <= char <= SURROGATE_MAX:
                raise EncodingError(
                    line=instr.line,
                    ip=ip,
                    msg=f"PUSH_STR code point U+{char:04X} is a lone surrogate",
                )
        utf8_bytes = "".join(chr(c) for c in chars).encode("utf-8")
        return [op_value, len(utf8_bytes), *utf8_bytes]

    token_values = [op_value]
    for kind, arg in zip(spec.arg_kinds, instr.args):
        if type(arg) is not int:
            raise EncodingError(line=instr.line, ip=ip, msg="instruction arguments must be integers")
        if kind == ArgKind.ZIGZAG_INT:
            if not -(1 << 63) <= arg < (1 << 63):
                raise EncodingError(line=instr.line, ip=ip, msg="PUSH_INT value is outside int64 range")
            token_values.append(encode_zigzag(arg))
        elif kind == ArgKind.JUMP:
            if arg < 0:
                raise EncodingError(line=instr.line, ip=ip, msg=f"negative argument {arg!r} not allowed")
            token_values.append(encode_zigzag(arg - ip))
        elif kind == ArgKind.OPT_JUMP:
            if arg < 0:
                raise EncodingError(line=instr.line, ip=ip, msg=f"negative argument {arg!r} not allowed")
            if arg == 0:
                token_values.append(0)
            else:
                if arg == ip:
                    raise EncodingError(
                        line=instr.line,
                        ip=ip,
                        msg="TRY handler target cannot equal TRY instruction index",
                    )
                token_values.append(encode_zigzag(arg - ip))
        else:
            if arg < 0:
                raise EncodingError(line=instr.line, ip=ip, msg=f"negative argument {arg!r} not allowed")
            token_values.append(arg)
    return token_values


encode_instruction = encode_v1_instruction


def _encode_python(program: Program, *, include_names: bool = False) -> str:
    """Encode a Core IR Program into canonical SpaceLang v2 wire format."""
    instrs = list(program.instrs)
    if not instrs or instrs[-1].op != OP.HALT:
        instrs.append(Instr(OP.HALT))

    lines: list[str] = [
        " " * SP_MAGIC_PREFIX + "\n",
        " " * SP_FORMAT_VERSION + "\n",
    ]
    for ip, instr in enumerate(instrs):
        token_values = encode_v1_instruction(instr, ip)
        if any(value < 0 or value > MAX_LINE for value in token_values):
            raise EncodingError(line=instr.line, ip=ip, msg=f"token exceeds MAX_LINE ({MAX_LINE})")
        lines.extend(" " * value + "\n" for value in token_values)

    if include_names and program.names:
        try:
            NameTable.from_dict(program.names)
        except (TypeError, ValueError) as exc:
            raise EncodingError(line=0, ip=len(instrs), msg=f"invalid name table: {exc}") from exc
        name_data = json.dumps(program.names, ensure_ascii=True, separators=(",", ":"))
        if len(name_data) > MAX_LINE:
            raise EncodingError(
                line=0,
                ip=len(instrs),
                msg=f"embedded name table exceeds {MAX_LINE} characters",
            )
        lines.extend(
            " " * value + "\n"
            for value in (NAME_TABLE_MARKER, len(name_data), *(ord(char) for char in name_data))
        )

    return "".join(lines)


def encode(program: Program, *, include_names: bool = False) -> str:
    if _native_encode_sp is not None and not _native_disabled():
        try:
            return _native_encode_sp(program, include_names=include_names)
        except Exception as exc:  # noqa: BLE001 - transparent fallback to reference impl
            if isinstance(exc, MemoryError):
                raise
    return _encode_python(program, include_names=include_names)


__all__ = ["MAX_LINE", "MAX_STRING_CHUNK", "decode", "encode", "encode_instruction", "encode_v1_instruction"]
