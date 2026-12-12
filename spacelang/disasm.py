from __future__ import annotations

from .encoder import encode_v1_instruction
from .ir import ArgKind, OP, OPCODE_BY_ID, Program

OP_NAMES = {op.value: op.name for op in OP}


def _string_literal(value: list[int]) -> str:
    parts: list[str] = ['"']
    for code in value:
        if code == 0x5C:
            parts.append("\\\\")
        elif code == 0x22:
            parts.append('\\"')
        elif code == 0x0A:
            parts.append("\\n")
        elif code == 0x0D:
            parts.append("\\r")
        elif code == 0x09:
            parts.append("\\t")
        elif code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            parts.append(f"\\x{code:02x}")
        elif code in (0x2028, 0x2029) or 0xD800 <= code <= 0xDFFF:
            parts.append(f"\\u{code:04x}")
        else:
            parts.append(chr(code))
    parts.append('"')
    return "".join(parts)


def _encoded_values(instr, ip: int = 0) -> list[int]:
    return encode_v1_instruction(instr, ip)


def disassemble(program: Program) -> str:
    reverse_names = {index: name for name, index in program.names.items()}
    labels = {idx: name for name, idx in program.labels.items()}
    lines: list[str] = [
        f".name {name}={name_id}"
        for name, name_id in sorted(program.names.items(), key=lambda item: item[1])
    ]

    for idx, instr in enumerate(program.instrs):
        if idx in labels:
            lines.append(f".label {labels[idx]}")
        op_code = int(instr.op)
        spec = OPCODE_BY_ID.get(op_code)
        op_name = OP_NAMES.get(op_code, str(op_code))
        rendered: list[str] = []
        if spec is None:
            rendered = [str(arg) for arg in instr.args]
        elif spec.is_varlen_str:
            payload = [int(v) for v in instr.args[1:]]
            rendered = [_string_literal(payload)]
        else:
            for kind, arg in zip(spec.arg_kinds, instr.args):
                if kind == ArgKind.NAME:
                    rendered.append(reverse_names.get(int(arg), str(arg)))
                elif kind == ArgKind.JUMP:
                    rendered.append(labels.get(int(arg), str(arg)))
                else:
                    rendered.append(str(arg))
        line = op_name
        if rendered:
            line += " " + " ".join(rendered)
        spaces = ",".join(str(value) for value in _encoded_values(instr, idx))
        line += f" ; line={instr.line} spaces={spaces}"
        lines.append(line)

    return "\n".join(lines) + ("\n" if lines else "")


def disasm(program: Program) -> str:
    return disassemble(program)


__all__ = ["disassemble", "disasm"]
