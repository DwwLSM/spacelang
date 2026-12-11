"""Isolated legacy v0 (.sp and .spasm) compatibility lifter.

All v0 opcode numbers, ``USER_FUNC_ID_BASE = 10000``, legacy module builtin IDs
(1000..5000), and v0 name-table marker (53) live exclusively in this module so
the rest of SpaceLang executes a single clean v1 Core IR.
"""

from __future__ import annotations

from enum import IntEnum
import json

from .errors import EncodingError, ParseError
from .ir import (
    BuiltinID,
    CLOSURE_FLAG_KWARGS,
    CLOSURE_FLAG_LEGACY,
    CLOSURE_FLAG_VARARGS,
    Instr,
    OP,
    OPCODE_BY_ID,
    Program,
    build_program_tables,
    decode_zigzag,
    encode_zigzag,
)
from .names import NameTable

V0_NAME_TABLE_OPCODE = 53
V0_USER_FUNC_BASE = 10_000
_MAX_LINE = 65535
_MAX_STRING_CHUNK = 1000
_MAX_DENSE_BUILTIN_ID = max(int(b) for b in BuiltinID)


class V0_OP(IntEnum):
    NOP = 0
    CALL = 1
    CALL_KW = 2
    CALL_OBJ = 3
    IMPORT = 4
    OP = 5
    STACK = 6
    PUSH_INT = 7
    PUSH_STR = 8
    LOAD_GLOBAL = 9
    STORE_GLOBAL = 10
    GET_ATTR = 11
    CALL_METHOD = 12
    INDEX = 13
    BUILD_LIST = 14
    BUILD_TUPLE = 15
    CONCAT = 16
    DEF = 17
    RET = 18
    LOAD_ARG = 19
    LOAD_LOCAL = 20
    STORE_LOCAL = 21
    JMP = 22
    JZ = 23
    JNZ = 24
    RAISE = 25
    TRY = 26
    END_TRY = 27
    SETUP_WITH = 28
    HALT = 29
    GET_ITER = 30
    FOR_ITER = 31
    STORE_ATTR = 32
    STORE_INDEX = 33
    UNPACK_SEQUENCE = 34
    PUSH_NONE = 35
    MAKE_CLOSURE = 36
    CELLIFY = 37
    LOAD_CELL_REF = 38
    LOAD_DEREF = 39
    CALL_OBJ_KW = 40
    MAKE_CLOSURE_SIG = 41
    MAKE_CLOSURE_KWONLY = 42
    MAKE_CLOSURE_ARGS = 43
    BUILD_DICT = 44
    CALL_OBJ_EX = 45
    CALL_BUILTIN_EX = 46
    LIST_EXTEND = 47
    DICT_MERGE = 48
    MAKE_CLOSURE_POSONLY = 49
    DICT_UPDATE = 50
    BUILD_SET = 51
    BUILD_SLICE = 52
    UNARY_INVERT = 54


V0_ARITY: dict[V0_OP, int] = {
    V0_OP.NOP: 0,
    V0_OP.CALL: 2,
    V0_OP.CALL_KW: 3,
    V0_OP.CALL_OBJ: 1,
    V0_OP.IMPORT: 1,
    V0_OP.OP: 1,
    V0_OP.STACK: 1,
    V0_OP.PUSH_INT: 1,
    V0_OP.LOAD_GLOBAL: 1,
    V0_OP.STORE_GLOBAL: 1,
    V0_OP.GET_ATTR: 1,
    V0_OP.CALL_METHOD: 2,
    V0_OP.INDEX: 1,
    V0_OP.BUILD_LIST: 1,
    V0_OP.BUILD_TUPLE: 1,
    V0_OP.CONCAT: 1,
    V0_OP.DEF: 2,
    V0_OP.RET: 0,
    V0_OP.LOAD_ARG: 1,
    V0_OP.LOAD_LOCAL: 1,
    V0_OP.STORE_LOCAL: 1,
    V0_OP.JMP: 1,
    V0_OP.JZ: 1,
    V0_OP.JNZ: 1,
    V0_OP.RAISE: 0,
    V0_OP.TRY: 2,
    V0_OP.END_TRY: 0,
    V0_OP.SETUP_WITH: 0,
    V0_OP.HALT: 0,
    V0_OP.GET_ITER: 0,
    V0_OP.FOR_ITER: 1,
    V0_OP.STORE_ATTR: 1,
    V0_OP.STORE_INDEX: 0,
    V0_OP.UNPACK_SEQUENCE: 1,
    V0_OP.PUSH_NONE: 0,
    V0_OP.MAKE_CLOSURE: 3,
    V0_OP.CELLIFY: 1,
    V0_OP.LOAD_CELL_REF: 1,
    V0_OP.LOAD_DEREF: 1,
    V0_OP.CALL_OBJ_KW: 2,
    V0_OP.MAKE_CLOSURE_SIG: 4,
    V0_OP.MAKE_CLOSURE_KWONLY: 6,
    V0_OP.MAKE_CLOSURE_ARGS: 8,
    V0_OP.BUILD_DICT: 1,
    V0_OP.CALL_OBJ_EX: 0,
    V0_OP.CALL_BUILTIN_EX: 1,
    V0_OP.LIST_EXTEND: 0,
    V0_OP.DICT_MERGE: 0,
    V0_OP.MAKE_CLOSURE_POSONLY: 9,
    V0_OP.DICT_UPDATE: 0,
    V0_OP.BUILD_SET: 1,
    V0_OP.BUILD_SLICE: 0,
    V0_OP.UNARY_INVERT: 0,
}

V0_MNEMONICS: dict[str, V0_OP] = {op.name: op for op in V0_OP}

V0_ONLY_MNEMONICS: frozenset[str] = frozenset(
    {
        "CALL",
        "CALL_KW",
        "LOAD_ARG",
        "SETUP_WITH",
        "MAKE_CLOSURE_SIG",
        "MAKE_CLOSURE_KWONLY",
        "MAKE_CLOSURE_ARGS",
        "MAKE_CLOSURE_POSONLY",
    }
)

V0_BUILTIN_REMAP: dict[int, int] = {
    1000: int(BuiltinID.MATH_SQRT),
    1001: int(BuiltinID.MATH_SIN),
    1002: int(BuiltinID.MATH_COS),
    1003: int(BuiltinID.MATH_TAN),
    1004: int(BuiltinID.MATH_FLOOR),
    1005: int(BuiltinID.MATH_CEIL),
    1006: int(BuiltinID.MATH_FABS),
    1007: int(BuiltinID.MATH_EXP),
    1008: int(BuiltinID.MATH_LOG),
    2000: int(BuiltinID.RANDOM_RANDOM),
    2001: int(BuiltinID.RANDOM_RANDINT),
    3000: int(BuiltinID.OS_SYSTEM),
    4000: int(BuiltinID.RE_COMPILE),
    5000: int(BuiltinID.SYS_EXIT),
}

_V1_TO_V0_BUILTIN: dict[int, int] = {v1: v0 for v0, v1 in V0_BUILTIN_REMAP.items()}

_SIMPLE_V0_TO_V1: dict[V0_OP, OP] = {
    V0_OP.NOP: OP.NOP,
    V0_OP.CALL_OBJ: OP.CALL_OBJ,
    V0_OP.IMPORT: OP.IMPORT,
    V0_OP.OP: OP.OP,
    V0_OP.STACK: OP.STACK,
    V0_OP.PUSH_INT: OP.PUSH_INT,
    V0_OP.PUSH_STR: OP.PUSH_STR,
    V0_OP.LOAD_GLOBAL: OP.LOAD_GLOBAL,
    V0_OP.STORE_GLOBAL: OP.STORE_GLOBAL,
    V0_OP.GET_ATTR: OP.GET_ATTR,
    V0_OP.CALL_METHOD: OP.CALL_METHOD,
    V0_OP.BUILD_LIST: OP.BUILD_LIST,
    V0_OP.BUILD_TUPLE: OP.BUILD_TUPLE,
    V0_OP.CONCAT: OP.CONCAT,
    V0_OP.RET: OP.RET,
    V0_OP.LOAD_LOCAL: OP.LOAD_LOCAL,
    V0_OP.STORE_LOCAL: OP.STORE_LOCAL,
    V0_OP.JMP: OP.JMP,
    V0_OP.JZ: OP.JZ,
    V0_OP.JNZ: OP.JNZ,
    V0_OP.RAISE: OP.RAISE,
    V0_OP.TRY: OP.TRY,
    V0_OP.END_TRY: OP.END_TRY,
    V0_OP.HALT: OP.HALT,
    V0_OP.GET_ITER: OP.GET_ITER,
    V0_OP.FOR_ITER: OP.FOR_ITER,
    V0_OP.STORE_ATTR: OP.STORE_ATTR,
    V0_OP.STORE_INDEX: OP.STORE_INDEX,
    V0_OP.UNPACK_SEQUENCE: OP.UNPACK_SEQUENCE,
    V0_OP.PUSH_NONE: OP.PUSH_NONE,
    V0_OP.CELLIFY: OP.CELLIFY,
    V0_OP.LOAD_CELL_REF: OP.LOAD_CELL_REF,
    V0_OP.LOAD_DEREF: OP.LOAD_DEREF,
    V0_OP.CALL_OBJ_KW: OP.CALL_OBJ_KW,
    V0_OP.BUILD_DICT: OP.BUILD_DICT,
    V0_OP.CALL_OBJ_EX: OP.CALL_OBJ_EX,
    V0_OP.LIST_EXTEND: OP.LIST_EXTEND,
    V0_OP.DICT_MERGE: OP.DICT_MERGE,
    V0_OP.DICT_UPDATE: OP.DICT_UPDATE,
    V0_OP.BUILD_SET: OP.BUILD_SET,
    V0_OP.BUILD_SLICE: OP.BUILD_SLICE,
    V0_OP.UNARY_INVERT: OP.UNARY_INVERT,
}

_V1_TO_SIMPLE_V0: dict[OP, V0_OP] = {v1: v0 for v0, v1 in _SIMPLE_V0_TO_V1.items()}


def remap_v0_builtin(builtin_id: int) -> int:
    if builtin_id in V0_BUILTIN_REMAP:
        return V0_BUILTIN_REMAP[builtin_id]
    if 0 <= builtin_id <= int(BuiltinID.SET):
        return builtin_id
    # Avoid aliasing unknown v0 builtin IDs (17..30) onto dense v1 module builtins.
    if int(BuiltinID.SET) < builtin_id <= _MAX_DENSE_BUILTIN_ID:
        return 1000 + builtin_id
    return builtin_id


def _closure_flags(raw_varargs: int, raw_kwargs: int) -> int:
    if raw_varargs not in (0, 1) or raw_kwargs not in (0, 1):
        # Preserve invalid variadic signature error at runtime via invalid flag bit.
        return 8
    return (CLOSURE_FLAG_VARARGS if raw_varargs == 1 else 0) | (
        CLOSURE_FLAG_KWARGS if raw_kwargs == 1 else 0
    )


def _parse_int_value(token_stream: list[int], idx: int, line: int = 0) -> tuple[int, int]:
    if idx >= len(token_stream):
        raise ParseError(line=line, ip=idx, msg="missing integer argument")
    value = token_stream[idx]
    if not isinstance(value, int) or value < 0:
        raise ParseError(line=line, ip=idx, msg="arguments must be non-negative integers")
    return value, idx + 1


def lift_v0_instructions(
    raw_instrs: list[tuple[V0_OP, list[int], int]],
    *,
    names: dict[str, int] | None = None,
    labels: dict[str, int] | None = None,
) -> Program:
    """Lift a parsed legacy v0 instruction sequence into canonical v1 Core IR."""
    work = [(op, list(args), line) for op, args, line in raw_instrs]
    remapped_labels = dict(labels) if labels else {}

    # Preserve legacy implicit `PUSH_INT 0; RET` before HALT for bare DEF bodies.
    definition_indices = [idx for idx, (op, _, _) in enumerate(work) if op == V0_OP.DEF]
    implicit_returns: list[tuple[int, int]] = []
    for def_position, def_ip in enumerate(definition_indices):
        next_def_ip = (
            definition_indices[def_position + 1]
            if def_position + 1 < len(definition_indices)
            else len(work)
        )
        last_ret_ip = -1
        for idx in range(def_ip + 1, next_def_ip):
            if work[idx][0] == V0_OP.RET:
                last_ret_ip = idx
            elif work[idx][0] == V0_OP.HALT and last_ret_ip == -1:
                implicit_returns.append((idx, work[def_ip][2]))
                break

    for insertion_ip, def_line in reversed(implicit_returns):
        for op, args, _ in work:
            if op in {V0_OP.JMP, V0_OP.JZ, V0_OP.JNZ, V0_OP.FOR_ITER} and args[0] >= insertion_ip:
                args[0] += 2
            elif op == V0_OP.TRY:
                if args[0] >= insertion_ip:
                    args[0] += 2
                if args[1] != 0 and args[1] >= insertion_ip:
                    args[1] += 2
        for label_name, label_ip in list(remapped_labels.items()):
            if label_ip >= insertion_ip:
                remapped_labels[label_name] = label_ip + 2
        work[insertion_ip:insertion_ip] = [
            (V0_OP.PUSH_INT, [0], def_line),
            (V0_OP.RET, [], def_line),
        ]

    # Validate legacy v0 DEF ids (>= 10000, unique) and assign deterministic
    # sorted 0-based v1 func_ids.
    seen_defs: set[int] = set()
    for idx, (op, args, line) in enumerate(work):
        if op == V0_OP.DEF:
            fid = args[0]
            if fid < V0_USER_FUNC_BASE:
                raise ParseError(line=line, ip=idx, msg="DEF func_id must be >= 10000")
            if fid in seen_defs:
                raise ParseError(line=line, ip=idx, msg=f"duplicate DEF func_id {fid}")
            seen_defs.add(fid)

    func_id_map: dict[int, int] = {
        old_id: new_id for new_id, old_id in enumerate(sorted(seen_defs))
    }
    next_sentinel_id = len(func_id_map)

    def remap_func(old_id: int) -> int:
        nonlocal next_sentinel_id
        mapped = func_id_map.get(old_id)
        if mapped is None:
            mapped = next_sentinel_id
            next_sentinel_id += 1
            func_id_map[old_id] = mapped
        return mapped

    instrs: list[Instr] = []
    for op, args, line in work:
        if op in _SIMPLE_V0_TO_V1:
            instrs.append(Instr(_SIMPLE_V0_TO_V1[op], list(args), line=line))
        elif op == V0_OP.DEF:
            instrs.append(Instr(OP.DEF, [remap_func(args[0]), args[1]], line=line))
        elif op == V0_OP.CALL:
            fid, nargs = args
            if fid >= V0_USER_FUNC_BASE:
                instrs.append(Instr(OP.CALL_USER, [remap_func(fid), nargs], line=line))
            else:
                instrs.append(Instr(OP.CALL_BUILTIN, [remap_v0_builtin(fid), nargs], line=line))
        elif op == V0_OP.CALL_KW:
            fid, npos, nkw = args
            if fid >= V0_USER_FUNC_BASE:
                instrs.append(Instr(OP.CALL_BUILTIN_KW, [fid, npos, nkw], line=line))
            else:
                instrs.append(Instr(OP.CALL_BUILTIN_KW, [remap_v0_builtin(fid), npos, nkw], line=line))
        elif op == V0_OP.CALL_BUILTIN_EX:
            instrs.append(Instr(OP.CALL_BUILTIN_EX, [remap_v0_builtin(args[0])], line=line))
        elif op == V0_OP.INDEX:
            instrs.append(Instr(OP.INDEX, [], line=line))
        elif op == V0_OP.LOAD_ARG:
            instrs.append(Instr(OP.LOAD_LOCAL, [args[0]], line=line))
        elif op == V0_OP.SETUP_WITH:
            instrs.append(Instr(OP.STACK, [3], line=line))
        elif op == V0_OP.MAKE_CLOSURE:
            fid, nfree, nargs = args
            instrs.append(
                Instr(
                    OP.MAKE_CLOSURE,
                    [remap_func(fid), nfree, 0, nargs, 0, 0, 0, CLOSURE_FLAG_LEGACY],
                    line=line,
                )
            )
        elif op == V0_OP.MAKE_CLOSURE_SIG:
            fid, nfree, npos, npos_def = args
            instrs.append(
                Instr(
                    OP.MAKE_CLOSURE,
                    [remap_func(fid), nfree, 0, npos, 0, npos_def, 0, 0],
                    line=line,
                )
            )
        elif op == V0_OP.MAKE_CLOSURE_KWONLY:
            fid, nfree, npos, nkwonly, npos_def, nkw_def = args
            instrs.append(
                Instr(
                    OP.MAKE_CLOSURE,
                    [remap_func(fid), nfree, 0, npos, nkwonly, npos_def, nkw_def, 0],
                    line=line,
                )
            )
        elif op == V0_OP.MAKE_CLOSURE_ARGS:
            fid, nfree, npos, nkwonly, npos_def, nkw_def, has_var, has_kw = args
            instrs.append(
                Instr(
                    OP.MAKE_CLOSURE,
                    [
                        remap_func(fid),
                        nfree,
                        0,
                        npos,
                        nkwonly,
                        npos_def,
                        nkw_def,
                        _closure_flags(has_var, has_kw),
                    ],
                    line=line,
                )
            )
        elif op == V0_OP.MAKE_CLOSURE_POSONLY:
            fid, nfree, nposonly, npos, nkwonly, npos_def, nkw_def, has_var, has_kw = args
            instrs.append(
                Instr(
                    OP.MAKE_CLOSURE,
                    [
                        remap_func(fid),
                        nfree,
                        nposonly,
                        npos,
                        nkwonly,
                        npos_def,
                        nkw_def,
                        _closure_flags(has_var, has_kw),
                    ],
                    line=line,
                )
            )
        else:  # pragma: no cover - defensive
            raise ParseError(line=line, ip=len(instrs), msg=f"unsupported v0 opcode {op}")

    funcs, try_table = build_program_tables(instrs, min_func_id=0)
    return Program(
        instrs=instrs,
        names=dict(names) if names else {},
        labels=remapped_labels,
        funcs=funcs,
        try_table=try_table,
    )


def parse_v0_tokens(values: list[int], lines: list[int]) -> Program:
    """Parse a raw legacy v0 integer token stream and lift it to v1 Core IR."""
    raw_instrs: list[tuple[V0_OP, list[int], int]] = []
    names: dict[str, int] = {}
    i = 0

    while i < len(values):
        op_index = i
        op_code = values[i]
        op_line = lines[i]
        i += 1
        if op_code == V0_NAME_TABLE_OPCODE:
            if not raw_instrs or raw_instrs[-1][0] != V0_OP.HALT:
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
        try:
            op = V0_OP(op_code)
        except ValueError as exc:
            raise ParseError(line=op_line, ip=op_index, msg=f"unknown opcode {op_code}") from exc

        args: list[int] = []
        if op == V0_OP.PUSH_INT:
            raw_val, i = _parse_int_value(values, i, op_line)
            args = [decode_zigzag(raw_val)]
        elif op == V0_OP.PUSH_STR:
            length, i = _parse_int_value(values, i, op_line)
            chars: list[int] = []
            for _ in range(length):
                if i >= len(values):
                    raise ParseError(line=op_line, ip=op_index, msg="incomplete PUSH_STR payload")
                chars.append(values[i])
                i += 1
            args = [length, *chars]
        else:
            arity = V0_ARITY[op]
            for _ in range(arity):
                val, i = _parse_int_value(values, i, op_line)
                args.append(val)
        raw_instrs.append((op, args, op_line))

    return lift_v0_instructions(raw_instrs, names=names)


def encode_v0(program: Program, *, include_names: bool = False) -> str:
    """Temporary M1-only bridge encoding v1 Core IR into v0 `.sp` format.

    Kept strictly for Milestone 1 so legacy v0 self-hosting/native tests stay
    green until Milestone 2 flips the wire format to v1 and syncs native/ and
    bootstrap/. Deleted in Milestone 2.
    """
    instrs = list(program.instrs)
    if not instrs or instrs[-1].op != OP.HALT:
        instrs.append(Instr(OP.HALT))

    lines: list[str] = []
    for ip, instr in enumerate(instrs):
        try:
            op = OP(instr.op)
        except ValueError as exc:
            raise EncodingError(line=instr.line, ip=ip, msg=f"unknown opcode {instr.op}") from exc

        spec = OPCODE_BY_ID[int(op)]
        if not spec.is_varlen_str and len(instr.args) != len(spec.arg_kinds):
            raise EncodingError(line=instr.line, ip=ip, msg=f"invalid argument count for {op.name}")

        for arg in instr.args:
            if type(arg) is not int:
                raise EncodingError(line=instr.line, ip=ip, msg="instruction arguments must be integers")
            if arg < 0 and op != OP.PUSH_INT:
                raise EncodingError(line=instr.line, ip=ip, msg=f"negative argument {arg!r} not allowed")

        token_values: list[int]
        if op == OP.PUSH_INT:
            value = int(instr.args[0])
            if not -(1 << 63) <= value < (1 << 63):
                raise EncodingError(line=instr.line, ip=ip, msg="PUSH_INT value is outside int64 range")
            token_values = [int(V0_OP.PUSH_INT), encode_zigzag(value)]
        elif op == OP.PUSH_STR:
            if not instr.args:
                raise EncodingError(line=instr.line, ip=ip, msg="PUSH_STR requires a length")
            count = int(instr.args[0])
            if count < 0:
                raise EncodingError(line=instr.line, ip=ip, msg="PUSH_STR length may not be negative")
            chars = instr.args[1:]
            if len(chars) != count:
                raise EncodingError(line=instr.line, ip=ip, msg="PUSH_STR payload length mismatch")
            if count > _MAX_STRING_CHUNK:
                raise EncodingError(line=instr.line, ip=ip, msg=f"PUSH_STR length exceeds {_MAX_STRING_CHUNK}")
            if any(char < 0 or char > _MAX_LINE for char in chars):
                raise EncodingError(line=instr.line, ip=ip, msg=f"PUSH_STR code points must be between 0 and {_MAX_LINE}")
            token_values = [int(V0_OP.PUSH_STR), count, *(int(c) for c in chars)]
        elif op == OP.DEF:
            token_values = [int(V0_OP.DEF), V0_USER_FUNC_BASE + int(instr.args[0]), int(instr.args[1])]
        elif op == OP.CALL_USER:
            token_values = [int(V0_OP.CALL), V0_USER_FUNC_BASE + int(instr.args[0]), int(instr.args[1])]
        elif op == OP.CALL_BUILTIN:
            bid = int(instr.args[0])
            token_values = [int(V0_OP.CALL), _V1_TO_V0_BUILTIN.get(bid, bid), int(instr.args[1])]
        elif op == OP.CALL_BUILTIN_KW:
            bid = int(instr.args[0])
            token_values = [
                int(V0_OP.CALL_KW),
                _V1_TO_V0_BUILTIN.get(bid, bid),
                int(instr.args[1]),
                int(instr.args[2]),
            ]
        elif op == OP.CALL_BUILTIN_EX:
            bid = int(instr.args[0])
            token_values = [int(V0_OP.CALL_BUILTIN_EX), _V1_TO_V0_BUILTIN.get(bid, bid)]
        elif op == OP.INDEX:
            token_values = [int(V0_OP.INDEX), 0]
        elif op == OP.MAKE_CLOSURE:
            fid, nfree, nposonly, npos, nkwonly, npos_def, nkw_def, flags = (int(a) for a in instr.args)
            v0_fid = V0_USER_FUNC_BASE + fid
            if flags & CLOSURE_FLAG_LEGACY:
                token_values = [int(V0_OP.MAKE_CLOSURE), v0_fid, nfree, npos]
            elif nposonly > 0:
                token_values = [
                    int(V0_OP.MAKE_CLOSURE_POSONLY),
                    v0_fid,
                    nfree,
                    nposonly,
                    npos,
                    nkwonly,
                    npos_def,
                    nkw_def,
                    int(bool(flags & CLOSURE_FLAG_VARARGS)),
                    int(bool(flags & CLOSURE_FLAG_KWARGS)),
                ]
            elif flags & (CLOSURE_FLAG_VARARGS | CLOSURE_FLAG_KWARGS):
                token_values = [
                    int(V0_OP.MAKE_CLOSURE_ARGS),
                    v0_fid,
                    nfree,
                    npos,
                    nkwonly,
                    npos_def,
                    nkw_def,
                    int(bool(flags & CLOSURE_FLAG_VARARGS)),
                    int(bool(flags & CLOSURE_FLAG_KWARGS)),
                ]
            elif nkwonly > 0 or nkw_def > 0:
                token_values = [
                    int(V0_OP.MAKE_CLOSURE_KWONLY),
                    v0_fid,
                    nfree,
                    npos,
                    nkwonly,
                    npos_def,
                    nkw_def,
                ]
            else:
                token_values = [int(V0_OP.MAKE_CLOSURE_SIG), v0_fid, nfree, npos, npos_def]
        else:
            v0_op = _V1_TO_SIMPLE_V0[op]
            token_values = [int(v0_op), *(int(a) for a in instr.args)]

        if any(value < 0 or value > _MAX_LINE for value in token_values):
            raise EncodingError(line=instr.line, ip=ip, msg=f"token exceeds MAX_LINE ({_MAX_LINE})")

        lines.extend(" " * value + "\n" for value in token_values)

    if include_names and program.names:
        try:
            NameTable.from_dict(program.names)
        except (TypeError, ValueError) as exc:
            raise EncodingError(line=0, ip=len(instrs), msg=f"invalid name table: {exc}") from exc
        name_data = json.dumps(program.names, ensure_ascii=True, separators=(",", ":"))
        if len(name_data) > _MAX_LINE:
            raise EncodingError(
                line=0,
                ip=len(instrs),
                msg=f"embedded name table exceeds {_MAX_LINE} characters",
            )
        lines.extend(
            " " * value + "\n"
            for value in (V0_NAME_TABLE_OPCODE, len(name_data), *(ord(char) for char in name_data))
        )

    return "".join(lines)


__all__ = [
    "V0_NAME_TABLE_OPCODE",
    "V0_USER_FUNC_BASE",
    "V0_OP",
    "V0_ARITY",
    "V0_MNEMONICS",
    "V0_ONLY_MNEMONICS",
    "V0_BUILTIN_REMAP",
    "remap_v0_builtin",
    "lift_v0_instructions",
    "parse_v0_tokens",
    "encode_v0",
]
