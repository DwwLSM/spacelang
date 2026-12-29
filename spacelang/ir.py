"""Intermediate representation and single-source-of-truth opcode metadata for SpaceLang.

Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
  State Invariants:
    - Core IR contains exactly 49 contiguous opcodes (`OP` 0..48), with `49`
      reserved exclusively as the `.sp` embedded name-table trailer and
      `[55, 2]` (`[55, 1]` legacy v1) as the wire-format header.
    - `OPCODE_SPECS`, `OPCODE_BY_ID`, and `BINOP_SPECS` (1..34, including
      in-place augmented operators 23..34) are the single authoritative schema
      mirrored 1:1 by `csrc/ir.hpp`, `csrc/sp_codec_asm.hpp`, `bootstrap/sp_vm.py`,
      and `spacelang/opt_sp/llm_proxy.py`.
  Ownership & Boundaries:
    - Pure Python standard-library module with zero C-extension, I/O, or
      third-party dependencies; safe to bundle verbatim into Pyodide.
    - Legacy v0 opcodes live strictly inside `spacelang/compat_v0.py` and never
      re-enter `OP` or `OPCODE_SPECS`.
  Concurrency & Complexity:
    - Module-level lookup tables are immutable after import; all metadata
      queries are O(1).
  Why Not:
    - Why keep Core IR fixed at 49 RISC opcodes instead of adding specialized
      high-level opcodes per feature? Frontend desugaring, `spacelang.std`
      intrinsics, and load-time `Exec-IR` fusion preserve `.sp` v2 compactness
      and self-hosting fixed-point parity (`spc2.sp == spc3.sp`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum, IntEnum
import operator
from typing import Any, Callable

from .errors import ParseError

SP_MAGIC_PREFIX = 55
SP_MIN_FORMAT_VERSION = 1
SP_FORMAT_VERSION = 2
SP_SUPPORTED_FORMAT_VERSIONS = (1, 2)
NAME_TABLE_MARKER = 49

CLOSURE_FLAG_VARARGS = 1
CLOSURE_FLAG_KWARGS = 2
CLOSURE_FLAG_LEGACY = 4


class OP(IntEnum):
    NOP = 0
    PUSH_INT = 1
    LOAD_LOCAL = 2
    STORE_LOCAL = 3
    LOAD_GLOBAL = 4
    STORE_GLOBAL = 5
    OP = 6
    CALL_USER = 7
    CALL_BUILTIN = 8
    CALL_METHOD = 9
    JMP = 10
    JZ = 11
    JNZ = 12
    STACK = 13
    INDEX = 14
    PUSH_STR = 15
    RET = 16
    DEF = 17
    PUSH_NONE = 18
    GET_ATTR = 19
    STORE_ATTR = 20
    STORE_INDEX = 21
    GET_ITER = 22
    FOR_ITER = 23
    BUILD_LIST = 24
    BUILD_TUPLE = 25
    BUILD_DICT = 26
    BUILD_SET = 27
    BUILD_SLICE = 28
    CONCAT = 29
    UNPACK_SEQUENCE = 30
    LIST_EXTEND = 31
    DICT_MERGE = 32
    DICT_UPDATE = 33
    UNARY_INVERT = 34
    CALL_OBJ = 35
    CALL_OBJ_KW = 36
    CALL_OBJ_EX = 37
    CALL_BUILTIN_KW = 38
    CALL_BUILTIN_EX = 39
    MAKE_CLOSURE = 40
    CELLIFY = 41
    LOAD_CELL_REF = 42
    LOAD_DEREF = 43
    IMPORT = 44
    TRY = 45
    END_TRY = 46
    RAISE = 47
    HALT = 48


class BinOp(IntEnum):
    ADD = 1
    SUB = 2
    MUL = 3
    TRUEDIV = 4
    MOD = 5
    EQ = 6
    LT = 7
    GT = 8
    NE = 9
    LE = 10
    GE = 11
    IN = 12
    NOT_IN = 13
    IS = 14
    IS_NOT = 15
    FLOORDIV = 16
    POW = 17
    LSHIFT = 18
    RSHIFT = 19
    BITAND = 20
    BITOR = 21
    BITXOR = 22
    IADD = 23
    ISUB = 24
    IMUL = 25
    ITRUEDIV = 26
    IFLOORDIV = 27
    IMOD = 28
    IPOW = 29
    ILSHIFT = 30
    IRSHIFT = 31
    IAND = 32
    IOR = 33
    IXOR = 34


class BuiltinID(IntEnum):
    PRINT = 0
    INPUT = 1
    LEN = 2
    INT = 3
    FLOAT = 4
    STR = 5
    BOOL = 6
    ABS = 7
    RANGE = 8
    TYPE = 9
    OPEN = 10
    GETATTR = 11
    SETATTR = 12
    CALLABLE = 13
    REPR = 14
    ISINSTANCE = 15
    SET = 16
    MATH_SQRT = 17
    MATH_SIN = 18
    MATH_COS = 19
    MATH_TAN = 20
    MATH_FLOOR = 21
    MATH_CEIL = 22
    MATH_FABS = 23
    MATH_EXP = 24
    MATH_LOG = 25
    RANDOM_RANDOM = 26
    RANDOM_RANDINT = 27
    OS_SYSTEM = 28
    RE_COMPILE = 29
    SYS_EXIT = 30


class ModuleID(IntEnum):
    MATH = 0
    RANDOM = 1
    OS = 2
    RE = 3
    SYS = 4
    STD = 5


class ArgKind(Enum):
    UINT = "uint"
    ZIGZAG_INT = "zigzag_int"
    NAME = "name"
    JUMP = "jump"
    OPT_JUMP = "opt_jump"
    FUNC = "func"
    BUILTIN = "builtin"
    BINOP = "binop"
    STACKOP = "stackop"
    MODULE = "module"
    FLAGS = "flags"
    STR_PAYLOAD = "str_payload"


@dataclass(frozen=True, slots=True)
class OpcodeSpec:
    op: OP
    arg_kinds: tuple[ArgKind, ...] = ()
    post_check: bool = False

    @property
    def is_varlen_str(self) -> bool:
        return self.arg_kinds == (ArgKind.STR_PAYLOAD,)


OPCODE_SPECS: tuple[OpcodeSpec, ...] = (
    OpcodeSpec(OP.NOP, ()),
    OpcodeSpec(OP.PUSH_INT, (ArgKind.ZIGZAG_INT,)),
    OpcodeSpec(OP.LOAD_LOCAL, (ArgKind.UINT,)),
    OpcodeSpec(OP.STORE_LOCAL, (ArgKind.UINT,)),
    OpcodeSpec(OP.LOAD_GLOBAL, (ArgKind.NAME,)),
    OpcodeSpec(OP.STORE_GLOBAL, (ArgKind.NAME,)),
    OpcodeSpec(OP.OP, (ArgKind.BINOP,), post_check=True),
    OpcodeSpec(OP.CALL_USER, (ArgKind.FUNC, ArgKind.UINT)),
    OpcodeSpec(OP.CALL_BUILTIN, (ArgKind.BUILTIN, ArgKind.UINT), post_check=True),
    OpcodeSpec(OP.CALL_METHOD, (ArgKind.NAME, ArgKind.UINT), post_check=True),
    OpcodeSpec(OP.JMP, (ArgKind.JUMP,)),
    OpcodeSpec(OP.JZ, (ArgKind.JUMP,)),
    OpcodeSpec(OP.JNZ, (ArgKind.JUMP,)),
    OpcodeSpec(OP.STACK, (ArgKind.STACKOP,)),
    OpcodeSpec(OP.INDEX, ()),
    OpcodeSpec(OP.PUSH_STR, (ArgKind.STR_PAYLOAD,)),
    OpcodeSpec(OP.RET, ()),
    OpcodeSpec(OP.DEF, (ArgKind.FUNC, ArgKind.UINT)),
    OpcodeSpec(OP.PUSH_NONE, ()),
    OpcodeSpec(OP.GET_ATTR, (ArgKind.NAME,)),
    OpcodeSpec(OP.STORE_ATTR, (ArgKind.NAME,)),
    OpcodeSpec(OP.STORE_INDEX, ()),
    OpcodeSpec(OP.GET_ITER, ()),
    OpcodeSpec(OP.FOR_ITER, (ArgKind.JUMP,)),
    OpcodeSpec(OP.BUILD_LIST, (ArgKind.UINT,), post_check=True),
    OpcodeSpec(OP.BUILD_TUPLE, (ArgKind.UINT,), post_check=True),
    OpcodeSpec(OP.BUILD_DICT, (ArgKind.UINT,), post_check=True),
    OpcodeSpec(OP.BUILD_SET, (ArgKind.UINT,), post_check=True),
    OpcodeSpec(OP.BUILD_SLICE, ()),
    OpcodeSpec(OP.CONCAT, (ArgKind.UINT,), post_check=True),
    OpcodeSpec(OP.UNPACK_SEQUENCE, (ArgKind.UINT,)),
    OpcodeSpec(OP.LIST_EXTEND, (), post_check=True),
    OpcodeSpec(OP.DICT_MERGE, (), post_check=True),
    OpcodeSpec(OP.DICT_UPDATE, (), post_check=True),
    OpcodeSpec(OP.UNARY_INVERT, (), post_check=True),
    OpcodeSpec(OP.CALL_OBJ, (ArgKind.UINT,), post_check=True),
    OpcodeSpec(OP.CALL_OBJ_KW, (ArgKind.UINT, ArgKind.UINT), post_check=True),
    OpcodeSpec(OP.CALL_OBJ_EX, (), post_check=True),
    OpcodeSpec(OP.CALL_BUILTIN_KW, (ArgKind.BUILTIN, ArgKind.UINT, ArgKind.UINT), post_check=True),
    OpcodeSpec(OP.CALL_BUILTIN_EX, (ArgKind.BUILTIN,), post_check=True),
    OpcodeSpec(
        OP.MAKE_CLOSURE,
        (
            ArgKind.FUNC,
            ArgKind.UINT,
            ArgKind.UINT,
            ArgKind.UINT,
            ArgKind.UINT,
            ArgKind.UINT,
            ArgKind.UINT,
            ArgKind.FLAGS,
        ),
    ),
    OpcodeSpec(OP.CELLIFY, (ArgKind.UINT,)),
    OpcodeSpec(OP.LOAD_CELL_REF, (ArgKind.UINT,)),
    OpcodeSpec(OP.LOAD_DEREF, (ArgKind.UINT,)),
    OpcodeSpec(OP.IMPORT, (ArgKind.MODULE,)),
    OpcodeSpec(OP.TRY, (ArgKind.OPT_JUMP, ArgKind.OPT_JUMP)),
    OpcodeSpec(OP.END_TRY, ()),
    OpcodeSpec(OP.RAISE, ()),
    OpcodeSpec(OP.HALT, ()),
)

assert len(OPCODE_SPECS) == len(OP)
assert all(int(spec.op) == index for index, spec in enumerate(OPCODE_SPECS))

OPCODE_BY_ID: dict[int, OpcodeSpec] = {int(spec.op): spec for spec in OPCODE_SPECS}
OPCODE_BY_NAME: dict[str, OpcodeSpec] = {spec.op.name: spec for spec in OPCODE_SPECS}
NAME_ARG_OPS: frozenset[OP] = frozenset(
    spec.op for spec in OPCODE_SPECS if ArgKind.NAME in spec.arg_kinds
)
JUMP_OPS: frozenset[OP] = frozenset(
    spec.op for spec in OPCODE_SPECS if ArgKind.JUMP in spec.arg_kinds
)
OPT_JUMP_OPS: frozenset[OP] = frozenset(
    spec.op for spec in OPCODE_SPECS if ArgKind.OPT_JUMP in spec.arg_kinds
)
POST_CHECK_OPS: frozenset[OP] = frozenset(
    spec.op for spec in OPCODE_SPECS if spec.post_check
)


@dataclass(frozen=True, slots=True)
class BinOpSpec:
    op: BinOp
    symbol: str
    ast_type: type[ast.operator | ast.cmpop]
    py_fn: Callable[[Any, Any], Any]
    foldable: bool = False
    in_place: bool = False


BINOP_SPECS: tuple[BinOpSpec, ...] = (
    BinOpSpec(BinOp.ADD, "+", ast.Add, operator.add, foldable=True),
    BinOpSpec(BinOp.SUB, "-", ast.Sub, operator.sub, foldable=True),
    BinOpSpec(BinOp.MUL, "*", ast.Mult, operator.mul, foldable=True),
    BinOpSpec(BinOp.TRUEDIV, "/", ast.Div, operator.truediv, foldable=False),
    BinOpSpec(BinOp.MOD, "%", ast.Mod, operator.mod, foldable=True),
    BinOpSpec(BinOp.EQ, "==", ast.Eq, operator.eq, foldable=True),
    BinOpSpec(BinOp.LT, "<", ast.Lt, operator.lt, foldable=True),
    BinOpSpec(BinOp.GT, ">", ast.Gt, operator.gt, foldable=True),
    BinOpSpec(BinOp.NE, "!=", ast.NotEq, operator.ne, foldable=True),
    BinOpSpec(BinOp.LE, "<=", ast.LtE, operator.le, foldable=True),
    BinOpSpec(BinOp.GE, ">=", ast.GtE, operator.ge, foldable=True),
    BinOpSpec(BinOp.IN, "in", ast.In, lambda left, right: left in right, foldable=False),
    BinOpSpec(BinOp.NOT_IN, "not in", ast.NotIn, lambda left, right: left not in right, foldable=False),
    BinOpSpec(BinOp.IS, "is", ast.Is, operator.is_, foldable=False),
    BinOpSpec(BinOp.IS_NOT, "is not", ast.IsNot, operator.is_not, foldable=False),
    BinOpSpec(BinOp.FLOORDIV, "//", ast.FloorDiv, operator.floordiv, foldable=True),
    BinOpSpec(BinOp.POW, "**", ast.Pow, operator.pow, foldable=False),
    BinOpSpec(BinOp.LSHIFT, "<<", ast.LShift, operator.lshift, foldable=True),
    BinOpSpec(BinOp.RSHIFT, ">>", ast.RShift, operator.rshift, foldable=True),
    BinOpSpec(BinOp.BITAND, "&", ast.BitAnd, operator.and_, foldable=True),
    BinOpSpec(BinOp.BITOR, "|", ast.BitOr, operator.or_, foldable=True),
    BinOpSpec(BinOp.BITXOR, "^", ast.BitXor, operator.xor, foldable=True),
    BinOpSpec(BinOp.IADD, "+=", ast.Add, operator.iadd, foldable=False, in_place=True),
    BinOpSpec(BinOp.ISUB, "-=", ast.Sub, operator.isub, foldable=False, in_place=True),
    BinOpSpec(BinOp.IMUL, "*=", ast.Mult, operator.imul, foldable=False, in_place=True),
    BinOpSpec(BinOp.ITRUEDIV, "/=", ast.Div, operator.itruediv, foldable=False, in_place=True),
    BinOpSpec(BinOp.IFLOORDIV, "//=", ast.FloorDiv, operator.ifloordiv, foldable=False, in_place=True),
    BinOpSpec(BinOp.IMOD, "%=", ast.Mod, operator.imod, foldable=False, in_place=True),
    BinOpSpec(BinOp.IPOW, "**=", ast.Pow, operator.ipow, foldable=False, in_place=True),
    BinOpSpec(BinOp.ILSHIFT, "<<=", ast.LShift, operator.ilshift, foldable=False, in_place=True),
    BinOpSpec(BinOp.IRSHIFT, ">>=", ast.RShift, operator.irshift, foldable=False, in_place=True),
    BinOpSpec(BinOp.IAND, "&=", ast.BitAnd, operator.iand, foldable=False, in_place=True),
    BinOpSpec(BinOp.IOR, "|=", ast.BitOr, operator.ior, foldable=False, in_place=True),
    BinOpSpec(BinOp.IXOR, "^=", ast.BitXor, operator.ixor, foldable=False, in_place=True),
)

AST_TO_BINOP: dict[type[ast.operator | ast.cmpop], BinOp] = {
    spec.ast_type: spec.op for spec in BINOP_SPECS if not spec.in_place
}
AUGASSIGN_AST_TO_BINOP: dict[type[ast.operator], BinOp] = {
    spec.ast_type: spec.op
    for spec in BINOP_SPECS
    if spec.in_place and issubclass(spec.ast_type, ast.operator)
}
COMPARE_AST_TO_BINOP: dict[type[ast.cmpop], BinOp] = {
    spec.ast_type: spec.op
    for spec in BINOP_SPECS
    if not spec.in_place and issubclass(spec.ast_type, ast.cmpop)
}
BINOP_PY_FN: dict[int, Callable[[Any, Any], Any]] = {
    int(spec.op): spec.py_fn for spec in BINOP_SPECS
}
FOLDABLE_BINOPS: dict[int, Callable[[Any, Any], Any]] = {
    int(spec.op): spec.py_fn for spec in BINOP_SPECS if spec.foldable
}
INPLACE_TO_BINOP: dict[int, BinOp] = {
    int(spec.op): AST_TO_BINOP[spec.ast_type] for spec in BINOP_SPECS if spec.in_place
}
INPLACE_BINOPS: frozenset[BinOp] = frozenset(BinOp(op_id) for op_id in INPLACE_TO_BINOP)


def encode_zigzag(value: int) -> int:
    return 2 * value if value >= 0 else -2 * value - 1


def decode_zigzag(value: int) -> int:
    return value // 2 if value % 2 == 0 else -(value + 1) // 2


@dataclass(slots=True)
class Instr:
    op: OP | int
    args: list[int | str] = field(default_factory=list)
    line: int = 0


@dataclass(frozen=True, slots=True)
class FuncMutabilityMeta:
    """In-memory immutability contract metadata for a compiled function (never serialized to .sp)."""

    unmut_params: frozenset[int] = frozenset()
    mut_params: frozenset[int] = frozenset()
    unmut_locals: frozenset[int] = frozenset()
    deep_unmut_locals: frozenset[int] = frozenset()


@dataclass(slots=True)
class Program:
    instrs: list[Instr] = field(default_factory=list)
    names: dict[str, int] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    funcs: dict[int, tuple[int, int]] = field(default_factory=dict)
    try_table: list[tuple[int, int, int, int]] = field(default_factory=list)
    mutability_meta: dict[int, FuncMutabilityMeta] = field(default_factory=dict)


def build_program_tables(
    instrs: list[Instr],
    *,
    min_func_id: int = 0,
) -> tuple[dict[int, tuple[int, int]], list[tuple[int, int, int, int]]]:
    """Compute function bounds and try-table entries for a Core IR instruction stream."""
    funcs: dict[int, tuple[int, int]] = {}
    definition_indices = [idx for idx, instr in enumerate(instrs) if instr.op == OP.DEF]
    for def_position, def_ip in enumerate(definition_indices):
        func_id = int(instrs[def_ip].args[0])
        if func_id < min_func_id:
            raise ParseError(
                line=instrs[def_ip].line,
                ip=def_ip,
                msg=f"DEF func_id must be >= {min_func_id}",
            )
        if func_id in funcs:
            raise ParseError(
                line=instrs[def_ip].line,
                ip=def_ip,
                msg=f"duplicate DEF func_id {func_id}",
            )
        end_ip = (
            definition_indices[def_position + 1]
            if def_position + 1 < len(definition_indices)
            else len(instrs)
        )
        last_ret_ip = -1
        for idx in range(def_ip + 1, end_ip):
            if instrs[idx].op == OP.RET:
                last_ret_ip = idx
        if last_ret_ip != -1:
            end_ip = last_ret_ip + 1
        else:
            for idx in range(def_ip + 1, end_ip):
                if instrs[idx].op == OP.HALT:
                    end_ip = idx
                    break
        funcs[func_id] = (def_ip + 1, end_ip)

    try_table: list[tuple[int, int, int, int]] = []
    pending_tries: list[list[int]] = []
    for idx, instr in enumerate(instrs):
        if instr.op == OP.TRY:
            catch_ip, finally_ip = int(instr.args[0]), int(instr.args[1])
            expected_ends = 1 + int(catch_ip != 0) + int(finally_ip != 0)
            pending_tries.append([idx, expected_ends, catch_ip, finally_ip])
        elif instr.op == OP.END_TRY:
            if not pending_tries:
                raise ParseError(line=instr.line, ip=idx, msg="END_TRY without TRY")
            active = pending_tries[-1]
            active[1] -= 1
            if active[1] == 0:
                try_ip, _, catch_ip, finally_ip = pending_tries.pop()
                try_table.append((try_ip, idx + 1, catch_ip, finally_ip))

    if pending_tries:
        last_line = instrs[-1].line if instrs else 0
        raise ParseError(line=last_line, ip=len(instrs), msg="TRY without END_TRY")

    return funcs, try_table


__all__ = [
    "SP_MAGIC_PREFIX",
    "SP_MIN_FORMAT_VERSION",
    "SP_FORMAT_VERSION",
    "SP_SUPPORTED_FORMAT_VERSIONS",
    "NAME_TABLE_MARKER",
    "CLOSURE_FLAG_VARARGS",
    "CLOSURE_FLAG_KWARGS",
    "CLOSURE_FLAG_LEGACY",
    "OP",
    "ArgKind",
    "OpcodeSpec",
    "OPCODE_SPECS",
    "OPCODE_BY_ID",
    "OPCODE_BY_NAME",
    "NAME_ARG_OPS",
    "JUMP_OPS",
    "OPT_JUMP_OPS",
    "POST_CHECK_OPS",
    "BinOp",
    "BinOpSpec",
    "BINOP_SPECS",
    "AST_TO_BINOP",
    "AUGASSIGN_AST_TO_BINOP",
    "COMPARE_AST_TO_BINOP",
    "BINOP_PY_FN",
    "FOLDABLE_BINOPS",
    "INPLACE_TO_BINOP",
    "INPLACE_BINOPS",
    "BuiltinID",
    "ModuleID",
    "encode_zigzag",
    "decode_zigzag",
    "Instr",
    "FuncMutabilityMeta",
    "Program",
    "build_program_tables",
]
