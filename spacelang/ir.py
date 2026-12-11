"""Intermediate representation for the SpaceLang compiler."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import IntEnum
import operator
from typing import Any, Callable


NAME_TABLE_OPCODE = 53
USER_FUNC_ID_BASE = 10_000


class OP(IntEnum):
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
    # 53 is reserved for NAME_TABLE_OPCODE in the .sp wire format.
    UNARY_INVERT = 54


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
    MATH_SQRT = 1000
    MATH_SIN = 1001
    MATH_COS = 1002
    MATH_TAN = 1003
    MATH_FLOOR = 1004
    MATH_CEIL = 1005
    MATH_FABS = 1006
    MATH_EXP = 1007
    MATH_LOG = 1008
    RANDOM_RANDOM = 2000
    RANDOM_RANDINT = 2001
    OS_SYSTEM = 3000
    RE_COMPILE = 4000
    SYS_EXIT = 5000


class ModuleID(IntEnum):
    MATH = 0
    RANDOM = 1
    OS = 2
    RE = 3
    SYS = 4


@dataclass(frozen=True, slots=True)
class BinOpSpec:
    op: BinOp
    symbol: str
    ast_type: type[ast.operator | ast.cmpop]
    py_fn: Callable[[Any, Any], Any]
    foldable: bool = False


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
)

AST_TO_BINOP: dict[type[ast.operator | ast.cmpop], BinOp] = {
    spec.ast_type: spec.op for spec in BINOP_SPECS
}
AUGASSIGN_AST_TO_BINOP: dict[type[ast.operator], BinOp] = {
    spec.ast_type: spec.op
    for spec in BINOP_SPECS
    if issubclass(spec.ast_type, ast.operator)
}
COMPARE_AST_TO_BINOP: dict[type[ast.cmpop], BinOp] = {
    spec.ast_type: spec.op
    for spec in BINOP_SPECS
    if issubclass(spec.ast_type, ast.cmpop)
}
BINOP_PY_FN: dict[int, Callable[[Any, Any], Any]] = {
    int(spec.op): spec.py_fn for spec in BINOP_SPECS
}
FOLDABLE_BINOPS: dict[int, Callable[[Any, Any], Any]] = {
    int(spec.op): spec.py_fn for spec in BINOP_SPECS if spec.foldable
}


@dataclass(slots=True)
class Instr:
    op: OP | int
    args: list[int | str] = field(default_factory=list)
    line: int = 0


@dataclass(slots=True)
class Program:
    instrs: list[Instr] = field(default_factory=list)
    names: dict[str, int] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    funcs: dict[int, tuple[int, int]] = field(default_factory=dict)
    try_table: list[tuple[int, int, int, int]] = field(default_factory=list)


__all__ = [
    "NAME_TABLE_OPCODE",
    "USER_FUNC_ID_BASE",
    "OP",
    "BinOp",
    "BinOpSpec",
    "BINOP_SPECS",
    "AST_TO_BINOP",
    "AUGASSIGN_AST_TO_BINOP",
    "COMPARE_AST_TO_BINOP",
    "BINOP_PY_FN",
    "FOLDABLE_BINOPS",
    "BuiltinID",
    "ModuleID",
    "Instr",
    "Program",
]
