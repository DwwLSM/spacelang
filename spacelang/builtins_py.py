from __future__ import annotations

import math
import random
import re
import sys

from .ir import BuiltinID


def _builtin_callable(obj) -> bool:
    if callable(obj):
        return True
    from .vm_py import Closure

    return isinstance(obj, Closure)


def _builtin_names():
    return {
        int(BuiltinID.PRINT): print,
        int(BuiltinID.INPUT): input,
        int(BuiltinID.LEN): len,
        int(BuiltinID.INT): int,
        int(BuiltinID.FLOAT): float,
        int(BuiltinID.STR): str,
        int(BuiltinID.BOOL): bool,
        int(BuiltinID.ABS): abs,
        int(BuiltinID.RANGE): range,
        int(BuiltinID.TYPE): type,
        int(BuiltinID.OPEN): open,
        int(BuiltinID.GETATTR): getattr,
        int(BuiltinID.SETATTR): setattr,
        int(BuiltinID.CALLABLE): _builtin_callable,
        int(BuiltinID.REPR): repr,
        int(BuiltinID.ISINSTANCE): isinstance,
        int(BuiltinID.SET): set,
    }


BUILTINS = _builtin_names()
MATH_FUNCS = {
    int(BuiltinID.MATH_SQRT): math.sqrt,
    int(BuiltinID.MATH_SIN): math.sin,
    int(BuiltinID.MATH_COS): math.cos,
    int(BuiltinID.MATH_TAN): math.tan,
    int(BuiltinID.MATH_FLOOR): math.floor,
    int(BuiltinID.MATH_CEIL): math.ceil,
    int(BuiltinID.MATH_FABS): math.fabs,
    int(BuiltinID.MATH_EXP): math.exp,
    int(BuiltinID.MATH_LOG): math.log,
}
RANDOM_FUNCS = {
    int(BuiltinID.RANDOM_RANDOM): random.random,
    int(BuiltinID.RANDOM_RANDINT): random.randint,
}
OS_FUNCS = {int(BuiltinID.OS_SYSTEM): __import__("os").system}
RE_FUNCS = {int(BuiltinID.RE_COMPILE): re.compile}
SYS_FUNCS = {int(BuiltinID.SYS_EXIT): sys.exit}

ALL_BUILTINS = {
    **BUILTINS,
    **MATH_FUNCS,
    **RANDOM_FUNCS,
    **OS_FUNCS,
    **RE_FUNCS,
    **SYS_FUNCS,
}


__all__ = ["BUILTINS", "MATH_FUNCS", "RANDOM_FUNCS", "OS_FUNCS", "RE_FUNCS", "SYS_FUNCS", "ALL_BUILTINS"]
