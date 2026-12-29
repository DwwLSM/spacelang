"""Bounded, sandboxed differential behavioral equivalence checker.

Compares two SpaceLang ``Program`` instances by executing them on top-level
code, deterministic ``input()`` feeds, and generated function arguments.
Uses the native C++20 sandboxed kernel (``spacelang.vm_cpp``) when available,
and falls back transparently to a pure-Python ``SafeVM`` subclass of
``spacelang.vm_py.VM`` (for Pyodide and unbuilt checkouts).

Security boundary: both engines run in-process over CPython objects, so this
is an application-level sandbox (static capability scan, builtin overrides,
dunder blocking, step/time/memory budgets) suitable for local developer tools,
not an OS-level process sandbox.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
import math
import operator
import random
import re
import reprlib
import string
import time
import types
from typing import Any, Callable, Mapping, Sequence

from .builtins_py import ALL_BUILTINS
from .errors import SandboxAbort, SpaceError
from .ir import BinOp, BuiltinID, Instr, ModuleID, OP, POST_CHECK_OPS, Program
from .vm_py import Cell, Closure, VM as PythonVM

ALLOWED_MODULES = frozenset({ModuleID.MATH, ModuleID.STD})  # pure math + bounded spacelang.std
MODULE_NAMES = {
    ModuleID.MATH: "math",
    ModuleID.RANDOM: "random",
    ModuleID.OS: "os",
    ModuleID.RE: "re",
    ModuleID.SYS: "sys",
    ModuleID.STD: "spacelang.std",
}
FORBIDDEN_BUILTINS = {
    BuiltinID.OPEN: "open",
    BuiltinID.RANDOM_RANDOM: "random.random",
    BuiltinID.RANDOM_RANDINT: "random.randint",
    BuiltinID.OS_SYSTEM: "os.system",
    BuiltinID.RE_COMPILE: "re.compile",
    BuiltinID.SYS_EXIT: "sys.exit",
}
DEFAULT_MAX_STEPS = 50_000
DEFAULT_MAX_SECONDS = 2.7
DEFAULT_PER_RUN_SECONDS = 1.0
DEFAULT_MAX_OUTPUT_CHARS = 65_536
DEFAULT_MAX_POWER_EXP = 1_000
DEFAULT_MAX_SEQ_LEN = 100_000
DEFAULT_MAX_INT_BITS = 16_384
DEFAULT_MAX_CALL_DEPTH = 256
DEFAULT_MAX_LOCAL_SLOT = 4_096
DEFAULT_MAX_STACK_DEPTH = 16_384
MAX_CASES_PER_FUNCTION = 24
MAX_RECORDED_CALLS = 64
_MAX_COMPARE_NODES = 250_000
_SHORT_REPR = reprlib.Repr()
_SHORT_REPR.maxlevel = 4
_SHORT_REPR.maxtuple = 6
_SHORT_REPR.maxlist = 6
_SHORT_REPR.maxdict = 6
_SHORT_REPR.maxset = 6
_SHORT_REPR.maxfrozenset = 6
_SHORT_REPR.maxstring = 64
_SHORT_REPR.maxother = 64


class _ComparisonLimitExceeded(Exception):
    """Raised internally when deep value comparison exceeds its node budget."""

_BLOCKED_TYPE_CONSTRUCTORS = frozenset({
    object,
    super,
    classmethod,
    staticmethod,
    property,
    memoryview,
})

_RESTRICTED_INTROSPECTION_TYPES: tuple[type, ...] = (
    Closure,
    Cell,
    types.GeneratorType,
    types.CoroutineType,
    types.AsyncGeneratorType,
    types.FrameType,
    types.TracebackType,
    types.CodeType,
    types.CellType,
)

_POST_CHECK_OPS = POST_CHECK_OPS


@dataclass(frozen=True)
class SandboxConfig:
    """Numeric resource ceilings for a single sandboxed VM execution."""

    max_steps: int = DEFAULT_MAX_STEPS
    max_seconds: float = DEFAULT_PER_RUN_SECONDS
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS
    max_power_exp: int = DEFAULT_MAX_POWER_EXP
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    max_int_bits: int = DEFAULT_MAX_INT_BITS


@dataclass
class SandboxEnv:
    """Per-run isolated hooks and output capture shared by Python and C++ VMs."""

    builtin_overrides: dict[int, Callable[..., Any]]
    import_override: Callable[[int, dict[str, Any]], Any]
    format_validator: Callable[[str], None]
    stdout_chunks: list[str]

    @classmethod
    def create(
        cls,
        *,
        stdin_lines: tuple[str, ...] = (),
        config: SandboxConfig | None = None,
    ) -> SandboxEnv:
        cfg = config or SandboxConfig()
        deadline = (
            (time.monotonic() + cfg.max_seconds)
            if (math.isfinite(cfg.max_seconds) and cfg.max_seconds > 0.0)
            else None
        )
        fmt_validator = _make_format_validator(cfg.max_seq_len, cfg.max_int_bits)
        import_override = _make_sandbox_import(
            cfg.max_int_bits,
            cfg.max_seq_len,
            deadline=deadline,
        )
        overrides, stdout_chunks = _make_sandbox_builtins(
            stdin_lines=stdin_lines,
            max_output_chars=cfg.max_output_chars,
            max_seq_len=cfg.max_seq_len,
            max_int_bits=cfg.max_int_bits,
            format_validator=fmt_validator,
        )
        return cls(
            builtin_overrides=overrides,
            import_override=import_override,
            format_validator=fmt_validator,
            stdout_chunks=stdout_chunks,
        )

    def stdout(self) -> str:
        return "".join(self.stdout_chunks)


def _resolve_config(
    config: SandboxConfig | None,
    *,
    max_steps: int | None = None,
    max_seconds: float | None = None,
) -> SandboxConfig:
    cfg = config if config is not None else SandboxConfig()
    updates: dict[str, Any] = {}
    if max_steps is not None:
        updates["max_steps"] = max_steps
    if max_seconds is not None:
        updates["max_seconds"] = max_seconds
    return replace(cfg, **updates) if updates else cfg

_SAFE_MATH_ATTRS: tuple[str, ...] = (
    "pi",
    "e",
    "tau",
    "inf",
    "nan",
    "sqrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "floor",
    "ceil",
    "trunc",
    "fabs",
    "fmod",
    "remainder",
    "exp",
    "expm1",
    "log",
    "log1p",
    "log2",
    "log10",
    "pow",
    "hypot",
    "degrees",
    "radians",
    "isfinite",
    "isinf",
    "isnan",
    "isclose",
    "copysign",
    "frexp",
    "ldexp",
    "modf",
    "cbrt",
    "erf",
    "erfc",
    "gamma",
    "lgamma",
    "gcd",
)
_FORMAT_DIGITS_RE = re.compile(r"\d+")
_FORMATTER = string.Formatter()

STDIN_FEEDS: tuple[tuple[str, ...], ...] = (
    ("0", "0", "0", "0"),
    ("1", "2", "3", "4"),
    ("5", "10", "3", "7"),
    ("-3", "7", "0", "2"),
    ("hello", "world", "test", "spacelang"),
    ("", "a", "ab", "xyz"),
)

_SCALAR_INTS = (0, 1, -1, 2, 3, 5, -4, 7)
_SCALAR_FLOATS = (0.0, 1.5, -2.5)
_SCALAR_STRS = ("", "a", "ab", "hello")
_SCALAR_BOOLS = (True, False)
_SCALAR_LISTS = ([], [1], [1, 2, 3], [3, -1, 0])
_SCALAR_DICTS = ({}, {"a": 1, "b": 2})


@dataclass(frozen=True)
class PurityReport:
    ok: bool
    reason: str | None = None
    uses_input: bool = False


@dataclass
class ExecutionOutcome:
    ok: bool
    return_value: Any = None
    stdout: str = ""
    stack: list[Any] = field(default_factory=list)
    globals_: dict[str, Any] = field(default_factory=dict)
    error_type: str | None = None
    error_cause: str | None = None
    error_msg: str | None = None
    abort_code: str | None = None
    steps: int = 0
    recorded_calls: list[tuple[int, tuple[Any, ...]]] = field(default_factory=list)


@dataclass(frozen=True)
class TopLevelFunction:
    func_id: int
    arity: int
    entry_ip: int
    end_ip: int
    called_from_toplevel: bool


def check_verifiable(program: Program) -> PurityReport:
    """Static pre-flight scan rejecting impure, non-deterministic, or unsafe ops."""
    reverse_names = {value: key for key, value in program.names.items()}
    uses_input = False

    for instr in program.instrs:
        op = OP(instr.op)
        if op in (OP.CALL_BUILTIN, OP.CALL_BUILTIN_KW, OP.CALL_BUILTIN_EX) and instr.args:
            func_id = int(instr.args[0])
            if func_id in FORBIDDEN_BUILTINS:
                return PurityReport(
                    ok=False,
                    reason=f"uses disallowed builtin {FORBIDDEN_BUILTINS[func_id]!r}",
                )
            if func_id == BuiltinID.INPUT:
                uses_input = True
        elif op == OP.IMPORT and instr.args:
            module_id = int(instr.args[0])
            if module_id not in ALLOWED_MODULES:
                mod_name = MODULE_NAMES.get(module_id, str(module_id))
                return PurityReport(
                    ok=False,
                    reason=f"imports disallowed module {mod_name!r}",
                )
        elif op in (OP.GET_ATTR, OP.STORE_ATTR, OP.CALL_METHOD) and instr.args:
            attr_name = reverse_names.get(int(instr.args[0]), "")
            if attr_name.startswith("__"):
                return PurityReport(
                    ok=False,
                    reason=f"accesses disallowed dunder attribute {attr_name!r}",
                )

    return PurityReport(ok=True, uses_input=uses_input)


def _build_safe_math_module(
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    deadline: float | None = None,
) -> types.ModuleType:
    """Create an isolated per-run math module with bounded combinatorial helpers."""
    mod = types.ModuleType("math")
    for attr in _SAFE_MATH_ATTRS:
        if hasattr(math, attr):
            setattr(mod, attr, getattr(math, attr))

    log2_e = math.log(2.0)

    def safe_factorial(x: Any) -> int:
        n = operator.index(x)
        if n < 0:
            return math.factorial(n)
        if n > max(2000, max_int_bits):
            raise SandboxAbort("resource_limit", "math.factorial argument exceeds sandbox limit")
        if n >= 2 and math.lgamma(n + 1) / log2_e > max_int_bits + 64:
            raise SandboxAbort("resource_limit", "math.factorial result exceeds sandbox limit")
        res = math.factorial(n)
        if int.bit_length(res) > max_int_bits:
            raise SandboxAbort("resource_limit", "math.factorial result exceeds sandbox limit")
        return res

    def safe_comb(n: Any, k: Any) -> int:
        ni = operator.index(n)
        ki = operator.index(k)
        if ni < 0 or ki < 0 or ki > ni or ki == 0 or ki == ni:
            return math.comb(ni, ki)
        m = min(ki, ni - ki)
        if m == 1:
            if int.bit_length(ni) > max_int_bits:
                raise SandboxAbort("resource_limit", "math.comb result exceeds sandbox limit")
            return ni
        if ni > (1 << 50):
            if m > max_int_bits or int.bit_length(ni) > max_int_bits:
                raise SandboxAbort("resource_limit", "math.comb result exceeds sandbox limit")
            est = m * max(1, (int.bit_length(ni) - 1) - int.bit_length(m))
            if est > max_int_bits + 64:
                raise SandboxAbort("resource_limit", "math.comb result exceeds sandbox limit")
        else:
            est_bits = (math.lgamma(ni + 1) - math.lgamma(m + 1) - math.lgamma(ni - m + 1)) / log2_e
            if est_bits > max_int_bits + 64:
                raise SandboxAbort("resource_limit", "math.comb result exceeds sandbox limit")
        res = math.comb(ni, ki)
        if int.bit_length(res) > max_int_bits:
            raise SandboxAbort("resource_limit", "math.comb result exceeds sandbox limit")
        return res

    def safe_perm(n: Any, k: Any = None) -> int:
        ni = operator.index(n)
        ki = ni if k is None else operator.index(k)
        if ni < 0 or ki < 0 or ki > ni or ki == 0:
            return math.perm(ni, k)
        if ki == 1:
            if int.bit_length(ni) > max_int_bits:
                raise SandboxAbort("resource_limit", "math.perm result exceeds sandbox limit")
            return ni
        if ni > (1 << 50):
            if ki > max_int_bits or int.bit_length(ni) > max_int_bits:
                raise SandboxAbort("resource_limit", "math.perm result exceeds sandbox limit")
            est = ki * max(1, int.bit_length(ni - ki + 1) - 1)
            if est > max_int_bits + 64:
                raise SandboxAbort("resource_limit", "math.perm result exceeds sandbox limit")
        else:
            est_bits = (math.lgamma(ni + 1) - math.lgamma(ni - ki + 1)) / log2_e
            if est_bits > max_int_bits + 64:
                raise SandboxAbort("resource_limit", "math.perm result exceeds sandbox limit")
        res = math.perm(ni, ki)
        if int.bit_length(res) > max_int_bits:
            raise SandboxAbort("resource_limit", "math.perm result exceeds sandbox limit")
        return res

    def safe_lcm(*args: Any) -> int:
        if len(args) > max_seq_len:
            raise SandboxAbort("resource_limit", "math.lcm argument count exceeds sandbox limit")
        ints = [operator.index(a) for a in args]
        for val in ints:
            if int.bit_length(val) > max_int_bits:
                raise SandboxAbort("resource_limit", "math.lcm argument exceeds sandbox limit")
        if not ints:
            return 1
        if any(val == 0 for val in ints):
            return 0
        acc = abs(ints[0])
        for idx, val in enumerate(ints[1:], 1):
            if deadline is not None and (idx & 255) == 0 and time.monotonic() > deadline:
                raise SandboxAbort("time_limit", "math.lcm exceeded wall-clock limit")
            av = abs(val)
            q = av // math.gcd(acc, av)
            if int.bit_length(acc) + int.bit_length(q) > max_int_bits + 1:
                raise SandboxAbort("resource_limit", "math.lcm result exceeds sandbox limit")
            acc *= q
            if int.bit_length(acc) > max_int_bits:
                raise SandboxAbort("resource_limit", "math.lcm result exceeds sandbox limit")
        return acc

    def safe_prod(iterable: Any, *, start: Any = 1) -> Any:
        checked = _check_and_materialize_iterable(iterable, max_seq_len, "math.prod input")
        _check_value_size(start, max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        acc = start
        for idx, item in enumerate(checked, 1):
            if deadline is not None and (idx & 255) == 0 and time.monotonic() > deadline:
                raise SandboxAbort("time_limit", "math.prod exceeded wall-clock limit")
            _check_python_binary_op(
                BinOp.MUL,
                acc,
                item,
                max_seq_len=max_seq_len,
                max_int_bits=max_int_bits,
            )
            acc = acc * item
            _check_value_size(acc, max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        return acc

    mod.factorial = safe_factorial  # type: ignore[attr-defined]
    mod.comb = safe_comb  # type: ignore[attr-defined]
    mod.perm = safe_perm  # type: ignore[attr-defined]
    mod.lcm = safe_lcm  # type: ignore[attr-defined]
    mod.prod = safe_prod  # type: ignore[attr-defined]
    return mod


def _is_std_typed_container_type(tp: Any) -> bool:
    return (
        isinstance(tp, type)
        and tp.__name__ in (
            "IntArray",
            "FloatArray",
            "ByteBuffer",
            "IntView",
            "FloatView",
            "ByteView",
        )
        and tp.__module__ in ("spacelang._spacelang_std", "spacelang.std._pyfallback")
    )


def _is_std_typed_container(obj: Any) -> bool:
    return _is_std_typed_container_type(type(obj))


def _build_safe_std_module(
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> types.ModuleType:
    """Return a per-run resource-bounded `spacelang.std` proxy module for sandboxes."""
    from . import std as real_std

    mod = types.ModuleType("spacelang.std")

    def _make_bounded_ctor(real_ctor: Any, label: str) -> Callable[..., Any]:
        def _ctor(*args: Any) -> Any:
            if args:
                first = args[0]
                if isinstance(first, int) and not isinstance(first, bool):
                    if first > max_seq_len:
                        raise SandboxAbort("resource_limit", f"{label} length exceeds sandbox limit")
                else:
                    checked = _check_and_materialize_iterable(first, max_seq_len, f"{label} input")
                    args = (checked, *args[1:])
            out = real_ctor(*args)
            if len(out) > max_seq_len:
                raise SandboxAbort("resource_limit", f"{label} length exceeds sandbox limit")
            return out

        return _ctor

    def safe_popcount(x: Any) -> int:
        if isinstance(x, int) and not isinstance(x, bool) and int.bit_length(x) > max_int_bits:
            raise SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit")
        return real_std.popcount(x)

    safe_hints = types.ModuleType("spacelang.std.hints")

    def safe_unroll(n: Any) -> range:
        r = real_std.hints.unroll(n)
        try:
            rlen = len(r)
        except OverflowError as exc:
            raise SandboxAbort("resource_limit", "unroll range exceeds sandbox limit") from exc
        if rlen > max_seq_len:
            raise SandboxAbort("resource_limit", "unroll range exceeds sandbox limit")
        return r

    safe_hints.likely = real_std.hints.likely  # type: ignore[attr-defined]
    safe_hints.unlikely = real_std.hints.unlikely  # type: ignore[attr-defined]
    safe_hints.unroll = safe_unroll  # type: ignore[attr-defined]
    safe_hints.unmut = real_std.hints.unmut  # type: ignore[attr-defined]
    safe_hints.mut = real_std.hints.mut  # type: ignore[attr-defined]
    safe_hints.freeze = real_std.hints.freeze  # type: ignore[attr-defined]

    mod.IntArray = _make_bounded_ctor(real_std.IntArray, "IntArray")  # type: ignore[attr-defined]
    mod.FloatArray = _make_bounded_ctor(real_std.FloatArray, "FloatArray")  # type: ignore[attr-defined]
    mod.ByteBuffer = _make_bounded_ctor(real_std.ByteBuffer, "ByteBuffer")  # type: ignore[attr-defined]
    mod.FastRng = real_std.FastRng  # type: ignore[attr-defined]
    mod.hints = safe_hints  # type: ignore[attr-defined]
    mod.view = real_std.view  # type: ignore[attr-defined]
    mod.sum = real_std.sum  # type: ignore[attr-defined]
    mod.dot = real_std.dot  # type: ignore[attr-defined]
    mod.min = real_std.min  # type: ignore[attr-defined]
    mod.max = real_std.max  # type: ignore[attr-defined]
    mod.argmin = real_std.argmin  # type: ignore[attr-defined]
    mod.argmax = real_std.argmax  # type: ignore[attr-defined]
    mod.sort = real_std.sort  # type: ignore[attr-defined]
    mod.lower_bound = real_std.lower_bound  # type: ignore[attr-defined]
    mod.prefix_sum = real_std.prefix_sum  # type: ignore[attr-defined]
    mod.fill = real_std.fill  # type: ignore[attr-defined]
    mod.popcount = safe_popcount  # type: ignore[attr-defined]
    mod.clz = real_std.clz  # type: ignore[attr-defined]
    mod.ctz = real_std.ctz  # type: ignore[attr-defined]
    mod.rotl64 = real_std.rotl64  # type: ignore[attr-defined]
    mod.rotr64 = real_std.rotr64  # type: ignore[attr-defined]
    mod.gcd = real_std.gcd  # type: ignore[attr-defined]
    mod.isqrt = real_std.isqrt  # type: ignore[attr-defined]
    mod.powmod = real_std.powmod  # type: ignore[attr-defined]
    mod.is_prime = real_std.is_prime  # type: ignore[attr-defined]
    return mod


def _make_sandbox_import(
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    deadline: float | None = None,
) -> Callable[[int, dict[str, Any]], Any]:
    """Return a per-run import hook backed by restricted math and spacelang.std modules."""
    safe_math = _build_safe_math_module(
        max_int_bits=max_int_bits,
        max_seq_len=max_seq_len,
        deadline=deadline,
    )
    safe_std: types.ModuleType | None = None

    def sandbox_import(module_id: int, globals_: dict[str, Any]) -> Any:
        nonlocal safe_std
        if module_id not in ALLOWED_MODULES:
            raise SandboxAbort(
                "unsafe_operation",
                f"module id {module_id} is disallowed in sandbox",
            )
        if module_id == int(ModuleID.STD):
            if safe_std is None:
                safe_std = _build_safe_std_module(
                    max_seq_len=max_seq_len,
                    max_int_bits=max_int_bits,
                )
            return safe_std
        globals_.setdefault("math", safe_math)
        return safe_math

    return sandbox_import


_MISSING_FMT_ARG = object()


def _check_container_graph(
    obj: Any,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
    what: str = "container traversal",
    for_repr: bool = True,
    budget: list[int] | None = None,
) -> int:
    is_container = isinstance(obj, (list, tuple, dict, set, frozenset))
    if not for_repr and not is_container:
        if budget is not None:
            if budget[0] < 1:
                raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")
            budget[0] -= 1
        return 1
    initial_budget = budget[0] if budget is not None else (max_seq_len if for_repr else (max_seq_len + 16))
    remaining = initial_budget
    ancestors: set[int] = set()
    max_depth = 256

    def spend(cost: int) -> None:
        nonlocal remaining
        if cost > remaining:
            raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")
        remaining -= cost

    def visit(cur: Any, depth: int) -> None:
        if depth > max_depth:
            raise SandboxAbort("resource_limit", f"{what} nesting depth exceeds sandbox limit")
        if isinstance(cur, (str, bytes, bytearray)):
            sz = _try_sized_len(cur, what)
            if sz is not None:
                if sz > max_seq_len:
                    raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")
                spend(max(1, sz) if for_repr else 1)
            else:
                spend(1)
            return
        if isinstance(cur, int) and not isinstance(cur, bool):
            bits = int.bit_length(cur)
            if bits > max_int_bits:
                raise SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit")
            spend(max(1, bits // 3) if for_repr else 1)
            return
        if not isinstance(cur, (list, tuple, dict, set, frozenset)):
            spend(1)
            return
        obj_id = id(cur)
        if obj_id in ancestors:
            spend(1)
            return
        spend(1)
        sz = _try_sized_len(cur, what)
        if sz is not None and sz > max_seq_len:
            raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")
        ancestors.add(obj_id)
        try:
            if isinstance(cur, dict):
                for key, val in list(cur.items()):
                    visit(key, depth + 1)
                    visit(val, depth + 1)
            else:
                for item in list(cur):
                    visit(item, depth + 1)
        finally:
            ancestors.discard(obj_id)

    visit(obj, 0)
    if budget is not None:
        budget[0] = remaining
    return initial_budget - remaining


def _check_hashable_key(
    key: Any,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> None:
    if isinstance(key, (tuple, frozenset, list, dict, set)):
        _check_container_graph(
            key,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            what="hashable container key",
            for_repr=False,
        )


def _check_hashable_keys(
    keys: Sequence[Any],
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
    budget: list[int] | None = None,
    seen: dict[int, int] | None = None,
) -> None:
    shared_budget = budget if budget is not None else [max_seq_len + 16]
    seen_costs = seen if seen is not None else {}
    for key in keys:
        if not isinstance(key, (tuple, frozenset, list, dict, set)):
            continue
        key_id = id(key)
        cached = seen_costs.get(key_id)
        if cached is not None:
            cost = 1 if isinstance(key, frozenset) else cached
            if cost > shared_budget[0]:
                raise SandboxAbort("resource_limit", "hashable container key exceeds sandbox limit")
            shared_budget[0] -= cost
            continue
        cost = _check_container_graph(
            key,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            what="hashable container key",
            for_repr=False,
            budget=shared_budget,
        )
        seen_costs[key_id] = cost


def _check_print_args(
    args: Sequence[Any],
    kwargs: Mapping[str, Any] | None = None,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> None:
    budget = [max_seq_len]
    has_sep = kwargs is not None and "sep" in kwargs and kwargs["sep"] is not None
    per_gap = 1
    if has_sep:
        sep_val = kwargs["sep"]  # type: ignore[index]
        sep_cost = _check_container_graph(
            sep_val,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            what="print output",
            for_repr=True,
            budget=budget,
        )
        per_gap = len(sep_val) if type(sep_val) is str else sep_cost
    if len(args) > 1:
        gaps = (len(args) - 2) if has_sep else (len(args) - 1)
        if per_gap > 0 and gaps > 0:
            extra = gaps * per_gap
            if extra > budget[0]:
                raise SandboxAbort("resource_limit", "print output exceeds sandbox limit")
            budget[0] -= extra
    for item in args:
        _check_container_graph(
            item,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            what="print output",
            for_repr=True,
            budget=budget,
        )
    if kwargs:
        for kname, item in kwargs.items():
            if kname == "sep" and has_sep:
                continue
            _check_container_graph(
                item,
                max_seq_len=max_seq_len,
                max_int_bits=max_int_bits,
                what="print output",
                for_repr=True,
                budget=budget,
            )


def validate_format_string(
    fmt: str,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    *,
    args: Sequence[Any] | None = None,
    kwargs: Mapping[str, Any] | None = None,
    is_map: bool = False,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> None:
    """Validate a runtime str.format / str.format_map template and bound output size."""
    if len(fmt) > max_seq_len:
        raise SandboxAbort("resource_limit", "format output exceeds sandbox limit")
    try:
        parsed = list(_FORMATTER.parse(fmt))
    except ValueError:
        # Malformed format syntax — allow Python's str.format to raise ValueError
        # consistently on both target and candidate programs.
        return
    has_call_args = args is not None or kwargs is not None
    estimated_len = 0
    traversal_budget = [max_seq_len]
    auto_idx = 0
    for literal_text, field_name, format_spec, _conversion in parsed:
        if literal_text:
            estimated_len += len(literal_text)
            if estimated_len > max_seq_len:
                raise SandboxAbort("resource_limit", "format output exceeds sandbox limit")
        if field_name is not None:
            if "." in field_name or "[" in field_name or "]" in field_name:
                raise SandboxAbort(
                    "unsafe_operation",
                    f"format field traversal {field_name!r} is disallowed in sandbox",
                )
        max_spec_width = 0
        if format_spec:
            if "{" in format_spec or "}" in format_spec:
                raise SandboxAbort(
                    "unsafe_operation",
                    "nested format specifications are disallowed in sandbox",
                )
            for match in _FORMAT_DIGITS_RE.finditer(format_spec):
                digits = match.group(0).lstrip("0")
                if len(digits) > 18 or (digits and int(digits) > max_seq_len):
                    raise SandboxAbort(
                        "resource_limit",
                        "format width exceeds sandbox limit",
                    )
                num = int(digits) if digits else 0
                if num > max_spec_width:
                    max_spec_width = num
        if field_name is None:
            continue
        val_cost = 1
        if has_call_args:
            val: Any = _MISSING_FMT_ARG
            if is_map:
                if args and isinstance(args[0], (dict, types.MappingProxyType)):
                    val = args[0].get(field_name, _MISSING_FMT_ARG)
            else:
                if field_name == "":
                    idx = auto_idx
                    auto_idx += 1
                    if args is not None and idx < len(args):
                        val = args[idx]
                elif field_name.isascii() and field_name.isdigit():
                    digits = field_name.lstrip("0")
                    if len(digits) <= 18:
                        idx = int(digits) if digits else 0
                        if args is not None and idx < len(args):
                            val = args[idx]
                elif kwargs is not None and field_name in kwargs:
                    val = kwargs[field_name]
            if val is not _MISSING_FMT_ARG:
                if isinstance(val, (str, bytes, bytearray)):
                    val_cost = max(1, len(val))
                elif isinstance(val, int) and not isinstance(val, bool):
                    bits = int.bit_length(val)
                    if bits > max_int_bits:
                        raise SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit")
                    val_cost = max(1, bits // 3)
                elif isinstance(val, (list, tuple, dict, set, frozenset)):
                    val_cost = max(
                        1,
                        _check_container_graph(
                            val,
                            max_seq_len=max_seq_len,
                            max_int_bits=max_int_bits,
                            what="format output",
                            for_repr=True,
                            budget=traversal_budget,
                        ),
                    )
        estimated_len += max(max_spec_width, val_cost)
        if estimated_len > max_seq_len:
            raise SandboxAbort("resource_limit", "format output exceeds sandbox limit")


def _make_format_validator(
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> Callable[..., None]:
    def _validate(
        fmt: str,
        *,
        args: Sequence[Any] | None = None,
        kwargs: Mapping[str, Any] | None = None,
        is_map: bool = False,
    ) -> None:
        validate_format_string(
            fmt,
            max_seq_len=max_seq_len,
            args=args,
            kwargs=kwargs,
            is_map=is_map,
            max_int_bits=max_int_bits,
        )

    _validate._accepts_call_args = True  # type: ignore[attr-defined]
    return _validate


def _try_sized_len(value: Any, what: str) -> int | None:
    try:
        return len(value)
    except OverflowError as exc:
        raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit") from exc
    except TypeError:
        return None


def _check_and_materialize_iterable(
    iterable: Any,
    budget: int,
    what: str,
    *,
    skip_mapping: bool = False,
) -> Any:
    sized = _try_sized_len(iterable, what)
    if sized is not None:
        if sized > budget:
            raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")
        return iterable
    if skip_mapping and hasattr(iterable, "keys"):
        return iterable
    try:
        it = iter(iterable)
    except TypeError:
        return iterable
    materialized: list[Any] = []
    for item in it:
        if len(materialized) >= budget:
            raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")
        materialized.append(item)
    return materialized


def _check_and_materialize_join(
    iterable: Any,
    sep_len: int,
    max_seq_len: int,
) -> Any:
    if isinstance(iterable, str):
        count = len(iterable)
        if count > 0 and count + (count - 1) * sep_len > max_seq_len:
            raise SandboxAbort("resource_limit", "join result exceeds sandbox limit")
        return iterable
    if isinstance(iterable, (list, tuple, set, frozenset, dict)):
        count = len(iterable)
        if count > 0:
            total = (count - 1) * sep_len
            if total > max_seq_len:
                raise SandboxAbort("resource_limit", "join result exceeds sandbox limit")
            for item in iterable:
                item_len = _try_sized_len(item, "join result")
                if item_len is None:
                    continue
                total += item_len
                if total > max_seq_len:
                    raise SandboxAbort("resource_limit", "join result exceeds sandbox limit")
        return iterable
    try:
        it = iter(iterable)
    except TypeError:
        return iterable
    materialized: list[Any] = []
    total = 0
    seen = 0
    for item in it:
        if seen >= max_seq_len:
            raise SandboxAbort("resource_limit", "join result exceeds sandbox limit")
        if seen > 0:
            if sep_len > max_seq_len or total > max_seq_len - sep_len:
                raise SandboxAbort("resource_limit", "join result exceeds sandbox limit")
            total += sep_len
        seen += 1
        item_len = _try_sized_len(item, "join result")
        if item_len is not None:
            if item_len > max_seq_len or total > max_seq_len - item_len:
                raise SandboxAbort("resource_limit", "join result exceeds sandbox limit")
            total += item_len
        materialized.append(item)
    return materialized


def _check_value_size(
    value: Any,
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> None:
    if isinstance(value, int) and not isinstance(value, bool):
        if int.bit_length(value) > max_int_bits:
            raise SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit")
        return
    if isinstance(value, (str, bytes, bytearray, list, tuple, dict, set, frozenset, range)) or _is_std_typed_container(value):
        length = _try_sized_len(value, "container length")
        if length is not None and length > max_seq_len:
            raise SandboxAbort("resource_limit", "container length exceeds sandbox limit")


def _infer_int_str_base(raw_input: str | bytes | bytearray, base: int) -> int:
    if base != 0:
        return base
    text = raw_input if isinstance(raw_input, str) else bytes(raw_input).decode("latin1")
    stripped = text.lstrip(" \t\n\r\x0b\x0c")
    if stripped.startswith(("+", "-")):
        stripped = stripped[1:]
    if stripped.startswith(("0b", "0B")):
        return 2
    if stripped.startswith(("0o", "0O")):
        return 8
    if stripped.startswith(("0x", "0X")):
        return 16
    return 10


def _max_int_str_digits(base: int, max_int_bits: int) -> int:
    if base == 2:
        return max_int_bits + 16
    if 3 <= base <= 36:
        return max(64, int(math.ceil(max_int_bits / math.log2(base))) + 16)
    return max_int_bits + 16


def _check_int_str_input(
    raw_input: str | bytes | bytearray,
    base: int,
    max_int_bits: int,
    what: str,
) -> None:
    if len(raw_input) > max_int_bits + 64:
        raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")
    eff_base = _infer_int_str_base(raw_input, base)
    if len(raw_input) > _max_int_str_digits(eff_base, max_int_bits):
        raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")


def _make_sandbox_builtins(
    *,
    stdin_lines: tuple[str, ...] = (),
    max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
    format_validator: Callable[[str], None] | None = None,
) -> tuple[dict[int, Callable[..., Any]], list[str]]:
    """Build per-run thread-safe builtin overrides shared by C++ and Python kernels."""
    stdout_chunks: list[str] = []
    stdout_len = 0
    stdin_pos = 0

    def safe_print(*args: Any, sep: str | None = " ", end: str | None = "\n", file: Any = None, flush: bool = False) -> None:
        nonlocal stdout_len
        del flush
        if file is not None:
            raise SandboxAbort("unsafe_operation", "print(file=...) is disallowed in sandbox")
        eff_sep: Any = " " if sep is None else sep
        eff_end: Any = "\n" if end is None else end
        _check_print_args(
            args,
            {"sep": eff_sep, "end": eff_end},
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
        )
        if not isinstance(eff_sep, str):
            raise TypeError(f"sep must be None or a string, not {type(eff_sep).__name__}")
        if not isinstance(eff_end, str):
            raise TypeError(f"end must be None or a string, not {type(eff_end).__name__}")
        text = eff_sep.join(str(item) for item in args) + eff_end
        if stdout_len + len(text) > max_output_chars:
            raise SandboxAbort("output_limit", "printed output exceeded sandbox limit")
        stdout_len += len(text)
        stdout_chunks.append(text)

    def safe_input(prompt: Any = "") -> str:
        nonlocal stdin_pos
        if prompt:
            safe_print(prompt, end="")
        if stdin_pos >= len(stdin_lines):
            raise EOFError("EOF when reading a line")
        line = stdin_lines[stdin_pos]
        stdin_pos += 1
        return line

    def safe_int(*args: Any, **kwargs: Any) -> int:
        if args and isinstance(args[0], (str, bytes, bytearray)):
            raw_base = args[1] if len(args) >= 2 else kwargs.get("base", 10)
            if isinstance(raw_base, int):
                _check_int_str_input(args[0], int(raw_base), max_int_bits, "int() string input")
        result = int(*args, **kwargs)
        _check_value_size(result, max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        return result

    def safe_str(*args: Any, **kwargs: Any) -> str:
        target_obj = args[0] if args else kwargs.get("object", _MISSING_FMT_ARG)
        if target_obj is not _MISSING_FMT_ARG:
            _check_container_graph(
                target_obj,
                max_seq_len=max_seq_len,
                max_int_bits=max_int_bits,
                what="str conversion",
                for_repr=True,
            )
        result = str(*args, **kwargs)
        _check_value_size(result, max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        return result

    def safe_repr(*args: Any, **kwargs: Any) -> str:
        if args:
            _check_container_graph(
                args[0],
                max_seq_len=max_seq_len,
                max_int_bits=max_int_bits,
                what="repr output",
                for_repr=True,
            )
        result = repr(*args, **kwargs)
        _check_value_size(result, max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        return result

    def safe_set(*args: Any, **kwargs: Any) -> set[Any]:
        if args:
            checked = _check_and_materialize_iterable(args[0], max_seq_len, "set input length")
            if isinstance(checked, (list, tuple, set, frozenset, dict)):
                _check_hashable_keys(
                    list(checked),
                    max_seq_len=max_seq_len,
                    max_int_bits=max_int_bits,
                )
            args = (checked, *args[1:])
        result = set(*args, **kwargs)
        _check_value_size(result, max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        return result

    def safe_range(*args: Any) -> range:
        result = range(*args)
        try:
            rlen = len(result)
        except OverflowError as exc:
            raise SandboxAbort("resource_limit", "range size exceeds sandbox limit") from exc
        if rlen > max_seq_len:
            raise SandboxAbort("resource_limit", "range size exceeds sandbox limit")
        return result

    def safe_type(*args: Any) -> type:
        if len(args) != 1:
            raise SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox")
        return type(args[0])

    def safe_getattr(obj: Any, attr: Any, *default: Any) -> Any:
        if type(attr) is not str:
            raise SandboxAbort("unsafe_operation", "getattr attribute name must be a plain str in sandbox")
        if str.startswith(attr, "_"):
            raise SandboxAbort("unsafe_operation", f"getattr on {attr!r} is disallowed in sandbox")
        if isinstance(obj, _RESTRICTED_INTROSPECTION_TYPES):
            raise SandboxAbort("unsafe_operation", "restricted introspection attribute access is disallowed in sandbox")
        if isinstance(obj, type) and attr == "mro":
            raise SandboxAbort("unsafe_operation", "type.mro access is disallowed in sandbox")
        if attr in ("format", "format_map"):
            if type(obj) is not str:
                raise SandboxAbort("unsafe_operation", "unbound format access is disallowed in sandbox")
            if format_validator is not None:
                format_validator(obj)
            else:
                raise SandboxAbort("unsafe_operation", "format attribute requires validator in sandbox")
        return getattr(obj, attr, *default)

    def safe_setattr(obj: Any, attr: Any, value: Any) -> None:
        if type(attr) is not str:
            raise SandboxAbort("unsafe_operation", "setattr attribute name must be a plain str in sandbox")
        if str.startswith(attr, "_"):
            raise SandboxAbort("unsafe_operation", f"setattr on {attr!r} is disallowed in sandbox")
        if isinstance(obj, (types.ModuleType, type) + _RESTRICTED_INTROSPECTION_TYPES):
            raise SandboxAbort("unsafe_operation", "mutating module/type/introspection attributes is disallowed in sandbox")
        setattr(obj, attr, value)

    def _blocked(name: str) -> Callable[..., Any]:
        def _deny(*args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            raise SandboxAbort("unsafe_operation", f"builtin {name!r} is disallowed in sandbox")

        return _deny

    overrides: dict[int, Callable[..., Any]] = {
        BuiltinID.PRINT: safe_print,
        BuiltinID.INPUT: safe_input,
        BuiltinID.INT: safe_int,
        BuiltinID.STR: safe_str,
        BuiltinID.RANGE: safe_range,
        BuiltinID.TYPE: safe_type,
        BuiltinID.GETATTR: safe_getattr,
        BuiltinID.SETATTR: safe_setattr,
        BuiltinID.REPR: safe_repr,
        BuiltinID.SET: safe_set,
    }
    for builtin_id, builtin_name in FORBIDDEN_BUILTINS.items():
        overrides[builtin_id] = _blocked(builtin_name)
    return overrides, stdout_chunks


def _estimate_percent_arg_cost(
    arg_obj: Any,
    conv: str,
    has_prec: bool,
    spec_prec: int,
    max_seq_len: int,
    max_int_bits: int,
    traversal_budget: list[int],
) -> int:
    if isinstance(arg_obj, (str, bytes, bytearray)):
        cost = len(arg_obj)
        if cost > max_seq_len:
            raise SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit")
        if has_prec and conv in ("s", "r", "a", "b") and spec_prec < cost:
            cost = spec_prec
        return max(1, cost)
    if isinstance(arg_obj, int) and not isinstance(arg_obj, bool):
        bits = int.bit_length(arg_obj)
        if bits > max_int_bits:
            raise SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit")
        return max(1, bits // 3)
    if isinstance(arg_obj, (list, tuple, dict, set, frozenset)):
        cost = _check_container_graph(
            arg_obj,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            what="printf formatted output",
            for_repr=True,
            budget=traversal_budget,
        )
        if has_prec and conv in ("s", "r", "a", "b") and spec_prec < cost:
            cost = spec_prec
        return max(1, cost)
    return 1


def _check_percent_format(
    fmt: str | bytes | bytearray,
    right: Any,
    max_seq_len: int,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> None:
    is_unicode = isinstance(fmt, str)
    if len(fmt) > max_seq_len:
        raise SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit")
    fmt_str = fmt if is_unicode else bytes(fmt).decode("latin1")
    right_is_tuple = isinstance(right, tuple)
    right_is_dict = type(right) is dict
    tuple_len = len(right) if right_is_tuple else 1

    def check_star_arg(idx: int, what: str) -> int:
        if idx >= tuple_len:
            return 0
        item = right[idx] if right_is_tuple else right
        if isinstance(item, int):
            mag = abs(int(item))
            if mag > max_seq_len:
                raise SandboxAbort("resource_limit", f"printf {what} exceeds sandbox limit")
            return mag
        return 0

    i = 0
    arg_idx = 0
    n = len(fmt_str)
    estimated_len = 0
    traversal_budget = [max_seq_len]
    while i < n:
        if fmt_str[i] != "%":
            estimated_len += 1
            if estimated_len > max_seq_len:
                raise SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit")
            i += 1
            continue
        if i + 1 < n and fmt_str[i + 1] == "%":
            estimated_len += 1
            if estimated_len > max_seq_len:
                raise SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit")
            i += 2
            continue
        i += 1
        has_mapping = False
        key_start = 0
        key_end = 0
        if i < n and fmt_str[i] == "(":
            has_mapping = True
            i += 1
            key_start = i
            depth = 1
            while i < n and depth > 0:
                if fmt_str[i] == "(":
                    depth += 1
                elif fmt_str[i] == ")":
                    depth -= 1
                    if depth == 0:
                        key_end = i
                i += 1
        while i < n and fmt_str[i] in "#0- +":
            i += 1
        spec_width = 0
        if i < n and fmt_str[i] == "*":
            i += 1
            spec_width = check_star_arg(arg_idx, "width")
            arg_idx += 1
        else:
            width = 0
            while i < n and "0" <= fmt_str[i] <= "9":
                width = width * 10 + (ord(fmt_str[i]) - ord("0"))
                if width > max_seq_len:
                    raise SandboxAbort("resource_limit", "printf width exceeds sandbox limit")
                i += 1
            spec_width = width
        has_prec = False
        spec_prec = 0
        if i < n and fmt_str[i] == ".":
            has_prec = True
            i += 1
            if i < n and fmt_str[i] == "*":
                i += 1
                spec_prec = check_star_arg(arg_idx, "precision")
                arg_idx += 1
            else:
                prec = 0
                while i < n and "0" <= fmt_str[i] <= "9":
                    prec = prec * 10 + (ord(fmt_str[i]) - ord("0"))
                    if prec > max_seq_len:
                        raise SandboxAbort("resource_limit", "printf precision exceeds sandbox limit")
                    i += 1
                spec_prec = prec
        while i < n and fmt_str[i] in "hlL":
            i += 1
        conv = ""
        bound_arg: Any = _MISSING_FMT_ARG
        if i < n:
            conv = fmt_str[i]
            i += 1
            if has_mapping:
                if right_is_dict and key_end >= key_start:
                    lookup_key: Any = fmt_str[key_start:key_end] if is_unicode else bytes(fmt[key_start:key_end])
                    bound_arg = right.get(lookup_key, _MISSING_FMT_ARG)
            else:
                if right_is_tuple:
                    if arg_idx < tuple_len:
                        bound_arg = right[arg_idx]
                elif arg_idx == 0:
                    bound_arg = right
                arg_idx += 1
        contrib = spec_width
        if conv in "diuoxXeEfFgG" and spec_prec > contrib:
            contrib = spec_prec
        if bound_arg is not _MISSING_FMT_ARG:
            arg_cost = _estimate_percent_arg_cost(
                bound_arg,
                conv,
                has_prec,
                spec_prec,
                max_seq_len,
                max_int_bits,
                traversal_budget,
            )
            if arg_cost > contrib:
                contrib = arg_cost
        if contrib < 1:
            contrib = 1
        estimated_len += contrib
        if estimated_len > max_seq_len:
            raise SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit")


def _check_python_binary_op(
    op_id: int,
    left: Any,
    right: Any,
    *,
    max_power_exp: int = DEFAULT_MAX_POWER_EXP,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
) -> None:
    if op_id in (BinOp.POW, BinOp.IPOW):
        is_unit = isinstance(left, (int, bool)) and -1 <= int(left) <= 1
        if is_unit:
            return
        if isinstance(right, (int, bool)):
            exp_val = int(right)
            if abs(exp_val) > max_power_exp:
                raise SandboxAbort("resource_limit", "exponent exceeds sandbox limit")
            if exp_val > 0 and isinstance(left, (int, bool)):
                left_bits = int.bit_length(abs(int(left)))
                if left_bits > 0 and left_bits > max_int_bits // exp_val:
                    raise SandboxAbort("resource_limit", "integer power exceeds bit-length limit")
        elif isinstance(right, float):
            if abs(right) > max_power_exp:
                raise SandboxAbort("resource_limit", "exponent exceeds sandbox limit")
        return
    if op_id in (BinOp.MUL, BinOp.IMUL):
        if isinstance(left, (str, list, tuple, bytes, bytearray)) and isinstance(right, (int, bool)):
            if len(left) > 0 and int(right) > 0 and len(left) * int(right) > max_seq_len:
                raise SandboxAbort("resource_limit", "sequence repetition exceeds sandbox limit")
            return
        if isinstance(right, (str, list, tuple, bytes, bytearray)) and isinstance(left, (int, bool)):
            if len(right) > 0 and int(left) > 0 and len(right) * int(left) > max_seq_len:
                raise SandboxAbort("resource_limit", "sequence repetition exceeds sandbox limit")
            return
        if isinstance(left, (int, bool)) and isinstance(right, (int, bool)):
            left_bits = int.bit_length(abs(int(left)))
            right_bits = int.bit_length(abs(int(right)))
            if left_bits > 0 and right_bits > 0 and left_bits + right_bits > max_int_bits:
                raise SandboxAbort("resource_limit", "integer multiplication exceeds bit-length limit")
        return
    if op_id in (BinOp.ADD, BinOp.IADD):
        if op_id == BinOp.IADD and isinstance(left, list):
            try:
                right_len = len(right)
            except OverflowError:
                raise SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit") from None
            except TypeError:
                right_len = None
            if right_len is not None and len(left) + right_len > max_seq_len:
                raise SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit")
            return
        if isinstance(left, (str, list, tuple, bytes, bytearray)) and isinstance(
            right, (str, list, tuple, bytes, bytearray)
        ):
            if len(left) + len(right) > max_seq_len:
                raise SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit")
        return
    if op_id in (BinOp.MOD, BinOp.IMOD):
        if isinstance(left, (str, bytes, bytearray)):
            _check_percent_format(left, right, max_seq_len, max_int_bits)
        return
    if op_id in (BinOp.BITOR, BinOp.IOR):
        if isinstance(left, dict) and isinstance(right, dict):
            if len(left) + len(right) > max_seq_len:
                if len(right) > max_seq_len:
                    raise SandboxAbort("resource_limit", "dict size exceeds sandbox limit")
                new_keys = sum(1 for k in right if k not in left)
                if len(left) + new_keys > max_seq_len:
                    raise SandboxAbort("resource_limit", "dict size exceeds sandbox limit")
        elif isinstance(left, (set, frozenset)) and isinstance(right, (set, frozenset)):
            if len(left) + len(right) > max_seq_len:
                if len(right) > max_seq_len:
                    raise SandboxAbort("resource_limit", "set size exceeds sandbox limit")
                new_items = sum(1 for item in right if item not in left)
                if len(left) + new_items > max_seq_len:
                    raise SandboxAbort("resource_limit", "set size exceeds sandbox limit")
        return
    if op_id in (BinOp.BITXOR, BinOp.IXOR):
        if isinstance(left, (set, frozenset)) and isinstance(right, (set, frozenset)):
            if len(left) + len(right) > max_seq_len:
                if len(right) > max_seq_len:
                    raise SandboxAbort("resource_limit", "set size exceeds sandbox limit")
                added = sum(1 for item in right if item not in left)
                removed = len(right) - added
                if len(left) - removed + added > max_seq_len:
                    raise SandboxAbort("resource_limit", "set size exceeds sandbox limit")
        return
    if op_id in (
        BinOp.EQ,
        BinOp.NE,
        BinOp.LT,
        BinOp.GT,
        BinOp.LE,
        BinOp.GE,
        BinOp.IN,
        BinOp.NOT_IN,
    ):
        _check_container_graph(
            left,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            what="container comparison",
            for_repr=False,
        )
        if not (op_id in (BinOp.IN, BinOp.NOT_IN) and isinstance(right, (dict, set, frozenset))):
            _check_container_graph(
                right,
                max_seq_len=max_seq_len,
                max_int_bits=max_int_bits,
                what="container comparison",
                for_repr=False,
            )
        return
    if op_id in (BinOp.LSHIFT, BinOp.ILSHIFT):
        if isinstance(left, (int, bool)) and isinstance(right, (int, bool)):
            lval = int(left)
            rval = int(right)
            if lval != 0 and rval > 0:
                if rval > max_int_bits or int.bit_length(abs(lval)) > max_int_bits - rval:
                    raise SandboxAbort("resource_limit", "integer left shift exceeds bit-length limit")


def _check_method_call(
    method_name: str,
    receiver: Any,
    positional: list[Any],
    keywords: dict[str, Any],
    *,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    max_int_bits: int = DEFAULT_MAX_INT_BITS,
    format_validator: Callable[..., None] | None = None,
) -> None:
    if method_name in ("format", "format_map"):
        if not isinstance(receiver, str):
            raise SandboxAbort("unsafe_operation", "unbound format call is disallowed in sandbox")
        if format_validator is not None:
            is_map = method_name == "format_map"
            if getattr(format_validator, "_accepts_call_args", False):
                format_validator(receiver, args=positional, kwargs=keywords, is_map=is_map)
            else:
                format_validator(receiver)
                validate_format_string(
                    receiver,
                    max_seq_len=max_seq_len,
                    args=positional,
                    kwargs=keywords,
                    is_map=is_map,
                    max_int_bits=max_int_bits,
                )
            return
        raise SandboxAbort("unsafe_operation", "format method requires validator in sandbox")

    if method_name == "fromkeys" and (
        receiver is dict
        or isinstance(receiver, dict)
        or (isinstance(receiver, type) and issubclass(receiver, dict))
    ):
        if positional:
            checked = _check_and_materialize_iterable(
                positional[0],
                max_seq_len,
                "dict.fromkeys input",
            )
            positional[0] = checked
            if isinstance(checked, (list, tuple, set, frozenset, dict)):
                _check_hashable_keys(
                    list(checked),
                    max_seq_len=max_seq_len,
                    max_int_bits=max_int_bits,
                )
        return

    if method_name == "from_bytes" and (
        receiver is int
        or isinstance(receiver, int)
        or (isinstance(receiver, type) and issubclass(receiver, int))
    ):
        from_pos = bool(positional)
        bytes_arg = positional[0] if from_pos else keywords.get("bytes")
        if bytes_arg is not None:
            max_bytes = (max_int_bits + 7) // 8
            if isinstance(bytes_arg, (bytes, bytearray)):
                if len(bytes_arg) > max_seq_len:
                    raise SandboxAbort("resource_limit", "int.from_bytes input exceeds sandbox limit")
                if len(bytes_arg) > max_bytes:
                    order = positional[1] if len(positional) >= 2 else keywords.get("byteorder", "big")
                    is_little = order == "little"
                    is_signed = bool(keywords.get("signed", False))
                    pad = (0xFF if ((bytes_arg[-1] if is_little else bytes_arg[0]) & 0x80) else 0x00) if is_signed else 0x00
                    if is_little:
                        eff = len(bytes_arg)
                        while eff > 0 and bytes_arg[eff - 1] == pad:
                            eff -= 1
                    else:
                        start_idx = 0
                        while start_idx < len(bytes_arg) and bytes_arg[start_idx] == pad:
                            start_idx += 1
                        eff = len(bytes_arg) - start_idx
                    if eff > max_bytes:
                        raise SandboxAbort("resource_limit", "int.from_bytes result exceeds sandbox limit")
            else:
                checked = _check_and_materialize_iterable(
                    bytes_arg,
                    max_seq_len,
                    "int.from_bytes input",
                )
                if from_pos:
                    positional[0] = checked
                else:
                    keywords["bytes"] = checked
                sz = _try_sized_len(checked, "int.from_bytes input")
                if sz is not None and sz > max_bytes:
                    raise SandboxAbort("resource_limit", "int.from_bytes result exceeds sandbox limit")
        return

    if isinstance(receiver, type) and positional:
        shifted = positional[1:]
        _check_method_call(
            method_name,
            positional[0],
            shifted,
            keywords,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            format_validator=format_validator,
        )
        positional[1:] = shifted
        return

    def check_width(kw_name: str, what: str) -> None:
        arg = positional[0] if positional else keywords.get(kw_name)
        if isinstance(arg, (int, bool)) and int(arg) > max_seq_len:
            raise SandboxAbort("resource_limit", f"{what} exceeds sandbox limit")

    if method_name == "to_bytes" and isinstance(receiver, int):
        check_width("length", "to_bytes length")
        return
    if method_name in ("zfill", "ljust", "rjust", "center") and isinstance(receiver, (str, bytes, bytearray)):
        check_width("width", "padding width")
        return
    if method_name == "expandtabs" and isinstance(receiver, (str, bytes, bytearray)):
        arg = positional[0] if positional else keywords.get("tabsize", 8)
        tabsize = int(arg) if isinstance(arg, (int, bool)) and int(arg) > 0 else 0
        if len(receiver) > 0 and tabsize > 0 and len(receiver) * tabsize > max_seq_len:
            raise SandboxAbort("resource_limit", "expandtabs size exceeds sandbox limit")
        return
    if method_name == "replace" and isinstance(receiver, (str, bytes, bytearray)) and len(positional) >= 2:
        old_val, new_val = positional[0], positional[1]
        types_ok = (
            (isinstance(old_val, str) and isinstance(new_val, str))
            if isinstance(receiver, str)
            else (isinstance(old_val, (bytes, bytearray)) and isinstance(new_val, (bytes, bytearray)))
        )
        if not types_ok:
            return
        count_arg = positional[2] if len(positional) >= 3 else keywords.get("count")
        has_limit = False
        limit = 0
        if count_arg is not None:
            if not isinstance(count_arg, int):
                return
            count_int = int(count_arg)
            if count_int == 0:
                return
            if count_int > 0:
                has_limit = True
                limit = count_int
        recv_len = len(receiver)
        old_len = len(old_val)
        new_len = len(new_val)
        if new_len <= old_len:
            return
        delta = new_len - old_len
        if old_len == 0:
            reps = recv_len + 1
            if has_limit and limit < reps:
                reps = limit
            if recv_len + reps * delta > max_seq_len:
                raise SandboxAbort("resource_limit", "replace result exceeds sandbox limit")
            return
        upper_reps = recv_len // old_len
        if has_limit and limit < upper_reps:
            upper_reps = limit
        if recv_len + upper_reps * delta <= max_seq_len:
            return
        actual_reps = receiver.count(old_val)  # type: ignore[arg-type]
        if has_limit and limit < actual_reps:
            actual_reps = limit
        if recv_len + actual_reps * delta > max_seq_len:
            raise SandboxAbort("resource_limit", "replace result exceeds sandbox limit")
        return
    if method_name == "join" and isinstance(receiver, (str, bytes, bytearray)) and positional:
        positional[0] = _check_and_materialize_join(positional[0], len(receiver), max_seq_len)
        return
    if method_name == "translate" and isinstance(receiver, str) and positional:
        table = positional[0]
        recv_len = len(receiver)
        if type(table) is dict:
            max_repl = 1
            for val in table.values():
                if isinstance(val, str) and len(val) > max_repl:
                    max_repl = len(val)
            if recv_len * max_repl > max_seq_len:
                raise SandboxAbort("resource_limit", "translate result exceeds sandbox limit")
        elif type(table) in (list, tuple):
            max_repl = 1
            for val in table:
                if isinstance(val, str) and len(val) > max_repl:
                    max_repl = len(val)
            if recv_len * max_repl > max_seq_len:
                raise SandboxAbort("resource_limit", "translate result exceeds sandbox limit")
        elif type(table) is not str:
            raise SandboxAbort("unsafe_operation", "custom translate mapping is disallowed in sandbox")
        return
    if (method_name == "extend" and isinstance(receiver, (list, bytearray))) or (
        method_name in ("update", "union", "symmetric_difference", "symmetric_difference_update")
        and isinstance(receiver, (dict, set, frozenset))
    ):
        total = len(receiver)
        is_dict = isinstance(receiver, dict)
        hash_budget = [max_seq_len + 16]
        hash_seen: dict[int, int] = {}
        for idx, arg in enumerate(positional):
            remaining = max(0, max_seq_len - total)
            checked = _check_and_materialize_iterable(
                arg,
                remaining,
                "container growth",
                skip_mapping=is_dict,
            )
            positional[idx] = checked
            if isinstance(receiver, (set, frozenset)):
                if isinstance(checked, (list, tuple, set, frozenset, dict)):
                    _check_hashable_keys(
                        list(checked),
                        max_seq_len=max_seq_len,
                        max_int_bits=max_int_bits,
                        budget=hash_budget,
                        seen=hash_seen,
                    )
            elif is_dict:
                if isinstance(checked, dict):
                    _check_hashable_keys(
                        list(checked.keys()),
                        max_seq_len=max_seq_len,
                        max_int_bits=max_int_bits,
                        budget=hash_budget,
                        seen=hash_seen,
                    )
                elif isinstance(checked, (list, tuple, set, frozenset)):
                    pair_keys = [
                        entry[0]
                        for entry in list(checked)
                        if isinstance(entry, (tuple, list)) and len(entry) == 2
                    ]
                    _check_hashable_keys(
                        pair_keys,
                        max_seq_len=max_seq_len,
                        max_int_bits=max_int_bits,
                        budget=hash_budget,
                        seen=hash_seen,
                    )
            other_len = _try_sized_len(checked, "container growth")
            if other_len is not None:
                total += other_len
                if total > max_seq_len:
                    raise SandboxAbort("resource_limit", "container growth exceeds sandbox limit")
        if keywords and is_dict:
            if total + len(keywords) > max_seq_len:
                raise SandboxAbort("resource_limit", "container growth exceeds sandbox limit")
        return
    if (
        method_name in (
            "intersection",
            "intersection_update",
            "difference",
            "difference_update",
            "issubset",
            "issuperset",
            "isdisjoint",
        )
        and isinstance(receiver, (set, frozenset))
    ):
        hash_budget = [max_seq_len + 16]
        hash_seen = {}
        for idx, arg in enumerate(positional):
            checked = _check_and_materialize_iterable(
                arg,
                max_seq_len,
                "set operation",
            )
            positional[idx] = checked
            if isinstance(checked, (list, tuple, set, frozenset, dict)):
                _check_hashable_keys(
                    list(checked),
                    max_seq_len=max_seq_len,
                    max_int_bits=max_int_bits,
                    budget=hash_budget,
                    seen=hash_seen,
                )
        return
    if method_name in ("count", "index", "remove", "sort") and isinstance(receiver, (list, tuple)):
        _check_container_graph(
            receiver,
            max_seq_len=max_seq_len,
            max_int_bits=max_int_bits,
            what=f"sequence.{method_name}",
            for_repr=False,
        )
        if positional:
            _check_container_graph(
                positional[0],
                max_seq_len=max_seq_len,
                max_int_bits=max_int_bits,
                what=f"sequence.{method_name}",
                for_repr=False,
            )
        return
    if method_name in ("get", "pop", "setdefault") and isinstance(receiver, dict):
        if positional:
            _check_hashable_key(positional[0], max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        return
    if method_name == "resize" and _is_std_typed_container(receiver):
        len_arg = positional[0] if positional else keywords.get("new_len")
        if len_arg is not None:
            try:
                ival = int(operator.index(len_arg))
            except TypeError:
                ival = None
            if ival is not None and ival > max_seq_len:
                raise SandboxAbort("resource_limit", "resize exceeds sandbox limit")
        return
    if method_name == "extend" and _is_std_typed_container(receiver):
        total = len(receiver)
        for idx, arg in enumerate(positional):
            remaining = max(0, max_seq_len - total)
            checked = _check_and_materialize_iterable(arg, remaining, "container growth")
            positional[idx] = checked
            other_len = _try_sized_len(checked, "container growth")
            if other_len is not None:
                total += other_len
                if total > max_seq_len:
                    raise SandboxAbort("resource_limit", "container growth exceeds sandbox limit")
        if not positional and "iterable" in keywords:
            remaining = max(0, max_seq_len - total)
            checked = _check_and_materialize_iterable(keywords["iterable"], remaining, "container growth")
            keywords["iterable"] = checked
            other_len = _try_sized_len(checked, "container growth")
            if other_len is not None and total + other_len > max_seq_len:
                raise SandboxAbort("resource_limit", "container growth exceeds sandbox limit")
        return
    if method_name in ("append", "insert") and (isinstance(receiver, (list, bytearray)) or _is_std_typed_container(receiver)):
        if len(receiver) >= max_seq_len:
            raise SandboxAbort("resource_limit", "container length exceeds sandbox limit")
        return
    if method_name in ("add", "discard", "remove") and isinstance(receiver, set):
        if positional:
            _check_hashable_key(positional[0], max_seq_len=max_seq_len, max_int_bits=max_int_bits)
        if method_name == "add" and len(receiver) >= max_seq_len:
            raise SandboxAbort("resource_limit", "set length exceeds sandbox limit")


def _with_terminal_halt(program: Program) -> Program:
    if program.instrs and OP(program.instrs[-1].op) == OP.HALT:
        return program
    return Program(
        instrs=[*program.instrs, Instr(OP.HALT, [], line=0)],
        names=dict(program.names),
        labels=dict(program.labels),
        funcs=dict(program.funcs),
        try_table=list(program.try_table),
    )


class SafeVM(PythonVM):
    """Sandboxed subclass of the reference Python VM (fallback & Pyodide kernel)."""

    def __init__(
        self,
        program: Program,
        *,
        config: SandboxConfig | None = None,
        max_steps: int | None = None,
        builtin_overrides: dict[int, Callable[..., Any]] | None = None,
        record_calls: bool = False,
        max_power_exp: int | None = None,
        max_seq_len: int | None = None,
        max_seconds: float | None = None,
        max_int_bits: int | None = None,
        import_override: Callable[[int, dict[str, Any]], Any] | None = None,
        format_validator: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(program)
        base = config if config is not None else SandboxConfig(max_seconds=0.0)
        self._max_steps = base.max_steps if max_steps is None else max_steps
        self._max_power_exp = base.max_power_exp if max_power_exp is None else max_power_exp
        self._max_seq_len = base.max_seq_len if max_seq_len is None else max_seq_len
        self._max_int_bits = base.max_int_bits if max_int_bits is None else max_int_bits
        effective_seconds = base.max_seconds if max_seconds is None else max_seconds
        self._steps = 0
        self._builtin_overrides = builtin_overrides or {}
        self._record_calls = record_calls
        self._recorded_calls: list[tuple[int, tuple[Any, ...]]] = []
        self._deadline: float | None = (
            (time.monotonic() + effective_seconds) if effective_seconds > 0.0 else None
        )
        self._import_override = import_override
        self._safe_math_module: types.ModuleType | None = None
        self._safe_std_module: types.ModuleType | None = None
        self._format_validator = format_validator
        self._pending_mutated_receiver: Any = None

    def _do_import(self, module_id: int) -> Any:
        if self._import_override is not None:
            return self._import_override(module_id, self.globals_)
        if module_id not in ALLOWED_MODULES:
            raise SandboxAbort(
                "unsafe_operation",
                f"module id {module_id} is disallowed in sandbox",
            )
        if module_id == int(ModuleID.STD):
            if self._safe_std_module is None:
                self._safe_std_module = _build_safe_std_module(
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                )
            return self._safe_std_module
        if self._safe_math_module is None:
            self._safe_math_module = _build_safe_math_module(
                max_int_bits=self._max_int_bits,
                max_seq_len=self._max_seq_len,
                deadline=self._deadline,
            )
        self.globals_.setdefault("math", self._safe_math_module)
        return self._safe_math_module

    def _check_type_constructor_call(
        self,
        ctor: type,
        positional: list[Any],
        keywords: dict[str, Any],
    ) -> None:
        if ctor is type:
            if len(positional) != 1 or keywords:
                raise SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox")
            return
        if ctor in _BLOCKED_TYPE_CONSTRUCTORS:
            raise SandboxAbort("unsafe_operation", f"constructor {ctor.__name__!r} is disallowed in sandbox")
        if ctor in (bytes, bytearray):
            if positional:
                first = positional[0]
                if isinstance(first, int) and not isinstance(first, bool):
                    if first > self._max_seq_len:
                        raise SandboxAbort("resource_limit", "bytes allocation exceeds sandbox limit")
                else:
                    positional[0] = _check_and_materialize_iterable(
                        first,
                        self._max_seq_len,
                        "bytes allocation",
                    )
            elif "source" in keywords:
                src = keywords["source"]
                if isinstance(src, int) and not isinstance(src, bool):
                    if src > self._max_seq_len:
                        raise SandboxAbort("resource_limit", "bytes allocation exceeds sandbox limit")
                else:
                    keywords["source"] = _check_and_materialize_iterable(
                        src,
                        self._max_seq_len,
                        "bytes allocation",
                    )
            return
        if ctor is range:
            if 1 <= len(positional) <= 3 and not keywords:
                for idx, item in enumerate(positional):
                    if type(item) is not int:
                        try:
                            positional[idx] = operator.index(item)
                        except TypeError:
                            return
                try:
                    probe = range(*positional)
                except (TypeError, ValueError):
                    return
                try:
                    rlen = len(probe)
                except OverflowError as exc:
                    raise SandboxAbort("resource_limit", "range size exceeds sandbox limit") from exc
                if rlen > self._max_seq_len:
                    raise SandboxAbort("resource_limit", "range size exceeds sandbox limit")
            return
        if ctor is int:
            if positional and isinstance(positional[0], (str, bytes, bytearray)):
                base = positional[1] if len(positional) >= 2 else keywords.get("base", 10)
                if isinstance(base, int):
                    _check_int_str_input(positional[0], int(base), self._max_int_bits, "integer literal")
            return
        if ctor in (list, tuple, set, frozenset, dict):
            if positional:
                checked = _check_and_materialize_iterable(
                    positional[0],
                    self._max_seq_len,
                    "container construction",
                    skip_mapping=(ctor is dict),
                )
                positional[0] = checked
                if ctor in (set, frozenset) and isinstance(checked, (list, tuple, set, frozenset, dict)):
                    _check_hashable_keys(
                        list(checked),
                        max_seq_len=self._max_seq_len,
                        max_int_bits=self._max_int_bits,
                    )
                elif ctor is dict:
                    if isinstance(checked, dict):
                        _check_hashable_keys(
                            list(checked.keys()),
                            max_seq_len=self._max_seq_len,
                            max_int_bits=self._max_int_bits,
                        )
                    elif isinstance(checked, (list, tuple, set, frozenset)):
                        pair_keys = [
                            entry[0]
                            for entry in list(checked)
                            if isinstance(entry, (tuple, list)) and len(entry) == 2
                        ]
                        _check_hashable_keys(
                            pair_keys,
                            max_seq_len=self._max_seq_len,
                            max_int_bits=self._max_int_bits,
                        )
            return
        if _is_std_typed_container_type(ctor):
            from_pos = bool(positional)
            src_obj = positional[0] if from_pos else keywords.get("init")
            if src_obj is not None:
                idx_val: int | None = None
                if not isinstance(src_obj, bool):
                    try:
                        idx_val = int(operator.index(src_obj))
                    except TypeError:
                        idx_val = None
                if idx_val is not None:
                    if idx_val > self._max_seq_len:
                        raise SandboxAbort("resource_limit", "typed array allocation exceeds sandbox limit")
                else:
                    checked = _check_and_materialize_iterable(
                        src_obj,
                        self._max_seq_len,
                        "typed array allocation",
                    )
                    if from_pos:
                        positional[0] = checked
                    else:
                        keywords["init"] = checked
            return
        if ctor is str:
            target_obj = positional[0] if positional else keywords.get("object", _MISSING_FMT_ARG)
            if target_obj is not _MISSING_FMT_ARG:
                _check_container_graph(
                    target_obj,
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                    what="str conversion",
                    for_repr=True,
                )

    def _check_callable_obj(
        self,
        callable_obj: Any,
        positional: list[Any],
        keywords: dict[str, Any],
    ) -> None:
        if isinstance(callable_obj, type):
            self._check_type_constructor_call(callable_obj, positional, keywords)
            return
        if isinstance(callable_obj, types.BuiltinFunctionType):
            self_obj = getattr(callable_obj, "__self__", None)
            mname = getattr(callable_obj, "__name__", None)
            if self_obj is not None and not isinstance(self_obj, types.ModuleType) and isinstance(mname, str):
                if isinstance(self_obj, type) and mname == "mro":
                    raise SandboxAbort("unsafe_operation", "type.mro call is disallowed in sandbox")
                _check_method_call(
                    mname,
                    self_obj,
                    positional,
                    keywords,
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                    format_validator=self._format_validator,
                )
                self._pending_mutated_receiver = self_obj
        elif hasattr(callable_obj, "__objclass__"):
            objclass = getattr(callable_obj, "__objclass__", None)
            mname = getattr(callable_obj, "__name__", None)
            if isinstance(objclass, type) and isinstance(mname, str):
                if mname == "mro":
                    raise SandboxAbort("unsafe_operation", "type.mro call is disallowed in sandbox")
                _check_method_call(
                    mname,
                    objclass,
                    positional,
                    keywords,
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                    format_validator=self._format_validator,
                )
                if positional:
                    self._pending_mutated_receiver = positional[0]

    def _guard_dunder(self, instr: Instr) -> str:
        attr_name = self.names.get(int(instr.args[0]), "")
        if attr_name.startswith("__"):
            raise SandboxAbort(
                "unsafe_operation",
                f"dunder attribute access is disallowed: {attr_name}",
            )
        return attr_name

    def _guard_import(self, instr: Instr) -> None:
        if instr.args:
            module_id = int(instr.args[0])
            if module_id not in ALLOWED_MODULES:
                raise SandboxAbort(
                    "unsafe_operation",
                    f"module id {module_id} is disallowed in sandbox",
                )

    def _guard_get_attr(self, instr: Instr) -> None:
        if not instr.args:
            return
        attr_name = self._guard_dunder(instr)
        if self.stack:
            obj = self.stack[-1]
            if isinstance(obj, _RESTRICTED_INTROSPECTION_TYPES):
                raise SandboxAbort("unsafe_operation", "restricted introspection attribute access is disallowed in sandbox")
            if isinstance(obj, type) and (attr_name == "mro" or attr_name.startswith("_")):
                raise SandboxAbort("unsafe_operation", f"type attribute {attr_name!r} is disallowed in sandbox")
            if isinstance(obj, types.ModuleType) and attr_name.startswith("_"):
                raise SandboxAbort("unsafe_operation", f"private module attribute {attr_name!r} is disallowed in sandbox")
            if attr_name in ("format", "format_map"):
                if type(obj) is not str:
                    raise SandboxAbort("unsafe_operation", "unbound format access is disallowed in sandbox")
                if self._format_validator is not None:
                    self._format_validator(obj)
                else:
                    raise SandboxAbort("unsafe_operation", "format attribute requires validator in sandbox")

    def _guard_store_attr(self, instr: Instr) -> None:
        if not instr.args:
            return
        self._guard_dunder(instr)
        if self.stack and isinstance(self.stack[-1], (types.ModuleType, type) + _RESTRICTED_INTROSPECTION_TYPES):
            raise SandboxAbort("unsafe_operation", "mutating module/type/introspection attributes is disallowed in sandbox")

    def _guard_store_local(self, instr: Instr) -> None:
        if instr.args:
            slot = int(instr.args[0])
            if slot < 0:
                raise SandboxAbort("unsafe_operation", "negative local slot index is disallowed")
            if slot > DEFAULT_MAX_LOCAL_SLOT:
                raise SandboxAbort("resource_limit", "local slot index exceeds sandbox limit")

    def _guard_index(self, _instr: Instr) -> None:
        if len(self.stack) < 2:
            return
        key = self.stack[-1]
        target = self.stack[-2]
        if isinstance(target, dict):
            _check_hashable_key(key, max_seq_len=self._max_seq_len, max_int_bits=self._max_int_bits)

    def _guard_store_index(self, _instr: Instr) -> None:
        if len(self.stack) < 3:
            return
        key = self.stack[-1]
        target = self.stack[-2]
        value = self.stack[-3]
        self._pending_mutated_receiver = target
        if isinstance(target, dict):
            _check_hashable_key(key, max_seq_len=self._max_seq_len, max_int_bits=self._max_int_bits)
            if len(target) >= self._max_seq_len:
                try:
                    present = key in target
                except TypeError:
                    return
                if not present:
                    raise SandboxAbort("resource_limit", "dict length exceeds sandbox limit")
            return
        if isinstance(target, (list, bytearray)) and isinstance(key, slice):
            try:
                start, stop, step = key.indices(len(target))
            except ValueError:
                return
            slice_len = len(range(start, stop, step))
            val_len = _try_sized_len(value, "slice assignment")
            if val_len is not None:
                if step == 1 and (len(target) - slice_len) + val_len > self._max_seq_len:
                    raise SandboxAbort("resource_limit", "slice assignment exceeds sandbox limit")
                return
            try:
                it = iter(value)
            except TypeError:
                return
            materialized: list[Any] = []
            if step == 1:
                budget = max(0, self._max_seq_len - (len(target) - slice_len))
                for item in it:
                    if len(materialized) >= budget:
                        raise SandboxAbort("resource_limit", "slice assignment exceeds sandbox limit")
                    materialized.append(item)
            else:
                cap = slice_len + 1
                for item in it:
                    materialized.append(item)
                    if len(materialized) >= cap:
                        break
            self.stack[-3] = materialized

    def _guard_call_method(self, instr: Instr) -> None:
        if not instr.args:
            return
        attr_name = self._guard_dunder(instr)
        if len(instr.args) >= 2:
            nargs = int(instr.args[1])
            if len(self.stack) >= nargs + 1:
                receiver = self.stack[-(nargs + 1)]
                if isinstance(receiver, _RESTRICTED_INTROSPECTION_TYPES):
                    raise SandboxAbort("unsafe_operation", "restricted introspection method call is disallowed in sandbox")
                if isinstance(receiver, type) and (attr_name == "mro" or attr_name.startswith("_")):
                    raise SandboxAbort("unsafe_operation", f"type method {attr_name!r} is disallowed in sandbox")
                if isinstance(receiver, types.ModuleType) and attr_name.startswith("_"):
                    raise SandboxAbort("unsafe_operation", f"private module method {attr_name!r} is disallowed in sandbox")
                positional = self.stack[-nargs:] if nargs > 0 else []
                _check_method_call(
                    attr_name,
                    receiver,
                    positional,
                    {},
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                    format_validator=self._format_validator,
                )
                if nargs > 0:
                    self.stack[-nargs:] = positional
                self._pending_mutated_receiver = (
                    positional[0] if (isinstance(receiver, type) and positional) else receiver
                )

    def _guard_binary_op(self, instr: Instr) -> None:
        if instr.args and len(self.stack) >= 2:
            op_id = int(instr.args[0])
            if op_id == BinOp.IADD and isinstance(self.stack[-2], list):
                left_len = len(self.stack[-2])
                if left_len > self._max_seq_len:
                    raise SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit")
                budget = self._max_seq_len - left_len
                self.stack[-1] = _check_and_materialize_iterable(
                    self.stack[-1],
                    budget,
                    "sequence concatenation",
                )
            _check_python_binary_op(
                op_id,
                self.stack[-2],
                self.stack[-1],
                max_power_exp=self._max_power_exp,
                max_seq_len=self._max_seq_len,
                max_int_bits=self._max_int_bits,
            )

    def _guard_concat(self, instr: Instr) -> None:
        if not instr.args:
            return
        count = int(instr.args[0])
        if count > 0 and len(self.stack) >= count:
            total = 0
            for part in self.stack[-count:]:
                if isinstance(part, (str, bytes, bytearray, list, tuple)):
                    total += len(part)
                    if total > self._max_seq_len:
                        raise SandboxAbort("resource_limit", "concat result exceeds sandbox limit")

    def _guard_list_extend(self, _instr: Instr) -> None:
        if len(self.stack) >= 2:
            target, iterable = self.stack[-2], self.stack[-1]
            if isinstance(target, list):
                budget = max(0, self._max_seq_len - len(target))
                self.stack[-1] = _check_and_materialize_iterable(
                    iterable,
                    budget,
                    "list extend",
                )

    def _guard_dict_extend(self, instr: Instr) -> None:
        if len(self.stack) >= 2:
            target, mapping = self.stack[-2], self.stack[-1]
            if isinstance(target, dict) and isinstance(mapping, dict):
                if len(target) + len(mapping) > self._max_seq_len:
                    raise SandboxAbort("resource_limit", "dict merge exceeds sandbox limit")
                _check_hashable_keys(
                    list(mapping.keys()),
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                )

    def _guard_build_container(self, instr: Instr) -> None:
        if not instr.args:
            return
        count = int(instr.args[0])
        if count > self._max_seq_len:
            raise SandboxAbort("resource_limit", "container literal exceeds sandbox limit")
        op = OP(instr.op)
        if op == OP.BUILD_DICT and count > 0 and len(self.stack) >= 2 * count:
            start = len(self.stack) - 2 * count
            _check_hashable_keys(
                self.stack[start::2],
                max_seq_len=self._max_seq_len,
                max_int_bits=self._max_int_bits,
            )
        elif op == OP.BUILD_SET and count > 0 and len(self.stack) >= count:
            start = len(self.stack) - count
            _check_hashable_keys(
                self.stack[start:],
                max_seq_len=self._max_seq_len,
                max_int_bits=self._max_int_bits,
            )

    def _guard_unpack_sequence(self, instr: Instr) -> None:
        if instr.args:
            count = int(instr.args[0])
            if (
                count > self._max_seq_len
                or count > DEFAULT_MAX_STACK_DEPTH
                or (max(0, len(self.stack) - 1) + count) > DEFAULT_MAX_STACK_DEPTH
            ):
                raise SandboxAbort("resource_limit", "operand stack depth exceeds sandbox limit")

    def _guard_call_user(self, instr: Instr) -> None:
        if len(self.call_stack) >= DEFAULT_MAX_CALL_DEPTH:
            raise SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit")
        if len(instr.args) >= 2 and self._record_calls and len(self._recorded_calls) < MAX_RECORDED_CALLS:
            func_id = int(instr.args[0])
            nargs = int(instr.args[1])
            if len(self.stack) >= nargs:
                call_args = tuple(self.stack[-nargs:]) if nargs > 0 else ()
                self._recorded_calls.append((func_id, call_args))

    def _guard_call_obj(self, instr: Instr) -> None:
        if not instr.args:
            return
        nargs = int(instr.args[0])
        if len(self.stack) >= nargs + 1:
            target = self.stack[-(nargs + 1)]
            positional = self.stack[-nargs:] if nargs > 0 else []
            if isinstance(target, Closure):
                if len(self.call_stack) >= DEFAULT_MAX_CALL_DEPTH:
                    raise SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit")
                if self._record_calls and len(self._recorded_calls) < MAX_RECORDED_CALLS:
                    self._recorded_calls.append((target.func_id, tuple(positional)))
            else:
                self._check_callable_obj(target, positional, {})
                if nargs > 0:
                    self.stack[-nargs:] = positional

    def _guard_call_obj_kw(self, instr: Instr) -> None:
        if len(instr.args) < 2:
            return
        nargs = int(instr.args[0])
        nkw = int(instr.args[1])
        needed = nargs + 2 * nkw + 1
        if len(self.stack) >= needed:
            kw_start = len(self.stack) - 2 * nkw
            pos_start = kw_start - nargs
            target = self.stack[pos_start - 1]
            if isinstance(target, Closure):
                if len(self.call_stack) >= DEFAULT_MAX_CALL_DEPTH:
                    raise SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit")
            else:
                positional = self.stack[pos_start:kw_start]
                keywords: dict[str, Any] = {}
                kw_val_slots: dict[str, int] = {}
                for idx in range(kw_start, len(self.stack), 2):
                    raw_name = self.stack[idx]
                    if isinstance(raw_name, int):
                        kname = self.names.get(raw_name, "")
                        if kname:
                            keywords[kname] = self.stack[idx + 1]
                            kw_val_slots[kname] = idx + 1
                orig_keywords = dict(keywords)
                self._check_callable_obj(target, positional, keywords)
                if nargs > 0:
                    self.stack[pos_start:kw_start] = positional
                for kname, new_val in keywords.items():
                    if kname in kw_val_slots and new_val is not orig_keywords.get(kname):
                        self.stack[kw_val_slots[kname]] = new_val

    def _guard_call_obj_ex(self, _instr: Instr) -> None:
        if len(self.stack) >= 3:
            target, positional_obj, keywords_obj = self.stack[-3], self.stack[-2], self.stack[-1]
            if isinstance(target, Closure):
                if len(self.call_stack) >= DEFAULT_MAX_CALL_DEPTH:
                    raise SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit")
            elif isinstance(positional_obj, list) and isinstance(keywords_obj, dict):
                pos_copy = list(positional_obj)
                kw_copy = dict(keywords_obj)
                self._check_callable_obj(target, pos_copy, kw_copy)
                if len(pos_copy) != len(positional_obj) or any(
                    a is not b for a, b in zip(pos_copy, positional_obj)
                ):
                    self.stack[-2] = pos_copy
                if len(kw_copy) != len(keywords_obj) or any(
                    kw_copy[k] is not keywords_obj.get(k) for k in kw_copy
                ):
                    self.stack[-1] = kw_copy

    _PRE_STEP_HANDLERS: dict[OP, Callable[[SafeVM, Instr], None]] = {
        OP.IMPORT: _guard_import,
        OP.GET_ATTR: _guard_get_attr,
        OP.STORE_ATTR: _guard_store_attr,
        OP.STORE_LOCAL: _guard_store_local,
        OP.CELLIFY: _guard_store_local,
        OP.INDEX: _guard_index,
        OP.STORE_INDEX: _guard_store_index,
        OP.CALL_METHOD: _guard_call_method,
        OP.OP: _guard_binary_op,
        OP.CONCAT: _guard_concat,
        OP.LIST_EXTEND: _guard_list_extend,
        OP.DICT_MERGE: _guard_dict_extend,
        OP.DICT_UPDATE: _guard_dict_extend,
        OP.BUILD_LIST: _guard_build_container,
        OP.BUILD_TUPLE: _guard_build_container,
        OP.BUILD_DICT: _guard_build_container,
        OP.BUILD_SET: _guard_build_container,
        OP.UNPACK_SEQUENCE: _guard_unpack_sequence,
        OP.CALL_USER: _guard_call_user,
        OP.CALL_OBJ: _guard_call_obj,
        OP.CALL_OBJ_KW: _guard_call_obj_kw,
        OP.CALL_OBJ_EX: _guard_call_obj_ex,
    }

    def _before_step(self, instr: Instr) -> None:
        self._pending_mutated_receiver = None
        self._steps += 1
        if self._steps > self._max_steps:
            raise SandboxAbort(
                "step_limit",
                f"execution exceeded step limit of {self._max_steps}",
            )
        if self._deadline is not None and (self._steps & 255) == 0 and time.monotonic() > self._deadline:
            raise SandboxAbort("time_limit", "execution exceeded wall-clock limit")
        if len(self.stack) > DEFAULT_MAX_STACK_DEPTH:
            raise SandboxAbort("resource_limit", "operand stack depth exceeds sandbox limit")

        handler = self._PRE_STEP_HANDLERS.get(OP(instr.op))
        if handler is not None:
            handler(self, instr)

    def _after_step(self, instr: Instr, error: Exception | None = None) -> None:
        receiver = self._pending_mutated_receiver
        self._pending_mutated_receiver = None
        if error is not None:
            return
        if receiver is not None:
            _check_value_size(
                receiver,
                max_seq_len=self._max_seq_len,
                max_int_bits=self._max_int_bits,
            )
        op = OP(instr.op)
        if op in (OP.HALT, OP.RET):
            _check_value_size(
                self._return_value,
                max_seq_len=self._max_seq_len,
                max_int_bits=self._max_int_bits,
            )
            if self.stack:
                _check_value_size(
                    self.stack[-1],
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                )
        elif self.stack and op in _POST_CHECK_OPS:
            _check_value_size(
                self.stack[-1],
                max_seq_len=self._max_seq_len,
                max_int_bits=self._max_int_bits,
            )

    def _call_builtin(
        self,
        func_id: int,
        args: list[Any],
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        override = self._builtin_overrides.get(func_id)
        if override is not None:
            return override(*args, **(kwargs or {}))
        if func_id in FORBIDDEN_BUILTINS:
            raise SandboxAbort(
                "unsafe_operation",
                f"builtin {FORBIDDEN_BUILTINS[func_id]!r} is disallowed in sandbox",
            )
        if func_id in (BuiltinID.INPUT, BuiltinID.GETATTR, BuiltinID.SETATTR):
            raise SandboxAbort(
                "unsafe_operation",
                f"builtin {func_id} is disallowed in sandbox without override",
            )
        if func_id == BuiltinID.TYPE:
            if len(args) != 1 or kwargs:
                raise SandboxAbort(
                    "unsafe_operation",
                    "3-argument type() is disallowed in sandbox",
                )
        if func_id == BuiltinID.PRINT and kwargs and kwargs.get("file") is not None:
            raise SandboxAbort("unsafe_operation", "print(file=...) is disallowed in sandbox")
        if func_id == BuiltinID.PRINT:
            _check_print_args(
                args,
                kwargs,
                max_seq_len=self._max_seq_len,
                max_int_bits=self._max_int_bits,
            )
        elif func_id in (BuiltinID.STR, BuiltinID.REPR):
            what = "repr output" if func_id == BuiltinID.REPR else "str conversion"
            budget = [self._max_seq_len]
            for item in args:
                _check_container_graph(
                    item,
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                    what=what,
                    for_repr=True,
                    budget=budget,
                )
            for item in (kwargs or {}).values():
                _check_container_graph(
                    item,
                    max_seq_len=self._max_seq_len,
                    max_int_bits=self._max_int_bits,
                    what=what,
                    for_repr=True,
                    budget=budget,
                )
        builtin_fn = ALL_BUILTINS.get(func_id)
        if isinstance(builtin_fn, type):
            kw_copy = dict(kwargs) if kwargs is not None else None
            self._check_type_constructor_call(builtin_fn, args, kw_copy if kw_copy is not None else {})
            return super()._call_builtin(func_id, args, kw_copy)
        return super()._call_builtin(func_id, args, kwargs)


class SandboxBackend:
    """Shared execution guard wrapping Python and C++ sandboxed VMs."""

    name: str = ""

    def _run_guarded(
        self,
        invoke: Callable[
            [SandboxEnv],
            tuple[Any, list[Any], dict[str, Any], int, list[tuple[int, tuple[Any, ...]]]],
        ],
        *,
        stdin_lines: tuple[str, ...],
        config: SandboxConfig,
        get_steps: Callable[[], int],
    ) -> ExecutionOutcome:
        env = SandboxEnv.create(stdin_lines=stdin_lines, config=config)
        try:
            result, stack, globals_, steps, calls = invoke(env)
        except SandboxAbort as abort:
            return ExecutionOutcome(
                ok=False,
                stdout=env.stdout(),
                abort_code=abort.code,
                error_msg=str(abort),
                steps=get_steps(),
            )
        except Exception as exc:
            cause = exc.__cause__
            error_cause = type(cause).__name__ if cause is not None else None
            return ExecutionOutcome(
                ok=False,
                stdout=env.stdout(),
                error_type=type(exc).__name__,
                error_cause=error_cause,
                error_msg=str(exc),
                steps=get_steps(),
            )
        return ExecutionOutcome(
            ok=True,
            return_value=result,
            stdout=env.stdout(),
            stack=stack,
            globals_=globals_,
            steps=steps,
            recorded_calls=calls,
        )


class PySandboxBackend(SandboxBackend):
    name = "py"

    def run_toplevel(
        self,
        program: Program,
        *,
        stdin_lines: tuple[str, ...] = (),
        max_steps: int | None = None,
        max_seconds: float | None = None,
        record_calls: bool = False,
        config: SandboxConfig | None = None,
    ) -> ExecutionOutcome:
        cfg = _resolve_config(config, max_steps=max_steps, max_seconds=max_seconds)
        vm: SafeVM | None = None

        def _invoke(env: SandboxEnv):
            nonlocal vm
            vm = SafeVM(
                program,
                config=cfg,
                builtin_overrides=env.builtin_overrides,
                record_calls=record_calls,
                import_override=env.import_override,
                format_validator=env.format_validator,
            )
            result = vm.run()
            return result, list(vm.stack), dict(vm.globals_), vm._steps, list(vm._recorded_calls)

        return self._run_guarded(
            _invoke,
            stdin_lines=stdin_lines,
            config=cfg,
            get_steps=lambda: vm._steps if vm is not None else 0,
        )

    def call_function(
        self,
        program: Program,
        func_id: int,
        args: tuple[Any, ...],
        *,
        initial_globals: dict[str, Any] | None = None,
        closure_cells: list[Cell] | None = None,
        stdin_lines: tuple[str, ...] = (),
        max_steps: int | None = None,
        max_seconds: float | None = None,
        config: SandboxConfig | None = None,
    ) -> ExecutionOutcome:
        ready = _with_terminal_halt(program)
        halt_ip = len(ready.instrs) - 1
        entry_ip, _ = ready.funcs[func_id]
        cfg = _resolve_config(config, max_steps=max_steps, max_seconds=max_seconds)
        vm: SafeVM | None = None

        def _invoke(env: SandboxEnv):
            nonlocal vm
            vm = SafeVM(
                ready,
                config=cfg,
                builtin_overrides=env.builtin_overrides,
                import_override=env.import_override,
                format_validator=env.format_validator,
            )
            if initial_globals:
                vm.globals_.update(initial_globals)
            vm._push_frame(func_id, list(args), halt_ip, closure_cells=closure_cells or [])
            vm.ip = entry_ip
            result = vm.run()
            return result, list(vm.stack), dict(vm.globals_), vm._steps, []

        return self._run_guarded(
            _invoke,
            stdin_lines=stdin_lines,
            config=cfg,
            get_steps=lambda: vm._steps if vm is not None else 0,
        )


class CppSandboxBackend(SandboxBackend):
    name = "cpp"

    def __init__(self) -> None:
        from .vm_cpp import SUPPORTS_SANDBOX, VM as NativeVM

        if not SUPPORTS_SANDBOX:
            raise ImportError("installed _spacelang_cpp extension does not support sandboxed execution")
        self._vm_cls = NativeVM

    @staticmethod
    def _cpp_kwargs(cfg: SandboxConfig, env: SandboxEnv) -> dict[str, Any]:
        return {
            "max_steps": cfg.max_steps,
            "builtin_overrides": env.builtin_overrides,
            "max_power_exp": cfg.max_power_exp,
            "max_seq_len": cfg.max_seq_len,
            "max_seconds": cfg.max_seconds,
            "max_int_bits": cfg.max_int_bits,
            "import_override": env.import_override,
            "format_validator": env.format_validator,
        }

    def run_toplevel(
        self,
        program: Program,
        *,
        stdin_lines: tuple[str, ...] = (),
        max_steps: int | None = None,
        max_seconds: float | None = None,
        record_calls: bool = False,
        config: SandboxConfig | None = None,
    ) -> ExecutionOutcome:
        cfg = _resolve_config(config, max_steps=max_steps, max_seconds=max_seconds)
        vm = self._vm_cls(program)

        def _invoke(env: SandboxEnv):
            report = vm.run_sandboxed(record_calls=record_calls, **self._cpp_kwargs(cfg, env))
            calls = [
                (int(fid), tuple(call_args))
                for fid, call_args in report.get("recorded_calls", [])
            ]
            return report["result"], list(vm.stack), dict(vm.globals_), int(report["steps"]), calls

        return self._run_guarded(
            _invoke,
            stdin_lines=stdin_lines,
            config=cfg,
            get_steps=lambda: vm.last_steps,
        )

    def call_function(
        self,
        program: Program,
        func_id: int,
        args: tuple[Any, ...],
        *,
        initial_globals: dict[str, Any] | None = None,
        closure_cells: list[Cell] | None = None,
        stdin_lines: tuple[str, ...] = (),
        max_steps: int | None = None,
        max_seconds: float | None = None,
        config: SandboxConfig | None = None,
    ) -> ExecutionOutcome:
        cfg = _resolve_config(config, max_steps=max_steps, max_seconds=max_seconds)
        vm = self._vm_cls(program)
        if initial_globals:
            vm.globals_.update(initial_globals)

        def _invoke(env: SandboxEnv):
            report = vm.call_function_sandboxed(
                func_id,
                args,
                closure_cells=closure_cells,
                **self._cpp_kwargs(cfg, env),
            )
            return report["result"], list(vm.stack), dict(vm.globals_), int(report["steps"]), []

        return self._run_guarded(
            _invoke,
            stdin_lines=stdin_lines,
            config=cfg,
            get_steps=lambda: vm.last_steps,
        )


def select_backend(engine: str = "auto") -> CppSandboxBackend | PySandboxBackend:
    """Return the requested execution backend; ``auto`` prefers the C++ kernel."""
    if engine == "py":
        return PySandboxBackend()
    if engine == "cpp":
        return CppSandboxBackend()
    if engine != "auto":
        raise ValueError(f"unknown verification engine {engine!r}")
    try:
        return CppSandboxBackend()
    except ImportError:
        return PySandboxBackend()


# --- Value comparison & global filtering ------------------------------------

_INTERNAL_GLOBAL_PREFIXES = ("__spacelang_temp_", "__const")
_IGNORED_GLOBAL_NAMES = frozenset({"__file__", "__argv__"})


def _is_public_value_global(name: str, value: Any) -> bool:
    if name in _IGNORED_GLOBAL_NAMES or name.startswith(_INTERNAL_GLOBAL_PREFIXES):
        return False
    if isinstance(value, (types.ModuleType, Closure)):
        return False
    return True


def _public_globals(globals_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in globals_dict.items()
        if _is_public_value_global(key, value)
    }


def _snapshot_globals(globals_dict: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy mutable globals while preserving modules, cycles, and shared closure cells."""
    memo: dict[int, Any] = {}
    snapshot: dict[str, Any] = {}
    for key, value in globals_dict.items():
        if isinstance(value, types.ModuleType):
            snapshot[key] = value
        elif isinstance(value, Closure):
            snapshot[key] = _clone_closure(value, memo)
        else:
            snapshot[key] = _safe_deepcopy(value, memo)
    return snapshot


def _clone_cell(cell: Cell, memo: dict[int, Any]) -> Cell:
    oid = id(cell)
    if oid in memo:
        return memo[oid]
    cloned = Cell(None, cell.initialized)
    memo[oid] = cloned
    cloned.value = _safe_deepcopy(cell.value, memo)
    return cloned


def _clone_closure(value: Closure, memo: dict[int, Any] | None = None) -> Closure:
    if memo is None:
        memo = {}
    oid = id(value)
    if oid in memo:
        return memo[oid]
    cloned = Closure.__new__(Closure)
    memo[oid] = cloned
    object.__setattr__(cloned, "func_id", value.func_id)
    object.__setattr__(cloned, "arg_count", value.arg_count)
    object.__setattr__(cloned, "parameter_names", value.parameter_names)
    object.__setattr__(cloned, "positional_count", value.positional_count)
    object.__setattr__(cloned, "vararg_name", value.vararg_name)
    object.__setattr__(cloned, "kwarg_name", value.kwarg_name)
    object.__setattr__(cloned, "positional_only_count", value.positional_only_count)
    cloned_cells = tuple(_clone_cell(c, memo) for c in value.cells)
    cloned_defaults = types.MappingProxyType(
        {k: _safe_deepcopy(v, memo) for k, v in value.defaults.items()}
    )
    object.__setattr__(cloned, "cells", cloned_cells)
    object.__setattr__(cloned, "defaults", cloned_defaults)
    return cloned


def _safe_deepcopy(value: Any, memo: dict[int, Any] | None = None) -> Any:
    if memo is None:
        memo = {}
    if isinstance(value, (int, float, bool, str, bytes, type(None), range)):
        return value
    if isinstance(value, types.ModuleType):
        return value
    oid = id(value)
    if oid in memo:
        return memo[oid]
    if isinstance(value, Closure):
        return _clone_closure(value, memo)
    if isinstance(value, Cell):
        return _clone_cell(value, memo)
    if isinstance(value, types.MappingProxyType):
        inner: dict[Any, Any] = {}
        proxy = types.MappingProxyType(inner)
        memo[oid] = proxy
        for k, v in value.items():
            inner[_safe_deepcopy(k, memo)] = _safe_deepcopy(v, memo)
        return proxy
    if type(value) is list:
        out_list: list[Any] = []
        memo[oid] = out_list
        out_list.extend(_safe_deepcopy(item, memo) for item in value)
        return out_list
    if type(value) is dict:
        out_dict: dict[Any, Any] = {}
        memo[oid] = out_dict
        for k, v in value.items():
            out_dict[_safe_deepcopy(k, memo)] = _safe_deepcopy(v, memo)
        return out_dict
    if type(value) is tuple:
        out_tuple = tuple(_safe_deepcopy(item, memo) for item in value)
        memo[oid] = out_tuple
        return out_tuple
    if type(value) is set:
        out_set: set[Any] = set()
        memo[oid] = out_set
        for item in value:
            out_set.add(_safe_deepcopy(item, memo))
        return out_set
    if type(value) is frozenset:
        out_fset = frozenset(_safe_deepcopy(item, memo) for item in value)
        memo[oid] = out_fset
        return out_fset
    try:
        cloned = copy.deepcopy(value, memo)
        memo[oid] = cloned
        return cloned
    except Exception:
        return value


def _bucket_key(value: Any) -> Any:
    """Hash-bucket key for dict/set equality that normalizes NaN and preserves strict types."""
    if isinstance(value, float):
        return ("float", "nan") if math.isnan(value) else (float, hash(value))
    if isinstance(value, (int, bool, str, bytes, type(None), range)):
        return (type(value), hash(value))
    if isinstance(value, tuple):
        try:
            return (tuple, tuple(_bucket_key(item) for item in value))
        except RecursionError:
            return None
    if isinstance(value, frozenset):
        try:
            return (frozenset, len(value), sum(hash(_bucket_key(item)) for item in value))
        except (TypeError, RecursionError):
            return None
    try:
        return (type(value), hash(value))
    except (TypeError, RecursionError):
        return None


def _values_equal(
    left: Any,
    right: Any,
    _active: set[tuple[int, int]] | None = None,
    _known_equal: set[tuple[int, int]] | None = None,
    _cycle_hit: list[bool] | None = None,
    _budget: list[int] | None = None,
) -> bool:
    """Strict type-aware deep equality (e.g. ``1`` != ``True``, ``1`` != ``1.0``)."""
    if _budget is None:
        _budget = [_MAX_COMPARE_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        raise _ComparisonLimitExceeded("value comparison exceeded node budget")

    if type(left) is not type(right):
        return False
    if isinstance(left, float):
        return (math.isnan(left) and math.isnan(right)) or left == right
    if isinstance(left, (int, bool, str, bytes, type(None))):
        return left == right
    if isinstance(left, range):
        return (left.start, left.stop, left.step) == (right.start, right.stop, right.step)
    if isinstance(left, slice):
        return (
            _values_equal(left.start, right.start, _active, _known_equal, _cycle_hit, _budget)
            and _values_equal(left.stop, right.stop, _active, _known_equal, _cycle_hit, _budget)
            and _values_equal(left.step, right.step, _active, _known_equal, _cycle_hit, _budget)
        )

    pair = (id(left), id(right))
    if _active is None:
        _active = set()
    if _known_equal is None:
        _known_equal = set()
    if _cycle_hit is None:
        _cycle_hit = [False]
    if pair in _known_equal:
        return True
    if pair in _active:
        _cycle_hit[0] = True
        return True

    _active.add(pair)
    prev_cycle_hit = _cycle_hit[0]
    _cycle_hit[0] = False
    result = False
    try:
        if isinstance(left, (list, tuple)):
            result = len(left) == len(right) and all(
                _values_equal(a, b, _active, _known_equal, _cycle_hit, _budget) for a, b in zip(left, right)
            )
        elif isinstance(left, dict):
            if len(left) == len(right):
                right_items = list(right.items())
                buckets: dict[Any, list[int]] = {}
                for idx, (rk, _rv) in enumerate(right_items):
                    buckets.setdefault(_bucket_key(rk), []).append(idx)
                used = [False] * len(right_items)
                result = True
                for lk, lv in left.items():
                    candidates = buckets.get(_bucket_key(lk))
                    if not candidates:
                        result = False
                        break
                    matched = False
                    for idx in candidates:
                        if used[idx]:
                            continue
                        rk, rv = right_items[idx]
                        if (
                            _values_equal(lk, rk, _active, _known_equal, _cycle_hit, _budget)
                            and _values_equal(lv, rv, _active, _known_equal, _cycle_hit, _budget)
                        ):
                            used[idx] = True
                            matched = True
                            break
                    if not matched:
                        result = False
                        break
        elif isinstance(left, (set, frozenset)):
            if len(left) == len(right):
                right_list = list(right)
                buckets = {}
                for idx, candidate in enumerate(right_list):
                    buckets.setdefault(_bucket_key(candidate), []).append(idx)
                used = [False] * len(right_list)
                result = True
                for item in left:
                    candidates = buckets.get(_bucket_key(item))
                    if not candidates:
                        result = False
                        break
                    matched = False
                    for idx in candidates:
                        if not used[idx] and _values_equal(item, right_list[idx], _active, _known_equal, _cycle_hit, _budget):
                            used[idx] = True
                            matched = True
                            break
                    if not matched:
                        result = False
                        break
        elif isinstance(left, Cell):
            result = (
                left.initialized == right.initialized
                and _values_equal(left.value, right.value, _active, _known_equal, _cycle_hit, _budget)
            )
        elif isinstance(left, Closure):
            result = (
                left.func_id == right.func_id
                and left.arg_count == right.arg_count
                and left.parameter_names == right.parameter_names
                and left.positional_count == right.positional_count
                and left.vararg_name == right.vararg_name
                and left.kwarg_name == right.kwarg_name
                and left.positional_only_count == right.positional_only_count
                and len(left.cells) == len(right.cells)
                and all(
                    _values_equal(lc, rc, _active, _known_equal, _cycle_hit, _budget)
                    for lc, rc in zip(left.cells, right.cells)
                )
                and _values_equal(
                    dict(left.defaults),
                    dict(right.defaults),
                    _active,
                    _known_equal,
                    _cycle_hit,
                    _budget,
                )
            )
        else:
            try:
                result = bool(left == right)
            except Exception:
                result = False
    finally:
        _active.discard(pair)
        sub_cycle_hit = _cycle_hit[0]
        _cycle_hit[0] = prev_cycle_hit or sub_cycle_hit

    if result and (not sub_cycle_hit or not _active):
        _known_equal.add(pair)
    return result


def _short_repr(value: Any, limit: int = 80) -> str:
    try:
        text = _SHORT_REPR.repr(value)
    except Exception:
        text = f"<{type(value).__name__}>"
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


_LEGACY_TEMP_RE = re.compile(r"^__spacelang_temp_\d+$")


def _has_legacy_default_temps(program: Program, func_id: int) -> bool:
    """Detect pre-Batch-2 default-argument temp bindings immediately preceding OP.DEF."""
    if any(name.startswith("__spacelang_temp_default_") for name in program.names):
        return False
    bounds = program.funcs.get(func_id)
    if bounds is None:
        return False
    def_ip = bounds[0] - 1
    if def_ip <= 0 or def_ip >= len(program.instrs):
        return False
    if OP(program.instrs[def_ip].op) != OP.DEF:
        return False
    prev = program.instrs[def_ip - 1]
    if OP(prev.op) != OP.STORE_GLOBAL or not prev.args:
        return False
    reverse_names = {int(v): k for k, v in program.names.items()}
    prev_name = reverse_names.get(int(prev.args[0]), "")
    return bool(_LEGACY_TEMP_RE.fullmatch(prev_name))


def _default_temp_values(globals_dict: dict[str, Any], func_id: int) -> list[Any]:
    prefix = f"__spacelang_temp_default_{func_id}_"
    indexed: list[tuple[int, str, Any]] = []
    for key, value in globals_dict.items():
        if not key.startswith(prefix):
            continue
        suffix = key[len(prefix):]
        head = suffix.split("_", 1)[0]
        if head.isdigit():
            indexed.append((int(head), key, value))
    indexed.sort(key=lambda item: (item[0], item[1]))
    return [value for _, _, value in indexed]


def _closure_positional_default_values(closure: Closure) -> list[Any]:
    if closure.parameter_names is None:
        return []
    pos_names = closure.parameter_names[: closure.positional_count]
    return [closure.defaults[name] for name in pos_names if name in closure.defaults]


def _closure_kwonly_defaults(closure: Closure) -> dict[str, Any]:
    if closure.parameter_names is None:
        return {}
    kw_names = closure.parameter_names[closure.positional_count :]
    return {name: closure.defaults[name] for name in kw_names if name in closure.defaults}


_LIMIT_ABORT_CODES = frozenset({"step_limit", "time_limit", "resource_limit", "output_limit"})
_RESOURCE_ABORT_CODES = frozenset({"time_limit", "resource_limit", "output_limit"})


def _per_run_seconds(deadline: float) -> float:
    return min(DEFAULT_PER_RUN_SECONDS, max(0.01, deadline - time.monotonic()))


def _compare_returned_closures(
    want_closure: Closure,
    got_closure: Closure,
    *,
    backend: CppSandboxBackend | PySandboxBackend,
    want_program: Program,
    got_program: Program,
    want_globals: dict[str, Any],
    got_globals: dict[str, Any],
    max_steps: int,
    deadline: float,
    depth: int = 0,
) -> tuple[str, str | None, str | None]:
    """Compare two returned Closure values extensionally by probing them on inputs.

    Returns ``(status, want_desc, got_desc)`` where ``status`` is one of
    ``"match"``, ``"mismatch"``, ``"impure"``, ``"limited"``, or ``"both_limited"``.
    """
    w_arity = _closure_required_arity(want_closure)
    g_arity = _closure_required_arity(got_closure)
    if w_arity != g_arity:
        return "mismatch", f"<closure arity={w_arity}>", f"<closure arity={g_arity}>"
    w_pos_def = _closure_positional_default_values(want_closure)
    g_pos_def = _closure_positional_default_values(got_closure)
    if not _values_equal(w_pos_def, g_pos_def):
        return "mismatch", f"<closure defaults={_short_repr(w_pos_def)}>", f"<closure defaults={_short_repr(g_pos_def)}>"
    w_kw_def = _closure_kwonly_defaults(want_closure)
    g_kw_def = _closure_kwonly_defaults(got_closure)
    if not _values_equal(w_kw_def, g_kw_def):
        return "mismatch", f"<closure kwdefaults={_short_repr(w_kw_def)}>", f"<closure kwdefaults={_short_repr(g_kw_def)}>"
    if depth >= 2:
        return "unverifiable", None, "nested closure depth exceeded verification limit"

    probe_inputs = _generate_inputs(w_arity, [], limit=8)
    probes_run = 0
    saw_match = False
    saw_limited = False
    for probe_args in probe_inputs:
        if time.monotonic() > deadline:
            return "limited", "time_limit", "behavioral verification exceeded time budget"
        w_probe = _safe_deepcopy(probe_args)
        g_probe = _safe_deepcopy(probe_args)
        w_bound = _bind_closure_positional(want_closure, w_probe)
        g_bound = _bind_closure_positional(got_closure, g_probe)
        if w_bound is None and g_bound is None:
            continue
        if w_bound is None or g_bound is None:
            return "mismatch", f"<closure accepts {probe_args!r}>", f"<closure rejects {probe_args!r}>"
        probes_run += 1
        w_memo: dict[int, Any] = {}
        g_memo: dict[int, Any] = {}
        w_cells = [_clone_cell(c, w_memo) for c in want_closure.cells]
        g_cells = [_clone_cell(c, g_memo) for c in got_closure.cells]
        w_snap = {
            k: (v if isinstance(v, types.ModuleType) else _safe_deepcopy(v, w_memo))
            for k, v in want_globals.items()
        }
        g_snap = {
            k: (v if isinstance(v, types.ModuleType) else _safe_deepcopy(v, g_memo))
            for k, v in got_globals.items()
        }
        w_out = backend.call_function(
            want_program,
            want_closure.func_id,
            tuple(w_bound),
            initial_globals=w_snap,
            closure_cells=w_cells,
            max_steps=max_steps,
            max_seconds=_per_run_seconds(deadline),
        )
        g_out = backend.call_function(
            got_program,
            got_closure.func_id,
            tuple(g_bound),
            initial_globals=g_snap,
            closure_cells=g_cells,
            max_steps=max_steps,
            max_seconds=_per_run_seconds(deadline),
        )
        if w_out.abort_code == "unsafe_operation" or g_out.abort_code == "unsafe_operation":
            return (
                "impure",
                None,
                w_out.error_msg or g_out.error_msg or "unsafe operation disallowed in sandbox",
            )
        if w_out.abort_code in _RESOURCE_ABORT_CODES or g_out.abort_code in _RESOURCE_ABORT_CODES:
            if w_out.abort_code == g_out.abort_code and w_out.abort_code != "time_limit":
                saw_limited = True
                continue
            return (
                "limited",
                None,
                w_out.error_msg or g_out.error_msg or "program exceeded sandbox resource limits",
            )
        if isinstance(w_out.return_value, Closure) and isinstance(g_out.return_value, Closure) and w_out.ok and g_out.ok:
            if w_out.stdout != g_out.stdout:
                return "mismatch", f"stdout={_short_repr(w_out.stdout)}", f"stdout={_short_repr(g_out.stdout)}"
            if not _values_equal(w_probe, g_probe):
                return "mismatch", f"mutated_args={_short_repr(w_probe)}", f"mutated_args={_short_repr(g_probe)}"
            nested_status, n_want, n_got = _compare_returned_closures(
                w_out.return_value,
                g_out.return_value,
                backend=backend,
                want_program=want_program,
                got_program=got_program,
                want_globals=w_out.globals_,
                got_globals=g_out.globals_,
                max_steps=max_steps,
                deadline=deadline,
                depth=depth + 1,
            )
            if nested_status == "both_limited":
                saw_limited = True
                continue
            if nested_status != "match":
                return nested_status, n_want, n_got
            saw_match = True
            continue
        equal, kind, w_desc, g_desc = _compare_outcomes(
            w_out,
            g_out,
            compare_globals=False,
            compare_stack=False,
        )
        if equal and w_out.ok and g_out.ok and not _values_equal(w_probe, g_probe):
            equal = False
            kind = "mismatch"
            w_desc = f"mutated_args={_short_repr(w_probe)}"
            g_desc = f"mutated_args={_short_repr(g_probe)}"
        if not equal:
            args_repr = ", ".join(_short_repr(a, 30) for a in probe_args)
            return "mismatch", f"({args_repr}) -> {w_desc}", f"({args_repr}) -> {g_desc}"
        if kind == "both_limited":
            saw_limited = True
        elif kind == "match":
            saw_match = True
    if probes_run == 0:
        return "unverifiable", None, "returned closure could not be probed with positional arguments"
    if not saw_match and saw_limited:
        return "both_limited", None, None
    return "match", None, None


def _mutated_public_globals(
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    before_pub = _public_globals(before)
    after_pub = _public_globals(after)
    return {
        key: value
        for key, value in after_pub.items()
        if key not in before_pub or not _values_equal(before_pub[key], value)
    }


def _compare_outcomes(
    want: ExecutionOutcome,
    got: ExecutionOutcome,
    *,
    compare_globals: bool = True,
    compare_stack: bool = False,
    want_before_globals: dict[str, Any] | None = None,
    got_before_globals: dict[str, Any] | None = None,
) -> tuple[bool, str | None, str | None, str | None]:
    """Compare two execution outcomes.

    Returns ``(equal, kind, want_summary, got_summary)`` where ``kind`` is
    ``"match"`` (non-erroring match), ``"both_error"`` (matching exception
    category), ``"both_limited"`` (both hit the same sandbox limit), or
    ``"mismatch"``.
    """
    if want.abort_code or got.abort_code:
        if want.abort_code in _LIMIT_ABORT_CODES and want.abort_code == got.abort_code:
            return True, "both_limited", None, None
        want_desc = f"abort:{want.abort_code}" if want.abort_code else (
            f"error:{want.error_type}" if not want.ok else _short_repr(want.return_value)
        )
        got_desc = f"abort:{got.abort_code}" if got.abort_code else (
            f"error:{got.error_type}" if not got.ok else _short_repr(got.return_value)
        )
        return False, "mismatch", want_desc, got_desc

    if not want.ok or not got.ok:
        if (
            not want.ok
            and not got.ok
            and want.error_type == got.error_type
            and want.error_cause == got.error_cause
            and want.stdout == got.stdout
        ):
            return True, "both_error", None, None
        if (
            not want.ok
            and not got.ok
            and want.error_type == got.error_type
            and want.error_cause == got.error_cause
            and want.stdout != got.stdout
        ):
            return False, "mismatch", f"stdout={_short_repr(want.stdout)}", f"stdout={_short_repr(got.stdout)}"
        want_err = f"{want.error_type}({want.error_cause})" if want.error_cause else str(want.error_type)
        got_err = f"{got.error_type}({got.error_cause})" if got.error_cause else str(got.error_type)
        want_desc = f"error:{want_err}" if not want.ok else _short_repr(want.return_value)
        got_desc = f"error:{got_err}" if not got.ok else _short_repr(got.return_value)
        return False, "mismatch", want_desc, got_desc

    if want.stdout != got.stdout:
        return False, "mismatch", f"stdout={_short_repr(want.stdout)}", f"stdout={_short_repr(got.stdout)}"

    if not _values_equal(want.return_value, got.return_value):
        return False, "mismatch", _short_repr(want.return_value), _short_repr(got.return_value)

    if compare_stack and not _values_equal(want.stack, got.stack):
        return False, "mismatch", f"stack={_short_repr(want.stack)}", f"stack={_short_repr(got.stack)}"

    if compare_globals:
        if want_before_globals is not None and got_before_globals is not None:
            want_pub = _mutated_public_globals(want_before_globals, want.globals_)
            got_pub = _mutated_public_globals(got_before_globals, got.globals_)
        else:
            want_pub = _public_globals(want.globals_)
            got_pub = _public_globals(got.globals_)
        if not _values_equal(want_pub, got_pub):
            return False, "mismatch", f"globals={_short_repr(want_pub)}", f"globals={_short_repr(got_pub)}"

    return True, "match", None, None


# --- Function discovery & pairing -------------------------------------------

def _discover_toplevel_functions(program: Program) -> list[TopLevelFunction]:
    """Find standalone (non-closure) user DEF functions and whether top-level calls them."""
    captured_ids: set[int] = set()
    for instr in program.instrs:
        op = OP(instr.op)
        if op == OP.MAKE_CLOSURE and len(instr.args) >= 2:
            if int(instr.args[1]) > 0:
                captured_ids.add(int(instr.args[0]))

    def_ranges = list(program.funcs.values())

    def _in_any_func(ip: int) -> bool:
        return any(entry <= ip < end for entry, end in def_ranges)

    toplevel_called: set[int] = set()
    for ip, instr in enumerate(program.instrs):
        if _in_any_func(ip):
            continue
        op = OP(instr.op)
        if op == OP.CALL_USER and instr.args:
            toplevel_called.add(int(instr.args[0]))
        elif op == OP.MAKE_CLOSURE and instr.args:
            toplevel_called.add(int(instr.args[0]))

    functions: list[TopLevelFunction] = []
    for func_id, (entry_ip, end_ip) in sorted(program.funcs.items()):
        if func_id in captured_ids:
            continue
        body = program.instrs[entry_ip:end_ip]
        if any(OP(ins.op) == OP.LOAD_DEREF for ins in body):
            continue
        arity = 0
        if entry_ip > 0 and OP(program.instrs[entry_ip - 1].op) == OP.DEF and len(program.instrs[entry_ip - 1].args) >= 2:
            arity = int(program.instrs[entry_ip - 1].args[1])
        functions.append(
            TopLevelFunction(
                func_id=func_id,
                arity=arity,
                entry_ip=entry_ip,
                end_ip=end_ip,
                called_from_toplevel=func_id in toplevel_called,
            )
        )
    return functions


def _pair_toplevel_functions(
    want_fns: list[TopLevelFunction],
    got_fns: list[TopLevelFunction],
) -> tuple[list[tuple[TopLevelFunction, TopLevelFunction]], list[TopLevelFunction]]:
    """Pair standalone functions between ``want`` and ``got``."""
    if [(f.func_id, f.arity) for f in want_fns] == [(f.func_id, f.arity) for f in got_fns]:
        return list(zip(want_fns, got_fns)), []

    pairs: list[tuple[TopLevelFunction, TopLevelFunction]] = []
    unmatched: list[TopLevelFunction] = []
    used_got: set[int] = set()

    # Pass 1: exact match on (called_from_toplevel, arity) when unique.
    remaining_want: list[TopLevelFunction] = []
    for wf in want_fns:
        candidates = [
            gf for gf in got_fns
            if gf.func_id not in used_got
            and gf.arity == wf.arity
            and gf.called_from_toplevel == wf.called_from_toplevel
        ]
        if len(candidates) == 1:
            pairs.append((wf, candidates[0]))
            used_got.add(candidates[0].func_id)
        else:
            remaining_want.append(wf)

    # Pass 2: match on unique arity among remaining functions.
    for wf in remaining_want:
        candidates = [
            gf for gf in got_fns
            if gf.func_id not in used_got and gf.arity == wf.arity
        ]
        if len(candidates) == 1:
            pairs.append((wf, candidates[0]))
            used_got.add(candidates[0].func_id)
        else:
            # An internal helper never called from top-level may legitimately have
            # been inlined into a matched top-level entrypoint; only fail if it
            # is an entrypoint itself or no top-level functions exist at all.
            any_toplevel_matched = any(p[0].called_from_toplevel for p in pairs)
            if wf.called_from_toplevel or not any_toplevel_matched:
                unmatched.append(wf)

    return pairs, unmatched


# --- Deterministic input generator ------------------------------------------

_MAX_TYPED_KEY_NODES = 2_000


def _typed_key(
    value: Any,
    _seen: set[int] | None = None,
    _depth: int = 0,
    _budget: list[int] | None = None,
) -> Any:
    if _budget is None:
        _budget = [_MAX_TYPED_KEY_NODES]
    _budget[0] -= 1
    if _budget[0] < 0:
        return ("<budget>", type(value).__name__)
    if isinstance(value, float):
        return ("float", "nan" if math.isnan(value) else value)
    if isinstance(value, (int, bool, str, bytes, type(None))):
        return (type(value).__name__, value)
    if _depth > 32:
        return ("<depth>", type(value).__name__)
    if _seen is None:
        _seen = set()
    obj_id = id(value)
    if obj_id in _seen:
        return ("<cycle>", type(value).__name__)
    if isinstance(value, (tuple, list, dict, set, frozenset)):
        _seen.add(obj_id)
        try:
            if isinstance(value, tuple):
                return ("tuple", tuple(_typed_key(item, _seen, _depth + 1, _budget) for item in value))
            if isinstance(value, list):
                return ("list", tuple(_typed_key(item, _seen, _depth + 1, _budget) for item in value))
            if isinstance(value, dict):
                return (
                    "dict",
                    tuple(
                        (_typed_key(k, _seen, _depth + 1, _budget), _typed_key(v, _seen, _depth + 1, _budget))
                        for k, v in value.items()
                    ),
                )
            return (
                type(value).__name__,
                tuple(sorted((_typed_key(item, _seen, _depth + 1, _budget) for item in value), key=repr)),
            )
        finally:
            _seen.discard(obj_id)
    return (type(value).__name__, _short_repr(value))


def _mutate_value(value: Any) -> list[Any]:
    if type(value) is bool:
        return [not value]
    if type(value) is int:
        clamped = max(-50, min(50, value))
        return [0, 1, -1, 2, 5, clamped - 1, clamped + 1, -clamped]
    if type(value) is float:
        return [0.0, 1.0, -1.5, value + 0.5, -value]
    if type(value) is str:
        return ["", "a", "ab", value + "!", value[::-1]]
    if type(value) is list:
        out: list[Any] = [[], value[:1], list(reversed(value))]
        if value and all(type(item) is int for item in value):
            out.append([0, 1, 2])
            out.append([-2, 0, 4])
        return out
    if type(value) is tuple:
        return [(), value[:1], tuple(reversed(value))]
    if type(value) is dict:
        return [{}, {"a": 1, "b": 2}]
    return [None, 0, 1, "a"]


def _generate_inputs(
    arity: int,
    observed_calls: list[tuple[Any, ...]],
    *,
    limit: int = MAX_CASES_PER_FUNCTION,
) -> list[tuple[Any, ...]]:
    """Generate a deterministic, deduplicated suite of argument tuples.

    When call-site arguments were observed during top-level execution, stay
    within the observed parameter types so valid refactors (for example,
    ``while i < n`` -> ``for i in range(n)`` on an ``int`` parameter) are not
    falsely rejected on out-of-domain types like ``float`` or ``dict``.
    When no call sites were observed, probe a curated multi-type matrix.
    """
    if arity == 0:
        return [()]

    cases: list[tuple[Any, ...]] = []
    seen: set[Any] = set()

    def add(args: tuple[Any, ...]) -> None:
        if len(cases) >= limit or len(args) != arity:
            return
        key = _typed_key(args)
        if key not in seen:
            seen.add(key)
            cases.append(args)

    # 1. Observed call-site arguments and targeted same-type mutations.
    valid_observed = [args for args in observed_calls if len(args) == arity]
    if valid_observed:
        for obs in valid_observed:
            add(obs)
        for obs in valid_observed[:4]:
            for slot in range(arity):
                for mutated in _mutate_value(obs[slot]):
                    candidate = list(obs)
                    candidate[slot] = mutated
                    add(tuple(candidate))

        # Fill remaining budget within the observed slot types.
        slot_pools: list[list[Any]] = []
        for slot in range(arity):
            observed_types = {type(obs[slot]) for obs in valid_observed}
            pool: list[Any] = []
            if int in observed_types:
                pool.extend(_SCALAR_INTS)
                pool.extend([4, 6, 8, -2, -5, 10])
            if float in observed_types:
                pool.extend(_SCALAR_FLOATS)
                pool.extend([1.0, 2.5, -0.5])
            if bool in observed_types:
                pool.extend(_SCALAR_BOOLS)
            if str in observed_types:
                pool.extend(_SCALAR_STRS)
                pool.extend(["x", "foo", "SpaceLang"])
            if list in observed_types:
                pool.extend(_SCALAR_LISTS)
            if dict in observed_types:
                pool.extend(_SCALAR_DICTS)
            if not pool:
                pool = [obs[slot] for obs in valid_observed]
            slot_pools.append(pool)

        rng = random.Random(0)
        attempts = 0
        while len(cases) < limit and attempts < limit * 8:
            attempts += 1
            candidate = tuple(_safe_deepcopy(rng.choice(pool)) for pool in slot_pools)
            add(candidate)
        return cases

    # 2. No observed calls: curated homogeneous typed vectors across domains.
    for val in _SCALAR_INTS:
        add(tuple(val for _ in range(arity)))
    if arity >= 2:
        int_pairs = [(0, 1), (1, 0), (2, 3), (-2, 5), (5, -2), (3, 3), (7, 2)]
        for a, b in int_pairs:
            add(tuple(a if i % 2 == 0 else b for i in range(arity)))
    for val in _SCALAR_FLOATS:
        add(tuple(val for _ in range(arity)))
    for val in _SCALAR_STRS:
        add(tuple(val for _ in range(arity)))
    for val in _SCALAR_BOOLS:
        add(tuple(val for _ in range(arity)))
    for val in _SCALAR_LISTS:
        add(tuple(_safe_deepcopy(val) for _ in range(arity)))
    for val in _SCALAR_DICTS:
        add(tuple(_safe_deepcopy(val) for _ in range(arity)))
    add(tuple(None for _ in range(arity)))

    rng = random.Random(0)
    int_pool = [-5, -1, 0, 1, 2, 3, 4, 6, 9]
    attempts = 0
    while len(cases) < limit and attempts < limit * 4:
        attempts += 1
        candidate = tuple(rng.choice(int_pool) for _ in range(arity))
        add(candidate)

    return cases


def _bind_closure_positional(closure: Closure, positional: tuple[Any, ...]) -> list[Any] | None:
    """Bind positional args to a Closure's local slots, or return None if incompatible."""
    if closure.parameter_names is None:
        if len(positional) != closure.arg_count:
            return None
        return list(positional)
    if len(positional) > closure.positional_count and closure.vararg_name is None:
        return None
    bound = dict(zip(closure.parameter_names, positional[: closure.positional_count]))
    args: list[Any] = []
    for name in closure.parameter_names:
        if name in bound:
            args.append(bound[name])
        elif name in closure.defaults:
            args.append(_safe_deepcopy(closure.defaults[name]))
        else:
            return None
    if closure.vararg_name is not None:
        args.append(tuple(positional[closure.positional_count :]))
    if closure.kwarg_name is not None:
        args.append({})
    return args


def _closure_required_arity(closure: Closure) -> int:
    if closure.parameter_names is None:
        return closure.arg_count
    return closure.positional_count


# --- Public entry point -----------------------------------------------------

def verify_behavioral(
    want_program: Program,
    got_program: Program,
    *,
    engine: str = "auto",
    max_steps: int = DEFAULT_MAX_STEPS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    strict_globals: bool = False,
) -> dict[str, Any]:
    """Run sandboxed differential behavioral tests comparing two Programs.

    By default (``strict_globals=False``), module-level public globals are
    compared when neither program prints to stdout (allowing benign local
    renames in output-producing scripts while still verifying silent scripts
    and every function-level global mutation). Set ``strict_globals=True`` to
    require matching module-level public globals even when stdout is non-empty.
    """
    want_purity = check_verifiable(want_program)
    if not want_purity.ok:
        return {
            "ok": False,
            "error": "not_verifiable_impure",
            "detail": f"target program {want_purity.reason}; exact instruction equality is required",
            "engine": None,
            "cases_run": 0,
            "cases_passed": 0,
            "io_cases": 0,
            "functions_tested": [],
            "counterexample": None,
        }
    got_purity = check_verifiable(got_program)
    if not got_purity.ok:
        return {
            "ok": False,
            "error": "not_verifiable_impure",
            "detail": f"candidate program {got_purity.reason}; exact instruction equality is required",
            "engine": None,
            "cases_run": 0,
            "cases_passed": 0,
            "io_cases": 0,
            "functions_tested": [],
            "counterexample": None,
        }

    backend = select_backend(engine)
    deadline = time.monotonic() + max_seconds
    try:
        return _run_behavioral_verification(
            want_program,
            got_program,
            want_purity=want_purity,
            got_purity=got_purity,
            backend=backend,
            deadline=deadline,
            max_steps=max_steps,
            strict_globals=strict_globals,
        )
    except _ComparisonLimitExceeded:
        return {
            "ok": False,
            "error": "not_verifiable_timeout",
            "detail": "value comparison exceeded node budget",
            "engine": backend.name,
            "cases_run": 0,
            "cases_passed": 0,
            "io_cases": 0,
            "functions_tested": [],
            "counterexample": None,
        }


def _run_behavioral_verification(
    want_program: Program,
    got_program: Program,
    *,
    want_purity: PurityReport,
    got_purity: PurityReport,
    backend: CppSandboxBackend | PySandboxBackend,
    deadline: float,
    max_steps: int,
    strict_globals: bool,
) -> dict[str, Any]:
    cases_run = 0
    cases_passed = 0
    io_cases = 0
    witnesses = 0
    timed_out_any = False
    functions_tested: list[str] = []

    def _fail(
        error_code: str,
        detail: str,
        *,
        counterexample: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "ok": False,
            "error": error_code,
            "detail": detail,
            "engine": backend.name,
            "cases_run": cases_run,
            "cases_passed": cases_passed,
            "io_cases": io_cases,
            "functions_tested": functions_tested,
            "counterexample": counterexample,
        }

    # 1. Top-level execution (single run, or multi-feed when input() is used).
    uses_input = want_purity.uses_input or got_purity.uses_input
    feeds: tuple[tuple[str, ...], ...] = STDIN_FEEDS if uses_input else ((),)
    primary_want_out: ExecutionOutcome | None = None
    primary_got_out: ExecutionOutcome | None = None
    observed_by_func: dict[int, list[tuple[Any, ...]]] = {}

    for feed_index, feed in enumerate(feeds):
        if time.monotonic() > deadline:
            return _fail("not_verifiable_timeout", "behavioral verification exceeded time budget")
        want_out = backend.run_toplevel(
            want_program,
            stdin_lines=feed,
            max_steps=max_steps,
            max_seconds=_per_run_seconds(deadline),
            record_calls=True,
        )
        got_out = backend.run_toplevel(
            got_program,
            stdin_lines=feed,
            max_steps=max_steps,
            max_seconds=_per_run_seconds(deadline),
            record_calls=False,
        )
        if feed_index == 0:
            primary_want_out = want_out
            primary_got_out = got_out
        for fid, call_args in want_out.recorded_calls:
            bucket = observed_by_func.setdefault(fid, [])
            if len(bucket) < MAX_RECORDED_CALLS:
                bucket.append(call_args)

        if want_out.abort_code == "unsafe_operation" or got_out.abort_code == "unsafe_operation":
            return _fail(
                "not_verifiable_impure",
                want_out.error_msg or got_out.error_msg or "unsafe operation disallowed in sandbox",
            )
        if want_out.abort_code in _RESOURCE_ABORT_CODES or got_out.abort_code in _RESOURCE_ABORT_CODES:
            return _fail(
                "not_verifiable_timeout",
                want_out.error_msg or got_out.error_msg or "program exceeded sandbox resource limits",
            )

        cases_run += 1
        if uses_input:
            io_cases += 1

        compare_globals = strict_globals or (want_out.stdout == "" and got_out.stdout == "")
        equal, kind, want_desc, got_desc = _compare_outcomes(
            want_out,
            got_out,
            compare_globals=compare_globals,
            compare_stack=True,
        )
        if not equal:
            cx: dict[str, Any] = {
                "target": "<module>",
                "want": want_desc,
                "got": got_desc,
            }
            if uses_input:
                cx["stdin"] = list(feed)
            return _fail(
                "not_equivalent",
                f"behavioral mismatch in <module>: expected {want_desc}, got {got_desc}",
                counterexample=cx,
            )
        if kind == "both_limited":
            timed_out_any = True
        elif kind == "match":
            cases_passed += 1
            witnesses += 1
        else:
            cases_passed += 1

    # 2. Direct function-level differential probing on standalone DEF functions.
    want_fns = _discover_toplevel_functions(want_program)
    got_fns = _discover_toplevel_functions(got_program)
    paired_fns, unmatched_fns = _pair_toplevel_functions(want_fns, got_fns)

    unmatched_uncalled = [
        f for f in unmatched_fns if not (uses_input and f.func_id in observed_by_func)
    ]
    if unmatched_uncalled:
        ids = ", ".join(f"func#{f.func_id}(arity={f.arity})" for f in unmatched_uncalled)
        return _fail(
            "not_verifiable",
            f"could not align refactored functions for differential testing: {ids}",
        )

    want_base_globals = primary_want_out.globals_ if primary_want_out and primary_want_out.ok else {}
    got_base_globals = primary_got_out.globals_ if primary_got_out and primary_got_out.ok else {}

    for want_fn, got_fn in paired_fns:
        label = f"func#{want_fn.func_id}"
        functions_tested.append(label)
        want_defaults = _default_temp_values(want_base_globals, want_fn.func_id)
        got_defaults = _default_temp_values(got_base_globals, got_fn.func_id)
        skip_legacy_default_check = (
            (not want_defaults and bool(got_defaults) and _has_legacy_default_temps(want_program, want_fn.func_id))
            or (bool(want_defaults) and not got_defaults and _has_legacy_default_temps(got_program, got_fn.func_id))
        )
        if not skip_legacy_default_check and not _values_equal(want_defaults, got_defaults):
            return _fail(
                "not_equivalent",
                f"default argument values changed for {label}: expected {_short_repr(want_defaults)}, got {_short_repr(got_defaults)}",
                counterexample={
                    "target": label,
                    "want": f"defaults={_short_repr(want_defaults)}",
                    "got": f"defaults={_short_repr(got_defaults)}",
                },
            )
        inputs = _generate_inputs(
            want_fn.arity,
            observed_by_func.get(want_fn.func_id, []),
        )
        fn_witnesses = 0
        for args in inputs:
            if time.monotonic() > deadline:
                timed_out_any = True
                break
            want_args = _safe_deepcopy(args)
            got_args = _safe_deepcopy(args)
            want_out = backend.call_function(
                want_program,
                want_fn.func_id,
                want_args,
                initial_globals=_snapshot_globals(want_base_globals),
                max_steps=max_steps,
                max_seconds=_per_run_seconds(deadline),
            )
            got_out = backend.call_function(
                got_program,
                got_fn.func_id,
                got_args,
                initial_globals=_snapshot_globals(got_base_globals),
                max_steps=max_steps,
                max_seconds=_per_run_seconds(deadline),
            )
            if want_out.abort_code == "unsafe_operation" or got_out.abort_code == "unsafe_operation":
                return _fail(
                    "not_verifiable_impure",
                    want_out.error_msg or got_out.error_msg or "unsafe operation disallowed in sandbox",
                )
            if want_out.abort_code in _RESOURCE_ABORT_CODES or got_out.abort_code in _RESOURCE_ABORT_CODES:
                if want_out.abort_code == got_out.abort_code and want_out.abort_code != "time_limit":
                    timed_out_any = True
                    continue
                return _fail(
                    "not_verifiable_timeout",
                    want_out.error_msg or got_out.error_msg or "program exceeded sandbox resource limits",
                )

            cases_run += 1
            if (
                want_out.ok
                and got_out.ok
                and isinstance(want_out.return_value, Closure)
                and isinstance(got_out.return_value, Closure)
            ):
                if want_out.stdout != got_out.stdout:
                    equal, kind = False, "mismatch"
                    want_desc = f"stdout={_short_repr(want_out.stdout)}"
                    got_desc = f"stdout={_short_repr(got_out.stdout)}"
                elif not _values_equal(want_args, got_args):
                    equal, kind = False, "mismatch"
                    want_desc = f"mutated_args={_short_repr(want_args)}"
                    got_desc = f"mutated_args={_short_repr(got_args)}"
                else:
                    closure_status, want_desc, got_desc = _compare_returned_closures(
                        want_out.return_value,
                        got_out.return_value,
                        backend=backend,
                        want_program=want_program,
                        got_program=got_program,
                        want_globals=want_out.globals_,
                        got_globals=got_out.globals_,
                        max_steps=max_steps,
                        deadline=deadline,
                    )
                    if closure_status == "impure":
                        return _fail("not_verifiable_impure", got_desc or "unsafe operation disallowed in sandbox")
                    if closure_status == "unverifiable":
                        return _fail("not_verifiable", got_desc or "returned closure could not be verified")
                    if closure_status == "limited":
                        return _fail("not_verifiable_timeout", got_desc or "program exceeded sandbox resource limits")
                    equal = closure_status in ("match", "both_limited")
                    kind = closure_status
            else:
                equal, kind, want_desc, got_desc = _compare_outcomes(
                    want_out,
                    got_out,
                    compare_globals=True,
                    compare_stack=False,
                    want_before_globals=want_base_globals,
                    got_before_globals=got_base_globals,
                )
                if equal and want_out.ok and got_out.ok and not _values_equal(want_args, got_args):
                    equal = False
                    kind = "mismatch"
                    want_desc = f"mutated_args={_short_repr(want_args)}"
                    got_desc = f"mutated_args={_short_repr(got_args)}"
            if not equal:
                args_repr = ", ".join(_short_repr(a, 40) for a in args)
                return _fail(
                    "not_equivalent",
                    f"behavioral mismatch in {label}({args_repr}): expected {want_desc}, got {got_desc}",
                    counterexample={
                        "target": label,
                        "args": [_short_repr(a, 40) for a in args],
                        "want": want_desc,
                        "got": got_desc,
                    },
                )
            if kind == "both_limited":
                timed_out_any = True
            elif kind == "match":
                cases_passed += 1
                fn_witnesses += 1
                witnesses += 1
            else:
                cases_passed += 1

        if fn_witnesses == 0 and not want_fn.called_from_toplevel:
            return _fail(
                "not_verifiable_timeout" if timed_out_any else "not_verifiable",
                f"no non-erroring test inputs completed for {label}",
            )

    # 3. Closure globals paired by name (e.g., closures returned by factories).
    want_closures = {
        name: value for name, value in want_base_globals.items() if isinstance(value, Closure)
    }
    got_closures = {
        name: value for name, value in got_base_globals.items() if isinstance(value, Closure)
    }
    for name in sorted(want_closures):
        if name not in got_closures:
            return _fail(
                "not_equivalent",
                f"missing global callable {name!r} in rewritten program",
                counterexample={"target": name, "want": "<closure>", "got": "<missing>"},
            )
        w_closure = want_closures[name]
        g_closure = got_closures[name]
        arity = _closure_required_arity(w_closure)
        if arity != _closure_required_arity(g_closure):
            return _fail(
                "not_equivalent",
                f"callable {name!r} arity changed ({arity} vs {_closure_required_arity(g_closure)})",
                counterexample={"target": name, "want": f"arity={arity}", "got": f"arity={_closure_required_arity(g_closure)}"},
            )
        w_pos_def = _closure_positional_default_values(w_closure)
        g_pos_def = _closure_positional_default_values(g_closure)
        if not _values_equal(w_pos_def, g_pos_def):
            return _fail(
                "not_equivalent",
                f"callable {name!r} positional defaults changed ({_short_repr(w_pos_def)} vs {_short_repr(g_pos_def)})",
                counterexample={"target": name, "want": f"defaults={_short_repr(w_pos_def)}", "got": f"defaults={_short_repr(g_pos_def)}"},
            )
        w_kw_def = _closure_kwonly_defaults(w_closure)
        g_kw_def = _closure_kwonly_defaults(g_closure)
        if not _values_equal(w_kw_def, g_kw_def):
            return _fail(
                "not_equivalent",
                f"callable {name!r} keyword-only defaults changed ({_short_repr(w_kw_def)} vs {_short_repr(g_kw_def)})",
                counterexample={"target": name, "want": f"kwdefaults={_short_repr(w_kw_def)}", "got": f"kwdefaults={_short_repr(g_kw_def)}"},
            )
        functions_tested.append(name)
        inputs = _generate_inputs(arity, observed_by_func.get(w_closure.func_id, []))
        probes_run = 0
        for args in inputs:
            if time.monotonic() > deadline:
                timed_out_any = True
                break
            w_probe = _safe_deepcopy(args)
            g_probe = _safe_deepcopy(args)
            w_bound = _bind_closure_positional(w_closure, w_probe)
            g_bound = _bind_closure_positional(g_closure, g_probe)
            if w_bound is None and g_bound is None:
                continue
            if w_bound is None or g_bound is None:
                return _fail(
                    "not_equivalent",
                    f"callable {name!r} rejected arguments {args!r} inconsistently",
                    counterexample={"target": name, "args": [_short_repr(a, 40) for a in args], "want": str(w_bound is not None), "got": str(g_bound is not None)},
                )
            probes_run += 1
            w_snap = _snapshot_globals(want_base_globals)
            g_snap = _snapshot_globals(got_base_globals)
            w_cells = w_snap[name].cells
            g_cells = g_snap[name].cells
            want_out = backend.call_function(
                want_program,
                w_closure.func_id,
                tuple(w_bound),
                initial_globals=w_snap,
                closure_cells=w_cells,
                max_steps=max_steps,
                max_seconds=_per_run_seconds(deadline),
            )
            got_out = backend.call_function(
                got_program,
                g_closure.func_id,
                tuple(g_bound),
                initial_globals=g_snap,
                closure_cells=g_cells,
                max_steps=max_steps,
                max_seconds=_per_run_seconds(deadline),
            )
            if want_out.abort_code == "unsafe_operation" or got_out.abort_code == "unsafe_operation":
                return _fail(
                    "not_verifiable_impure",
                    want_out.error_msg or got_out.error_msg or "unsafe operation disallowed in sandbox",
                )
            if want_out.abort_code in _RESOURCE_ABORT_CODES or got_out.abort_code in _RESOURCE_ABORT_CODES:
                if want_out.abort_code == got_out.abort_code and want_out.abort_code != "time_limit":
                    timed_out_any = True
                    continue
                return _fail(
                    "not_verifiable_timeout",
                    want_out.error_msg or got_out.error_msg or "program exceeded sandbox resource limits",
                )

            cases_run += 1
            if (
                want_out.ok
                and got_out.ok
                and isinstance(want_out.return_value, Closure)
                and isinstance(got_out.return_value, Closure)
            ):
                if want_out.stdout != got_out.stdout:
                    equal, kind = False, "mismatch"
                    want_desc = f"stdout={_short_repr(want_out.stdout)}"
                    got_desc = f"stdout={_short_repr(got_out.stdout)}"
                elif not _values_equal(w_probe, g_probe):
                    equal, kind = False, "mismatch"
                    want_desc = f"mutated_args={_short_repr(w_probe)}"
                    got_desc = f"mutated_args={_short_repr(g_probe)}"
                else:
                    closure_status, want_desc, got_desc = _compare_returned_closures(
                        want_out.return_value,
                        got_out.return_value,
                        backend=backend,
                        want_program=want_program,
                        got_program=got_program,
                        want_globals=want_out.globals_,
                        got_globals=got_out.globals_,
                        max_steps=max_steps,
                        deadline=deadline,
                    )
                    if closure_status == "impure":
                        return _fail("not_verifiable_impure", got_desc or "unsafe operation disallowed in sandbox")
                    if closure_status == "unverifiable":
                        return _fail("not_verifiable", got_desc or "returned closure could not be verified")
                    if closure_status == "limited":
                        return _fail("not_verifiable_timeout", got_desc or "program exceeded sandbox resource limits")
                    equal = closure_status in ("match", "both_limited")
                    kind = closure_status
            else:
                equal, kind, want_desc, got_desc = _compare_outcomes(
                    want_out,
                    got_out,
                    compare_globals=True,
                    compare_stack=False,
                    want_before_globals=want_base_globals,
                    got_before_globals=got_base_globals,
                )
                if equal and want_out.ok and got_out.ok and not _values_equal(w_probe, g_probe):
                    equal = False
                    kind = "mismatch"
                    want_desc = f"mutated_args={_short_repr(w_probe)}"
                    got_desc = f"mutated_args={_short_repr(g_probe)}"
            if not equal:
                args_repr = ", ".join(_short_repr(a, 40) for a in args)
                return _fail(
                    "not_equivalent",
                    f"behavioral mismatch in {name}({args_repr}): expected {want_desc}, got {got_desc}",
                    counterexample={
                        "target": name,
                        "args": [_short_repr(a, 40) for a in args],
                        "want": want_desc,
                        "got": got_desc,
                    },
                )
            if kind == "both_limited":
                timed_out_any = True
            elif kind == "match":
                cases_passed += 1
                witnesses += 1
            else:
                cases_passed += 1

        if probes_run == 0:
            return _fail(
                "not_verifiable",
                f"callable {name!r} could not be probed with positional arguments",
            )

    if witnesses == 0:
        return _fail(
            "not_verifiable_timeout" if timed_out_any else "not_verifiable",
            "no execution completed normally within sandbox limits"
            if timed_out_any
            else "no non-erroring execution witness was observed",
        )

    return {
        "ok": True,
        "error": None,
        "detail": None,
        "engine": backend.name,
        "cases_run": cases_run,
        "cases_passed": cases_passed,
        "io_cases": io_cases,
        "functions_tested": functions_tested,
        "counterexample": None,
    }


__all__ = [
    "ALLOWED_MODULES",
    "FORBIDDEN_BUILTINS",
    "CppSandboxBackend",
    "ExecutionOutcome",
    "PurityReport",
    "PySandboxBackend",
    "SafeVM",
    "SandboxBackend",
    "SandboxConfig",
    "check_verifiable",
    "select_backend",
    "validate_format_string",
    "verify_behavioral",
]
