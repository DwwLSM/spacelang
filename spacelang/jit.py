"""@spacelang.jit — Drop-in C++20 AOT function accelerator for Python.

Compiles annotated or dynamically specialized Python functions through SpaceLang's
Core IR -> CFG Mid-IR -> C++20 `METH_FASTCALL` CPython extension pipeline with:

- Default `int_mode="checked-i64"`: full unboxed `int64_t` math with transparent
  overflow fallback to the original pure-Python function (exact Python bigint parity).
- ~2 ns `PyCapsule` buffer unboxing for `spacelang.std` typed arrays/views plus
  PEP 3118 `memoryview` / `array.array` / NumPy fallback.
- Sound automatic bounds-check elimination (BCE) and identity-based (`is`)
  intrinsic lowering for `spacelang.std`, `spacelang.std.hints`, and `math`.
- Content-addressed disk caching and `fn.report()` / `fn.inspect_cpp()` diagnostics.
- Split failure contract: missing C++ toolchain / Pyodide / `SPACELANG_DISABLE_NATIVE=1`
  gracefully falls back to pure Python (unless `strict=True` or `SPACELANG_JIT_STRICT=1`),
  while unsupported Python syntax or invalid `@jit` contracts always raise `AOTError`.

Core Invariant Contract (docs/ENGINEERING_PRINCIPLES.md):
- State Invariants: `JITFunction` rejects `global`, `nonlocal`, `*args`, `**kwargs`,
  and keyword-only parameters unconditionally at decoration time (`AOTError`). Scalar
  read-only globals captured into `const_globals` are frozen by value at decoration time
  (intentional compile-time constant semantics). Dynamic specializations are capped at
  `_MAX_SPECIALIZATIONS` (8) before widening to `ValType.ANY`.
- Ownership & Boundaries: `JITFunction` owns no raw C pointers; compiled `.pyd`/`.so`
  modules are verified via `os.lstat` before loading and held alive in the driver cache.
  External side effects and caller-buffer mutations trigger `JitMutationGuard`, turning
  subsequent `int64` overflow into an explicit `OverflowError` instead of double execution.
- Concurrency & Complexity: Per-function `threading.RLock` + driver per-key locks serialize
  concurrent specialization compilation cleanly; `_JIT_TLS.compiling` prevents recursive
  re-entry during compilation. Fully annotated calls run in O(1) zero-dispatch overhead.
- Why Not: We compile via portable C++20 extensions instead of embedding LLVM/MCJIT so
  wheels stay tiny, auditable (`fn.inspect_cpp()`), and zero-external-dependency; we freeze
  scalar `const_globals` at decoration time instead of emitting module-dict guards on every
  loop iteration so hot numeric loops stay 100% unboxed and auto-vectorizable.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import functools
import inspect
import json
import math
import os
from pathlib import Path
import struct
import sys
import textwrap
import threading
import types
from typing import Annotated, Any, Callable, get_args, get_origin
import warnings

from .errors import SpaceError
from .pyfront import PyFront, compile_py

# Export AOTError lazily-safe so Pyodide / Stage 0 imports never fail.
try:
    from .aot.cfg_ir import AOTError
except ImportError:  # pragma: no cover - Pyodide excludes spacelang.aot
    class AOTError(SpaceError):  # type: ignore[no-redef]
        """Raised when AOT / @jit compilation fails."""


_JIT_TLS = threading.local()
_MAX_SPECIALIZATIONS = 8
_VALID_INT_MODES = ("checked", "checked-i64", "fast-i64")
_VALID_FALLBACKS = ("warn", "silent")
_VALID_STDS = ("c++20", "c++23")

_PY_BUILTINS_IN_SPACELANG: frozenset[str] = frozenset(
    {
        "print",
        "input",
        "len",
        "int",
        "float",
        "str",
        "bool",
        "abs",
        "range",
        "type",
        "open",
        "getattr",
        "setattr",
        "callable",
        "repr",
        "isinstance",
        "set",
        "True",
        "False",
        "None",
    }
)

_MISSING = object()


def _is_compiling() -> bool:
    return bool(getattr(_JIT_TLS, "compiling", False))


def _std_buffer_type_sets() -> tuple[tuple[type, ...], tuple[type, ...], tuple[type, ...]]:
    """Return `(int_buf_types, float_buf_types, byte_buf_types)` across native & fallback std."""
    from . import std as sp_std
    from .std import _pyfallback as sp_fb

    int_types: list[type] = [sp_fb.IntArray, sp_fb.IntView]
    float_types: list[type] = [sp_fb.FloatArray, sp_fb.FloatView]
    byte_types: list[type] = [sp_fb.ByteBuffer, sp_fb.ByteView, bytes, bytearray]

    for cls in (sp_std.IntArray, sp_std.IntView):
        if cls not in int_types:
            int_types.append(cls)
    for cls in (sp_std.FloatArray, sp_std.FloatView):
        if cls not in float_types:
            float_types.append(cls)
    for cls in (sp_std.ByteBuffer, sp_std.ByteView):
        if cls not in byte_types:
            byte_types.append(cls)

    return tuple(int_types), tuple(float_types), tuple(byte_types)


def _intrinsic_identity_pairs() -> list[tuple[Any, str]]:
    """Return `(python_object, canonical_name)` pairs for identity-based (`is`) resolution."""
    from . import std as sp_std
    from .std import _pyfallback as sp_fb
    from .std import hints as sp_hints

    pairs: list[tuple[Any, str]] = [
        (sp_std, "mod.std"),
        (sp_hints, "mod.hints"),
        (math, "mod.math"),
    ]
    std_names = (
        "IntArray",
        "FloatArray",
        "ByteBuffer",
        "popcount",
        "clz",
        "ctz",
        "rotl64",
        "rotr64",
        "gcd",
        "isqrt",
        "powmod",
        "is_prime",
        "sum",
        "dot",
        "min",
        "max",
        "argmin",
        "argmax",
        "sort",
        "lower_bound",
        "fill",
    )
    for name in std_names:
        obj = getattr(sp_std, name, None)
        if obj is not None:
            pairs.append((obj, f"std.{name}"))
        fb_obj = getattr(sp_fb, name, None)
        if fb_obj is not None and fb_obj is not obj:
            pairs.append((fb_obj, f"std.{name}"))

    for name in ("likely", "unlikely", "unroll", "unmut", "mut", "freeze"):
        obj = getattr(sp_hints, name, None)
        if obj is not None:
            pairs.append((obj, f"hints.{name}"))

    for name in ("sqrt", "sin", "cos", "tan", "fabs", "exp", "log", "floor", "ceil"):
        obj = getattr(math, name, None)
        if obj is not None:
            pairs.append((obj, f"math.{name}"))

    return pairs


def _frontend_hint_identity_pairs() -> list[tuple[Any, str]]:
    """Return `(python_object, role)` pairs for frontend `unmut`/`mut`/`freeze` analysis."""
    from . import std as sp_std
    from .std import _pyfallback as sp_fb
    from .std import hints as sp_hints

    pairs: list[tuple[Any, str]] = [
        (sp_std, "mod.std"),
        (sp_hints, "mod.hints"),
    ]
    for name in ("unmut", "mut", "freeze", "likely", "unlikely", "unroll"):
        obj = getattr(sp_hints, name, None)
        if obj is not None:
            pairs.append((obj, f"hints.{name}"))
    for name in ("view", "sort", "fill"):
        obj = getattr(sp_std, name, None)
        if obj is not None:
            pairs.append((obj, f"std.{name}"))
        fb_obj = getattr(sp_fb, name, None)
        if fb_obj is not None and fb_obj is not obj:
            pairs.append((fb_obj, f"std.{name}"))
    for name in (
        "sum",
        "dot",
        "min",
        "max",
        "argmin",
        "argmax",
        "lower_bound",
        "prefix_sum",
        "popcount",
        "clz",
        "ctz",
        "rotl64",
        "rotr64",
        "gcd",
        "isqrt",
        "powmod",
        "is_prime",
    ):
        obj = getattr(sp_std, name, None)
        if obj is not None:
            pairs.append((obj, "std.readonly"))
        fb_obj = getattr(sp_fb, name, None)
        if fb_obj is not None and fb_obj is not obj:
            pairs.append((fb_obj, "std.readonly"))
    return pairs


def _collect_annotation_root_names(func_node: ast.FunctionDef) -> set[str]:
    """Collect root identifiers referenced inside parameter, return, and local annotations."""
    names: set[str] = set()

    def walk_ann(node: ast.AST | None) -> None:
        if node is None:
            return
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.strip()
            if text:
                try:
                    sub = ast.parse(text, mode="eval").body
                except SyntaxError:
                    return
                walk_ann(sub)
            return
        if isinstance(node, ast.Name):
            names.add(node.id)
            return
        for child in ast.iter_child_nodes(node):
            walk_ann(child)

    for arg in (*func_node.args.posonlyargs, *func_node.args.args, *func_node.args.kwonlyargs):
        walk_ann(arg.annotation)
    if func_node.args.vararg is not None:
        walk_ann(func_node.args.vararg.annotation)
    if func_node.args.kwarg is not None:
        walk_ann(func_node.args.kwarg.annotation)
    walk_ann(func_node.returns)
    for sub in ast.walk(func_node):
        if isinstance(sub, ast.AnnAssign):
            walk_ann(sub.annotation)
    return names


def _collect_readonly_global_names(func_node: ast.FunctionDef) -> set[str]:
    """Collect module-global names referenced inside `func_node` (respecting nested scopes)."""
    result: set[str] = set()

    def _arg_names(args_node: ast.arguments) -> set[str]:
        names: set[str] = set()
        for arg in (*args_node.posonlyargs, *args_node.args, *args_node.kwonlyargs):
            names.add(arg.arg)
        if args_node.vararg is not None:
            names.add(args_node.vararg.arg)
        if args_node.kwarg is not None:
            names.add(args_node.kwarg.arg)
        return names

    def _walk_scope(
        body_nodes: list[ast.AST],
        params: set[str],
        enclosing_locals: set[str],
    ) -> None:
        loaded: set[str] = set()
        stored: set[str] = set()
        global_decls: set[str] = set()
        nested_scopes: list[ast.FunctionDef | ast.Lambda] = []

        def visit_expr_or_stmt(node: ast.AST) -> None:
            if isinstance(node, ast.FunctionDef):
                stored.add(node.name)
                # Default expressions and decorators evaluate in the ENCLOSING scope.
                for d in node.decorator_list:
                    visit_expr_or_stmt(d)
                for d in (*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None)):
                    visit_expr_or_stmt(d)
                nested_scopes.append(node)
                return
            if isinstance(node, ast.Lambda):
                for d in (*node.args.defaults, *(x for x in node.args.kw_defaults if x is not None)):
                    visit_expr_or_stmt(d)
                nested_scopes.append(node)
                return
            if isinstance(node, ast.Global):
                global_decls.update(node.names)
                return
            if isinstance(node, ast.AnnAssign):
                if node.value is not None:
                    visit_expr_or_stmt(node.target)
                    visit_expr_or_stmt(node.value)
                return
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    stored.add(node.id)
                elif isinstance(node.ctx, ast.Load):
                    loaded.add(node.id)
                return
            for child in ast.iter_child_nodes(node):
                visit_expr_or_stmt(child)

        for n in body_nodes:
            visit_expr_or_stmt(n)

        local_vars = params | (stored - global_decls)
        mutated_globals = stored & global_decls
        free_refs = loaded - local_vars - enclosing_locals - mutated_globals
        result.update(free_refs)

        child_enclosing = enclosing_locals | local_vars
        for sub in nested_scopes:
            if isinstance(sub, ast.FunctionDef):
                _walk_scope(list(sub.body), _arg_names(sub.args), child_enclosing)
            else:
                _walk_scope([sub.body], _arg_names(sub.args), child_enclosing)

    _walk_scope(list(func_node.body), _arg_names(func_node.args), set())
    return result


_BUILTIN_ANN_TYPES: dict[str, Any] = {
    "int": int,
    "float": float,
    "bool": bool,
    "bytes": bytes,
    "bytearray": bytearray,
}


def _resolve_expr_obj(node: ast.AST, closure_env: dict[str, Any], fn_globals: dict[str, Any]) -> Any:
    if isinstance(node, ast.Name):
        if node.id in closure_env:
            return closure_env[node.id]
        if node.id in fn_globals:
            return fn_globals[node.id]
        if node.id in _BUILTIN_ANN_TYPES:
            return _BUILTIN_ANN_TYPES[node.id]
        return _MISSING
    if isinstance(node, ast.Attribute):
        parent = _resolve_expr_obj(node.value, closure_env, fn_globals)
        if parent is _MISSING:
            return _MISSING
        return getattr(parent, node.attr, _MISSING)
    return _MISSING


def _unwrap_annotation_ast(
    node: ast.AST,
    closure_env: dict[str, Any],
    fn_globals: dict[str, Any],
    qualifiers: set[str],
) -> Any:
    from .std import hints as sp_hints

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        text = node.value.strip()
        if not text:
            return text
        try:
            sub = ast.parse(text, mode="eval").body
        except SyntaxError:
            return text
        return _unwrap_annotation_ast(sub, closure_env, fn_globals, qualifiers)

    if isinstance(node, ast.Subscript):
        base_obj = _resolve_expr_obj(node.value, closure_env, fn_globals)
        if base_obj is sp_hints.unmut:
            qualifiers.add("unmut")
            return _unwrap_annotation_ast(node.slice, closure_env, fn_globals, qualifiers)
        if base_obj is sp_hints.mut:
            qualifiers.add("mut")
            return _unwrap_annotation_ast(node.slice, closure_env, fn_globals, qualifiers)
        if base_obj is Annotated or (
            base_obj is _MISSING
            and (
                (isinstance(node.value, ast.Name) and node.value.id == "Annotated")
                or (isinstance(node.value, ast.Attribute) and node.value.attr == "Annotated")
            )
        ):
            if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) >= 2:
                for meta in node.slice.elts[1:]:
                    if isinstance(meta, ast.Constant) and meta.value in ("unmut", "mut"):
                        qualifiers.add(str(meta.value))
                return _unwrap_annotation_ast(node.slice.elts[0], closure_env, fn_globals, qualifiers)
        if base_obj is _MISSING:
            if isinstance(node.value, ast.Name) and node.value.id in ("unmut", "mut"):
                qualifiers.add(node.value.id)
                return _unwrap_annotation_ast(node.slice, closure_env, fn_globals, qualifiers)
            if isinstance(node.value, ast.Attribute) and node.value.attr in ("unmut", "mut"):
                qualifiers.add(node.value.attr)
                return _unwrap_annotation_ast(node.slice, closure_env, fn_globals, qualifiers)
        return ast.unparse(node)

    resolved = _resolve_expr_obj(node, closure_env, fn_globals)
    if resolved is not _MISSING:
        return resolved
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return ast.unparse(node)
    return ast.unparse(node)


def _unwrap_mutability_annotation(
    ann: Any,
    closure_env: dict[str, Any],
    fn_globals: dict[str, Any],
) -> tuple[Any, str | None]:
    """Unwrap runtime `Annotated[T, 'unmut'|'mut']` and PEP 563 stringified forms."""
    if ann is inspect.Parameter.empty or ann is None:
        return ann, None
    qualifiers: set[str] = set()
    cur = ann
    while True:
        if isinstance(cur, str):
            text = cur.strip()
            if not text:
                break
            try:
                parsed = ast.parse(text, mode="eval").body
            except SyntaxError:
                break
            nxt = _unwrap_annotation_ast(parsed, closure_env, fn_globals, qualifiers)
            if nxt == cur:
                break
            cur = nxt
            continue
        if get_origin(cur) is Annotated:
            args = get_args(cur)
            if not args:
                break
            for meta in args[1:]:
                if meta in ("unmut", "mut"):
                    qualifiers.add(str(meta))
            cur = args[0]
            continue
        break
    if "unmut" in qualifiers and "mut" in qualifiers:
        raise AOTError("conflicting 'unmut' and 'mut' qualifiers in parameter annotation")
    qual = "unmut" if "unmut" in qualifiers else ("mut" if "mut" in qualifiers else None)
    return cur, qual


def _resolve_string_annotation(ann: str, closure_env: dict[str, Any], fn_globals: dict[str, Any]) -> Any:
    """Resolve simple, dotted, or `unmut[...]`/`mut[...]` stringified annotations."""
    base, _qual = _unwrap_mutability_annotation(ann, closure_env, fn_globals)
    return base


def _annotation_to_val_type(ann: Any, *, int_mode: str) -> Any:
    """Map a Python parameter type annotation to `ValType` (or None if unannotated/generic)."""
    from .aot.types import ValType

    if ann is inspect.Parameter.empty or ann is None:
        return None
    if get_origin(ann) is Annotated:
        ann, _qual = _unwrap_mutability_annotation(ann, {}, {})
    if isinstance(ann, str):
        # Stringified annotation (e.g. `from __future__ import annotations`).
        name = ann.strip()
        if "[" in name:
            ann, _qual = _unwrap_mutability_annotation(name, {}, {})
            if not isinstance(ann, str):
                return _annotation_to_val_type(ann, int_mode=int_mode)
            name = ann.strip()
        if name == "int":
            return ValType.INT64 if int_mode != "checked" else ValType.ANY
        if name == "float":
            return ValType.DOUBLE
        if name == "bool":
            return ValType.BOOL
        if name in ("IntArray", "IntView"):
            return ValType.INT_BUF
        if name in ("FloatArray", "FloatView"):
            return ValType.FLOAT_BUF
        if name in ("ByteBuffer", "ByteView", "bytes", "bytearray"):
            return ValType.BYTE_BUF
        return None

    int_bufs, float_bufs, byte_bufs = _std_buffer_type_sets()
    if ann is int:
        return ValType.INT64 if int_mode != "checked" else ValType.ANY
    if ann is float:
        return ValType.DOUBLE
    if ann is bool:
        return ValType.BOOL
    if ann in int_bufs:
        return ValType.INT_BUF
    if ann in float_bufs:
        return ValType.FLOAT_BUF
    if ann in byte_bufs:
        return ValType.BYTE_BUF
    return None


def _classify_runtime_arg(
    arg: Any,
    *,
    int_mode: str,
    int_bufs: tuple[type, ...],
    float_bufs: tuple[type, ...],
    byte_bufs: tuple[type, ...],
) -> Any:
    """Classify a runtime Python argument to a `ValType` for specialization dispatch."""
    from .aot.types import ValType

    t = type(arg)
    if t is int:
        return ValType.INT64 if int_mode != "checked" else ValType.ANY
    if t is float:
        return ValType.DOUBLE
    if t is bool:
        return ValType.BOOL
    if t in int_bufs:
        return ValType.INT_BUF
    if t in float_bufs:
        return ValType.FLOAT_BUF
    if t in byte_bufs:
        return ValType.BYTE_BUF

    # PEP 3118 buffer fallback (memoryview, array.array, NumPy ndarray).
    try:
        mv = memoryview(arg)
    except TypeError:
        return ValType.ANY
    try:
        if not mv.c_contiguous:
            return ValType.ANY
        fmt = (mv.format or "B").lstrip("@=<")
        if mv.itemsize == 8 and (fmt == "q" or (fmt == "l" and struct.calcsize("l") == 8)):
            return ValType.INT_BUF
        if mv.itemsize == 8 and fmt == "d":
            return ValType.FLOAT_BUF
        if mv.itemsize == 1 and fmt in ("B", ""):
            return ValType.BYTE_BUF
        return ValType.ANY
    finally:
        mv.release()


@dataclass(slots=True)
class _CompiledSpec:
    param_types: tuple[Any, ...]
    jit_call: Callable[..., Any]
    overflow_sentinel: Any
    cpp_source: str
    module_types: Any
    cache_hit: bool
    compile_seconds: float
    compiler: str
    warnings: list[str]


class JITFunction:
    """Callable wrapper returned by `@spacelang.jit`."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        int_mode: str,
        bounds_check: bool,
        lazy: bool,
        opt_level: int,
        std: str,
        strict: bool,
        fallback: str,
        source: str | None,
        cache_dir: str | Path | None,
        cxx: str | None,
    ) -> None:
        if int_mode not in _VALID_INT_MODES:
            raise AOTError(f"unsupported @jit int_mode {int_mode!r}; expected one of {_VALID_INT_MODES}")
        if fallback not in _VALID_FALLBACKS:
            raise AOTError(f"unsupported @jit fallback {fallback!r}; expected one of {_VALID_FALLBACKS}")
        if std not in _VALID_STDS:
            raise AOTError(f"unsupported @jit std {std!r}; expected one of {_VALID_STDS}")
        if opt_level not in (0, 1, 2, 3):
            raise AOTError(f"unsupported @jit opt_level {opt_level!r}; expected 0..3")
        if not callable(fn) or not hasattr(fn, "__code__"):
            raise AOTError("@jit can only decorate Python functions")

        self._orig_fn = fn
        self._int_mode = int_mode
        self._bounds_check = bounds_check
        self._lazy = lazy
        self._opt_level = opt_level
        self._std = std
        self._strict = strict
        self._fallback = fallback
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._cxx = cxx

        self._specs: dict[tuple[Any, ...], _CompiledSpec] = {}
        self._fixed_spec: _CompiledSpec | None = None
        self._lock = threading.RLock()
        self._fallback_active = False
        self._fallback_reason: str | None = None
        self._warned_fallback = False

        functools.update_wrapper(self, fn)
        self.__wrapped__ = fn

        # In Pyodide / Emscripten, fall back cleanly to Stage 0 pure Python unless strict.
        if sys.platform == "emscripten":
            self._handle_env_unavailable("Pyodide/WebAssembly runtime has no native C++ compiler")
            return

        # Validate function signature contract immediately (D2: always AOTError).
        self._py_sig = inspect.signature(fn)
        self._param_count = len(self._py_sig.parameters)
        self._has_defaults = False
        for p in self._py_sig.parameters.values():
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                raise AOTError(
                    f"@jit does not support *args, **kwargs, or keyword-only parameters in {fn.__name__!r}"
                )
            if p.default is not inspect.Parameter.empty:
                self._has_defaults = True

        # Capture AST, strip decorators & type annotations, and validate SpaceLang compilation immediately (D2!).
        try:
            raw_src = source if source is not None else inspect.getsource(fn)
        except (OSError, TypeError) as exc:
            raise AOTError(
                f"@jit cannot retrieve source for {fn.__name__!r} (pass source=... explicitly): {exc}"
            ) from exc

        dedented = textwrap.dedent(raw_src)
        try:
            mod_ast = ast.parse(dedented)
        except SyntaxError as exc:
            raise AOTError(f"@jit failed to parse {fn.__name__!r}: {exc}") from exc

        if len(mod_ast.body) != 1 or not isinstance(mod_ast.body[0], ast.FunctionDef):
            raise AOTError(f"@jit requires a single `def` function definition for {fn.__name__!r}")

        func_node = mod_ast.body[0]
        func_node.decorator_list = []
        # Reject `nonlocal` and `global` mutations (isolated C++ sp_globals cannot sync Python globals).
        for sub in ast.walk(func_node):
            if isinstance(sub, ast.Nonlocal):
                raise AOTError(
                    f"@jit does not support nonlocal closure mutations in {fn.__name__!r}"
                )
            if isinstance(sub, ast.Global):
                raise AOTError(
                    f"@jit does not support `global` statements in {fn.__name__!r}"
                )

        # Resolve bound intrinsics by Python object identity (`is`) and capture read-only scalar constants
        # from `fn.__globals__` and (for read-only local-scope aliases/constants) `fn.__closure__`.
        fn_globals = fn.__globals__
        closure_env: dict[str, Any] = {}
        if fn.__closure__:
            for fv_name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
                if fv_name == fn.__name__:
                    # Self-recursive nested `@jit def fib(n): return fib(n - 1) ...`
                    # has an unbound self-cell while `@jit` is decorating it; SpaceLang
                    # compiles self-calls directly to CALL_USER.
                    continue
                try:
                    closure_env[fv_name] = cell.cell_contents
                except ValueError as exc:
                    raise AOTError(
                        f"@jit cannot compile function {fn.__name__!r} with unbound free variable {fv_name!r}"
                    ) from exc

        ref_globals = _collect_readonly_global_names(func_node)
        ann_root_names = _collect_annotation_root_names(func_node)
        identity_pairs = _intrinsic_identity_pairs()
        frontend_hint_pairs = _frontend_hint_identity_pairs()
        self._intrinsic_globals: dict[str, str] = {}
        self._const_globals: dict[str, int | float | bool] = {}
        external_hints: dict[str, str] = {}

        def _match_identity(val: Any, pairs: list[tuple[Any, str]]) -> str | None:
            for target_obj, cname in pairs:
                if val is target_obj:
                    return cname
            return None

        # Validate every captured closure free variable: allow only identity-matched intrinsics,
        # frontend hint qualifiers/helpers, or immutable scalar constants; reject arbitrary closures.
        for fv_name, fv_val in sorted(closure_env.items()):
            matched_intr = _match_identity(fv_val, identity_pairs)
            matched_hint = _match_identity(fv_val, frontend_hint_pairs)
            if matched_hint is not None:
                external_hints[fv_name] = matched_hint
            if matched_intr is not None:
                self._intrinsic_globals[fv_name] = matched_intr
            elif matched_hint is not None:
                continue
            elif type(fv_val) in (int, float, bool):
                self._const_globals[fv_name] = fv_val
            else:
                raise AOTError(
                    f"@jit does not support closures capturing non-constant variable {fv_name!r} in {fn.__name__!r}"
                )

        for gname in sorted(ref_globals | ann_root_names):
            if gname == fn.__name__ or gname in _PY_BUILTINS_IN_SPACELANG:
                continue
            val = closure_env.get(gname, _MISSING)
            if val is _MISSING:
                val = fn_globals.get(gname, _MISSING)
            if val is _MISSING:
                continue
            matched_hint = _match_identity(val, frontend_hint_pairs)
            if matched_hint is not None:
                external_hints.setdefault(gname, matched_hint)
            if gname in self._intrinsic_globals or gname in self._const_globals:
                continue
            if gname in ref_globals:
                matched_intr = _match_identity(val, identity_pairs)
                if matched_intr is not None:
                    self._intrinsic_globals[gname] = matched_intr
                elif type(val) in (int, float, bool):
                    self._const_globals[gname] = val

        # Resolve parameter type annotations (unwrapping `unmut[T]` / `mut[T]` / `Annotated[T, ...]`
        # and PEP 563 stringified forms while validating conflicting qualifiers).
        self._int_bufs, self._float_bufs, self._byte_bufs = _std_buffer_type_sets()
        raw_anns = getattr(fn, "__annotations__", {}) or {}
        resolved_anns: dict[str, Any] = {}
        external_param_qualifiers: dict[str, str] = {}
        for pname, param in self._py_sig.parameters.items():
            ann = raw_anns.get(pname, param.annotation)
            base_ann, qual = _unwrap_mutability_annotation(ann, closure_env, fn_globals)
            if qual is not None:
                external_param_qualifiers[pname] = qual
            resolved_anns[pname] = _annotation_to_val_type(base_ann, int_mode=int_mode)

        # Compile the unstripped AST with identity-resolved `external_hints` so pyfront validates
        # all `unmut`/`mut`/`freeze` contracts with original line numbers and records side-channel metadata.
        unstripped_ast = ast.Module(body=[func_node], type_ignores=[])
        ast.fix_missing_locations(unstripped_ast)
        try:
            front = PyFront(
                getattr(fn.__code__, "co_filename", "<jit>"),
                external_hints=external_hints,
                external_param_qualifiers=external_param_qualifiers,
            )
            self._program = front.compile_module(unstripped_ast)
        except SpaceError as exc:
            raise AOTError(f"@jit failed to compile {fn.__name__!r}: {exc}") from exc

        # Keep an annotation-stripped AST dump for deterministic content-addressed cache keys
        # (mutability contract metadata is included explicitly in `_build_cache_payload`).
        for arg_node in (
            *func_node.args.posonlyargs,
            *func_node.args.args,
            *func_node.args.kwonlyargs,
        ):
            arg_node.annotation = None
        func_node.returns = None
        cleaned_ast = ast.Module(body=[func_node], type_ignores=[])
        ast.fix_missing_locations(cleaned_ast)
        self._ast_dump = ast.dump(cleaned_ast, include_attributes=False)
        self._cleaned_source = ast.unparse(cleaned_ast)

        # Determine entry func_id (top-level `def` is always func_id 0 in a single-def module).
        if not self._program.funcs:
            raise AOTError(f"@jit compiled module for {fn.__name__!r} contains no function definitions")
        self._entry_func_id = min(self._program.funcs.keys())

        self._annotated_types: list[Any] = [
            resolved_anns[pname] for pname in self._py_sig.parameters
        ]
        self._fully_annotated = (
            self._param_count == 0 or all(t is not None for t in self._annotated_types)
        )

        if not self._lazy and self._fully_annotated:
            sig = tuple(self._annotated_types)
            self._ensure_compiled(sig)

    def _is_strict(self) -> bool:
        return self._strict or os.environ.get("SPACELANG_JIT_STRICT") == "1"

    def _handle_env_unavailable(self, reason: str) -> None:
        if self._is_strict():
            raise AOTError(f"@jit strict mode failed for {self._orig_fn.__name__!r}: {reason}")
        self._fallback_active = True
        self._fallback_reason = reason
        if self._fallback == "warn" and not self._warned_fallback:
            self._warned_fallback = True
            warnings.warn(
                f"@spacelang.jit falling back to pure Python for {self._orig_fn.__name__!r}: {reason}",
                UserWarning,
                stacklevel=3,
            )

    def _check_native_env(self) -> str | None:
        if os.environ.get("SPACELANG_DISABLE_NATIVE") == "1":
            return "SPACELANG_DISABLE_NATIVE=1"
        try:
            from .aot.driver import _resolve_cxx_argv
        except ImportError as exc:
            return f"spacelang.aot unavailable ({exc})"
        try:
            _resolve_cxx_argv(self._cxx)
        except AOTError as exc:
            return str(exc)
        return None

    def _build_cache_payload(self, sig: tuple[Any, ...]) -> bytes:
        mutability = [
            [
                int(fid),
                sorted(meta.unmut_params),
                sorted(meta.mut_params),
                sorted(meta.unmut_locals),
                sorted(meta.deep_unmut_locals),
            ]
            for fid, meta in sorted(self._program.mutability_meta.items())
        ]
        payload = {
            "ast": self._ast_dump,
            "params": [t.value for t in sig],
            "int_mode": self._int_mode,
            "bounds_check": self._bounds_check,
            "intrinsics": sorted(self._intrinsic_globals.items()),
            "consts": [
                [k, type(v).__name__, repr(v)] for k, v in sorted(self._const_globals.items())
            ],
            "mutability": mutability,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _validate_codegen_only(self, sig: tuple[Any, ...]) -> None:
        """Run Mid-IR lowering + C++ codegen validation (catches code errors even without a C++ compiler)."""
        try:
            from .aot.cfg_ir import lower_program_to_mid_ir
            from .aot.codegen_cpp import emit_cpp_from_mid
            from .peephole import optimize as optimize_program
        except ImportError:
            return
        ir_prog = optimize_program(self._program, constant_pool=False)
        mid = lower_program_to_mid_ir(ir_prog)
        emit_cpp_from_mid(
            mid,
            target="pyext",
            int_mode=self._int_mode,
            module_name="spacelang_jit_validate",
            jit_entry_fid=self._entry_func_id,
            param_type_seeds={self._entry_func_id: list(sig)},
            intrinsic_globals=self._intrinsic_globals,
            const_globals=self._const_globals,
            bounds_check=self._bounds_check,
        )

    def _ensure_compiled(self, sig: tuple[Any, ...]) -> _CompiledSpec | None:
        with self._lock:
            existing = self._specs.get(sig)
            if existing is not None:
                return existing
            if self._fallback_active:
                return None

            env_err = self._check_native_env()
            if env_err is not None:
                # Validate user code first so invalid @jit code ALWAYS raises AOTError (D2)!
                self._validate_codegen_only(sig)
                self._handle_env_unavailable(env_err)
                return None

            from .aot.driver import build_jit_pyext

            prev = getattr(_JIT_TLS, "compiling", False)
            _JIT_TLS.compiling = True
            try:
                res = build_jit_pyext(
                    self._program,
                    entry_func_id=self._entry_func_id,
                    param_types=list(sig),
                    cache_payload=self._build_cache_payload(sig),
                    intrinsic_globals=self._intrinsic_globals,
                    const_globals=self._const_globals,
                    int_mode=self._int_mode,
                    bounds_check=self._bounds_check,
                    std=self._std,
                    opt_level=self._opt_level,
                    cache_dir=self._cache_dir,
                    cxx=self._cxx,
                )
            finally:
                _JIT_TLS.compiling = prev

            spec = _CompiledSpec(
                param_types=sig,
                jit_call=res.module.jit_call,
                overflow_sentinel=res.module._OVERFLOW_FALLBACK,
                cpp_source=res.cpp_source,
                module_types=res.module_types,
                cache_hit=res.cache_hit,
                compile_seconds=res.compile_seconds,
                compiler=res.compiler,
                warnings=res.warnings,
            )
            self._specs[sig] = spec
            if self._fully_annotated:
                self._fixed_spec = spec
            return spec

    def __get__(self, instance: Any, owner: type | None = None) -> Any:
        if instance is None:
            return self
        return types.MethodType(self, instance)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._fallback_active or _is_compiling():
            return self._orig_fn(*args, **kwargs)

        if kwargs or len(args) != self._param_count:
            if not self._has_defaults and not kwargs:
                # Let Python produce the exact standard TypeError for wrong arg count.
                return self._orig_fn(*args)
            bound = self._py_sig.bind(*args, **kwargs)
            bound.apply_defaults()
            pos_args = bound.args
        else:
            pos_args = args

        # Ultra-fast path for fully annotated functions (zero type classification per call!).
        fixed = self._fixed_spec
        if fixed is not None:
            res = fixed.jit_call(*pos_args)
            if res is fixed.overflow_sentinel:
                return self._orig_fn(*pos_args)
            return res

        if self._fully_annotated:
            sig = tuple(self._annotated_types)
            spec = self._ensure_compiled(sig)
            if spec is None:
                return self._orig_fn(*pos_args)
            res = spec.jit_call(*pos_args)
            if res is spec.overflow_sentinel:
                return self._orig_fn(*pos_args)
            return res

        # Dynamic specialization dispatch for unannotated / partially annotated functions.
        from .aot.types import ValType

        sig_list = [
            ann
            if ann is not None
            else _classify_runtime_arg(
                arg,
                int_mode=self._int_mode,
                int_bufs=self._int_bufs,
                float_bufs=self._float_bufs,
                byte_bufs=self._byte_bufs,
            )
            for ann, arg in zip(self._annotated_types, pos_args)
        ]
        sig = tuple(sig_list)
        spec = self._specs.get(sig)
        if spec is None:
            with self._lock:
                spec = self._specs.get(sig)
                if spec is None:
                    if len(self._specs) >= _MAX_SPECIALIZATIONS:
                        sig = tuple(ValType.ANY for _ in range(self._param_count))
                        spec = self._specs.get(sig)
                    if spec is None:
                        spec = self._ensure_compiled(sig)
                        if spec is None:
                            return self._orig_fn(*pos_args)

        res = spec.jit_call(*pos_args)
        if res is spec.overflow_sentinel:
            return self._orig_fn(*pos_args)
        return res

    def _resolve_spec_for_inspection(self, signature: tuple[Any, ...] | None) -> _CompiledSpec | None:
        if signature is not None:
            if signature in self._specs:
                return self._specs[signature]
            # Allow string signature like ("int64", "float_buf").
            for key, spec in self._specs.items():
                if tuple(t.value for t in key) == tuple(str(s) for s in signature):
                    return spec
            return None
        if self._fixed_spec is not None:
            return self._fixed_spec
        if self._specs:
            return next(iter(self._specs.values()))
        if self._fully_annotated and not self._fallback_active:
            return self._ensure_compiled(tuple(self._annotated_types))
        return None

    def report(self, signature: tuple[Any, ...] | None = None) -> dict[str, Any]:
        """Return structured compilation, unboxing, BCE, and caching diagnostics."""
        spec = self._resolve_spec_for_inspection(signature)
        if spec is None:
            return {
                "name": self._orig_fn.__name__,
                "compiled": False,
                "fallback": self._fallback_active,
                "fallback_reason": self._fallback_reason,
                "int_mode": self._int_mode,
                "bounds_check": self._bounds_check,
                "specializations": [[t.value for t in k] for k in self._specs],
            }
        from .aot.types import BUF_VAL_TYPES, ValType

        ft = spec.module_types.func_types[self._entry_func_id]
        boxed_locals = [idx for idx, t in enumerate(ft.local_types) if t == ValType.ANY]
        unboxed_buffers = [
            {"slot": idx, "type": t.value}
            for idx, t in enumerate(ft.local_types)
            if t in BUF_VAL_TYPES
        ]
        unboxed_lists = [
            {"slot": slot, "type": lt.value}
            for slot, lt in sorted(ft.unboxed_list_slots.items())
        ]
        entry_meta = self._program.mutability_meta.get(self._entry_func_id)
        return {
            "name": self._orig_fn.__name__,
            "compiled": True,
            "fallback": False,
            "fallback_reason": None,
            "int_mode": self._int_mode,
            "bounds_check": self._bounds_check,
            "signature": [t.value for t in spec.param_types],
            "return_type": ft.return_type.value,
            "unboxed": (
                all(t != ValType.ANY for t in spec.param_types)
                and ft.return_type != ValType.ANY
            ),
            "cache_hit": spec.cache_hit,
            "compile_seconds": round(spec.compile_seconds, 4),
            "compiler": spec.compiler,
            "warnings": list(spec.warnings),
            "unboxed_range_loops": len(ft.unboxed_range_loops),
            "unboxed_buf_loops": len(ft.unboxed_buf_loops) + len(getattr(ft, "unmut_buf_loops", {})),
            "unboxed_buffers": unboxed_buffers,
            "unboxed_lists": len(unboxed_lists),
            "unboxed_list_slots": unboxed_lists,
            "list_demotions": list(ft.list_demotions),
            "bce_elided_count": len(ft.bce_elided_ops) + len(getattr(ft, "unmut_bce_ops", set())),
            "bce_active": (
                len(ft.bce_elided_ops) > 0
                or len(getattr(ft, "unmut_bce_ops", set())) > 0
                or len(ft.unboxed_buf_loops) > 0
                or len(getattr(ft, "unmut_buf_loops", {})) > 0
            ),
            "bce_notes": list(ft.bce_notes),
            "unmut_params": sorted(entry_meta.unmut_params) if entry_meta is not None else [],
            "unmut_locals": sorted(entry_meta.unmut_locals) if entry_meta is not None else [],
            "alias_guard_active": bool(getattr(ft, "needs_alias_guard", False)),
            "readonly_pure": bool(getattr(ft, "readonly_pure", False)),
            "intrinsics": sorted(set(ft.intrinsic_calls.values())),
            "const_globals": dict(self._const_globals),
            "boxed_locals": boxed_locals,
            "specializations": [[t.value for t in k] for k in self._specs],
        }

    def inspect_cpp(self, signature: tuple[Any, ...] | None = None) -> str:
        """Return the generated C++20 source code for the compiled specialization."""
        spec = self._resolve_spec_for_inspection(signature)
        if spec is None:
            if self._fallback_active:
                raise AOTError(
                    f"@jit is running in pure-Python fallback for {self._orig_fn.__name__!r}: {self._fallback_reason}"
                )
            raise AOTError(
                f"@jit function {self._orig_fn.__name__!r} has not been compiled yet; call it once or annotate its parameters"
            )
        return spec.cpp_source


def jit(
    fn: Callable[..., Any] | None = None,
    *,
    int_mode: str = "checked-i64",
    bounds_check: bool = True,
    lazy: bool = True,
    opt_level: int = 2,
    std: str = "c++20",
    strict: bool = False,
    fallback: str = "warn",
    source: str | None = None,
    cache_dir: str | Path | None = None,
    cxx: str | None = None,
) -> Any:
    """Compile a Python function via SpaceLang's C++20 AOT backend."""
    def decorator(target_fn: Callable[..., Any]) -> JITFunction:
        return JITFunction(
            target_fn,
            int_mode=int_mode,
            bounds_check=bounds_check,
            lazy=lazy,
            opt_level=opt_level,
            std=std,
            strict=strict,
            fallback=fallback,
            source=source,
            cache_dir=cache_dir,
            cxx=cxx,
        )

    if fn is not None:
        return decorator(fn)
    return decorator


__all__ = ["AOTError", "JITFunction", "jit"]
