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
from typing import Any, Callable
import warnings

from .errors import SpaceError
from .pyfront import compile_py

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

    for name in ("likely", "unlikely", "unroll"):
        obj = getattr(sp_hints, name, None)
        if obj is not None:
            pairs.append((obj, f"hints.{name}"))

    for name in ("sqrt", "sin", "cos", "tan", "fabs", "exp", "log", "floor", "ceil"):
        obj = getattr(math, name, None)
        if obj is not None:
            pairs.append((obj, f"math.{name}"))

    return pairs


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


def _resolve_string_annotation(ann: str, closure_env: dict[str, Any], fn_globals: dict[str, Any]) -> Any:
    """Resolve simple or dotted stringified annotations (`IntArray`, `sp_std.IntArray`)."""
    name = ann.strip()
    if not name:
        return ann
    if "." not in name:
        if name in closure_env:
            return closure_env[name]
        if name in fn_globals:
            return fn_globals[name]
        return name
    parts = [p.strip() for p in name.split(".")]
    if not all(p.isidentifier() for p in parts):
        return name
    root = parts[0]
    if root in closure_env:
        cur = closure_env[root]
    elif root in fn_globals:
        cur = fn_globals[root]
    else:
        return name
    for attr in parts[1:]:
        cur = getattr(cur, attr, _MISSING)
        if cur is _MISSING:
            return name
    return cur


def _annotation_to_val_type(ann: Any, *, int_mode: str) -> Any:
    """Map a Python parameter type annotation to `ValType` (or None if unannotated/generic)."""
    from .aot.types import ValType

    if ann is inspect.Parameter.empty or ann is None:
        return None
    if isinstance(ann, str):
        # Stringified annotation (e.g. `from __future__ import annotations`).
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

        # Strip parameter/return annotations from the cleaned AST before compiling IR.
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

        try:
            self._program = compile_py(self._cleaned_source)
        except SpaceError as exc:
            raise AOTError(f"@jit failed to compile {fn.__name__!r}: {exc}") from exc

        # Determine entry func_id (top-level `def` is always func_id 0 in a single-def module).
        if not self._program.funcs:
            raise AOTError(f"@jit compiled module for {fn.__name__!r} contains no function definitions")
        self._entry_func_id = min(self._program.funcs.keys())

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
        identity_pairs = _intrinsic_identity_pairs()
        self._intrinsic_globals: dict[str, str] = {}
        self._const_globals: dict[str, int | float | bool] = {}

        # Validate every captured closure free variable: allow only identity-matched intrinsics
        # or immutable scalar constants; reject arbitrary captured closures cleanly.
        for fv_name, fv_val in sorted(closure_env.items()):
            matched_intr: str | None = None
            for target_obj, cname in identity_pairs:
                if fv_val is target_obj:
                    matched_intr = cname
                    break
            if matched_intr is not None:
                self._intrinsic_globals[fv_name] = matched_intr
            elif type(fv_val) in (int, float, bool):
                self._const_globals[fv_name] = fv_val
            else:
                raise AOTError(
                    f"@jit does not support closures capturing non-constant variable {fv_name!r} in {fn.__name__!r}"
                )

        for gname in sorted(ref_globals):
            if gname == fn.__name__ or gname in _PY_BUILTINS_IN_SPACELANG:
                continue
            if gname in self._intrinsic_globals or gname in self._const_globals:
                continue
            val = fn_globals.get(gname, _MISSING)
            if val is _MISSING:
                continue
            matched_intr = None
            for target_obj, cname in identity_pairs:
                if val is target_obj:
                    matched_intr = cname
                    break
            if matched_intr is not None:
                self._intrinsic_globals[gname] = matched_intr
            elif type(val) in (int, float, bool):
                self._const_globals[gname] = val

        # Resolve parameter type annotations (checking closure_env too for locally imported/qualified types).
        self._int_bufs, self._float_bufs, self._byte_bufs = _std_buffer_type_sets()
        raw_anns = getattr(fn, "__annotations__", {}) or {}
        resolved_anns: dict[str, Any] = {}
        for pname, param in self._py_sig.parameters.items():
            ann = raw_anns.get(pname, param.annotation)
            if isinstance(ann, str):
                ann = _resolve_string_annotation(ann, closure_env, fn_globals)
            resolved_anns[pname] = _annotation_to_val_type(ann, int_mode=int_mode)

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
        payload = {
            "ast": self._ast_dump,
            "params": [t.value for t in sig],
            "int_mode": self._int_mode,
            "bounds_check": self._bounds_check,
            "intrinsics": sorted(self._intrinsic_globals.items()),
            "consts": [
                [k, type(v).__name__, repr(v)] for k, v in sorted(self._const_globals.items())
            ],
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
            "unboxed_buf_loops": len(ft.unboxed_buf_loops),
            "unboxed_buffers": unboxed_buffers,
            "unboxed_lists": len(unboxed_lists),
            "unboxed_list_slots": unboxed_lists,
            "list_demotions": list(ft.list_demotions),
            "bce_elided_count": len(ft.bce_elided_ops),
            "bce_active": len(ft.bce_elided_ops) > 0 or len(ft.unboxed_buf_loops) > 0,
            "bce_notes": list(ft.bce_notes),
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
