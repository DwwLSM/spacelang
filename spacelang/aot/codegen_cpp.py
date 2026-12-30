"""C++20/23 AOT code generator for SpaceLang Mid-IR (standalone & pyext).

Core Invariant Contract (docs/ENGINEERING_PRINCIPLES.md):
- State Invariants: Every CFG register (`v_k`), local slot (`l_k`), and virtual stack
  slot (`s_k`) has a single statically inferred `ValType` per function. Every resizing
  operation on a `BufSpan<T>` refreshes all live `BufSpan<T>` aliases (`l_k`, `s_k`, live
  `v_k`); every BCE / unboxed-buffer loop holds a function-scoped idempotent
  `SpExportGuard` preventing re-entrant container reallocation across loop execution.
- Ownership & Boundaries: Generated `pyext` code manages CPython references exclusively
  via RAII (`sp::PyRef`, `sp::BufSpan<T>`, `sp::PyBufGuard`, `sp::SpExportGuard`,
  `sp::FinallyGuard`, `sp::JitMutationGuard`, `sp::JitRecursionGuard`). Generated
  `standalone` code uses intrusive `sp::Rc<T>` and 16-byte `sp::Value` with teardown
  cycle breaking. Every CPython entry point catches `Int64OverflowFallback`, `PyException`,
  `PyBaseException`, `std::exception`, and `...` (never letting C++ exceptions cross `extern "C"`).
- Concurrency & Complexity: Codegen is single-pass O(|MidIR|) over basic blocks and
  instructions. Emitted `pyext` code runs under the CPython GIL, protects recursive SCCs
  and indirect-call functions with O(1) `thread_local` recursion depth checks, and polls
  `PyErr_CheckSignals()` on a `0xFFFFF`-masked `[[unlikely]]` cold path to preserve `-O2`/`-O3`
  auto-vectorization.
- Why Not: We emit readable, structured C++20 rather than raw LLVM IR or C macros so
  users can inspect exact generated loops via `fn.inspect_cpp()`, rely on host GCC/Clang/MSVC
  auto-vectorizers, and share one backend across standalone executables and CPython extensions.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ..ir import BinOp, BuiltinID, INPLACE_TO_BINOP, ModuleID
from .cfg_ir import (
    AOTError,
    BasicBlock,
    MidFunction,
    MidModule,
    MidOp,
    Operand,
    RangeLoopInfo,
    Reg,
    Slot,
    TryRegion,
)
from .types import (
    BUF_VAL_TYPES,
    LIST_VAL_TYPES,
    SEQ_VAL_TYPES,
    BufLoopInfo,
    FunctionTypes,
    ModuleTypes,
    ValType,
    _RESIZING_BUF_METHODS,
    _count_reg_uses,
    buf_elem_type,
    infer_module_types,
)

_STANDALONE_ALLOWED_BUILTINS: frozenset[int] = frozenset(
    {
        int(BuiltinID.PRINT),
        int(BuiltinID.INPUT),
        int(BuiltinID.LEN),
        int(BuiltinID.INT),
        int(BuiltinID.FLOAT),
        int(BuiltinID.STR),
        int(BuiltinID.BOOL),
        int(BuiltinID.ABS),
        int(BuiltinID.RANGE),
        int(BuiltinID.TYPE),
        int(BuiltinID.OPEN),
        int(BuiltinID.CALLABLE),
        int(BuiltinID.REPR),
        int(BuiltinID.SET),
        int(BuiltinID.MATH_SQRT),
        int(BuiltinID.MATH_SIN),
        int(BuiltinID.MATH_COS),
        int(BuiltinID.MATH_TAN),
        int(BuiltinID.MATH_FLOOR),
        int(BuiltinID.MATH_CEIL),
        int(BuiltinID.MATH_FABS),
        int(BuiltinID.MATH_EXP),
        int(BuiltinID.MATH_LOG),
        int(BuiltinID.SYS_EXIT),
    }
)


def sanitize_module_name(raw: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", raw)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "sp_" + cleaned
    return cleaned


def _cpp_type(ty: ValType, *, target: str = "pyext", list_as_ptr: bool = False) -> str:
    if ty == ValType.INT64:
        return "std::int64_t"
    if ty == ValType.DOUBLE:
        return "double"
    if ty == ValType.BOOL:
        return "bool"
    if ty == ValType.INT_BUF:
        return "sp::Rc<sp::IntArrayObj>" if target == "standalone" else "sp::BufSpan<std::int64_t>"
    if ty == ValType.FLOAT_BUF:
        return "sp::Rc<sp::FloatArrayObj>" if target == "standalone" else "sp::BufSpan<double>"
    if ty == ValType.BYTE_BUF:
        return "sp::Rc<sp::ByteBufferObj>" if target == "standalone" else "sp::BufSpan<std::uint8_t>"
    if ty == ValType.LIST_I64:
        return "std::vector<std::int64_t>*" if list_as_ptr else "std::vector<std::int64_t>"
    if ty == ValType.LIST_F64:
        return "std::vector<double>*" if list_as_ptr else "std::vector<double>"
    return "sp::Value"


def _buf_cpp_elem_type(ty: ValType) -> str:
    if ty in (ValType.INT_BUF, ValType.LIST_I64):
        return "std::int64_t"
    if ty in (ValType.FLOAT_BUF, ValType.LIST_F64):
        return "double"
    if ty == ValType.BYTE_BUF:
        return "std::uint8_t"
    raise AOTError(f"expected sequence ValType, got {ty!r}")


def _cpp_default(ty: ValType, *, list_as_ptr: bool = False) -> str:
    if ty == ValType.INT64:
        return "0"
    if ty == ValType.DOUBLE:
        return "0.0"
    if ty == ValType.BOOL:
        return "false"
    if list_as_ptr and ty in LIST_VAL_TYPES:
        return "nullptr"
    return "{}"


def _cpp_i64(val: int) -> str:
    if val == -(1 << 63):
        return "(-9223372036854775807LL - 1LL)"
    return f"static_cast<std::int64_t>({val}LL)"


def _cpp_float_literal(val: float) -> str:
    if math.isnan(val):
        return "std::numeric_limits<double>::quiet_NaN()"
    if math.isinf(val):
        return (
            "std::numeric_limits<double>::infinity()"
            if val > 0
            else "(-std::numeric_limits<double>::infinity())"
        )
    return repr(val)


def _escape_c_bytes(raw: bytes) -> str:
    parts: list[str] = ['"']
    prev_hex = False
    for b in raw:
        if b == 0x5C:  # backslash
            parts.append("\\\\")
            prev_hex = False
        elif b == 0x22:  # quote
            parts.append('\\"')
            prev_hex = False
        elif b == 0x0A:
            parts.append("\\n")
            prev_hex = False
        elif b == 0x0D:
            parts.append("\\r")
            prev_hex = False
        elif b == 0x09:
            parts.append("\\t")
            prev_hex = False
        elif 0x20 <= b <= 0x7E:
            ch = chr(b)
            if prev_hex and ch in "0123456789abcdefABCDEF":
                parts.append('""')
            parts.append(ch)
            prev_hex = False
        else:
            parts.append(f"\\x{b:02x}")
            prev_hex = True
    parts.append('"')
    return "".join(parts)


def _cpp_str_literal(text: str) -> str:
    """Emit a lossless UTF-8 `std::string` expression (chunked under MSVC C2026 limit)."""
    try:
        raw = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise AOTError(f"lone surrogate in string literal is unsupported in AOT: {exc}") from exc
    if not raw:
        return "std::string()"
    # MSVC rejects single string literals longer than 16,380 bytes (C2026);
    # chunk long literals into std::string::append calls inside an IIFE.
    if len(raw) <= 8192:
        return f"std::string({_escape_c_bytes(raw)}, {len(raw)}u)"
    chunk_stmts = [f"s.reserve({len(raw)}u);"]
    for offset in range(0, len(raw), 8192):
        chunk = raw[offset : offset + 8192]
        chunk_stmts.append(f"s.append({_escape_c_bytes(chunk)}, {len(chunk)}u);")
    return "[]() { std::string s; " + " ".join(chunk_stmts) + " return s; }()"


def _op_name(opnd: Operand) -> str:
    if isinstance(opnd, Reg):
        return f"v{opnd.index}"
    return f"s{opnd.index}"


def _op_type(ft: FunctionTypes, opnd: Operand) -> ValType:
    if isinstance(opnd, Reg):
        return ft.reg_types[opnd.index]
    return ft.slot_types[opnd.index]


def _box_expr(expr: str, ty: ValType) -> str:
    if ty == ValType.ANY:
        return expr
    if ty == ValType.INT64:
        return f"sp::Value::from_int({expr})"
    if ty == ValType.DOUBLE:
        return f"sp::Value::from_float({expr})"
    if ty == ValType.BOOL:
        return f"sp::Value::from_bool({expr})"
    if ty in BUF_VAL_TYPES:
        return f"sp::box_buf({expr})"
    return expr


def _coerce_expr(
    expr: str,
    src_ty: ValType,
    dst_ty: ValType,
    *,
    target: str = "pyext",
    jit_checked: bool = False,
) -> str:
    if src_ty == dst_ty:
        return expr
    if dst_ty == ValType.ANY:
        return _box_expr(expr, src_ty)
    if src_ty == ValType.ANY:
        if dst_ty == ValType.INT64:
            return f"sp::as_i64_jit_checked({expr})" if jit_checked else f"sp::as_i64({expr})"
        if dst_ty == ValType.DOUBLE:
            return f"sp::as_f64({expr})"
        if dst_ty == ValType.BOOL:
            return f"sp::truthy({expr})"
        if dst_ty in BUF_VAL_TYPES:
            if target == "standalone":
                if dst_ty == ValType.INT_BUF:
                    return f"sp::as_int_array_rc({expr})"
                if dst_ty == ValType.FLOAT_BUF:
                    return f"sp::as_float_array_rc({expr})"
                return f"sp::as_byte_buffer_rc({expr})"
            elem_c = _buf_cpp_elem_type(dst_ty)
            return f"sp::unbox_buf_owned<{elem_c}>(g_std_capi, {expr})"
    if src_ty == ValType.INT64 and dst_ty == ValType.DOUBLE:
        return f"static_cast<double>({expr})"
    if src_ty == ValType.BOOL and dst_ty == ValType.INT64:
        return f"static_cast<std::int64_t>({expr} ? 1 : 0)"
    if src_ty == ValType.BOOL and dst_ty == ValType.DOUBLE:
        return f"({expr} ? 1.0 : 0.0)"
    if dst_ty == ValType.BOOL:
        if src_ty in SEQ_VAL_TYPES:
            return f"sp::buf_truthy({expr})"
        return f"sp::truthy({expr})"
    return _coerce_expr(_box_expr(expr, src_ty), ValType.ANY, dst_ty, target=target, jit_checked=jit_checked)


def _truthy_expr(expr: str, ty: ValType) -> str:
    if ty == ValType.BOOL:
        return expr
    if ty == ValType.INT64:
        return f"({expr} != 0)"
    if ty == ValType.DOUBLE:
        return f"({expr} != 0.0)"
    if ty in SEQ_VAL_TYPES:
        return f"sp::buf_truthy({expr})"
    return f"sp::truthy({expr})"


@dataclass(slots=True)
class CodegenResult:
    cpp_source: str
    module_types: ModuleTypes
    target: str
    int_mode: str
    module_name: str


class _CppEmitter:
    def __init__(
        self,
        module: MidModule,
        mtypes: ModuleTypes,
        *,
        target: str,
        int_mode: str,
        module_name: str,
        jit_entry_fid: int | None = None,
    ) -> None:
        self.module = module
        self.mtypes = mtypes
        self.target = target
        self.int_mode = int_mode
        self.fast_i64 = int_mode == "fast-i64"
        self.jit_checked = target == "pyext" and int_mode == "checked-i64"
        self.module_name = sanitize_module_name(module_name)
        self.jit_entry_fid = jit_entry_fid
        self.lines: list[str] = []
        self._method_name_ids: dict[str, int] = {}
        self._used_labels: set[str] = set()
        self._fn_reg_uses: dict[int, int] = {}
        self._fn_stored_globals: set[int] = set()
        self._fn_list_owned_regs: set[int] = set()
        self._fn_cross_block_buf_regs: set[int] = set()
        self._fn_block_defined_buf_regs: set[int] = set()
        self._fn_unlock_guards_at_block: dict[int, list[tuple[str, bool]]] = {}
        self._fn_rl_lock_guards: dict[int, list[tuple[str, int, bool]]] = {}
        self._fn_unmut_buf_loops_by_init: dict[int, BufLoopInfo] = {}
        self._fn_unmut_buf_loops_by_loop: dict[int, BufLoopInfo] = {}
        self._fn_sig_poll_blocks: set[int] = set()
        self._recursive_fids: set[int] = self._compute_recursive_fids() if target == "pyext" else set()

    def _compute_recursive_fids(self) -> set[int]:
        """Return func_ids in any static call-graph cycle OR containing dynamic `call_obj*` calls."""
        adj: dict[int, set[int]] = {}
        dynamic_callers: set[int] = set()
        for fid, fn in self.module.functions.items():
            callees: set[int] = set()
            ft = self.mtypes.func_types[fid]
            for blk in fn.blocks:
                for op_idx, mop in enumerate(blk.ops):
                    if mop.kind == "call_user":
                        callees.add(int(mop.args[0]))
                    elif mop.kind in ("call_obj", "call_obj_kw", "call_obj_ex"):
                        if (blk.block_id, op_idx) not in ft.intrinsic_calls:
                            dynamic_callers.add(fid)
            adj[fid] = callees

        cyclic: set[int] = set(dynamic_callers)
        for start in adj:
            if start in cyclic:
                continue
            visited: set[int] = set()
            stack = list(adj[start])
            while stack:
                cur = stack.pop()
                if cur == start:
                    cyclic.add(start)
                    break
                if cur in visited:
                    continue
                visited.add(cur)
                stack.extend(adj.get(cur, ()))
        return cyclic

    def _ty(self, ty: ValType, *, list_as_ptr: bool = False) -> str:
        return _cpp_type(ty, target=self.target, list_as_ptr=list_as_ptr)

    def _seq_ref(self, opnd: Operand, ty: ValType) -> str:
        name = _op_name(opnd)
        if ty in LIST_VAL_TYPES and isinstance(opnd, Reg) and opnd.index not in self._fn_list_owned_regs:
            return f"(*{name})"
        return name

    def _coerce(self, expr: str, src_ty: ValType, dst_ty: ValType) -> str:
        return _coerce_expr(expr, src_ty, dst_ty, target=self.target, jit_checked=self.jit_checked)

    def _collect_method_names(self) -> None:
        self._method_name_ids.clear()
        if self.target != "pyext":
            return
        funcs = [self.module.main_func, *(self.module.functions[fid] for fid in sorted(self.module.functions))]
        for fn in funcs:
            for blk in fn.blocks:
                for mop in blk.ops:
                    if mop.kind == "call_method":
                        nid = mop.args[1]
                        mname = self.module.id_to_name.get(nid, str(nid))
                        if mname not in self._method_name_ids:
                            self._method_name_ids[mname] = len(self._method_name_ids)

    def _mark_goto(self, label: str) -> str:
        self._used_labels.add(label)
        return f"goto {label};"

    def emit(self, line: str = "") -> None:
        self.lines.append(line)

    def _validate_target(self) -> None:
        if self.target == "standalone":
            if self.module.uses_try or self.module.uses_raise:
                raise AOTError("TRY/END_TRY/RAISE are not supported in --target=standalone; use --target=pyext")
            for mod_id in sorted(self.module.used_modules):
                if mod_id not in (
                    int(ModuleID.MATH),
                    int(ModuleID.RANDOM),
                    int(ModuleID.SYS),
                    int(ModuleID.STD),
                ):
                    raise AOTError(
                        f"IMPORT of module id {mod_id} is not supported in --target=standalone; use --target=pyext"
                    )
            for bid in sorted(self.module.used_builtins):
                if bid not in _STANDALONE_ALLOWED_BUILTINS:
                    raise AOTError(
                        f"builtin id {bid} is not supported in --target=standalone; use --target=pyext"
                    )
        elif self.target == "pyext":
            for fn in [self.module.main_func, *self.module.functions.values()]:
                if fn.try_validation_error is not None:
                    raise AOTError(f"cannot compile unstructured TRY in {fn.name}: {fn.try_validation_error}")
        else:
            raise AOTError(f"unknown AOT target: {self.target!r}")

    def generate(self) -> str:
        self._validate_target()
        self._collect_method_names()

        if self.target == "standalone":
            self.emit('#include "aot_runtime_standalone.hpp"')
        else:
            self.emit('#include "aot_runtime_py.hpp"')
        self.emit("")
        self.emit("namespace {")
        self.emit("")

        # 1. Global storage declarations.
        self._emit_globals()

        # 2. Forward declarations for all user functions and closure trampolines.
        for fid in sorted(self.module.functions):
            fn = self.module.functions[fid]
            ft = self.mtypes.func_types[fid]
            self.emit(self._fn_signature(fn, ft, is_decl=True) + ";")
            if fid in self.module.escaped_funcs or self.target == "pyext":
                self.emit(
                    f"static sp::Value sp_tramp_{fid}(const std::vector<sp::Value>& args, "
                    f"const std::vector<sp::Value>& cells);"
                )
        self.emit("")

        # 3. Emit function bodies & trampolines.
        for fid in sorted(self.module.functions):
            fn = self.module.functions[fid]
            ft = self.mtypes.func_types[fid]
            self._emit_function(fn, ft)
            if fid in self.module.escaped_funcs or self.target == "pyext":
                self._emit_trampoline(fn, ft)

        # 4. Emit main entry function.
        self._emit_function(self.module.main_func, self.mtypes.main_types)

        self.emit("}  // namespace")
        self.emit("")

        if self.target == "standalone":
            self._emit_standalone_main()
        else:
            self._emit_pyext_module()

        return "\n".join(self.lines) + "\n"

    def _emit_globals(self) -> None:
        if self.target == "pyext":
            self.emit("static const SpStdCAPI* g_std_capi = nullptr;")
            if self.jit_entry_fid is not None:
                self.emit("static PyObject* g_overflow_sentinel = nullptr;")
        sorted_gids = sorted(self.module.used_globals)
        for gid in sorted_gids:
            gty = self.mtypes.global_types.get(gid, ValType.ANY)
            self.emit(f"static {self._ty(gty)} g_{gid} = {_cpp_default(gty)};")
            self.emit(f"static bool g_{gid}_init = false;")
        if self.target == "standalone":
            self.emit("static void sp_reset_globals() noexcept {")
            for gid in sorted_gids:
                gty = self.mtypes.global_types.get(gid, ValType.ANY)
                self.emit(f"    g_{gid} = {_cpp_default(gty)};")
                self.emit(f"    g_{gid}_init = false;")
            self.emit("}")
        if self.target == "pyext":
            if self._method_name_ids:
                self.emit(f"static PyObject* sp_mnames[{len(self._method_name_ids)}] = {{}};")
                self.emit("static void sp_clear_mnames() {")
                self.emit("    for (PyObject*& obj : sp_mnames) {")
                self.emit("        Py_CLEAR(obj);")
                self.emit("    }")
                self.emit("}")
            else:
                self.emit("static void sp_clear_mnames() {}")
            # Helper to reset globals before each run() invocation and snapshot to Python dict.
            self.emit("static void sp_reset_globals() {")
            for gid in sorted_gids:
                gty = self.mtypes.global_types.get(gid, ValType.ANY)
                self.emit(f"    g_{gid} = {_cpp_default(gty)};")
                self.emit(f"    g_{gid}_init = false;")
            self.emit("}")
            self.emit("static PyObject* sp_export_globals() {")
            self.emit("    sp::PyRef dict(PyDict_New());")
            self.emit("    if (!dict.ptr) return nullptr;")
            for gid in sorted_gids:
                gname = self.module.id_to_name.get(gid, f"g_{gid}")
                gty = self.mtypes.global_types.get(gid, ValType.ANY)
                self.emit(f"    if (g_{gid}_init) {{")
                self.emit(f"        const std::string gkey_s = {_cpp_str_literal(gname)};")
                self.emit("        sp::PyRef gkey(PyUnicode_FromStringAndSize(gkey_s.data(), static_cast<Py_ssize_t>(gkey_s.size())));")
                self.emit("        if (!gkey.ptr) return nullptr;")
                self.emit(f"        sp::PyRef val({_box_expr(f'g_{gid}', gty)}.to_python_new_ref());")
                self.emit("        if (PyDict_SetItem(dict.ptr, gkey.ptr, val.ptr) < 0) {")
                self.emit("            return nullptr;")
                self.emit("        }")
                self.emit("    }")
            self.emit("    return dict.release();")
            self.emit("}")
            self.emit("static void sp_sync_globals_from_dict(PyObject* dict) {")
            self.emit("    (void)dict;")
            for gid in sorted_gids:
                gname = self.module.id_to_name.get(gid, f"g_{gid}")
                gty = self.mtypes.global_types.get(gid, ValType.ANY)
                self.emit(f"    {{ const std::string gkey_s = {_cpp_str_literal(gname)};")
                self.emit("      sp::PyRef gkey(PyUnicode_FromStringAndSize(gkey_s.data(), static_cast<Py_ssize_t>(gkey_s.size())));")
                self.emit("      if (!gkey.ptr) sp::throw_current_py_error();")
                self.emit("      PyObject* item = PyDict_GetItemWithError(dict, gkey.ptr);")
                self.emit("      if (item == nullptr && PyErr_Occurred()) sp::throw_current_py_error();")
                self.emit("      if (item != nullptr) {")
                self.emit(
                    f"          g_{gid} = {self._coerce('sp::Value::from_borrowed(item)', ValType.ANY, gty)};"
                )
                self.emit(f"          g_{gid}_init = true;")
                self.emit("      }")
                self.emit("    }")
            self.emit("}")
        if sorted_gids or self.target == "pyext":
            self.emit("")

    def _fn_signature(self, fn: MidFunction, ft: FunctionTypes, *, is_decl: bool = False) -> str:
        if fn.func_id is None:
            return "static sp::Value sp_main_entry()"
        params: list[str] = []
        for idx in range(fn.param_count):
            params.append(f"{self._ty(ft.param_types[idx])} p_{idx}")
        if fn.uses_closure_cells:
            params.append("const std::vector<sp::Value>& sp_cells")
        ret_t = self._ty(ft.return_type)
        prefix = ""
        if ft.needs_alias_guard:
            prefix = "template <bool SpNoAlias = false>\n" if is_decl else "template <bool SpNoAlias>\n"
        return f"{prefix}static {ret_t} sp_fn_{fn.func_id}({', '.join(params)})"

    def _emit_trampoline(self, fn: MidFunction, ft: FunctionTypes) -> None:
        fid = fn.func_id
        assert fid is not None
        self.emit(
            f"static sp::Value sp_tramp_{fid}(const std::vector<sp::Value>& args, "
            f"const std::vector<sp::Value>& cells) {{"
        )
        if self.target == "pyext":
            self.emit("    sp::JitRecursionGuard sp_tramp_rec_guard;")
        self.emit("    (void)args;")
        self.emit("    (void)cells;")
        self.emit(f"    if (args.size() != {fn.param_count}u) {{")
        self.emit(f'        sp::throw_error("expected {fn.param_count} arguments");')
        self.emit("    }")
        call_args: list[str] = []
        for idx in range(fn.param_count):
            pty = ft.param_types[idx]
            if pty in BUF_VAL_TYPES and self.target == "pyext":
                elem_c = _buf_cpp_elem_type(pty)
                self.emit(f"    sp::PyRef sp_tb_{idx}(args[{idx}].to_python_new_ref());")
                self.emit(f"    sp::PyBufGuard<{elem_c}> sp_tg_{idx};")
                self.emit(f"    if (!sp_tg_{idx}.acquire(g_std_capi, sp_tb_{idx}.ptr)) sp::throw_current_py_error();")
                call_args.append(f"sp_tg_{idx}.span")
            else:
                call_args.append(self._coerce(f"args[{idx}]", ValType.ANY, pty))
        if fn.uses_closure_cells:
            call_args.append("cells")
        call_expr = f"sp_fn_{fid}({', '.join(call_args)})"
        self.emit(f"    return {_box_expr(call_expr, ft.return_type)};")
        self.emit("}")
        self.emit("")

    def _collect_operands_regs(self, obj: object, out: set[int]) -> None:
        if isinstance(obj, Reg):
            out.add(obj.index)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._collect_operands_regs(item, out)

    def _emit_refresh_live_buf_spans(
        self,
        fn: MidFunction,
        ft: FunctionTypes,
        blk: BasicBlock,
        op_idx: int,
        indent: str,
        *,
        exclude_reg: int | None = None,
        from_typed_buf_resize: bool = False,
    ) -> None:
        """Refresh all live pyext `BufSpan<T>` locals, stack slots, and live virtual registers."""
        if self.target != "pyext":
            return

        def _refresh_slot_mode(slot_idx: int) -> str:
            # Returns "skip", "if_alias", or "always".
            if slot_idx in ft.unmut_skip_refresh_slots:
                if from_typed_buf_resize or slot_idx >= fn.param_count:
                    return "skip"
            if from_typed_buf_resize and slot_idx in ft.unmut_alias_skip_refresh_slots and ft.needs_alias_guard:
                return "if_alias"
            return "always"

        for slot_idx, lty in enumerate(ft.local_types):
            if lty in BUF_VAL_TYPES:
                mode = _refresh_slot_mode(slot_idx)
                if mode == "skip":
                    continue
                if mode == "if_alias":
                    self.emit(f"{indent}if constexpr (!SpNoAlias) sp::refresh_buf_span(g_std_capi, l_{slot_idx});")
                else:
                    self.emit(f"{indent}sp::refresh_buf_span(g_std_capi, l_{slot_idx});")
        for s_idx, sty in enumerate(ft.slot_types):
            if sty in BUF_VAL_TYPES:
                self.emit(f"{indent}sp::refresh_buf_span(g_std_capi, s{s_idx});")
        future_regs: set[int] = set()
        for next_op in blk.ops[op_idx + 1 :]:
            self._collect_operands_regs(next_op.args, future_regs)
        self._collect_operands_regs(blk.terminator.args, future_regs)
        live_buf_regs = (
            (future_regs & self._fn_block_defined_buf_regs) | self._fn_cross_block_buf_regs
        )
        for r_idx in sorted(live_buf_regs):
            if r_idx == exclude_reg:
                continue
            if 0 <= r_idx < len(ft.reg_types) and ft.reg_types[r_idx] in BUF_VAL_TYPES:
                origin_slot = ft.reg_from_local.get(r_idx)
                mode = _refresh_slot_mode(origin_slot) if origin_slot is not None else "always"
                if mode == "skip":
                    continue
                if mode == "if_alias":
                    self.emit(f"{indent}if constexpr (!SpNoAlias) sp::refresh_buf_span(g_std_capi, v{r_idx});")
                else:
                    self.emit(f"{indent}sp::refresh_buf_span(g_std_capi, v{r_idx});")

    def _emit_function(self, fn: MidFunction, ft: FunctionTypes) -> None:
        start_line_idx = len(self.lines)
        self._used_labels = set()
        self._fn_reg_uses = _count_reg_uses(fn)
        # Identify any BUF_VAL_TYPES Reg used outside its defining block so refresh is 100% sound.
        reg_def_block: dict[int, int] = {}
        for blk in fn.blocks:
            for mop in blk.ops:
                if isinstance(mop.dst, Reg) and ft.reg_types[mop.dst.index] in BUF_VAL_TYPES:
                    reg_def_block[mop.dst.index] = blk.block_id
            if blk.terminator.kind == "for_iter" and isinstance(blk.terminator.args[1], Reg):
                yreg = blk.terminator.args[1]
                if ft.reg_types[yreg.index] in BUF_VAL_TYPES:
                    reg_def_block[yreg.index] = blk.block_id
        cross_buf_regs: set[int] = set()
        for blk in fn.blocks:
            used_here: set[int] = set()
            for mop in blk.ops:
                self._collect_operands_regs(mop.args, used_here)
            self._collect_operands_regs(blk.terminator.args, used_here)
            for r_idx in used_here:
                if r_idx in reg_def_block and reg_def_block[r_idx] != blk.block_id:
                    cross_buf_regs.add(r_idx)
        self._fn_cross_block_buf_regs = cross_buf_regs
        self._fn_block_defined_buf_regs = set()
        self._fn_unlock_guards_at_block = {}
        self._fn_rl_lock_guards = {}
        self._fn_unmut_buf_loops_by_init = {}
        self._fn_unmut_buf_loops_by_loop = {}
        self._fn_stored_globals = {
            int(mop.args[0])
            for blk in fn.blocks
            for mop in blk.ops
            if mop.kind == "store_global"
        }
        # Track Regs holding freshly constructed owned `[val] * n` vectors (moved into local slots);
        # all other `LIST_VAL_TYPES` Regs are non-owning pointers (`std::vector<T>*`) into their local slot.
        owned_list_regs: set[int] = set()
        for blk in fn.blocks:
            for op_idx, mop in enumerate(blk.ops):
                if (blk.block_id, op_idx) in ft.list_repeat_ops and isinstance(mop.dst, Reg):
                    owned_list_regs.add(mop.dst.index)
                elif (
                    mop.kind == "move"
                    and isinstance(mop.dst, Reg)
                    and isinstance(mop.args[0], Reg)
                    and mop.args[0].index in owned_list_regs
                ):
                    owned_list_regs.add(mop.dst.index)
        self._fn_list_owned_regs = owned_list_regs
        self.emit(self._fn_signature(fn, ft) + " {")
        if self.target == "pyext" and fn.func_id is not None and fn.func_id in self._recursive_fids:
            self.emit("    sp::JitRecursionGuard sp_rec_guard;")

        # Collect reachable blocks in emission order and compute only non-fallthrough jump targets
        # (so every emitted `L_bb*:` label has at least one real `goto` -> zero -Wunused-label).
        reachable_blocks = [
            blk for idx, blk in enumerate(fn.blocks) if idx == 0 or blk.preds
        ]
        jumped_blocks: set[int] = set()
        if not fn.try_regions:
            for pos, blk in enumerate(reachable_blocks):
                next_bid = reachable_blocks[pos + 1].block_id if pos + 1 < len(reachable_blocks) else -1
                t = blk.terminator
                if t.kind == "jump":
                    if t.args[0] != next_bid:
                        jumped_blocks.add(t.args[0])
                elif t.kind == "branch":
                    true_bid, false_bid = t.args[1], t.args[2]
                    if true_bid == next_bid:
                        jumped_blocks.add(false_bid)
                    elif false_bid == next_bid:
                        jumped_blocks.add(true_bid)
                    else:
                        jumped_blocks.add(true_bid)
                        jumped_blocks.add(false_bid)
                elif t.kind == "for_iter":
                    body_bid, exit_bid = t.args[3], t.args[4]
                    jumped_blocks.add(exit_bid)
                    if body_bid != next_bid:
                        jumped_blocks.add(body_bid)
        else:
            for blk in fn.blocks:
                t = blk.terminator
                if t.kind == "jump":
                    jumped_blocks.add(t.args[0])
                elif t.kind == "branch":
                    jumped_blocks.add(t.args[1])
                    jumped_blocks.add(t.args[2])
                elif t.kind == "for_iter":
                    jumped_blocks.add(t.args[3])
                    jumped_blocks.add(t.args[4])

        # Collect unboxed range loops and unboxed buffer loops in this function.
        unboxed_by_init: dict[int, RangeLoopInfo] = {}
        unboxed_by_loop: dict[int, RangeLoopInfo] = {}
        range_slots_used: set[int] = set()
        for rl in fn.range_loops:
            if rl.loop_block_id in ft.unboxed_range_loops:
                unboxed_by_init[rl.init_block_id] = rl
                unboxed_by_loop[rl.loop_block_id] = rl
                range_slots_used.add(rl.iter_slot)

        buf_loops_by_init: dict[int, BufLoopInfo] = {}
        buf_loops_by_loop: dict[int, BufLoopInfo] = {}
        buf_slots_used: set[int] = set()
        for bl in ft.unboxed_buf_loops.values():
            buf_loops_by_init[bl.init_block_id] = bl
            buf_loops_by_loop[bl.loop_block_id] = bl
            buf_slots_used.add(bl.iter_slot)
        for ubl in ft.unmut_buf_loops.values():
            self._fn_unmut_buf_loops_by_init[ubl.init_block_id] = ubl
            self._fn_unmut_buf_loops_by_loop[ubl.loop_block_id] = ubl
            buf_slots_used.add(ubl.iter_slot)

        # Declare locals at top of function (no goto ever crosses initialization).
        for idx in range(fn.num_locals):
            lty = ft.local_types[idx]
            if idx < fn.param_count:
                init_val = self._coerce(f"p_{idx}", ft.param_types[idx], lty)
                self.emit(f"    {self._ty(lty)} l_{idx} = {init_val};")
                self.emit(f"    bool l_{idx}_init = true;")
                self.emit(f"    (void)l_{idx}; (void)l_{idx}_init;")
            else:
                self.emit(f"    {self._ty(lty)} l_{idx} = {_cpp_default(lty)};")
                self.emit(f"    bool l_{idx}_init = false;")
                self.emit(f"    (void)l_{idx}; (void)l_{idx}_init;")

        if fn.uses_closure_cells:
            self.emit("    (void)sp_cells;")

        # Declare virtual registers.
        for idx in range(fn.num_regs):
            rty = ft.reg_types[idx]
            as_ptr = rty in LIST_VAL_TYPES and idx not in self._fn_list_owned_regs
            self.emit(f"    {self._ty(rty, list_as_ptr=as_ptr)} v{idx} = {_cpp_default(rty, list_as_ptr=as_ptr)}; (void)v{idx};")

        # Declare stack-boundary slots.
        for idx in range(fn.num_slots):
            sty = ft.slot_types[idx]
            self.emit(f"    {self._ty(sty)} s{idx} = {_cpp_default(sty)}; (void)s{idx};")

        # Detect loop header blocks for SIGINT polling in pyext mode.
        self._fn_sig_poll_blocks = set()
        if self.target == "pyext":
            for blk in reachable_blocks:
                t = blk.terminator
                if t.kind == "for_iter":
                    self._fn_sig_poll_blocks.add(blk.block_id)
                elif t.kind == "jump" and t.args[0] <= blk.block_id:
                    self._fn_sig_poll_blocks.add(t.args[0])
                elif t.kind == "branch":
                    if t.args[1] <= blk.block_id:
                        self._fn_sig_poll_blocks.add(t.args[1])
                    if t.args[2] <= blk.block_id:
                        self._fn_sig_poll_blocks.add(t.args[2])
            if self._fn_sig_poll_blocks:
                self.emit("    std::uint64_t sp_sig_ctr = 0; (void)sp_sig_ctr;")

        # Declare native RangeState, BufIterState, hoisted `const T* SP_RESTRICT` pointers, and scoped SpExportGuards.
        for rslot in sorted(range_slots_used):
            self.emit(f"    sp::RangeState r_{rslot}{{}}; (void)r_{rslot};")
        for bslot in sorted(buf_slots_used):
            self.emit(f"    sp::BufIterState b_{bslot}{{}}; (void)b_{bslot};")
        for loop_bid, entries in sorted(ft.unmut_hoisted_buf_slots.items()):
            for bslot_idx, _alias_g in entries:
                elem_c = _buf_cpp_elem_type(ft.local_types[bslot_idx])
                self.emit(
                    f"    const {elem_c}* SP_RESTRICT sp_ro_{loop_bid}_{bslot_idx} = nullptr; "
                    f"(void)sp_ro_{loop_bid}_{bslot_idx};"
                )
        for loop_bid, bl in sorted(ft.unboxed_buf_loops.items()):
            if loop_bid in ft.unmut_buf_loop_restrict and bl.buf_type in BUF_VAL_TYPES:
                elem_c = _buf_cpp_elem_type(bl.buf_type)
                self.emit(
                    f"    const {elem_c}* SP_RESTRICT sp_ro_bl_{loop_bid} = nullptr; "
                    f"(void)sp_ro_bl_{loop_bid};"
                )
        for loop_bid, ubl in sorted(ft.unmut_buf_loops.items()):
            elem_c = _buf_cpp_elem_type(ubl.buf_type)
            self.emit(
                f"    const {elem_c}* SP_RESTRICT sp_ro_bl_{loop_bid} = nullptr; "
                f"(void)sp_ro_bl_{loop_bid};"
            )
        if self.target == "pyext":
            declared_guards: list[str] = []
            for loop_bid, bl in sorted(ft.unboxed_buf_loops.items()):
                if bl.buf_type in BUF_VAL_TYPES:
                    gname = f"sp_exp_bl_{loop_bid}"
                    declared_guards.append(gname)
                    self._fn_unlock_guards_at_block.setdefault(bl.exit_block_id, []).append((gname, False))
            for loop_bid, ubl in sorted(ft.unmut_buf_loops.items()):
                if ubl.buf_type in BUF_VAL_TYPES:
                    gname = f"sp_exp_bl_{loop_bid}"
                    declared_guards.append(gname)
                    self._fn_unlock_guards_at_block.setdefault(ubl.exit_block_id, []).append((gname, True))
            for loop_bid, (_init_bid, exit_bid, buf_slots) in sorted(ft.bce_loop_guards.items()):
                pairs: list[tuple[str, int, bool]] = self._fn_rl_lock_guards.setdefault(loop_bid, [])
                for bslot_idx in buf_slots:
                    gname = f"sp_exp_rl_{loop_bid}_{bslot_idx}"
                    declared_guards.append(gname)
                    pairs.append((gname, bslot_idx, False))
                    self._fn_unlock_guards_at_block.setdefault(exit_bid, []).append((gname, False))
            for loop_bid, (_init_bid, exit_bid, buf_slots) in sorted(ft.unmut_bce_loop_guards.items()):
                pairs = self._fn_rl_lock_guards.setdefault(loop_bid, [])
                for bslot_idx in buf_slots:
                    gname = f"sp_exp_rl_{loop_bid}_{bslot_idx}"
                    declared_guards.append(gname)
                    pairs.append((gname, bslot_idx, True))
                    self._fn_unlock_guards_at_block.setdefault(exit_bid, []).append((gname, True))
            for gname in declared_guards:
                self.emit(f"    sp::SpExportGuard {gname}; (void){gname};")

        if fn.try_regions:
            self._emit_structured_try_function_body(
                fn, ft, jumped_blocks, unboxed_by_init, unboxed_by_loop, buf_loops_by_init, buf_loops_by_loop
            )
        else:
            # Emit reachable blocks in order, upgrading single-block `unroll(N)` loops to structured C++ `for`.
            emitted_blocks: set[int] = set()
            for pos, blk in enumerate(reachable_blocks):
                if blk.block_id in emitted_blocks:
                    continue
                next_bid = reachable_blocks[pos + 1].block_id if pos + 1 < len(reachable_blocks) else -1
                if blk.block_id in jumped_blocks:
                    self.emit(f"L_bb{blk.block_id}:")
                if (
                    blk.block_id in ft.unroll_loops
                    and blk.block_id in unboxed_by_loop
                    and blk.terminator.kind == "for_iter"
                    and not blk.ops
                ):
                    _iter_slot_op, yield_reg, item_slot, body_bid, exit_bid = blk.terminator.args
                    body_blk = fn.blocks[body_bid]
                    if (
                        len(body_blk.preds) == 1
                        and body_blk.preds[0] == blk.block_id
                        and body_blk.terminator.kind == "jump"
                        and body_blk.terminator.args[0] == blk.block_id
                    ):
                        rl = unboxed_by_loop[blk.block_id]
                        unroll_n = ft.unroll_loops[blk.block_id]
                        self.emit(f"    const std::uint64_t sp_rem_{blk.block_id} = r_{rl.iter_slot}.remaining;")
                        self.emit("#if defined(__clang__)")
                        self.emit(f"#pragma clang loop unroll_count({unroll_n})")
                        self.emit("#elif defined(__GNUC__) && __GNUC__ >= 8")
                        self.emit(f"#pragma GCC unroll {unroll_n}")
                        self.emit("#endif")
                        self.emit(
                            f"    for (std::uint64_t sp_ui_{blk.block_id} = 0; "
                            f"sp_ui_{blk.block_id} < sp_rem_{blk.block_id}; ++sp_ui_{blk.block_id}) {{"
                        )
                        y_expr = f"static_cast<std::int64_t>(sp_ui_{blk.block_id})"
                        self.emit(
                            f"        {_op_name(yield_reg)} = {self._coerce(y_expr, ValType.INT64, _op_type(ft, yield_reg))};"
                        )
                        self.emit(
                            f"        {_op_name(item_slot)} = {self._coerce(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))};"
                        )
                        self._emit_ops_list(
                            fn, ft, body_blk, unboxed_by_init, buf_loops_by_init, indent="        "
                        )
                        self.emit("    }")
                        emitted_blocks.add(blk.block_id)
                        emitted_blocks.add(body_bid)
                        self.emit(f"    {self._mark_goto(f'L_bb{exit_bid}')}")
                        jumped_blocks.add(exit_bid)
                        continue
                emitted_blocks.add(blk.block_id)
                self._emit_block_body(
                    fn,
                    ft,
                    blk,
                    next_bid,
                    unboxed_by_init,
                    unboxed_by_loop,
                    buf_loops_by_init,
                    buf_loops_by_loop,
                    indent="    ",
                )

        # Fallback return to satisfy -Wreturn-type in case all paths end in throw/goto.
        if fn.func_id is None:
            self.emit("    return sp::Value::nil();")
        else:
            self.emit(f"    return {_cpp_default(ft.return_type)};")
        self.emit("}")
        self.emit("")

        # Strip any emitted labels that have no matching `goto` inside this function (0 -Wunused-label).
        # Uses `_used_labels` recorded directly during goto emission (immune to string literals).
        fn_slice = self.lines[start_line_idx:]
        used_labels = self._used_labels
        filtered: list[str] = []
        for ln in fn_slice:
            m = re.match(r"^\s*(L_[A-Za-z0-9_]+)\s*:\s*;?\s*$", ln)
            if m and m.group(1) not in used_labels:
                continue
            filtered.append(ln)
        self.lines[start_line_idx:] = filtered

    def _emit_structured_try_function_body(
        self,
        fn: MidFunction,
        ft: FunctionTypes,
        jumped_blocks: set[int],
        unboxed_by_init: dict[int, RangeLoopInfo],
        unboxed_by_loop: dict[int, RangeLoopInfo],
        buf_loops_by_init: dict[int, BufLoopInfo],
        buf_loops_by_loop: dict[int, BufLoopInfo],
    ) -> None:
        """Emit CFG blocks with validated single-entry well-nested TRY regions as C++ try/catch + RAII FinallyGuard."""
        region_by_try_bid: dict[int, TryRegion] = {r.try_block_id: r for r in fn.try_regions}
        # Track which blocks belong to interior of any region so outer loop doesn't duplicate them.
        interior_blocks: set[int] = set()
        for r in fn.try_regions:
            interior_blocks |= r.body_blocks | r.catch_blocks | r.finally_blocks

        def emit_block_subset(
            block_ids: list[int],
            owner_region: TryRegion | None,
            stage: str,
            indent: str,
        ) -> None:
            # Determine direct child regions whose try_block_id is in block_ids.
            child_interior: set[int] = set()
            for bid in block_ids:
                if bid in region_by_try_bid and (owner_region is None or bid != owner_region.try_block_id):
                    ch = region_by_try_bid[bid]
                    child_interior |= ch.body_blocks | ch.catch_blocks | ch.finally_blocks

            top_bids = [b for b in block_ids if b not in child_interior]
            for pos, bid in enumerate(top_bids):
                blk = fn.blocks[bid]
                if bid in jumped_blocks:
                    self.emit(f"L_bb{bid}:")
                if bid in region_by_try_bid and (owner_region is None or bid != owner_region.try_block_id):
                    # Emit prefix ops of the TRY block (if any), then emit structured C++ try/catch/finally!
                    self._emit_ops_list(fn, ft, blk, unboxed_by_init, buf_loops_by_init, indent)
                    emit_try_region(region_by_try_bid[bid], indent)
                    continue
                if blk.terminator.kind == "end_try":
                    self._emit_ops_list(fn, ft, blk, unboxed_by_init, buf_loops_by_init, indent)
                    if owner_region is not None:
                        if stage == "body":
                            self.emit(f"{indent}{self._mark_goto(f'L_try_done_{owner_region.region_id}')}")
                        elif stage == "catch":
                            self.emit(f"{indent}{self._mark_goto(f'L_catch_done_{owner_region.region_id}')}")
                        elif stage == "finally":
                            self.emit(f"{indent}{self._mark_goto(f'L_fin_done_{owner_region.region_id}')}")
                    continue
                next_bid = top_bids[pos + 1] if pos + 1 < len(top_bids) else -1
                self._emit_block_body(
                    fn,
                    ft,
                    blk,
                    next_bid,
                    unboxed_by_init,
                    unboxed_by_loop,
                    buf_loops_by_init,
                    buf_loops_by_loop,
                    indent=indent,
                )

        def emit_try_region(reg: TryRegion, indent: str) -> None:
            rid = reg.region_id
            has_catch = reg.catch_block_id >= 0
            has_finally = reg.finally_block_id >= 0

            self.emit(f"{indent}{{")
            inner = indent + "    "
            if has_finally:
                # RAII FinallyGuard guarantees finally executes on normal exit, exception, return, break, or goto!
                self.emit(f"{inner}auto sp_fin_fn_{rid} = [&]() {{")
                fin_bids = sorted(reg.finally_blocks)
                emit_block_subset(fin_bids, reg, "finally", inner + "    ")
                self.emit(f"L_fin_done_{rid}: ;")
                self.emit(f"{inner}}};")
                self.emit(f"{inner}sp::FinallyGuard sp_fin_guard_{rid}(sp_fin_fn_{rid});")

            if has_catch:
                self.emit(f"{inner}bool sp_caught_{rid} = false;")
                self.emit(f"{inner}try {{")
                body_bids = sorted(reg.body_blocks)
                emit_block_subset(body_bids, reg, "body", inner + "    ")
                self.emit(f"L_try_done_{rid}: ;")
                self.emit(f"{inner}}} catch (const sp::PyBaseException& sp_bexc_{rid}) {{")
                self.emit(f"{inner}    sp::PyException sp_ov_{rid}; bool sp_ov_base_{rid} = false;")
                self.emit(f"{inner}    if (sp::consume_finally_override(sp_ov_{rid}, sp_ov_base_{rid})) {{")
                self.emit(f"{inner}        if (sp_ov_base_{rid}) throw sp::PyBaseException(std::move(sp_ov_{rid}));")
                self.emit(f"{inner}        sp_caught_{rid} = true;")
                self.emit(f"{inner}    }} else {{")
                self.emit(f"{inner}        (void)sp_bexc_{rid};")
                self.emit(f"{inner}        throw;")
                self.emit(f"{inner}    }}")
                self.emit(f"{inner}}} catch (const sp::PyException& sp_exc_{rid}) {{")
                self.emit(f"{inner}    (void)sp_exc_{rid};")
                self.emit(f"{inner}    sp::PyException sp_ov_{rid}; bool sp_ov_base_{rid} = false;")
                self.emit(f"{inner}    if (sp::consume_finally_override(sp_ov_{rid}, sp_ov_base_{rid}) && sp_ov_base_{rid}) {{")
                self.emit(f"{inner}        throw sp::PyBaseException(std::move(sp_ov_{rid}));")
                self.emit(f"{inner}    }}")
                self.emit(f"{inner}    sp_caught_{rid} = true;")
                self.emit(f"{inner}}}")
                self.emit(f"{inner}if (sp_caught_{rid}) {{")
                catch_bids = sorted(reg.catch_blocks)
                emit_block_subset(catch_bids, reg, "catch", inner + "    ")
                self.emit(f"L_catch_done_{rid}: ;")
                self.emit(f"{inner}}}")
            else:
                body_bids = sorted(reg.body_blocks)
                emit_block_subset(body_bids, reg, "body", inner)
                self.emit(f"L_try_done_{rid}: ;")

            self.emit(f"{indent}}}")
            if reg.end_block_id >= 0:
                self.emit(f"{indent}{self._mark_goto(f'L_bb{reg.end_block_id}')}")
                jumped_blocks.add(reg.end_block_id)

        all_reachable = [
            blk.block_id
            for idx, blk in enumerate(fn.blocks)
            if idx == 0 or blk.preds or blk.block_id in interior_blocks
        ]
        # Ensure end_block_ids of all try regions have labels.
        for r in fn.try_regions:
            if r.end_block_id >= 0:
                jumped_blocks.add(r.end_block_id)
        emit_block_subset(all_reachable, None, "top", "    ")

    def _emit_ops_list(
        self,
        fn: MidFunction,
        ft: FunctionTypes,
        blk: BasicBlock,
        unboxed_by_init: dict[int, RangeLoopInfo],
        buf_loops_by_init: dict[int, BufLoopInfo],
        indent: str,
    ) -> None:
        rl_init = unboxed_by_init.get(blk.block_id)
        bl_init = buf_loops_by_init.get(blk.block_id)
        ubl_init = self._fn_unmut_buf_loops_by_init.get(blk.block_id)
        skip_indices: set[int] = set()
        if rl_init is not None:
            skip_indices.update(
                {
                    rl_init.init_op_index,
                    rl_init.get_iter_op_index,
                    rl_init.get_iter_op_index + 1,
                }
            )
        if bl_init is not None:
            skip_indices.update({bl_init.get_iter_op_index, bl_init.get_iter_op_index + 1})
        if ubl_init is not None:
            skip_indices.update({ubl_init.get_iter_op_index, ubl_init.get_iter_op_index + 1})

        # Fold SpaceLang float/bool literal patterns (`const_str -> call_builtin(FLOAT)` and
        # `const_int -> call_builtin(BOOL)`) to zero-overhead C++ literals!
        folded_literals: dict[int, tuple[str, ValType]] = {}
        ops = blk.ops
        for idx in range(len(ops) - 1):
            if idx in skip_indices or (idx + 1) in skip_indices:
                continue
            m0 = ops[idx]
            m1 = ops[idx + 1]
            if (
                m0.kind == "const_str"
                and isinstance(m0.dst, Reg)
                and self._fn_reg_uses.get(m0.dst.index, 0) == 1
                and m1.kind == "call_builtin"
                and m1.args[0] == int(BuiltinID.FLOAT)
                and len(m1.args[1]) == 1
                and m1.args[1][0] == m0.dst
            ):
                try:
                    fval = float(m0.args[0])
                except ValueError:
                    fval = float("nan")
                if math.isfinite(fval):
                    skip_indices.add(idx)
                    folded_literals[idx + 1] = (repr(fval), ValType.DOUBLE)
            elif (
                m0.kind == "const_int"
                and isinstance(m0.dst, Reg)
                and self._fn_reg_uses.get(m0.dst.index, 0) == 1
                and m1.kind == "call_builtin"
                and m1.args[0] == int(BuiltinID.BOOL)
                and len(m1.args[1]) == 1
                and m1.args[1][0] == m0.dst
            ):
                skip_indices.add(idx)
                folded_literals[idx + 1] = ("true" if m0.args[0] != 0 else "false", ValType.BOOL)

        # Release any loop-scoped SpExportGuards whose loop exits at this block (covers normal exit & break).
        for gname, alias_g in self._fn_unlock_guards_at_block.get(blk.block_id, ()):
            if alias_g:
                self.emit(f"{indent}if constexpr (SpNoAlias) {gname}.unlock();")
            else:
                self.emit(f"{indent}{gname}.unlock();")
        if self.target == "pyext" and blk.block_id in self._fn_sig_poll_blocks:
            self.emit(f"{indent}if ((++sp_sig_ctr & 0xFFFFFu) == 0ULL) [[unlikely]] sp::check_signals_cold();")

        self._fn_block_defined_buf_regs = set()
        for op_idx, mop in enumerate(ops):
            if (blk.block_id, op_idx) in ft.elided_ops:
                continue
            if op_idx in skip_indices:
                if rl_init is not None and op_idx == rl_init.init_op_index:
                    for gname, bslot_idx, alias_g in self._fn_rl_lock_guards.get(rl_init.loop_block_id, ()):
                        if alias_g:
                            self.emit(f"{indent}if constexpr (SpNoAlias) {{")
                            self.emit(f"{indent}    {gname}.lock(g_std_capi, l_{bslot_idx}.py_obj);")
                            self.emit(f"{indent}    sp::refresh_buf_span(g_std_capi, l_{bslot_idx});")
                            self.emit(f"{indent}}}")
                        else:
                            self.emit(f"{indent}{gname}.lock(g_std_capi, l_{bslot_idx}.py_obj);")
                            self.emit(f"{indent}sp::refresh_buf_span(g_std_capi, l_{bslot_idx});")
                    for bslot_idx, alias_g in ft.unmut_hoisted_buf_slots.get(rl_init.loop_block_id, ()):
                        if alias_g:
                            self.emit(
                                f"{indent}if constexpr (SpNoAlias) sp_ro_{rl_init.loop_block_id}_{bslot_idx} = sp::buf_data(l_{bslot_idx});"
                            )
                        else:
                            self.emit(
                                f"{indent}sp_ro_{rl_init.loop_block_id}_{bslot_idx} = sp::buf_data(l_{bslot_idx});"
                            )
                    arg_exprs = [_op_name(a) for a in rl_init.arg_operands]
                    self.emit(
                        f"{indent}r_{rl_init.iter_slot} = sp::make_range_state({', '.join(arg_exprs)});"
                    )
                elif bl_init is not None and op_idx == bl_init.get_iter_op_index:
                    seq_ref = self._seq_ref(bl_init.buf_operand, bl_init.buf_type)
                    if self.target == "pyext" and bl_init.buf_type in BUF_VAL_TYPES:
                        gname = f"sp_exp_bl_{bl_init.loop_block_id}"
                        self.emit(f"{indent}{gname}.lock(g_std_capi, {seq_ref}.py_obj);")
                        self.emit(f"{indent}sp::refresh_buf_span(g_std_capi, {seq_ref});")
                    if bl_init.loop_block_id in ft.unmut_buf_loop_restrict and bl_init.buf_type in BUF_VAL_TYPES:
                        self.emit(
                            f"{indent}sp_ro_bl_{bl_init.loop_block_id} = sp::buf_data({seq_ref});"
                        )
                    self.emit(
                        f"{indent}b_{bl_init.iter_slot}.idx = 0; "
                        f"b_{bl_init.iter_slot}.len = static_cast<std::size_t>(sp::buf_len({seq_ref}));"
                    )
                elif ubl_init is not None and op_idx == ubl_init.get_iter_op_index:
                    seq_ref = self._seq_ref(ubl_init.buf_operand, ubl_init.buf_type)
                    self.emit(f"{indent}if constexpr (SpNoAlias) {{")
                    if self.target == "pyext" and ubl_init.buf_type in BUF_VAL_TYPES:
                        gname = f"sp_exp_bl_{ubl_init.loop_block_id}"
                        self.emit(f"{indent}    {gname}.lock(g_std_capi, {seq_ref}.py_obj);")
                        self.emit(f"{indent}    sp::refresh_buf_span(g_std_capi, {seq_ref});")
                    self.emit(
                        f"{indent}    sp_ro_bl_{ubl_init.loop_block_id} = sp::buf_data({seq_ref});"
                    )
                    self.emit(
                        f"{indent}    b_{ubl_init.iter_slot}.idx = 0; "
                        f"b_{ubl_init.iter_slot}.len = static_cast<std::size_t>(sp::buf_len({seq_ref}));"
                    )
                    self.emit(f"{indent}}} else {{")
                    self._emit_mid_op(fn, ft, blk, op_idx, ops[op_idx], indent + "    ")
                    self._emit_mid_op(fn, ft, blk, op_idx + 1, ops[op_idx + 1], indent + "    ")
                    self.emit(f"{indent}}}")
                continue
            if op_idx in folded_literals:
                lit_expr, lit_ty = folded_literals[op_idx]
                dst_name = _op_name(mop.dst) if mop.dst is not None else ""
                dst_ty = _op_type(ft, mop.dst) if mop.dst is not None else ValType.ANY
                self.emit(f"{indent}{dst_name} = {self._coerce(lit_expr, lit_ty, dst_ty)};")
                if isinstance(mop.dst, Reg) and dst_ty in BUF_VAL_TYPES:
                    self._fn_block_defined_buf_regs.add(mop.dst.index)
                continue
            self._emit_mid_op(fn, ft, blk, op_idx, mop, indent)
            if isinstance(mop.dst, Reg) and _op_type(ft, mop.dst) in BUF_VAL_TYPES:
                self._fn_block_defined_buf_regs.add(mop.dst.index)

    def _emit_block_body(
        self,
        fn: MidFunction,
        ft: FunctionTypes,
        blk: BasicBlock,
        next_bid: int,
        unboxed_by_init: dict[int, RangeLoopInfo],
        unboxed_by_loop: dict[int, RangeLoopInfo],
        buf_loops_by_init: dict[int, BufLoopInfo],
        buf_loops_by_loop: dict[int, BufLoopInfo],
        *,
        indent: str,
    ) -> None:
        self._emit_ops_list(fn, ft, blk, unboxed_by_init, buf_loops_by_init, indent)
        term = blk.terminator
        kind = term.kind
        if kind == "jump":
            target_bid = term.args[0]
            if target_bid != next_bid:
                self.emit(f"{indent}{self._mark_goto(f'L_bb{target_bid}')}")
        elif kind == "branch":
            cond_op, true_bid, false_bid = term.args
            cond_ty = _op_type(ft, cond_op)
            cond_expr = _truthy_expr(self._seq_ref(cond_op, cond_ty), cond_ty)
            if true_bid == next_bid:
                self.emit(f"{indent}if (!({cond_expr})) {self._mark_goto(f'L_bb{false_bid}')}")
            elif false_bid == next_bid:
                self.emit(f"{indent}if ({cond_expr}) {self._mark_goto(f'L_bb{true_bid}')}")
            else:
                self.emit(
                    f"{indent}if ({cond_expr}) {self._mark_goto(f'L_bb{true_bid}')} "
                    f"else {self._mark_goto(f'L_bb{false_bid}')}"
                )
        elif kind == "for_iter":
            iter_slot, yield_reg, item_slot, body_bid, exit_bid = term.args
            rl = unboxed_by_loop.get(blk.block_id)
            bl = buf_loops_by_loop.get(blk.block_id)
            ubl = self._fn_unmut_buf_loops_by_loop.get(blk.block_id)
            if rl is not None:
                if blk.block_id in ft.unroll_loops:
                    self.emit(f"{indent}/* sp::hints::unroll({ft.unroll_loops[blk.block_id]}) */")
                self.emit(
                    f"{indent}if (!sp::range_next(r_{rl.iter_slot}, {_op_name(yield_reg)})) "
                    f"{self._mark_goto(f'L_bb{exit_bid}')}"
                )
                assign = self._coerce(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))
                self.emit(f"{indent}{_op_name(item_slot)} = {assign};")
                if body_bid != next_bid:
                    self.emit(f"{indent}{self._mark_goto(f'L_bb{body_bid}')}")
            elif bl is not None:
                self.emit(
                    f"{indent}if (b_{bl.iter_slot}.idx >= b_{bl.iter_slot}.len) "
                    f"{self._mark_goto(f'L_bb{exit_bid}')}"
                )
                if blk.block_id in ft.unmut_buf_loop_restrict and bl.buf_type in BUF_VAL_TYPES:
                    raw_elem = (
                        f"sp::buf_get_ptr_unchecked(sp_ro_bl_{blk.block_id}, "
                        f"static_cast<std::int64_t>(b_{bl.iter_slot}.idx++))"
                    )
                else:
                    seq_ref = self._seq_ref(bl.buf_operand, bl.buf_type)
                    raw_elem = f"sp::buf_data({seq_ref})[b_{bl.iter_slot}.idx++]"
                    if bl.buf_type == ValType.BYTE_BUF:
                        raw_elem = f"static_cast<std::int64_t>({raw_elem})"
                elem_ty = buf_elem_type(bl.buf_type)
                self.emit(
                    f"{indent}{_op_name(yield_reg)} = {self._coerce(raw_elem, elem_ty, _op_type(ft, yield_reg))};"
                )
                self.emit(
                    f"{indent}{_op_name(item_slot)} = {self._coerce(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))};"
                )
                if body_bid != next_bid:
                    self.emit(f"{indent}{self._mark_goto(f'L_bb{body_bid}')}")
            elif ubl is not None:
                elem_ty = buf_elem_type(ubl.buf_type)
                raw_elem = (
                    f"sp::buf_get_ptr_unchecked(sp_ro_bl_{blk.block_id}, "
                    f"static_cast<std::int64_t>(b_{ubl.iter_slot}.idx++))"
                )
                iter_expr = _box_expr(_op_name(iter_slot), _op_type(ft, iter_slot))
                self.emit(f"{indent}if constexpr (SpNoAlias) {{")
                self.emit(
                    f"{indent}    if (b_{ubl.iter_slot}.idx >= b_{ubl.iter_slot}.len) "
                    f"{self._mark_goto(f'L_bb{exit_bid}')}"
                )
                self.emit(
                    f"{indent}    {_op_name(yield_reg)} = {self._coerce(raw_elem, elem_ty, _op_type(ft, yield_reg))};"
                )
                self.emit(
                    f"{indent}    {_op_name(item_slot)} = {self._coerce(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))};"
                )
                self.emit(f"{indent}}} else {{")
                self.emit(f"{indent}    sp::Value sp_it_tmp;")
                self.emit(f"{indent}    if (!sp::iter_next({iter_expr}, sp_it_tmp)) {self._mark_goto(f'L_bb{exit_bid}')}")
                self.emit(
                    f"{indent}    {_op_name(yield_reg)} = {self._coerce('sp_it_tmp', ValType.ANY, _op_type(ft, yield_reg))};"
                )
                self.emit(
                    f"{indent}    {_op_name(item_slot)} = {self._coerce(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))};"
                )
                self.emit(f"{indent}}}")
                if body_bid != next_bid:
                    self.emit(f"{indent}{self._mark_goto(f'L_bb{body_bid}')}")
            else:
                iter_expr = _box_expr(_op_name(iter_slot), _op_type(ft, iter_slot))
                self.emit(f"{indent}{{ sp::Value sp_it_tmp;")
                self.emit(f"{indent}  if (!sp::iter_next({iter_expr}, sp_it_tmp)) {self._mark_goto(f'L_bb{exit_bid}')}")
                self.emit(
                    f"{indent}  {_op_name(yield_reg)} = {self._coerce('sp_it_tmp', ValType.ANY, _op_type(ft, yield_reg))};"
                )
                self.emit(
                    f"{indent}  {_op_name(item_slot)} = {self._coerce(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))};"
                )
                self.emit(f"{indent}}}")
                if body_bid != next_bid:
                    self.emit(f"{indent}{self._mark_goto(f'L_bb{body_bid}')}")
        elif kind == "return":
            val_op = term.args[0]
            ret_expr = self._coerce(_op_name(val_op), _op_type(ft, val_op), ft.return_type)
            self.emit(f"{indent}return {ret_expr};")
        elif kind == "return_none":
            self.emit(f"{indent}return {self._coerce('sp::Value::nil()', ValType.ANY, ft.return_type)};")
        elif kind == "halt":
            val_op = term.args[0] if term.args else None
            if val_op is None:
                self.emit(f"{indent}return sp::Value::nil();")
            else:
                self.emit(f"{indent}return {_box_expr(_op_name(val_op), _op_type(ft, val_op))};")
        elif kind == "raise":
            exc_op = term.args[0]
            self.emit(f"{indent}sp::raise_value({_box_expr(_op_name(exc_op), _op_type(ft, exc_op))});")

    def _emit_mid_op(
        self,
        fn: MidFunction,
        ft: FunctionTypes,
        blk: BasicBlock,
        op_idx: int,
        mop: MidOp,
        indent: str,
    ) -> None:
        block_id = blk.block_id
        kind = mop.kind
        dst_name = _op_name(mop.dst) if mop.dst is not None else ""
        dst_ty = _op_type(ft, mop.dst) if mop.dst is not None else ValType.ANY
        dst_reg_idx = mop.dst.index if isinstance(mop.dst, Reg) else None

        if kind == "const_int":
            val = mop.args[0]
            if -(1 << 63) <= val <= (1 << 63) - 1:
                self.emit(f"{indent}{dst_name} = {self._coerce(_cpp_i64(val), ValType.INT64, dst_ty)};")
            else:
                self.emit(f'{indent}{dst_name} = sp::make_bigint_from_str("{val}");')
            return

        if kind == "const_none":
            self.emit(f"{indent}{dst_name} = sp::Value::nil();")
            return

        if kind == "const_str":
            self.emit(f"{indent}{dst_name} = sp::make_str({_cpp_str_literal(mop.args[0])});")
            return

        if kind == "move":
            src = mop.args[0]
            src_ty = _op_type(ft, src)
            if src_ty in LIST_VAL_TYPES and dst_ty in LIST_VAL_TYPES:
                if isinstance(src, Reg) and src.index in self._fn_list_owned_regs:
                    self.emit(f"{indent}{dst_name} = std::move({_op_name(src)});")
                else:
                    self.emit(f"{indent}{dst_name} = {_op_name(src)};")
            else:
                self.emit(f"{indent}{dst_name} = {self._coerce(_op_name(src), src_ty, dst_ty)};")
            return

        if kind == "load_local":
            slot = mop.args[0]
            self.emit(f'{indent}if (!l_{slot}_init) sp::throw_error("undefined local slot {slot}");')
            if slot in fn.cellified_locals:
                self.emit(f"{indent}{dst_name} = {self._coerce(f'sp::cell_get(l_{slot})', ValType.ANY, dst_ty)};")
            elif ft.local_types[slot] in LIST_VAL_TYPES:
                self.emit(f"{indent}{dst_name} = &l_{slot};")
            else:
                self.emit(f"{indent}{dst_name} = {self._coerce(f'l_{slot}', ft.local_types[slot], dst_ty)};")
            return

        if kind == "store_local":
            slot, val_op = mop.args
            vexpr = _op_name(val_op)
            vty = _op_type(ft, val_op)
            if slot in fn.cellified_locals:
                self.emit(f"{indent}sp::cell_set(l_{slot}, {_box_expr(vexpr, vty)});")
                self.emit(f"{indent}l_{slot}_init = true;")
            elif ft.local_types[slot] in LIST_VAL_TYPES:
                self.emit(f"{indent}l_{slot} = std::move({vexpr});")
                self.emit(f"{indent}l_{slot}_init = true;")
            else:
                self.emit(f"{indent}l_{slot} = {self._coerce(vexpr, vty, ft.local_types[slot])};")
                self.emit(f"{indent}l_{slot}_init = true;")
            return

        if kind == "cellify":
            slot = mop.args[0]
            self.emit(f"{indent}sp::cellify(l_{slot}, l_{slot}_init);")
            return

        if kind == "load_cell_ref":
            slot = mop.args[0]
            self.emit(f'{indent}if (!l_{slot}_init) sp::throw_error("local slot is not a cell");')
            self.emit(f"{indent}{dst_name} = l_{slot};")
            return

        if kind == "load_deref":
            idx = mop.args[0]
            self.emit(f'{indent}if ({idx}u >= sp_cells.size()) sp::throw_error("undefined closure cell");')
            self.emit(f"{indent}{dst_name} = sp_cells[{idx}];")
            return

        if kind == "load_global":
            gid = mop.args[0]
            gname = self.module.id_to_name.get(gid, str(gid))
            if gid in self.mtypes.const_globals:
                cval = self.mtypes.const_globals[gid]
                if isinstance(cval, bool):
                    self.emit(f"{indent}{dst_name} = {self._coerce('true' if cval else 'false', ValType.BOOL, dst_ty)};")
                elif isinstance(cval, int):
                    if -(1 << 63) <= cval <= (1 << 63) - 1:
                        self.emit(f"{indent}{dst_name} = {self._coerce(_cpp_i64(cval), ValType.INT64, dst_ty)};")
                    else:
                        bigint_expr = f'sp::make_bigint_from_str("{cval}")'
                        self.emit(f"{indent}{dst_name} = {self._coerce(bigint_expr, ValType.ANY, dst_ty)};")
                elif isinstance(cval, float):
                    self.emit(
                        f"{indent}{dst_name} = {self._coerce(_cpp_float_literal(cval), ValType.DOUBLE, dst_ty)};"
                    )
                return
            if (
                self.jit_entry_fid is not None
                and fn.func_id is not None
                and gid not in self._fn_stored_globals
                and gid not in self.module.import_written_globals
            ):
                raise AOTError(
                    f"unsupported non-constant global '{gname}' referenced inside @jit function '{fn.name}'"
                )
            gty = self.mtypes.global_types.get(gid, ValType.ANY)
            self.emit(f'{indent}if (!g_{gid}_init) sp::throw_error(std::string("undefined global ") + {_cpp_str_literal(gname)});')
            self.emit(f"{indent}{dst_name} = {self._coerce(f'g_{gid}', gty, dst_ty)};")
            return

        if kind == "store_global":
            gid, val_op = mop.args
            if self.jit_entry_fid is not None and fn.func_id is not None:
                gname = self.module.id_to_name.get(gid, str(gid))
                raise AOTError(
                    f"unsupported global assignment '{gname}' inside @jit function '{fn.name}'"
                )
            gty = self.mtypes.global_types.get(gid, ValType.ANY)
            self.emit(f"{indent}g_{gid} = {self._coerce(_op_name(val_op), _op_type(ft, val_op), gty)};")
            self.emit(f"{indent}g_{gid}_init = true;")
            return

        if kind == "binop":
            if (block_id, op_idx) in ft.list_repeat_ops:
                val_op, count_op, lty = ft.list_repeat_ops[(block_id, op_idx)]
                elem_c = _buf_cpp_elem_type(lty)
                self.emit(
                    f"{indent}{dst_name} = sp::list_make_fill<{elem_c}>({_op_name(count_op)}, {_op_name(val_op)});"
                )
                return
            self._emit_binop(ft, mop, dst_name, dst_ty, indent)
            return

        if kind == "unary_invert":
            opnd = mop.args[0]
            oty = _op_type(ft, opnd)
            if oty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = {self._coerce(f'sp::invert_i64({_op_name(opnd)})', ValType.INT64, dst_ty)};")
            else:
                self.emit(f"{indent}{dst_name} = {self._coerce(f'sp::unary_invert({_box_expr(_op_name(opnd), oty)})', ValType.ANY, dst_ty)};")
            return

        if kind == "index_get":
            obj, key = mop.args
            oty = _op_type(ft, obj)
            kty = _op_type(ft, key)
            if oty in SEQ_VAL_TYPES and kty == ValType.INT64:
                ety = buf_elem_type(oty)
                seq_ref = self._seq_ref(obj, oty)
                hoist_info = ft.unmut_hoisted_op_ptr.get((block_id, op_idx))
                if hoist_info is not None:
                    h_loop_bid, h_bslot, alias_g, fallback_unchecked = hoist_info
                    fast_expr = f"sp::buf_get_ptr_unchecked(sp_ro_{h_loop_bid}_{h_bslot}, {_op_name(key)})"
                    if alias_g:
                        slow_fn = "sp::buf_get_unchecked" if fallback_unchecked else "sp::buf_get_checked"
                        slow_expr = f"{slow_fn}({seq_ref}, {_op_name(key)})"
                        self.emit(f"{indent}if constexpr (SpNoAlias) {{")
                        self.emit(f"{indent}    {dst_name} = {self._coerce(fast_expr, ety, dst_ty)};")
                        self.emit(f"{indent}}} else {{")
                        self.emit(f"{indent}    {dst_name} = {self._coerce(slow_expr, ety, dst_ty)};")
                        self.emit(f"{indent}}}")
                    else:
                        self.emit(f"{indent}{dst_name} = {self._coerce(fast_expr, ety, dst_ty)};")
                    return
                if (block_id, op_idx) in ft.unmut_bce_ops:
                    fast_expr = f"sp::buf_get_unchecked({seq_ref}, {_op_name(key)})"
                    slow_expr = f"sp::buf_get_checked({seq_ref}, {_op_name(key)})"
                    self.emit(f"{indent}if constexpr (SpNoAlias) {{")
                    self.emit(f"{indent}    {dst_name} = {self._coerce(fast_expr, ety, dst_ty)};")
                    self.emit(f"{indent}}} else {{")
                    self.emit(f"{indent}    {dst_name} = {self._coerce(slow_expr, ety, dst_ty)};")
                    self.emit(f"{indent}}}")
                    return
                elided = (block_id, op_idx) in ft.bce_elided_ops
                fn_nm = "sp::buf_get_unchecked" if elided else "sp::buf_get_checked"
                expr = f"{fn_nm}({seq_ref}, {_op_name(key)})"
                self.emit(f"{indent}{dst_name} = {self._coerce(expr, ety, dst_ty)};")
                return
            expr = f"sp::index_get({_box_expr(_op_name(obj), oty)}, {_box_expr(_op_name(key), kty)})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            if self.target == "pyext" and (oty == ValType.ANY or kty == ValType.ANY):
                self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "index_set":
            obj, key, val = mop.args
            oty = _op_type(ft, obj)
            kty = _op_type(ft, key)
            vty = _op_type(ft, val)
            if oty in SEQ_VAL_TYPES and kty == ValType.INT64:
                elided = (block_id, op_idx) in ft.bce_elided_ops
                fn_nm = "sp::buf_set_unchecked" if elided else "sp::buf_set_checked"
                ety = buf_elem_type(oty)
                vexpr = self._coerce(_op_name(val), vty, ety)
                seq_ref = self._seq_ref(obj, oty)
                self.emit(f"{indent}{fn_nm}({seq_ref}, {_op_name(key)}, {vexpr});")
                return
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            self.emit(
                f"{indent}sp::index_set({_box_expr(_op_name(obj), oty)}, "
                f"{_box_expr(_op_name(key), kty)}, "
                f"{_box_expr(_op_name(val), vty)});"
            )
            self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent)
            return

        if kind == "get_attr":
            obj, nid = mop.args
            aname = self.module.id_to_name.get(nid, str(nid))
            expr = f"sp::get_attr({_box_expr(_op_name(obj), _op_type(ft, obj))}, {_cpp_str_literal(aname)})"
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "store_attr":
            obj, nid, val = mop.args
            aname = self.module.id_to_name.get(nid, str(nid))
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            self.emit(
                f"{indent}sp::store_attr({_box_expr(_op_name(obj), _op_type(ft, obj))}, "
                f"{_cpp_str_literal(aname)}, {_box_expr(_op_name(val), _op_type(ft, val))});"
            )
            return

        if kind == "get_iter":
            iterable = mop.args[0]
            self.emit(f"{indent}{dst_name} = sp::get_iter({_box_expr(_op_name(iterable), _op_type(ft, iterable))});")
            return

        if kind in ("build_list", "build_tuple", "build_set", "concat"):
            elems = [_box_expr(_op_name(a), _op_type(ft, a)) for a in mop.args]
            vec_init = "{" + ", ".join(elems) + "}"
            if kind == "build_list":
                self.emit(f"{indent}{dst_name} = sp::make_list(std::vector<sp::Value>{vec_init});")
            elif kind == "build_tuple":
                self.emit(f"{indent}{dst_name} = sp::make_tuple(std::vector<sp::Value>{vec_init});")
            elif kind == "build_set":
                self.emit(f"{indent}{dst_name} = sp::make_set_from(std::vector<sp::Value>{vec_init});")
            else:
                self.emit(f"{indent}{dst_name} = sp::concat_values(std::vector<sp::Value>{vec_init});")
            return

        if kind == "build_dict":
            self.emit(f"{indent}{dst_name} = sp::make_dict();")
            for k_op, v_op in mop.args:
                self.emit(
                    f"{indent}sp::dict_set_val({dst_name}, "
                    f"{_box_expr(_op_name(k_op), _op_type(ft, k_op))}, "
                    f"{_box_expr(_op_name(v_op), _op_type(ft, v_op))});"
                )
            return

        if kind == "build_slice":
            lo, hi, st = mop.args
            self.emit(
                f"{indent}{dst_name} = sp::build_slice("
                f"{_box_expr(_op_name(lo), _op_type(ft, lo))}, "
                f"{_box_expr(_op_name(hi), _op_type(ft, hi))}, "
                f"{_box_expr(_op_name(st), _op_type(ft, st))});"
            )
            return

        if kind == "unpack_sequence":
            iterable, dsts = mop.args
            self.emit(
                f"{indent}{{ auto sp_unpacked = sp::unpack_sequence("
                f"{_box_expr(_op_name(iterable), _op_type(ft, iterable))}, {len(dsts)}u);"
            )
            for idx, dreg in enumerate(dsts):
                self.emit(
                    f"{indent}  {_op_name(dreg)} = {_coerce_expr(f'sp_unpacked[{idx}]', ValType.ANY, _op_type(ft, dreg))};"
                )
            self.emit(f"{indent}}}")
            return

        if kind == "list_extend":
            target_op, iter_op = mop.args
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            self.emit(
                f"{indent}{dst_name} = sp::list_extend("
                f"{_box_expr(_op_name(target_op), _op_type(ft, target_op))}, "
                f"{_box_expr(_op_name(iter_op), _op_type(ft, iter_op))});"
            )
            return

        if kind in ("dict_merge", "dict_update"):
            target_op, map_op = mop.args
            strict = "true" if kind == "dict_merge" else "false"
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            self.emit(
                f"{indent}{dst_name} = sp::dict_update("
                f"{_box_expr(_op_name(target_op), _op_type(ft, target_op))}, "
                f"{_box_expr(_op_name(map_op), _op_type(ft, map_op))}, {strict});"
            )
            return

        if kind == "call_user":
            callee_fid, cargs = mop.args
            callee_fn = self.module.functions[callee_fid]
            callee_ft = self.mtypes.func_types[callee_fid]
            if len(cargs) != callee_fn.param_count:
                raise AOTError(
                    f"CALL_USER arity mismatch for func_id {callee_fid}: "
                    f"expected {callee_fn.param_count}, got {len(cargs)}"
                )
            args_cpp = [
                self._coerce(_op_name(a), _op_type(ft, a), callee_ft.param_types[idx])
                for idx, a in enumerate(cargs)
            ]
            if callee_ft.needs_alias_guard:
                # Bind each evaluated/coerced argument once before checking bufs_may_alias()
                # so coercions (e.g. sp::unbox_buf_owned / sp::as_int_array_rc) never run twice.
                self.emit(f"{indent}{{")
                inner = f"{indent}    "
                forwarded_args: list[str] = []
                for idx, arg_expr in enumerate(args_cpp):
                    pty = callee_ft.param_types[idx]
                    self.emit(f"{inner}{self._ty(pty)} sp_ca_{idx} = {arg_expr};")
                    if pty in (ValType.INT64, ValType.DOUBLE, ValType.BOOL):
                        forwarded_args.append(f"sp_ca_{idx}")
                    else:
                        forwarded_args.append(f"std::move(sp_ca_{idx})")
                if callee_fn.uses_closure_cells:
                    forwarded_args.append("std::vector<sp::Value>{}")
                alias_checks = [
                    f"sp::bufs_may_alias(sp_ca_{u_idx}, sp_ca_{m_idx})"
                    for u_idx, m_idx in callee_ft.alias_guard_pairs
                ]
                cond = " || ".join(alias_checks)
                call_fast = f"sp_fn_{callee_fid}<true>({', '.join(forwarded_args)})"
                call_slow = f"sp_fn_{callee_fid}<false>({', '.join(forwarded_args)})"
                self.emit(f"{inner}if (!({cond})) [[likely]] {{")
                self.emit(f"{inner}    {dst_name} = {self._coerce(call_fast, callee_ft.return_type, dst_ty)};")
                self.emit(f"{inner}}} else {{")
                self.emit(f"{inner}    {dst_name} = {self._coerce(call_slow, callee_ft.return_type, dst_ty)};")
                self.emit(f"{inner}}}")
                self.emit(f"{indent}}}")
            else:
                if callee_fn.uses_closure_cells:
                    args_cpp.append("std::vector<sp::Value>{}")
                call_expr = f"sp_fn_{callee_fid}({', '.join(args_cpp)})"
                self.emit(f"{indent}{dst_name} = {self._coerce(call_expr, callee_ft.return_type, dst_ty)};")
            # Refresh live pyext BufSpan locals/slots/regs in case the helper resized an aliased typed container.
            self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "call_builtin":
            bid_val, cargs = mop.args
            # Direct fast paths for hot scalar builtins & typed buffers/unboxed lists!
            if bid_val == int(BuiltinID.LEN) and len(cargs) == 1:
                aty = _op_type(ft, cargs[0])
                if aty in SEQ_VAL_TYPES:
                    seq_ref = self._seq_ref(cargs[0], aty)
                    expr = f"sp::buf_len({seq_ref})"
                    self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
                    return
            if bid_val == int(BuiltinID.ABS) and len(cargs) == 1:
                aty = _op_type(ft, cargs[0])
                aname = _op_name(cargs[0])
                if aty == ValType.DOUBLE:
                    self.emit(f"{indent}{dst_name} = {self._coerce(f'std::fabs({aname})', ValType.DOUBLE, dst_ty)};")
                    return
                if aty == ValType.INT64 and self.int_mode in ("checked-i64", "fast-i64"):
                    if self.fast_i64:
                        expr = f"sp::abs_fast({aname})"
                    elif self.jit_checked:
                        expr = f"sp::abs_jit_checked({aname})"
                    else:
                        expr = f"({aname} < 0 ? sp::sub_checked(0, {aname}) : {aname})"
                    self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
                    return
            if bid_val == int(BuiltinID.MATH_SQRT) and len(cargs) == 1 and self.target == "standalone":
                aname = _op_name(cargs[0])
                aty = _op_type(ft, cargs[0])
                if aty in (ValType.INT64, ValType.DOUBLE):
                    self.emit(f"{indent}{dst_name} = {self._coerce(f'sp::sqrt_checked(static_cast<double>({aname}))', ValType.DOUBLE, dst_ty)};")
                    return
            if self.jit_checked and bid_val in (
                int(BuiltinID.PRINT),
                int(BuiltinID.INPUT),
                int(BuiltinID.OPEN),
                int(BuiltinID.SETATTR),
                int(BuiltinID.SYS_EXIT),
            ):
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            expr = f"sp::call_builtin({bid_val}, std::vector<sp::Value>{{{', '.join(boxed)}}})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            if self.target == "pyext" and any(_op_type(ft, a) == ValType.ANY for a in cargs):
                self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "call_builtin_kw":
            bid_val, cargs, kw_pairs = mop.args
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            kws = [
                f"{{{_cpp_str_literal(k)}, {_box_expr(_op_name(v), _op_type(ft, v))}}}"
                for k, v in kw_pairs
            ]
            expr = (
                f"sp::call_builtin({bid_val}, std::vector<sp::Value>{{{', '.join(boxed)}}}, "
                f"std::vector<std::pair<std::string, sp::Value>>{{{', '.join(kws)}}})"
            )
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "call_builtin_ex":
            bid_val, pos_op, kw_op = mop.args
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            expr = (
                f"sp::call_builtin_ex({bid_val}, "
                f"{_box_expr(_op_name(pos_op), _op_type(ft, pos_op))}, "
                f"{_box_expr(_op_name(kw_op), _op_type(ft, kw_op))})"
            )
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "call_method":
            recv_op, nid, cargs = mop.args
            if (block_id, op_idx) in ft.intrinsic_calls:
                self._emit_intrinsic_call(
                    ft, ft.intrinsic_calls[(block_id, op_idx)], cargs, dst_name, dst_ty, indent
                )
                return
            mname = self.module.id_to_name.get(nid, str(nid))
            recv_ty = _op_type(ft, recv_op)
            # Direct native `.append()` / `.pop()` / `.clear()` for unboxed local lists (both targets)
            # and standalone owned `IntArray`/`FloatArray`/`ByteBuffer` (with `export_count` guard).
            if recv_ty in LIST_VAL_TYPES or (self.target == "standalone" and recv_ty in BUF_VAL_TYPES):
                seq_ref = self._seq_ref(recv_op, recv_ty)
                ety = buf_elem_type(recv_ty)
                if mname == "append" and len(cargs) == 1:
                    aty0 = _op_type(ft, cargs[0])
                    if recv_ty in LIST_VAL_TYPES or (
                        (ety == ValType.INT64 and aty0 in (ValType.INT64, ValType.BOOL))
                        or (ety == ValType.DOUBLE and aty0 in (ValType.DOUBLE, ValType.INT64, ValType.BOOL))
                    ):
                        val_expr = self._coerce(_op_name(cargs[0]), aty0, ety)
                        self.emit(f"{indent}sp::buf_append({seq_ref}, {val_expr});")
                        if dst_name:
                            self.emit(f"{indent}{dst_name} = {self._coerce('sp::Value::nil()', ValType.ANY, dst_ty)};")
                        return
                if mname == "pop" and len(cargs) == 0:
                    expr = f"sp::buf_pop({seq_ref})"
                    self.emit(f"{indent}{dst_name} = {self._coerce(expr, ety, dst_ty)};")
                    return
                if mname == "clear" and len(cargs) == 0:
                    self.emit(f"{indent}sp::buf_clear({seq_ref});")
                    if dst_name:
                        self.emit(f"{indent}{dst_name} = {self._coerce('sp::Value::nil()', ValType.ANY, dst_ty)};")
                    return
            recv_expr = _box_expr(_op_name(recv_op), recv_ty)
            if self.target == "pyext":
                if self.jit_checked and recv_ty == ValType.ANY:
                    self.emit(f"{indent}sp::note_buf_mutation(true);")
                elif recv_ty in BUF_VAL_TYPES and mname in (_RESIZING_BUF_METHODS | {"sort", "fill"}):
                    self.emit(f"{indent}sp::note_buf_mutation({_op_name(recv_op)}.caller_owned);")
                for a in cargs:
                    if _op_type(ft, a) in BUF_VAL_TYPES:
                        a_slot = ft.reg_from_local.get(a.index) if isinstance(a, Reg) else None
                        if a_slot is not None and a_slot in fn.deep_unmut_locals:
                            continue
                        self.emit(f"{indent}sp::note_buf_mutation({_op_name(a)}.caller_owned);")
                m_lit = _cpp_str_literal(mname)
                m_idx = self._method_name_ids[mname]
                if len(cargs) == 1:
                    a0 = _box_expr(_op_name(cargs[0]), _op_type(ft, cargs[0]))
                    self.emit(f"{indent}{{ PyObject* sp_mn = sp::intern_slot(sp_mnames[{m_idx}], {m_lit});")
                    expr = f"sp::call_method1_interned({recv_expr}, sp_mn, {a0})"
                    self.emit(f"{indent}  {dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
                    self.emit(f"{indent}}}")
                else:
                    boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
                    self.emit(f"{indent}{{ PyObject* sp_mn = sp::intern_slot(sp_mnames[{m_idx}], {m_lit});")
                    expr = f"sp::call_method_interned({recv_expr}, sp_mn, std::vector<sp::Value>{{{', '.join(boxed)}}})"
                    self.emit(f"{indent}  {dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
                    self.emit(f"{indent}}}")
                # Refresh all live typed-buffer locals/slots/regs after any resizing or dynamic method call.
                if mname in _RESIZING_BUF_METHODS or recv_ty == ValType.ANY:
                    self._emit_refresh_live_buf_spans(
                        fn,
                        ft,
                        blk,
                        op_idx,
                        indent,
                        exclude_reg=dst_reg_idx,
                        from_typed_buf_resize=(recv_ty in BUF_VAL_TYPES and mname in _RESIZING_BUF_METHODS),
                    )
                return
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            expr = (
                f"sp::call_method({recv_expr}, "
                f"{_cpp_str_literal(mname)}, std::vector<sp::Value>{{{', '.join(boxed)}}})"
            )
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "call_obj":
            callee_op, cargs = mop.args
            if (block_id, op_idx) in ft.intrinsic_calls:
                self._emit_intrinsic_call(
                    ft, ft.intrinsic_calls[(block_id, op_idx)], cargs, dst_name, dst_ty, indent
                )
                return
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            expr = (
                f"sp::call_obj({_box_expr(_op_name(callee_op), _op_type(ft, callee_op))}, "
                f"std::vector<sp::Value>{{{', '.join(boxed)}}})"
            )
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            if self.target == "pyext":
                for a in cargs:
                    if _op_type(ft, a) in BUF_VAL_TYPES:
                        self.emit(f"{indent}sp::note_buf_mutation({_op_name(a)}.caller_owned);")
                self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "call_obj_kw":
            callee_op, cargs, kw_pairs = mop.args
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            kws = [
                f"{{{_cpp_str_literal(k)}, {_box_expr(_op_name(v), _op_type(ft, v))}}}"
                for k, v in kw_pairs
            ]
            expr = (
                f"sp::call_obj({_box_expr(_op_name(callee_op), _op_type(ft, callee_op))}, "
                f"std::vector<sp::Value>{{{', '.join(boxed)}}}, "
                f"std::vector<std::pair<std::string, sp::Value>>{{{', '.join(kws)}}})"
            )
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            if self.target == "pyext":
                for a in cargs:
                    if _op_type(ft, a) in BUF_VAL_TYPES:
                        self.emit(f"{indent}sp::note_buf_mutation({_op_name(a)}.caller_owned);")
                for _k, v in kw_pairs:
                    if _op_type(ft, v) in BUF_VAL_TYPES:
                        self.emit(f"{indent}sp::note_buf_mutation({_op_name(v)}.caller_owned);")
                self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "call_obj_ex":
            callee_op, pos_op, kw_op = mop.args
            if self.jit_checked:
                self.emit(f"{indent}sp::note_buf_mutation(true);")
            expr = (
                f"sp::call_obj_ex({_box_expr(_op_name(callee_op), _op_type(ft, callee_op))}, "
                f"{_box_expr(_op_name(pos_op), _op_type(ft, pos_op))}, "
                f"{_box_expr(_op_name(kw_op), _op_type(ft, kw_op))})"
            )
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            self._emit_refresh_live_buf_spans(fn, ft, blk, op_idx, indent, exclude_reg=dst_reg_idx)
            return

        if kind == "make_closure_legacy":
            target_fid, cells, arity = mop.args
            c_exprs = [_box_expr(_op_name(c), _op_type(ft, c)) for c in cells]
            self.emit(
                f"{indent}{dst_name} = sp::make_closure_legacy(&sp_tramp_{target_fid}, "
                f"std::vector<sp::Value>{{{', '.join(c_exprs)}}}, {arity}u);"
            )
            return

        if kind == "make_closure":
            (
                target_fid,
                cells,
                param_names,
                pos_defaults,
                kw_defaults,
                npos,
                nposonly,
                vararg_name,
                kwarg_name,
            ) = mop.args
            c_exprs = [_box_expr(_op_name(c), _op_type(ft, c)) for c in cells]
            p_exprs = [_cpp_str_literal(p) for p in param_names]
            def_pairs: list[str] = []
            for idx, d_op in enumerate(pos_defaults):
                pname = param_names[npos - len(pos_defaults) + idx]
                def_pairs.append(f"{{{_cpp_str_literal(pname)}, {_box_expr(_op_name(d_op), _op_type(ft, d_op))}}}")
            for dname, d_op in kw_defaults:
                def_pairs.append(f"{{{_cpp_str_literal(dname)}, {_box_expr(_op_name(d_op), _op_type(ft, d_op))}}}")
            v_flag = "true" if vararg_name is not None else "false"
            v_str = _cpp_str_literal(vararg_name) if vararg_name is not None else 'std::string()'
            k_flag = "true" if kwarg_name is not None else "false"
            k_str = _cpp_str_literal(kwarg_name) if kwarg_name is not None else 'std::string()'
            self.emit(
                f"{indent}{dst_name} = sp::make_closure(&sp_tramp_{target_fid}, "
                f"std::vector<sp::Value>{{{', '.join(c_exprs)}}}, "
                f"std::vector<std::string>{{{', '.join(p_exprs)}}}, "
                f"std::vector<std::pair<std::string, sp::Value>>{{{', '.join(def_pairs)}}}, "
                f"{npos}u, {nposonly}u, {v_flag}, {v_str}, {k_flag}, {k_str});"
            )
            return

        if kind == "import_module":
            mod_id = mop.args[0]
            if self.target == "standalone":
                if mod_id == int(ModuleID.STD):
                    self.emit(f'{indent}{dst_name} = sp::make_module("spacelang.std");')
                elif mod_id == int(ModuleID.RANDOM):
                    self.emit(f'{indent}{dst_name} = sp::make_module("random");')
                    if "random" in self.module.program.names:
                        rgid = self.module.program.names["random"]
                        if rgid in self.module.used_globals:
                            self.emit(f"{indent}if (!g_{rgid}_init) {{ g_{rgid} = {dst_name}; g_{rgid}_init = true; }}")
                elif mod_id == int(ModuleID.SYS):
                    self.emit(f'{indent}{dst_name} = sp::make_module("sys");')
                    if "sys" in self.module.program.names:
                        sgid = self.module.program.names["sys"]
                        if sgid in self.module.used_globals:
                            self.emit(f"{indent}if (!g_{sgid}_init) {{ g_{sgid} = {dst_name}; g_{sgid}_init = true; }}")
                else:
                    self.emit(f'{indent}{dst_name} = sp::make_module("math");')
                    if "math" in self.module.program.names:
                        mgid = self.module.program.names["math"]
                        if mgid in self.module.used_globals:
                            self.emit(f"{indent}if (!g_{mgid}_init) {{ g_{mgid} = {dst_name}; g_{mgid}_init = true; }}")
            else:
                self.emit(f"{indent}{{ sp::PyRef sp_imp_g(sp_export_globals());")
                self.emit(f"{indent}  if (!sp_imp_g.ptr) sp::throw_current_py_error();")
                self.emit(f"{indent}  {dst_name} = sp::import_module({mod_id}, sp_imp_g.ptr);")
                self.emit(f"{indent}  sp_sync_globals_from_dict(sp_imp_g.ptr);")
                self.emit(f"{indent}}}")
            return

        raise AOTError(f"unhandled MidOp kind {kind!r} in C++ codegen")

    def _emit_intrinsic_call(
        self,
        ft: FunctionTypes,
        cname: str,
        cargs: tuple[Operand, ...],
        dst_name: str,
        dst_ty: ValType,
        indent: str,
    ) -> None:
        fast_flag = "true" if self.fast_i64 else "false"
        jit_chk_flag = "true" if self.jit_checked else "false"
        arg_names = [_op_name(a) for a in cargs]
        arg_tys = [_op_type(ft, a) for a in cargs]

        if cname == "hints.likely":
            cond = _truthy_expr(arg_names[0], arg_tys[0])
            self.emit(f"{indent}{dst_name} = {self._coerce(f'SP_LIKELY({cond})', ValType.BOOL, dst_ty)};")
            return
        if cname == "hints.unlikely":
            cond = _truthy_expr(arg_names[0], arg_tys[0])
            self.emit(f"{indent}{dst_name} = {self._coerce(f'SP_UNLIKELY({cond})', ValType.BOOL, dst_ty)};")
            return
        if cname == "hints.unroll":
            boxed = [_box_expr(n, t) for n, t in zip(arg_names, arg_tys)]
            expr = f"sp::call_builtin({int(BuiltinID.RANGE)}, std::vector<sp::Value>{{{', '.join(boxed)}}})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            return

        if cname.startswith("math."):
            mfn = cname.split(".", 1)[1]
            if arg_tys[0] in (ValType.DOUBLE, ValType.INT64, ValType.BOOL):
                x_dbl = self._coerce(arg_names[0], arg_tys[0], ValType.DOUBLE)
                if mfn in ("sqrt", "sin", "cos", "tan", "fabs", "exp", "log"):
                    expr = f"sp::jit_math_{mfn}({x_dbl})"
                    self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.DOUBLE, dst_ty)};")
                    return
                if mfn in ("floor", "ceil") and self.int_mode in ("checked-i64", "fast-i64"):
                    expr = f"sp::jit_math_{mfn}_i64({x_dbl}, {jit_chk_flag})"
                    self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
                    return
            math_bid = {
                "sqrt": BuiltinID.MATH_SQRT,
                "sin": BuiltinID.MATH_SIN,
                "cos": BuiltinID.MATH_COS,
                "tan": BuiltinID.MATH_TAN,
                "fabs": BuiltinID.MATH_FABS,
                "exp": BuiltinID.MATH_EXP,
                "log": BuiltinID.MATH_LOG,
                "floor": BuiltinID.MATH_FLOOR,
                "ceil": BuiltinID.MATH_CEIL,
            }[mfn]
            boxed = [_box_expr(n, t) for n, t in zip(arg_names, arg_tys)]
            expr = f"sp::call_builtin({int(math_bid)}, std::vector<sp::Value>{{{', '.join(boxed)}}})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            return

        short = cname.split(".", 1)[1]
        if short in ("IntArray", "FloatArray", "ByteBuffer"):
            ctor_ty_map = {
                "IntArray": ValType.INT_BUF,
                "FloatArray": ValType.FLOAT_BUF,
                "ByteBuffer": ValType.BYTE_BUF,
            }
            buf_ty = ctor_ty_map[short]
            if dst_ty == buf_ty:
                ety = buf_elem_type(buf_ty)
                if self.target == "standalone":
                    fn_prefix = {
                        "IntArray": "sp::make_int_array_rc",
                        "FloatArray": "sp::make_float_array_rc",
                        "ByteBuffer": "sp::make_byte_buffer_rc",
                    }[short]
                    if len(cargs) == 0:
                        self.emit(f"{indent}{dst_name} = {fn_prefix}_empty();")
                        return
                    if len(cargs) == 1 and arg_tys[0] == ValType.INT64:
                        self.emit(f"{indent}{dst_name} = {fn_prefix}_fill({arg_names[0]});")
                        return
                    if len(cargs) == 2 and arg_tys[0] == ValType.INT64 and (
                        (ety == ValType.INT64 and arg_tys[1] in (ValType.INT64, ValType.BOOL))
                        or (ety == ValType.DOUBLE and arg_tys[1] in (ValType.DOUBLE, ValType.INT64, ValType.BOOL))
                    ):
                        f_expr = self._coerce(arg_names[1], arg_tys[1], ety)
                        self.emit(f"{indent}{dst_name} = {fn_prefix}_fill({arg_names[0]}, {f_expr});")
                        return
                    boxed = [_box_expr(n, t) for n, t in zip(arg_names, arg_tys)]
                    self.emit(f"{indent}{dst_name} = {fn_prefix}_any(std::vector<sp::Value>{{{', '.join(boxed)}}});")
                    return
                elem_c = _buf_cpp_elem_type(buf_ty)
                if len(cargs) == 0:
                    self.emit(f"{indent}{dst_name} = sp::make_owned_buf_empty<{elem_c}>(g_std_capi);")
                    return
                if len(cargs) == 1 and arg_tys[0] == ValType.INT64:
                    self.emit(f"{indent}{dst_name} = sp::make_owned_buf_n<{elem_c}>(g_std_capi, {arg_names[0]});")
                    return
                if len(cargs) == 2 and arg_tys[0] == ValType.INT64 and (
                    (ety == ValType.INT64 and arg_tys[1] in (ValType.INT64, ValType.BOOL))
                    or (ety == ValType.DOUBLE and arg_tys[1] in (ValType.DOUBLE, ValType.INT64, ValType.BOOL))
                ):
                    f_expr = self._coerce(arg_names[1], arg_tys[1], ety)
                    self.emit(
                        f"{indent}{dst_name} = sp::make_owned_buf_fill<{elem_c}>(g_std_capi, {arg_names[0]}, {f_expr});"
                    )
                    return
                boxed = [_box_expr(n, t) for n, t in zip(arg_names, arg_tys)]
                self.emit(
                    f"{indent}{dst_name} = sp::make_owned_buf_any<{elem_c}>(g_std_capi, std::vector<sp::Value>{{{', '.join(boxed)}}});"
                )
                return
            boxed = [_box_expr(n, t) for n, t in zip(arg_names, arg_tys)]
            expr = f'sp::call_std_py("{short}", std::vector<sp::Value>{{{", ".join(boxed)}}})'
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            return
        if short in ("popcount", "clz", "ctz", "isqrt") and arg_tys[0] == ValType.INT64:
            expr = f"sp::jit_{short}_i64({arg_names[0]})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
            return
        if short == "is_prime" and arg_tys[0] == ValType.INT64:
            expr = f"sp::jit_is_prime_i64({arg_names[0]})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.BOOL, dst_ty)};")
            return
        if short in ("rotl64", "rotr64") and arg_tys[0] == ValType.INT64 and arg_tys[1] == ValType.INT64:
            expr = f"sp::jit_{short}({arg_names[0]}, {arg_names[1]})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            return
        if short == "gcd" and arg_tys[0] == ValType.INT64 and arg_tys[1] == ValType.INT64:
            expr = f"sp::jit_gcd_i64({arg_names[0]}, {arg_names[1]}, {jit_chk_flag})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
            return
        if short == "powmod" and all(t == ValType.INT64 for t in arg_tys):
            expr = f"sp::jit_powmod_i64({arg_names[0]}, {arg_names[1]}, {arg_names[2]})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
            return
        if short == "sum" and arg_tys[0] in BUF_VAL_TYPES:
            ety = buf_elem_type(arg_tys[0])
            expr = f"sp::jit_sum_buf({arg_names[0]}, {fast_flag}, {jit_chk_flag})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ety, dst_ty)};")
            return
        if short == "dot" and arg_tys[0] == arg_tys[1] and arg_tys[0] in (ValType.INT_BUF, ValType.FLOAT_BUF):
            ety = buf_elem_type(arg_tys[0])
            expr = f"sp::jit_dot_buf({arg_names[0]}, {arg_names[1]}, {fast_flag}, {jit_chk_flag})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ety, dst_ty)};")
            return
        if short in ("min", "max") and arg_tys[0] in BUF_VAL_TYPES:
            ety = buf_elem_type(arg_tys[0])
            expr = f"sp::jit_{short}_buf({arg_names[0]})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ety, dst_ty)};")
            return
        if short in ("argmin", "argmax") and arg_tys[0] in BUF_VAL_TYPES:
            expr = f"sp::jit_{short}_buf({arg_names[0]})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
            return
        if short == "sort" and arg_tys[0] in BUF_VAL_TYPES:
            expr = f"sp::jit_sort_buf({arg_names[0]})"
            self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
            return
        if short == "lower_bound" and arg_tys[0] in BUF_VAL_TYPES:
            ety = buf_elem_type(arg_tys[0])
            if (ety == ValType.INT64 and arg_tys[1] in (ValType.INT64, ValType.BOOL)) or (
                ety == ValType.DOUBLE and arg_tys[1] in (ValType.DOUBLE, ValType.INT64, ValType.BOOL)
            ):
                t_expr = self._coerce(arg_names[1], arg_tys[1], ety)
                expr = f"sp::jit_lower_bound_buf({arg_names[0]}, {t_expr})"
                self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.INT64, dst_ty)};")
                return
        if short == "fill" and arg_tys[0] in BUF_VAL_TYPES:
            ety = buf_elem_type(arg_tys[0])
            if (ety == ValType.INT64 and arg_tys[1] in (ValType.INT64, ValType.BOOL)) or (
                ety == ValType.DOUBLE and arg_tys[1] in (ValType.DOUBLE, ValType.INT64, ValType.BOOL)
            ):
                v_expr = self._coerce(arg_names[1], arg_tys[1], ety)
                expr = f"sp::jit_fill_buf({arg_names[0]}, {v_expr})"
                self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")
                return

        # Dynamic fallback to `spacelang.std.<short>(...)` for ANY-typed operands.
        if self.jit_checked and short in ("sort", "fill"):
            self.emit(f"{indent}sp::note_buf_mutation(true);")
        boxed = [_box_expr(n, t) for n, t in zip(arg_names, arg_tys)]
        expr = f'sp::call_std_py("{short}", std::vector<sp::Value>{{{", ".join(boxed)}}})'
        self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")

    def _emit_binop(
        self,
        ft: FunctionTypes,
        mop: MidOp,
        dst_name: str,
        dst_ty: ValType,
        indent: str,
    ) -> None:
        bop, lhs, rhs = mop.args
        eff_bop = int(INPLACE_TO_BINOP.get(int(bop), int(bop)))
        lt = _op_type(ft, lhs)
        rt = _op_type(ft, rhs)
        ln = _op_name(lhs)
        rn = _op_name(rhs)
        fast_flag = "true" if self.fast_i64 else "false"

        if lt == ValType.INT64 and rt == ValType.INT64:
            if eff_bop == int(BinOp.ADD) and dst_ty == ValType.INT64:
                fn_nm = "sp::add_fast" if self.fast_i64 else ("sp::add_jit_checked" if self.jit_checked else "sp::add_checked")
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if eff_bop == int(BinOp.SUB) and dst_ty == ValType.INT64:
                fn_nm = "sp::sub_fast" if self.fast_i64 else ("sp::sub_jit_checked" if self.jit_checked else "sp::sub_checked")
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if eff_bop == int(BinOp.MUL) and dst_ty == ValType.INT64:
                fn_nm = "sp::mul_fast" if self.fast_i64 else ("sp::mul_jit_checked" if self.jit_checked else "sp::mul_checked")
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if eff_bop == int(BinOp.FLOORDIV) and dst_ty == ValType.INT64:
                fn_nm = "sp::floordiv_jit_checked" if self.jit_checked else "sp::floordiv_i64"
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if eff_bop == int(BinOp.MOD) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = sp::mod_i64({ln}, {rn});")
                return
            if eff_bop == int(BinOp.TRUEDIV) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = sp::truediv_i64({ln}, {rn});")
                return
            if eff_bop == int(BinOp.LSHIFT) and dst_ty == ValType.INT64:
                fn_nm = "sp::lshift_jit_checked" if self.jit_checked else "sp::lshift_checked"
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if eff_bop == int(BinOp.RSHIFT) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = sp::rshift_i64({ln}, {rn});")
                return
            if eff_bop == int(BinOp.POW) and dst_ty == ValType.INT64 and (self.jit_checked or (self.target == "pyext" and self.fast_i64)):
                fn_nm = "sp::pow_i64_fast" if self.fast_i64 else "sp::pow_i64_jit_checked"
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if eff_bop == int(BinOp.BITAND) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = ({ln} & {rn});")
                return
            if eff_bop == int(BinOp.BITOR) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = ({ln} | {rn});")
                return
            if eff_bop == int(BinOp.BITXOR) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = ({ln} ^ {rn});")
                return
            cmp_map = {
                int(BinOp.EQ): "==",
                int(BinOp.NE): "!=",
                int(BinOp.LT): "<",
                int(BinOp.LE): "<=",
                int(BinOp.GT): ">",
                int(BinOp.GE): ">=",
                int(BinOp.IS): "==",
                int(BinOp.IS_NOT): "!=",
            }
            if eff_bop in cmp_map:
                self.emit(f"{indent}{dst_name} = {self._coerce(f'({ln} {cmp_map[eff_bop]} {rn})', ValType.BOOL, dst_ty)};")
                return

        if lt == ValType.DOUBLE and rt == ValType.DOUBLE:
            if eff_bop == int(BinOp.ADD) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = ({ln} + {rn});")
                return
            if eff_bop == int(BinOp.SUB) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = ({ln} - {rn});")
                return
            if eff_bop == int(BinOp.MUL) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = ({ln} * {rn});")
                return
            if eff_bop == int(BinOp.TRUEDIV) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = sp::truediv_f64({ln}, {rn});")
                return
            cmp_map = {
                int(BinOp.EQ): "==",
                int(BinOp.NE): "!=",
                int(BinOp.LT): "<",
                int(BinOp.LE): "<=",
                int(BinOp.GT): ">",
                int(BinOp.GE): ">=",
            }
            if eff_bop in cmp_map:
                self.emit(f"{indent}{dst_name} = {self._coerce(f'({ln} {cmp_map[eff_bop]} {rn})', ValType.BOOL, dst_ty)};")
                return

        if (lt == ValType.DOUBLE and rt == ValType.INT64) or (lt == ValType.INT64 and rt == ValType.DOUBLE):
            if dst_ty == ValType.DOUBLE:
                dl = f"static_cast<double>({ln})" if lt == ValType.INT64 else ln
                dr = f"static_cast<double>({rn})" if rt == ValType.INT64 else rn
                if eff_bop == int(BinOp.ADD):
                    self.emit(f"{indent}{dst_name} = ({dl} + {dr});")
                    return
                if eff_bop == int(BinOp.SUB):
                    self.emit(f"{indent}{dst_name} = ({dl} - {dr});")
                    return
                if eff_bop == int(BinOp.MUL):
                    self.emit(f"{indent}{dst_name} = ({dl} * {dr});")
                    return
                if eff_bop == int(BinOp.TRUEDIV):
                    self.emit(f"{indent}{dst_name} = sp::truediv_f64({dl}, {dr});")
                    return
            if self.target == "pyext":
                # Exact IEEE-754 double vs int64_t comparisons (zero boxing!).
                if lt == ValType.DOUBLE:
                    fi_map = {
                        int(BinOp.EQ): "sp::eq_f64_i64",
                        int(BinOp.NE): "sp::ne_f64_i64",
                        int(BinOp.LT): "sp::lt_f64_i64",
                        int(BinOp.LE): "sp::le_f64_i64",
                        int(BinOp.GT): "sp::gt_f64_i64",
                        int(BinOp.GE): "sp::ge_f64_i64",
                    }
                    if eff_bop in fi_map:
                        self.emit(f"{indent}{dst_name} = {self._coerce(f'{fi_map[eff_bop]}({ln}, {rn})', ValType.BOOL, dst_ty)};")
                        return
                else:
                    if_map = {
                        int(BinOp.EQ): "sp::eq_f64_i64",
                        int(BinOp.NE): "sp::ne_f64_i64",
                        int(BinOp.LT): "sp::gt_f64_i64",
                        int(BinOp.LE): "sp::ge_f64_i64",
                        int(BinOp.GT): "sp::lt_f64_i64",
                        int(BinOp.GE): "sp::le_f64_i64",
                    }
                    if eff_bop in if_map:
                        self.emit(f"{indent}{dst_name} = {self._coerce(f'{if_map[eff_bop]}({rn}, {ln})', ValType.BOOL, dst_ty)};")
                        return

        expr = f"sp::binop({bop}, {_box_expr(ln, lt)}, {_box_expr(rn, rt)}, {fast_flag})"
        self.emit(f"{indent}{dst_name} = {self._coerce(expr, ValType.ANY, dst_ty)};")

    def _emit_standalone_main(self) -> None:
        argv_gid = self.module.program.names.get("__argv__")
        file_gid = self.module.program.names.get("__file__")
        has_argv = argv_gid is not None and argv_gid in self.module.used_globals
        has_file = file_gid is not None and file_gid in self.module.used_globals

        self.emit("int main(int argc, char** argv) {")
        self.emit("    (void)argc;")
        self.emit("    (void)argv;")
        self.emit("    struct StandaloneGuard {")
        self.emit("        ~StandaloneGuard() noexcept {")
        self.emit("            sp_reset_globals();")
        self.emit("            sp::break_all_cycles();")
        self.emit("        }")
        self.emit("    } sp_runtime_guard;")
        self.emit("    try {")
        if has_argv:
            self.emit("        {")
            self.emit("            std::vector<sp::Value> sp_argv_items;")
            self.emit("            sp_argv_items.reserve(static_cast<std::size_t>(argc > 0 ? argc : 0));")
            self.emit("            for (int sp_ai = 0; sp_ai < argc; ++sp_ai) {")
            self.emit('                sp_argv_items.push_back(sp::make_str(argv[sp_ai] != nullptr ? argv[sp_ai] : ""));')
            self.emit("            }")
            self.emit(f"            g_{argv_gid} = sp::make_list(std::move(sp_argv_items));")
            self.emit(f"            g_{argv_gid}_init = true;")
            self.emit("        }")
        if has_file:
            self.emit(
                f'        g_{file_gid} = sp::make_str((argc > 0 && argv[0] != nullptr) ? argv[0] : "");'
            )
            self.emit(f"        g_{file_gid}_init = true;")
        self.emit("        (void)sp_main_entry();")
        self.emit("        return 0;")
        self.emit("    } catch (const sp::ExitSignal& sig) {")
        self.emit("        return sig.code;")
        self.emit("    } catch (const std::exception& exc) {")
        self.emit('        std::fprintf(stderr, "SpaceLang AOT runtime error: %s\\n", exc.what());')
        self.emit("        return 1;")
        self.emit("    }")
        self.emit("}")

    def _emit_pyext_module(self) -> None:
        mod = self.module_name
        self.emit("static PyObject* py_sp_run(PyObject* self, PyObject* args) {")
        self.emit("    (void)self;")
        self.emit("    PyObject* init_globals = nullptr;")
        self.emit("    if (!PyArg_ParseTuple(args, \"|O\", &init_globals)) return nullptr;")
        self.emit("    static bool sp_running = false;")
        self.emit("    if (sp_running) {")
        self.emit('        PyErr_SetString(PyExc_RuntimeError, "re-entrant invocation of AOT module run() is unsupported");')
        self.emit("        return nullptr;")
        self.emit("    }")
        self.emit("    struct SpRunGuard { bool& f; SpRunGuard(bool& b) : f(b) { f = true; } ~SpRunGuard() { f = false; } } sp_run_guard(sp_running);")
        self.emit("    sp::TlsOverrideSaveRestore sp_tls_guard;")
        self.emit("    try {")
        self.emit("        sp_reset_globals();")
        self.emit("        if (init_globals != nullptr && init_globals != Py_None) {")
        self.emit("            if (!PyDict_Check(init_globals)) {")
        self.emit('                PyErr_SetString(PyExc_TypeError, "init_globals must be a dict or None");')
        self.emit("                return nullptr;")
        self.emit("            }")
        self.emit("            sp_sync_globals_from_dict(init_globals);")
        self.emit("        }")
        self.emit("        sp::Value ret = sp_main_entry();")
        self.emit("        sp::PyException ov_exc; bool ov_base = false;")
        self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) {")
        self.emit("            ov_exc.restore();")
        self.emit("            return nullptr;")
        self.emit("        }")
        self.emit("        sp::PyRef gdict(sp_export_globals());")
        self.emit("        if (!gdict.ptr) return nullptr;")
        self.emit("        sp::PyRef rval(ret.to_python_new_ref());")
        self.emit("        if (!rval.ptr) return nullptr;")
        self.emit("        sp::PyRef out(PyTuple_New(2));")
        self.emit("        if (!out.ptr) return nullptr;")
        self.emit("        PyTuple_SET_ITEM(out.ptr, 0, rval.release());")
        self.emit("        PyTuple_SET_ITEM(out.ptr, 1, gdict.release());")
        self.emit("        return out.release();")
        self.emit("    } catch (const sp::Int64OverflowFallback&) {")
        self.emit("        sp::tls_jit_overflow_unwinding() = false;")
        self.emit('        PyErr_SetString(PyExc_OverflowError, "int64 overflow in AOT run()");')
        self.emit("        return nullptr;")
        self.emit("    } catch (const sp::PyBaseException& exc) {")
        self.emit("        sp::PyException ov_exc; bool ov_base = false;")
        self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) ov_exc.restore();")
        self.emit("        else exc.restore();")
        self.emit("        return nullptr;")
        self.emit("    } catch (const sp::PyException& exc) {")
        self.emit("        sp::PyException ov_exc; bool ov_base = false;")
        self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) ov_exc.restore();")
        self.emit("        else exc.restore();")
        self.emit("        return nullptr;")
        self.emit("    } catch (const std::exception& exc) {")
        self.emit("        PyErr_SetString(PyExc_RuntimeError, exc.what());")
        self.emit("        return nullptr;")
        self.emit("    } catch (...) {")
        self.emit("        sp::tls_jit_overflow_unwinding() = false;")
        self.emit('        PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in AOT run()");')
        self.emit("        return nullptr;")
        self.emit("    }")
        self.emit("}")
        self.emit("")

        # Expose direct callables for every top-level user function by func_id (`call_fn(func_id, *args)`).
        self.emit("static PyObject* py_sp_call_fn(PyObject* self, PyObject* args) {")
        self.emit("    (void)self;")
        self.emit("    const Py_ssize_t total = PyTuple_GET_SIZE(args);")
        self.emit('    if (total < 1) { PyErr_SetString(PyExc_TypeError, "call_fn requires func_id"); return nullptr; }')
        self.emit("    const long long fid = PyLong_AsLongLong(PyTuple_GET_ITEM(args, 0));")
        self.emit("    if (PyErr_Occurred()) return nullptr;")
        self.emit("    sp::TlsOverrideSaveRestore sp_tls_guard;")
        self.emit("    try {")
        self.emit("        std::vector<sp::Value> call_args;")
        self.emit("        call_args.reserve(static_cast<std::size_t>(total - 1));")
        self.emit("        for (Py_ssize_t i = 1; i < total; ++i) {")
        self.emit("            call_args.push_back(sp::Value::from_borrowed(PyTuple_GET_ITEM(args, i)));")
        self.emit("        }")
        self.emit("        std::vector<sp::Value> empty_cells;")
        self.emit("        sp::Value res;")
        self.emit("        switch (fid) {")
        for fid in sorted(self.module.functions):
            self.emit(f"            case {fid}: res = sp_tramp_{fid}(call_args, empty_cells); break;")
        self.emit('            default: PyErr_SetString(PyExc_ValueError, "unknown func_id"); return nullptr;')
        self.emit("        }")
        self.emit("        sp::PyException ov_exc; bool ov_base = false;")
        self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) {")
        self.emit("            ov_exc.restore();")
        self.emit("            return nullptr;")
        self.emit("        }")
        self.emit("        return res.to_python_new_ref();")
        self.emit("    } catch (const sp::Int64OverflowFallback&) {")
        self.emit("        sp::tls_jit_overflow_unwinding() = false;")
        self.emit('        PyErr_SetString(PyExc_OverflowError, "int64 overflow in AOT call_fn()");')
        self.emit("        return nullptr;")
        self.emit("    } catch (const sp::PyBaseException& exc) {")
        self.emit("        sp::PyException ov_exc; bool ov_base = false;")
        self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) ov_exc.restore();")
        self.emit("        else exc.restore();")
        self.emit("        return nullptr;")
        self.emit("    } catch (const sp::PyException& exc) {")
        self.emit("        sp::PyException ov_exc; bool ov_base = false;")
        self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) ov_exc.restore();")
        self.emit("        else exc.restore();")
        self.emit("        return nullptr;")
        self.emit("    } catch (const std::exception& exc) {")
        self.emit("        PyErr_SetString(PyExc_RuntimeError, exc.what());")
        self.emit("        return nullptr;")
        self.emit("    } catch (...) {")
        self.emit("        sp::tls_jit_overflow_unwinding() = false;")
        self.emit('        PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in AOT call_fn()");')
        self.emit("        return nullptr;")
        self.emit("    }")
        self.emit("}")
        self.emit("")

        if self.jit_entry_fid is not None:
            entry_fn = self.module.functions[self.jit_entry_fid]
            entry_ft = self.mtypes.func_types[self.jit_entry_fid]
            self.emit("static PyObject* py_sp_jit_call(PyObject* self, PyObject* const* args, Py_ssize_t nargs) {")
            self.emit("    (void)self;")
            if entry_fn.param_count == 0:
                self.emit("    (void)args;")
            self.emit(f"    if (nargs != {entry_fn.param_count}) [[unlikely]] {{")
            self.emit(
                f'        PyErr_Format(PyExc_TypeError, "{entry_fn.name}() takes exactly {entry_fn.param_count} arguments (%zd given)", nargs);'
            )
            self.emit("        return nullptr;")
            self.emit("    }")
            jit_call_args: list[str] = []
            for p_idx in range(entry_fn.param_count):
                pty = entry_ft.param_types[p_idx]
                if pty == ValType.INT64:
                    self.emit(f"    int sp_ov_{p_idx} = 0;")
                    self.emit(f"    const long long sp_raw_{p_idx} = PyLong_AsLongLongAndOverflow(args[{p_idx}], &sp_ov_{p_idx});")
                    self.emit(f"    if (sp_ov_{p_idx} != 0) [[unlikely]] {{")
                    if self.jit_checked:
                        self.emit("        Py_INCREF(g_overflow_sentinel);")
                        self.emit("        return g_overflow_sentinel;")
                    else:
                        self.emit('        PyErr_SetString(PyExc_OverflowError, "Python int too large to convert to C int64");')
                        self.emit("        return nullptr;")
                    self.emit("    }")
                    self.emit(f"    if (sp_raw_{p_idx} == -1 && PyErr_Occurred()) [[unlikely]] return nullptr;")
                    self.emit(f"    const std::int64_t jp_{p_idx} = static_cast<std::int64_t>(sp_raw_{p_idx});")
                    jit_call_args.append(f"jp_{p_idx}")
                elif pty == ValType.DOUBLE:
                    self.emit(f"    const double jp_{p_idx} = PyFloat_AsDouble(args[{p_idx}]);")
                    self.emit(f"    if (jp_{p_idx} == -1.0 && PyErr_Occurred()) [[unlikely]] return nullptr;")
                    jit_call_args.append(f"jp_{p_idx}")
                elif pty == ValType.BOOL:
                    self.emit(f"    const int sp_b_{p_idx} = PyObject_IsTrue(args[{p_idx}]);")
                    self.emit(f"    if (sp_b_{p_idx} < 0) [[unlikely]] return nullptr;")
                    self.emit(f"    const bool jp_{p_idx} = (sp_b_{p_idx} != 0);")
                    jit_call_args.append(f"jp_{p_idx}")
                elif pty in BUF_VAL_TYPES:
                    elem_c = _buf_cpp_elem_type(pty)
                    self.emit(f"    sp::PyBufGuard<{elem_c}> jg_{p_idx};")
                    self.emit(f"    if (!jg_{p_idx}.acquire(g_std_capi, args[{p_idx}])) [[unlikely]] return nullptr;")
                    jit_call_args.append(f"jg_{p_idx}.span")
                else:
                    self.emit(f"    sp::Value jp_{p_idx} = sp::Value::from_borrowed(args[{p_idx}]);")
                    jit_call_args.append(f"jp_{p_idx}")
            if entry_fn.uses_closure_cells:
                self.emit("    const std::vector<sp::Value> sp_empty_cells;")
                jit_call_args.append("sp_empty_cells")
            self.emit("    sp::TlsOverrideSaveRestore sp_tls_guard;")
            if not entry_ft.readonly_pure:
                self.emit("    sp::JitMutationGuard sp_mut_guard;")
            self.emit("    try {")
            ret_t = entry_ft.return_type
            if entry_ft.needs_alias_guard:
                alias_checks = [
                    f"sp::bufs_may_alias(jg_{u_idx}.span, jg_{m_idx}.span)"
                    for u_idx, m_idx in entry_ft.alias_guard_pairs
                ]
                self.emit(f"        const bool sp_no_alias = !({' || '.join(alias_checks)});")
                self.emit(f"        {self._ty(ret_t)} jres;")
                self.emit("        if (sp_no_alias) [[likely]] {")
                self.emit(f"            jres = sp_fn_{self.jit_entry_fid}<true>({', '.join(jit_call_args)});")
                self.emit("        } else {")
                self.emit(f"            jres = sp_fn_{self.jit_entry_fid}<false>({', '.join(jit_call_args)});")
                self.emit("        }")
            else:
                self.emit(f"        {self._ty(ret_t)} jres = sp_fn_{self.jit_entry_fid}({', '.join(jit_call_args)});")
            self.emit("        sp::PyException ov_exc; bool ov_base = false;")
            self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) [[unlikely]] {")
            self.emit("            ov_exc.restore();")
            self.emit("            return nullptr;")
            self.emit("        }")
            if ret_t == ValType.INT64:
                self.emit("        return PyLong_FromLongLong(jres);")
            elif ret_t == ValType.DOUBLE:
                self.emit("        return PyFloat_FromDouble(jres);")
            elif ret_t == ValType.BOOL:
                self.emit("        PyObject* out = jres ? Py_True : Py_False;")
                self.emit("        Py_INCREF(out);")
                self.emit("        return out;")
            elif ret_t in BUF_VAL_TYPES:
                self.emit("        return jres.release_or_incref();")
            else:
                self.emit("        return jres.to_python_new_ref();")
            self.emit("    } catch (const sp::Int64OverflowFallback&) {")
            self.emit("        sp::tls_jit_overflow_unwinding() = false;")
            if not entry_ft.readonly_pure:
                self.emit("        if (sp::jit_caller_mutated()) [[unlikely]] {")
                self.emit(
                    '            PyErr_SetString(PyExc_OverflowError, '
                    '"int64 overflow after side effect or in-place mutation in @spacelang.jit '
                    '(use int_mode=\'checked\' or \'fast-i64\')");'
                )
                self.emit("            return nullptr;")
                self.emit("        }")
            self.emit("        Py_INCREF(g_overflow_sentinel);")
            self.emit("        return g_overflow_sentinel;")
            self.emit("    } catch (const sp::PyBaseException& exc) {")
            self.emit("        sp::PyException ov_exc; bool ov_base = false;")
            self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) ov_exc.restore();")
            self.emit("        else exc.restore();")
            self.emit("        return nullptr;")
            self.emit("    } catch (const sp::PyException& exc) {")
            self.emit("        sp::PyException ov_exc; bool ov_base = false;")
            self.emit("        if (sp::consume_finally_override(ov_exc, ov_base)) ov_exc.restore();")
            self.emit("        else exc.restore();")
            self.emit("        return nullptr;")
            self.emit("    } catch (const std::exception& exc) {")
            self.emit("        PyErr_SetString(PyExc_RuntimeError, exc.what());")
            self.emit("        return nullptr;")
            self.emit("    } catch (...) {")
            self.emit("        sp::tls_jit_overflow_unwinding() = false;")
            self.emit('        PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in @spacelang.jit");')
            self.emit("        return nullptr;")
            self.emit("    }")
            self.emit("}")
            self.emit("")

        self.emit(f"static PyMethodDef sp_methods_{mod}[] = {{")
        self.emit('    {"run", py_sp_run, METH_VARARGS, "Execute the compiled SpaceLang program and return (result, globals)."},')
        self.emit('    {"call_fn", py_sp_call_fn, METH_VARARGS, "Invoke a compiled SpaceLang function by func_id."},')
        if self.jit_entry_fid is not None:
            self.emit(
                '    {"jit_call", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(py_sp_jit_call)), '
                'METH_FASTCALL, "Invoke the @spacelang.jit specialized function directly."},'
            )
        self.emit("    {nullptr, nullptr, 0, nullptr}")
        self.emit("};")
        self.emit("")
        self.emit(f"static void sp_free_{mod}(void*) {{")
        self.emit("    if (Py_IsInitialized()) {")
        self.emit("        sp_reset_globals();")
        self.emit("        sp_clear_mnames();")
        self.emit("        sp::clear_runtime_caches();")
        if self.jit_entry_fid is not None:
            self.emit("        Py_CLEAR(g_overflow_sentinel);")
        self.emit("    }")
        self.emit("}")
        self.emit("")
        self.emit(f"static struct PyModuleDef sp_module_{mod} = {{")
        self.emit("    PyModuleDef_HEAD_INIT,")
        self.emit(f'    "{mod}",')
        self.emit('    "SpaceLang AOT compiled CPython extension.",')
        self.emit("    -1,")
        self.emit(f"    sp_methods_{mod},")
        self.emit(f"    nullptr, nullptr, nullptr, sp_free_{mod}")
        self.emit("};")
        self.emit("")
        self.emit(f"PyMODINIT_FUNC PyInit_{mod}(void) {{")
        self.emit("    g_std_capi = sp_import_std_capi();")
        self.emit("    if (g_std_capi == nullptr && PyErr_Occurred()) return nullptr;")
        self.emit(f"    PyObject* m = PyModule_Create(&sp_module_{mod});")
        self.emit("    if (!m) return nullptr;")
        if self.jit_entry_fid is not None:
            self.emit("    g_overflow_sentinel = PyObject_CallNoArgs(reinterpret_cast<PyObject*>(&PyBaseObject_Type));")
            self.emit("    if (!g_overflow_sentinel) { Py_DECREF(m); return nullptr; }")
            self.emit("    Py_INCREF(g_overflow_sentinel);")
            self.emit('    if (PyModule_AddObject(m, "_OVERFLOW_FALLBACK", g_overflow_sentinel) < 0) {')
            self.emit("        Py_DECREF(g_overflow_sentinel);")
            self.emit("        Py_CLEAR(g_overflow_sentinel);")
            self.emit("        Py_DECREF(m);")
            self.emit("        return nullptr;")
            self.emit("    }")
        self.emit("    return m;")
        self.emit("}")


def emit_cpp_from_mid(
    module: MidModule,
    *,
    target: str = "standalone",
    int_mode: str = "checked",
    module_name: str = "spacelang_aot_mod",
    jit_entry_fid: int | None = None,
    param_type_seeds: dict[int, list[ValType]] | None = None,
    intrinsic_globals: dict[str, str] | None = None,
    const_globals: dict[str, int | float | bool] | None = None,
    bounds_check: bool = True,
) -> CodegenResult:
    """Infer types and emit C++ source code for a `MidModule`."""
    safe_mod_name = sanitize_module_name(module_name)
    mtypes = infer_module_types(
        module,
        target=target,
        int_mode=int_mode,
        param_type_seeds=param_type_seeds,
        intrinsic_globals=intrinsic_globals,
        const_globals=const_globals,
        bounds_check=bounds_check,
    )
    emitter = _CppEmitter(
        module,
        mtypes,
        target=target,
        int_mode=int_mode,
        module_name=safe_mod_name,
        jit_entry_fid=jit_entry_fid,
    )
    cpp = emitter.generate()
    return CodegenResult(
        cpp_source=cpp,
        module_types=mtypes,
        target=target,
        int_mode=int_mode,
        module_name=safe_mod_name,
    )
