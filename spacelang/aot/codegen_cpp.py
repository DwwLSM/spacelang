"""C++17/20/23 AOT code generator for SpaceLang Mid-IR (standalone & pyext)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..ir import BinOp, BuiltinID, ModuleID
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
from .types import FunctionTypes, ModuleTypes, ValType, infer_module_types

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


def _cpp_type(ty: ValType) -> str:
    if ty == ValType.INT64:
        return "std::int64_t"
    if ty == ValType.DOUBLE:
        return "double"
    if ty == ValType.BOOL:
        return "bool"
    return "sp::Value"


def _cpp_default(ty: ValType) -> str:
    if ty == ValType.INT64:
        return "0"
    if ty == ValType.DOUBLE:
        return "0.0"
    if ty == ValType.BOOL:
        return "false"
    return "{}"


def _cpp_i64(val: int) -> str:
    if val == -(1 << 63):
        return "(-9223372036854775807LL - 1LL)"
    return f"static_cast<std::int64_t>({val}LL)"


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
    return expr


def _coerce_expr(expr: str, src_ty: ValType, dst_ty: ValType) -> str:
    if src_ty == dst_ty:
        return expr
    if dst_ty == ValType.ANY:
        return _box_expr(expr, src_ty)
    if src_ty == ValType.ANY:
        if dst_ty == ValType.INT64:
            return f"sp::as_i64({expr})"
        if dst_ty == ValType.DOUBLE:
            return f"sp::as_f64({expr})"
        if dst_ty == ValType.BOOL:
            return f"sp::truthy({expr})"
    if src_ty == ValType.INT64 and dst_ty == ValType.DOUBLE:
        return f"static_cast<double>({expr})"
    if src_ty == ValType.BOOL and dst_ty == ValType.INT64:
        return f"static_cast<std::int64_t>({expr} ? 1 : 0)"
    if src_ty == ValType.BOOL and dst_ty == ValType.DOUBLE:
        return f"({expr} ? 1.0 : 0.0)"
    if dst_ty == ValType.BOOL:
        return f"sp::truthy({expr})"
    return _coerce_expr(_box_expr(expr, src_ty), ValType.ANY, dst_ty)


def _truthy_expr(expr: str, ty: ValType) -> str:
    if ty == ValType.BOOL:
        return expr
    if ty == ValType.INT64:
        return f"({expr} != 0)"
    if ty == ValType.DOUBLE:
        return f"({expr} != 0.0)"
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
    ) -> None:
        self.module = module
        self.mtypes = mtypes
        self.target = target
        self.int_mode = int_mode
        self.fast_i64 = int_mode == "fast-i64"
        self.module_name = sanitize_module_name(module_name)
        self.lines: list[str] = []
        self._method_name_ids: dict[str, int] = {}
        self._used_labels: set[str] = set()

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
                if mod_id not in (int(ModuleID.MATH), int(ModuleID.STD)):
                    raise AOTError(
                        f"IMPORT of module id {mod_id} is not supported in --target=standalone; use --target=pyext"
                    )
            for bid in sorted(self.module.used_builtins):
                if bid not in _STANDALONE_ALLOWED_BUILTINS:
                    raise AOTError(
                        f"builtin id {bid} is not supported in --target=standalone; use --target=pyext"
                    )
            # Check no bigint constants exceed int64 in standalone.
            for fn in [self.module.main_func, *self.module.functions.values()]:
                for blk in fn.blocks:
                    for mop in blk.ops:
                        if mop.kind == "const_int":
                            val = mop.args[0]
                            if val < -(1 << 63) or val > (1 << 63) - 1:
                                raise AOTError(
                                    "integer constant exceeds 64-bit range in --target=standalone; use --target=pyext"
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
            self.emit(self._fn_signature(fn, ft) + ";")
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
        sorted_gids = sorted(self.module.used_globals)
        for gid in sorted_gids:
            gty = self.mtypes.global_types.get(gid, ValType.ANY)
            self.emit(f"static {_cpp_type(gty)} g_{gid} = {_cpp_default(gty)};")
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
                    f"          g_{gid} = {_coerce_expr('sp::Value::from_borrowed(item)', ValType.ANY, gty)};"
                )
                self.emit(f"          g_{gid}_init = true;")
                self.emit("      }")
                self.emit("    }")
            self.emit("}")
        if sorted_gids or self.target == "pyext":
            self.emit("")

    def _fn_signature(self, fn: MidFunction, ft: FunctionTypes) -> str:
        if fn.func_id is None:
            return "static sp::Value sp_main_entry()"
        params: list[str] = []
        for idx in range(fn.param_count):
            params.append(f"{_cpp_type(ft.param_types[idx])} p_{idx}")
        if fn.uses_closure_cells:
            params.append("const std::vector<sp::Value>& sp_cells")
        ret_t = _cpp_type(ft.return_type)
        return f"static {ret_t} sp_fn_{fn.func_id}({', '.join(params)})"

    def _emit_trampoline(self, fn: MidFunction, ft: FunctionTypes) -> None:
        fid = fn.func_id
        assert fid is not None
        self.emit(
            f"static sp::Value sp_tramp_{fid}(const std::vector<sp::Value>& args, "
            f"const std::vector<sp::Value>& cells) {{"
        )
        self.emit("    (void)args;")
        self.emit("    (void)cells;")
        self.emit(f"    if (args.size() != {fn.param_count}u) {{")
        self.emit(f'        sp::throw_error("expected {fn.param_count} arguments");')
        self.emit("    }")
        call_args: list[str] = []
        for idx in range(fn.param_count):
            call_args.append(_coerce_expr(f"args[{idx}]", ValType.ANY, ft.param_types[idx]))
        if fn.uses_closure_cells:
            call_args.append("cells")
        call_expr = f"sp_fn_{fid}({', '.join(call_args)})"
        self.emit(f"    return {_box_expr(call_expr, ft.return_type)};")
        self.emit("}")
        self.emit("")

    def _emit_function(self, fn: MidFunction, ft: FunctionTypes) -> None:
        start_line_idx = len(self.lines)
        self._used_labels = set()
        self.emit(self._fn_signature(fn, ft) + " {")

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

        # Collect unboxed range loops in this function.
        unboxed_by_init: dict[int, RangeLoopInfo] = {}
        unboxed_by_loop: dict[int, RangeLoopInfo] = {}
        range_slots_used: set[int] = set()
        for rl in fn.range_loops:
            if rl.loop_block_id in ft.unboxed_range_loops:
                unboxed_by_init[rl.init_block_id] = rl
                unboxed_by_loop[rl.loop_block_id] = rl
                range_slots_used.add(rl.iter_slot)

        # Declare locals at top of function (no goto ever crosses initialization).
        for idx in range(fn.num_locals):
            lty = ft.local_types[idx]
            if idx < fn.param_count:
                init_val = _coerce_expr(f"p_{idx}", ft.param_types[idx], lty)
                self.emit(f"    {_cpp_type(lty)} l_{idx} = {init_val};")
                self.emit(f"    bool l_{idx}_init = true;")
                self.emit(f"    (void)l_{idx}; (void)l_{idx}_init;")
            else:
                self.emit(f"    {_cpp_type(lty)} l_{idx} = {_cpp_default(lty)};")
                self.emit(f"    bool l_{idx}_init = false;")
                self.emit(f"    (void)l_{idx}; (void)l_{idx}_init;")

        if fn.uses_closure_cells:
            self.emit("    (void)sp_cells;")

        # Declare virtual registers.
        for idx in range(fn.num_regs):
            rty = ft.reg_types[idx]
            self.emit(f"    {_cpp_type(rty)} v{idx} = {_cpp_default(rty)}; (void)v{idx};")

        # Declare stack-boundary slots.
        for idx in range(fn.num_slots):
            sty = ft.slot_types[idx]
            self.emit(f"    {_cpp_type(sty)} s{idx} = {_cpp_default(sty)}; (void)s{idx};")

        # Declare native RangeState variables for unboxed range loops.
        for rslot in sorted(range_slots_used):
            self.emit(f"    sp::RangeState r_{rslot}{{}}; (void)r_{rslot};")

        if fn.try_regions:
            self._emit_structured_try_function_body(
                fn, ft, jumped_blocks, unboxed_by_init, unboxed_by_loop
            )
        else:
            # Emit reachable blocks in order.
            for pos, blk in enumerate(reachable_blocks):
                next_bid = reachable_blocks[pos + 1].block_id if pos + 1 < len(reachable_blocks) else -1
                if blk.block_id in jumped_blocks:
                    self.emit(f"L_bb{blk.block_id}:")
                self._emit_block_body(
                    fn, ft, blk, next_bid, unboxed_by_init, unboxed_by_loop, indent="    "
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
                    self._emit_ops_list(fn, ft, blk, unboxed_by_init, indent)
                    emit_try_region(region_by_try_bid[bid], indent)
                    continue
                if blk.terminator.kind == "end_try":
                    self._emit_ops_list(fn, ft, blk, unboxed_by_init, indent)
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
                    fn, ft, blk, next_bid, unboxed_by_init, unboxed_by_loop, indent=indent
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
        indent: str,
    ) -> None:
        rl_init = unboxed_by_init.get(blk.block_id)
        skip_indices: set[int] = set()
        if rl_init is not None:
            skip_indices = {
                rl_init.init_op_index,
                rl_init.get_iter_op_index,
                rl_init.get_iter_op_index + 1,
            }

        for op_idx, mop in enumerate(blk.ops):
            if op_idx in skip_indices:
                if op_idx == rl_init.init_op_index:
                    arg_exprs = [_op_name(a) for a in rl_init.arg_operands]
                    self.emit(
                        f"{indent}r_{rl_init.iter_slot} = sp::make_range_state({', '.join(arg_exprs)});"
                    )
                continue
            self._emit_mid_op(fn, ft, mop, indent)

    def _emit_block_body(
        self,
        fn: MidFunction,
        ft: FunctionTypes,
        blk: BasicBlock,
        next_bid: int,
        unboxed_by_init: dict[int, RangeLoopInfo],
        unboxed_by_loop: dict[int, RangeLoopInfo],
        *,
        indent: str,
    ) -> None:
        self._emit_ops_list(fn, ft, blk, unboxed_by_init, indent)
        term = blk.terminator
        kind = term.kind
        if kind == "jump":
            target_bid = term.args[0]
            if target_bid != next_bid:
                self.emit(f"{indent}{self._mark_goto(f'L_bb{target_bid}')}")
        elif kind == "branch":
            cond_op, true_bid, false_bid = term.args
            cond_expr = _truthy_expr(_op_name(cond_op), _op_type(ft, cond_op))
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
            if rl is not None:
                self.emit(
                    f"{indent}if (!sp::range_next(r_{rl.iter_slot}, {_op_name(yield_reg)})) "
                    f"{self._mark_goto(f'L_bb{exit_bid}')}"
                )
                assign = _coerce_expr(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))
                self.emit(f"{indent}{_op_name(item_slot)} = {assign};")
                if body_bid != next_bid:
                    self.emit(f"{indent}{self._mark_goto(f'L_bb{body_bid}')}")
            else:
                iter_expr = _box_expr(_op_name(iter_slot), _op_type(ft, iter_slot))
                self.emit(f"{indent}{{ sp::Value sp_it_tmp;")
                self.emit(f"{indent}  if (!sp::iter_next({iter_expr}, sp_it_tmp)) {self._mark_goto(f'L_bb{exit_bid}')}")
                self.emit(
                    f"{indent}  {_op_name(yield_reg)} = {_coerce_expr('sp_it_tmp', ValType.ANY, _op_type(ft, yield_reg))};"
                )
                self.emit(
                    f"{indent}  {_op_name(item_slot)} = {_coerce_expr(_op_name(yield_reg), _op_type(ft, yield_reg), _op_type(ft, item_slot))};"
                )
                self.emit(f"{indent}}}")
                if body_bid != next_bid:
                    self.emit(f"{indent}{self._mark_goto(f'L_bb{body_bid}')}")
        elif kind == "return":
            val_op = term.args[0]
            ret_expr = _coerce_expr(_op_name(val_op), _op_type(ft, val_op), ft.return_type)
            self.emit(f"{indent}return {ret_expr};")
        elif kind == "return_none":
            self.emit(f"{indent}return {_coerce_expr('sp::Value::nil()', ValType.ANY, ft.return_type)};")
        elif kind == "halt":
            val_op = term.args[0] if term.args else None
            if val_op is None:
                self.emit(f"{indent}return sp::Value::nil();")
            else:
                self.emit(f"{indent}return {_box_expr(_op_name(val_op), _op_type(ft, val_op))};")
        elif kind == "raise":
            exc_op = term.args[0]
            self.emit(f"{indent}sp::raise_value({_box_expr(_op_name(exc_op), _op_type(ft, exc_op))});")

    def _emit_mid_op(self, fn: MidFunction, ft: FunctionTypes, mop: MidOp, indent: str) -> None:
        kind = mop.kind
        dst_name = _op_name(mop.dst) if mop.dst is not None else ""
        dst_ty = _op_type(ft, mop.dst) if mop.dst is not None else ValType.ANY

        if kind == "const_int":
            val = mop.args[0]
            if -(1 << 63) <= val <= (1 << 63) - 1:
                self.emit(f"{indent}{dst_name} = {_coerce_expr(_cpp_i64(val), ValType.INT64, dst_ty)};")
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
            self.emit(f"{indent}{dst_name} = {_coerce_expr(_op_name(src), _op_type(ft, src), dst_ty)};")
            return

        if kind == "load_local":
            slot = mop.args[0]
            self.emit(f'{indent}if (!l_{slot}_init) sp::throw_error("undefined local slot {slot}");')
            if slot in fn.cellified_locals:
                self.emit(f"{indent}{dst_name} = {_coerce_expr(f'sp::cell_get(l_{slot})', ValType.ANY, dst_ty)};")
            else:
                self.emit(f"{indent}{dst_name} = {_coerce_expr(f'l_{slot}', ft.local_types[slot], dst_ty)};")
            return

        if kind == "store_local":
            slot, val_op = mop.args
            vexpr = _op_name(val_op)
            vty = _op_type(ft, val_op)
            if slot in fn.cellified_locals:
                self.emit(f"{indent}sp::cell_set(l_{slot}, {_box_expr(vexpr, vty)});")
                self.emit(f"{indent}l_{slot}_init = true;")
            else:
                self.emit(f"{indent}l_{slot} = {_coerce_expr(vexpr, vty, ft.local_types[slot])};")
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
            gty = self.mtypes.global_types.get(gid, ValType.ANY)
            self.emit(f'{indent}if (!g_{gid}_init) sp::throw_error(std::string("undefined global ") + {_cpp_str_literal(gname)});')
            self.emit(f"{indent}{dst_name} = {_coerce_expr(f'g_{gid}', gty, dst_ty)};")
            return

        if kind == "store_global":
            gid, val_op = mop.args
            gty = self.mtypes.global_types.get(gid, ValType.ANY)
            self.emit(f"{indent}g_{gid} = {_coerce_expr(_op_name(val_op), _op_type(ft, val_op), gty)};")
            self.emit(f"{indent}g_{gid}_init = true;")
            return

        if kind == "binop":
            self._emit_binop(ft, mop, dst_name, dst_ty, indent)
            return

        if kind == "unary_invert":
            opnd = mop.args[0]
            oty = _op_type(ft, opnd)
            if oty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = {_coerce_expr(f'sp::invert_i64({_op_name(opnd)})', ValType.INT64, dst_ty)};")
            else:
                self.emit(f"{indent}{dst_name} = {_coerce_expr(f'sp::unary_invert({_box_expr(_op_name(opnd), oty)})', ValType.ANY, dst_ty)};")
            return

        if kind == "index_get":
            obj, key = mop.args
            expr = f"sp::index_get({_box_expr(_op_name(obj), _op_type(ft, obj))}, {_box_expr(_op_name(key), _op_type(ft, key))})"
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "index_set":
            obj, key, val = mop.args
            self.emit(
                f"{indent}sp::index_set({_box_expr(_op_name(obj), _op_type(ft, obj))}, "
                f"{_box_expr(_op_name(key), _op_type(ft, key))}, "
                f"{_box_expr(_op_name(val), _op_type(ft, val))});"
            )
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
            self.emit(
                f"{indent}{dst_name} = sp::list_extend("
                f"{_box_expr(_op_name(target_op), _op_type(ft, target_op))}, "
                f"{_box_expr(_op_name(iter_op), _op_type(ft, iter_op))});"
            )
            return

        if kind in ("dict_merge", "dict_update"):
            target_op, map_op = mop.args
            strict = "true" if kind == "dict_merge" else "false"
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
                _coerce_expr(_op_name(a), _op_type(ft, a), callee_ft.param_types[idx])
                for idx, a in enumerate(cargs)
            ]
            if callee_fn.uses_closure_cells:
                args_cpp.append("std::vector<sp::Value>{}")
            call_expr = f"sp_fn_{callee_fid}({', '.join(args_cpp)})"
            self.emit(f"{indent}{dst_name} = {_coerce_expr(call_expr, callee_ft.return_type, dst_ty)};")
            return

        if kind == "call_builtin":
            bid_val, cargs = mop.args
            # Direct fast paths for hot scalar builtins!
            if bid_val == int(BuiltinID.ABS) and len(cargs) == 1:
                aty = _op_type(ft, cargs[0])
                aname = _op_name(cargs[0])
                if aty == ValType.DOUBLE:
                    self.emit(f"{indent}{dst_name} = {_coerce_expr(f'std::fabs({aname})', ValType.DOUBLE, dst_ty)};")
                    return
                if aty == ValType.INT64 and (self.target == "standalone" or self.fast_i64):
                    if self.fast_i64:
                        expr = f"sp::abs_fast({aname})"
                    else:
                        expr = f"sp::sub_checked(0, {aname})"
                        self.emit(f"{indent}{dst_name} = {_coerce_expr(f'({aname} < 0 ? {expr} : {aname})', ValType.INT64, dst_ty)};")
                        return
                    self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.INT64, dst_ty)};")
                    return
            if bid_val == int(BuiltinID.MATH_SQRT) and len(cargs) == 1 and self.target == "standalone":
                aname = _op_name(cargs[0])
                aty = _op_type(ft, cargs[0])
                if aty in (ValType.INT64, ValType.DOUBLE):
                    self.emit(f"{indent}{dst_name} = {_coerce_expr(f'sp::sqrt_checked(static_cast<double>({aname}))', ValType.DOUBLE, dst_ty)};")
                    return
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            expr = f"sp::call_builtin({bid_val}, std::vector<sp::Value>{{{', '.join(boxed)}}})"
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "call_builtin_kw":
            bid_val, cargs, kw_pairs = mop.args
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            kws = [
                f"{{{_cpp_str_literal(k)}, {_box_expr(_op_name(v), _op_type(ft, v))}}}"
                for k, v in kw_pairs
            ]
            expr = (
                f"sp::call_builtin({bid_val}, std::vector<sp::Value>{{{', '.join(boxed)}}}, "
                f"std::vector<std::pair<std::string, sp::Value>>{{{', '.join(kws)}}})"
            )
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "call_builtin_ex":
            bid_val, pos_op, kw_op = mop.args
            expr = (
                f"sp::call_builtin_ex({bid_val}, "
                f"{_box_expr(_op_name(pos_op), _op_type(ft, pos_op))}, "
                f"{_box_expr(_op_name(kw_op), _op_type(ft, kw_op))})"
            )
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "call_method":
            recv_op, nid, cargs = mop.args
            mname = self.module.id_to_name.get(nid, str(nid))
            recv_expr = _box_expr(_op_name(recv_op), _op_type(ft, recv_op))
            if self.target == "pyext":
                m_lit = _cpp_str_literal(mname)
                m_idx = self._method_name_ids[mname]
                if len(cargs) == 1:
                    a0 = _box_expr(_op_name(cargs[0]), _op_type(ft, cargs[0]))
                    self.emit(f"{indent}{{ PyObject* sp_mn = sp::intern_slot(sp_mnames[{m_idx}], {m_lit});")
                    expr = f"sp::call_method1_interned({recv_expr}, sp_mn, {a0})"
                    self.emit(f"{indent}  {dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
                    self.emit(f"{indent}}}")
                    return
                boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
                self.emit(f"{indent}{{ PyObject* sp_mn = sp::intern_slot(sp_mnames[{m_idx}], {m_lit});")
                expr = f"sp::call_method_interned({recv_expr}, sp_mn, std::vector<sp::Value>{{{', '.join(boxed)}}})"
                self.emit(f"{indent}  {dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
                self.emit(f"{indent}}}")
                return
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            expr = (
                f"sp::call_method({recv_expr}, "
                f"{_cpp_str_literal(mname)}, std::vector<sp::Value>{{{', '.join(boxed)}}})"
            )
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "call_obj":
            callee_op, cargs = mop.args
            boxed = [_box_expr(_op_name(a), _op_type(ft, a)) for a in cargs]
            expr = (
                f"sp::call_obj({_box_expr(_op_name(callee_op), _op_type(ft, callee_op))}, "
                f"std::vector<sp::Value>{{{', '.join(boxed)}}})"
            )
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "call_obj_kw":
            callee_op, cargs, kw_pairs = mop.args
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
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
            return

        if kind == "call_obj_ex":
            callee_op, pos_op, kw_op = mop.args
            expr = (
                f"sp::call_obj_ex({_box_expr(_op_name(callee_op), _op_type(ft, callee_op))}, "
                f"{_box_expr(_op_name(pos_op), _op_type(ft, pos_op))}, "
                f"{_box_expr(_op_name(kw_op), _op_type(ft, kw_op))})"
            )
            self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")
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

    def _emit_binop(
        self,
        ft: FunctionTypes,
        mop: MidOp,
        dst_name: str,
        dst_ty: ValType,
        indent: str,
    ) -> None:
        bop, lhs, rhs = mop.args
        lt = _op_type(ft, lhs)
        rt = _op_type(ft, rhs)
        ln = _op_name(lhs)
        rn = _op_name(rhs)
        fast_flag = "true" if self.fast_i64 else "false"

        if lt == ValType.INT64 and rt == ValType.INT64:
            if bop == int(BinOp.ADD) and dst_ty == ValType.INT64:
                fn_nm = "sp::add_fast" if self.fast_i64 else "sp::add_checked"
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if bop == int(BinOp.SUB) and dst_ty == ValType.INT64:
                fn_nm = "sp::sub_fast" if self.fast_i64 else "sp::sub_checked"
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if bop == int(BinOp.MUL) and dst_ty == ValType.INT64:
                fn_nm = "sp::mul_fast" if self.fast_i64 else "sp::mul_checked"
                self.emit(f"{indent}{dst_name} = {fn_nm}({ln}, {rn});")
                return
            if bop == int(BinOp.FLOORDIV) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = sp::floordiv_i64({ln}, {rn});")
                return
            if bop == int(BinOp.MOD) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = sp::mod_i64({ln}, {rn});")
                return
            if bop == int(BinOp.TRUEDIV) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = sp::truediv_i64({ln}, {rn});")
                return
            if bop == int(BinOp.LSHIFT) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = sp::lshift_checked({ln}, {rn});")
                return
            if bop == int(BinOp.RSHIFT) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = sp::rshift_i64({ln}, {rn});")
                return
            if bop == int(BinOp.BITAND) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = ({ln} & {rn});")
                return
            if bop == int(BinOp.BITOR) and dst_ty == ValType.INT64:
                self.emit(f"{indent}{dst_name} = ({ln} | {rn});")
                return
            if bop == int(BinOp.BITXOR) and dst_ty == ValType.INT64:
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
            if bop in cmp_map:
                self.emit(f"{indent}{dst_name} = {_coerce_expr(f'({ln} {cmp_map[bop]} {rn})', ValType.BOOL, dst_ty)};")
                return

        if lt == ValType.DOUBLE and rt == ValType.DOUBLE:
            if bop == int(BinOp.ADD) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = ({ln} + {rn});")
                return
            if bop == int(BinOp.SUB) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = ({ln} - {rn});")
                return
            if bop == int(BinOp.MUL) and dst_ty == ValType.DOUBLE:
                self.emit(f"{indent}{dst_name} = ({ln} * {rn});")
                return
            if bop == int(BinOp.TRUEDIV) and dst_ty == ValType.DOUBLE:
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
            if bop in cmp_map:
                self.emit(f"{indent}{dst_name} = {_coerce_expr(f'({ln} {cmp_map[bop]} {rn})', ValType.BOOL, dst_ty)};")
                return

        if ((lt == ValType.DOUBLE and rt == ValType.INT64) or (lt == ValType.INT64 and rt == ValType.DOUBLE)) and dst_ty == ValType.DOUBLE:
            dl = f"static_cast<double>({ln})" if lt == ValType.INT64 else ln
            dr = f"static_cast<double>({rn})" if rt == ValType.INT64 else rn
            if bop == int(BinOp.ADD):
                self.emit(f"{indent}{dst_name} = ({dl} + {dr});")
                return
            if bop == int(BinOp.SUB):
                self.emit(f"{indent}{dst_name} = ({dl} - {dr});")
                return
            if bop == int(BinOp.MUL):
                self.emit(f"{indent}{dst_name} = ({dl} * {dr});")
                return
            if bop == int(BinOp.TRUEDIV):
                self.emit(f"{indent}{dst_name} = sp::truediv_f64({dl}, {dr});")
                return

        expr = f"sp::binop({bop}, {_box_expr(ln, lt)}, {_box_expr(rn, rt)}, {fast_flag})"
        self.emit(f"{indent}{dst_name} = {_coerce_expr(expr, ValType.ANY, dst_ty)};")

    def _emit_standalone_main(self) -> None:
        self.emit("int main() {")
        self.emit("    struct StandaloneGuard {")
        self.emit("        ~StandaloneGuard() noexcept {")
        self.emit("            sp_reset_globals();")
        self.emit("            sp::break_all_cycles();")
        self.emit("        }")
        self.emit("    } sp_runtime_guard;")
        self.emit("    try {")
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
        self.emit("    }")
        self.emit("}")
        self.emit("")

        self.emit(f"static PyMethodDef sp_methods_{mod}[] = {{")
        self.emit('    {"run", py_sp_run, METH_VARARGS, "Execute the compiled SpaceLang program and return (result, globals)."},')
        self.emit('    {"call_fn", py_sp_call_fn, METH_VARARGS, "Invoke a compiled SpaceLang function by func_id."},')
        self.emit("    {nullptr, nullptr, 0, nullptr}")
        self.emit("};")
        self.emit("")
        self.emit(f"static void sp_free_{mod}(void*) {{")
        self.emit("    if (Py_IsInitialized()) {")
        self.emit("        sp_reset_globals();")
        self.emit("        sp_clear_mnames();")
        self.emit("        sp::clear_runtime_caches();")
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
        self.emit(f"    return PyModule_Create(&sp_module_{mod});")
        self.emit("}")


def emit_cpp_from_mid(
    module: MidModule,
    *,
    target: str = "standalone",
    int_mode: str = "checked",
    module_name: str = "spacelang_aot_mod",
) -> CodegenResult:
    """Infer types and emit C++ source code for a `MidModule`."""
    safe_mod_name = sanitize_module_name(module_name)
    mtypes = infer_module_types(module, target=target, int_mode=int_mode)
    emitter = _CppEmitter(
        module,
        mtypes,
        target=target,
        int_mode=int_mode,
        module_name=safe_mod_name,
    )
    cpp = emitter.generate()
    return CodegenResult(
        cpp_source=cpp,
        module_types=mtypes,
        target=target,
        int_mode=int_mode,
        module_name=safe_mod_name,
    )
