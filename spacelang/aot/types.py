"""Forward dataflow type inference and unboxing policy for SpaceLang AOT."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..ir import BinOp, BuiltinID
from .cfg_ir import BasicBlock, MidFunction, MidModule, MidOp, Operand, RangeLoopInfo, Reg, Slot


class ValType(Enum):
    UNINIT = "uninit"
    INT64 = "int64"
    DOUBLE = "double"
    BOOL = "bool"
    ANY = "any"


def join_type(a: ValType, b: ValType) -> ValType:
    if a == ValType.UNINIT:
        return b
    if b == ValType.UNINIT:
        return a
    if a == b:
        return a
    return ValType.ANY


@dataclass(slots=True)
class FunctionTypes:
    param_types: list[ValType] = field(default_factory=list)
    return_type: ValType = ValType.UNINIT
    local_types: list[ValType] = field(default_factory=list)
    reg_types: list[ValType] = field(default_factory=list)
    slot_types: list[ValType] = field(default_factory=list)
    unboxed_range_loops: set[int] = field(default_factory=set)  # loop_block_id set


@dataclass(slots=True)
class ModuleTypes:
    target: str  # "standalone" | "pyext"
    int_mode: str  # "checked" | "fast-i64"
    global_types: dict[int, ValType] = field(default_factory=dict)
    main_types: FunctionTypes = field(default_factory=FunctionTypes)
    func_types: dict[int, FunctionTypes] = field(default_factory=dict)


def _allow_unboxed_int_math(target: str, int_mode: str) -> bool:
    """Return True if general integer arithmetic may unbox to raw std::int64_t."""
    if target == "standalone":
        return True
    return int_mode == "fast-i64"


def _init_func_types(fn: MidFunction, *, escaped: bool, allow_int: bool) -> FunctionTypes:
    ft = FunctionTypes(
        param_types=[ValType.ANY if (escaped or not allow_int) else ValType.UNINIT for _ in range(fn.param_count)],
        return_type=ValType.ANY if (escaped or not allow_int) else ValType.UNINIT,
        local_types=[ValType.UNINIT for _ in range(fn.num_locals)],
        reg_types=[ValType.UNINIT for _ in range(fn.num_regs)],
        slot_types=[ValType.UNINIT for _ in range(fn.num_slots)],
    )
    for slot in fn.cellified_locals:
        if 0 <= slot < len(ft.local_types):
            ft.local_types[slot] = ValType.ANY
    return ft


_PINNED_ANY_GLOBALS = frozenset({"__file__", "__argv__"})


def infer_module_types(
    module: MidModule,
    *,
    target: str = "standalone",
    int_mode: str = "checked",
) -> ModuleTypes:
    """Run optimistic interprocedural fixed-point type inference over `MidModule`."""
    allow_int = _allow_unboxed_int_math(target, int_mode)
    # In pyext --int-mode=checked, pin all globals to ANY so arbitrary `init_globals`
    # dicts never trigger unboxing TypeErrors; keep unboxed numeric globals in fast-i64.
    pin_all_globals = target == "pyext" and int_mode == "checked"

    def is_pinned_global(nid: int) -> bool:
        return (
            pin_all_globals
            or nid in module.import_written_globals
            or module.id_to_name.get(nid, "") in _PINNED_ANY_GLOBALS
        )

    mtypes = ModuleTypes(target=target, int_mode=int_mode)
    for nid in module.used_globals:
        mtypes.global_types[nid] = ValType.ANY if is_pinned_global(nid) else ValType.UNINIT

    mtypes.main_types = _init_func_types(module.main_func, escaped=False, allow_int=allow_int)
    mtypes.main_types.return_type = ValType.ANY

    for fid, fn in module.functions.items():
        escaped = fid in module.escaped_funcs
        mtypes.func_types[fid] = _init_func_types(fn, escaped=escaped, allow_int=allow_int)

    def get_op_type(ft: FunctionTypes, opnd: Operand) -> ValType:
        if isinstance(opnd, Reg):
            return ft.reg_types[opnd.index]
        return ft.slot_types[opnd.index]

    def set_op_type(ft: FunctionTypes, opnd: Operand, ty: ValType) -> bool:
        if isinstance(opnd, Reg):
            joined = join_type(ft.reg_types[opnd.index], ty)
            if joined != ft.reg_types[opnd.index]:
                ft.reg_types[opnd.index] = joined
                return True
            return False
        joined = join_type(ft.slot_types[opnd.index], ty)
        if joined != ft.slot_types[opnd.index]:
            ft.slot_types[opnd.index] = joined
            return True
        return False

    def infer_binop(binop_id: int, lt: ValType, rt: ValType, fn: MidFunction, rhs: Operand) -> ValType:
        if lt == ValType.UNINIT or rt == ValType.UNINIT:
            return ValType.UNINIT
        if binop_id in (
            int(BinOp.EQ),
            int(BinOp.NE),
            int(BinOp.LT),
            int(BinOp.LE),
            int(BinOp.GT),
            int(BinOp.GE),
            int(BinOp.IN),
            int(BinOp.NOT_IN),
            int(BinOp.IS),
            int(BinOp.IS_NOT),
        ):
            return ValType.BOOL
        if binop_id == int(BinOp.TRUEDIV):
            if lt in (ValType.INT64, ValType.DOUBLE, ValType.BOOL) and rt in (ValType.INT64, ValType.DOUBLE, ValType.BOOL):
                return ValType.DOUBLE
            return ValType.ANY
        if lt == ValType.DOUBLE and rt == ValType.DOUBLE:
            float_ops = (
                (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL), int(BinOp.MOD), int(BinOp.FLOORDIV))
                if target == "pyext"
                else (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL), int(BinOp.MOD), int(BinOp.FLOORDIV), int(BinOp.POW))
            )
            if binop_id in float_ops:
                return ValType.DOUBLE
            return ValType.ANY
        if (lt == ValType.DOUBLE and rt == ValType.INT64) or (lt == ValType.INT64 and rt == ValType.DOUBLE):
            if binop_id in (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL)):
                return ValType.DOUBLE
            return ValType.ANY
        if lt == ValType.INT64 and rt == ValType.INT64:
            if binop_id in (int(BinOp.BITAND), int(BinOp.BITOR), int(BinOp.BITXOR), int(BinOp.RSHIFT)):
                return ValType.INT64
            if binop_id == int(BinOp.MOD):
                return ValType.INT64 if allow_int else ValType.ANY
            if binop_id in (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL), int(BinOp.FLOORDIV), int(BinOp.LSHIFT)):
                return ValType.INT64 if allow_int else ValType.ANY
            if binop_id == int(BinOp.POW):
                if allow_int and isinstance(rhs, Reg) and rhs.index in fn.const_ints and fn.const_ints[rhs.index] >= 0:
                    return ValType.INT64
                return ValType.ANY
        return ValType.ANY

    def infer_builtin(bid_val: int, arg_types: list[ValType]) -> ValType:
        if any(t == ValType.UNINIT for t in arg_types):
            return ValType.UNINIT
        if bid_val == int(BuiltinID.LEN):
            return ValType.INT64
        if bid_val in (int(BuiltinID.BOOL), int(BuiltinID.CALLABLE), int(BuiltinID.ISINSTANCE)):
            return ValType.BOOL
        if bid_val == int(BuiltinID.FLOAT):
            return ValType.DOUBLE
        if bid_val == int(BuiltinID.INT):
            return ValType.INT64 if allow_int else ValType.ANY
        if bid_val == int(BuiltinID.ABS) and len(arg_types) == 1:
            if arg_types[0] == ValType.DOUBLE:
                return ValType.DOUBLE
            if arg_types[0] == ValType.INT64:
                return ValType.INT64 if allow_int else ValType.ANY
        if bid_val in (
            int(BuiltinID.MATH_SQRT),
            int(BuiltinID.MATH_SIN),
            int(BuiltinID.MATH_COS),
            int(BuiltinID.MATH_TAN),
            int(BuiltinID.MATH_FABS),
            int(BuiltinID.MATH_EXP),
            int(BuiltinID.MATH_LOG),
        ):
            return ValType.DOUBLE
        if bid_val in (int(BuiltinID.MATH_FLOOR), int(BuiltinID.MATH_CEIL)):
            return ValType.INT64 if allow_int else ValType.ANY
        return ValType.ANY

    all_funcs: list[tuple[MidFunction, FunctionTypes]] = [(module.main_func, mtypes.main_types)]
    for fid in sorted(module.functions):
        all_funcs.append((module.functions[fid], mtypes.func_types[fid]))

    # Fixed-point iteration until types stabilize (bounded to prevent pathological loops).
    converged = False
    for _iteration in range(64):
        changed = False
        for fn, ft in all_funcs:
            # Propagate param types into local_types[0..param_count-1].
            for p_idx in range(fn.param_count):
                if p_idx in fn.cellified_locals:
                    target_pt = ValType.ANY
                else:
                    target_pt = ft.param_types[p_idx]
                joined = join_type(ft.local_types[p_idx], target_pt)
                if joined != ft.local_types[p_idx]:
                    ft.local_types[p_idx] = joined
                    changed = True

            # Map loop_block_id -> RangeLoopInfo for fast check.
            range_by_loop: dict[int, RangeLoopInfo] = {rl.loop_block_id: rl for rl in fn.range_loops}

            for blk in fn.blocks:
                for mop in blk.ops:
                    kind = mop.kind
                    if kind == "const_int":
                        val = mop.args[0]
                        fits_i64 = -(1 << 63) <= val <= (1 << 63) - 1
                        if set_op_type(ft, mop.dst, ValType.INT64 if fits_i64 else ValType.ANY):
                            changed = True
                    elif kind in ("const_none", "const_str", "build_list", "build_tuple", "build_dict", "build_set", "build_slice", "concat", "get_iter", "list_extend", "dict_merge", "dict_update", "make_closure", "make_closure_legacy", "load_cell_ref", "load_deref", "import_module", "get_attr", "index_get", "call_method", "call_obj", "call_obj_kw", "call_obj_ex", "call_builtin_kw", "call_builtin_ex"):
                        if mop.dst is not None and set_op_type(ft, mop.dst, ValType.ANY):
                            changed = True
                    elif kind == "unpack_sequence":
                        dsts = mop.args[1]
                        for d in dsts:
                            if set_op_type(ft, d, ValType.ANY):
                                changed = True
                    elif kind == "move":
                        src_t = get_op_type(ft, mop.args[0])
                        if set_op_type(ft, mop.dst, src_t):
                            changed = True
                    elif kind == "load_local":
                        slot = mop.args[0]
                        lt = ValType.ANY if slot in fn.cellified_locals else ft.local_types[slot]
                        if set_op_type(ft, mop.dst, lt):
                            changed = True
                    elif kind == "store_local":
                        slot, val_op = mop.args
                        vt = ValType.ANY if slot in fn.cellified_locals else get_op_type(ft, val_op)
                        joined = join_type(ft.local_types[slot], vt)
                        if joined != ft.local_types[slot]:
                            ft.local_types[slot] = joined
                            changed = True
                    elif kind == "load_global":
                        nid = mop.args[0]
                        gt = mtypes.global_types.get(nid, ValType.ANY)
                        if set_op_type(ft, mop.dst, gt):
                            changed = True
                    elif kind == "store_global":
                        nid, val_op = mop.args
                        vt = ValType.ANY if is_pinned_global(nid) else get_op_type(ft, val_op)
                        cur_gt = mtypes.global_types.get(nid, ValType.UNINIT)
                        joined = join_type(cur_gt, vt)
                        if joined != cur_gt:
                            mtypes.global_types[nid] = joined
                            changed = True
                    elif kind == "binop":
                        binop_id, lhs, rhs = mop.args
                        rt_ty = infer_binop(binop_id, get_op_type(ft, lhs), get_op_type(ft, rhs), fn, rhs)
                        if set_op_type(ft, mop.dst, rt_ty):
                            changed = True
                    elif kind == "unary_invert":
                        ot = get_op_type(ft, mop.args[0])
                        res_t = ValType.UNINIT if ot == ValType.UNINIT else (ValType.INT64 if ot == ValType.INT64 else ValType.ANY)
                        if set_op_type(ft, mop.dst, res_t):
                            changed = True
                    elif kind == "call_builtin":
                        bid_val, cargs = mop.args
                        arg_ts = [get_op_type(ft, a) for a in cargs]
                        if set_op_type(ft, mop.dst, infer_builtin(bid_val, arg_ts)):
                            changed = True
                    elif kind == "call_user":
                        callee_fid, cargs = mop.args
                        callee_ft = mtypes.func_types.get(callee_fid)
                        if callee_ft is None:
                            if set_op_type(ft, mop.dst, ValType.ANY):
                                changed = True
                        else:
                            for idx, a in enumerate(cargs):
                                if idx < len(callee_ft.param_types):
                                    at = get_op_type(ft, a)
                                    if not allow_int and at == ValType.INT64:
                                        at = ValType.ANY
                                    joined = join_type(callee_ft.param_types[idx], at)
                                    if joined != callee_ft.param_types[idx]:
                                        callee_ft.param_types[idx] = joined
                                        changed = True
                            if set_op_type(ft, mop.dst, callee_ft.return_type):
                                changed = True

                # Process terminator outputs (for_iter yield + return type).
                term = blk.terminator
                if term.kind == "for_iter":
                    _iter_slot, yield_reg, item_slot, _body_bid, _exit_bid = term.args
                    rl = range_by_loop.get(blk.block_id)
                    if rl is not None and all(get_op_type(ft, a) == ValType.INT64 for a in rl.arg_operands):
                        if set_op_type(ft, yield_reg, ValType.INT64):
                            changed = True
                        if set_op_type(ft, item_slot, ValType.INT64):
                            changed = True
                    elif rl is not None and any(get_op_type(ft, a) == ValType.UNINIT for a in rl.arg_operands):
                        pass
                    else:
                        if set_op_type(ft, yield_reg, ValType.ANY):
                            changed = True
                        if set_op_type(ft, item_slot, ValType.ANY):
                            changed = True
                elif term.kind == "return":
                    val_op = term.args[0]
                    vt = get_op_type(ft, val_op)
                    if fn.func_id is not None:
                        if not allow_int and vt == ValType.INT64:
                            vt = ValType.ANY
                        joined = join_type(ft.return_type, vt)
                        if joined != ft.return_type:
                            ft.return_type = joined
                            changed = True
                elif term.kind == "return_none":
                    if fn.func_id is not None:
                        joined = join_type(ft.return_type, ValType.ANY)
                        if joined != ft.return_type:
                            ft.return_type = joined
                            changed = True

        if not changed:
            # Before concluding convergence, widen any still-UNINIT globals/params or
            # reassigned parameter locals to ANY and re-propagate so downstream reg_types,
            # slot_types, and return_type never stay narrowed to a dead-branch type.
            widened = False
            for nid, gt in list(mtypes.global_types.items()):
                if gt == ValType.UNINIT:
                    mtypes.global_types[nid] = ValType.ANY
                    widened = True
            for fn, ft in all_funcs:
                for p_idx in range(fn.param_count):
                    if ft.param_types[p_idx] == ValType.UNINIT:
                        ft.param_types[p_idx] = ValType.ANY
                        widened = True
                    target_local = (
                        ValType.ANY
                        if p_idx in fn.cellified_locals
                        else join_type(ft.local_types[p_idx], ft.param_types[p_idx])
                    )
                    if target_local != ft.local_types[p_idx]:
                        ft.local_types[p_idx] = target_local
                        widened = True
            if widened:
                continue
            converged = True
            break

    if not converged:
        # Conservatively fall back to boxed ANY everywhere if iteration did not converge.
        for nid in list(mtypes.global_types.keys()):
            mtypes.global_types[nid] = ValType.ANY
        for _fn, ft in all_funcs:
            ft.param_types = [ValType.ANY for _ in ft.param_types]
            ft.return_type = ValType.ANY
            ft.local_types = [ValType.ANY for _ in ft.local_types]
            ft.reg_types = [ValType.ANY for _ in ft.reg_types]
            ft.slot_types = [ValType.ANY for _ in ft.slot_types]
            ft.unboxed_range_loops.clear()
        return mtypes

    # Finalize: replace any remaining dead-code UNINIT slots with ANY and lock in unboxed range loops.
    for fn, ft in all_funcs:
        if ft.return_type == ValType.UNINIT:
            ft.return_type = ValType.ANY
        ft.local_types = [ValType.ANY if t == ValType.UNINIT else t for t in ft.local_types]
        ft.reg_types = [ValType.ANY if t == ValType.UNINIT else t for t in ft.reg_types]
        ft.slot_types = [ValType.ANY if t == ValType.UNINIT else t for t in ft.slot_types]
        for rl in fn.range_loops:
            if all(get_op_type(ft, a) == ValType.INT64 for a in rl.arg_operands):
                ft.unboxed_range_loops.add(rl.loop_block_id)

    return mtypes
