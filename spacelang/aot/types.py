"""Forward dataflow type inference, unboxing policy, and sound BCE for SpaceLang AOT.

Core Module Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
  State Invariants:
    - Lattice order: `UNINIT < {INT64, DOUBLE, BOOL, INT_BUF, FLOAT_BUF, BYTE_BUF,
      LIST_I64, LIST_F64} < ANY`. Every update in `infer_module_types()` goes
      through `join_type()`, which is strictly monotone; fixed-point iteration
      terminates in finite height (bounded at 64 iterations with conservative
      `ANY` fallback if ever exceeded).
    - `BOOL` is kept strictly distinct from `INT64` (`join_type(BOOL, INT64) == ANY`)
      so Python `bool` identity (`type(True) is bool`) is never silently erased,
      and `[True] * n` is NEVER promoted to `LIST_I64`.
    - Every cellified local (`fn.cellified_locals`) is pinned to `ANY` across all
      iterations so closure cell mutation can never corrupt unboxed locals.
  Ownership & Boundaries:
    - Owned `spacelang.std` containers (`IntArray`, `FloatArray`, `ByteBuffer`)
      propagate across locals, intra-module `call_user` helpers, and returns in
      both `standalone` and `pyext` (gated on native `_spacelang_std` in `pyext`
      so Stage 0 `SPACELANG_DISABLE_NATIVE=1` falls back safely).
    - Local `[val] * n` / `n * [val]` slots promote to `LIST_I64` / `LIST_F64`
      ONLY when strictly non-escaping, non-aliased, non-cellified, and accessed
      solely through homogeneous scalar operations (`a[i]`, `a[i] = v`, `len(a)`,
      safe `for x in a:`, `a.append(v)`, 0-arg `a.pop()`, `a.clear()`); any
      escape, alias, 1-arg `pop(i)`, or heterogeneous write (including `INT64`
      into `LIST_F64`) conservatively demotes the slot to `ANY` and records an
      actionable `IntArray`/`FloatArray` upgrade hint in `FunctionTypes.list_demotions`.
    - `bce_elided_ops` and `unboxed_buf_loops` ONLY record accesses/loops proven
      free of buffer reassignment, resizing methods (`.append`/`.extend`/`.pop`/
      `.clear`/`.resize` on ANY receiver inside the loop to stay alias-safe against
      `f(a, a)`), and unknown external calls; otherwise bounds checks are retained
      and the reason is recorded in `FunctionTypes.bce_notes`.
    - `intrinsic_globals` MUST be populated by callers via Python object identity
      (`is`), never by bare symbol name, so user-defined helpers are never hijacked;
      module-level `import_module(ModuleID.STD/MATH)` bindings are tracked only
      when written once with no reassignment.
  Concurrency & Complexity:
    - Pure stateless analysis over an immutable `MidModule` (except appending
      proven `hints.unroll(N)` range loops before fixed-point start). Runs in
      `O(I * B)` where `I <= 64` and `B` is basic-block count.
  Why Not:
    - Why pre-detect candidate `for x in buf:` headers and structural `[val] * n`
      slots before fixed-point iteration? Wait-until-settled typing lets element
      reads (`a[i]`, `for x in a:`) infer `INT64`/`DOUBLE` on pass 1 instead of
      widening loop accumulators to `ANY`, while any later demotion widens
      monotonically up to `ANY`.
    - Why per-block `slot_entry_intr` instead of a function-wide `Slot` map?
      Stack-boundary `Slot(k)` indices are reused across independent branches in
      one function; per-block propagation avoids cross-branch poisoning while
      resolving ternaries inside intrinsic arguments (`math.sqrt(d if d > 0 else 0)`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..ir import BinOp, BuiltinID, INPLACE_BINOPS, INPLACE_TO_BINOP, ModuleID
from .cfg_ir import BasicBlock, MidFunction, MidModule, MidOp, Operand, RangeLoopInfo, Reg, Slot


class ValType(Enum):
    UNINIT = "uninit"
    INT64 = "int64"
    DOUBLE = "double"
    BOOL = "bool"
    INT_BUF = "int_buf"
    FLOAT_BUF = "float_buf"
    BYTE_BUF = "byte_buf"
    LIST_I64 = "list_i64"
    LIST_F64 = "list_f64"
    ANY = "any"


BUF_VAL_TYPES: frozenset[ValType] = frozenset({ValType.INT_BUF, ValType.FLOAT_BUF, ValType.BYTE_BUF})
LIST_VAL_TYPES: frozenset[ValType] = frozenset({ValType.LIST_I64, ValType.LIST_F64})
SEQ_VAL_TYPES: frozenset[ValType] = BUF_VAL_TYPES | LIST_VAL_TYPES


def buf_elem_type(ty: ValType) -> ValType:
    if ty in (ValType.INT_BUF, ValType.BYTE_BUF, ValType.LIST_I64):
        return ValType.INT64
    if ty in (ValType.FLOAT_BUF, ValType.LIST_F64):
        return ValType.DOUBLE
    return ValType.ANY


def join_type(a: ValType, b: ValType) -> ValType:
    if a == ValType.UNINIT:
        return b
    if b == ValType.UNINIT:
        return a
    if a == b:
        return a
    return ValType.ANY


@dataclass(slots=True)
class BufLoopInfo:
    """Detected structured `for x in typed_buf:` loop backed by direct C++ pointer iteration."""

    init_block_id: int
    get_iter_op_index: int
    loop_block_id: int
    iter_slot: int
    buf_operand: Operand
    buf_type: ValType
    exit_block_id: int
    yield_reg: Reg
    buf_local_slot: int | None = None


@dataclass(slots=True)
class FunctionTypes:
    param_types: list[ValType] = field(default_factory=list)
    return_type: ValType = ValType.UNINIT
    local_types: list[ValType] = field(default_factory=list)
    reg_types: list[ValType] = field(default_factory=list)
    slot_types: list[ValType] = field(default_factory=list)
    unboxed_range_loops: set[int] = field(default_factory=set)  # loop_block_id set
    unboxed_buf_loops: dict[int, BufLoopInfo] = field(default_factory=dict)  # loop_block_id -> BufLoopInfo
    unmut_buf_loops: dict[int, BufLoopInfo] = field(default_factory=dict)  # SpNoAlias-guarded `for x in src:`
    bce_elided_ops: set[tuple[int, int]] = field(default_factory=set)  # (block_id, op_index)
    unmut_bce_ops: set[tuple[int, int]] = field(default_factory=set)  # SpNoAlias-guarded BCE sites
    bce_loop_guards: dict[int, tuple[int, int, list[int]]] = field(default_factory=dict)  # loop_bid -> (init_bid, exit_bid, [buf_slots])
    unmut_bce_loop_guards: dict[int, tuple[int, int, list[int]]] = field(default_factory=dict)
    unmut_hoisted_buf_slots: dict[int, list[tuple[int, bool]]] = field(default_factory=dict)  # loop_bid -> [(buf_slot, alias_guarded)]
    unmut_hoisted_op_ptr: dict[tuple[int, int], tuple[int, int, bool, bool]] = field(default_factory=dict)  # (bid, op_idx) -> (loop_bid, buf_slot, alias_guarded, fallback_unchecked)
    unmut_buf_loop_restrict: set[int] = field(default_factory=set)  # loop_bids where `unboxed_buf_loops` may safely use SP_RESTRICT
    unmut_skip_refresh_slots: set[int] = field(default_factory=set)
    unmut_alias_skip_refresh_slots: set[int] = field(default_factory=set)
    needs_alias_guard: bool = False
    alias_guard_pairs: list[tuple[int, int]] = field(default_factory=list)
    readonly_pure: bool = False
    reg_from_local: dict[int, int] = field(default_factory=dict)
    bce_notes: list[str] = field(default_factory=list)
    intrinsic_calls: dict[tuple[int, int], str] = field(default_factory=dict)  # (block_id, op_index) -> canonical name
    elided_ops: set[tuple[int, int]] = field(default_factory=set)  # dead setup ops feeding direct intrinsics / [val]*n
    unroll_loops: dict[int, int] = field(default_factory=dict)  # loop_block_id -> unroll hint count
    unboxed_list_slots: dict[int, ValType] = field(default_factory=dict)  # local_slot -> LIST_I64 | LIST_F64
    list_repeat_ops: dict[tuple[int, int], tuple[Operand, Operand, ValType]] = field(default_factory=dict)
    list_demotions: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ModuleTypes:
    target: str  # "standalone" | "pyext"
    int_mode: str  # "checked" | "checked-i64" | "fast-i64"
    global_types: dict[int, ValType] = field(default_factory=dict)
    main_types: FunctionTypes = field(default_factory=FunctionTypes)
    func_types: dict[int, FunctionTypes] = field(default_factory=dict)
    const_globals: dict[int, int | float | bool] = field(default_factory=dict)


def _allow_unboxed_int_math(target: str, int_mode: str) -> bool:
    """Return True if general integer arithmetic may unbox to raw std::int64_t."""
    _ = target
    return int_mode in ("fast-i64", "checked-i64")


_RESIZING_BUF_METHODS: frozenset[str] = frozenset({"append", "extend", "pop", "clear", "resize"})

_SUPPORTED_INTRINSIC_ARITIES: dict[str, tuple[int, ...]] = {
    "hints.likely": (1,),
    "hints.unlikely": (1,),
    "hints.unroll": (1,),
    "std.IntArray": (0, 1, 2),
    "std.FloatArray": (0, 1, 2),
    "std.ByteBuffer": (0, 1, 2),
    "std.popcount": (1,),
    "std.clz": (1,),
    "std.ctz": (1,),
    "std.rotl64": (2,),
    "std.rotr64": (2,),
    "std.gcd": (2,),
    "std.isqrt": (1,),
    "std.powmod": (3,),
    "std.is_prime": (1,),
    "std.sum": (1,),
    "std.dot": (2,),
    "std.min": (1,),
    "std.max": (1,),
    "std.argmin": (1,),
    "std.argmax": (1,),
    "std.sort": (1,),
    "std.lower_bound": (2,),
    "std.fill": (2,),
    "math.sqrt": (1,),
    "math.sin": (1,),
    "math.cos": (1,),
    "math.tan": (1,),
    "math.fabs": (1,),
    "math.exp": (1,),
    "math.log": (1,),
    "math.floor": (1,),
    "math.ceil": (1,),
}


def _iter_mid_op_uses(mop: MidOp):
    """Yield every Operand read by `mop`."""
    kind = mop.kind
    if kind in ("move", "unary_invert", "get_iter"):
        yield mop.args[0]
    elif kind == "store_local":
        yield mop.args[1]
    elif kind == "store_global":
        yield mop.args[1]
    elif kind == "binop":
        yield mop.args[1]
        yield mop.args[2]
    elif kind == "index_get":
        yield mop.args[0]
        yield mop.args[1]
    elif kind == "index_set":
        yield mop.args[0]
        yield mop.args[1]
        yield mop.args[2]
    elif kind == "get_attr":
        yield mop.args[0]
    elif kind == "store_attr":
        yield mop.args[0]
        yield mop.args[2]
    elif kind in ("build_list", "build_tuple", "build_set", "concat", "build_slice"):
        yield from mop.args
    elif kind == "build_dict":
        for k, v in mop.args:
            yield k
            yield v
    elif kind == "unpack_sequence":
        yield mop.args[0]
    elif kind in ("list_extend", "dict_merge", "dict_update"):
        yield mop.args[0]
        yield mop.args[1]
    elif kind in ("call_user", "call_builtin"):
        yield from mop.args[1]
    elif kind == "call_builtin_kw":
        yield from mop.args[1]
        for _, v in mop.args[2]:
            yield v
    elif kind == "call_builtin_ex":
        yield mop.args[1]
        yield mop.args[2]
    elif kind == "call_method":
        yield mop.args[0]
        yield from mop.args[2]
    elif kind == "call_obj":
        yield mop.args[0]
        yield from mop.args[1]
    elif kind == "call_obj_kw":
        yield mop.args[0]
        yield from mop.args[1]
        for _, v in mop.args[2]:
            yield v
    elif kind == "call_obj_ex":
        yield mop.args[0]
        yield mop.args[1]
        yield mop.args[2]
    elif kind == "make_closure_legacy":
        yield from mop.args[1]
    elif kind == "make_closure":
        yield from mop.args[1]
        yield from mop.args[3]
        for _, v in mop.args[4]:
            yield v


def _iter_term_uses(blk: BasicBlock):
    term = blk.terminator
    if term.kind in ("branch", "return", "raise"):
        yield term.args[0]
    elif term.kind == "halt" and term.args and term.args[0] is not None:
        yield term.args[0]
    elif term.kind == "for_iter":
        yield term.args[0]


def _count_reg_uses(fn: MidFunction) -> dict[int, int]:
    counts: dict[int, int] = {}
    for blk in fn.blocks:
        for mop in blk.ops:
            for opnd in _iter_mid_op_uses(mop):
                if isinstance(opnd, Reg):
                    counts[opnd.index] = counts.get(opnd.index, 0) + 1
        for opnd in _iter_term_uses(blk):
            if isinstance(opnd, Reg):
                counts[opnd.index] = counts.get(opnd.index, 0) + 1
    return counts


def _collect_loop_blocks(fn: MidFunction, loop_bid: int, body_bid: int, exit_bid: int) -> set[int]:
    """Return block IDs forming the interior of a loop headed at `loop_bid`."""
    visited: set[int] = {loop_bid}
    work = [body_bid]
    while work:
        cur = work.pop()
        if cur in visited or cur == exit_bid or cur < 0 or cur >= len(fn.blocks):
            continue
        visited.add(cur)
        for succ in fn.blocks[cur].succs:
            if succ != exit_bid and succ not in visited:
                work.append(succ)
    return visited


def _build_reg_local_map(fn: MidFunction) -> dict[int, int]:
    """Map Reg index -> local slot it was loaded from (via load_local / move)."""
    reg_from_local: dict[int, int] = {}
    for blk in fn.blocks:
        for mop in blk.ops:
            if mop.kind == "load_local" and isinstance(mop.dst, Reg):
                reg_from_local[mop.dst.index] = int(mop.args[0])
            elif mop.kind == "move" and isinstance(mop.dst, Reg) and isinstance(mop.args[0], Reg):
                if mop.args[0].index in reg_from_local:
                    reg_from_local[mop.dst.index] = reg_from_local[mop.args[0].index]
    return reg_from_local


def _buf_loop_safety_reason(
    module: MidModule,
    fn: MidFunction,
    ft: FunctionTypes,
    buf_slot: int | None,
    loop_blocks: set[int],
    *,
    reg_from_local: dict[int, int] | None = None,
    ignore_store: bool = False,
    check_types: bool = False,
    allow_unmut_non_alias: bool = False,
) -> str | None:
    """Return None if buffer cannot be resized or reassigned inside `loop_blocks`, else reason."""
    def op_type(opnd: Operand) -> ValType:
        return ft.reg_types[opnd.index] if isinstance(opnd, Reg) else ft.slot_types[opnd.index]

    is_non_aliased_list = (
        buf_slot is not None
        and 0 <= buf_slot < len(ft.local_types)
        and ft.local_types[buf_slot] in LIST_VAL_TYPES
    )
    is_unmut_buf = (
        allow_unmut_non_alias
        and buf_slot is not None
        and buf_slot in fn.deep_unmut_locals
        and 0 <= buf_slot < len(ft.local_types)
        and (not check_types or ft.local_types[buf_slot] in BUF_VAL_TYPES)
    )
    # Identify Regs defined by `build_slice` (catches `a[:] = ...` pre-inference) and `const_str`
    # (SpaceLang encodes float literals as `const_str -> call_builtin(FLOAT)`, which cannot re-enter Python).
    slice_regs: set[int] = set()
    const_str_regs: set[int] = set()
    for blk in fn.blocks:
        for mop in blk.ops:
            if mop.kind == "build_slice" and isinstance(mop.dst, Reg):
                slice_regs.add(mop.dst.index)
            elif mop.kind == "const_str" and isinstance(mop.dst, Reg):
                const_str_regs.add(mop.dst.index)

    for bid in loop_blocks:
        blk = fn.blocks[bid]
        for op_idx, mop in enumerate(blk.ops):
            if not ignore_store and mop.kind == "store_local" and buf_slot is not None and int(mop.args[0]) == buf_slot:
                return "buffer variable is reassigned inside loop"
            if mop.kind == "index_set":
                target_op, key_op, _val_op = mop.args
                is_slice_key = isinstance(key_op, Reg) and key_op.index in slice_regs
                if is_slice_key or (check_types and (op_type(key_op) != ValType.INT64 or op_type(target_op) == ValType.ANY)):
                    if (
                        (is_non_aliased_list or (is_unmut_buf and (not check_types or op_type(target_op) in SEQ_VAL_TYPES)))
                        and reg_from_local is not None
                        and isinstance(target_op, Reg)
                        and reg_from_local.get(target_op.index) not in (None, buf_slot)
                    ):
                        continue
                    return "buffer may be resized via slice/dynamic index assignment inside loop"
            elif mop.kind == "index_get":
                if check_types and not is_non_aliased_list:
                    target_op, key_op = mop.args
                    if op_type(target_op) == ValType.ANY or op_type(key_op) == ValType.ANY:
                        return "dynamic subscript inside loop may resize buffer"
            elif mop.kind == "binop":
                bop = int(mop.args[0])
                if bop in INPLACE_BINOPS:
                    lhs_op = mop.args[1]
                    lhs_t = op_type(lhs_op)
                    if not check_types or lhs_t not in (ValType.INT64, ValType.DOUBLE, ValType.BOOL):
                        if (
                            (is_non_aliased_list or (is_unmut_buf and (not check_types or lhs_t in SEQ_VAL_TYPES)))
                            and reg_from_local is not None
                            and isinstance(lhs_op, Reg)
                            and reg_from_local.get(lhs_op.index) not in (None, buf_slot)
                        ):
                            continue
                        return "buffer may be resized via in-place binary op inside loop"
            elif mop.kind == "call_method":
                if (bid, op_idx) in ft.intrinsic_calls:
                    continue
                recv_op, nid, _cargs = mop.args
                mname = module.id_to_name.get(nid, "")
                if mname in _RESIZING_BUF_METHODS:
                    # Promoted `LIST_VAL_TYPES` slots are statically proven non-aliased and
                    # non-escaping; `unmut` buffers rely on the entry-point `SpNoAlias` guard
                    # when another known typed buffer is resized inside the loop.
                    if (
                        (is_non_aliased_list or (is_unmut_buf and (not check_types or op_type(recv_op) in SEQ_VAL_TYPES)))
                        and reg_from_local is not None
                        and isinstance(recv_op, Reg)
                        and reg_from_local.get(recv_op.index) not in (None, buf_slot)
                    ):
                        continue
                    # Conservative against aliasing (`f(a, a)` where `b.append(...)` resizes `a`):
                    # any resizing method call inside the loop keeps bounds checks active.
                    return f"buffer may be resized via .{mname}() inside loop"
                if check_types and not is_non_aliased_list and op_type(recv_op) == ValType.ANY:
                    return f"dynamic method call .{mname}() inside loop may resize buffer"
            elif mop.kind in ("call_obj", "call_obj_kw", "call_obj_ex", "call_user"):
                if (bid, op_idx) in ft.intrinsic_calls or is_non_aliased_list:
                    continue
                return "unknown external call inside loop may resize buffer"
            elif mop.kind in ("call_builtin_kw", "call_builtin_ex"):
                if is_non_aliased_list:
                    continue
                return "dynamic builtin call inside loop may resize buffer"
            elif mop.kind == "call_builtin":
                if check_types and not is_non_aliased_list:
                    bid_val, cargs = mop.args
                    is_const_float_lit = (
                        bid_val == int(BuiltinID.FLOAT)
                        and len(cargs) == 1
                        and isinstance(cargs[0], Reg)
                        and cargs[0].index in const_str_regs
                    )
                    if (
                        not is_const_float_lit
                        and bid_val != int(BuiltinID.LEN)
                        and any(op_type(a) == ValType.ANY for a in cargs)
                    ):
                        return "dynamic builtin call inside loop may resize buffer"
    return None


def _find_buf_loop_candidates(
    module: MidModule,
    fn: MidFunction,
    ft: FunctionTypes,
    reg_from_local: dict[int, int],
    reg_uses: dict[int, int],
) -> dict[int, tuple[int, int, Operand, int | None, str | None, str | None, int, int, Reg]]:
    """Pre-detect candidate `for x in buf:` headers before fixed-point type inference.

    Returns mapping: loop_bid -> (init_bid, get_iter_idx, buf_op, buf_slot, unsafe_reason, unmut_unsafe_reason, iter_slot, exit_bid, yield_reg).
    """
    range_loop_bids = {rl.loop_block_id for rl in fn.range_loops}
    candidates: dict[int, tuple[int, int, Operand, int | None, str | None, str | None, int, int, Reg]] = {}
    for blk in fn.blocks:
        if blk.block_id in range_loop_bids or blk.terminator.kind != "for_iter" or blk.ops:
            continue
        iter_slot_op, yield_reg, _item_slot, body_bid, exit_bid = blk.terminator.args
        if not isinstance(iter_slot_op, Slot):
            continue
        iter_slot = iter_slot_op.index
        init_match: tuple[int, int, Operand] | None = None
        for pbid in blk.preds:
            pblk = fn.blocks[pbid]
            if pblk.terminator.kind != "jump" or pblk.terminator.args[0] != blk.block_id:
                continue
            if len(pblk.ops) < 2:
                continue
            op_move = pblk.ops[-1]
            op_iter = pblk.ops[-2]
            if (
                op_move.kind == "move"
                and isinstance(op_move.dst, Slot)
                and op_move.dst.index == iter_slot
                and op_iter.kind == "get_iter"
                and op_iter.dst == op_move.args[0]
                and isinstance(op_iter.dst, Reg)
                and reg_uses.get(op_iter.dst.index, 0) == 1
            ):
                init_match = (pbid, len(pblk.ops) - 2, op_iter.args[0])
                break
        if init_match is None:
            continue
        init_bid, get_iter_idx, buf_op = init_match
        buf_slot = reg_from_local.get(buf_op.index) if isinstance(buf_op, Reg) else None
        loop_blocks = _collect_loop_blocks(fn, blk.block_id, body_bid, exit_bid)
        unsafe_reason = _buf_loop_safety_reason(
            module, fn, ft, buf_slot, loop_blocks, reg_from_local=reg_from_local
        )
        if unsafe_reason is not None and buf_slot is not None and buf_slot in fn.deep_unmut_locals:
            unmut_unsafe_reason = _buf_loop_safety_reason(
                module,
                fn,
                ft,
                buf_slot,
                loop_blocks,
                reg_from_local=reg_from_local,
                allow_unmut_non_alias=True,
            )
        else:
            unmut_unsafe_reason = unsafe_reason
        candidates[blk.block_id] = (
            init_bid,
            get_iter_idx,
            buf_op,
            buf_slot,
            unsafe_reason,
            unmut_unsafe_reason,
            iter_slot,
            exit_bid,
            yield_reg,
        )
    return candidates


def _allow_std_buf_unbox(target: str) -> bool:
    """Return True if owned `IntArray`/`FloatArray`/`ByteBuffer` constructors may unbox."""
    if target == "standalone":
        return True
    try:
        from .. import std as sp_std

        return bool(sp_std.USING_NATIVE)
    except Exception:
        return False


def _infer_module_import_intrinsics(module: MidModule) -> dict[int, str]:
    """Resolve single-assignment module globals bound from `import spacelang.std` / `import math`."""
    store_counts: dict[int, int] = {}
    all_fns = [module.main_func, *module.functions.values()]
    for fn in all_fns:
        for blk in fn.blocks:
            for mop in blk.ops:
                if mop.kind == "store_global":
                    nid = int(mop.args[0])
                    store_counts[nid] = store_counts.get(nid, 0) + 1

    reg_intr: dict[int, str] = {}
    inferred: dict[int, str] = {}
    for blk in module.main_func.blocks:
        for mop in blk.ops:
            if mop.kind == "import_module" and isinstance(mop.dst, Reg):
                mod_id = int(mop.args[0])
                if mod_id == int(ModuleID.STD):
                    reg_intr[mop.dst.index] = "mod.std"
                elif mod_id == int(ModuleID.MATH):
                    reg_intr[mop.dst.index] = "mod.math"
            elif mop.kind == "get_attr" and isinstance(mop.dst, Reg) and isinstance(mop.args[0], Reg):
                base = reg_intr.get(mop.args[0].index)
                if base in ("mod.std", "mod.hints", "mod.math"):
                    attr = module.id_to_name.get(int(mop.args[1]), "")
                    reg_intr[mop.dst.index] = (
                        "mod.hints"
                        if (base == "mod.std" and attr == "hints")
                        else f"{base.split('.', 1)[1]}.{attr}"
                    )
            elif mop.kind == "move" and isinstance(mop.dst, Reg) and isinstance(mop.args[0], Reg):
                src = reg_intr.get(mop.args[0].index)
                if src is not None:
                    reg_intr[mop.dst.index] = src
            elif mop.kind == "store_global":
                nid = int(mop.args[0])
                val_op = mop.args[1]
                if store_counts.get(nid, 0) == 1 and isinstance(val_op, Reg) and val_op.index in reg_intr:
                    inferred[nid] = reg_intr[val_op.index]
    return inferred


def _demote_hint(slot: int, reason: str) -> str:
    return (
        f"local slot {slot} ('[val] * n') demoted ({reason}) — "
        "use IntArray(n, val) / FloatArray(n, val) for cross-function unboxed arrays"
    )


def _find_list_repeat_candidates(
    module: MidModule,
    fn: MidFunction,
    ft: FunctionTypes,
    reg_uses: dict[int, int],
    cand_buf_loops: dict[int, tuple[int, int, Operand, int | None, str | None, str | None, int, int, Reg]],
) -> tuple[
    dict[int, list[tuple[int, int, int, Operand, Operand, int, int]]],
    dict[tuple[int, int], tuple[int, Operand, Operand, int, int]],
    dict[int, int],
]:
    """Structurally identify strictly local, non-escaping, non-aliased `[val] * n` / `n * [val]` slots.

    Returns:
      - `slot_sites`: local_slot -> [(mul_bid, mul_idx, mul_dst_reg, val_op, count_op, bl_bid, bl_idx), ...]
      - `mul_op_to_slot`: (mul_bid, mul_idx) -> (local_slot, val_op, count_op, bl_bid, bl_idx)
      - `reg_to_cand_slot`: reg_index -> local_slot (for all loads/moves of candidate slots)
    """
    build_list_1: dict[int, tuple[int, int, Operand]] = {}
    for blk in fn.blocks:
        for op_idx, mop in enumerate(blk.ops):
            if (
                mop.kind == "build_list"
                and isinstance(mop.dst, Reg)
                and len(mop.args) == 1
                and reg_uses.get(mop.dst.index, 0) == 1
            ):
                build_list_1[mop.dst.index] = (blk.block_id, op_idx, mop.args[0])

    # Identify `binop(MUL)` sites where one operand is a single-use 1-element `build_list([val])`.
    mul_repeat_by_reg: dict[int, tuple[int, int, int, Operand, Operand, int, int]] = {}
    for blk in fn.blocks:
        for op_idx, mop in enumerate(blk.ops):
            if (
                mop.kind == "binop"
                and isinstance(mop.dst, Reg)
                and int(mop.args[0]) == int(BinOp.MUL)
                and reg_uses.get(mop.dst.index, 0) == 1
            ):
                lhs, rhs = mop.args[1], mop.args[2]
                if isinstance(lhs, Reg) and lhs.index in build_list_1:
                    bl_bid, bl_idx, val_op = build_list_1[lhs.index]
                    mul_repeat_by_reg[mop.dst.index] = (
                        blk.block_id,
                        op_idx,
                        mop.dst.index,
                        val_op,
                        rhs,
                        bl_bid,
                        bl_idx,
                    )
                elif isinstance(rhs, Reg) and rhs.index in build_list_1:
                    bl_bid, bl_idx, val_op = build_list_1[rhs.index]
                    mul_repeat_by_reg[mop.dst.index] = (
                        blk.block_id,
                        op_idx,
                        mop.dst.index,
                        val_op,
                        lhs,
                        bl_bid,
                        bl_idx,
                    )
            elif mop.kind == "move" and isinstance(mop.dst, Reg) and isinstance(mop.args[0], Reg):
                if mop.args[0].index in mul_repeat_by_reg and reg_uses.get(mop.dst.index, 0) == 1:
                    mul_repeat_by_reg[mop.dst.index] = mul_repeat_by_reg[mop.args[0].index]

    if not mul_repeat_by_reg:
        return {}, {}, {}

    # Collect all stores per local slot that receives at least one `[val] * n` expression.
    slot_all_stores: dict[int, list[Operand]] = {}
    slot_repeat_sites: dict[int, list[tuple[int, int, int, Operand, Operand, int, int]]] = {}
    for blk in fn.blocks:
        for mop in blk.ops:
            if mop.kind == "store_local":
                slot = int(mop.args[0])
                val_op = mop.args[1]
                slot_all_stores.setdefault(slot, []).append(val_op)
                if isinstance(val_op, Reg) and val_op.index in mul_repeat_by_reg:
                    slot_repeat_sites.setdefault(slot, []).append(mul_repeat_by_reg[val_op.index])

    # Pre-index safe `get_iter` positions belonging to resize-free candidate `for x in seq:` loops.
    safe_buf_get_iters: set[tuple[int, int]] = set()
    unsafe_buf_get_iters: dict[tuple[int, int], str] = {}
    for _lbid, (init_bid, gi_idx, _buf_op, _bslot, unsafe_reason, _unmut_reason, _islot, _ebid, _yreg) in cand_buf_loops.items():
        if unsafe_reason is None:
            safe_buf_get_iters.add((init_bid, gi_idx))
        else:
            unsafe_buf_get_iters[(init_bid, gi_idx)] = unsafe_reason

    slot_sites: dict[int, list[tuple[int, int, int, Operand, Operand, int, int]]] = {}
    mul_op_to_slot: dict[tuple[int, int], tuple[int, Operand, Operand, int, int]] = {}
    reg_to_cand_slot: dict[int, int] = {}

    for slot, sites in sorted(slot_repeat_sites.items()):
        if slot < fn.param_count:
            ft.list_demotions.append(_demote_hint(slot, "assigned to parameter slot"))
            continue
        if slot in fn.cellified_locals:
            ft.list_demotions.append(_demote_hint(slot, "captured in closure cell"))
            continue
        all_stores = slot_all_stores.get(slot, [])
        if any(not (isinstance(v, Reg) and v.index in mul_repeat_by_reg) for v in all_stores):
            ft.list_demotions.append(_demote_hint(slot, "reassigned from non-'[val] * n' expression"))
            continue

        # Collect all SSA Regs loaded from `slot` (including single-reg moves).
        regs_of_slot: set[int] = set()
        for blk in fn.blocks:
            for mop in blk.ops:
                if mop.kind == "load_local" and int(mop.args[0]) == slot and isinstance(mop.dst, Reg):
                    regs_of_slot.add(mop.dst.index)
                elif mop.kind == "move" and isinstance(mop.dst, Reg) and isinstance(mop.args[0], Reg):
                    if mop.args[0].index in regs_of_slot:
                        regs_of_slot.add(mop.dst.index)

        # Verify every single use of every reg in `regs_of_slot` is strictly non-escaping & whitelisted.
        demote_reason: str | None = None
        for blk in fn.blocks:
            if demote_reason is not None:
                break
            for op_idx, mop in enumerate(blk.ops):
                kind = mop.kind

                def _uses_slot_reg(obj: object) -> bool:
                    if isinstance(obj, Reg):
                        return obj.index in regs_of_slot
                    if isinstance(obj, (tuple, list)):
                        return any(_uses_slot_reg(x) for x in obj)
                    return False

                if not _uses_slot_reg(mop.args):
                    continue

                if kind == "move":
                    if isinstance(mop.dst, Reg):
                        continue
                    demote_reason = "crossed basic-block stack slot boundary"
                    break
                if kind == "index_get":
                    target_op, key_op = mop.args
                    if isinstance(target_op, Reg) and target_op.index in regs_of_slot and not _uses_slot_reg(key_op):
                        continue
                    demote_reason = "used as index operand"
                    break
                if kind == "index_set":
                    target_op, key_op, val_op = mop.args
                    if (
                        isinstance(target_op, Reg)
                        and target_op.index in regs_of_slot
                        and not _uses_slot_reg(key_op)
                        and not _uses_slot_reg(val_op)
                    ):
                        continue
                    demote_reason = "stored inside another container or used as index"
                    break
                if kind == "call_builtin":
                    bid_val, cargs = mop.args
                    if (
                        bid_val == int(BuiltinID.LEN)
                        and len(cargs) == 1
                        and isinstance(cargs[0], Reg)
                        and cargs[0].index in regs_of_slot
                    ):
                        continue
                    demote_reason = "passed to builtin call"
                    break
                if kind == "get_iter":
                    if (blk.block_id, op_idx) in safe_buf_get_iters:
                        continue
                    if (blk.block_id, op_idx) in unsafe_buf_get_iters:
                        demote_reason = f"iterated while unsafe ({unsafe_buf_get_iters[(blk.block_id, op_idx)]})"
                    else:
                        demote_reason = "iterated via dynamic iterator"
                    break
                if kind == "call_method":
                    recv_op, nid, cargs = mop.args
                    if (blk.block_id, op_idx) in ft.intrinsic_calls:
                        demote_reason = "passed to intrinsic call"
                        break
                    mname = module.id_to_name.get(int(nid), "")
                    if isinstance(recv_op, Reg) and recv_op.index in regs_of_slot and not _uses_slot_reg(cargs):
                        if mname == "append" and len(cargs) == 1:
                            continue
                        if mname == "pop" and len(cargs) == 0:
                            continue
                        if mname == "pop" and len(cargs) >= 1:
                            demote_reason = "'.pop(i)' with index argument"
                            break
                        if mname == "clear" and len(cargs) == 0:
                            continue
                        demote_reason = f"unsupported method '.{mname}()'"
                        break
                    demote_reason = "passed as method argument"
                    break
                if kind == "store_local":
                    demote_reason = "aliased to another local variable"
                    break
                if kind == "store_global":
                    demote_reason = "stored into global variable"
                    break
                if kind in ("call_user", "call_obj", "call_obj_kw", "call_obj_ex", "call_builtin_kw", "call_builtin_ex"):
                    demote_reason = "passed to helper or opaque call"
                    break
                if kind in ("build_list", "build_tuple", "build_dict", "build_set", "set_attr", "list_extend"):
                    demote_reason = "stored inside another container/object"
                    break
                demote_reason = f"used in '{kind}'"
                break

            if demote_reason is None:
                term = blk.terminator
                if term.kind == "branch":
                    # Truthiness check `if a:` is safe and non-escaping (`sp::buf_truthy`).
                    pass
                elif term.kind in ("return", "halt"):
                    if term.args and isinstance(term.args[0], Reg) and term.args[0].index in regs_of_slot:
                        demote_reason = "returned from function"
                elif term.kind == "raise":
                    if term.args and isinstance(term.args[0], Reg) and term.args[0].index in regs_of_slot:
                        demote_reason = "raised as exception"

        if demote_reason is not None:
            ft.list_demotions.append(_demote_hint(slot, demote_reason))
            continue

        slot_sites[slot] = sites
        for mul_bid, mul_idx, _mul_dst, val_op, count_op, bl_bid, bl_idx in sites:
            mul_op_to_slot[(mul_bid, mul_idx)] = (slot, val_op, count_op, bl_bid, bl_idx)
        for r_idx in regs_of_slot:
            reg_to_cand_slot[r_idx] = slot

    return slot_sites, mul_op_to_slot, reg_to_cand_slot


def _compute_readonly_pure(
    module: MidModule,
    fn: MidFunction,
    ft: FunctionTypes,
    reg_from_local: dict[int, int],
) -> bool:
    """Return True iff `fn` cannot mutate caller buffers/state or enter try/finally unwinding."""
    if fn.func_id is None or fn.try_regions:
        return False
    has_unmut_buf_param = False
    for p_idx in range(fn.param_count):
        pty = ft.param_types[p_idx]
        if pty == ValType.ANY:
            return False
        if pty in BUF_VAL_TYPES:
            if p_idx not in fn.deep_unmut_locals:
                return False
            has_unmut_buf_param = True
    if not has_unmut_buf_param:
        return False

    def op_type(opnd: Operand) -> ValType:
        return ft.reg_types[opnd.index] if isinstance(opnd, Reg) else ft.slot_types[opnd.index]

    const_str_regs = {
        mop.dst.index
        for blk in fn.blocks
        for mop in blk.ops
        if mop.kind == "const_str" and isinstance(mop.dst, Reg)
    }
    side_effect_builtins = {
        int(BuiltinID.PRINT),
        int(BuiltinID.INPUT),
        int(BuiltinID.OPEN),
        int(BuiltinID.SETATTR),
        int(BuiltinID.SYS_EXIT),
        int(BuiltinID.OS_SYSTEM),
        int(BuiltinID.RANDOM_RANDOM),
        int(BuiltinID.RANDOM_RANDINT),
    }

    for blk in fn.blocks:
        for op_idx, mop in enumerate(blk.ops):
            kind = mop.kind
            if kind in (
                "store_global",
                "store_attr",
                "list_extend",
                "dict_merge",
                "dict_update",
                "call_user",
                "call_obj_kw",
                "call_obj_ex",
                "call_builtin_kw",
                "call_builtin_ex",
            ):
                return False
            if kind == "call_obj":
                if (blk.block_id, op_idx) not in ft.intrinsic_calls:
                    return False
                cname = ft.intrinsic_calls[(blk.block_id, op_idx)]
                if cname in ("std.sort", "std.fill"):
                    return False
            elif kind == "call_method":
                if (blk.block_id, op_idx) in ft.intrinsic_calls:
                    cname = ft.intrinsic_calls[(blk.block_id, op_idx)]
                    if cname in ("std.sort", "std.fill"):
                        return False
                    continue
                recv_op, nid, _cargs = mop.args
                recv_t = op_type(recv_op)
                if recv_t in LIST_VAL_TYPES:
                    continue
                mname = module.id_to_name.get(int(nid), "")
                recv_slot = reg_from_local.get(recv_op.index) if isinstance(recv_op, Reg) else None
                if (
                    recv_t in BUF_VAL_TYPES
                    and recv_slot is not None
                    and recv_slot >= fn.param_count
                    and mname in (_RESIZING_BUF_METHODS | {"sort", "fill"})
                ):
                    continue
                return False
            elif kind == "index_set":
                target_op = mop.args[0]
                t_ty = op_type(target_op)
                if t_ty in LIST_VAL_TYPES:
                    continue
                t_slot = reg_from_local.get(target_op.index) if isinstance(target_op, Reg) else None
                if t_ty in BUF_VAL_TYPES and t_slot is not None and t_slot >= fn.param_count:
                    continue
                return False
            elif kind == "call_builtin":
                bid_val, cargs = mop.args
                if bid_val in side_effect_builtins:
                    return False
                is_const_float_lit = (
                    bid_val == int(BuiltinID.FLOAT)
                    and len(cargs) == 1
                    and isinstance(cargs[0], Reg)
                    and cargs[0].index in const_str_regs
                )
                if not is_const_float_lit and any(op_type(a) == ValType.ANY for a in cargs):
                    return False
    return True


def _analyze_buf_loops_and_bce(
    module: MidModule,
    fn: MidFunction,
    ft: FunctionTypes,
    cand_buf_loops: dict[int, tuple[int, int, Operand, int | None, str | None, str | None, int, int, Reg]],
    reg_from_local: dict[int, int],
    *,
    bounds_check: bool = True,
) -> None:
    """Finalize proven unboxed `for x in seq:` loops and sound `for i in range(len(seq)):` / `range(n)` BCE sites."""
    ft.reg_from_local = dict(reg_from_local)

    def op_type(opnd: Operand) -> ValType:
        return ft.reg_types[opnd.index] if isinstance(opnd, Reg) else ft.slot_types[opnd.index]

    def resolve_local_slot(opnd: Operand) -> int | None:
        if isinstance(opnd, Reg):
            return reg_from_local.get(opnd.index)
        return None

    mut_buf_params: list[int] = [
        p_idx
        for p_idx in range(fn.param_count)
        if ft.param_types[p_idx] in BUF_VAL_TYPES and p_idx not in fn.deep_unmut_locals
    ]
    alias_dependent_params: set[int] = set()

    def _slot_needs_alias_guard(slot: int | None) -> bool:
        return slot is not None and slot < fn.param_count and bool(mut_buf_params)

    # 1. Finalize proven `for x in typed_buf / unboxed_list:` loops (re-checked with finalized types).
    for loop_bid, (
        init_bid,
        gi_idx,
        buf_op,
        buf_slot,
        unsafe_reason,
        _unmut_reason,
        iter_slot,
        exit_bid,
        yield_reg,
    ) in cand_buf_loops.items():
        bty = op_type(buf_op)
        if bty not in SEQ_VAL_TYPES:
            continue
        loop_blk = fn.blocks[loop_bid]
        body_bid = loop_blk.terminator.args[3]
        loop_blocks = _collect_loop_blocks(fn, loop_bid, body_bid, exit_bid)
        if unsafe_reason is None:
            unsafe_reason = _buf_loop_safety_reason(
                module, fn, ft, buf_slot, loop_blocks, reg_from_local=reg_from_local, check_types=True
            )
        if unsafe_reason is None:
            ft.unboxed_buf_loops[loop_bid] = BufLoopInfo(
                init_block_id=init_bid,
                get_iter_op_index=gi_idx,
                loop_block_id=loop_bid,
                iter_slot=iter_slot,
                buf_operand=buf_op,
                buf_type=bty,
                exit_block_id=exit_bid,
                yield_reg=yield_reg,
                buf_local_slot=buf_slot,
            )
            if (
                buf_slot is not None
                and buf_slot in fn.deep_unmut_locals
                and bty in BUF_VAL_TYPES
                and not _slot_needs_alias_guard(buf_slot)
            ):
                ft.unmut_buf_loop_restrict.add(loop_bid)
            ft.bce_notes.append(f"loop bb{loop_bid}: unboxed buffer iteration + BCE active ({bty.value})")
            continue
        if (
            buf_slot is not None
            and buf_slot in fn.deep_unmut_locals
            and bty in BUF_VAL_TYPES
        ):
            unmut_reason = _buf_loop_safety_reason(
                module,
                fn,
                ft,
                buf_slot,
                loop_blocks,
                reg_from_local=reg_from_local,
                check_types=True,
                allow_unmut_non_alias=True,
            )
            if unmut_reason is None:
                info = BufLoopInfo(
                    init_block_id=init_bid,
                    get_iter_op_index=gi_idx,
                    loop_block_id=loop_bid,
                    iter_slot=iter_slot,
                    buf_operand=buf_op,
                    buf_type=bty,
                    exit_block_id=exit_bid,
                    yield_reg=yield_reg,
                    buf_local_slot=buf_slot,
                )
                if _slot_needs_alias_guard(buf_slot):
                    ft.unmut_buf_loops[loop_bid] = info
                    alias_dependent_params.add(buf_slot)
                    ft.bce_notes.append(
                        f"loop bb{loop_bid}: unmut unboxed buffer iteration + BCE active (alias-guarded {bty.value})"
                    )
                else:
                    ft.unboxed_buf_loops[loop_bid] = info
                    ft.unmut_buf_loop_restrict.add(loop_bid)
                    ft.bce_notes.append(
                        f"loop bb{loop_bid}: unmut unboxed buffer iteration + BCE active ({bty.value})"
                    )
                continue
        ft.bce_notes.append(f"loop bb{loop_bid}: buffer iteration kept checked ({unsafe_reason})")

    # 2. Track reg -> [(seq_slot, def_block_id, def_op_idx, via_local)] for `len(seq)`, `len(seq) - k`,
    #    and construction-length variables `n` from `seq = IntArray(n, ...)` / `seq = [val] * n`.
    reg_const_int: dict[int, int] = dict(fn.const_ints)
    reg_len_srcs: dict[int, list[tuple[int, int, int, bool]]] = {}
    local_store_counts: dict[int, int] = {}
    local_single_store_loc: dict[int, tuple[int, int]] = {}
    local_len_of: dict[int, set[int]] = {}
    # Map constructor-result Reg -> length local slot (`IntArray(n, ...)`, `[val] * n`).
    ctor_len_slot: dict[int, int] = {}

    for blk in fn.blocks:
        for op_idx, mop in enumerate(blk.ops):
            if mop.kind == "call_builtin" and isinstance(mop.dst, Reg):
                bid_val, cargs = mop.args
                if bid_val == int(BuiltinID.LEN) and len(cargs) == 1 and isinstance(cargs[0], Reg):
                    src_local = reg_from_local.get(cargs[0].index)
                    if src_local is not None and ft.local_types[src_local] in SEQ_VAL_TYPES:
                        reg_len_srcs[mop.dst.index] = [(src_local, blk.block_id, op_idx, False)]
            elif mop.kind in ("call_obj", "call_method") and (blk.block_id, op_idx) in ft.intrinsic_calls:
                cname = ft.intrinsic_calls[(blk.block_id, op_idx)]
                if cname in ("std.IntArray", "std.FloatArray", "std.ByteBuffer") and isinstance(mop.dst, Reg):
                    cargs = mop.args[1] if mop.kind == "call_obj" else mop.args[2]
                    if len(cargs) in (1, 2) and op_type(cargs[0]) == ValType.INT64:
                        n_slot = resolve_local_slot(cargs[0])
                        if n_slot is not None:
                            ctor_len_slot[mop.dst.index] = n_slot
            elif (blk.block_id, op_idx) in ft.list_repeat_ops and isinstance(mop.dst, Reg):
                _val_op, count_op, _lty = ft.list_repeat_ops[(blk.block_id, op_idx)]
                n_slot = resolve_local_slot(count_op)
                if n_slot is not None:
                    ctor_len_slot[mop.dst.index] = n_slot
            elif mop.kind == "binop" and isinstance(mop.dst, Reg):
                bop, lhs, rhs = mop.args
                if (
                    bop == int(BinOp.SUB)
                    and isinstance(lhs, Reg)
                    and lhs.index in reg_len_srcs
                    and isinstance(rhs, Reg)
                    and reg_const_int.get(rhs.index, -1) >= 0
                ):
                    reg_len_srcs[mop.dst.index] = list(reg_len_srcs[lhs.index])
            elif mop.kind == "move" and isinstance(mop.dst, Reg) and isinstance(mop.args[0], Reg):
                if mop.args[0].index in reg_len_srcs:
                    reg_len_srcs[mop.dst.index] = list(reg_len_srcs[mop.args[0].index])
                if mop.args[0].index in ctor_len_slot:
                    ctor_len_slot[mop.dst.index] = ctor_len_slot[mop.args[0].index]
            elif mop.kind == "store_local":
                slot = int(mop.args[0])
                local_store_counts[slot] = local_store_counts.get(slot, 0) + 1
                local_single_store_loc[slot] = (blk.block_id, op_idx)
                val_op = mop.args[1]
                if isinstance(val_op, Reg) and val_op.index in reg_len_srcs:
                    for src_local, _db, _di, _vl in reg_len_srcs[val_op.index]:
                        local_len_of.setdefault(slot, set()).add(src_local)
                if (
                    isinstance(val_op, Reg)
                    and val_op.index in ctor_len_slot
                    and ft.local_types[slot] in SEQ_VAL_TYPES
                ):
                    n_slot = ctor_len_slot[val_op.index]
                    local_len_of.setdefault(n_slot, set()).add(slot)

    # Second pass: resolve `n = len(arr); for i in range(n):`, `for i in range(n - k):`,
    # and `arr = IntArray(n, 0); for i in range(n):` when `n` is never reassigned.
    for blk in fn.blocks:
        for op_idx, mop in enumerate(blk.ops):
            if mop.kind == "load_local" and isinstance(mop.dst, Reg):
                slot = int(mop.args[0])
                n_writes = local_store_counts.get(slot, 0)
                is_readonly_n = (slot < fn.param_count and n_writes == 0) or (slot >= fn.param_count and n_writes == 1)
                if is_readonly_n and slot in local_len_of:
                    entries = [
                        (buf_slot, blk.block_id, op_idx, True)
                        for buf_slot in sorted(local_len_of[slot])
                    ]
                    if entries:
                        reg_len_srcs[mop.dst.index] = entries
            elif mop.kind == "binop" and isinstance(mop.dst, Reg):
                bop, lhs, rhs = mop.args
                if (
                    bop == int(BinOp.SUB)
                    and isinstance(lhs, Reg)
                    and lhs.index in reg_len_srcs
                    and isinstance(rhs, Reg)
                    and reg_const_int.get(rhs.index, -1) >= 0
                ):
                    reg_len_srcs[mop.dst.index] = list(reg_len_srcs[lhs.index])

    all_block_ids = {b.block_id for b in fn.blocks}

    const_str_regs_all: set[int] = {
        mop.dst.index
        for blk in fn.blocks
        for mop in blk.ops
        if mop.kind == "const_str" and isinstance(mop.dst, Reg)
    }

    def _no_mutation_between(
        buf_slot: int,
        init_bid: int,
        start_idx: int,
        end_idx: int,
        *,
        allow_unmut_non_alias: bool = False,
    ) -> bool:
        is_unmut_buf = (
            allow_unmut_non_alias
            and buf_slot in fn.deep_unmut_locals
            and 0 <= buf_slot < len(ft.local_types)
            and ft.local_types[buf_slot] in BUF_VAL_TYPES
        )
        blk = fn.blocks[init_bid]
        for idx in range(start_idx + 1, end_idx):
            mop = blk.ops[idx]
            if mop.kind == "store_local" and int(mop.args[0]) == buf_slot:
                return False
            if mop.kind == "index_set":
                target_op, key_op, _val_op = mop.args
                if op_type(key_op) != ValType.INT64 or op_type(target_op) == ValType.ANY:
                    if (
                        is_unmut_buf
                        and op_type(target_op) in SEQ_VAL_TYPES
                        and isinstance(target_op, Reg)
                        and reg_from_local.get(target_op.index) not in (None, buf_slot)
                    ):
                        continue
                    return False
            elif mop.kind == "index_get":
                target_op, key_op = mop.args
                if op_type(target_op) == ValType.ANY or op_type(key_op) == ValType.ANY:
                    return False
            elif mop.kind == "binop":
                bop = int(mop.args[0])
                if bop in INPLACE_BINOPS and op_type(mop.args[1]) not in (ValType.INT64, ValType.DOUBLE, ValType.BOOL):
                    if (
                        is_unmut_buf
                        and op_type(mop.args[1]) in SEQ_VAL_TYPES
                        and isinstance(mop.args[1], Reg)
                        and reg_from_local.get(mop.args[1].index) not in (None, buf_slot)
                    ):
                        continue
                    return False
            elif mop.kind == "call_method" and (init_bid, idx) not in ft.intrinsic_calls:
                recv_op, nid, _cargs = mop.args
                mname = module.id_to_name.get(int(nid), "")
                if mname in _RESIZING_BUF_METHODS or op_type(recv_op) == ValType.ANY:
                    if (
                        is_unmut_buf
                        and mname in _RESIZING_BUF_METHODS
                        and op_type(recv_op) in SEQ_VAL_TYPES
                        and isinstance(recv_op, Reg)
                        and reg_from_local.get(recv_op.index) not in (None, buf_slot)
                    ):
                        continue
                    return False
            elif mop.kind in ("call_obj", "call_obj_kw", "call_obj_ex", "call_user"):
                if (init_bid, idx) not in ft.intrinsic_calls:
                    return False
            elif mop.kind in ("call_builtin_kw", "call_builtin_ex"):
                return False
            elif mop.kind == "call_builtin":
                bid_val, cargs = mop.args
                is_const_float_lit = (
                    bid_val == int(BuiltinID.FLOAT)
                    and len(cargs) == 1
                    and isinstance(cargs[0], Reg)
                    and cargs[0].index in const_str_regs_all
                )
                if (
                    not is_const_float_lit
                    and bid_val != int(BuiltinID.LEN)
                    and any(op_type(a) == ValType.ANY for a in cargs)
                ):
                    return False
        return True

    # 3. Detect sound BCE on `for i in range(len(seq)):` / `range(c, len(seq))` / `range(n)` loops (c >= 0).
    for rl in fn.range_loops:
        if rl.loop_block_id not in ft.unboxed_range_loops:
            continue
        loop_blk = fn.blocks[rl.loop_block_id]
        _iter_slot_op, yield_reg, item_slot, body_bid, exit_bid = loop_blk.terminator.args
        len_entries: list[tuple[int, int, int, bool]] | None = None
        if len(rl.arg_operands) == 1 and isinstance(rl.arg_operands[0], Reg):
            len_entries = reg_len_srcs.get(rl.arg_operands[0].index)
        elif len(rl.arg_operands) == 2:
            a0, a1 = rl.arg_operands
            if (
                isinstance(a0, Reg)
                and reg_const_int.get(a0.index, -1) >= 0
                and isinstance(a1, Reg)
            ):
                len_entries = reg_len_srcs.get(a1.index)
        if not len_entries:
            continue

        loop_blocks = _collect_loop_blocks(fn, rl.loop_block_id, body_bid, exit_bid)
        safe_buf_slots: set[int] = set()
        alias_safe_buf_slots: set[int] = set()

        def _check_len_entry(
            bounded_buf_slot: int,
            def_bid: int,
            def_idx: int,
            via_local: bool,
            *,
            allow_unmut_non_alias: bool,
        ) -> str | None:
            unsafe_reason = _buf_loop_safety_reason(
                module,
                fn,
                ft,
                bounded_buf_slot,
                loop_blocks,
                reg_from_local=reg_from_local,
                check_types=True,
                allow_unmut_non_alias=allow_unmut_non_alias,
            )
            if unsafe_reason is not None:
                return unsafe_reason
            if via_local:
                writes = local_store_counts.get(bounded_buf_slot, 0)
                if bounded_buf_slot < fn.param_count:
                    if writes > 0:
                        return "buffer reassigned in function; cached len may be stale"
                else:
                    store_loc = local_single_store_loc.get(bounded_buf_slot)
                    if writes != 1 or store_loc is None:
                        return "buffer reassigned in function; cached len may be stale"
                    s_bid, s_idx = store_loc
                    if s_bid != 0 and not (s_bid == rl.init_block_id and s_idx < rl.init_op_index):
                        return "local buffer definition does not dominate loop"
                fn_unsafe = _buf_loop_safety_reason(
                    module,
                    fn,
                    ft,
                    bounded_buf_slot,
                    all_block_ids,
                    reg_from_local=reg_from_local,
                    ignore_store=(bounded_buf_slot >= fn.param_count),
                    check_types=True,
                    allow_unmut_non_alias=allow_unmut_non_alias,
                )
                if fn_unsafe is not None:
                    return f"cached len invalidated: {fn_unsafe}"
            else:
                if def_bid != rl.init_block_id or not _no_mutation_between(
                    bounded_buf_slot,
                    rl.init_block_id,
                    def_idx,
                    rl.init_op_index,
                    allow_unmut_non_alias=allow_unmut_non_alias,
                ):
                    return "buffer may change between len() and loop entry"
            return None

        for bounded_buf_slot, def_bid, def_idx, via_local in len_entries:
            err = _check_len_entry(
                bounded_buf_slot, def_bid, def_idx, via_local, allow_unmut_non_alias=False
            )
            if err is None:
                safe_buf_slots.add(bounded_buf_slot)
                continue
            if (
                bounded_buf_slot in fn.deep_unmut_locals
                and ft.local_types[bounded_buf_slot] in BUF_VAL_TYPES
            ):
                unmut_err = _check_len_entry(
                    bounded_buf_slot, def_bid, def_idx, via_local, allow_unmut_non_alias=True
                )
                if unmut_err is None:
                    if _slot_needs_alias_guard(bounded_buf_slot):
                        alias_safe_buf_slots.add(bounded_buf_slot)
                        alias_dependent_params.add(bounded_buf_slot)
                    else:
                        safe_buf_slots.add(bounded_buf_slot)
                    continue
            ft.bce_notes.append(f"loop bb{rl.loop_block_id}: BCE skipped ({err})")

        if not safe_buf_slots and not alias_safe_buf_slots:
            continue

        # Identify the loop index local slot (the first `store_local` in `body_bid` storing `yield_reg` or `item_slot`).
        idx_local_slot: int | None = None
        body_blk = fn.blocks[body_bid]
        for mop in body_blk.ops:
            if mop.kind == "store_local" and (mop.args[1] == yield_reg or mop.args[1] == item_slot):
                idx_local_slot = int(mop.args[0])
                break
        if idx_local_slot is None:
            continue
        # Ensure `idx_local_slot` is not mutated elsewhere inside the loop body.
        idx_mutated = False
        for bid in loop_blocks:
            for mop in fn.blocks[bid].ops:
                if mop.kind == "store_local" and int(mop.args[0]) == idx_local_slot:
                    if not (bid == body_bid and (mop.args[1] == yield_reg or mop.args[1] == item_slot)):
                        idx_mutated = True
                        break
            if idx_mutated:
                break
        if idx_mutated:
            ft.bce_notes.append(f"loop bb{rl.loop_block_id}: BCE skipped (loop index reassigned in body)")
            continue
        elided_count = 0
        alias_elided_count = 0
        guarded_buf_slots: set[int] = set()
        alias_guarded_buf_slots: set[int] = set()
        hoisted_slots: dict[int, bool] = {}  # buf_slot -> alias_guarded
        loop_writes_any_buf = any(
            (
                mop.kind == "index_set"
                or (
                    mop.kind in ("call_method", "call_obj")
                    and ft.intrinsic_calls.get((bid, oi)) in ("std.sort", "std.fill")
                )
            )
            for bid in loop_blocks
            for oi, mop in enumerate(fn.blocks[bid].ops)
        )
        for bid in loop_blocks:
            for op_idx, mop in enumerate(fn.blocks[bid].ops):
                if mop.kind in ("index_get", "index_set"):
                    target_op, key_op = mop.args[0], mop.args[1]
                    target_slot = resolve_local_slot(target_op)
                    if resolve_local_slot(key_op) != idx_local_slot or target_slot is None:
                        continue
                    if target_slot in safe_buf_slots:
                        ft.bce_elided_ops.add((bid, op_idx))
                        elided_count += 1
                        if ft.local_types[target_slot] in BUF_VAL_TYPES:
                            guarded_buf_slots.add(target_slot)
                            if mop.kind == "index_get" and target_slot in fn.deep_unmut_locals:
                                needs_restrict_guard = loop_writes_any_buf and _slot_needs_alias_guard(target_slot)
                                if needs_restrict_guard:
                                    alias_dependent_params.add(target_slot)
                                ft.unmut_hoisted_op_ptr[(bid, op_idx)] = (
                                    rl.loop_block_id,
                                    target_slot,
                                    needs_restrict_guard,
                                    True,
                                )
                                hoisted_slots[target_slot] = hoisted_slots.get(target_slot, False) or needs_restrict_guard
                    elif target_slot in alias_safe_buf_slots and mop.kind == "index_get":
                        ft.unmut_bce_ops.add((bid, op_idx))
                        alias_elided_count += 1
                        alias_guarded_buf_slots.add(target_slot)
                        ft.unmut_hoisted_op_ptr[(bid, op_idx)] = (
                            rl.loop_block_id,
                            target_slot,
                            True,
                            False,
                        )
                        hoisted_slots[target_slot] = True
        if hoisted_slots:
            ft.unmut_hoisted_buf_slots[rl.loop_block_id] = sorted(hoisted_slots.items())
        if elided_count > 0:
            if guarded_buf_slots:
                ft.bce_loop_guards[rl.loop_block_id] = (
                    rl.init_block_id,
                    exit_bid,
                    sorted(guarded_buf_slots),
                )
            ft.bce_notes.append(
                f"loop bb{rl.loop_block_id}: BCE active ({elided_count} checked accesses eliminated)"
            )
        if alias_elided_count > 0:
            if alias_guarded_buf_slots:
                ft.unmut_bce_loop_guards[rl.loop_block_id] = (
                    rl.init_block_id,
                    exit_bid,
                    sorted(alias_guarded_buf_slots),
                )
            ft.bce_notes.append(
                f"loop bb{rl.loop_block_id}: unmut BCE active ({alias_elided_count} alias-guarded accesses eliminated)"
            )

    # 3b. Determine post-call `refresh_buf_span` elision slots and entry-point alias guard pairs.
    has_typed_buf_resize = False
    for blk in fn.blocks:
        for op_idx, mop in enumerate(blk.ops):
            if mop.kind == "call_method" and (blk.block_id, op_idx) not in ft.intrinsic_calls:
                recv_op, nid, _cargs = mop.args
                mname = module.id_to_name.get(int(nid), "")
                if mname in _RESIZING_BUF_METHODS and op_type(recv_op) in BUF_VAL_TYPES:
                    has_typed_buf_resize = True
                    break
        if has_typed_buf_resize:
            break

    for slot in sorted(fn.deep_unmut_locals):
        if 0 <= slot < len(ft.local_types) and ft.local_types[slot] in BUF_VAL_TYPES:
            if not _slot_needs_alias_guard(slot):
                ft.unmut_skip_refresh_slots.add(slot)
            else:
                ft.unmut_alias_skip_refresh_slots.add(slot)
                if has_typed_buf_resize:
                    alias_dependent_params.add(slot)

    if alias_dependent_params and mut_buf_params:
        ft.alias_guard_pairs = [
            (u_idx, m_idx)
            for u_idx in sorted(alias_dependent_params)
            for m_idx in sorted(mut_buf_params)
            if u_idx != m_idx
        ]
        ft.needs_alias_guard = bool(ft.alias_guard_pairs)

    ft.readonly_pure = _compute_readonly_pure(module, fn, ft, reg_from_local)

    # 4. If caller opted into `@jit(bounds_check=False)`, elide all unboxed-sequence integer index checks.
    if not bounds_check:
        forced = 0
        for blk in fn.blocks:
            for op_idx, mop in enumerate(blk.ops):
                if mop.kind in ("index_get", "index_set"):
                    target_op, key_op = mop.args[0], mop.args[1]
                    if op_type(target_op) in SEQ_VAL_TYPES and op_type(key_op) == ValType.INT64:
                        if (blk.block_id, op_idx) not in ft.bce_elided_ops:
                            ft.bce_elided_ops.add((blk.block_id, op_idx))
                            forced += 1
        if forced > 0:
            ft.bce_notes.append(f"bounds_check=False: {forced} additional buffer accesses unchecked")


def _init_func_types(fn: MidFunction, *, escaped: bool, allow_int: bool) -> FunctionTypes:
    _ = allow_int
    ft = FunctionTypes(
        param_types=[ValType.ANY if escaped else ValType.UNINIT for _ in range(fn.param_count)],
        return_type=ValType.ANY if escaped else ValType.UNINIT,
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
    param_type_seeds: dict[int, list[ValType]] | None = None,
    intrinsic_globals: dict[str, str] | None = None,
    const_globals: dict[str, int | float | bool] | None = None,
    bounds_check: bool = True,
) -> ModuleTypes:
    """Run optimistic interprocedural fixed-point type inference over `MidModule`."""
    allow_int = _allow_unboxed_int_math(target, int_mode)
    allow_std_buf = _allow_std_buf_unbox(target)
    seeds = param_type_seeds or {}
    intr_by_name = intrinsic_globals or {}
    const_by_name = const_globals or {}
    # In pyext --int-mode=checked, pin all globals to ANY so arbitrary `init_globals`
    # dicts never trigger unboxing TypeErrors; keep unboxed numeric globals in fast-i64/checked-i64.
    pin_all_globals = target == "pyext" and int_mode == "checked"

    def is_pinned_global(nid: int) -> bool:
        return (
            pin_all_globals
            or nid in module.import_written_globals
            or module.id_to_name.get(nid, "") in _PINNED_ANY_GLOBALS
        )

    mtypes = ModuleTypes(target=target, int_mode=int_mode)
    nid_to_intrinsic: dict[int, str] = _infer_module_import_intrinsics(module)
    for nid in module.used_globals:
        gname = module.id_to_name.get(nid, "")
        if gname in const_by_name:
            cval = const_by_name[gname]
            mtypes.const_globals[nid] = cval
            if isinstance(cval, bool):
                mtypes.global_types[nid] = ValType.BOOL
            elif isinstance(cval, int):
                fits_i64 = -(1 << 63) <= cval <= (1 << 63) - 1
                mtypes.global_types[nid] = ValType.INT64 if (fits_i64 and allow_int) else ValType.ANY
            elif isinstance(cval, float):
                mtypes.global_types[nid] = ValType.DOUBLE
            else:
                mtypes.global_types[nid] = ValType.ANY
        else:
            mtypes.global_types[nid] = ValType.ANY if is_pinned_global(nid) else ValType.UNINIT
        if gname in intr_by_name:
            nid_to_intrinsic[nid] = intr_by_name[gname]

    mtypes.main_types = _init_func_types(module.main_func, escaped=False, allow_int=allow_int)
    mtypes.main_types.return_type = ValType.ANY

    for fid, fn in module.functions.items():
        if fid in seeds:
            seeded = list(seeds[fid])
            ft = FunctionTypes(
                param_types=seeded,
                return_type=ValType.UNINIT,
                local_types=[ValType.UNINIT for _ in range(fn.num_locals)],
                reg_types=[ValType.UNINIT for _ in range(fn.num_regs)],
                slot_types=[ValType.UNINIT for _ in range(fn.num_slots)],
            )
            for slot in fn.cellified_locals:
                if 0 <= slot < len(ft.local_types):
                    ft.local_types[slot] = ValType.ANY
            mtypes.func_types[fid] = ft
        else:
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
        eff_op = int(INPLACE_TO_BINOP.get(binop_id, binop_id))
        if eff_op in (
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
        if eff_op == int(BinOp.TRUEDIV):
            if lt in (ValType.INT64, ValType.DOUBLE, ValType.BOOL) and rt in (ValType.INT64, ValType.DOUBLE, ValType.BOOL):
                return ValType.DOUBLE
            return ValType.ANY
        if lt == ValType.DOUBLE and rt == ValType.DOUBLE:
            float_ops = (
                (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL), int(BinOp.MOD), int(BinOp.FLOORDIV))
                if target == "pyext"
                else (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL), int(BinOp.MOD), int(BinOp.FLOORDIV), int(BinOp.POW))
            )
            if eff_op in float_ops:
                return ValType.DOUBLE
            return ValType.ANY
        if (lt == ValType.DOUBLE and rt == ValType.INT64) or (lt == ValType.INT64 and rt == ValType.DOUBLE):
            if eff_op in (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL)):
                return ValType.DOUBLE
            return ValType.ANY
        if lt == ValType.INT64 and rt == ValType.INT64:
            if eff_op in (int(BinOp.BITAND), int(BinOp.BITOR), int(BinOp.BITXOR), int(BinOp.RSHIFT)):
                return ValType.INT64
            if eff_op == int(BinOp.MOD):
                return ValType.INT64 if allow_int else ValType.ANY
            if eff_op in (int(BinOp.ADD), int(BinOp.SUB), int(BinOp.MUL), int(BinOp.FLOORDIV), int(BinOp.LSHIFT)):
                return ValType.INT64 if allow_int else ValType.ANY
            if eff_op == int(BinOp.POW):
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

    # Pre-scan direct intrinsic calls in each function:
    # - `load_global(nid)` -> `call_obj` where `nid` is bound to a known std/hints/math intrinsic
    # - `load_global(nid)` where `nid` is bound to module `spacelang.std` / `spacelang.std.hints` / `math` -> `call_method`
    def _infer_intrinsic_return(canon: str, arg_ts: list[ValType]) -> ValType:
        if any(t == ValType.UNINIT for t in arg_ts):
            return ValType.UNINIT
        if canon == "std.IntArray":
            return ValType.INT_BUF if allow_std_buf else ValType.ANY
        if canon == "std.FloatArray":
            return ValType.FLOAT_BUF if allow_std_buf else ValType.ANY
        if canon == "std.ByteBuffer":
            return ValType.BYTE_BUF if allow_std_buf else ValType.ANY
        if canon in ("hints.likely", "hints.unlikely", "std.is_prime"):
            return ValType.BOOL
        if canon in ("std.popcount", "std.clz", "std.ctz", "std.gcd", "std.isqrt", "std.powmod", "std.argmin", "std.argmax", "std.lower_bound"):
            return ValType.INT64 if allow_int else ValType.ANY
        if canon in ("std.sum", "std.min", "std.max"):
            if len(arg_ts) == 1 and arg_ts[0] in BUF_VAL_TYPES:
                bt = buf_elem_type(arg_ts[0])
                if bt == ValType.INT64 and not allow_int:
                    return ValType.ANY
                return bt
            return ValType.ANY
        if canon == "std.dot":
            if len(arg_ts) == 2 and arg_ts[0] == arg_ts[1] and arg_ts[0] in (ValType.INT_BUF, ValType.FLOAT_BUF):
                bt = buf_elem_type(arg_ts[0])
                if bt == ValType.INT64 and not allow_int:
                    return ValType.ANY
                return bt
            return ValType.ANY
        if canon in ("std.sort", "std.fill"):
            return ValType.ANY
        if canon in ("math.sqrt", "math.sin", "math.cos", "math.tan", "math.fabs", "math.exp", "math.log"):
            return ValType.DOUBLE
        if canon in ("math.floor", "math.ceil"):
            return ValType.INT64 if allow_int else ValType.ANY
        return ValType.ANY

    all_funcs: list[tuple[MidFunction, FunctionTypes]] = [(module.main_func, mtypes.main_types)]
    for fid in sorted(module.functions):
        all_funcs.append((module.functions[fid], mtypes.func_types[fid]))

    # Resolve intrinsic call sites, dead setup ops, `unroll(N)` loops, candidate `for x in seq:` loops,
    # and strictly local `[val] * n` candidates per function.
    func_reg_from_local: dict[int | None, dict[int, int]] = {}
    func_cand_buf_loops: dict[
        int | None,
        dict[int, tuple[int, int, Operand, int | None, str | None, int, int, Reg]],
    ] = {}
    func_list_slot_sites: dict[int | None, dict[int, list[tuple[int, int, int, Operand, Operand, int, int]]]] = {}
    func_list_mul_to_slot: dict[int | None, dict[tuple[int, int], tuple[int, Operand, Operand, int, int]]] = {}
    func_list_reg_to_slot: dict[int | None, dict[int, int]] = {}
    func_list_demoted: dict[int | None, dict[int, str]] = {}

    for fn, ft in all_funcs:
        reg_uses = _count_reg_uses(fn)
        reg_from_local = _build_reg_local_map(fn)
        func_reg_from_local[fn.func_id] = reg_from_local

        # Track single-assignment local slots so function-local `import spacelang.std as std` /
        # `from spacelang.std import IntArray` also resolves cleanly.
        fn_local_store_counts: dict[int, int] = {}
        for blk in fn.blocks:
            for mop in blk.ops:
                if mop.kind == "store_local":
                    sl = int(mop.args[0])
                    fn_local_store_counts[sl] = fn_local_store_counts.get(sl, 0) + 1

        # Propagate intrinsic identities across SSA Regs, single-assignment locals, and per-block
        # stack-boundary Slots (handles branches inside intrinsic arguments, e.g. `math.sqrt(d if d > 0 else 0)`).
        reg_intr: dict[int, str] = {}
        local_intr: dict[int, str] = {}
        intr_setup_ops: list[tuple[int, int, int, int | None]] = []  # (bid, op_idx, dst_reg, base_reg)
        seen_reg_setup: set[tuple[int, int]] = set()
        slot_entry_intr: dict[int, dict[int, str | None]] = {blk.block_id: {} for blk in fn.blocks}
        slot_entry_moves: dict[int, dict[int, set[tuple[int, int, int | None]]]] = {
            blk.block_id: {} for blk in fn.blocks
        }

        def _lookup_intr(opnd: Operand, cur_slots: dict[int, str | None]) -> str | None:
            if isinstance(opnd, Reg):
                return reg_intr.get(opnd.index)
            return cur_slots.get(opnd.index)

        for _ in range(max(4, len(fn.blocks) * 2)):
            p_changed = False
            for blk in fn.blocks:
                cur_slots = dict(slot_entry_intr[blk.block_id])
                cur_moves: dict[int, set[tuple[int, int, int | None]]] = {
                    k: set(v) for k, v in slot_entry_moves[blk.block_id].items()
                }
                for op_idx, mop in enumerate(blk.ops):
                    if mop.kind == "import_module" and isinstance(mop.dst, Reg):
                        mod_id = int(mop.args[0])
                        mod_tag = (
                            "mod.std"
                            if mod_id == int(ModuleID.STD)
                            else ("mod.math" if mod_id == int(ModuleID.MATH) else None)
                        )
                        if mod_tag is not None and reg_intr.get(mop.dst.index) != mod_tag:
                            reg_intr[mop.dst.index] = mod_tag
                            p_changed = True
                        # Never add `import_module` to `intr_setup_ops` so module init side effects remain intact.
                    elif mop.kind == "load_global" and isinstance(mop.dst, Reg):
                        nid = int(mop.args[0])
                        if nid in nid_to_intrinsic:
                            if reg_intr.get(mop.dst.index) != nid_to_intrinsic[nid]:
                                reg_intr[mop.dst.index] = nid_to_intrinsic[nid]
                                p_changed = True
                            if (blk.block_id, op_idx) not in seen_reg_setup:
                                seen_reg_setup.add((blk.block_id, op_idx))
                                intr_setup_ops.append((blk.block_id, op_idx, mop.dst.index, None))
                    elif mop.kind == "store_local":
                        sl = int(mop.args[0])
                        if sl >= fn.param_count and sl not in fn.cellified_locals and fn_local_store_counts.get(sl, 0) == 1:
                            val_intr = _lookup_intr(mop.args[1], cur_slots)
                            if val_intr is not None and local_intr.get(sl) != val_intr:
                                local_intr[sl] = val_intr
                                p_changed = True
                    elif mop.kind == "load_local" and isinstance(mop.dst, Reg):
                        sl = int(mop.args[0])
                        if sl in local_intr:
                            if reg_intr.get(mop.dst.index) != local_intr[sl]:
                                reg_intr[mop.dst.index] = local_intr[sl]
                                p_changed = True
                            if (blk.block_id, op_idx) not in seen_reg_setup:
                                seen_reg_setup.add((blk.block_id, op_idx))
                                intr_setup_ops.append((blk.block_id, op_idx, mop.dst.index, None))
                    elif mop.kind == "get_attr" and isinstance(mop.dst, Reg):
                        base_intr = _lookup_intr(mop.args[0], cur_slots)
                        if base_intr in ("mod.std", "mod.hints", "mod.math"):
                            attr = module.id_to_name.get(int(mop.args[1]), "")
                            derived = (
                                "mod.hints"
                                if (base_intr == "mod.std" and attr == "hints")
                                else f"{base_intr.split('.', 1)[1]}.{attr}"
                            )
                            if reg_intr.get(mop.dst.index) != derived:
                                reg_intr[mop.dst.index] = derived
                                p_changed = True
                            base_r = mop.args[0].index if isinstance(mop.args[0], Reg) else None
                            if (blk.block_id, op_idx) not in seen_reg_setup:
                                seen_reg_setup.add((blk.block_id, op_idx))
                                intr_setup_ops.append((blk.block_id, op_idx, mop.dst.index, base_r))
                    elif mop.kind == "move" and mop.dst is not None:
                        src_intr = _lookup_intr(mop.args[0], cur_slots)
                        if isinstance(mop.dst, Slot):
                            sidx = mop.dst.index
                            cur_slots[sidx] = src_intr
                            if src_intr is not None:
                                src_r = mop.args[0].index if isinstance(mop.args[0], Reg) else None
                                mv_set = set(cur_moves.get(mop.args[0].index, set())) if isinstance(mop.args[0], Slot) else set()
                                mv_set.add((blk.block_id, op_idx, src_r))
                                cur_moves[sidx] = mv_set
                            else:
                                cur_moves.pop(sidx, None)
                        elif isinstance(mop.dst, Reg) and src_intr is not None:
                            if reg_intr.get(mop.dst.index) != src_intr:
                                reg_intr[mop.dst.index] = src_intr
                                p_changed = True
                            src_r = mop.args[0].index if isinstance(mop.args[0], Reg) else None
                            if (blk.block_id, op_idx) not in seen_reg_setup:
                                seen_reg_setup.add((blk.block_id, op_idx))
                                intr_setup_ops.append((blk.block_id, op_idx, mop.dst.index, src_r))
                    elif isinstance(mop.dst, Slot):
                        cur_slots[mop.dst.index] = None
                        cur_moves.pop(mop.dst.index, None)

                if blk.terminator.kind == "for_iter":
                    item_slot = blk.terminator.args[2]
                    if isinstance(item_slot, Slot):
                        cur_slots[item_slot.index] = None
                        cur_moves.pop(item_slot.index, None)

                for succ in blk.succs:
                    s_map = slot_entry_intr[succ]
                    m_map = slot_entry_moves[succ]
                    for sidx in range(fn.blocks[succ].entry_depth):
                        val = cur_slots.get(sidx, None)
                        if sidx not in s_map:
                            s_map[sidx] = val
                            if val is not None:
                                m_map[sidx] = set(cur_moves.get(sidx, set()))
                            p_changed = True
                        elif s_map[sidx] is not None:
                            if s_map[sidx] != val:
                                s_map[sidx] = None
                                m_map.pop(sidx, None)
                                p_changed = True
                            else:
                                extra = cur_moves.get(sidx, set())
                                if not extra.issubset(m_map.get(sidx, set())):
                                    m_map.setdefault(sidx, set()).update(extra)
                                    p_changed = True
            if not p_changed:
                break

        if reg_intr:
            # Resolve intrinsic calls & collect elidable setup moves / regs.
            elided_reg_uses: dict[int, int] = {}
            elided_move_ops: set[tuple[int, int]] = set()
            for blk in fn.blocks:
                cur_slots = dict(slot_entry_intr[blk.block_id])
                cur_moves = {k: set(v) for k, v in slot_entry_moves[blk.block_id].items()}
                for op_idx, mop in enumerate(blk.ops):
                    if mop.kind == "move" and isinstance(mop.dst, Slot):
                        sidx = mop.dst.index
                        src_intr = _lookup_intr(mop.args[0], cur_slots)
                        cur_slots[sidx] = src_intr
                        if src_intr is not None:
                            src_r = mop.args[0].index if isinstance(mop.args[0], Reg) else None
                            mv_set = set(cur_moves.get(mop.args[0].index, set())) if isinstance(mop.args[0], Slot) else set()
                            mv_set.add((blk.block_id, op_idx, src_r))
                            cur_moves[sidx] = mv_set
                        else:
                            cur_moves.pop(sidx, None)
                        continue
                    elif isinstance(mop.dst, Slot):
                        cur_slots[mop.dst.index] = None
                        cur_moves.pop(mop.dst.index, None)

                    cname: str | None = None
                    cargs: tuple[Operand, ...] = ()
                    if mop.kind == "call_obj":
                        cname = _lookup_intr(mop.args[0], cur_slots)
                        cargs = mop.args[1]
                    elif mop.kind == "call_method":
                        base_intr = _lookup_intr(mop.args[0], cur_slots)
                        mname = module.id_to_name.get(int(mop.args[1]), "")
                        cargs = mop.args[2]
                        if base_intr == "mod.std":
                            cname = f"std.{mname}"
                        elif base_intr == "mod.hints":
                            cname = f"hints.{mname}"
                        elif base_intr == "mod.math":
                            cname = f"math.{mname}"

                    allowed_arities = _SUPPORTED_INTRINSIC_ARITIES.get(cname or "")
                    if cname is not None and allowed_arities is not None and len(cargs) in allowed_arities:
                        ft.intrinsic_calls[(blk.block_id, op_idx)] = cname
                        target_op = mop.args[0]
                        if isinstance(target_op, Reg):
                            elided_reg_uses[target_op.index] = elided_reg_uses.get(target_op.index, 0) + 1
                        elif isinstance(target_op, Slot):
                            for mbid, moidx, msrc_r in cur_moves.get(target_op.index, set()):
                                if (mbid, moidx) not in elided_move_ops:
                                    elided_move_ops.add((mbid, moidx))
                                    ft.elided_ops.add((mbid, moidx))
                                    if msrc_r is not None:
                                        elided_reg_uses[msrc_r] = elided_reg_uses.get(msrc_r, 0) + 1

            # Mark setup `load_global` / `load_local` / `get_attr` / `move` (to Reg) ops whose outputs
            # are ONLY consumed by resolved intrinsics.
            elide_changed = True
            while elide_changed:
                elide_changed = False
                for bid, op_idx, dst_r, base_r in intr_setup_ops:
                    if (bid, op_idx) in ft.elided_ops:
                        continue
                    total_u = reg_uses.get(dst_r, 0)
                    if total_u > 0 and elided_reg_uses.get(dst_r, 0) == total_u:
                        ft.elided_ops.add((bid, op_idx))
                        if base_r is not None:
                            elided_reg_uses[base_r] = elided_reg_uses.get(base_r, 0) + 1
                        elide_changed = True

            # Detect `for i in unroll(N):` loops (turns `hints.unroll(N)` into an unboxed range loop + unroll pragma!).
            existing_range_bids = {rl.loop_block_id for rl in fn.range_loops}
            for blk in fn.blocks:
                if blk.terminator.kind != "for_iter" or blk.ops or blk.block_id in existing_range_bids:
                    continue
                iter_slot_op, yield_reg, _item_slot, _body_bid, exit_bid = blk.terminator.args
                if not isinstance(iter_slot_op, Slot):
                    continue
                iter_slot = iter_slot_op.index
                for pbid in blk.preds:
                    pblk = fn.blocks[pbid]
                    if pblk.terminator.kind != "jump" or pblk.terminator.args[0] != blk.block_id or len(pblk.ops) < 3:
                        continue
                    op_move = pblk.ops[-1]
                    op_iter = pblk.ops[-2]
                    op_unroll = pblk.ops[-3]
                    unroll_idx = len(pblk.ops) - 3
                    if (
                        ft.intrinsic_calls.get((pbid, unroll_idx)) == "hints.unroll"
                        and op_unroll.kind in ("call_obj", "call_method")
                        and isinstance(op_unroll.dst, Reg)
                        and op_iter.kind == "get_iter"
                        and op_iter.args[0] == op_unroll.dst
                        and isinstance(op_iter.dst, Reg)
                        and op_move.kind == "move"
                        and isinstance(op_move.dst, Slot)
                        and op_move.dst.index == iter_slot
                        and op_move.args[0] == op_iter.dst
                        and reg_uses.get(op_unroll.dst.index, 0) == 1
                        and reg_uses.get(op_iter.dst.index, 0) == 1
                    ):
                        cargs = op_unroll.args[1] if op_unroll.kind == "call_obj" else op_unroll.args[2]
                        if len(cargs) == 1:
                            fn.range_loops.append(
                                RangeLoopInfo(
                                    init_block_id=pbid,
                                    init_op_index=unroll_idx,
                                    get_iter_op_index=len(pblk.ops) - 2,
                                    loop_block_id=blk.block_id,
                                    iter_slot=iter_slot,
                                    arg_operands=tuple(cargs),
                                    exit_block_id=exit_bid,
                                    yield_reg=yield_reg,
                                )
                            )
                            hint_n = fn.const_ints.get(cargs[0].index, 8) if isinstance(cargs[0], Reg) else 8
                            ft.unroll_loops[blk.block_id] = max(1, min(32, int(hint_n)))
                            existing_range_bids.add(blk.block_id)
                            break

        cand_bufs = _find_buf_loop_candidates(module, fn, ft, reg_from_local, reg_uses)
        func_cand_buf_loops[fn.func_id] = cand_bufs
        slot_sites, mul_to_slot, reg_to_slot = _find_list_repeat_candidates(
            module, fn, ft, reg_uses, cand_bufs
        )
        func_list_slot_sites[fn.func_id] = slot_sites
        func_list_mul_to_slot[fn.func_id] = mul_to_slot
        func_list_reg_to_slot[fn.func_id] = reg_to_slot
        func_list_demoted[fn.func_id] = {}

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

            # Map loop_block_id -> RangeLoopInfo / candidate BufLoop for fast check.
            range_by_loop: dict[int, RangeLoopInfo] = {rl.loop_block_id: rl for rl in fn.range_loops}
            cand_bufs = func_cand_buf_loops[fn.func_id]
            mul_to_slot = func_list_mul_to_slot[fn.func_id]
            reg_to_slot = func_list_reg_to_slot[fn.func_id]
            demoted_slots = func_list_demoted[fn.func_id]

            def _demote_list_slot(slot: int, reason: str) -> None:
                nonlocal changed
                if slot not in demoted_slots:
                    demoted_slots[slot] = reason
                if ft.local_types[slot] != ValType.ANY:
                    ft.local_types[slot] = ValType.ANY
                    changed = True

            for blk in fn.blocks:
                for op_idx, mop in enumerate(blk.ops):
                    kind = mop.kind
                    if kind == "const_int":
                        val = mop.args[0]
                        fits_i64 = -(1 << 63) <= val <= (1 << 63) - 1
                        if set_op_type(ft, mop.dst, ValType.INT64 if fits_i64 else ValType.ANY):
                            changed = True
                    elif kind == "index_get":
                        target_op, key_op = mop.args[0], mop.args[1]
                        target_t = get_op_type(ft, target_op)
                        key_t = get_op_type(ft, key_op)
                        if (
                            isinstance(target_op, Reg)
                            and target_op.index in reg_to_slot
                            and key_t not in (ValType.UNINIT, ValType.INT64)
                        ):
                            _demote_list_slot(
                                reg_to_slot[target_op.index],
                                f"non-int index access ({key_t.value})",
                            )
                        if target_t == ValType.UNINIT or key_t == ValType.UNINIT:
                            pass
                        elif target_t in SEQ_VAL_TYPES and key_t == ValType.INT64:
                            et = buf_elem_type(target_t)
                            if et == ValType.INT64 and not allow_int:
                                et = ValType.ANY
                            if set_op_type(ft, mop.dst, et):
                                changed = True
                        else:
                            if set_op_type(ft, mop.dst, ValType.ANY):
                                changed = True
                    elif kind == "index_set":
                        target_op, key_op, val_op = mop.args[0], mop.args[1], mop.args[2]
                        if isinstance(target_op, Reg) and target_op.index in reg_to_slot:
                            lslot = reg_to_slot[target_op.index]
                            if lslot not in demoted_slots:
                                lt = ft.local_types[lslot]
                                kt = get_op_type(ft, key_op)
                                vt = get_op_type(ft, val_op)
                                if kt not in (ValType.UNINIT, ValType.INT64):
                                    _demote_list_slot(lslot, f"non-int index assignment ({kt.value})")
                                elif lt in LIST_VAL_TYPES and vt != ValType.UNINIT:
                                    expected_et = buf_elem_type(lt)
                                    if vt != expected_et:
                                        _demote_list_slot(
                                            lslot,
                                            f"heterogeneous element write ({vt.value} into {lt.value})",
                                        )
                    elif kind in ("call_obj", "call_method") and (blk.block_id, op_idx) in ft.intrinsic_calls:
                        cname = ft.intrinsic_calls[(blk.block_id, op_idx)]
                        cargs = mop.args[1] if kind == "call_obj" else mop.args[2]
                        arg_ts = [get_op_type(ft, a) for a in cargs]
                        if mop.dst is not None and set_op_type(ft, mop.dst, _infer_intrinsic_return(cname, arg_ts)):
                            changed = True
                    elif kind == "call_method":
                        recv_op, nid, cargs = mop.args
                        mname = module.id_to_name.get(int(nid), "")
                        recv_t = get_op_type(ft, recv_op)
                        if isinstance(recv_op, Reg) and recv_op.index in reg_to_slot:
                            lslot = reg_to_slot[recv_op.index]
                            if lslot not in demoted_slots and mname == "append" and len(cargs) == 1:
                                lt = ft.local_types[lslot]
                                vt = get_op_type(ft, cargs[0])
                                if lt in LIST_VAL_TYPES and vt != ValType.UNINIT:
                                    expected_et = buf_elem_type(lt)
                                    if vt != expected_et:
                                        _demote_list_slot(
                                            lslot,
                                            f"heterogeneous .append({vt.value}) into {lt.value}",
                                        )
                        if mop.dst is not None:
                            if mname == "pop" and len(cargs) == 0 and recv_t in SEQ_VAL_TYPES:
                                et = buf_elem_type(recv_t)
                                if et == ValType.INT64 and not allow_int:
                                    et = ValType.ANY
                                if set_op_type(ft, mop.dst, et):
                                    changed = True
                            elif mname == "pop" and len(cargs) == 0 and recv_t == ValType.UNINIT:
                                pass
                            elif set_op_type(ft, mop.dst, ValType.ANY):
                                changed = True
                    elif kind in ("const_none", "const_str", "build_list", "build_tuple", "build_dict", "build_set", "build_slice", "concat", "get_iter", "list_extend", "dict_merge", "dict_update", "make_closure", "make_closure_legacy", "load_cell_ref", "load_deref", "import_module", "get_attr", "call_obj", "call_obj_kw", "call_obj_ex", "call_builtin_kw", "call_builtin_ex"):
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
                        if slot in func_list_slot_sites[fn.func_id] and ft.local_types[slot] == ValType.ANY:
                            _demote_list_slot(slot, "conflicting element types across assignments")
                    elif kind == "load_global":
                        nid = mop.args[0]
                        gt = mtypes.global_types.get(nid, ValType.ANY)
                        if set_op_type(ft, mop.dst, gt):
                            changed = True
                    elif kind == "store_global":
                        nid, val_op = mop.args
                        if nid in mtypes.const_globals:
                            del mtypes.const_globals[nid]
                        vt = ValType.ANY if is_pinned_global(nid) else get_op_type(ft, val_op)
                        # Keep pyext module globals boxed ANY so `init_globals` and module teardown stay uniform.
                        if target == "pyext" and vt in BUF_VAL_TYPES:
                            vt = ValType.ANY
                        cur_gt = mtypes.global_types.get(nid, ValType.UNINIT)
                        joined = join_type(cur_gt, vt)
                        if joined != cur_gt:
                            mtypes.global_types[nid] = joined
                            changed = True
                    elif kind == "binop":
                        if (blk.block_id, op_idx) in mul_to_slot:
                            lslot, val_op, count_op, _bl_bid, _bl_idx = mul_to_slot[(blk.block_id, op_idx)]
                            if lslot in demoted_slots:
                                if set_op_type(ft, mop.dst, ValType.ANY):
                                    changed = True
                            else:
                                vt = get_op_type(ft, val_op)
                                ct = get_op_type(ft, count_op)
                                if vt == ValType.UNINIT or ct == ValType.UNINIT:
                                    pass
                                elif ct == ValType.INT64 and vt == ValType.INT64 and allow_int:
                                    if set_op_type(ft, mop.dst, ValType.LIST_I64):
                                        changed = True
                                elif ct == ValType.INT64 and vt == ValType.DOUBLE:
                                    if set_op_type(ft, mop.dst, ValType.LIST_F64):
                                        changed = True
                                else:
                                    _demote_list_slot(
                                        lslot,
                                        f"non-unboxable '[val] * n' element/count types ({vt.value}, {ct.value})",
                                    )
                                    if set_op_type(ft, mop.dst, ValType.ANY):
                                        changed = True
                        else:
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
                    elif blk.block_id in cand_bufs:
                        _init_b, _gi, buf_op, _bslot, unsafe_reason, unmut_unsafe_reason, _islot, _ebid, _yreg = cand_bufs[blk.block_id]
                        bty = get_op_type(ft, buf_op)
                        if bty == ValType.UNINIT:
                            pass
                        elif bty in SEQ_VAL_TYPES and (unsafe_reason is None or unmut_unsafe_reason is None):
                            et = buf_elem_type(bty)
                            if et == ValType.INT64 and not allow_int:
                                et = ValType.ANY
                            if set_op_type(ft, yield_reg, et):
                                changed = True
                            if set_op_type(ft, item_slot, et):
                                changed = True
                        else:
                            if set_op_type(ft, yield_reg, ValType.ANY):
                                changed = True
                            if set_op_type(ft, item_slot, ValType.ANY):
                                changed = True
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
            ft.unboxed_buf_loops.clear()
            ft.unboxed_list_slots.clear()
            ft.list_repeat_ops.clear()
        return mtypes

    # Finalize: replace any remaining dead-code UNINIT slots with ANY, lock in promoted `[val] * n`
    # lists (eliding their dead 1-element `build_list` setup ops), and finalize unboxed loops & BCE.
    for fn, ft in all_funcs:
        if ft.return_type == ValType.UNINIT:
            ft.return_type = ValType.ANY
        ft.local_types = [ValType.ANY if t == ValType.UNINIT else t for t in ft.local_types]
        ft.reg_types = [ValType.ANY if t == ValType.UNINIT else t for t in ft.reg_types]
        ft.slot_types = [ValType.ANY if t == ValType.UNINIT else t for t in ft.slot_types]

        demoted_slots = func_list_demoted[fn.func_id]
        for lslot, sites in sorted(func_list_slot_sites[fn.func_id].items()):
            lt = ft.local_types[lslot]
            if lslot not in demoted_slots and lt in LIST_VAL_TYPES:
                ft.unboxed_list_slots[lslot] = lt
                for mul_bid, mul_idx, _mul_dst, val_op, count_op, bl_bid, bl_idx in sites:
                    ft.list_repeat_ops[(mul_bid, mul_idx)] = (val_op, count_op, lt)
                    ft.elided_ops.add((bl_bid, bl_idx))
            else:
                reason = demoted_slots.get(lslot, "widened to boxed list")
                ft.list_demotions.append(_demote_hint(lslot, reason))

        for rl in fn.range_loops:
            if all(get_op_type(ft, a) == ValType.INT64 for a in rl.arg_operands):
                ft.unboxed_range_loops.add(rl.loop_block_id)
        _analyze_buf_loops_and_bce(
            module,
            fn,
            ft,
            func_cand_buf_loops[fn.func_id],
            func_reg_from_local[fn.func_id],
            bounds_check=bounds_check,
        )

    return mtypes
