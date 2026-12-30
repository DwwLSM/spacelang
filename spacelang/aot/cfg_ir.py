"""Stack-to-register Mid-IR and CFG construction for SpaceLang AOT."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..ir import (
    CLOSURE_FLAG_KWARGS,
    CLOSURE_FLAG_LEGACY,
    CLOSURE_FLAG_VARARGS,
    OP,
    BinOp,
    BuiltinID,
    Instr,
    Program,
)


class AOTError(Exception):
    """Raised when a SpaceLang program cannot be compiled by the AOT backend."""


@dataclass(slots=True)
class Reg:
    """Virtual register allocated inside a function (v0, v1, ...)."""

    index: int

    def __repr__(self) -> str:
        return f"v{self.index}"


@dataclass(slots=True)
class Slot:
    """Explicit stack-boundary slot (s0, s1, ...) preserved across CFG edges."""

    index: int

    def __repr__(self) -> str:
        return f"s{self.index}"


Operand = Reg | Slot


@dataclass(slots=True)
class MidOp:
    """A single register-based Mid-IR instruction."""

    kind: str
    dst: Operand | None = None
    args: tuple[Any, ...] = ()
    line: int = 0
    core_ip: int = -1


@dataclass(slots=True)
class Terminator:
    """Control-flow transfer at the end of a BasicBlock."""

    kind: str  # "jump" | "branch" | "for_iter" | "return" | "halt" | "raise" | "end_try"
    args: tuple[Any, ...] = ()
    line: int = 0
    core_ip: int = -1


@dataclass(slots=True)
class BasicBlock:
    block_id: int
    start_ip: int
    end_ip: int  # exclusive core IP
    entry_depth: int = 0
    ops: list[MidOp] = field(default_factory=list)
    terminator: Terminator = field(default_factory=lambda: Terminator("halt"))
    preds: list[int] = field(default_factory=list)
    succs: list[int] = field(default_factory=list)


@dataclass(slots=True)
class RangeLoopInfo:
    """Detected structured `for x in range(...)` candidate backed by stack slot `iter_slot`."""

    init_block_id: int
    init_op_index: int  # index of call_builtin(RANGE) op inside init_block.ops
    get_iter_op_index: int  # index of get_iter op inside init_block.ops
    loop_block_id: int
    iter_slot: int
    arg_operands: tuple[Operand, ...]
    exit_block_id: int
    yield_reg: Reg


@dataclass(slots=True)
class TryRegion:
    """Validated structured TRY region for C++ try/catch/finally emission."""

    region_id: int
    try_ip: int
    end_ip: int
    catch_ip: int
    finally_ip: int
    try_block_id: int = -1
    body_entry_block_id: int = -1
    catch_block_id: int = -1
    finally_block_id: int = -1
    end_block_id: int = -1
    body_blocks: set[int] = field(default_factory=set)
    catch_blocks: set[int] = field(default_factory=set)
    finally_blocks: set[int] = field(default_factory=set)
    children: list[TryRegion] = field(default_factory=list)
    parent_id: int = -1


@dataclass(slots=True)
class MidFunction:
    func_id: int | None  # None for module entry
    name: str
    entry_ip: int
    end_ip: int
    param_count: int = 0
    blocks: list[BasicBlock] = field(default_factory=list)
    num_regs: int = 0
    num_slots: int = 0
    num_locals: int = 0
    cellified_locals: set[int] = field(default_factory=set)
    uses_closure_cells: bool = False
    max_deref_index: int = -1
    range_loops: list[RangeLoopInfo] = field(default_factory=list)
    try_regions: list[TryRegion] = field(default_factory=list)
    try_validation_error: str | None = None
    const_ints: dict[int, int] = field(default_factory=dict)  # reg.index -> int value
    unmut_params: frozenset[int] = frozenset()
    mut_params: frozenset[int] = frozenset()
    unmut_locals: frozenset[int] = frozenset()
    deep_unmut_locals: frozenset[int] = frozenset()


@dataclass(slots=True)
class MidModule:
    program: Program
    id_to_name: dict[int, str]
    main_func: MidFunction
    functions: dict[int, MidFunction]  # func_id -> MidFunction
    escaped_funcs: set[int] = field(default_factory=set)
    used_globals: set[int] = field(default_factory=set)
    import_written_globals: set[int] = field(default_factory=set)
    uses_try: bool = False
    uses_raise: bool = False
    used_modules: set[int] = field(default_factory=set)
    used_builtins: set[int] = field(default_factory=set)


def _decode_push_str(args: list[int | str]) -> str:
    if not args:
        return ""
    length = int(args[0])
    return "".join(chr(int(args[i + 1])) for i in range(length))


def _emit_slot_sync(
    ops: list[MidOp],
    stack: list[Operand],
    out_depth: int,
    alloc_reg,
    line: int,
    core_ip: int,
) -> None:
    """Emit parallel-safe slot assignments syncing `stack[:out_depth]` into `Slot(0..out_depth-1)`."""
    if out_depth <= 0:
        return
    # Identify slots that need updating.
    moves: list[tuple[int, Operand]] = []
    for idx in range(out_depth):
        src = stack[idx]
        if isinstance(src, Slot) and src.index == idx:
            continue
        moves.append((idx, src))
    if not moves:
        return
    # Check if any destination slot index is read by another move (cycle/overwrite).
    written = {dst_idx for dst_idx, _ in moves}
    needs_temp = any(isinstance(src, Slot) and src.index in written for _, src in moves)
    if not needs_temp:
        for dst_idx, src in moves:
            ops.append(MidOp("move", dst=Slot(dst_idx), args=(src,), line=line, core_ip=core_ip))
        return
    # Break potential cycles by copying sources into fresh virtual registers first.
    staged: list[tuple[int, Reg]] = []
    for dst_idx, src in moves:
        tmp = alloc_reg()
        ops.append(MidOp("move", dst=tmp, args=(src,), line=line, core_ip=core_ip))
        staged.append((dst_idx, tmp))
    for dst_idx, tmp in staged:
        ops.append(MidOp("move", dst=Slot(dst_idx), args=(tmp,), line=line, core_ip=core_ip))


def _lower_function(
    program: Program,
    id_to_name: dict[int, str],
    func_id: int | None,
    name: str,
    entry_ip: int,
    end_ip: int,
    param_count: int,
    def_end_by_ip: dict[int, int],
    try_end_by_ip: dict[int, int],
    module_meta: MidModule,
    const_globals: dict[int, int],
) -> MidFunction:
    instrs = program.instrs
    n_instrs = len(instrs)

    # 1. Discover reachable core IPs inside [entry_ip, end_ip) and mark basic-block leaders.
    leaders: set[int] = set()
    if entry_ip < end_ip:
        leaders.add(entry_ip)

    # Map TRY regions belonging to this function.
    func_tries: list[tuple[int, int, int, int]] = []
    for try_ip, tend_ip, catch_ip, finally_ip in program.try_table:
        if entry_ip <= try_ip < end_ip:
            func_tries.append((try_ip, tend_ip, catch_ip, finally_ip))
            leaders.add(try_ip)
            if try_ip + 1 < end_ip:
                leaders.add(try_ip + 1)
            if catch_ip != 0 and entry_ip <= catch_ip < end_ip:
                leaders.add(catch_ip)
            if finally_ip != 0 and entry_ip <= finally_ip < end_ip:
                leaders.add(finally_ip)
            if entry_ip <= tend_ip < end_ip:
                leaders.add(tend_ip)

    # Walk instructions inside this function's own code (skipping nested DEF bodies for module).
    ip = entry_ip
    owned_ips: set[int] = set()
    while ip < end_ip:
        ins = instrs[ip]
        op = OP(ins.op)
        if op == OP.DEF:
            owned_ips.add(ip)
            leaders.add(ip)
            skip_to = def_end_by_ip.get(ip, ip + 1)
            if entry_ip <= skip_to < end_ip:
                leaders.add(skip_to)
            ip = skip_to
            continue
        owned_ips.add(ip)
        if op in (OP.JMP, OP.JZ, OP.JNZ, OP.FOR_ITER):
            target = int(ins.args[0])
            if entry_ip <= target < end_ip:
                leaders.add(target)
            if ip + 1 < end_ip:
                leaders.add(ip + 1)
        elif op in (OP.RET, OP.HALT, OP.RAISE, OP.END_TRY):
            if ip + 1 < end_ip:
                leaders.add(ip + 1)
        ip += 1

    # Build sorted list of basic block spans [start, stop) over owned_ips.
    sorted_leaders = sorted(l for l in leaders if l in owned_ips)
    ip_to_block: dict[int, int] = {}
    blocks: list[BasicBlock] = []

    for b_idx, start in enumerate(sorted_leaders):
        stop = start + 1
        while stop < end_ip and stop in owned_ips and stop not in leaders:
            prev_op = OP(instrs[stop - 1].op)
            if prev_op in (OP.JMP, OP.JZ, OP.JNZ, OP.FOR_ITER, OP.RET, OP.HALT, OP.RAISE, OP.END_TRY, OP.DEF, OP.TRY):
                break
            stop += 1
        blocks.append(BasicBlock(block_id=b_idx, start_ip=start, end_ip=stop))
        ip_to_block[start] = b_idx

    # Append synthetic exit block if control can fall off end_ip.
    exit_block_id: int | None = None

    def get_fallthrough_block(next_ip: int) -> int:
        nonlocal exit_block_id
        if next_ip in ip_to_block:
            return ip_to_block[next_ip]
        if next_ip >= end_ip:
            if exit_block_id is None:
                exit_block_id = len(blocks)
                blocks.append(
                    BasicBlock(
                        block_id=exit_block_id,
                        start_ip=end_ip,
                        end_ip=end_ip,
                        terminator=Terminator("halt" if func_id is None else "return_none"),
                    )
                )
            return exit_block_id
        raise AOTError(f"jump target ip={next_ip} is not a basic block leader in {name}")

    # 2. Compute exact stack depths via BFS worklist from entry block.
    if not blocks:
        blocks.append(
            BasicBlock(
                block_id=0,
                start_ip=entry_ip,
                end_ip=entry_ip,
                terminator=Terminator("halt" if func_id is None else "return_none"),
            )
        )
        return MidFunction(
            func_id=func_id,
            name=name,
            entry_ip=entry_ip,
            end_ip=end_ip,
            param_count=param_count,
            blocks=blocks,
        )

    entry_depths: dict[int, int] = {0: 0}
    worklist: deque[int] = deque([0])
    # Map try_ip -> active try entries so END_TRY knows its exit target during depth propagation.
    # For each block we also track the active try stack (list of try_ip) on entry.
    block_try_stack: dict[int, tuple[int, ...]] = {0: ()}

    def instr_stack_delta(ins: Instr) -> int:
        op = OP(ins.op)
        if op in (OP.NOP, OP.GET_ATTR, OP.GET_ITER, OP.UNARY_INVERT, OP.CELLIFY, OP.TRY, OP.END_TRY, OP.DEF):
            return 0
        if op in (
            OP.PUSH_INT,
            OP.PUSH_NONE,
            OP.PUSH_STR,
            OP.LOAD_LOCAL,
            OP.LOAD_GLOBAL,
            OP.LOAD_CELL_REF,
            OP.LOAD_DEREF,
            OP.IMPORT,
        ):
            return 1
        if op in (OP.STORE_LOCAL, OP.STORE_GLOBAL, OP.JZ, OP.JNZ, OP.RET, OP.RAISE, OP.OP, OP.INDEX, OP.LIST_EXTEND, OP.DICT_MERGE, OP.DICT_UPDATE, OP.CALL_BUILTIN_EX):
            return -1
        if op in (OP.STORE_ATTR, OP.BUILD_SLICE, OP.CALL_OBJ_EX):
            return -2
        if op == OP.STORE_INDEX:
            return -3
        if op == OP.STACK:
            sub = int(ins.args[0])
            if sub in (1, 4):
                return 1
            if sub == 3:
                return -1
            if sub in (2, 5):
                return 0
            raise AOTError(f"unsupported STACK subop {sub} in {name}")
        if op in (OP.BUILD_LIST, OP.BUILD_TUPLE, OP.BUILD_SET, OP.CONCAT):
            cnt = int(ins.args[0])
            if cnt < 0:
                raise AOTError(f"negative count {cnt} for {op.name} in {name}")
            return 1 - cnt
        if op == OP.BUILD_DICT:
            cnt = int(ins.args[0])
            if cnt < 0:
                raise AOTError(f"negative count {cnt} for {op.name} in {name}")
            return 1 - 2 * cnt
        if op == OP.UNPACK_SEQUENCE:
            cnt = int(ins.args[0])
            if cnt < 0:
                raise AOTError(f"negative count {cnt} for {op.name} in {name}")
            return cnt - 1
        if op in (OP.CALL_USER, OP.CALL_BUILTIN):
            nargs = int(ins.args[1])
            if nargs < 0:
                raise AOTError(f"negative arg count {nargs} for {op.name} in {name}")
            return 1 - nargs
        if op == OP.CALL_BUILTIN_KW:
            npos, nkw = int(ins.args[1]), int(ins.args[2])
            if npos < 0 or nkw < 0:
                raise AOTError(f"negative arg count ({npos}, {nkw}) for {op.name} in {name}")
            return 1 - npos - 2 * nkw
        if op == OP.CALL_METHOD:
            nargs = int(ins.args[1])
            if nargs < 0:
                raise AOTError(f"negative arg count {nargs} for {op.name} in {name}")
            return -nargs
        if op == OP.CALL_OBJ:
            nargs = int(ins.args[0])
            if nargs < 0:
                raise AOTError(f"negative arg count {nargs} for {op.name} in {name}")
            return -nargs
        if op == OP.CALL_OBJ_KW:
            npos, nkw = int(ins.args[0]), int(ins.args[1])
            if npos < 0 or nkw < 0:
                raise AOTError(f"negative arg count ({npos}, {nkw}) for {op.name} in {name}")
            return -npos - 2 * nkw
        if op == OP.MAKE_CLOSURE:
            _, ncells, nposonly, npos, nkwonly, nposdef, nkwdef, flags = [int(x) for x in ins.args]
            if (
                ncells < 0
                or nposonly < 0
                or npos < 0
                or nkwonly < 0
                or nposdef < 0
                or nkwdef < 0
                or flags < 0
            ):
                raise AOTError(f"negative MAKE_CLOSURE metadata in {name}")
            if flags & CLOSURE_FLAG_LEGACY:
                return 1 - ncells
            pops = (
                ncells
                + (npos + nkwonly)
                + nposdef
                + 2 * nkwdef
                + (1 if (flags & CLOSURE_FLAG_VARARGS) else 0)
                + (1 if (flags & CLOSURE_FLAG_KWARGS) else 0)
            )
            return 1 - pops
        if op in (OP.JMP, OP.FOR_ITER, OP.HALT):
            return 0
        raise AOTError(f"unsupported opcode {op.name} in AOT stack analysis")

    try_info_by_ip = {t[0]: t for t in func_tries}

    def unwind_tstack(tstack: tuple[int, ...], target_ip: int) -> tuple[int, ...]:
        if not tstack:
            return tstack
        out = list(tstack)
        while out:
            top_try_ip = out[-1]
            _, tend_ip, _, _ = try_info_by_ip[top_try_ip]
            if not (top_try_ip < target_ip < tend_ip):
                out.pop()
            else:
                break
        return tuple(out)

    def enqueue(target_bid: int, depth: int, tstack: tuple[int, ...]) -> None:
        if depth < 0:
            raise AOTError(f"negative stack depth ({depth}) at block {target_bid} in {name}")
        if target_bid in entry_depths:
            if entry_depths[target_bid] != depth:
                raise AOTError(
                    f"inconsistent stack depth at ip={blocks[target_bid].start_ip} in {name}: "
                    f"{entry_depths[target_bid]} vs {depth}"
                )
            return
        entry_depths[target_bid] = depth
        block_try_stack[target_bid] = tstack
        worklist.append(target_bid)

    while worklist:
        bid = worklist.popleft()
        blk = blocks[bid]
        depth = entry_depths[bid]
        tstack = block_try_stack[bid]
        if blk.start_ip >= blk.end_ip:
            continue
        terminated = False
        for cur_ip in range(blk.start_ip, blk.end_ip):
            ins = instrs[cur_ip]
            op = OP(ins.op)
            if op == OP.DEF:
                skip_to = def_end_by_ip.get(cur_ip, cur_ip + 1)
                enqueue(get_fallthrough_block(skip_to), depth, unwind_tstack(tstack, skip_to))
                terminated = True
                break
            if op == OP.JMP:
                target_ip = int(ins.args[0])
                enqueue(get_fallthrough_block(target_ip), depth, unwind_tstack(tstack, target_ip))
                terminated = True
                break
            if op in (OP.JZ, OP.JNZ):
                depth -= 1
                target_ip = int(ins.args[0])
                enqueue(get_fallthrough_block(target_ip), depth, unwind_tstack(tstack, target_ip))
                enqueue(get_fallthrough_block(cur_ip + 1), depth, unwind_tstack(tstack, cur_ip + 1))
                terminated = True
                break
            if op == OP.FOR_ITER:
                if depth < 1:
                    raise AOTError(f"FOR_ITER with empty stack at ip={cur_ip} in {name}")
                exit_ip = int(ins.args[0])
                enqueue(get_fallthrough_block(exit_ip), depth - 1, unwind_tstack(tstack, exit_ip))
                enqueue(get_fallthrough_block(cur_ip + 1), depth + 1, unwind_tstack(tstack, cur_ip + 1))
                terminated = True
                break
            if op == OP.TRY:
                catch_ip, finally_ip = int(ins.args[0]), int(ins.args[1])
                tend_ip = try_end_by_ip.get(cur_ip, cur_ip + 1)
                new_tstack = tstack + (cur_ip,)
                enqueue(get_fallthrough_block(cur_ip + 1), depth, new_tstack)
                if catch_ip != 0:
                    enqueue(get_fallthrough_block(catch_ip), depth, new_tstack)
                if finally_ip != 0:
                    enqueue(get_fallthrough_block(finally_ip), depth, new_tstack)
                terminated = True
                break
            if op == OP.END_TRY:
                if tstack:
                    top_try_ip = tstack[-1]
                    _, tend_ip, _, finally_ip = try_info_by_ip[top_try_ip]
                    if finally_ip != 0 and cur_ip < finally_ip:
                        enqueue(get_fallthrough_block(finally_ip), depth, tstack)
                    enqueue(get_fallthrough_block(tend_ip), depth, unwind_tstack(tstack[:-1], tend_ip))
                terminated = True
                break
            if op in (OP.RET, OP.HALT, OP.RAISE):
                terminated = True
                break
            if op == OP.STACK:
                sub = int(ins.args[0])
                req = {1: 1, 2: 2, 3: 1, 4: 2, 5: 3}.get(sub)
                if req is None:
                    raise AOTError(f"unsupported STACK subop {sub} at ip={cur_ip} in {name}")
                if depth < req:
                    raise AOTError(f"stack underflow at ip={cur_ip} (STACK {sub}) in {name}")
            depth += instr_stack_delta(ins)
            if depth < 0:
                raise AOTError(f"stack underflow at ip={cur_ip} ({op.name}) in {name}")
        if not terminated:
            enqueue(get_fallthrough_block(blk.end_ip), depth, unwind_tstack(tstack, blk.end_ip))

    # 3. Abstract-execute each reachable block to produce register-based MidOps!
    next_reg = 0
    max_slots = 0
    max_local_seen = param_count - 1
    cellified_locals: set[int] = set()
    deref_regs: set[int] = set()
    uses_closure_cells = False
    max_deref_index = -1
    const_ints: dict[int, int] = {}  # strictly literal PUSH_INT regs (used by types.py POW inference)
    name_const_ints: dict[int, int] = {}  # literal PUSH_INT + straight-line prologue __const globals

    def alloc_reg() -> Reg:
        nonlocal next_reg
        r = Reg(next_reg)
        next_reg += 1
        return r

    def pop_op(stack: list[Operand], ins: Instr) -> Operand:
        if not stack:
            raise AOTError(f"stack underflow at ip={ins.op} line={ins.line} in {name}")
        return stack.pop()

    # Keep only reachable blocks, remapping block IDs cleanly if needed (keep original indices,
    # empty unreachable blocks stay unreferenced).
    for bid in sorted(entry_depths.keys()):
        blk = blocks[bid]
        blk.entry_depth = entry_depths[bid]
        if blk.entry_depth > max_slots:
            max_slots = blk.entry_depth
        if blk.start_ip >= blk.end_ip:
            continue

        stack: list[Operand] = [Slot(i) for i in range(blk.entry_depth)]
        ops: list[MidOp] = []
        terminated = False

        for cur_ip in range(blk.start_ip, blk.end_ip):
            ins = instrs[cur_ip]
            op = OP(ins.op)
            ln = ins.line

            if op == OP.NOP:
                continue

            if op == OP.DEF:
                skip_to = def_end_by_ip.get(cur_ip, cur_ip + 1)
                target_bid = get_fallthrough_block(skip_to)
                _emit_slot_sync(ops, stack, len(stack), alloc_reg, ln, cur_ip)
                blk.terminator = Terminator("jump", (target_bid,), ln, cur_ip)
                blk.succs.append(target_bid)
                terminated = True
                break

            if op == OP.PUSH_INT:
                val = int(ins.args[0])
                r = alloc_reg()
                const_ints[r.index] = val
                name_const_ints[r.index] = val
                ops.append(MidOp("const_int", dst=r, args=(val,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.PUSH_NONE:
                r = alloc_reg()
                ops.append(MidOp("const_none", dst=r, args=(), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.PUSH_STR:
                text = _decode_push_str(ins.args)
                r = alloc_reg()
                ops.append(MidOp("const_str", dst=r, args=(text,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.LOAD_LOCAL:
                slot = int(ins.args[0])
                if slot < 0:
                    raise AOTError(f"negative local slot {slot} at ip={cur_ip} in {name}")
                if slot > max_local_seen:
                    max_local_seen = slot
                r = alloc_reg()
                ops.append(MidOp("load_local", dst=r, args=(slot,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.STORE_LOCAL:
                slot = int(ins.args[0])
                if slot < 0:
                    raise AOTError(f"negative local slot {slot} at ip={cur_ip} in {name}")
                if slot > max_local_seen:
                    max_local_seen = slot
                val_op = pop_op(stack, ins)
                if isinstance(val_op, Reg) and val_op.index in deref_regs:
                    cellified_locals.add(slot)
                ops.append(MidOp("store_local", dst=None, args=(slot, val_op), line=ln, core_ip=cur_ip))
                continue

            if op == OP.LOAD_GLOBAL:
                name_id = int(ins.args[0])
                module_meta.used_globals.add(name_id)
                r = alloc_reg()
                if name_id in const_globals:
                    name_const_ints[r.index] = const_globals[name_id]
                ops.append(MidOp("load_global", dst=r, args=(name_id,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.STORE_GLOBAL:
                name_id = int(ins.args[0])
                module_meta.used_globals.add(name_id)
                val_op = pop_op(stack, ins)
                ops.append(MidOp("store_global", dst=None, args=(name_id, val_op), line=ln, core_ip=cur_ip))
                continue

            if op == OP.OP:
                binop_id = int(ins.args[0])
                rhs = pop_op(stack, ins)
                lhs = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("binop", dst=r, args=(binop_id, lhs, rhs), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.UNARY_INVERT:
                operand = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("unary_invert", dst=r, args=(operand,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.STACK:
                sub = int(ins.args[0])
                req = {1: 1, 2: 2, 3: 1, 4: 2, 5: 3}.get(sub)
                if req is None:
                    raise AOTError(f"unsupported STACK subop {sub} at ip={cur_ip}")
                if len(stack) < req:
                    raise AOTError(f"stack underflow at ip={cur_ip} (STACK {sub}) in {name}")
                if sub == 1:  # DUP
                    stack.append(stack[-1])
                elif sub == 2:  # SWAP
                    stack[-1], stack[-2] = stack[-2], stack[-1]
                elif sub == 3:  # DROP
                    stack.pop()
                elif sub == 4:  # OVER
                    stack.append(stack[-2])
                elif sub == 5:  # ROT: [..., a, b, c] -> [..., b, c, a]
                    c = stack.pop()
                    b = stack.pop()
                    a = stack.pop()
                    stack.extend([b, c, a])
                continue

            if op == OP.INDEX:
                key = pop_op(stack, ins)
                obj = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("index_get", dst=r, args=(obj, key), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.STORE_INDEX:
                key = pop_op(stack, ins)
                obj = pop_op(stack, ins)
                val = pop_op(stack, ins)
                ops.append(MidOp("index_set", dst=None, args=(obj, key, val), line=ln, core_ip=cur_ip))
                continue

            if op == OP.GET_ATTR:
                name_id = int(ins.args[0])
                obj = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("get_attr", dst=r, args=(obj, name_id), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.STORE_ATTR:
                name_id = int(ins.args[0])
                obj = pop_op(stack, ins)
                val = pop_op(stack, ins)
                ops.append(MidOp("store_attr", dst=None, args=(obj, name_id, val), line=ln, core_ip=cur_ip))
                continue

            if op == OP.GET_ITER:
                iterable = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("get_iter", dst=r, args=(iterable,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_LIST:
                cnt = int(ins.args[0])
                if cnt < 0 or cnt > len(stack):
                    raise AOTError(f"invalid BUILD_LIST count {cnt} at ip={cur_ip} in {name}")
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("build_list", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_TUPLE:
                cnt = int(ins.args[0])
                if cnt < 0 or cnt > len(stack):
                    raise AOTError(f"invalid BUILD_TUPLE count {cnt} at ip={cur_ip} in {name}")
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("build_tuple", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_SET:
                cnt = int(ins.args[0])
                if cnt < 0 or cnt > len(stack):
                    raise AOTError(f"invalid BUILD_SET count {cnt} at ip={cur_ip} in {name}")
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("build_set", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_DICT:
                cnt = int(ins.args[0])
                if cnt < 0 or 2 * cnt > len(stack):
                    raise AOTError(f"invalid BUILD_DICT count {cnt} at ip={cur_ip} in {name}")
                pairs: list[tuple[Operand, Operand]] = []
                for _ in range(cnt):
                    v = pop_op(stack, ins)
                    k = pop_op(stack, ins)
                    pairs.append((k, v))
                pairs.reverse()
                r = alloc_reg()
                ops.append(MidOp("build_dict", dst=r, args=tuple(pairs), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_SLICE:
                step = pop_op(stack, ins)
                upper = pop_op(stack, ins)
                lower = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("build_slice", dst=r, args=(lower, upper, step), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.CONCAT:
                cnt = int(ins.args[0])
                if cnt < 0 or cnt > len(stack):
                    raise AOTError(f"invalid CONCAT count {cnt} at ip={cur_ip} in {name}")
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("concat", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.UNPACK_SEQUENCE:
                cnt = int(ins.args[0])
                if cnt < 0:
                    raise AOTError(f"invalid UNPACK_SEQUENCE count {cnt} at ip={cur_ip} in {name}")
                iterable = pop_op(stack, ins)
                dsts = tuple(alloc_reg() for _ in range(cnt))
                ops.append(MidOp("unpack_sequence", dst=None, args=(iterable, dsts), line=ln, core_ip=cur_ip))
                # Push reversed so dsts[0] is on top of stack!
                for dst_reg in reversed(dsts):
                    stack.append(dst_reg)
                continue

            if op == OP.LIST_EXTEND:
                iterable = pop_op(stack, ins)
                target = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("list_extend", dst=r, args=(target, iterable), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op in (OP.DICT_MERGE, OP.DICT_UPDATE):
                mapping = pop_op(stack, ins)
                target = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(
                    MidOp(
                        "dict_merge" if op == OP.DICT_MERGE else "dict_update",
                        dst=r,
                        args=(target, mapping),
                        line=ln,
                        core_ip=cur_ip,
                    )
                )
                stack.append(r)
                continue

            if op == OP.CALL_USER:
                callee_fid = int(ins.args[0])
                nargs = int(ins.args[1])
                if callee_fid not in program.funcs:
                    raise AOTError(f"undefined user function {callee_fid} at ip={cur_ip} in {name}")
                if nargs < 0 or nargs > len(stack):
                    raise AOTError(f"invalid CALL_USER arg count {nargs} at ip={cur_ip} in {name}")
                cargs = tuple(stack[len(stack) - nargs :]) if nargs else ()
                if nargs:
                    del stack[len(stack) - nargs :]
                r = alloc_reg()
                ops.append(MidOp("call_user", dst=r, args=(callee_fid, cargs), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.CALL_BUILTIN:
                bid_val = int(ins.args[0])
                nargs = int(ins.args[1])
                if nargs < 0 or nargs > len(stack):
                    raise AOTError(f"invalid CALL_BUILTIN arg count {nargs} at ip={cur_ip} in {name}")
                module_meta.used_builtins.add(bid_val)
                cargs = tuple(stack[len(stack) - nargs :]) if nargs else ()
                if nargs:
                    del stack[len(stack) - nargs :]
                r = alloc_reg()
                ops.append(MidOp("call_builtin", dst=r, args=(bid_val, cargs), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.CALL_BUILTIN_KW:
                bid_val, npos, nkw = int(ins.args[0]), int(ins.args[1]), int(ins.args[2])
                if npos < 0 or nkw < 0 or npos + 2 * nkw > len(stack):
                    raise AOTError(f"invalid CALL_BUILTIN_KW counts ({npos}, {nkw}) at ip={cur_ip} in {name}")
                module_meta.used_builtins.add(bid_val)
                # CALL_BUILTIN_KW pops positional FIRST, then keywords!
                cargs = tuple(stack[len(stack) - npos :]) if npos else ()
                if npos:
                    del stack[len(stack) - npos :]
                kw_pairs_raw: list[tuple[Operand, Operand]] = []
                for _ in range(nkw):
                    kv_val = pop_op(stack, ins)
                    kv_name_op = pop_op(stack, ins)
                    kw_pairs_raw.append((kv_name_op, kv_val))
                kw_pairs_raw.reverse()
                r = alloc_reg()
                ops.append(
                    MidOp(
                        "call_builtin_kw_raw",
                        dst=r,
                        args=(bid_val, cargs, tuple(kw_pairs_raw)),
                        line=ln,
                        core_ip=cur_ip,
                    )
                )
                stack.append(r)
                continue

            if op == OP.CALL_BUILTIN_EX:
                bid_val = int(ins.args[0])
                module_meta.used_builtins.add(bid_val)
                kw_dict = pop_op(stack, ins)
                pos_list = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("call_builtin_ex", dst=r, args=(bid_val, pos_list, kw_dict), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.CALL_METHOD:
                name_id = int(ins.args[0])
                nargs = int(ins.args[1])
                if nargs < 0 or nargs + 1 > len(stack):
                    raise AOTError(f"invalid CALL_METHOD arg count {nargs} at ip={cur_ip} in {name}")
                cargs = tuple(stack[len(stack) - nargs :]) if nargs else ()
                if nargs:
                    del stack[len(stack) - nargs :]
                recv = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("call_method", dst=r, args=(recv, name_id, cargs), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.CALL_OBJ:
                nargs = int(ins.args[0])
                if nargs < 0 or nargs + 1 > len(stack):
                    raise AOTError(f"invalid CALL_OBJ arg count {nargs} at ip={cur_ip} in {name}")
                cargs = tuple(stack[len(stack) - nargs :]) if nargs else ()
                if nargs:
                    del stack[len(stack) - nargs :]
                callee = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("call_obj", dst=r, args=(callee, cargs), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.CALL_OBJ_KW:
                npos, nkw = int(ins.args[0]), int(ins.args[1])
                if npos < 0 or nkw < 0 or npos + 2 * nkw + 1 > len(stack):
                    raise AOTError(f"invalid CALL_OBJ_KW counts ({npos}, {nkw}) at ip={cur_ip} in {name}")
                # CALL_OBJ_KW pops keywords FIRST, then positional, then callable!
                kw_pairs_raw = []
                for _ in range(nkw):
                    kv_val = pop_op(stack, ins)
                    kv_name_op = pop_op(stack, ins)
                    kw_pairs_raw.append((kv_name_op, kv_val))
                kw_pairs_raw.reverse()
                cargs = tuple(stack[len(stack) - npos :]) if npos else ()
                if npos:
                    del stack[len(stack) - npos :]
                callee = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(
                    MidOp(
                        "call_obj_kw_raw",
                        dst=r,
                        args=(callee, cargs, tuple(kw_pairs_raw)),
                        line=ln,
                        core_ip=cur_ip,
                    )
                )
                stack.append(r)
                continue

            if op == OP.CALL_OBJ_EX:
                kw_dict = pop_op(stack, ins)
                pos_list = pop_op(stack, ins)
                callee = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(MidOp("call_obj_ex", dst=r, args=(callee, pos_list, kw_dict), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.MAKE_CLOSURE:
                (
                    target_fid,
                    ncells,
                    nposonly,
                    npos,
                    nkwonly,
                    nposdef,
                    nkwdef,
                    flags,
                ) = [int(x) for x in ins.args]
                if (
                    ncells < 0
                    or nposonly < 0
                    or npos < 0
                    or nkwonly < 0
                    or nposdef < 0
                    or nkwdef < 0
                    or flags < 0
                ):
                    raise AOTError(f"negative MAKE_CLOSURE metadata at ip={cur_ip} in {name}")
                if target_fid not in program.funcs:
                    raise AOTError(f"undefined closure function {target_fid} at ip={cur_ip} in {name}")
                module_meta.escaped_funcs.add(target_fid)
                if flags & CLOSURE_FLAG_LEGACY:
                    if (
                        flags != CLOSURE_FLAG_LEGACY
                        or nposonly != 0
                        or nkwonly != 0
                        or nposdef != 0
                        or nkwdef != 0
                    ):
                        raise AOTError(f"invalid legacy MAKE_CLOSURE metadata at ip={cur_ip} in {name}")
                    cells = [pop_op(stack, ins) for _ in range(ncells)]
                    cells.reverse()
                    r = alloc_reg()
                    ops.append(
                        MidOp(
                            "make_closure_legacy",
                            dst=r,
                            args=(target_fid, tuple(cells), npos),
                            line=ln,
                            core_ip=cur_ip,
                        )
                    )
                    stack.append(r)
                    continue
                if (
                    flags > (CLOSURE_FLAG_VARARGS | CLOSURE_FLAG_KWARGS)
                    or nposonly > npos
                    or nposdef > npos
                    or nkwdef > nkwonly
                ):
                    raise AOTError(f"invalid MAKE_CLOSURE signature metadata at ip={cur_ip} in {name}")

                kwarg_name_op = pop_op(stack, ins) if (flags & CLOSURE_FLAG_KWARGS) else None
                vararg_name_op = pop_op(stack, ins) if (flags & CLOSURE_FLAG_VARARGS) else None
                kw_defaults_raw: list[tuple[Operand, Operand]] = []
                for _ in range(nkwdef):
                    dval = pop_op(stack, ins)
                    dname_op = pop_op(stack, ins)
                    kw_defaults_raw.append((dname_op, dval))
                kw_defaults_raw.reverse()
                pos_defaults = [pop_op(stack, ins) for _ in range(nposdef)]
                pos_defaults.reverse()
                param_name_ops = [pop_op(stack, ins) for _ in range(npos + nkwonly)]
                param_name_ops.reverse()
                cells = [pop_op(stack, ins) for _ in range(ncells)]
                cells.reverse()
                r = alloc_reg()
                ops.append(
                    MidOp(
                        "make_closure_raw",
                        dst=r,
                        args=(
                            target_fid,
                            tuple(cells),
                            tuple(param_name_ops),
                            tuple(pos_defaults),
                            tuple(kw_defaults_raw),
                            npos,
                            nposonly,
                            vararg_name_op,
                            kwarg_name_op,
                        ),
                        line=ln,
                        core_ip=cur_ip,
                    )
                )
                stack.append(r)
                continue

            if op == OP.CELLIFY:
                slot = int(ins.args[0])
                if slot < 0:
                    raise AOTError(f"negative CELLIFY slot {slot} at ip={cur_ip} in {name}")
                if slot > max_local_seen:
                    max_local_seen = slot
                cellified_locals.add(slot)
                ops.append(MidOp("cellify", dst=None, args=(slot,), line=ln, core_ip=cur_ip))
                continue

            if op == OP.LOAD_CELL_REF:
                slot = int(ins.args[0])
                if slot < 0:
                    raise AOTError(f"negative LOAD_CELL_REF slot {slot} at ip={cur_ip} in {name}")
                if slot > max_local_seen:
                    max_local_seen = slot
                cellified_locals.add(slot)
                r = alloc_reg()
                ops.append(MidOp("load_cell_ref", dst=r, args=(slot,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.LOAD_DEREF:
                idx = int(ins.args[0])
                if idx < 0:
                    raise AOTError(f"negative LOAD_DEREF index {idx} at ip={cur_ip} in {name}")
                uses_closure_cells = True
                if idx > max_deref_index:
                    max_deref_index = idx
                r = alloc_reg()
                deref_regs.add(r.index)
                ops.append(MidOp("load_deref", dst=r, args=(idx,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.IMPORT:
                mod_id = int(ins.args[0])
                module_meta.used_modules.add(mod_id)
                mod_name = {0: "math", 1: "random", 2: "os", 3: "re", 4: "sys"}.get(mod_id)
                if mod_name is not None and mod_name in program.names:
                    module_meta.import_written_globals.add(program.names[mod_name])
                r = alloc_reg()
                ops.append(MidOp("import_module", dst=r, args=(mod_id,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.JMP:
                target_bid = get_fallthrough_block(int(ins.args[0]))
                _emit_slot_sync(ops, stack, len(stack), alloc_reg, ln, cur_ip)
                blk.terminator = Terminator("jump", (target_bid,), ln, cur_ip)
                blk.succs.append(target_bid)
                terminated = True
                break

            if op in (OP.JZ, OP.JNZ):
                cond = pop_op(stack, ins)
                target_bid = get_fallthrough_block(int(ins.args[0]))
                fall_bid = get_fallthrough_block(cur_ip + 1)
                _emit_slot_sync(ops, stack, len(stack), alloc_reg, ln, cur_ip)
                if op == OP.JZ:
                    # jump to target_bid if falsy, else fall_bid
                    blk.terminator = Terminator("branch", (cond, fall_bid, target_bid), ln, cur_ip)
                else:
                    # jump to target_bid if truthy, else fall_bid
                    blk.terminator = Terminator("branch", (cond, target_bid, fall_bid), ln, cur_ip)
                blk.succs.extend([fall_bid, target_bid])
                terminated = True
                break

            if op == OP.FOR_ITER:
                exit_bid = get_fallthrough_block(int(ins.args[0]))
                body_bid = get_fallthrough_block(cur_ip + 1)
                iter_op = stack[-1]
                item_reg = alloc_reg()
                # Ensure all slots below iterator are synced; iterator itself stays in Slot(len(stack) - 1).
                _emit_slot_sync(ops, stack, len(stack), alloc_reg, ln, cur_ip)
                iter_slot_idx = len(stack) - 1
                item_slot_idx = len(stack)
                if item_slot_idx + 1 > max_slots:
                    max_slots = item_slot_idx + 1
                blk.terminator = Terminator(
                    "for_iter",
                    (Slot(iter_slot_idx), item_reg, Slot(item_slot_idx), body_bid, exit_bid),
                    ln,
                    cur_ip,
                )
                blk.succs.extend([body_bid, exit_bid])
                terminated = True
                break

            if op == OP.RET:
                val = pop_op(stack, ins)
                blk.terminator = Terminator("return", (val,), ln, cur_ip)
                terminated = True
                break

            if op == OP.HALT:
                val = stack.pop() if stack else None
                blk.terminator = Terminator("halt", (val,), ln, cur_ip)
                terminated = True
                break

            if op == OP.RAISE:
                module_meta.uses_raise = True
                exc_val = pop_op(stack, ins)
                blk.terminator = Terminator("raise", (exc_val,), ln, cur_ip)
                terminated = True
                break

            if op == OP.TRY:
                module_meta.uses_try = True
                catch_ip, finally_ip = int(ins.args[0]), int(ins.args[1])
                tend_ip = try_end_by_ip.get(cur_ip, cur_ip + 1)
                body_bid = get_fallthrough_block(cur_ip + 1)
                catch_bid = get_fallthrough_block(catch_ip) if catch_ip != 0 else -1
                finally_bid = get_fallthrough_block(finally_ip) if finally_ip != 0 else -1
                end_bid = get_fallthrough_block(tend_ip)
                reachable_end_bid = end_bid if end_bid in entry_depths else -1
                _emit_slot_sync(ops, stack, len(stack), alloc_reg, ln, cur_ip)
                blk.terminator = Terminator(
                    "try_enter",
                    (cur_ip, body_bid, catch_bid, finally_bid, reachable_end_bid),
                    ln,
                    cur_ip,
                )
                blk.succs.append(body_bid)
                if catch_bid >= 0:
                    blk.succs.append(catch_bid)
                if finally_bid >= 0:
                    blk.succs.append(finally_bid)
                if reachable_end_bid >= 0:
                    blk.succs.append(reachable_end_bid)
                terminated = True
                break

            if op == OP.END_TRY:
                module_meta.uses_try = True
                _emit_slot_sync(ops, stack, len(stack), alloc_reg, ln, cur_ip)
                blk.terminator = Terminator("end_try", (), ln, cur_ip)
                terminated = True
                break

            raise AOTError(f"unsupported opcode {op.name} at ip={cur_ip} in {name}")

        if not terminated:
            next_bid = get_fallthrough_block(blk.end_ip)
            _emit_slot_sync(ops, stack, len(stack), alloc_reg, instrs[blk.end_ip - 1].line, blk.end_ip - 1)
            blk.terminator = Terminator("jump", (next_bid,), instrs[blk.end_ip - 1].line, blk.end_ip - 1)
            blk.succs.append(next_bid)

        blk.ops = ops
        if len(stack) > max_slots:
            max_slots = len(stack)

    # Populate predecessor lists.
    for blk in blocks:
        for s in blk.succs:
            if blk.block_id not in blocks[s].preds:
                blocks[s].preds.append(blk.block_id)

    # 3b. Cross-block constant & deref propagation across stack-boundary Slots!
    # Resolves keyword/parameter name IDs even when ternary/control-flow splits a call site
    # (e.g. `print(1, sep=('-' if cond else ','))`) and propagates `LOAD_DEREF` across blocks.
    _NON_CONST = object()
    reachable_bids = set(entry_depths.keys())
    entry_slot_consts: dict[int, dict[int, Any]] = {bid: {} for bid in reachable_bids}
    entry_slot_derefs: dict[int, set[int]] = {bid: set() for bid in reachable_bids}

    for _iter in range(max(8, len(reachable_bids) * 4)):
        prop_changed = False
        for bid in sorted(reachable_bids):
            blk = blocks[bid]
            cur_slot_consts: dict[int, Any] = dict(entry_slot_consts[bid])
            cur_slot_derefs: set[int] = set(entry_slot_derefs[bid])
            cur_reg_consts: dict[int, Any] = {}
            cur_reg_derefs: set[int] = set()

            def lookup_const(opnd: Operand) -> Any:
                if isinstance(opnd, Reg):
                    if opnd.index in cur_reg_consts:
                        return cur_reg_consts[opnd.index]
                    if opnd.index in name_const_ints:
                        return name_const_ints[opnd.index]
                    return _NON_CONST
                return cur_slot_consts.get(opnd.index, _NON_CONST)

            def is_deref(opnd: Operand) -> bool:
                if isinstance(opnd, Reg):
                    return opnd.index in cur_reg_derefs or opnd.index in deref_regs
                return opnd.index in cur_slot_derefs

            for mop in blk.ops:
                if mop.kind == "move":
                    src = mop.args[0]
                    cval = lookup_const(src)
                    dflag = is_deref(src)
                    if isinstance(mop.dst, Slot):
                        cur_slot_consts[mop.dst.index] = cval
                        if dflag:
                            cur_slot_derefs.add(mop.dst.index)
                        else:
                            cur_slot_derefs.discard(mop.dst.index)
                    elif isinstance(mop.dst, Reg):
                        cur_reg_consts[mop.dst.index] = cval
                        if dflag:
                            cur_reg_derefs.add(mop.dst.index)
                elif mop.kind == "store_local":
                    slot_idx, val_op = mop.args
                    if is_deref(val_op) and slot_idx not in cellified_locals:
                        cellified_locals.add(slot_idx)
                        prop_changed = True

            # Propagate exit slot facts to reachable successors.
            if blk.terminator.kind == "for_iter":
                item_slot = blk.terminator.args[2]
                if isinstance(item_slot, Slot):
                    cur_slot_consts[item_slot.index] = _NON_CONST
                    cur_slot_derefs.discard(item_slot.index)

            for succ in blk.succs:
                if succ not in reachable_bids:
                    continue
                succ_depth = blocks[succ].entry_depth
                s_consts = entry_slot_consts[succ]
                s_derefs = entry_slot_derefs[succ]
                for sidx in range(succ_depth):
                    val = cur_slot_consts.get(sidx, _NON_CONST)
                    if sidx not in s_consts:
                        s_consts[sidx] = val
                        prop_changed = True
                    elif s_consts[sidx] is not _NON_CONST and s_consts[sidx] != val:
                        s_consts[sidx] = _NON_CONST
                        prop_changed = True
                    if sidx in cur_slot_derefs and sidx not in s_derefs:
                        s_derefs.add(sidx)
                        prop_changed = True
        if not prop_changed:
            break

    # Finalize pending keyword/closure name_id resolutions using converged per-block slot constants.
    for bid in sorted(reachable_bids):
        blk = blocks[bid]
        s_consts = entry_slot_consts[bid]

        def resolve_name_id(opnd: Operand, core_ip: int, label: str) -> str:
            if isinstance(opnd, Reg):
                val = name_const_ints.get(opnd.index, _NON_CONST)
            else:
                val = s_consts.get(opnd.index, _NON_CONST)
            if val is _NON_CONST or not isinstance(val, int) or val not in id_to_name:
                raise AOTError(f"dynamic {label} unsupported in AOT at ip={core_ip}")
            return id_to_name[val]

        for idx, mop in enumerate(blk.ops):
            if mop.kind == "call_builtin_kw_raw":
                bid_val, cargs, kw_pairs_raw = mop.args
                kw_pairs = tuple(
                    (resolve_name_id(k_op, mop.core_ip, "keyword name id"), v_op)
                    for k_op, v_op in kw_pairs_raw
                )
                blk.ops[idx] = MidOp("call_builtin_kw", dst=mop.dst, args=(bid_val, cargs, kw_pairs), line=mop.line, core_ip=mop.core_ip)
            elif mop.kind == "call_obj_kw_raw":
                callee, cargs, kw_pairs_raw = mop.args
                kw_pairs = tuple(
                    (resolve_name_id(k_op, mop.core_ip, "keyword name id"), v_op)
                    for k_op, v_op in kw_pairs_raw
                )
                blk.ops[idx] = MidOp("call_obj_kw", dst=mop.dst, args=(callee, cargs, kw_pairs), line=mop.line, core_ip=mop.core_ip)
            elif mop.kind == "make_closure_raw":
                (
                    target_fid,
                    cells,
                    param_name_ops,
                    pos_defaults,
                    kw_defaults_raw,
                    npos,
                    nposonly,
                    vararg_name_op,
                    kwarg_name_op,
                ) = mop.args
                param_names = tuple(
                    resolve_name_id(p_op, mop.core_ip, "closure parameter name")
                    for p_op in param_name_ops
                )
                kw_defaults = tuple(
                    (resolve_name_id(k_op, mop.core_ip, "closure kw-default name"), v_op)
                    for k_op, v_op in kw_defaults_raw
                )
                vararg_name = (
                    resolve_name_id(vararg_name_op, mop.core_ip, "closure vararg name")
                    if vararg_name_op is not None
                    else None
                )
                kwarg_name = (
                    resolve_name_id(kwarg_name_op, mop.core_ip, "closure kwarg name")
                    if kwarg_name_op is not None
                    else None
                )
                blk.ops[idx] = MidOp(
                    "make_closure",
                    dst=mop.dst,
                    args=(
                        target_fid,
                        cells,
                        param_names,
                        pos_defaults,
                        kw_defaults,
                        npos,
                        nposonly,
                        vararg_name,
                        kwarg_name,
                    ),
                    line=mop.line,
                    core_ip=mop.core_ip,
                )

    mid_fn = MidFunction(
        func_id=func_id,
        name=name,
        entry_ip=entry_ip,
        end_ip=end_ip,
        param_count=param_count,
        blocks=blocks,
        num_regs=next_reg,
        num_slots=max_slots,
        num_locals=max(param_count, max_local_seen + 1),
        cellified_locals=cellified_locals,
        uses_closure_cells=uses_closure_cells,
        max_deref_index=max_deref_index,
        const_ints=const_ints,
    )

    # 4. Detect structured native RangeLoop candidates!
    # 4. Bind single-predecessor `for_iter` body entry ops directly to the loop's unique
    #    SSA `yield_reg` (eliminating cross-loop type pollution on shared stack `Slot(k)`),
    #    then detect structured unboxed `range(...)` loops.
    _bind_for_iter_yield_regs(mid_fn)
    _detect_range_loops(mid_fn)

    # 5. Validate structured TRY regions (for Phase 4 pyext).
    if func_tries:
        _validate_try_regions(mid_fn, func_tries, ip_to_block, get_fallthrough_block, reachable_bids)

    return mid_fn


def _bind_for_iter_yield_regs(fn: MidFunction) -> None:
    """Rewrite single-pred `for_iter` body's leading `item_slot` read to its unique `yield_reg`."""
    blocks = fn.blocks
    for blk in blocks:
        if blk.terminator.kind != "for_iter":
            continue
        _iter_slot, yield_reg, item_slot, body_bid, _exit_bid = blk.terminator.args
        if not isinstance(yield_reg, Reg) or not isinstance(item_slot, Slot):
            continue
        body_blk = blocks[body_bid]
        if len(body_blk.preds) != 1 or body_blk.preds[0] != blk.block_id or not body_blk.ops:
            continue
        first = body_blk.ops[0]
        if first.kind == "store_local" and first.args[1] == item_slot:
            first.args = (first.args[0], yield_reg)
        elif first.kind == "store_global" and first.args[1] == item_slot:
            first.args = (first.args[0], yield_reg)
        elif first.kind == "unpack_sequence" and first.args[0] == item_slot:
            first.args = (yield_reg, first.args[1])


def _detect_range_loops(fn: MidFunction) -> None:
    """Identify `call_builtin(RANGE, 1..3) -> get_iter -> move s_k -> jump B_loop(for_iter s_k)`."""
    blocks = fn.blocks
    for blk in blocks:
        if blk.terminator.kind != "jump" or len(blk.ops) < 3:
            continue
        loop_bid = blk.terminator.args[0]
        loop_blk = blocks[loop_bid]
        if loop_blk.terminator.kind != "for_iter" or loop_blk.ops:
            continue
        iter_slot_op, yield_reg, _item_slot, _body_bid, exit_bid = loop_blk.terminator.args
        if not isinstance(iter_slot_op, Slot):
            continue
        iter_slot = iter_slot_op.index

        # Check last 3 ops of init block:
        #   op[-3]: call_builtin(BuiltinID.RANGE, args) -> r_range  (1..3 args)
        #   op[-2]: get_iter(r_range) -> r_iter
        #   op[-1]: move(r_iter) -> Slot(iter_slot)
        op_move = blk.ops[-1]
        op_iter = blk.ops[-2]
        op_range = blk.ops[-3]
        if (
            op_move.kind != "move"
            or not isinstance(op_move.dst, Slot)
            or op_move.dst.index != iter_slot
            or op_iter.kind != "get_iter"
            or op_iter.dst != op_move.args[0]
            or op_range.kind != "call_builtin"
            or op_range.args[0] != int(BuiltinID.RANGE)
            or op_range.dst != op_iter.args[0]
        ):
            continue
        range_args = op_range.args[1]
        if not (1 <= len(range_args) <= 3):
            continue

        # Verify r_range and r_iter are single-use (only consumed by op_iter / op_move)
        # so eliding them cannot leave dangling nil reads in non-standard bytecode.
        r_range = op_range.dst
        r_iter = op_iter.dst
        single_use = True
        for ob in blocks:
            for oidx, mop in enumerate(ob.ops):
                if ob is blk and oidx in (len(blk.ops) - 2, len(blk.ops) - 1):
                    continue
                for used in _iter_operands(mop):
                    if used == r_range or used == r_iter:
                        single_use = False
                        break
                if not single_use:
                    break
            if not single_use:
                break
            for used in _iter_term_operands(ob.terminator):
                if used == r_range or used == r_iter:
                    single_use = False
                    break
            if not single_use:
                break
        if not single_use:
            continue

        # Verify no OTHER block writes `iter_slot` as a predecessor of `loop_blk`
        # and `iter_slot` is never read by any MidOp inside the loop except `loop_blk`'s for_iter.
        # (Remember: a nested `for` loop uses a higher slot index `iter_slot + 1`, and a
        # sequential loop after `exit_bid` may reuse `iter_slot` AFTER this loop finishes!)
        # Walk blocks reachable from `loop_blk`'s body without crossing `exit_bid` to check:
        body_bid = loop_blk.terminator.args[3]
        seen_body: set[int] = set()
        q: deque[int] = deque([body_bid])
        valid = True
        while q and valid:
            cur = q.popleft()
            if cur in seen_body or cur == exit_bid or cur == loop_bid:
                continue
            seen_body.add(cur)
            cb = blocks[cur]
            for mop in cb.ops:
                # Any op reading or overwriting Slot(iter_slot) inside the loop body disqualifies it.
                if isinstance(mop.dst, Slot) and mop.dst.index == iter_slot:
                    valid = False
                    break
                for a in _iter_operands(mop):
                    if isinstance(a, Slot) and a.index == iter_slot:
                        valid = False
                        break
            if not valid:
                break
            for a in _iter_term_operands(cb.terminator):
                if isinstance(a, Slot) and a.index == iter_slot:
                    valid = False
                    break
            for succ in cb.succs:
                q.append(succ)

        # Also check all predecessors of `loop_blk` are either `blk` (init) or inside `seen_body` (back-edges).
        if valid:
            for pred in loop_blk.preds:
                if pred != blk.block_id and pred not in seen_body:
                    valid = False
                    break
        if valid:
            fn.range_loops.append(
                RangeLoopInfo(
                    init_block_id=blk.block_id,
                    init_op_index=len(blk.ops) - 3,
                    get_iter_op_index=len(blk.ops) - 2,
                    loop_block_id=loop_bid,
                    iter_slot=iter_slot,
                    arg_operands=tuple(range_args),
                    exit_block_id=exit_bid,
                    yield_reg=yield_reg,
                )
            )


def _iter_operands(mop: MidOp):
    for a in mop.args:
        if isinstance(a, (Reg, Slot)):
            yield a
        elif isinstance(a, tuple):
            for sub in a:
                if isinstance(sub, (Reg, Slot)):
                    yield sub
                elif isinstance(sub, tuple):
                    for sub2 in sub:
                        if isinstance(sub2, (Reg, Slot)):
                            yield sub2


def _iter_term_operands(term: Terminator):
    for a in term.args:
        if isinstance(a, (Reg, Slot)):
            yield a


def _validate_try_regions(
    fn: MidFunction,
    func_tries: list[tuple[int, int, int, int]],
    ip_to_block: dict[int, int],
    get_fallthrough_block,
    reachable_bids: set[int],
) -> None:
    """Validate single-entry, well-nested TRY regions for structured C++ try/catch emission."""
    # Sort outer-first (ascending try_ip, descending end_ip).
    sorted_tries = sorted(func_tries, key=lambda t: (t[0], -t[1]))
    regions: list[TryRegion] = []
    for idx, (try_ip, end_ip, catch_ip, finally_ip) in enumerate(sorted_tries):
        if try_ip not in ip_to_block:
            continue
        try_bid = ip_to_block[try_ip]
        if try_bid not in reachable_bids:
            continue
        if end_ip <= try_ip:
            fn.try_validation_error = f"invalid TRY region end_ip={end_ip} <= try_ip={try_ip}"
            return
        if catch_ip != 0 and not (try_ip < catch_ip < end_ip):
            fn.try_validation_error = (
                f"invalid TRY catch_ip={catch_ip} outside ({try_ip}, {end_ip})"
            )
            return
        if finally_ip != 0 and not (try_ip < finally_ip < end_ip):
            fn.try_validation_error = (
                f"invalid TRY finally_ip={finally_ip} outside ({try_ip}, {end_ip})"
            )
            return
        if catch_ip != 0 and finally_ip != 0 and not (catch_ip < finally_ip):
            fn.try_validation_error = (
                f"invalid TRY handler order catch_ip={catch_ip} >= finally_ip={finally_ip}"
            )
            return
        end_bid = get_fallthrough_block(end_ip)
        reg = TryRegion(
            region_id=idx,
            try_ip=try_ip,
            end_ip=end_ip,
            catch_ip=catch_ip,
            finally_ip=finally_ip,
            try_block_id=try_bid,
            body_entry_block_id=get_fallthrough_block(try_ip + 1),
            catch_block_id=get_fallthrough_block(catch_ip) if catch_ip != 0 else -1,
            finally_block_id=get_fallthrough_block(finally_ip) if finally_ip != 0 else -1,
            end_block_id=end_bid if end_bid in reachable_bids else -1,
        )
        regions.append(reg)

    # Check proper nesting (no partial overlap).
    for i, a in enumerate(regions):
        for b in regions[i + 1 :]:
            if a.try_ip < b.try_ip < a.end_ip < b.end_ip:
                fn.try_validation_error = (
                    f"overlapping TRY regions [{a.try_ip},{a.end_ip}) and [{b.try_ip},{b.end_ip})"
                )
                return

    # Assign parent/child hierarchy and partition reachable blocks into body/catch/finally.
    for reg in regions:
        for blk in fn.blocks:
            if blk.block_id not in reachable_bids or blk.start_ip >= blk.end_ip:
                continue
            if reg.try_ip < blk.start_ip < reg.end_ip:
                if reg.finally_ip != 0 and blk.start_ip >= reg.finally_ip:
                    reg.finally_blocks.add(blk.block_id)
                elif reg.catch_ip != 0 and blk.start_ip >= reg.catch_ip:
                    reg.catch_blocks.add(blk.block_id)
                else:
                    reg.body_blocks.add(blk.block_id)

    for child in regions:
        best_parent: TryRegion | None = None
        for cand in regions:
            if cand.region_id != child.region_id and cand.try_ip < child.try_ip and child.end_ip <= cand.end_ip:
                if best_parent is None or cand.try_ip > best_parent.try_ip:
                    best_parent = cand
        if best_parent is not None:
            child.parent_id = best_parent.region_id
            best_parent.children.append(child)

    # Verify single-entry and safe finally control flow over reachable blocks only.
    for reg in regions:
        interior = reg.body_blocks | reg.catch_blocks | reg.finally_blocks
        for blk in fn.blocks:
            if blk.block_id not in reachable_bids:
                continue
            if blk.block_id in interior or blk.block_id == reg.try_block_id:
                continue
            for succ in blk.succs:
                if succ in interior:
                    fn.try_validation_error = (
                        f"unstructured jump from ip={blk.start_ip} into TRY region [{reg.try_ip},{reg.end_ip})"
                    )
                    return
        # Also verify no jump from body jumps directly into catch/finally (except via TRY/END_TRY).
        for bid in reg.body_blocks:
            blk = fn.blocks[bid]
            for succ in blk.succs:
                if succ in reg.catch_blocks or succ in reg.finally_blocks:
                    fn.try_validation_error = (
                        f"unstructured jump from TRY body ip={blk.start_ip} directly into handler"
                    )
                    return
        # Reject jumps from catch back into body or directly into finally (except structured END_TRY).
        for bid in reg.catch_blocks:
            blk = fn.blocks[bid]
            for succ in blk.succs:
                if succ in reg.body_blocks or succ in reg.finally_blocks:
                    fn.try_validation_error = (
                        f"unstructured jump from TRY catch ip={blk.start_ip} into body/finally"
                    )
                    return
        # Reject return or outward jump/branch from inside finally_blocks (emitted inside a C++ lambda).
        for bid in reg.finally_blocks:
            blk = fn.blocks[bid]
            tkind = blk.terminator.kind
            if tkind in ("return", "return_none", "halt"):
                fn.try_validation_error = (
                    f"{tkind} inside finally block ip={blk.start_ip} is unsupported in AOT"
                )
                return
            if tkind in ("jump", "branch", "for_iter", "try_enter"):
                for succ in blk.succs:
                    if succ not in reg.finally_blocks:
                        fn.try_validation_error = (
                            f"outward jump from finally block ip={blk.start_ip} to block {succ} is unsupported in AOT"
                        )
                        return

    fn.try_regions = regions


def lower_program_to_mid_ir(program: Program) -> MidModule:
    """Lower a SpaceLang v1 Core IR `Program` into a register-based `MidModule`."""
    id_to_name = {nid: name for name, nid in program.names.items()}
    def_end_by_ip: dict[int, int] = {}
    func_param_counts: dict[int, int] = {}

    for ip, ins in enumerate(program.instrs):
        if OP(ins.op) == OP.DEF:
            fid = int(ins.args[0])
            param_count = int(ins.args[1])
            func_param_counts[fid] = param_count
            if fid in program.funcs:
                def_end_by_ip[ip] = program.funcs[fid][1]
            else:
                def_end_by_ip[ip] = ip + 1

    try_end_by_ip = {try_ip: end_ip for try_ip, end_ip, _, _ in program.try_table}

    # Detect constant-pooled globals initialized in the straight-line module prologue
    # (`PUSH_INT; STORE_GLOBAL __const*` before any control-flow/branch target)
    # so MAKE_CLOSURE / CALL_*_KW recover compile-time name_ids even on pre-optimized .sp files.
    store_counts: dict[int, int] = {}
    jump_targets: set[int] = set()
    for ins in program.instrs:
        op = OP(ins.op)
        if op == OP.STORE_GLOBAL:
            gid = int(ins.args[0])
            store_counts[gid] = store_counts.get(gid, 0) + 1
        elif op in (OP.JMP, OP.JZ, OP.JNZ, OP.FOR_ITER):
            jump_targets.add(int(ins.args[0]))
        elif op == OP.TRY:
            if int(ins.args[0]) != 0:
                jump_targets.add(int(ins.args[0]))
            if int(ins.args[1]) != 0:
                jump_targets.add(int(ins.args[1]))

    const_candidates: dict[int, int] = {}
    for ip, ins in enumerate(program.instrs):
        if ip > 0 and ip in jump_targets:
            break
        op = OP(ins.op)
        if op in (
            OP.JMP,
            OP.JZ,
            OP.JNZ,
            OP.FOR_ITER,
            OP.DEF,
            OP.TRY,
            OP.END_TRY,
            OP.RET,
            OP.HALT,
            OP.RAISE,
            OP.CALL_USER,
            OP.CALL_OBJ,
            OP.CALL_OBJ_KW,
            OP.CALL_OBJ_EX,
            OP.CALL_METHOD,
            OP.IMPORT,
        ):
            break
        if op == OP.STORE_GLOBAL and ip > 0 and OP(program.instrs[ip - 1].op) == OP.PUSH_INT:
            gid = int(ins.args[0])
            const_candidates[gid] = int(program.instrs[ip - 1].args[0])

    const_globals = {
        gid: val
        for gid, val in const_candidates.items()
        if store_counts.get(gid, 0) == 1 and id_to_name.get(gid, "").startswith("__const")
    }

    placeholder_main = MidFunction(func_id=None, name="__main__", entry_ip=0, end_ip=len(program.instrs))
    module = MidModule(
        program=program,
        id_to_name=id_to_name,
        main_func=placeholder_main,
        functions={},
    )

    module.main_func = _lower_function(
        program=program,
        id_to_name=id_to_name,
        func_id=None,
        name="__main__",
        entry_ip=0,
        end_ip=len(program.instrs),
        param_count=0,
        def_end_by_ip=def_end_by_ip,
        try_end_by_ip=try_end_by_ip,
        module_meta=module,
        const_globals=const_globals,
    )

    for fid, (f_entry, f_end) in sorted(program.funcs.items()):
        pcount = func_param_counts.get(fid, 0)
        mid_fn = _lower_function(
            program=program,
            id_to_name=id_to_name,
            func_id=fid,
            name=f"fn_{fid}",
            entry_ip=f_entry,
            end_ip=f_end,
            param_count=pcount,
            def_end_by_ip=def_end_by_ip,
            try_end_by_ip=try_end_by_ip,
            module_meta=module,
            const_globals=const_globals,
        )
        mmeta = program.mutability_meta.get(fid)
        if mmeta is not None:
            mid_fn.unmut_params = mmeta.unmut_params
            mid_fn.mut_params = mmeta.mut_params
            mid_fn.unmut_locals = mmeta.unmut_locals
            mid_fn.deep_unmut_locals = mmeta.deep_unmut_locals
        module.functions[fid] = mid_fn

    return module
