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
            return 0
        if op in (OP.BUILD_LIST, OP.BUILD_TUPLE, OP.BUILD_SET, OP.CONCAT):
            return 1 - int(ins.args[0])
        if op == OP.BUILD_DICT:
            return 1 - 2 * int(ins.args[0])
        if op == OP.UNPACK_SEQUENCE:
            return int(ins.args[0]) - 1
        if op in (OP.CALL_USER, OP.CALL_BUILTIN):
            return 1 - int(ins.args[1])
        if op == OP.CALL_BUILTIN_KW:
            return 1 - int(ins.args[1]) - 2 * int(ins.args[2])
        if op == OP.CALL_METHOD:
            return -int(ins.args[1])
        if op == OP.CALL_OBJ:
            return -int(ins.args[0])
        if op == OP.CALL_OBJ_KW:
            return -int(ins.args[0]) - 2 * int(ins.args[1])
        if op == OP.MAKE_CLOSURE:
            _, ncells, _nposonly, npos, nkwonly, nposdef, nkwdef, flags = [int(x) for x in ins.args]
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
                enqueue(get_fallthrough_block(skip_to), depth, tstack)
                terminated = True
                break
            if op == OP.JMP:
                enqueue(get_fallthrough_block(int(ins.args[0])), depth, tstack)
                terminated = True
                break
            if op in (OP.JZ, OP.JNZ):
                depth -= 1
                enqueue(get_fallthrough_block(int(ins.args[0])), depth, tstack)
                enqueue(get_fallthrough_block(cur_ip + 1), depth, tstack)
                terminated = True
                break
            if op == OP.FOR_ITER:
                if depth < 1:
                    raise AOTError(f"FOR_ITER with empty stack at ip={cur_ip} in {name}")
                enqueue(get_fallthrough_block(int(ins.args[0])), depth - 1, tstack)
                enqueue(get_fallthrough_block(cur_ip + 1), depth + 1, tstack)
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
                    enqueue(get_fallthrough_block(tend_ip), depth, tstack[:-1])
                terminated = True
                break
            if op in (OP.RET, OP.HALT, OP.RAISE):
                terminated = True
                break
            depth += instr_stack_delta(ins)
            if depth < 0:
                raise AOTError(f"stack underflow at ip={cur_ip} ({op.name}) in {name}")
        if not terminated:
            enqueue(get_fallthrough_block(blk.end_ip), depth, tstack)

    # 3. Abstract-execute each reachable block to produce register-based MidOps!
    next_reg = 0
    max_slots = 0
    max_local_seen = param_count - 1
    cellified_locals: set[int] = set()
    deref_regs: set[int] = set()
    uses_closure_cells = False
    max_deref_index = -1
    const_ints: dict[int, int] = {}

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
                if slot > max_local_seen:
                    max_local_seen = slot
                r = alloc_reg()
                ops.append(MidOp("load_local", dst=r, args=(slot,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.STORE_LOCAL:
                slot = int(ins.args[0])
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
                    const_ints[r.index] = const_globals[name_id]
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
                else:
                    raise AOTError(f"unsupported STACK subop {sub} at ip={cur_ip}")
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
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("build_list", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_TUPLE:
                cnt = int(ins.args[0])
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("build_tuple", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_SET:
                cnt = int(ins.args[0])
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("build_set", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.BUILD_DICT:
                cnt = int(ins.args[0])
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
                elems = tuple(stack[len(stack) - cnt :]) if cnt else ()
                if cnt:
                    del stack[len(stack) - cnt :]
                r = alloc_reg()
                ops.append(MidOp("concat", dst=r, args=elems, line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.UNPACK_SEQUENCE:
                cnt = int(ins.args[0])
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
                module_meta.used_builtins.add(bid_val)
                # CALL_BUILTIN_KW pops positional FIRST, then keywords!
                cargs = tuple(stack[len(stack) - npos :]) if npos else ()
                if npos:
                    del stack[len(stack) - npos :]
                kw_pairs: list[tuple[str, Operand]] = []
                for _ in range(nkw):
                    kv_val = pop_op(stack, ins)
                    kv_name_op = pop_op(stack, ins)
                    if not isinstance(kv_name_op, Reg) or kv_name_op.index not in const_ints:
                        raise AOTError(f"dynamic keyword name id unsupported in AOT at ip={cur_ip}")
                    kw_name_id = const_ints[kv_name_op.index]
                    kw_pairs.append((id_to_name[kw_name_id], kv_val))
                kw_pairs.reverse()
                r = alloc_reg()
                ops.append(
                    MidOp("call_builtin_kw", dst=r, args=(bid_val, cargs, tuple(kw_pairs)), line=ln, core_ip=cur_ip)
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
                # CALL_OBJ_KW pops keywords FIRST, then positional, then callable!
                kw_pairs = []
                for _ in range(nkw):
                    kv_val = pop_op(stack, ins)
                    kv_name_op = pop_op(stack, ins)
                    if not isinstance(kv_name_op, Reg) or kv_name_op.index not in const_ints:
                        raise AOTError(f"dynamic keyword name id unsupported in AOT at ip={cur_ip}")
                    kw_name_id = const_ints[kv_name_op.index]
                    kw_pairs.append((id_to_name[kw_name_id], kv_val))
                kw_pairs.reverse()
                cargs = tuple(stack[len(stack) - npos :]) if npos else ()
                if npos:
                    del stack[len(stack) - npos :]
                callee = pop_op(stack, ins)
                r = alloc_reg()
                ops.append(
                    MidOp("call_obj_kw", dst=r, args=(callee, cargs, tuple(kw_pairs)), line=ln, core_ip=cur_ip)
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
                module_meta.escaped_funcs.add(target_fid)
                if flags & CLOSURE_FLAG_LEGACY:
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

                def pop_const_name() -> str:
                    op_name = pop_op(stack, ins)
                    if not isinstance(op_name, Reg) or op_name.index not in const_ints:
                        raise AOTError(f"dynamic closure parameter name unsupported in AOT at ip={cur_ip}")
                    return id_to_name[const_ints[op_name.index]]

                kwarg_name = pop_const_name() if (flags & CLOSURE_FLAG_KWARGS) else None
                vararg_name = pop_const_name() if (flags & CLOSURE_FLAG_VARARGS) else None
                kw_defaults: list[tuple[str, Operand]] = []
                for _ in range(nkwdef):
                    dval = pop_op(stack, ins)
                    dname = pop_const_name()
                    kw_defaults.append((dname, dval))
                kw_defaults.reverse()
                pos_defaults = [pop_op(stack, ins) for _ in range(nposdef)]
                pos_defaults.reverse()
                param_names = [pop_const_name() for _ in range(npos + nkwonly)]
                param_names.reverse()
                cells = [pop_op(stack, ins) for _ in range(ncells)]
                cells.reverse()
                r = alloc_reg()
                ops.append(
                    MidOp(
                        "make_closure",
                        dst=r,
                        args=(
                            target_fid,
                            tuple(cells),
                            tuple(param_names),
                            tuple(pos_defaults),
                            tuple(kw_defaults),
                            npos,
                            nposonly,
                            vararg_name,
                            kwarg_name,
                        ),
                        line=ln,
                        core_ip=cur_ip,
                    )
                )
                stack.append(r)
                continue

            if op == OP.CELLIFY:
                slot = int(ins.args[0])
                if slot > max_local_seen:
                    max_local_seen = slot
                cellified_locals.add(slot)
                ops.append(MidOp("cellify", dst=None, args=(slot,), line=ln, core_ip=cur_ip))
                continue

            if op == OP.LOAD_CELL_REF:
                slot = int(ins.args[0])
                if slot > max_local_seen:
                    max_local_seen = slot
                cellified_locals.add(slot)
                r = alloc_reg()
                ops.append(MidOp("load_cell_ref", dst=r, args=(slot,), line=ln, core_ip=cur_ip))
                stack.append(r)
                continue

            if op == OP.LOAD_DEREF:
                idx = int(ins.args[0])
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
                _emit_slot_sync(ops, stack, len(stack), alloc_reg, ln, cur_ip)
                blk.terminator = Terminator(
                    "try_enter",
                    (cur_ip, body_bid, catch_bid, finally_bid, end_bid),
                    ln,
                    cur_ip,
                )
                blk.succs.append(body_bid)
                if catch_bid >= 0:
                    blk.succs.append(catch_bid)
                if finally_bid >= 0:
                    blk.succs.append(finally_bid)
                blk.succs.append(end_bid)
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
    _detect_range_loops(mid_fn)

    # 5. Validate structured TRY regions (for Phase 4 pyext).
    if func_tries:
        _validate_try_regions(mid_fn, func_tries, ip_to_block, get_fallthrough_block)

    return mid_fn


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
) -> None:
    """Validate single-entry, well-nested TRY regions for structured C++ try/catch emission."""
    # Sort outer-first (ascending try_ip, descending end_ip).
    sorted_tries = sorted(func_tries, key=lambda t: (t[0], -t[1]))
    regions: list[TryRegion] = []
    for idx, (try_ip, end_ip, catch_ip, finally_ip) in enumerate(sorted_tries):
        if try_ip not in ip_to_block:
            continue
        reg = TryRegion(
            region_id=idx,
            try_ip=try_ip,
            end_ip=end_ip,
            catch_ip=catch_ip,
            finally_ip=finally_ip,
            try_block_id=ip_to_block[try_ip],
            body_entry_block_id=get_fallthrough_block(try_ip + 1),
            catch_block_id=get_fallthrough_block(catch_ip) if catch_ip != 0 else -1,
            finally_block_id=get_fallthrough_block(finally_ip) if finally_ip != 0 else -1,
            end_block_id=get_fallthrough_block(end_ip),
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

    # Assign parent/child hierarchy and partition blocks into body/catch/finally.
    for reg in regions:
        for blk in fn.blocks:
            if blk.start_ip >= blk.end_ip:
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

    # Verify single-entry: no jump from outside [try_ip, end_ip) may enter any interior block!
    for reg in regions:
        interior = reg.body_blocks | reg.catch_blocks | reg.finally_blocks
        for blk in fn.blocks:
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

    # Detect constant-pooled globals (e.g. __const0 initialized once via PUSH_INT; STORE_GLOBAL)
    # so MAKE_CLOSURE / CALL_*_KW recover compile-time name_ids even on pre-optimized .sp files.
    store_counts: dict[int, int] = {}
    const_candidates: dict[int, int] = {}
    for ip, ins in enumerate(program.instrs):
        if OP(ins.op) == OP.STORE_GLOBAL:
            gid = int(ins.args[0])
            store_counts[gid] = store_counts.get(gid, 0) + 1
            if ip > 0 and OP(program.instrs[ip - 1].op) == OP.PUSH_INT:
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
        module.functions[fid] = _lower_function(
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

    return module
