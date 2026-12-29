from __future__ import annotations

from collections import Counter, deque

from .ir import BinOp, BuiltinID, FOLDABLE_BINOPS, Instr, JUMP_OPS, OP, Program

_MAX_FOLD_PASSES = 8
_MAX_FOLD_INT_BITS = 16_384
_MIN_INT64 = -(1 << 63)
_MAX_INT64 = (1 << 63) - 1
_MIN_POOL_INT_ABS = 5


def _copy_instruction(instr: Instr) -> Instr:
    return Instr(instr.op, list(instr.args), line=instr.line)


def _branch_targets(program: Program) -> set[int]:
    targets = {
        int(instr.args[0])
        for instr in program.instrs
        if instr.op in JUMP_OPS and instr.args
    }
    for instr in program.instrs:
        if instr.op == OP.TRY and instr.args:
            if int(instr.args[0]) != 0:
                targets.add(int(instr.args[0]))
            if len(instr.args) > 1 and int(instr.args[1]) != 0:
                targets.add(int(instr.args[1]))
    for _try_ip, end_ip, catch_ip, finally_ip in program.try_table:
        targets.add(int(end_ip))
        if catch_ip:
            targets.add(int(catch_ip))
        if finally_ip:
            targets.add(int(finally_ip))
    return targets


def _remap_program(
    program: Program,
    instrs: list[Instr],
    index_map: list[int],
    *,
    live_funcs: set[int] | None = None,
    live_ips: set[int] | None = None,
) -> Program:
    def remap(ip: int) -> int:
        if 0 <= ip < len(index_map):
            return index_map[ip]
        if ip == len(index_map):
            return len(instrs)
        return ip

    for instr in instrs:
        if instr.op in JUMP_OPS and instr.args:
            instr.args[0] = remap(int(instr.args[0]))
        elif instr.op == OP.TRY:
            if int(instr.args[0]) != 0:
                instr.args[0] = remap(int(instr.args[0]))
            if int(instr.args[1]) != 0:
                instr.args[1] = remap(int(instr.args[1]))
    return Program(
        instrs=instrs,
        names=dict(program.names),
        labels={name: remap(ip) for name, ip in program.labels.items()},
        funcs={
            func_id: (remap(entry), remap(end))
            for func_id, (entry, end) in program.funcs.items()
            if live_funcs is None or func_id in live_funcs
        },
        try_table=[
            (
                remap(try_ip),
                remap(end_ip),
                remap(catch_ip) if catch_ip else 0,
                remap(finally_ip) if finally_ip else 0,
            )
            for try_ip, end_ip, catch_ip, finally_ip in program.try_table
            if live_ips is None or try_ip in live_ips
        ],
        mutability_meta={
            func_id: meta
            for func_id, meta in program.mutability_meta.items()
            if live_funcs is None or func_id in live_funcs
        },
    )


def _fold_pass_once(program: Program) -> tuple[Program, bool]:
    instrs = program.instrs
    targets = _branch_targets(program)
    output: list[Instr] = []
    index_map = [0] * (len(instrs) + 1)
    changed = False
    i = 0
    while i < len(instrs):
        index_map[i] = len(output)
        folded: list[Instr] | None = None
        consumed = 1

        if (
            i + 2 < len(instrs)
            and i + 1 not in targets
            and i + 2 not in targets
            and instrs[i].op == OP.PUSH_INT
            and instrs[i + 1].op == OP.PUSH_INT
            and instrs[i + 2].op == OP.OP
        ):
            left = int(instrs[i].args[0])
            right = int(instrs[i + 1].args[0])
            op_id = int(instrs[i + 2].args[0])
            operation = FOLDABLE_BINOPS.get(op_id)
            can_fold = operation is not None
            if op_id in (BinOp.MOD, BinOp.FLOORDIV) and right == 0:
                can_fold = False
            elif op_id == BinOp.MUL and left != 0 and right != 0:
                if abs(left).bit_length() + abs(right).bit_length() > _MAX_FOLD_INT_BITS:
                    can_fold = False
            elif op_id == BinOp.LSHIFT:
                if (
                    right < 0
                    or right > _MAX_FOLD_INT_BITS
                    or (left != 0 and abs(left).bit_length() > _MAX_FOLD_INT_BITS - right)
                ):
                    can_fold = False
            elif op_id == BinOp.RSHIFT:
                if right < 0 or right > _MAX_FOLD_INT_BITS:
                    can_fold = False
            if can_fold and operation is not None:
                value = operation(left, right)
                if isinstance(value, bool):
                    folded = [
                        Instr(OP.PUSH_INT, [int(value)], line=instrs[i].line),
                        Instr(OP.CALL_BUILTIN, [int(BuiltinID.BOOL), 1], line=instrs[i].line),
                    ]
                    consumed = 3
                elif isinstance(value, int) and _MIN_INT64 <= value <= _MAX_INT64:
                    folded = [Instr(OP.PUSH_INT, [value], line=instrs[i].line)]
                    consumed = 3

        if (
            folded is None
            and i + 1 < len(instrs)
            and i + 1 not in targets
            and instrs[i].op == OP.PUSH_INT
            and instrs[i + 1].op == OP.UNARY_INVERT
        ):
            value = ~int(instrs[i].args[0])
            if _MIN_INT64 <= value <= _MAX_INT64:
                folded = [Instr(OP.PUSH_INT, [value], line=instrs[i].line)]
                consumed = 2

        if (
            folded is None
            and i + 2 < len(instrs)
            and instrs[i].op == OP.PUSH_STR
            and instrs[i + 1].op == OP.PUSH_STR
            and (
                (
                    instrs[i + 2].op == OP.CONCAT
                    and int(instrs[i + 2].args[0]) == 2
                )
                or (
                    instrs[i + 2].op == OP.OP
                    and int(instrs[i + 2].args[0]) == BinOp.ADD
                )
            )
            and i + 1 not in targets
            and i + 2 not in targets
        ):
            first = [int(value) for value in instrs[i].args[1:]]
            second = [int(value) for value in instrs[i + 1].args[1:]]
            if len(first) == int(instrs[i].args[0]) and len(second) == int(instrs[i + 1].args[0]):
                chars = first + second
                chunks = [chars[start:start + 1000] for start in range(0, len(chars), 1000)] or [[]]
                folded = [
                    Instr(OP.PUSH_STR, [len(chunk), *chunk], line=instrs[i].line)
                    for chunk in chunks
                ]
                if len(chunks) > 1:
                    folded.append(Instr(OP.CONCAT, [len(chunks)], line=instrs[i].line))
                consumed = 3

        if folded is None:
            output.append(_copy_instruction(instrs[i]))
        else:
            changed = True
            output.extend(folded)
            for skipped in range(i + 1, i + consumed):
                index_map[skipped] = index_map[i]
        i += consumed
    index_map[len(instrs)] = len(output)
    return _remap_program(program, output, index_map), changed


def _fold_pass(program: Program) -> Program:
    current = program
    for _ in range(_MAX_FOLD_PASSES):
        current, changed = _fold_pass_once(current)
        if not changed:
            break
    return current


def _match_try_end_ops(program: Program) -> tuple[dict[int, list[int]], dict[int, tuple[int, int]]]:
    """Map each TRY ip to its matching END_TRY ips, and each END_TRY ip to (end_ip, finally_ip)."""
    try_end_ops: dict[int, list[int]] = {}
    end_try_targets: dict[int, tuple[int, int]] = {}
    try_meta = {try_ip: (end_ip, finally_ip) for try_ip, end_ip, _, finally_ip in program.try_table}
    pending: list[list[int]] = []
    for idx, instr in enumerate(program.instrs):
        op = OP(instr.op)
        if op == OP.TRY:
            catch_ip = int(instr.args[0]) if instr.args else 0
            finally_ip = int(instr.args[1]) if len(instr.args) > 1 else 0
            expected = 1 + int(catch_ip != 0) + int(finally_ip != 0)
            pending.append([idx, expected, finally_ip])
            try_end_ops[idx] = []
        elif op == OP.END_TRY and pending:
            active = pending[-1]
            try_ip = active[0]
            try_end_ops[try_ip].append(idx)
            end_ip, finally_ip = try_meta.get(try_ip, (idx + 1, active[2]))
            end_try_targets[idx] = (end_ip, finally_ip)
            active[1] -= 1
            if active[1] == 0:
                pending.pop()
    return try_end_ops, end_try_targets


def _reachable_instructions(program: Program) -> tuple[set[int], set[int]]:
    count = len(program.instrs)
    if count == 0:
        return set(), set()
    functions_by_id = program.funcs
    try_end_ops, end_try_targets = _match_try_end_ops(program)
    work = deque([0])
    visited: set[int] = set()
    kept_structural: set[int] = set()
    live_funcs: set[int] = set()

    def mark_function(func_id: int) -> None:
        if func_id not in functions_by_id:
            return
        entry_ip, _ = functions_by_id[func_id]
        live_funcs.add(func_id)
        if entry_ip > 0 and OP(program.instrs[entry_ip - 1].op) == OP.DEF:
            kept_structural.add(entry_ip - 1)
        work.append(entry_ip)

    while work:
        ip = work.popleft()
        if ip < 0 or ip >= count or ip in visited:
            continue
        visited.add(ip)
        instr = program.instrs[ip]
        op = OP(instr.op)
        if op == OP.HALT or op == OP.RET:
            continue
        if op == OP.JMP:
            work.append(int(instr.args[0]))
            continue
        if op in {OP.JZ, OP.JNZ, OP.FOR_ITER}:
            work.append(int(instr.args[0]))
            work.append(ip + 1)
            continue
        if op == OP.TRY:
            if int(instr.args[0]) != 0:
                work.append(int(instr.args[0]))
            if len(instr.args) > 1 and int(instr.args[1]) != 0:
                work.append(int(instr.args[1]))
            # Preserve all structurally matched END_TRY markers for live TRY
            # blocks so re-encoding/parsing preserves TRY/END_TRY pairing.
            kept_structural.update(try_end_ops.get(ip, ()))
        if op == OP.END_TRY:
            target_info = end_try_targets.get(ip)
            if target_info is not None:
                end_ip, finally_ip = target_info
                work.append(end_ip)
                if finally_ip != 0:
                    work.append(finally_ip)
                continue
        if op == OP.DEF:
            func_id = int(instr.args[0])
            entry_ip, end_ip = functions_by_id.get(func_id, (ip + 1, ip + 1))
            # Reachable top-level OP.DEF functions stay live as module entrypoints
            # (for call_function_sandboxed / verify_behavioral).
            live_funcs.add(func_id)
            work.append(entry_ip)
            work.append(end_ip)
            continue
        if op == OP.CALL_USER and instr.args:
            mark_function(int(instr.args[0]))
        elif op == OP.MAKE_CLOSURE and instr.args:
            mark_function(int(instr.args[0]))
        work.append(ip + 1)
    return visited | kept_structural, live_funcs


def _dead_code_pass(program: Program) -> Program:
    reachable, live_funcs = _reachable_instructions(program)
    live_try_count = sum(1 for try_ip, _, _, _ in program.try_table if try_ip in reachable)
    if (
        len(reachable) == len(program.instrs)
        and len(live_funcs) == len(program.funcs)
        and live_try_count == len(program.try_table)
    ):
        return program

    index_map = [0] * (len(program.instrs) + 1)
    kept: list[Instr] = []
    for ip, instr in enumerate(program.instrs):
        index_map[ip] = len(kept)
        if ip in reachable:
            kept.append(_copy_instruction(instr))
    index_map[len(program.instrs)] = len(kept)
    return _remap_program(program, kept, index_map, live_funcs=live_funcs, live_ips=reachable)


def _constant_pool(program: Program) -> Program:
    counts = Counter(
        int(instr.args[0])
        for instr in program.instrs
        if instr.op == OP.PUSH_INT
    )
    repeated = {
        value for value, count in counts.items()
        if count > 1 and abs(value) > _MIN_POOL_INT_ABS
    }
    if not repeated:
        return program

    names = dict(program.names)
    next_id = max(names.values(), default=-1) + 1
    pool_names: dict[int, int] = {}
    initializers: list[Instr] = []
    for instr in program.instrs:
        if instr.op != OP.PUSH_INT:
            continue
        value = int(instr.args[0])
        if value not in repeated or value in pool_names:
            continue
        base_name = f"__const{len(pool_names)}"
        name = base_name
        suffix = 0
        while name in names:
            suffix += 1
            name = f"{base_name}_{suffix}"
        name_id = next_id
        next_id += 1
        names[name] = name_id
        pool_names[value] = name_id
        initializers.extend(
            [
                Instr(OP.PUSH_INT, [value], line=instr.line),
                Instr(OP.STORE_GLOBAL, [name_id], line=instr.line),
            ]
        )

    index_map = [0] * (len(program.instrs) + 1)
    output: list[Instr] = []
    for ip, instr in enumerate(program.instrs):
        index_map[ip] = len(initializers) + len(output)
        if instr.op == OP.PUSH_INT and int(instr.args[0]) in pool_names:
            output.append(Instr(OP.LOAD_GLOBAL, [pool_names[int(instr.args[0])]], line=instr.line))
        else:
            output.append(_copy_instruction(instr))
    index_map[len(program.instrs)] = len(initializers) + len(output)
    rewritten = _remap_program(program, [*initializers, *output], index_map)
    rewritten.names = names
    return rewritten


def _compress_source(program: Program) -> Program:
    counts = Counter(
        int(instr.args[0])
        for instr in program.instrs
        if instr.op == OP.PUSH_INT
    )
    replacements: dict[int, list[Instr]] = {}
    for ip, instr in enumerate(program.instrs):
        if instr.op != OP.PUSH_INT:
            continue
        value = int(instr.args[0])
        if abs(value) <= 1000 or (abs(value) <= 32767 and counts[value] != 1):
            continue
        remaining = abs(value)
        factors: list[int] = []
        divisor = 2
        while divisor <= 32767 and divisor * divisor <= remaining:
            while remaining % divisor == 0:
                factors.append(divisor)
                remaining //= divisor
            divisor += 1
        if 1 < remaining <= 32767:
            factors.append(remaining)
            remaining = 1
        if remaining == 1 and len(factors) >= 2:
            if value < 0:
                factors[0] = -factors[0]
            replacement = [Instr(OP.PUSH_INT, [factors[0]], line=instr.line)]
            for factor in factors[1:]:
                replacement.append(Instr(OP.PUSH_INT, [factor], line=instr.line))
                replacement.append(Instr(OP.OP, [int(BinOp.MUL)], line=instr.line))
        elif abs(value) <= 32767:
            continue
        else:
            digits = []
            remaining = abs(value)
            while remaining:
                digits.append(remaining % 32767)
                remaining //= 32767
            digits.reverse()
            sign = -1 if value < 0 else 1
            replacement = [Instr(OP.PUSH_INT, [sign * digits[0]], line=instr.line)]
            for digit in digits[1:]:
                replacement.extend(
                    [
                        Instr(OP.PUSH_INT, [32767], line=instr.line),
                        Instr(OP.OP, [int(BinOp.MUL)], line=instr.line),
                    ]
                )
                if digit:
                    replacement.extend(
                        [
                            Instr(OP.PUSH_INT, [sign * digit], line=instr.line),
                            Instr(OP.OP, [int(BinOp.ADD)], line=instr.line),
                        ]
                    )
        replacements[ip] = replacement

    if not replacements:
        return program

    old_to_new = [0] * (len(program.instrs) + 1)
    output: list[Instr] = []
    for ip, instr in enumerate(program.instrs):
        old_to_new[ip] = len(output)
        output.extend(replacements.get(ip, [_copy_instruction(instr)]))
    old_to_new[len(program.instrs)] = len(output)
    return _remap_program(program, output, old_to_new)


def optimize(
    program: Program,
    *,
    fold: bool = True,
    constant_pool: bool = True,
    dead_code: bool = True,
    compress_source: bool = False,
) -> Program:
    optimized = _fold_pass(program) if fold else program
    if dead_code:
        optimized = _dead_code_pass(optimized)
    if constant_pool:
        optimized = _constant_pool(optimized)
    if compress_source:
        optimized = _compress_source(optimized)
    return optimized


__all__ = ["optimize"]
