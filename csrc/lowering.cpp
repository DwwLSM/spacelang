// =============================================================================
// Core Module: csrc/lowering.cpp  (Core IR Validation & Exec-IR Superinstruction Lowering)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Validates every Core IR instruction shape, opcode range (`0..48`),
//       non-negative operand indices, and Unicode scalar range (`0..0x10FFFF`,
//       excluding UTF-16 surrogates `0xD800..0xDFFF`) before lowering.
//     - Fused `Exec-IR` superinstructions preserve exact observable semantics
//       and jump-target alignment with the un-fused Core IR; fusion never crosses
//       jump targets, function boundaries, or `TRY`/`END_TRY` blocks.
//   Ownership & Boundaries:
//     - Runs under the CPython GIL during `VM` construction; interns identifier
//       and constant `PyUnicodeObject*` objects owned by the `VM` instance.
//     - Rejects NUL bytes in identifier names and malformed instruction shapes
//       deterministically with `pybind11::value_error`.
//   Concurrency & Complexity:
//     - Pure per-VM load-time pass; O(N) time and O(N) space over `N` Core IR
//       instructions.
//   Why Not:
//     - Why fuse common local/jump/arithmetic patterns at load time in C++
//       rather than adding new Core IR opcodes? Keeping optimizations in Exec-IR
//       preserves the 49-opcode `.sp` v2 wire format and self-hosting parity.
// =============================================================================

#include "vm.hpp"
#include "exec_ir.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <Python.h>

namespace spacelang {

namespace {

pybind11::object intern_unicode(const char* text) {
    PyObject* raw = PyUnicode_InternFromString(text);
    if (raw == nullptr) {
        throw pybind11::error_already_set();
    }
    return pybind11::reinterpret_steal<pybind11::object>(raw);
}

pybind11::object intern_unicode(const std::string& text) {
    if (text.find('\0') != std::string::npos) {
        throw pybind11::value_error("identifier name must not contain NUL bytes");
    }
    PyObject* raw = PyUnicode_FromStringAndSize(
        text.data(),
        static_cast<Py_ssize_t>(text.size())
    );
    if (raw == nullptr) {
        throw pybind11::error_already_set();
    }
    PyUnicode_InternInPlace(&raw);
    return pybind11::reinterpret_steal<pybind11::object>(raw);
}

}  // namespace

VM::VM(pybind11::object program) {
    static constexpr std::size_t expected[] = {
        0, 1, 1, 1, 1, 1, 1, 2, 2, 2,
        1, 1, 1, 1, 0, 0, 0, 2, 0, 1,
        1, 0, 0, 1, 1, 1, 1, 1, 0, 1,
        1, 0, 0, 0, 0, 1, 2, 0, 3, 1,
        8, 1, 1, 1, 1, 2, 0, 0, 0,
    };
    static_assert(
        std::size(expected) == static_cast<std::size_t>(CORE_HALT) + 1,
        "expected arg count table must cover every CoreOpcode"
    );

    const auto source = program.attr("instrs").cast<pybind11::sequence>();
    core_instrs_.reserve(static_cast<std::size_t>(source.size()));
    std::vector<std::int64_t> raw_args;
    for (const auto item : source) {
        CoreInstr instr;
        const auto opcode = item.attr("op").cast<std::int64_t>();
        if (opcode < 0 || opcode > kMaxCoreOpcode) {
            throw pybind11::value_error("invalid native VM opcode");
        }
        instr.op = static_cast<std::uint8_t>(opcode);
        instr.line = item.attr("line").cast<std::int32_t>();
        const auto args = item.attr("args").cast<pybind11::sequence>();
        const auto arg_count = static_cast<std::size_t>(args.size());
        raw_args.clear();
        raw_args.reserve(arg_count);
        for (std::size_t index = 0; index < arg_count; ++index) {
            raw_args.push_back(args[static_cast<pybind11::ssize_t>(index)].cast<std::int64_t>());
        }
        if (instr.op == CORE_PUSH_STR
            ? (raw_args.empty() || raw_args[0] < 0 || raw_args[0] > 1000
                || raw_args.size() != static_cast<std::size_t>(raw_args[0]) + 1)
            : raw_args.size() != expected[instr.op]) {
            throw pybind11::value_error("invalid native VM instruction shape");
        }
        for (std::size_t index = 0; index < raw_args.size(); ++index) {
            if (!(instr.op == CORE_PUSH_INT && index == 0) && raw_args[index] < 0) {
                throw pybind11::value_error("native VM arguments must be non-negative");
            }
            if (instr.op == CORE_PUSH_STR && index > 0
                && (raw_args[index] > 0x10FFFF
                    || (raw_args[index] >= 0xD800 && raw_args[index] <= 0xDFFF))) {
                throw pybind11::value_error("native VM string code point is not a valid Unicode scalar value");
            }
        }
        if (instr.op == CORE_PUSH_STR) {
            std::u32string text;
            const auto length = static_cast<std::size_t>(raw_args[0]);
            text.reserve(length);
            for (std::size_t index = 0; index < length; ++index) {
                text.push_back(static_cast<char32_t>(raw_args[index + 1]));
            }
            PyObject* str_obj = PyUnicode_FromKindAndData(
                PyUnicode_4BYTE_KIND,
                text.data(),
                static_cast<Py_ssize_t>(text.size())
            );
            if (str_obj == nullptr) {
                throw pybind11::error_already_set();
            }
            instr.arg0 = static_cast<std::int64_t>(str_constants_.size());
            str_constants_.push_back(pybind11::reinterpret_steal<pybind11::object>(str_obj));
        } else if (arg_count == 1) {
            instr.arg0 = raw_args[0];
        } else if (arg_count == 2) {
            instr.arg0 = raw_args[0];
            instr.arg1 = raw_args[1];
        } else if (arg_count > 2) {
            instr.arg0 = static_cast<std::int64_t>(extra_args_.size());
            extra_args_.insert(extra_args_.end(), raw_args.begin(), raw_args.end());
        }
        core_instrs_.push_back(instr);
    }

    const auto source_names = program.attr("names").cast<pybind11::dict>();
    std::int64_t max_dense_name_id = -1;
    std::vector<std::pair<std::int64_t, std::string>> loaded_names;
    loaded_names.reserve(static_cast<std::size_t>(source_names.size()));
    for (const auto item : source_names) {
        const auto name_id = pybind11::cast<std::int64_t>(item.second);
        auto name_str = pybind11::cast<std::string>(item.first);
        if (name_id >= 0 && name_id < kDenseTableLimit && name_id > max_dense_name_id) {
            max_dense_name_id = name_id;
        }
        loaded_names.emplace_back(name_id, std::move(name_str));
    }
    if (max_dense_name_id >= 0) {
        const auto dense_size = static_cast<std::size_t>(max_dense_name_id) + 1;
        dense_names_.resize(dense_size);
        dense_name_present_.assign(dense_size, 0);
        dense_name_objects_.resize(dense_size);
    }
    for (auto& entry : loaded_names) {
        if (entry.first >= 0 && entry.first < kDenseTableLimit) {
            const auto idx = static_cast<std::size_t>(entry.first);
            dense_names_[idx] = std::move(entry.second);
            dense_name_present_[idx] = 1;
        } else {
            sparse_names_.emplace(entry.first, std::move(entry.second));
        }
    }

    const auto source_funcs = program.attr("funcs").cast<pybind11::dict>();
    std::int64_t max_dense_func_id = -1;
    std::vector<std::pair<std::int64_t, FuncBounds>> loaded_funcs;
    loaded_funcs.reserve(static_cast<std::size_t>(source_funcs.size()));
    const auto max_core_ip = static_cast<std::int64_t>(core_instrs_.size());
    for (const auto item : source_funcs) {
        const auto func_id = pybind11::cast<std::int64_t>(item.first);
        const auto bounds = item.second.cast<pybind11::sequence>();
        if (bounds.size() != 2) {
            throw pybind11::value_error("invalid function bounds entry");
        }
        const auto entry = bounds[0].cast<std::int64_t>();
        const auto end = bounds[1].cast<std::int64_t>();
        if (entry < 0 || end < entry || end > max_core_ip) {
            throw pybind11::value_error("function bounds out of range");
        }
        const FuncBounds fb{entry, end, 0};
        if (func_id >= 0 && func_id < kDenseTableLimit && func_id > max_dense_func_id) {
            max_dense_func_id = func_id;
        }
        loaded_funcs.emplace_back(func_id, fb);
    }
    if (max_dense_func_id >= 0) {
        core_dense_funcs_.resize(static_cast<std::size_t>(max_dense_func_id) + 1);
    }
    for (const auto& entry : loaded_funcs) {
        if (entry.first >= 0 && entry.first < kDenseTableLimit) {
            core_dense_funcs_[static_cast<std::size_t>(entry.first)] = entry.second;
        } else {
            core_sparse_funcs_[entry.first] = entry.second;
        }
    }

    const auto source_tries = program.attr("try_table").cast<pybind11::sequence>();
    try_end_by_ip_.reserve(static_cast<std::size_t>(source_tries.size()));
    for (const auto item : source_tries) {
        const auto entry = item.cast<pybind11::sequence>();
        if (entry.size() != 4) {
            throw pybind11::value_error("invalid try-table entry");
        }
        try_end_by_ip_.emplace(entry[0].cast<std::int64_t>(), entry[1].cast<std::int64_t>());
    }

    cache_python_objects();
    build_global_slot_table();
}

void VM::cache_python_objects() {
    const auto vm_py = pybind11::module_::import("spacelang.vm_py");
    cell_type_ = vm_py.attr("Cell");
    closure_type_ = vm_py.attr("Closure");

    errors_module_ = pybind11::module_::import("spacelang.errors");
    space_error_type_ = errors_module_.attr("SpaceError");
    runtime_error_type_ = errors_module_.attr("RuntimeError");

    const auto modules = pybind11::module_::import("spacelang.modules");
    do_import_ = modules.attr("do_import");

    const auto builtins_module = pybind11::module_::import("builtins");
    bytes_type_ = builtins_module.attr("bytes");
    static const char* const builtin_names[] = {
        "print", "input", "len", "int", "float", "str", "bool", "abs",
        "range", "type", "open", "getattr", "setattr", "callable", "repr", "isinstance", "set",
    };
    builtins_.resize(kTotalBuiltinSlots);
    for (std::size_t idx = 0; idx < std::size(builtin_names); ++idx) {
        builtins_[idx] = builtins_module.attr(builtin_names[idx]);
    }
    const auto builtins_py = pybind11::module_::import("spacelang.builtins_py");
    builtins_[13] = builtins_py.attr("_builtin_callable");

    for (std::size_t idx = 0; idx < dense_names_.size(); ++idx) {
        if (dense_name_present_[idx]) {
            dense_name_objects_[idx] = intern_unicode(dense_names_[idx]);
        }
    }
    sparse_name_objects_.reserve(sparse_names_.size());
    for (const auto& entry : sparse_names_) {
        sparse_name_objects_.emplace(entry.first, intern_unicode(entry.second));
    }
    cell_value_name_ = intern_unicode("value");
    cell_initialized_name_ = intern_unicode("initialized");
    PyObject* raw_bit_length = PyObject_GetAttrString(
        reinterpret_cast<PyObject*>(&PyLong_Type),
        "bit_length"
    );
    if (raw_bit_length == nullptr) {
        throw pybind11::error_already_set();
    }
    int_bit_length_fn_ = pybind11::reinterpret_steal<pybind11::object>(raw_bit_length);

    static const char* const closure_field_names[] = {
        "func_id",
        "cells",
        "arg_count",
        "parameter_names",
        "defaults",
        "positional_count",
        "vararg_name",
        "kwarg_name",
        "positional_only_count",
    };
    static_assert(
        std::size(closure_field_names) == static_cast<std::size_t>(ClosureField::Count),
        "every ClosureField needs a name"
    );
    for (std::size_t index = 0; index < std::size(closure_field_names); ++index) {
        closure_fields_[index] = intern_unicode(closure_field_names[index]);
    }
}

void VM::build_global_slot_table() {
    global_slot_keys_.clear();
    global_slot_by_name_id_.clear();
    for (const auto& instr : core_instrs_) {
        if (instr.op != CORE_LOAD_GLOBAL && instr.op != CORE_STORE_GLOBAL) {
            continue;
        }
        const std::int64_t name_id = instr.arg0;
        if (global_slot_by_name_id_.find(name_id) != global_slot_by_name_id_.end()) {
            continue;
        }
        PyObject* key = nullptr;
        if (name_id >= 0 && static_cast<std::size_t>(name_id) < dense_name_objects_.size()) {
            key = dense_name_objects_[static_cast<std::size_t>(name_id)].ptr();
        } else {
            const auto found = sparse_name_objects_.find(name_id);
            if (found != sparse_name_objects_.end()) {
                key = found->second.ptr();
            }
        }
        if (key == nullptr) {
            continue;
        }
        if (global_slot_keys_.size() >= 65536) {
            break;
        }
        const auto slot = static_cast<std::uint16_t>(global_slot_keys_.size());
        global_slot_by_name_id_.emplace(name_id, slot);
        global_slot_keys_.push_back(key);
    }
}

const VM::LoweredProgram& VM::ensure_lowered(bool fuse) {
    LoweredProgram& target = fuse ? fast_prog_ : sandbox_prog_;
    if (!target.built) {
        lower_into(target, fuse);
    }
    return target;
}

void VM::lower_into(LoweredProgram& target, bool fuse) {
    target.instrs.clear();
    target.debug.clear();
    target.dense_funcs.clear();
    target.sparse_funcs.clear();

    const std::size_t core_size = core_instrs_.size();
    const auto core_size_i64 = static_cast<std::int64_t>(core_size);

    std::vector<std::uint8_t> is_leader(core_size + 1, 0);
    if (core_size > 0) {
        is_leader[0] = 1;
    }
    const auto mark_leader = [&](std::int64_t ip) {
        if (ip >= 0 && ip < core_size_i64) {
            is_leader[static_cast<std::size_t>(ip)] = 1;
        }
    };

    for (const auto& fb : core_dense_funcs_) {
        if (fb.entry >= 0) {
            mark_leader(fb.entry);
            mark_leader(fb.end);
        }
    }
    for (const auto& entry : core_sparse_funcs_) {
        mark_leader(entry.second.entry);
        mark_leader(entry.second.end);
    }
    for (std::size_t ci = 0; ci < core_size; ++ci) {
        const auto& ins = core_instrs_[ci];
        switch (ins.op) {
            case CORE_JMP:
            case CORE_JZ:
            case CORE_JNZ:
            case CORE_FOR_ITER:
                mark_leader(ins.arg0);
                break;
            case CORE_TRY: {
                mark_leader(static_cast<std::int64_t>(ci));
                mark_leader(static_cast<std::int64_t>(ci + 1));
                if (ins.arg0 != 0) {
                    mark_leader(ins.arg0);
                }
                if (ins.arg1 != 0) {
                    mark_leader(ins.arg1);
                }
                const auto found = try_end_by_ip_.find(static_cast<std::int64_t>(ci));
                if (found != try_end_by_ip_.end()) {
                    mark_leader(found->second);
                }
                break;
            }
            default:
                break;
        }
    }

    const auto lookup_name_ptr = [&](std::int64_t name_id) -> PyObject* {
        if (name_id >= 0 && static_cast<std::size_t>(name_id) < dense_name_objects_.size()) {
            return dense_name_objects_[static_cast<std::size_t>(name_id)].ptr();
        }
        const auto found = sparse_name_objects_.find(name_id);
        return found != sparse_name_objects_.end() ? found->second.ptr() : nullptr;
    };

    const auto lookup_global_slot = [&](std::int64_t name_id, std::uint16_t& out_slot) -> bool {
        const auto found = global_slot_by_name_id_.find(name_id);
        if (found == global_slot_by_name_id_.end()) {
            return false;
        }
        out_slot = found->second;
        return true;
    };

    const auto lookup_cached_builtin_ptr = [&](std::int64_t func_id) -> PyObject* {
        if (func_id >= 0 && func_id <= 16) {
            return builtins_[static_cast<std::size_t>(func_id)].ptr();
        }
        if (func_id >= 17 && func_id <= 25) {
            // Lazily load math.* builtins only if referenced by the program.
            return builtin(func_id).ptr();
        }
        // Keep random/os/re/sys (26..30) lazy until runtime invocation.
        return nullptr;
    };

    target.instrs.reserve(core_size + 2);
    target.debug.reserve(core_size + 2);
    std::vector<std::int32_t> core_to_exec(core_size + 1, 0);

    const auto emit = [&](const ExecInstr& exec, std::size_t core_ip, std::size_t span) {
        const auto exec_ip = static_cast<std::int32_t>(target.instrs.size());
        for (std::size_t k = 0; k < span; ++k) {
            core_to_exec[core_ip + k] = exec_ip;
        }
        target.instrs.push_back(exec);
        target.debug.push_back(DebugMeta{core_instrs_[core_ip].line, static_cast<std::int32_t>(core_ip)});
    };

    std::size_t ci = 0;
    while (ci < core_size) {
        const auto& ins = core_instrs_[ci];

        if (fuse) {
            // 1. Native FOR_RANGE loop pattern:
            //    CALL_BUILTIN 8 nargs (1..3); GET_ITER; FOR_ITER target [; STORE_LOCAL/GLOBAL]
            if (ins.op == CORE_CALL_BUILTIN
                && ins.arg0 == 8
                && ins.arg1 >= 1 && ins.arg1 <= 3
                && ci + 2 < core_size
                && !is_leader[ci + 1]
                && core_instrs_[ci + 1].op == CORE_GET_ITER
                && core_instrs_[ci + 2].op == CORE_FOR_ITER
                && core_instrs_[ci + 2].arg0 >= 0
                && core_instrs_[ci + 2].arg0 < core_size_i64) {
                ExecInstr init_exec;
                init_exec.op = EXEC_FOR_RANGE_INIT;
                init_exec.a = static_cast<std::uint16_t>(ins.arg1);
                emit(init_exec, ci, 2);

                const std::size_t for_ci = ci + 2;
                const auto raw_target = core_instrs_[for_ci].arg0;
                if (for_ci + 1 < core_size && !is_leader[for_ci + 1]) {
                    const auto& next_ins = core_instrs_[for_ci + 1];
                    std::uint16_t gslot = 0;
                    if (next_ins.op == CORE_STORE_LOCAL
                        && next_ins.arg0 >= 0
                        && next_ins.arg0 <= 65535) {
                        ExecInstr next_exec;
                        next_exec.op = EXEC_FOR_RANGE_NEXT_LOCAL;
                        next_exec.a = static_cast<std::uint16_t>(next_ins.arg0);
                        next_exec.imm.i64 = raw_target;
                        emit(next_exec, for_ci, 2);
                        ci += 4;
                        continue;
                    }
                    if (next_ins.op == CORE_STORE_GLOBAL
                        && lookup_global_slot(next_ins.arg0, gslot)) {
                        ExecInstr next_exec;
                        next_exec.op = EXEC_FOR_RANGE_NEXT_GLOBAL;
                        next_exec.a = gslot;
                        next_exec.imm.i64 = raw_target;
                        emit(next_exec, for_ci, 2);
                        ci += 4;
                        continue;
                    }
                }
                ExecInstr next_exec;
                next_exec.op = EXEC_FOR_RANGE_NEXT;
                next_exec.imm.i64 = raw_target;
                emit(next_exec, for_ci, 1);
                ci += 3;
                continue;
            }

            // 2. Intra-basic-block fused local patterns
            if (ins.op == CORE_LOAD_LOCAL && ins.arg0 >= 0 && ins.arg0 <= 65535) {
                // LOAD_LOCAL s; PUSH_INT imm32; OP (LT|LE|EQ); JZ target
                if (ci + 3 < core_size
                    && !is_leader[ci + 1] && !is_leader[ci + 2] && !is_leader[ci + 3]
                    && core_instrs_[ci + 1].op == CORE_PUSH_INT
                    && core_instrs_[ci + 1].arg0 >= std::numeric_limits<std::int32_t>::min()
                    && core_instrs_[ci + 1].arg0 <= std::numeric_limits<std::int32_t>::max()
                    && core_instrs_[ci + 2].op == CORE_OP
                    && (core_instrs_[ci + 2].arg0 == 7 || core_instrs_[ci + 2].arg0 == 10
                        || core_instrs_[ci + 2].arg0 == 6)
                    && core_instrs_[ci + 3].op == CORE_JZ
                    && core_instrs_[ci + 3].arg0 >= 0
                    && core_instrs_[ci + 3].arg0 < core_size_i64) {
                    ExecInstr fused;
                    const auto bop = core_instrs_[ci + 2].arg0;
                    fused.op = bop == 7 ? EXEC_LOCAL_IMM_LT_JZ
                        : (bop == 10 ? EXEC_LOCAL_IMM_LE_JZ : EXEC_LOCAL_IMM_EQ_JZ);
                    fused.a = static_cast<std::uint16_t>(ins.arg0);
                    fused.mid.i32 = static_cast<std::int32_t>(core_instrs_[ci + 1].arg0);
                    fused.imm.i64 = core_instrs_[ci + 3].arg0;
                    emit(fused, ci, 4);
                    ci += 4;
                    continue;
                }
                // LOAD_LOCAL a; LOAD_LOCAL b; OP ADD; STORE_LOCAL dst
                if (ci + 3 < core_size
                    && !is_leader[ci + 1] && !is_leader[ci + 2] && !is_leader[ci + 3]
                    && core_instrs_[ci + 1].op == CORE_LOAD_LOCAL
                    && core_instrs_[ci + 1].arg0 >= 0 && core_instrs_[ci + 1].arg0 <= 65535
                    && core_instrs_[ci + 2].op == CORE_OP && core_instrs_[ci + 2].arg0 == 1
                    && core_instrs_[ci + 3].op == CORE_STORE_LOCAL
                    && core_instrs_[ci + 3].arg0 >= 0 && core_instrs_[ci + 3].arg0 <= 65535) {
                    ExecInstr fused;
                    fused.op = EXEC_LOCAL_LOCAL_ADD_STORE;
                    fused.a = static_cast<std::uint16_t>(core_instrs_[ci + 3].arg0);
                    fused.mid.pair.b = static_cast<std::uint16_t>(ins.arg0);
                    fused.mid.pair.c = static_cast<std::uint16_t>(core_instrs_[ci + 1].arg0);
                    emit(fused, ci, 4);
                    ci += 4;
                    continue;
                }
                // LOAD_LOCAL s; PUSH_INT imm; OP (ADD|SUB|MUL)
                if (ci + 2 < core_size
                    && !is_leader[ci + 1] && !is_leader[ci + 2]
                    && core_instrs_[ci + 1].op == CORE_PUSH_INT
                    && core_instrs_[ci + 2].op == CORE_OP
                    && (core_instrs_[ci + 2].arg0 == 1 || core_instrs_[ci + 2].arg0 == 2
                        || core_instrs_[ci + 2].arg0 == 3)) {
                    ExecInstr fused;
                    const auto bop = core_instrs_[ci + 2].arg0;
                    fused.op = bop == 1 ? EXEC_LOCAL_IMM_ADD
                        : (bop == 2 ? EXEC_LOCAL_IMM_SUB : EXEC_LOCAL_IMM_MUL);
                    fused.a = static_cast<std::uint16_t>(ins.arg0);
                    fused.imm.i64 = core_instrs_[ci + 1].arg0;
                    emit(fused, ci, 3);
                    ci += 3;
                    continue;
                }
            }

            // 3. LOAD_GLOBAL g; PUSH_INT imm; OP (ADD|MUL)
            if (ins.op == CORE_LOAD_GLOBAL) {
                std::uint16_t gslot = 0;
                if (lookup_global_slot(ins.arg0, gslot)
                    && ci + 2 < core_size
                    && !is_leader[ci + 1] && !is_leader[ci + 2]
                    && core_instrs_[ci + 1].op == CORE_PUSH_INT
                    && core_instrs_[ci + 2].op == CORE_OP
                    && (core_instrs_[ci + 2].arg0 == 1 || core_instrs_[ci + 2].arg0 == 3)) {
                    ExecInstr fused;
                    fused.op = core_instrs_[ci + 2].arg0 == 1 ? EXEC_GLOBAL_IMM_ADD : EXEC_GLOBAL_IMM_MUL;
                    fused.a = gslot;
                    fused.imm.i64 = core_instrs_[ci + 1].arg0;
                    emit(fused, ci, 3);
                    ci += 3;
                    continue;
                }
            }

            // 4. OP ADD; STORE_GLOBAL g
            if (ins.op == CORE_OP && ins.arg0 == 1
                && ci + 1 < core_size && !is_leader[ci + 1]
                && core_instrs_[ci + 1].op == CORE_STORE_GLOBAL) {
                std::uint16_t gslot = 0;
                if (lookup_global_slot(core_instrs_[ci + 1].arg0, gslot)) {
                    ExecInstr fused;
                    fused.op = EXEC_ADD_STORE_GLOBAL;
                    fused.a = gslot;
                    emit(fused, ci, 2);
                    ci += 2;
                    continue;
                }
            }
        }

        // Standard 1:1 lowering into 16-byte ExecInstr
        ExecInstr exec;
        switch (ins.op) {
            case CORE_NOP:
                exec.op = EXEC_NOP;
                break;
            case CORE_PUSH_INT:
                exec.op = EXEC_PUSH_INT;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_PUSH_NONE:
                exec.op = EXEC_PUSH_NONE;
                break;
            case CORE_PUSH_STR:
                exec.op = EXEC_PUSH_STR;
                exec.imm.ptr = str_constants_[static_cast<std::size_t>(ins.arg0)].ptr();
                break;
            case CORE_LOAD_LOCAL:
                exec.op = EXEC_LOAD_LOCAL;
                if (ins.arg0 >= 0 && ins.arg0 <= 65535) {
                    exec.aux = 0;
                    exec.a = static_cast<std::uint16_t>(ins.arg0);
                } else {
                    exec.aux = 1;
                    exec.imm.i64 = ins.arg0;
                }
                break;
            case CORE_STORE_LOCAL:
                exec.op = EXEC_STORE_LOCAL;
                if (ins.arg0 >= 0 && ins.arg0 <= 65535) {
                    exec.aux = 0;
                    exec.a = static_cast<std::uint16_t>(ins.arg0);
                } else {
                    exec.aux = 1;
                    exec.imm.i64 = ins.arg0;
                }
                break;
            case CORE_LOAD_GLOBAL: {
                exec.op = EXEC_LOAD_GLOBAL;
                std::uint16_t gslot = 0;
                if (lookup_global_slot(ins.arg0, gslot)) {
                    exec.aux = 0;
                    exec.a = gslot;
                    exec.imm.ptr = global_slot_keys_[gslot];
                } else {
                    exec.aux = 1;
                    exec.imm.i64 = ins.arg0;
                }
                break;
            }
            case CORE_STORE_GLOBAL: {
                exec.op = EXEC_STORE_GLOBAL;
                std::uint16_t gslot = 0;
                if (lookup_global_slot(ins.arg0, gslot)) {
                    exec.aux = 0;
                    exec.a = gslot;
                    exec.imm.ptr = global_slot_keys_[gslot];
                } else {
                    exec.aux = 1;
                    exec.imm.i64 = ins.arg0;
                }
                break;
            }
            case CORE_OP:
                exec.op = binop_to_exec_op(ins.arg0);
                if (exec.op == EXEC_OP_BAD) {
                    exec.imm.i64 = ins.arg0;
                }
                break;
            case CORE_UNARY_INVERT:
                exec.op = EXEC_UNARY_INVERT;
                break;
            case CORE_STACK:
                switch (ins.arg0) {
                    case 1: exec.op = EXEC_DUP; break;
                    case 2: exec.op = EXEC_SWAP; break;
                    case 3: exec.op = EXEC_DROP; break;
                    case 4: exec.op = EXEC_OVER; break;
                    case 5: exec.op = EXEC_ROT; break;
                    default:
                        exec.op = EXEC_STACK_BAD;
                        exec.imm.i64 = ins.arg0;
                        break;
                }
                break;
            case CORE_JMP:
                exec.op = EXEC_JMP;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_JZ:
                exec.op = EXEC_JZ;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_JNZ:
                exec.op = EXEC_JNZ;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_CALL_USER:
                exec.op = EXEC_CALL_USER;
                exec.aux = 1;  // Resolved to fast path in Pass 2
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_CALL_BUILTIN:
                exec.op = EXEC_CALL_BUILTIN;
                if (ins.arg0 >= 0 && ins.arg0 <= std::numeric_limits<std::int32_t>::max()
                    && ins.arg1 >= 0 && ins.arg1 <= 65535) {
                    exec.aux = 0;
                    exec.a = static_cast<std::uint16_t>(ins.arg1);
                    exec.mid.i32 = static_cast<std::int32_t>(ins.arg0);
                    exec.imm.ptr = lookup_cached_builtin_ptr(ins.arg0);
                } else {
                    exec.aux = 1;
                }
                break;
            case CORE_CALL_BUILTIN_KW: {
                exec.op = EXEC_CALL_BUILTIN_KW;
                const auto base = static_cast<std::size_t>(ins.arg0);
                exec.mid.u32 = static_cast<std::uint32_t>(base);
                exec.imm.ptr = lookup_cached_builtin_ptr(extra_args_[base]);
                break;
            }
            case CORE_CALL_BUILTIN_EX:
                exec.op = EXEC_CALL_BUILTIN_EX;
                if (ins.arg0 >= 0 && ins.arg0 <= std::numeric_limits<std::int32_t>::max()) {
                    exec.aux = 0;
                    exec.mid.i32 = static_cast<std::int32_t>(ins.arg0);
                    exec.imm.ptr = lookup_cached_builtin_ptr(ins.arg0);
                } else {
                    exec.aux = 1;
                }
                break;
            case CORE_CALL_METHOD:
                exec.op = EXEC_CALL_METHOD;
                if (ins.arg1 >= 0 && ins.arg1 <= 65535) {
                    exec.aux = 0;
                    exec.a = static_cast<std::uint16_t>(ins.arg1);
                    exec.imm.ptr = lookup_name_ptr(ins.arg0);
                } else {
                    exec.aux = 1;
                }
                break;
            case CORE_CALL_OBJ:
                exec.op = EXEC_CALL_OBJ;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_CALL_OBJ_KW:
                exec.op = EXEC_CALL_OBJ_KW;
                exec.imm.i64 = ins.arg0;
                if (ins.arg1 >= 0 && ins.arg1 <= std::numeric_limits<std::int32_t>::max()) {
                    exec.aux = 0;
                    exec.mid.i32 = static_cast<std::int32_t>(ins.arg1);
                } else {
                    exec.aux = 1;
                }
                break;
            case CORE_CALL_OBJ_EX:
                exec.op = EXEC_CALL_OBJ_EX;
                break;
            case CORE_RET:
                exec.op = EXEC_RET;
                break;
            case CORE_DEF:
                exec.op = EXEC_DEF;
                exec.imm.i64 = ins.arg0;  // func_id, remapped to end_ip in Pass 2
                break;
            case CORE_GET_ATTR:
                exec.op = EXEC_GET_ATTR;
                exec.imm.ptr = lookup_name_ptr(ins.arg0);
                break;
            case CORE_STORE_ATTR:
                exec.op = EXEC_STORE_ATTR;
                exec.imm.ptr = lookup_name_ptr(ins.arg0);
                break;
            case CORE_INDEX:
                exec.op = EXEC_INDEX;
                break;
            case CORE_STORE_INDEX:
                exec.op = EXEC_STORE_INDEX;
                break;
            case CORE_GET_ITER:
                exec.op = EXEC_GET_ITER;
                break;
            case CORE_FOR_ITER:
                exec.op = EXEC_FOR_ITER;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_BUILD_LIST:
                exec.op = EXEC_BUILD_LIST;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_BUILD_TUPLE:
                exec.op = EXEC_BUILD_TUPLE;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_BUILD_DICT:
                exec.op = EXEC_BUILD_DICT;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_BUILD_SET:
                exec.op = EXEC_BUILD_SET;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_BUILD_SLICE:
                exec.op = EXEC_BUILD_SLICE;
                break;
            case CORE_CONCAT:
                exec.op = EXEC_CONCAT;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_UNPACK_SEQUENCE:
                exec.op = EXEC_UNPACK_SEQUENCE;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_LIST_EXTEND:
                exec.op = EXEC_LIST_EXTEND;
                break;
            case CORE_DICT_MERGE:
                exec.op = EXEC_DICT_MERGE;
                break;
            case CORE_DICT_UPDATE:
                exec.op = EXEC_DICT_UPDATE;
                break;
            case CORE_MAKE_CLOSURE:
                exec.op = EXEC_MAKE_CLOSURE;
                exec.mid.u32 = static_cast<std::uint32_t>(ins.arg0);
                break;
            case CORE_CELLIFY:
                exec.op = EXEC_CELLIFY;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_LOAD_CELL_REF:
                exec.op = EXEC_LOAD_CELL_REF;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_LOAD_DEREF:
                exec.op = EXEC_LOAD_DEREF;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_IMPORT:
                exec.op = EXEC_IMPORT;
                exec.imm.i64 = ins.arg0;
                break;
            case CORE_TRY:
                exec.op = EXEC_TRY;
                // Targets remapped in Pass 2 from core_instrs_[core_ip]
                break;
            case CORE_END_TRY:
                exec.op = EXEC_END_TRY;
                break;
            case CORE_RAISE:
                exec.op = EXEC_RAISE;
                break;
            case CORE_HALT:
                exec.op = EXEC_HALT;
                break;
            default:
                throw pybind11::value_error("opcode is not implemented by the native VM yet");
        }
        emit(exec, ci, 1);
        ++ci;
    }

    // Trailing sentinels:
    //   end_ip = target.instrs.size()     -> fallthrough loop exit (returns None, 0 extra steps)
    //   halt_ip = end_ip + 1              -> fixed EXEC_HALT for call_function_sandboxed RET
    const auto end_ip = static_cast<std::int32_t>(target.instrs.size());
    core_to_exec[core_size] = end_ip;
    ExecInstr fallthrough_placeholder;
    fallthrough_placeholder.op = EXEC_NOP;
    target.instrs.push_back(fallthrough_placeholder);
    target.debug.push_back(DebugMeta{0, static_cast<std::int32_t>(core_size)});

    target.halt_ip = static_cast<std::int64_t>(target.instrs.size());
    ExecInstr halt_sentinel;
    halt_sentinel.op = EXEC_HALT;
    target.instrs.push_back(halt_sentinel);
    target.debug.push_back(DebugMeta{0, static_cast<std::int32_t>(core_size)});

    // Compute per-function remapped bounds & prealloc_locals
    const auto remap_func = [&](const FuncBounds& core_fb) -> FuncBounds {
        FuncBounds out;
        if (core_fb.entry < 0) {
            return out;
        }
        out.entry = (core_fb.entry >= 0 && core_fb.entry <= core_size_i64)
            ? core_to_exec[static_cast<std::size_t>(core_fb.entry)]
            : core_fb.entry;
        out.end = (core_fb.end >= 0 && core_fb.end <= core_size_i64)
            ? core_to_exec[static_cast<std::size_t>(core_fb.end)]
            : end_ip;
        const std::size_t lo = core_fb.entry > 0 ? static_cast<std::size_t>(core_fb.entry) : 0;
        const std::size_t hi = (core_fb.end > 0 && core_fb.end <= core_size_i64)
            ? static_cast<std::size_t>(core_fb.end)
            : core_size;
        std::size_t max_slot = 0;
        bool has_local = false;
        for (std::size_t idx = lo; idx < hi && idx < core_size; ++idx) {
            const auto op = core_instrs_[idx].op;
            if (op == CORE_LOAD_LOCAL || op == CORE_STORE_LOCAL
                || op == CORE_CELLIFY || op == CORE_LOAD_CELL_REF) {
                const auto slot = core_instrs_[idx].arg0;
                if (slot >= 0 && static_cast<std::size_t>(slot) < kMaxPreallocLocals) {
                    const auto uslot = static_cast<std::size_t>(slot);
                    if (!has_local || uslot > max_slot) {
                        max_slot = uslot;
                        has_local = true;
                    }
                }
            }
        }
        out.max_locals = has_local ? std::min<std::size_t>(max_slot + 1, kMaxPreallocLocals) : 0;
        return out;
    };

    target.dense_funcs.resize(core_dense_funcs_.size());
    for (std::size_t idx = 0; idx < core_dense_funcs_.size(); ++idx) {
        target.dense_funcs[idx] = remap_func(core_dense_funcs_[idx]);
    }
    target.sparse_funcs.reserve(core_sparse_funcs_.size());
    for (const auto& entry : core_sparse_funcs_) {
        target.sparse_funcs.emplace(entry.first, remap_func(entry.second));
    }

    // Pass 2: Remap branch / call / def / try targets
    for (std::size_t ei = 0; ei < static_cast<std::size_t>(end_ip); ++ei) {
        auto& exec = target.instrs[ei];
        switch (exec.op) {
            case EXEC_JMP:
            case EXEC_JZ:
            case EXEC_JNZ:
            case EXEC_FOR_ITER:
                if (exec.imm.i64 < 0 || exec.imm.i64 >= core_size_i64) {
                    exec.aux = 1;
                } else {
                    exec.aux = 0;
                    exec.imm.i64 = core_to_exec[static_cast<std::size_t>(exec.imm.i64)];
                }
                break;
            case EXEC_FOR_RANGE_NEXT:
            case EXEC_FOR_RANGE_NEXT_LOCAL:
            case EXEC_FOR_RANGE_NEXT_GLOBAL:
            case EXEC_LOCAL_IMM_LT_JZ:
            case EXEC_LOCAL_IMM_LE_JZ:
            case EXEC_LOCAL_IMM_EQ_JZ:
                exec.imm.i64 = core_to_exec[static_cast<std::size_t>(exec.imm.i64)];
                break;
            case EXEC_DEF: {
                const FuncBounds* fb = find_func(target, exec.imm.i64);
                exec.imm.i64 = fb == nullptr ? static_cast<std::int64_t>(ei) + 1 : fb->end;
                break;
            }
            case EXEC_CALL_USER: {
                const auto core_ip = static_cast<std::size_t>(target.debug[ei].core_ip);
                const std::int64_t func_id = core_instrs_[core_ip].arg0;
                const std::int64_t nargs = core_instrs_[core_ip].arg1;
                const FuncBounds* fb = find_func(target, func_id);
                if (fb != nullptr
                    && func_id >= 0 && func_id <= std::numeric_limits<std::int32_t>::max()
                    && nargs >= 0 && nargs <= 65535
                    && fb->entry >= 0 && fb->entry <= std::numeric_limits<std::int32_t>::max()) {
                    exec.aux = 0;
                    exec.a = static_cast<std::uint16_t>(nargs);
                    exec.mid.i32 = static_cast<std::int32_t>(fb->entry);
                    exec.imm.targets.x = static_cast<std::int32_t>(func_id);
                    exec.imm.targets.y = static_cast<std::int32_t>(fb->max_locals);
                } else {
                    exec.aux = 1;
                }
                break;
            }
            case EXEC_TRY: {
                const auto core_ip = static_cast<std::int64_t>(target.debug[ei].core_ip);
                const auto& core_try = core_instrs_[static_cast<std::size_t>(core_ip)];
                const std::int64_t catch_core = core_try.arg0;
                const std::int64_t finally_core = core_try.arg1;
                const bool bad_catch = (catch_core != 0 && (catch_core < 0 || catch_core >= core_size_i64));
                const bool bad_finally = (finally_core != 0 && (finally_core < 0 || finally_core >= core_size_i64));
                if (bad_catch || bad_finally) {
                    exec.aux = 1;
                    exec.imm.i64 = bad_catch ? catch_core : finally_core;
                } else {
                    exec.aux = 0;
                    exec.mid.i32 = catch_core == 0 ? 0 : core_to_exec[static_cast<std::size_t>(catch_core)];
                    exec.imm.targets.x = finally_core == 0 ? 0 : core_to_exec[static_cast<std::size_t>(finally_core)];
                    const auto end_found = try_end_by_ip_.find(core_ip);
                    const std::int64_t end_core = end_found == try_end_by_ip_.end()
                        ? (core_ip + 1)
                        : end_found->second;
                    exec.imm.targets.y = (end_core >= 0 && end_core <= core_size_i64)
                        ? core_to_exec[static_cast<std::size_t>(end_core)]
                        : end_ip;
                }
                break;
            }
            default:
                break;
        }
    }

    target.built = true;
}

}  // namespace spacelang
