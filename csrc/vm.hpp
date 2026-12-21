#pragma once

// =============================================================================
// Core Module: csrc/vm.hpp  (CPython-Backed Native VM Interface)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - `VM` owns immutable lowered Core IR (`core_instrs_`), fused `Exec-IR`
//       (`exec_instrs_`), interned identifier/string pools, and per-run operand
//       stack, call frames, and try frames; `VM` is non-copyable and non-movable.
//     - Every `Value` stored on the operand stack or in local slots owns its
//       `PyObject*` reference when `tag == Value::Tag::PYOBJ`.
//   Ownership & Boundaries:
//     - Requires the caller to hold the CPython GIL for construction,
//       `run()`, `run_sandboxed()`, and destruction.
//     - `SandboxAbort` carries a structured machine-readable `code` propagated
//       cleanly across the pybind11 boundary without leaking C++ frames.
//   Concurrency & Complexity:
//     - Single-threaded per `VM` instance under the GIL; O(1) per dispatched
//       instruction (excluding Python container/math callbacks).
//   Why Not:
//     - Why expose a dedicated `run_sandboxed()` entry point on `VM` instead of
//       wrapping `run()` in Python? Checking step, wall-time, depth, and
//       container ceilings natively in C++ avoids per-step Python overhead.
// =============================================================================

#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ir.hpp"
#include "value.hpp"

namespace spacelang {

class SandboxAbort : public std::runtime_error {
public:
    std::string code;

    SandboxAbort(std::string code_value, std::string message)
        : std::runtime_error(std::move(message)), code(std::move(code_value)) {}
};

class VM {
public:
    explicit VM(pybind11::object program);
    ~VM() = default;

    VM(const VM&) = delete;
    VM& operator=(const VM&) = delete;
    VM(VM&&) = delete;
    VM& operator=(VM&&) = delete;

    pybind11::object run();
    pybind11::dict run_sandboxed(
        std::uint64_t max_steps = 50000,
        pybind11::object builtin_overrides = pybind11::none(),
        bool record_calls = false,
        std::uint64_t max_power_exp = 1000,
        std::size_t max_seq_len = 100000,
        double max_seconds = 0.0,
        std::uint64_t max_int_bits = 16384,
        pybind11::object import_override = pybind11::none(),
        pybind11::object format_validator = pybind11::none()
    );
    pybind11::dict call_function_sandboxed(
        std::int64_t func_id,
        pybind11::sequence args,
        pybind11::object closure_cells = pybind11::none(),
        std::uint64_t max_steps = 50000,
        pybind11::object builtin_overrides = pybind11::none(),
        std::uint64_t max_power_exp = 1000,
        std::size_t max_seq_len = 100000,
        double max_seconds = 0.0,
        std::uint64_t max_int_bits = 16384,
        pybind11::object import_override = pybind11::none(),
        pybind11::object format_validator = pybind11::none()
    );
    pybind11::list stack() const;
    pybind11::dict globals() const;
    std::uint64_t last_steps() const { return last_steps_; }

private:
    static constexpr std::size_t kTotalBuiltinSlots = 31;

    struct FuncBounds {
        std::int64_t entry = -1;
        std::int64_t end = -1;
        std::size_t max_locals = 0;
    };

    struct LoweredProgram {
        std::vector<ExecInstr> instrs;
        std::vector<DebugMeta> debug;
        std::vector<FuncBounds> dense_funcs;
        std::unordered_map<std::int64_t, FuncBounds> sparse_funcs;
        std::int64_t halt_ip = 0;
        bool built = false;
    };

    struct Frame {
        std::int64_t return_ip = 0;
        std::size_t stack_depth = 0;
        std::vector<Value> locals;
        // A list/tuple of cells, created on demand.
        pybind11::object closure_cells;
    };

    struct TryFrame {
        enum class Stage { BODY, CATCH, FINALLY };
        std::int64_t catch_ip = 0;
        std::int64_t finally_ip = 0;
        std::int64_t end_ip = 0;
        std::size_t call_depth = 0;
        std::size_t stack_depth = 0;
        Stage stage = Stage::BODY;
        pybind11::object exception = pybind11::none();
    };

    struct NativeRangeIter {
        std::int64_t cur = 0;
        std::int64_t step = 1;
        std::uint64_t remaining = 0;
        std::size_t call_depth = 0;
        std::size_t sentinel_depth = 0;
    };

    struct SandboxContext {
        std::uint64_t steps = 0;
        std::uint64_t max_steps = 50000;
        std::uint64_t max_power_exp = 1000;
        std::size_t max_seq_len = 100000;
        std::uint64_t max_int_bits = 16384;
        std::size_t max_call_depth = 256;
        std::size_t max_local_slot = 4096;
        std::size_t max_stack_depth = 16384;
        bool has_deadline = false;
        std::chrono::steady_clock::time_point deadline;
        std::array<pybind11::object, kTotalBuiltinSlots> builtin_overrides;
        pybind11::object import_override;
        pybind11::object safe_math_module;
        pybind11::object safe_std_module;
        pybind11::object format_validator;
        bool record_calls = false;
        std::size_t max_recorded_calls = 64;
        pybind11::list recorded_calls;
    };

    // --- 1. Core loaded metadata (source of truth for lowering) ---
    std::vector<CoreInstr> core_instrs_;
    std::vector<std::int64_t> extra_args_;
    std::vector<std::string> dense_names_;
    std::vector<std::uint8_t> dense_name_present_;
    std::unordered_map<std::int64_t, std::string> sparse_names_;
    std::vector<FuncBounds> core_dense_funcs_;
    std::unordered_map<std::int64_t, FuncBounds> core_sparse_funcs_;
    std::unordered_map<std::int64_t, std::int64_t> try_end_by_ip_;

    // --- 2. Owned Python RAII pools ---
    // MUST be declared BEFORE fast_prog_ / sandbox_prog_ / global_slot_keys_
    // so C++ reverse destruction destroys non-owning PyObject* pointers first.
    std::vector<pybind11::object> str_constants_;
    std::vector<pybind11::object> dense_name_objects_;
    std::unordered_map<std::int64_t, pybind11::object> sparse_name_objects_;
    pybind11::dict globals_;

    pybind11::object cell_type_;
    pybind11::object closure_type_;
    pybind11::object bytes_type_;
    pybind11::object do_import_;
    pybind11::object errors_module_;
    pybind11::object space_error_type_;
    pybind11::object runtime_error_type_;
    std::vector<pybind11::object> builtins_;
    pybind11::object cell_value_name_;
    pybind11::object cell_initialized_name_;
    pybind11::object int_bit_length_fn_;

    enum class ClosureField {
        FuncId,
        Cells,
        ArgCount,
        ParameterNames,
        Defaults,
        PositionalCount,
        VarargName,
        KwargName,
        PositionalOnlyCount,
        Count,
    };
    std::array<pybind11::object, static_cast<std::size_t>(ClosureField::Count)> closure_fields_;

    // --- 3. Lowered 16B ExecInstr streams & execution state ---
    // Destroyed BEFORE the RAII pools above.
    std::vector<PyObject*> global_slot_keys_;
    std::unordered_map<std::int64_t, std::uint16_t> global_slot_by_name_id_;
    std::vector<Value> global_slots_;
    std::vector<std::uint8_t> global_dirty_;
    bool any_global_dirty_ = false;

    LoweredProgram sandbox_prog_;
    LoweredProgram fast_prog_;

    std::vector<Value> stack_;
    std::vector<Frame> call_stack_;
    std::vector<TryFrame> try_stack_;
    std::vector<NativeRangeIter> range_stack_;
    std::vector<std::vector<Value>> locals_pool_;

    std::int64_t current_ip_ = 0;
    std::uint64_t last_steps_ = 0;
    bool running_ = false;

    const LoweredProgram& ensure_lowered(bool fuse);
    void lower_into(LoweredProgram& target, bool fuse);
    void build_global_slot_table();
    void hydrate_globals_from_dict();
    void flush_globals_to_dict(bool suppress_errors = false);
    void clear_global_slots() noexcept;

    struct GlobalsSyncGuard {
        VM& vm;
        bool active = false;
        GlobalsSyncGuard(VM& owner, bool enable) : vm(owner), active(enable) {
            if (active && vm.any_global_dirty_) {
                vm.flush_globals_to_dict(false);
            }
        }
        void finish() {
            if (active) {
                active = false;
                vm.hydrate_globals_from_dict();
            }
        }
        ~GlobalsSyncGuard() {
            if (active) {
                active = false;
                pybind11::error_scope err_scope;
                try {
                    vm.hydrate_globals_from_dict();
                } catch (...) {
                    PyErr_Clear();
                }
            }
        }
    };
    void prune_range_stack(std::size_t target_call_depth, std::size_t target_stack_depth) noexcept;

    template <bool Sandboxed>
    pybind11::object run_impl(
        const LoweredProgram& prog,
        std::int64_t start_ip,
        SandboxContext* sandbox
    );
    template <bool Sandboxed>
    pybind11::object resolve_builtin(std::int64_t func_id, SandboxContext* sandbox);
    template <bool Sandboxed>
    bool invoke_callable_object(
        const LoweredProgram& prog,
        const pybind11::object& callable,
        std::vector<pybind11::object>& positional_values,
        const pybind11::dict* keywords,
        std::int32_t line,
        bool record_call,
        std::int64_t& ip,
        SandboxContext* sandbox
    );
    template <bool Sandboxed>
    void apply_dict_mapping(bool strict_keywords, std::int32_t line, SandboxContext* sandbox);
    pybind11::dict execute_sandboxed(
        const LoweredProgram& prog,
        std::int64_t start_ip,
        std::uint64_t max_steps,
        pybind11::object builtin_overrides,
        bool record_calls,
        std::uint64_t max_power_exp,
        std::size_t max_seq_len,
        double max_seconds,
        std::uint64_t max_int_bits,
        pybind11::object import_override,
        pybind11::object format_validator
    );
    static void populate_sandbox_overrides(
        pybind11::object builtin_overrides,
        SandboxContext& sandbox
    );
    void cache_python_objects();
    bool is_cell(const Value& value) const;
    bool is_restricted_introspection_obj(PyObject* obj) const;
    static const FuncBounds* find_func(const LoweredProgram& prog, std::int64_t func_id) noexcept;
    PyObject* name_object(std::int64_t name_id) const;
    pybind11::object closure_field(PyObject* closure, ClosureField field) const;
    std::vector<pybind11::object> pop_positional_args(std::int64_t count);
    pybind11::dict pop_keyword_args(std::int64_t count, std::int32_t line);
    void pop_expanded_args(
        std::vector<pybind11::object>& positional_values,
        pybind11::dict& keywords,
        std::int32_t line
    );
    pybind11::object build_closure(const LoweredProgram& prog, std::size_t extra_base, std::int32_t line);
    Frame make_frame(
        std::int64_t return_ip,
        std::size_t local_count,
        std::size_t prealloc_locals,
        std::size_t stack_depth,
        pybind11::object cells = pybind11::object()
    );
    void recycle_frame(Frame&& frame);
    Value pop(const char* name);
    const std::string& name(std::int64_t name_id) const;
    [[noreturn]] void raise_space_error(
        const char* type,
        const std::string& message,
        std::int32_t line = 0
    ) const;
    pybind11::object builtin(std::int64_t func_id);
    bool route_exception(const pybind11::object& exception, std::int64_t& ip);
    void raise_exception(const pybind11::object& exception);
};

}  // namespace spacelang
