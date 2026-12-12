#pragma once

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
    struct FuncBounds {
        std::int64_t entry = -1;
        std::int64_t end = -1;
    };

    struct Frame {
        std::int64_t return_ip;
        std::size_t stack_depth = 0;
        std::vector<Value> locals;
        std::vector<bool> initialized;
        // A list of cells, created on demand: most functions never close over
        // anything, and pybind11::list default-constructs an empty list.
        pybind11::object closure_cells;
    };

    struct TryFrame {
        enum class Stage { BODY, CATCH, FINALLY };
        std::int64_t catch_ip;
        std::int64_t finally_ip;
        std::int64_t end_ip;
        std::size_t call_depth;
        std::size_t stack_depth;
        Stage stage = Stage::BODY;
        pybind11::object exception = pybind11::none();
    };

    std::vector<Instr> instrs_;
    std::vector<std::int64_t> extra_args_;
    std::vector<pybind11::object> str_constants_;
    std::vector<Value> stack_;

    // Dense 0-based tables for fast O(1) dispatch without hashing, paired with
    // sparse fallback maps only for out-of-range synthetic IDs (>= 65536).
    std::vector<std::string> dense_names_;
    std::vector<bool> dense_name_present_;
    std::vector<pybind11::object> dense_name_objects_;
    std::unordered_map<std::int64_t, std::string> sparse_names_;
    std::unordered_map<std::int64_t, pybind11::object> sparse_name_objects_;

    std::vector<FuncBounds> dense_funcs_;
    std::unordered_map<std::int64_t, FuncBounds> sparse_funcs_;

    std::unordered_map<std::int64_t, std::int64_t> try_end_by_ip_;
    std::vector<Frame> call_stack_;
    std::vector<TryFrame> try_stack_;
    pybind11::dict globals_;
    std::int64_t current_ip_ = 0;
    std::uint64_t last_steps_ = 0;
    bool running_ = false;

    // Python objects the instruction handlers need. Resolved once in the
    // constructor and held via RAII pybind11::object handles so partial
    // initialization cannot leak references.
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
    pybind11::object bit_length_name_;

    // A Closure's attributes never change after construction, so the names are
    // interned once and read through the C-API instead of PyObject_GetAttrString
    // rebuilding a Python string on every call.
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

    // Every call allocates two vectors for its locals; recycling them removes a
    // pair of allocations per call from call-heavy programs.
    std::vector<std::vector<Value>> locals_pool_;
    std::vector<std::vector<bool>> initialized_pool_;

    struct SandboxContext {
        std::uint64_t steps = 0;
        std::uint64_t max_steps = 50000;
        std::uint64_t max_power_exp = 1000;
        std::size_t max_seq_len = 100000;
        std::uint64_t max_int_bits = 16384;
        std::size_t max_call_depth = 256;
        std::size_t max_local_slot = 4096;
        bool has_deadline = false;
        std::chrono::steady_clock::time_point deadline;
        std::unordered_map<std::int64_t, pybind11::object> builtin_overrides;
        pybind11::object import_override;
        pybind11::object format_validator;
        bool record_calls = false;
        std::size_t max_recorded_calls = 64;
        pybind11::list recorded_calls;
    };

    template <bool Sandboxed>
    pybind11::object run_impl(std::int64_t start_ip, SandboxContext* sandbox);
    template <bool Sandboxed>
    pybind11::object resolve_builtin(std::int64_t func_id, SandboxContext* sandbox);
    template <bool Sandboxed>
    bool invoke_callable_object(
        const pybind11::object& callable,
        const std::vector<pybind11::object>& positional_values,
        const pybind11::dict* keywords,
        std::int32_t line,
        bool record_call,
        std::int64_t& ip,
        SandboxContext* sandbox
    );
    template <bool Sandboxed>
    void apply_dict_mapping(bool strict_keywords, std::int32_t line, SandboxContext* sandbox);
    pybind11::dict execute_sandboxed(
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
    const FuncBounds* find_func(std::int64_t func_id) const noexcept;
    PyObject* name_object(std::int64_t name_id) const;
    pybind11::object closure_field(PyObject* closure, ClosureField field) const;
    std::vector<pybind11::object> pop_positional_args(std::int64_t count);
    pybind11::dict pop_keyword_args(std::int64_t count, std::int32_t line);
    void pop_expanded_args(
        std::vector<pybind11::object>& positional_values,
        pybind11::dict& keywords,
        std::int32_t line
    );
    pybind11::object build_closure(const Instr& instr);
    Frame make_frame(
        std::int64_t return_ip,
        std::size_t local_count,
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
