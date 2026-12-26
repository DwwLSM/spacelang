#pragma once

// =============================================================================
// Core Module: csrc/sandbox.hpp  (Native Sandbox Resource & Capability Guards)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Declares pre-allocation and post-operation guards for container length
//       (`max_seq_len`), integer bit-width (`max_int_bits`), dunder attribute
//       blocking, and safe `.format()` template inspection.
//     - Every guard fails closed by throwing `SandboxAbort` with a stable code
//       before unbounded memory or CPU allocation can occur in CPython.
//   Ownership & Boundaries:
//     - Caller must hold the CPython GIL; accepts borrowed `PyObject*` inputs
//       and never steals ownership on error or normal return.
//     - Shares pure C++ helper logic (`is_dunder_name`) with `sandbox_utils.hpp`
//       so unit tests can verify security predicates without CPython.
//   Concurrency & Complexity:
//     - Stateless functions under the GIL; O(1) for scalar/pow/shift checks and
//       O(min(len, budget)) for bounded iterable materialization.
//   Why Not:
//     - Why enforce sandbox limits before CPython calls instead of catching
//       `MemoryError` afterward? Pre-checks prevent multi-gigabyte transient
//       allocations (e.g., `1 << 10**9`, `[0] * 10**9`) from OOM-killing the host.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <Python.h>

#include "sandbox_utils.hpp"
#include "vm.hpp"

namespace spacelang {

void check_sandbox_pyobj_size(
    PyObject* obj,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

inline void check_sandbox_value_size(
    const Value& value,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (value.tag != Value::Tag::PYOBJ) {
        return;
    }
    check_sandbox_pyobj_size(value.data.obj, int_bit_length_fn, max_seq_len, max_int_bits);
}

pybind11::object check_and_materialize_iterable(
    const pybind11::object& iterable,
    std::size_t budget,
    const char* what,
    bool skip_mapping = false
);

std::size_t check_sandbox_container_graph_budget(
    PyObject* obj,
    PyObject* int_bit_length_fn,
    std::size_t& remaining,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const char* what,
    bool for_repr
);

std::size_t check_sandbox_container_graph(
    PyObject* obj,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const char* what,
    bool for_repr
);

void check_sandbox_hashable_key(
    PyObject* key,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

void check_sandbox_hashable_key_budget(
    PyObject* key,
    PyObject* int_bit_length_fn,
    std::size_t& remaining,
    std::unordered_map<PyObject*, std::size_t>& seen,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

void check_sandbox_print_args(
    PyObject* const* pos_args,
    std::size_t pos_count,
    const pybind11::dict* keywords,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

inline void check_sandbox_comparison_operands(
    const Value& left,
    const Value& right,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    bool is_membership = false
) {
    if (left.tag == Value::Tag::PYOBJ) {
        check_sandbox_container_graph(
            left.data.obj,
            int_bit_length_fn,
            max_seq_len,
            max_int_bits,
            "container comparison",
            false
        );
    }
    if (right.tag == Value::Tag::PYOBJ) {
        if (is_membership && (PyDict_Check(right.data.obj) || PyAnySet_Check(right.data.obj))) {
            return;
        }
        check_sandbox_container_graph(
            right.data.obj,
            int_bit_length_fn,
            max_seq_len,
            max_int_bits,
            "container comparison",
            false
        );
    }
}

void check_sandbox_binary_op(
    std::int64_t op,
    const Value& left,
    const Value& right,
    PyObject* int_bit_length_fn,
    std::uint64_t max_power_exp,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

void check_sandbox_list_iadd(
    const Value& left,
    Value& right,
    std::size_t max_seq_len
);

pybind11::object check_sandbox_method_call(
    const std::string& method_name,
    const pybind11::object& receiver,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const pybind11::object& format_validator,
    bool allow_type_unwrap = true
);

pybind11::object check_sandbox_type_constructor_call(
    PyObject* ctor_ptr,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

pybind11::object check_sandbox_store_index(
    const pybind11::object& target,
    const pybind11::object& key,
    const pybind11::object& value,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

}  // namespace spacelang
