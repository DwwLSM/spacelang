#pragma once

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
