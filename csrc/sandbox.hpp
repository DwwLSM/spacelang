#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <Python.h>

#include "sandbox_utils.hpp"
#include "vm.hpp"

namespace spacelang {

void check_sandbox_pyobj_size(
    PyObject* obj,
    PyObject* bit_length_name,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

inline void check_sandbox_value_size(
    const Value& value,
    PyObject* bit_length_name,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (value.tag != Value::Tag::PYOBJ) {
        return;
    }
    check_sandbox_pyobj_size(value.data.obj, bit_length_name, max_seq_len, max_int_bits);
}

pybind11::object check_and_materialize_iterable(
    const pybind11::object& iterable,
    std::size_t budget,
    const char* what,
    bool skip_mapping = false
);

std::size_t check_sandbox_container_graph(
    PyObject* obj,
    PyObject* bit_length_name,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const char* what,
    bool for_repr
);

inline void check_sandbox_comparison_operands(
    const Value& left,
    const Value& right,
    PyObject* bit_length_name,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (left.tag == Value::Tag::PYOBJ) {
        check_sandbox_container_graph(
            left.data.obj,
            bit_length_name,
            max_seq_len,
            max_int_bits,
            "container comparison",
            false
        );
    }
    if (right.tag == Value::Tag::PYOBJ) {
        check_sandbox_container_graph(
            right.data.obj,
            bit_length_name,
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
    PyObject* bit_length_name,
    std::uint64_t max_power_exp,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

void check_sandbox_method_call(
    const std::string& method_name,
    const pybind11::object& receiver,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const pybind11::object& format_validator,
    bool allow_type_unwrap = true
);

void check_sandbox_type_constructor_call(
    PyObject* ctor_ptr,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
);

pybind11::object check_sandbox_store_index(
    const pybind11::object& target,
    const pybind11::object& key,
    const pybind11::object& value,
    std::size_t max_seq_len
);

}  // namespace spacelang
