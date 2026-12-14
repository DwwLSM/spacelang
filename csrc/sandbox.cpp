#include "sandbox.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <Python.h>

namespace spacelang {

namespace {

bool extract_pyobj_int_abs(PyObject* obj, std::uint64_t& out_abs, bool& overflowed) {
    overflowed = false;
    if (!PyLong_Check(obj)) {
        return false;
    }
    int overflow = 0;
    const long long raw = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    if (overflow != 0) {
        overflowed = true;
        out_abs = std::numeric_limits<std::uint64_t>::max();
        return true;
    }
    if (raw == std::numeric_limits<long long>::min()) {
        out_abs = static_cast<std::uint64_t>(std::numeric_limits<long long>::max()) + 1ULL;
    } else {
        out_abs = static_cast<std::uint64_t>(raw < 0 ? -raw : raw);
    }
    return true;
}

bool extract_pyobj_positive_int(PyObject* obj, std::uint64_t& out_pos, bool& overflowed_pos) {
    overflowed_pos = false;
    if (!PyLong_Check(obj)) {
        return false;
    }
    int overflow = 0;
    const long long raw = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    if (overflow < 0) {
        return false;
    }
    if (overflow > 0) {
        overflowed_pos = true;
        out_pos = std::numeric_limits<std::uint64_t>::max();
        return true;
    }
    if (raw <= 0) {
        return false;
    }
    out_pos = static_cast<std::uint64_t>(raw);
    return true;
}

bool extract_int_abs(const Value& value, std::uint64_t& out_abs, bool& overflowed) {
    overflowed = false;
    if (value.tag == Value::Tag::INT) {
        if (value.data.i == std::numeric_limits<std::int64_t>::min()) {
            out_abs = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL;
        } else {
            out_abs = static_cast<std::uint64_t>(value.data.i < 0 ? -value.data.i : value.data.i);
        }
        return true;
    }
    if (value.tag == Value::Tag::BOOL) {
        out_abs = value.data.b ? 1ULL : 0ULL;
        return true;
    }
    if (value.tag == Value::Tag::PYOBJ) {
        return extract_pyobj_int_abs(value.data.obj, out_abs, overflowed);
    }
    return false;
}

bool extract_positive_int(const Value& value, std::uint64_t& out_pos, bool& overflowed_pos) {
    overflowed_pos = false;
    if (value.tag == Value::Tag::INT) {
        if (value.data.i <= 0) {
            return false;
        }
        out_pos = static_cast<std::uint64_t>(value.data.i);
        return true;
    }
    if (value.tag == Value::Tag::BOOL) {
        if (!value.data.b) {
            return false;
        }
        out_pos = 1ULL;
        return true;
    }
    if (value.tag == Value::Tag::PYOBJ) {
        return extract_pyobj_positive_int(value.data.obj, out_pos, overflowed_pos);
    }
    return false;
}

bool is_unit_int(const Value& value) {
    if (value.tag == Value::Tag::INT) {
        return value.data.i >= -1 && value.data.i <= 1;
    }
    if (value.tag == Value::Tag::BOOL) {
        return true;
    }
    return false;
}

bool sequence_length(const Value& value, Py_ssize_t& out_len) {
    if (value.tag != Value::Tag::PYOBJ) {
        return false;
    }
    PyObject* obj = value.data.obj;
    if (!PyUnicode_Check(obj) && !PyList_Check(obj) && !PyTuple_Check(obj) && !PyBytes_Check(obj)
        && !PyByteArray_Check(obj)) {
        return false;
    }
    const Py_ssize_t size = PyObject_Size(obj);
    if (size < 0) {
        PyErr_Clear();
        return false;
    }
    out_len = size;
    return true;
}

bool int_bit_length(const Value& value, PyObject* bit_length_name, std::uint64_t& out_bits) {
    if (value.tag == Value::Tag::INT) {
        std::uint64_t mag = 0;
        if (value.data.i == std::numeric_limits<std::int64_t>::min()) {
            mag = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) + 1ULL;
        } else {
            mag = static_cast<std::uint64_t>(value.data.i < 0 ? -value.data.i : value.data.i);
        }
        std::uint64_t bits = 0;
        while (mag > 0) {
            ++bits;
            mag >>= 1U;
        }
        out_bits = bits;
        return true;
    }
    if (value.tag == Value::Tag::BOOL) {
        out_bits = value.data.b ? 1ULL : 0ULL;
        return true;
    }
    if (value.tag == Value::Tag::PYOBJ && PyLong_Check(value.data.obj)) {
        PyObject* length_obj = PyObject_CallMethodNoArgs(value.data.obj, bit_length_name);
        if (length_obj == nullptr) {
            throw pybind11::error_already_set();
        }
        const unsigned long long bits = PyLong_AsUnsignedLongLong(length_obj);
        Py_DECREF(length_obj);
        if (PyErr_Occurred()) {
            PyErr_Clear();
            out_bits = std::numeric_limits<std::uint64_t>::max();
            return true;
        }
        out_bits = static_cast<std::uint64_t>(bits);
        return true;
    }
    return false;
}

bool try_sized_len(PyObject* obj, Py_ssize_t& out_len, const char* what) {
    const Py_ssize_t size = PyObject_Size(obj);
    if (size >= 0) {
        out_len = size;
        return true;
    }
    if (PyErr_ExceptionMatches(PyExc_OverflowError)) {
        PyErr_Clear();
        throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
    }
    PyErr_Clear();
    return false;
}

pybind11::object check_and_materialize_join(
    const pybind11::object& iterable_obj,
    std::size_t usep,
    std::size_t max_seq_len
) {
    PyObject* iterable = iterable_obj.ptr();
    if (PyUnicode_Check(iterable)) {
        const Py_ssize_t count = PyUnicode_GET_LENGTH(iterable);
        if (count > 0) {
            const std::size_t ucount = static_cast<std::size_t>(count);
            if (usep > 0 && ucount - 1 > max_seq_len / usep) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            const std::size_t total = ucount + (ucount - 1) * usep;
            if (total > max_seq_len) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
        }
        return iterable_obj;
    }
    if (PyList_CheckExact(iterable) || PyTuple_CheckExact(iterable)) {
        const Py_ssize_t count = PyList_CheckExact(iterable)
            ? PyList_GET_SIZE(iterable)
            : PyTuple_GET_SIZE(iterable);
        if (count > 0) {
            const std::size_t ucount = static_cast<std::size_t>(count);
            if (usep > 0 && ucount - 1 > max_seq_len / usep) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            std::size_t total = (ucount - 1) * usep;
            if (total > max_seq_len) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            for (Py_ssize_t idx = 0; idx < count; ++idx) {
                PyObject* item = PyList_CheckExact(iterable)
                    ? PyList_GET_ITEM(iterable, idx)
                    : PyTuple_GET_ITEM(iterable, idx);
                Py_ssize_t item_len = 0;
                if (!try_sized_len(item, item_len, "join result")) {
                    continue;
                }
                const std::size_t uitem = static_cast<std::size_t>(item_len);
                if (uitem > max_seq_len || total > max_seq_len - uitem) {
                    throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                }
                total += uitem;
            }
        }
        return iterable_obj;
    }
    if (PyList_Check(iterable) || PyTuple_Check(iterable)
        || PyAnySet_Check(iterable) || PyDict_Check(iterable)) {
        std::size_t total = 0;
        std::size_t seen = 0;
        for (const auto& item : pybind11::reinterpret_borrow<pybind11::iterable>(iterable)) {
            if (seen > 0) {
                if (usep > max_seq_len || total > max_seq_len - usep) {
                    throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                }
                total += usep;
            }
            ++seen;
            Py_ssize_t item_len = 0;
            if (!try_sized_len(item.ptr(), item_len, "join result")) {
                continue;
            }
            const std::size_t uitem = static_cast<std::size_t>(item_len);
            if (uitem > max_seq_len || total > max_seq_len - uitem) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            total += uitem;
        }
        return iterable_obj;
    }
    PyObject* iter_raw = PyObject_GetIter(iterable);
    if (iter_raw == nullptr) {
        PyErr_Clear();
        return iterable_obj;
    }
    auto iter = pybind11::reinterpret_steal<pybind11::object>(iter_raw);
    pybind11::list materialized;
    std::size_t total = 0;
    std::size_t seen = 0;
    while (true) {
        PyObject* item_raw = PyIter_Next(iter.ptr());
        if (item_raw == nullptr) {
            if (PyErr_Occurred()) {
                throw pybind11::error_already_set();
            }
            break;
        }
        auto item = pybind11::reinterpret_steal<pybind11::object>(item_raw);
        if (seen >= max_seq_len) {
            throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
        }
        if (seen > 0) {
            if (usep > max_seq_len || total > max_seq_len - usep) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            total += usep;
        }
        ++seen;
        Py_ssize_t item_len = 0;
        if (try_sized_len(item.ptr(), item_len, "join result")) {
            const std::size_t uitem = static_cast<std::size_t>(item_len);
            if (uitem > max_seq_len || total > max_seq_len - uitem) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            total += uitem;
        }
        materialized.append(std::move(item));
    }
    return materialized;
}

void check_sandbox_percent_format(PyObject* fmt_obj, const Value& right, std::size_t max_seq_len) {
    bool is_unicode = false;
    const char* bytes_data = nullptr;
    Py_ssize_t len = 0;
    if (PyUnicode_Check(fmt_obj)) {
        is_unicode = true;
        len = PyUnicode_GET_LENGTH(fmt_obj);
    } else if (PyBytes_Check(fmt_obj)) {
        if (PyBytes_AsStringAndSize(fmt_obj, const_cast<char**>(&bytes_data), &len) < 0) {
            PyErr_Clear();
            return;
        }
    } else {
        return;
    }
    const auto char_at = [&](Py_ssize_t idx) -> Py_UCS4 {
        return is_unicode
            ? PyUnicode_READ_CHAR(fmt_obj, idx)
            : static_cast<unsigned char>(bytes_data[idx]);
    };

    const bool right_is_tuple = (right.tag == Value::Tag::PYOBJ && PyTuple_Check(right.data.obj));
    const Py_ssize_t tuple_len = right_is_tuple ? PyTuple_GET_SIZE(right.data.obj) : 1;

    const auto check_star_arg = [&](Py_ssize_t idx, const char* what) -> std::uint64_t {
        if (idx >= tuple_len) {
            return 0;
        }
        std::uint64_t mag = 0;
        bool overflowed = false;
        bool is_int = false;
        if (right_is_tuple) {
            PyObject* item = PyTuple_GET_ITEM(right.data.obj, idx);
            is_int = extract_pyobj_int_abs(item, mag, overflowed);
        } else {
            is_int = extract_int_abs(right, mag, overflowed);
        }
        if (is_int && (overflowed || mag > max_seq_len)) {
            throw SandboxAbort("resource_limit", std::string("printf ") + what + " exceeds sandbox limit");
        }
        return is_int ? mag : 0;
    };

    Py_ssize_t i = 0;
    Py_ssize_t arg_idx = 0;
    std::uint64_t estimated_len = 0;
    while (i < len) {
        if (char_at(i) != '%') {
            ++estimated_len;
            if (estimated_len > max_seq_len) {
                throw SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit");
            }
            ++i;
            continue;
        }
        if (i + 1 < len && char_at(i + 1) == '%') {
            ++estimated_len;
            if (estimated_len > max_seq_len) {
                throw SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit");
            }
            i += 2;
            continue;
        }
        ++i;
        bool has_mapping = false;
        if (i < len && char_at(i) == '(') {
            has_mapping = true;
            ++i;
            int depth = 1;
            while (i < len && depth > 0) {
                const Py_UCS4 ch = char_at(i);
                if (ch == '(') {
                    ++depth;
                } else if (ch == ')') {
                    --depth;
                }
                ++i;
            }
        }
        while (i < len) {
            const Py_UCS4 ch = char_at(i);
            if (ch == '#' || ch == '0' || ch == '-' || ch == ' ' || ch == '+') {
                ++i;
            } else {
                break;
            }
        }
        std::uint64_t spec_width = 0;
        if (i < len && char_at(i) == '*') {
            ++i;
            spec_width = check_star_arg(arg_idx, "width");
            ++arg_idx;
        } else {
            std::uint64_t width = 0;
            while (i < len && char_at(i) >= '0' && char_at(i) <= '9') {
                width = width * 10ULL + static_cast<std::uint64_t>(char_at(i) - '0');
                if (width > max_seq_len) {
                    throw SandboxAbort("resource_limit", "printf width exceeds sandbox limit");
                }
                ++i;
            }
            spec_width = width;
        }
        std::uint64_t spec_prec = 0;
        if (i < len && char_at(i) == '.') {
            ++i;
            if (i < len && char_at(i) == '*') {
                ++i;
                spec_prec = check_star_arg(arg_idx, "precision");
                ++arg_idx;
            } else {
                std::uint64_t prec = 0;
                while (i < len && char_at(i) >= '0' && char_at(i) <= '9') {
                    prec = prec * 10ULL + static_cast<std::uint64_t>(char_at(i) - '0');
                    if (prec > max_seq_len) {
                        throw SandboxAbort("resource_limit", "printf precision exceeds sandbox limit");
                    }
                    ++i;
                }
                spec_prec = prec;
            }
        }
        while (i < len && (char_at(i) == 'h' || char_at(i) == 'l' || char_at(i) == 'L')) {
            ++i;
        }
        Py_UCS4 conv = 0;
        if (i < len) {
            conv = char_at(i);
            ++i;
            if (!has_mapping) {
                ++arg_idx;
            }
        }
        const bool numeric_conv = (conv == 'd' || conv == 'i' || conv == 'u' || conv == 'o'
            || conv == 'x' || conv == 'X' || conv == 'e' || conv == 'E'
            || conv == 'f' || conv == 'F' || conv == 'g' || conv == 'G');
        std::uint64_t contrib = spec_width;
        if (numeric_conv && spec_prec > contrib) {
            contrib = spec_prec;
        }
        if (contrib < 1) {
            contrib = 1;
        }
        if (contrib > max_seq_len || estimated_len > max_seq_len - contrib) {
            throw SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit");
        }
        estimated_len += contrib;
    }
}

}  // namespace

pybind11::object check_and_materialize_iterable(
    const pybind11::object& iterable,
    std::size_t budget,
    const char* what,
    bool skip_mapping
) {
    PyObject* obj = iterable.ptr();
    Py_ssize_t sz = 0;
    if (try_sized_len(obj, sz, what)) {
        if (static_cast<std::size_t>(sz) > budget) {
            throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
        }
        return iterable;
    }
    if (skip_mapping) {
        const int has_keys = PyObject_HasAttrString(obj, "keys");
        if (has_keys < 0) {
            PyErr_Clear();
        } else if (has_keys == 1) {
            return iterable;
        }
    }
    PyObject* iter_raw = PyObject_GetIter(obj);
    if (iter_raw == nullptr) {
        PyErr_Clear();
        return iterable;
    }
    auto iter = pybind11::reinterpret_steal<pybind11::object>(iter_raw);
    pybind11::list materialized;
    while (true) {
        PyObject* item = PyIter_Next(iter.ptr());
        if (item == nullptr) {
            if (PyErr_Occurred()) {
                throw pybind11::error_already_set();
            }
            break;
        }
        if (static_cast<std::size_t>(PyList_GET_SIZE(materialized.ptr())) >= budget) {
            Py_DECREF(item);
            throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
        }
        materialized.append(pybind11::reinterpret_steal<pybind11::object>(item));
    }
    return materialized;
}

void check_sandbox_pyobj_size(
    PyObject* obj,
    PyObject* bit_length_name,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (obj == nullptr) {
        return;
    }
    if (PyLong_Check(obj) && !PyBool_Check(obj)) {
        int overflow = 0;
        PyLong_AsLongLongAndOverflow(obj, &overflow);
        if (PyErr_Occurred()) {
            PyErr_Clear();
        }
        if (overflow != 0) {
            PyObject* length_obj = PyObject_CallMethodNoArgs(obj, bit_length_name);
            if (length_obj == nullptr) {
                throw pybind11::error_already_set();
            }
            const unsigned long long bits = PyLong_AsUnsignedLongLong(length_obj);
            Py_DECREF(length_obj);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                throw SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit");
            }
            if (bits > max_int_bits) {
                throw SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit");
            }
        }
        return;
    }
    if (PyUnicode_Check(obj) || PyBytes_Check(obj) || PyByteArray_Check(obj)
        || PyList_Check(obj) || PyTuple_Check(obj) || PyDict_Check(obj)
        || PyAnySet_Check(obj) || PyObject_TypeCheck(obj, &PyRange_Type)) {
        Py_ssize_t size = 0;
        if (try_sized_len(obj, size, "container length")
            && static_cast<std::size_t>(size) > max_seq_len) {
            throw SandboxAbort("resource_limit", "container length exceeds sandbox limit");
        }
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
) {
    if (op == 17) {
        if (is_unit_int(left)) {
            return;
        }
        std::uint64_t exp_abs = 0;
        bool overflowed = false;
        if (extract_int_abs(right, exp_abs, overflowed)) {
            if (overflowed || exp_abs > max_power_exp) {
                throw SandboxAbort("resource_limit", "exponent exceeds sandbox limit");
            }
            std::uint64_t exp_pos = 0;
            bool overflowed_pos = false;
            std::uint64_t left_bits = 0;
            if (extract_positive_int(right, exp_pos, overflowed_pos)
                && int_bit_length(left, bit_length_name, left_bits)) {
                if (left_bits > 0 && (overflowed_pos || left_bits > max_int_bits / exp_pos)) {
                    throw SandboxAbort("resource_limit", "integer power exceeds bit-length limit");
                }
            }
        } else if (right.tag == Value::Tag::FLOAT && std::abs(right.data.f) > static_cast<double>(max_power_exp)) {
            throw SandboxAbort("resource_limit", "exponent exceeds sandbox limit");
        }
        return;
    }
    if (op == 3) {
        Py_ssize_t seq_len = 0;
        std::uint64_t repeat = 0;
        bool overflowed_pos = false;
        if (sequence_length(left, seq_len) && extract_positive_int(right, repeat, overflowed_pos)) {
            if (seq_len > 0 && (overflowed_pos || static_cast<std::uint64_t>(seq_len) > max_seq_len / repeat)) {
                throw SandboxAbort("resource_limit", "sequence repetition exceeds sandbox limit");
            }
            return;
        }
        if (sequence_length(right, seq_len) && extract_positive_int(left, repeat, overflowed_pos)) {
            if (seq_len > 0 && (overflowed_pos || static_cast<std::uint64_t>(seq_len) > max_seq_len / repeat)) {
                throw SandboxAbort("resource_limit", "sequence repetition exceeds sandbox limit");
            }
            return;
        }
        if (left.tag == Value::Tag::PYOBJ || right.tag == Value::Tag::PYOBJ) {
            std::uint64_t left_bits = 0;
            std::uint64_t right_bits = 0;
            if (int_bit_length(left, bit_length_name, left_bits)
                && int_bit_length(right, bit_length_name, right_bits)) {
                if (left_bits > 0 && right_bits > 0 && left_bits + right_bits > max_int_bits) {
                    throw SandboxAbort("resource_limit", "integer multiplication exceeds bit-length limit");
                }
            }
        }
        return;
    }
    if (op == 1) {
        Py_ssize_t left_len = 0;
        Py_ssize_t right_len = 0;
        if (sequence_length(left, left_len) && sequence_length(right, right_len)) {
            if (static_cast<std::size_t>(left_len) + static_cast<std::size_t>(right_len) > max_seq_len) {
                throw SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit");
            }
        }
        return;
    }
    if (op == 5) {
        if (left.tag == Value::Tag::PYOBJ
            && (PyUnicode_Check(left.data.obj) || PyBytes_Check(left.data.obj))) {
            check_sandbox_percent_format(left.data.obj, right, max_seq_len);
        }
        return;
    }
    if (op == 18) {
        std::uint64_t left_bits = 0;
        std::uint64_t shift = 0;
        bool overflowed_pos = false;
        if (int_bit_length(left, bit_length_name, left_bits)
            && extract_positive_int(right, shift, overflowed_pos)) {
            if (left_bits > 0
                && (overflowed_pos || shift > max_int_bits || left_bits > max_int_bits - shift)) {
                throw SandboxAbort("resource_limit", "integer left shift exceeds bit-length limit");
            }
        }
    }
}

void check_sandbox_method_call(
    const std::string& method_name,
    const pybind11::object& receiver,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    std::size_t max_seq_len,
    const pybind11::object& format_validator,
    bool allow_type_unwrap
) {
    PyObject* recv = receiver.ptr();
    if (method_name == "format" || method_name == "format_map") {
        if (!PyUnicode_Check(recv)) {
            throw SandboxAbort("unsafe_operation", "unbound format call is disallowed in sandbox");
        }
        if (format_validator && !format_validator.is_none()) {
            format_validator(receiver);
            return;
        }
        throw SandboxAbort("unsafe_operation", "format method requires validator in sandbox");
    }

    if (allow_type_unwrap && PyType_Check(recv) && !positional.empty()) {
        std::vector<pybind11::object> shifted(positional.begin() + 1, positional.end());
        check_sandbox_method_call(
            method_name,
            positional[0],
            shifted,
            keywords,
            max_seq_len,
            format_validator,
            false
        );
        for (std::size_t idx = 0; idx < shifted.size(); ++idx) {
            positional[idx + 1] = std::move(shifted[idx]);
        }
        return;
    }

    const auto lookup_kw = [&](const char* kw_name) -> PyObject* {
        if (keywords == nullptr) {
            return nullptr;
        }
        return PyDict_GetItemString(keywords->ptr(), kw_name);
    };

    const auto check_width_arg = [&](const char* kw_name, const char* what) {
        PyObject* arg_obj = nullptr;
        if (!positional.empty()) {
            arg_obj = positional[0].ptr();
        } else {
            arg_obj = lookup_kw(kw_name);
        }
        if (arg_obj != nullptr) {
            std::uint64_t val = 0;
            bool overflowed = false;
            if (extract_pyobj_positive_int(arg_obj, val, overflowed) && (overflowed || val > max_seq_len)) {
                throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
            }
        }
    };

    if (method_name == "to_bytes" && PyLong_Check(recv)) {
        check_width_arg("length", "to_bytes length");
        return;
    }
    if ((method_name == "zfill" || method_name == "ljust" || method_name == "rjust" || method_name == "center")
        && (PyUnicode_Check(recv) || PyBytes_Check(recv) || PyByteArray_Check(recv))) {
        check_width_arg("width", "padding width");
        return;
    }
    if (method_name == "expandtabs"
        && (PyUnicode_Check(recv) || PyBytes_Check(recv) || PyByteArray_Check(recv))) {
        std::uint64_t tabsize = 8;
        bool overflowed = false;
        PyObject* arg_obj = !positional.empty() ? positional[0].ptr() : lookup_kw("tabsize");
        if (arg_obj != nullptr) {
            if (!extract_pyobj_positive_int(arg_obj, tabsize, overflowed)) {
                tabsize = 0;
            }
        }
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else if (recv_len > 0 && tabsize > 0
            && (overflowed || static_cast<std::uint64_t>(recv_len) > max_seq_len / tabsize)) {
            throw SandboxAbort("resource_limit", "expandtabs size exceeds sandbox limit");
        }
        return;
    }
    if (method_name == "replace"
        && (PyUnicode_Check(recv) || PyBytes_Check(recv) || PyByteArray_Check(recv))
        && positional.size() >= 2) {
        PyObject* old_obj = positional[0].ptr();
        PyObject* new_obj = positional[1].ptr();
        const bool str_mode = PyUnicode_Check(recv) != 0;
        const bool types_ok = str_mode
            ? (PyUnicode_Check(old_obj) && PyUnicode_Check(new_obj))
            : ((PyBytes_Check(old_obj) || PyByteArray_Check(old_obj))
               && (PyBytes_Check(new_obj) || PyByteArray_Check(new_obj)));
        if (!types_ok) {
            return;
        }
        bool has_limit = false;
        std::uint64_t limit = 0;
        PyObject* count_obj = positional.size() >= 3 ? positional[2].ptr() : lookup_kw("count");
        if (count_obj != nullptr) {
            if (!PyLong_Check(count_obj)) {
                return;
            }
            int overflow = 0;
            const long long raw = PyLong_AsLongLongAndOverflow(count_obj, &overflow);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return;
            }
            if (overflow == 0 && raw == 0) {
                return;
            }
            if (overflow == 0 && raw > 0) {
                has_limit = true;
                limit = static_cast<std::uint64_t>(raw);
            }
        }
        const Py_ssize_t recv_len_signed = PyObject_Size(recv);
        const Py_ssize_t old_len_signed = PyObject_Size(old_obj);
        const Py_ssize_t new_len_signed = PyObject_Size(new_obj);
        if (recv_len_signed < 0 || old_len_signed < 0 || new_len_signed < 0) {
            PyErr_Clear();
            return;
        }
        if (new_len_signed <= old_len_signed) {
            return;
        }
        const std::uint64_t recv_len = static_cast<std::uint64_t>(recv_len_signed);
        const std::uint64_t old_len = static_cast<std::uint64_t>(old_len_signed);
        const std::uint64_t delta = static_cast<std::uint64_t>(new_len_signed - old_len_signed);
        const std::uint64_t cap = static_cast<std::uint64_t>(max_seq_len);
        const auto exceeds = [&](std::uint64_t reps) -> bool {
            if (reps == 0) {
                return recv_len > cap;
            }
            return recv_len > cap || reps > (cap - recv_len) / delta;
        };
        if (old_len == 0) {
            std::uint64_t reps = recv_len + 1ULL;
            if (has_limit && limit < reps) {
                reps = limit;
            }
            if (exceeds(reps)) {
                throw SandboxAbort("resource_limit", "replace result exceeds sandbox limit");
            }
            return;
        }
        std::uint64_t upper_reps = recv_len / old_len;
        if (has_limit && limit < upper_reps) {
            upper_reps = limit;
        }
        if (!exceeds(upper_reps)) {
            return;
        }
        PyObject* count_res = PyObject_CallMethod(recv, "count", "O", old_obj);
        if (count_res == nullptr) {
            PyErr_Clear();
            return;
        }
        const long long actual_signed = PyLong_AsLongLong(count_res);
        Py_DECREF(count_res);
        if (PyErr_Occurred() || actual_signed < 0) {
            PyErr_Clear();
            return;
        }
        std::uint64_t reps = static_cast<std::uint64_t>(actual_signed);
        if (has_limit && limit < reps) {
            reps = limit;
        }
        if (exceeds(reps)) {
            throw SandboxAbort("resource_limit", "replace result exceeds sandbox limit");
        }
        return;
    }
    if (method_name == "join"
        && (PyUnicode_Check(recv) || PyBytes_Check(recv) || PyByteArray_Check(recv))
        && !positional.empty()) {
        const Py_ssize_t sep_len = PyObject_Size(recv);
        if (sep_len < 0) {
            PyErr_Clear();
            return;
        }
        positional[0] = check_and_materialize_join(
            positional[0],
            static_cast<std::size_t>(sep_len),
            max_seq_len
        );
        return;
    }
    if (method_name == "translate" && PyUnicode_Check(recv) && !positional.empty()) {
        PyObject* table = positional[0].ptr();
        const Py_ssize_t recv_len = PyUnicode_GET_LENGTH(recv);
        if (PyDict_CheckExact(table)) {
            Py_ssize_t pos = 0;
            PyObject* k = nullptr;
            PyObject* v = nullptr;
            std::size_t max_repl = 1;
            while (PyDict_Next(table, &pos, &k, &v)) {
                if (PyUnicode_Check(v)) {
                    const std::size_t vlen = static_cast<std::size_t>(PyUnicode_GET_LENGTH(v));
                    if (vlen > max_repl) {
                        max_repl = vlen;
                    }
                }
            }
            if (recv_len > 0 && static_cast<std::size_t>(recv_len) > max_seq_len / max_repl) {
                throw SandboxAbort("resource_limit", "translate result exceeds sandbox limit");
            }
        } else if (PyList_CheckExact(table) || PyTuple_CheckExact(table)) {
            const Py_ssize_t tlen = PyList_CheckExact(table)
                ? PyList_GET_SIZE(table)
                : PyTuple_GET_SIZE(table);
            std::size_t max_repl = 1;
            for (Py_ssize_t idx = 0; idx < tlen; ++idx) {
                PyObject* v = PyList_CheckExact(table)
                    ? PyList_GET_ITEM(table, idx)
                    : PyTuple_GET_ITEM(table, idx);
                if (PyUnicode_Check(v)) {
                    const std::size_t vlen = static_cast<std::size_t>(PyUnicode_GET_LENGTH(v));
                    if (vlen > max_repl) {
                        max_repl = vlen;
                    }
                }
            }
            if (recv_len > 0 && static_cast<std::size_t>(recv_len) > max_seq_len / max_repl) {
                throw SandboxAbort("resource_limit", "translate result exceeds sandbox limit");
            }
        } else if (!PyUnicode_CheckExact(table)) {
            throw SandboxAbort("unsafe_operation", "custom translate mapping is disallowed in sandbox");
        }
        return;
    }
    if ((method_name == "extend" && (PyList_Check(recv) || PyByteArray_Check(recv)))
        || ((method_name == "update" || method_name == "union"
             || method_name == "symmetric_difference" || method_name == "symmetric_difference_update")
            && (PyDict_Check(recv) || PyAnySet_Check(recv)))) {
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else {
            std::size_t total = static_cast<std::size_t>(recv_len);
            const bool is_dict = PyDict_Check(recv) != 0;
            for (auto& arg : positional) {
                const std::size_t remaining = total >= max_seq_len ? 0 : (max_seq_len - total);
                arg = check_and_materialize_iterable(arg, remaining, "container growth", is_dict);
                Py_ssize_t other_len = 0;
                if (!try_sized_len(arg.ptr(), other_len, "container growth")) {
                    continue;
                }
                const std::size_t uother = static_cast<std::size_t>(other_len);
                if (uother > max_seq_len || total > max_seq_len - uother) {
                    throw SandboxAbort("resource_limit", "container growth exceeds sandbox limit");
                }
                total += uother;
            }
            if (keywords != nullptr && is_dict) {
                const std::size_t kw_len = static_cast<std::size_t>(PyDict_Size(keywords->ptr()));
                if (kw_len > max_seq_len || total > max_seq_len - kw_len) {
                    throw SandboxAbort("resource_limit", "container growth exceeds sandbox limit");
                }
            }
        }
        return;
    }
    if ((method_name == "append" || method_name == "insert") && (PyList_Check(recv) || PyByteArray_Check(recv))) {
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else if (static_cast<std::size_t>(recv_len) >= max_seq_len) {
            throw SandboxAbort("resource_limit", "container length exceeds sandbox limit");
        }
        return;
    }
    if (method_name == "add" && PyAnySet_Check(recv)) {
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else if (static_cast<std::size_t>(recv_len) >= max_seq_len) {
            throw SandboxAbort("resource_limit", "set length exceeds sandbox limit");
        }
    }
}

void check_sandbox_type_constructor_call(
    PyObject* ctor_ptr,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    const bool has_kw = (keywords != nullptr && !keywords->empty());
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyType_Type)) {
        if (positional.size() != 1 || has_kw) {
            throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
        }
        return;
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyBaseObject_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PySuper_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyClassMethod_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyStaticMethod_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyProperty_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyMemoryView_Type)) {
        throw SandboxAbort("unsafe_operation", "constructor is disallowed in sandbox");
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyBytes_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyByteArray_Type)) {
        if (!positional.empty()) {
            PyObject* first = positional[0].ptr();
            if (PyLong_Check(first) && !PyBool_Check(first)) {
                std::uint64_t pos_val = 0;
                bool overflowed = false;
                if (extract_pyobj_positive_int(first, pos_val, overflowed) && (overflowed || pos_val > max_seq_len)) {
                    throw SandboxAbort("resource_limit", "bytes allocation exceeds sandbox limit");
                }
            } else {
                positional[0] = check_and_materialize_iterable(positional[0], max_seq_len, "bytes allocation");
            }
        }
        return;
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyRange_Type)) {
        if (!positional.empty() && !has_kw) {
            pybind11::tuple args_tuple(positional.size());
            for (std::size_t idx = 0; idx < positional.size(); ++idx) {
                Py_INCREF(positional[idx].ptr());
                PyTuple_SET_ITEM(args_tuple.ptr(), static_cast<Py_ssize_t>(idx), positional[idx].ptr());
            }
            PyObject* probe = PyObject_Call(ctor_ptr, args_tuple.ptr(), nullptr);
            if (probe == nullptr) {
                PyErr_Clear();
                return;
            }
            const Py_ssize_t rlen = PyObject_Length(probe);
            Py_DECREF(probe);
            if (rlen < 0) {
                PyErr_Clear();
                throw SandboxAbort("resource_limit", "range size exceeds sandbox limit");
            }
            if (static_cast<std::size_t>(rlen) > max_seq_len) {
                throw SandboxAbort("resource_limit", "range size exceeds sandbox limit");
            }
        }
        return;
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyLong_Type)) {
        if (!positional.empty()) {
            PyObject* first = positional[0].ptr();
            if (PyUnicode_Check(first) || PyBytes_Check(first) || PyByteArray_Check(first)) {
                long long base = 10;
                PyObject* base_obj = nullptr;
                if (positional.size() >= 2) {
                    base_obj = positional[1].ptr();
                } else if (keywords != nullptr) {
                    PyObject* kw_base = PyDict_GetItemString(keywords->ptr(), "base");
                    if (kw_base != nullptr) {
                        base_obj = kw_base;
                    }
                }
                if (base_obj != nullptr && PyLong_Check(base_obj)) {
                    int overflow = 0;
                    const long long parsed_base = PyLong_AsLongLongAndOverflow(base_obj, &overflow);
                    if (!PyErr_Occurred() && overflow == 0) {
                        base = parsed_base;
                    } else {
                        PyErr_Clear();
                    }
                }
                const Py_ssize_t slen = PyObject_Size(first);
                std::size_t max_digits = static_cast<std::size_t>(max_int_bits) + 16;
                if (base >= 3 && base <= 36) {
                    const double bits_per_digit = std::log2(static_cast<double>(base));
                    const auto needed = static_cast<std::size_t>(
                        std::ceil(static_cast<double>(max_int_bits) / bits_per_digit)
                    );
                    max_digits = std::max<std::size_t>(64, needed + 16);
                }
                if (slen >= 0 && static_cast<std::size_t>(slen) > max_digits) {
                    throw SandboxAbort("resource_limit", "integer literal exceeds sandbox limit");
                }
                if (slen < 0) {
                    PyErr_Clear();
                }
            }
        }
        return;
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyList_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyTuple_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PySet_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyFrozenSet_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyDict_Type)) {
        if (!positional.empty()) {
            const bool is_dict = (ctor_ptr == reinterpret_cast<PyObject*>(&PyDict_Type));
            positional[0] = check_and_materialize_iterable(
                positional[0],
                max_seq_len,
                "container construction",
                is_dict
            );
        }
        return;
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyUnicode_Type)) {
        if (!positional.empty()) {
            Py_ssize_t len = 0;
            if (try_sized_len(positional[0].ptr(), len, "container construction")
                && static_cast<std::size_t>(len) > max_seq_len) {
                throw SandboxAbort("resource_limit", "container construction exceeds sandbox limit");
            }
        }
    }
}

pybind11::object check_sandbox_store_index(
    const pybind11::object& target,
    const pybind11::object& key,
    const pybind11::object& value,
    std::size_t max_seq_len
) {
    PyObject* target_ptr = target.ptr();
    if (PyDict_Check(target_ptr)) {
        const Py_ssize_t size = PyDict_Size(target_ptr);
        if (size >= 0 && static_cast<std::size_t>(size) >= max_seq_len) {
            const int contains = PyDict_Contains(target_ptr, key.ptr());
            if (contains < 0) {
                PyErr_Clear();
            } else if (contains == 0) {
                throw SandboxAbort("resource_limit", "dict length exceeds sandbox limit");
            }
        }
        return value;
    }
    if ((PyList_Check(target_ptr) || PyByteArray_Check(target_ptr)) && PySlice_Check(key.ptr())) {
        const Py_ssize_t target_len = PyObject_Size(target_ptr);
        if (target_len < 0) {
            PyErr_Clear();
            return value;
        }
        Py_ssize_t start = 0;
        Py_ssize_t stop = 0;
        Py_ssize_t step = 0;
        if (PySlice_Unpack(key.ptr(), &start, &stop, &step) < 0) {
            PyErr_Clear();
            return value;
        }
        const Py_ssize_t slicelength = PySlice_AdjustIndices(target_len, &start, &stop, step);
        Py_ssize_t val_len = 0;
        if (try_sized_len(value.ptr(), val_len, "slice assignment")) {
            if (step == 1) {
                const std::size_t base_len = static_cast<std::size_t>(target_len - slicelength);
                if (base_len + static_cast<std::size_t>(val_len) > max_seq_len) {
                    throw SandboxAbort("resource_limit", "slice assignment exceeds sandbox limit");
                }
            }
            return value;
        }
        PyObject* iter_raw = PyObject_GetIter(value.ptr());
        if (iter_raw == nullptr) {
            PyErr_Clear();
            return value;
        }
        auto iter = pybind11::reinterpret_steal<pybind11::object>(iter_raw);
        pybind11::list materialized;
        if (step == 1) {
            const std::size_t base_len = static_cast<std::size_t>(target_len - slicelength);
            const std::size_t budget = base_len >= max_seq_len ? 0 : (max_seq_len - base_len);
            while (true) {
                PyObject* item = PyIter_Next(iter.ptr());
                if (item == nullptr) {
                    if (PyErr_Occurred()) {
                        throw pybind11::error_already_set();
                    }
                    break;
                }
                if (static_cast<std::size_t>(PyList_GET_SIZE(materialized.ptr())) >= budget) {
                    Py_DECREF(item);
                    throw SandboxAbort("resource_limit", "slice assignment exceeds sandbox limit");
                }
                materialized.append(pybind11::reinterpret_steal<pybind11::object>(item));
            }
            return materialized;
        }
        const std::size_t cap = static_cast<std::size_t>(slicelength) + 1;
        while (static_cast<std::size_t>(PyList_GET_SIZE(materialized.ptr())) < cap) {
            PyObject* item = PyIter_Next(iter.ptr());
            if (item == nullptr) {
                if (PyErr_Occurred()) {
                    throw pybind11::error_already_set();
                }
                break;
            }
            materialized.append(pybind11::reinterpret_steal<pybind11::object>(item));
        }
        return materialized;
    }
    return value;
}

}  // namespace spacelang
