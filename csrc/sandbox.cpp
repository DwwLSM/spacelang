// =============================================================================
// Core Module: csrc/sandbox.cpp  (Native Sandbox Guard Implementations)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Mirrors `spacelang/equivalence.py` `SafeVM` bounds across `OP` 1..34
//       (including in-place `IMUL`, `IPOW`, `ILSHIFT`, `IADD`, `IOR`), container
//       builders, string formatting, and restricted `math` helpers.
//     - Rejects dunder attribute traversal, `format()` / `format_map()` field
//       injection, and super-linear integer/sequence growth before allocation.
//   Ownership & Boundaries:
//     - Executes strictly under the CPython GIL; clears or propagates CPython
//       errors cleanly without leaking references on `SandboxAbort` throws.
//     - Must stay synchronized with `spacelang/equivalence.py` whenever a new
//       `BinOp` or container method is added to Core IR.
//   Concurrency & Complexity:
//     - Stateless per-call checks under the GIL; O(1) numeric/repeat pre-checks
//       and bounded O(budget) container/iterable inspection.
//   Why Not:
//     - Why duplicate `SafeVM` guard checks in C++ instead of calling back into
//       Python on every op? Native pre-checks keep behavioral equivalence
//       verification fast enough for interactive Studio AI sync and batch grading.
// =============================================================================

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

bool pyobj_int_bit_length(PyObject* obj, PyObject* int_bit_length_fn, std::uint64_t& out_bits) {
    if (!PyLong_Check(obj)) {
        return false;
    }
    if (PyBool_Check(obj)) {
        out_bits = (obj == Py_True) ? 1ULL : 0ULL;
        return true;
    }
    int overflow = 0;
    const long long raw = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (PyErr_Occurred()) {
        PyErr_Clear();
    }
    if (overflow == 0) {
        std::uint64_t mag = 0;
        if (raw == std::numeric_limits<long long>::min()) {
            mag = static_cast<std::uint64_t>(std::numeric_limits<long long>::max()) + 1ULL;
        } else {
            mag = static_cast<std::uint64_t>(raw < 0 ? -raw : raw);
        }
        std::uint64_t bits = 0;
        while (mag > 0) {
            ++bits;
            mag >>= 1U;
        }
        out_bits = bits;
        return true;
    }
    pybind11::object fallback_fn;
    PyObject* fn = int_bit_length_fn;
    if (fn == nullptr) {
        PyObject* raw_fn = PyObject_GetAttrString(
            reinterpret_cast<PyObject*>(&PyLong_Type),
            "bit_length"
        );
        if (raw_fn == nullptr) {
            throw pybind11::error_already_set();
        }
        fallback_fn = pybind11::reinterpret_steal<pybind11::object>(raw_fn);
        fn = fallback_fn.ptr();
    }
    PyObject* length_obj = PyObject_CallOneArg(fn, obj);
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

bool int_bit_length(const Value& value, PyObject* int_bit_length_fn, std::uint64_t& out_bits) {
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
        return pyobj_int_bit_length(value.data.obj, int_bit_length_fn, out_bits);
    }
    return false;
}

bool is_container_pyobj(PyObject* obj) {
    return PyList_Check(obj) || PyTuple_Check(obj) || PyDict_Check(obj) || PyAnySet_Check(obj);
}

long long infer_int_str_base(PyObject* first, long long base) {
    if (base != 0) {
        return base;
    }
    Py_ssize_t len = 0;
    const char* bytes_data = nullptr;
    bool is_unicode = false;
    if (PyUnicode_Check(first)) {
        is_unicode = true;
        len = PyUnicode_GET_LENGTH(first);
    } else if (PyBytes_Check(first)) {
        if (PyBytes_AsStringAndSize(first, const_cast<char**>(&bytes_data), &len) < 0) {
            PyErr_Clear();
            return 10;
        }
    } else if (PyByteArray_Check(first)) {
        bytes_data = PyByteArray_AS_STRING(first);
        len = PyByteArray_GET_SIZE(first);
    } else {
        return 10;
    }
    const auto ch_at = [&](Py_ssize_t idx) -> Py_UCS4 {
        return is_unicode
            ? PyUnicode_READ_CHAR(first, idx)
            : static_cast<unsigned char>(bytes_data[idx]);
    };
    Py_ssize_t pos = 0;
    while (pos < len) {
        const Py_UCS4 ch = ch_at(pos);
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\v' || ch == '\f') {
            ++pos;
        } else {
            break;
        }
    }
    if (pos < len && (ch_at(pos) == '+' || ch_at(pos) == '-')) {
        ++pos;
    }
    if (pos + 1 < len && ch_at(pos) == '0') {
        const Py_UCS4 prefix = ch_at(pos + 1);
        if (prefix == 'b' || prefix == 'B') {
            return 2;
        }
        if (prefix == 'o' || prefix == 'O') {
            return 8;
        }
        if (prefix == 'x' || prefix == 'X') {
            return 16;
        }
    }
    return 10;
}

bool try_sized_len(PyObject* obj, Py_ssize_t& out_len, const char* what);

std::size_t estimate_percent_arg_cost(
    PyObject* arg_obj,
    Py_UCS4 conv,
    bool has_prec,
    std::uint64_t spec_prec,
    PyObject* int_bit_length_fn,
    std::size_t& traversal_remaining,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (arg_obj == nullptr) {
        return 1;
    }
    if (PyUnicode_Check(arg_obj) || PyBytes_Check(arg_obj) || PyByteArray_Check(arg_obj)) {
        Py_ssize_t sz = 0;
        if (!try_sized_len(arg_obj, sz, "printf formatted output")) {
            return 1;
        }
        std::size_t cost = static_cast<std::size_t>(sz);
        if (cost > max_seq_len) {
            throw SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit");
        }
        if (has_prec && (conv == 's' || conv == 'r' || conv == 'a' || conv == 'b') && spec_prec < cost) {
            cost = static_cast<std::size_t>(spec_prec);
        }
        return std::max<std::size_t>(1, cost);
    }
    if (PyLong_Check(arg_obj) && !PyBool_Check(arg_obj)) {
        std::uint64_t bits = 0;
        if (pyobj_int_bit_length(arg_obj, int_bit_length_fn, bits)) {
            if (bits > max_int_bits) {
                throw SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit");
            }
            return std::max<std::size_t>(1, static_cast<std::size_t>(bits / 3ULL));
        }
        return 1;
    }
    if (is_container_pyobj(arg_obj)) {
        // Charge full container traversal cost against shared traversal_remaining
        // so %.0r cannot repeat unbounded container traversals with zero output cost.
        std::size_t cost = check_sandbox_container_graph_budget(
            arg_obj,
            int_bit_length_fn,
            traversal_remaining,
            max_seq_len,
            max_int_bits,
            "printf formatted output",
            true
        );
        if (has_prec && (conv == 's' || conv == 'r' || conv == 'a' || conv == 'b') && spec_prec < cost) {
            cost = static_cast<std::size_t>(spec_prec);
        }
        return std::max<std::size_t>(1, cost);
    }
    return 1;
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
        const bool is_list = PyList_CheckExact(iterable) != 0;
        const Py_ssize_t initial_count = is_list
            ? PyList_GET_SIZE(iterable)
            : PyTuple_GET_SIZE(iterable);
        if (initial_count > 0) {
            const std::size_t ucount = static_cast<std::size_t>(initial_count);
            if (usep > 0 && ucount - 1 > max_seq_len / usep) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            std::size_t total = (ucount - 1) * usep;
            if (total > max_seq_len) {
                throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
            }
            for (Py_ssize_t idx = 0; idx < (is_list ? PyList_GET_SIZE(iterable) : initial_count); ++idx) {
                auto item = pybind11::reinterpret_borrow<pybind11::object>(
                    is_list ? PyList_GET_ITEM(iterable, idx) : PyTuple_GET_ITEM(iterable, idx)
                );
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

void check_sandbox_percent_format(
    PyObject* fmt_obj,
    const Value& right,
    PyObject* bit_length_name,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    bool is_unicode = false;
    const char* bytes_data = nullptr;
    std::string fmt_copy;
    Py_ssize_t len = 0;
    if (PyUnicode_Check(fmt_obj)) {
        is_unicode = true;
        len = PyUnicode_GET_LENGTH(fmt_obj);
    } else if (PyBytes_Check(fmt_obj)) {
        if (PyBytes_AsStringAndSize(fmt_obj, const_cast<char**>(&bytes_data), &len) < 0) {
            PyErr_Clear();
            return;
        }
    } else if (PyByteArray_Check(fmt_obj)) {
        bytes_data = PyByteArray_AS_STRING(fmt_obj);
        len = PyByteArray_GET_SIZE(fmt_obj);
    } else {
        return;
    }
    if (len < 0 || static_cast<std::size_t>(len) > max_seq_len) {
        throw SandboxAbort("resource_limit", "printf formatted output exceeds sandbox limit");
    }
    if (PyByteArray_Check(fmt_obj)) {
        // Copy mutable bytearray so re-entrant subclass callbacks during argument checks cannot cause UAF.
        fmt_copy.assign(bytes_data, static_cast<std::size_t>(len));
        bytes_data = fmt_copy.data();
    }
    const auto char_at = [&](Py_ssize_t idx) -> Py_UCS4 {
        return is_unicode
            ? PyUnicode_READ_CHAR(fmt_obj, idx)
            : static_cast<unsigned char>(bytes_data[idx]);
    };

    const bool right_is_tuple = (right.tag == Value::Tag::PYOBJ && PyTuple_Check(right.data.obj));
    const bool right_is_dict = (right.tag == Value::Tag::PYOBJ && PyDict_CheckExact(right.data.obj));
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
    std::size_t traversal_remaining = max_seq_len;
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
        Py_ssize_t key_start = 0;
        Py_ssize_t key_end = 0;
        if (i < len && char_at(i) == '(') {
            has_mapping = true;
            ++i;
            key_start = i;
            int depth = 1;
            while (i < len && depth > 0) {
                const Py_UCS4 ch = char_at(i);
                if (ch == '(') {
                    ++depth;
                } else if (ch == ')') {
                    --depth;
                    if (depth == 0) {
                        key_end = i;
                    }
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
        bool has_prec = false;
        std::uint64_t spec_prec = 0;
        if (i < len && char_at(i) == '.') {
            has_prec = true;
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
        pybind11::object bound_arg;
        if (i < len) {
            conv = char_at(i);
            ++i;
            if (has_mapping) {
                if (right_is_dict && key_end >= key_start) {
                    PyObject* key_obj = is_unicode
                        ? PyUnicode_Substring(fmt_obj, key_start, key_end)
                        : PyBytes_FromStringAndSize(bytes_data + key_start, key_end - key_start);
                    if (key_obj != nullptr) {
                        PyObject* raw_arg = PyDict_GetItemWithError(right.data.obj, key_obj);
                        Py_DECREF(key_obj);
                        if (raw_arg != nullptr) {
                            bound_arg = pybind11::reinterpret_borrow<pybind11::object>(raw_arg);
                        } else if (PyErr_Occurred()) {
                            PyErr_Clear();
                        }
                    } else {
                        PyErr_Clear();
                    }
                }
            } else {
                if (right_is_tuple) {
                    if (arg_idx < tuple_len) {
                        bound_arg = pybind11::reinterpret_borrow<pybind11::object>(
                            PyTuple_GET_ITEM(right.data.obj, arg_idx)
                        );
                    }
                } else if (arg_idx == 0 && right.tag == Value::Tag::PYOBJ) {
                    bound_arg = pybind11::reinterpret_borrow<pybind11::object>(right.data.obj);
                }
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
        if (bound_arg) {
            const std::uint64_t arg_cost = estimate_percent_arg_cost(
                bound_arg.ptr(),
                conv,
                has_prec,
                spec_prec,
                bit_length_name,
                traversal_remaining,
                max_seq_len,
                max_int_bits
            );
            if (arg_cost > contrib) {
                contrib = arg_cost;
            }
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

inline bool is_std_typed_container_type(PyTypeObject* tp, bool include_views = true) noexcept {
    if (tp == nullptr || tp->tp_name == nullptr) {
        return false;
    }
    const char* tp_name = tp->tp_name;
    if (std::strncmp(tp_name, "spacelang._spacelang_std.", 25) == 0) {
        const char* tail = tp_name + 25;
        if (std::strcmp(tail, "IntArray") == 0
            || std::strcmp(tail, "FloatArray") == 0
            || std::strcmp(tail, "ByteBuffer") == 0) {
            return true;
        }
        return include_views && (
            std::strcmp(tail, "IntView") == 0
            || std::strcmp(tail, "FloatView") == 0
            || std::strcmp(tail, "ByteView") == 0
        );
    }
    const bool is_arr_name = std::strcmp(tp_name, "IntArray") == 0
        || std::strcmp(tp_name, "FloatArray") == 0
        || std::strcmp(tp_name, "ByteBuffer") == 0;
    const bool is_view_name = include_views && (
        std::strcmp(tp_name, "IntView") == 0
        || std::strcmp(tp_name, "FloatView") == 0
        || std::strcmp(tp_name, "ByteView") == 0
    );
    if (is_arr_name || is_view_name) {
        PyObject* mod = PyObject_GetAttrString(reinterpret_cast<PyObject*>(tp), "__module__");
        if (mod == nullptr) {
            PyErr_Clear();
            return false;
        }
        const bool ok = PyUnicode_Check(mod)
            && PyUnicode_CompareWithASCIIString(mod, "spacelang.std._pyfallback") == 0;
        Py_DECREF(mod);
        return ok;
    }
    return false;
}

inline bool is_std_typed_container_pyobj(PyObject* obj) noexcept {
    if (obj == nullptr) {
        return false;
    }
    return is_std_typed_container_type(Py_TYPE(obj), true);
}

void check_sandbox_pyobj_size(
    PyObject* obj,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (obj == nullptr) {
        return;
    }
    if (PyLong_Check(obj) && !PyBool_Check(obj)) {
        std::uint64_t bits = 0;
        if (pyobj_int_bit_length(obj, int_bit_length_fn, bits) && bits > max_int_bits) {
            throw SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit");
        }
        return;
    }
    if (PyUnicode_Check(obj) || PyBytes_Check(obj) || PyByteArray_Check(obj)
        || PyList_Check(obj) || PyTuple_Check(obj) || PyDict_Check(obj)
        || PyAnySet_Check(obj) || PyObject_TypeCheck(obj, &PyRange_Type)
        || is_std_typed_container_pyobj(obj)) {
        Py_ssize_t size = 0;
        if (try_sized_len(obj, size, "container length")
            && static_cast<std::size_t>(size) > max_seq_len) {
            throw SandboxAbort("resource_limit", "container length exceeds sandbox limit");
        }
    }
}

std::size_t check_sandbox_container_graph_budget(
    PyObject* obj,
    PyObject* int_bit_length_fn,
    std::size_t& remaining,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const char* what,
    bool for_repr
) {
    if (obj == nullptr) {
        return 0;
    }
    if (!for_repr && !is_container_pyobj(obj)) {
        if (remaining == 0) {
            throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
        }
        --remaining;
        return 1;
    }
    const std::size_t start_remaining = remaining;
    std::vector<PyObject*> ancestors;
    constexpr std::size_t kMaxDepth = 256;

    const auto spend = [&](std::size_t cost) {
        if (cost > remaining) {
            throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
        }
        remaining -= cost;
    };

    struct AncestorGuard {
        std::vector<PyObject*>& stack;
        explicit AncestorGuard(std::vector<PyObject*>& s, PyObject* item) : stack(s) {
            stack.push_back(item);
        }
        ~AncestorGuard() {
            stack.pop_back();
        }
    };

    const auto visit = [&](auto&& self, PyObject* cur, std::size_t depth) -> void {
        if (cur == nullptr) {
            return;
        }
        if (depth > kMaxDepth) {
            throw SandboxAbort("resource_limit", std::string(what) + " nesting depth exceeds sandbox limit");
        }
        if (PyUnicode_Check(cur) || PyBytes_Check(cur) || PyByteArray_Check(cur)) {
            Py_ssize_t sz = 0;
            if (try_sized_len(cur, sz, what)) {
                if (static_cast<std::size_t>(sz) > max_seq_len) {
                    throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
                }
                const std::size_t cost = for_repr ? std::max<std::size_t>(1, static_cast<std::size_t>(sz)) : 1;
                spend(cost);
            } else {
                spend(1);
            }
            return;
        }
        if (PyLong_Check(cur) && !PyBool_Check(cur)) {
            std::uint64_t bits = 0;
            if (pyobj_int_bit_length(cur, int_bit_length_fn, bits)) {
                if (bits > max_int_bits) {
                    throw SandboxAbort("resource_limit", "integer bit length exceeds sandbox limit");
                }
                const std::size_t cost = for_repr ? std::max<std::size_t>(1, static_cast<std::size_t>(bits / 3ULL)) : 1;
                spend(cost);
                return;
            }
            spend(1);
            return;
        }
        if (!is_container_pyobj(cur)) {
            spend(1);
            return;
        }
        if (std::find(ancestors.begin(), ancestors.end(), cur) != ancestors.end()) {
            spend(1);
            return;
        }
        spend(1);
        Py_ssize_t sz = 0;
        if (try_sized_len(cur, sz, what) && static_cast<std::size_t>(sz) > max_seq_len) {
            throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
        }
        AncestorGuard guard(ancestors, cur);
        if (PyList_CheckExact(cur)) {
            // Re-check PyList_GET_SIZE each iteration and hold a strong ref so
            // subclass methods invoked during recursion cannot trigger UAF/OOB.
            for (Py_ssize_t idx = 0; idx < PyList_GET_SIZE(cur); ++idx) {
                auto elem = pybind11::reinterpret_borrow<pybind11::object>(PyList_GET_ITEM(cur, idx));
                self(self, elem.ptr(), depth + 1);
            }
            return;
        }
        if (PyTuple_CheckExact(cur)) {
            const Py_ssize_t n = PyTuple_GET_SIZE(cur);
            for (Py_ssize_t idx = 0; idx < n; ++idx) {
                auto elem = pybind11::reinterpret_borrow<pybind11::object>(PyTuple_GET_ITEM(cur, idx));
                self(self, elem.ptr(), depth + 1);
            }
            return;
        }
        if (PyDict_Check(cur)) {
            // Snapshot strong references before recursing so dict mutation cannot invalidate PyDict_Next.
            const Py_ssize_t dict_sz = PyDict_Size(cur);
            if (dict_sz < 0) {
                PyErr_Clear();
                return;
            }
            if (static_cast<std::size_t>(dict_sz) > max_seq_len
                || static_cast<std::size_t>(dict_sz) > remaining) {
                throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
            }
            std::vector<std::pair<pybind11::object, pybind11::object>> entries;
            if (dict_sz > 0) {
                entries.reserve(static_cast<std::size_t>(dict_sz));
            }
            Py_ssize_t pos = 0;
            PyObject* key = nullptr;
            PyObject* val = nullptr;
            while (PyDict_Next(cur, &pos, &key, &val)) {
                if (entries.size() > remaining) {
                    throw SandboxAbort("resource_limit", std::string(what) + " exceeds sandbox limit");
                }
                entries.emplace_back(
                    pybind11::reinterpret_borrow<pybind11::object>(key),
                    pybind11::reinterpret_borrow<pybind11::object>(val)
                );
            }
            for (const auto& entry : entries) {
                self(self, entry.first.ptr(), depth + 1);
                self(self, entry.second.ptr(), depth + 1);
            }
            return;
        }
        if (PyAnySet_Check(cur) || PyList_Check(cur) || PyTuple_Check(cur)) {
            PyObject* iter_raw = PyObject_GetIter(cur);
            if (iter_raw == nullptr) {
                PyErr_Clear();
                return;
            }
            auto iter = pybind11::reinterpret_steal<pybind11::object>(iter_raw);
            while (true) {
                PyObject* item_raw = PyIter_Next(iter.ptr());
                if (item_raw == nullptr) {
                    if (PyErr_Occurred()) {
                        PyErr_Clear();
                    }
                    break;
                }
                auto item = pybind11::reinterpret_steal<pybind11::object>(item_raw);
                self(self, item.ptr(), depth + 1);
            }
        }
    };

    visit(visit, obj, 0);
    return start_remaining - remaining;
}

std::size_t check_sandbox_container_graph(
    PyObject* obj,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const char* what,
    bool for_repr
) {
    if (obj == nullptr) {
        return 0;
    }
    if (!for_repr && !is_container_pyobj(obj)) {
        return 1;
    }
    std::size_t remaining = for_repr ? max_seq_len : (max_seq_len + 16);
    return check_sandbox_container_graph_budget(
        obj,
        int_bit_length_fn,
        remaining,
        max_seq_len,
        max_int_bits,
        what,
        for_repr
    );
}

void check_sandbox_hashable_key(
    PyObject* key,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (key == nullptr || !is_container_pyobj(key)) {
        return;
    }
    check_sandbox_container_graph(
        key,
        int_bit_length_fn,
        max_seq_len,
        max_int_bits,
        "container hash",
        false
    );
}

void check_sandbox_hashable_key_budget(
    PyObject* key,
    PyObject* int_bit_length_fn,
    std::size_t& remaining,
    std::unordered_map<PyObject*, std::size_t>& seen,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    if (key == nullptr || !is_container_pyobj(key)) {
        return;
    }
    const auto found = seen.find(key);
    if (found != seen.end()) {
        const std::size_t cost = PyFrozenSet_Check(key) ? 1U : found->second;
        if (cost > remaining) {
            throw SandboxAbort("resource_limit", "container hash exceeds sandbox limit");
        }
        remaining -= cost;
        return;
    }
    const std::size_t cost = check_sandbox_container_graph_budget(
        key,
        int_bit_length_fn,
        remaining,
        max_seq_len,
        max_int_bits,
        "container hash",
        false
    );
    seen.emplace(key, cost);
}

namespace {

void check_sandbox_iterable_hashable_keys(
    PyObject* container,
    PyObject* int_bit_length_fn,
    std::size_t& remaining,
    std::unordered_map<PyObject*, std::size_t>& seen,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    bool dict_pairs
) {
    if (container == nullptr || !is_container_pyobj(container)) {
        return;
    }
    const auto inspect_elem = [&](PyObject* elem) {
        if (!dict_pairs) {
            check_sandbox_hashable_key_budget(
                elem,
                int_bit_length_fn,
                remaining,
                seen,
                max_seq_len,
                max_int_bits
            );
            return;
        }
        if (PyTuple_Check(elem) && PyTuple_GET_SIZE(elem) == 2) {
            auto k = pybind11::reinterpret_borrow<pybind11::object>(PyTuple_GET_ITEM(elem, 0));
            check_sandbox_hashable_key_budget(
                k.ptr(),
                int_bit_length_fn,
                remaining,
                seen,
                max_seq_len,
                max_int_bits
            );
        } else if (PyList_Check(elem) && PyList_GET_SIZE(elem) == 2) {
            auto k = pybind11::reinterpret_borrow<pybind11::object>(PyList_GET_ITEM(elem, 0));
            check_sandbox_hashable_key_budget(
                k.ptr(),
                int_bit_length_fn,
                remaining,
                seen,
                max_seq_len,
                max_int_bits
            );
        }
    };
    if (PyList_CheckExact(container)) {
        for (Py_ssize_t idx = 0; idx < PyList_GET_SIZE(container); ++idx) {
            auto elem = pybind11::reinterpret_borrow<pybind11::object>(PyList_GET_ITEM(container, idx));
            inspect_elem(elem.ptr());
        }
        return;
    }
    if (PyTuple_CheckExact(container)) {
        const Py_ssize_t n = PyTuple_GET_SIZE(container);
        for (Py_ssize_t idx = 0; idx < n; ++idx) {
            auto elem = pybind11::reinterpret_borrow<pybind11::object>(PyTuple_GET_ITEM(container, idx));
            inspect_elem(elem.ptr());
        }
        return;
    }
    if (PyDict_Check(container)) {
        const Py_ssize_t dict_sz = PyDict_Size(container);
        if (dict_sz < 0) {
            PyErr_Clear();
            return;
        }
        if (static_cast<std::size_t>(dict_sz) > max_seq_len) {
            throw SandboxAbort("resource_limit", "container hash exceeds sandbox limit");
        }
        std::vector<pybind11::object> keys;
        if (dict_sz > 0) {
            keys.reserve(static_cast<std::size_t>(dict_sz));
        }
        Py_ssize_t pos = 0;
        PyObject* k = nullptr;
        PyObject* v = nullptr;
        while (PyDict_Next(container, &pos, &k, &v)) {
            if (keys.size() > max_seq_len) {
                throw SandboxAbort("resource_limit", "container hash exceeds sandbox limit");
            }
            keys.push_back(pybind11::reinterpret_borrow<pybind11::object>(k));
        }
        for (const auto& kobj : keys) {
            check_sandbox_hashable_key_budget(
                kobj.ptr(),
                int_bit_length_fn,
                remaining,
                seen,
                max_seq_len,
                max_int_bits
            );
        }
        return;
    }
    if (PyAnySet_Check(container) || PyList_Check(container) || PyTuple_Check(container)) {
        PyObject* iter_raw = PyObject_GetIter(container);
        if (iter_raw == nullptr) {
            PyErr_Clear();
            return;
        }
        auto iter = pybind11::reinterpret_steal<pybind11::object>(iter_raw);
        std::size_t steps = 0;
        while (true) {
            PyObject* item_raw = PyIter_Next(iter.ptr());
            if (item_raw == nullptr) {
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                }
                break;
            }
            if (++steps > max_seq_len) {
                Py_DECREF(item_raw);
                throw SandboxAbort("resource_limit", "container hash exceeds sandbox limit");
            }
            auto item = pybind11::reinterpret_steal<pybind11::object>(item_raw);
            inspect_elem(item.ptr());
        }
    }
}

}  // namespace

void check_sandbox_print_args(
    PyObject* const* pos_args,
    std::size_t pos_count,
    const pybind11::dict* keywords,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    std::size_t remaining = max_seq_len;
    PyObject* sep_obj = nullptr;
    if (keywords != nullptr) {
        sep_obj = PyDict_GetItemString(keywords->ptr(), "sep");
    }
    std::size_t per_gap = 1;
    if (sep_obj != nullptr && sep_obj != Py_None) {
        const std::size_t sep_cost = check_sandbox_container_graph_budget(
            sep_obj,
            int_bit_length_fn,
            remaining,
            max_seq_len,
            max_int_bits,
            "print output",
            true
        );
        per_gap = PyUnicode_CheckExact(sep_obj)
            ? static_cast<std::size_t>(PyUnicode_GET_LENGTH(sep_obj))
            : sep_cost;
    }
    if (pos_count > 1) {
        const std::size_t gaps = (sep_obj != nullptr && sep_obj != Py_None)
            ? (pos_count - 2)
            : (pos_count - 1);
        if (per_gap > 0 && gaps > 0) {
            if (gaps > remaining / per_gap) {
                throw SandboxAbort("resource_limit", "print output exceeds sandbox limit");
            }
            remaining -= gaps * per_gap;
        }
    }
    for (std::size_t idx = 0; idx < pos_count; ++idx) {
        check_sandbox_container_graph_budget(
            pos_args[idx],
            int_bit_length_fn,
            remaining,
            max_seq_len,
            max_int_bits,
            "print output",
            true
        );
    }
    if (keywords != nullptr) {
        for (const auto kv : *keywords) {
            if (PyUnicode_CheckExact(kv.first.ptr())
                && PyUnicode_CompareWithASCIIString(kv.first.ptr(), "sep") == 0) {
                continue;
            }
            check_sandbox_container_graph_budget(
                kv.second.ptr(),
                int_bit_length_fn,
                remaining,
                max_seq_len,
                max_int_bits,
                "print output",
                true
            );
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
    if (op == 17 || op == 29) {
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
    if (op == 3 || op == 25) {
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
                if (left_bits > 0 && right_bits > 0
                    && (left_bits > max_int_bits || right_bits > max_int_bits - left_bits)) {
                    throw SandboxAbort("resource_limit", "integer multiplication exceeds bit-length limit");
                }
            }
        }
        return;
    }
    if (op == 1 || op == 23) {
        if (op == 23 && left.tag == Value::Tag::PYOBJ && PyList_Check(left.data.obj)
            && right.tag == Value::Tag::PYOBJ) {
            Py_ssize_t left_len = 0;
            Py_ssize_t right_len = 0;
            if (try_sized_len(left.data.obj, left_len, "sequence concatenation")) {
                if (static_cast<std::size_t>(left_len) > max_seq_len) {
                    throw SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit");
                }
                if (try_sized_len(right.data.obj, right_len, "sequence concatenation")
                    && static_cast<std::size_t>(right_len) > max_seq_len - static_cast<std::size_t>(left_len)) {
                    throw SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit");
                }
            }
            return;
        }
        Py_ssize_t left_len = 0;
        Py_ssize_t right_len = 0;
        if (sequence_length(left, left_len) && sequence_length(right, right_len)) {
            if (static_cast<std::size_t>(left_len) > max_seq_len
                || static_cast<std::size_t>(right_len) > max_seq_len - static_cast<std::size_t>(left_len)) {
                throw SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit");
            }
        }
        return;
    }
    if (op == 5 || op == 28) {
        if (left.tag == Value::Tag::PYOBJ
            && (PyUnicode_Check(left.data.obj) || PyBytes_Check(left.data.obj)
                || PyByteArray_Check(left.data.obj))) {
            check_sandbox_percent_format(left.data.obj, right, bit_length_name, max_seq_len, max_int_bits);
        }
        return;
    }
    if (op == 21 || op == 33) {
        if (left.tag == Value::Tag::PYOBJ && right.tag == Value::Tag::PYOBJ) {
            PyObject* lo = left.data.obj;
            PyObject* ro = right.data.obj;
            if (PyDict_Check(lo) && PyDict_Check(ro)) {
                const auto lsz = static_cast<std::size_t>(PyDict_Size(lo));
                const auto rsz = static_cast<std::size_t>(PyDict_Size(ro));
                if (rsz > max_seq_len || lsz > max_seq_len) {
                    throw SandboxAbort("resource_limit", "dict size exceeds sandbox limit");
                }
                if (lsz + rsz > max_seq_len) {
                    std::size_t new_keys = 0;
                    Py_ssize_t pos = 0;
                    PyObject* key = nullptr;
                    PyObject* val = nullptr;
                    while (PyDict_Next(ro, &pos, &key, &val)) {
                        const int present = PyDict_Contains(lo, key);
                        if (present < 0) {
                            throw pybind11::error_already_set();
                        }
                        if (present == 0 && lsz + ++new_keys > max_seq_len) {
                            throw SandboxAbort("resource_limit", "dict size exceeds sandbox limit");
                        }
                    }
                }
            } else if (PyAnySet_Check(lo) && PyAnySet_Check(ro)) {
                const auto lsz = static_cast<std::size_t>(PySet_Size(lo));
                const auto rsz = static_cast<std::size_t>(PySet_Size(ro));
                if (rsz > max_seq_len || lsz > max_seq_len) {
                    throw SandboxAbort("resource_limit", "set size exceeds sandbox limit");
                }
                if (lsz + rsz > max_seq_len) {
                    auto it = pybind11::reinterpret_steal<pybind11::object>(PyObject_GetIter(ro));
                    if (!it) {
                        throw pybind11::error_already_set();
                    }
                    std::size_t new_items = 0;
                    while (PyObject* item_raw = PyIter_Next(it.ptr())) {
                        auto item = pybind11::reinterpret_steal<pybind11::object>(item_raw);
                        const int present = PySet_Contains(lo, item.ptr());
                        if (present < 0) {
                            throw pybind11::error_already_set();
                        }
                        if (present == 0 && lsz + ++new_items > max_seq_len) {
                            throw SandboxAbort("resource_limit", "set size exceeds sandbox limit");
                        }
                    }
                    if (PyErr_Occurred()) {
                        throw pybind11::error_already_set();
                    }
                }
            }
        }
        return;
    }
    if (op == 22 || op == 34) {
        if (left.tag == Value::Tag::PYOBJ && right.tag == Value::Tag::PYOBJ
            && PyAnySet_Check(left.data.obj) && PyAnySet_Check(right.data.obj)) {
            PyObject* lo = left.data.obj;
            PyObject* ro = right.data.obj;
            const auto lsz = static_cast<std::size_t>(PySet_Size(lo));
            const auto rsz = static_cast<std::size_t>(PySet_Size(ro));
            if (rsz > max_seq_len || lsz > max_seq_len) {
                throw SandboxAbort("resource_limit", "set size exceeds sandbox limit");
            }
            if (lsz + rsz > max_seq_len) {
                auto it = pybind11::reinterpret_steal<pybind11::object>(PyObject_GetIter(ro));
                if (!it) {
                    throw pybind11::error_already_set();
                }
                std::size_t added = 0;
                std::size_t removed = 0;
                while (PyObject* item_raw = PyIter_Next(it.ptr())) {
                    auto item = pybind11::reinterpret_steal<pybind11::object>(item_raw);
                    const int present = PySet_Contains(lo, item.ptr());
                    if (present < 0) {
                        throw pybind11::error_already_set();
                    }
                    if (present == 0) {
                        ++added;
                    } else {
                        ++removed;
                    }
                }
                if (PyErr_Occurred()) {
                    throw pybind11::error_already_set();
                }
                if (lsz - removed + added > max_seq_len) {
                    throw SandboxAbort("resource_limit", "set size exceeds sandbox limit");
                }
            }
        }
        return;
    }
    if (op == 18 || op == 30) {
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

void check_sandbox_list_iadd(
    const Value& left,
    Value& right,
    std::size_t max_seq_len
) {
    if (left.tag != Value::Tag::PYOBJ || !PyList_Check(left.data.obj)
        || right.tag != Value::Tag::PYOBJ) {
        return;
    }
    Py_ssize_t left_len = 0;
    if (!try_sized_len(left.data.obj, left_len, "sequence concatenation")) {
        return;
    }
    const auto uleft = static_cast<std::size_t>(left_len);
    if (uleft > max_seq_len) {
        throw SandboxAbort("resource_limit", "sequence concatenation exceeds sandbox limit");
    }
    const std::size_t budget = max_seq_len - uleft;
    auto checked = check_and_materialize_iterable(
        right.to_python(),
        budget,
        "sequence concatenation"
    );
    if (checked.ptr() != right.data.obj) {
        right = Value::from_python(checked);
    }
}

pybind11::object check_sandbox_method_call(
    const std::string& method_name,
    const pybind11::object& receiver,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits,
    const pybind11::object& format_validator,
    bool allow_type_unwrap
) {
    PyObject* recv = receiver.ptr();
    if (method_name == "format" || method_name == "format_map") {
        if (!PyUnicode_Check(recv)) {
            throw SandboxAbort("unsafe_operation", "unbound format call is disallowed in sandbox");
        }
        if (format_validator && !format_validator.is_none()) {
            pybind11::list pos_list(positional.size());
            for (std::size_t idx = 0; idx < positional.size(); ++idx) {
                pos_list[idx] = positional[idx];
            }
            const pybind11::object kw_obj = (keywords != nullptr)
                ? pybind11::object(*keywords)
                : pybind11::dict();
            const bool is_map = (method_name == "format_map");
            if (PyObject_HasAttrString(format_validator.ptr(), "_accepts_call_args") == 1) {
                format_validator(
                    receiver,
                    pybind11::arg("args") = pos_list,
                    pybind11::arg("kwargs") = kw_obj,
                    pybind11::arg("is_map") = is_map
                );
            } else {
                format_validator(receiver);
                const auto eq_mod = pybind11::module_::import("spacelang.equivalence");
                eq_mod.attr("validate_format_string")(
                    receiver,
                    max_seq_len,
                    pybind11::arg("args") = pos_list,
                    pybind11::arg("kwargs") = kw_obj,
                    pybind11::arg("is_map") = is_map,
                    pybind11::arg("max_int_bits") = max_int_bits
                );
            }
            return pybind11::object();
        }
        throw SandboxAbort("unsafe_operation", "format method requires validator in sandbox");
    }

    const auto lookup_kw = [&](const char* kw_name) -> PyObject* {
        if (keywords == nullptr) {
            return nullptr;
        }
        return PyDict_GetItemString(keywords->ptr(), kw_name);
    };

    if (method_name == "fromkeys"
        && (recv == reinterpret_cast<PyObject*>(&PyDict_Type)
            || PyDict_Check(recv)
            || (PyType_Check(recv)
                && PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(recv), &PyDict_Type)))) {
        if (!positional.empty()) {
            positional[0] = check_and_materialize_iterable(
                positional[0],
                max_seq_len,
                "dict.fromkeys input"
            );
            if (is_container_pyobj(positional[0].ptr())) {
                std::size_t hash_remaining = max_seq_len + 16;
                std::unordered_map<PyObject*, std::size_t> hash_seen;
                check_sandbox_iterable_hashable_keys(
                    positional[0].ptr(),
                    int_bit_length_fn,
                    hash_remaining,
                    hash_seen,
                    max_seq_len,
                    max_int_bits,
                    false
                );
            }
        }
        return pybind11::object();
    }

    if (method_name == "from_bytes"
        && (recv == reinterpret_cast<PyObject*>(&PyLong_Type)
            || PyLong_Check(recv)
            || (PyType_Check(recv)
                && PyType_IsSubtype(reinterpret_cast<PyTypeObject*>(recv), &PyLong_Type)))) {
        pybind11::object kw_override;
        pybind11::object owned_bytes;
        PyObject* bytes_obj = nullptr;
        bool from_pos = false;
        if (!positional.empty()) {
            bytes_obj = positional[0].ptr();
            from_pos = true;
        } else {
            bytes_obj = lookup_kw("bytes");
        }
        if (bytes_obj != nullptr) {
            const std::size_t max_bytes = static_cast<std::size_t>((max_int_bits + 7ULL) / 8ULL);
            const char* raw_data = nullptr;
            Py_ssize_t raw_len = -1;
            if (PyBytes_Check(bytes_obj)) {
                if (PyBytes_AsStringAndSize(bytes_obj, const_cast<char**>(&raw_data), &raw_len) < 0) {
                    PyErr_Clear();
                    raw_len = -1;
                }
            } else if (PyByteArray_Check(bytes_obj)) {
                raw_data = PyByteArray_AS_STRING(bytes_obj);
                raw_len = PyByteArray_GET_SIZE(bytes_obj);
            } else if (from_pos) {
                positional[0] = check_and_materialize_iterable(
                    positional[0],
                    max_seq_len,
                    "int.from_bytes input"
                );
                bytes_obj = positional[0].ptr();
            } else {
                owned_bytes = check_and_materialize_iterable(
                    pybind11::reinterpret_borrow<pybind11::object>(bytes_obj),
                    max_seq_len,
                    "int.from_bytes input"
                );
                if (keywords != nullptr) {
                    PyObject* copy_raw = PyDict_Copy(keywords->ptr());
                    if (copy_raw == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    kw_override = pybind11::reinterpret_steal<pybind11::object>(copy_raw);
                    if (PyDict_SetItemString(kw_override.ptr(), "bytes", owned_bytes.ptr()) < 0) {
                        throw pybind11::error_already_set();
                    }
                }
                bytes_obj = owned_bytes.ptr();
            }
            if (raw_data != nullptr && raw_len >= 0) {
                const auto ulen = static_cast<std::size_t>(raw_len);
                if (ulen > max_seq_len) {
                    throw SandboxAbort("resource_limit", "int.from_bytes input exceeds sandbox limit");
                }
                if (ulen > max_bytes) {
                    bool is_little = false;
                    PyObject* order_obj = positional.size() >= 2 ? positional[1].ptr() : lookup_kw("byteorder");
                    if (order_obj != nullptr && PyUnicode_Check(order_obj)) {
                        is_little = (PyUnicode_CompareWithASCIIString(order_obj, "little") == 0);
                    }
                    bool is_signed = false;
                    PyObject* signed_obj = lookup_kw("signed");
                    if (signed_obj != nullptr) {
                        const int truth = PyObject_IsTrue(signed_obj);
                        if (truth < 0) {
                            PyErr_Clear();
                        } else {
                            is_signed = (truth != 0);
                        }
                    }
                    const auto uptr = reinterpret_cast<const unsigned char*>(raw_data);
                    unsigned char pad = 0x00;
                    if (is_signed && ulen > 0) {
                        const unsigned char msb = is_little ? uptr[ulen - 1] : uptr[0];
                        pad = (msb & 0x80U) ? 0xFF : 0x00;
                    }
                    std::size_t effective = ulen;
                    if (is_little) {
                        while (effective > 0 && uptr[effective - 1] == pad) {
                            --effective;
                        }
                    } else {
                        std::size_t start = 0;
                        while (start < ulen && uptr[start] == pad) {
                            ++start;
                        }
                        effective = ulen - start;
                    }
                    if (effective > max_bytes) {
                        throw SandboxAbort("resource_limit", "int.from_bytes result exceeds sandbox limit");
                    }
                }
            } else {
                Py_ssize_t sz = 0;
                if (try_sized_len(bytes_obj, sz, "int.from_bytes input")
                    && static_cast<std::size_t>(sz) > max_bytes) {
                    throw SandboxAbort("resource_limit", "int.from_bytes result exceeds sandbox limit");
                }
            }
        }
        return kw_override;
    }

    if (allow_type_unwrap && PyType_Check(recv) && !positional.empty()) {
        std::vector<pybind11::object> shifted(positional.begin() + 1, positional.end());
        pybind11::object kw_override = check_sandbox_method_call(
            method_name,
            positional[0],
            shifted,
            keywords,
            int_bit_length_fn,
            max_seq_len,
            max_int_bits,
            format_validator,
            false
        );
        for (std::size_t idx = 0; idx < shifted.size(); ++idx) {
            positional[idx + 1] = std::move(shifted[idx]);
        }
        return kw_override;
    }

    if ((method_name == "count" || method_name == "index" || method_name == "remove" || method_name == "sort")
        && (PyList_Check(recv) || PyTuple_Check(recv))) {
        check_sandbox_container_graph(
            recv,
            int_bit_length_fn,
            max_seq_len,
            max_int_bits,
            "sequence operation",
            false
        );
        if (!positional.empty() && method_name != "sort") {
            check_sandbox_container_graph(
                positional[0].ptr(),
                int_bit_length_fn,
                max_seq_len,
                max_int_bits,
                "sequence operation",
                false
            );
        }
        return pybind11::object();
    }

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
        return pybind11::object();
    }
    if ((method_name == "zfill" || method_name == "ljust" || method_name == "rjust" || method_name == "center")
        && (PyUnicode_Check(recv) || PyBytes_Check(recv) || PyByteArray_Check(recv))) {
        check_width_arg("width", "padding width");
        return pybind11::object();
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
        return pybind11::object();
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
            return pybind11::object();
        }
        bool has_limit = false;
        std::uint64_t limit = 0;
        PyObject* count_obj = positional.size() >= 3 ? positional[2].ptr() : lookup_kw("count");
        if (count_obj != nullptr) {
            if (!PyLong_Check(count_obj)) {
                return pybind11::object();
            }
            int overflow = 0;
            const long long raw = PyLong_AsLongLongAndOverflow(count_obj, &overflow);
            if (PyErr_Occurred()) {
                PyErr_Clear();
                return pybind11::object();
            }
            if (overflow == 0 && raw == 0) {
                return pybind11::object();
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
            return pybind11::object();
        }
        if (new_len_signed <= old_len_signed) {
            return pybind11::object();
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
            return pybind11::object();
        }
        std::uint64_t upper_reps = recv_len / old_len;
        if (has_limit && limit < upper_reps) {
            upper_reps = limit;
        }
        if (!exceeds(upper_reps)) {
            return pybind11::object();
        }
        PyObject* count_res = PyObject_CallMethod(recv, "count", "O", old_obj);
        if (count_res == nullptr) {
            PyErr_Clear();
            return pybind11::object();
        }
        const long long actual_signed = PyLong_AsLongLong(count_res);
        Py_DECREF(count_res);
        if (PyErr_Occurred() || actual_signed < 0) {
            PyErr_Clear();
            return pybind11::object();
        }
        std::uint64_t reps = static_cast<std::uint64_t>(actual_signed);
        if (has_limit && limit < reps) {
            reps = limit;
        }
        if (exceeds(reps)) {
            throw SandboxAbort("resource_limit", "replace result exceeds sandbox limit");
        }
        return pybind11::object();
    }
    if (method_name == "join"
        && (PyUnicode_Check(recv) || PyBytes_Check(recv) || PyByteArray_Check(recv))
        && !positional.empty()) {
        const Py_ssize_t sep_len = PyObject_Size(recv);
        if (sep_len < 0) {
            PyErr_Clear();
            return pybind11::object();
        }
        positional[0] = check_and_materialize_join(
            positional[0],
            static_cast<std::size_t>(sep_len),
            max_seq_len
        );
        return pybind11::object();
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
        return pybind11::object();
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
            const bool is_set = PyAnySet_Check(recv) != 0;
            std::size_t hash_remaining = max_seq_len + 16;
            std::unordered_map<PyObject*, std::size_t> hash_seen;
            for (auto& arg : positional) {
                const std::size_t remaining = total >= max_seq_len ? 0 : (max_seq_len - total);
                arg = check_and_materialize_iterable(arg, remaining, "container growth", is_dict);
                if (is_set && is_container_pyobj(arg.ptr())) {
                    check_sandbox_iterable_hashable_keys(
                        arg.ptr(),
                        int_bit_length_fn,
                        hash_remaining,
                        hash_seen,
                        max_seq_len,
                        max_int_bits,
                        false
                    );
                } else if (is_dict && is_container_pyobj(arg.ptr())) {
                    check_sandbox_iterable_hashable_keys(
                        arg.ptr(),
                        int_bit_length_fn,
                        hash_remaining,
                        hash_seen,
                        max_seq_len,
                        max_int_bits,
                        true
                    );
                }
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
        return pybind11::object();
    }
    if ((method_name == "intersection" || method_name == "intersection_update"
         || method_name == "difference" || method_name == "difference_update"
         || method_name == "issubset" || method_name == "issuperset"
         || method_name == "isdisjoint")
        && PyAnySet_Check(recv)) {
        std::size_t hash_remaining = max_seq_len + 16;
        std::unordered_map<PyObject*, std::size_t> hash_seen;
        for (auto& arg : positional) {
            arg = check_and_materialize_iterable(arg, max_seq_len, "set operation", false);
            if (is_container_pyobj(arg.ptr())) {
                check_sandbox_iterable_hashable_keys(
                    arg.ptr(),
                    int_bit_length_fn,
                    hash_remaining,
                    hash_seen,
                    max_seq_len,
                    max_int_bits,
                    false
                );
            }
        }
        return pybind11::object();
    }
    if (method_name == "resize" && is_std_typed_container_pyobj(recv)) {
        PyObject* len_obj = nullptr;
        if (!positional.empty()) {
            len_obj = positional[0].ptr();
        } else if (keywords != nullptr) {
            len_obj = PyDict_GetItemString(keywords->ptr(), "new_len");
        }
        if (len_obj != nullptr) {
            pybind11::object indexed_hold;
            PyObject* check_obj = len_obj;
            if (!PyLong_Check(check_obj) && PyIndex_Check(check_obj)) {
                PyObject* idx = PyNumber_Index(check_obj);
                if (idx != nullptr) {
                    indexed_hold = pybind11::reinterpret_steal<pybind11::object>(idx);
                    check_obj = indexed_hold.ptr();
                } else {
                    PyErr_Clear();
                }
            }
            std::uint64_t new_len = 0;
            bool overflowed = false;
            if (extract_pyobj_positive_int(check_obj, new_len, overflowed)
                && (overflowed || new_len > max_seq_len)) {
                throw SandboxAbort("resource_limit", "resize exceeds sandbox limit");
            }
        }
        return pybind11::object();
    }
    if (method_name == "extend" && is_std_typed_container_pyobj(recv)) {
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else {
            std::size_t total = static_cast<std::size_t>(recv_len);
            for (auto& arg : positional) {
                const std::size_t remaining = total >= max_seq_len ? 0 : (max_seq_len - total);
                arg = check_and_materialize_iterable(arg, remaining, "container growth", false);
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
            if (positional.empty() && keywords != nullptr) {
                PyObject* kw_it = PyDict_GetItemString(keywords->ptr(), "iterable");
                if (kw_it != nullptr) {
                    const std::size_t remaining = total >= max_seq_len ? 0 : (max_seq_len - total);
                    auto checked = check_and_materialize_iterable(
                        pybind11::reinterpret_borrow<pybind11::object>(kw_it),
                        remaining,
                        "container growth",
                        false
                    );
                    Py_ssize_t other_len = 0;
                    if (try_sized_len(checked.ptr(), other_len, "container growth")) {
                        const std::size_t uother = static_cast<std::size_t>(other_len);
                        if (uother > max_seq_len || total > max_seq_len - uother) {
                            throw SandboxAbort("resource_limit", "container growth exceeds sandbox limit");
                        }
                    }
                    if (checked.ptr() != kw_it) {
                        PyObject* copy_raw = PyDict_Copy(keywords->ptr());
                        if (copy_raw == nullptr) {
                            throw pybind11::error_already_set();
                        }
                        auto kw_copy = pybind11::reinterpret_steal<pybind11::object>(copy_raw);
                        if (PyDict_SetItemString(kw_copy.ptr(), "iterable", checked.ptr()) < 0) {
                            throw pybind11::error_already_set();
                        }
                        return kw_copy;
                    }
                }
            }
        }
        return pybind11::object();
    }
    if ((method_name == "append" || method_name == "insert")
        && (PyList_Check(recv) || PyByteArray_Check(recv) || is_std_typed_container_pyobj(recv))) {
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else if (static_cast<std::size_t>(recv_len) >= max_seq_len) {
            throw SandboxAbort("resource_limit", "container length exceeds sandbox limit");
        }
        return pybind11::object();
    }
    if ((method_name == "add" || method_name == "discard" || method_name == "remove") && PyAnySet_Check(recv)) {
        if (!positional.empty()) {
            check_sandbox_hashable_key(positional[0].ptr(), int_bit_length_fn, max_seq_len, max_int_bits);
        }
        if (method_name == "add") {
            const Py_ssize_t recv_len = PyObject_Size(recv);
            if (recv_len < 0) {
                PyErr_Clear();
            } else if (static_cast<std::size_t>(recv_len) >= max_seq_len) {
                throw SandboxAbort("resource_limit", "set length exceeds sandbox limit");
            }
        }
        return pybind11::object();
    }
    if ((method_name == "get" || method_name == "pop" || method_name == "setdefault") && PyDict_Check(recv)) {
        if (!positional.empty()) {
            check_sandbox_hashable_key(positional[0].ptr(), int_bit_length_fn, max_seq_len, max_int_bits);
        }
        if (method_name == "setdefault") {
            const Py_ssize_t recv_len = PyObject_Size(recv);
            if (recv_len >= 0 && static_cast<std::size_t>(recv_len) >= max_seq_len) {
                throw SandboxAbort("resource_limit", "dict length exceeds sandbox limit");
            }
        }
    }
    return pybind11::object();
}

pybind11::object check_sandbox_type_constructor_call(
    PyObject* ctor_ptr,
    std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    const bool has_kw = (keywords != nullptr && !keywords->empty());
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyType_Type)) {
        if (positional.size() != 1 || has_kw) {
            throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
        }
        return pybind11::object();
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyBaseObject_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PySuper_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyClassMethod_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyStaticMethod_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyProperty_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyMemoryView_Type)) {
        throw SandboxAbort("unsafe_operation", "constructor is disallowed in sandbox");
    }
    if (PyType_Check(ctor_ptr)
        && is_std_typed_container_type(reinterpret_cast<PyTypeObject*>(ctor_ptr), true)) {
        PyObject* src_obj = nullptr;
        bool from_pos = false;
        if (!positional.empty()) {
            src_obj = positional[0].ptr();
            from_pos = true;
        } else if (keywords != nullptr) {
            src_obj = PyDict_GetItemString(keywords->ptr(), "init");
        }
        if (src_obj != nullptr && src_obj != Py_None) {
            if (PyIndex_Check(src_obj) && !PyBool_Check(src_obj)) {
                pybind11::object indexed_hold;
                PyObject* check_obj = src_obj;
                if (!PyLong_Check(check_obj)) {
                    PyObject* idx = PyNumber_Index(check_obj);
                    if (idx != nullptr) {
                        indexed_hold = pybind11::reinterpret_steal<pybind11::object>(idx);
                        check_obj = indexed_hold.ptr();
                    } else {
                        PyErr_Clear();
                    }
                }
                std::uint64_t pos_val = 0;
                bool overflowed = false;
                if (extract_pyobj_positive_int(check_obj, pos_val, overflowed)
                    && (overflowed || pos_val > max_seq_len)) {
                    throw SandboxAbort("resource_limit", "typed array allocation exceeds sandbox limit");
                }
            } else if (from_pos) {
                positional[0] = check_and_materialize_iterable(positional[0], max_seq_len, "typed array allocation");
            } else {
                auto checked = check_and_materialize_iterable(
                    pybind11::reinterpret_borrow<pybind11::object>(src_obj),
                    max_seq_len,
                    "typed array allocation"
                );
                if (checked.ptr() != src_obj) {
                    PyObject* copy_raw = PyDict_Copy(keywords->ptr());
                    if (copy_raw == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    auto kw_copy = pybind11::reinterpret_steal<pybind11::object>(copy_raw);
                    if (PyDict_SetItemString(kw_copy.ptr(), "init", checked.ptr()) < 0) {
                        throw pybind11::error_already_set();
                    }
                    return kw_copy;
                }
            }
        }
        return pybind11::object();
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyBytes_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyByteArray_Type)) {
        PyObject* src_obj = nullptr;
        bool from_pos = false;
        if (!positional.empty()) {
            src_obj = positional[0].ptr();
            from_pos = true;
        } else if (keywords != nullptr) {
            src_obj = PyDict_GetItemString(keywords->ptr(), "source");
        }
        if (src_obj != nullptr) {
            if (PyLong_Check(src_obj) && !PyBool_Check(src_obj)) {
                std::uint64_t pos_val = 0;
                bool overflowed = false;
                if (extract_pyobj_positive_int(src_obj, pos_val, overflowed) && (overflowed || pos_val > max_seq_len)) {
                    throw SandboxAbort("resource_limit", "bytes allocation exceeds sandbox limit");
                }
            } else if (from_pos) {
                positional[0] = check_and_materialize_iterable(positional[0], max_seq_len, "bytes allocation");
            } else {
                auto checked = check_and_materialize_iterable(
                    pybind11::reinterpret_borrow<pybind11::object>(src_obj),
                    max_seq_len,
                    "bytes allocation"
                );
                if (checked.ptr() != src_obj) {
                    PyObject* copy_raw = PyDict_Copy(keywords->ptr());
                    if (copy_raw == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    auto kw_copy = pybind11::reinterpret_steal<pybind11::object>(copy_raw);
                    if (PyDict_SetItemString(kw_copy.ptr(), "source", checked.ptr()) < 0) {
                        throw pybind11::error_already_set();
                    }
                    return kw_copy;
                }
            }
        }
        return pybind11::object();
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyRange_Type)) {
        if (positional.size() >= 1 && positional.size() <= 3 && !has_kw) {
            for (std::size_t idx = 0; idx < positional.size(); ++idx) {
                PyObject* item = positional[idx].ptr();
                if (!PyLong_CheckExact(item)) {
                    PyObject* indexed = PyNumber_Index(item);
                    if (indexed == nullptr) {
                        PyErr_Clear();
                        return pybind11::object();
                    }
                    positional[idx] = pybind11::reinterpret_steal<pybind11::object>(indexed);
                }
            }
            pybind11::tuple args_tuple(positional.size());
            for (std::size_t idx = 0; idx < positional.size(); ++idx) {
                Py_INCREF(positional[idx].ptr());
                PyTuple_SET_ITEM(args_tuple.ptr(), static_cast<Py_ssize_t>(idx), positional[idx].ptr());
            }
            PyObject* probe = PyObject_Call(ctor_ptr, args_tuple.ptr(), nullptr);
            if (probe == nullptr) {
                PyErr_Clear();
                return pybind11::object();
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
        return pybind11::object();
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
                if (slen < 0) {
                    PyErr_Clear();
                } else {
                    const std::size_t hard_cap = static_cast<std::size_t>(max_int_bits) + 64;
                    if (static_cast<std::size_t>(slen) > hard_cap) {
                        throw SandboxAbort("resource_limit", "integer literal exceeds sandbox limit");
                    }
                    const long long eff_base = infer_int_str_base(first, base);
                    std::size_t max_digits = static_cast<std::size_t>(max_int_bits) + 16;
                    if (eff_base >= 3 && eff_base <= 36) {
                        const double bits_per_digit = std::log2(static_cast<double>(eff_base));
                        const auto needed = static_cast<std::size_t>(
                            std::ceil(static_cast<double>(max_int_bits) / bits_per_digit)
                        );
                        max_digits = std::max<std::size_t>(64, needed + 16);
                    }
                    if (static_cast<std::size_t>(slen) > max_digits) {
                        throw SandboxAbort("resource_limit", "integer literal exceeds sandbox limit");
                    }
                }
            }
        }
        return pybind11::object();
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
            if ((ctor_ptr == reinterpret_cast<PyObject*>(&PySet_Type)
                 || ctor_ptr == reinterpret_cast<PyObject*>(&PyFrozenSet_Type))
                && is_container_pyobj(positional[0].ptr())) {
                std::size_t hash_remaining = max_seq_len + 16;
                std::unordered_map<PyObject*, std::size_t> hash_seen;
                check_sandbox_iterable_hashable_keys(
                    positional[0].ptr(),
                    int_bit_length_fn,
                    hash_remaining,
                    hash_seen,
                    max_seq_len,
                    max_int_bits,
                    false
                );
            } else if (is_dict && is_container_pyobj(positional[0].ptr())) {
                std::size_t hash_remaining = max_seq_len + 16;
                std::unordered_map<PyObject*, std::size_t> hash_seen;
                check_sandbox_iterable_hashable_keys(
                    positional[0].ptr(),
                    int_bit_length_fn,
                    hash_remaining,
                    hash_seen,
                    max_seq_len,
                    max_int_bits,
                    true
                );
            }
        }
        return pybind11::object();
    }
    if (ctor_ptr == reinterpret_cast<PyObject*>(&PyUnicode_Type)) {
        PyObject* target_obj = nullptr;
        if (!positional.empty()) {
            target_obj = positional[0].ptr();
        } else if (keywords != nullptr) {
            target_obj = PyDict_GetItemString(keywords->ptr(), "object");
        }
        if (target_obj != nullptr) {
            check_sandbox_container_graph(
                target_obj,
                int_bit_length_fn,
                max_seq_len,
                max_int_bits,
                "str conversion",
                true
            );
        }
    }
    return pybind11::object();
}

pybind11::object check_sandbox_store_index(
    const pybind11::object& target,
    const pybind11::object& key,
    const pybind11::object& value,
    PyObject* int_bit_length_fn,
    std::size_t max_seq_len,
    std::uint64_t max_int_bits
) {
    PyObject* target_ptr = target.ptr();
    if (PyDict_Check(target_ptr)) {
        check_sandbox_hashable_key(key.ptr(), int_bit_length_fn, max_seq_len, max_int_bits);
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
