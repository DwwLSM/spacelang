#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <stdexcept>
#include <utility>

#include <Python.h>

namespace spacelang {

namespace {

enum Opcode : std::uint8_t {
    NOP = 0,
    CALL = 1,
    CALL_KW = 2,
    CALL_OBJ = 3,
    IMPORT = 4,
    OP = 5,
    STACK = 6,
    PUSH_INT = 7,
    PUSH_STR = 8,
    LOAD_GLOBAL = 9,
    STORE_GLOBAL = 10,
    GET_ATTR = 11,
    CALL_METHOD = 12,
    INDEX = 13,
    BUILD_LIST = 14,
    BUILD_TUPLE = 15,
    CONCAT = 16,
    DEF = 17,
    RET = 18,
    LOAD_ARG = 19,
    LOAD_LOCAL = 20,
    STORE_LOCAL = 21,
    JMP = 22,
    JZ = 23,
    JNZ = 24,
    RAISE = 25,
    TRY = 26,
    END_TRY = 27,
    SETUP_WITH = 28,
    HALT = 29,
    GET_ITER = 30,
    FOR_ITER = 31,
    STORE_ATTR = 32,
    STORE_INDEX = 33,
    UNPACK_SEQUENCE = 34,
    PUSH_NONE = 35,
    MAKE_CLOSURE = 36,
    CELLIFY = 37,
    LOAD_CELL_REF = 38,
    LOAD_DEREF = 39,
    CALL_OBJ_KW = 40,
    MAKE_CLOSURE_SIG = 41,
    MAKE_CLOSURE_KWONLY = 42,
    MAKE_CLOSURE_ARGS = 43,
    BUILD_DICT = 44,
    CALL_OBJ_EX = 45,
    CALL_BUILTIN_EX = 46,
    LIST_EXTEND = 47,
    DICT_MERGE = 48,
    MAKE_CLOSURE_POSONLY = 49,
    DICT_UPDATE = 50,
    BUILD_SET = 51,
    BUILD_SLICE = 52,
};

bool checked_add(std::int64_t left, std::int64_t right, std::int64_t& result) {
    if ((right > 0 && left > std::numeric_limits<std::int64_t>::max() - right)
        || (right < 0 && left < std::numeric_limits<std::int64_t>::min() - right)) {
        return false;
    }
    result = left + right;
    return true;
}

bool checked_subtract(std::int64_t left, std::int64_t right, std::int64_t& result) {
    if ((right < 0 && left > std::numeric_limits<std::int64_t>::max() + right)
        || (right > 0 && left < std::numeric_limits<std::int64_t>::min() + right)) {
        return false;
    }
    result = left - right;
    return true;
}

bool checked_multiply(std::int64_t left, std::int64_t right, std::int64_t& result) {
    constexpr auto minimum = std::numeric_limits<std::int64_t>::min();
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    if (left == 0 || right == 0) {
        result = 0;
        return true;
    }
    if ((left == -1 && right == minimum) || (right == -1 && left == minimum)) {
        return false;
    }
    if (left > 0) {
        if ((right > 0 && left > maximum / right) || (right < 0 && right < minimum / left)) {
            return false;
        }
    } else if ((right > 0 && left < minimum / right)
        || (right < 0 && right < maximum / left)) {
        return false;
    }
    result = left * right;
    return true;
}

bool try_numeric_binary_fast(std::int64_t op, const Value& left, const Value& right, Value& result) {
    if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
        std::int64_t integer_result = 0;
        switch (op) {
            case 1:
                if (checked_add(left.data.i, right.data.i, integer_result)) {
                    result = Value(integer_result);
                    return true;
                }
                break;
            case 2:
                if (checked_subtract(left.data.i, right.data.i, integer_result)) {
                    result = Value(integer_result);
                    return true;
                }
                break;
            case 3:
                if (checked_multiply(left.data.i, right.data.i, integer_result)) {
                    result = Value(integer_result);
                    return true;
                }
                break;
            case 6:
                result = Value(left.data.i == right.data.i);
                return true;
            case 7:
                result = Value(left.data.i < right.data.i);
                return true;
            case 8:
                result = Value(left.data.i > right.data.i);
                return true;
            case 9:
                result = Value(left.data.i != right.data.i);
                return true;
            case 10:
                result = Value(left.data.i <= right.data.i);
                return true;
            case 11:
                result = Value(left.data.i >= right.data.i);
                return true;
            default:
                break;
        }
    }
    return false;
}

Value numeric_binary(std::int64_t op, const Value& left, const Value& right) {
    if (op == 14 || op == 15) {
        bool identical = left.tag == right.tag;
        if (identical) {
            switch (left.tag) {
                case Value::Tag::INT:
                    identical = left.data.i == right.data.i;
                    break;
                case Value::Tag::FLOAT:
                    identical = left.data.f == right.data.f;
                    break;
                case Value::Tag::BOOL:
                    identical = left.data.b == right.data.b;
                    break;
                case Value::Tag::NONE:
                    break;
                case Value::Tag::PYOBJ:
                    identical = left.data.obj == right.data.obj;
                    if (!identical
                        && Py_TYPE(left.data.obj) == Py_TYPE(right.data.obj)
                        && (PyLong_CheckExact(left.data.obj) || PyFloat_CheckExact(left.data.obj))) {
                        const int equal = PyObject_RichCompareBool(left.data.obj, right.data.obj, Py_EQ);
                        if (equal < 0) {
                            throw pybind11::error_already_set();
                        }
                        identical = equal != 0;
                    }
                    break;
            }
        }
        return Value(op == 14 ? identical : !identical);
    }

    Value fast_result;
    if (try_numeric_binary_fast(op, left, right, fast_result)) {
        return fast_result;
    }

    const auto left_object = left.to_python();
    const auto right_object = right.to_python();
    PyObject* result = nullptr;
    switch (op) {
        case 1:
            result = PyNumber_Add(left_object.ptr(), right_object.ptr());
            break;
        case 2:
            result = PyNumber_Subtract(left_object.ptr(), right_object.ptr());
            break;
        case 3:
            result = PyNumber_Multiply(left_object.ptr(), right_object.ptr());
            break;
        case 4:
            result = PyNumber_TrueDivide(left_object.ptr(), right_object.ptr());
            break;
        case 5:
            result = PyNumber_Remainder(left_object.ptr(), right_object.ptr());
            break;
        case 16:
            result = PyNumber_FloorDivide(left_object.ptr(), right_object.ptr());
            break;
        case 17:
            result = PyNumber_Power(left_object.ptr(), right_object.ptr(), Py_None);
            break;
        case 6:
            result = PyObject_RichCompare(left_object.ptr(), right_object.ptr(), Py_EQ);
            break;
        case 7:
            result = PyObject_RichCompare(left_object.ptr(), right_object.ptr(), Py_LT);
            break;
        case 8:
            result = PyObject_RichCompare(left_object.ptr(), right_object.ptr(), Py_GT);
            break;
        case 9:
            result = PyObject_RichCompare(left_object.ptr(), right_object.ptr(), Py_NE);
            break;
        case 10:
            result = PyObject_RichCompare(left_object.ptr(), right_object.ptr(), Py_LE);
            break;
        case 11:
            result = PyObject_RichCompare(left_object.ptr(), right_object.ptr(), Py_GE);
            break;
        case 12:
        case 13: {
            const int contains = PySequence_Contains(right_object.ptr(), left_object.ptr());
            if (contains < 0) {
                throw pybind11::error_already_set();
            }
            result = PyBool_FromLong(op == 12 ? contains : !contains);
            break;
        }
        default:
            throw pybind11::value_error("unsupported native OP id");
    }
    if (result == nullptr) {
        throw pybind11::error_already_set();
    }
    pybind11::object owned_result = pybind11::reinterpret_steal<pybind11::object>(result);
    return Value::from_python(owned_result);
}

bool is_dunder_name(const std::string& attr_name) {
    return attr_name.size() >= 2 && attr_name[0] == '_' && attr_name[1] == '_';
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
    if (value.tag == Value::Tag::PYOBJ && PyLong_Check(value.data.obj)) {
        const long long raw = PyLong_AsLongLong(value.data.obj);
        if (PyErr_Occurred()) {
            PyErr_Clear();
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
    if (value.tag == Value::Tag::PYOBJ && PyLong_Check(value.data.obj)) {
        int overflow = 0;
        const long long raw = PyLong_AsLongLongAndOverflow(value.data.obj, &overflow);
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
        || PyList_Check(obj) || PyTuple_Check(obj) || PyDict_Check(obj) || PyAnySet_Check(obj)) {
        const Py_ssize_t size = PyObject_Size(obj);
        if (size < 0) {
            PyErr_Clear();
            return;
        }
        if (static_cast<std::size_t>(size) > max_seq_len) {
            throw SandboxAbort("resource_limit", "container length exceeds sandbox limit");
        }
    }
}

void check_sandbox_value_size(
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

void check_sandbox_percent_format(PyObject* fmt_obj, const Value& right, std::size_t max_seq_len) {
    const char* data = nullptr;
    Py_ssize_t len = 0;
    if (PyUnicode_Check(fmt_obj)) {
        data = PyUnicode_AsUTF8AndSize(fmt_obj, &len);
        if (data == nullptr) {
            PyErr_Clear();
            return;
        }
    } else if (PyBytes_Check(fmt_obj)) {
        if (PyBytes_AsStringAndSize(fmt_obj, const_cast<char**>(&data), &len) < 0) {
            PyErr_Clear();
            return;
        }
    } else {
        return;
    }

    const bool right_is_tuple = (right.tag == Value::Tag::PYOBJ && PyTuple_Check(right.data.obj));
    const Py_ssize_t tuple_len = right_is_tuple ? PyTuple_GET_SIZE(right.data.obj) : 1;

    const auto check_star_arg = [&](Py_ssize_t idx, const char* what) {
        if (idx >= tuple_len) {
            return;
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
    };

    Py_ssize_t i = 0;
    Py_ssize_t arg_idx = 0;
    while (i < len) {
        if (data[i] != '%') {
            ++i;
            continue;
        }
        if (i + 1 < len && data[i + 1] == '%') {
            i += 2;
            continue;
        }
        ++i;
        bool has_mapping = false;
        if (i < len && data[i] == '(') {
            has_mapping = true;
            ++i;
            int depth = 1;
            while (i < len && depth > 0) {
                if (data[i] == '(') {
                    ++depth;
                } else if (data[i] == ')') {
                    --depth;
                }
                ++i;
            }
        }
        while (i < len && (data[i] == '#' || data[i] == '0' || data[i] == '-' || data[i] == ' ' || data[i] == '+')) {
            ++i;
        }
        if (i < len && data[i] == '*') {
            ++i;
            check_star_arg(arg_idx, "width");
            ++arg_idx;
        } else {
            std::uint64_t width = 0;
            while (i < len && data[i] >= '0' && data[i] <= '9') {
                width = width * 10ULL + static_cast<std::uint64_t>(data[i] - '0');
                if (width > max_seq_len) {
                    throw SandboxAbort("resource_limit", "printf width exceeds sandbox limit");
                }
                ++i;
            }
        }
        if (i < len && data[i] == '.') {
            ++i;
            if (i < len && data[i] == '*') {
                ++i;
                check_star_arg(arg_idx, "precision");
                ++arg_idx;
            } else {
                std::uint64_t prec = 0;
                while (i < len && data[i] >= '0' && data[i] <= '9') {
                    prec = prec * 10ULL + static_cast<std::uint64_t>(data[i] - '0');
                    if (prec > max_seq_len) {
                        throw SandboxAbort("resource_limit", "printf precision exceeds sandbox limit");
                    }
                    ++i;
                }
            }
        }
        while (i < len && (data[i] == 'h' || data[i] == 'l' || data[i] == 'L')) {
            ++i;
        }
        if (i < len) {
            ++i;
            if (!has_mapping) {
                ++arg_idx;
            }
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
    }
}

void check_sandbox_method_call(
    const std::string& method_name,
    const pybind11::object& receiver,
    const std::vector<pybind11::object>& positional,
    const pybind11::dict& keywords,
    std::size_t max_seq_len,
    const pybind11::object& format_validator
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

    if (PyType_Check(recv) && !positional.empty()) {
        std::vector<pybind11::object> shifted(positional.begin() + 1, positional.end());
        check_sandbox_method_call(
            method_name,
            positional[0],
            shifted,
            keywords,
            max_seq_len,
            format_validator
        );
        return;
    }

    const auto check_width_arg = [&](const char* kw_name, const char* what) {
        PyObject* arg_obj = nullptr;
        if (!positional.empty()) {
            arg_obj = positional[0].ptr();
        } else if (keywords.contains(kw_name)) {
            arg_obj = keywords[kw_name].ptr();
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
        PyObject* arg_obj = nullptr;
        if (!positional.empty()) {
            arg_obj = positional[0].ptr();
        } else if (keywords.contains("tabsize")) {
            arg_obj = keywords["tabsize"].ptr();
        }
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
        PyObject* count_obj = nullptr;
        if (positional.size() >= 3) {
            count_obj = positional[2].ptr();
        } else if (keywords.contains("count")) {
            count_obj = keywords["count"].ptr();
        }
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
        PyObject* iterable = positional[0].ptr();
        const Py_ssize_t sep_len = PyObject_Size(recv);
        if (sep_len < 0) {
            PyErr_Clear();
            return;
        }
        if (PyUnicode_Check(iterable)) {
            const Py_ssize_t count = PyUnicode_GET_LENGTH(iterable);
            if (count > 0) {
                const std::size_t ucount = static_cast<std::size_t>(count);
                const std::size_t usep = static_cast<std::size_t>(sep_len);
                if (usep > 0 && ucount - 1 > max_seq_len / usep) {
                    throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                }
                const std::size_t total = ucount + (ucount - 1) * usep;
                if (total > max_seq_len) {
                    throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                }
            }
            return;
        }
        if (PyList_Check(iterable) || PyTuple_Check(iterable)
            || PyAnySet_Check(iterable) || PyDict_Check(iterable)) {
            const Py_ssize_t count = PyObject_Size(iterable);
            if (count < 0) {
                PyErr_Clear();
            } else if (count > 0) {
                const std::size_t ucount = static_cast<std::size_t>(count);
                const std::size_t usep = static_cast<std::size_t>(sep_len);
                if (usep > 0 && ucount - 1 > max_seq_len / usep) {
                    throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                }
                std::size_t total = (ucount - 1) * usep;
                if (total > max_seq_len) {
                    throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                }
                if (PyList_Check(iterable) || PyTuple_Check(iterable)) {
                    for (Py_ssize_t idx = 0; idx < count; ++idx) {
                        PyObject* item = PySequence_Fast_GET_ITEM(iterable, idx);
                        const Py_ssize_t item_len = PyObject_Size(item);
                        if (item_len < 0) {
                            PyErr_Clear();
                            continue;
                        }
                        total += static_cast<std::size_t>(item_len);
                        if (total > max_seq_len) {
                            throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                        }
                    }
                } else {
                    for (const auto& item : pybind11::reinterpret_borrow<pybind11::iterable>(iterable)) {
                        const Py_ssize_t item_len = PyObject_Size(item.ptr());
                        if (item_len < 0) {
                            PyErr_Clear();
                            continue;
                        }
                        total += static_cast<std::size_t>(item_len);
                        if (total > max_seq_len) {
                            throw SandboxAbort("resource_limit", "join result exceeds sandbox limit");
                        }
                    }
                }
            }
        }
        return;
    }
    if ((method_name == "extend" && (PyList_Check(recv) || PyByteArray_Check(recv)))
        || (method_name == "update" && (PyDict_Check(recv) || PyAnySet_Check(recv)))) {
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else if (!positional.empty()) {
            const Py_ssize_t other_len = PyObject_Size(positional[0].ptr());
            if (other_len < 0) {
                PyErr_Clear();
            } else if (static_cast<std::size_t>(recv_len) + static_cast<std::size_t>(other_len) > max_seq_len) {
                throw SandboxAbort("resource_limit", "container growth exceeds sandbox limit");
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
        const Py_ssize_t val_len = PyObject_Size(value.ptr());
        if (val_len >= 0) {
            if (step == 1) {
                const std::size_t base_len = static_cast<std::size_t>(target_len - slicelength);
                if (base_len + static_cast<std::size_t>(val_len) > max_seq_len) {
                    throw SandboxAbort("resource_limit", "slice assignment exceeds sandbox limit");
                }
            }
            return value;
        }
        PyErr_Clear();
        if (!PyList_Check(target_ptr)) {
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

struct StepsGuard {
    std::uint64_t& dst;
    const std::uint64_t& src;
    ~StepsGuard() { dst = src; }
};

}  // namespace

VM::VM(pybind11::object program) {
    const auto source = program.attr("instrs").cast<pybind11::sequence>();
    instrs_.reserve(source.size());
    for (const auto item : source) {
        Instr instr;
        const auto opcode = item.attr("op").cast<std::int64_t>();
        if (opcode < 0 || opcode >= 53) {
            throw pybind11::value_error("invalid native VM opcode");
        }
        instr.op = static_cast<std::uint8_t>(opcode);
        instr.line = item.attr("line").cast<std::int32_t>();
        const auto args = item.attr("args").cast<pybind11::sequence>();
        instr.args.reserve(static_cast<std::size_t>(args.size()));
        for (pybind11::ssize_t index = 0; index < args.size(); ++index) {
            instr.args.push_back(args[index].cast<std::int64_t>());
        }
        const std::size_t expected[] = {
            0, 2, 3, 1, 1, 1, 1, 1, 0, 1, 1, 1, 2, 1, 1, 1,
            1, 2, 0, 1, 1, 1, 1, 1, 1, 0, 2, 0, 0, 0, 0, 1,
            1, 0,             1, 0, 3, 1, 1,                         1, 2, 4, 6, 8, 1, 0, 1, 0, 0, 9, 0, 1, 0,
        };
        if (instr.op >= 53
            || (instr.op == PUSH_STR
                ? (instr.args.empty() || instr.args[0] < 0 || instr.args[0] > 1000
                    || instr.args.size() != static_cast<std::size_t>(instr.args[0]) + 1)
                : instr.args.size() != expected[instr.op])) {
            throw pybind11::value_error("invalid native VM instruction shape");
        }
        for (std::size_t index = 0; index < instr.args.size(); ++index) {
            if (!(instr.op == PUSH_INT && index == 0) && instr.args[index] < 0) {
                throw pybind11::value_error("native VM arguments must be non-negative");
            }
            if (instr.op == PUSH_STR && index > 0 && instr.args[index] > 65535) {
                throw pybind11::value_error("native VM string code point exceeds MAX_LINE");
            }
        }
        instrs_.push_back(instr);
    }

    const auto source_names = program.attr("names").cast<pybind11::dict>();
    for (const auto item : source_names) {
        names_[pybind11::cast<std::int64_t>(item.second)] = pybind11::cast<std::string>(item.first);
    }
    const auto source_funcs = program.attr("funcs").cast<pybind11::dict>();
    for (const auto item : source_funcs) {
        const auto bounds = item.second.cast<pybind11::sequence>();
        funcs_[pybind11::cast<std::int64_t>(item.first)] = {
            bounds[0].cast<std::int64_t>(),
            bounds[1].cast<std::int64_t>(),
        };
    }

    const auto source_tries = program.attr("try_table").cast<pybind11::sequence>();
    try_table_.reserve(static_cast<std::size_t>(source_tries.size()));
    for (const auto item : source_tries) {
        const auto entry = item.cast<pybind11::sequence>();
        if (entry.size() != 4) {
            throw pybind11::value_error("invalid try-table entry");
        }
        try_table_.emplace_back(
            entry[0].cast<std::int64_t>(),
            entry[1].cast<std::int64_t>(),
            entry[2].cast<std::int64_t>(),
            entry[3].cast<std::int64_t>()
        );
    }

    cache_python_objects();
}

void VM::cache_python_objects() {
    const auto vm_py = pybind11::module_::import("spacelang.vm_py");
    pybind11::object cell_type = vm_py.attr("Cell");
    cell_type_ = cell_type.release().ptr();
    pybind11::object closure_type = vm_py.attr("Closure");
    closure_type_ = closure_type.release().ptr();

    pybind11::module_ errors = pybind11::module_::import("spacelang.errors");
    pybind11::object space_error_type = errors.attr("SpaceError");
    space_error_type_ = space_error_type.release().ptr();
    pybind11::object runtime_error_type = errors.attr("RuntimeError");
    runtime_error_type_ = runtime_error_type.release().ptr();
    errors_module_ = errors.release().ptr();

    pybind11::module_ modules = pybind11::module_::import("spacelang.modules");
    pybind11::object do_import = modules.attr("do_import");
    do_import_ = do_import.release().ptr();

    pybind11::module_ builtins_module = pybind11::module_::import("builtins");
    pybind11::object bytes_type = builtins_module.attr("bytes");
    bytes_type_ = bytes_type.release().ptr();
    static const char* const builtin_names[] = {
        "print", "input", "len", "int", "float", "str", "bool", "abs",
        "range", "type", "open", "getattr", "setattr", "callable", "repr", "isinstance", "set",
    };
    builtins_.reserve(std::size(builtin_names));
    for (const char* builtin_name : builtin_names) {
        pybind11::object value = builtins_module.attr(builtin_name);
        builtins_.push_back(value.release().ptr());
    }

    name_objects_.reserve(names_.size());
    for (const auto& entry : names_) {
        PyObject* text = PyUnicode_InternFromString(entry.second.c_str());
        if (text == nullptr) {
            throw pybind11::error_already_set();
        }
        name_objects_[entry.first] = text;
    }
    cell_value_name_ = PyUnicode_InternFromString("value");
    cell_initialized_name_ = PyUnicode_InternFromString("initialized");
    bit_length_name_ = PyUnicode_InternFromString("bit_length");
    if (cell_value_name_ == nullptr || cell_initialized_name_ == nullptr || bit_length_name_ == nullptr) {
        throw pybind11::error_already_set();
    }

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
        PyObject* text = PyUnicode_InternFromString(closure_field_names[index]);
        if (text == nullptr) {
            throw pybind11::error_already_set();
        }
        closure_fields_[index] = text;
    }
}

VM::~VM() {
    for (PyObject* object : builtins_) {
        Py_XDECREF(object);
    }
    for (const auto& entry : extra_builtins_) {
        Py_XDECREF(entry.second);
    }
    for (const auto& entry : name_objects_) {
        Py_XDECREF(entry.second);
    }
    Py_XDECREF(cell_value_name_);
    Py_XDECREF(cell_initialized_name_);
    Py_XDECREF(bit_length_name_);
    for (PyObject* field : closure_fields_) {
        Py_XDECREF(field);
    }
    Py_XDECREF(cell_type_);
    Py_XDECREF(closure_type_);
    Py_XDECREF(bytes_type_);
    Py_XDECREF(do_import_);
    Py_XDECREF(errors_module_);
    Py_XDECREF(space_error_type_);
    Py_XDECREF(runtime_error_type_);
}

bool VM::is_cell(const Value& value) const {
    if (value.tag != Value::Tag::PYOBJ) {
        return false;
    }
    PyObject* object = value.data.obj;
    if (reinterpret_cast<PyObject*>(Py_TYPE(object)) == cell_type_) {
        return true;
    }
    const int result = PyObject_IsInstance(object, cell_type_);
    if (result < 0) {
        throw pybind11::error_already_set();
    }
    return result != 0;
}

Value VM::pop(const char* name) {
    if (stack_.empty()) {
        raise_space_error("StackUnderflow", std::string("stack underflow while popping ") + name);
    }
    Value result = std::move(stack_.back());
    stack_.pop_back();
    return result;
}

const std::string& VM::name(std::int64_t name_id) const {
    const auto found = names_.find(name_id);
    if (found == names_.end()) {
        raise_space_error("UndefinedName", "unknown name id " + std::to_string(name_id));
    }
    return found->second;
}

PyObject* VM::name_object(std::int64_t name_id) const {
    const auto found = name_objects_.find(name_id);
    if (found == name_objects_.end()) {
        raise_space_error("UndefinedName", "unknown name id " + std::to_string(name_id));
    }
    return found->second;
}

VM::Frame VM::make_frame(std::int64_t func_id, std::int64_t return_ip, std::size_t local_count,
                         pybind11::object cells) {
    Frame frame;
    frame.func_id = func_id;
    frame.return_ip = return_ip;
    if (!locals_pool_.empty()) {
        frame.locals = std::move(locals_pool_.back());
        locals_pool_.pop_back();
        frame.locals.clear();
    }
    if (!initialized_pool_.empty()) {
        frame.initialized = std::move(initialized_pool_.back());
        initialized_pool_.pop_back();
        frame.initialized.clear();
    }
    frame.locals.resize(local_count);
    frame.initialized.assign(local_count, true);
    frame.closure_cells = std::move(cells);
    return frame;
}

void VM::recycle_frame(Frame&& frame) {
    constexpr std::size_t kMaxPooledFrames = 64;
    if (locals_pool_.size() < kMaxPooledFrames) {
        frame.locals.clear();
        locals_pool_.push_back(std::move(frame.locals));
    }
    if (initialized_pool_.size() < kMaxPooledFrames) {
        frame.initialized.clear();
        initialized_pool_.push_back(std::move(frame.initialized));
    }
}

pybind11::object VM::closure_field(const pybind11::object& closure, ClosureField field) const {
    PyObject* value = PyObject_GetAttr(
        closure.ptr(),
        closure_fields_[static_cast<std::size_t>(field)]
    );
    if (value == nullptr) {
        throw pybind11::error_already_set();
    }
    return pybind11::reinterpret_steal<pybind11::object>(value);
}

void VM::raise_space_error(const char* type, const std::string& message, std::int32_t line) const {
    const auto error_type = pybind11::reinterpret_borrow<pybind11::object>(errors_module_).attr(type);
    const auto exception = error_type(line, current_ip_, message);
    PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(exception.ptr())), exception.ptr());
    throw pybind11::error_already_set();
}

pybind11::object VM::builtin(std::int64_t func_id) {
    if (func_id >= 0 && func_id < static_cast<std::int64_t>(builtins_.size())) {
        return pybind11::reinterpret_borrow<pybind11::object>(
            builtins_[static_cast<std::size_t>(func_id)]
        );
    }
    const auto cached = extra_builtins_.find(func_id);
    if (cached != extra_builtins_.end()) {
        return pybind11::reinterpret_borrow<pybind11::object>(cached->second);
    }
    const std::pair<std::int64_t, std::pair<const char*, const char*>> table[] = {
        {1000, {"math", "sqrt"}}, {1001, {"math", "sin"}}, {1002, {"math", "cos"}},
        {1003, {"math", "tan"}}, {1004, {"math", "floor"}}, {1005, {"math", "ceil"}},
        {1006, {"math", "fabs"}}, {1007, {"math", "exp"}}, {1008, {"math", "log"}},
        {2000, {"random", "random"}}, {2001, {"random", "randint"}},
        {3000, {"os", "system"}}, {4000, {"re", "compile"}}, {5000, {"sys", "exit"}},
    };
    for (const auto& item : table) {
        if (item.first != func_id) {
            continue;
        }
        pybind11::object value =
            pybind11::module_::import(item.second.first).attr(item.second.second);
        PyObject* raw = value.release().ptr();
        extra_builtins_[func_id] = raw;
        return pybind11::reinterpret_borrow<pybind11::object>(raw);
    }
    raise_space_error("UndefinedFunc", "undefined function " + std::to_string(func_id));
}

bool VM::route_exception(const pybind11::object& exception, std::int64_t& ip) {
    while (!try_stack_.empty()) {
        auto& frame = try_stack_.back();
        if (stack_.size() > frame.stack_depth) {
            stack_.resize(frame.stack_depth);
        }
        if (call_stack_.size() > frame.call_depth) {
            call_stack_.resize(frame.call_depth);
        }
        if (frame.stage == TryFrame::Stage::BODY && frame.catch_ip != 0) {
            frame.exception = exception;
            frame.stage = TryFrame::Stage::CATCH;
            ip = frame.catch_ip;
            return true;
        }
        if (frame.stage != TryFrame::Stage::FINALLY && frame.finally_ip != 0) {
            frame.exception = exception;
            frame.stage = TryFrame::Stage::FINALLY;
            ip = frame.finally_ip;
            return true;
        }
        try_stack_.pop_back();
    }
    return false;
}

void VM::raise_exception(const pybind11::object& exception) {
    if (!PyExceptionInstance_Check(exception.ptr())) {
        PyErr_SetString(PyExc_RuntimeError, pybind11::str(exception).cast<std::string>().c_str());
    } else {
        PyErr_SetObject(
            reinterpret_cast<PyObject*>(Py_TYPE(exception.ptr())),
            exception.ptr()
        );
    }
    throw pybind11::error_already_set();
}

void VM::populate_sandbox_overrides(pybind11::object builtin_overrides, SandboxContext& sandbox) {
    if (builtin_overrides.is_none()) {
        return;
    }
    const auto mapping = builtin_overrides.cast<pybind11::dict>();
    for (const auto item : mapping) {
        const auto id = pybind11::cast<std::int64_t>(item.first);
        sandbox.builtin_overrides[id] = pybind11::reinterpret_borrow<pybind11::object>(item.second);
    }
}

template <bool Sandboxed>
pybind11::object VM::resolve_builtin(std::int64_t func_id, SandboxContext* sandbox) {
    if constexpr (Sandboxed) {
        const auto found = sandbox->builtin_overrides.find(func_id);
        if (found != sandbox->builtin_overrides.end()) {
            return found->second;
        }
        if (func_id == 10 || func_id == 11 || func_id == 12
            || func_id == 2000 || func_id == 2001
            || func_id == 3000 || func_id == 4000 || func_id == 5000) {
            throw SandboxAbort("unsafe_operation", "builtin " + std::to_string(func_id) + " is disallowed in sandbox");
        }
    }
    return builtin(func_id);
}

pybind11::object VM::run() {
    return run_impl<false>(0, nullptr);
}

pybind11::dict VM::run_sandboxed(
    std::uint64_t max_steps,
    pybind11::object builtin_overrides,
    bool record_calls,
    std::uint64_t max_power_exp,
    std::size_t max_seq_len,
    double max_seconds,
    std::uint64_t max_int_bits,
    pybind11::object import_override,
    pybind11::object format_validator
) {
    stack_.clear();
    call_stack_.clear();
    try_stack_.clear();
    current_ip_ = 0;
    last_steps_ = 0;

    SandboxContext sandbox;
    sandbox.max_steps = max_steps;
    sandbox.max_power_exp = max_power_exp;
    sandbox.max_seq_len = max_seq_len;
    sandbox.max_int_bits = max_int_bits;
    sandbox.record_calls = record_calls;
    sandbox.import_override = std::move(import_override);
    sandbox.format_validator = std::move(format_validator);
    if (max_seconds > 0.0) {
        sandbox.has_deadline = true;
        sandbox.deadline = std::chrono::steady_clock::now()
            + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(max_seconds)
            );
    }
    populate_sandbox_overrides(builtin_overrides, sandbox);
    StepsGuard steps_guard{last_steps_, sandbox.steps};
    pybind11::object result = run_impl<true>(0, &sandbox);
    check_sandbox_pyobj_size(result.ptr(), bit_length_name_, sandbox.max_seq_len, sandbox.max_int_bits);
    pybind11::dict report;
    report["result"] = std::move(result);
    report["steps"] = sandbox.steps;
    report["recorded_calls"] = sandbox.recorded_calls;
    return report;
}

pybind11::dict VM::call_function_sandboxed(
    std::int64_t func_id,
    pybind11::sequence args,
    pybind11::object closure_cells,
    std::uint64_t max_steps,
    pybind11::object builtin_overrides,
    std::uint64_t max_power_exp,
    std::size_t max_seq_len,
    double max_seconds,
    std::uint64_t max_int_bits,
    pybind11::object import_override,
    pybind11::object format_validator
) {
    const auto found = funcs_.find(func_id);
    if (found == funcs_.end()) {
        raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id));
    }
    if (instrs_.empty() || instrs_.back().op != HALT) {
        Instr halt_instr;
        halt_instr.op = HALT;
        halt_instr.line = 0;
        instrs_.push_back(std::move(halt_instr));
    }
    const auto halt_ip = static_cast<std::int64_t>(instrs_.size()) - 1;
    stack_.clear();
    call_stack_.clear();
    try_stack_.clear();
    current_ip_ = found->second.first;
    last_steps_ = 0;

    const std::size_t arg_count = static_cast<std::size_t>(args.size());
    pybind11::object cells_obj = closure_cells.is_none() ? pybind11::object() : closure_cells;
    Frame frame = make_frame(func_id, halt_ip, arg_count, std::move(cells_obj));
    for (std::size_t idx = 0; idx < arg_count; ++idx) {
        frame.locals[idx] = Value::from_python(args[static_cast<pybind11::ssize_t>(idx)]);
    }
    call_stack_.push_back(std::move(frame));

    SandboxContext sandbox;
    sandbox.max_steps = max_steps;
    sandbox.max_power_exp = max_power_exp;
    sandbox.max_seq_len = max_seq_len;
    sandbox.max_int_bits = max_int_bits;
    sandbox.import_override = std::move(import_override);
    sandbox.format_validator = std::move(format_validator);
    if (max_seconds > 0.0) {
        sandbox.has_deadline = true;
        sandbox.deadline = std::chrono::steady_clock::now()
            + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(max_seconds)
            );
    }
    populate_sandbox_overrides(builtin_overrides, sandbox);
    StepsGuard steps_guard{last_steps_, sandbox.steps};
    pybind11::object result = run_impl<true>(found->second.first, &sandbox);
    check_sandbox_pyobj_size(result.ptr(), bit_length_name_, sandbox.max_seq_len, sandbox.max_int_bits);
    pybind11::dict report;
    report["result"] = std::move(result);
    report["steps"] = sandbox.steps;
    report["recorded_calls"] = sandbox.recorded_calls;
    return report;
}

template <bool Sandboxed>
pybind11::object VM::run_impl(std::int64_t start_ip, SandboxContext* sandbox) {
    std::int64_t ip = start_ip;
    while (ip >= 0 && ip < static_cast<std::int64_t>(instrs_.size())) {
        if constexpr (Sandboxed) {
            if (++sandbox->steps > sandbox->max_steps) {
                throw SandboxAbort(
                    "step_limit",
                    "execution exceeded step limit of " + std::to_string(sandbox->max_steps)
                );
            }
            if (sandbox->has_deadline
                && (sandbox->steps & 255ULL) == 0ULL
                && std::chrono::steady_clock::now() > sandbox->deadline) {
                throw SandboxAbort("time_limit", "execution exceeded wall-clock limit");
            }
        }
        current_ip_ = ip;
        const auto& instr = instrs_[static_cast<std::size_t>(ip)];
        const auto dispatch_exception = [&](const pybind11::object& original) {
            auto exception = original;
            const int is_space_error = PyObject_IsInstance(exception.ptr(), space_error_type_);
            if (is_space_error < 0) {
                throw pybind11::error_already_set();
            }
            if (!is_space_error) {
                exception = pybind11::reinterpret_borrow<pybind11::object>(runtime_error_type_)(
                    instr.line,
                    ip,
                    pybind11::str(original).cast<std::string>()
                );
            }
            PyErr_SetObject(
                reinterpret_cast<PyObject*>(Py_TYPE(exception.ptr())),
                exception.ptr()
            );
            pybind11::error_already_set routed_exception;
            if (!route_exception(routed_exception.value(), ip)) {
                throw routed_exception;
            }
        };
        try {
#if defined(__GNUC__) || defined(__clang__)
        static const void* dispatch_table[] = {
            &&op_nop, &&op_call, &&op_call_kw, &&op_call_obj, &&op_import,
            &&op_operation, &&op_stack, &&op_push_int, &&op_push_str,
            &&op_load_global, &&op_store_global, &&op_get_attr, &&op_call_method,
            &&op_index, &&op_build_list, &&op_build_tuple, &&op_concat, &&op_def,
            &&op_ret, &&op_load_arg, &&op_load_local, &&op_store_local, &&op_jmp,
            &&op_jz, &&op_jnz, &&op_raise, &&op_try, &&op_end_try,
            &&op_setup_with, &&op_halt, &&op_get_iter, &&op_for_iter,
            &&op_store_attr, &&op_store_index, &&op_unpack_sequence,
            &&op_push_none, &&op_make_closure, &&op_cellify,
            &&op_load_cell_ref, &&op_load_deref, &&op_call_obj_kw,
            &&op_make_closure_sig, &&op_make_closure_kwonly, &&op_make_closure_args,
            &&op_build_dict, &&op_call_obj_ex, &&op_call_builtin_ex,
            &&op_list_extend, &&op_dict_merge, &&op_make_closure_posonly,
            &&op_dict_update, &&op_build_set,
            &&op_build_slice,
        };
        if (instr.op >= sizeof(dispatch_table) / sizeof(dispatch_table[0])) {
            throw pybind11::value_error("unknown native VM opcode");
        }
        goto *dispatch_table[instr.op];
#endif
        switch (instr.op) {
            case NOP:
#if defined(__GNUC__) || defined(__clang__)
            op_nop:
#endif
                ++ip;
                break;
            case PUSH_STR: {
#if defined(__GNUC__) || defined(__clang__)
            op_push_str:
#endif
                std::u32string text;
                text.reserve(static_cast<std::size_t>(instr.args[0]));
                for (std::int64_t index = 0; index < instr.args[0]; ++index) {
                    text.push_back(static_cast<char32_t>(instr.args[static_cast<std::size_t>(index) + 1]));
                }
                PyObject* string = PyUnicode_FromKindAndData(
                    PyUnicode_4BYTE_KIND,
                    text.data(),
                    static_cast<Py_ssize_t>(text.size())
                );
                if (string == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_python(pybind11::reinterpret_steal<pybind11::object>(string)));
                ++ip;
                break;
            }
            case LOAD_GLOBAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_global:
#endif
                PyObject* key = name_object(instr.args[0]);
                PyObject* value = PyDict_GetItemWithError(globals_.ptr(), key);
                if (value == nullptr) {
                    if (PyErr_Occurred()) {
                        throw pybind11::error_already_set();
                    }
                    raise_space_error("UndefinedName", "undefined global " + name(instr.args[0]), instr.line);
                }
                stack_.push_back(Value::from_python(pybind11::handle(value)));
                ++ip;
                break;
            }
            case STORE_GLOBAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_global:
#endif
                auto value = pop("global value");
                const auto converted = value.to_python();
                if (PyDict_SetItem(globals_.ptr(), name_object(instr.args[0]), converted.ptr()) < 0) {
                    throw pybind11::error_already_set();
                }
                ++ip;
                break;
            }
            case GET_ATTR: {
#if defined(__GNUC__) || defined(__clang__)
            op_get_attr:
#endif
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(instr.args[0]);
                    if (is_dunder_name(attr_name)) {
                        throw SandboxAbort("unsafe_operation", "dunder attribute access is disallowed: " + attr_name);
                    }
                }
                const auto object = pop("object").to_python();
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(instr.args[0]);
                    if (attr_name == "format" || attr_name == "format_map") {
                        if (!PyUnicode_Check(object.ptr())) {
                            throw SandboxAbort("unsafe_operation", "unbound format access is disallowed in sandbox");
                        }
                        if (sandbox->format_validator && !sandbox->format_validator.is_none()) {
                            sandbox->format_validator(object);
                        } else {
                            throw SandboxAbort("unsafe_operation", "format attribute requires validator in sandbox");
                        }
                    }
                }
                PyObject* attribute = PyObject_GetAttr(object.ptr(), name_object(instr.args[0]));
                if (attribute == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_python(
                    pybind11::reinterpret_steal<pybind11::object>(attribute)
                ));
                ++ip;
                break;
            }
            case CALL:
            case CALL_KW:
            case CALL_OBJ:
            case CALL_OBJ_KW:
            case CALL_OBJ_EX:
            case CALL_BUILTIN_EX:
            case CALL_METHOD: {
#if defined(__GNUC__) || defined(__clang__)
            op_call:
            op_call_kw:
            op_call_obj:
            op_call_obj_kw:
            op_call_obj_ex:
            op_call_builtin_ex:
            op_call_method:
#endif
                std::int64_t func_id = 0;
                if (instr.op == CALL || instr.op == CALL_KW || instr.op == CALL_BUILTIN_EX) {
                    func_id = instr.args[0];
                }
                std::int64_t positional_count = 0;
                std::int64_t keyword_count = 0;
                if (instr.op == CALL_KW) {
                    positional_count = instr.args[1];
                    keyword_count = instr.args[2];
                } else if (instr.op == CALL_OBJ_KW) {
                    positional_count = instr.args[0];
                    keyword_count = instr.args[1];
                } else if (instr.op == CALL_OBJ) {
                    positional_count = instr.args[0];
                } else if (instr.op == CALL_OBJ_EX) {
                    positional_count = 0;
                } else if (instr.op == CALL_BUILTIN_EX) {
                    func_id = instr.args[0];
                } else {
                    positional_count = instr.args[1];
                }
                pybind11::object callable;
                if (instr.op == CALL_METHOD) {
                    positional_count = instr.args[1];
                } else if (instr.op == CALL_OBJ) {
                    callable = pybind11::none();
                } else if (instr.op == CALL || instr.op == CALL_KW) {
                    if (func_id >= 10000) {
                        if (instr.op == CALL_KW) {
                            raise_space_error("TypeError", "CALL_KW is not supported for user functions");
                        }
                        const auto function = funcs_.find(func_id);
                        if (function == funcs_.end()) {
                            raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id));
                        }
                        Frame frame = make_frame(
                            func_id,
                            ip + 1,
                            static_cast<std::size_t>(positional_count)
                        );
                        for (std::int64_t index = positional_count - 1; index >= 0; --index) {
                            frame.locals[static_cast<std::size_t>(index)] = pop("function argument");
                        }
                        if constexpr (Sandboxed) {
                            if (sandbox->record_calls
                                && sandbox->recorded_calls.size() < sandbox->max_recorded_calls) {
                                pybind11::tuple call_args(static_cast<std::size_t>(positional_count));
                                for (std::int64_t index = 0; index < positional_count; ++index) {
                                    auto arg_obj = frame.locals[static_cast<std::size_t>(index)].to_python();
                                    Py_INCREF(arg_obj.ptr());
                                    PyTuple_SET_ITEM(
                                        call_args.ptr(),
                                        static_cast<Py_ssize_t>(index),
                                        arg_obj.ptr()
                                    );
                                }
                                sandbox->recorded_calls.append(pybind11::make_tuple(func_id, call_args));
                            }
                        }
                        call_stack_.push_back(std::move(frame));
                        ip = function->second.first;
                        break;
                    }
                    callable = resolve_builtin<Sandboxed>(func_id, sandbox);
                } else if (instr.op == CALL_BUILTIN_EX) {
                    callable = resolve_builtin<Sandboxed>(func_id, sandbox);
                }

                pybind11::dict keywords;
                std::vector<pybind11::object> positional_values;
                const auto pop_keywords = [&]() {
                    std::vector<std::pair<std::string, pybind11::object>> items;
                    for (std::int64_t index = 0; index < keyword_count; ++index) {
                        const auto value = pop("keyword value").to_python();
                        const auto name_id = pop("keyword name").to_python().cast<std::int64_t>();
                        items.emplace_back(name(name_id), value);
                    }
                    for (auto item = items.rbegin(); item != items.rend(); ++item) {
                        const auto& key = item->first;
                        if (keywords.contains(pybind11::str(key))) {
                            raise_space_error("TypeError", "multiple values for keyword '" + key + "'", instr.line);
                        }
                        keywords[pybind11::str(key)] = item->second;
                    }
                };
                const auto pop_positional = [&]() {
                    for (std::int64_t index = 0; index < positional_count; ++index) {
                        positional_values.push_back(pop("call argument").to_python());
                    }
                    std::reverse(positional_values.begin(), positional_values.end());
                };
                if (instr.op == CALL_OBJ_EX || instr.op == CALL_BUILTIN_EX) {
                    const auto keyword_object = pop("keyword arguments").to_python();
                    const auto positional_object = pop("positional arguments").to_python();
                    if (!PyDict_Check(keyword_object.ptr()) || !PyList_Check(positional_object.ptr())) {
                        raise_space_error("TypeError", "invalid expanded call arguments", instr.line);
                    }
                    keywords = pybind11::reinterpret_borrow<pybind11::dict>(keyword_object);
                    for (const auto& value : pybind11::reinterpret_borrow<pybind11::list>(positional_object)) {
                        positional_values.push_back(pybind11::reinterpret_borrow<pybind11::object>(value));
                    }
                } else if (instr.op == CALL_OBJ_KW) {
                    pop_keywords();
                    pop_positional();
                } else {
                    pop_positional();
                    pop_keywords();
                }
                pybind11::tuple positional(positional_values.size());
                for (std::size_t index = 0; index < positional_values.size(); ++index) {
                    Py_INCREF(positional_values[index].ptr());
                    PyTuple_SET_ITEM(positional.ptr(), static_cast<Py_ssize_t>(index), positional_values[index].ptr());
                }
                if (instr.op == CALL_OBJ || instr.op == CALL_OBJ_KW || instr.op == CALL_OBJ_EX) {
                    callable = pop("callable").to_python();
                    const int is_closure = PyObject_IsInstance(callable.ptr(), closure_type_);
                    if (is_closure < 0) {
                        throw pybind11::error_already_set();
                    }
                    if (is_closure != 0) {
                        const auto func_id_value =
                            closure_field(callable, ClosureField::FuncId).cast<std::int64_t>();
                        const auto function = funcs_.find(func_id_value);
                        if (function == funcs_.end()) {
                            raise_space_error(
                                "UndefinedFunc",
                                "undefined user function " + std::to_string(func_id_value)
                            );
                        }
                        const auto parameter_names_value =
                            closure_field(callable, ClosureField::ParameterNames);
                        if (parameter_names_value.is_none()) {
                            const auto arg_count =
                                closure_field(callable, ClosureField::ArgCount).cast<std::int64_t>();
                            if (keyword_count != 0) {
                                raise_space_error(
                                    "TypeError",
                                    "keyword arguments are unavailable for this legacy closure",
                                    instr.line
                                );
                            }
                            if (positional_count != arg_count) {
                                raise_space_error(
                                    "TypeError",
                                    "expected " + std::to_string(arg_count) + " positional arguments, got "
                                        + std::to_string(positional_count),
                                    instr.line
                                );
                            }
                            Frame frame = make_frame(
                                func_id_value,
                                ip + 1,
                                positional_values.size(),
                                closure_field(callable, ClosureField::Cells)
                            );
                            for (std::size_t index = 0; index < positional_values.size(); ++index) {
                                frame.locals[index] = Value::from_python(positional_values[index]);
                            }
                            if constexpr (Sandboxed) {
                                if (instr.op == CALL_OBJ
                                    && sandbox->record_calls
                                    && sandbox->recorded_calls.size() < sandbox->max_recorded_calls) {
                                    sandbox->recorded_calls.append(pybind11::make_tuple(func_id_value, positional));
                                }
                            }
                            call_stack_.push_back(std::move(frame));
                            ip = function->second.first;
                            break;
                        }
                        const auto parameter_names = parameter_names_value.cast<pybind11::list>();
                        const auto positional_parameter_count =
                            closure_field(callable, ClosureField::PositionalCount).cast<std::int64_t>();
                        const auto vararg_name_value = closure_field(callable, ClosureField::VarargName);
                        const bool has_varargs = !vararg_name_value.is_none();
                        const auto kwarg_name_value = closure_field(callable, ClosureField::KwargName);
                        const bool has_kwargs = !kwarg_name_value.is_none();
                        const auto positional_only_count =
                            closure_field(callable, ClosureField::PositionalOnlyCount).cast<std::int64_t>();
                        const auto defaults = closure_field(callable, ClosureField::Defaults).cast<pybind11::dict>();
                        if (!has_varargs
                            && positional_values.size() > static_cast<std::size_t>(positional_parameter_count)) {
                            raise_space_error(
                                "TypeError",
                                "expected at most " + std::to_string(positional_parameter_count)
                                    + " positional arguments, got " + std::to_string(positional_values.size()),
                                instr.line
                            );
                        }
                        std::vector<pybind11::object> bound(static_cast<std::size_t>(parameter_names.size()));
                        std::vector<bool> assigned(bound.size(), false);
                        pybind11::dict extra_keywords;
                        const auto assigned_positional_count = std::min(
                            positional_values.size(),
                            static_cast<std::size_t>(positional_parameter_count)
                        );
                        for (std::size_t index = 0; index < assigned_positional_count; ++index) {
                            bound[index] = positional_values[index];
                            assigned[index] = true;
                        }
                        for (const auto item : keywords) {
                            const auto key = pybind11::cast<std::string>(item.first);
                            std::size_t index = 0;
                            while (index < static_cast<std::size_t>(parameter_names.size())
                                && pybind11::cast<std::string>(parameter_names[index]) != key) {
                                ++index;
                            }
                            if (index == static_cast<std::size_t>(parameter_names.size())) {
                                if (!has_kwargs) {
                                    raise_space_error("TypeError", "unexpected keyword argument '" + key + "'", instr.line);
                                }
                                extra_keywords[item.first] =
                                    pybind11::reinterpret_borrow<pybind11::object>(item.second);
                                continue;
                            }
                            if (index < static_cast<std::size_t>(positional_only_count)) {
                                if (!has_kwargs) {
                                    raise_space_error(
                                        "TypeError",
                                        "positional-only argument '" + key + "' passed as a keyword",
                                        instr.line
                                    );
                                }
                                extra_keywords[item.first] =
                                    pybind11::reinterpret_borrow<pybind11::object>(item.second);
                                continue;
                            }
                            if (assigned[index]) {
                                raise_space_error("TypeError", "multiple values for argument '" + key + "'", instr.line);
                            }
                            bound[index] = pybind11::reinterpret_borrow<pybind11::object>(item.second);
                            assigned[index] = true;
                        }
                        Frame frame = make_frame(
                            func_id_value,
                            ip + 1,
                            bound.size() + (has_varargs ? 1 : 0) + (has_kwargs ? 1 : 0),
                            closure_field(callable, ClosureField::Cells)
                        );
                        for (std::size_t index = 0; index < bound.size(); ++index) {
                            if (!assigned[index]) {
                                const auto parameter_name = pybind11::reinterpret_borrow<pybind11::object>(parameter_names[index]);
                                const auto key = pybind11::str(parameter_name);
                                if (!defaults.contains(key)) {
                                    raise_space_error(
                                        "TypeError",
                                        "missing required argument '" + pybind11::cast<std::string>(parameter_name) + "'",
                                        instr.line
                                    );
                                }
                                bound[index] = pybind11::reinterpret_borrow<pybind11::object>(defaults[key]);
                            }
                            frame.locals[index] = Value::from_python(bound[index]);
                        }
                        if (has_varargs) {
                            pybind11::tuple varargs(
                                positional_values.size() - assigned_positional_count
                            );
                            for (std::size_t index = assigned_positional_count;
                                index < positional_values.size();
                                ++index) {
                                const auto tuple_index = index - assigned_positional_count;
                                Py_INCREF(positional_values[index].ptr());
                                PyTuple_SET_ITEM(
                                    varargs.ptr(),
                                    static_cast<Py_ssize_t>(tuple_index),
                                    positional_values[index].ptr()
                                );
                            }
                            frame.locals[bound.size()] = Value::from_python(varargs);
                        }
                        if (has_kwargs) {
                            frame.locals[bound.size() + (has_varargs ? 1 : 0)] =
                                Value::from_python(extra_keywords);
                        }
                        if constexpr (Sandboxed) {
                            if (instr.op == CALL_OBJ
                                && sandbox->record_calls
                                && sandbox->recorded_calls.size() < sandbox->max_recorded_calls) {
                                sandbox->recorded_calls.append(pybind11::make_tuple(func_id_value, positional));
                            }
                        }
                        call_stack_.push_back(std::move(frame));
                        ip = function->second.first;
                        break;
                    }
                } else if (instr.op == CALL_METHOD) {
                    if constexpr (Sandboxed) {
                        const std::string& method_name = name(instr.args[0]);
                        if (is_dunder_name(method_name)) {
                            throw SandboxAbort("unsafe_operation", "dunder method call is disallowed: " + method_name);
                        }
                    }
                    const auto receiver = pop("method object").to_python();
                    if constexpr (Sandboxed) {
                        check_sandbox_method_call(
                            name(instr.args[0]),
                            receiver,
                            positional_values,
                            keywords,
                            sandbox->max_seq_len,
                            sandbox->format_validator
                        );
                    }
                    PyObject* attribute = PyObject_GetAttr(receiver.ptr(), name_object(instr.args[0]));
                    if (attribute == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    callable = pybind11::reinterpret_steal<pybind11::object>(attribute);
                    auto result = callable(*positional, **keywords);
                    if constexpr (Sandboxed) {
                        check_sandbox_pyobj_size(result.ptr(), bit_length_name_, sandbox->max_seq_len, sandbox->max_int_bits);
                        check_sandbox_pyobj_size(receiver.ptr(), bit_length_name_, sandbox->max_seq_len, sandbox->max_int_bits);
                    }
                    stack_.push_back(Value::from_python(result));
                    ++ip;
                    break;
                }
                pybind11::object bound_self;
                if constexpr (Sandboxed) {
                    if (instr.op == CALL_OBJ || instr.op == CALL_OBJ_KW || instr.op == CALL_OBJ_EX) {
                        if (PyCFunction_Check(callable.ptr())) {
                            PyObject* raw_self = PyCFunction_GetSelf(callable.ptr());
                            if (raw_self != nullptr && !PyModule_Check(raw_self)) {
                                bound_self = pybind11::reinterpret_borrow<pybind11::object>(raw_self);
                                const auto mname = pybind11::getattr(callable, "__name__", pybind11::none());
                                if (PyUnicode_Check(mname.ptr())) {
                                    check_sandbox_method_call(
                                        mname.cast<std::string>(),
                                        bound_self,
                                        positional_values,
                                        keywords,
                                        sandbox->max_seq_len,
                                        sandbox->format_validator
                                    );
                                }
                            }
                        } else if (PyObject_HasAttrString(callable.ptr(), "__objclass__")) {
                            const auto objclass = pybind11::getattr(callable, "__objclass__", pybind11::none());
                            const auto mname = pybind11::getattr(callable, "__name__", pybind11::none());
                            if (PyType_Check(objclass.ptr()) && PyUnicode_Check(mname.ptr())) {
                                check_sandbox_method_call(
                                    mname.cast<std::string>(),
                                    objclass,
                                    positional_values,
                                    keywords,
                                    sandbox->max_seq_len,
                                    sandbox->format_validator
                                );
                            }
                        }
                    }
                }
                auto result = callable(*positional, **keywords);
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(result.ptr(), bit_length_name_, sandbox->max_seq_len, sandbox->max_int_bits);
                    if (bound_self) {
                        check_sandbox_pyobj_size(bound_self.ptr(), bit_length_name_, sandbox->max_seq_len, sandbox->max_int_bits);
                    }
                }
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case IMPORT: {
#if defined(__GNUC__) || defined(__clang__)
            op_import:
#endif
                if constexpr (Sandboxed) {
                    if (sandbox->import_override && !sandbox->import_override.is_none()) {
                        const auto result = sandbox->import_override(instr.args[0], globals_);
                        stack_.push_back(Value::from_python(result));
                        ++ip;
                        break;
                    }
                    const std::int64_t module_id = instr.args[0];
                    if (module_id != 0) {
                        throw SandboxAbort(
                            "unsafe_operation",
                            "module id " + std::to_string(module_id) + " is disallowed in sandbox"
                        );
                    }
                }
                const auto result = pybind11::reinterpret_borrow<pybind11::object>(do_import_)(
                    instr.args[0],
                    globals_
                );
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case INDEX: {
#if defined(__GNUC__) || defined(__clang__)
            op_index:
#endif
                const auto key = pop("index key").to_python();
                const auto object = pop("index object").to_python();
                stack_.push_back(Value::from_python(object[key]));
                ++ip;
                break;
            }
            case BUILD_SLICE: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_slice:
#endif
                const auto step = pop("slice step").to_python();
                const auto upper = pop("slice upper bound").to_python();
                const auto lower = pop("slice lower bound").to_python();
                PyObject* raw_slice = PySlice_New(
                    lower.ptr(),
                    upper.ptr(),
                    step.ptr()
                );
                if (raw_slice == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_python(
                    pybind11::reinterpret_steal<pybind11::object>(raw_slice)
                ));
                ++ip;
                break;
            }
            case STORE_ATTR: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_attr:
#endif
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(instr.args[0]);
                    if (is_dunder_name(attr_name)) {
                        throw SandboxAbort("unsafe_operation", "dunder attribute mutation is disallowed: " + attr_name);
                    }
                }
                const auto object = pop("attribute object").to_python();
                const auto value = pop("attribute value").to_python();
                if constexpr (Sandboxed) {
                    if (PyModule_Check(object.ptr())) {
                        throw SandboxAbort("unsafe_operation", "mutating module attributes is disallowed in sandbox");
                    }
                }
                if (PyObject_SetAttr(object.ptr(), name_object(instr.args[0]), value.ptr()) < 0) {
                    throw pybind11::error_already_set();
                }
                ++ip;
                break;
            }
            case STORE_INDEX: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_index:
#endif
                const auto key = pop("index key").to_python();
                const auto object = pop("index object").to_python();
                auto value = pop("index value").to_python();
                if constexpr (Sandboxed) {
                    value = check_sandbox_store_index(object, key, value, sandbox->max_seq_len);
                }
                if (PyObject_SetItem(object.ptr(), key.ptr(), value.ptr()) < 0) {
                    throw pybind11::error_already_set();
                }
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(
                        object.ptr(),
                        bit_length_name_,
                        sandbox->max_seq_len,
                        sandbox->max_int_bits
                    );
                }
                ++ip;
                break;
            }
            case UNPACK_SEQUENCE: {
#if defined(__GNUC__) || defined(__clang__)
            op_unpack_sequence:
#endif
                const auto count = instr.args[0];
                const auto iterable = pop("unpack value").to_python();
                PyObject* iterator = PyObject_GetIter(iterable.ptr());
                if (iterator == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto owned_iterator = pybind11::reinterpret_steal<pybind11::object>(iterator);
                std::vector<pybind11::object> values;
                values.reserve(static_cast<std::size_t>(count));
                for (std::int64_t index = 0; index < count; ++index) {
                    PyObject* item = PyIter_Next(owned_iterator.ptr());
                    if (item == nullptr) {
                        if (PyErr_Occurred()) {
                            throw pybind11::error_already_set();
                        }
                        raise_space_error(
                            "RuntimeError",
                            "not enough values to unpack (expected " + std::to_string(count)
                                + ", got " + std::to_string(values.size()) + ")",
                            instr.line
                        );
                    }
                    values.push_back(pybind11::reinterpret_steal<pybind11::object>(item));
                }
                PyObject* extra = PyIter_Next(owned_iterator.ptr());
                if (extra != nullptr) {
                    Py_DECREF(extra);
                    raise_space_error(
                        "RuntimeError",
                        "too many values to unpack (expected " + std::to_string(count) + ")",
                        instr.line
                    );
                }
                if (PyErr_Occurred()) {
                    throw pybind11::error_already_set();
                }
                for (auto value = values.rbegin(); value != values.rend(); ++value) {
                    stack_.push_back(Value::from_python(*value));
                }
                ++ip;
                break;
            }
            case GET_ITER: {
#if defined(__GNUC__) || defined(__clang__)
            op_get_iter:
#endif
                const auto iterable = pop("iterable").to_python();
                PyObject* iterator = PyObject_GetIter(iterable.ptr());
                if (iterator == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_python(pybind11::reinterpret_steal<pybind11::object>(iterator)));
                ++ip;
                break;
            }
            case FOR_ITER: {
#if defined(__GNUC__) || defined(__clang__)
            op_for_iter:
#endif
                const auto target = instr.args[0];
                if (target < 0 || target >= static_cast<std::int64_t>(instrs_.size())) {
                    raise_space_error(
                        "JumpOutOfRange",
                        "jump target " + std::to_string(target) + " out of range",
                        instr.line
                    );
                }
                if (stack_.empty()) {
                    raise_space_error("StackUnderflow", "stack underflow while iterating", instr.line);
                }
                PyObject* item = PyIter_Next(stack_.back().to_python().ptr());
                if (item == nullptr) {
                    if (PyErr_Occurred()) {
                        throw pybind11::error_already_set();
                    }
                    stack_.pop_back();
                    ip = target;
                } else {
                    stack_.push_back(Value::from_python(pybind11::reinterpret_steal<pybind11::object>(item)));
                    ++ip;
                }
                break;
            }
            case BUILD_LIST:
            case BUILD_TUPLE: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_list:
            op_build_tuple:
#endif
                if constexpr (Sandboxed) {
                    if (instr.args[0] > 0 && static_cast<std::size_t>(instr.args[0]) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "container literal exceeds sandbox limit");
                    }
                }
                std::vector<pybind11::object> values;
                for (std::int64_t index = 0; index < instr.args[0]; ++index) {
                    values.push_back(pop("container element").to_python());
                }
                std::reverse(values.begin(), values.end());
                pybind11::object result;
                if (instr.op == BUILD_LIST) {
                    pybind11::list list;
                    for (const auto& value : values) {
                        list.append(value);
                    }
                    result = std::move(list);
                } else {
                    result = pybind11::tuple(values.size());
                    for (std::size_t index = 0; index < values.size(); ++index) {
                        Py_INCREF(values[index].ptr());
                        PyTuple_SET_ITEM(result.ptr(), static_cast<Py_ssize_t>(index), values[index].ptr());
                    }
                }
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case BUILD_DICT: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_dict:
#endif
                if constexpr (Sandboxed) {
                    if (instr.args[0] > 0 && static_cast<std::size_t>(instr.args[0]) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "dict literal exceeds sandbox limit");
                    }
                }
                std::vector<std::pair<pybind11::object, pybind11::object>> items;
                for (std::int64_t index = 0; index < instr.args[0]; ++index) {
                    auto value = pop("dict value").to_python();
                    auto key = pop("dict key").to_python();
                    items.emplace_back(std::move(key), std::move(value));
                }
                std::reverse(items.begin(), items.end());
                pybind11::dict result;
                for (const auto& item : items) {
                    result[item.first] = item.second;
                }
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case BUILD_SET: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_set:
#endif
                if constexpr (Sandboxed) {
                    if (instr.args[0] > 0 && static_cast<std::size_t>(instr.args[0]) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "set literal exceeds sandbox limit");
                    }
                }
                std::vector<pybind11::object> values;
                for (std::int64_t index = 0; index < instr.args[0]; ++index) {
                    values.push_back(pop("set element").to_python());
                }
                std::reverse(values.begin(), values.end());
                PyObject* raw_set = PySet_New(nullptr);
                if (raw_set == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto result = pybind11::reinterpret_steal<pybind11::set>(raw_set);
                for (const auto& value : values) {
                    if (PySet_Add(result.ptr(), value.ptr()) < 0) {
                        throw pybind11::error_already_set();
                    }
                }
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case LIST_EXTEND: {
#if defined(__GNUC__) || defined(__clang__)
            op_list_extend:
#endif
                const auto iterable = pop("list iterable").to_python();
                const auto target = pop("list").to_python();
                if (!PyList_Check(target.ptr())) {
                    raise_space_error("TypeError", "LIST_EXTEND target must be a list", instr.line);
                }
                if constexpr (Sandboxed) {
                    const Py_ssize_t target_len = PyList_GET_SIZE(target.ptr());
                    const Py_ssize_t iter_len = PyObject_Size(iterable.ptr());
                    if (iter_len < 0) {
                        PyErr_Clear();
                    } else if (static_cast<std::size_t>(target_len) + static_cast<std::size_t>(iter_len)
                               > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "list extension exceeds sandbox limit");
                    }
                }
                PyObject* extend_result = PyObject_CallMethod(target.ptr(), "extend", "O", iterable.ptr());
                if (extend_result == nullptr) {
                    throw pybind11::error_already_set();
                }
                Py_DECREF(extend_result);
                if constexpr (Sandboxed) {
                    if (static_cast<std::size_t>(PyList_GET_SIZE(target.ptr())) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "list extension exceeds sandbox limit");
                    }
                }
                stack_.push_back(Value::from_python(target));
                ++ip;
                break;
            }
            case DICT_MERGE: {
#if defined(__GNUC__) || defined(__clang__)
            op_dict_merge:
#endif
                const auto mapping = pop("keyword mapping").to_python();
                const auto target_object = pop("keyword arguments").to_python();
                if (!PyDict_Check(target_object.ptr())) {
                    raise_space_error("TypeError", "DICT_MERGE target must be a dictionary", instr.line);
                }
                const int has_keys = PyObject_HasAttrString(mapping.ptr(), "keys");
                if (has_keys < 0) {
                    throw pybind11::error_already_set();
                }
                if (has_keys == 0) {
                    raise_space_error("TypeError", "argument after ** must be a mapping", instr.line);
                }
                PyObject* keys_raw = PyMapping_Keys(mapping.ptr());
                if (keys_raw == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto keys = pybind11::reinterpret_steal<pybind11::object>(keys_raw);
                auto target = pybind11::reinterpret_borrow<pybind11::dict>(target_object);
                for (const auto& key_handle : keys) {
                    const auto key = pybind11::reinterpret_borrow<pybind11::object>(key_handle);
                    if (!PyUnicode_Check(key.ptr())) {
                        raise_space_error("TypeError", "keywords must be strings", instr.line);
                    }
                    if (target.contains(key)) {
                        raise_space_error(
                            "TypeError",
                            "got multiple values for keyword argument '" + key.cast<std::string>() + "'",
                            instr.line
                        );
                    }
                    target[key] = mapping[key];
                }
                if constexpr (Sandboxed) {
                    if (static_cast<std::size_t>(PyDict_Size(target.ptr())) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "dict size exceeds sandbox limit");
                    }
                }
                stack_.push_back(Value::from_python(target));
                ++ip;
                break;
            }
            case DICT_UPDATE: {
#if defined(__GNUC__) || defined(__clang__)
            op_dict_update:
#endif
                const auto mapping = pop("dictionary mapping").to_python();
                const auto target_object = pop("dictionary").to_python();
                if (!PyDict_Check(target_object.ptr())) {
                    raise_space_error("TypeError", "DICT_UPDATE target must be a dictionary", instr.line);
                }
                const int has_keys = PyObject_HasAttrString(mapping.ptr(), "keys");
                if (has_keys < 0) {
                    throw pybind11::error_already_set();
                }
                if (has_keys == 0) {
                    raise_space_error(
                        "TypeError",
                        "argument after ** must be a mapping",
                        instr.line
                    );
                }
                PyObject* keys_raw = PyMapping_Keys(mapping.ptr());
                if (keys_raw == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto keys = pybind11::reinterpret_steal<pybind11::object>(keys_raw);
                auto target = pybind11::reinterpret_borrow<pybind11::dict>(target_object);
                for (const auto& key_handle : keys) {
                    const auto key = pybind11::reinterpret_borrow<pybind11::object>(key_handle);
                    target[key] = mapping[key];
                }
                if constexpr (Sandboxed) {
                    if (static_cast<std::size_t>(PyDict_Size(target.ptr())) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "dict size exceeds sandbox limit");
                    }
                }
                stack_.push_back(Value::from_python(target));
                ++ip;
                break;
            }
            case CONCAT: {
#if defined(__GNUC__) || defined(__clang__)
            op_concat:
#endif
                const auto count = instr.args[0];
                std::vector<pybind11::object> values;
                for (std::int64_t index = 0; index < count; ++index) {
                    values.push_back(pop("concat operand").to_python());
                }
                std::reverse(values.begin(), values.end());
                pybind11::object result = pybind11::str("");
                if (count > 0) {
                    const auto category = [](PyObject* value) {
                        if (PyUnicode_Check(value)) {
                            return 1;
                        }
                        if (PyBytes_Check(value) || PyByteArray_Check(value)) {
                            return 2;
                        }
                        if (PyList_Check(value)) {
                            return 3;
                        }
                        if (PyTuple_Check(value)) {
                            return 4;
                        }
                        return 0;
                    };
                    const auto kind = category(values.front().ptr());
                    if (kind == 0 || std::any_of(values.begin(), values.end(), [&](const auto& value) {
                        return category(value.ptr()) != kind;
                    })) {
                        raise_space_error("TypeError", "Concat requires homogeneous types");
                    }
                    if constexpr (Sandboxed) {
                        std::size_t total_len = 0;
                        for (const auto& value : values) {
                            const Py_ssize_t part_len = PyObject_Size(value.ptr());
                            if (part_len < 0) {
                                PyErr_Clear();
                                continue;
                            }
                            total_len += static_cast<std::size_t>(part_len);
                            if (total_len > sandbox->max_seq_len) {
                                throw SandboxAbort("resource_limit", "concat result exceeds sandbox limit");
                            }
                        }
                    }

                    if (kind == 1 || kind == 2) {
                        pybind11::list sequence;
                        for (const auto& value : values) {
                            sequence.append(kind == 2 && PyByteArray_Check(value.ptr())
                                ? pybind11::reinterpret_borrow<pybind11::object>(bytes_type_)(value)
                                : value);
                        }
                        pybind11::object separator = kind == 1
                            ? pybind11::object(pybind11::str(""))
                            : pybind11::object(pybind11::bytes(""));
                        result = separator.attr("join")(sequence);
                    } else {
                        pybind11::list sequence;
                        for (const auto& value : values) {
                            for (const auto item : pybind11::reinterpret_borrow<pybind11::iterable>(value)) {
                                sequence.append(item);
                            }
                        }
                        result = kind == 3 ? pybind11::object(std::move(sequence))
                                           : pybind11::object(pybind11::tuple(sequence));
                    }
                }
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case DEF: {
#if defined(__GNUC__) || defined(__clang__)
            op_def:
#endif
                const auto function = funcs_.find(instr.args[0]);
                ip = function == funcs_.end() ? ip + 1 : function->second.second;
                break;
            }
            case LOAD_ARG:
            case LOAD_LOCAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_arg:
            op_load_local:
#endif
                if (call_stack_.empty()) {
                    raise_space_error(
                        "UndefinedName",
                        instr.op == LOAD_ARG ? "LOAD_ARG outside function" : "LOAD_LOCAL outside function"
                    );
                }
                const auto slot = instr.args[0];
                const auto& frame = call_stack_.back();
                if (slot < 0 || slot >= static_cast<std::int64_t>(frame.locals.size())
                    || !frame.initialized[static_cast<std::size_t>(slot)]) {
                    const auto message = std::string(instr.op == LOAD_ARG ? "undefined arg slot " : "undefined local slot ")
                        + std::to_string(slot);
                    raise_space_error("UndefinedName", message, instr.line);
                }
                const auto& local = frame.locals[static_cast<std::size_t>(slot)];
                if (instr.op == LOAD_LOCAL && is_cell(local)) {
                    PyObject* initialized = PyObject_GetAttr(local.data.obj, cell_initialized_name_);
                    if (initialized == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    const bool is_initialized = initialized == Py_True;
                    Py_DECREF(initialized);
                    if (!is_initialized) {
                        raise_space_error("UndefinedName", "undefined local slot " + std::to_string(slot), instr.line);
                    }
                    PyObject* cell_value = PyObject_GetAttr(local.data.obj, cell_value_name_);
                    if (cell_value == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    stack_.push_back(Value::from_python(
                        pybind11::reinterpret_steal<pybind11::object>(cell_value)
                    ));
                    ++ip;
                    break;
                }
                stack_.push_back(local);
                ++ip;
                break;
            }
            case STORE_LOCAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_local:
#endif
                if (call_stack_.empty() || instr.args[0] < 0) {
                    raise_space_error("UndefinedName", "STORE_LOCAL outside function");
                }
                auto& frame = call_stack_.back();
                const auto slot = static_cast<std::size_t>(instr.args[0]);
                if (frame.locals.size() <= slot) {
                    frame.locals.resize(slot + 1);
                    frame.initialized.resize(slot + 1, false);
                }
                auto value = pop("local value");
                if (frame.initialized[slot] && is_cell(frame.locals[slot])) {
                    const auto converted = value.to_python();
                    PyObject* cell_object = frame.locals[slot].data.obj;
                    if (PyObject_SetAttr(cell_object, cell_value_name_, converted.ptr()) < 0) {
                        throw pybind11::error_already_set();
                    }
                    if (PyObject_SetAttr(cell_object, cell_initialized_name_, Py_True) < 0) {
                        throw pybind11::error_already_set();
                    }
                    frame.initialized[slot] = true;
                    ++ip;
                    break;
                }
                frame.locals[slot] = std::move(value);
                frame.initialized[slot] = true;
                ++ip;
                break;
            }
            case CELLIFY: {
#if defined(__GNUC__) || defined(__clang__)
            op_cellify:
#endif
                if (call_stack_.empty() || instr.args[0] < 0) {
                    raise_space_error("UndefinedName", "CELLIFY outside function", instr.line);
                }
                auto& frame = call_stack_.back();
                const auto slot = static_cast<std::size_t>(instr.args[0]);
                if (frame.locals.size() <= slot) {
                    frame.locals.resize(slot + 1);
                    frame.initialized.resize(slot + 1, false);
                }
                const auto cell_type = pybind11::reinterpret_borrow<pybind11::object>(cell_type_);
                if (!frame.initialized[slot] || !is_cell(frame.locals[slot])) {
                    const bool initialized = frame.initialized[slot];
                    const auto value = initialized
                        ? frame.locals[slot].to_python()
                        : pybind11::none();
                    frame.locals[slot] = Value::from_python(cell_type(value, initialized));
                }
                frame.initialized[slot] = true;
                ++ip;
                break;
            }
            case LOAD_CELL_REF: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_cell_ref:
#endif
                if (call_stack_.empty() || instr.args[0] < 0) {
                    raise_space_error("UndefinedName", "LOAD_CELL_REF outside function", instr.line);
                }
                const auto slot = static_cast<std::size_t>(instr.args[0]);
                const auto& frame = call_stack_.back();
                if (slot >= frame.locals.size() || !frame.initialized[slot]) {
                    raise_space_error("UndefinedName", "local slot is not a cell", instr.line);
                }
                if (!is_cell(frame.locals[slot])) {
                    raise_space_error("UndefinedName", "local slot is not a cell", instr.line);
                }
                stack_.push_back(frame.locals[slot]);
                ++ip;
                break;
            }
            case LOAD_DEREF: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_deref:
#endif
                if (call_stack_.empty() || instr.args[0] < 0) {
                    raise_space_error("UndefinedName", "LOAD_DEREF outside function", instr.line);
                }
                const auto index = static_cast<std::size_t>(instr.args[0]);
                const auto& cells = call_stack_.back().closure_cells;
                if (!cells || !PyList_Check(cells.ptr())
                    || index >= static_cast<std::size_t>(PyList_GET_SIZE(cells.ptr()))) {
                    raise_space_error("UndefinedName", "undefined closure cell", instr.line);
                }
                stack_.push_back(Value::from_python(
                    pybind11::handle(PyList_GET_ITEM(cells.ptr(), static_cast<Py_ssize_t>(index)))
                ));
                ++ip;
                break;
            }
            case MAKE_CLOSURE:
            case MAKE_CLOSURE_SIG:
            case MAKE_CLOSURE_KWONLY:
            case MAKE_CLOSURE_ARGS:
            case MAKE_CLOSURE_POSONLY:
            {
#if defined(__GNUC__) || defined(__clang__)
            op_make_closure:
            op_make_closure_sig:
            op_make_closure_kwonly:
            op_make_closure_args:
            op_make_closure_posonly:
#endif
                const auto func_id = instr.args[0];
                if (funcs_.find(func_id) == funcs_.end()) {
                    raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id), instr.line);
                }
                const auto cell_count = static_cast<std::size_t>(instr.args[1]);
                if (instr.op == MAKE_CLOSURE) {
                    pybind11::list cells(cell_count);
                    for (std::size_t index = cell_count; index > 0; --index) {
                        cells[index - 1] = pop("closure cell").to_python();
                    }
                    const auto closure_type = pybind11::reinterpret_borrow<pybind11::object>(closure_type_);
                    stack_.push_back(Value::from_python(closure_type(func_id, cells, instr.args[2])));
                    ++ip;
                    break;
                }
                if (instr.op == MAKE_CLOSURE_KWONLY) {
                    const auto positional_count = static_cast<std::size_t>(instr.args[2]);
                    const auto keyword_only_count = static_cast<std::size_t>(instr.args[3]);
                    const auto positional_default_count = static_cast<std::size_t>(instr.args[4]);
                    const auto keyword_default_count = static_cast<std::size_t>(instr.args[5]);
                    if (positional_default_count > positional_count) {
                        raise_space_error("RuntimeError", "closure positional defaults exceed parameter count", instr.line);
                    }
                    std::vector<std::pair<std::int64_t, pybind11::object>> keyword_defaults(keyword_default_count);
                    for (std::size_t index = keyword_default_count; index > 0; --index) {
                        auto value = pop("keyword-only default value").to_python();
                        const auto name_id = pop("keyword-only default name").to_python().cast<std::int64_t>();
                        keyword_defaults[index - 1] = {name_id, value};
                    }
                    std::vector<pybind11::object> positional_defaults(positional_default_count);
                    for (std::size_t index = positional_default_count; index > 0; --index) {
                        positional_defaults[index - 1] = pop("closure default").to_python();
                    }
                    pybind11::list parameter_names(positional_count + keyword_only_count);
                    for (std::size_t index = static_cast<std::size_t>(parameter_names.size()); index > 0; --index) {
                        const auto name_id = pop("closure parameter name").to_python().cast<std::int64_t>();
                        parameter_names[index - 1] = pybind11::str(name(name_id));
                    }
                    pybind11::dict defaults;
                    for (std::size_t index = 0; index < positional_default_count; ++index) {
                        const auto parameter_index = positional_count - positional_default_count + index;
                        defaults[pybind11::reinterpret_borrow<pybind11::object>(parameter_names[parameter_index])] =
                            positional_defaults[index];
                    }
                    for (const auto& entry : keyword_defaults) {
                        defaults[pybind11::str(name(entry.first))] = entry.second;
                    }
                    pybind11::list cells(cell_count);
                    for (std::size_t index = cell_count; index > 0; --index) {
                        cells[index - 1] = pop("closure cell").to_python();
                    }
                    const auto closure_type = pybind11::reinterpret_borrow<pybind11::object>(closure_type_);
                    stack_.push_back(
                        Value::from_python(closure_type(func_id, cells, parameter_names, defaults, positional_count))
                    );
                    ++ip;
                    break;
                }
                if (instr.op == MAKE_CLOSURE_ARGS || instr.op == MAKE_CLOSURE_POSONLY) {
                    const bool has_posonly = instr.op == MAKE_CLOSURE_POSONLY;
                    const auto positional_only_count =
                        has_posonly ? static_cast<std::size_t>(instr.args[2]) : 0;
                    const auto positional_count =
                        static_cast<std::size_t>(instr.args[has_posonly ? 3 : 2]);
                    const auto keyword_only_count =
                        static_cast<std::size_t>(instr.args[has_posonly ? 4 : 3]);
                    const auto positional_default_count =
                        static_cast<std::size_t>(instr.args[has_posonly ? 5 : 4]);
                    const auto keyword_default_count =
                        static_cast<std::size_t>(instr.args[has_posonly ? 6 : 5]);
                    const auto varargs_index = has_posonly ? 7 : 6;
                    const auto kwargs_index = has_posonly ? 8 : 7;
                    const bool has_varargs = instr.args[varargs_index] == 1;
                    const bool has_kwargs = instr.args[kwargs_index] == 1;
                    if (instr.args[varargs_index] > 1 || instr.args[kwargs_index] > 1
                        || positional_only_count > positional_count
                        || positional_default_count > positional_count
                        || keyword_default_count > keyword_only_count) {
                        raise_space_error("RuntimeError", "invalid variadic closure signature", instr.line);
                    }
                    std::int64_t kwarg_name_id = -1;
                    std::int64_t vararg_name_id = -1;
                    if (has_kwargs) {
                        kwarg_name_id = pop("kwarg name").to_python().cast<std::int64_t>();
                    }
                    if (has_varargs) {
                        vararg_name_id = pop("vararg name").to_python().cast<std::int64_t>();
                    }
                    std::vector<std::pair<std::int64_t, pybind11::object>> keyword_defaults(keyword_default_count);
                    for (std::size_t index = keyword_default_count; index > 0; --index) {
                        auto value = pop("keyword-only default value").to_python();
                        const auto name_id = pop("keyword-only default name").to_python().cast<std::int64_t>();
                        keyword_defaults[index - 1] = {name_id, value};
                    }
                    std::vector<pybind11::object> positional_defaults(positional_default_count);
                    for (std::size_t index = positional_default_count; index > 0; --index) {
                        positional_defaults[index - 1] = pop("closure default").to_python();
                    }
                    pybind11::list parameter_names(positional_count + keyword_only_count);
                    for (std::size_t index = static_cast<std::size_t>(parameter_names.size()); index > 0; --index) {
                        const auto name_id = pop("closure parameter name").to_python().cast<std::int64_t>();
                        parameter_names[index - 1] = pybind11::str(name(name_id));
                    }
                    pybind11::dict defaults;
                    for (std::size_t index = 0; index < positional_default_count; ++index) {
                        const auto parameter_index = positional_count - positional_default_count + index;
                        defaults[pybind11::reinterpret_borrow<pybind11::object>(parameter_names[parameter_index])] =
                            positional_defaults[index];
                    }
                    for (const auto& entry : keyword_defaults) {
                        defaults[pybind11::str(name(entry.first))] = entry.second;
                    }
                    pybind11::list cells(cell_count);
                    for (std::size_t index = cell_count; index > 0; --index) {
                        cells[index - 1] = pop("closure cell").to_python();
                    }
                    const auto closure_type = pybind11::reinterpret_borrow<pybind11::object>(closure_type_);
                    stack_.push_back(Value::from_python(
                        closure_type(
                            func_id,
                            cells,
                            parameter_names,
                            defaults,
                            positional_count,
                            has_varargs ? pybind11::cast(name(vararg_name_id)) : pybind11::none(),
                            has_kwargs ? pybind11::cast(name(kwarg_name_id)) : pybind11::none(),
                            positional_only_count
                        )
                    ));
                    ++ip;
                    break;
                }
                const auto parameter_count = static_cast<std::size_t>(instr.args[2]);
                const auto default_count = static_cast<std::size_t>(instr.args[3]);
                if (default_count > parameter_count) {
                    raise_space_error("RuntimeError", "closure default count exceeds parameter count", instr.line);
                }
                std::vector<pybind11::object> default_values(default_count);
                for (std::size_t index = default_count; index > 0; --index) {
                    default_values[index - 1] = pop("closure default").to_python();
                }
                pybind11::list parameter_names(parameter_count);
                for (std::size_t index = parameter_count; index > 0; --index) {
                    parameter_names[index - 1] = pybind11::str(name(pop("closure parameter name").to_python().cast<std::int64_t>()));
                }
                pybind11::dict defaults;
                for (std::size_t index = 0; index < default_count; ++index) {
                    const auto parameter_index = parameter_count - default_count + index;
                    defaults[pybind11::reinterpret_borrow<pybind11::object>(parameter_names[parameter_index])] =
                        default_values[index];
                }
                pybind11::list cells(cell_count);
                for (std::size_t index = cell_count; index > 0; --index) {
                    cells[index - 1] = pop("closure cell").to_python();
                }
                const auto closure_type = pybind11::reinterpret_borrow<pybind11::object>(closure_type_);
                stack_.push_back(Value::from_python(closure_type(func_id, cells, parameter_names, defaults)));
                ++ip;
                break;
            }
            case RET: {
#if defined(__GNUC__) || defined(__clang__)
            op_ret:
#endif
                auto value = pop("return value");
                if (call_stack_.empty()) {
                    return value.to_python();
                }
                const auto return_ip = call_stack_.back().return_ip;
                recycle_frame(std::move(call_stack_.back()));
                call_stack_.pop_back();
                stack_.push_back(std::move(value));
                ip = return_ip;
                break;
            }
            case PUSH_INT:
#if defined(__GNUC__) || defined(__clang__)
            op_push_int:
#endif
                stack_.emplace_back(instr.args[0]);
                ++ip;
                break;
            case PUSH_NONE:
#if defined(__GNUC__) || defined(__clang__)
            op_push_none:
#endif
                stack_.emplace_back();
                ++ip;
                break;
            case OP: {
#if defined(__GNUC__) || defined(__clang__)
            op_operation:
#endif
                const auto right = pop("rhs");
                const auto left = pop("lhs");
                if (instr.args[0] < 1 || instr.args[0] > 17) {
                    raise_space_error("ParseError", "unsupported op_id " + std::to_string(instr.args[0]));
                }
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(
                        instr.args[0],
                        left,
                        right,
                        bit_length_name_,
                        sandbox->max_power_exp,
                        sandbox->max_seq_len,
                        sandbox->max_int_bits
                    );
                }
                auto computed = numeric_binary(instr.args[0], left, right);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }
            case STACK:
#if defined(__GNUC__) || defined(__clang__)
            op_stack:
#endif
                switch (instr.args[0]) {
                    case 1:
                        if (stack_.empty()) {
                            raise_space_error("StackUnderflow", "dup requires 1 value");
                        }
                        stack_.push_back(stack_.back());
                        break;
                    case 2: {
                        if (stack_.size() < 2) {
                            raise_space_error("StackUnderflow", "swap requires 2 values");
                        }
                        const auto first = pop("swap");
                        const auto second = pop("swap");
                        stack_.push_back(first);
                        stack_.push_back(second);
                        break;
                    }
                    case 3:
                        if (stack_.empty()) {
                            raise_space_error("StackUnderflow", "drop requires 1 value");
                        }
                        stack_.pop_back();
                        break;
                    case 4:
                        if (stack_.size() < 2) {
                            raise_space_error("StackUnderflow", "over requires 2 values");
                        }
                        stack_.push_back(stack_[stack_.size() - 2]);
                        break;
                    case 5: {
                        if (stack_.size() < 3) {
                            raise_space_error("StackUnderflow", "rot requires 3 values");
                        }
                        const auto c = pop("rot");
                        const auto b = pop("rot");
                        const auto a = pop("rot");
                        stack_.push_back(b);
                        stack_.push_back(c);
                        stack_.push_back(a);
                        break;
                    }
                    default:
                        raise_space_error("ParseError", "unsupported stack op " + std::to_string(instr.args[0]));
                }
                ++ip;
                break;
            case JMP:
#if defined(__GNUC__) || defined(__clang__)
            op_jmp:
#endif
                if (instr.args[0] < 0 || instr.args[0] >= static_cast<std::int64_t>(instrs_.size())) {
                    raise_space_error(
                        "JumpOutOfRange",
                        "jump target " + std::to_string(instr.args[0]) + " out of range"
                    );
                }
                ip = instr.args[0];
                break;
            case JZ:
            case JNZ: {
#if defined(__GNUC__) || defined(__clang__)
            op_jz:
            op_jnz:
#endif
                if (instr.args[0] < 0 || instr.args[0] >= static_cast<std::int64_t>(instrs_.size())) {
                    raise_space_error(
                        "JumpOutOfRange",
                        "jump target " + std::to_string(instr.args[0]) + " out of range"
                    );
                }
                const Value condition_value = pop("condition");
                bool condition = false;
                if (condition_value.tag == Value::Tag::INT) {
                    condition = condition_value.data.i != 0;
                } else {
                    condition = condition_value.truthy();
                }
                const bool jump = instr.op == JZ ? !condition : condition;
                ip = jump ? instr.args[0] : ip + 1;
                break;
            }
            case SETUP_WITH:
#if defined(__GNUC__) || defined(__clang__)
            op_setup_with:
#endif
                (void)pop("context manager");
                ++ip;
                break;
            case RAISE: {
#if defined(__GNUC__) || defined(__clang__)
            op_raise:
#endif
                auto exception = pop("exception").to_python();
                if (!PyExceptionInstance_Check(exception.ptr())) {
                    PyErr_SetString(PyExc_RuntimeError, pybind11::str(exception).cast<std::string>().c_str());
                } else {
                    PyErr_SetObject(
                        reinterpret_cast<PyObject*>(Py_TYPE(exception.ptr())),
                        exception.ptr()
                    );
                }
                throw pybind11::error_already_set();
            }
            case TRY: {
#if defined(__GNUC__) || defined(__clang__)
            op_try:
#endif
                const auto catch_ip = instr.args[0];
                const auto finally_ip = instr.args[1];
                for (const auto target : {catch_ip, finally_ip}) {
                    if (target != 0 && (target < 0 || target >= static_cast<std::int64_t>(instrs_.size()))) {
                        raise_space_error(
                            "JumpOutOfRange",
                            "try target " + std::to_string(target) + " out of range",
                            instr.line
                        );
                    }
                }
                auto end_ip = ip + 1;
                for (const auto& entry : try_table_) {
                    if (std::get<0>(entry) == ip) {
                        end_ip = std::get<1>(entry);
                        break;
                    }
                }
                try_stack_.push_back(TryFrame{
                    catch_ip,
                    finally_ip,
                    end_ip,
                    end_ip,
                    call_stack_.size(),
                    stack_.size(),
                });
                ++ip;
                break;
            }
            case END_TRY: {
#if defined(__GNUC__) || defined(__clang__)
            op_end_try:
#endif
                if (try_stack_.empty()) {
                    raise_space_error("ParseError", "END_TRY without TRY");
                }
                auto& frame = try_stack_.back();
                if (frame.stage == TryFrame::Stage::BODY || frame.stage == TryFrame::Stage::CATCH) {
                    if (frame.stage == TryFrame::Stage::CATCH) {
                        frame.exception = pybind11::none();
                    }
                    if (frame.finally_ip != 0) {
                        frame.stage = TryFrame::Stage::FINALLY;
                        frame.saved_ip = frame.end_ip;
                        ip = frame.finally_ip;
                    } else {
                        ip = frame.end_ip;
                        try_stack_.pop_back();
                    }
                } else {
                    const auto exception = frame.exception;
                    const auto saved_ip = frame.saved_ip;
                    try_stack_.pop_back();
                    if (!exception.is_none()) {
                        raise_exception(exception);
                    }
                    ip = saved_ip;
                }
                break;
            }
            case HALT:
#if defined(__GNUC__) || defined(__clang__)
            op_halt:
#endif
                if (stack_.empty()) {
                    return pybind11::none();
                }
                return pop("halt result").to_python();
            default:
                throw pybind11::value_error("opcode is not implemented by the native VM yet");
        }
        } catch (pybind11::error_already_set& exception) {
            if constexpr (Sandboxed) {
                if (!PyErr_GivenExceptionMatches(exception.type().ptr(), PyExc_Exception)) {
                    throw;
                }
            }
            const auto value = pybind11::reinterpret_borrow<pybind11::object>(exception.value());
            dispatch_exception(value);
        } catch (const pybind11::builtin_exception& exception) {
            exception.set_error();
            pybind11::error_already_set python_exception;
            const auto value = pybind11::reinterpret_borrow<pybind11::object>(python_exception.value());
            dispatch_exception(value);
        }
    }
    if (ip < 0) {
        throw pybind11::value_error("instruction pointer out of range");
    }
    return pybind11::none();
}

pybind11::list VM::stack() const {
    pybind11::list result;
    for (const auto& value : stack_) {
        result.append(value.to_python());
    }
    return result;
}

pybind11::dict VM::globals() const {
    return globals_;
}

}  // namespace spacelang
