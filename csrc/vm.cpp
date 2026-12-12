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
    PUSH_INT = 1,
    LOAD_LOCAL = 2,
    STORE_LOCAL = 3,
    LOAD_GLOBAL = 4,
    STORE_GLOBAL = 5,
    OP = 6,
    CALL_USER = 7,
    CALL_BUILTIN = 8,
    CALL_METHOD = 9,
    JMP = 10,
    JZ = 11,
    JNZ = 12,
    STACK = 13,
    INDEX = 14,
    PUSH_STR = 15,
    RET = 16,
    DEF = 17,
    PUSH_NONE = 18,
    GET_ATTR = 19,
    STORE_ATTR = 20,
    STORE_INDEX = 21,
    GET_ITER = 22,
    FOR_ITER = 23,
    BUILD_LIST = 24,
    BUILD_TUPLE = 25,
    BUILD_DICT = 26,
    BUILD_SET = 27,
    BUILD_SLICE = 28,
    CONCAT = 29,
    UNPACK_SEQUENCE = 30,
    LIST_EXTEND = 31,
    DICT_MERGE = 32,
    DICT_UPDATE = 33,
    UNARY_INVERT = 34,
    CALL_OBJ = 35,
    CALL_OBJ_KW = 36,
    CALL_OBJ_EX = 37,
    CALL_BUILTIN_KW = 38,
    CALL_BUILTIN_EX = 39,
    MAKE_CLOSURE = 40,
    CELLIFY = 41,
    LOAD_CELL_REF = 42,
    LOAD_DEREF = 43,
    IMPORT = 44,
    TRY = 45,
    END_TRY = 46,
    RAISE = 47,
    HALT = 48,
};

constexpr std::int64_t kMaxOpcode = HALT;
constexpr std::int64_t kMaxBinOpId = 22;
constexpr std::int64_t kClosureFlagVarargs = 1;
constexpr std::int64_t kClosureFlagKwargs = 2;
constexpr std::int64_t kClosureFlagLegacy = 4;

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
                    identical = left.data.f == right.data.f
                        && std::signbit(left.data.f) == std::signbit(right.data.f);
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
                        && PyLong_CheckExact(left.data.obj)) {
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
        case 18:
            result = PyNumber_Lshift(left_object.ptr(), right_object.ptr());
            break;
        case 19:
            result = PyNumber_Rshift(left_object.ptr(), right_object.ptr());
            break;
        case 20:
            result = PyNumber_And(left_object.ptr(), right_object.ptr());
            break;
        case 21:
            result = PyNumber_Or(left_object.ptr(), right_object.ptr());
            break;
        case 22:
            result = PyNumber_Xor(left_object.ptr(), right_object.ptr());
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

pybind11::object intern_unicode(const char* text) {
    PyObject* raw = PyUnicode_InternFromString(text);
    if (raw == nullptr) {
        throw pybind11::error_already_set();
    }
    return pybind11::reinterpret_steal<pybind11::object>(raw);
}

pybind11::tuple make_py_tuple(const std::vector<pybind11::object>& values) {
    pybind11::tuple result(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        Py_INCREF(values[index].ptr());
        PyTuple_SET_ITEM(result.ptr(), static_cast<Py_ssize_t>(index), values[index].ptr());
    }
    return result;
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

struct RunGuard {
    bool& active;
    explicit RunGuard(bool& flag) : active(flag) {
        if (active) {
            throw pybind11::value_error("VM is already executing (re-entrant invocation is unsupported)");
        }
        active = true;
    }
    ~RunGuard() {
        active = false;
    }
};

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
        if (char_at(i) != '%') {
            ++i;
            continue;
        }
        if (i + 1 < len && char_at(i + 1) == '%') {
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
        if (i < len && char_at(i) == '*') {
            ++i;
            check_star_arg(arg_idx, "width");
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
        }
        if (i < len && char_at(i) == '.') {
            ++i;
            if (i < len && char_at(i) == '*') {
                ++i;
                check_star_arg(arg_idx, "precision");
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
            }
        }
        while (i < len && (char_at(i) == 'h' || char_at(i) == 'l' || char_at(i) == 'L')) {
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
    const std::vector<pybind11::object>& positional,
    const pybind11::dict* keywords,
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
        } else if (keywords != nullptr && keywords->contains(kw_name)) {
            arg_obj = (*keywords)[kw_name].ptr();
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
        } else if (keywords != nullptr && keywords->contains("tabsize")) {
            arg_obj = (*keywords)["tabsize"].ptr();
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
        } else if (keywords != nullptr && keywords->contains("count")) {
            count_obj = (*keywords)["count"].ptr();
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
        || ((method_name == "update" || method_name == "union") && (PyDict_Check(recv) || PyAnySet_Check(recv)))) {
        const Py_ssize_t recv_len = PyObject_Size(recv);
        if (recv_len < 0) {
            PyErr_Clear();
        } else {
            std::size_t total = static_cast<std::size_t>(recv_len);
            for (const auto& arg : positional) {
                const Py_ssize_t other_len = PyObject_Size(arg.ptr());
                if (other_len < 0) {
                    PyErr_Clear();
                    continue;
                }
                const std::size_t uother = static_cast<std::size_t>(other_len);
                if (uother > max_seq_len || total > max_seq_len - uother) {
                    throw SandboxAbort("resource_limit", "container growth exceeds sandbox limit");
                }
                total += uother;
            }
            if (keywords != nullptr && PyDict_Check(recv)) {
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
    const std::vector<pybind11::object>& positional,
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
                const Py_ssize_t len = PyObject_Size(first);
                if (len < 0) {
                    PyErr_Clear();
                } else if (static_cast<std::size_t>(len) > max_seq_len) {
                    throw SandboxAbort("resource_limit", "bytes allocation exceeds sandbox limit");
                }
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
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyDict_Type)
        || ctor_ptr == reinterpret_cast<PyObject*>(&PyUnicode_Type)) {
        if (!positional.empty()) {
            const Py_ssize_t len = PyObject_Size(positional[0].ptr());
            if (len < 0) {
                PyErr_Clear();
            } else if (static_cast<std::size_t>(len) > max_seq_len) {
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

constexpr std::int64_t kDenseTableLimit = 65536;

// RAII buffer for PEP 590 Vectorcall with PY_VECTORCALL_ARGUMENTS_OFFSET.
// Reserves buf[0] as CPython's scratch slot so args[-1] is always valid memory;
// destructor decrefs only owned slots [1, owned_end).
struct VectorcallArgs {
    static constexpr std::size_t kStackSlots = 10;
    PyObject* stack_buf[kStackSlots];
    std::vector<PyObject*> heap_buf;
    PyObject** buf = stack_buf;
    std::size_t owned_end = 1;

    explicit VectorcallArgs(std::size_t total_slots) {
        if (total_slots > kStackSlots) {
            heap_buf.resize(total_slots, nullptr);
            buf = heap_buf.data();
        }
        buf[0] = nullptr;
    }

    ~VectorcallArgs() {
        for (std::size_t index = 1; index < owned_end; ++index) {
            Py_XDECREF(buf[index]);
        }
    }

    VectorcallArgs(const VectorcallArgs&) = delete;
    VectorcallArgs& operator=(const VectorcallArgs&) = delete;
};

struct VectorcallBorrowedArgs {
    static constexpr std::size_t kStackSlots = 10;
    PyObject* stack_buf[kStackSlots];
    std::vector<PyObject*> heap_buf;
    PyObject** buf = stack_buf;

    explicit VectorcallBorrowedArgs(std::size_t total_slots) {
        if (total_slots > kStackSlots) {
            heap_buf.resize(total_slots, nullptr);
            buf = heap_buf.data();
        }
        buf[0] = nullptr;
    }

    VectorcallBorrowedArgs(const VectorcallBorrowedArgs&) = delete;
    VectorcallBorrowedArgs& operator=(const VectorcallBorrowedArgs&) = delete;
};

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
        std::size(expected) == static_cast<std::size_t>(HALT) + 1,
        "expected arg count table must cover every Opcode"
    );

    const auto source = program.attr("instrs").cast<pybind11::sequence>();
    instrs_.reserve(static_cast<std::size_t>(source.size()));
    std::vector<std::int64_t> raw_args;
    for (const auto item : source) {
        Instr instr;
        const auto opcode = item.attr("op").cast<std::int64_t>();
        if (opcode < 0 || opcode > kMaxOpcode) {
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
        if (instr.op == PUSH_STR
            ? (raw_args.empty() || raw_args[0] < 0 || raw_args[0] > 1000
                || raw_args.size() != static_cast<std::size_t>(raw_args[0]) + 1)
            : raw_args.size() != expected[instr.op]) {
            throw pybind11::value_error("invalid native VM instruction shape");
        }
        for (std::size_t index = 0; index < raw_args.size(); ++index) {
            if (!(instr.op == PUSH_INT && index == 0) && raw_args[index] < 0) {
                throw pybind11::value_error("native VM arguments must be non-negative");
            }
            if (instr.op == PUSH_STR && index > 0 && raw_args[index] > 65535) {
                throw pybind11::value_error("native VM string code point exceeds MAX_LINE");
            }
        }
        if (instr.op == PUSH_STR) {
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
        instrs_.push_back(instr);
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
        dense_name_present_.assign(dense_size, false);
        dense_name_objects_.resize(dense_size);
    }
    for (auto& entry : loaded_names) {
        if (entry.first >= 0 && entry.first < kDenseTableLimit) {
            const auto idx = static_cast<std::size_t>(entry.first);
            dense_names_[idx] = std::move(entry.second);
            dense_name_present_[idx] = true;
        } else {
            sparse_names_.emplace(entry.first, std::move(entry.second));
        }
    }

    const auto source_funcs = program.attr("funcs").cast<pybind11::dict>();
    std::int64_t max_dense_func_id = -1;
    std::vector<std::pair<std::int64_t, FuncBounds>> loaded_funcs;
    loaded_funcs.reserve(static_cast<std::size_t>(source_funcs.size()));
    for (const auto item : source_funcs) {
        const auto func_id = pybind11::cast<std::int64_t>(item.first);
        const auto bounds = item.second.cast<pybind11::sequence>();
        const FuncBounds fb{bounds[0].cast<std::int64_t>(), bounds[1].cast<std::int64_t>()};
        if (func_id >= 0 && func_id < kDenseTableLimit && func_id > max_dense_func_id) {
            max_dense_func_id = func_id;
        }
        loaded_funcs.emplace_back(func_id, fb);
    }
    if (max_dense_func_id >= 0) {
        dense_funcs_.resize(static_cast<std::size_t>(max_dense_func_id) + 1);
    }
    for (const auto& entry : loaded_funcs) {
        if (entry.first >= 0 && entry.first < kDenseTableLimit) {
            dense_funcs_[static_cast<std::size_t>(entry.first)] = entry.second;
        } else {
            sparse_funcs_[entry.first] = entry.second;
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
    constexpr std::size_t kTotalBuiltinSlots = 31;
    builtins_.resize(kTotalBuiltinSlots);
    for (std::size_t idx = 0; idx < std::size(builtin_names); ++idx) {
        builtins_[idx] = builtins_module.attr(builtin_names[idx]);
    }
    const auto builtins_py = pybind11::module_::import("spacelang.builtins_py");
    builtins_[13] = builtins_py.attr("_builtin_callable");

    for (std::size_t idx = 0; idx < dense_names_.size(); ++idx) {
        if (dense_name_present_[idx]) {
            dense_name_objects_[idx] = intern_unicode(dense_names_[idx].c_str());
        }
    }
    sparse_name_objects_.reserve(sparse_names_.size());
    for (const auto& entry : sparse_names_) {
        sparse_name_objects_.emplace(entry.first, intern_unicode(entry.second.c_str()));
    }
    cell_value_name_ = intern_unicode("value");
    cell_initialized_name_ = intern_unicode("initialized");
    bit_length_name_ = intern_unicode("bit_length");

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

bool VM::is_cell(const Value& value) const {
    if (value.tag != Value::Tag::PYOBJ) {
        return false;
    }
    PyObject* object = value.data.obj;
    if (reinterpret_cast<PyObject*>(Py_TYPE(object)) == cell_type_.ptr()) {
        return true;
    }
    const int result = PyObject_IsInstance(object, cell_type_.ptr());
    if (result < 0) {
        throw pybind11::error_already_set();
    }
    return result != 0;
}

const VM::FuncBounds* VM::find_func(std::int64_t func_id) const noexcept {
    if (func_id >= 0 && static_cast<std::size_t>(func_id) < dense_funcs_.size()) {
        const auto& bounds = dense_funcs_[static_cast<std::size_t>(func_id)];
        return bounds.entry >= 0 ? &bounds : nullptr;
    }
    const auto found = sparse_funcs_.find(func_id);
    return found != sparse_funcs_.end() ? &found->second : nullptr;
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
    if (name_id >= 0 && static_cast<std::size_t>(name_id) < dense_names_.size()
        && dense_name_present_[static_cast<std::size_t>(name_id)]) {
        return dense_names_[static_cast<std::size_t>(name_id)];
    }
    const auto found = sparse_names_.find(name_id);
    if (found == sparse_names_.end()) {
        raise_space_error("UndefinedName", "unknown name id " + std::to_string(name_id));
    }
    return found->second;
}

PyObject* VM::name_object(std::int64_t name_id) const {
    if (name_id >= 0 && static_cast<std::size_t>(name_id) < dense_name_objects_.size()) {
        PyObject* ptr = dense_name_objects_[static_cast<std::size_t>(name_id)].ptr();
        if (ptr != nullptr) {
            return ptr;
        }
    }
    const auto found = sparse_name_objects_.find(name_id);
    if (found == sparse_name_objects_.end()) {
        raise_space_error("UndefinedName", "unknown name id " + std::to_string(name_id));
    }
    return found->second.ptr();
}

VM::Frame VM::make_frame(std::int64_t return_ip, std::size_t local_count,
                         std::size_t stack_depth,
                         pybind11::object cells) {
    Frame frame;
    frame.return_ip = return_ip;
    frame.stack_depth = stack_depth;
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

pybind11::object VM::closure_field(PyObject* closure, ClosureField field) const {
    PyObject* value = PyObject_GetAttr(
        closure,
        closure_fields_[static_cast<std::size_t>(field)].ptr()
    );
    if (value == nullptr) {
        throw pybind11::error_already_set();
    }
    return pybind11::reinterpret_steal<pybind11::object>(value);
}

void VM::raise_space_error(const char* type, const std::string& message, std::int32_t line) const {
    const auto error_type = errors_module_.attr(type);
    const auto exception = error_type(line, current_ip_, message);
    PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(exception.ptr())), exception.ptr());
    throw pybind11::error_already_set();
}

pybind11::object VM::builtin(std::int64_t func_id) {
    if (func_id >= 0 && func_id < static_cast<std::int64_t>(builtins_.size())) {
        auto& slot = builtins_[static_cast<std::size_t>(func_id)];
        if (slot) {
            return slot;
        }
        static constexpr std::pair<const char*, const char*> kModuleBuiltins[] = {
            {"math", "sqrt"}, {"math", "sin"}, {"math", "cos"},
            {"math", "tan"}, {"math", "floor"}, {"math", "ceil"},
            {"math", "fabs"}, {"math", "exp"}, {"math", "log"},
            {"random", "random"}, {"random", "randint"},
            {"os", "system"}, {"re", "compile"}, {"sys", "exit"},
        };
        constexpr std::int64_t kModuleBuiltinBase = 17;
        const auto offset = static_cast<std::size_t>(func_id - kModuleBuiltinBase);
        if (func_id >= kModuleBuiltinBase && offset < std::size(kModuleBuiltins)) {
            slot = pybind11::module_::import(kModuleBuiltins[offset].first)
                       .attr(kModuleBuiltins[offset].second);
            return slot;
        }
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
            || (func_id >= 26 && func_id <= 30)) {
            throw SandboxAbort("unsafe_operation", "builtin " + std::to_string(func_id) + " is disallowed in sandbox");
        }
    }
    return builtin(func_id);
}

pybind11::object VM::run() {
    RunGuard run_guard{running_};
    return run_impl<false>(0, nullptr);
}

pybind11::dict VM::execute_sandboxed(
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
) {
    RunGuard run_guard{running_};
    SandboxContext sandbox;
    sandbox.max_steps = max_steps;
    sandbox.max_power_exp = max_power_exp;
    sandbox.max_seq_len = max_seq_len;
    sandbox.max_int_bits = max_int_bits;
    sandbox.record_calls = record_calls;
    sandbox.import_override = std::move(import_override);
    sandbox.format_validator = std::move(format_validator);
    if (std::isfinite(max_seconds) && max_seconds > 0.0) {
        const double clamped_seconds = std::min(max_seconds, 3600.0);
        sandbox.has_deadline = true;
        sandbox.deadline = std::chrono::steady_clock::now()
            + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::duration<double>(clamped_seconds)
            );
    }
    populate_sandbox_overrides(std::move(builtin_overrides), sandbox);
    StepsGuard steps_guard{last_steps_, sandbox.steps};
    pybind11::object result = run_impl<true>(start_ip, &sandbox);
    check_sandbox_pyobj_size(result.ptr(), bit_length_name_.ptr(), sandbox.max_seq_len, sandbox.max_int_bits);
    pybind11::dict report;
    report["result"] = std::move(result);
    report["steps"] = sandbox.steps;
    report["recorded_calls"] = sandbox.recorded_calls;
    return report;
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
    if (running_) {
        throw pybind11::value_error("VM is already executing (re-entrant invocation is unsupported)");
    }
    stack_.clear();
    call_stack_.clear();
    try_stack_.clear();
    current_ip_ = 0;
    last_steps_ = 0;
    return execute_sandboxed(
        0,
        max_steps,
        std::move(builtin_overrides),
        record_calls,
        max_power_exp,
        max_seq_len,
        max_seconds,
        max_int_bits,
        std::move(import_override),
        std::move(format_validator)
    );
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
    if (running_) {
        throw pybind11::value_error("VM is already executing (re-entrant invocation is unsupported)");
    }
    const FuncBounds* found = find_func(func_id);
    if (found == nullptr) {
        raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id));
    }
    if (instrs_.empty() || instrs_.back().op != HALT) {
        Instr halt_instr;
        halt_instr.op = HALT;
        halt_instr.line = 0;
        instrs_.push_back(halt_instr);
    }
    const auto halt_ip = static_cast<std::int64_t>(instrs_.size()) - 1;
    stack_.clear();
    call_stack_.clear();
    try_stack_.clear();
    current_ip_ = found->entry;
    last_steps_ = 0;

    const std::size_t arg_count = static_cast<std::size_t>(args.size());
    pybind11::object cells_obj = closure_cells.is_none() ? pybind11::object() : closure_cells;
    Frame frame = make_frame(halt_ip, arg_count, 0, std::move(cells_obj));
    for (std::size_t idx = 0; idx < arg_count; ++idx) {
        frame.locals[idx] = Value::from_python(args[static_cast<pybind11::ssize_t>(idx)]);
    }
    call_stack_.push_back(std::move(frame));

    return execute_sandboxed(
        found->entry,
        max_steps,
        std::move(builtin_overrides),
        false,
        max_power_exp,
        max_seq_len,
        max_seconds,
        max_int_bits,
        std::move(import_override),
        std::move(format_validator)
    );
}

std::vector<pybind11::object> VM::pop_positional_args(std::int64_t count) {
    const auto n = static_cast<std::size_t>(count);
    if (stack_.size() < n) {
        raise_space_error("StackUnderflow", "stack underflow while popping call argument");
    }
    const std::size_t start = stack_.size() - n;
    std::vector<pybind11::object> values;
    values.reserve(n);
    for (std::size_t index = 0; index < n; ++index) {
        values.push_back(stack_[start + index].to_python());
    }
    stack_.resize(start);
    return values;
}

pybind11::dict VM::pop_keyword_args(std::int64_t count, std::int32_t line) {
    pybind11::dict keywords;
    std::vector<std::pair<std::string, pybind11::object>> items;
    items.reserve(static_cast<std::size_t>(count));
    for (std::int64_t index = 0; index < count; ++index) {
        const auto value = pop("keyword value").to_python();
        const auto name_id = pop("keyword name").to_python().cast<std::int64_t>();
        items.emplace_back(name(name_id), value);
    }
    for (auto item = items.rbegin(); item != items.rend(); ++item) {
        const auto& key = item->first;
        const auto py_key = pybind11::str(key);
        if (keywords.contains(py_key)) {
            raise_space_error("TypeError", "multiple values for keyword '" + key + "'", line);
        }
        keywords[py_key] = item->second;
    }
    return keywords;
}

void VM::pop_expanded_args(
    std::vector<pybind11::object>& positional_values,
    pybind11::dict& keywords,
    std::int32_t line
) {
    const auto keyword_object = pop("keyword arguments").to_python();
    const auto positional_object = pop("positional arguments").to_python();
    if (!PyDict_Check(keyword_object.ptr()) || !PyList_Check(positional_object.ptr())) {
        raise_space_error("TypeError", "invalid expanded call arguments", line);
    }
    keywords = pybind11::reinterpret_borrow<pybind11::dict>(keyword_object);
    const Py_ssize_t pos_len = PyList_GET_SIZE(positional_object.ptr());
    positional_values.reserve(static_cast<std::size_t>(pos_len));
    for (Py_ssize_t idx = 0; idx < pos_len; ++idx) {
        positional_values.push_back(
            pybind11::reinterpret_borrow<pybind11::object>(PyList_GET_ITEM(positional_object.ptr(), idx))
        );
    }
}

template <bool Sandboxed>
bool VM::invoke_callable_object(
    const pybind11::object& callable,
    const std::vector<pybind11::object>& positional_values,
    const pybind11::dict* keywords,
    std::int32_t line,
    bool record_call,
    std::int64_t& ip,
    SandboxContext* sandbox
) {
    const bool has_keywords = (keywords != nullptr && !keywords->empty());
    bool is_closure = (reinterpret_cast<PyObject*>(Py_TYPE(callable.ptr())) == closure_type_.ptr());
    if (!is_closure) {
        const int inst = PyObject_IsInstance(callable.ptr(), closure_type_.ptr());
        if (inst < 0) {
            throw pybind11::error_already_set();
        }
        is_closure = (inst != 0);
    }
    if (is_closure) {
        if constexpr (Sandboxed) {
            if (call_stack_.size() >= sandbox->max_call_depth) {
                throw SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit");
            }
        }
        PyObject* closure_ptr = callable.ptr();
        const auto func_id_value = closure_field(closure_ptr, ClosureField::FuncId).cast<std::int64_t>();
        const FuncBounds* function = find_func(func_id_value);
        if (function == nullptr) {
            raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id_value));
        }
        const auto parameter_names_value = closure_field(closure_ptr, ClosureField::ParameterNames);
        if (parameter_names_value.is_none()) {
            const auto arg_count = closure_field(closure_ptr, ClosureField::ArgCount).cast<std::int64_t>();
            if (has_keywords) {
                raise_space_error(
                    "TypeError",
                    "keyword arguments are unavailable for this legacy closure",
                    line
                );
            }
            if (positional_values.size() != static_cast<std::size_t>(arg_count)) {
                raise_space_error(
                    "TypeError",
                    "expected " + std::to_string(arg_count) + " positional arguments, got "
                        + std::to_string(positional_values.size()),
                    line
                );
            }
            Frame frame = make_frame(
                ip + 1,
                positional_values.size(),
                stack_.size(),
                closure_field(closure_ptr, ClosureField::Cells)
            );
            for (std::size_t index = 0; index < positional_values.size(); ++index) {
                frame.locals[index] = Value::from_python(positional_values[index]);
            }
            if constexpr (Sandboxed) {
                if (record_call
                    && sandbox->record_calls
                    && sandbox->recorded_calls.size() < sandbox->max_recorded_calls) {
                    sandbox->recorded_calls.append(
                        pybind11::make_tuple(func_id_value, make_py_tuple(positional_values))
                    );
                }
            }
            call_stack_.push_back(std::move(frame));
            ip = function->entry;
            return true;
        }
        const auto parameter_names = parameter_names_value.cast<pybind11::sequence>();
        const std::size_t param_count = static_cast<std::size_t>(pybind11::len(parameter_names));
        const auto positional_parameter_count =
            closure_field(closure_ptr, ClosureField::PositionalCount).cast<std::int64_t>();
        const auto vararg_name_value = closure_field(closure_ptr, ClosureField::VarargName);
        const bool has_varargs = !vararg_name_value.is_none();
        const auto kwarg_name_value = closure_field(closure_ptr, ClosureField::KwargName);
        const bool has_kwargs = !kwarg_name_value.is_none();
        const auto positional_only_count =
            closure_field(closure_ptr, ClosureField::PositionalOnlyCount).cast<std::int64_t>();
        const auto defaults = closure_field(closure_ptr, ClosureField::Defaults);
        if (!PyMapping_Check(defaults.ptr())) {
            raise_space_error("TypeError", "invalid closure defaults mapping", line);
        }
        if (positional_parameter_count < 0
            || static_cast<std::size_t>(positional_parameter_count) > param_count
            || positional_only_count < 0
            || positional_only_count > positional_parameter_count) {
            raise_space_error("TypeError", "invalid closure parameter metadata", line);
        }
        if (!has_varargs
            && positional_values.size() > static_cast<std::size_t>(positional_parameter_count)) {
            raise_space_error(
                "TypeError",
                "expected at most " + std::to_string(positional_parameter_count)
                    + " positional arguments, got " + std::to_string(positional_values.size()),
                line
            );
        }
        std::vector<pybind11::object> bound(param_count);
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
        if (has_keywords) {
            for (const auto item : *keywords) {
                const auto key = pybind11::cast<std::string>(item.first);
                std::size_t index = 0;
                while (index < param_count
                    && pybind11::cast<std::string>(parameter_names[index]) != key) {
                    ++index;
                }
                if (index == param_count) {
                    if (!has_kwargs) {
                        raise_space_error("TypeError", "unexpected keyword argument '" + key + "'", line);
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
                            line
                        );
                    }
                    extra_keywords[item.first] =
                        pybind11::reinterpret_borrow<pybind11::object>(item.second);
                    continue;
                }
                if (assigned[index]) {
                    raise_space_error("TypeError", "multiple values for argument '" + key + "'", line);
                }
                bound[index] = pybind11::reinterpret_borrow<pybind11::object>(item.second);
                assigned[index] = true;
            }
        }
        Frame frame = make_frame(
            ip + 1,
            bound.size() + (has_varargs ? 1 : 0) + (has_kwargs ? 1 : 0),
            stack_.size(),
            closure_field(closure_ptr, ClosureField::Cells)
        );
        for (std::size_t index = 0; index < bound.size(); ++index) {
            if (!assigned[index]) {
                const auto parameter_name = pybind11::reinterpret_borrow<pybind11::object>(parameter_names[index]);
                const auto key = pybind11::str(parameter_name);
                if (PyMapping_HasKey(defaults.ptr(), key.ptr()) != 1) {
                    if (PyErr_Occurred()) {
                        PyErr_Clear();
                    }
                    raise_space_error(
                        "TypeError",
                        "missing required argument '" + pybind11::cast<std::string>(parameter_name) + "'",
                        line
                    );
                }
                PyObject* raw_default = PyObject_GetItem(defaults.ptr(), key.ptr());
                if (raw_default == nullptr) {
                    throw pybind11::error_already_set();
                }
                bound[index] = pybind11::reinterpret_steal<pybind11::object>(raw_default);
            }
            frame.locals[index] = Value::from_python(bound[index]);
        }
        if (has_varargs) {
            pybind11::tuple varargs(positional_values.size() - assigned_positional_count);
            for (std::size_t index = assigned_positional_count; index < positional_values.size(); ++index) {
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
            frame.locals[bound.size() + (has_varargs ? 1 : 0)] = Value::from_python(extra_keywords);
        }
        if constexpr (Sandboxed) {
            if (record_call
                && sandbox->record_calls
                && sandbox->recorded_calls.size() < sandbox->max_recorded_calls) {
                sandbox->recorded_calls.append(
                    pybind11::make_tuple(func_id_value, make_py_tuple(positional_values))
                );
            }
        }
        call_stack_.push_back(std::move(frame));
        ip = function->entry;
        return true;
    }

    pybind11::object bound_self;
    if constexpr (Sandboxed) {
        if (PyType_Check(callable.ptr())) {
            check_sandbox_type_constructor_call(
                callable.ptr(),
                positional_values,
                keywords,
                sandbox->max_seq_len,
                sandbox->max_int_bits
            );
        } else if (PyCFunction_Check(callable.ptr())) {
            PyObject* raw_self = PyCFunction_GetSelf(callable.ptr());
            if (raw_self != nullptr && !PyModule_Check(raw_self)) {
                bound_self = pybind11::reinterpret_borrow<pybind11::object>(raw_self);
                const auto mname = pybind11::getattr(callable, "__name__", pybind11::none());
                if (PyUnicode_Check(mname.ptr())) {
                    const auto mname_str = mname.cast<std::string>();
                    if (PyType_Check(raw_self) && mname_str == "mro") {
                        throw SandboxAbort("unsafe_operation", "type.mro call is disallowed in sandbox");
                    }
                    check_sandbox_method_call(
                        mname_str,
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
                const auto mname_str = mname.cast<std::string>();
                if (mname_str == "mro") {
                    throw SandboxAbort("unsafe_operation", "type.mro call is disallowed in sandbox");
                }
                check_sandbox_method_call(
                    mname_str,
                    objclass,
                    positional_values,
                    keywords,
                    sandbox->max_seq_len,
                    sandbox->format_validator
                );
            }
        }
    }
    if (!has_keywords) {
        const std::size_t nargs = positional_values.size();
        VectorcallBorrowedArgs vargs(nargs + 1);
        for (std::size_t index = 0; index < nargs; ++index) {
            vargs.buf[1 + index] = positional_values[index].ptr();
        }
        PyObject* raw_result = PyObject_Vectorcall(
            callable.ptr(),
            vargs.buf + 1,
            nargs | PY_VECTORCALL_ARGUMENTS_OFFSET,
            nullptr
        );
        if (raw_result == nullptr) {
            throw pybind11::error_already_set();
        }
        if constexpr (Sandboxed) {
            auto owned_res = pybind11::reinterpret_steal<pybind11::object>(raw_result);
            check_sandbox_pyobj_size(owned_res.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
            if (bound_self) {
                check_sandbox_pyobj_size(bound_self.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
            }
            stack_.push_back(Value::from_stolen_python(owned_res.release().ptr()));
        } else {
            stack_.push_back(Value::from_stolen_python(raw_result));
        }
        return false;
    }
    const auto positional = make_py_tuple(positional_values);
    auto result = callable(*positional, **(*keywords));
    if constexpr (Sandboxed) {
        check_sandbox_pyobj_size(result.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
        if (bound_self) {
            check_sandbox_pyobj_size(bound_self.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
        }
    }
    stack_.push_back(Value::from_python(result));
    return false;
}

template <bool Sandboxed>
void VM::apply_dict_mapping(bool strict_keywords, std::int32_t line, SandboxContext* sandbox) {
    const auto mapping = pop(strict_keywords ? "keyword mapping" : "dictionary mapping").to_python();
    const auto target_object = pop(strict_keywords ? "keyword arguments" : "dictionary").to_python();
    if (!PyDict_Check(target_object.ptr())) {
        raise_space_error(
            "TypeError",
            strict_keywords ? "DICT_MERGE target must be a dictionary" : "DICT_UPDATE target must be a dictionary",
            line
        );
    }
    const int has_keys = PyObject_HasAttrString(mapping.ptr(), "keys");
    if (has_keys < 0) {
        throw pybind11::error_already_set();
    }
    if (has_keys == 0) {
        raise_space_error("TypeError", "argument after ** must be a mapping", line);
    }
    PyObject* keys_raw = PyMapping_Keys(mapping.ptr());
    if (keys_raw == nullptr) {
        throw pybind11::error_already_set();
    }
    auto keys = pybind11::reinterpret_steal<pybind11::object>(keys_raw);
    auto target = pybind11::reinterpret_borrow<pybind11::dict>(target_object);
    for (const auto& key_handle : keys) {
        const auto key = pybind11::reinterpret_borrow<pybind11::object>(key_handle);
        if (strict_keywords) {
            if (!PyUnicode_Check(key.ptr())) {
                raise_space_error("TypeError", "keywords must be strings", line);
            }
            if (target.contains(key)) {
                raise_space_error(
                    "TypeError",
                    "got multiple values for keyword argument '" + key.cast<std::string>() + "'",
                    line
                );
            }
        }
        target[key] = mapping[key];
    }
    if constexpr (Sandboxed) {
        if (static_cast<std::size_t>(PyDict_Size(target.ptr())) > sandbox->max_seq_len) {
            throw SandboxAbort("resource_limit", "dict size exceeds sandbox limit");
        }
    }
    stack_.push_back(Value::from_python(target));
}

pybind11::object VM::build_closure(const Instr& instr) {
    const auto base = static_cast<std::size_t>(instr.arg0);
    const auto func_id = extra_args_[base];
    if (find_func(func_id) == nullptr) {
        raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id), instr.line);
    }
    const auto cell_count = static_cast<std::size_t>(extra_args_[base + 1]);
    const auto positional_only_count = static_cast<std::size_t>(extra_args_[base + 2]);
    const auto positional_count = static_cast<std::size_t>(extra_args_[base + 3]);
    const auto keyword_only_count = static_cast<std::size_t>(extra_args_[base + 4]);
    const auto positional_default_count = static_cast<std::size_t>(extra_args_[base + 5]);
    const auto keyword_default_count = static_cast<std::size_t>(extra_args_[base + 6]);
    const auto flags = extra_args_[base + 7];

    if ((flags & kClosureFlagLegacy) != 0) {
        if (flags != kClosureFlagLegacy
            || positional_only_count != 0
            || keyword_only_count != 0
            || positional_default_count != 0
            || keyword_default_count != 0) {
            raise_space_error("RuntimeError", "invalid closure signature", instr.line);
        }
        pybind11::list cells(cell_count);
        for (std::size_t index = cell_count; index > 0; --index) {
            cells[index - 1] = pop("closure cell").to_python();
        }
        return closure_type_(func_id, cells, extra_args_[base + 3]);
    }

    if (flags > (kClosureFlagVarargs | kClosureFlagKwargs)
        || positional_only_count > positional_count
        || positional_default_count > positional_count
        || keyword_default_count > keyword_only_count) {
        raise_space_error("RuntimeError", "invalid closure signature", instr.line);
    }
    const bool has_varargs = (flags & kClosureFlagVarargs) != 0;
    const bool has_kwargs = (flags & kClosureFlagKwargs) != 0;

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
        keyword_defaults[index - 1] = {name_id, std::move(value)};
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
    return closure_type_(
        func_id,
        cells,
        parameter_names,
        defaults,
        positional_count,
        has_varargs ? pybind11::cast(name(vararg_name_id)) : pybind11::none(),
        has_kwargs ? pybind11::cast(name(kwarg_name_id)) : pybind11::none(),
        positional_only_count
    );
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
            const int is_space_error = PyObject_IsInstance(exception.ptr(), space_error_type_.ptr());
            if (is_space_error < 0) {
                throw pybind11::error_already_set();
            }
            if (!is_space_error) {
                exception = runtime_error_type_(
                    instr.line,
                    ip,
                    pybind11::str(original)
                );
                Py_INCREF(original.ptr());
                PyException_SetCause(exception.ptr(), original.ptr());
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
            &&op_nop, &&op_push_int, &&op_load_local, &&op_store_local,
            &&op_load_global, &&op_store_global, &&op_operation, &&op_call_user,
            &&op_call_builtin, &&op_call_method, &&op_jmp, &&op_jz,
            &&op_jnz, &&op_stack, &&op_index, &&op_push_str,
            &&op_ret, &&op_def, &&op_push_none, &&op_get_attr,
            &&op_store_attr, &&op_store_index, &&op_get_iter, &&op_for_iter,
            &&op_build_list, &&op_build_tuple, &&op_build_dict, &&op_build_set,
            &&op_build_slice, &&op_concat, &&op_unpack_sequence, &&op_list_extend,
            &&op_dict_merge, &&op_dict_update, &&op_unary_invert, &&op_call_obj,
            &&op_call_obj_kw, &&op_call_obj_ex, &&op_call_builtin_kw, &&op_call_builtin_ex,
            &&op_make_closure, &&op_cellify, &&op_load_cell_ref, &&op_load_deref,
            &&op_import, &&op_try, &&op_end_try, &&op_raise,
            &&op_halt,
        };
        static_assert(
            std::size(dispatch_table) == static_cast<std::size_t>(HALT) + 1,
            "dispatch_table must cover every Opcode"
        );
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
                stack_.push_back(Value::from_borrowed_pyobj(
                    str_constants_[static_cast<std::size_t>(instr.arg0)].ptr()
                ));
                ++ip;
                break;
            }
            case LOAD_GLOBAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_global:
#endif
                PyObject* key = name_object(instr.arg0);
                PyObject* value = PyDict_GetItemWithError(globals_.ptr(), key);
                if (value == nullptr) {
                    if (PyErr_Occurred()) {
                        throw pybind11::error_already_set();
                    }
                    raise_space_error("UndefinedName", "undefined global " + name(instr.arg0), instr.line);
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
                PyObject* key = name_object(instr.arg0);
                int rc = 0;
                if (value.tag == Value::Tag::PYOBJ) {
                    rc = PyDict_SetItem(globals_.ptr(), key, value.data.obj);
                } else {
                    PyObject* converted = value.to_python_new_ref();
                    rc = PyDict_SetItem(globals_.ptr(), key, converted);
                    Py_DECREF(converted);
                }
                if (rc < 0) {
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
                    const std::string& attr_name = name(instr.arg0);
                    if (is_dunder_name(attr_name)) {
                        throw SandboxAbort("unsafe_operation", "dunder attribute access is disallowed: " + attr_name);
                    }
                }
                const auto object = pop("object").to_python();
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(instr.arg0);
                    if (PyType_Check(object.ptr()) && (attr_name == "mro" || (!attr_name.empty() && attr_name[0] == '_'))) {
                        throw SandboxAbort("unsafe_operation", "type attribute is disallowed in sandbox: " + attr_name);
                    }
                    if (PyModule_Check(object.ptr()) && !attr_name.empty() && attr_name[0] == '_') {
                        throw SandboxAbort("unsafe_operation", "private module attribute is disallowed in sandbox: " + attr_name);
                    }
                    if (attr_name == "format" || attr_name == "format_map") {
                        if (!PyUnicode_CheckExact(object.ptr())) {
                            throw SandboxAbort("unsafe_operation", "unbound format access is disallowed in sandbox");
                        }
                        if (sandbox->format_validator && !sandbox->format_validator.is_none()) {
                            sandbox->format_validator(object);
                        } else {
                            throw SandboxAbort("unsafe_operation", "format attribute requires validator in sandbox");
                        }
                    }
                }
                PyObject* attribute = PyObject_GetAttr(object.ptr(), name_object(instr.arg0));
                if (attribute == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_stolen_python(attribute));
                ++ip;
                break;
            }
            case CALL_USER: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_user:
#endif
                if constexpr (Sandboxed) {
                    if (call_stack_.size() >= sandbox->max_call_depth) {
                        throw SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit");
                    }
                }
                const std::int64_t func_id = instr.arg0;
                const auto positional_count = static_cast<std::size_t>(instr.arg1);
                const FuncBounds* function = find_func(func_id);
                if (function == nullptr) {
                    raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id));
                }
                if (stack_.size() < positional_count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping function argument");
                }
                const std::size_t start = stack_.size() - positional_count;
                Frame frame = make_frame(ip + 1, positional_count, start);
                for (std::size_t index = 0; index < positional_count; ++index) {
                    frame.locals[index] = std::move(stack_[start + index]);
                }
                stack_.resize(start);
                if constexpr (Sandboxed) {
                    if (sandbox->record_calls
                        && sandbox->recorded_calls.size() < sandbox->max_recorded_calls) {
                        pybind11::tuple call_args(positional_count);
                        for (std::size_t index = 0; index < positional_count; ++index) {
                            PyTuple_SET_ITEM(
                                call_args.ptr(),
                                static_cast<Py_ssize_t>(index),
                                frame.locals[index].to_python_new_ref()
                            );
                        }
                        sandbox->recorded_calls.append(pybind11::make_tuple(func_id, call_args));
                    }
                }
                call_stack_.push_back(std::move(frame));
                ip = function->entry;
                break;
            }
            case CALL_BUILTIN: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_builtin:
#endif
                const std::int64_t func_id = instr.arg0;
                const auto callable = resolve_builtin<Sandboxed>(func_id, sandbox);
                const auto arg_count = static_cast<std::size_t>(instr.arg1);
                if constexpr (Sandboxed) {
                    if (func_id == 9
                        && sandbox->builtin_overrides.find(9) == sandbox->builtin_overrides.end()
                        && arg_count != 1) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                }
                if (stack_.size() < arg_count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping call argument");
                }
                const std::size_t start = stack_.size() - arg_count;
                VectorcallArgs vargs(arg_count + 1);
                for (std::size_t index = 0; index < arg_count; ++index) {
                    vargs.buf[1 + index] = stack_[start + index].to_python_new_ref();
                    vargs.owned_end = 2 + index;
                }
                stack_.resize(start);
                PyObject* raw_result = PyObject_Vectorcall(
                    callable.ptr(),
                    vargs.buf + 1,
                    arg_count | PY_VECTORCALL_ARGUMENTS_OFFSET,
                    nullptr
                );
                if (raw_result == nullptr) {
                    throw pybind11::error_already_set();
                }
                if constexpr (Sandboxed) {
                    auto owned_result = pybind11::reinterpret_steal<pybind11::object>(raw_result);
                    check_sandbox_pyobj_size(
                        owned_result.ptr(),
                        bit_length_name_.ptr(),
                        sandbox->max_seq_len,
                        sandbox->max_int_bits
                    );
                    stack_.push_back(Value::from_stolen_python(owned_result.release().ptr()));
                } else {
                    stack_.push_back(Value::from_stolen_python(raw_result));
                }
                ++ip;
                break;
            }
            case CALL_BUILTIN_KW: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_builtin_kw:
#endif
                const auto base = static_cast<std::size_t>(instr.arg0);
                const std::int64_t func_id = extra_args_[base];
                const auto callable = resolve_builtin<Sandboxed>(func_id, sandbox);
                const auto positional_values = pop_positional_args(extra_args_[base + 1]);
                const auto keywords = pop_keyword_args(extra_args_[base + 2], instr.line);
                if constexpr (Sandboxed) {
                    if (func_id == 9
                        && sandbox->builtin_overrides.find(9) == sandbox->builtin_overrides.end()
                        && (positional_values.size() != 1 || !keywords.empty())) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                }
                const auto positional = make_py_tuple(positional_values);
                auto result = callable(*positional, **keywords);
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(result.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case CALL_BUILTIN_EX: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_builtin_ex:
#endif
                const auto callable = resolve_builtin<Sandboxed>(instr.arg0, sandbox);
                std::vector<pybind11::object> positional_values;
                pybind11::dict keywords;
                pop_expanded_args(positional_values, keywords, instr.line);
                if constexpr (Sandboxed) {
                    if (instr.arg0 == 9
                        && sandbox->builtin_overrides.find(9) == sandbox->builtin_overrides.end()
                        && (positional_values.size() != 1 || !keywords.empty())) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                }
                const auto positional = make_py_tuple(positional_values);
                auto result = keywords.empty() ? callable(*positional) : callable(*positional, **keywords);
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(result.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case CALL_METHOD: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_method:
#endif
                if constexpr (Sandboxed) {
                    const auto positional_values = pop_positional_args(instr.arg1);
                    const std::string& method_name = name(instr.arg0);
                    if (is_dunder_name(method_name)) {
                        throw SandboxAbort("unsafe_operation", "dunder method call is disallowed: " + method_name);
                    }
                    const auto receiver = pop("method object").to_python();
                    if (PyType_Check(receiver.ptr()) && (method_name == "mro" || (!method_name.empty() && method_name[0] == '_'))) {
                        throw SandboxAbort("unsafe_operation", "type method is disallowed in sandbox: " + method_name);
                    }
                    if (PyModule_Check(receiver.ptr()) && !method_name.empty() && method_name[0] == '_') {
                        throw SandboxAbort("unsafe_operation", "private module method is disallowed in sandbox: " + method_name);
                    }
                    check_sandbox_method_call(
                        method_name,
                        receiver,
                        positional_values,
                        nullptr,
                        sandbox->max_seq_len,
                        sandbox->format_validator
                    );
                    const std::size_t nargs = positional_values.size();
                    VectorcallBorrowedArgs vargs(nargs + 2);
                    vargs.buf[1] = receiver.ptr();
                    for (std::size_t index = 0; index < nargs; ++index) {
                        vargs.buf[2 + index] = positional_values[index].ptr();
                    }
                    PyObject* raw_result = PyObject_VectorcallMethod(
                        name_object(instr.arg0),
                        vargs.buf + 1,
                        (nargs + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
                        nullptr
                    );
                    if (raw_result == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    auto owned_result = pybind11::reinterpret_steal<pybind11::object>(raw_result);
                    check_sandbox_pyobj_size(owned_result.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                    check_sandbox_pyobj_size(receiver.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                    stack_.push_back(Value::from_stolen_python(owned_result.release().ptr()));
                } else {
                    const auto nargs = static_cast<std::size_t>(instr.arg1);
                    if (stack_.size() < nargs) {
                        raise_space_error("StackUnderflow", "stack underflow while popping call argument");
                    }
                    if (stack_.size() < nargs + 1) {
                        raise_space_error("StackUnderflow", "stack underflow while popping method object");
                    }
                    const std::size_t base = stack_.size() - nargs - 1;
                    VectorcallArgs vargs(nargs + 2);
                    vargs.buf[1] = stack_[base].to_python_new_ref();
                    vargs.owned_end = 2;
                    for (std::size_t index = 0; index < nargs; ++index) {
                        vargs.buf[2 + index] = stack_[base + 1 + index].to_python_new_ref();
                        vargs.owned_end = 3 + index;
                    }
                    stack_.resize(base);
                    PyObject* raw_result = PyObject_VectorcallMethod(
                        name_object(instr.arg0),
                        vargs.buf + 1,
                        (nargs + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
                        nullptr
                    );
                    if (raw_result == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    stack_.push_back(Value::from_stolen_python(raw_result));
                }
                ++ip;
                break;
            }
            case CALL_OBJ: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_obj:
#endif
                const auto nargs = static_cast<std::size_t>(instr.arg0);
                if (stack_.size() >= nargs + 1) {
                    const std::size_t callable_index = stack_.size() - nargs - 1;
                    const Value& callable_val = stack_[callable_index];
                    if (callable_val.tag == Value::Tag::PYOBJ
                        && reinterpret_cast<PyObject*>(Py_TYPE(callable_val.data.obj)) == closure_type_.ptr()) {
                        PyObject* closure_ptr = callable_val.data.obj;
                        const auto vararg_name = closure_field(closure_ptr, ClosureField::VarargName);
                        const auto kwarg_name = closure_field(closure_ptr, ClosureField::KwargName);
                        if (vararg_name.is_none() && kwarg_name.is_none()) {
                            const auto parameter_names = closure_field(closure_ptr, ClosureField::ParameterNames);
                            bool fast_arity_match = false;
                            if (parameter_names.is_none()) {
                                const auto arg_count_obj = closure_field(closure_ptr, ClosureField::ArgCount);
                                if (PyLong_CheckExact(arg_count_obj.ptr())) {
                                    const auto arg_count = PyLong_AsLongLong(arg_count_obj.ptr());
                                    if (!PyErr_Occurred() && arg_count >= 0
                                        && static_cast<std::size_t>(arg_count) == nargs) {
                                        fast_arity_match = true;
                                    } else {
                                        PyErr_Clear();
                                    }
                                }
                            } else if ((PyTuple_Check(parameter_names.ptr())
                                           && static_cast<std::size_t>(PyTuple_GET_SIZE(parameter_names.ptr())) == nargs)
                                       || (PyList_Check(parameter_names.ptr())
                                           && static_cast<std::size_t>(PyList_GET_SIZE(parameter_names.ptr())) == nargs)) {
                                const auto pos_count_obj = closure_field(closure_ptr, ClosureField::PositionalCount);
                                if (PyLong_CheckExact(pos_count_obj.ptr())) {
                                    const auto pos_count = PyLong_AsLongLong(pos_count_obj.ptr());
                                    if (!PyErr_Occurred() && pos_count >= 0
                                        && static_cast<std::size_t>(pos_count) == nargs) {
                                        fast_arity_match = true;
                                    } else {
                                        PyErr_Clear();
                                    }
                                }
                            }
                            if (fast_arity_match) {
                                if constexpr (Sandboxed) {
                                    if (call_stack_.size() >= sandbox->max_call_depth) {
                                        throw SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit");
                                    }
                                }
                                const auto func_id_value =
                                    closure_field(closure_ptr, ClosureField::FuncId).cast<std::int64_t>();
                                const FuncBounds* function = find_func(func_id_value);
                                if (function == nullptr) {
                                    stack_.resize(callable_index);
                                    raise_space_error(
                                        "UndefinedFunc",
                                        "undefined user function " + std::to_string(func_id_value)
                                    );
                                }
                                auto cells = closure_field(closure_ptr, ClosureField::Cells);
                                Frame frame = make_frame(ip + 1, nargs, callable_index, std::move(cells));
                                for (std::size_t index = 0; index < nargs; ++index) {
                                    frame.locals[index] = std::move(stack_[callable_index + 1 + index]);
                                }
                                stack_.resize(callable_index);
                                if constexpr (Sandboxed) {
                                    if (sandbox->record_calls
                                        && sandbox->recorded_calls.size() < sandbox->max_recorded_calls) {
                                        pybind11::tuple call_args(nargs);
                                        for (std::size_t index = 0; index < nargs; ++index) {
                                            PyTuple_SET_ITEM(
                                                call_args.ptr(),
                                                static_cast<Py_ssize_t>(index),
                                                frame.locals[index].to_python_new_ref()
                                            );
                                        }
                                        sandbox->recorded_calls.append(
                                            pybind11::make_tuple(func_id_value, call_args)
                                        );
                                    }
                                }
                                call_stack_.push_back(std::move(frame));
                                ip = function->entry;
                                break;
                            }
                        }
                    }
                }
                const auto positional_values = pop_positional_args(instr.arg0);
                const auto callable = pop("callable").to_python();
                if (!invoke_callable_object<Sandboxed>(
                        callable, positional_values, nullptr, instr.line, true, ip, sandbox)) {
                    ++ip;
                }
                break;
            }
            case CALL_OBJ_KW: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_obj_kw:
#endif
                const auto keywords = pop_keyword_args(instr.arg1, instr.line);
                const auto positional_values = pop_positional_args(instr.arg0);
                const auto callable = pop("callable").to_python();
                if (!invoke_callable_object<Sandboxed>(
                        callable, positional_values, &keywords, instr.line, false, ip, sandbox)) {
                    ++ip;
                }
                break;
            }
            case CALL_OBJ_EX: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_obj_ex:
#endif
                std::vector<pybind11::object> positional_values;
                pybind11::dict keywords;
                pop_expanded_args(positional_values, keywords, instr.line);
                const auto callable = pop("callable").to_python();
                if (!invoke_callable_object<Sandboxed>(
                        callable, positional_values, &keywords, instr.line, false, ip, sandbox)) {
                    ++ip;
                }
                break;
            }
            case IMPORT: {
#if defined(__GNUC__) || defined(__clang__)
            op_import:
#endif
                if constexpr (Sandboxed) {
                    if (sandbox->import_override && !sandbox->import_override.is_none()) {
                        const auto result = sandbox->import_override(instr.arg0, globals_);
                        stack_.push_back(Value::from_python(result));
                        ++ip;
                        break;
                    }
                    const std::int64_t module_id = instr.arg0;
                    if (module_id != 0) {
                        throw SandboxAbort(
                            "unsafe_operation",
                            "module id " + std::to_string(module_id) + " is disallowed in sandbox"
                        );
                    }
                }
                const auto result = do_import_(instr.arg0, globals_);
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }
            case INDEX: {
#if defined(__GNUC__) || defined(__clang__)
            op_index:
#endif
                const auto key = pop("index key");
                const auto object = pop("index object");
                if (object.tag == Value::Tag::PYOBJ && key.tag == Value::Tag::INT) {
                    if (PyList_CheckExact(object.data.obj)) {
                        const Py_ssize_t len = PyList_GET_SIZE(object.data.obj);
                        std::int64_t idx = key.data.i;
                        if (idx < 0) {
                            idx += len;
                        }
                        if (idx >= 0 && idx < len) {
                            PyObject* elem = PyList_GET_ITEM(object.data.obj, static_cast<Py_ssize_t>(idx));
                            stack_.push_back(Value::from_python(pybind11::handle(elem)));
                            ++ip;
                            break;
                        }
                    } else if (PyTuple_CheckExact(object.data.obj)) {
                        const Py_ssize_t len = PyTuple_GET_SIZE(object.data.obj);
                        std::int64_t idx = key.data.i;
                        if (idx < 0) {
                            idx += len;
                        }
                        if (idx >= 0 && idx < len) {
                            PyObject* elem = PyTuple_GET_ITEM(object.data.obj, static_cast<Py_ssize_t>(idx));
                            stack_.push_back(Value::from_python(pybind11::handle(elem)));
                            ++ip;
                            break;
                        }
                    }
                }
                const auto key_obj = key.to_python();
                const auto obj_py = object.to_python();
                PyObject* item = PyObject_GetItem(obj_py.ptr(), key_obj.ptr());
                if (item == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_stolen_python(item));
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
                stack_.push_back(Value::from_stolen_python(raw_slice));
                ++ip;
                break;
            }
            case STORE_ATTR: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_attr:
#endif
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(instr.arg0);
                    if (is_dunder_name(attr_name)) {
                        throw SandboxAbort("unsafe_operation", "dunder attribute mutation is disallowed: " + attr_name);
                    }
                }
                const auto object = pop("attribute object").to_python();
                const auto value = pop("attribute value").to_python();
                if constexpr (Sandboxed) {
                    if (PyModule_Check(object.ptr())
                        || PyType_Check(object.ptr())
                        || reinterpret_cast<PyObject*>(Py_TYPE(object.ptr())) == closure_type_.ptr()
                        || reinterpret_cast<PyObject*>(Py_TYPE(object.ptr())) == cell_type_.ptr()) {
                        throw SandboxAbort("unsafe_operation", "mutating module/type/closure/cell attributes is disallowed in sandbox");
                    }
                }
                if (PyObject_SetAttr(object.ptr(), name_object(instr.arg0), value.ptr()) < 0) {
                    throw pybind11::error_already_set();
                }
                ++ip;
                break;
            }
            case STORE_INDEX: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_index:
#endif
                const auto key = pop("index key");
                const auto object = pop("index object");
                auto value = pop("index value");
                if (object.tag == Value::Tag::PYOBJ
                    && PyList_CheckExact(object.data.obj)
                    && key.tag == Value::Tag::INT) {
                    const Py_ssize_t len = PyList_GET_SIZE(object.data.obj);
                    std::int64_t idx = key.data.i;
                    if (idx < 0) {
                        idx += len;
                    }
                    if (idx >= 0 && idx < len) {
                        PyObject* new_val = value.to_python_new_ref();
                        if (PyList_SetItem(object.data.obj, static_cast<Py_ssize_t>(idx), new_val) < 0) {
                            throw pybind11::error_already_set();
                        }
                        if constexpr (Sandboxed) {
                            check_sandbox_pyobj_size(
                                object.data.obj,
                                bit_length_name_.ptr(),
                                sandbox->max_seq_len,
                                sandbox->max_int_bits
                            );
                        }
                        ++ip;
                        break;
                    }
                }
                const auto key_obj = key.to_python();
                const auto object_obj = object.to_python();
                auto value_obj = value.to_python();
                if constexpr (Sandboxed) {
                    value_obj = check_sandbox_store_index(object_obj, key_obj, value_obj, sandbox->max_seq_len);
                }
                if (PyObject_SetItem(object_obj.ptr(), key_obj.ptr(), value_obj.ptr()) < 0) {
                    throw pybind11::error_already_set();
                }
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(
                        object_obj.ptr(),
                        bit_length_name_.ptr(),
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
                const auto count = instr.arg0;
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
                        const std::string msg = "not enough values to unpack (expected "
                            + std::to_string(count) + ", got " + std::to_string(values.size()) + ")";
                        PyErr_SetString(PyExc_ValueError, msg.c_str());
                        throw pybind11::error_already_set();
                    }
                    values.push_back(pybind11::reinterpret_steal<pybind11::object>(item));
                }
                PyObject* extra = PyIter_Next(owned_iterator.ptr());
                if (extra != nullptr) {
                    Py_DECREF(extra);
                    const std::string msg = "too many values to unpack (expected "
                        + std::to_string(count) + ")";
                    PyErr_SetString(PyExc_ValueError, msg.c_str());
                    throw pybind11::error_already_set();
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
                stack_.push_back(Value::from_stolen_python(iterator));
                ++ip;
                break;
            }
            case FOR_ITER: {
#if defined(__GNUC__) || defined(__clang__)
            op_for_iter:
#endif
                const auto target = instr.arg0;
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
                PyObject* item = nullptr;
                if (stack_.back().tag == Value::Tag::PYOBJ) {
                    PyObject* raw_iter = stack_.back().data.obj;
                    if (!PyIter_Check(raw_iter)) {
                        PyErr_SetString(PyExc_TypeError, "FOR_ITER target is not an iterator");
                        throw pybind11::error_already_set();
                    }
                    item = PyIter_Next(raw_iter);
                } else {
                    const auto iter_obj = stack_.back().to_python();
                    if (!PyIter_Check(iter_obj.ptr())) {
                        PyErr_SetString(PyExc_TypeError, "FOR_ITER target is not an iterator");
                        throw pybind11::error_already_set();
                    }
                    item = PyIter_Next(iter_obj.ptr());
                }
                if (item == nullptr) {
                    if (PyErr_Occurred()) {
                        throw pybind11::error_already_set();
                    }
                    stack_.pop_back();
                    ip = target;
                } else {
                    stack_.push_back(Value::from_stolen_python(item));
                    ++ip;
                }
                break;
            }
            case BUILD_LIST: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_list:
#endif
                const auto count = static_cast<std::size_t>(instr.arg0);
                if constexpr (Sandboxed) {
                    if (count > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "container literal exceeds sandbox limit");
                    }
                }
                if (stack_.size() < count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping container element");
                }
                const std::size_t start = stack_.size() - count;
                PyObject* raw_list = PyList_New(static_cast<Py_ssize_t>(count));
                if (raw_list == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto owned_list = pybind11::reinterpret_steal<pybind11::object>(raw_list);
                for (std::size_t index = 0; index < count; ++index) {
                    PyList_SET_ITEM(
                        raw_list,
                        static_cast<Py_ssize_t>(index),
                        stack_[start + index].to_python_new_ref()
                    );
                }
                stack_.resize(start);
                stack_.push_back(Value::from_stolen_python(owned_list.release().ptr()));
                ++ip;
                break;
            }
            case BUILD_TUPLE: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_tuple:
#endif
                const auto count = static_cast<std::size_t>(instr.arg0);
                if constexpr (Sandboxed) {
                    if (count > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "container literal exceeds sandbox limit");
                    }
                }
                if (stack_.size() < count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping container element");
                }
                const std::size_t start = stack_.size() - count;
                PyObject* raw_tuple = PyTuple_New(static_cast<Py_ssize_t>(count));
                if (raw_tuple == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto owned_tuple = pybind11::reinterpret_steal<pybind11::object>(raw_tuple);
                for (std::size_t index = 0; index < count; ++index) {
                    PyTuple_SET_ITEM(
                        raw_tuple,
                        static_cast<Py_ssize_t>(index),
                        stack_[start + index].to_python_new_ref()
                    );
                }
                stack_.resize(start);
                stack_.push_back(Value::from_stolen_python(owned_tuple.release().ptr()));
                ++ip;
                break;
            }
            case BUILD_DICT: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_dict:
#endif
                if constexpr (Sandboxed) {
                    if (instr.arg0 > 0 && static_cast<std::size_t>(instr.arg0) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "dict literal exceeds sandbox limit");
                    }
                }
                std::vector<std::pair<pybind11::object, pybind11::object>> items;
                for (std::int64_t index = 0; index < instr.arg0; ++index) {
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
                    if (instr.arg0 > 0 && static_cast<std::size_t>(instr.arg0) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "set literal exceeds sandbox limit");
                    }
                }
                std::vector<pybind11::object> values;
                for (std::int64_t index = 0; index < instr.arg0; ++index) {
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
                apply_dict_mapping<Sandboxed>(true, instr.line, sandbox);
                ++ip;
                break;
            }
            case DICT_UPDATE: {
#if defined(__GNUC__) || defined(__clang__)
            op_dict_update:
#endif
                apply_dict_mapping<Sandboxed>(false, instr.line, sandbox);
                ++ip;
                break;
            }
            case CONCAT: {
#if defined(__GNUC__) || defined(__clang__)
            op_concat:
#endif
                const auto count = instr.arg0;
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
                                ? bytes_type_(value)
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
                const FuncBounds* function = find_func(instr.arg0);
                ip = function == nullptr ? ip + 1 : function->end;
                break;
            }
            case LOAD_LOCAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_local:
#endif
                if (call_stack_.empty()) {
                    raise_space_error("UndefinedName", "LOAD_LOCAL outside function");
                }
                const auto slot = instr.arg0;
                const auto& frame = call_stack_.back();
                if (slot < 0 || slot >= static_cast<std::int64_t>(frame.locals.size())
                    || !frame.initialized[static_cast<std::size_t>(slot)]) {
                    raise_space_error("UndefinedName", "undefined local slot " + std::to_string(slot), instr.line);
                }
                const auto& local = frame.locals[static_cast<std::size_t>(slot)];
                if (is_cell(local)) {
                    PyObject* initialized = PyObject_GetAttr(local.data.obj, cell_initialized_name_.ptr());
                    if (initialized == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    const bool is_initialized = initialized == Py_True;
                    Py_DECREF(initialized);
                    if (!is_initialized) {
                        raise_space_error("UndefinedName", "undefined local slot " + std::to_string(slot), instr.line);
                    }
                    PyObject* cell_value = PyObject_GetAttr(local.data.obj, cell_value_name_.ptr());
                    if (cell_value == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    stack_.push_back(Value::from_stolen_python(cell_value));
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
                if (call_stack_.empty() || instr.arg0 < 0) {
                    raise_space_error("UndefinedName", "STORE_LOCAL outside function");
                }
                auto& frame = call_stack_.back();
                const auto slot = static_cast<std::size_t>(instr.arg0);
                if constexpr (Sandboxed) {
                    if (slot > sandbox->max_local_slot) {
                        throw SandboxAbort("resource_limit", "local slot index exceeds sandbox limit");
                    }
                }
                if (frame.locals.size() <= slot) {
                    frame.locals.resize(slot + 1);
                    frame.initialized.resize(slot + 1, false);
                }
                auto value = pop("local value");
                if (frame.initialized[slot] && is_cell(frame.locals[slot])) {
                    PyObject* cell_object = frame.locals[slot].data.obj;
                    int rc = 0;
                    if (value.tag == Value::Tag::PYOBJ) {
                        rc = PyObject_SetAttr(cell_object, cell_value_name_.ptr(), value.data.obj);
                    } else {
                        PyObject* converted = value.to_python_new_ref();
                        rc = PyObject_SetAttr(cell_object, cell_value_name_.ptr(), converted);
                        Py_DECREF(converted);
                    }
                    if (rc < 0) {
                        throw pybind11::error_already_set();
                    }
                    if (PyObject_SetAttr(cell_object, cell_initialized_name_.ptr(), Py_True) < 0) {
                        throw pybind11::error_already_set();
                    }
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
                if (call_stack_.empty() || instr.arg0 < 0) {
                    raise_space_error("UndefinedName", "CELLIFY outside function", instr.line);
                }
                auto& frame = call_stack_.back();
                const auto slot = static_cast<std::size_t>(instr.arg0);
                if constexpr (Sandboxed) {
                    if (slot > sandbox->max_local_slot) {
                        throw SandboxAbort("resource_limit", "local slot index exceeds sandbox limit");
                    }
                }
                if (frame.locals.size() <= slot) {
                    frame.locals.resize(slot + 1);
                    frame.initialized.resize(slot + 1, false);
                }
                if (!frame.initialized[slot] || !is_cell(frame.locals[slot])) {
                    const bool initialized = frame.initialized[slot];
                    const auto value = initialized
                        ? frame.locals[slot].to_python()
                        : pybind11::none();
                    frame.locals[slot] = Value::from_python(cell_type_(value, initialized));
                }
                frame.initialized[slot] = true;
                ++ip;
                break;
            }
            case LOAD_CELL_REF: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_cell_ref:
#endif
                if (call_stack_.empty() || instr.arg0 < 0) {
                    raise_space_error("UndefinedName", "LOAD_CELL_REF outside function", instr.line);
                }
                const auto slot = static_cast<std::size_t>(instr.arg0);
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
                if (call_stack_.empty() || instr.arg0 < 0) {
                    raise_space_error("UndefinedName", "LOAD_DEREF outside function", instr.line);
                }
                const auto index = static_cast<std::size_t>(instr.arg0);
                const auto& cells = call_stack_.back().closure_cells;
                PyObject* cell_item = nullptr;
                if (cells) {
                    if (PyTuple_Check(cells.ptr())) {
                        if (index < static_cast<std::size_t>(PyTuple_GET_SIZE(cells.ptr()))) {
                            cell_item = PyTuple_GET_ITEM(cells.ptr(), static_cast<Py_ssize_t>(index));
                        }
                    } else if (PyList_Check(cells.ptr())) {
                        if (index < static_cast<std::size_t>(PyList_GET_SIZE(cells.ptr()))) {
                            cell_item = PyList_GET_ITEM(cells.ptr(), static_cast<Py_ssize_t>(index));
                        }
                    }
                }
                if (cell_item == nullptr) {
                    raise_space_error("UndefinedName", "undefined closure cell", instr.line);
                }
                stack_.push_back(Value::from_python(pybind11::handle(cell_item)));
                ++ip;
                break;
            }
            case MAKE_CLOSURE: {
#if defined(__GNUC__) || defined(__clang__)
            op_make_closure:
#endif
                stack_.push_back(Value::from_python(build_closure(instr)));
                ++ip;
                break;
            }
            case RET: {
#if defined(__GNUC__) || defined(__clang__)
            op_ret:
#endif
                auto value = pop("return value");
                if (call_stack_.empty()) {
                    try_stack_.clear();
                    return value.to_python();
                }
                const std::size_t returning_depth = call_stack_.size();
                while (!try_stack_.empty() && try_stack_.back().call_depth >= returning_depth) {
                    try_stack_.pop_back();
                }
                const auto return_ip = call_stack_.back().return_ip;
                const auto return_stack_depth = call_stack_.back().stack_depth;
                recycle_frame(std::move(call_stack_.back()));
                call_stack_.pop_back();
                if (stack_.size() > return_stack_depth) {
                    stack_.resize(return_stack_depth);
                }
                stack_.push_back(std::move(value));
                ip = return_ip;
                break;
            }
            case PUSH_INT:
#if defined(__GNUC__) || defined(__clang__)
            op_push_int:
#endif
                stack_.emplace_back(instr.arg0);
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
                if (instr.arg0 < 1 || instr.arg0 > kMaxBinOpId) {
                    raise_space_error("ParseError", "unsupported op_id " + std::to_string(instr.arg0));
                }
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(
                        instr.arg0,
                        left,
                        right,
                        bit_length_name_.ptr(),
                        sandbox->max_power_exp,
                        sandbox->max_seq_len,
                        sandbox->max_int_bits
                    );
                }
                auto computed = numeric_binary(instr.arg0, left, right);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }
            case UNARY_INVERT: {
#if defined(__GNUC__) || defined(__clang__)
            op_unary_invert:
#endif
                const auto operand = pop("unary operand");
                if (operand.tag == Value::Tag::INT) {
                    stack_.emplace_back(~operand.data.i);
                    ++ip;
                    break;
                }
                if (operand.tag == Value::Tag::BOOL) {
                    stack_.emplace_back(~static_cast<std::int64_t>(operand.data.b ? 1 : 0));
                    ++ip;
                    break;
                }
                const auto operand_obj = operand.to_python();
                PyObject* inverted = PyNumber_Invert(operand_obj.ptr());
                if (inverted == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto result = Value::from_stolen_python(inverted);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(result, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(result));
                ++ip;
                break;
            }
            case STACK:
#if defined(__GNUC__) || defined(__clang__)
            op_stack:
#endif
                switch (instr.arg0) {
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
                        raise_space_error("ParseError", "unsupported stack op " + std::to_string(instr.arg0));
                }
                ++ip;
                break;
            case JMP:
#if defined(__GNUC__) || defined(__clang__)
            op_jmp:
#endif
                if (instr.arg0 < 0 || instr.arg0 >= static_cast<std::int64_t>(instrs_.size())) {
                    raise_space_error(
                        "JumpOutOfRange",
                        "jump target " + std::to_string(instr.arg0) + " out of range"
                    );
                }
                ip = instr.arg0;
                break;
            case JZ:
            case JNZ: {
#if defined(__GNUC__) || defined(__clang__)
            op_jz:
            op_jnz:
#endif
                if (instr.arg0 < 0 || instr.arg0 >= static_cast<std::int64_t>(instrs_.size())) {
                    raise_space_error(
                        "JumpOutOfRange",
                        "jump target " + std::to_string(instr.arg0) + " out of range"
                    );
                }
                const bool condition = pop("condition").truthy();
                const bool jump = instr.op == JZ ? !condition : condition;
                ip = jump ? instr.arg0 : ip + 1;
                break;
            }
            case RAISE: {
#if defined(__GNUC__) || defined(__clang__)
            op_raise:
#endif
                raise_exception(pop("exception").to_python());
                break;
            }
            case TRY: {
#if defined(__GNUC__) || defined(__clang__)
            op_try:
#endif
                const auto catch_ip = instr.arg0;
                const auto finally_ip = instr.arg1;
                for (const auto target : {catch_ip, finally_ip}) {
                    if (target != 0 && (target < 0 || target >= static_cast<std::int64_t>(instrs_.size()))) {
                        raise_space_error(
                            "JumpOutOfRange",
                            "try target " + std::to_string(target) + " out of range",
                            instr.line
                        );
                    }
                }
                const auto end_found = try_end_by_ip_.find(ip);
                const auto end_ip = end_found == try_end_by_ip_.end() ? ip + 1 : end_found->second;
                try_stack_.push_back(TryFrame{
                    catch_ip,
                    finally_ip,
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
                        ip = frame.finally_ip;
                    } else {
                        ip = frame.end_ip;
                        try_stack_.pop_back();
                    }
                } else {
                    const auto exception = frame.exception;
                    const auto end_ip = frame.end_ip;
                    try_stack_.pop_back();
                    if (!exception.is_none()) {
                        raise_exception(exception);
                    }
                    ip = end_ip;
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
