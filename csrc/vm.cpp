#include "vm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include <Python.h>

namespace spacelang {

namespace {

// v1 Core IR opcodes (loaded from Python Program).
enum CoreOpcode : std::uint8_t {
    CORE_NOP = 0,
    CORE_PUSH_INT = 1,
    CORE_LOAD_LOCAL = 2,
    CORE_STORE_LOCAL = 3,
    CORE_LOAD_GLOBAL = 4,
    CORE_STORE_GLOBAL = 5,
    CORE_OP = 6,
    CORE_CALL_USER = 7,
    CORE_CALL_BUILTIN = 8,
    CORE_CALL_METHOD = 9,
    CORE_JMP = 10,
    CORE_JZ = 11,
    CORE_JNZ = 12,
    CORE_STACK = 13,
    CORE_INDEX = 14,
    CORE_PUSH_STR = 15,
    CORE_RET = 16,
    CORE_DEF = 17,
    CORE_PUSH_NONE = 18,
    CORE_GET_ATTR = 19,
    CORE_STORE_ATTR = 20,
    CORE_STORE_INDEX = 21,
    CORE_GET_ITER = 22,
    CORE_FOR_ITER = 23,
    CORE_BUILD_LIST = 24,
    CORE_BUILD_TUPLE = 25,
    CORE_BUILD_DICT = 26,
    CORE_BUILD_SET = 27,
    CORE_BUILD_SLICE = 28,
    CORE_CONCAT = 29,
    CORE_UNPACK_SEQUENCE = 30,
    CORE_LIST_EXTEND = 31,
    CORE_DICT_MERGE = 32,
    CORE_DICT_UPDATE = 33,
    CORE_UNARY_INVERT = 34,
    CORE_CALL_OBJ = 35,
    CORE_CALL_OBJ_KW = 36,
    CORE_CALL_OBJ_EX = 37,
    CORE_CALL_BUILTIN_KW = 38,
    CORE_CALL_BUILTIN_EX = 39,
    CORE_MAKE_CLOSURE = 40,
    CORE_CELLIFY = 41,
    CORE_LOAD_CELL_REF = 42,
    CORE_LOAD_DEREF = 43,
    CORE_IMPORT = 44,
    CORE_TRY = 45,
    CORE_END_TRY = 46,
    CORE_RAISE = 47,
    CORE_HALT = 48,
};

// Lowered internal 16-byte execution opcodes.
enum ExecOp : std::uint8_t {
    EXEC_NOP = 0,
    EXEC_HALT,
    EXEC_DEF,

    EXEC_PUSH_INT,
    EXEC_PUSH_NONE,
    EXEC_PUSH_STR,
    EXEC_DUP,
    EXEC_SWAP,
    EXEC_DROP,
    EXEC_OVER,
    EXEC_ROT,
    EXEC_STACK_BAD,

    EXEC_LOAD_LOCAL,
    EXEC_STORE_LOCAL,
    EXEC_LOAD_GLOBAL,
    EXEC_STORE_GLOBAL,

    EXEC_ADD,
    EXEC_SUB,
    EXEC_MUL,
    EXEC_TRUEDIV,
    EXEC_MOD,
    EXEC_EQ,
    EXEC_LT,
    EXEC_GT,
    EXEC_NE,
    EXEC_LE,
    EXEC_GE,
    EXEC_IN,
    EXEC_NOT_IN,
    EXEC_IS,
    EXEC_IS_NOT,
    EXEC_FLOORDIV,
    EXEC_POW,
    EXEC_LSHIFT,
    EXEC_RSHIFT,
    EXEC_BITAND,
    EXEC_BITOR,
    EXEC_BITXOR,
    EXEC_OP_BAD,
    EXEC_UNARY_INVERT,

    EXEC_JMP,
    EXEC_JZ,
    EXEC_JNZ,

    EXEC_CALL_USER,
    EXEC_CALL_BUILTIN,
    EXEC_CALL_BUILTIN_KW,
    EXEC_CALL_BUILTIN_EX,
    EXEC_CALL_METHOD,
    EXEC_CALL_OBJ,
    EXEC_CALL_OBJ_KW,
    EXEC_CALL_OBJ_EX,
    EXEC_RET,

    EXEC_GET_ATTR,
    EXEC_STORE_ATTR,
    EXEC_INDEX,
    EXEC_STORE_INDEX,
    EXEC_GET_ITER,
    EXEC_FOR_ITER,
    EXEC_BUILD_LIST,
    EXEC_BUILD_TUPLE,
    EXEC_BUILD_DICT,
    EXEC_BUILD_SET,
    EXEC_BUILD_SLICE,
    EXEC_CONCAT,
    EXEC_UNPACK_SEQUENCE,
    EXEC_LIST_EXTEND,
    EXEC_DICT_MERGE,
    EXEC_DICT_UPDATE,

    EXEC_MAKE_CLOSURE,
    EXEC_CELLIFY,
    EXEC_LOAD_CELL_REF,
    EXEC_LOAD_DEREF,
    EXEC_IMPORT,
    EXEC_TRY,
    EXEC_END_TRY,
    EXEC_RAISE,

    // Unsandboxed-only fused fast-path opcodes
    EXEC_FOR_RANGE_INIT,
    EXEC_FOR_RANGE_NEXT,
    EXEC_FOR_RANGE_NEXT_LOCAL,
    EXEC_FOR_RANGE_NEXT_GLOBAL,
    EXEC_LOCAL_IMM_LT_JZ,
    EXEC_LOCAL_IMM_LE_JZ,
    EXEC_LOCAL_IMM_EQ_JZ,
    EXEC_LOCAL_IMM_SUB,
    EXEC_LOCAL_IMM_ADD,
    EXEC_LOCAL_IMM_MUL,
    EXEC_LOCAL_LOCAL_ADD_STORE,
    EXEC_GLOBAL_IMM_MUL,
    EXEC_GLOBAL_IMM_ADD,
    EXEC_ADD_STORE_GLOBAL,

    EXEC_OP_COUNT
};

constexpr std::int64_t kMaxCoreOpcode = CORE_HALT;
constexpr std::int64_t kMaxBinOpId = 22;
constexpr std::int64_t kClosureFlagVarargs = 1;
constexpr std::int64_t kClosureFlagKwargs = 2;
constexpr std::int64_t kClosureFlagLegacy = 4;
constexpr std::int64_t kDenseTableLimit = 65536;
constexpr std::size_t kMaxPreallocLocals = 4096;
constexpr std::int64_t kExactFloatIntLimit = (1LL << 53);

inline bool checked_add(std::int64_t left, std::int64_t right, std::int64_t& result) noexcept {
    if ((right > 0 && left > std::numeric_limits<std::int64_t>::max() - right)
        || (right < 0 && left < std::numeric_limits<std::int64_t>::min() - right)) {
        return false;
    }
    result = left + right;
    return true;
}

inline bool checked_subtract(std::int64_t left, std::int64_t right, std::int64_t& result) noexcept {
    if ((right < 0 && left > std::numeric_limits<std::int64_t>::max() + right)
        || (right > 0 && left < std::numeric_limits<std::int64_t>::min() + right)) {
        return false;
    }
    result = left - right;
    return true;
}

inline bool checked_multiply(std::int64_t left, std::int64_t right, std::int64_t& result) noexcept {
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

inline bool checked_floordiv(std::int64_t left, std::int64_t right, std::int64_t& result) noexcept {
    if (right == 0 || (left == std::numeric_limits<std::int64_t>::min() && right == -1)) {
        return false;
    }
    std::int64_t q = left / right;
    const std::int64_t r = left % right;
    if (r != 0 && ((r < 0) != (right < 0))) {
        --q;
    }
    result = q;
    return true;
}

inline bool checked_mod(std::int64_t left, std::int64_t right, std::int64_t& result) noexcept {
    if (right == 0 || (left == std::numeric_limits<std::int64_t>::min() && right == -1)) {
        return false;
    }
    std::int64_t r = left % right;
    if (r != 0 && ((r < 0) != (right < 0))) {
        r += right;
    }
    result = r;
    return true;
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
                case Value::Tag::UNINIT:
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

    if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
        std::int64_t int_res = 0;
        switch (op) {
            case 1:
                if (checked_add(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            case 2:
                if (checked_subtract(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            case 3:
                if (checked_multiply(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            case 5:
                if (checked_mod(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            case 6:
                return Value(left.data.i == right.data.i);
            case 7:
                return Value(left.data.i < right.data.i);
            case 8:
                return Value(left.data.i > right.data.i);
            case 9:
                return Value(left.data.i != right.data.i);
            case 10:
                return Value(left.data.i <= right.data.i);
            case 11:
                return Value(left.data.i >= right.data.i);
            case 16:
                if (checked_floordiv(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            default:
                break;
        }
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
    return Value::from_stolen_python(result);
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

pybind11::object check_and_materialize_iterable(
    const pybind11::object& iterable,
    std::size_t budget,
    const char* what,
    bool skip_mapping = false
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
    bool allow_type_unwrap = true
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

struct StepsGuard {
    std::uint64_t& dst;
    const std::uint64_t& src;
    ~StepsGuard() { dst = src; }
};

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

inline std::uint64_t compute_range_remaining(std::int64_t start, std::int64_t stop, std::int64_t step) noexcept {
    if (step > 0) {
        if (start >= stop) {
            return 0;
        }
        const std::uint64_t span = static_cast<std::uint64_t>(stop) - static_cast<std::uint64_t>(start);
        const std::uint64_t ustep = static_cast<std::uint64_t>(step);
        return (span - 1ULL) / ustep + 1ULL;
    }
    if (start <= stop) {
        return 0;
    }
    const std::uint64_t span = static_cast<std::uint64_t>(start) - static_cast<std::uint64_t>(stop);
    const std::uint64_t ustep = 0ULL - static_cast<std::uint64_t>(step);
    return (span - 1ULL) / ustep + 1ULL;
}

inline ExecOp binop_to_exec_op(std::int64_t op_id) noexcept {
    switch (op_id) {
        case 1: return EXEC_ADD;
        case 2: return EXEC_SUB;
        case 3: return EXEC_MUL;
        case 4: return EXEC_TRUEDIV;
        case 5: return EXEC_MOD;
        case 6: return EXEC_EQ;
        case 7: return EXEC_LT;
        case 8: return EXEC_GT;
        case 9: return EXEC_NE;
        case 10: return EXEC_LE;
        case 11: return EXEC_GE;
        case 12: return EXEC_IN;
        case 13: return EXEC_NOT_IN;
        case 14: return EXEC_IS;
        case 15: return EXEC_IS_NOT;
        case 16: return EXEC_FLOORDIV;
        case 17: return EXEC_POW;
        case 18: return EXEC_LSHIFT;
        case 19: return EXEC_RSHIFT;
        case 20: return EXEC_BITAND;
        case 21: return EXEC_BITOR;
        case 22: return EXEC_BITXOR;
        default: return EXEC_OP_BAD;
    }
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
            if (instr.op == CORE_PUSH_STR && index > 0 && raw_args[index] > 65535) {
                throw pybind11::value_error("native VM string code point exceeds MAX_LINE");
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
    for (const auto item : source_funcs) {
        const auto func_id = pybind11::cast<std::int64_t>(item.first);
        const auto bounds = item.second.cast<pybind11::sequence>();
        const FuncBounds fb{bounds[0].cast<std::int64_t>(), bounds[1].cast<std::int64_t>(), 0};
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

void VM::hydrate_globals_from_dict() {
    const std::size_t count = global_slot_keys_.size();
    global_slots_.assign(count, Value::uninit());
    global_dirty_.assign(count, 0);
    if (count == 0 || PyDict_Size(globals_.ptr()) == 0) {
        return;
    }
    for (std::size_t idx = 0; idx < count; ++idx) {
        PyObject* val = PyDict_GetItemWithError(globals_.ptr(), global_slot_keys_[idx]);
        if (val != nullptr) {
            global_slots_[idx] = Value::from_python(pybind11::handle(val));
        } else if (PyErr_Occurred()) {
            throw pybind11::error_already_set();
        }
    }
}

void VM::flush_globals_to_dict(bool suppress_errors) {
    const std::size_t count = global_slots_.size();
    for (std::size_t idx = 0; idx < count; ++idx) {
        if (!global_dirty_[idx]) {
            continue;
        }
        global_dirty_[idx] = 0;
        const Value& val = global_slots_[idx];
        if (val.tag == Value::Tag::UNINIT) {
            continue;
        }
        int rc = 0;
        if (val.tag == Value::Tag::PYOBJ) {
            rc = PyDict_SetItem(globals_.ptr(), global_slot_keys_[idx], val.data.obj);
        } else {
            PyObject* converted = nullptr;
            try {
                converted = val.to_python_new_ref();
            } catch (...) {
                if (suppress_errors) {
                    PyErr_Clear();
                    continue;
                }
                throw;
            }
            rc = PyDict_SetItem(globals_.ptr(), global_slot_keys_[idx], converted);
            Py_DECREF(converted);
        }
        if (rc < 0) {
            if (suppress_errors) {
                PyErr_Clear();
            } else {
                throw pybind11::error_already_set();
            }
        }
    }
}

void VM::clear_global_slots() noexcept {
    global_slots_.clear();
    global_dirty_.clear();
}

void VM::prune_range_stack(std::size_t target_call_depth, std::size_t target_stack_depth) noexcept {
    while (!range_stack_.empty()) {
        const auto& top = range_stack_.back();
        if (top.call_depth > target_call_depth
            || (top.call_depth == target_call_depth && top.sentinel_depth >= target_stack_depth)) {
            range_stack_.pop_back();
        } else {
            break;
        }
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

const VM::FuncBounds* VM::find_func(const LoweredProgram& prog, std::int64_t func_id) noexcept {
    if (func_id >= 0 && static_cast<std::size_t>(func_id) < prog.dense_funcs.size()) {
        const auto& bounds = prog.dense_funcs[static_cast<std::size_t>(func_id)];
        return bounds.entry >= 0 ? &bounds : nullptr;
    }
    const auto found = prog.sparse_funcs.find(func_id);
    return found != prog.sparse_funcs.end() ? &found->second : nullptr;
}

Value VM::pop(const char* label) {
    if (stack_.empty()) {
        raise_space_error("StackUnderflow", std::string("stack underflow while popping ") + label);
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

VM::Frame VM::make_frame(
    std::int64_t return_ip,
    std::size_t local_count,
    std::size_t prealloc_locals,
    std::size_t stack_depth,
    pybind11::object cells
) {
    Frame frame;
    frame.return_ip = return_ip;
    frame.stack_depth = stack_depth;
    if (!locals_pool_.empty()) {
        frame.locals = std::move(locals_pool_.back());
        locals_pool_.pop_back();
        frame.locals.clear();
    }
    const std::size_t target_size = std::max(local_count, prealloc_locals);
    frame.locals.assign(target_size, Value::uninit());
    frame.closure_cells = std::move(cells);
    return frame;
}

void VM::recycle_frame(Frame&& frame) {
    constexpr std::size_t kMaxPooledFrames = 64;
    if (locals_pool_.size() < kMaxPooledFrames) {
        frame.locals.clear();
        locals_pool_.push_back(std::move(frame.locals));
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
        while (call_stack_.size() > frame.call_depth) {
            recycle_frame(std::move(call_stack_.back()));
            call_stack_.pop_back();
        }
        prune_range_stack(frame.call_depth, frame.stack_depth);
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
        if (id >= 0 && static_cast<std::size_t>(id) < kTotalBuiltinSlots) {
            sandbox.builtin_overrides[static_cast<std::size_t>(id)] =
                pybind11::reinterpret_borrow<pybind11::object>(item.second);
        }
    }
}

template <bool Sandboxed>
pybind11::object VM::resolve_builtin(std::int64_t func_id, SandboxContext* sandbox) {
    if constexpr (Sandboxed) {
        if (func_id >= 0 && static_cast<std::size_t>(func_id) < kTotalBuiltinSlots) {
            const auto& override_obj = sandbox->builtin_overrides[static_cast<std::size_t>(func_id)];
            if (override_obj) {
                return override_obj;
            }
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
    const auto& prog = ensure_lowered(/*fuse=*/true);
    return run_impl<false>(prog, 0, nullptr);
}

pybind11::dict VM::execute_sandboxed(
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
    pybind11::object result = run_impl<true>(prog, start_ip, &sandbox);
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
    const auto& prog = ensure_lowered(/*fuse=*/false);
    stack_.clear();
    call_stack_.clear();
    try_stack_.clear();
    range_stack_.clear();
    current_ip_ = 0;
    last_steps_ = 0;
    return execute_sandboxed(
        prog,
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
    const auto& prog = ensure_lowered(/*fuse=*/false);
    const FuncBounds* found = find_func(prog, func_id);
    if (found == nullptr) {
        raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id));
    }
    stack_.clear();
    call_stack_.clear();
    try_stack_.clear();
    range_stack_.clear();
    current_ip_ = found->entry;
    last_steps_ = 0;

    const std::size_t arg_count = static_cast<std::size_t>(args.size());
    pybind11::object cells_obj = closure_cells.is_none() ? pybind11::object() : closure_cells;
    Frame frame = make_frame(prog.halt_ip, arg_count, found->max_locals, 0, std::move(cells_obj));
    for (std::size_t idx = 0; idx < arg_count; ++idx) {
        frame.locals[idx] = Value::from_python(args[static_cast<pybind11::ssize_t>(idx)]);
    }
    call_stack_.push_back(std::move(frame));

    return execute_sandboxed(
        prog,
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
    if (count < 0 || static_cast<std::uint64_t>(count) > stack_.size()) {
        raise_space_error("StackUnderflow", "stack underflow while popping call argument");
    }
    const auto n = static_cast<std::size_t>(count);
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
    if (count < 0 || static_cast<std::uint64_t>(count) > stack_.size() / 2) {
        raise_space_error("StackUnderflow", "stack underflow while popping keyword arguments", line);
    }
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
    const LoweredProgram& prog,
    const pybind11::object& callable,
    std::vector<pybind11::object>& positional_values,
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
        const FuncBounds* function = find_func(prog, func_id_value);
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
            if (arg_count < 0 || positional_values.size() != static_cast<std::size_t>(arg_count)) {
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
                function->max_locals,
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
            function->max_locals,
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
                if (!positional_values.empty()) {
                    bound_self = positional_values[0];
                }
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
        if constexpr (Sandboxed) {
            if (static_cast<std::size_t>(PyDict_Size(target.ptr())) > sandbox->max_seq_len) {
                throw SandboxAbort("resource_limit", "dict size exceeds sandbox limit");
            }
        }
    }
    stack_.push_back(Value::from_python(target));
}

pybind11::object VM::build_closure(const LoweredProgram& prog, std::size_t base, std::int32_t line) {
    const auto func_id = extra_args_[base];
    if (find_func(prog, func_id) == nullptr) {
        raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id), line);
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
            raise_space_error("RuntimeError", "invalid closure signature", line);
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
        raise_space_error("RuntimeError", "invalid closure signature", line);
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
pybind11::object VM::run_impl(
    const LoweredProgram& prog,
    std::int64_t start_ip,
    SandboxContext* sandbox
) {
    struct GlobalSlotsGuard {
        VM& vm;
        bool active = true;
        explicit GlobalSlotsGuard(VM& owner) : vm(owner) {
            vm.hydrate_globals_from_dict();
        }
        void finish_normal() {
            if (active) {
                active = false;
                vm.flush_globals_to_dict(false);
                vm.clear_global_slots();
            }
        }
        ~GlobalSlotsGuard() {
            if (active) {
                active = false;
                pybind11::error_scope err_scope;
                vm.flush_globals_to_dict(true);
                vm.clear_global_slots();
            }
        }
    };

    GlobalSlotsGuard global_guard{*this};
    range_stack_.clear();

    const ExecInstr* const code = prog.instrs.data();
    const auto instr_count = static_cast<std::int64_t>(prog.instrs.size());
    const std::int64_t end_ip = prog.halt_ip - 1;
    std::int64_t ip = start_ip;

    const auto load_local_value = [&](std::size_t slot, std::int32_t line) -> Value {
        if (call_stack_.empty()) {
            raise_space_error("UndefinedName", "LOAD_LOCAL outside function", line);
        }
        const auto& frame = call_stack_.back();
        if (slot >= frame.locals.size() || frame.locals[slot].tag == Value::Tag::UNINIT) {
            raise_space_error("UndefinedName", "undefined local slot " + std::to_string(slot), line);
        }
        const auto& local = frame.locals[slot];
        if (local.tag == Value::Tag::PYOBJ && is_cell(local)) {
            PyObject* initialized = PyObject_GetAttr(local.data.obj, cell_initialized_name_.ptr());
            if (initialized == nullptr) {
                throw pybind11::error_already_set();
            }
            const bool is_initialized = (initialized == Py_True);
            Py_DECREF(initialized);
            if (!is_initialized) {
                raise_space_error("UndefinedName", "undefined local slot " + std::to_string(slot), line);
            }
            PyObject* cell_value = PyObject_GetAttr(local.data.obj, cell_value_name_.ptr());
            if (cell_value == nullptr) {
                throw pybind11::error_already_set();
            }
            return Value::from_stolen_python(cell_value);
        }
        return local;
    };

    const auto store_local_value = [&](std::size_t slot, Value&& value, std::int32_t line) {
        if (call_stack_.empty()) {
            raise_space_error("UndefinedName", "STORE_LOCAL outside function", line);
        }
        auto& frame = call_stack_.back();
        if (frame.locals.size() <= slot) {
            frame.locals.resize(slot + 1, Value::uninit());
        }
        if (frame.locals[slot].tag == Value::Tag::PYOBJ && is_cell(frame.locals[slot])) {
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
            return;
        }
        frame.locals[slot] = std::move(value);
    };

    const auto load_global_slot_value = [&](std::uint16_t slot, std::int32_t line, std::int64_t exec_ip) -> Value {
        const Value& cached = global_slots_[slot];
        if (cached.tag != Value::Tag::UNINIT) {
            return cached;
        }
        PyObject* val = PyDict_GetItemWithError(globals_.ptr(), global_slot_keys_[slot]);
        if (val != nullptr) {
            global_slots_[slot] = Value::from_python(pybind11::handle(val));
            return global_slots_[slot];
        }
        if (PyErr_Occurred()) {
            throw pybind11::error_already_set();
        }
        const auto name_id = core_instrs_[static_cast<std::size_t>(prog.debug[static_cast<std::size_t>(exec_ip)].core_ip)].arg0;
        raise_space_error("UndefinedName", "undefined global " + name(name_id), line);
    };

    const auto check_binary_stack = [&](std::int32_t line) {
        if (stack_.size() < 2) {
            raise_space_error(
                "StackUnderflow",
                stack_.empty() ? "stack underflow while popping rhs" : "stack underflow while popping lhs",
                line
            );
        }
    };

    const auto for_iter_python_fallback = [&](std::int64_t target, std::int32_t line, bool push_item, Value& out_item) -> bool {
        if (stack_.empty()) {
            raise_space_error("StackUnderflow", "stack underflow while iterating", line);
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
            return false;
        }
        if (push_item) {
            stack_.push_back(Value::from_stolen_python(item));
        } else {
            out_item = Value::from_stolen_python(item);
        }
        return true;
    };

    while (ip >= 0 && ip != end_ip && ip < instr_count) {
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
        const auto& meta = prog.debug[static_cast<std::size_t>(ip)];
        current_ip_ = meta.core_ip;
        const auto& instr = code[static_cast<std::size_t>(ip)];

        const auto dispatch_exception = [&](const pybind11::object& original) {
            auto exception = original;
            const int is_space_error = PyObject_IsInstance(exception.ptr(), space_error_type_.ptr());
            if (is_space_error < 0) {
                throw pybind11::error_already_set();
            }
            if (!is_space_error) {
                exception = runtime_error_type_(
                    meta.line,
                    meta.core_ip,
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
            &&op_nop, &&op_halt, &&op_def,
            &&op_push_int, &&op_push_none, &&op_push_str, &&op_dup, &&op_swap, &&op_drop, &&op_over, &&op_rot, &&op_stack_bad,
            &&op_load_local, &&op_store_local, &&op_load_global, &&op_store_global,
            &&op_add, &&op_sub, &&op_mul, &&op_truediv, &&op_mod,
            &&op_eq, &&op_lt, &&op_gt, &&op_ne, &&op_le, &&op_ge,
            &&op_in, &&op_not_in, &&op_is, &&op_is_not,
            &&op_floordiv, &&op_pow, &&op_lshift, &&op_rshift, &&op_bitand, &&op_bitor, &&op_bitxor,
            &&op_op_bad, &&op_unary_invert,
            &&op_jmp, &&op_jz, &&op_jnz,
            &&op_call_user, &&op_call_builtin, &&op_call_builtin_kw, &&op_call_builtin_ex,
            &&op_call_method, &&op_call_obj, &&op_call_obj_kw, &&op_call_obj_ex, &&op_ret,
            &&op_get_attr, &&op_store_attr, &&op_index, &&op_store_index,
            &&op_get_iter, &&op_for_iter,
            &&op_build_list, &&op_build_tuple, &&op_build_dict, &&op_build_set, &&op_build_slice,
            &&op_concat, &&op_unpack_sequence, &&op_list_extend, &&op_dict_merge, &&op_dict_update,
            &&op_make_closure, &&op_cellify, &&op_load_cell_ref, &&op_load_deref,
            &&op_import, &&op_try, &&op_end_try, &&op_raise,
            &&op_for_range_init, &&op_for_range_next, &&op_for_range_next_local, &&op_for_range_next_global,
            &&op_local_imm_lt_jz, &&op_local_imm_le_jz, &&op_local_imm_eq_jz,
            &&op_local_imm_sub, &&op_local_imm_add, &&op_local_imm_mul,
            &&op_local_local_add_store, &&op_global_imm_mul, &&op_global_imm_add, &&op_add_store_global,
        };
        static_assert(
            std::size(dispatch_table) == static_cast<std::size_t>(EXEC_OP_COUNT),
            "dispatch_table must cover every ExecOp"
        );
        goto *dispatch_table[instr.op];
#endif
        switch (instr.op) {
            case EXEC_NOP:
#if defined(__GNUC__) || defined(__clang__)
            op_nop:
#endif
                ++ip;
                break;

            case EXEC_HALT: {
#if defined(__GNUC__) || defined(__clang__)
            op_halt:
#endif
                pybind11::object res = pybind11::none();
                if (!stack_.empty()) {
                    auto top = pop("halt result");
                    if (top.tag != Value::Tag::UNINIT) {
                        res = top.to_python();
                    }
                }
                global_guard.finish_normal();
                return res;
            }

            case EXEC_DEF:
#if defined(__GNUC__) || defined(__clang__)
            op_def:
#endif
                ip = instr.imm.i64;
                break;

            case EXEC_PUSH_INT:
#if defined(__GNUC__) || defined(__clang__)
            op_push_int:
#endif
                stack_.emplace_back(instr.imm.i64);
                ++ip;
                break;

            case EXEC_PUSH_NONE:
#if defined(__GNUC__) || defined(__clang__)
            op_push_none:
#endif
                stack_.emplace_back();
                ++ip;
                break;

            case EXEC_PUSH_STR:
#if defined(__GNUC__) || defined(__clang__)
            op_push_str:
#endif
                stack_.push_back(Value::from_borrowed_pyobj(static_cast<PyObject*>(instr.imm.ptr)));
                ++ip;
                break;

            case EXEC_DUP:
#if defined(__GNUC__) || defined(__clang__)
            op_dup:
#endif
                if (stack_.empty()) {
                    raise_space_error("StackUnderflow", "dup requires 1 value", meta.line);
                }
                stack_.push_back(stack_.back());
                ++ip;
                break;

            case EXEC_SWAP: {
#if defined(__GNUC__) || defined(__clang__)
            op_swap:
#endif
                if (stack_.size() < 2) {
                    raise_space_error("StackUnderflow", "swap requires 2 values", meta.line);
                }
                stack_[stack_.size() - 1].swap(stack_[stack_.size() - 2]);
                ++ip;
                break;
            }

            case EXEC_DROP:
#if defined(__GNUC__) || defined(__clang__)
            op_drop:
#endif
                if (stack_.empty()) {
                    raise_space_error("StackUnderflow", "drop requires 1 value", meta.line);
                }
                if constexpr (!Sandboxed) {
                    if (stack_.back().tag == Value::Tag::UNINIT
                        && !range_stack_.empty()
                        && range_stack_.back().call_depth == call_stack_.size()
                        && range_stack_.back().sentinel_depth == stack_.size() - 1) {
                        range_stack_.pop_back();
                    }
                }
                stack_.pop_back();
                ++ip;
                break;

            case EXEC_OVER:
#if defined(__GNUC__) || defined(__clang__)
            op_over:
#endif
                if (stack_.size() < 2) {
                    raise_space_error("StackUnderflow", "over requires 2 values", meta.line);
                }
                stack_.push_back(stack_[stack_.size() - 2]);
                ++ip;
                break;

            case EXEC_ROT: {
#if defined(__GNUC__) || defined(__clang__)
            op_rot:
#endif
                if (stack_.size() < 3) {
                    raise_space_error("StackUnderflow", "rot requires 3 values", meta.line);
                }
                const std::size_t n = stack_.size();
                Value a = std::move(stack_[n - 3]);
                stack_[n - 3] = std::move(stack_[n - 2]);
                stack_[n - 2] = std::move(stack_[n - 1]);
                stack_[n - 1] = std::move(a);
                ++ip;
                break;
            }

            case EXEC_STACK_BAD:
#if defined(__GNUC__) || defined(__clang__)
            op_stack_bad:
#endif
                raise_space_error("ParseError", "unsupported stack op " + std::to_string(instr.imm.i64), meta.line);

            case EXEC_LOAD_LOCAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_local:
#endif
                if (call_stack_.empty()) {
                    raise_space_error("UndefinedName", "LOAD_LOCAL outside function", meta.line);
                }
                const std::int64_t raw_slot = instr.aux == 0 ? static_cast<std::int64_t>(instr.a) : instr.imm.i64;
                const auto& frame = call_stack_.back();
                if (raw_slot < 0 || raw_slot >= static_cast<std::int64_t>(frame.locals.size())) {
                    raise_space_error("UndefinedName", "undefined local slot " + std::to_string(raw_slot), meta.line);
                }
                const auto& local = frame.locals[static_cast<std::size_t>(raw_slot)];
                if (local.tag == Value::Tag::UNINIT) {
                    raise_space_error("UndefinedName", "undefined local slot " + std::to_string(raw_slot), meta.line);
                }
                if (local.tag == Value::Tag::PYOBJ && is_cell(local)) {
                    PyObject* initialized = PyObject_GetAttr(local.data.obj, cell_initialized_name_.ptr());
                    if (initialized == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    const bool is_initialized = (initialized == Py_True);
                    Py_DECREF(initialized);
                    if (!is_initialized) {
                        raise_space_error("UndefinedName", "undefined local slot " + std::to_string(raw_slot), meta.line);
                    }
                    PyObject* cell_value = PyObject_GetAttr(local.data.obj, cell_value_name_.ptr());
                    if (cell_value == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    stack_.push_back(Value::from_stolen_python(cell_value));
                } else {
                    stack_.push_back(local);
                }
                ++ip;
                break;
            }

            case EXEC_STORE_LOCAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_local:
#endif
                const std::int64_t raw_slot = instr.aux == 0 ? static_cast<std::int64_t>(instr.a) : instr.imm.i64;
                if (call_stack_.empty() || raw_slot < 0) {
                    raise_space_error("UndefinedName", "STORE_LOCAL outside function", meta.line);
                }
                const auto slot = static_cast<std::size_t>(raw_slot);
                if constexpr (Sandboxed) {
                    if (slot > sandbox->max_local_slot) {
                        throw SandboxAbort("resource_limit", "local slot index exceeds sandbox limit");
                    }
                }
                auto value = pop("local value");
                store_local_value(slot, std::move(value), meta.line);
                ++ip;
                break;
            }

            case EXEC_LOAD_GLOBAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_global:
#endif
                if (instr.aux == 0) {
                    const Value& cached = global_slots_[instr.a];
                    if (cached.tag != Value::Tag::UNINIT) {
                        stack_.push_back(cached);
                        ++ip;
                        break;
                    }
                    stack_.push_back(load_global_slot_value(instr.a, meta.line, ip));
                    ++ip;
                    break;
                }
                const std::int64_t name_id = instr.imm.i64;
                PyObject* key = name_object(name_id);
                PyObject* value = PyDict_GetItemWithError(globals_.ptr(), key);
                if (value == nullptr) {
                    if (PyErr_Occurred()) {
                        throw pybind11::error_already_set();
                    }
                    raise_space_error("UndefinedName", "undefined global " + name(name_id), meta.line);
                }
                stack_.push_back(Value::from_python(pybind11::handle(value)));
                ++ip;
                break;
            }

            case EXEC_STORE_GLOBAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_global:
#endif
                auto value = pop("global value");
                if (instr.aux == 0) {
                    global_slots_[instr.a] = std::move(value);
                    global_dirty_[instr.a] = 1;
                    ++ip;
                    break;
                }
                PyObject* key = name_object(instr.imm.i64);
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

            // --- First-class split binary / comparison / bitwise ops ---
            case EXEC_ADD: {
#if defined(__GNUC__) || defined(__clang__)
            op_add:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    std::int64_t res = 0;
                    if (checked_add(left.data.i, right.data.i, res)) {
                        left.data.i = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                } else if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    const double res = left.data.f + right.data.f;
                    if (!std::isnan(res)) {
                        left.data.f = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(1, lhs, rhs, bit_length_name_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(1, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_SUB: {
#if defined(__GNUC__) || defined(__clang__)
            op_sub:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    std::int64_t res = 0;
                    if (checked_subtract(left.data.i, right.data.i, res)) {
                        left.data.i = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                } else if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    const double res = left.data.f - right.data.f;
                    if (!std::isnan(res)) {
                        left.data.f = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(2, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_MUL: {
#if defined(__GNUC__) || defined(__clang__)
            op_mul:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    std::int64_t res = 0;
                    if (checked_multiply(left.data.i, right.data.i, res)) {
                        left.data.i = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                } else if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    const double res = left.data.f * right.data.f;
                    if (!std::isnan(res)) {
                        left.data.f = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(3, lhs, rhs, bit_length_name_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(3, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_TRUEDIV: {
#if defined(__GNUC__) || defined(__clang__)
            op_truediv:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT && right.data.f != 0.0) {
                    const double res = left.data.f / right.data.f;
                    if (!std::isnan(res)) {
                        left.data.f = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                } else if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT
                    && right.data.i != 0
                    && left.data.i > -kExactFloatIntLimit && left.data.i < kExactFloatIntLimit
                    && right.data.i > -kExactFloatIntLimit && right.data.i < kExactFloatIntLimit) {
                    left = Value(static_cast<double>(left.data.i) / static_cast<double>(right.data.i));
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(4, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_MOD: {
#if defined(__GNUC__) || defined(__clang__)
            op_mod:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    std::int64_t res = 0;
                    if (checked_mod(left.data.i, right.data.i, res)) {
                        left.data.i = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(5, lhs, rhs, bit_length_name_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(5, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_FLOORDIV: {
#if defined(__GNUC__) || defined(__clang__)
            op_floordiv:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    std::int64_t res = 0;
                    if (checked_floordiv(left.data.i, right.data.i, res)) {
                        left.data.i = res;
                        stack_.pop_back();
                        ++ip;
                        break;
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(16, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_EQ: {
#if defined(__GNUC__) || defined(__clang__)
            op_eq:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left = Value(left.data.i == right.data.i);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    left = Value(left.data.f == right.data.f);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(6, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_LT: {
#if defined(__GNUC__) || defined(__clang__)
            op_lt:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left = Value(left.data.i < right.data.i);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    left = Value(left.data.f < right.data.f);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(7, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_GT: {
#if defined(__GNUC__) || defined(__clang__)
            op_gt:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left = Value(left.data.i > right.data.i);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    left = Value(left.data.f > right.data.f);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(8, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_NE: {
#if defined(__GNUC__) || defined(__clang__)
            op_ne:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left = Value(left.data.i != right.data.i);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    left = Value(left.data.f != right.data.f);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(9, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_LE: {
#if defined(__GNUC__) || defined(__clang__)
            op_le:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left = Value(left.data.i <= right.data.i);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    left = Value(left.data.f <= right.data.f);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(10, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_GE: {
#if defined(__GNUC__) || defined(__clang__)
            op_ge:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left = Value(left.data.i >= right.data.i);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::FLOAT) {
                    left = Value(left.data.f >= right.data.f);
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(11, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IN: {
#if defined(__GNUC__) || defined(__clang__)
            op_in:
#endif
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                stack_.push_back(numeric_binary(12, lhs, rhs));
                ++ip;
                break;
            }

            case EXEC_NOT_IN: {
#if defined(__GNUC__) || defined(__clang__)
            op_not_in:
#endif
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                stack_.push_back(numeric_binary(13, lhs, rhs));
                ++ip;
                break;
            }

            case EXEC_IS: {
#if defined(__GNUC__) || defined(__clang__)
            op_is:
#endif
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                stack_.push_back(numeric_binary(14, lhs, rhs));
                ++ip;
                break;
            }

            case EXEC_IS_NOT: {
#if defined(__GNUC__) || defined(__clang__)
            op_is_not:
#endif
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                stack_.push_back(numeric_binary(15, lhs, rhs));
                ++ip;
                break;
            }

            case EXEC_POW: {
#if defined(__GNUC__) || defined(__clang__)
            op_pow:
#endif
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(17, lhs, rhs, bit_length_name_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(17, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_LSHIFT: {
#if defined(__GNUC__) || defined(__clang__)
            op_lshift:
#endif
                check_binary_stack(meta.line);
                if constexpr (!Sandboxed) {
                    const std::size_t n = stack_.size();
                    Value& left = stack_[n - 2];
                    const Value& right = stack_[n - 1];
                    if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT
                        && right.data.i >= 0 && right.data.i < 63) {
                        if (left.data.i == 0) {
                            stack_.pop_back();
                            ++ip;
                            break;
                        }
                        if (left.data.i > 0
                            && left.data.i <= (std::numeric_limits<std::int64_t>::max() >> right.data.i)) {
                            left.data.i = static_cast<std::int64_t>(
                                static_cast<std::uint64_t>(left.data.i) << right.data.i
                            );
                            stack_.pop_back();
                            ++ip;
                            break;
                        }
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(18, lhs, rhs, bit_length_name_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(18, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_RSHIFT: {
#if defined(__GNUC__) || defined(__clang__)
            op_rshift:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT && right.data.i >= 0) {
                    if (right.data.i >= 63) {
                        left.data.i = left.data.i < 0 ? -1 : 0;
                    } else if (left.data.i >= 0) {
                        left.data.i >>= right.data.i;
                    } else {
                        left.data.i = ~((~left.data.i) >> right.data.i);
                    }
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(19, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_BITAND: {
#if defined(__GNUC__) || defined(__clang__)
            op_bitand:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left.data.i &= right.data.i;
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(20, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_BITOR: {
#if defined(__GNUC__) || defined(__clang__)
            op_bitor:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left.data.i |= right.data.i;
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(21, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_BITXOR: {
#if defined(__GNUC__) || defined(__clang__)
            op_bitxor:
#endif
                check_binary_stack(meta.line);
                const std::size_t n = stack_.size();
                Value& left = stack_[n - 2];
                const Value& right = stack_[n - 1];
                if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
                    left.data.i ^= right.data.i;
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(22, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_OP_BAD: {
#if defined(__GNUC__) || defined(__clang__)
            op_op_bad:
#endif
                (void)pop("rhs");
                (void)pop("lhs");
                raise_space_error("ParseError", "unsupported op_id " + std::to_string(instr.imm.i64), meta.line);
            }

            case EXEC_UNARY_INVERT: {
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

            // --- Jumps ---
            case EXEC_JMP:
#if defined(__GNUC__) || defined(__clang__)
            op_jmp:
#endif
                if (instr.aux != 0) {
                    raise_space_error("JumpOutOfRange", "jump target " + std::to_string(instr.imm.i64) + " out of range", meta.line);
                }
                ip = instr.imm.i64;
                break;

            case EXEC_JZ: {
#if defined(__GNUC__) || defined(__clang__)
            op_jz:
#endif
                if (instr.aux != 0) {
                    raise_space_error("JumpOutOfRange", "jump target " + std::to_string(instr.imm.i64) + " out of range", meta.line);
                }
                const bool condition = pop("condition").truthy();
                ip = !condition ? instr.imm.i64 : (ip + 1);
                break;
            }

            case EXEC_JNZ: {
#if defined(__GNUC__) || defined(__clang__)
            op_jnz:
#endif
                if (instr.aux != 0) {
                    raise_space_error("JumpOutOfRange", "jump target " + std::to_string(instr.imm.i64) + " out of range", meta.line);
                }
                const bool condition = pop("condition").truthy();
                ip = condition ? instr.imm.i64 : (ip + 1);
                break;
            }

            // --- Calls & Return ---
            case EXEC_CALL_USER: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_user:
#endif
                if constexpr (Sandboxed) {
                    if (call_stack_.size() >= sandbox->max_call_depth) {
                        throw SandboxAbort("resource_limit", "call stack depth exceeds sandbox limit");
                    }
                }
                std::int64_t func_id = 0;
                std::size_t positional_count = 0;
                std::int64_t entry_ip = -1;
                std::size_t prealloc_locals = 0;
                if (instr.aux == 0) {
                    positional_count = static_cast<std::size_t>(instr.a);
                    entry_ip = static_cast<std::int64_t>(instr.mid.i32);
                    func_id = static_cast<std::int64_t>(instr.imm.targets.x);
                    prealloc_locals = static_cast<std::size_t>(instr.imm.targets.y);
                } else {
                    const auto& ci = core_instrs_[static_cast<std::size_t>(meta.core_ip)];
                    func_id = ci.arg0;
                    positional_count = static_cast<std::size_t>(ci.arg1);
                    const FuncBounds* function = find_func(prog, func_id);
                    if (function == nullptr) {
                        raise_space_error("UndefinedFunc", "undefined user function " + std::to_string(func_id), meta.line);
                    }
                    entry_ip = function->entry;
                    prealloc_locals = function->max_locals;
                }
                if (stack_.size() < positional_count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping function argument", meta.line);
                }
                const std::size_t start = stack_.size() - positional_count;
                Frame frame = make_frame(ip + 1, positional_count, prealloc_locals, start);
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
                ip = entry_ip;
                break;
            }

            case EXEC_CALL_BUILTIN: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_builtin:
#endif
                std::int64_t func_id = 0;
                std::size_t arg_count = 0;
                if (instr.aux == 0) {
                    func_id = static_cast<std::int64_t>(instr.mid.i32);
                    arg_count = static_cast<std::size_t>(instr.a);
                } else {
                    const auto& ci = core_instrs_[static_cast<std::size_t>(meta.core_ip)];
                    func_id = ci.arg0;
                    arg_count = static_cast<std::size_t>(ci.arg1);
                }
                PyObject* callable_ptr = nullptr;
                pybind11::object owned_callable;
                if constexpr (Sandboxed) {
                    owned_callable = resolve_builtin<true>(func_id, sandbox);
                    callable_ptr = owned_callable.ptr();
                    if (func_id == 9 && !sandbox->builtin_overrides[9] && arg_count != 1) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                } else {
                    if (instr.aux == 0 && instr.imm.ptr != nullptr) {
                        callable_ptr = static_cast<PyObject*>(instr.imm.ptr);
                    } else {
                        owned_callable = builtin(func_id);
                        callable_ptr = owned_callable.ptr();
                    }
                }
                if (stack_.size() < arg_count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping call argument", meta.line);
                }
                PyObject* raw_result = nullptr;
                if constexpr (Sandboxed) {
                    if (PyType_Check(callable_ptr)) {
                        auto positional_values = pop_positional_args(static_cast<std::int64_t>(arg_count));
                        check_sandbox_type_constructor_call(
                            callable_ptr,
                            positional_values,
                            nullptr,
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                        const std::size_t nargs = positional_values.size();
                        VectorcallBorrowedArgs vargs(nargs + 1);
                        for (std::size_t index = 0; index < nargs; ++index) {
                            vargs.buf[1 + index] = positional_values[index].ptr();
                        }
                        raw_result = PyObject_Vectorcall(
                            callable_ptr,
                            vargs.buf + 1,
                            nargs | PY_VECTORCALL_ARGUMENTS_OFFSET,
                            nullptr
                        );
                    } else {
                        const std::size_t start = stack_.size() - arg_count;
                        VectorcallArgs vargs(arg_count + 1);
                        for (std::size_t index = 0; index < arg_count; ++index) {
                            vargs.buf[1 + index] = stack_[start + index].to_python_new_ref();
                            vargs.owned_end = 2 + index;
                        }
                        stack_.resize(start);
                        raw_result = PyObject_Vectorcall(
                            callable_ptr,
                            vargs.buf + 1,
                            arg_count | PY_VECTORCALL_ARGUMENTS_OFFSET,
                            nullptr
                        );
                    }
                } else {
                    const std::size_t start = stack_.size() - arg_count;
                    VectorcallArgs vargs(arg_count + 1);
                    for (std::size_t index = 0; index < arg_count; ++index) {
                        vargs.buf[1 + index] = stack_[start + index].to_python_new_ref();
                        vargs.owned_end = 2 + index;
                    }
                    stack_.resize(start);
                    raw_result = PyObject_Vectorcall(
                        callable_ptr,
                        vargs.buf + 1,
                        arg_count | PY_VECTORCALL_ARGUMENTS_OFFSET,
                        nullptr
                    );
                }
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

            case EXEC_CALL_BUILTIN_KW: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_builtin_kw:
#endif
                const auto base = static_cast<std::size_t>(instr.mid.u32);
                const std::int64_t func_id = extra_args_[base];
                pybind11::object callable;
                if constexpr (Sandboxed) {
                    callable = resolve_builtin<true>(func_id, sandbox);
                } else if (instr.imm.ptr != nullptr) {
                    callable = pybind11::reinterpret_borrow<pybind11::object>(static_cast<PyObject*>(instr.imm.ptr));
                } else {
                    callable = builtin(func_id);
                }
                auto positional_values = pop_positional_args(extra_args_[base + 1]);
                const auto keywords = pop_keyword_args(extra_args_[base + 2], meta.line);
                if constexpr (Sandboxed) {
                    if (func_id == 9 && !sandbox->builtin_overrides[9]
                        && (positional_values.size() != 1 || !keywords.empty())) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                    if (PyType_Check(callable.ptr())) {
                        check_sandbox_type_constructor_call(
                            callable.ptr(),
                            positional_values,
                            &keywords,
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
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

            case EXEC_CALL_BUILTIN_EX: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_builtin_ex:
#endif
                const std::int64_t func_id = instr.aux == 0
                    ? static_cast<std::int64_t>(instr.mid.i32)
                    : core_instrs_[static_cast<std::size_t>(meta.core_ip)].arg0;
                pybind11::object callable;
                if constexpr (Sandboxed) {
                    callable = resolve_builtin<true>(func_id, sandbox);
                } else if (instr.aux == 0 && instr.imm.ptr != nullptr) {
                    callable = pybind11::reinterpret_borrow<pybind11::object>(static_cast<PyObject*>(instr.imm.ptr));
                } else {
                    callable = builtin(func_id);
                }
                std::vector<pybind11::object> positional_values;
                pybind11::dict keywords;
                pop_expanded_args(positional_values, keywords, meta.line);
                if constexpr (Sandboxed) {
                    if (func_id == 9 && !sandbox->builtin_overrides[9]
                        && (positional_values.size() != 1 || !keywords.empty())) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                    if (PyType_Check(callable.ptr())) {
                        check_sandbox_type_constructor_call(
                            callable.ptr(),
                            positional_values,
                            &keywords,
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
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

            case EXEC_CALL_METHOD: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_method:
#endif
                if constexpr (Sandboxed) {
                    const auto& ci = core_instrs_[static_cast<std::size_t>(meta.core_ip)];
                    auto positional_values = pop_positional_args(ci.arg1);
                    const std::string& method_name = name(ci.arg0);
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
                    PyObject* mname_obj = (instr.aux == 0 && instr.imm.ptr != nullptr)
                        ? static_cast<PyObject*>(instr.imm.ptr)
                        : name_object(ci.arg0);
                    PyObject* raw_result = PyObject_VectorcallMethod(
                        mname_obj,
                        vargs.buf + 1,
                        (nargs + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
                        nullptr
                    );
                    if (raw_result == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    auto owned_result = pybind11::reinterpret_steal<pybind11::object>(raw_result);
                    check_sandbox_pyobj_size(owned_result.ptr(), bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                    PyObject* mutated_receiver = (PyType_Check(receiver.ptr()) && !positional_values.empty())
                        ? positional_values[0].ptr()
                        : receiver.ptr();
                    check_sandbox_pyobj_size(mutated_receiver, bit_length_name_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                    stack_.push_back(Value::from_stolen_python(owned_result.release().ptr()));
                } else {
                    const std::size_t nargs = instr.aux == 0
                        ? static_cast<std::size_t>(instr.a)
                        : static_cast<std::size_t>(core_instrs_[static_cast<std::size_t>(meta.core_ip)].arg1);
                    if (stack_.size() < nargs) {
                        raise_space_error("StackUnderflow", "stack underflow while popping call argument", meta.line);
                    }
                    if (stack_.size() < nargs + 1) {
                        raise_space_error("StackUnderflow", "stack underflow while popping method object", meta.line);
                    }
                    PyObject* mname_obj = (instr.aux == 0 && instr.imm.ptr != nullptr)
                        ? static_cast<PyObject*>(instr.imm.ptr)
                        : name_object(core_instrs_[static_cast<std::size_t>(meta.core_ip)].arg0);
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
                        mname_obj,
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

            case EXEC_CALL_OBJ: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_obj:
#endif
                if (instr.imm.i64 >= 0 && static_cast<std::size_t>(instr.imm.i64) < stack_.size()) {
                    const auto nargs = static_cast<std::size_t>(instr.imm.i64);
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
                                const FuncBounds* function = find_func(prog, func_id_value);
                                if (function == nullptr) {
                                    stack_.resize(callable_index);
                                    raise_space_error(
                                        "UndefinedFunc",
                                        "undefined user function " + std::to_string(func_id_value),
                                        meta.line
                                    );
                                }
                                auto cells = closure_field(closure_ptr, ClosureField::Cells);
                                Frame frame = make_frame(ip + 1, nargs, function->max_locals, callable_index, std::move(cells));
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
                auto positional_values = pop_positional_args(instr.imm.i64);
                const auto callable = pop("callable").to_python();
                if (!invoke_callable_object<Sandboxed>(
                        prog, callable, positional_values, nullptr, meta.line, true, ip, sandbox)) {
                    ++ip;
                }
                break;
            }

            case EXEC_CALL_OBJ_KW: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_obj_kw:
#endif
                const std::int64_t nkw = instr.aux == 0
                    ? static_cast<std::int64_t>(instr.mid.i32)
                    : core_instrs_[static_cast<std::size_t>(meta.core_ip)].arg1;
                const auto keywords = pop_keyword_args(nkw, meta.line);
                auto positional_values = pop_positional_args(instr.imm.i64);
                const auto callable = pop("callable").to_python();
                if (!invoke_callable_object<Sandboxed>(
                        prog, callable, positional_values, &keywords, meta.line, false, ip, sandbox)) {
                    ++ip;
                }
                break;
            }

            case EXEC_CALL_OBJ_EX: {
#if defined(__GNUC__) || defined(__clang__)
            op_call_obj_ex:
#endif
                std::vector<pybind11::object> positional_values;
                pybind11::dict keywords;
                pop_expanded_args(positional_values, keywords, meta.line);
                const auto callable = pop("callable").to_python();
                if (!invoke_callable_object<Sandboxed>(
                        prog, callable, positional_values, &keywords, meta.line, false, ip, sandbox)) {
                    ++ip;
                }
                break;
            }

            case EXEC_RET: {
#if defined(__GNUC__) || defined(__clang__)
            op_ret:
#endif
                auto value = pop("return value");
                if (call_stack_.empty()) {
                    try_stack_.clear();
                    range_stack_.clear();
                    pybind11::object res = (value.tag == Value::Tag::UNINIT) ? pybind11::none() : value.to_python();
                    global_guard.finish_normal();
                    return res;
                }
                const std::size_t returning_depth = call_stack_.size();
                while (!try_stack_.empty() && try_stack_.back().call_depth >= returning_depth) {
                    try_stack_.pop_back();
                }
                const auto return_ip = call_stack_.back().return_ip;
                const auto return_stack_depth = call_stack_.back().stack_depth;
                recycle_frame(std::move(call_stack_.back()));
                call_stack_.pop_back();
                prune_range_stack(call_stack_.size(), return_stack_depth);
                if (stack_.size() > return_stack_depth) {
                    stack_.resize(return_stack_depth);
                }
                stack_.push_back(std::move(value));
                ip = return_ip;
                break;
            }

            // --- Attributes, indexing, iteration & containers ---
            case EXEC_GET_ATTR: {
#if defined(__GNUC__) || defined(__clang__)
            op_get_attr:
#endif
                const std::int64_t name_id = core_instrs_[static_cast<std::size_t>(meta.core_ip)].arg0;
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(name_id);
                    if (is_dunder_name(attr_name)) {
                        throw SandboxAbort("unsafe_operation", "dunder attribute access is disallowed: " + attr_name);
                    }
                }
                const auto object = pop("object").to_python();
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(name_id);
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
                PyObject* attr_name_obj = instr.imm.ptr != nullptr
                    ? static_cast<PyObject*>(instr.imm.ptr)
                    : name_object(name_id);
                PyObject* attribute = PyObject_GetAttr(object.ptr(), attr_name_obj);
                if (attribute == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_stolen_python(attribute));
                ++ip;
                break;
            }

            case EXEC_STORE_ATTR: {
#if defined(__GNUC__) || defined(__clang__)
            op_store_attr:
#endif
                const std::int64_t name_id = core_instrs_[static_cast<std::size_t>(meta.core_ip)].arg0;
                if constexpr (Sandboxed) {
                    const std::string& attr_name = name(name_id);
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
                PyObject* attr_name_obj = instr.imm.ptr != nullptr
                    ? static_cast<PyObject*>(instr.imm.ptr)
                    : name_object(name_id);
                if (PyObject_SetAttr(object.ptr(), attr_name_obj, value.ptr()) < 0) {
                    throw pybind11::error_already_set();
                }
                ++ip;
                break;
            }

            case EXEC_INDEX: {
#if defined(__GNUC__) || defined(__clang__)
            op_index:
#endif
                const auto key = pop("index key");
                const auto object = pop("index object");
                if (object.tag == Value::Tag::PYOBJ && key.tag == Value::Tag::INT) {
                    if (PyList_CheckExact(object.data.obj)) {
                        const Py_ssize_t len = PyList_GET_SIZE(object.data.obj);
                        std::int64_t idx = key.data.i;
                        if (idx < 0 && idx >= -len) {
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
                        if (idx < 0 && idx >= -len) {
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

            case EXEC_STORE_INDEX: {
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
                    if (idx < 0 && idx >= -len) {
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

            case EXEC_GET_ITER: {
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

            case EXEC_FOR_ITER: {
#if defined(__GNUC__) || defined(__clang__)
            op_for_iter:
#endif
                if (instr.aux != 0) {
                    raise_space_error(
                        "JumpOutOfRange",
                        "jump target " + std::to_string(instr.imm.i64) + " out of range",
                        meta.line
                    );
                }
                Value dummy;
                if (for_iter_python_fallback(instr.imm.i64, meta.line, true, dummy)) {
                    ++ip;
                }
                break;
            }

            case EXEC_BUILD_LIST: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_list:
#endif
                const auto count = static_cast<std::size_t>(instr.imm.i64);
                if constexpr (Sandboxed) {
                    if (count > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "container literal exceeds sandbox limit");
                    }
                }
                if (stack_.size() < count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping container element", meta.line);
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

            case EXEC_BUILD_TUPLE: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_tuple:
#endif
                const auto count = static_cast<std::size_t>(instr.imm.i64);
                if constexpr (Sandboxed) {
                    if (count > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "container literal exceeds sandbox limit");
                    }
                }
                if (stack_.size() < count) {
                    raise_space_error("StackUnderflow", "stack underflow while popping container element", meta.line);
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

            case EXEC_BUILD_DICT: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_dict:
#endif
                const auto count = instr.imm.i64;
                if constexpr (Sandboxed) {
                    if (count > 0 && static_cast<std::size_t>(count) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "dict literal exceeds sandbox limit");
                    }
                }
                if (count < 0 || static_cast<std::uint64_t>(count) > stack_.size() / 2) {
                    raise_space_error("StackUnderflow", "stack underflow while popping dict entry", meta.line);
                }
                std::vector<std::pair<pybind11::object, pybind11::object>> items;
                items.reserve(static_cast<std::size_t>(count));
                for (std::int64_t index = 0; index < count; ++index) {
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

            case EXEC_BUILD_SET: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_set:
#endif
                const auto count = instr.imm.i64;
                if constexpr (Sandboxed) {
                    if (count > 0 && static_cast<std::size_t>(count) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "set literal exceeds sandbox limit");
                    }
                }
                if (count < 0 || static_cast<std::uint64_t>(count) > stack_.size()) {
                    raise_space_error("StackUnderflow", "stack underflow while popping set element", meta.line);
                }
                std::vector<pybind11::object> values;
                values.reserve(static_cast<std::size_t>(count));
                for (std::int64_t index = 0; index < count; ++index) {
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

            case EXEC_BUILD_SLICE: {
#if defined(__GNUC__) || defined(__clang__)
            op_build_slice:
#endif
                const auto step = pop("slice step").to_python();
                const auto upper = pop("slice upper bound").to_python();
                const auto lower = pop("slice lower bound").to_python();
                PyObject* raw_slice = PySlice_New(lower.ptr(), upper.ptr(), step.ptr());
                if (raw_slice == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_stolen_python(raw_slice));
                ++ip;
                break;
            }

            case EXEC_CONCAT: {
#if defined(__GNUC__) || defined(__clang__)
            op_concat:
#endif
                const auto count = instr.imm.i64;
                if (count < 0 || static_cast<std::uint64_t>(count) > stack_.size()) {
                    raise_space_error("StackUnderflow", "stack underflow while popping concat operand", meta.line);
                }
                std::vector<pybind11::object> values;
                values.reserve(static_cast<std::size_t>(count));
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
                        raise_space_error("TypeError", "Concat requires homogeneous types", meta.line);
                    }
                    if constexpr (Sandboxed) {
                        std::size_t total_len = 0;
                        for (const auto& value : values) {
                            const Py_ssize_t part_len = PyObject_Size(value.ptr());
                            if (part_len < 0) {
                                PyErr_Clear();
                                continue;
                            }
                            const std::size_t upart = static_cast<std::size_t>(part_len);
                            if (upart > sandbox->max_seq_len || total_len > sandbox->max_seq_len - upart) {
                                throw SandboxAbort("resource_limit", "concat result exceeds sandbox limit");
                            }
                            total_len += upart;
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

            case EXEC_UNPACK_SEQUENCE: {
#if defined(__GNUC__) || defined(__clang__)
            op_unpack_sequence:
#endif
                const auto count = instr.imm.i64;
                if (count < 0) {
                    raise_space_error("ParseError", "negative unpack count", meta.line);
                }
                if constexpr (Sandboxed) {
                    if (static_cast<std::size_t>(count) > sandbox->max_seq_len) {
                        throw SandboxAbort("resource_limit", "unpack count exceeds sandbox limit");
                    }
                }
                const auto iterable = pop("unpack value").to_python();
                PyObject* iterator = PyObject_GetIter(iterable.ptr());
                if (iterator == nullptr) {
                    throw pybind11::error_already_set();
                }
                auto owned_iterator = pybind11::reinterpret_steal<pybind11::object>(iterator);
                std::vector<pybind11::object> values;
                values.reserve(std::min<std::size_t>(static_cast<std::size_t>(count), 4096));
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

            case EXEC_LIST_EXTEND: {
#if defined(__GNUC__) || defined(__clang__)
            op_list_extend:
#endif
                auto iterable = pop("list iterable").to_python();
                const auto target = pop("list").to_python();
                if (!PyList_Check(target.ptr())) {
                    raise_space_error("TypeError", "LIST_EXTEND target must be a list", meta.line);
                }
                if constexpr (Sandboxed) {
                    const std::size_t target_len = static_cast<std::size_t>(PyList_GET_SIZE(target.ptr()));
                    const std::size_t budget = target_len >= sandbox->max_seq_len
                        ? 0
                        : (sandbox->max_seq_len - target_len);
                    iterable = check_and_materialize_iterable(iterable, budget, "list extension");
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

            case EXEC_DICT_MERGE:
#if defined(__GNUC__) || defined(__clang__)
            op_dict_merge:
#endif
                apply_dict_mapping<Sandboxed>(true, meta.line, sandbox);
                ++ip;
                break;

            case EXEC_DICT_UPDATE:
#if defined(__GNUC__) || defined(__clang__)
            op_dict_update:
#endif
                apply_dict_mapping<Sandboxed>(false, meta.line, sandbox);
                ++ip;
                break;

            // --- Closures, modules, exceptions ---
            case EXEC_MAKE_CLOSURE:
#if defined(__GNUC__) || defined(__clang__)
            op_make_closure:
#endif
                stack_.push_back(Value::from_python(build_closure(prog, static_cast<std::size_t>(instr.mid.u32), meta.line)));
                ++ip;
                break;

            case EXEC_CELLIFY: {
#if defined(__GNUC__) || defined(__clang__)
            op_cellify:
#endif
                if (call_stack_.empty() || instr.imm.i64 < 0) {
                    raise_space_error("UndefinedName", "CELLIFY outside function", meta.line);
                }
                auto& frame = call_stack_.back();
                const auto slot = static_cast<std::size_t>(instr.imm.i64);
                if constexpr (Sandboxed) {
                    if (slot > sandbox->max_local_slot) {
                        throw SandboxAbort("resource_limit", "local slot index exceeds sandbox limit");
                    }
                }
                if (frame.locals.size() <= slot) {
                    frame.locals.resize(slot + 1, Value::uninit());
                }
                const bool initialized = (frame.locals[slot].tag != Value::Tag::UNINIT);
                if (!initialized || !is_cell(frame.locals[slot])) {
                    const auto value = initialized
                        ? frame.locals[slot].to_python()
                        : pybind11::none();
                    frame.locals[slot] = Value::from_python(cell_type_(value, initialized));
                }
                ++ip;
                break;
            }

            case EXEC_LOAD_CELL_REF: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_cell_ref:
#endif
                if (call_stack_.empty() || instr.imm.i64 < 0) {
                    raise_space_error("UndefinedName", "LOAD_CELL_REF outside function", meta.line);
                }
                const auto slot = static_cast<std::size_t>(instr.imm.i64);
                const auto& frame = call_stack_.back();
                if (slot >= frame.locals.size() || frame.locals[slot].tag == Value::Tag::UNINIT
                    || !is_cell(frame.locals[slot])) {
                    raise_space_error("UndefinedName", "local slot is not a cell", meta.line);
                }
                stack_.push_back(frame.locals[slot]);
                ++ip;
                break;
            }

            case EXEC_LOAD_DEREF: {
#if defined(__GNUC__) || defined(__clang__)
            op_load_deref:
#endif
                if (call_stack_.empty() || instr.imm.i64 < 0) {
                    raise_space_error("UndefinedName", "LOAD_DEREF outside function", meta.line);
                }
                const auto index = static_cast<std::size_t>(instr.imm.i64);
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
                    raise_space_error("UndefinedName", "undefined closure cell", meta.line);
                }
                stack_.push_back(Value::from_python(pybind11::handle(cell_item)));
                ++ip;
                break;
            }

            case EXEC_IMPORT: {
#if defined(__GNUC__) || defined(__clang__)
            op_import:
#endif
                const std::int64_t module_id = instr.imm.i64;
                if constexpr (Sandboxed) {
                    if (!sandbox->import_override || sandbox->import_override.is_none()) {
                        if (module_id != 0) {
                            throw SandboxAbort(
                                "unsafe_operation",
                                "module id " + std::to_string(module_id) + " is disallowed in sandbox"
                            );
                        }
                    }
                }
                // Synchronize flat global slots with globals_ dict around do_import.
                flush_globals_to_dict(false);
                struct ImportRehydrateGuard {
                    VM& vm;
                    bool done = false;
                    ~ImportRehydrateGuard() {
                        if (!done) {
                            pybind11::error_scope err_scope;
                            try {
                                vm.hydrate_globals_from_dict();
                            } catch (...) {
                                PyErr_Clear();
                            }
                        }
                    }
                } rehydrate_guard{*this};
                pybind11::object result;
                if constexpr (Sandboxed) {
                    if (sandbox->import_override && !sandbox->import_override.is_none()) {
                        result = sandbox->import_override(module_id, globals_);
                    } else {
                        result = do_import_(module_id, globals_);
                    }
                } else {
                    result = do_import_(module_id, globals_);
                }
                hydrate_globals_from_dict();
                rehydrate_guard.done = true;
                stack_.push_back(Value::from_python(result));
                ++ip;
                break;
            }

            case EXEC_TRY: {
#if defined(__GNUC__) || defined(__clang__)
            op_try:
#endif
                if (instr.aux != 0) {
                    raise_space_error(
                        "JumpOutOfRange",
                        "try target " + std::to_string(instr.imm.i64) + " out of range",
                        meta.line
                    );
                }
                try_stack_.push_back(TryFrame{
                    static_cast<std::int64_t>(instr.mid.i32),
                    static_cast<std::int64_t>(instr.imm.targets.x),
                    static_cast<std::int64_t>(instr.imm.targets.y),
                    call_stack_.size(),
                    stack_.size(),
                });
                ++ip;
                break;
            }

            case EXEC_END_TRY: {
#if defined(__GNUC__) || defined(__clang__)
            op_end_try:
#endif
                if (try_stack_.empty()) {
                    raise_space_error("ParseError", "END_TRY without TRY", meta.line);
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
                    const auto target_end_ip = frame.end_ip;
                    try_stack_.pop_back();
                    if (!exception.is_none()) {
                        raise_exception(exception);
                    }
                    ip = target_end_ip;
                }
                break;
            }

            case EXEC_RAISE:
#if defined(__GNUC__) || defined(__clang__)
            op_raise:
#endif
                raise_exception(pop("exception").to_python());
                break;

            // --- Fused unsandboxed fast-path opcodes ---
            case EXEC_FOR_RANGE_INIT: {
#if defined(__GNUC__) || defined(__clang__)
            op_for_range_init:
#endif
                const std::size_t nargs = static_cast<std::size_t>(instr.a);
                if (stack_.size() < nargs) {
                    raise_space_error("StackUnderflow", "stack underflow while popping range argument", meta.line);
                }
                const std::size_t base = stack_.size() - nargs;
                bool native_ok = false;
                std::int64_t start = 0;
                std::int64_t stop = 0;
                std::int64_t step = 1;
                if (nargs == 1 && stack_[base].tag == Value::Tag::INT) {
                    stop = stack_[base].data.i;
                    native_ok = true;
                } else if (nargs == 2
                    && stack_[base].tag == Value::Tag::INT
                    && stack_[base + 1].tag == Value::Tag::INT) {
                    start = stack_[base].data.i;
                    stop = stack_[base + 1].data.i;
                    native_ok = true;
                } else if (nargs == 3
                    && stack_[base].tag == Value::Tag::INT
                    && stack_[base + 1].tag == Value::Tag::INT
                    && stack_[base + 2].tag == Value::Tag::INT
                    && stack_[base + 2].data.i != 0) {
                    start = stack_[base].data.i;
                    stop = stack_[base + 1].data.i;
                    step = stack_[base + 2].data.i;
                    native_ok = true;
                }
                if (native_ok) {
                    stack_.resize(base);
                    prune_range_stack(call_stack_.size(), base);
                    range_stack_.push_back(NativeRangeIter{
                        start,
                        step,
                        compute_range_remaining(start, stop, step),
                        call_stack_.size(),
                        base,
                    });
                    stack_.push_back(Value::uninit());
                    ++ip;
                    break;
                }
                // Fallback to Python range(...) + iter(...) for non-int, bigint, or step == 0.
                VectorcallArgs vargs(nargs + 1);
                for (std::size_t index = 0; index < nargs; ++index) {
                    vargs.buf[1 + index] = stack_[base + index].to_python_new_ref();
                    vargs.owned_end = 2 + index;
                }
                stack_.resize(base);
                PyObject* range_obj = PyObject_Vectorcall(
                    builtins_[8].ptr(),
                    vargs.buf + 1,
                    nargs | PY_VECTORCALL_ARGUMENTS_OFFSET,
                    nullptr
                );
                if (range_obj == nullptr) {
                    throw pybind11::error_already_set();
                }
                PyObject* iter_obj = PyObject_GetIter(range_obj);
                Py_DECREF(range_obj);
                if (iter_obj == nullptr) {
                    throw pybind11::error_already_set();
                }
                stack_.push_back(Value::from_stolen_python(iter_obj));
                ++ip;
                break;
            }

            case EXEC_FOR_RANGE_NEXT: {
#if defined(__GNUC__) || defined(__clang__)
            op_for_range_next:
#endif
                if (!stack_.empty()
                    && stack_.back().tag == Value::Tag::UNINIT
                    && !range_stack_.empty()
                    && range_stack_.back().call_depth == call_stack_.size()
                    && range_stack_.back().sentinel_depth == stack_.size() - 1) {
                    auto& it = range_stack_.back();
                    if (it.remaining == 0) {
                        range_stack_.pop_back();
                        stack_.pop_back();
                        ip = instr.imm.i64;
                    } else {
                        const std::int64_t val = it.cur;
                        --it.remaining;
                        if (it.remaining > 0) {
                            it.cur += it.step;
                        }
                        stack_.emplace_back(val);
                        ++ip;
                    }
                    break;
                }
                Value dummy;
                if (for_iter_python_fallback(instr.imm.i64, meta.line, true, dummy)) {
                    ++ip;
                }
                break;
            }

            case EXEC_FOR_RANGE_NEXT_LOCAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_for_range_next_local:
#endif
                if (!stack_.empty()
                    && stack_.back().tag == Value::Tag::UNINIT
                    && !range_stack_.empty()
                    && range_stack_.back().call_depth == call_stack_.size()
                    && range_stack_.back().sentinel_depth == stack_.size() - 1) {
                    auto& it = range_stack_.back();
                    if (it.remaining == 0) {
                        range_stack_.pop_back();
                        stack_.pop_back();
                        ip = instr.imm.i64;
                        break;
                    }
                    const std::int64_t val = it.cur;
                    --it.remaining;
                    if (it.remaining > 0) {
                        it.cur += it.step;
                    }
                    const std::size_t slot = static_cast<std::size_t>(instr.a);
                    if (!call_stack_.empty()) {
                        auto& frame = call_stack_.back();
                        if (slot < frame.locals.size() && frame.locals[slot].tag != Value::Tag::PYOBJ) {
                            frame.locals[slot] = Value(val);
                            ++ip;
                            break;
                        }
                    }
                    store_local_value(slot, Value(val), meta.line);
                    ++ip;
                    break;
                }
                Value item;
                if (for_iter_python_fallback(instr.imm.i64, meta.line, false, item)) {
                    store_local_value(static_cast<std::size_t>(instr.a), std::move(item), meta.line);
                    ++ip;
                }
                break;
            }

            case EXEC_FOR_RANGE_NEXT_GLOBAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_for_range_next_global:
#endif
                if (!stack_.empty()
                    && stack_.back().tag == Value::Tag::UNINIT
                    && !range_stack_.empty()
                    && range_stack_.back().call_depth == call_stack_.size()
                    && range_stack_.back().sentinel_depth == stack_.size() - 1) {
                    auto& it = range_stack_.back();
                    if (it.remaining == 0) {
                        range_stack_.pop_back();
                        stack_.pop_back();
                        ip = instr.imm.i64;
                        break;
                    }
                    const std::int64_t val = it.cur;
                    --it.remaining;
                    if (it.remaining > 0) {
                        it.cur += it.step;
                    }
                    global_slots_[instr.a] = Value(val);
                    global_dirty_[instr.a] = 1;
                    ++ip;
                    break;
                }
                Value item;
                if (for_iter_python_fallback(instr.imm.i64, meta.line, false, item)) {
                    global_slots_[instr.a] = std::move(item);
                    global_dirty_[instr.a] = 1;
                    ++ip;
                }
                break;
            }

            case EXEC_LOCAL_IMM_LT_JZ: {
#if defined(__GNUC__) || defined(__clang__)
            op_local_imm_lt_jz:
#endif
                if (!call_stack_.empty()) {
                    const auto& frame = call_stack_.back();
                    if (instr.a < frame.locals.size() && frame.locals[instr.a].tag == Value::Tag::INT) {
                        ip = (frame.locals[instr.a].data.i < static_cast<std::int64_t>(instr.mid.i32))
                            ? (ip + 1)
                            : instr.imm.i64;
                        break;
                    }
                }
                const Value lhs = load_local_value(instr.a, meta.line);
                const Value cond = numeric_binary(7, lhs, Value(static_cast<std::int64_t>(instr.mid.i32)));
                ip = cond.truthy() ? (ip + 1) : instr.imm.i64;
                break;
            }

            case EXEC_LOCAL_IMM_LE_JZ: {
#if defined(__GNUC__) || defined(__clang__)
            op_local_imm_le_jz:
#endif
                if (!call_stack_.empty()) {
                    const auto& frame = call_stack_.back();
                    if (instr.a < frame.locals.size() && frame.locals[instr.a].tag == Value::Tag::INT) {
                        ip = (frame.locals[instr.a].data.i <= static_cast<std::int64_t>(instr.mid.i32))
                            ? (ip + 1)
                            : instr.imm.i64;
                        break;
                    }
                }
                const Value lhs = load_local_value(instr.a, meta.line);
                const Value cond = numeric_binary(10, lhs, Value(static_cast<std::int64_t>(instr.mid.i32)));
                ip = cond.truthy() ? (ip + 1) : instr.imm.i64;
                break;
            }

            case EXEC_LOCAL_IMM_EQ_JZ: {
#if defined(__GNUC__) || defined(__clang__)
            op_local_imm_eq_jz:
#endif
                if (!call_stack_.empty()) {
                    const auto& frame = call_stack_.back();
                    if (instr.a < frame.locals.size() && frame.locals[instr.a].tag == Value::Tag::INT) {
                        ip = (frame.locals[instr.a].data.i == static_cast<std::int64_t>(instr.mid.i32))
                            ? (ip + 1)
                            : instr.imm.i64;
                        break;
                    }
                }
                const Value lhs = load_local_value(instr.a, meta.line);
                const Value cond = numeric_binary(6, lhs, Value(static_cast<std::int64_t>(instr.mid.i32)));
                ip = cond.truthy() ? (ip + 1) : instr.imm.i64;
                break;
            }

            case EXEC_LOCAL_IMM_SUB: {
#if defined(__GNUC__) || defined(__clang__)
            op_local_imm_sub:
#endif
                if (!call_stack_.empty()) {
                    const auto& frame = call_stack_.back();
                    if (instr.a < frame.locals.size() && frame.locals[instr.a].tag == Value::Tag::INT) {
                        std::int64_t res = 0;
                        if (checked_subtract(frame.locals[instr.a].data.i, instr.imm.i64, res)) {
                            stack_.emplace_back(res);
                            ++ip;
                            break;
                        }
                    }
                }
                const Value lhs = load_local_value(instr.a, meta.line);
                stack_.push_back(numeric_binary(2, lhs, Value(instr.imm.i64)));
                ++ip;
                break;
            }

            case EXEC_LOCAL_IMM_ADD: {
#if defined(__GNUC__) || defined(__clang__)
            op_local_imm_add:
#endif
                if (!call_stack_.empty()) {
                    const auto& frame = call_stack_.back();
                    if (instr.a < frame.locals.size() && frame.locals[instr.a].tag == Value::Tag::INT) {
                        std::int64_t res = 0;
                        if (checked_add(frame.locals[instr.a].data.i, instr.imm.i64, res)) {
                            stack_.emplace_back(res);
                            ++ip;
                            break;
                        }
                    }
                }
                const Value lhs = load_local_value(instr.a, meta.line);
                stack_.push_back(numeric_binary(1, lhs, Value(instr.imm.i64)));
                ++ip;
                break;
            }

            case EXEC_LOCAL_IMM_MUL: {
#if defined(__GNUC__) || defined(__clang__)
            op_local_imm_mul:
#endif
                if (!call_stack_.empty()) {
                    const auto& frame = call_stack_.back();
                    if (instr.a < frame.locals.size() && frame.locals[instr.a].tag == Value::Tag::INT) {
                        std::int64_t res = 0;
                        if (checked_multiply(frame.locals[instr.a].data.i, instr.imm.i64, res)) {
                            stack_.emplace_back(res);
                            ++ip;
                            break;
                        }
                    }
                }
                const Value lhs = load_local_value(instr.a, meta.line);
                stack_.push_back(numeric_binary(3, lhs, Value(instr.imm.i64)));
                ++ip;
                break;
            }

            case EXEC_LOCAL_LOCAL_ADD_STORE: {
#if defined(__GNUC__) || defined(__clang__)
            op_local_local_add_store:
#endif
                if (!call_stack_.empty()) {
                    auto& frame = call_stack_.back();
                    const std::size_t sz = frame.locals.size();
                    if (instr.mid.pair.b < sz && instr.mid.pair.c < sz && instr.a < sz) {
                        const Value& lv = frame.locals[instr.mid.pair.b];
                        const Value& rv = frame.locals[instr.mid.pair.c];
                        if (lv.tag == Value::Tag::INT && rv.tag == Value::Tag::INT
                            && frame.locals[instr.a].tag != Value::Tag::PYOBJ) {
                            std::int64_t res = 0;
                            if (checked_add(lv.data.i, rv.data.i, res)) {
                                frame.locals[instr.a] = Value(res);
                                ++ip;
                                break;
                            }
                        }
                    }
                }
                const Value lhs = load_local_value(instr.mid.pair.b, meta.line);
                const Value rhs = load_local_value(instr.mid.pair.c, meta.line);
                store_local_value(instr.a, numeric_binary(1, lhs, rhs), meta.line);
                ++ip;
                break;
            }

            case EXEC_GLOBAL_IMM_MUL: {
#if defined(__GNUC__) || defined(__clang__)
            op_global_imm_mul:
#endif
                const Value& gv = global_slots_[instr.a];
                if (gv.tag == Value::Tag::INT) {
                    std::int64_t res = 0;
                    if (checked_multiply(gv.data.i, instr.imm.i64, res)) {
                        stack_.emplace_back(res);
                        ++ip;
                        break;
                    }
                }
                const Value lhs = load_global_slot_value(instr.a, meta.line, ip);
                stack_.push_back(numeric_binary(3, lhs, Value(instr.imm.i64)));
                ++ip;
                break;
            }

            case EXEC_GLOBAL_IMM_ADD: {
#if defined(__GNUC__) || defined(__clang__)
            op_global_imm_add:
#endif
                const Value& gv = global_slots_[instr.a];
                if (gv.tag == Value::Tag::INT) {
                    std::int64_t res = 0;
                    if (checked_add(gv.data.i, instr.imm.i64, res)) {
                        stack_.emplace_back(res);
                        ++ip;
                        break;
                    }
                }
                const Value lhs = load_global_slot_value(instr.a, meta.line, ip);
                stack_.push_back(numeric_binary(1, lhs, Value(instr.imm.i64)));
                ++ip;
                break;
            }

            case EXEC_ADD_STORE_GLOBAL: {
#if defined(__GNUC__) || defined(__clang__)
            op_add_store_global:
#endif
                if (stack_.size() >= 2) {
                    const std::size_t n = stack_.size();
                    const Value& lv = stack_[n - 2];
                    const Value& rv = stack_[n - 1];
                    if (lv.tag == Value::Tag::INT && rv.tag == Value::Tag::INT) {
                        std::int64_t res = 0;
                        if (checked_add(lv.data.i, rv.data.i, res)) {
                            stack_.resize(n - 2);
                            global_slots_[instr.a] = Value(res);
                            global_dirty_[instr.a] = 1;
                            ++ip;
                            break;
                        }
                    } else if (lv.tag == Value::Tag::FLOAT && rv.tag == Value::Tag::FLOAT) {
                        const double res = lv.data.f + rv.data.f;
                        if (!std::isnan(res)) {
                            stack_.resize(n - 2);
                            global_slots_[instr.a] = Value(res);
                            global_dirty_[instr.a] = 1;
                            ++ip;
                            break;
                        }
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                global_slots_[instr.a] = numeric_binary(1, lhs, rhs);
                global_dirty_[instr.a] = 1;
                ++ip;
                break;
            }

            default:
                throw pybind11::value_error("opcode is not implemented by the native VM yet");
        }
        } catch (pybind11::error_already_set& exception) {
            if (!PyErr_GivenExceptionMatches(exception.type().ptr(), PyExc_Exception)) {
                throw;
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
    global_guard.finish_normal();
    return pybind11::none();
}

pybind11::list VM::stack() const {
    pybind11::list result;
    for (const auto& value : stack_) {
        if (value.tag == Value::Tag::UNINIT) {
            result.append(pybind11::none());
        } else {
            result.append(value.to_python());
        }
    }
    return result;
}

pybind11::dict VM::globals() const {
    return globals_;
}

}  // namespace spacelang
