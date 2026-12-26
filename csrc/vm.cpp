// =============================================================================
// Core Module: csrc/vm.cpp  (CPython-Backed Exec-IR Virtual Machine)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Executes lowered `Exec-IR` iteratively on explicit `frames_` and
//       `try_stack_` vectors; SpaceLang function calls never recurse on the C++
//       call stack and `RET` unwinds leaked operand-stack items to `stack_depth`.
//     - Integer fast-paths (`INT64`) use overflow-checked arithmetic before
//       promoting transparently to CPython arbitrary-precision `PyLongObject*`.
//     - Matches `spacelang/vm_py.py` semantics 1:1 across all 49 Core opcodes
//       and `BinOp` 1..34 (including in-place container aliasing).
//   Ownership & Boundaries:
//     - Operates strictly under the CPython GIL; every borrowed `PyObject*`
//       is converted via `Value::from_borrowed` / `pybind11::reinterpret_steal`
//       with exception-safe RAII cleanup on stack unwinding.
//     - All sandbox pre- and post-allocation bounds delegate to `csrc/sandbox.*`.
//   Concurrency & Complexity:
//     - Single-threaded GIL-serialized execution; O(1) dispatch per Exec-IR op.
//   Why Not:
//     - Why keep both `csrc/vm.cpp` (CPython-backed) and `sp_standalone_vm.hpp`
//       (Python-free)? `vm.cpp` interops directly with live CPython objects and
//       `SafeVM` behavioral equivalence, whereas `sp_standalone_vm.hpp` compiles
//       to zero-Python native binaries and browser Wasm.
// =============================================================================

#include "vm.hpp"
#include "exec_ir.hpp"
#include "sandbox.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <Python.h>
#include <frameobject.h>

namespace spacelang {

namespace {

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
            case 23:
                if (checked_add(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            case 2:
            case 24:
                if (checked_subtract(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            case 3:
            case 25:
                if (checked_multiply(left.data.i, right.data.i, int_res)) {
                    return Value(int_res);
                }
                break;
            case 5:
            case 28:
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
            case 27:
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
        case 23:
            result = PyNumber_InPlaceAdd(left_object.ptr(), right_object.ptr());
            break;
        case 24:
            result = PyNumber_InPlaceSubtract(left_object.ptr(), right_object.ptr());
            break;
        case 25:
            result = PyNumber_InPlaceMultiply(left_object.ptr(), right_object.ptr());
            break;
        case 26:
            result = PyNumber_InPlaceTrueDivide(left_object.ptr(), right_object.ptr());
            break;
        case 27:
            result = PyNumber_InPlaceFloorDivide(left_object.ptr(), right_object.ptr());
            break;
        case 28:
            result = PyNumber_InPlaceRemainder(left_object.ptr(), right_object.ptr());
            break;
        case 29:
            result = PyNumber_InPlacePower(left_object.ptr(), right_object.ptr(), Py_None);
            break;
        case 30:
            result = PyNumber_InPlaceLshift(left_object.ptr(), right_object.ptr());
            break;
        case 31:
            result = PyNumber_InPlaceRshift(left_object.ptr(), right_object.ptr());
            break;
        case 32:
            result = PyNumber_InPlaceAnd(left_object.ptr(), right_object.ptr());
            break;
        case 33:
            result = PyNumber_InPlaceOr(left_object.ptr(), right_object.ptr());
            break;
        case 34:
            result = PyNumber_InPlaceXor(left_object.ptr(), right_object.ptr());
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

pybind11::tuple make_py_tuple(const std::vector<pybind11::object>& values) {
    pybind11::tuple result(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        Py_INCREF(values[index].ptr());
        PyTuple_SET_ITEM(result.ptr(), static_cast<Py_ssize_t>(index), values[index].ptr());
    }
    return result;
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

inline bool is_exact_basic_primitive(PyObject* obj) noexcept {
    return obj == Py_None
        || PyUnicode_CheckExact(obj)
        || PyBytes_CheckExact(obj)
        || PyLong_CheckExact(obj)
        || PyBool_Check(obj);
}

inline bool is_exact_hashable_scalar(PyObject* obj) noexcept {
    return is_exact_basic_primitive(obj) || PyFloat_CheckExact(obj);
}

inline bool is_callback_free_method_call(
    PyObject* receiver,
    PyObject* mname,
    PyObject* const* args,
    std::size_t nargs
) noexcept {
    if (receiver == nullptr || mname == nullptr || !PyUnicode_CheckExact(mname)) {
        return false;
    }
    Py_ssize_t name_len = 0;
    const char* name_ptr = PyUnicode_AsUTF8AndSize(mname, &name_len);
    if (name_ptr == nullptr) {
        PyErr_Clear();
        return false;
    }
    const std::string_view method(name_ptr, static_cast<std::size_t>(name_len));

    if (PyList_CheckExact(receiver)) {
        if (method == "append") {
            return nargs == 1;
        }
        if (method == "pop") {
            return nargs == 0
                || (nargs == 1 && (PyLong_CheckExact(args[0]) || PyBool_Check(args[0])));
        }
        return nargs == 0 && (method == "copy" || method == "reverse");
    }

    if (PyUnicode_CheckExact(receiver)
        || PyBytes_CheckExact(receiver)
        || PyByteArray_CheckExact(receiver)) {
        if (method == "split" || method == "rsplit" || method == "strip"
            || method == "lstrip" || method == "rstrip" || method == "lower"
            || method == "upper" || method == "startswith" || method == "endswith"
            || method == "find" || method == "rfind" || method == "replace") {
            for (std::size_t idx = 0; idx < nargs; ++idx) {
                if (!is_exact_basic_primitive(args[idx])) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    if (PyDict_CheckExact(receiver)) {
        if (method == "copy" || method == "keys" || method == "values"
            || method == "items" || method == "popitem") {
            return nargs == 0;
        }
        return false;
    }

    if (PySet_CheckExact(receiver)) {
        return nargs == 0 && (method == "copy" || method == "pop");
    }
    if (PyFrozenSet_CheckExact(receiver)) {
        return nargs == 0 && method == "copy";
    }
    return false;
}

inline bool is_callback_free_callable(
    PyObject* callable,
    const std::vector<pybind11::object>& positional,
    bool has_keywords
) noexcept {
    if (has_keywords || callable == nullptr) {
        return false;
    }
    if (callable == reinterpret_cast<PyObject*>(&PyLong_Type)
        || callable == reinterpret_cast<PyObject*>(&PyFloat_Type)
        || callable == reinterpret_cast<PyObject*>(&PyBool_Type)) {
        for (const auto& arg : positional) {
            if (!is_exact_hashable_scalar(arg.ptr())) {
                return false;
            }
        }
        return true;
    }
    return false;
}

inline bool is_callback_free_builtin_call(
    std::int64_t func_id,
    PyObject* const* args,
    std::size_t nargs
) noexcept {
    switch (func_id) {
        case 2:  // len
            return nargs == 1
                && (PyList_CheckExact(args[0])
                    || PyTuple_CheckExact(args[0])
                    || PyUnicode_CheckExact(args[0])
                    || PyBytes_CheckExact(args[0])
                    || PyByteArray_CheckExact(args[0])
                    || PyDict_CheckExact(args[0])
                    || PySet_CheckExact(args[0])
                    || PyFrozenSet_CheckExact(args[0])
                    || Py_TYPE(args[0]) == &PyRange_Type);
        case 3:  // int
        case 4:  // float
        case 6:  // bool
        case 7:  // abs
        case 8:  // range
            for (std::size_t idx = 0; idx < nargs; ++idx) {
                if (!is_exact_hashable_scalar(args[idx])) {
                    return false;
                }
            }
            return true;
        case 9:  // type
            return nargs == 1;
        case 17: case 18: case 19: case 20: case 21:
        case 22: case 23: case 24: case 25:  // math.*
            for (std::size_t idx = 0; idx < nargs; ++idx) {
                if (!(PyLong_CheckExact(args[idx]) || PyFloat_CheckExact(args[idx]) || PyBool_Check(args[idx]))) {
                    return false;
                }
            }
            return true;
        default:
            return false;
    }
}

}  // namespace

void VM::hydrate_globals_from_dict() {
    const std::size_t count = global_slot_keys_.size();
    global_slots_.assign(count, Value::uninit());
    global_dirty_.assign(count, 0);
    any_global_dirty_ = false;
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
    if (!any_global_dirty_) {
        return;
    }
    const std::size_t count = global_slots_.size();
    bool still_dirty = false;
    for (std::size_t idx = 0; idx < count; ++idx) {
        if (!global_dirty_[idx]) {
            continue;
        }
        const Value& val = global_slots_[idx];
        if (val.tag == Value::Tag::UNINIT) {
            global_dirty_[idx] = 0;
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
                still_dirty = true;
                if (suppress_errors) {
                    PyErr_Clear();
                    continue;
                }
                any_global_dirty_ = true;
                throw;
            }
            rc = PyDict_SetItem(globals_.ptr(), global_slot_keys_[idx], converted);
            Py_DECREF(converted);
        }
        if (rc < 0) {
            still_dirty = true;
            if (suppress_errors) {
                PyErr_Clear();
            } else {
                any_global_dirty_ = true;
                throw pybind11::error_already_set();
            }
        } else {
            global_dirty_[idx] = 0;
        }
    }
    any_global_dirty_ = still_dirty;
}

void VM::clear_global_slots() noexcept {
    global_slots_.clear();
    global_dirty_.clear();
    any_global_dirty_ = false;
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

bool VM::is_restricted_introspection_obj(PyObject* obj) const {
    if (obj == nullptr
        || obj == Py_None
        || PyUnicode_CheckExact(obj)
        || PyList_CheckExact(obj)
        || PyDict_CheckExact(obj)
        || PyTuple_CheckExact(obj)
        || PySet_CheckExact(obj)
        || PyFrozenSet_CheckExact(obj)
        || PyLong_CheckExact(obj)
        || PyFloat_CheckExact(obj)
        || PyBool_Check(obj)
        || PyBytes_CheckExact(obj)
        || PyByteArray_CheckExact(obj)) {
        return false;
    }
    if (PyGen_Check(obj)
        || PyCoro_CheckExact(obj)
        || PyAsyncGen_CheckExact(obj)
        || PyFrame_Check(obj)
        || PyTraceBack_Check(obj)
        || PyCode_Check(obj)
        || PyCell_Check(obj)) {
        return true;
    }
    PyObject* obj_type = reinterpret_cast<PyObject*>(Py_TYPE(obj));
    if (obj_type == closure_type_.ptr() || obj_type == cell_type_.ptr()) {
        return true;
    }
    int inst = PyObject_IsInstance(obj, closure_type_.ptr());
    if (inst < 0) {
        throw pybind11::error_already_set();
    }
    if (inst != 0) {
        return true;
    }
    inst = PyObject_IsInstance(obj, cell_type_.ptr());
    if (inst < 0) {
        throw pybind11::error_already_set();
    }
    return inst != 0;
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
        if (func_id == 1 || func_id == 10 || func_id == 11 || func_id == 12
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
    check_sandbox_pyobj_size(result.ptr(), int_bit_length_fn_.ptr(), sandbox.max_seq_len, sandbox.max_int_bits);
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
                if (!PyUnicode_Check(item.first.ptr())) {
                    raise_space_error("TypeError", "keywords must be strings", line);
                }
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
    pybind11::object kw_override;
    pybind11::dict owned_keywords;
    const pybind11::dict* effective_keywords = keywords;
    if constexpr (Sandboxed) {
        if (PyType_Check(callable.ptr())) {
            kw_override = check_sandbox_type_constructor_call(
                callable.ptr(),
                positional_values,
                keywords,
                int_bit_length_fn_.ptr(),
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
                    kw_override = check_sandbox_method_call(
                        mname_str,
                        bound_self,
                        positional_values,
                        keywords,
                        int_bit_length_fn_.ptr(),
                        sandbox->max_seq_len,
                        sandbox->max_int_bits,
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
                kw_override = check_sandbox_method_call(
                    mname_str,
                    objclass,
                    positional_values,
                    keywords,
                    int_bit_length_fn_.ptr(),
                    sandbox->max_seq_len,
                    sandbox->max_int_bits,
                    sandbox->format_validator
                );
                if (!positional_values.empty()) {
                    bound_self = positional_values[0];
                }
            }
        }
        if (kw_override) {
            owned_keywords = pybind11::reinterpret_borrow<pybind11::dict>(kw_override);
            effective_keywords = &owned_keywords;
        }
    }
    const bool sync_globals = !is_callback_free_callable(callable.ptr(), positional_values, has_keywords);
    GlobalsSyncGuard globals_sync{*this, sync_globals};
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
        globals_sync.finish();
        if constexpr (Sandboxed) {
            auto owned_res = pybind11::reinterpret_steal<pybind11::object>(raw_result);
            check_sandbox_pyobj_size(owned_res.ptr(), int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
            if (bound_self) {
                check_sandbox_pyobj_size(bound_self.ptr(), int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
            }
            stack_.push_back(Value::from_stolen_python(owned_res.release().ptr()));
        } else {
            stack_.push_back(Value::from_stolen_python(raw_result));
        }
        return false;
    }
    const auto positional = make_py_tuple(positional_values);
    auto result = callable(*positional, **(*effective_keywords));
    globals_sync.finish();
    if constexpr (Sandboxed) {
        check_sandbox_pyobj_size(result.ptr(), int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
        if (bound_self) {
            check_sandbox_pyobj_size(bound_self.ptr(), int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
    [[maybe_unused]] std::size_t hash_remaining = Sandboxed ? (sandbox->max_seq_len + 16) : 0;
    [[maybe_unused]] std::unordered_map<PyObject*, std::size_t> hash_seen;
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
        if constexpr (Sandboxed) {
            if (!strict_keywords) {
                check_sandbox_hashable_key_budget(
                    key.ptr(),
                    int_bit_length_fn_.ptr(),
                    hash_remaining,
                    hash_seen,
                    sandbox->max_seq_len,
                    sandbox->max_int_bits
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
    const std::int64_t raw_cell_count = extra_args_[base + 1];
    const std::int64_t raw_pos_only_count = extra_args_[base + 2];
    const std::int64_t raw_pos_count = extra_args_[base + 3];
    const std::int64_t raw_kw_only_count = extra_args_[base + 4];
    const std::int64_t raw_pos_def_count = extra_args_[base + 5];
    const std::int64_t raw_kw_def_count = extra_args_[base + 6];
    const std::int64_t flags = extra_args_[base + 7];
    if (raw_cell_count < 0 || raw_pos_only_count < 0 || raw_pos_count < 0
        || raw_kw_only_count < 0 || raw_pos_def_count < 0 || raw_kw_def_count < 0 || flags < 0) {
        raise_space_error("RuntimeError", "invalid closure signature", line);
    }
    const auto cell_count = static_cast<std::size_t>(raw_cell_count);
    const auto positional_only_count = static_cast<std::size_t>(raw_pos_only_count);
    const auto positional_count = static_cast<std::size_t>(raw_pos_count);
    const auto keyword_only_count = static_cast<std::size_t>(raw_kw_only_count);
    const auto positional_default_count = static_cast<std::size_t>(raw_pos_def_count);
    const auto keyword_default_count = static_cast<std::size_t>(raw_kw_def_count);

    if ((flags & kClosureFlagLegacy) != 0) {
        if (flags != kClosureFlagLegacy
            || positional_only_count != 0
            || keyword_only_count != 0
            || positional_default_count != 0
            || keyword_default_count != 0) {
            raise_space_error("RuntimeError", "invalid closure signature", line);
        }
        if (cell_count > stack_.size()) {
            raise_space_error("StackUnderflow", "stack underflow while popping closure cell", line);
        }
        pybind11::tuple cells(cell_count);
        for (std::size_t index = cell_count; index > 0; --index) {
            auto cell_obj = pop("closure cell").to_python();
            PyTuple_SET_ITEM(cells.ptr(), static_cast<Py_ssize_t>(index - 1), cell_obj.release().ptr());
        }
        return closure_type_(func_id, cells, raw_pos_count);
    }

    if (flags > (kClosureFlagVarargs | kClosureFlagKwargs)
        || positional_only_count > positional_count
        || positional_default_count > positional_count
        || keyword_default_count > keyword_only_count) {
        raise_space_error("RuntimeError", "invalid closure signature", line);
    }
    const bool has_varargs = (flags & kClosureFlagVarargs) != 0;
    const bool has_kwargs = (flags & kClosureFlagKwargs) != 0;

    const std::size_t avail = stack_.size();
    std::size_t needed = 0;
    const auto add_needed = [&](std::size_t count) -> bool {
        if (count > avail || needed > avail - count) {
            return false;
        }
        needed += count;
        return true;
    };
    const bool stack_ok =
        add_needed(has_kwargs ? 1U : 0U)
        && add_needed(has_varargs ? 1U : 0U)
        && add_needed(keyword_default_count)
        && add_needed(keyword_default_count)
        && add_needed(positional_default_count)
        && add_needed(positional_count)
        && add_needed(keyword_only_count)
        && add_needed(cell_count);
    if (!stack_ok) {
        raise_space_error("StackUnderflow", "stack underflow while building closure", line);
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
        keyword_defaults[index - 1] = {name_id, std::move(value)};
    }
    std::vector<pybind11::object> positional_defaults(positional_default_count);
    for (std::size_t index = positional_default_count; index > 0; --index) {
        positional_defaults[index - 1] = pop("closure default").to_python();
    }
    pybind11::tuple parameter_names(positional_count + keyword_only_count);
    for (std::size_t index = positional_count + keyword_only_count; index > 0; --index) {
        const auto name_id = pop("closure parameter name").to_python().cast<std::int64_t>();
        pybind11::str param_str(name(name_id));
        PyTuple_SET_ITEM(parameter_names.ptr(), static_cast<Py_ssize_t>(index - 1), param_str.release().ptr());
    }
    pybind11::dict defaults;
    for (std::size_t index = 0; index < positional_default_count; ++index) {
        const auto parameter_index = positional_count - positional_default_count + index;
        defaults[pybind11::reinterpret_borrow<pybind11::object>(
            PyTuple_GET_ITEM(parameter_names.ptr(), static_cast<Py_ssize_t>(parameter_index))
        )] = positional_defaults[index];
    }
    for (const auto& entry : keyword_defaults) {
        defaults[pybind11::str(name(entry.first))] = entry.second;
    }
    pybind11::tuple cells(cell_count);
    for (std::size_t index = cell_count; index > 0; --index) {
        auto cell_obj = pop("closure cell").to_python();
        PyTuple_SET_ITEM(cells.ptr(), static_cast<Py_ssize_t>(index - 1), cell_obj.release().ptr());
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
            if (stack_.size() > sandbox->max_stack_depth) {
                throw SandboxAbort("resource_limit", "operand stack depth exceeds sandbox limit");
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
            &&op_iadd, &&op_isub, &&op_imul, &&op_itruediv, &&op_ifloordiv, &&op_imod,
            &&op_ipow, &&op_ilshift, &&op_irshift, &&op_iand, &&op_ior, &&op_ixor,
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
                    any_global_dirty_ = true;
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
                    check_sandbox_binary_op(1, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(1, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_binary_op(3, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(3, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_binary_op(5, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(5, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(6, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(7, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(8, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(9, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(10, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(11, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits, true);
                }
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
                if constexpr (Sandboxed) {
                    check_sandbox_comparison_operands(lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits, true);
                }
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
                    check_sandbox_binary_op(17, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(17, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_binary_op(18, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(18, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(21, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(21, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(22, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(22, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IADD: {
#if defined(__GNUC__) || defined(__clang__)
            op_iadd:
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
                    left.data.f += right.data.f;
                    stack_.pop_back();
                    ++ip;
                    break;
                } else if (left.tag == Value::Tag::FLOAT && right.tag == Value::Tag::INT) {
                    left.data.f += static_cast<double>(right.data.i);
                    stack_.pop_back();
                    ++ip;
                    break;
                } else if (left.tag == Value::Tag::INT && right.tag == Value::Tag::FLOAT) {
                    left.tag = Value::Tag::FLOAT;
                    left.data.f = static_cast<double>(left.data.i) + right.data.f;
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_list_iadd(lhs, rhs, sandbox->max_seq_len);
                    check_sandbox_binary_op(23, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(23, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_ISUB: {
#if defined(__GNUC__) || defined(__clang__)
            op_isub:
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
                    left.data.f -= right.data.f;
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(24, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IMUL: {
#if defined(__GNUC__) || defined(__clang__)
            op_imul:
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
                    left.data.f *= right.data.f;
                    stack_.pop_back();
                    ++ip;
                    break;
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(25, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(25, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_ITRUEDIV: {
#if defined(__GNUC__) || defined(__clang__)
            op_itruediv:
#endif
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                auto computed = numeric_binary(26, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IFLOORDIV: {
#if defined(__GNUC__) || defined(__clang__)
            op_ifloordiv:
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
                auto computed = numeric_binary(27, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IMOD: {
#if defined(__GNUC__) || defined(__clang__)
            op_imod:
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
                    check_sandbox_binary_op(28, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(28, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IPOW: {
#if defined(__GNUC__) || defined(__clang__)
            op_ipow:
#endif
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(29, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(29, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_ILSHIFT: {
#if defined(__GNUC__) || defined(__clang__)
            op_ilshift:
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
                    check_sandbox_binary_op(30, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(30, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IRSHIFT: {
#if defined(__GNUC__) || defined(__clang__)
            op_irshift:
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
                auto computed = numeric_binary(31, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IAND: {
#if defined(__GNUC__) || defined(__clang__)
            op_iand:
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
                auto computed = numeric_binary(32, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IOR: {
#if defined(__GNUC__) || defined(__clang__)
            op_ior:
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
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(33, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(33, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                }
                stack_.push_back(std::move(computed));
                ++ip;
                break;
            }

            case EXEC_IXOR: {
#if defined(__GNUC__) || defined(__clang__)
            op_ixor:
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
                if constexpr (Sandboxed) {
                    check_sandbox_binary_op(34, lhs, rhs, int_bit_length_fn_.ptr(), sandbox->max_power_exp, sandbox->max_seq_len, sandbox->max_int_bits);
                }
                auto computed = numeric_binary(34, lhs, rhs);
                if constexpr (Sandboxed) {
                    check_sandbox_value_size(computed, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    check_sandbox_value_size(result, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                [[maybe_unused]] bool override_used = false;
                if constexpr (Sandboxed) {
                    override_used = (func_id >= 0
                        && static_cast<std::size_t>(func_id) < kTotalBuiltinSlots
                        && static_cast<bool>(sandbox->builtin_overrides[static_cast<std::size_t>(func_id)]));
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
                            int_bit_length_fn_.ptr(),
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                        const std::size_t nargs = positional_values.size();
                        VectorcallBorrowedArgs vargs(nargs + 1);
                        for (std::size_t index = 0; index < nargs; ++index) {
                            vargs.buf[1 + index] = positional_values[index].ptr();
                        }
                        const bool sync_globals = override_used
                            || !is_callback_free_builtin_call(func_id, vargs.buf + 1, nargs);
                        GlobalsSyncGuard globals_sync{*this, sync_globals};
                        raw_result = PyObject_Vectorcall(
                            callable_ptr,
                            vargs.buf + 1,
                            nargs | PY_VECTORCALL_ARGUMENTS_OFFSET,
                            nullptr
                        );
                        if (raw_result != nullptr) {
                            globals_sync.finish();
                        }
                    } else {
                        const std::size_t start = stack_.size() - arg_count;
                        VectorcallArgs vargs(arg_count + 1);
                        for (std::size_t index = 0; index < arg_count; ++index) {
                            vargs.buf[1 + index] = stack_[start + index].to_python_new_ref();
                            vargs.owned_end = 2 + index;
                        }
                        stack_.resize(start);
                        if (func_id == 0) {
                            check_sandbox_print_args(
                                vargs.buf + 1,
                                arg_count,
                                nullptr,
                                int_bit_length_fn_.ptr(),
                                sandbox->max_seq_len,
                                sandbox->max_int_bits
                            );
                        } else if (func_id == 5 || func_id == 14) {
                            const char* what = (func_id == 14) ? "repr output" : "str conversion";
                            std::size_t remaining = sandbox->max_seq_len;
                            for (std::size_t index = 0; index < arg_count; ++index) {
                                check_sandbox_container_graph_budget(
                                    vargs.buf[1 + index],
                                    int_bit_length_fn_.ptr(),
                                    remaining,
                                    sandbox->max_seq_len,
                                    sandbox->max_int_bits,
                                    what,
                                    true
                                );
                            }
                        }
                        const bool sync_globals = override_used
                            || !is_callback_free_builtin_call(func_id, vargs.buf + 1, arg_count);
                        GlobalsSyncGuard globals_sync{*this, sync_globals};
                        raw_result = PyObject_Vectorcall(
                            callable_ptr,
                            vargs.buf + 1,
                            arg_count | PY_VECTORCALL_ARGUMENTS_OFFSET,
                            nullptr
                        );
                        if (raw_result != nullptr) {
                            globals_sync.finish();
                        }
                    }
                } else {
                    const std::size_t start = stack_.size() - arg_count;
                    VectorcallArgs vargs(arg_count + 1);
                    for (std::size_t index = 0; index < arg_count; ++index) {
                        vargs.buf[1 + index] = stack_[start + index].to_python_new_ref();
                        vargs.owned_end = 2 + index;
                    }
                    stack_.resize(start);
                    const bool sync_globals = !is_callback_free_builtin_call(func_id, vargs.buf + 1, arg_count);
                    GlobalsSyncGuard globals_sync{*this, sync_globals};
                    raw_result = PyObject_Vectorcall(
                        callable_ptr,
                        vargs.buf + 1,
                        arg_count | PY_VECTORCALL_ARGUMENTS_OFFSET,
                        nullptr
                    );
                    if (raw_result != nullptr) {
                        globals_sync.finish();
                    }
                }
                if (raw_result == nullptr) {
                    throw pybind11::error_already_set();
                }
                if constexpr (Sandboxed) {
                    auto owned_result = pybind11::reinterpret_steal<pybind11::object>(raw_result);
                    check_sandbox_pyobj_size(
                        owned_result.ptr(),
                        int_bit_length_fn_.ptr(),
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
                pybind11::dict effective_keywords = keywords;
                if constexpr (Sandboxed) {
                    if (func_id == 9 && !sandbox->builtin_overrides[9]
                        && (positional_values.size() != 1 || !keywords.empty())) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                    if (func_id == 0) {
                        PyObject* file_obj = PyDict_GetItemString(keywords.ptr(), "file");
                        if (file_obj != nullptr && file_obj != Py_None) {
                            throw SandboxAbort("unsafe_operation", "print(file=...) is disallowed in sandbox");
                        }
                    }
                    if (PyType_Check(callable.ptr())) {
                        pybind11::object kw_override = check_sandbox_type_constructor_call(
                            callable.ptr(),
                            positional_values,
                            &keywords,
                            int_bit_length_fn_.ptr(),
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                        if (kw_override) {
                            effective_keywords = pybind11::reinterpret_borrow<pybind11::dict>(kw_override);
                        }
                    } else if (func_id == 0) {
                        std::vector<PyObject*> raw_pos;
                        raw_pos.reserve(positional_values.size());
                        for (const auto& item : positional_values) {
                            raw_pos.push_back(item.ptr());
                        }
                        check_sandbox_print_args(
                            raw_pos.data(),
                            raw_pos.size(),
                            &effective_keywords,
                            int_bit_length_fn_.ptr(),
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                    } else if (func_id == 5 || func_id == 14) {
                        const char* what = (func_id == 14) ? "repr output" : "str conversion";
                        std::size_t remaining = sandbox->max_seq_len;
                        for (const auto& item : positional_values) {
                            check_sandbox_container_graph_budget(
                                item.ptr(),
                                int_bit_length_fn_.ptr(),
                                remaining,
                                sandbox->max_seq_len,
                                sandbox->max_int_bits,
                                what,
                                true
                            );
                        }
                        for (const auto kv : effective_keywords) {
                            check_sandbox_container_graph_budget(
                                kv.second.ptr(),
                                int_bit_length_fn_.ptr(),
                                remaining,
                                sandbox->max_seq_len,
                                sandbox->max_int_bits,
                                what,
                                true
                            );
                        }
                    }
                }
                const auto positional = make_py_tuple(positional_values);
                GlobalsSyncGuard globals_sync{*this, true};
                auto result = callable(*positional, **effective_keywords);
                globals_sync.finish();
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(result.ptr(), int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                pybind11::dict effective_keywords = keywords;
                if constexpr (Sandboxed) {
                    if (func_id == 9 && !sandbox->builtin_overrides[9]
                        && (positional_values.size() != 1 || !keywords.empty())) {
                        throw SandboxAbort("unsafe_operation", "3-argument type() is disallowed in sandbox");
                    }
                    if (func_id == 0) {
                        PyObject* file_obj = PyDict_GetItemString(keywords.ptr(), "file");
                        if (file_obj != nullptr && file_obj != Py_None) {
                            throw SandboxAbort("unsafe_operation", "print(file=...) is disallowed in sandbox");
                        }
                    }
                    if (PyType_Check(callable.ptr())) {
                        pybind11::object kw_override = check_sandbox_type_constructor_call(
                            callable.ptr(),
                            positional_values,
                            &keywords,
                            int_bit_length_fn_.ptr(),
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                        if (kw_override) {
                            effective_keywords = pybind11::reinterpret_borrow<pybind11::dict>(kw_override);
                        }
                    } else if (func_id == 0) {
                        std::vector<PyObject*> raw_pos;
                        raw_pos.reserve(positional_values.size());
                        for (const auto& item : positional_values) {
                            raw_pos.push_back(item.ptr());
                        }
                        check_sandbox_print_args(
                            raw_pos.data(),
                            raw_pos.size(),
                            &effective_keywords,
                            int_bit_length_fn_.ptr(),
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                    } else if (func_id == 5 || func_id == 14) {
                        const char* what = (func_id == 14) ? "repr output" : "str conversion";
                        std::size_t remaining = sandbox->max_seq_len;
                        for (const auto& item : positional_values) {
                            check_sandbox_container_graph_budget(
                                item.ptr(),
                                int_bit_length_fn_.ptr(),
                                remaining,
                                sandbox->max_seq_len,
                                sandbox->max_int_bits,
                                what,
                                true
                            );
                        }
                        for (const auto kv : effective_keywords) {
                            check_sandbox_container_graph_budget(
                                kv.second.ptr(),
                                int_bit_length_fn_.ptr(),
                                remaining,
                                sandbox->max_seq_len,
                                sandbox->max_int_bits,
                                what,
                                true
                            );
                        }
                    }
                }
                const auto positional = make_py_tuple(positional_values);
                GlobalsSyncGuard globals_sync{*this, true};
                auto result = effective_keywords.empty() ? callable(*positional) : callable(*positional, **effective_keywords);
                globals_sync.finish();
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(result.ptr(), int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    if (is_restricted_introspection_obj(receiver.ptr())) {
                        throw SandboxAbort("unsafe_operation", "restricted introspection method call is disallowed in sandbox");
                    }
                    if (PyType_Check(receiver.ptr()) && (method_name == "mro" || (!method_name.empty() && method_name[0] == '_'))) {
                        throw SandboxAbort("unsafe_operation", "type method is disallowed in sandbox: " + method_name);
                    }
                    if (PyModule_Check(receiver.ptr()) && !method_name.empty() && method_name[0] == '_') {
                        throw SandboxAbort("unsafe_operation", "private module method is disallowed in sandbox: " + method_name);
                    }
                    (void)check_sandbox_method_call(
                        method_name,
                        receiver,
                        positional_values,
                        nullptr,
                        int_bit_length_fn_.ptr(),
                        sandbox->max_seq_len,
                        sandbox->max_int_bits,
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
                    const bool sync_globals = !is_callback_free_method_call(
                        receiver.ptr(),
                        mname_obj,
                        vargs.buf + 2,
                        nargs
                    );
                    GlobalsSyncGuard globals_sync{*this, sync_globals};
                    PyObject* raw_result = PyObject_VectorcallMethod(
                        mname_obj,
                        vargs.buf + 1,
                        (nargs + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
                        nullptr
                    );
                    if (raw_result == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    globals_sync.finish();
                    auto owned_result = pybind11::reinterpret_steal<pybind11::object>(raw_result);
                    check_sandbox_pyobj_size(owned_result.ptr(), int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
                    PyObject* mutated_receiver = (PyType_Check(receiver.ptr()) && !positional_values.empty())
                        ? positional_values[0].ptr()
                        : receiver.ptr();
                    check_sandbox_pyobj_size(mutated_receiver, int_bit_length_fn_.ptr(), sandbox->max_seq_len, sandbox->max_int_bits);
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
                    const bool sync_globals = !is_callback_free_method_call(
                        vargs.buf[1],
                        mname_obj,
                        vargs.buf + 2,
                        nargs
                    );
                    GlobalsSyncGuard globals_sync{*this, sync_globals};
                    PyObject* raw_result = PyObject_VectorcallMethod(
                        mname_obj,
                        vargs.buf + 1,
                        (nargs + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
                        nullptr
                    );
                    if (raw_result == nullptr) {
                        throw pybind11::error_already_set();
                    }
                    globals_sync.finish();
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
                    if (is_restricted_introspection_obj(object.ptr())) {
                        throw SandboxAbort("unsafe_operation", "restricted introspection attribute access is disallowed in sandbox");
                    }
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
                        || is_restricted_introspection_obj(object.ptr())) {
                        throw SandboxAbort("unsafe_operation", "mutating module/type/introspection attributes is disallowed in sandbox");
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
                if constexpr (Sandboxed) {
                    if (PyDict_Check(obj_py.ptr())) {
                        check_sandbox_hashable_key(
                            key_obj.ptr(),
                            int_bit_length_fn_.ptr(),
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                    }
                }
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
                                int_bit_length_fn_.ptr(),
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
                    value_obj = check_sandbox_store_index(
                        object_obj,
                        key_obj,
                        value_obj,
                        int_bit_length_fn_.ptr(),
                        sandbox->max_seq_len,
                        sandbox->max_int_bits
                    );
                }
                if (PyObject_SetItem(object_obj.ptr(), key_obj.ptr(), value_obj.ptr()) < 0) {
                    throw pybind11::error_already_set();
                }
                if constexpr (Sandboxed) {
                    check_sandbox_pyobj_size(
                        object_obj.ptr(),
                        int_bit_length_fn_.ptr(),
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
                [[maybe_unused]] std::size_t hash_remaining = Sandboxed ? (sandbox->max_seq_len + 16) : 0;
                [[maybe_unused]] std::unordered_map<PyObject*, std::size_t> hash_seen;
                for (const auto& item : items) {
                    if constexpr (Sandboxed) {
                        check_sandbox_hashable_key_budget(
                            item.first.ptr(),
                            int_bit_length_fn_.ptr(),
                            hash_remaining,
                            hash_seen,
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                    }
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
                [[maybe_unused]] std::size_t hash_remaining = Sandboxed ? (sandbox->max_seq_len + 16) : 0;
                [[maybe_unused]] std::unordered_map<PyObject*, std::size_t> hash_seen;
                for (const auto& value : values) {
                    if constexpr (Sandboxed) {
                        check_sandbox_hashable_key_budget(
                            value.ptr(),
                            int_bit_length_fn_.ptr(),
                            hash_remaining,
                            hash_seen,
                            sandbox->max_seq_len,
                            sandbox->max_int_bits
                        );
                    }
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
                    const auto ucount = static_cast<std::size_t>(count);
                    if (ucount > sandbox->max_seq_len
                        || ucount > sandbox->max_stack_depth
                        || (stack_.size() > 0 && stack_.size() - 1 > sandbox->max_stack_depth - ucount)) {
                        throw SandboxAbort("resource_limit", "operand stack depth exceeds sandbox limit");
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
                        if (module_id != 0 && module_id != 5) {
                            throw SandboxAbort(
                                "unsafe_operation",
                                "module id " + std::to_string(module_id) + " is disallowed in sandbox"
                            );
                        }
                    }
                }
                // Synchronize flat global slots with globals_ dict around do_import.
                GlobalsSyncGuard rehydrate_guard{*this, true};
                pybind11::object result;
                if constexpr (Sandboxed) {
                    if (sandbox->import_override && !sandbox->import_override.is_none()) {
                        result = sandbox->import_override(module_id, globals_);
                    } else if (module_id == 5) {
                        if (!sandbox->safe_std_module || sandbox->safe_std_module.is_none()) {
                            const auto eq_mod = pybind11::module_::import("spacelang.equivalence");
                            sandbox->safe_std_module = eq_mod.attr("_build_safe_std_module")(
                                sandbox->max_seq_len,
                                sandbox->max_int_bits
                            );
                        }
                        result = sandbox->safe_std_module;
                    } else {
                        if (!sandbox->safe_math_module || sandbox->safe_math_module.is_none()) {
                            const auto eq_mod = pybind11::module_::import("spacelang.equivalence");
                            pybind11::object py_deadline = pybind11::none();
                            if (sandbox->has_deadline) {
                                const double remaining_sec = std::max(
                                    0.0,
                                    std::chrono::duration<double>(
                                        sandbox->deadline - std::chrono::steady_clock::now()
                                    ).count()
                                );
                                const double now_mono = pybind11::module_::import("time")
                                    .attr("monotonic")()
                                    .cast<double>();
                                py_deadline = pybind11::float_(now_mono + remaining_sec);
                            }
                            sandbox->safe_math_module = eq_mod.attr("_build_safe_math_module")(
                                sandbox->max_int_bits,
                                sandbox->max_seq_len,
                                py_deadline
                            );
                        }
                        globals_.attr("setdefault")("math", sandbox->safe_math_module);
                        result = sandbox->safe_math_module;
                    }
                } else {
                    result = do_import_(module_id, globals_);
                }
                rehydrate_guard.finish();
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
                    any_global_dirty_ = true;
                    ++ip;
                    break;
                }
                Value item;
                if (for_iter_python_fallback(instr.imm.i64, meta.line, false, item)) {
                    global_slots_[instr.a] = std::move(item);
                    global_dirty_[instr.a] = 1;
                    any_global_dirty_ = true;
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
                            any_global_dirty_ = true;
                            ++ip;
                            break;
                        }
                    } else if (lv.tag == Value::Tag::FLOAT && rv.tag == Value::Tag::FLOAT) {
                        const double res = lv.data.f + rv.data.f;
                        if (!std::isnan(res)) {
                            stack_.resize(n - 2);
                            global_slots_[instr.a] = Value(res);
                            global_dirty_[instr.a] = 1;
                            any_global_dirty_ = true;
                            ++ip;
                            break;
                        }
                    }
                }
                const auto rhs = pop("rhs");
                const auto lhs = pop("lhs");
                global_slots_[instr.a] = numeric_binary(1, lhs, rhs);
                global_dirty_[instr.a] = 1;
                any_global_dirty_ = true;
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
        } catch (const pybind11::cast_error& exception) {
            PyErr_SetString(PyExc_TypeError, exception.what());
            pybind11::error_already_set python_exception;
            const auto value = pybind11::reinterpret_borrow<pybind11::object>(python_exception.value());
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
