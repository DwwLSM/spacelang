// =============================================================================
// Core Module: csrc/std_binding.cpp  (CPython Extension `spacelang._spacelang_std`)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Every `TypedArrayObj<T>` maintains `export_count >= 0`, counting all live
//       PEP 3118 `Py_buffer` exports AND live `TypedViewObj<T>` slice views.
//     - Any capacity-mutating operation (`append`, `extend`, `pop`, `clear`,
//       `resize`) MUST check `export_count == 0` first and raise `BufferError`
//       otherwise, preventing reallocation UAF across active views/memoryviews.
//     - `popcount`, `clz`, `ctz`, and `isqrt` reject negative integers with
//       `ValueError` as SpaceLang's intentional unsigned-domain contract
//       (avoiding 64-bit two's-complement bit-width ambiguity).
//   Ownership & Boundaries:
//     - Every `TypedViewObj<T>` holds a strong reference to its `owner`
//       `TypedArrayObj<T>` and decrements `owner->export_count` in `tp_dealloc`.
//     - Exports versioned `SpStdCAPI` (`SPACELANG_STD_CAPI_VERSION == 2`) via
//       `PyCapsule` `_C_API` for ~2 ns `@spacelang.jit` unboxing and scoped
//       `acquire_export`/`release_export` locks across DLL/.so boundaries.
//   Concurrency & Complexity:
//     - All CPython object operations execute under the GIL (`O(1)` view/buffer
//       export, `O(n)` slice reductions via `sp::std_k` C++20 `std::span` kernels).
//   Why Not:
//     - Why keep `SpStdCAPI` on raw C pointers (`T**`, `Py_ssize_t*`) instead of
//       `std::span`? ABI stability across independently compiled `@jit` modules
//       and C++ compilers; `std::span` is constructed immediately inside each TU.
//     - Why static `PyTypeObject`s + single-phase init instead of PEP 489/684
//       per-interpreter heap types? Keeps ~2 ns `Py_TYPE(obj) == capi->*_type`
//       pointer-identity checks ABI-simple for `@jit` modules; PEP 684 sub-
//       interpreter isolation is intentionally deferred to a dedicated future PR.
// =============================================================================

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "std_capi.hpp"
#include "std_kernels.hpp"

namespace {

// ------------------------------------------------------------------ Helpers

inline bool check_not_exported(Py_ssize_t export_count) noexcept {
    if (export_count > 0) {
        PyErr_SetString(
            PyExc_BufferError,
            "Existing exports of data: object cannot be re-sized"
        );
        return false;
    }
    return true;
}

inline bool py_to_i64(PyObject* obj, std::int64_t& out) noexcept {
    int overflow = 0;
    const long long v = PyLong_AsLongLongAndOverflow(obj, &overflow);
    if (v == -1 && PyErr_Occurred()) {
        return false;
    }
    if (overflow != 0) {
        PyErr_SetString(PyExc_OverflowError, "integer exceeds 64-bit signed range");
        return false;
    }
    out = static_cast<std::int64_t>(v);
    return true;
}

inline bool py_to_u64(PyObject* obj, std::uint64_t& out) noexcept {
    if (!PyIndex_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer");
        return false;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == nullptr) {
        return false;
    }
    const unsigned long long v = PyLong_AsUnsignedLongLong(idx);
    if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        // Distinguish negative vs > UINT64_MAX cleanly.
        PyErr_Clear();
        PyObject* zero = PyLong_FromLong(0);
        const int cmp = zero ? PyObject_RichCompareBool(idx, zero, Py_LT) : -1;
        Py_XDECREF(zero);
        Py_DECREF(idx);
        if (cmp < 0) {
            return false;
        }
        if (cmp == 1) {
            PyErr_SetString(PyExc_ValueError, "expected a non-negative integer");
        } else {
            PyErr_SetString(PyExc_OverflowError, "integer exceeds 64-bit unsigned range");
        }
        return false;
    }
    Py_DECREF(idx);
    out = static_cast<std::uint64_t>(v);
    return true;
}

inline bool py_to_u64_masked(PyObject* obj, std::uint64_t& out) noexcept {
    if (!PyIndex_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected an integer");
        return false;
    }
    PyObject* idx = PyNumber_Index(obj);
    if (idx == nullptr) {
        return false;
    }
    const unsigned long long v = PyLong_AsUnsignedLongLongMask(idx);
    Py_DECREF(idx);
    if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        return false;
    }
    out = static_cast<std::uint64_t>(v);
    return true;
}

inline bool py_to_f64(PyObject* obj, double& out) noexcept {
    const double v = PyFloat_AsDouble(obj);
    if (v == -1.0 && PyErr_Occurred()) {
        return false;
    }
    out = v;
    return true;
}

inline bool py_to_u8(PyObject* obj, std::uint8_t& out) noexcept {
    std::int64_t v = 0;
    if (!py_to_i64(obj, v)) {
        return false;
    }
    if (v < 0 || v > 255) {
        PyErr_SetString(PyExc_ValueError, "byte must be in range(0, 256)");
        return false;
    }
    out = static_cast<std::uint8_t>(v);
    return true;
}

inline bool normalize_index(Py_ssize_t& idx, Py_ssize_t len) noexcept {
    if (idx < 0) {
        idx += len;
    }
    if (idx < 0 || idx >= len) {
        PyErr_SetString(PyExc_IndexError, "index out of range");
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ Typed Array & View Objects

template <typename T>
struct TypedArrayObj {
    PyObject_HEAD
    std::vector<T> data;
    Py_ssize_t export_count;
    bool initialized;
};

template <typename T>
struct TypedViewObj {
    PyObject_HEAD
    TypedArrayObj<T>* owner;
    Py_ssize_t offset;
    Py_ssize_t length;
};

template <typename T>
struct TypedIterObj {
    PyObject_HEAD
    PyObject* source;  // strong ref to owning array or view
    T* ptr;
    Py_ssize_t index;
    Py_ssize_t length;
    bool is_view;
};

using IntArrayObj = TypedArrayObj<std::int64_t>;
using FloatArrayObj = TypedArrayObj<double>;
using ByteBufferObj = TypedArrayObj<std::uint8_t>;

using IntViewObj = TypedViewObj<std::int64_t>;
using FloatViewObj = TypedViewObj<double>;
using ByteViewObj = TypedViewObj<std::uint8_t>;

using IntIterObj = TypedIterObj<std::int64_t>;
using FloatIterObj = TypedIterObj<double>;
using ByteIterObj = TypedIterObj<std::uint8_t>;

// Forward declarations of PyTypeObjects
extern PyTypeObject IntArrayType;
extern PyTypeObject FloatArrayType;
extern PyTypeObject ByteBufferType;
extern PyTypeObject IntViewType;
extern PyTypeObject FloatViewType;
extern PyTypeObject ByteViewType;
extern PyTypeObject IntIterType;
extern PyTypeObject FloatIterType;
extern PyTypeObject ByteIterType;
extern PyTypeObject FastRngType;

template <typename T>
struct Traits;

template <>
struct Traits<std::int64_t> {
    static constexpr const char* kName = "IntArray";
    static constexpr const char* kViewName = "IntView";
    static constexpr const char* kFormat = "q";
    static PyTypeObject* array_type() noexcept { return &IntArrayType; }
    static PyTypeObject* view_type() noexcept { return &IntViewType; }
    static PyTypeObject* iter_type() noexcept { return &IntIterType; }
    static bool from_py(PyObject* o, std::int64_t& out) noexcept { return py_to_i64(o, out); }
    static PyObject* to_py(std::int64_t v) noexcept { return PyLong_FromLongLong(v); }
    static std::int64_t zero() noexcept { return 0; }
};

template <>
struct Traits<double> {
    static constexpr const char* kName = "FloatArray";
    static constexpr const char* kViewName = "FloatView";
    static constexpr const char* kFormat = "d";
    static PyTypeObject* array_type() noexcept { return &FloatArrayType; }
    static PyTypeObject* view_type() noexcept { return &FloatViewType; }
    static PyTypeObject* iter_type() noexcept { return &FloatIterType; }
    static bool from_py(PyObject* o, double& out) noexcept { return py_to_f64(o, out); }
    static PyObject* to_py(double v) noexcept { return PyFloat_FromDouble(v); }
    static double zero() noexcept { return 0.0; }
};

template <>
struct Traits<std::uint8_t> {
    static constexpr const char* kName = "ByteBuffer";
    static constexpr const char* kViewName = "ByteView";
    static constexpr const char* kFormat = "B";
    static PyTypeObject* array_type() noexcept { return &ByteBufferType; }
    static PyTypeObject* view_type() noexcept { return &ByteViewType; }
    static PyTypeObject* iter_type() noexcept { return &ByteIterType; }
    static bool from_py(PyObject* o, std::uint8_t& out) noexcept { return py_to_u8(o, out); }
    static PyObject* to_py(std::uint8_t v) noexcept { return PyLong_FromUnsignedLong(v); }
    static std::uint8_t zero() noexcept { return 0; }
};

template <typename T>
TypedArrayObj<T>* alloc_array(std::size_t n = 0, T fill_val = Traits<T>::zero()) {
    PyTypeObject* tp = Traits<T>::array_type();
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(tp->tp_alloc(tp, 0));
    if (self == nullptr) {
        return nullptr;
    }
    try {
        new (&self->data) std::vector<T>(n, fill_val);
        self->export_count = 0;
        self->initialized = true;
    } catch (const std::bad_alloc&) {
        self->initialized = false;
        Py_DECREF(self);
        PyErr_NoMemory();
        return nullptr;
    } catch (const std::length_error&) {
        self->initialized = false;
        Py_DECREF(self);
        PyErr_NoMemory();
        return nullptr;
    }
    return self;
}

template <typename T>
TypedArrayObj<T>* alloc_array_from_vec(std::vector<T>&& vec) {
    PyTypeObject* tp = Traits<T>::array_type();
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(tp->tp_alloc(tp, 0));
    if (self == nullptr) {
        return nullptr;
    }
    new (&self->data) std::vector<T>(std::move(vec));
    self->export_count = 0;
    self->initialized = true;
    return self;
}

template <typename T>
TypedViewObj<T>* alloc_view(TypedArrayObj<T>* owner, Py_ssize_t offset, Py_ssize_t length) {
    PyTypeObject* tp = Traits<T>::view_type();
    auto* v = reinterpret_cast<TypedViewObj<T>*>(tp->tp_alloc(tp, 0));
    if (v == nullptr) {
        return nullptr;
    }
    Py_INCREF(owner);
    owner->export_count += 1;
    v->owner = owner;
    v->offset = offset;
    v->length = length;
    return v;
}

// Fast contiguous data extractor for arrays & views of type T.
template <typename T>
inline bool extract_slice(PyObject* obj, T*& out_ptr, Py_ssize_t& out_len) noexcept {
    if (Py_TYPE(obj) == Traits<T>::array_type()) {
        auto* arr = reinterpret_cast<TypedArrayObj<T>*>(obj);
        out_ptr = arr->data.data();
        out_len = static_cast<Py_ssize_t>(arr->data.size());
        return true;
    }
    if (Py_TYPE(obj) == Traits<T>::view_type()) {
        auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
        out_ptr = v->owner->data.data() + v->offset;
        out_len = v->length;
        return true;
    }
    return false;
}

// ------------------------------------------------------------------ Iterator Implementation

template <typename T>
void iter_dealloc(PyObject* obj) {
    auto* it = reinterpret_cast<TypedIterObj<T>*>(obj);
    Py_XDECREF(it->source);
    Py_TYPE(obj)->tp_free(obj);
}

template <typename T>
PyObject* iter_next(PyObject* obj) {
    auto* it = reinterpret_cast<TypedIterObj<T>*>(obj);
    if (it->source == nullptr) {
        return nullptr;
    }
    T* base = nullptr;
    Py_ssize_t cur_len = 0;
    if (it->is_view) {
        base = it->ptr;
        cur_len = it->length;
    } else {
        auto* arr = reinterpret_cast<TypedArrayObj<T>*>(it->source);
        base = arr->data.data();
        cur_len = static_cast<Py_ssize_t>(arr->data.size());
    }
    if (it->index >= cur_len) {
        Py_CLEAR(it->source);
        return nullptr;
    }
    return Traits<T>::to_py(base[it->index++]);
}

template <typename T>
PyObject* make_iter(PyObject* source, bool is_view) {
    PyTypeObject* tp = Traits<T>::iter_type();
    auto* it = reinterpret_cast<TypedIterObj<T>*>(tp->tp_alloc(tp, 0));
    if (it == nullptr) {
        return nullptr;
    }
    Py_INCREF(source);
    it->source = source;
    it->index = 0;
    it->is_view = is_view;
    if (is_view) {
        auto* v = reinterpret_cast<TypedViewObj<T>*>(source);
        it->ptr = v->owner->data.data() + v->offset;
        it->length = v->length;
    } else {
        it->ptr = nullptr;
        it->length = 0;
    }
    return reinterpret_cast<PyObject*>(it);
}

// ------------------------------------------------------------------ TypedArray Methods & Protocols

template <typename T>
void array_dealloc(PyObject* obj) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if (self->initialized) {
        self->data.~vector();
        self->initialized = false;
    }
    Py_TYPE(obj)->tp_free(obj);
}

template <typename T>
bool append_from_iterable(std::vector<T>& dst, PyObject* iterable) {
    // Fast path: same TypedArray / TypedView
    T* src_ptr = nullptr;
    Py_ssize_t src_len = 0;
    if (extract_slice<T>(iterable, src_ptr, src_len)) {
        try {
            if (src_len > 0) {
                const T* dst_begin = dst.data();
                const T* dst_end = dst_begin + dst.size();
                if (!dst.empty()
                    && std::greater_equal<const T*>{}(src_ptr, dst_begin)
                    && std::less<const T*>{}(src_ptr, dst_end)) {
                    // Self-extend snapshot
                    std::vector<T> copy(src_ptr, src_ptr + src_len);
                    dst.insert(dst.end(), copy.begin(), copy.end());
                } else {
                    dst.insert(dst.end(), src_ptr, src_ptr + src_len);
                }
            }
            return true;
        } catch (const std::bad_alloc&) {
            PyErr_NoMemory();
            return false;
        } catch (const std::length_error&) {
            PyErr_NoMemory();
            return false;
        }
    }
    // Fast path for ByteBuffer from bytes / bytearray / memoryview
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        if (PyBytes_Check(iterable)) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(PyBytes_AS_STRING(iterable));
            const Py_ssize_t n = PyBytes_GET_SIZE(iterable);
            try {
                dst.insert(dst.end(), p, p + n);
                return true;
            } catch (const std::bad_alloc&) {
                PyErr_NoMemory();
                return false;
            }
        }
        if (PyByteArray_Check(iterable)) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(PyByteArray_AS_STRING(iterable));
            const Py_ssize_t n = PyByteArray_GET_SIZE(iterable);
            try {
                dst.insert(dst.end(), p, p + n);
                return true;
            } catch (const std::bad_alloc&) {
                PyErr_NoMemory();
                return false;
            }
        }
    }
    // Fast path: list (re-check length and pin strong ref each iteration against re-entrant __index__/__float__).
    if (PyList_CheckExact(iterable)) {
        std::vector<T> staged;
        try {
            staged.reserve(static_cast<std::size_t>(PyList_GET_SIZE(iterable)));
        } catch (const std::bad_alloc&) {
            PyErr_NoMemory();
            return false;
        } catch (const std::length_error&) {
            PyErr_NoMemory();
            return false;
        }
        for (Py_ssize_t i = 0; i < PyList_GET_SIZE(iterable); ++i) {
            PyObject* elem = Py_NewRef(PyList_GET_ITEM(iterable, i));
            T val{};
            const bool ok = Traits<T>::from_py(elem, val);
            Py_DECREF(elem);
            if (!ok) {
                return false;
            }
            try {
                staged.push_back(val);
            } catch (const std::bad_alloc&) {
                PyErr_NoMemory();
                return false;
            }
        }
        try {
            dst.insert(dst.end(), staged.begin(), staged.end());
            return true;
        } catch (const std::bad_alloc&) {
            PyErr_NoMemory();
            return false;
        } catch (const std::length_error&) {
            PyErr_NoMemory();
            return false;
        }
    }
    PyObject* it = PyObject_GetIter(iterable);
    if (it == nullptr) {
        return false;
    }
    std::vector<T> staged;
    while (true) {
        PyObject* item = PyIter_Next(it);
        if (item == nullptr) {
            Py_DECREF(it);
            if (PyErr_Occurred()) {
                return false;
            }
            break;
        }
        T val{};
        const bool ok = Traits<T>::from_py(item, val);
        Py_DECREF(item);
        if (!ok) {
            Py_DECREF(it);
            return false;
        }
        try {
            staged.push_back(val);
        } catch (const std::bad_alloc&) {
            Py_DECREF(it);
            PyErr_NoMemory();
            return false;
        }
    }
    try {
        dst.insert(dst.end(), staged.begin(), staged.end());
        return true;
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return false;
    }
}

template <typename T>
PyObject* array_new(PyTypeObject* tp, PyObject* args, PyObject* kwargs) {
    if (kwargs != nullptr && PyDict_GET_SIZE(kwargs) > 0) {
        PyErr_SetString(PyExc_TypeError, "unexpected keyword arguments");
        return nullptr;
    }
    const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
    if (nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "expected at most 2 positional arguments");
        return nullptr;
    }
    if (nargs == 0) {
        return reinterpret_cast<PyObject*>(alloc_array<T>(0));
    }
    PyObject* first = PyTuple_GET_ITEM(args, 0);
    if (PyIndex_Check(first) && !PyBool_Check(first)) {
        Py_ssize_t count = PyNumber_AsSsize_t(first, PyExc_OverflowError);
        if (count == -1 && PyErr_Occurred()) {
            return nullptr;
        }
        if (count < 0) {
            PyErr_SetString(PyExc_ValueError, "array length must be non-negative");
            return nullptr;
        }
        T fill_val = Traits<T>::zero();
        if (nargs == 2) {
            if (!Traits<T>::from_py(PyTuple_GET_ITEM(args, 1), fill_val)) {
                return nullptr;
            }
        }
        return reinterpret_cast<PyObject*>(alloc_array<T>(static_cast<std::size_t>(count), fill_val));
    }
    if (nargs == 2) {
        PyErr_SetString(PyExc_TypeError, "fill value is only accepted when initializing with an integer length");
        return nullptr;
    }
    (void)tp;
    auto* arr = alloc_array<T>(0);
    if (arr == nullptr) {
        return nullptr;
    }
    if (!append_from_iterable<T>(arr->data, first)) {
        Py_DECREF(arr);
        return nullptr;
    }
    return reinterpret_cast<PyObject*>(arr);
}

template <typename T>
Py_ssize_t array_len(PyObject* obj) noexcept {
    return static_cast<Py_ssize_t>(reinterpret_cast<TypedArrayObj<T>*>(obj)->data.size());
}

template <typename T>
PyObject* array_sq_item(PyObject* obj, Py_ssize_t idx) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    const Py_ssize_t n = static_cast<Py_ssize_t>(self->data.size());
    if (idx < 0 || idx >= n) {
        PyErr_SetString(PyExc_IndexError, "index out of range");
        return nullptr;
    }
    return Traits<T>::to_py(self->data[static_cast<std::size_t>(idx)]);
}

template <typename T>
PyObject* array_mp_subscript(PyObject* obj, PyObject* key) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if (PyIndex_Check(key)) {
        Py_ssize_t idx = PyNumber_AsSsize_t(key, PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) {
            return nullptr;
        }
        // Read live size AFTER PyNumber_AsSsize_t (re-entrant __index__ may resize self).
        const Py_ssize_t n = static_cast<Py_ssize_t>(self->data.size());
        if (!normalize_index(idx, n)) {
            return nullptr;
        }
        return Traits<T>::to_py(self->data[static_cast<std::size_t>(idx)]);
    }
    if (PySlice_Check(key)) {
        Py_ssize_t start = 0, stop = 0, step = 0, slicelength = 0;
        if (PySlice_Unpack(key, &start, &stop, &step) < 0) {
            return nullptr;
        }
        // Read live size AFTER PySlice_Unpack (re-entrant __index__ may resize self).
        const Py_ssize_t n = static_cast<Py_ssize_t>(self->data.size());
        slicelength = PySlice_AdjustIndices(n, &start, &stop, step);
        std::vector<T> out;
        try {
            out.reserve(static_cast<std::size_t>(slicelength));
        } catch (const std::bad_alloc&) {
            PyErr_NoMemory();
            return nullptr;
        } catch (const std::length_error&) {
            PyErr_NoMemory();
            return nullptr;
        }
        for (Py_ssize_t cur = start, i = 0; i < slicelength; ++i, cur += step) {
            out.push_back(self->data[static_cast<std::size_t>(cur)]);
        }
        return reinterpret_cast<PyObject*>(alloc_array_from_vec<T>(std::move(out)));
    }
    PyErr_SetString(PyExc_TypeError, "indices must be integers or slices");
    return nullptr;
}

template <typename T>
int array_mp_ass_subscript(PyObject* obj, PyObject* key, PyObject* value) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if (value == nullptr) {
        PyErr_SetString(PyExc_TypeError, "item deletion is not supported; use pop() or resize()");
        return -1;
    }
    if (PyIndex_Check(key)) {
        Py_ssize_t idx = PyNumber_AsSsize_t(key, PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) {
            return -1;
        }
        T val{};
        if (!Traits<T>::from_py(value, val)) {
            return -1;
        }
        // Read live size AFTER all Python conversions (re-entrant callbacks may resize self).
        const Py_ssize_t n = static_cast<Py_ssize_t>(self->data.size());
        if (!normalize_index(idx, n)) {
            return -1;
        }
        self->data[static_cast<std::size_t>(idx)] = val;
        return 0;
    }
    if (PySlice_Check(key)) {
        Py_ssize_t start = 0, stop = 0, step = 0, slicelength = 0;
        if (PySlice_Unpack(key, &start, &stop, &step) < 0) {
            return -1;
        }
        std::vector<T> incoming;
        if (!append_from_iterable<T>(incoming, value)) {
            return -1;
        }
        // Read live size & adjust indices AFTER PySlice_Unpack and iterable consumption.
        const Py_ssize_t n = static_cast<Py_ssize_t>(self->data.size());
        slicelength = PySlice_AdjustIndices(n, &start, &stop, step);
        if (step != 1) {
            if (static_cast<Py_ssize_t>(incoming.size()) != slicelength) {
                PyErr_SetString(PyExc_ValueError, "attempt to assign sequence of wrong size to extended slice");
                return -1;
            }
            for (Py_ssize_t cur = start, i = 0; i < slicelength; ++i, cur += step) {
                self->data[static_cast<std::size_t>(cur)] = incoming[static_cast<std::size_t>(i)];
            }
            return 0;
        }
        if (static_cast<Py_ssize_t>(incoming.size()) != slicelength) {
            if (!check_not_exported(self->export_count)) {
                return -1;
            }
            try {
                self->data.erase(self->data.begin() + start, self->data.begin() + stop);
                self->data.insert(self->data.begin() + start, incoming.begin(), incoming.end());
            } catch (const std::bad_alloc&) {
                PyErr_NoMemory();
                return -1;
            } catch (const std::length_error&) {
                PyErr_NoMemory();
                return -1;
            }
            return 0;
        }
        if (slicelength > 0) {
            std::copy(incoming.begin(), incoming.end(), self->data.begin() + start);
        }
        return 0;
    }
    PyErr_SetString(PyExc_TypeError, "indices must be integers or slices");
    return -1;
}

template <typename T>
int array_getbuffer(PyObject* obj, Py_buffer* view, int flags) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    const Py_ssize_t n = static_cast<Py_ssize_t>(self->data.size());
    const Py_ssize_t itemsize = static_cast<Py_ssize_t>(sizeof(T));
    if (PyBuffer_FillInfo(
            view,
            obj,
            n > 0 ? static_cast<void*>(self->data.data()) : static_cast<void*>(self),
            n * itemsize,
            0,
            flags
        ) < 0) {
        return -1;
    }
    view->itemsize = itemsize;
    if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
        view->format = const_cast<char*>(Traits<T>::kFormat);
    }
    if ((flags & PyBUF_ND) == PyBUF_ND) {
        view->ndim = 1;
        auto* shape_arr = new (std::nothrow) Py_ssize_t[2]{n, itemsize};
        if (shape_arr == nullptr) {
            Py_CLEAR(view->obj);
            PyErr_NoMemory();
            return -1;
        }
        view->internal = shape_arr;
        view->shape = &shape_arr[0];
        if ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) {
            view->strides = &shape_arr[1];
        }
    }
    self->export_count += 1;
    return 0;
}

template <typename T>
void array_releasebuffer(PyObject* obj, Py_buffer* view) noexcept {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if (view->internal != nullptr) {
        delete[] static_cast<Py_ssize_t*>(view->internal);
        view->internal = nullptr;
    }
    if (self->export_count > 0) {
        self->export_count -= 1;
    }
}

template <typename T>
PyObject* array_iter(PyObject* obj) {
    return make_iter<T>(obj, false);
}

template <typename T>
PyObject* slice_richcompare(PyObject* a, PyObject* b, int op) {
    if (op != Py_EQ && op != Py_NE) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    T* pa = nullptr;
    Py_ssize_t na = 0;
    T* pb = nullptr;
    Py_ssize_t nb = 0;
    if (!extract_slice<T>(a, pa, na) || !extract_slice<T>(b, pb, nb)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    bool eq = (na == nb);
    if (eq) {
        for (Py_ssize_t i = 0; i < na; ++i) {
            if (!(pa[i] == pb[i])) {
                eq = false;
                break;
            }
        }
    }
    const bool res = (op == Py_EQ) ? eq : !eq;
    if (res) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

template <typename T>
PyObject* slice_repr_impl(const char* kind_name, const T* data, Py_ssize_t n) {
    std::string out(kind_name);
    out.push_back('(');
    out.push_back('[');
    const Py_ssize_t limit = std::min<Py_ssize_t>(n, 16);
    for (Py_ssize_t i = 0; i < limit; ++i) {
        if (i > 0) out += ", ";
        if constexpr (std::is_same_v<T, double>) {
            PyObject* p = PyFloat_FromDouble(data[i]);
            if (p == nullptr) {
                return nullptr;
            }
            PyObject* r = PyObject_Repr(p);
            Py_DECREF(p);
            if (r == nullptr) {
                return nullptr;
            }
            const char* cs = PyUnicode_AsUTF8(r);
            if (cs == nullptr) {
                Py_DECREF(r);
                return nullptr;
            }
            out += cs;
            Py_DECREF(r);
        } else {
            out += std::to_string(data[i]);
        }
    }
    if (n > limit) {
        out += ", ...";
    }
    out += "])";
    return PyUnicode_FromStringAndSize(out.data(), static_cast<Py_ssize_t>(out.size()));
}

template <typename T>
PyObject* array_repr(PyObject* obj) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    return slice_repr_impl<T>(Traits<T>::kName, self->data.data(), static_cast<Py_ssize_t>(self->data.size()));
}

template <typename T>
PyObject* array_append(PyObject* obj, PyObject* arg) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    T val{};
    if (!Traits<T>::from_py(arg, val)) {
        return nullptr;
    }
    // Check export_count AFTER argument conversion (re-entrant __index__/__float__ may export self).
    if (!check_not_exported(self->export_count)) {
        return nullptr;
    }
    try {
        self->data.push_back(val);
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return nullptr;
    } catch (const std::length_error&) {
        PyErr_NoMemory();
        return nullptr;
    }
    Py_RETURN_NONE;
}

template <typename T>
PyObject* array_extend(PyObject* obj, PyObject* arg) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    // Stage iterable completely before checking export_count or mutating self->data.
    std::vector<T> staged;
    if (!append_from_iterable<T>(staged, arg)) {
        return nullptr;
    }
    if (!check_not_exported(self->export_count)) {
        return nullptr;
    }
    try {
        self->data.insert(self->data.end(), staged.begin(), staged.end());
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return nullptr;
    } catch (const std::length_error&) {
        PyErr_NoMemory();
        return nullptr;
    }
    Py_RETURN_NONE;
}

template <typename T>
PyObject* array_pop(PyObject* obj, PyObject* const* args, Py_ssize_t nargs) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if (nargs > 1) {
        PyErr_SetString(PyExc_TypeError, "pop() takes at most 1 argument");
        return nullptr;
    }
    Py_ssize_t raw_idx = -1;
    if (nargs == 1) {
        raw_idx = PyNumber_AsSsize_t(args[0], PyExc_IndexError);
        if (raw_idx == -1 && PyErr_Occurred()) {
            return nullptr;
        }
    }
    // Check export_count and live size AFTER PyNumber_AsSsize_t (re-entrant __index__ may mutate/export self).
    if (!check_not_exported(self->export_count)) {
        return nullptr;
    }
    const Py_ssize_t n = static_cast<Py_ssize_t>(self->data.size());
    if (n == 0) {
        PyErr_SetString(PyExc_IndexError, "pop from empty array");
        return nullptr;
    }
    Py_ssize_t idx = (nargs == 1) ? raw_idx : (n - 1);
    if (!normalize_index(idx, n)) {
        return nullptr;
    }
    const T val = self->data[static_cast<std::size_t>(idx)];
    self->data.erase(self->data.begin() + idx);
    return Traits<T>::to_py(val);
}

template <typename T>
PyObject* array_clear(PyObject* obj, PyObject*) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if (!check_not_exported(self->export_count)) {
        return nullptr;
    }
    self->data.clear();
    Py_RETURN_NONE;
}

template <typename T>
PyObject* array_resize(PyObject* obj, PyObject* const* args, Py_ssize_t nargs) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if (nargs < 1 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "resize() expects 1 or 2 arguments");
        return nullptr;
    }
    Py_ssize_t new_n = PyNumber_AsSsize_t(args[0], PyExc_OverflowError);
    if (new_n == -1 && PyErr_Occurred()) {
        return nullptr;
    }
    if (new_n < 0) {
        PyErr_SetString(PyExc_ValueError, "resize length must be non-negative");
        return nullptr;
    }
    T fill_val = Traits<T>::zero();
    if (nargs == 2 && !Traits<T>::from_py(args[1], fill_val)) {
        return nullptr;
    }
    // Check export_count AFTER all Python conversions (re-entrant callbacks may export self).
    if (!check_not_exported(self->export_count)) {
        return nullptr;
    }
    try {
        self->data.resize(static_cast<std::size_t>(new_n), fill_val);
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return nullptr;
    } catch (const std::length_error&) {
        PyErr_NoMemory();
        return nullptr;
    }
    Py_RETURN_NONE;
}

template <typename T>
PyObject* array_copy(PyObject* obj, PyObject*) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    try {
        std::vector<T> copy = self->data;
        return reinterpret_cast<PyObject*>(alloc_array_from_vec<T>(std::move(copy)));
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return nullptr;
    }
}

template <typename T>
PyObject* array_fill(PyObject* obj, PyObject* arg) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    T val{};
    if (!Traits<T>::from_py(arg, val)) {
        return nullptr;
    }
    std::fill(self->data.begin(), self->data.end(), val);
    Py_RETURN_NONE;
}

template <typename T>
PyObject* array_sort(PyObject* obj, PyObject*) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    if constexpr (std::is_same_v<T, std::int64_t>) {
        sp::std_k::sort_i64(self->data);
    } else if constexpr (std::is_same_v<T, double>) {
        sp::std_k::sort_f64(self->data);
    } else {
        std::sort(self->data.begin(), self->data.end());
    }
    Py_RETURN_NONE;
}

template <typename T>
PyObject* slice_to_list(const T* ptr, Py_ssize_t n) {
    PyObject* out = PyList_New(n);
    if (out == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* item = Traits<T>::to_py(ptr[i]);
        if (item == nullptr) {
            Py_DECREF(out);
            return nullptr;
        }
        PyList_SET_ITEM(out, i, item);
    }
    return out;
}

template <typename T>
PyObject* array_to_list(PyObject* obj, PyObject*) {
    auto* self = reinterpret_cast<TypedArrayObj<T>*>(obj);
    return slice_to_list<T>(self->data.data(), static_cast<Py_ssize_t>(self->data.size()));
}

PyObject* byte_buffer_to_bytes(PyObject* obj, PyObject*) {
    auto* self = reinterpret_cast<ByteBufferObj*>(obj);
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(self->data.data()),
        static_cast<Py_ssize_t>(self->data.size())
    );
}

// ------------------------------------------------------------------ TypedView Methods & Protocols

template <typename T>
void view_dealloc(PyObject* obj) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    if (v->owner != nullptr) {
        if (v->owner->export_count > 0) {
            v->owner->export_count -= 1;
        }
        Py_DECREF(v->owner);
        v->owner = nullptr;
    }
    Py_TYPE(obj)->tp_free(obj);
}

template <typename T>
Py_ssize_t view_len(PyObject* obj) noexcept {
    return reinterpret_cast<TypedViewObj<T>*>(obj)->length;
}

template <typename T>
PyObject* view_sq_item(PyObject* obj, Py_ssize_t idx) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    if (idx < 0 || idx >= v->length) {
        PyErr_SetString(PyExc_IndexError, "index out of range");
        return nullptr;
    }
    return Traits<T>::to_py(v->owner->data[static_cast<std::size_t>(v->offset + idx)]);
}

template <typename T>
PyObject* view_mp_subscript(PyObject* obj, PyObject* key) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    if (PyIndex_Check(key)) {
        Py_ssize_t idx = PyNumber_AsSsize_t(key, PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) {
            return nullptr;
        }
        if (!normalize_index(idx, v->length)) {
            return nullptr;
        }
        return Traits<T>::to_py(v->owner->data[static_cast<std::size_t>(v->offset + idx)]);
    }
    if (PySlice_Check(key)) {
        Py_ssize_t start = 0, stop = 0, step = 0, slicelength = 0;
        if (PySlice_Unpack(key, &start, &stop, &step) < 0) {
            return nullptr;
        }
        slicelength = PySlice_AdjustIndices(v->length, &start, &stop, step);
        std::vector<T> out;
        try {
            out.reserve(static_cast<std::size_t>(slicelength));
        } catch (const std::bad_alloc&) {
            PyErr_NoMemory();
            return nullptr;
        }
        const T* base = v->owner->data.data() + v->offset;
        for (Py_ssize_t cur = start, i = 0; i < slicelength; ++i, cur += step) {
            out.push_back(base[cur]);
        }
        return reinterpret_cast<PyObject*>(alloc_array_from_vec<T>(std::move(out)));
    }
    PyErr_SetString(PyExc_TypeError, "indices must be integers or slices");
    return nullptr;
}

template <typename T>
int view_mp_ass_subscript(PyObject* obj, PyObject* key, PyObject* value) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    if (value == nullptr) {
        PyErr_SetString(PyExc_TypeError, "cannot delete items from a view");
        return -1;
    }
    if (PyIndex_Check(key)) {
        Py_ssize_t idx = PyNumber_AsSsize_t(key, PyExc_IndexError);
        if (idx == -1 && PyErr_Occurred()) {
            return -1;
        }
        if (!normalize_index(idx, v->length)) {
            return -1;
        }
        T val{};
        if (!Traits<T>::from_py(value, val)) {
            return -1;
        }
        v->owner->data[static_cast<std::size_t>(v->offset + idx)] = val;
        return 0;
    }
    PyErr_SetString(PyExc_TypeError, "view item assignment requires integer index");
    return -1;
}

template <typename T>
int view_getbuffer(PyObject* obj, Py_buffer* view, int flags) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    const Py_ssize_t itemsize = static_cast<Py_ssize_t>(sizeof(T));
    void* ptr = v->length > 0
        ? static_cast<void*>(v->owner->data.data() + v->offset)
        : static_cast<void*>(v);
    if (PyBuffer_FillInfo(view, obj, ptr, v->length * itemsize, 0, flags) < 0) {
        return -1;
    }
    view->itemsize = itemsize;
    if ((flags & PyBUF_FORMAT) == PyBUF_FORMAT) {
        view->format = const_cast<char*>(Traits<T>::kFormat);
    }
    if ((flags & PyBUF_ND) == PyBUF_ND) {
        view->ndim = 1;
        auto* shape_arr = new (std::nothrow) Py_ssize_t[2]{v->length, itemsize};
        if (shape_arr == nullptr) {
            Py_CLEAR(view->obj);
            PyErr_NoMemory();
            return -1;
        }
        view->internal = shape_arr;
        view->shape = &shape_arr[0];
        if ((flags & PyBUF_STRIDES) == PyBUF_STRIDES) {
            view->strides = &shape_arr[1];
        }
    }
    v->owner->export_count += 1;
    return 0;
}

template <typename T>
void view_releasebuffer(PyObject* obj, Py_buffer* view) noexcept {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    if (view->internal != nullptr) {
        delete[] static_cast<Py_ssize_t*>(view->internal);
        view->internal = nullptr;
    }
    if (v->owner != nullptr && v->owner->export_count > 0) {
        v->owner->export_count -= 1;
    }
}

template <typename T>
PyObject* view_iter(PyObject* obj) {
    return make_iter<T>(obj, true);
}

template <typename T>
PyObject* view_repr(PyObject* obj) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    return slice_repr_impl<T>(Traits<T>::kViewName, v->owner->data.data() + v->offset, v->length);
}

template <typename T>
PyObject* view_to_list(PyObject* obj, PyObject*) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    return slice_to_list<T>(v->owner->data.data() + v->offset, v->length);
}

template <typename T>
PyObject* view_fill(PyObject* obj, PyObject* arg) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    T val{};
    if (!Traits<T>::from_py(arg, val)) {
        return nullptr;
    }
    std::fill_n(v->owner->data.data() + v->offset, static_cast<std::size_t>(v->length), val);
    Py_RETURN_NONE;
}

template <typename T>
PyObject* view_sort(PyObject* obj, PyObject*) {
    auto* v = reinterpret_cast<TypedViewObj<T>*>(obj);
    T* ptr = v->owner->data.data() + v->offset;
    const auto n = static_cast<std::size_t>(v->length);
    if constexpr (std::is_same_v<T, std::int64_t>) {
        sp::std_k::sort_i64(std::span{ptr, n});
    } else if constexpr (std::is_same_v<T, double>) {
        sp::std_k::sort_f64(std::span{ptr, n});
    } else {
        std::sort(ptr, ptr + n);
    }
    Py_RETURN_NONE;
}

PyObject* byte_view_to_bytes(PyObject* obj, PyObject*) {
    auto* v = reinterpret_cast<ByteViewObj*>(obj);
    return PyBytes_FromStringAndSize(
        reinterpret_cast<const char*>(v->owner->data.data() + v->offset),
        v->length
    );
}

// ------------------------------------------------------------------ FastRng Python Object

struct FastRngObj {
    PyObject_HEAD
    sp::std_k::FastRng rng;
};

PyObject* fastrng_new(PyTypeObject* tp, PyObject* args, PyObject* kwargs) {
    static const char* kKwlist[] = {"seed", nullptr};
    PyObject* seed_obj = nullptr;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|O:FastRng", const_cast<char**>(kKwlist), &seed_obj)) {
        return nullptr;
    }
    std::uint64_t seed = 0ULL;
    if (seed_obj != nullptr && !py_to_u64_masked(seed_obj, seed)) {
        return nullptr;
    }
    auto* self = reinterpret_cast<FastRngObj*>(tp->tp_alloc(tp, 0));
    if (self == nullptr) {
        return nullptr;
    }
    self->rng.reseed(seed);
    return reinterpret_cast<PyObject*>(self);
}

PyObject* fastrng_reseed(PyObject* obj, PyObject* arg) {
    std::uint64_t seed = 0ULL;
    if (!py_to_u64_masked(arg, seed)) {
        return nullptr;
    }
    reinterpret_cast<FastRngObj*>(obj)->rng.reseed(seed);
    Py_RETURN_NONE;
}

PyObject* fastrng_next_u64(PyObject* obj, PyObject*) {
    const std::uint64_t v = reinterpret_cast<FastRngObj*>(obj)->rng.next_u64();
    return PyLong_FromUnsignedLongLong(v);
}

PyObject* fastrng_next_f64(PyObject* obj, PyObject*) {
    const double v = reinterpret_cast<FastRngObj*>(obj)->rng.next_f64();
    return PyFloat_FromDouble(v);
}

PyObject* fastrng_randint(PyObject* obj, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "randint(lo, hi) expects exactly 2 arguments");
        return nullptr;
    }
    std::int64_t lo = 0, hi = 0;
    if (!py_to_i64(args[0], lo) || !py_to_i64(args[1], hi)) {
        return nullptr;
    }
    try {
        const std::int64_t v = reinterpret_cast<FastRngObj*>(obj)->rng.randint(lo, hi);
        return PyLong_FromLongLong(v);
    } catch (const std::invalid_argument& exc) {
        PyErr_SetString(PyExc_ValueError, exc.what());
        return nullptr;
    }
}

PyMethodDef fastrng_methods[] = {
    {"reseed", fastrng_reseed, METH_O, "Reseed xoshiro256** generator."},
    {"next_u64", fastrng_next_u64, METH_NOARGS, "Return next unsigned 64-bit integer."},
    {"next_f64", fastrng_next_f64, METH_NOARGS, "Return next float in [0.0, 1.0)."},
    {"randint", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fastrng_randint)), METH_FASTCALL, "Return random int in [lo, hi]."},
    {nullptr, nullptr, 0, nullptr},
};

// ------------------------------------------------------------------ Type Tables

#define DEFINE_ARRAY_TABLES(PREFIX, T, EXTRA_METHODS, EXTRA_VIEW_METHODS)                                     \
    PySequenceMethods PREFIX##_as_seq = {                                                                     \
        array_len<T>, nullptr, nullptr, array_sq_item<T>,                                                     \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr                                                  \
    };                                                                                                        \
    PyMappingMethods PREFIX##_as_map = {                                                                      \
        array_len<T>, array_mp_subscript<T>, array_mp_ass_subscript<T>                                        \
    };                                                                                                        \
    PyBufferProcs PREFIX##_as_buf = {                                                                         \
        array_getbuffer<T>, array_releasebuffer<T>                                                            \
    };                                                                                                        \
    PyMethodDef PREFIX##_methods[] = {                                                                        \
        {"append", array_append<T>, METH_O, "Append one element."},                                           \
        {"extend", array_extend<T>, METH_O, "Extend from iterable."},                                         \
        {"pop", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(array_pop<T>)), METH_FASTCALL, "Pop item."}, \
        {"clear", array_clear<T>, METH_NOARGS, "Clear all elements."},                                        \
        {"resize", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(array_resize<T>)), METH_FASTCALL, "Resize."}, \
        {"copy", array_copy<T>, METH_NOARGS, "Return a shallow copy."},                                       \
        {"fill", array_fill<T>, METH_O, "Fill in-place."},                                                    \
        {"sort", array_sort<T>, METH_NOARGS, "Sort in-place."},                                               \
        {"to_list", array_to_list<T>, METH_NOARGS, "Convert to Python list."},                                \
        EXTRA_METHODS                                                                                         \
        {nullptr, nullptr, 0, nullptr},                                                                       \
    };                                                                                                        \
    PySequenceMethods PREFIX##_view_as_seq = {                                                                \
        view_len<T>, nullptr, nullptr, view_sq_item<T>,                                                       \
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr                                                  \
    };                                                                                                        \
    PyMappingMethods PREFIX##_view_as_map = {                                                                 \
        view_len<T>, view_mp_subscript<T>, view_mp_ass_subscript<T>                                           \
    };                                                                                                        \
    PyBufferProcs PREFIX##_view_as_buf = {                                                                    \
        view_getbuffer<T>, view_releasebuffer<T>                                                              \
    };                                                                                                        \
    PyMethodDef PREFIX##_view_methods[] = {                                                                   \
        {"fill", view_fill<T>, METH_O, "Fill view slice in-place."},                                          \
        {"sort", view_sort<T>, METH_NOARGS, "Sort view slice in-place."},                                     \
        {"to_list", view_to_list<T>, METH_NOARGS, "Convert view to Python list."},                            \
        EXTRA_VIEW_METHODS                                                                                    \
        {nullptr, nullptr, 0, nullptr},                                                                       \
    };

#define NO_EXTRA_METHODS
#define BYTE_EXTRA_METHODS {"to_bytes", byte_buffer_to_bytes, METH_NOARGS, "Convert to bytes."},
#define BYTE_VIEW_EXTRA_METHODS {"to_bytes", byte_view_to_bytes, METH_NOARGS, "Convert view to bytes."},

DEFINE_ARRAY_TABLES(int_arr, std::int64_t, NO_EXTRA_METHODS, NO_EXTRA_METHODS)
DEFINE_ARRAY_TABLES(flt_arr, double, NO_EXTRA_METHODS, NO_EXTRA_METHODS)
DEFINE_ARRAY_TABLES(byt_arr, std::uint8_t, BYTE_EXTRA_METHODS, BYTE_VIEW_EXTRA_METHODS)

PyTypeObject IntArrayType{};
PyTypeObject FloatArrayType{};
PyTypeObject ByteBufferType{};
PyTypeObject IntViewType{};
PyTypeObject FloatViewType{};
PyTypeObject ByteViewType{};
PyTypeObject IntIterType{};
PyTypeObject FloatIterType{};
PyTypeObject ByteIterType{};
PyTypeObject FastRngType{};

void init_type_objects() noexcept {
    auto init_base = [](PyTypeObject& tp, const char* name, Py_ssize_t size) {
        tp = PyTypeObject{};
        Py_SET_REFCNT(&tp, 1);
        tp.tp_name = name;
        tp.tp_basicsize = size;
        tp.tp_flags = Py_TPFLAGS_DEFAULT;
    };

    init_base(IntArrayType, "spacelang._spacelang_std.IntArray", sizeof(IntArrayObj));
    IntArrayType.tp_dealloc = array_dealloc<std::int64_t>;
    IntArrayType.tp_repr = array_repr<std::int64_t>;
    IntArrayType.tp_as_sequence = &int_arr_as_seq;
    IntArrayType.tp_as_mapping = &int_arr_as_map;
    IntArrayType.tp_as_buffer = &int_arr_as_buf;
    IntArrayType.tp_richcompare = slice_richcompare<std::int64_t>;
    IntArrayType.tp_iter = array_iter<std::int64_t>;
    IntArrayType.tp_methods = int_arr_methods;
    IntArrayType.tp_new = array_new<std::int64_t>;

    init_base(FloatArrayType, "spacelang._spacelang_std.FloatArray", sizeof(FloatArrayObj));
    FloatArrayType.tp_dealloc = array_dealloc<double>;
    FloatArrayType.tp_repr = array_repr<double>;
    FloatArrayType.tp_as_sequence = &flt_arr_as_seq;
    FloatArrayType.tp_as_mapping = &flt_arr_as_map;
    FloatArrayType.tp_as_buffer = &flt_arr_as_buf;
    FloatArrayType.tp_richcompare = slice_richcompare<double>;
    FloatArrayType.tp_iter = array_iter<double>;
    FloatArrayType.tp_methods = flt_arr_methods;
    FloatArrayType.tp_new = array_new<double>;

    init_base(ByteBufferType, "spacelang._spacelang_std.ByteBuffer", sizeof(ByteBufferObj));
    ByteBufferType.tp_dealloc = array_dealloc<std::uint8_t>;
    ByteBufferType.tp_repr = array_repr<std::uint8_t>;
    ByteBufferType.tp_as_sequence = &byt_arr_as_seq;
    ByteBufferType.tp_as_mapping = &byt_arr_as_map;
    ByteBufferType.tp_as_buffer = &byt_arr_as_buf;
    ByteBufferType.tp_richcompare = slice_richcompare<std::uint8_t>;
    ByteBufferType.tp_iter = array_iter<std::uint8_t>;
    ByteBufferType.tp_methods = byt_arr_methods;
    ByteBufferType.tp_new = array_new<std::uint8_t>;

    init_base(IntViewType, "spacelang._spacelang_std.IntView", sizeof(IntViewObj));
    IntViewType.tp_dealloc = view_dealloc<std::int64_t>;
    IntViewType.tp_repr = view_repr<std::int64_t>;
    IntViewType.tp_as_sequence = &int_arr_view_as_seq;
    IntViewType.tp_as_mapping = &int_arr_view_as_map;
    IntViewType.tp_as_buffer = &int_arr_view_as_buf;
    IntViewType.tp_richcompare = slice_richcompare<std::int64_t>;
    IntViewType.tp_iter = view_iter<std::int64_t>;
    IntViewType.tp_methods = int_arr_view_methods;

    init_base(FloatViewType, "spacelang._spacelang_std.FloatView", sizeof(FloatViewObj));
    FloatViewType.tp_dealloc = view_dealloc<double>;
    FloatViewType.tp_repr = view_repr<double>;
    FloatViewType.tp_as_sequence = &flt_arr_view_as_seq;
    FloatViewType.tp_as_mapping = &flt_arr_view_as_map;
    FloatViewType.tp_as_buffer = &flt_arr_view_as_buf;
    FloatViewType.tp_richcompare = slice_richcompare<double>;
    FloatViewType.tp_iter = view_iter<double>;
    FloatViewType.tp_methods = flt_arr_view_methods;

    init_base(ByteViewType, "spacelang._spacelang_std.ByteView", sizeof(ByteViewObj));
    ByteViewType.tp_dealloc = view_dealloc<std::uint8_t>;
    ByteViewType.tp_repr = view_repr<std::uint8_t>;
    ByteViewType.tp_as_sequence = &byt_arr_view_as_seq;
    ByteViewType.tp_as_mapping = &byt_arr_view_as_map;
    ByteViewType.tp_as_buffer = &byt_arr_view_as_buf;
    ByteViewType.tp_richcompare = slice_richcompare<std::uint8_t>;
    ByteViewType.tp_iter = view_iter<std::uint8_t>;
    ByteViewType.tp_methods = byt_arr_view_methods;

    init_base(IntIterType, "spacelang._spacelang_std._IntIter", sizeof(IntIterObj));
    IntIterType.tp_dealloc = iter_dealloc<std::int64_t>;
    IntIterType.tp_iter = PyObject_SelfIter;
    IntIterType.tp_iternext = iter_next<std::int64_t>;

    init_base(FloatIterType, "spacelang._spacelang_std._FloatIter", sizeof(FloatIterObj));
    FloatIterType.tp_dealloc = iter_dealloc<double>;
    FloatIterType.tp_iter = PyObject_SelfIter;
    FloatIterType.tp_iternext = iter_next<double>;

    init_base(ByteIterType, "spacelang._spacelang_std._ByteIter", sizeof(ByteIterObj));
    ByteIterType.tp_dealloc = iter_dealloc<std::uint8_t>;
    ByteIterType.tp_iter = PyObject_SelfIter;
    ByteIterType.tp_iternext = iter_next<std::uint8_t>;

    init_base(FastRngType, "spacelang._spacelang_std.FastRng", sizeof(FastRngObj));
    FastRngType.tp_methods = fastrng_methods;
    FastRngType.tp_new = fastrng_new;
}

// ------------------------------------------------------------------ PyCapsule C-API Export

int capi_int_data(PyObject* obj, std::int64_t** out_ptr, Py_ssize_t* out_len) {
    if (obj == nullptr || out_ptr == nullptr || out_len == nullptr) {
        return 0;
    }
    std::int64_t* p = nullptr;
    Py_ssize_t n = 0;
    if (!extract_slice<std::int64_t>(obj, p, n)) {
        return 0;
    }
    *out_ptr = p;
    *out_len = n;
    return 1;
}

int capi_float_data(PyObject* obj, double** out_ptr, Py_ssize_t* out_len) {
    if (obj == nullptr || out_ptr == nullptr || out_len == nullptr) {
        return 0;
    }
    double* p = nullptr;
    Py_ssize_t n = 0;
    if (!extract_slice<double>(obj, p, n)) {
        return 0;
    }
    *out_ptr = p;
    *out_len = n;
    return 1;
}

int capi_byte_data(PyObject* obj, std::uint8_t** out_ptr, Py_ssize_t* out_len) {
    if (obj == nullptr || out_ptr == nullptr || out_len == nullptr) {
        return 0;
    }
    std::uint8_t* p = nullptr;
    Py_ssize_t n = 0;
    if (!extract_slice<std::uint8_t>(obj, p, n)) {
        return 0;
    }
    *out_ptr = p;
    *out_len = n;
    return 1;
}

Py_ssize_t capi_export_count(PyObject* obj) {
    if (obj == nullptr) return -1;
    PyTypeObject* tp = Py_TYPE(obj);
    if (tp == &IntArrayType) return reinterpret_cast<IntArrayObj*>(obj)->export_count;
    if (tp == &FloatArrayType) return reinterpret_cast<FloatArrayObj*>(obj)->export_count;
    if (tp == &ByteBufferType) return reinterpret_cast<ByteBufferObj*>(obj)->export_count;
    if (tp == &IntViewType) {
        auto* owner = reinterpret_cast<IntViewObj*>(obj)->owner;
        return owner ? owner->export_count : -1;
    }
    if (tp == &FloatViewType) {
        auto* owner = reinterpret_cast<FloatViewObj*>(obj)->owner;
        return owner ? owner->export_count : -1;
    }
    if (tp == &ByteViewType) {
        auto* owner = reinterpret_cast<ByteViewObj*>(obj)->owner;
        return owner ? owner->export_count : -1;
    }
    return -1;
}

int capi_acquire_export(PyObject* obj) {
    if (obj == nullptr) return 0;
    PyTypeObject* tp = Py_TYPE(obj);
    if (tp == &IntArrayType) { reinterpret_cast<IntArrayObj*>(obj)->export_count += 1; return 1; }
    if (tp == &FloatArrayType) { reinterpret_cast<FloatArrayObj*>(obj)->export_count += 1; return 1; }
    if (tp == &ByteBufferType) { reinterpret_cast<ByteBufferObj*>(obj)->export_count += 1; return 1; }
    if (tp == &IntViewType) {
        auto* owner = reinterpret_cast<IntViewObj*>(obj)->owner;
        if (owner == nullptr) return 0;
        owner->export_count += 1;
        return 1;
    }
    if (tp == &FloatViewType) {
        auto* owner = reinterpret_cast<FloatViewObj*>(obj)->owner;
        if (owner == nullptr) return 0;
        owner->export_count += 1;
        return 1;
    }
    if (tp == &ByteViewType) {
        auto* owner = reinterpret_cast<ByteViewObj*>(obj)->owner;
        if (owner == nullptr) return 0;
        owner->export_count += 1;
        return 1;
    }
    return 0;
}

void capi_release_export(PyObject* obj) {
    if (obj == nullptr) return;
    PyTypeObject* tp = Py_TYPE(obj);
    if (tp == &IntArrayType) {
        auto& ec = reinterpret_cast<IntArrayObj*>(obj)->export_count;
        if (ec > 0) ec -= 1;
        return;
    }
    if (tp == &FloatArrayType) {
        auto& ec = reinterpret_cast<FloatArrayObj*>(obj)->export_count;
        if (ec > 0) ec -= 1;
        return;
    }
    if (tp == &ByteBufferType) {
        auto& ec = reinterpret_cast<ByteBufferObj*>(obj)->export_count;
        if (ec > 0) ec -= 1;
        return;
    }
    if (tp == &IntViewType) {
        auto* owner = reinterpret_cast<IntViewObj*>(obj)->owner;
        if (owner != nullptr && owner->export_count > 0) owner->export_count -= 1;
        return;
    }
    if (tp == &FloatViewType) {
        auto* owner = reinterpret_cast<FloatViewObj*>(obj)->owner;
        if (owner != nullptr && owner->export_count > 0) owner->export_count -= 1;
        return;
    }
    if (tp == &ByteViewType) {
        auto* owner = reinterpret_cast<ByteViewObj*>(obj)->owner;
        if (owner != nullptr && owner->export_count > 0) owner->export_count -= 1;
        return;
    }
}

SpStdCAPI g_std_capi = {
    SPACELANG_STD_CAPI_VERSION,
    sizeof(SpStdCAPI),
    &IntArrayType,
    &FloatArrayType,
    &ByteBufferType,
    &IntViewType,
    &FloatViewType,
    &ByteViewType,
    &capi_int_data,
    &capi_float_data,
    &capi_byte_data,
    &capi_export_count,
    &capi_acquire_export,
    &capi_release_export,
};

// ------------------------------------------------------------------ Module-Level Functions

inline bool parse_view_bounds(
    PyObject* start_obj,
    PyObject* stop_obj,
    bool& has_start,
    Py_ssize_t& raw_start,
    bool& has_stop,
    Py_ssize_t& raw_stop
) {
    has_start = false;
    raw_start = 0;
    has_stop = false;
    raw_stop = 0;
    if (start_obj != nullptr && start_obj != Py_None) {
        // nullptr clamps out-of-range integers to PY_SSIZE_T_MIN/MAX, matching Python slice clamping.
        raw_start = PyNumber_AsSsize_t(start_obj, nullptr);
        if (raw_start == -1 && PyErr_Occurred()) return false;
        has_start = true;
    }
    if (stop_obj != nullptr && stop_obj != Py_None) {
        raw_stop = PyNumber_AsSsize_t(stop_obj, nullptr);
        if (raw_stop == -1 && PyErr_Occurred()) return false;
        has_stop = true;
    }
    return true;
}

template <typename T>
PyObject* make_clamped_view_from_parsed(
    TypedArrayObj<T>* owner,
    Py_ssize_t base_off,
    Py_ssize_t base_len,
    bool has_start,
    Py_ssize_t raw_start,
    bool has_stop,
    Py_ssize_t raw_stop
) {
    Py_ssize_t start = has_start ? raw_start : 0;
    Py_ssize_t stop = has_stop ? raw_stop : base_len;
    if (start < 0) {
        start = (start < -base_len) ? 0 : (start + base_len);
    }
    if (stop < 0) {
        stop = (stop < -base_len) ? 0 : (stop + base_len);
    }
    if (start > base_len) start = base_len;
    if (stop < start) stop = start;
    if (stop > base_len) stop = base_len;
    return reinterpret_cast<PyObject*>(alloc_view<T>(owner, base_off + start, stop - start));
}

PyObject* fn_view(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs < 1 || nargs > 3) {
        PyErr_SetString(PyExc_TypeError, "view(arr, start=0, stop=None) expects 1 to 3 arguments");
        return nullptr;
    }
    PyObject* src = args[0];
    PyTypeObject* tp = Py_TYPE(src);
    if (tp != &IntArrayType && tp != &FloatArrayType && tp != &ByteBufferType
        && tp != &IntViewType && tp != &FloatViewType && tp != &ByteViewType) {
        PyErr_SetString(PyExc_TypeError, "view() expects IntArray, FloatArray, ByteBuffer, or view");
        return nullptr;
    }
    PyObject* start_obj = nargs >= 2 ? args[1] : nullptr;
    PyObject* stop_obj = nargs >= 3 ? args[2] : nullptr;
    bool has_start = false, has_stop = false;
    Py_ssize_t raw_start = 0, raw_stop = 0;
    // Parse start/stop BEFORE reading live container length (re-entrant __index__ may shrink src).
    if (!parse_view_bounds(start_obj, stop_obj, has_start, raw_start, has_stop, raw_stop)) {
        return nullptr;
    }
    if (tp == &IntArrayType) {
        auto* a = reinterpret_cast<IntArrayObj*>(src);
        return make_clamped_view_from_parsed<std::int64_t>(
            a, 0, static_cast<Py_ssize_t>(a->data.size()), has_start, raw_start, has_stop, raw_stop
        );
    }
    if (tp == &FloatArrayType) {
        auto* a = reinterpret_cast<FloatArrayObj*>(src);
        return make_clamped_view_from_parsed<double>(
            a, 0, static_cast<Py_ssize_t>(a->data.size()), has_start, raw_start, has_stop, raw_stop
        );
    }
    if (tp == &ByteBufferType) {
        auto* a = reinterpret_cast<ByteBufferObj*>(src);
        return make_clamped_view_from_parsed<std::uint8_t>(
            a, 0, static_cast<Py_ssize_t>(a->data.size()), has_start, raw_start, has_stop, raw_stop
        );
    }
    if (tp == &IntViewType) {
        auto* v = reinterpret_cast<IntViewObj*>(src);
        return make_clamped_view_from_parsed<std::int64_t>(
            v->owner, v->offset, v->length, has_start, raw_start, has_stop, raw_stop
        );
    }
    if (tp == &FloatViewType) {
        auto* v = reinterpret_cast<FloatViewObj*>(src);
        return make_clamped_view_from_parsed<double>(
            v->owner, v->offset, v->length, has_start, raw_start, has_stop, raw_stop
        );
    }
    auto* v = reinterpret_cast<ByteViewObj*>(src);
    return make_clamped_view_from_parsed<std::uint8_t>(
        v->owner, v->offset, v->length, has_start, raw_start, has_stop, raw_stop
    );
}

PyObject* fn_sum(PyObject*, PyObject* arg) {
    std::int64_t* pi = nullptr;
    double* pf = nullptr;
    std::uint8_t* pb = nullptr;
    Py_ssize_t n = 0;
    if (extract_slice<std::int64_t>(arg, pi, n)) {
        std::int64_t total = 0;
        if (sp::std_k::sum_i64_checked(std::span<const std::int64_t>{pi, static_cast<std::size_t>(n)}, total)) {
            return PyLong_FromLongLong(total);
        }
        // Promote cleanly to arbitrary-precision Python int on int64 overflow.
        PyObject* acc = PyLong_FromLong(0);
        if (acc == nullptr) return nullptr;
        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* item = PyLong_FromLongLong(pi[i]);
            PyObject* next = item ? PyNumber_Add(acc, item) : nullptr;
            Py_XDECREF(item);
            Py_DECREF(acc);
            if (next == nullptr) return nullptr;
            acc = next;
        }
        return acc;
    }
    if (extract_slice<double>(arg, pf, n)) {
        return PyFloat_FromDouble(sp::std_k::sum_f64(std::span<const double>{pf, static_cast<std::size_t>(n)}));
    }
    if (extract_slice<std::uint8_t>(arg, pb, n)) {
        std::uint64_t total = 0;
        for (Py_ssize_t i = 0; i < n; ++i) total += pb[i];
        return PyLong_FromUnsignedLongLong(total);
    }
    PyErr_SetString(PyExc_TypeError, "sum() expects IntArray, FloatArray, ByteBuffer, or view");
    return nullptr;
}

PyObject* fn_dot(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "dot(a, b) expects exactly 2 arguments");
        return nullptr;
    }
    std::int64_t* ai = nullptr; std::int64_t* bi = nullptr;
    double* af = nullptr; double* bf = nullptr;
    Py_ssize_t na = 0, nb = 0;
    if (extract_slice<std::int64_t>(args[0], ai, na) && extract_slice<std::int64_t>(args[1], bi, nb)) {
        if (na != nb) {
            PyErr_SetString(PyExc_ValueError, "dot() arguments must have equal length");
            return nullptr;
        }
        std::int64_t total = 0;
        const auto un = static_cast<std::size_t>(na);
        if (sp::std_k::dot_i64_checked(std::span<const std::int64_t>{ai, un}, std::span<const std::int64_t>{bi, un}, total)) {
            return PyLong_FromLongLong(total);
        }
        PyObject* acc = PyLong_FromLong(0);
        if (acc == nullptr) return nullptr;
        for (Py_ssize_t i = 0; i < na; ++i) {
            PyObject* pa = PyLong_FromLongLong(ai[i]);
            PyObject* pb = PyLong_FromLongLong(bi[i]);
            PyObject* prod = (pa && pb) ? PyNumber_Multiply(pa, pb) : nullptr;
            Py_XDECREF(pa);
            Py_XDECREF(pb);
            PyObject* next = prod ? PyNumber_Add(acc, prod) : nullptr;
            Py_XDECREF(prod);
            Py_DECREF(acc);
            if (next == nullptr) return nullptr;
            acc = next;
        }
        return acc;
    }
    if (extract_slice<double>(args[0], af, na) && extract_slice<double>(args[1], bf, nb)) {
        if (na != nb) {
            PyErr_SetString(PyExc_ValueError, "dot() arguments must have equal length");
            return nullptr;
        }
        const auto un = static_cast<std::size_t>(na);
        return PyFloat_FromDouble(sp::std_k::dot_f64(std::span<const double>{af, un}, std::span<const double>{bf, un}));
    }
    PyErr_SetString(PyExc_TypeError, "dot() expects two IntArray/IntView or two FloatArray/FloatView arguments");
    return nullptr;
}

template <int Mode>
PyObject* fn_extremum(PyObject*, PyObject* arg) {
    // Mode: 0=min, 1=max, 2=argmin, 3=argmax
    std::int64_t* pi = nullptr;
    double* pf = nullptr;
    std::uint8_t* pb = nullptr;
    Py_ssize_t n = 0;
    try {
        if (extract_slice<std::int64_t>(arg, pi, n)) {
            const std::span<const std::int64_t> sp_i{pi, static_cast<std::size_t>(n)};
            if constexpr (Mode == 0) return PyLong_FromLongLong(sp::std_k::min_i64(sp_i));
            if constexpr (Mode == 1) return PyLong_FromLongLong(sp::std_k::max_i64(sp_i));
            if constexpr (Mode == 2) return PyLong_FromLongLong(sp::std_k::argmin_i64(sp_i));
            return PyLong_FromLongLong(sp::std_k::argmax_i64(sp_i));
        }
        if (extract_slice<double>(arg, pf, n)) {
            const std::span<const double> sp_f{pf, static_cast<std::size_t>(n)};
            if constexpr (Mode == 0) return PyFloat_FromDouble(sp::std_k::min_f64(sp_f));
            if constexpr (Mode == 1) return PyFloat_FromDouble(sp::std_k::max_f64(sp_f));
            if constexpr (Mode == 2) return PyLong_FromLongLong(sp::std_k::argmin_f64(sp_f));
            return PyLong_FromLongLong(sp::std_k::argmax_f64(sp_f));
        }
        if (extract_slice<std::uint8_t>(arg, pb, n)) {
            if (n == 0) {
                throw std::invalid_argument("extremum() arg is an empty sequence");
            }
            Py_ssize_t best_idx = 0;
            std::uint8_t best_val = pb[0];
            for (Py_ssize_t i = 1; i < n; ++i) {
                const bool better = (Mode == 0 || Mode == 2) ? (pb[i] < best_val) : (pb[i] > best_val);
                if (better) {
                    best_val = pb[i];
                    best_idx = i;
                }
            }
            if constexpr (Mode == 0 || Mode == 1) return PyLong_FromUnsignedLong(best_val);
            return PyLong_FromSsize_t(best_idx);
        }
    } catch (const std::invalid_argument& exc) {
        PyErr_SetString(PyExc_ValueError, exc.what());
        return nullptr;
    }
    PyErr_SetString(PyExc_TypeError, "expected IntArray, FloatArray, ByteBuffer, or view");
    return nullptr;
}

PyObject* fn_sort(PyObject*, PyObject* arg) {
    std::int64_t* pi = nullptr;
    double* pf = nullptr;
    std::uint8_t* pb = nullptr;
    Py_ssize_t n = 0;
    if (extract_slice<std::int64_t>(arg, pi, n)) {
        sp::std_k::sort_i64(std::span{pi, static_cast<std::size_t>(n)});
        Py_RETURN_NONE;
    }
    if (extract_slice<double>(arg, pf, n)) {
        sp::std_k::sort_f64(std::span{pf, static_cast<std::size_t>(n)});
        Py_RETURN_NONE;
    }
    if (extract_slice<std::uint8_t>(arg, pb, n)) {
        std::sort(pb, pb + n);
        Py_RETURN_NONE;
    }
    PyErr_SetString(PyExc_TypeError, "sort() expects IntArray, FloatArray, ByteBuffer, or view");
    return nullptr;
}

PyObject* fn_lower_bound(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "lower_bound(arr, target) expects 2 arguments");
        return nullptr;
    }
    PyTypeObject* tp = Py_TYPE(args[0]);
    std::int64_t* pi = nullptr;
    double* pf = nullptr;
    std::uint8_t* pb = nullptr;
    Py_ssize_t n = 0;
    // Convert target BEFORE extracting live data pointer/length (re-entrant __index__/__float__ may resize args[0]).
    if (tp == &IntArrayType || tp == &IntViewType) {
        std::int64_t target = 0;
        if (!py_to_i64(args[1], target)) return nullptr;
        extract_slice<std::int64_t>(args[0], pi, n);
        return PyLong_FromLongLong(sp::std_k::lower_bound_i64(std::span<const std::int64_t>{pi, static_cast<std::size_t>(n)}, target));
    }
    if (tp == &FloatArrayType || tp == &FloatViewType) {
        double target = 0.0;
        if (!py_to_f64(args[1], target)) return nullptr;
        extract_slice<double>(args[0], pf, n);
        return PyLong_FromLongLong(sp::std_k::lower_bound_f64(std::span<const double>{pf, static_cast<std::size_t>(n)}, target));
    }
    if (tp == &ByteBufferType || tp == &ByteViewType) {
        std::uint8_t target = 0;
        if (!py_to_u8(args[1], target)) return nullptr;
        extract_slice<std::uint8_t>(args[0], pb, n);
        const auto* it = std::lower_bound(pb, pb + n, target);
        return PyLong_FromSsize_t(it - pb);
    }
    PyErr_SetString(PyExc_TypeError, "lower_bound() expects IntArray, FloatArray, ByteBuffer, or view");
    return nullptr;
}

PyObject* fn_prefix_sum(PyObject*, PyObject* arg) {
    std::int64_t* pi = nullptr;
    double* pf = nullptr;
    Py_ssize_t n = 0;
    if (extract_slice<std::int64_t>(arg, pi, n)) {
        auto* out = alloc_array<std::int64_t>(static_cast<std::size_t>(n));
        if (out == nullptr) return nullptr;
        if (!sp::std_k::prefix_sum_i64_checked(std::span<const std::int64_t>{pi, static_cast<std::size_t>(n)}, out->data)) {
            Py_DECREF(out);
            PyErr_SetString(PyExc_OverflowError, "prefix_sum() exceeded 64-bit signed integer range");
            return nullptr;
        }
        return reinterpret_cast<PyObject*>(out);
    }
    if (extract_slice<double>(arg, pf, n)) {
        auto* out = alloc_array<double>(static_cast<std::size_t>(n));
        if (out == nullptr) return nullptr;
        sp::std_k::prefix_sum_f64(std::span<const double>{pf, static_cast<std::size_t>(n)}, out->data);
        return reinterpret_cast<PyObject*>(out);
    }
    PyErr_SetString(PyExc_TypeError, "prefix_sum() expects IntArray, FloatArray, or view");
    return nullptr;
}

PyObject* fn_fill(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "fill(arr, value) expects 2 arguments");
        return nullptr;
    }
    PyTypeObject* tp = Py_TYPE(args[0]);
    std::int64_t* pi = nullptr;
    double* pf = nullptr;
    std::uint8_t* pb = nullptr;
    Py_ssize_t n = 0;
    // Convert fill value BEFORE extracting live data pointer/length (re-entrant __index__/__float__ may resize args[0]).
    if (tp == &IntArrayType || tp == &IntViewType) {
        std::int64_t val = 0;
        if (!py_to_i64(args[1], val)) return nullptr;
        extract_slice<std::int64_t>(args[0], pi, n);
        sp::std_k::fill_i64(std::span{pi, static_cast<std::size_t>(n)}, val);
        Py_RETURN_NONE;
    }
    if (tp == &FloatArrayType || tp == &FloatViewType) {
        double val = 0.0;
        if (!py_to_f64(args[1], val)) return nullptr;
        extract_slice<double>(args[0], pf, n);
        sp::std_k::fill_f64(std::span{pf, static_cast<std::size_t>(n)}, val);
        Py_RETURN_NONE;
    }
    if (tp == &ByteBufferType || tp == &ByteViewType) {
        std::uint8_t val = 0;
        if (!py_to_u8(args[1], val)) return nullptr;
        extract_slice<std::uint8_t>(args[0], pb, n);
        sp::std_k::fill_u8(std::span{pb, static_cast<std::size_t>(n)}, val);
        Py_RETURN_NONE;
    }
    PyErr_SetString(PyExc_TypeError, "fill() expects IntArray, FloatArray, ByteBuffer, or view");
    return nullptr;
}

// Bit & number theory bindings
PyObject* fn_popcount(PyObject*, PyObject* arg) {
    if (!PyIndex_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "popcount() expects an integer");
        return nullptr;
    }
    PyObject* idx = PyNumber_Index(arg);
    if (idx == nullptr) return nullptr;
    const unsigned long long v = PyLong_AsUnsignedLongLong(idx);
    if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        PyObject* zero = PyLong_FromLong(0);
        const int is_neg = zero ? PyObject_RichCompareBool(idx, zero, Py_LT) : -1;
        Py_XDECREF(zero);
        if (is_neg < 0) {
            Py_DECREF(idx);
            return nullptr;
        }
        if (is_neg == 1) {
            Py_DECREF(idx);
            PyErr_SetString(PyExc_ValueError, "popcount() requires a non-negative integer");
            return nullptr;
        }
        // Arbitrary-precision positive int >= 2^64: delegate cleanly to int.bit_count().
        PyObject* res = PyObject_CallMethod(idx, "bit_count", nullptr);
        Py_DECREF(idx);
        return res;
    }
    Py_DECREF(idx);
    return PyLong_FromLongLong(sp::std_k::popcount_u64(static_cast<std::uint64_t>(v)));
}

PyObject* fn_clz(PyObject*, PyObject* arg) {
    std::uint64_t v = 0;
    if (!py_to_u64(arg, v)) return nullptr;
    return PyLong_FromLongLong(sp::std_k::clz_u64(v));
}

PyObject* fn_ctz(PyObject*, PyObject* arg) {
    std::uint64_t v = 0;
    if (!py_to_u64(arg, v)) return nullptr;
    return PyLong_FromLongLong(sp::std_k::ctz_u64(v));
}

PyObject* fn_rotl64(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "rotl64(x, shift) expects 2 arguments");
        return nullptr;
    }
    std::uint64_t x = 0;
    std::int64_t s = 0;
    if (!py_to_u64_masked(args[0], x) || !py_to_i64(args[1], s)) return nullptr;
    return PyLong_FromUnsignedLongLong(sp::std_k::rotl64(x, s));
}

PyObject* fn_rotr64(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "rotr64(x, shift) expects 2 arguments");
        return nullptr;
    }
    std::uint64_t x = 0;
    std::int64_t s = 0;
    if (!py_to_u64_masked(args[0], x) || !py_to_i64(args[1], s)) return nullptr;
    return PyLong_FromUnsignedLongLong(sp::std_k::rotr64(x, s));
}

PyObject* fn_gcd(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "gcd(a, b) expects 2 arguments");
        return nullptr;
    }
    std::int64_t a = 0, b = 0;
    if (!py_to_i64(args[0], a) || !py_to_i64(args[1], b)) return nullptr;
    const std::uint64_t g = sp::std_k::gcd_u64(sp::std_k::abs_to_u64(a), sp::std_k::abs_to_u64(b));
    return PyLong_FromUnsignedLongLong(g);
}

PyObject* fn_isqrt(PyObject*, PyObject* arg) {
    std::uint64_t n = 0;
    if (!py_to_u64(arg, n)) return nullptr;
    return PyLong_FromUnsignedLongLong(sp::std_k::isqrt_u64(n));
}

PyObject* fn_powmod(PyObject*, PyObject* const* args, Py_ssize_t nargs) {
    if (nargs != 3) {
        PyErr_SetString(PyExc_TypeError, "powmod(base, exp, mod) expects 3 arguments");
        return nullptr;
    }
    std::int64_t base = 0;
    std::uint64_t exp = 0, mod = 0;
    if (!py_to_i64(args[0], base) || !py_to_u64(args[1], exp) || !py_to_u64(args[2], mod)) {
        return nullptr;
    }
    if (mod == 0ULL) {
        PyErr_SetString(PyExc_ValueError, "powmod() modulus must be positive");
        return nullptr;
    }
    std::uint64_t norm_base = 0ULL;
    if (base >= 0) {
        norm_base = static_cast<std::uint64_t>(base) % mod;
    } else {
        const std::uint64_t mag = sp::std_k::abs_to_u64(base) % mod;
        norm_base = (mag == 0ULL) ? 0ULL : (mod - mag);
    }
    return PyLong_FromUnsignedLongLong(sp::std_k::powmod_u64(norm_base, exp, mod));
}

PyObject* fn_is_prime(PyObject*, PyObject* arg) {
    if (!PyIndex_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "is_prime() expects an integer");
        return nullptr;
    }
    PyObject* idx = PyNumber_Index(arg);
    if (idx == nullptr) return nullptr;
    const unsigned long long v = PyLong_AsUnsignedLongLong(idx);
    if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        PyObject* zero = PyLong_FromLong(0);
        const int is_neg = zero ? PyObject_RichCompareBool(idx, zero, Py_LT) : -1;
        Py_XDECREF(zero);
        Py_DECREF(idx);
        if (is_neg < 0) {
            return nullptr;
        }
        if (is_neg == 1) {
            Py_RETURN_FALSE;
        }
        PyErr_SetString(PyExc_OverflowError, "is_prime() requires a 64-bit integer");
        return nullptr;
    }
    Py_DECREF(idx);
    if (sp::std_k::is_prime_u64(static_cast<std::uint64_t>(v))) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

PyObject* fn_tokenize_sp(PyObject*, PyObject* arg) {
    if (!PyUnicode_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "tokenize_sp() expects a str");
        return nullptr;
    }
    if (!PyUnicode_IS_COMPACT_ASCII(arg)) {
        Py_RETURN_NONE;
    }
    const Py_ssize_t len = PyUnicode_GET_LENGTH(arg);
    if (len == 0) {
        return PyList_New(0);
    }
    const auto* raw = reinterpret_cast<const std::uint8_t*>(PyUnicode_1BYTE_DATA(arg));
    std::vector<std::int64_t> values;
    try {
        if (!sp::std_k::lex_sp_ascii(
                std::span<const std::uint8_t>{raw, static_cast<std::size_t>(len)},
                values
            )) {
            Py_RETURN_NONE;
        }
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        return nullptr;
    }
    const Py_ssize_t ntok = static_cast<Py_ssize_t>(values.size());
    PyObject* out = PyList_New(ntok);
    if (out == nullptr) {
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < ntok; ++i) {
        PyObject* tup = PyTuple_New(2);
        if (tup == nullptr) {
            Py_DECREF(out);
            return nullptr;
        }
        PyObject* v_obj = PyLong_FromLongLong(values[static_cast<std::size_t>(i)]);
        PyObject* l_obj = PyLong_FromSsize_t(i + 1);
        if (v_obj == nullptr || l_obj == nullptr) {
            Py_XDECREF(v_obj);
            Py_XDECREF(l_obj);
            Py_DECREF(tup);
            Py_DECREF(out);
            return nullptr;
        }
        PyTuple_SET_ITEM(tup, 0, v_obj);
        PyTuple_SET_ITEM(tup, 1, l_obj);
        PyList_SET_ITEM(out, i, tup);
    }
    return out;
}

PyMethodDef std_module_methods[] = {
    {"view", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_view)), METH_FASTCALL, "Create zero-copy slice view."},
    {"sum", fn_sum, METH_O, "Sum contiguous typed array or view."},
    {"dot", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_dot)), METH_FASTCALL, "Dot product of two typed arrays or views."},
    {"min", fn_extremum<0>, METH_O, "Minimum element."},
    {"max", fn_extremum<1>, METH_O, "Maximum element."},
    {"argmin", fn_extremum<2>, METH_O, "Index of first minimum element."},
    {"argmax", fn_extremum<3>, METH_O, "Index of first maximum element."},
    {"sort", fn_sort, METH_O, "Sort contiguous typed array or view in-place."},
    {"lower_bound", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_lower_bound)), METH_FASTCALL, "Binary search lower bound."},
    {"prefix_sum", fn_prefix_sum, METH_O, "Return inclusive prefix sums."},
    {"fill", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_fill)), METH_FASTCALL, "Fill typed array or view in-place."},
    {"popcount", fn_popcount, METH_O, "Count set bits in non-negative integer."},
    {"clz", fn_clz, METH_O, "Count leading zeros in 64-bit unsigned integer (clz(0)==64)."},
    {"ctz", fn_ctz, METH_O, "Count trailing zeros in 64-bit unsigned integer (ctz(0)==64)."},
    {"rotl64", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_rotl64)), METH_FASTCALL, "Rotate left 64-bit word."},
    {"rotr64", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_rotr64)), METH_FASTCALL, "Rotate right 64-bit word."},
    {"gcd", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_gcd)), METH_FASTCALL, "Greatest common divisor."},
    {"isqrt", fn_isqrt, METH_O, "Integer square root of non-negative 64-bit integer."},
    {"powmod", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(fn_powmod)), METH_FASTCALL, "Modular exponentiation (base**exp % mod)."},
    {"is_prime", fn_is_prime, METH_O, "Deterministic 64-bit Miller-Rabin primality test."},
    {"tokenize_sp", fn_tokenize_sp, METH_O, "Fast C++20 ASCII whitespace lexer for SpaceLang .sp sources."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef std_module_def = {
    PyModuleDef_HEAD_INIT,
    "_spacelang_std",
    "SpaceLang native C++20 standard acceleration kernels and contiguous buffers.",
    -1,
    std_module_methods,
    nullptr, nullptr, nullptr, nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__spacelang_std(void) {
    static bool types_populated = false;
    static bool type_ready_flags[10] = {};
    if (!types_populated) {
        init_type_objects();
        types_populated = true;
    }
    PyTypeObject* types[10] = {
        &IntArrayType, &FloatArrayType, &ByteBufferType,
        &IntViewType, &FloatViewType, &ByteViewType,
        &IntIterType, &FloatIterType, &ByteIterType,
        &FastRngType,
    };
    for (std::size_t i = 0; i < 10; ++i) {
        if (!type_ready_flags[i]) {
            if (PyType_Ready(types[i]) < 0) {
                return nullptr;
            }
            type_ready_flags[i] = true;
        }
    }
    PyObject* mod = PyModule_Create(&std_module_def);
    if (mod == nullptr) {
        return nullptr;
    }
    auto add_type = [&](const char* name, PyTypeObject* tp) -> bool {
        Py_INCREF(tp);
        if (PyModule_AddObject(mod, name, reinterpret_cast<PyObject*>(tp)) < 0) {
            Py_DECREF(tp);
            return false;
        }
        return true;
    };
    if (!add_type("IntArray", &IntArrayType)
        || !add_type("FloatArray", &FloatArrayType)
        || !add_type("ByteBuffer", &ByteBufferType)
        || !add_type("IntView", &IntViewType)
        || !add_type("FloatView", &FloatViewType)
        || !add_type("ByteView", &ByteViewType)
        || !add_type("FastRng", &FastRngType)) {
        Py_DECREF(mod);
        return nullptr;
    }
    PyObject* capsule = PyCapsule_New(&g_std_capi, SPACELANG_STD_CAPI_NAME, nullptr);
    if (capsule == nullptr || PyModule_AddObject(mod, "_C_API", capsule) < 0) {
        Py_XDECREF(capsule);
        Py_DECREF(mod);
        return nullptr;
    }
    return mod;
}
