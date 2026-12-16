#pragma once

// =============================================================================
// Core Module: csrc/std_capi.hpp  (PyCapsule ABI for `spacelang._spacelang_std`)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - `abi_version == SPACELANG_STD_CAPI_VERSION` and
//       `struct_size >= sizeof(SpStdCAPI)` must both hold before a dynamically
//       compiled `@spacelang.jit` / `pyext` extension trusts any function pointer.
//     - Every `acquire_export(obj)` returning 1 MUST be paired with exactly one
//       `release_export(obj)` via RAII (`sp::SpExportGuard`), preventing
//       reallocation UAF during pointer/BCE loops without leaking `export_count`.
//   Ownership & Boundaries:
//     - Borrowed raw C pointers (`T**`, `Py_ssize_t*`) remain valid only while
//       the caller holds a strong ref to `obj` and either an active export lock
//       or refreshes after any potentially resizing operation.
//   Concurrency & Complexity:
//     - All C-API calls execute under the CPython GIL in O(1) time and space.
//   Why Not:
//     - Why raw C pointers + `struct_size` instead of `std::span` across the
//       PyCapsule? ABI stability across independently compiled `@jit` modules
//       and heterogeneous C++20 compilers without cross-linking extension DLLs.
// =============================================================================

#include <Python.h>
#include <cstddef>
#include <cstdint>

#define SPACELANG_STD_CAPI_NAME "spacelang._spacelang_std._C_API"
#define SPACELANG_STD_CAPI_VERSION 2

struct SpStdCAPI {
    int abi_version;
    std::size_t struct_size;
    PyTypeObject* int_array_type;
    PyTypeObject* float_array_type;
    PyTypeObject* byte_buffer_type;
    PyTypeObject* int_view_type;
    PyTypeObject* float_view_type;
    PyTypeObject* byte_view_type;
    // Fast non-throwing accessors returning 1 on success, 0 on type mismatch or null input.
    int (*int_data)(PyObject* obj, std::int64_t** out_ptr, Py_ssize_t* out_len);
    int (*float_data)(PyObject* obj, double** out_ptr, Py_ssize_t* out_len);
    int (*byte_data)(PyObject* obj, std::uint8_t** out_ptr, Py_ssize_t* out_len);
    Py_ssize_t (*export_count)(PyObject* obj);
    // Scoped export locks for TypedArrayObj / TypedViewObj (increments/decrements owner export_count).
    int (*acquire_export)(PyObject* obj);
    void (*release_export)(PyObject* obj);
};

inline const SpStdCAPI* sp_import_std_capi() noexcept {
    const void* raw = PyCapsule_Import(SPACELANG_STD_CAPI_NAME, 0);
    if (raw == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_ImportError)
            || PyErr_ExceptionMatches(PyExc_AttributeError)) {
            PyErr_Clear();
        }
        return nullptr;
    }
    const auto* api = static_cast<const SpStdCAPI*>(raw);
    if (api->abi_version != SPACELANG_STD_CAPI_VERSION
        || api->struct_size < sizeof(SpStdCAPI)) {
        return nullptr;
    }
    return api;
}
