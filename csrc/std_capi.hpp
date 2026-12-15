#pragma once

// Versioned PyCapsule C-API exported by `spacelang._spacelang_std` so dynamically
// compiled `@spacelang.jit` / `pyext` modules can perform ~2 ns type checks and
// zero-copy contiguous buffer extraction across DLL/.so boundaries without cross-linking.

#include <Python.h>
#include <cstdint>

#define SPACELANG_STD_CAPI_NAME "spacelang._spacelang_std._C_API"
#define SPACELANG_STD_CAPI_VERSION 1

struct SpStdCAPI {
    int abi_version;
    PyTypeObject* int_array_type;
    PyTypeObject* float_array_type;
    PyTypeObject* byte_buffer_type;
    PyTypeObject* int_view_type;
    PyTypeObject* float_view_type;
    PyTypeObject* byte_view_type;
    // Fast non-throwing accessors returning 1 on success, 0 on type mismatch.
    int (*int_data)(PyObject* obj, std::int64_t** out_ptr, Py_ssize_t* out_len);
    int (*float_data)(PyObject* obj, double** out_ptr, Py_ssize_t* out_len);
    int (*byte_data)(PyObject* obj, std::uint8_t** out_ptr, Py_ssize_t* out_len);
    Py_ssize_t (*export_count)(PyObject* obj);
};

inline const SpStdCAPI* sp_import_std_capi() noexcept {
    const void* raw = PyCapsule_Import(SPACELANG_STD_CAPI_NAME, 0);
    if (raw == nullptr) {
        PyErr_Clear();
        return nullptr;
    }
    const auto* api = static_cast<const SpStdCAPI*>(raw);
    if (api->abi_version != SPACELANG_STD_CAPI_VERSION) {
        return nullptr;
    }
    return api;
}
