#pragma once

// =============================================================================
// Core Module: csrc/aot_runtime_py.hpp  (CPython Extension & @jit C++20 Runtime)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - `sizeof(sp::Value) == 16` (enforced via `static_assert`), matching
//       `csrc/value.hpp` and `native/aot_runtime_standalone.hpp`.
//     - NaN floats are ALWAYS stored as boxed `Tag::PYOBJ` (`PyFloatObject*`)
//       to preserve exact Python `is` identity on NaN values.
//     - `Int64OverflowFallback` is a standalone tag struct (NOT derived from
//       `std::exception`, `PyException`, or `PyBaseException`) so user
//       `try ... except` blocks inside `@jit` never swallow a `checked-i64`
//       overflow fallback signal before it reaches `py_sp_jit_call`.
//     - `BufSpan<T>::writable` is checked on every mutating buffer write/sort/fill
//       (including `bounds_check=False` paths) so read-only PEP 3118 buffers
//       never segfault on writes.
//     - `BufSpan<T>` implements the full C++ Rule of Five with optional
//       ownership (`owns_ref`) and caller-origin tracking (`caller_owned`):
//       borrowed parameter spans incur zero refcount ops, owned local spans
//       manage a strong `PyObject*` reference safely across copy/move/unwind.
//     - `JitMutationGuard` isolates `thread_local` caller-buffer mutation state
//       per `py_sp_jit_call` invocation; if `Int64OverflowFallback` is raised
//       after any in-place write to a `caller_owned` buffer, `py_sp_jit_call`
//       raises `OverflowError` instead of double-mutating via Python fallback.
//   Ownership & Boundaries:
//     - `PyBufGuard<T>` tries the ~2 ns `SpStdCAPI` `PyCapsule` fast path first
//       (borrowed `PyObject*`, zero `Py_buffer` lock so `.append()` stays valid
//       and `refresh_buf_span` refreshes `(ptr, len)` after resizing calls).
//     - On non-`spacelang.std` objects, `PyBufGuard<T>` acquires PEP 3118 via
//       `PyObject_GetBuffer(..., PyBUF_ND | PyBUF_FORMAT)` and releases it
//       unconditionally in `~PyBufGuard()` (RAII exception-safe).
//     - `sp::clear_runtime_caches()` MUST be called in `sp_free_<mod>()` so
//       cached module/builtin references do not leak on module teardown.
//   Concurrency & Complexity:
//     - Executes under the CPython GIL; `TlsOverrideSaveRestore` isolates nested
//       `finally`-override state per call stack frame in `thread_local` storage.
//     - `PyCapsule` buffer unboxing is `O(1)` (~2 ns pointer compare); slice
//       intrinsics delegate to `sp::std_k` C++20 `std::span` kernels.
//   Why Not:
//     - Why `PyBUF_ND | PyBUF_FORMAT` instead of bare `PyBUF_FORMAT`? CPython's
//       `memoryview` rejects `PyBUF_FORMAT` without `PyBUF_ND` (`BufferError:
//       cannot cast to unsigned bytes if the format flag is present`), while
//       `PyBUF_ND` still rejects non-C-contiguous strided slices cleanly.
//     - Why keep `SP_LIKELY`/`SP_UNLIKELY` macros alongside C++20 `[[likely]]`?
//       C++20 attributes attach only to statements, whereas Python's
//       `hints.likely(cond)` lowers in expression position (`bool v = ...`).
// =============================================================================

#include <Python.h>

#include "std_capi.hpp"
#include "std_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if __cplusplus >= 202302L
#define SP_UNREACHABLE() std::unreachable()
#elif defined(__GNUC__) || defined(__clang__)
#define SP_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#define SP_UNREACHABLE() __assume(0)
#else
#define SP_UNREACHABLE() std::abort()
#endif

// Expression-level branch hint for lowered Python `hints.likely(cond)` / `hints.unlikely(cond)`.
// Internal C++20 statement branches below use standard `[[likely]]` / `[[unlikely]]`.
#if defined(__GNUC__) || defined(__clang__)
#define SP_LIKELY(x) (__builtin_expect(!!(x), 1) != 0)
#define SP_UNLIKELY(x) (__builtin_expect(!!(x), 0) != 0)
#define SP_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define SP_LIKELY(x) (!!(x))
#define SP_UNLIKELY(x) (!!(x))
#define SP_RESTRICT __restrict
#else
#define SP_LIKELY(x) (!!(x))
#define SP_UNLIKELY(x) (!!(x))
#define SP_RESTRICT
#endif

namespace sp {

// ------------------------------------------------------------------ CPython Exception Bridge

struct PyException {
    PyObject* exc = nullptr;  // strong ref (3.12+) or type
    PyObject* val = nullptr;  // 3.10/3.11 only
    PyObject* tb = nullptr;   // 3.10/3.11 only

    PyException() = default;

    static PyException fetch_current() noexcept {
        PyException out;
#if PY_VERSION_HEX >= 0x030C0000
        out.exc = PyErr_GetRaisedException();
#else
        PyErr_Fetch(&out.exc, &out.val, &out.tb);
        PyErr_NormalizeException(&out.exc, &out.val, &out.tb);
#endif
        return out;
    }

    PyException(const PyException& other) noexcept
        : exc(other.exc), val(other.val), tb(other.tb) {
        Py_XINCREF(exc);
        Py_XINCREF(val);
        Py_XINCREF(tb);
    }

    PyException(PyException&& other) noexcept
        : exc(other.exc), val(other.val), tb(other.tb) {
        other.exc = nullptr;
        other.val = nullptr;
        other.tb = nullptr;
    }

    PyException& operator=(const PyException& other) noexcept {
        if (this == &other) return *this;
        PyObject* old_exc = exc;
        PyObject* old_val = val;
        PyObject* old_tb = tb;
        Py_XINCREF(other.exc);
        Py_XINCREF(other.val);
        Py_XINCREF(other.tb);
        exc = other.exc;
        val = other.val;
        tb = other.tb;
        Py_XDECREF(old_exc);
        Py_XDECREF(old_val);
        Py_XDECREF(old_tb);
        return *this;
    }

    PyException& operator=(PyException&& other) noexcept {
        if (this == &other) return *this;
        PyObject* old_exc = exc;
        PyObject* old_val = val;
        PyObject* old_tb = tb;
        exc = other.exc;
        val = other.val;
        tb = other.tb;
        other.exc = nullptr;
        other.val = nullptr;
        other.tb = nullptr;
        Py_XDECREF(old_exc);
        Py_XDECREF(old_val);
        Py_XDECREF(old_tb);
        return *this;
    }

    ~PyException() {
        if (Py_IsInitialized()) {
            PyObject* old_exc = exc;
            PyObject* old_val = val;
            PyObject* old_tb = tb;
            exc = nullptr;
            val = nullptr;
            tb = nullptr;
            Py_XDECREF(old_exc);
            Py_XDECREF(old_val);
            Py_XDECREF(old_tb);
        }
    }

    void restore() const noexcept {
#if PY_VERSION_HEX >= 0x030C0000
        if (exc != nullptr) {
            Py_INCREF(exc);
            PyErr_SetRaisedException(exc);
        } else {
            PyErr_SetString(PyExc_RuntimeError, "unknown SpaceLang AOT exception");
        }
#else
        if (exc != nullptr) {
            Py_XINCREF(exc);
            Py_XINCREF(val);
            Py_XINCREF(tb);
            PyErr_Restore(exc, val, tb);
        } else {
            PyErr_SetString(PyExc_RuntimeError, "unknown SpaceLang AOT exception");
        }
#endif
    }
};

struct PyBaseException {
    PyException inner;
    explicit PyBaseException(PyException e) noexcept : inner(std::move(e)) {}
    void restore() const noexcept { inner.restore(); }
};

inline bool& has_finally_override_flag() noexcept {
    static thread_local bool flag = false;
    return flag;
}

inline bool& has_base_finally_override_flag() noexcept {
    static thread_local bool flag = false;
    return flag;
}

inline PyException& tls_finally_override() noexcept {
    static thread_local PyException slot;
    return slot;
}

inline void record_finally_override(const PyException& e, bool is_base = false) noexcept {
    if (!has_finally_override_flag()) {
        tls_finally_override() = e;
        has_finally_override_flag() = true;
        has_base_finally_override_flag() = is_base;
    }
}

inline bool consume_finally_override(PyException& out, bool& is_base) noexcept {
    if (!has_finally_override_flag()) {
        return false;
    }
    has_finally_override_flag() = false;
    is_base = has_base_finally_override_flag();
    has_base_finally_override_flag() = false;
    out = std::move(tls_finally_override());
    return true;
}

inline void restore_finally_override_state(bool had, bool is_base, PyException&& e) noexcept {
    if (had) {
        tls_finally_override() = std::move(e);
        has_finally_override_flag() = true;
        has_base_finally_override_flag() = is_base;
    } else {
        has_finally_override_flag() = false;
        has_base_finally_override_flag() = false;
        tls_finally_override() = PyException();
    }
}

struct TlsOverrideSaveRestore {
    bool saved_has = false;
    bool saved_base = false;
    PyException saved_exc;

    TlsOverrideSaveRestore() noexcept {
        saved_has = consume_finally_override(saved_exc, saved_base);
    }
    ~TlsOverrideSaveRestore() {
        restore_finally_override_state(saved_has, saved_base, std::move(saved_exc));
    }
    TlsOverrideSaveRestore(const TlsOverrideSaveRestore&) = delete;
    TlsOverrideSaveRestore& operator=(const TlsOverrideSaveRestore&) = delete;
};

[[noreturn]] inline void throw_current_py_error() {
    if (!PyErr_Occurred()) {
        PyErr_SetString(PyExc_RuntimeError, "internal SpaceLang AOT error");
    }
    const bool is_exception = PyErr_ExceptionMatches(PyExc_Exception) != 0;
    PyException fetched = PyException::fetch_current();
    if (!is_exception) {
        throw PyBaseException(std::move(fetched));
    }
    throw fetched;
}

[[noreturn]] inline void throw_error(const std::string& msg) {
    PyErr_SetString(PyExc_RuntimeError, msg.c_str());
    throw_current_py_error();
}

// ------------------------------------------------------------------ @jit Overflow, Mutation, Recursion & Signal Guards

struct Int64OverflowFallback {};

inline bool& tls_jit_caller_mutated() noexcept {
    static thread_local bool flag = false;
    return flag;
}

inline bool& tls_jit_overflow_unwinding() noexcept {
    static thread_local bool flag = false;
    return flag;
}

inline void note_buf_mutation(bool caller_owned) noexcept {
    if (caller_owned) {
        tls_jit_caller_mutated() = true;
    }
}

inline bool jit_caller_mutated() noexcept {
    return tls_jit_caller_mutated();
}

struct JitMutationGuard {
    bool saved_mutated = false;
    bool saved_unwinding = false;
    JitMutationGuard() noexcept
        : saved_mutated(tls_jit_caller_mutated()),
          saved_unwinding(tls_jit_overflow_unwinding()) {
        tls_jit_caller_mutated() = false;
        tls_jit_overflow_unwinding() = false;
    }
    ~JitMutationGuard() noexcept {
        tls_jit_caller_mutated() = saved_mutated;
        tls_jit_overflow_unwinding() = saved_unwinding;
    }
    JitMutationGuard(const JitMutationGuard&) = delete;
    JitMutationGuard& operator=(const JitMutationGuard&) = delete;
};

[[noreturn]] inline void throw_jit_overflow_fallback() {
    if (tls_jit_caller_mutated()) [[unlikely]] {
        PyErr_SetString(
            PyExc_OverflowError,
            "int64 overflow after side effect or in-place buffer mutation in @spacelang.jit "
            "(use int_mode='checked' or 'fast-i64')"
        );
        throw_current_py_error();
    }
    tls_jit_overflow_unwinding() = true;
    throw Int64OverflowFallback{};
}

inline int& tls_jit_recursion_depth() noexcept {
    static thread_local int depth = 0;
    return depth;
}

struct JitRecursionGuard {
    static constexpr int kMaxDepth = 1000;
    bool entered = false;
    JitRecursionGuard() {
        int& d = tls_jit_recursion_depth();
        if (d >= kMaxDepth) [[unlikely]] {
            PyErr_SetString(PyExc_RecursionError, "maximum recursion depth exceeded in @spacelang.jit");
            throw_current_py_error();
        }
        ++d;
        entered = true;
    }
    ~JitRecursionGuard() noexcept {
        if (entered) {
            --tls_jit_recursion_depth();
        }
    }
    JitRecursionGuard(const JitRecursionGuard&) = delete;
    JitRecursionGuard& operator=(const JitRecursionGuard&) = delete;
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline void check_signals_cold() {
    if (PyErr_CheckSignals() != 0) [[unlikely]] {
        throw_current_py_error();
    }
}

template <typename Fn>
struct FinallyGuard {
    Fn& fn;
    int initial_uncaught;
    bool active = true;

    explicit FinallyGuard(Fn& f) noexcept
        : fn(f), initial_uncaught(std::uncaught_exceptions()) {}

    ~FinallyGuard() noexcept(false) {
        if (!active) return;
        active = false;
        const bool unwinding = std::uncaught_exceptions() > initial_uncaught;
        if (!unwinding) {
            fn();
        } else {
            // Do NOT run `finally` during a clean checked-i64 overflow fallback unwind:
            // @jit will re-execute the Python function from scratch, running `finally` once.
            if (tls_jit_overflow_unwinding()) {
                return;
            }
            PyException prev_exc;
            bool prev_base = false;
            const bool had_prev = consume_finally_override(prev_exc, prev_base);
            try {
                fn();
                if (had_prev && !has_finally_override_flag()) {
                    restore_finally_override_state(true, prev_base, std::move(prev_exc));
                }
            } catch (const Int64OverflowFallback&) {
                tls_jit_overflow_unwinding() = false;
                PyErr_SetString(PyExc_OverflowError, "int64 overflow in finally block");
                record_finally_override(PyException::fetch_current(), false);
            } catch (const PyException& replacement) {
                record_finally_override(replacement, false);
            } catch (const PyBaseException& replacement) {
                record_finally_override(replacement.inner, true);
            } catch (const std::exception& replacement) {
                PyErr_SetString(PyExc_RuntimeError, replacement.what());
                record_finally_override(PyException::fetch_current(), false);
            } catch (...) {
                PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in finally");
                record_finally_override(PyException::fetch_current(), false);
            }
        }
    }

    FinallyGuard(const FinallyGuard&) = delete;
    FinallyGuard& operator=(const FinallyGuard&) = delete;
};

// ------------------------------------------------------------------ Checked & fast int64 helpers

inline std::int64_t add_checked(std::int64_t a, std::int64_t b) {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) {
        PyErr_SetString(PyExc_OverflowError, "integer overflow");
        throw_current_py_error();
    }
    return a + b;
}

inline std::int64_t sub_checked(std::int64_t a, std::int64_t b) {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b < 0 && a > kMax + b) || (b > 0 && a < kMin + b)) {
        PyErr_SetString(PyExc_OverflowError, "integer overflow");
        throw_current_py_error();
    }
    return a - b;
}

inline std::int64_t mul_checked(std::int64_t a, std::int64_t b) {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (a == 0 || b == 0) return 0;
    if ((a == -1 && b == kMin) || (b == -1 && a == kMin)) {
        PyErr_SetString(PyExc_OverflowError, "integer overflow");
        throw_current_py_error();
    }
    if (a > 0) {
        if ((b > 0 && a > kMax / b) || (b < 0 && b < kMin / a)) {
            PyErr_SetString(PyExc_OverflowError, "integer overflow");
            throw_current_py_error();
        }
    } else {
        if ((b > 0 && a < kMin / b) || (b < 0 && a < kMax / b)) {
            PyErr_SetString(PyExc_OverflowError, "integer overflow");
            throw_current_py_error();
        }
    }
    return a * b;
}

inline bool try_add_i64(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) return false;
    out = a + b;
    return true;
}

inline bool try_sub_i64(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b < 0 && a > kMax + b) || (b > 0 && a < kMin + b)) return false;
    out = a - b;
    return true;
}

inline bool try_mul_i64(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (a == 0 || b == 0) { out = 0; return true; }
    if ((a == -1 && b == kMin) || (b == -1 && a == kMin)) return false;
    if (a > 0) {
        if ((b > 0 && a > kMax / b) || (b < 0 && b < kMin / a)) return false;
    } else {
        if ((b > 0 && a < kMin / b) || (b < 0 && a < kMax / b)) return false;
    }
    out = a * b;
    return true;
}

inline std::int64_t add_fast(std::int64_t a, std::int64_t b) noexcept {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b));
}
inline std::int64_t sub_fast(std::int64_t a, std::int64_t b) noexcept {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) - static_cast<std::uint64_t>(b));
}
inline std::int64_t mul_fast(std::int64_t a, std::int64_t b) noexcept {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b));
}
inline std::int64_t abs_fast(std::int64_t a) noexcept {
    return a < 0 ? static_cast<std::int64_t>(0ULL - static_cast<std::uint64_t>(a)) : a;
}

inline std::int64_t floordiv_i64(std::int64_t a, std::int64_t b) {
    if (b == 0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "integer division or modulo by zero");
        throw_current_py_error();
    }
    if (a == std::numeric_limits<std::int64_t>::min() && b == -1) {
        PyErr_SetString(PyExc_OverflowError, "integer overflow");
        throw_current_py_error();
    }
    std::int64_t q = a / b;
    const std::int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

inline std::int64_t mod_i64(std::int64_t a, std::int64_t b) {
    if (b == 0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "integer division or modulo by zero");
        throw_current_py_error();
    }
    if (a == std::numeric_limits<std::int64_t>::min() && b == -1) return 0;
    std::int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}

inline double truediv_i64(std::int64_t a, std::int64_t b) {
    if (b == 0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "division by zero");
        throw_current_py_error();
    }
    return static_cast<double>(a) / static_cast<double>(b);
}

inline double truediv_f64(double a, double b) {
    if (b == 0.0) {
        PyErr_SetString(PyExc_ZeroDivisionError, "float division by zero");
        throw_current_py_error();
    }
    return a / b;
}

inline std::int64_t lshift_checked(std::int64_t a, std::int64_t b) {
    if (b < 0) {
        PyErr_SetString(PyExc_ValueError, "negative shift count");
        throw_current_py_error();
    }
    if (a == 0 || b == 0) return a;
    if (b >= 64) {
        PyErr_SetString(PyExc_OverflowError, "integer shift overflow");
        throw_current_py_error();
    }
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (b == 63) {
        if (a == -1) return kMin;
        PyErr_SetString(PyExc_OverflowError, "integer shift overflow");
        throw_current_py_error();
    }
    if (a > 0 && a > (kMax >> b)) {
        PyErr_SetString(PyExc_OverflowError, "integer shift overflow");
        throw_current_py_error();
    }
    if (a < 0 && a < (kMin / (1LL << b))) {
        PyErr_SetString(PyExc_OverflowError, "integer shift overflow");
        throw_current_py_error();
    }
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << b);
}

inline std::int64_t rshift_i64(std::int64_t a, std::int64_t b) {
    if (b < 0) {
        PyErr_SetString(PyExc_ValueError, "negative shift count");
        throw_current_py_error();
    }
    if (b >= 63) return a < 0 ? -1 : 0;
    return a >= 0 ? (a >> b) : ~((~a) >> b);
}

constexpr std::int64_t invert_i64(std::int64_t a) noexcept { return ~a; }

// ------------------------------------------------------------------ @jit checked-i64 overflow fallback

inline std::int64_t add_jit_checked(std::int64_t a, std::int64_t b) {
    std::int64_t r = 0;
    if (!try_add_i64(a, b, r)) [[unlikely]] throw_jit_overflow_fallback();
    return r;
}

inline std::int64_t sub_jit_checked(std::int64_t a, std::int64_t b) {
    std::int64_t r = 0;
    if (!try_sub_i64(a, b, r)) [[unlikely]] throw_jit_overflow_fallback();
    return r;
}

inline std::int64_t mul_jit_checked(std::int64_t a, std::int64_t b) {
    std::int64_t r = 0;
    if (!try_mul_i64(a, b, r)) [[unlikely]] throw_jit_overflow_fallback();
    return r;
}

inline std::int64_t abs_jit_checked(std::int64_t a) {
    if (a == std::numeric_limits<std::int64_t>::min()) [[unlikely]] throw_jit_overflow_fallback();
    return a < 0 ? -a : a;
}

inline std::int64_t floordiv_jit_checked(std::int64_t a, std::int64_t b) {
    if (b == 0) [[unlikely]] {
        PyErr_SetString(PyExc_ZeroDivisionError, "integer division or modulo by zero");
        throw_current_py_error();
    }
    if (a == std::numeric_limits<std::int64_t>::min() && b == -1) [[unlikely]] {
        throw_jit_overflow_fallback();
    }
    std::int64_t q = a / b;
    const std::int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

inline std::int64_t lshift_jit_checked(std::int64_t a, std::int64_t b) {
    if (b < 0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "negative shift count");
        throw_current_py_error();
    }
    if (a == 0 || b == 0) return a;
    if (b >= 64) [[unlikely]] throw_jit_overflow_fallback();
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (b == 63) {
        if (a == -1) return kMin;
        throw_jit_overflow_fallback();
    }
    if ((a > 0 && a > (kMax >> b)) || (a < 0 && a < (kMin / (1LL << b)))) [[unlikely]] {
        throw_jit_overflow_fallback();
    }
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << b);
}

inline std::int64_t pow_i64_jit_checked(std::int64_t base, std::int64_t exp) {
    std::int64_t res = 1;
    std::int64_t b = base;
    std::int64_t e = exp;
    while (e > 0) {
        if (e & 1) {
            if (!try_mul_i64(res, b, res)) [[unlikely]] throw_jit_overflow_fallback();
        }
        e >>= 1;
        if (e > 0) {
            if (!try_mul_i64(b, b, b)) [[unlikely]] throw_jit_overflow_fallback();
        }
    }
    return res;
}

constexpr std::int64_t pow_i64_fast(std::int64_t base, std::int64_t exp) noexcept {
    std::uint64_t res = 1;
    std::uint64_t b = static_cast<std::uint64_t>(base);
    std::uint64_t e = static_cast<std::uint64_t>(exp);
    while (e > 0) {
        if (e & 1ULL) res *= b;
        e >>= 1;
        if (e > 0) b *= b;
    }
    return static_cast<std::int64_t>(res);
}

// Exact IEEE-754 double vs int64_t comparison (returns -1 if d < i, 0 if d == i, +1 if d > i; NaN handled by caller).
inline int cmp_f64_i64_non_nan(double d, std::int64_t i) noexcept {
    if (d < -9223372036854775808.0) return -1;
    if (d >= 9223372036854775808.0) return 1;
    const double t = std::trunc(d);
    const std::int64_t di = static_cast<std::int64_t>(t);
    if (di < i) return -1;
    if (di > i) return 1;
    if (d < t) return -1;
    if (d > t) return 1;
    return 0;
}

inline bool eq_f64_i64(double d, std::int64_t i) noexcept { return !std::isnan(d) && cmp_f64_i64_non_nan(d, i) == 0; }
inline bool ne_f64_i64(double d, std::int64_t i) noexcept { return std::isnan(d) || cmp_f64_i64_non_nan(d, i) != 0; }
inline bool lt_f64_i64(double d, std::int64_t i) noexcept { return !std::isnan(d) && cmp_f64_i64_non_nan(d, i) < 0; }
inline bool le_f64_i64(double d, std::int64_t i) noexcept { return !std::isnan(d) && cmp_f64_i64_non_nan(d, i) <= 0; }
inline bool gt_f64_i64(double d, std::int64_t i) noexcept { return !std::isnan(d) && cmp_f64_i64_non_nan(d, i) > 0; }
inline bool ge_f64_i64(double d, std::int64_t i) noexcept { return !std::isnan(d) && cmp_f64_i64_non_nan(d, i) >= 0; }

// ------------------------------------------------------------------ Native RangeState

struct RangeState {
    std::int64_t cur = 0;
    std::int64_t step = 1;
    std::uint64_t remaining = 0;
};

inline std::uint64_t range_count_u64(std::int64_t start, std::int64_t stop, std::int64_t step) noexcept {
    if (step > 0) {
        if (start >= stop) return 0;
        const std::uint64_t span = static_cast<std::uint64_t>(stop) - static_cast<std::uint64_t>(start);
        return (span - 1ULL) / static_cast<std::uint64_t>(step) + 1ULL;
    }
    if (start <= stop) return 0;
    const std::uint64_t span = static_cast<std::uint64_t>(start) - static_cast<std::uint64_t>(stop);
    const std::uint64_t ustep = 0ULL - static_cast<std::uint64_t>(step);
    return (span - 1ULL) / ustep + 1ULL;
}

inline RangeState make_range_state(std::int64_t stop) noexcept {
    return RangeState{0, 1, range_count_u64(0, stop, 1)};
}
inline RangeState make_range_state(std::int64_t start, std::int64_t stop) noexcept {
    return RangeState{start, 1, range_count_u64(start, stop, 1)};
}
inline RangeState make_range_state(std::int64_t start, std::int64_t stop, std::int64_t step) {
    if (step == 0) {
        PyErr_SetString(PyExc_ValueError, "range() arg 3 must not be zero");
        throw_current_py_error();
    }
    return RangeState{start, step, range_count_u64(start, stop, step)};
}

inline bool range_next(RangeState& r, std::int64_t& out) noexcept {
    if (r.remaining == 0) return false;
    out = r.cur;
    --r.remaining;
    if (r.remaining > 0) r.cur += r.step;
    return true;
}

// ------------------------------------------------------------------ 16-byte Value (same layout as csrc/value.hpp)

struct Value {
    enum class Tag : std::uint8_t { INT, FLOAT, BOOL, NONE, PYOBJ };

    union Payload {
        std::int64_t i;
        double f;
        bool b;
        PyObject* obj;
        Payload() noexcept : i(0) {}
    };

    Tag tag = Tag::NONE;
    Payload data;

    Value() noexcept = default;

    static Value nil() noexcept { return Value(); }
    static Value from_int(std::int64_t v) noexcept {
        Value r;
        r.tag = Tag::INT;
        r.data.i = v;
        return r;
    }
    static Value from_float(double v) {
        if (!std::isnan(v)) {
            Value r;
            r.tag = Tag::FLOAT;
            r.data.f = v;
            return r;
        }
        PyObject* raw = PyFloat_FromDouble(v);
        if (!raw) throw_current_py_error();
        return from_stolen(raw);
    }
    static Value from_bool(bool v) noexcept {
        Value r;
        r.tag = Tag::BOOL;
        r.data.b = v;
        return r;
    }

    static Value from_stolen(PyObject* raw) noexcept {
        if (raw == Py_None) {
            Py_DECREF(raw);
            return Value();
        }
        if (PyBool_Check(raw)) {
            const bool flag = (raw == Py_True);
            Py_DECREF(raw);
            return from_bool(flag);
        }
        if (PyLong_CheckExact(raw)) {
            const long long v = PyLong_AsLongLong(raw);
            if (PyErr_Occurred()) {
                PyErr_Clear();
            } else {
                Py_DECREF(raw);
                return from_int(static_cast<std::int64_t>(v));
            }
        }
        if (PyFloat_CheckExact(raw)) {
            const double d = PyFloat_AS_DOUBLE(raw);
            if (!std::isnan(d)) {
                Py_DECREF(raw);
                return from_float(d);
            }
        }
        Value r;
        r.tag = Tag::PYOBJ;
        r.data.obj = raw;
        return r;
    }

    static Value from_borrowed(PyObject* ptr) noexcept {
        if (ptr == Py_None) return Value();
        if (PyBool_Check(ptr)) return from_bool(ptr == Py_True);
        if (PyLong_CheckExact(ptr)) {
            const long long v = PyLong_AsLongLong(ptr);
            if (PyErr_Occurred()) {
                PyErr_Clear();
            } else {
                return from_int(static_cast<std::int64_t>(v));
            }
        }
        if (PyFloat_CheckExact(ptr)) {
            const double d = PyFloat_AS_DOUBLE(ptr);
            if (!std::isnan(d)) return from_float(d);
        }
        Value r;
        r.tag = Tag::PYOBJ;
        r.data.obj = ptr;
        Py_INCREF(ptr);
        return r;
    }

    Value(const Value& other) noexcept : tag(other.tag), data(other.data) {
        if (tag == Tag::PYOBJ) Py_INCREF(data.obj);
    }

    Value(Value&& other) noexcept : tag(other.tag), data(other.data) {
        other.tag = Tag::NONE;
    }

    Value& operator=(const Value& other) noexcept {
        if (this == &other) return *this;
        if (tag != Tag::PYOBJ && other.tag != Tag::PYOBJ) {
            tag = other.tag;
            data = other.data;
            return *this;
        }
        PyObject* old_obj = (tag == Tag::PYOBJ) ? data.obj : nullptr;
        if (other.tag == Tag::PYOBJ) Py_INCREF(other.data.obj);
        tag = other.tag;
        data = other.data;
        Py_XDECREF(old_obj);
        return *this;
    }

    Value& operator=(Value&& other) noexcept {
        if (this == &other) return *this;
        PyObject* old_obj = (tag == Tag::PYOBJ) ? data.obj : nullptr;
        tag = other.tag;
        data = other.data;
        other.tag = Tag::NONE;
        Py_XDECREF(old_obj);
        return *this;
    }

    ~Value() {
        if (tag == Tag::PYOBJ && Py_IsInitialized()) {
            PyObject* old_obj = data.obj;
            tag = Tag::NONE;
            Py_XDECREF(old_obj);
        }
    }

    PyObject* to_python_new_ref() const {
        switch (tag) {
            case Tag::INT: {
                PyObject* o = PyLong_FromLongLong(data.i);
                if (!o) throw_current_py_error();
                return o;
            }
            case Tag::FLOAT: {
                PyObject* o = PyFloat_FromDouble(data.f);
                if (!o) throw_current_py_error();
                return o;
            }
            case Tag::BOOL: {
                PyObject* o = data.b ? Py_True : Py_False;
                Py_INCREF(o);
                return o;
            }
            case Tag::NONE:
                Py_INCREF(Py_None);
                return Py_None;
            case Tag::PYOBJ:
                Py_INCREF(data.obj);
                return data.obj;
        }
        SP_UNREACHABLE();
    }
};

static_assert(sizeof(Value) == 16, "sp::Value must remain 16 bytes");

struct PyRef {
    PyObject* ptr = nullptr;
    PyRef() noexcept = default;
    explicit PyRef(PyObject* p) noexcept : ptr(p) {}
    ~PyRef() { Py_XDECREF(ptr); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    PyRef(PyRef&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    PyObject* release() noexcept { PyObject* p = ptr; ptr = nullptr; return p; }
};

struct VectorcallBuf {
    static constexpr std::size_t kStack = 10;
    PyObject* stack_buf[kStack];
    std::vector<PyObject*> heap_buf;
    PyObject** buf = stack_buf;
    std::size_t owned_end = 1;

    explicit VectorcallBuf(std::size_t total) {
        if (total > kStack) {
            heap_buf.resize(total, nullptr);
            buf = heap_buf.data();
        }
        buf[0] = nullptr;
    }
    ~VectorcallBuf() {
        for (std::size_t i = 1; i < owned_end; ++i) Py_XDECREF(buf[i]);
    }
    VectorcallBuf(const VectorcallBuf&) = delete;
    VectorcallBuf& operator=(const VectorcallBuf&) = delete;
};

inline bool truthy(const Value& v) {
    switch (v.tag) {
        case Value::Tag::INT: return v.data.i != 0;
        case Value::Tag::FLOAT: return v.data.f != 0.0;
        case Value::Tag::BOOL: return v.data.b;
        case Value::Tag::NONE: return false;
        case Value::Tag::PYOBJ: {
            const int r = PyObject_IsTrue(v.data.obj);
            if (r < 0) throw_current_py_error();
            return r != 0;
        }
    }
    return false;
}
inline bool truthy(std::int64_t v) noexcept { return v != 0; }
inline bool truthy(double v) noexcept { return v != 0.0; }
inline bool truthy(bool v) noexcept { return v; }

inline std::int64_t as_i64(const Value& v) {
    if (v.tag == Value::Tag::INT) return v.data.i;
    if (v.tag == Value::Tag::BOOL) return v.data.b ? 1 : 0;
    PyRef obj(v.to_python_new_ref());
    const long long out = PyLong_AsLongLong(obj.ptr);
    if (PyErr_Occurred()) throw_current_py_error();
    return static_cast<std::int64_t>(out);
}

inline double as_f64(const Value& v) {
    if (v.tag == Value::Tag::FLOAT) return v.data.f;
    if (v.tag == Value::Tag::INT) return static_cast<double>(v.data.i);
    if (v.tag == Value::Tag::BOOL) return v.data.b ? 1.0 : 0.0;
    PyRef obj(v.to_python_new_ref());
    const double out = PyFloat_AsDouble(obj.ptr);
    if (PyErr_Occurred()) throw_current_py_error();
    return out;
}

inline Value make_str(const std::string& s) {
    PyObject* raw = PyUnicode_FromStringAndSize(s.data(), static_cast<Py_ssize_t>(s.size()));
    if (!raw) throw_current_py_error();
    return Value::from_stolen(raw);
}

inline Value make_bigint_from_str(const char* digits) {
    PyObject* raw = PyLong_FromString(digits, nullptr, 10);
    if (!raw) throw_current_py_error();
    return Value::from_stolen(raw);
}

inline Value make_list(const std::vector<Value>& items) {
    PyObject* raw = PyList_New(static_cast<Py_ssize_t>(items.size()));
    if (!raw) throw_current_py_error();
    PyRef owned(raw);
    for (std::size_t i = 0; i < items.size(); ++i) {
        PyList_SET_ITEM(raw, static_cast<Py_ssize_t>(i), items[i].to_python_new_ref());
    }
    return Value::from_stolen(owned.release());
}

inline Value make_tuple(const std::vector<Value>& items) {
    PyObject* raw = PyTuple_New(static_cast<Py_ssize_t>(items.size()));
    if (!raw) throw_current_py_error();
    PyRef owned(raw);
    for (std::size_t i = 0; i < items.size(); ++i) {
        PyTuple_SET_ITEM(raw, static_cast<Py_ssize_t>(i), items[i].to_python_new_ref());
    }
    return Value::from_stolen(owned.release());
}

inline Value make_set_from(const std::vector<Value>& items) {
    PyObject* raw = PySet_New(nullptr);
    if (!raw) throw_current_py_error();
    PyRef owned(raw);
    for (const auto& item : items) {
        PyRef elem(item.to_python_new_ref());
        if (PySet_Add(raw, elem.ptr) < 0) throw_current_py_error();
    }
    return Value::from_stolen(owned.release());
}

inline Value make_dict() {
    PyObject* raw = PyDict_New();
    if (!raw) throw_current_py_error();
    return Value::from_stolen(raw);
}

inline void dict_set_val(const Value& dict_val, const Value& key, const Value& val) {
    PyRef d(dict_val.to_python_new_ref());
    PyRef k(key.to_python_new_ref());
    PyRef v(val.to_python_new_ref());
    if (PyDict_SetItem(d.ptr, k.ptr, v.ptr) < 0) throw_current_py_error();
}

// ------------------------------------------------------------------ Native CPython Cell & Closure Types

struct AotCellObject {
    PyObject_HEAD
    Value* value;
    bool initialized;
};

inline int aot_cell_traverse(PyObject* self, visitproc visit, void* arg) {
    auto* cell = reinterpret_cast<AotCellObject*>(self);
    if (cell->value != nullptr && cell->value->tag == Value::Tag::PYOBJ) {
        Py_VISIT(cell->value->data.obj);
    }
    return 0;
}

inline int aot_cell_clear(PyObject* self) {
    auto* cell = reinterpret_cast<AotCellObject*>(self);
    if (cell->value != nullptr) {
        *cell->value = Value::nil();
    }
    cell->initialized = false;
    return 0;
}

inline void aot_cell_dealloc(PyObject* self) {
    PyObject_GC_UnTrack(self);
    auto* cell = reinterpret_cast<AotCellObject*>(self);
    Value* old_val = cell->value;
    cell->value = nullptr;
    delete old_val;
    Py_TYPE(self)->tp_free(self);
}

inline PyTypeObject& aot_cell_type() {
    static PyTypeObject type{};
    static bool ready = false;
    if (!ready) {
        type.ob_base = PyVarObject_HEAD_INIT(nullptr, 0)
        type.tp_name = "spacelang_aot.Cell";
        type.tp_basicsize = sizeof(AotCellObject);
        type.tp_dealloc = aot_cell_dealloc;
        type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC;
        type.tp_traverse = aot_cell_traverse;
        type.tp_clear = aot_cell_clear;
        if (PyType_Ready(&type) < 0) {
            throw_current_py_error();
        }
        ready = true;
    }
    return type;
}

inline Value make_cell_obj(Value val, bool init) {
    auto* cell = PyObject_GC_New(AotCellObject, &aot_cell_type());
    if (!cell) throw_current_py_error();
    cell->value = nullptr;
    cell->initialized = false;
    try {
        cell->value = new Value(std::move(val));
        cell->initialized = init;
    } catch (...) {
        PyObject_GC_Del(cell);
        throw;
    }
    PyObject_GC_Track(reinterpret_cast<PyObject*>(cell));
    return Value::from_stolen(reinterpret_cast<PyObject*>(cell));
}

inline Value cell_get(const Value& slot_val) {
    if (slot_val.tag == Value::Tag::PYOBJ && Py_TYPE(slot_val.data.obj) == &aot_cell_type()) {
        auto* cell = reinterpret_cast<AotCellObject*>(slot_val.data.obj);
        if (!cell->initialized) {
            PyErr_SetString(PyExc_UnboundLocalError, "cannot access free/local variable before assignment");
            throw_current_py_error();
        }
        return *cell->value;
    }
    return slot_val;
}

inline void cell_set(Value& slot_val, Value v) {
    if (slot_val.tag == Value::Tag::PYOBJ && Py_TYPE(slot_val.data.obj) == &aot_cell_type()) {
        auto* cell = reinterpret_cast<AotCellObject*>(slot_val.data.obj);
        *cell->value = std::move(v);
        cell->initialized = true;
    } else {
        slot_val = std::move(v);
    }
}

inline void cellify(Value& slot_val, bool& slot_init) {
    if (!slot_init || slot_val.tag != Value::Tag::PYOBJ || Py_TYPE(slot_val.data.obj) != &aot_cell_type()) {
        Value cur = slot_init ? slot_val : Value::nil();
        slot_val = make_cell_obj(std::move(cur), slot_init);
        slot_init = true;
    }
}

using TrampolineFn = Value (*)(const std::vector<Value>& args, const std::vector<Value>& cells);

struct AotClosureData {
    TrampolineFn fn = nullptr;
    std::vector<Value> cells;
    bool legacy = false;
    std::size_t legacy_arity = 0;
    std::vector<std::string> parameter_names;
    std::vector<std::pair<std::string, Value>> defaults;
    std::size_t positional_count = 0;
    std::size_t positional_only_count = 0;
    bool has_varargs = false;
    std::string vararg_name;
    bool has_kwargs = false;
    std::string kwarg_name;
    std::size_t active_calls = 0;
    bool pending_delete = false;
};

struct AotClosurePin {
    AotClosureData* data = nullptr;
    explicit AotClosurePin(AotClosureData* d) noexcept : data(d) {
        if (data != nullptr) ++data->active_calls;
    }
    ~AotClosurePin() {
        if (data != nullptr && --data->active_calls == 0 && data->pending_delete) {
            delete data;
        }
    }
    AotClosurePin(const AotClosurePin&) = delete;
    AotClosurePin& operator=(const AotClosurePin&) = delete;
};

struct AotClosureObject {
    PyObject_HEAD
    AotClosureData* data;
};

inline Value invoke_aot_closure_data(
    const AotClosureData& fn,
    const std::vector<Value>& positional,
    const std::vector<std::pair<std::string, Value>>& keywords
) {
    if (fn.legacy) {
        if (!keywords.empty()) {
            PyErr_SetString(PyExc_TypeError, "keyword arguments are unavailable for this legacy closure");
            throw_current_py_error();
        }
        if (positional.size() != fn.legacy_arity) {
            PyErr_Format(
                PyExc_TypeError,
                "expected %zu positional arguments, got %zu",
                fn.legacy_arity,
                positional.size()
            );
            throw_current_py_error();
        }
        return fn.fn(positional, fn.cells);
    }
    if (!fn.has_varargs && positional.size() > fn.positional_count) {
        PyErr_Format(
            PyExc_TypeError,
            "expected at most %zu positional arguments, got %zu",
            fn.positional_count,
            positional.size()
        );
        throw_current_py_error();
    }
    const std::size_t pcount = fn.parameter_names.size();
    std::vector<Value> bound(pcount);
    std::vector<bool> assigned(pcount, false);
    const std::size_t npos = std::min(positional.size(), fn.positional_count);
    for (std::size_t i = 0; i < npos; ++i) {
        bound[i] = positional[i];
        assigned[i] = true;
    }
    Value extra_kw = make_dict();
    for (const auto& kv : keywords) {
        std::size_t idx = pcount;
        for (std::size_t i = 0; i < pcount; ++i) {
            if (fn.parameter_names[i] == kv.first) {
                idx = i;
                break;
            }
        }
        if (idx == pcount || idx < fn.positional_only_count) {
            if (!fn.has_kwargs) {
                PyErr_Format(PyExc_TypeError, "unexpected keyword argument '%s'", kv.first.c_str());
                throw_current_py_error();
            }
            PyRef kw_key(PyUnicode_FromStringAndSize(kv.first.data(), static_cast<Py_ssize_t>(kv.first.size())));
            if (!kw_key.ptr) throw_current_py_error();
            const int exists = PyDict_Contains(extra_kw.data.obj, kw_key.ptr);
            if (exists < 0) throw_current_py_error();
            if (exists > 0) {
                PyErr_Format(PyExc_TypeError, "got multiple values for keyword argument '%s'", kv.first.c_str());
                throw_current_py_error();
            }
            PyRef kw_val(kv.second.to_python_new_ref());
            if (PyDict_SetItem(extra_kw.data.obj, kw_key.ptr, kw_val.ptr) < 0) throw_current_py_error();
            continue;
        }
        if (assigned[idx]) {
            PyErr_Format(PyExc_TypeError, "multiple values for argument '%s'", kv.first.c_str());
            throw_current_py_error();
        }
        bound[idx] = kv.second;
        assigned[idx] = true;
    }
    for (std::size_t i = 0; i < pcount; ++i) {
        if (!assigned[i]) {
            bool found_def = false;
            for (const auto& def : fn.defaults) {
                if (def.first == fn.parameter_names[i]) {
                    bound[i] = def.second;
                    found_def = true;
                    break;
                }
            }
            if (!found_def) {
                PyErr_Format(PyExc_TypeError, "missing required argument '%s'", fn.parameter_names[i].c_str());
                throw_current_py_error();
            }
        }
    }
    if (fn.has_varargs) {
        std::vector<Value> varargs(positional.begin() + static_cast<std::ptrdiff_t>(npos), positional.end());
        bound.push_back(sp::make_tuple(varargs));
    }
    if (fn.has_kwargs) {
        bound.push_back(std::move(extra_kw));
    }
    return fn.fn(bound, fn.cells);
}

inline int aot_closure_traverse(PyObject* self, visitproc visit, void* arg) {
    auto* cl = reinterpret_cast<AotClosureObject*>(self);
    if (cl->data != nullptr) {
        for (const auto& c : cl->data->cells) {
            if (c.tag == Value::Tag::PYOBJ) {
                Py_VISIT(c.data.obj);
            }
        }
        for (const auto& def : cl->data->defaults) {
            if (def.second.tag == Value::Tag::PYOBJ) {
                Py_VISIT(def.second.data.obj);
            }
        }
    }
    return 0;
}

inline int aot_closure_clear(PyObject* self) {
    auto* cl = reinterpret_cast<AotClosureObject*>(self);
    AotClosureData* old_data = cl->data;
    cl->data = nullptr;
    if (old_data != nullptr) {
        if (old_data->active_calls > 0) {
            old_data->pending_delete = true;
        } else {
            delete old_data;
        }
    }
    return 0;
}

inline void aot_closure_dealloc(PyObject* self) {
    PyObject_GC_UnTrack(self);
    auto* cl = reinterpret_cast<AotClosureObject*>(self);
    AotClosureData* old_data = cl->data;
    cl->data = nullptr;
    if (old_data != nullptr) {
        if (old_data->active_calls > 0) {
            old_data->pending_delete = true;
        } else {
            delete old_data;
        }
    }
    Py_TYPE(self)->tp_free(self);
}

inline PyObject* aot_closure_tp_call(PyObject* self, PyObject* args, PyObject* kwargs) {
    auto* cl = reinterpret_cast<AotClosureObject*>(self);
    if (cl->data == nullptr) {
        PyErr_SetString(PyExc_RuntimeError, "cannot call cleared closure");
        return nullptr;
    }
    PyRef keep_self(Py_NewRef(self));
    AotClosurePin pin(cl->data);
    TlsOverrideSaveRestore tls_guard;
    try {
        const Py_ssize_t nargs = PyTuple_GET_SIZE(args);
        std::vector<Value> pos;
        pos.reserve(static_cast<std::size_t>(nargs));
        for (Py_ssize_t i = 0; i < nargs; ++i) {
            pos.push_back(Value::from_borrowed(PyTuple_GET_ITEM(args, i)));
        }
        std::vector<std::pair<std::string, Value>> kws;
        if (kwargs != nullptr) {
            Py_ssize_t p = 0;
            PyObject* k = nullptr;
            PyObject* v = nullptr;
            while (PyDict_Next(kwargs, &p, &k, &v)) {
                Py_ssize_t klen = 0;
                const char* kstr = PyUnicode_AsUTF8AndSize(k, &klen);
                if (!kstr) throw_current_py_error();
                kws.emplace_back(std::string(kstr, static_cast<std::size_t>(klen)), Value::from_borrowed(v));
            }
        }
        Value res = invoke_aot_closure_data(*pin.data, pos, kws);
        PyException ov_exc;
        bool ov_base = false;
        if (consume_finally_override(ov_exc, ov_base)) {
            ov_exc.restore();
            return nullptr;
        }
        return res.to_python_new_ref();
    } catch (const Int64OverflowFallback&) {
        tls_jit_overflow_unwinding() = false;
        PyErr_SetString(PyExc_OverflowError, "int64 overflow in AOT closure call");
        return nullptr;
    } catch (const PyBaseException& exc) {
        PyException ov_exc;
        bool ov_base = false;
        if (consume_finally_override(ov_exc, ov_base)) ov_exc.restore();
        else exc.restore();
        return nullptr;
    } catch (const PyException& exc) {
        PyException ov_exc;
        bool ov_base = false;
        if (consume_finally_override(ov_exc, ov_base)) ov_exc.restore();
        else exc.restore();
        return nullptr;
    } catch (const std::exception& exc) {
        PyErr_SetString(PyExc_RuntimeError, exc.what());
        return nullptr;
    } catch (...) {
        tls_jit_overflow_unwinding() = false;
        PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in AOT closure call");
        return nullptr;
    }
}

inline PyTypeObject& aot_closure_type() {
    static PyTypeObject type{};
    static bool ready = false;
    if (!ready) {
        type.ob_base = PyVarObject_HEAD_INIT(nullptr, 0)
        type.tp_name = "spacelang_aot.Closure";
        type.tp_basicsize = sizeof(AotClosureObject);
        type.tp_dealloc = aot_closure_dealloc;
        type.tp_call = aot_closure_tp_call;
        type.tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC;
        type.tp_traverse = aot_closure_traverse;
        type.tp_clear = aot_closure_clear;
        if (PyType_Ready(&type) < 0) {
            throw_current_py_error();
        }
        ready = true;
    }
    return type;
}

inline Value make_closure_legacy(TrampolineFn fn, std::vector<Value> cells, std::size_t arity) {
    auto* cl = PyObject_GC_New(AotClosureObject, &aot_closure_type());
    if (!cl) throw_current_py_error();
    cl->data = nullptr;
    try {
        auto* data = new AotClosureData();
        data->fn = fn;
        data->cells = std::move(cells);
        data->legacy = true;
        data->legacy_arity = arity;
        cl->data = data;
    } catch (...) {
        PyObject_GC_Del(cl);
        throw;
    }
    PyObject_GC_Track(reinterpret_cast<PyObject*>(cl));
    return Value::from_stolen(reinterpret_cast<PyObject*>(cl));
}

inline Value make_closure(
    TrampolineFn fn,
    std::vector<Value> cells,
    std::vector<std::string> parameter_names,
    std::vector<std::pair<std::string, Value>> defaults,
    std::size_t positional_count,
    std::size_t positional_only_count,
    bool has_varargs,
    std::string vararg_name,
    bool has_kwargs,
    std::string kwarg_name
) {
    auto* cl = PyObject_GC_New(AotClosureObject, &aot_closure_type());
    if (!cl) throw_current_py_error();
    cl->data = nullptr;
    try {
        auto* data = new AotClosureData();
        data->fn = fn;
        data->cells = std::move(cells);
        data->legacy = false;
        data->parameter_names = std::move(parameter_names);
        data->defaults = std::move(defaults);
        data->positional_count = positional_count;
        data->positional_only_count = positional_only_count;
        data->has_varargs = has_varargs;
        data->vararg_name = std::move(vararg_name);
        data->has_kwargs = has_kwargs;
        data->kwarg_name = std::move(kwarg_name);
        cl->data = data;
    } catch (...) {
        PyObject_GC_Del(cl);
        throw;
    }
    PyObject_GC_Track(reinterpret_cast<PyObject*>(cl));
    return Value::from_stolen(reinterpret_cast<PyObject*>(cl));
}

// ------------------------------------------------------------------ Binary & Unary Ops (Bigint-promoting)

inline Value unary_invert(const Value& operand) {
    if (operand.tag == Value::Tag::INT) return Value::from_int(~operand.data.i);
    if (operand.tag == Value::Tag::BOOL) return Value::from_int(~static_cast<std::int64_t>(operand.data.b ? 1 : 0));
    PyRef o(operand.to_python_new_ref());
    PyObject* res = PyNumber_Invert(o.ptr);
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline Value binop(int op, const Value& left, const Value& right, bool fast_i64 = false) {
    if (op == 14 || op == 15) {
        bool identical = (left.tag == right.tag);
        if (identical) {
            switch (left.tag) {
                case Value::Tag::INT: identical = left.data.i == right.data.i; break;
                case Value::Tag::FLOAT:
                    identical = left.data.f == right.data.f && std::signbit(left.data.f) == std::signbit(right.data.f);
                    break;
                case Value::Tag::BOOL: identical = left.data.b == right.data.b; break;
                case Value::Tag::NONE: break;
                case Value::Tag::PYOBJ:
                    identical = left.data.obj == right.data.obj;
                    if (!identical && Py_TYPE(left.data.obj) == Py_TYPE(right.data.obj) && PyLong_CheckExact(left.data.obj)) {
                        const int eq = PyObject_RichCompareBool(left.data.obj, right.data.obj, Py_EQ);
                        if (eq < 0) throw_current_py_error();
                        identical = eq != 0;
                    }
                    break;
            }
        }
        return Value::from_bool(op == 14 ? identical : !identical);
    }

    if (left.tag == Value::Tag::INT && right.tag == Value::Tag::INT) {
        const std::int64_t a = left.data.i;
        const std::int64_t b = right.data.i;
        std::int64_t r = 0;
        switch (op) {
            case 1:
            case 23:
                if (fast_i64) return Value::from_int(add_fast(a, b));
                if (try_add_i64(a, b, r)) return Value::from_int(r);
                break;
            case 2:
            case 24:
                if (fast_i64) return Value::from_int(sub_fast(a, b));
                if (try_sub_i64(a, b, r)) return Value::from_int(r);
                break;
            case 3:
            case 25:
                if (fast_i64) return Value::from_int(mul_fast(a, b));
                if (try_mul_i64(a, b, r)) return Value::from_int(r);
                break;
            case 5:
            case 28:
                if (b != 0 && !(a == std::numeric_limits<std::int64_t>::min() && b == -1)) {
                    return Value::from_int(mod_i64(a, b));
                }
                break;
            case 6: return Value::from_bool(a == b);
            case 7: return Value::from_bool(a < b);
            case 8: return Value::from_bool(a > b);
            case 9: return Value::from_bool(a != b);
            case 10: return Value::from_bool(a <= b);
            case 11: return Value::from_bool(a >= b);
            case 16:
            case 27:
                if (b != 0 && !(a == std::numeric_limits<std::int64_t>::min() && b == -1)) {
                    return Value::from_int(floordiv_i64(a, b));
                }
                break;
            case 19:
            case 31:
                if (b >= 0) return Value::from_int(rshift_i64(a, b));
                break;
            case 20:
            case 32: return Value::from_int(a & b);
            case 21:
            case 33: return Value::from_int(a | b);
            case 22:
            case 34: return Value::from_int(a ^ b);
            default: break;
        }
    }

    PyRef lo(left.to_python_new_ref());
    PyRef ro(right.to_python_new_ref());
    PyObject* res = nullptr;
    switch (op) {
        case 1: res = PyNumber_Add(lo.ptr, ro.ptr); break;
        case 2: res = PyNumber_Subtract(lo.ptr, ro.ptr); break;
        case 3: res = PyNumber_Multiply(lo.ptr, ro.ptr); break;
        case 4: res = PyNumber_TrueDivide(lo.ptr, ro.ptr); break;
        case 5: res = PyNumber_Remainder(lo.ptr, ro.ptr); break;
        case 6: res = PyObject_RichCompare(lo.ptr, ro.ptr, Py_EQ); break;
        case 7: res = PyObject_RichCompare(lo.ptr, ro.ptr, Py_LT); break;
        case 8: res = PyObject_RichCompare(lo.ptr, ro.ptr, Py_GT); break;
        case 9: res = PyObject_RichCompare(lo.ptr, ro.ptr, Py_NE); break;
        case 10: res = PyObject_RichCompare(lo.ptr, ro.ptr, Py_LE); break;
        case 11: res = PyObject_RichCompare(lo.ptr, ro.ptr, Py_GE); break;
        case 12:
        case 13: {
            const int c = PySequence_Contains(ro.ptr, lo.ptr);
            if (c < 0) throw_current_py_error();
            return Value::from_bool(op == 12 ? (c != 0) : (c == 0));
        }
        case 16: res = PyNumber_FloorDivide(lo.ptr, ro.ptr); break;
        case 17: res = PyNumber_Power(lo.ptr, ro.ptr, Py_None); break;
        case 18: res = PyNumber_Lshift(lo.ptr, ro.ptr); break;
        case 19: res = PyNumber_Rshift(lo.ptr, ro.ptr); break;
        case 20: res = PyNumber_And(lo.ptr, ro.ptr); break;
        case 21: res = PyNumber_Or(lo.ptr, ro.ptr); break;
        case 22: res = PyNumber_Xor(lo.ptr, ro.ptr); break;
        case 23: res = PyNumber_InPlaceAdd(lo.ptr, ro.ptr); break;
        case 24: res = PyNumber_InPlaceSubtract(lo.ptr, ro.ptr); break;
        case 25: res = PyNumber_InPlaceMultiply(lo.ptr, ro.ptr); break;
        case 26: res = PyNumber_InPlaceTrueDivide(lo.ptr, ro.ptr); break;
        case 27: res = PyNumber_InPlaceFloorDivide(lo.ptr, ro.ptr); break;
        case 28: res = PyNumber_InPlaceRemainder(lo.ptr, ro.ptr); break;
        case 29: res = PyNumber_InPlacePower(lo.ptr, ro.ptr, Py_None); break;
        case 30: res = PyNumber_InPlaceLshift(lo.ptr, ro.ptr); break;
        case 31: res = PyNumber_InPlaceRshift(lo.ptr, ro.ptr); break;
        case 32: res = PyNumber_InPlaceAnd(lo.ptr, ro.ptr); break;
        case 33: res = PyNumber_InPlaceOr(lo.ptr, ro.ptr); break;
        case 34: res = PyNumber_InPlaceXor(lo.ptr, ro.ptr); break;
        default: throw_error("unsupported binary op id");
    }
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

// ------------------------------------------------------------------ CPython Builtins, Methods, Calls & Ops

inline std::array<PyObject*, 31>& builtin_cache() noexcept {
    static std::array<PyObject*, 31> cache{};
    return cache;
}

inline PyObject*& do_import_cache() noexcept {
    static PyObject* fn = nullptr;
    return fn;
}

inline PyObject*& std_mod_cache() noexcept {
    static PyObject* mod = nullptr;
    return mod;
}

inline void clear_runtime_caches() noexcept {
    for (PyObject*& obj : builtin_cache()) {
        Py_CLEAR(obj);
    }
    Py_CLEAR(do_import_cache());
    Py_CLEAR(std_mod_cache());
}

inline PyObject* resolve_builtin(int id) {
    auto& cache = builtin_cache();
    if (id < 0 || id >= 31) {
        PyErr_Format(PyExc_RuntimeError, "undefined builtin id %d", id);
        throw_current_py_error();
    }
    if (cache[static_cast<std::size_t>(id)] != nullptr) {
        return cache[static_cast<std::size_t>(id)];
    }
    if (id < 17) {
        static const char* const names[17] = {
            "print", "input", "len", "int", "float", "str", "bool", "abs",
            "range", "type", "open", "getattr", "setattr", "callable", "repr", "isinstance", "set",
        };
        PyRef mod(PyImport_ImportModule("builtins"));
        if (!mod.ptr) throw_current_py_error();
        PyObject* fn = PyObject_GetAttrString(mod.ptr, names[id]);
        if (!fn) throw_current_py_error();
        cache[static_cast<std::size_t>(id)] = fn;
        return fn;
    }
    static constexpr std::pair<const char*, const char*> mod_builtins[14] = {
        {"math", "sqrt"}, {"math", "sin"}, {"math", "cos"}, {"math", "tan"},
        {"math", "floor"}, {"math", "ceil"}, {"math", "fabs"}, {"math", "exp"}, {"math", "log"},
        {"random", "random"}, {"random", "randint"},
        {"os", "system"}, {"re", "compile"}, {"sys", "exit"},
    };
    const auto& spec = mod_builtins[id - 17];
    PyRef mod(PyImport_ImportModule(spec.first));
    if (!mod.ptr) throw_current_py_error();
    PyObject* fn = PyObject_GetAttrString(mod.ptr, spec.second);
    if (!fn) throw_current_py_error();
    cache[static_cast<std::size_t>(id)] = fn;
    return fn;
}

inline Value call_py_callable(
    PyObject* callable,
    const std::vector<Value>& args,
    const std::vector<std::pair<std::string, Value>>& kwargs = {}
) {
    if (kwargs.empty()) {
        const std::size_t nargs = args.size();
        VectorcallBuf vbuf(nargs + 1);
        for (std::size_t i = 0; i < nargs; ++i) {
            vbuf.buf[1 + i] = args[i].to_python_new_ref();
            vbuf.owned_end = 2 + i;
        }
        PyObject* res = PyObject_Vectorcall(
            callable,
            vbuf.buf + 1,
            nargs | PY_VECTORCALL_ARGUMENTS_OFFSET,
            nullptr
        );
        if (!res) throw_current_py_error();
        return Value::from_stolen(res);
    }
    PyRef pos_tuple(PyTuple_New(static_cast<Py_ssize_t>(args.size())));
    if (!pos_tuple.ptr) throw_current_py_error();
    for (std::size_t i = 0; i < args.size(); ++i) {
        PyTuple_SET_ITEM(pos_tuple.ptr, static_cast<Py_ssize_t>(i), args[i].to_python_new_ref());
    }
    PyRef kw_dict(PyDict_New());
    if (!kw_dict.ptr) throw_current_py_error();
    for (const auto& kv : kwargs) {
        PyRef key(PyUnicode_FromStringAndSize(kv.first.data(), static_cast<Py_ssize_t>(kv.first.size())));
        if (!key.ptr) throw_current_py_error();
        const int exists = PyDict_Contains(kw_dict.ptr, key.ptr);
        if (exists < 0) throw_current_py_error();
        if (exists > 0) {
            PyErr_Format(PyExc_TypeError, "got multiple values for keyword argument '%s'", kv.first.c_str());
            throw_current_py_error();
        }
        PyRef val(kv.second.to_python_new_ref());
        if (PyDict_SetItem(kw_dict.ptr, key.ptr, val.ptr) < 0) throw_current_py_error();
    }
    PyObject* res = PyObject_Call(callable, pos_tuple.ptr, kw_dict.ptr);
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline Value call_builtin(
    int id,
    const std::vector<Value>& args,
    const std::vector<std::pair<std::string, Value>>& kwargs = {}
) {
    return call_py_callable(resolve_builtin(id), args, kwargs);
}

inline Value call_builtin_ex(int id, const Value& pos_list, const Value& kw_dict) {
    PyRef pos(pos_list.to_python_new_ref());
    PyRef kw(kw_dict.to_python_new_ref());
    if (!PyList_Check(pos.ptr) || !PyDict_Check(kw.ptr)) {
        PyErr_SetString(PyExc_TypeError, "invalid expanded call arguments");
        throw_current_py_error();
    }
    PyRef tup(PyList_AsTuple(pos.ptr));
    if (!tup.ptr) throw_current_py_error();
    PyObject* res = PyObject_Call(resolve_builtin(id), tup.ptr, kw.ptr);
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline Value call_obj(
    const Value& callee,
    const std::vector<Value>& args,
    const std::vector<std::pair<std::string, Value>>& kwargs = {}
) {
    if (callee.tag == Value::Tag::PYOBJ && Py_TYPE(callee.data.obj) == &aot_closure_type()) {
        PyRef keep_callee(Py_NewRef(callee.data.obj));
        auto* cl = reinterpret_cast<AotClosureObject*>(keep_callee.ptr);
        if (!cl->data) {
            PyErr_SetString(PyExc_RuntimeError, "cannot call cleared closure");
            throw_current_py_error();
        }
        AotClosurePin pin(cl->data);
        return invoke_aot_closure_data(*pin.data, args, kwargs);
    }
    PyRef fn(callee.to_python_new_ref());
    return call_py_callable(fn.ptr, args, kwargs);
}

inline Value call_obj_ex(const Value& callee, const Value& pos_list, const Value& kw_dict) {
    PyRef fn(callee.to_python_new_ref());
    PyRef pos(pos_list.to_python_new_ref());
    PyRef kw(kw_dict.to_python_new_ref());
    if (!PyList_Check(pos.ptr) || !PyDict_Check(kw.ptr)) {
        PyErr_SetString(PyExc_TypeError, "invalid expanded call arguments");
        throw_current_py_error();
    }
    PyRef tup(PyList_AsTuple(pos.ptr));
    if (!tup.ptr) throw_current_py_error();
    PyObject* res = PyObject_Call(fn.ptr, tup.ptr, kw.ptr);
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline PyObject* intern_str(const char* data, std::size_t len) {
    PyObject* raw = PyUnicode_FromStringAndSize(data, static_cast<Py_ssize_t>(len));
    if (!raw) throw_current_py_error();
    PyUnicode_InternInPlace(&raw);
    return raw;
}

inline PyObject* intern_slot(PyObject*& slot, const std::string& name) {
    if (slot == nullptr) {
        slot = intern_str(name.data(), name.size());
    }
    return slot;
}

inline Value call_method_interned(const Value& recv, PyObject* mname, const std::vector<Value>& args) {
    const std::size_t nargs = args.size();
    VectorcallBuf vbuf(nargs + 2);
    vbuf.buf[1] = recv.to_python_new_ref();
    vbuf.owned_end = 2;
    for (std::size_t i = 0; i < nargs; ++i) {
        vbuf.buf[2 + i] = args[i].to_python_new_ref();
        vbuf.owned_end = 3 + i;
    }
    PyObject* res = PyObject_VectorcallMethod(
        mname,
        vbuf.buf + 1,
        (nargs + 1) | PY_VECTORCALL_ARGUMENTS_OFFSET,
        nullptr
    );
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline Value call_method1_interned(const Value& recv, PyObject* mname, const Value& arg0) {
    PyRef r(recv.to_python_new_ref());
    PyRef a(arg0.to_python_new_ref());
    PyObject* buf[3] = {nullptr, r.ptr, a.ptr};
    PyObject* res = PyObject_VectorcallMethod(
        mname,
        buf + 1,
        2 | PY_VECTORCALL_ARGUMENTS_OFFSET,
        nullptr
    );
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline Value call_method(const Value& recv, const std::string& method, const std::vector<Value>& args) {
    PyRef mname(PyUnicode_FromStringAndSize(method.data(), static_cast<Py_ssize_t>(method.size())));
    if (!mname.ptr) throw_current_py_error();
    return call_method_interned(recv, mname.ptr, args);
}

inline Value get_attr(const Value& recv, const std::string& attr) {
    PyRef o(recv.to_python_new_ref());
    PyRef aname(PyUnicode_FromStringAndSize(attr.data(), static_cast<Py_ssize_t>(attr.size())));
    if (!aname.ptr) throw_current_py_error();
    PyObject* res = PyObject_GetAttr(o.ptr, aname.ptr);
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline void store_attr(const Value& recv, const std::string& attr, const Value& val) {
    PyRef o(recv.to_python_new_ref());
    PyRef aname(PyUnicode_FromStringAndSize(attr.data(), static_cast<Py_ssize_t>(attr.size())));
    if (!aname.ptr) throw_current_py_error();
    PyRef v(val.to_python_new_ref());
    if (PyObject_SetAttr(o.ptr, aname.ptr, v.ptr) < 0) throw_current_py_error();
}

inline Value index_get(const Value& obj, const Value& key) {
    if (obj.tag == Value::Tag::PYOBJ && key.tag == Value::Tag::INT) {
        if (PyList_CheckExact(obj.data.obj)) {
            const Py_ssize_t len = PyList_GET_SIZE(obj.data.obj);
            std::int64_t idx = key.data.i;
            if (idx < 0 && idx >= -len) idx += len;
            if (idx >= 0 && idx < len) {
                return Value::from_borrowed(PyList_GET_ITEM(obj.data.obj, static_cast<Py_ssize_t>(idx)));
            }
        } else if (PyTuple_CheckExact(obj.data.obj)) {
            const Py_ssize_t len = PyTuple_GET_SIZE(obj.data.obj);
            std::int64_t idx = key.data.i;
            if (idx < 0 && idx >= -len) idx += len;
            if (idx >= 0 && idx < len) {
                return Value::from_borrowed(PyTuple_GET_ITEM(obj.data.obj, static_cast<Py_ssize_t>(idx)));
            }
        }
    }
    PyRef o(obj.to_python_new_ref());
    PyRef k(key.to_python_new_ref());
    PyObject* res = PyObject_GetItem(o.ptr, k.ptr);
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

inline void index_set(const Value& obj, const Value& key, const Value& val) {
    PyRef o(obj.to_python_new_ref());
    PyRef k(key.to_python_new_ref());
    PyRef v(val.to_python_new_ref());
    if (PyObject_SetItem(o.ptr, k.ptr, v.ptr) < 0) throw_current_py_error();
}

inline Value build_slice(const Value& lo, const Value& hi, const Value& st) {
    PyRef a(lo.to_python_new_ref());
    PyRef b(hi.to_python_new_ref());
    PyRef c(st.to_python_new_ref());
    PyObject* s = PySlice_New(a.ptr, b.ptr, c.ptr);
    if (!s) throw_current_py_error();
    return Value::from_stolen(s);
}

inline Value get_iter(const Value& iterable) {
    PyRef o(iterable.to_python_new_ref());
    PyObject* it = PyObject_GetIter(o.ptr);
    if (!it) throw_current_py_error();
    return Value::from_stolen(it);
}

inline bool iter_next(const Value& iter_val, Value& out) {
    if (iter_val.tag != Value::Tag::PYOBJ || !PyIter_Check(iter_val.data.obj)) {
        PyErr_SetString(PyExc_TypeError, "FOR_ITER target is not an iterator");
        throw_current_py_error();
    }
    PyObject* item = PyIter_Next(iter_val.data.obj);
    if (!item) {
        if (PyErr_Occurred()) throw_current_py_error();
        return false;
    }
    out = Value::from_stolen(item);
    return true;
}

inline std::vector<Value> unpack_sequence(const Value& iterable, std::size_t count) {
    Value it = get_iter(iterable);
    std::vector<Value> out;
    out.reserve(count);
    Value item;
    for (std::size_t i = 0; i < count; ++i) {
        if (!iter_next(it, item)) {
            PyErr_Format(PyExc_ValueError, "not enough values to unpack (expected %zu, got %zu)", count, i);
            throw_current_py_error();
        }
        out.push_back(std::move(item));
    }
    if (iter_next(it, item)) {
        PyErr_Format(PyExc_ValueError, "too many values to unpack (expected %zu)", count);
        throw_current_py_error();
    }
    return out;
}

inline Value list_extend(const Value& target, const Value& iterable) {
    PyRef t(target.to_python_new_ref());
    PyRef it(iterable.to_python_new_ref());
    if (!PyList_Check(t.ptr)) {
        PyErr_SetString(PyExc_TypeError, "LIST_EXTEND target must be a list");
        throw_current_py_error();
    }
    PyObject* res = PyObject_CallMethod(t.ptr, "extend", "O", it.ptr);
    if (!res) throw_current_py_error();
    Py_DECREF(res);
    return target;
}

inline Value dict_update(const Value& target, const Value& mapping, bool strict_keywords) {
    PyRef t(target.to_python_new_ref());
    PyRef m(mapping.to_python_new_ref());
    if (!PyDict_Check(t.ptr)) {
        PyErr_SetString(PyExc_TypeError, "dict update target must be a dict");
        throw_current_py_error();
    }
    PyRef keys(PyMapping_Keys(m.ptr));
    if (!keys.ptr) throw_current_py_error();
    PyRef kit(PyObject_GetIter(keys.ptr));
    if (!kit.ptr) throw_current_py_error();
    while (PyObject* k_raw = PyIter_Next(kit.ptr)) {
        PyRef k(k_raw);
        if (strict_keywords) {
            if (!PyUnicode_Check(k.ptr)) {
                PyErr_SetString(PyExc_TypeError, "keywords must be strings");
                throw_current_py_error();
            }
            const int contains = PyDict_Contains(t.ptr, k.ptr);
            if (contains < 0) throw_current_py_error();
            if (contains == 1) {
                PyErr_SetString(PyExc_TypeError, "got multiple values for keyword argument");
                throw_current_py_error();
            }
        }
        PyRef v(PyObject_GetItem(m.ptr, k.ptr));
        if (!v.ptr) throw_current_py_error();
        if (PyDict_SetItem(t.ptr, k.ptr, v.ptr) < 0) throw_current_py_error();
    }
    if (PyErr_Occurred()) throw_current_py_error();
    return target;
}

inline Value concat_values(const std::vector<Value>& parts) {
    if (parts.empty()) return make_str("");
    PyRef first(parts[0].to_python_new_ref());
    if (PyUnicode_Check(first.ptr)) {
        PyRef lst(PyList_New(static_cast<Py_ssize_t>(parts.size())));
        if (!lst.ptr) throw_current_py_error();
        for (std::size_t i = 0; i < parts.size(); ++i) {
            PyObject* p = parts[i].to_python_new_ref();
            if (!PyUnicode_Check(p)) {
                Py_DECREF(p);
                PyErr_SetString(PyExc_TypeError, "Concat requires homogeneous types");
                throw_current_py_error();
            }
            PyList_SET_ITEM(lst.ptr, static_cast<Py_ssize_t>(i), p);
        }
        PyRef sep(PyUnicode_FromString(""));
        if (!sep.ptr) throw_current_py_error();
        PyObject* res = PyUnicode_Join(sep.ptr, lst.ptr);
        if (!res) throw_current_py_error();
        return Value::from_stolen(res);
    }
    if (PyBytes_Check(first.ptr) || PyByteArray_Check(first.ptr)) {
        const bool is_bytearray = PyByteArray_Check(first.ptr) != 0;
        PyRef lst(PyList_New(static_cast<Py_ssize_t>(parts.size())));
        if (!lst.ptr) throw_current_py_error();
        for (std::size_t i = 0; i < parts.size(); ++i) {
            PyObject* p = parts[i].to_python_new_ref();
            const bool ok_type = is_bytearray ? (PyByteArray_Check(p) != 0) : (PyBytes_Check(p) != 0);
            if (!ok_type) {
                Py_DECREF(p);
                PyErr_SetString(PyExc_TypeError, "Concat requires homogeneous types");
                throw_current_py_error();
            }
            PyList_SET_ITEM(lst.ptr, static_cast<Py_ssize_t>(i), p);
        }
        PyRef sep(is_bytearray ? PyByteArray_FromStringAndSize("", 0) : PyBytes_FromString(""));
        if (!sep.ptr) throw_current_py_error();
        PyObject* res = PyObject_CallMethod(sep.ptr, "join", "O", lst.ptr);
        if (!res) throw_current_py_error();
        return Value::from_stolen(res);
    }
    if (PyList_Check(first.ptr) || PyTuple_Check(first.ptr)) {
        const bool is_list = PyList_Check(first.ptr) != 0;
        PyRef out(PyList_New(0));
        if (!out.ptr) throw_current_py_error();
        for (const auto& part : parts) {
            PyRef p(part.to_python_new_ref());
            if ((is_list && !PyList_Check(p.ptr)) || (!is_list && !PyTuple_Check(p.ptr))) {
                PyErr_SetString(PyExc_TypeError, "Concat requires homogeneous types");
                throw_current_py_error();
            }
            PyObject* r = PyObject_CallMethod(out.ptr, "extend", "O", p.ptr);
            if (!r) throw_current_py_error();
            Py_DECREF(r);
        }
        if (is_list) return Value::from_stolen(out.release());
        PyObject* tup = PyList_AsTuple(out.ptr);
        if (!tup) throw_current_py_error();
        return Value::from_stolen(tup);
    }
    PyErr_SetString(PyExc_TypeError, "Concat requires homogeneous types");
    throw_current_py_error();
}

inline Value import_module(int mod_id, PyObject* globals_dict) {
    PyObject*& do_import_fn = do_import_cache();
    if (!do_import_fn) {
        PyRef mod(PyImport_ImportModule("spacelang.modules"));
        if (!mod.ptr) throw_current_py_error();
        do_import_fn = PyObject_GetAttrString(mod.ptr, "do_import");
        if (!do_import_fn) throw_current_py_error();
    }
    PyRef mid(PyLong_FromLong(mod_id));
    if (!mid.ptr) throw_current_py_error();
    PyObject* vargs[2] = {mid.ptr, globals_dict};
    PyObject* res = PyObject_Vectorcall(do_import_fn, vargs, 2, nullptr);
    if (!res) throw_current_py_error();
    return Value::from_stolen(res);
}

[[noreturn]] inline void raise_value(const Value& exc_val) {
    PyRef obj(exc_val.to_python_new_ref());
    if (!PyExceptionInstance_Check(obj.ptr)) {
        PyRef s(PyObject_Str(obj.ptr));
        if (!s.ptr) throw_current_py_error();
        const char* msg = PyUnicode_AsUTF8(s.ptr);
        if (!msg) throw_current_py_error();
        PyErr_SetString(PyExc_RuntimeError, msg);
    } else {
        PyErr_SetObject(reinterpret_cast<PyObject*>(Py_TYPE(obj.ptr)), obj.ptr);
    }
    throw_current_py_error();
}

// ------------------------------------------------------------------ @jit Buffer Spans, RAII Guards & Intrinsics

inline std::int64_t as_i64_jit_checked(const Value& v) {
    if (v.tag == Value::Tag::INT) return v.data.i;
    if (v.tag == Value::Tag::BOOL) return v.data.b ? 1 : 0;
    PyRef obj(v.to_python_new_ref());
    int overflow = 0;
    const long long out = PyLong_AsLongLongAndOverflow(obj.ptr, &overflow);
    if (overflow != 0) [[unlikely]] {
        throw_jit_overflow_fallback();
    }
    if (out == -1 && PyErr_Occurred()) [[unlikely]] {
        throw_current_py_error();
    }
    return static_cast<std::int64_t>(out);
}

template <typename T>
struct BufSpan {
    T* ptr = nullptr;
    std::size_t len = 0;
    PyObject* py_obj = nullptr;
    bool writable = true;
    bool owns_ref = false;
    bool caller_owned = false;

    BufSpan() noexcept = default;
    BufSpan(
        T* p,
        std::size_t n,
        PyObject* obj,
        bool is_writable,
        bool take_ownership = false,
        bool is_caller_owned = false
    ) noexcept
        : ptr(p),
          len(n),
          py_obj(obj),
          writable(is_writable),
          owns_ref(take_ownership),
          caller_owned(is_caller_owned) {}

    // Complete Rule of Five: borrowed spans (`owns_ref == false`) do zero refcount ops;
    // owned spans (`owns_ref == true`) manage a strong PyObject* reference safely.
    BufSpan(const BufSpan& other) noexcept
        : ptr(other.ptr),
          len(other.len),
          py_obj(other.py_obj),
          writable(other.writable),
          owns_ref(other.owns_ref),
          caller_owned(other.caller_owned) {
        if (owns_ref && py_obj != nullptr) {
            Py_INCREF(py_obj);
        }
    }

    BufSpan(BufSpan&& other) noexcept
        : ptr(other.ptr),
          len(other.len),
          py_obj(other.py_obj),
          writable(other.writable),
          owns_ref(other.owns_ref),
          caller_owned(other.caller_owned) {
        other.ptr = nullptr;
        other.len = 0;
        other.py_obj = nullptr;
        other.writable = true;
        other.owns_ref = false;
        other.caller_owned = false;
    }

    BufSpan& operator=(const BufSpan& other) noexcept {
        if (this == &other) return *this;
        if (py_obj == other.py_obj && owns_ref == other.owns_ref) {
            ptr = other.ptr;
            len = other.len;
            writable = other.writable;
            caller_owned = other.caller_owned;
            return *this;
        }
        PyObject* old_owned = owns_ref ? py_obj : nullptr;
        if (other.owns_ref && other.py_obj != nullptr) {
            Py_INCREF(other.py_obj);
        }
        ptr = other.ptr;
        len = other.len;
        py_obj = other.py_obj;
        writable = other.writable;
        owns_ref = other.owns_ref;
        caller_owned = other.caller_owned;
        if (old_owned != nullptr && Py_IsInitialized()) {
            Py_DECREF(old_owned);
        }
        return *this;
    }

    BufSpan& operator=(BufSpan&& other) noexcept {
        if (this == &other) return *this;
        PyObject* old_owned = owns_ref ? py_obj : nullptr;
        ptr = other.ptr;
        len = other.len;
        py_obj = other.py_obj;
        writable = other.writable;
        owns_ref = other.owns_ref;
        caller_owned = other.caller_owned;
        other.ptr = nullptr;
        other.len = 0;
        other.py_obj = nullptr;
        other.writable = true;
        other.owns_ref = false;
        other.caller_owned = false;
        if (old_owned != nullptr && Py_IsInitialized()) {
            Py_DECREF(old_owned);
        }
        return *this;
    }

    ~BufSpan() noexcept {
        if (owns_ref && py_obj != nullptr && Py_IsInitialized()) {
            PyObject* old = py_obj;
            py_obj = nullptr;
            owns_ref = false;
            Py_DECREF(old);
        }
    }

    [[nodiscard]] PyObject* to_python_new_ref() const noexcept {
        PyObject* out = py_obj != nullptr ? py_obj : Py_None;
        Py_INCREF(out);
        return out;
    }

    [[nodiscard]] PyObject* release_or_incref() noexcept {
        if (py_obj == nullptr) {
            Py_INCREF(Py_None);
            return Py_None;
        }
        PyObject* out = py_obj;
        if (owns_ref) {
            ptr = nullptr;
            len = 0;
            py_obj = nullptr;
            owns_ref = false;
            caller_owned = false;
            return out;
        }
        Py_INCREF(out);
        return out;
    }

    [[nodiscard]] constexpr std::span<T> as_span() const noexcept { return {ptr, len}; }
    [[nodiscard]] constexpr std::span<const T> as_cspan() const noexcept { return {ptr, len}; }
};

template <typename T>
inline Value box_buf(const BufSpan<T>& s) noexcept {
    return Value::from_stolen(s.to_python_new_ref());
}

template <typename T>
inline Value box_buf(BufSpan<T>&& s) noexcept {
    return Value::from_stolen(s.release_or_incref());
}

template <typename T>
inline std::int64_t buf_len(const BufSpan<T>& s) noexcept {
    return static_cast<std::int64_t>(s.len);
}

template <typename T>
inline std::int64_t buf_len(const std::vector<T>& v) noexcept {
    return static_cast<std::int64_t>(v.size());
}

template <typename T>
inline T* buf_data(const BufSpan<T>& s) noexcept {
    return s.ptr;
}

template <typename T>
inline T* buf_data(std::vector<T>& v) noexcept {
    return v.data();
}

template <typename T>
inline const T* buf_data(const std::vector<T>& v) noexcept {
    return v.data();
}

template <typename T>
inline bool buf_truthy(const BufSpan<T>& s) noexcept {
    return s.len != 0;
}

template <typename T>
inline bool buf_truthy(const std::vector<T>& v) noexcept {
    return !v.empty();
}

template <typename T>
inline BufSpan<T> unbox_buf_owned_from_pyref(
    const SpStdCAPI* capi,
    PyObject* owned_obj,
    bool is_caller_owned = true
) {
    if (owned_obj == nullptr) [[unlikely]] throw_current_py_error();
    if (capi == nullptr) [[unlikely]] {
        Py_DECREF(owned_obj);
        PyErr_SetString(PyExc_RuntimeError, "spacelang._spacelang_std C-API unavailable");
        throw_current_py_error();
    }
    T* p = nullptr;
    Py_ssize_t n = 0;
    int ok = 0;
    if constexpr (std::is_same_v<T, std::int64_t>) {
        ok = capi->int_data(owned_obj, &p, &n);
    } else if constexpr (std::is_same_v<T, double>) {
        ok = capi->float_data(owned_obj, &p, &n);
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        ok = capi->byte_data(owned_obj, &p, &n);
    }
    if (!ok) [[unlikely]] {
        Py_DECREF(owned_obj);
        PyErr_SetString(PyExc_TypeError, "expected spacelang.std typed buffer");
        throw_current_py_error();
    }
    return BufSpan<T>{p, static_cast<std::size_t>(n), owned_obj, true, /*take_ownership=*/true, is_caller_owned};
}

template <typename T>
inline BufSpan<T> unbox_buf_owned(const SpStdCAPI* capi, const Value& v) {
    return unbox_buf_owned_from_pyref<T>(capi, v.to_python_new_ref(), /*is_caller_owned=*/true);
}

template <typename T>
inline PyObject* std_type_object(const SpStdCAPI* capi) {
    if (capi == nullptr) [[unlikely]] {
        PyErr_SetString(PyExc_RuntimeError, "spacelang._spacelang_std C-API unavailable");
        throw_current_py_error();
    }
    if constexpr (std::is_same_v<T, std::int64_t>) {
        return reinterpret_cast<PyObject*>(capi->int_array_type);
    } else if constexpr (std::is_same_v<T, double>) {
        return reinterpret_cast<PyObject*>(capi->float_array_type);
    } else {
        return reinterpret_cast<PyObject*>(capi->byte_buffer_type);
    }
}

template <typename T>
inline BufSpan<T> make_owned_buf_empty(const SpStdCAPI* capi) {
    PyObject* tp = std_type_object<T>(capi);
    PyObject* raw = PyObject_Vectorcall(tp, nullptr, 0, nullptr);
    return unbox_buf_owned_from_pyref<T>(capi, raw, /*is_caller_owned=*/false);
}

template <typename T>
inline BufSpan<T> make_owned_buf_n(const SpStdCAPI* capi, std::int64_t n) {
    PyObject* tp = std_type_object<T>(capi);
    PyRef n_obj(PyLong_FromLongLong(n));
    if (!n_obj.ptr) [[unlikely]] throw_current_py_error();
    PyObject* vargs[1] = {n_obj.ptr};
    PyObject* raw = PyObject_Vectorcall(tp, vargs, 1, nullptr);
    return unbox_buf_owned_from_pyref<T>(capi, raw, /*is_caller_owned=*/false);
}

template <typename T, typename FillT>
inline BufSpan<T> make_owned_buf_fill(const SpStdCAPI* capi, std::int64_t n, FillT fill) {
    PyObject* tp = std_type_object<T>(capi);
    PyRef n_obj(PyLong_FromLongLong(n));
    if (!n_obj.ptr) [[unlikely]] throw_current_py_error();
    PyRef f_obj([&]() -> PyObject* {
        if constexpr (std::is_same_v<FillT, double>) {
            return PyFloat_FromDouble(fill);
        } else {
            return PyLong_FromLongLong(static_cast<long long>(fill));
        }
    }());
    if (!f_obj.ptr) [[unlikely]] throw_current_py_error();
    PyObject* vargs[2] = {n_obj.ptr, f_obj.ptr};
    PyObject* raw = PyObject_Vectorcall(tp, vargs, 2, nullptr);
    return unbox_buf_owned_from_pyref<T>(capi, raw, /*is_caller_owned=*/false);
}

template <typename T>
inline BufSpan<T> make_owned_buf_any(const SpStdCAPI* capi, const std::vector<Value>& args) {
    PyObject* tp = std_type_object<T>(capi);
    std::vector<PyRef> owned;
    owned.reserve(args.size());
    std::vector<PyObject*> vargs;
    vargs.reserve(args.size());
    for (const auto& a : args) {
        owned.emplace_back(a.to_python_new_ref());
        vargs.push_back(owned.back().ptr);
    }
    PyObject* raw = PyObject_Vectorcall(
        tp,
        vargs.empty() ? nullptr : vargs.data(),
        static_cast<Py_ssize_t>(vargs.size()),
        nullptr
    );
    return unbox_buf_owned_from_pyref<T>(capi, raw, /*is_caller_owned=*/false);
}

template <typename T>
inline std::vector<T> list_make_fill(std::int64_t n, T val) {
    if (n <= 0) return {};
    try {
        return std::vector<T>(static_cast<std::size_t>(n), val);
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        throw_current_py_error();
    }
}

template <typename T>
inline T buf_get_checked(const std::vector<T>& v, std::int64_t idx) {
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] {
        PyErr_SetString(PyExc_IndexError, "list index out of range");
        throw_current_py_error();
    }
    return v[static_cast<std::size_t>(idx)];
}

template <typename T>
inline T buf_get_unchecked(const std::vector<T>& v, std::int64_t idx) noexcept {
    return v[static_cast<std::size_t>(idx)];
}

template <typename T>
inline void buf_set_checked(std::vector<T>& v, std::int64_t idx, T val) {
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] {
        PyErr_SetString(PyExc_IndexError, "list assignment index out of range");
        throw_current_py_error();
    }
    v[static_cast<std::size_t>(idx)] = val;
}

template <typename T>
inline void buf_set_unchecked(std::vector<T>& v, std::int64_t idx, T val) noexcept {
    v[static_cast<std::size_t>(idx)] = val;
}

template <typename T>
inline void buf_append(std::vector<T>& v, T val) {
    try {
        v.push_back(val);
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
        throw_current_py_error();
    }
}

template <typename T>
inline T buf_pop(std::vector<T>& v) {
    if (v.empty()) [[unlikely]] {
        PyErr_SetString(PyExc_IndexError, "pop from empty list");
        throw_current_py_error();
    }
    const T out = v.back();
    v.pop_back();
    return out;
}

template <typename T>
inline void buf_clear(std::vector<T>& v) noexcept {
    v.clear();
}

struct BufIterState {
    std::size_t idx = 0;
    std::size_t len = 0;
};

// Function-scoped idempotent RAII export lock for `unboxed_buf_loops` and BCE loops.
// Locks `TypedArrayObj` / `TypedViewObj` owner `export_count` for the duration of a
// proven-safe loop only (preserving normal `a.append()` / `a.pop()` outside hot loops)
// while guaranteeing `release_export` on normal exit, `break`, `return`, or exception unwind.
struct SpExportGuard {
    const SpStdCAPI* capi_ = nullptr;
    PyObject* obj_ = nullptr;
    bool locked_ = false;

    SpExportGuard() noexcept = default;
    SpExportGuard(const SpExportGuard&) = delete;
    SpExportGuard& operator=(const SpExportGuard&) = delete;

    void lock(const SpStdCAPI* capi, PyObject* obj) noexcept {
        if (locked_) {
            unlock();
        }
        if (capi != nullptr && capi->acquire_export != nullptr && obj != nullptr) {
            if (capi->acquire_export(obj)) {
                capi_ = capi;
                obj_ = obj;
                Py_INCREF(obj_);
                locked_ = true;
            }
        }
    }

    void unlock() noexcept {
        if (locked_) {
            capi_->release_export(obj_);
            Py_DECREF(obj_);
            capi_ = nullptr;
            obj_ = nullptr;
            locked_ = false;
        }
    }

    ~SpExportGuard() noexcept {
        unlock();
    }
};

inline bool buf_format_matches_i64(const char* fmt, Py_ssize_t itemsize) noexcept {
    if (itemsize != 8) return false;
    if (fmt == nullptr) return false;
    if (*fmt == '@' || *fmt == '=' || *fmt == '<') ++fmt;
    if (fmt[0] == 'q' && fmt[1] == '\0') return true;
    if (sizeof(long) == 8 && fmt[0] == 'l' && fmt[1] == '\0') return true;
    return false;
}

inline bool buf_format_matches_f64(const char* fmt, Py_ssize_t itemsize) noexcept {
    if (itemsize != 8 || fmt == nullptr) return false;
    if (*fmt == '@' || *fmt == '=' || *fmt == '<') ++fmt;
    return fmt[0] == 'd' && fmt[1] == '\0';
}

inline bool buf_format_matches_u8(const char* fmt, Py_ssize_t itemsize) noexcept {
    if (itemsize != 1) return false;
    if (fmt == nullptr) return true;
    if (*fmt == '@' || *fmt == '=' || *fmt == '<') ++fmt;
    return fmt[0] == 'B' && fmt[1] == '\0';
}

template <typename T>
struct PyBufGuard {
    BufSpan<T> span{};
    Py_buffer view{};
    bool has_pybuf = false;

    PyBufGuard() noexcept = default;
    PyBufGuard(const PyBufGuard&) = delete;
    PyBufGuard& operator=(const PyBufGuard&) = delete;

    ~PyBufGuard() {
        if (has_pybuf) {
            PyBuffer_Release(&view);
            has_pybuf = false;
        }
    }

    bool acquire(const SpStdCAPI* capi, PyObject* obj) noexcept {
        if (capi != nullptr) {
            Py_ssize_t n = 0;
            if constexpr (std::is_same_v<T, std::int64_t>) {
                std::int64_t* p = nullptr;
                if (Py_TYPE(obj) == capi->int_array_type || Py_TYPE(obj) == capi->int_view_type) [[likely]] {
                    if (capi->int_data(obj, &p, &n)) {
                        span = BufSpan<std::int64_t>{p, static_cast<std::size_t>(n), obj, true, false, true};
                        return true;
                    }
                }
            } else if constexpr (std::is_same_v<T, double>) {
                double* p = nullptr;
                if (Py_TYPE(obj) == capi->float_array_type || Py_TYPE(obj) == capi->float_view_type) [[likely]] {
                    if (capi->float_data(obj, &p, &n)) {
                        span = BufSpan<double>{p, static_cast<std::size_t>(n), obj, true, false, true};
                        return true;
                    }
                }
            } else if constexpr (std::is_same_v<T, std::uint8_t>) {
                std::uint8_t* p = nullptr;
                if (Py_TYPE(obj) == capi->byte_buffer_type || Py_TYPE(obj) == capi->byte_view_type) [[likely]] {
                    if (capi->byte_data(obj, &p, &n)) {
                        span = BufSpan<std::uint8_t>{p, static_cast<std::size_t>(n), obj, true, false, true};
                        return true;
                    }
                }
            }
        }
        // PEP 3118 fallback (memoryview, array.array, bytes/bytearray, NumPy ndarray).
        // Use PyBUF_ND | PyBUF_FORMAT (not bare PyBUF_FORMAT) so CPython memoryviews accept
        // format queries while still enforcing C-contiguity (rejecting strided views).
        if (PyObject_GetBuffer(obj, &view, PyBUF_ND | PyBUF_FORMAT) < 0) {
            return false;
        }
        has_pybuf = true;
        bool ok = false;
        if constexpr (std::is_same_v<T, std::int64_t>) {
            ok = buf_format_matches_i64(view.format, view.itemsize);
        } else if constexpr (std::is_same_v<T, double>) {
            ok = buf_format_matches_f64(view.format, view.itemsize);
        } else if constexpr (std::is_same_v<T, std::uint8_t>) {
            ok = buf_format_matches_u8(view.format, view.itemsize);
        }
        if (!ok || view.len < 0 || (static_cast<std::size_t>(view.len) % sizeof(T)) != 0) {
            PyBuffer_Release(&view);
            has_pybuf = false;
            PyErr_SetString(PyExc_TypeError, "buffer format/itemsize mismatch for @jit parameter");
            return false;
        }
        if (view.len > 0 && (reinterpret_cast<std::uintptr_t>(view.buf) % alignof(T)) != 0) {
            PyBuffer_Release(&view);
            has_pybuf = false;
            PyErr_SetString(PyExc_BufferError, "misaligned buffer memory for @jit parameter");
            return false;
        }
        span = BufSpan<T>{
            static_cast<T*>(view.buf),
            static_cast<std::size_t>(view.len) / sizeof(T),
            obj,
            view.readonly == 0,
            false,
            true
        };
        return true;
    }
};

template <typename T>
inline void refresh_buf_span(const SpStdCAPI* capi, BufSpan<T>& s) noexcept {
    if (capi == nullptr || s.py_obj == nullptr) return;
    Py_ssize_t n = 0;
    if constexpr (std::is_same_v<T, std::int64_t>) {
        std::int64_t* p = nullptr;
        if (capi->int_data(s.py_obj, &p, &n)) {
            s.ptr = p;
            s.len = static_cast<std::size_t>(n);
        }
    } else if constexpr (std::is_same_v<T, double>) {
        double* p = nullptr;
        if (capi->float_data(s.py_obj, &p, &n)) {
            s.ptr = p;
            s.len = static_cast<std::size_t>(n);
        }
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        std::uint8_t* p = nullptr;
        if (capi->byte_data(s.py_obj, &p, &n)) {
            s.ptr = p;
            s.len = static_cast<std::size_t>(n);
        }
    }
}

template <typename T>
inline auto buf_get_checked(const BufSpan<T>& s, std::int64_t idx) {
    const std::int64_t n = static_cast<std::int64_t>(s.len);
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] {
        PyErr_SetString(PyExc_IndexError, "buffer index out of range");
        throw_current_py_error();
    }
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<std::int64_t>(s.ptr[static_cast<std::size_t>(idx)]);
    } else {
        return s.ptr[static_cast<std::size_t>(idx)];
    }
}

template <typename T>
inline auto buf_get_unchecked(const BufSpan<T>& s, std::int64_t idx) noexcept {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<std::int64_t>(s.ptr[static_cast<std::size_t>(idx)]);
    } else {
        return s.ptr[static_cast<std::size_t>(idx)];
    }
}

template <typename T>
inline auto buf_get_ptr_unchecked(const T* ptr, std::int64_t idx) noexcept {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<std::int64_t>(ptr[static_cast<std::size_t>(idx)]);
    } else {
        return ptr[static_cast<std::size_t>(idx)];
    }
}

// O(1) empty-buffer-safe and cross-type-view-safe byte-range alias check.
// Uses uintptr_t arithmetic so comparing pointers to unrelated allocations is UB-free.
template <typename T1, typename T2>
inline bool bufs_may_alias(const BufSpan<T1>& a, const BufSpan<T2>& b) noexcept {
    if (a.py_obj != nullptr && a.py_obj == b.py_obj) return true;
    if (a.len == 0 || b.len == 0 || a.ptr == nullptr || b.ptr == nullptr) return false;
    const auto a_lo = reinterpret_cast<std::uintptr_t>(a.ptr);
    const auto b_lo = reinterpret_cast<std::uintptr_t>(b.ptr);
    const std::size_t a_bytes = a.len * sizeof(T1);
    const std::size_t b_bytes = b.len * sizeof(T2);
    const auto a_hi = a_lo + a_bytes;
    const auto b_hi = b_lo + b_bytes;
    return a_lo < b_hi && b_lo < a_hi;
}

inline void buf_set_checked(const BufSpan<std::int64_t>& s, std::int64_t idx, std::int64_t val) {
    if (!s.writable) [[unlikely]] {
        PyErr_SetString(PyExc_TypeError, "buffer is read-only");
        throw_current_py_error();
    }
    const std::int64_t n = static_cast<std::int64_t>(s.len);
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] {
        PyErr_SetString(PyExc_IndexError, "buffer assignment index out of range");
        throw_current_py_error();
    }
    note_buf_mutation(s.caller_owned);
    s.ptr[static_cast<std::size_t>(idx)] = val;
}

inline void buf_set_unchecked(const BufSpan<std::int64_t>& s, std::int64_t idx, std::int64_t val) {
    if (!s.writable) [[unlikely]] {
        PyErr_SetString(PyExc_TypeError, "buffer is read-only");
        throw_current_py_error();
    }
    note_buf_mutation(s.caller_owned);
    s.ptr[static_cast<std::size_t>(idx)] = val;
}

inline void buf_set_checked(const BufSpan<double>& s, std::int64_t idx, double val) {
    if (!s.writable) [[unlikely]] {
        PyErr_SetString(PyExc_TypeError, "buffer is read-only");
        throw_current_py_error();
    }
    const std::int64_t n = static_cast<std::int64_t>(s.len);
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] {
        PyErr_SetString(PyExc_IndexError, "buffer assignment index out of range");
        throw_current_py_error();
    }
    note_buf_mutation(s.caller_owned);
    s.ptr[static_cast<std::size_t>(idx)] = val;
}

inline void buf_set_unchecked(const BufSpan<double>& s, std::int64_t idx, double val) {
    if (!s.writable) [[unlikely]] {
        PyErr_SetString(PyExc_TypeError, "buffer is read-only");
        throw_current_py_error();
    }
    note_buf_mutation(s.caller_owned);
    s.ptr[static_cast<std::size_t>(idx)] = val;
}

inline void buf_set_checked(const BufSpan<std::uint8_t>& s, std::int64_t idx, std::int64_t val) {
    if (!s.writable) [[unlikely]] {
        PyErr_SetString(PyExc_TypeError, "buffer is read-only");
        throw_current_py_error();
    }
    const std::int64_t n = static_cast<std::int64_t>(s.len);
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] {
        PyErr_SetString(PyExc_IndexError, "buffer assignment index out of range");
        throw_current_py_error();
    }
    if (val < 0 || val > 255) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "byte must be in range(0, 256)");
        throw_current_py_error();
    }
    note_buf_mutation(s.caller_owned);
    s.ptr[static_cast<std::size_t>(idx)] = static_cast<std::uint8_t>(val);
}

inline void buf_set_unchecked(const BufSpan<std::uint8_t>& s, std::int64_t idx, std::int64_t val) {
    if (!s.writable) [[unlikely]] {
        PyErr_SetString(PyExc_TypeError, "buffer is read-only");
        throw_current_py_error();
    }
    if (val < 0 || val > 255) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "byte must be in range(0, 256)");
        throw_current_py_error();
    }
    note_buf_mutation(s.caller_owned);
    s.ptr[static_cast<std::size_t>(idx)] = static_cast<std::uint8_t>(val);
}

// Fallback Python call into `spacelang.std.<name>` when a std intrinsic receives dynamic `Value` operands.
inline Value call_std_py(const char* attr_name, const std::vector<Value>& args) {
    PyObject*& mod = std_mod_cache();
    if (mod == nullptr) {
        mod = PyImport_ImportModule("spacelang.std");
        if (!mod) throw_current_py_error();
    }
    PyRef fn(PyObject_GetAttrString(mod, attr_name));
    if (!fn.ptr) throw_current_py_error();
    return call_py_callable(fn.ptr, args);
}

inline std::int64_t jit_popcount_i64(std::int64_t x) {
    if (x < 0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "popcount() requires a non-negative integer");
        throw_current_py_error();
    }
    return std_k::popcount_u64(static_cast<std::uint64_t>(x));
}

inline std::int64_t jit_clz_i64(std::int64_t x) {
    if (x < 0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "clz() requires a non-negative integer");
        throw_current_py_error();
    }
    return std_k::clz_u64(static_cast<std::uint64_t>(x));
}

inline std::int64_t jit_ctz_i64(std::int64_t x) {
    if (x < 0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "ctz() requires a non-negative integer");
        throw_current_py_error();
    }
    return std_k::ctz_u64(static_cast<std::uint64_t>(x));
}

inline Value jit_rotl64(std::int64_t x, std::int64_t s) {
    const std::uint64_t r = std_k::rotl64(static_cast<std::uint64_t>(x), s);
    PyObject* raw = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(r));
    if (!raw) throw_current_py_error();
    return Value::from_stolen(raw);
}

inline Value jit_rotr64(std::int64_t x, std::int64_t s) {
    const std::uint64_t r = std_k::rotr64(static_cast<std::uint64_t>(x), s);
    PyObject* raw = PyLong_FromUnsignedLongLong(static_cast<unsigned long long>(r));
    if (!raw) throw_current_py_error();
    return Value::from_stolen(raw);
}

inline std::int64_t jit_gcd_i64(std::int64_t a, std::int64_t b, bool jit_checked) {
    const std::uint64_t g = std_k::gcd_u64(std_k::abs_to_u64(a), std_k::abs_to_u64(b));
    if (g > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) [[unlikely]] {
        if (jit_checked) throw_jit_overflow_fallback();
        PyErr_SetString(PyExc_OverflowError, "gcd result exceeds int64");
        throw_current_py_error();
    }
    return static_cast<std::int64_t>(g);
}

inline std::int64_t jit_isqrt_i64(std::int64_t n) {
    if (n < 0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "isqrt() argument must be nonnegative");
        throw_current_py_error();
    }
    return static_cast<std::int64_t>(std_k::isqrt_u64(static_cast<std::uint64_t>(n)));
}

inline std::int64_t jit_powmod_i64(std::int64_t base, std::int64_t exp, std::int64_t mod) {
    if (mod <= 0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "powmod() modulus must be positive");
        throw_current_py_error();
    }
    if (exp < 0) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "powmod() exponent must be non-negative");
        throw_current_py_error();
    }
    const std::int64_t b = mod_i64(base, mod);
    return static_cast<std::int64_t>(std_k::powmod_u64(
        static_cast<std::uint64_t>(b),
        static_cast<std::uint64_t>(exp),
        static_cast<std::uint64_t>(mod)
    ));
}

inline bool jit_is_prime_i64(std::int64_t n) noexcept {
    if (n < 2) return false;
    return std_k::is_prime_u64(static_cast<std::uint64_t>(n));
}

inline std::int64_t jit_sum_buf(const BufSpan<std::int64_t>& s, bool fast_i64, bool jit_checked) {
    if (fast_i64) {
        std::uint64_t acc = 0;
        for (const std::int64_t x : s.as_cspan()) acc += static_cast<std::uint64_t>(x);
        return static_cast<std::int64_t>(acc);
    }
    std::int64_t out = 0;
    if (!std_k::sum_i64_checked(s.as_cspan(), out)) [[unlikely]] {
        if (jit_checked) throw_jit_overflow_fallback();
        PyErr_SetString(PyExc_OverflowError, "sum() integer overflow");
        throw_current_py_error();
    }
    return out;
}

inline double jit_sum_buf(const BufSpan<double>& s, bool, bool) noexcept {
    return std_k::sum_f64(s.as_cspan());
}

inline std::int64_t jit_sum_buf(const BufSpan<std::uint8_t>& s, bool, bool) noexcept {
    std::int64_t acc = 0;
    for (const std::uint8_t x : s.as_cspan()) acc += static_cast<std::int64_t>(x);
    return acc;
}

inline std::int64_t jit_dot_buf(
    const BufSpan<std::int64_t>& a,
    const BufSpan<std::int64_t>& b,
    bool fast_i64,
    bool jit_checked
) {
    if (a.len != b.len) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "dot() inputs must have equal length");
        throw_current_py_error();
    }
    if (fast_i64) {
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < a.len; ++i) {
            acc += static_cast<std::uint64_t>(a.ptr[i]) * static_cast<std::uint64_t>(b.ptr[i]);
        }
        return static_cast<std::int64_t>(acc);
    }
    std::int64_t out = 0;
    if (!std_k::dot_i64_checked(a.as_cspan(), b.as_cspan(), out)) [[unlikely]] {
        if (jit_checked) throw_jit_overflow_fallback();
        PyErr_SetString(PyExc_OverflowError, "dot() integer overflow");
        throw_current_py_error();
    }
    return out;
}

inline double jit_dot_buf(const BufSpan<double>& a, const BufSpan<double>& b, bool, bool) {
    if (a.len != b.len) [[unlikely]] {
        PyErr_SetString(PyExc_ValueError, "dot() inputs must have equal length");
        throw_current_py_error();
    }
    return std_k::dot_f64(a.as_cspan(), b.as_cspan());
}

inline std::int64_t jit_min_buf(const BufSpan<std::int64_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "min() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::min_i64(s.as_cspan());
}
inline double jit_min_buf(const BufSpan<double>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "min() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::min_f64(s.as_cspan());
}
inline std::int64_t jit_min_buf(const BufSpan<std::uint8_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "min() arg is an empty sequence"); throw_current_py_error(); }
    std::uint8_t best = s.ptr[0];
    for (std::size_t i = 1; i < s.len; ++i) if (s.ptr[i] < best) best = s.ptr[i];
    return static_cast<std::int64_t>(best);
}

inline std::int64_t jit_max_buf(const BufSpan<std::int64_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "max() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::max_i64(s.as_cspan());
}
inline double jit_max_buf(const BufSpan<double>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "max() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::max_f64(s.as_cspan());
}
inline std::int64_t jit_max_buf(const BufSpan<std::uint8_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "max() arg is an empty sequence"); throw_current_py_error(); }
    std::uint8_t best = s.ptr[0];
    for (std::size_t i = 1; i < s.len; ++i) if (s.ptr[i] > best) best = s.ptr[i];
    return static_cast<std::int64_t>(best);
}

inline std::int64_t jit_argmin_buf(const BufSpan<std::int64_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "argmin() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::argmin_i64(s.as_cspan());
}
inline std::int64_t jit_argmin_buf(const BufSpan<double>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "argmin() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::argmin_f64(s.as_cspan());
}
inline std::int64_t jit_argmin_buf(const BufSpan<std::uint8_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "argmin() arg is an empty sequence"); throw_current_py_error(); }
    std::size_t best_i = 0; std::uint8_t best = s.ptr[0];
    for (std::size_t i = 1; i < s.len; ++i) if (s.ptr[i] < best) { best = s.ptr[i]; best_i = i; }
    return static_cast<std::int64_t>(best_i);
}

inline std::int64_t jit_argmax_buf(const BufSpan<std::int64_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "argmax() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::argmax_i64(s.as_cspan());
}
inline std::int64_t jit_argmax_buf(const BufSpan<double>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "argmax() arg is an empty sequence"); throw_current_py_error(); }
    return std_k::argmax_f64(s.as_cspan());
}
inline std::int64_t jit_argmax_buf(const BufSpan<std::uint8_t>& s) {
    if (s.len == 0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "argmax() arg is an empty sequence"); throw_current_py_error(); }
    std::size_t best_i = 0; std::uint8_t best = s.ptr[0];
    for (std::size_t i = 1; i < s.len; ++i) if (s.ptr[i] > best) { best = s.ptr[i]; best_i = i; }
    return static_cast<std::int64_t>(best_i);
}

inline Value jit_sort_buf(const BufSpan<std::int64_t>& s) {
    if (!s.writable) [[unlikely]] { PyErr_SetString(PyExc_TypeError, "buffer is read-only"); throw_current_py_error(); }
    note_buf_mutation(s.caller_owned);
    std_k::sort_i64(s.as_span());
    return Value::nil();
}
inline Value jit_sort_buf(const BufSpan<double>& s) {
    if (!s.writable) [[unlikely]] { PyErr_SetString(PyExc_TypeError, "buffer is read-only"); throw_current_py_error(); }
    note_buf_mutation(s.caller_owned);
    std_k::sort_f64(s.as_span());
    return Value::nil();
}
inline Value jit_sort_buf(const BufSpan<std::uint8_t>& s) {
    if (!s.writable) [[unlikely]] { PyErr_SetString(PyExc_TypeError, "buffer is read-only"); throw_current_py_error(); }
    note_buf_mutation(s.caller_owned);
    if (s.len > 1) std::sort(s.ptr, s.ptr + s.len);
    return Value::nil();
}

inline std::int64_t jit_lower_bound_buf(const BufSpan<std::int64_t>& s, std::int64_t target) noexcept {
    return std_k::lower_bound_i64(s.as_cspan(), target);
}
inline std::int64_t jit_lower_bound_buf(const BufSpan<double>& s, double target) noexcept {
    return std_k::lower_bound_f64(s.as_cspan(), target);
}
inline std::int64_t jit_lower_bound_buf(const BufSpan<std::uint8_t>& s, std::int64_t target) noexcept {
    if (target <= 0) return 0;
    if (target > 255) return static_cast<std::int64_t>(s.len);
    const std::uint8_t* it = std::lower_bound(s.ptr, s.ptr + s.len, static_cast<std::uint8_t>(target));
    return static_cast<std::int64_t>(it - s.ptr);
}

inline Value jit_fill_buf(const BufSpan<std::int64_t>& s, std::int64_t val) {
    if (!s.writable) [[unlikely]] { PyErr_SetString(PyExc_TypeError, "buffer is read-only"); throw_current_py_error(); }
    note_buf_mutation(s.caller_owned);
    std_k::fill_i64(s.as_span(), val);
    return Value::nil();
}
inline Value jit_fill_buf(const BufSpan<double>& s, double val) {
    if (!s.writable) [[unlikely]] { PyErr_SetString(PyExc_TypeError, "buffer is read-only"); throw_current_py_error(); }
    note_buf_mutation(s.caller_owned);
    std_k::fill_f64(s.as_span(), val);
    return Value::nil();
}
inline Value jit_fill_buf(const BufSpan<std::uint8_t>& s, std::int64_t val) {
    if (!s.writable) [[unlikely]] { PyErr_SetString(PyExc_TypeError, "buffer is read-only"); throw_current_py_error(); }
    if (val < 0 || val > 255) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "byte must be in range(0, 256)"); throw_current_py_error(); }
    note_buf_mutation(s.caller_owned);
    std_k::fill_u8(s.as_span(), static_cast<std::uint8_t>(val));
    return Value::nil();
}

inline double jit_math_sqrt(double x) {
    if (x < 0.0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "math domain error"); throw_current_py_error(); }
    return std::sqrt(x);
}
inline double jit_math_log(double x) {
    if (x <= 0.0) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "math domain error"); throw_current_py_error(); }
    return std::log(x);
}
inline double jit_math_exp(double x) {
    const double r = std::exp(x);
    if (std::isinf(r) && !std::isinf(x)) [[unlikely]] { PyErr_SetString(PyExc_OverflowError, "math range error"); throw_current_py_error(); }
    return r;
}
inline double jit_math_sin(double x) {
    if (std::isinf(x)) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "math domain error"); throw_current_py_error(); }
    return std::sin(x);
}
inline double jit_math_cos(double x) {
    if (std::isinf(x)) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "math domain error"); throw_current_py_error(); }
    return std::cos(x);
}
inline double jit_math_tan(double x) {
    if (std::isinf(x)) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "math domain error"); throw_current_py_error(); }
    return std::tan(x);
}
inline double jit_math_fabs(double x) noexcept { return std::fabs(x); }

inline std::int64_t jit_math_floor_i64(double x, bool jit_checked) {
    if (std::isnan(x)) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "cannot convert float NaN to integer"); throw_current_py_error(); }
    if (std::isinf(x)) [[unlikely]] { PyErr_SetString(PyExc_OverflowError, "cannot convert float infinity to integer"); throw_current_py_error(); }
    const double f = std::floor(x);
    if (f < -9223372036854775808.0 || f >= 9223372036854775808.0) [[unlikely]] {
        if (jit_checked) throw_jit_overflow_fallback();
        PyErr_SetString(PyExc_OverflowError, "floor result exceeds int64");
        throw_current_py_error();
    }
    return static_cast<std::int64_t>(f);
}

inline std::int64_t jit_math_ceil_i64(double x, bool jit_checked) {
    if (std::isnan(x)) [[unlikely]] { PyErr_SetString(PyExc_ValueError, "cannot convert float NaN to integer"); throw_current_py_error(); }
    if (std::isinf(x)) [[unlikely]] { PyErr_SetString(PyExc_OverflowError, "cannot convert float infinity to integer"); throw_current_py_error(); }
    const double c = std::ceil(x);
    if (c < -9223372036854775808.0 || c >= 9223372036854775808.0) [[unlikely]] {
        if (jit_checked) throw_jit_overflow_fallback();
        PyErr_SetString(PyExc_OverflowError, "ceil result exceeds int64");
        throw_current_py_error();
    }
    return static_cast<std::int64_t>(c);
}

}  // namespace sp
