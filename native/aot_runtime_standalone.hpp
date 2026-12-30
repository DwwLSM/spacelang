#pragma once

// =============================================================================
// Core Module: native/aot_runtime_standalone.hpp  (Standalone C++20 AOT Runtime)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - `sizeof(sp::Value) == 16` (enforced via `static_assert`); scalar tags
//       (`Nil`, `Bool`, `Int`, `Float`) never touch heap refcounts.
//     - Every heap object inherits `Obj` (`std::uint64_t rc = 1`, saturating
//       immortally at `kImmortalRc` to prevent wrap-around UAF). Cycle-capable
//       containers (`ListObj`, `TupleObj`, `DictObj`, `SetObj`, `CellObj`,
//       `FuncObj`, `IterObj`) inherit `CycleObj` and stay linked on the global
//       intrusive doubly-linked cycle list for their entire lifetime.
//     - `Value::operator=(const Value& other)` ALWAYS increments `other`'s rc
//       BEFORE decrementing `this`'s rc (preventing UAF on `v = v[0]` / parent
//       replacement).
//   Ownership & Boundaries:
//     - Typed views (`IntViewObj`, `FloatViewObj`, `ByteViewObj`) hold an
//       `sp::Rc` strong ref to their owner array and increment/decrement
//       `owner->export_count`; resizing while `export_count > 0` throws
//       `BufferError`.
//     - Generated standalone `main()` MUST install `StandaloneGuard` to call
//       `sp_reset_globals()` and `sp::break_all_cycles()` on exit/unwind.
//   Concurrency & Complexity:
//     - Strictly single-threaded; non-atomic `++rc`/`--rc` avoids atomic bus
//       locks. Cycle list link/unlink is `O(1)`; `sp::break_all_cycles()` is
//       re-entrancy-safe (`unlink` + temp `+1 rc` before `clear_refs()`).
//   Why Not:
//     - Why not `std::shared_ptr<Obj>`? `shared_ptr` doubles `sizeof(Value)`
//       to 32B, allocates separate control blocks, pays atomic refcount locks,
//       and leaks cycles permanently without an explicit cycle breaker.
//     - Why put `TupleObj` on `CycleObj`? Python tuples can close reference
//       cycles via mutable elements (`a = []; t = (a,); a.append(t)`).
// =============================================================================

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "std_kernels.hpp"
#include "sp_bigint.hpp"

#if __cplusplus >= 202302L
#define SP_UNREACHABLE() std::unreachable()
#elif defined(__GNUC__) || defined(__clang__)
#define SP_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#define SP_UNREACHABLE() __assume(0)
#else
#define SP_UNREACHABLE() std::abort()
#endif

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

// ------------------------------------------------------------------ Thread-local stdout capture

inline std::string*& stdout_sink() noexcept {
    static thread_local std::string* sink = nullptr;
    return sink;
}

inline std::size_t& max_output_chars() noexcept {
    static thread_local std::size_t limit = 0;  // 0 == unlimited
    return limit;
}

struct StdoutCaptureGuard {
    std::string* prev_sink;
    std::size_t prev_limit;

    explicit StdoutCaptureGuard(std::string* sink, std::size_t limit = 0) noexcept
        : prev_sink(stdout_sink()), prev_limit(max_output_chars()) {
        stdout_sink() = sink;
        max_output_chars() = limit;
    }

    ~StdoutCaptureGuard() noexcept {
        stdout_sink() = prev_sink;
        max_output_chars() = prev_limit;
    }

    StdoutCaptureGuard(const StdoutCaptureGuard&) = delete;
    StdoutCaptureGuard& operator=(const StdoutCaptureGuard&) = delete;
};

inline void write_stdout(std::string_view text) {
    std::string* sink = stdout_sink();
    if (sink == nullptr) {
        std::cout.write(text.data(), static_cast<std::streamsize>(text.size()));
        return;
    }
    const std::size_t limit = max_output_chars();
    if (limit > 0 && (sink->size() > limit || text.size() > limit - sink->size())) {
        throw Error(ErrorKind::RuntimeError, "output exceeds maximum character limit");
    }
    sink->append(text.data(), text.size());
}

// ------------------------------------------------------------------ Portable int64 overflow probes

inline bool add_i64_ov(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_add_overflow(a, b, &out);
#else
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) return true;
    out = a + b;
    return false;
#endif
}

inline bool sub_i64_ov(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_sub_overflow(a, b, &out);
#else
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b < 0 && a > kMax + b) || (b > 0 && a < kMin + b)) return true;
    out = a - b;
    return false;
#endif
}

inline bool mul_i64_ov(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_mul_overflow(a, b, &out);
#else
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (a == 0 || b == 0) { out = 0; return false; }
    if ((a == -1 && b == kMin) || (b == -1 && a == kMin)) return true;
    if (a > 0) {
        if ((b > 0 && a > kMax / b) || (b < 0 && b < kMin / a)) return true;
    } else {
        if ((b > 0 && a < kMin / b) || (b < 0 && a < kMax / b)) return true;
    }
    out = a * b;
    return false;
#endif
}

inline bool lshift_i64_try(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    if (a == 0 || b == 0) { out = a; return true; }
    if (b < 0 || b >= 64) return false;
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (b == 63) {
        if (a == -1) { out = kMin; return true; }
        return false;
    }
    if (a > 0 && a > (kMax >> b)) return false;
    if (a < 0 && a < (kMin / (std::int64_t{1} << b))) return false;
    out = static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << b);
    return true;
}

// Exact Python true division of two BigInts (even when operands exceed DBL_MAX).
inline double truediv_bigint(const BigInt& a, const BigInt& b) {
    if (b.is_zero()) {
        throw Error(ErrorKind::ZeroDivisionError, "division by zero");
    }
    if (a.is_zero()) {
        return b.neg ? -0.0 : 0.0;
    }
    const std::size_t ab = a.bit_length();
    const std::size_t bb = b.bit_length();
    if (ab <= 53u && bb <= 53u) {
        return a.to_double() / b.to_double();
    }
    const std::int64_t diff = static_cast<std::int64_t>(ab) - static_cast<std::int64_t>(bb);
    if (diff > 1025) {
        throw Error(ErrorKind::OverflowError, "integer division result too large for a float");
    }
    if (diff < -1076) {
        return (a.neg != b.neg) ? -0.0 : 0.0;
    }
    // Scale numerator/denominator so quotient has ~60 bits of precision, then round-to-nearest-even.
    constexpr std::int64_t kPrecBits = 60;
    const std::int64_t shift = kPrecBits - diff;
    BigInt num = a.abs();
    BigInt den = b.abs();
    if (shift > 0) {
        num = num.lshift(BigInt::from_i64(shift));
    } else if (shift < 0) {
        den = den.lshift(BigInt::from_i64(-shift));
    }
    auto [q, r] = BigInt::divmod_mag(num.limbs, den.limbs);
    BigInt q_bi;
    q_bi.limbs = std::move(q);
    q_bi.normalize();
    // Apply sticky bit to LSB if remainder != 0 before IEEE-754 rounding.
    std::uint64_t q64 = 0;
    if (!q_bi.try_to_u64(q64)) {
        // Rare 65-bit quotient: drop 1 bit with sticky.
        const bool lsb = q_bi.is_odd() || !r.empty();
        q_bi = q_bi.rshift(BigInt::from_u64(1));
        q_bi.try_to_u64(q64);
        if (lsb) q64 |= 1ULL;
        const double scaled = std::ldexp(static_cast<double>(q64), static_cast<int>(1 - shift));
        if (!std::isfinite(scaled)) {
            throw Error(ErrorKind::OverflowError, "integer division result too large for a float");
        }
        return (a.neg != b.neg) ? -scaled : scaled;
    }
    // Round q64 (+ sticky remainder) down to 53 bits with IEEE-754 round-to-nearest-even.
    const unsigned qbits = q64 == 0ULL ? 0u : static_cast<unsigned>(64 - std::countl_zero(q64));
    double mag_val = 0.0;
    if (qbits <= 53u) {
        mag_val = std::ldexp(static_cast<double>(q64), static_cast<int>(-shift));
    } else {
        const unsigned drop = qbits - 53u;
        std::uint64_t top53 = q64 >> drop;
        const std::uint64_t guard = (q64 >> (drop - 1u)) & 1ULL;
        const std::uint64_t low_mask = drop > 1u ? ((std::uint64_t{1} << (drop - 1u)) - 1ULL) : 0ULL;
        const bool sticky = ((q64 & low_mask) != 0ULL) || !r.empty();
        if (guard != 0ULL && (sticky || ((top53 & 1ULL) != 0ULL))) {
            ++top53;
        }
        mag_val = std::ldexp(static_cast<double>(top53), static_cast<int>(static_cast<std::int64_t>(drop) - shift));
    }
    if (!std::isfinite(mag_val)) {
        throw Error(ErrorKind::OverflowError, "integer division result too large for a float");
    }
    return (a.neg != b.neg) ? -mag_val : mag_val;
}

// ------------------------------------------------------------------ Checked & fast int64 ops

inline std::int64_t add_checked(std::int64_t a, std::int64_t b) {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) {
        throw Error("integer overflow");
    }
    return a + b;
}

inline std::int64_t sub_checked(std::int64_t a, std::int64_t b) {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b < 0 && a > kMax + b) || (b > 0 && a < kMin + b)) {
        throw Error("integer overflow");
    }
    return a - b;
}

inline std::int64_t mul_checked(std::int64_t a, std::int64_t b) {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (a == 0 || b == 0) {
        return 0;
    }
    if ((a == -1 && b == kMin) || (b == -1 && a == kMin)) {
        throw Error("integer overflow");
    }
    if (a > 0) {
        if ((b > 0 && a > kMax / b) || (b < 0 && b < kMin / a)) {
            throw Error("integer overflow");
        }
    } else {
        if ((b > 0 && a < kMin / b) || (b < 0 && a < kMax / b)) {
            throw Error("integer overflow");
        }
    }
    return a * b;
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
inline double sqrt_checked(double x) {
    if (x < 0.0) throw Error("math domain error");
    return std::sqrt(x);
}
inline double log_checked(double x) {
    if (x <= 0.0) throw Error("math domain error");
    return std::log(x);
}

inline std::int64_t floordiv_i64(std::int64_t a, std::int64_t b) {
    if (b == 0) {
        throw Error("integer division or modulo by zero");
    }
    if (a == std::numeric_limits<std::int64_t>::min() && b == -1) {
        throw Error("integer overflow");
    }
    std::int64_t q = a / b;
    const std::int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        --q;
    }
    return q;
}

inline std::int64_t mod_i64(std::int64_t a, std::int64_t b) {
    if (b == 0) {
        throw Error("integer division or modulo by zero");
    }
    if (a == std::numeric_limits<std::int64_t>::min() && b == -1) {
        return 0;
    }
    std::int64_t r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) {
        r += b;
    }
    return r;
}

inline double truediv_i64(std::int64_t a, std::int64_t b) {
    if (b == 0) {
        throw Error("division by zero");
    }
    return static_cast<double>(a) / static_cast<double>(b);
}

inline double truediv_f64(double a, double b) {
    if (b == 0.0) {
        throw Error("float division by zero");
    }
    return a / b;
}

inline std::int64_t lshift_checked(std::int64_t a, std::int64_t b) {
    if (b < 0) {
        throw Error("negative shift count");
    }
    if (a == 0 || b == 0) {
        return a;
    }
    if (b >= 64) {
        throw Error("integer shift overflow");
    }
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (b == 63) {
        if (a == -1) return kMin;
        throw Error("integer shift overflow");
    }
    if (a > 0 && a > (kMax >> b)) {
        throw Error("integer shift overflow");
    }
    if (a < 0 && a < (kMin / (1LL << b))) {
        throw Error("integer shift overflow");
    }
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) << b);
}

inline std::int64_t rshift_i64(std::int64_t a, std::int64_t b) {
    if (b < 0) {
        throw Error("negative shift count");
    }
    if (b >= 63) {
        return a < 0 ? -1 : 0;
    }
    return a >= 0 ? (a >> b) : ~((~a) >> b);
}

inline std::int64_t invert_i64(std::int64_t a) noexcept {
    return ~a;
}

inline std::int64_t double_to_i64_checked(double v) {
    if (!std::isfinite(v)) {
        throw Error("cannot convert non-finite float to int");
    }
    const double t = std::trunc(v);
    constexpr double kMinDouble = -9223372036854775808.0;
    constexpr double kMaxExclusive = 9223372036854775808.0;
    if (t < kMinDouble || t >= kMaxExclusive) {
        throw Error("float out of 64-bit integer range");
    }
    return static_cast<std::int64_t>(t);
}

enum class PartialOrder { Less, Equal, Greater, Unordered };

inline PartialOrder compare_int_double(std::int64_t integer, double floating) noexcept {
    if (std::isnan(floating)) {
        return PartialOrder::Unordered;
    }
    constexpr double kMinDouble = -9223372036854775808.0;
    constexpr double kMaxExclusive = 9223372036854775808.0;
    if (floating <= kMinDouble) {
        if (floating == kMinDouble && integer == std::numeric_limits<std::int64_t>::min()) {
            return PartialOrder::Equal;
        }
        return PartialOrder::Greater;
    }
    if (floating >= kMaxExclusive) {
        return PartialOrder::Less;
    }
    const double truncated = std::trunc(floating);
    const auto trunc_int = static_cast<std::int64_t>(truncated);
    if (integer < trunc_int) return PartialOrder::Less;
    if (integer > trunc_int) return PartialOrder::Greater;
    if (floating > truncated) return PartialOrder::Less;
    if (floating < truncated) return PartialOrder::Greater;
    return PartialOrder::Equal;
}

// ------------------------------------------------------------------ Native range loop state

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
        throw Error("range() arg 3 must not be zero");
    }
    return RangeState{start, step, range_count_u64(start, stop, step)};
}

inline bool range_next(RangeState& r, std::int64_t& out) noexcept {
    if (r.remaining == 0) {
        return false;
    }
    out = r.cur;
    --r.remaining;
    if (r.remaining > 0) {
        r.cur += r.step;
    }
    return true;
}

// ------------------------------------------------------------------ UTF-8 helpers

inline std::size_t utf8_char_width(const std::string& text, std::size_t byte_index) noexcept {
    const unsigned char lead = static_cast<unsigned char>(text[byte_index]);
    std::size_t width = 1;
    if (lead < 0x80) width = 1;
    else if ((lead & 0xE0) == 0xC0) width = 2;
    else if ((lead & 0xF0) == 0xE0) width = 3;
    else if ((lead & 0xF8) == 0xF0) width = 4;
    if (byte_index + width > text.size()) return 1;
    for (std::size_t off = 1; off < width; ++off) {
        if ((static_cast<unsigned char>(text[byte_index + off]) & 0xC0) != 0x80) return 1;
    }
    return width;
}

inline std::size_t utf8_codepoint_len(const std::string& text) noexcept {
    std::size_t count = 0;
    for (std::size_t idx = 0; idx < text.size();) {
        idx += utf8_char_width(text, idx);
        ++count;
    }
    return count;
}

inline std::string utf8_codepoint_at(const std::string& text, std::size_t cp_index) {
    std::size_t cur = 0;
    for (std::size_t idx = 0; idx < text.size();) {
        const std::size_t w = utf8_char_width(text, idx);
        if (cur == cp_index) return text.substr(idx, w);
        idx += w;
        ++cur;
    }
    throw Error("string index out of range");
}

inline std::size_t utf8_cp_to_byte(const std::string& text, std::size_t cp_index) noexcept {
    std::size_t cur = 0;
    std::size_t idx = 0;
    while (idx < text.size() && cur < cp_index) {
        idx += utf8_char_width(text, idx);
        ++cur;
    }
    return idx;
}

inline std::size_t utf8_byte_to_cp(const std::string& text, std::size_t byte_off) noexcept {
    const std::size_t limit = std::min(byte_off, text.size());
    std::size_t count = 0;
    for (std::size_t idx = 0; idx < limit;) {
        const std::size_t w = utf8_char_width(text, idx);
        if (idx + w > limit) break;
        idx += w;
        ++count;
    }
    return count;
}

// ------------------------------------------------------------------ Dynamic Value & Objects

enum class Tag : std::uint8_t {
    Nil,
    Bool,
    Int,
    Float,
    Str,
    BigInt,
    List,
    Tuple,
    Dict,
    Set,
    Func,
    Cell,
    Iter,
    Range,
    Slice,
    File,
    Module,
    IntArray,
    FloatArray,
    ByteBuffer,
    IntView,
    FloatView,
    ByteView,
    FastRng,
};

inline constexpr bool is_obj_tag(Tag t) noexcept {
    return static_cast<std::uint8_t>(t) >= static_cast<std::uint8_t>(Tag::Str);
}

inline constexpr std::uint64_t kImmortalRc = std::numeric_limits<std::uint64_t>::max();

struct Obj {
    std::uint64_t rc = 1;
    virtual ~Obj() = default;
};

inline void add_ref(Obj* p) noexcept {
    if (p != nullptr && p->rc != kImmortalRc) {
        ++p->rc;
    }
}

#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#define SP_TLS_HIDDEN __attribute__((visibility("hidden")))
#else
#define SP_TLS_HIDDEN
#endif

SP_TLS_HIDDEN inline std::vector<Obj*>*& deferred_release_queue() noexcept {
    static thread_local std::vector<Obj*>* active = nullptr;
    return active;
}

inline void release_obj(Obj* p) noexcept {
    if (p == nullptr || p->rc == kImmortalRc || --p->rc != 0) {
        return;
    }
    // Stack-rooted iterative worklist with a trivial POD TLS pointer:
    // prevents C-stack overflow on deep acyclic chains with zero non-trivial
    // thread_local destructors (safe across thread teardown on all platforms).
    std::vector<Obj*>*& active = deferred_release_queue();
    if (active != nullptr) {
        try {
            active->push_back(p);
            return;
        } catch (...) {
            delete p;
            return;
        }
    }
    std::vector<Obj*> local_pending;
    active = &local_pending;
    delete p;
    while (!local_pending.empty()) {
        Obj* next = local_pending.back();
        local_pending.pop_back();
        delete next;
    }
    active = nullptr;
}

template <typename T>
class Rc {
public:
    constexpr Rc() noexcept = default;
    constexpr Rc(std::nullptr_t) noexcept {}

    static Rc adopt(T* raw) noexcept {
        Rc r;
        r.ptr_ = raw;
        return r;
    }

    static Rc retain(T* raw) noexcept {
        add_ref(raw);
        return adopt(raw);
    }

    Rc(const Rc& other) noexcept : ptr_(other.ptr_) { add_ref(ptr_); }
    Rc(Rc&& other) noexcept : ptr_(other.ptr_) { other.ptr_ = nullptr; }

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    Rc(const Rc<U>& other) noexcept : ptr_(other.get()) { add_ref(ptr_); }

    template <typename U, typename = std::enable_if_t<std::is_convertible_v<U*, T*>>>
    Rc(Rc<U>&& other) noexcept : ptr_(other.detach()) {}

    ~Rc() noexcept { release_obj(ptr_); }

    Rc& operator=(const Rc& other) noexcept {
        if (ptr_ != other.ptr_) {
            add_ref(other.ptr_);
            Obj* old = ptr_;
            ptr_ = other.ptr_;
            release_obj(old);
        }
        return *this;
    }

    Rc& operator=(Rc&& other) noexcept {
        if (this != &other) {
            Obj* old = ptr_;
            ptr_ = other.ptr_;
            other.ptr_ = nullptr;
            release_obj(old);
        }
        return *this;
    }

    void reset() noexcept {
        Obj* old = ptr_;
        ptr_ = nullptr;
        release_obj(old);
    }

    T* detach() noexcept {
        T* raw = ptr_;
        ptr_ = nullptr;
        return raw;
    }

    T* get() const noexcept { return ptr_; }
    T* operator->() const noexcept { return ptr_; }
    T& operator*() const noexcept { return *ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

private:
    T* ptr_ = nullptr;
};

template <typename T, typename... Args>
Rc<T> make_rc(Args&&... args) {
    return Rc<T>::adopt(new T(std::forward<Args>(args)...));
}

struct CycleObj;

struct CycleTlsState {
    CycleObj* head = nullptr;
    std::size_t live_count = 0;
};

SP_TLS_HIDDEN inline CycleTlsState& cycle_tls_state() noexcept {
    static thread_local CycleTlsState state{};
    return state;
}

SP_TLS_HIDDEN inline CycleObj*& cycle_list_head() noexcept {
    return cycle_tls_state().head;
}

SP_TLS_HIDDEN inline std::size_t& cycle_live_count() noexcept {
    return cycle_tls_state().live_count;
}

struct CycleObj : Obj {
    CycleObj* cycle_prev = nullptr;
    CycleObj* cycle_next = nullptr;
    bool in_cycle_list = false;

    CycleObj() noexcept { link_cycle(); }
    ~CycleObj() override { unlink_cycle(); }

    CycleObj(const CycleObj&) = delete;
    CycleObj& operator=(const CycleObj&) = delete;

    void link_cycle() noexcept {
        if (in_cycle_list) return;
        CycleObj*& head = cycle_list_head();
        cycle_prev = nullptr;
        cycle_next = head;
        if (head != nullptr) {
            head->cycle_prev = this;
        }
        head = this;
        in_cycle_list = true;
        ++cycle_live_count();
    }

    void unlink_cycle() noexcept {
        if (!in_cycle_list) return;
        CycleObj*& head = cycle_list_head();
        if (cycle_prev != nullptr) {
            cycle_prev->cycle_next = cycle_next;
        } else {
            head = cycle_next;
        }
        if (cycle_next != nullptr) {
            cycle_next->cycle_prev = cycle_prev;
        }
        cycle_prev = nullptr;
        cycle_next = nullptr;
        in_cycle_list = false;
        --cycle_live_count();
    }

    virtual void clear_refs() noexcept = 0;
};

inline void break_all_cycles() noexcept {
    CycleObj*& head = cycle_list_head();
    while (head != nullptr) {
        CycleObj* node = head;
        node->unlink_cycle();
        ++node->rc;
        node->clear_refs();
        release_obj(node);
    }
}

struct RuntimeGuard {
    RuntimeGuard() noexcept = default;
    ~RuntimeGuard() noexcept { break_all_cycles(); }
    RuntimeGuard(const RuntimeGuard&) = delete;
    RuntimeGuard& operator=(const RuntimeGuard&) = delete;
};

struct Value {
    Tag tag = Tag::Nil;
    union {
        bool b;
        std::int64_t i;
        double f;
        Obj* obj;
    } num{};

    Value() noexcept : tag(Tag::Nil) { num.i = 0; }

    Value(const Value& other) noexcept : tag(other.tag), num(other.num) {
        if (is_obj_tag(tag)) {
            add_ref(num.obj);
        }
    }

    Value(Value&& other) noexcept : tag(other.tag), num(other.num) {
        if (is_obj_tag(other.tag)) {
            other.tag = Tag::Nil;
            other.num.i = 0;
        }
    }

    ~Value() noexcept {
        if (is_obj_tag(tag)) {
            release_obj(num.obj);
        }
    }

    Value& operator=(const Value& other) noexcept {
        const bool dst_is_obj = is_obj_tag(tag);
        const bool src_is_obj = is_obj_tag(other.tag);
        if (!dst_is_obj && !src_is_obj) {
            tag = other.tag;
            num = other.num;
            return *this;
        }
        if (dst_is_obj && src_is_obj && num.obj == other.num.obj) {
            tag = other.tag;
            return *this;
        }
        Obj* old = dst_is_obj ? num.obj : nullptr;
        if (src_is_obj) {
            add_ref(other.num.obj);
        }
        tag = other.tag;
        num = other.num;
        if (old != nullptr) {
            release_obj(old);
        }
        return *this;
    }

    Value& operator=(Value&& other) noexcept {
        if (this == &other) {
            return *this;
        }
        const bool dst_is_obj = is_obj_tag(tag);
        const bool src_is_obj = is_obj_tag(other.tag);
        if (!dst_is_obj && !src_is_obj) {
            tag = other.tag;
            num = other.num;
            return *this;
        }
        Obj* old = dst_is_obj ? num.obj : nullptr;
        tag = other.tag;
        num = other.num;
        if (src_is_obj) {
            other.tag = Tag::Nil;
            other.num.i = 0;
        }
        if (old != nullptr) {
            release_obj(old);
        }
        return *this;
    }

    Obj* obj_ptr() const noexcept { return is_obj_tag(tag) ? num.obj : nullptr; }

    static Value nil() noexcept { return Value(); }
    static Value from_bool(bool v) noexcept {
        Value r;
        r.tag = Tag::Bool;
        r.num.b = v;
        return r;
    }
    static Value from_int(std::int64_t v) noexcept {
        Value r;
        r.tag = Tag::Int;
        r.num.i = v;
        return r;
    }
    static Value from_float(double v) noexcept {
        Value r;
        r.tag = Tag::Float;
        r.num.f = v;
        return r;
    }
    template <typename T>
    static Value from_obj(Tag t, Rc<T> ptr) noexcept {
        Value r;
        r.tag = t;
        r.num.obj = ptr.detach();
        return r;
    }
    static Value from_bigint(BigInt bi);
    static Value from_bigint_str(std::string_view s, int base = 10);
    static Value from_double_trunc(double v);
};

static_assert(sizeof(Value) <= 16, "sp::Value must fit within 16 bytes");
static_assert(sizeof(void*) != 8 || sizeof(Value) == 16, "sp::Value must be 16 bytes on 64-bit");
static_assert(sizeof(Rc<Obj>) == sizeof(void*), "sp::Rc<T> must be pointer-sized");

struct StrObj : Obj {
    std::string text;
    explicit StrObj(std::string s) : text(std::move(s)) {}
};

struct BigIntObj : Obj {
    BigInt value;
    explicit BigIntObj(BigInt v) : value(std::move(v)) {}
};

inline Value Value::from_bigint(BigInt bi) {
    bi.normalize();
    std::int64_t i64 = 0;
    if (bi.try_to_i64(i64)) {
        return from_int(i64);
    }
    return from_obj(Tag::BigInt, make_rc<BigIntObj>(std::move(bi)));
}

inline Value Value::from_bigint_str(std::string_view s, int base) {
    return from_bigint(BigInt::from_string(s, base));
}

inline Value make_bigint_from_str(const char* s) {
    return Value::from_bigint_str(s != nullptr ? std::string_view(s) : std::string_view("0"), 10);
}

inline Value Value::from_double_trunc(double v) {
    if (!std::isfinite(v)) {
        throw Error(ErrorKind::OverflowError, "cannot convert non-finite float to int");
    }
    const double t = std::trunc(v);
    constexpr double kMinDouble = -9223372036854775808.0;
    constexpr double kMaxExclusive = 9223372036854775808.0;
    if (t >= kMinDouble && t < kMaxExclusive) {
        return from_int(static_cast<std::int64_t>(t));
    }
    int exp = 0;
    const double frac = std::frexp(std::fabs(t), &exp);
    const std::uint64_t mant = static_cast<std::uint64_t>(std::ldexp(frac, 53));
    const int shift = exp - 53;
    BigInt out = BigInt::from_u64(mant);
    if (shift > 0) {
        out = out.lshift(BigInt::from_i64(shift));
    } else if (shift < 0) {
        out = out.rshift(BigInt::from_i64(-shift));
    }
    if (t < 0.0) out = out.negated();
    return from_bigint(std::move(out));
}

struct ListObj : CycleObj {
    std::vector<Value> items;
    ListObj() = default;
    explicit ListObj(std::vector<Value> v) : items(std::move(v)) {}
    void clear_refs() noexcept override {
        std::vector<Value> tmp;
        tmp.swap(items);
    }
};

struct TupleObj : CycleObj {
    std::vector<Value> items;
    TupleObj() = default;
    explicit TupleObj(std::vector<Value> v) : items(std::move(v)) {}
    void clear_refs() noexcept override {
        std::vector<Value> tmp;
        tmp.swap(items);
    }
};

struct DictObj : CycleObj {
    std::vector<std::pair<Value, Value>> items;
    void clear_refs() noexcept override {
        std::vector<std::pair<Value, Value>> tmp;
        tmp.swap(items);
    }
};

struct SetObj : CycleObj {
    std::vector<Value> items;
    void clear_refs() noexcept override {
        std::vector<Value> tmp;
        tmp.swap(items);
    }
};

struct CellObj : CycleObj {
    Value value;
    bool initialized = false;
    CellObj() = default;
    CellObj(Value v, bool init) : value(std::move(v)), initialized(init) {}
    void clear_refs() noexcept override {
        Value tmp = std::move(value);
        value = Value::nil();
        initialized = false;
    }
};

struct RangeObj : Obj {
    std::int64_t start = 0;
    std::int64_t stop = 0;
    std::int64_t step = 1;
    RangeObj(std::int64_t a, std::int64_t b, std::int64_t c) : start(a), stop(b), step(c) {}
};

struct SliceObj : Obj {
    bool has_start = false;
    bool has_stop = false;
    bool has_step = false;
    std::int64_t start = 0;
    std::int64_t stop = 0;
    std::int64_t step = 1;
};

struct IterObj : CycleObj {
    enum class Kind {
        List, Tuple, Str, Dict, Set, Range,
        IntArray, FloatArray, ByteBuffer, IntView, FloatView, ByteView
    };
    Kind kind = Kind::List;
    Value source;
    std::size_t index = 0;
    RangeState range_state;
    void clear_refs() noexcept override {
        Value tmp = std::move(source);
        source = Value::nil();
    }
};

struct FileObj : Obj {
    std::FILE* handle = nullptr;
    bool closed = false;
    ~FileObj() override {
        if (handle != nullptr && !closed) {
            std::fclose(handle);
        }
    }
};

struct ModuleObj : Obj {
    std::string name;
    explicit ModuleObj(std::string n) : name(std::move(n)) {}
};

template <typename T>
struct StdArrayObj : Obj {
    std::vector<T> data;
    std::size_t export_count = 0;
    StdArrayObj() = default;
    explicit StdArrayObj(std::vector<T> v) : data(std::move(v)) {}
    StdArrayObj(std::size_t n, T val) : data(n, val) {}
};

template <typename T>
struct StdViewObj : Obj {
    Rc<StdArrayObj<T>> owner;
    std::size_t offset = 0;
    std::size_t length = 0;
    StdViewObj(Rc<StdArrayObj<T>> o, std::size_t off, std::size_t len) noexcept
        : owner(std::move(o)), offset(off), length(len) {
        if (owner) {
            ++owner->export_count;
        }
    }
    ~StdViewObj() override {
        if (owner && owner->export_count > 0) {
            --owner->export_count;
        }
    }
};

using IntArrayObj = StdArrayObj<std::int64_t>;
using FloatArrayObj = StdArrayObj<double>;
using ByteBufferObj = StdArrayObj<std::uint8_t>;
using IntViewObj = StdViewObj<std::int64_t>;
using FloatViewObj = StdViewObj<double>;
using ByteViewObj = StdViewObj<std::uint8_t>;

struct FastRngObj : Obj {
    std_k::FastRng rng;
    explicit FastRngObj(std::uint64_t seed = 0ULL) noexcept : rng(seed) {}
};

using TrampolineFn = Value (*)(const std::vector<Value>& args, const std::vector<Value>& cells);

struct FuncObj : CycleObj {
    TrampolineFn fn = nullptr;
    std::int64_t vm_func_id = -1;
    std::vector<Value> cells;
    bool legacy = false;
    bool variadic_builtin = false;
    std::size_t legacy_arity = 0;
    std::vector<std::string> parameter_names;
    std::vector<std::pair<std::string, Value>> defaults;
    std::size_t positional_count = 0;
    std::size_t positional_only_count = 0;
    bool has_varargs = false;
    std::string vararg_name;
    bool has_kwargs = false;
    std::string kwarg_name;
    void clear_refs() noexcept override {
        std::vector<Value> tmp_cells;
        tmp_cells.swap(cells);
        std::vector<std::pair<std::string, Value>> tmp_defaults;
        tmp_defaults.swap(defaults);
    }
};

inline Value make_str(std::string s) { return Value::from_obj(Tag::Str, make_rc<StrObj>(std::move(s))); }
inline Value make_list(std::vector<Value> v = {}) { return Value::from_obj(Tag::List, make_rc<ListObj>(std::move(v))); }
inline Value make_tuple(std::vector<Value> v = {}) { return Value::from_obj(Tag::Tuple, make_rc<TupleObj>(std::move(v))); }
inline Value make_dict() { return Value::from_obj(Tag::Dict, make_rc<DictObj>()); }
inline Value make_set() { return Value::from_obj(Tag::Set, make_rc<SetObj>()); }
inline Value make_cell(Value v = Value::nil(), bool init = false) {
    return Value::from_obj(Tag::Cell, make_rc<CellObj>(std::move(v), init));
}
inline Value make_range(std::int64_t a, std::int64_t b, std::int64_t c) {
    if (c == 0) throw Error("range() arg 3 must not be zero");
    return Value::from_obj(Tag::Range, make_rc<RangeObj>(a, b, c));
}
inline Value make_module(std::string name) {
    return Value::from_obj(Tag::Module, make_rc<ModuleObj>(std::move(name)));
}

inline StrObj& as_str(const Value& v) noexcept { return *static_cast<StrObj*>(v.num.obj); }
inline BigInt& as_bigint(const Value& v) noexcept { return static_cast<BigIntObj*>(v.num.obj)->value; }
inline ListObj& as_list(const Value& v) noexcept { return *static_cast<ListObj*>(v.num.obj); }
inline TupleObj& as_tuple(const Value& v) noexcept { return *static_cast<TupleObj*>(v.num.obj); }
inline DictObj& as_dict(const Value& v) noexcept { return *static_cast<DictObj*>(v.num.obj); }
inline SetObj& as_set(const Value& v) noexcept { return *static_cast<SetObj*>(v.num.obj); }
inline CellObj& as_cell(const Value& v) noexcept { return *static_cast<CellObj*>(v.num.obj); }
inline RangeObj& as_range(const Value& v) noexcept { return *static_cast<RangeObj*>(v.num.obj); }
inline SliceObj& as_slice(const Value& v) noexcept { return *static_cast<SliceObj*>(v.num.obj); }
inline IterObj& as_iter(const Value& v) noexcept { return *static_cast<IterObj*>(v.num.obj); }
inline FileObj& as_file(const Value& v) noexcept { return *static_cast<FileObj*>(v.num.obj); }
inline ModuleObj& as_module(const Value& v) noexcept { return *static_cast<ModuleObj*>(v.num.obj); }
inline FuncObj& as_func(const Value& v) noexcept { return *static_cast<FuncObj*>(v.num.obj); }
inline IntArrayObj& as_int_array(const Value& v) noexcept { return *static_cast<IntArrayObj*>(v.num.obj); }
inline FloatArrayObj& as_float_array(const Value& v) noexcept { return *static_cast<FloatArrayObj*>(v.num.obj); }
inline ByteBufferObj& as_byte_buffer(const Value& v) noexcept { return *static_cast<ByteBufferObj*>(v.num.obj); }
inline IntViewObj& as_int_view(const Value& v) noexcept { return *static_cast<IntViewObj*>(v.num.obj); }
inline FloatViewObj& as_float_view(const Value& v) noexcept { return *static_cast<FloatViewObj*>(v.num.obj); }
inline ByteViewObj& as_byte_view(const Value& v) noexcept { return *static_cast<ByteViewObj*>(v.num.obj); }
inline FastRngObj& as_fast_rng(const Value& v) noexcept { return *static_cast<FastRngObj*>(v.num.obj); }

inline Value make_int_array(std::vector<std::int64_t> v = {}) {
    return Value::from_obj(Tag::IntArray, make_rc<IntArrayObj>(std::move(v)));
}
inline Value make_float_array(std::vector<double> v = {}) {
    return Value::from_obj(Tag::FloatArray, make_rc<FloatArrayObj>(std::move(v)));
}
inline Value make_byte_buffer(std::vector<std::uint8_t> v = {}) {
    return Value::from_obj(Tag::ByteBuffer, make_rc<ByteBufferObj>(std::move(v)));
}
inline Value make_fast_rng(std::uint64_t seed = 0ULL) {
    return Value::from_obj(Tag::FastRng, make_rc<FastRngObj>(seed));
}

template <typename T>
inline bool std_slice(const Value& v, T*& ptr, std::size_t& len) noexcept {
    if constexpr (std::is_same_v<T, std::int64_t>) {
        if (v.tag == Tag::IntArray) {
            auto& a = as_int_array(v);
            ptr = a.data.data();
            len = a.data.size();
            return true;
        }
        if (v.tag == Tag::IntView) {
            auto& vw = as_int_view(v);
            ptr = vw.owner->data.data() + vw.offset;
            len = vw.length;
            return true;
        }
    } else if constexpr (std::is_same_v<T, double>) {
        if (v.tag == Tag::FloatArray) {
            auto& a = as_float_array(v);
            ptr = a.data.data();
            len = a.data.size();
            return true;
        }
        if (v.tag == Tag::FloatView) {
            auto& vw = as_float_view(v);
            ptr = vw.owner->data.data() + vw.offset;
            len = vw.length;
            return true;
        }
    } else if constexpr (std::is_same_v<T, std::uint8_t>) {
        if (v.tag == Tag::ByteBuffer) {
            auto& a = as_byte_buffer(v);
            ptr = a.data.data();
            len = a.data.size();
            return true;
        }
        if (v.tag == Tag::ByteView) {
            auto& vw = as_byte_view(v);
            ptr = vw.owner->data.data() + vw.offset;
            len = vw.length;
            return true;
        }
    }
    return false;
}

inline bool is_int_like(const Value& v) noexcept {
    return v.tag == Tag::Int || v.tag == Tag::Bool || v.tag == Tag::BigInt;
}

inline bool is_number(const Value& v) noexcept {
    return v.tag == Tag::Int || v.tag == Tag::BigInt || v.tag == Tag::Float || v.tag == Tag::Bool;
}

inline BigInt as_bigint_val(const Value& v) {
    switch (v.tag) {
        case Tag::Int: return BigInt::from_i64(v.num.i);
        case Tag::Bool: return BigInt::from_i64(v.num.b ? 1 : 0);
        case Tag::BigInt: return as_bigint(v);
        default: throw Error(ErrorKind::TypeError, "TypeError: expected an integer");
    }
}

inline std::int64_t as_i64(const Value& v) {
    switch (v.tag) {
        case Tag::Int: return v.num.i;
        case Tag::Bool: return v.num.b ? 1 : 0;
        case Tag::BigInt: throw Error(ErrorKind::OverflowError, "OverflowError: Python int too large to convert to C int64");
        default: throw Error(ErrorKind::TypeError, "TypeError: expected an integer");
    }
}

inline std::uint64_t as_u64_exact(const Value& v) {
    switch (v.tag) {
        case Tag::Bool: return v.num.b ? 1ULL : 0ULL;
        case Tag::Int:
            if (v.num.i < 0) throw Error(ErrorKind::ValueError, "ValueError: expected a non-negative integer");
            return static_cast<std::uint64_t>(v.num.i);
        case Tag::BigInt: {
            const auto& bi = as_bigint(v);
            if (bi.is_negative()) throw Error(ErrorKind::ValueError, "ValueError: expected a non-negative integer");
            std::uint64_t out = 0;
            if (!bi.try_to_u64(out)) {
                throw Error(ErrorKind::OverflowError, "OverflowError: integer exceeds 64-bit unsigned range");
            }
            return out;
        }
        default: throw Error(ErrorKind::TypeError, "TypeError: expected an integer");
    }
}

inline std::uint64_t as_u64_masked(const Value& v) {
    switch (v.tag) {
        case Tag::Bool: return v.num.b ? 1ULL : 0ULL;
        case Tag::Int: return static_cast<std::uint64_t>(v.num.i);
        case Tag::BigInt: {
            const auto& bi = as_bigint(v);
            std::uint64_t mag = 0;
            if (!bi.limbs.empty()) mag |= bi.limbs[0];
            if (bi.limbs.size() >= 2) mag |= static_cast<std::uint64_t>(bi.limbs[1]) << 32;
            return bi.neg ? (std::uint64_t{0} - mag) : mag;
        }
        default: throw Error(ErrorKind::TypeError, "TypeError: expected an integer");
    }
}

inline double as_f64(const Value& v) {
    switch (v.tag) {
        case Tag::Int: return static_cast<double>(v.num.i);
        case Tag::BigInt: return as_bigint(v).to_double();
        case Tag::Float: return v.num.f;
        case Tag::Bool: return v.num.b ? 1.0 : 0.0;
        default: throw Error(ErrorKind::TypeError, "expected a number");
    }
}

inline std::uint8_t as_u8(const Value& v) {
    if (v.tag == Tag::BigInt) {
        throw Error(ErrorKind::ValueError, "ValueError: byte must be in range(0, 256)");
    }
    const std::int64_t x = as_i64(v);
    if (x < 0 || x > 255) {
        throw Error(ErrorKind::ValueError, "ValueError: byte must be in range(0, 256)");
    }
    return static_cast<std::uint8_t>(x);
}

inline bool truthy(const Value& v) noexcept {
    switch (v.tag) {
        case Tag::Nil: return false;
        case Tag::Bool: return v.num.b;
        case Tag::Int: return v.num.i != 0;
        case Tag::BigInt: return true;  // Canonical invariant: BigInt is never 0.
        case Tag::Float: return v.num.f != 0.0;
        case Tag::Str: return !as_str(v).text.empty();
        case Tag::List: return !as_list(v).items.empty();
        case Tag::Tuple: return !as_tuple(v).items.empty();
        case Tag::Dict: return !as_dict(v).items.empty();
        case Tag::Set: return !as_set(v).items.empty();
        case Tag::Range: {
            const auto& r = as_range(v);
            return range_count_u64(r.start, r.stop, r.step) > 0;
        }
        case Tag::IntArray: return !as_int_array(v).data.empty();
        case Tag::FloatArray: return !as_float_array(v).data.empty();
        case Tag::ByteBuffer: return !as_byte_buffer(v).data.empty();
        case Tag::IntView: return as_int_view(v).length > 0;
        case Tag::FloatView: return as_float_view(v).length > 0;
        case Tag::ByteView: return as_byte_view(v).length > 0;
        default: return true;
    }
}

inline bool truthy(std::int64_t v) noexcept { return v != 0; }
inline bool truthy(double v) noexcept { return v != 0.0; }
inline bool truthy(bool v) noexcept { return v; }

// ------------------------------------------------------------------ Equality & Ordering

inline bool values_equal(const Value& left, const Value& right, int depth = 0) {
    if (depth > 64) {
        throw Error("maximum comparison recursion depth exceeded");
    }
    if (is_number(left) && is_number(right)) {
        if (left.tag == Tag::Float && right.tag == Tag::Float) {
            if (depth > 0 && std::isnan(left.num.f) && std::isnan(right.num.f)) {
                return true;
            }
            return left.num.f == right.num.f;
        }
        if (left.tag == Tag::Float) {
            if (std::isnan(left.num.f)) return false;
            if (right.tag == Tag::BigInt) return as_bigint(right).cmp_double(left.num.f) == 0;
            return compare_int_double(as_i64(right), left.num.f) == PartialOrder::Equal;
        }
        if (right.tag == Tag::Float) {
            if (std::isnan(right.num.f)) return false;
            if (left.tag == Tag::BigInt) return as_bigint(left).cmp_double(right.num.f) == 0;
            return compare_int_double(as_i64(left), right.num.f) == PartialOrder::Equal;
        }
        if (left.tag == Tag::BigInt && right.tag == Tag::BigInt) {
            return as_bigint(left) == as_bigint(right);
        }
        // Canonical invariant: BigInt is strictly outside int64_t, so it never equals Int or Bool.
        if (left.tag == Tag::BigInt || right.tag == Tag::BigInt) {
            return false;
        }
        return as_i64(left) == as_i64(right);
    }
    {
        std::int64_t* ai = nullptr; std::int64_t* bi = nullptr;
        std::size_t na = 0, nb = 0;
        if (std_slice<std::int64_t>(left, ai, na) && std_slice<std::int64_t>(right, bi, nb)) {
            if (na != nb) return false;
            return na == 0 || std::equal(ai, ai + na, bi);
        }
        double* af = nullptr; double* bf = nullptr;
        if (std_slice<double>(left, af, na) && std_slice<double>(right, bf, nb)) {
            if (na != nb) return false;
            return na == 0 || std::equal(af, af + na, bf);
        }
        std::uint8_t* ab = nullptr; std::uint8_t* bb = nullptr;
        if (std_slice<std::uint8_t>(left, ab, na) && std_slice<std::uint8_t>(right, bb, nb)) {
            if (na != nb) return false;
            return na == 0 || std::equal(ab, ab + na, bb);
        }
    }
    if (left.tag != right.tag) return false;
    switch (left.tag) {
        case Tag::Nil: return true;
        case Tag::Bool: return left.num.b == right.num.b;
        case Tag::Int: return left.num.i == right.num.i;
        case Tag::BigInt: return as_bigint(left) == as_bigint(right);
        case Tag::Float:
            return (depth > 0 && std::isnan(left.num.f) && std::isnan(right.num.f))
                || left.num.f == right.num.f;
        case Tag::Str: return as_str(left).text == as_str(right).text;
        case Tag::List:
        case Tag::Tuple: {
            if (left.num.obj == right.num.obj) return true;
            const auto& a = left.tag == Tag::List ? as_list(left).items : as_tuple(left).items;
            const auto& b = right.tag == Tag::List ? as_list(right).items : as_tuple(right).items;
            if (a.size() != b.size()) return false;
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (!values_equal(a[i], b[i], depth + 1)) return false;
            }
            return true;
        }
        case Tag::Set: {
            if (left.num.obj == right.num.obj) return true;
            const auto& a = as_set(left).items;
            const auto& b = as_set(right).items;
            if (a.size() != b.size()) return false;
            for (const auto& item : a) {
                bool found = false;
                for (const auto& cand : b) {
                    if (values_equal(item, cand, depth + 1)) {
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
            return true;
        }
        case Tag::Dict: {
            if (left.num.obj == right.num.obj) return true;
            const auto& a = as_dict(left).items;
            const auto& b = as_dict(right).items;
            if (a.size() != b.size()) return false;
            for (const auto& kv : a) {
                bool found = false;
                for (const auto& cand : b) {
                    if (values_equal(kv.first, cand.first, depth + 1)
                        && values_equal(kv.second, cand.second, depth + 1)) {
                        found = true;
                        break;
                    }
                }
                if (!found) return false;
            }
            return true;
        }
        default:
            return left.num.obj == right.num.obj;
    }
}

inline PartialOrder compare_values(const Value& left, const Value& right, int depth = 0) {
    if (depth > 64) {
        throw Error("maximum comparison recursion depth exceeded");
    }
    if (is_number(left) && is_number(right)) {
        if (left.tag == Tag::Float && right.tag == Tag::Float) {
            if (std::isnan(left.num.f) || std::isnan(right.num.f)) return PartialOrder::Unordered;
            return left.num.f < right.num.f ? PartialOrder::Less
                : (left.num.f > right.num.f ? PartialOrder::Greater : PartialOrder::Equal);
        }
        if (left.tag == Tag::Float) {
            if (std::isnan(left.num.f)) return PartialOrder::Unordered;
            if (right.tag == Tag::BigInt) {
                const int c = as_bigint(right).cmp_double(left.num.f);
                return c < 0 ? PartialOrder::Greater : (c > 0 ? PartialOrder::Less : PartialOrder::Equal);
            }
            const PartialOrder rev = compare_int_double(as_i64(right), left.num.f);
            if (rev == PartialOrder::Less) return PartialOrder::Greater;
            if (rev == PartialOrder::Greater) return PartialOrder::Less;
            return rev;
        }
        if (right.tag == Tag::Float) {
            if (std::isnan(right.num.f)) return PartialOrder::Unordered;
            if (left.tag == Tag::BigInt) {
                const int c = as_bigint(left).cmp_double(right.num.f);
                return c < 0 ? PartialOrder::Less : (c > 0 ? PartialOrder::Greater : PartialOrder::Equal);
            }
            return compare_int_double(as_i64(left), right.num.f);
        }
        if (left.tag == Tag::BigInt && right.tag == Tag::BigInt) {
            const int c = BigInt::compare(as_bigint(left), as_bigint(right));
            return c < 0 ? PartialOrder::Less : (c > 0 ? PartialOrder::Greater : PartialOrder::Equal);
        }
        if (left.tag == Tag::BigInt) {
            return as_bigint(left).neg ? PartialOrder::Less : PartialOrder::Greater;
        }
        if (right.tag == Tag::BigInt) {
            return as_bigint(right).neg ? PartialOrder::Greater : PartialOrder::Less;
        }
        const std::int64_t a = as_i64(left);
        const std::int64_t b = as_i64(right);
        return a < b ? PartialOrder::Less : (a > b ? PartialOrder::Greater : PartialOrder::Equal);
    }
    if (left.tag == Tag::Str && right.tag == Tag::Str) {
        const int c = as_str(left).text.compare(as_str(right).text);
        return c < 0 ? PartialOrder::Less : (c > 0 ? PartialOrder::Greater : PartialOrder::Equal);
    }
    if ((left.tag == Tag::List && right.tag == Tag::List)
        || (left.tag == Tag::Tuple && right.tag == Tag::Tuple)) {
        const auto& a = left.tag == Tag::List ? as_list(left).items : as_tuple(left).items;
        const auto& b = right.tag == Tag::List ? as_list(right).items : as_tuple(right).items;
        const std::size_t n = std::min(a.size(), b.size());
        for (std::size_t i = 0; i < n; ++i) {
            if (!values_equal(a[i], b[i], depth + 1)) {
                return compare_values(a[i], b[i], depth + 1);
            }
        }
        return a.size() < b.size() ? PartialOrder::Less
            : (a.size() > b.size() ? PartialOrder::Greater : PartialOrder::Equal);
    }
    throw Error("values are not orderable");
}

// ------------------------------------------------------------------ Formatting (str / repr)

inline std::string format_double(double v) {
    if (std::isnan(v)) return "nan";
    if (std::isinf(v)) return std::signbit(v) ? "-inf" : "inf";
    std::ostringstream oss;
    oss.precision(16);
    oss << v;
    std::string out = oss.str();
    if (out.find('.') == std::string::npos && out.find('e') == std::string::npos && out.find('E') == std::string::npos) {
        out += ".0";
    }
    return out;
}

inline std::string repr_string(const std::string& text) {
    std::string out = "'";
    for (unsigned char ch : text) {
        if (ch == '\\') out += "\\\\";
        else if (ch == '\'') out += "\\'";
        else if (ch == '\n') out += "\\n";
        else if (ch == '\r') out += "\\r";
        else if (ch == '\t') out += "\\t";
        else out.push_back(static_cast<char>(ch));
    }
    out += "'";
    return out;
}

inline std::string format_value(const Value& v, bool repr_mode = false, int depth = 0) {
    if (depth > 32) return "...";
    switch (v.tag) {
        case Tag::Nil: return "None";
        case Tag::Bool: return v.num.b ? "True" : "False";
        case Tag::Int: return std::to_string(v.num.i);
        case Tag::BigInt: return as_bigint(v).to_decimal_str();
        case Tag::Float: return format_double(v.num.f);
        case Tag::Str: return repr_mode ? repr_string(as_str(v).text) : as_str(v).text;
        case Tag::List: {
            std::string out = "[";
            const auto& items = as_list(v).items;
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i > 0) out += ", ";
                out += format_value(items[i], true, depth + 1);
            }
            out += "]";
            return out;
        }
        case Tag::Tuple: {
            std::string out = "(";
            const auto& items = as_tuple(v).items;
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i > 0) out += ", ";
                out += format_value(items[i], true, depth + 1);
            }
            if (items.size() == 1) out += ",";
            out += ")";
            return out;
        }
        case Tag::Dict: {
            std::string out = "{";
            const auto& items = as_dict(v).items;
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i > 0) out += ", ";
                out += format_value(items[i].first, true, depth + 1);
                out += ": ";
                out += format_value(items[i].second, true, depth + 1);
            }
            out += "}";
            return out;
        }
        case Tag::Set: {
            const auto& items = as_set(v).items;
            if (items.empty()) return "set()";
            std::string out = "{";
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (i > 0) out += ", ";
                out += format_value(items[i], true, depth + 1);
            }
            out += "}";
            return out;
        }
        case Tag::Range: {
            const auto& r = as_range(v);
            if (r.step == 1) {
                return "range(" + std::to_string(r.start) + ", " + std::to_string(r.stop) + ")";
            }
            return "range(" + std::to_string(r.start) + ", " + std::to_string(r.stop) + ", " + std::to_string(r.step) + ")";
        }
        case Tag::Func: return "<function>";
        case Tag::Cell: return "<cell>";
        case Tag::Module: return "<module '" + as_module(v).name + "'>";
        case Tag::IntArray:
        case Tag::IntView: {
            std::int64_t* p = nullptr; std::size_t n = 0;
            std_slice<std::int64_t>(v, p, n);
            std::string out = (v.tag == Tag::IntArray ? "IntArray([" : "IntView([");
            const std::size_t lim = std::min<std::size_t>(n, 16);
            for (std::size_t i = 0; i < lim; ++i) {
                if (i > 0) out += ", ";
                out += std::to_string(p[i]);
            }
            if (n > lim) out += ", ...";
            return out + "])";
        }
        case Tag::FloatArray:
        case Tag::FloatView: {
            double* p = nullptr; std::size_t n = 0;
            std_slice<double>(v, p, n);
            std::string out = (v.tag == Tag::FloatArray ? "FloatArray([" : "FloatView([");
            const std::size_t lim = std::min<std::size_t>(n, 16);
            for (std::size_t i = 0; i < lim; ++i) {
                if (i > 0) out += ", ";
                out += format_double(p[i]);
            }
            if (n > lim) out += ", ...";
            return out + "])";
        }
        case Tag::ByteBuffer:
        case Tag::ByteView: {
            std::uint8_t* p = nullptr; std::size_t n = 0;
            std_slice<std::uint8_t>(v, p, n);
            std::string out = (v.tag == Tag::ByteBuffer ? "ByteBuffer([" : "ByteView([");
            const std::size_t lim = std::min<std::size_t>(n, 16);
            for (std::size_t i = 0; i < lim; ++i) {
                if (i > 0) out += ", ";
                out += std::to_string(p[i]);
            }
            if (n > lim) out += ", ...";
            return out + "])";
        }
        case Tag::FastRng: return "<FastRng>";
        default: return "<object>";
    }
}

// ------------------------------------------------------------------ Container helpers

inline bool is_hashable(const Value& v, int depth = 0) {
    if (depth > 64) {
        throw Error("maximum hashability recursion depth exceeded");
    }
    switch (v.tag) {
        case Tag::Nil:
        case Tag::Bool:
        case Tag::Int:
        case Tag::BigInt:
        case Tag::Float:
        case Tag::Str:
        case Tag::Func:
        case Tag::Range:
        case Tag::File:
        case Tag::Module:
        case Tag::FastRng:
            return true;
        case Tag::Tuple:
            for (const auto& el : as_tuple(v).items) {
                if (!is_hashable(el, depth + 1)) return false;
            }
            return true;
        default:
            return false;
    }
}

inline void ensure_hashable(const Value& v) {
    if (!is_hashable(v)) {
        throw Error(ErrorKind::TypeError, "unhashable type");
    }
}

// Unified Python-compatible hash preserving `a == b => hash_value(a) == hash_value(b)`
// across `Bool`, `Int`, `BigInt`, and exact integer-valued `Float`.
inline std::int64_t hash_value(const Value& v, int depth = 0) {
    if (depth > 64) {
        throw Error(ErrorKind::RecursionError, "maximum hash recursion depth exceeded");
    }
    switch (v.tag) {
        case Tag::Nil: return 0x12345678LL;
        case Tag::Bool: return hash_int64(v.num.b ? 1 : 0);
        case Tag::Int: return hash_int64(v.num.i);
        case Tag::BigInt: return as_bigint(v).hash_i64();
        case Tag::Float: return hash_double(v.num.f);
        case Tag::Str: {
            std::uint64_t h = 14695981039346656037ULL;
            for (unsigned char ch : as_str(v).text) {
                h ^= static_cast<std::uint64_t>(ch);
                h *= 1099511628211ULL;
            }
            const std::int64_t s = static_cast<std::int64_t>(h);
            return s == -1 ? -2 : s;
        }
        case Tag::Tuple: {
            std::uint64_t acc = 0x345678ULL;
            for (const auto& el : as_tuple(v).items) {
                acc = (acc * 1000003ULL) ^ static_cast<std::uint64_t>(hash_value(el, depth + 1));
            }
            const std::int64_t s = static_cast<std::int64_t>(acc ^ as_tuple(v).items.size());
            return s == -1 ? -2 : s;
        }
        case Tag::Range: {
            const auto& r = as_range(v);
            const std::uint64_t h = static_cast<std::uint64_t>(r.start) * 1000003ULL
                                  ^ static_cast<std::uint64_t>(r.stop) * 1000033ULL
                                  ^ static_cast<std::uint64_t>(r.step);
            const std::int64_t s = static_cast<std::int64_t>(h);
            return s == -1 ? -2 : s;
        }
        case Tag::Func:
        case Tag::File:
        case Tag::Module:
        case Tag::FastRng: {
            const auto ptr_h = static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(v.num.obj));
            return ptr_h == -1 ? -2 : ptr_h;
        }
        default:
            throw Error(ErrorKind::TypeError, "unhashable type");
    }
}

inline bool dict_key_equal(const Value& a, const Value& b, int depth = 0) {
    if (depth > 64) {
        throw Error("maximum comparison recursion depth exceeded");
    }
    if (a.tag == Tag::Float && b.tag == Tag::Float && std::isnan(a.num.f) && std::isnan(b.num.f)) {
        return true;
    }
    if (a.tag == Tag::Tuple && b.tag == Tag::Tuple) {
        const auto& ta = as_tuple(a).items;
        const auto& tb = as_tuple(b).items;
        if (ta.size() != tb.size()) return false;
        for (std::size_t i = 0; i < ta.size(); ++i) {
            if (!dict_key_equal(ta[i], tb[i], depth + 1)) return false;
        }
        return true;
    }
    return values_equal(a, b, depth);
}

inline Value* dict_find(DictObj& d, const Value& key) {
    ensure_hashable(key);
    for (auto& kv : d.items) {
        if (dict_key_equal(kv.first, key)) return &kv.second;
    }
    return nullptr;
}

inline void dict_set(
    DictObj& d,
    const Value& key,
    Value val,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    ensure_hashable(key);
    for (auto& kv : d.items) {
        if (dict_key_equal(kv.first, key)) {
            kv.second = std::move(val);
            return;
        }
    }
    if (d.items.size() >= max_seq_len) {
        throw Error(ErrorKind::MemoryError, "resource_limit: dict size exceeds limit");
    }
    d.items.emplace_back(key, std::move(val));
}

inline void set_add(SetObj& s, const Value& item) {
    ensure_hashable(item);
    for (const auto& existing : s.items) {
        if (dict_key_equal(existing, item)) return;
    }
    s.items.push_back(item);
}

inline bool set_contains(const SetObj& s, const Value& item) {
    ensure_hashable(item);
    for (const auto& existing : s.items) {
        if (dict_key_equal(existing, item)) return true;
    }
    return false;
}

inline void dict_set_val(const Value& d, const Value& key, Value val) {
    dict_set(as_dict(d), key, std::move(val));
}

inline Value make_set_from(const std::vector<Value>& items) {
    Value res = make_set();
    auto& s = as_set(res);
    for (const auto& item : items) {
        set_add(s, item);
    }
    return res;
}

inline Value make_closure_legacy(TrampolineFn fn, std::vector<Value> cells, std::size_t arity) {
    auto obj = make_rc<FuncObj>();
    obj->fn = fn;
    obj->cells = std::move(cells);
    obj->legacy = true;
    obj->legacy_arity = arity;
    return Value::from_obj(Tag::Func, std::move(obj));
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
    auto obj = make_rc<FuncObj>();
    obj->fn = fn;
    obj->cells = std::move(cells);
    obj->legacy = false;
    obj->parameter_names = std::move(parameter_names);
    obj->defaults = std::move(defaults);
    obj->positional_count = positional_count;
    obj->positional_only_count = positional_only_count;
    obj->has_varargs = has_varargs;
    obj->vararg_name = std::move(vararg_name);
    obj->has_kwargs = has_kwargs;
    obj->kwarg_name = std::move(kwarg_name);
    return Value::from_obj(Tag::Func, std::move(obj));
}

inline void store_attr(const Value&, const std::string& attr, const Value&) {
    throw Error("setting attribute '" + attr + "' is not supported in standalone AOT; use --target=pyext");
}

inline std::size_t length_of(const Value& v) {
    switch (v.tag) {
        case Tag::Str: return utf8_codepoint_len(as_str(v).text);
        case Tag::List: return as_list(v).items.size();
        case Tag::Tuple: return as_tuple(v).items.size();
        case Tag::Dict: return as_dict(v).items.size();
        case Tag::Set: return as_set(v).items.size();
        case Tag::Range: {
            const auto& r = as_range(v);
            const std::uint64_t cnt = range_count_u64(r.start, r.stop, r.step);
            if (cnt > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                throw Error("OverflowError: Python int too large to convert to C ssize_t");
            }
            return static_cast<std::size_t>(cnt);
        }
        case Tag::IntArray: return as_int_array(v).data.size();
        case Tag::FloatArray: return as_float_array(v).data.size();
        case Tag::ByteBuffer: return as_byte_buffer(v).data.size();
        case Tag::IntView: return as_int_view(v).length;
        case Tag::FloatView: return as_float_view(v).length;
        case Tag::ByteView: return as_byte_view(v).length;
        default: throw Error("object has no len()");
    }
}

// ------------------------------------------------------------------ Iteration

inline Value get_iter(const Value& iterable) {
    if (iterable.tag == Tag::Iter) return iterable;
    auto it = make_rc<IterObj>();
    it->source = iterable;
    switch (iterable.tag) {
        case Tag::List: it->kind = IterObj::Kind::List; break;
        case Tag::Tuple: it->kind = IterObj::Kind::Tuple; break;
        case Tag::Str: it->kind = IterObj::Kind::Str; break;
        case Tag::Dict: it->kind = IterObj::Kind::Dict; break;
        case Tag::Set: it->kind = IterObj::Kind::Set; break;
        case Tag::Range: {
            it->kind = IterObj::Kind::Range;
            const auto& r = as_range(iterable);
            it->range_state = make_range_state(r.start, r.stop, r.step);
            break;
        }
        case Tag::IntArray: it->kind = IterObj::Kind::IntArray; break;
        case Tag::FloatArray: it->kind = IterObj::Kind::FloatArray; break;
        case Tag::ByteBuffer: it->kind = IterObj::Kind::ByteBuffer; break;
        case Tag::IntView: it->kind = IterObj::Kind::IntView; break;
        case Tag::FloatView: it->kind = IterObj::Kind::FloatView; break;
        case Tag::ByteView: it->kind = IterObj::Kind::ByteView; break;
        default: throw Error("object is not iterable");
    }
    return Value::from_obj(Tag::Iter, std::move(it));
}

inline bool iter_next(const Value& iter_val, Value& out) {
    if (iter_val.tag != Tag::Iter) {
        throw Error("FOR_ITER target is not an iterator");
    }
    auto& it = as_iter(iter_val);
    switch (it.kind) {
        case IterObj::Kind::List: {
            const auto& items = as_list(it.source).items;
            if (it.index >= items.size()) return false;
            out = items[it.index++];
            return true;
        }
        case IterObj::Kind::Tuple: {
            const auto& items = as_tuple(it.source).items;
            if (it.index >= items.size()) return false;
            out = items[it.index++];
            return true;
        }
        case IterObj::Kind::Str: {
            const auto& s = as_str(it.source).text;
            if (it.index >= s.size()) return false;
            const std::size_t w = utf8_char_width(s, it.index);
            out = make_str(s.substr(it.index, w));
            it.index += w;
            return true;
        }
        case IterObj::Kind::Dict: {
            const auto& items = as_dict(it.source).items;
            if (it.index >= items.size()) return false;
            out = items[it.index++].first;
            return true;
        }
        case IterObj::Kind::Set: {
            const auto& items = as_set(it.source).items;
            if (it.index >= items.size()) return false;
            out = items[it.index++];
            return true;
        }
        case IterObj::Kind::Range: {
            std::int64_t val = 0;
            if (!range_next(it.range_state, val)) return false;
            out = Value::from_int(val);
            return true;
        }
        case IterObj::Kind::IntArray:
        case IterObj::Kind::IntView: {
            std::int64_t* p = nullptr; std::size_t n = 0;
            std_slice<std::int64_t>(it.source, p, n);
            if (it.index >= n) return false;
            out = Value::from_int(p[it.index++]);
            return true;
        }
        case IterObj::Kind::FloatArray:
        case IterObj::Kind::FloatView: {
            double* p = nullptr; std::size_t n = 0;
            std_slice<double>(it.source, p, n);
            if (it.index >= n) return false;
            out = Value::from_float(p[it.index++]);
            return true;
        }
        case IterObj::Kind::ByteBuffer:
        case IterObj::Kind::ByteView: {
            std::uint8_t* p = nullptr; std::size_t n = 0;
            std_slice<std::uint8_t>(it.source, p, n);
            if (it.index >= n) return false;
            out = Value::from_int(static_cast<std::int64_t>(p[it.index++]));
            return true;
        }
    }
    return false;
}

inline std::vector<Value> unpack_sequence(const Value& iterable, std::size_t count) {
    Value it = get_iter(iterable);
    std::vector<Value> out;
    out.reserve(count);
    Value item;
    for (std::size_t i = 0; i < count; ++i) {
        if (!iter_next(it, item)) {
            throw Error("not enough values to unpack");
        }
        out.push_back(std::move(item));
    }
    if (iter_next(it, item)) {
        throw Error("too many values to unpack");
    }
    return out;
}

// ------------------------------------------------------------------ Slicing & Indexing

inline Value build_slice(const Value& lower, const Value& upper, const Value& step) {
    auto s = make_rc<SliceObj>();
    if (lower.tag != Tag::Nil) { s->has_start = true; s->start = as_i64(lower); }
    if (upper.tag != Tag::Nil) { s->has_stop = true; s->stop = as_i64(upper); }
    if (step.tag != Tag::Nil) {
        s->has_step = true;
        s->step = as_i64(step);
        if (s->step == 0) throw Error("slice step cannot be zero");
    }
    return Value::from_obj(Tag::Slice, std::move(s));
}

inline void adjust_slice(const SliceObj& sl, std::int64_t len, std::int64_t& start, std::int64_t& stop, std::int64_t& step) noexcept {
    step = sl.has_step ? sl.step : 1;
    if (step > 0) {
        start = sl.has_start ? sl.start : 0;
        stop = sl.has_stop ? sl.stop : len;
        if (start < 0) start += len;
        if (stop < 0) stop += len;
        if (start < 0) start = 0;
        if (start > len) start = len;
        if (stop < 0) stop = 0;
        if (stop > len) stop = len;
    } else {
        start = sl.has_start ? sl.start : (len - 1);
        stop = sl.has_stop ? sl.stop : -1;
        if (start < 0) start += len;
        if (sl.has_stop && stop < 0) stop += len;
        if (start < -1) start = -1;
        if (start >= len) start = len - 1;
        if (stop < -1) stop = -1;
        if (stop >= len) stop = len - 1;
    }
}

inline Value index_get(const Value& obj, const Value& key) {
    if (key.tag == Tag::Slice) {
        const auto& sl = as_slice(key);
        if (obj.tag == Tag::List || obj.tag == Tag::Tuple) {
            const auto& src = obj.tag == Tag::List ? as_list(obj).items : as_tuple(obj).items;
            std::int64_t start = 0, stop = 0, step = 1;
            adjust_slice(sl, static_cast<std::int64_t>(src.size()), start, stop, step);
            const std::uint64_t count = range_count_u64(start, stop, step);
            std::vector<Value> out;
            out.reserve(static_cast<std::size_t>(count));
            std::int64_t cur = start;
            for (std::uint64_t k = 0; k < count; ++k) {
                out.push_back(src[static_cast<std::size_t>(cur)]);
                if (k + 1 < count) cur += step;
            }
            return obj.tag == Tag::List ? make_list(std::move(out)) : make_tuple(std::move(out));
        }
        if (obj.tag == Tag::Str) {
            const auto& text = as_str(obj).text;
            std::vector<std::string> cps;
            for (std::size_t idx = 0; idx < text.size();) {
                const std::size_t w = utf8_char_width(text, idx);
                cps.push_back(text.substr(idx, w));
                idx += w;
            }
            std::int64_t start = 0, stop = 0, step = 1;
            adjust_slice(sl, static_cast<std::int64_t>(cps.size()), start, stop, step);
            const std::uint64_t count = range_count_u64(start, stop, step);
            std::string out;
            std::int64_t cur = start;
            for (std::uint64_t k = 0; k < count; ++k) {
                out += cps[static_cast<std::size_t>(cur)];
                if (k + 1 < count) cur += step;
            }
            return make_str(std::move(out));
        }
        if (obj.tag == Tag::IntArray || obj.tag == Tag::IntView) {
            std::int64_t* p = nullptr; std::size_t n = 0;
            std_slice<std::int64_t>(obj, p, n);
            std::int64_t start = 0, stop = 0, step = 1;
            adjust_slice(sl, static_cast<std::int64_t>(n), start, stop, step);
            const std::uint64_t count = range_count_u64(start, stop, step);
            std::vector<std::int64_t> out;
            out.reserve(static_cast<std::size_t>(count));
            std::int64_t cur = start;
            for (std::uint64_t k = 0; k < count; ++k) {
                out.push_back(p[static_cast<std::size_t>(cur)]);
                if (k + 1 < count) cur += step;
            }
            return make_int_array(std::move(out));
        }
        if (obj.tag == Tag::FloatArray || obj.tag == Tag::FloatView) {
            double* p = nullptr; std::size_t n = 0;
            std_slice<double>(obj, p, n);
            std::int64_t start = 0, stop = 0, step = 1;
            adjust_slice(sl, static_cast<std::int64_t>(n), start, stop, step);
            const std::uint64_t count = range_count_u64(start, stop, step);
            std::vector<double> out;
            out.reserve(static_cast<std::size_t>(count));
            std::int64_t cur = start;
            for (std::uint64_t k = 0; k < count; ++k) {
                out.push_back(p[static_cast<std::size_t>(cur)]);
                if (k + 1 < count) cur += step;
            }
            return make_float_array(std::move(out));
        }
        if (obj.tag == Tag::ByteBuffer || obj.tag == Tag::ByteView) {
            std::uint8_t* p = nullptr; std::size_t n = 0;
            std_slice<std::uint8_t>(obj, p, n);
            std::int64_t start = 0, stop = 0, step = 1;
            adjust_slice(sl, static_cast<std::int64_t>(n), start, stop, step);
            const std::uint64_t count = range_count_u64(start, stop, step);
            std::vector<std::uint8_t> out;
            out.reserve(static_cast<std::size_t>(count));
            std::int64_t cur = start;
            for (std::uint64_t k = 0; k < count; ++k) {
                out.push_back(p[static_cast<std::size_t>(cur)]);
                if (k + 1 < count) cur += step;
            }
            return make_byte_buffer(std::move(out));
        }
        throw Error("object is not sliceable");
    }
    if (obj.tag == Tag::Dict) {
        Value* found = dict_find(as_dict(obj), key);
        if (found == nullptr) throw Error("KeyError: " + format_value(key, true));
        return *found;
    }
    if (obj.tag == Tag::List || obj.tag == Tag::Tuple) {
        const auto& src = obj.tag == Tag::List ? as_list(obj).items : as_tuple(obj).items;
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(src.size());
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("index out of range");
        return src[static_cast<std::size_t>(idx)];
    }
    if (obj.tag == Tag::Str) {
        const auto& text = as_str(obj).text;
        const auto len = static_cast<std::int64_t>(utf8_codepoint_len(text));
        std::int64_t idx = as_i64(key);
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("string index out of range");
        return make_str(utf8_codepoint_at(text, static_cast<std::size_t>(idx)));
    }
    if (obj.tag == Tag::Range) {
        const auto& r = as_range(obj);
        const std::uint64_t cnt = range_count_u64(r.start, r.stop, r.step);
        const std::int64_t raw_idx = as_i64(key);
        std::uint64_t uidx = 0;
        if (raw_idx >= 0) {
            uidx = static_cast<std::uint64_t>(raw_idx);
            if (uidx >= cnt) throw Error("range object index out of range");
        } else {
            const std::uint64_t mag = 0ULL - static_cast<std::uint64_t>(raw_idx);
            if (mag > cnt) throw Error("range object index out of range");
            uidx = cnt - mag;
        }
        const std::uint64_t val_u = static_cast<std::uint64_t>(r.start)
            + uidx * static_cast<std::uint64_t>(r.step);
        return Value::from_int(static_cast<std::int64_t>(val_u));
    }
    if (obj.tag == Tag::IntArray || obj.tag == Tag::IntView) {
        std::int64_t* p = nullptr; std::size_t n = 0;
        std_slice<std::int64_t>(obj, p, n);
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(n);
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("index out of range");
        return Value::from_int(p[static_cast<std::size_t>(idx)]);
    }
    if (obj.tag == Tag::FloatArray || obj.tag == Tag::FloatView) {
        double* p = nullptr; std::size_t n = 0;
        std_slice<double>(obj, p, n);
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(n);
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("index out of range");
        return Value::from_float(p[static_cast<std::size_t>(idx)]);
    }
    if (obj.tag == Tag::ByteBuffer || obj.tag == Tag::ByteView) {
        std::uint8_t* p = nullptr; std::size_t n = 0;
        std_slice<std::uint8_t>(obj, p, n);
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(n);
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("index out of range");
        return Value::from_int(static_cast<std::int64_t>(p[static_cast<std::size_t>(idx)]));
    }
    throw Error("object is not subscriptable");
}

inline void index_set(
    const Value& obj,
    const Value& key,
    Value val,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    if (obj.tag == Tag::Dict) {
        dict_set(as_dict(obj), key, std::move(val), max_seq_len);
        return;
    }
    if (obj.tag == Tag::List) {
        auto& items = as_list(obj).items;
        if (key.tag == Tag::Slice) {
            const auto& sl = as_slice(key);
            std::int64_t start = 0, stop = 0, step = 1;
            adjust_slice(sl, static_cast<std::int64_t>(items.size()), start, stop, step);
            Value it = get_iter(val);
            std::vector<Value> repl;
            Value item;
            if (step == 1) {
                const std::int64_t end = std::max(start, stop);
                const std::size_t erased = static_cast<std::size_t>(end - start);
                const std::size_t base_len = items.size() - erased;
                if (base_len > max_seq_len) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: list size exceeds limit");
                }
                const std::size_t repl_limit = max_seq_len - base_len;
                while (iter_next(it, item)) {
                    if (repl.size() >= repl_limit) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: list size exceeds limit");
                    }
                    repl.push_back(std::move(item));
                }
                items.erase(items.begin() + start, items.begin() + end);
                items.insert(items.begin() + start, repl.begin(), repl.end());
                return;
            }
            const std::uint64_t count = range_count_u64(start, stop, step);
            if (count > static_cast<std::uint64_t>(max_seq_len)) {
                throw Error(ErrorKind::MemoryError, "resource_limit: list size exceeds limit");
            }
            while (iter_next(it, item)) {
                if (repl.size() >= max_seq_len) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: list size exceeds limit");
                }
                repl.push_back(std::move(item));
            }
            std::vector<std::size_t> positions;
            positions.reserve(static_cast<std::size_t>(count));
            std::int64_t cur = start;
            for (std::uint64_t k = 0; k < count; ++k) {
                positions.push_back(static_cast<std::size_t>(cur));
                if (k + 1 < count) cur += step;
            }
            if (positions.size() != repl.size()) {
                throw Error("attempt to assign sequence of wrong size to extended slice");
            }
            for (std::size_t i = 0; i < positions.size(); ++i) {
                items[positions[i]] = std::move(repl[i]);
            }
            return;
        }
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(items.size());
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("list assignment index out of range");
        items[static_cast<std::size_t>(idx)] = std::move(val);
        return;
    }
    if (obj.tag == Tag::IntArray || obj.tag == Tag::IntView) {
        std::int64_t* p = nullptr; std::size_t n = 0;
        std_slice<std::int64_t>(obj, p, n);
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(n);
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("index out of range");
        p[static_cast<std::size_t>(idx)] = as_i64(val);
        return;
    }
    if (obj.tag == Tag::FloatArray || obj.tag == Tag::FloatView) {
        double* p = nullptr; std::size_t n = 0;
        std_slice<double>(obj, p, n);
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(n);
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("index out of range");
        p[static_cast<std::size_t>(idx)] = as_f64(val);
        return;
    }
    if (obj.tag == Tag::ByteBuffer || obj.tag == Tag::ByteView) {
        std::uint8_t* p = nullptr; std::size_t n = 0;
        std_slice<std::uint8_t>(obj, p, n);
        std::int64_t idx = as_i64(key);
        const auto len = static_cast<std::int64_t>(n);
        if (idx < 0) idx += len;
        if (idx < 0 || idx >= len) throw Error("index out of range");
        p[static_cast<std::size_t>(idx)] = as_u8(val);
        return;
    }
    throw Error("object does not support item assignment");
}

inline Value list_extend(
    const Value& target,
    const Value& iterable,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    if (target.tag != Tag::List) throw Error("LIST_EXTEND target must be a list");
    auto& items = as_list(target).items;
    if (items.size() > max_seq_len) {
        throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
    }
    if (iterable.tag == Tag::List && iterable.num.obj == target.num.obj) {
        if (items.size() > max_seq_len - items.size()) {
            throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
        }
        const std::vector<Value> copy = items;
        items.reserve(items.size() + copy.size());
        items.insert(items.end(), copy.begin(), copy.end());
        return target;
    }
    const auto check_add_len = [&](std::size_t extra) {
        if (extra > max_seq_len - items.size()) {
            throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
        }
    };
    if (iterable.tag == Tag::List) check_add_len(as_list(iterable).items.size());
    else if (iterable.tag == Tag::Tuple) check_add_len(as_tuple(iterable).items.size());
    else if (iterable.tag == Tag::Dict) check_add_len(as_dict(iterable).items.size());
    else if (iterable.tag == Tag::Set) check_add_len(as_set(iterable).items.size());
    else if (iterable.tag == Tag::Str) check_add_len(utf8_codepoint_len(as_str(iterable).text));
    else if (iterable.tag == Tag::IntArray) check_add_len(as_int_array(iterable).data.size());
    else if (iterable.tag == Tag::FloatArray) check_add_len(as_float_array(iterable).data.size());
    else if (iterable.tag == Tag::ByteBuffer) check_add_len(as_byte_buffer(iterable).data.size());
    else if (iterable.tag == Tag::IntView) check_add_len(as_int_view(iterable).length);
    else if (iterable.tag == Tag::FloatView) check_add_len(as_float_view(iterable).length);
    else if (iterable.tag == Tag::ByteView) check_add_len(as_byte_view(iterable).length);
    else if (iterable.tag == Tag::Range) {
        const auto& r = as_range(iterable);
        std::uint64_t rlen = 0;
        if (r.step > 0 && r.start < r.stop) {
            const auto span = static_cast<std::uint64_t>(r.stop) - static_cast<std::uint64_t>(r.start);
            rlen = (span - 1ULL) / static_cast<std::uint64_t>(r.step) + 1ULL;
        } else if (r.step < 0 && r.start > r.stop) {
            const auto span = static_cast<std::uint64_t>(r.start) - static_cast<std::uint64_t>(r.stop);
            const auto ustep = 0ULL - static_cast<std::uint64_t>(r.step);
            rlen = (span - 1ULL) / ustep + 1ULL;
        }
        if (rlen > static_cast<std::uint64_t>(max_seq_len - items.size())) {
            throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
        }
    }
    if (iterable.tag == Tag::Iter && as_iter(iterable).source.obj_ptr() == target.num.obj) {
        std::vector<Value> staged;
        Value item;
        while (iter_next(iterable, item)) {
            if (staged.size() >= max_seq_len - items.size()) {
                throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
            }
            staged.push_back(std::move(item));
        }
        items.reserve(items.size() + staged.size());
        for (auto& v : staged) items.push_back(std::move(v));
        return target;
    }
    Value it = get_iter(iterable);
    Value item;
    while (iter_next(it, item)) {
        if (items.size() >= max_seq_len) {
            throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
        }
        items.push_back(std::move(item));
    }
    return target;
}

inline Value dict_update(
    const Value& target,
    const Value& mapping,
    bool strict_keywords,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    if (target.tag != Tag::Dict) throw Error("dict target must be a dictionary");
    if (mapping.tag != Tag::Dict) throw Error("argument after ** must be a mapping");
    auto& dst = as_dict(target);
    if (dst.items.size() > max_seq_len) {
        throw Error(ErrorKind::MemoryError, "resource_limit: dict size exceeds limit");
    }
    const bool aliased = (target.num.obj == mapping.num.obj);
    if (aliased) {
        if (strict_keywords && !dst.items.empty()) {
            const auto& first_k = dst.items.front().first;
            if (first_k.tag != Tag::Str) throw Error("keywords must be strings");
            throw Error("got multiple values for keyword argument '" + as_str(first_k).text + "'");
        }
        return target;
    }
    const auto& src_items = as_dict(mapping).items;
    if (src_items.size() > max_seq_len) {
        throw Error(ErrorKind::MemoryError, "resource_limit: dict size exceeds limit");
    }
    std::size_t new_keys = 0;
    for (const auto& kv : src_items) {
        if (strict_keywords && kv.first.tag != Tag::Str) {
            throw Error("keywords must be strings");
        }
        Value* existing = dict_find(dst, kv.first);
        if (existing != nullptr) {
            if (strict_keywords) {
                throw Error("got multiple values for keyword argument '" + as_str(kv.first).text + "'");
            }
        } else {
            ++new_keys;
            if (new_keys > max_seq_len - dst.items.size()) {
                throw Error(ErrorKind::MemoryError, "resource_limit: dict size exceeds limit");
            }
        }
    }
    for (const auto& kv : src_items) {
        dict_set(dst, kv.first, kv.second);
    }
    return target;
}

inline Value concat_values(const std::vector<Value>& parts) {
    if (parts.empty()) return make_str("");
    const Tag kind = parts[0].tag;
    if (kind == Tag::Str) {
        std::string out;
        for (const auto& p : parts) {
            if (p.tag != Tag::Str) throw Error("Concat requires homogeneous types");
            out += as_str(p).text;
        }
        return make_str(std::move(out));
    }
    if (kind == Tag::List || kind == Tag::Tuple) {
        std::vector<Value> out;
        for (const auto& p : parts) {
            if (p.tag != kind) throw Error("Concat requires homogeneous types");
            const auto& src = kind == Tag::List ? as_list(p).items : as_tuple(p).items;
            out.insert(out.end(), src.begin(), src.end());
        }
        return kind == Tag::List ? make_list(std::move(out)) : make_tuple(std::move(out));
    }
    throw Error("Concat requires homogeneous types");
}

// ------------------------------------------------------------------ Binary & Unary Ops

inline Value unary_invert(const Value& operand) {
    if (operand.tag == Tag::Int) return Value::from_int(~operand.num.i);
    if (operand.tag == Tag::Bool) return Value::from_int(~static_cast<std::int64_t>(operand.num.b ? 1 : 0));
    if (operand.tag == Tag::BigInt) return Value::from_bigint(as_bigint(operand).bit_not());
    throw Error(ErrorKind::TypeError, "bad operand type for unary ~");
}

inline Value binop(
    int op,
    const Value& left,
    const Value& right,
    bool fast_i64 = false,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    // In-place sub-opcodes (BinOp 23..34): mutate mutable containers in place and
    // preserve object identity/aliasing; immutable operands delegate to base ops.
    if (op >= 23 && op <= 34) {
        switch (op) {
            case 23:  // IADD (+=)
                if (left.tag == Tag::List) {
                    return list_extend(left, right, max_seq_len);
                }
                op = 1;
                break;
            case 24:  // ISUB (-=)
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    auto& lhs = as_set(left);
                    if (left.num.obj == right.num.obj) {
                        lhs.items.clear();
                        return left;
                    }
                    const auto& rhs = as_set(right);
                    std::vector<Value> kept;
                    kept.reserve(lhs.items.size());
                    for (auto& item : lhs.items) {
                        if (!set_contains(rhs, item)) kept.push_back(std::move(item));
                    }
                    lhs.items.swap(kept);
                    return left;
                }
                op = 2;
                break;
            case 25:  // IMUL (*=)
                if (left.tag == Tag::List && is_int_like(right)) {
                    auto& items = as_list(left).items;
                    if (right.tag == Tag::BigInt) {
                        const auto& bi = as_bigint(right);
                        if (bi.is_negative()) {
                            items.clear();
                            return left;
                        }
                        if (items.empty()) return left;
                        if (max_seq_len < std::numeric_limits<std::size_t>::max()) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: repeated sequence exceeds limit");
                        }
                        throw Error(ErrorKind::OverflowError, "OverflowError: repeated sequence is too long");
                    }
                    const std::int64_t count = as_i64(right);
                    if (count <= 0) {
                        items.clear();
                        return left;
                    }
                    if (count == 1 || items.empty()) return left;
                    const std::size_t base = items.size();
                    const auto ucount = static_cast<std::uint64_t>(count);
                    if (ucount > static_cast<std::uint64_t>(max_seq_len / base)) {
                        if (max_seq_len < std::numeric_limits<std::size_t>::max()) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: repeated sequence exceeds limit");
                        }
                        throw Error(ErrorKind::OverflowError, "OverflowError: repeated sequence is too long");
                    }
                    const std::size_t total = base * static_cast<std::size_t>(ucount);
                    items.reserve(total);
                    for (std::int64_t rep = 1; rep < count; ++rep) {
                        for (std::size_t i = 0; i < base; ++i) {
                            items.push_back(items[i]);
                        }
                    }
                    return left;
                }
                op = 3;
                break;
            case 26: op = 4; break;   // ITRUEDIV
            case 27: op = 16; break;  // IFLOORDIV
            case 28: op = 5; break;   // IMOD
            case 29: op = 17; break;  // IPOW
            case 30: op = 18; break;  // ILSHIFT
            case 31: op = 19; break;  // IRSHIFT
            case 32:  // IAND (&=)
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    if (left.num.obj == right.num.obj) return left;
                    auto& lhs = as_set(left);
                    const auto& rhs = as_set(right);
                    std::vector<Value> kept;
                    kept.reserve(lhs.items.size());
                    for (auto& item : lhs.items) {
                        if (set_contains(rhs, item)) kept.push_back(std::move(item));
                    }
                    lhs.items.swap(kept);
                    return left;
                }
                op = 20;
                break;
            case 33:  // IOR (|=)
                if (left.tag == Tag::Dict && right.tag == Tag::Dict) {
                    return dict_update(left, right, false, max_seq_len);
                }
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    if (left.num.obj == right.num.obj) return left;
                    auto& lhs = as_set(left);
                    const auto& rhs = as_set(right);
                    if (lhs.items.size() > max_seq_len || rhs.items.size() > max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    std::size_t new_items = 0;
                    for (const auto& item : rhs.items) {
                        if (!set_contains(lhs, item)) {
                            ++new_items;
                            if (new_items > max_seq_len - lhs.items.size()) {
                                throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                            }
                        }
                    }
                    for (const auto& item : rhs.items) set_add(lhs, item);
                    return left;
                }
                op = 21;
                break;
            case 34:  // IXOR (^=)
                if (left.tag == Tag::Set && right.tag == Tag::Set) {
                    auto& lhs = as_set(left);
                    if (left.num.obj == right.num.obj) {
                        lhs.items.clear();
                        return left;
                    }
                    const auto& rhs = as_set(right);
                    if (lhs.items.size() > max_seq_len || rhs.items.size() > max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    std::size_t added = 0;
                    std::size_t removed = 0;
                    for (const auto& item : rhs.items) {
                        if (set_contains(lhs, item)) ++removed;
                        else ++added;
                    }
                    if (lhs.items.size() - removed + added > max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    std::vector<Value> next;
                    next.reserve(lhs.items.size() - removed + added);
                    for (auto& item : lhs.items) {
                        if (!set_contains(rhs, item)) next.push_back(std::move(item));
                    }
                    for (const auto& item : rhs.items) {
                        if (!set_contains(lhs, item)) next.push_back(item);
                    }
                    lhs.items.swap(next);
                    return left;
                }
                op = 22;
                break;
            default:
                break;
        }
    }
    if (op == 6) return Value::from_bool(values_equal(left, right));
    if (op == 9) return Value::from_bool(!values_equal(left, right));
    if (op == 7) return Value::from_bool(compare_values(left, right) == PartialOrder::Less);
    if (op == 8) return Value::from_bool(compare_values(left, right) == PartialOrder::Greater);
    if (op == 10) {
        const auto ord = compare_values(left, right);
        return Value::from_bool(ord == PartialOrder::Less || ord == PartialOrder::Equal);
    }
    if (op == 11) {
        const auto ord = compare_values(left, right);
        return Value::from_bool(ord == PartialOrder::Greater || ord == PartialOrder::Equal);
    }
    if (op == 12 || op == 13) {
        bool found = false;
        switch (right.tag) {
            case Tag::Str:
                if (left.tag != Tag::Str) throw Error("'in <string>' requires string as left operand");
                found = as_str(right).text.find(as_str(left).text) != std::string::npos;
                break;
            case Tag::List:
                for (const auto& x : as_list(right).items) if (values_equal(x, left, 1)) { found = true; break; }
                break;
            case Tag::Tuple:
                for (const auto& x : as_tuple(right).items) if (values_equal(x, left, 1)) { found = true; break; }
                break;
            case Tag::Dict:
                found = dict_find(as_dict(right), left) != nullptr;
                break;
            case Tag::Set:
                found = set_contains(as_set(right), left);
                break;
            case Tag::Range: {
                if (left.tag == Tag::Int || left.tag == Tag::Bool
                    || (left.tag == Tag::Float && std::isfinite(left.num.f) && std::trunc(left.num.f) == left.num.f
                        && left.num.f >= -9223372036854775808.0 && left.num.f < 9223372036854775808.0)) {
                    const std::int64_t needle =
                        left.tag == Tag::Float ? double_to_i64_checked(left.num.f) : as_i64(left);
                    const auto& r = as_range(right);
                    if (r.step > 0) {
                        if (needle >= r.start && needle < r.stop) {
                            found = (static_cast<std::uint64_t>(needle) - static_cast<std::uint64_t>(r.start))
                                % static_cast<std::uint64_t>(r.step) == 0;
                        }
                    } else {
                        if (needle <= r.start && needle > r.stop) {
                            found = (static_cast<std::uint64_t>(r.start) - static_cast<std::uint64_t>(needle))
                                % (0ULL - static_cast<std::uint64_t>(r.step)) == 0;
                        }
                    }
                }
                break;
            }
            default: throw Error("'in' is not supported for this value");
        }
        return Value::from_bool(op == 12 ? found : !found);
    }
    if (op == 14 || op == 15) {
        bool identical = (left.tag == right.tag);
        if (identical) {
            switch (left.tag) {
                case Tag::Nil: break;
                case Tag::Bool: identical = left.num.b == right.num.b; break;
                case Tag::Int: identical = left.num.i == right.num.i; break;
                case Tag::BigInt: identical = BigInt::compare(as_bigint(left), as_bigint(right)) == 0; break;
                case Tag::Float:
                    identical = (std::isnan(left.num.f) && std::isnan(right.num.f))
                        || (left.num.f == right.num.f && std::signbit(left.num.f) == std::signbit(right.num.f));
                    break;
                default: identical = left.num.obj == right.num.obj; break;
            }
        }
        return Value::from_bool(op == 14 ? identical : !identical);
    }
    if (op >= 18 && op <= 22) {
        if (op == 21 && left.tag == Tag::Dict && right.tag == Tag::Dict) {
            Value res = make_dict();
            dict_update(res, left, false, max_seq_len);
            dict_update(res, right, false, max_seq_len);
            return res;
        }
        if (left.tag == Tag::Set && right.tag == Tag::Set && (op == 20 || op == 21 || op == 22)) {
            Value res = make_set();
            auto& out = as_set(res);
            const auto& lhs = as_set(left);
            const auto& rhs = as_set(right);
            if (op == 20) {
                for (const auto& item : lhs.items) if (set_contains(rhs, item)) set_add(out, item);
            } else if (op == 21) {
                for (const auto& item : lhs.items) {
                    if (out.items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(out, item);
                }
                for (const auto& item : rhs.items) {
                    if (!set_contains(out, item) && out.items.size() >= max_seq_len) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                    }
                    set_add(out, item);
                }
            } else {
                for (const auto& item : lhs.items) {
                    if (!set_contains(rhs, item)) {
                        if (out.items.size() >= max_seq_len) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                        }
                        set_add(out, item);
                    }
                }
                for (const auto& item : rhs.items) {
                    if (!set_contains(lhs, item)) {
                        if (out.items.size() >= max_seq_len) {
                            throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
                        }
                        set_add(out, item);
                    }
                }
            }
            return res;
        }
        if (!is_int_like(left) || !is_int_like(right)) {
            throw Error(ErrorKind::TypeError, "unsupported operands for bitwise operation");
        }
        if (left.tag != Tag::BigInt && right.tag != Tag::BigInt) {
            const std::int64_t a = as_i64(left);
            const std::int64_t b = as_i64(right);
            switch (op) {
                case 18: {
                    if (b < 0) throw Error(ErrorKind::ValueError, "negative shift count");
                    std::int64_t res = 0;
                    if (lshift_i64_try(a, b, res)) return Value::from_int(res);
                    if (fast_i64) return Value::from_int(lshift_checked(a, b));
                    return Value::from_bigint(BigInt::from_i64(a).lshift(BigInt::from_i64(b)));
                }
                case 19: return Value::from_int(rshift_i64(a, b));
                case 20: return (left.tag == Tag::Bool && right.tag == Tag::Bool) ? Value::from_bool(left.num.b && right.num.b) : Value::from_int(a & b);
                case 21: return (left.tag == Tag::Bool && right.tag == Tag::Bool) ? Value::from_bool(left.num.b || right.num.b) : Value::from_int(a | b);
                case 22: return (left.tag == Tag::Bool && right.tag == Tag::Bool) ? Value::from_bool(left.num.b != right.num.b) : Value::from_int(a ^ b);
                default: break;
            }
        }
        const BigInt ba = as_bigint_val(left);
        const BigInt bb = as_bigint_val(right);
        switch (op) {
            case 18: return Value::from_bigint(ba.lshift(bb));
            case 19: return Value::from_bigint(ba.rshift(bb));
            case 20: return Value::from_bigint(ba & bb);
            case 21: return Value::from_bigint(ba | bb);
            case 22: return Value::from_bigint(ba ^ bb);
            default: break;
        }
    }
    if (op == 1) {
        if (left.tag == Tag::Str && right.tag == Tag::Str) {
            return make_str(as_str(left).text + as_str(right).text);
        }
        if (left.tag == Tag::List && right.tag == Tag::List) {
            auto out = as_list(left).items;
            const auto& rhs = as_list(right).items;
            out.insert(out.end(), rhs.begin(), rhs.end());
            return make_list(std::move(out));
        }
        if (left.tag == Tag::Tuple && right.tag == Tag::Tuple) {
            auto out = as_tuple(left).items;
            const auto& rhs = as_tuple(right).items;
            out.insert(out.end(), rhs.begin(), rhs.end());
            return make_tuple(std::move(out));
        }
    }
    if (op == 2 && left.tag == Tag::Set && right.tag == Tag::Set) {
        Value res = make_set();
        auto& out = as_set(res);
        const auto& rhs = as_set(right);
        for (const auto& item : as_set(left).items) {
            if (!set_contains(rhs, item)) set_add(out, item);
        }
        return res;
    }
    if (op == 3) {
        const auto repeat_seq = [](const Value& seq, std::int64_t count) -> Value {
            if (seq.tag == Tag::Str) {
                std::string out;
                const auto& s = as_str(seq).text;
                if (count > 0 && !s.empty()) {
                    const auto ucount = static_cast<std::uint64_t>(count);
                    if (ucount > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / s.size())) {
                        throw Error("OverflowError: repeated string is too long");
                    }
                    out.reserve(s.size() * static_cast<std::size_t>(ucount));
                    for (std::int64_t i = 0; i < count; ++i) out += s;
                }
                return make_str(std::move(out));
            }
            if (seq.tag == Tag::List || seq.tag == Tag::Tuple) {
                const auto& src = seq.tag == Tag::List ? as_list(seq).items : as_tuple(seq).items;
                std::vector<Value> out;
                if (count > 0 && !src.empty()) {
                    const auto ucount = static_cast<std::uint64_t>(count);
                    if (ucount > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max() / src.size())) {
                        throw Error("OverflowError: repeated sequence is too long");
                    }
                    out.reserve(src.size() * static_cast<std::size_t>(ucount));
                    for (std::int64_t i = 0; i < count; ++i) out.insert(out.end(), src.begin(), src.end());
                }
                return seq.tag == Tag::List ? make_list(std::move(out)) : make_tuple(std::move(out));
            }
            throw Error("unsupported sequence repetition");
        };
        const auto repeat_seq_val = [&](const Value& seq, const Value& cnt_val) -> Value {
            if (cnt_val.tag == Tag::BigInt) {
                const auto& bi = as_bigint(cnt_val);
                if (bi.is_negative()) return repeat_seq(seq, 0);
                // Positive BigInt count (> INT64_MAX): empty sequences return empty in O(1), non-empty overflow.
                if (seq.tag == Tag::Str && as_str(seq).text.empty()) return make_str("");
                if (seq.tag == Tag::List && as_list(seq).items.empty()) return make_list();
                if (seq.tag == Tag::Tuple && as_tuple(seq).items.empty()) return make_tuple();
                throw Error(ErrorKind::OverflowError, "OverflowError: repeated sequence is too long");
            }
            return repeat_seq(seq, as_i64(cnt_val));
        };
        if ((left.tag == Tag::Str || left.tag == Tag::List || left.tag == Tag::Tuple)
            && is_int_like(right)) {
            return repeat_seq_val(left, right);
        }
        if ((right.tag == Tag::Str || right.tag == Tag::List || right.tag == Tag::Tuple)
            && is_int_like(left)) {
            return repeat_seq_val(right, left);
        }
    }
    if (!is_number(left) || !is_number(right)) {
        throw Error(ErrorKind::TypeError, "unsupported operands for arithmetic");
    }
    if (left.tag != Tag::Float && right.tag != Tag::Float) {
        if (left.tag != Tag::BigInt && right.tag != Tag::BigInt) {
            const std::int64_t a = as_i64(left);
            const std::int64_t b = as_i64(right);
            if (fast_i64) {
                switch (op) {
                    case 1: return Value::from_int(add_fast(a, b));
                    case 2: return Value::from_int(sub_fast(a, b));
                    case 3: return Value::from_int(mul_fast(a, b));
                    case 4: return Value::from_float(truediv_i64(a, b));
                    case 5: return Value::from_int(mod_i64(a, b));
                    case 16: return Value::from_int(floordiv_i64(a, b));
                    case 17: {
                        if (b < 0) {
                            if (a == 0) throw Error(ErrorKind::ZeroDivisionError, "0.0 cannot be raised to a negative power");
                            return Value::from_float(std::pow(static_cast<double>(a), static_cast<double>(b)));
                        }
                        std::int64_t result = 1;
                        std::int64_t base = a;
                        std::int64_t exp = b;
                        while (exp > 0) {
                            if (exp & 1) result = mul_fast(result, base);
                            exp >>= 1;
                            if (exp > 0) base = mul_fast(base, base);
                        }
                        return Value::from_int(result);
                    }
                    default: break;
                }
            } else {
                // Zero-allocation Tag::Int fast path with seamless promotion to Tag::BigInt on overflow.
                std::int64_t res = 0;
                switch (op) {
                    case 1:
                        if (!add_i64_ov(a, b, res)) return Value::from_int(res);
                        return Value::from_bigint(BigInt::from_i64(a) + BigInt::from_i64(b));
                    case 2:
                        if (!sub_i64_ov(a, b, res)) return Value::from_int(res);
                        return Value::from_bigint(BigInt::from_i64(a) - BigInt::from_i64(b));
                    case 3:
                        if (!mul_i64_ov(a, b, res)) return Value::from_int(res);
                        return Value::from_bigint(BigInt::from_i64(a) * BigInt::from_i64(b));
                    case 4:
                        return Value::from_float(truediv_i64(a, b));
                    case 5:
                        if (b == 0) throw Error(ErrorKind::ZeroDivisionError, "integer division or modulo by zero");
                        if (a == std::numeric_limits<std::int64_t>::min() && b == -1) return Value::from_int(0);
                        return Value::from_int(mod_i64(a, b));
                    case 16:
                        if (b == 0) throw Error(ErrorKind::ZeroDivisionError, "integer division or modulo by zero");
                        if (a == std::numeric_limits<std::int64_t>::min() && b == -1) {
                            return Value::from_bigint(BigInt::from_u64(std::uint64_t{1} << 63));
                        }
                        return Value::from_int(floordiv_i64(a, b));
                    case 17: {
                        if (b < 0) {
                            if (a == 0) throw Error(ErrorKind::ZeroDivisionError, "0.0 cannot be raised to a negative power");
                            return Value::from_float(std::pow(static_cast<double>(a), static_cast<double>(b)));
                        }
                        if (b == 0) return Value::from_int(1);
                        if (a == 0) return Value::from_int(0);
                        if (a == 1) return Value::from_int(1);
                        if (a == -1) return Value::from_int((b & 1) ? -1 : 1);
                        std::int64_t acc = 1;
                        std::int64_t base = a;
                        std::int64_t exp = b;
                        bool overflowed = false;
                        while (exp > 0) {
                            if (exp & 1) {
                                if (mul_i64_ov(acc, base, acc)) { overflowed = true; break; }
                            }
                            exp >>= 1;
                            if (exp > 0) {
                                if (mul_i64_ov(base, base, base)) { overflowed = true; break; }
                            }
                        }
                        if (!overflowed) return Value::from_int(acc);
                        return Value::from_bigint(BigInt::pow_nonneg(BigInt::from_i64(a), BigInt::from_i64(b)));
                    }
                    default: break;
                }
            }
        }
        // At least one operand is Tag::BigInt.
        const BigInt ba = as_bigint_val(left);
        const BigInt bb = as_bigint_val(right);
        switch (op) {
            case 1: return Value::from_bigint(ba + bb);
            case 2: return Value::from_bigint(ba - bb);
            case 3: return Value::from_bigint(ba * bb);
            case 4: return Value::from_float(truediv_bigint(ba, bb));
            case 5: return Value::from_bigint(ba.mod(bb));
            case 16: return Value::from_bigint(ba.floordiv(bb));
            case 17:
                if (bb.is_negative()) {
                    if (ba.is_zero()) throw Error(ErrorKind::ZeroDivisionError, "0.0 cannot be raised to a negative power");
                    return Value::from_float(std::pow(ba.to_double(), bb.to_double()));
                }
                return Value::from_bigint(BigInt::pow_nonneg(ba, bb));
            default: break;
        }
    }
    const double a = as_f64(left);
    const double b = as_f64(right);
    switch (op) {
        case 1: return Value::from_float(a + b);
        case 2: return Value::from_float(a - b);
        case 3: return Value::from_float(a * b);
        case 4: return Value::from_float(truediv_f64(a, b));
        case 5: {
            if (b == 0.0) throw Error("float modulo by zero");
            double r = std::fmod(a, b);
            if (r != 0.0 && ((r < 0.0) != (b < 0.0))) r += b;
            return Value::from_float(r);
        }
        case 16: {
            if (b == 0.0) throw Error("float floor division by zero");
            return Value::from_float(std::floor(a / b));
        }
        case 17: {
            if (a == 0.0 && b < 0.0) throw Error("0.0 cannot be raised to a negative power");
            return Value::from_float(std::pow(a, b));
        }
        default: throw Error("unsupported operator");
    }
}

// ------------------------------------------------------------------ Builtins

inline Value random_module_call(const std::string& method, const std::vector<Value>& args);

inline Value builtin_print(
    const std::vector<Value>& args,
    const std::vector<std::pair<std::string, Value>>& kwargs = {}
) {
    std::string sep = " ";
    std::string end = "\n";
    for (const auto& kv : kwargs) {
        if (kv.first == "sep") {
            if (kv.second.tag != Tag::Nil) sep = format_value(kv.second);
        } else if (kv.first == "end") {
            if (kv.second.tag != Tag::Nil) end = format_value(kv.second);
        } else {
            throw Error("print() got an unexpected keyword argument '" + kv.first + "'");
        }
    }
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i > 0) write_stdout(sep);
        write_stdout(format_value(args[i]));
    }
    write_stdout(end);
    return Value::nil();
}

inline Value builtin_int(const std::vector<Value>& args) {
    if (args.empty()) return Value::from_int(0);
    if (args.size() == 1) {
        const auto& v = args[0];
        if (v.tag == Tag::Int || v.tag == Tag::BigInt) return v;
        if (v.tag == Tag::Bool) return Value::from_int(v.num.b ? 1 : 0);
        if (v.tag == Tag::Float) return Value::from_double_trunc(v.num.f);
        if (v.tag == Tag::Str) {
            return Value::from_bigint(BigInt::from_string(as_str(v).text, 10));
        }
        throw Error(ErrorKind::TypeError, "int() argument must be a string or number");
    }
    if (args.size() == 2) {
        if (args[0].tag != Tag::Str) throw Error(ErrorKind::TypeError, "int() can't convert non-string with explicit base");
        const std::int64_t base64 = as_i64(args[1]);
        if (base64 != 0 && (base64 < 2 || base64 > 36)) throw Error(ErrorKind::ValueError, "int() base must be >= 2 and <= 36, or 0");
        return Value::from_bigint(BigInt::from_string(as_str(args[0]).text, static_cast<int>(base64)));
    }
    throw Error(ErrorKind::TypeError, "int() takes at most 2 arguments");
}

inline Value builtin_float(const std::vector<Value>& args) {
    if (args.empty()) return Value::from_float(0.0);
    if (args.size() != 1) throw Error("float() takes at most 1 argument");
    const auto& v = args[0];
    if (is_number(v)) return Value::from_float(as_f64(v));
    if (v.tag == Tag::Str) {
        const std::string& s = as_str(v).text;
        char* endptr = nullptr;
        errno = 0;
        const double parsed = std::strtod(s.c_str(), &endptr);
        if (endptr == nullptr || endptr == s.c_str()) throw Error("could not convert string to float");
        while (*endptr != '\0' && std::isspace(static_cast<unsigned char>(*endptr))) ++endptr;
        if (errno != 0 || static_cast<std::size_t>(endptr - s.c_str()) != s.size()) {
            throw Error("could not convert string to float");
        }
        return Value::from_float(parsed);
    }
    throw Error("float() argument must be a string or number");
}

inline Value call_builtin(
    int id,
    const std::vector<Value>& args,
    const std::vector<std::pair<std::string, Value>>& kwargs = {}
) {
    switch (id) {
        case 0: return builtin_print(args, kwargs);
        case 1: {
            if (!args.empty()) std::cout << format_value(args[0]) << std::flush;
            std::string line;
            if (!std::getline(std::cin, line)) return make_str("");
            if (!line.empty() && line.back() == '\r') line.pop_back();
            return make_str(std::move(line));
        }
        case 2: {
            if (args.size() != 1) throw Error("len() takes exactly one argument");
            return Value::from_int(static_cast<std::int64_t>(length_of(args[0])));
        }
        case 3: return builtin_int(args);
        case 4: return builtin_float(args);
        case 5: {
            if (args.empty()) return make_str("");
            return make_str(format_value(args[0], false));
        }
        case 6: {
            if (args.empty()) return Value::from_bool(false);
            return Value::from_bool(truthy(args[0]));
        }
        case 7: {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "abs() takes exactly one argument");
            if (args[0].tag == Tag::Int) {
                if (args[0].num.i == std::numeric_limits<std::int64_t>::min()) {
                    return Value::from_bigint(BigInt::from_u64(std::uint64_t{1} << 63));
                }
                return Value::from_int(args[0].num.i < 0 ? -args[0].num.i : args[0].num.i);
            }
            if (args[0].tag == Tag::BigInt) return Value::from_bigint(as_bigint(args[0]).abs());
            if (args[0].tag == Tag::Bool) return Value::from_int(args[0].num.b ? 1 : 0);
            if (args[0].tag == Tag::Float) return Value::from_float(std::fabs(args[0].num.f));
            throw Error(ErrorKind::TypeError, "bad operand type for abs()");
        }
        case 8: {
            if (args.size() == 1) return make_range(0, as_i64(args[0]), 1);
            if (args.size() == 2) return make_range(as_i64(args[0]), as_i64(args[1]), 1);
            if (args.size() == 3) return make_range(as_i64(args[0]), as_i64(args[1]), as_i64(args[2]));
            throw Error("range() expects 1 to 3 arguments");
        }
        case 9: {
            if (args.size() != 1) throw Error("type() takes 1 argument in standalone AOT");
            switch (args[0].tag) {
                case Tag::Nil: return make_str("NoneType");
                case Tag::Bool: return make_str("bool");
                case Tag::Int:
                case Tag::BigInt:
                    return make_str("int");
                case Tag::Float: return make_str("float");
                case Tag::Str: return make_str("str");
                case Tag::List: return make_str("list");
                case Tag::Tuple: return make_str("tuple");
                case Tag::Dict: return make_str("dict");
                case Tag::Set: return make_str("set");
                case Tag::Func: return make_str("function");
                case Tag::Range: return make_str("range");
                default: return make_str("object");
            }
        }
        case 10: {
#ifdef __EMSCRIPTEN__
            throw Error(ErrorKind::RuntimeError, "file I/O is disabled in browser runtime");
#else
            if (args.empty() || args[0].tag != Tag::Str) throw Error(ErrorKind::TypeError, "open() expects a path string");
            std::string mode = "r";
            if (args.size() >= 2 && args[1].tag == Tag::Str) mode = as_str(args[1]).text;
            std::string c_mode = "rb";
            if (mode.find('a') != std::string::npos) {
                c_mode = "ab";
            } else if (mode.find('w') != std::string::npos) {
                c_mode = "wb";
            }
            auto f = make_rc<FileObj>();
            f->handle = std::fopen(as_str(args[0]).text.c_str(), c_mode.c_str());
            if (f->handle == nullptr) throw Error(ErrorKind::RuntimeError, "failed to open file: " + as_str(args[0]).text);
            return Value::from_obj(Tag::File, std::move(f));
#endif
        }
        case 13: {
            if (args.size() != 1) throw Error("callable() takes exactly one argument");
            return Value::from_bool(args[0].tag == Tag::Func);
        }
        case 14: {
            if (args.size() != 1) throw Error("repr() takes exactly one argument");
            return make_str(format_value(args[0], true));
        }
        case 16: {
            Value res = make_set();
            if (!args.empty()) {
                Value it = get_iter(args[0]);
                Value item;
                while (iter_next(it, item)) set_add(as_set(res), item);
            }
            return res;
        }
        case 17: if (args.size() != 1) throw Error("math.sqrt() takes exactly 1 argument"); return Value::from_float(sqrt_checked(as_f64(args[0])));
        case 18: if (args.size() != 1) throw Error("math.sin() takes exactly 1 argument"); return Value::from_float(std::sin(as_f64(args[0])));
        case 19: if (args.size() != 1) throw Error("math.cos() takes exactly 1 argument"); return Value::from_float(std::cos(as_f64(args[0])));
        case 20: if (args.size() != 1) throw Error("math.tan() takes exactly 1 argument"); return Value::from_float(std::tan(as_f64(args[0])));
        case 21:
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.floor() takes exactly 1 argument");
            if (args[0].tag == Tag::Int || args[0].tag == Tag::BigInt) return args[0];
            if (args[0].tag == Tag::Bool) return Value::from_int(args[0].num.b ? 1 : 0);
            return Value::from_double_trunc(std::floor(as_f64(args[0])));
        case 22:
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.ceil() takes exactly 1 argument");
            if (args[0].tag == Tag::Int || args[0].tag == Tag::BigInt) return args[0];
            if (args[0].tag == Tag::Bool) return Value::from_int(args[0].num.b ? 1 : 0);
            return Value::from_double_trunc(std::ceil(as_f64(args[0])));
        case 23: if (args.size() != 1) throw Error("math.fabs() takes exactly 1 argument"); return Value::from_float(std::fabs(as_f64(args[0])));
        case 24: if (args.size() != 1) throw Error("math.exp() takes exactly 1 argument"); return Value::from_float(std::exp(as_f64(args[0])));
        case 25: if (args.size() != 1) throw Error("math.log() takes exactly 1 argument"); return Value::from_float(log_checked(as_f64(args[0])));
        case 26: return random_module_call("random", args);
        case 27: return random_module_call("randint", args);
        case 30: {
            int code = 0;
            if (!args.empty() && args[0].tag != Tag::Nil) code = static_cast<int>(as_i64(args[0]));
            throw ExitSignal{code};
        }
        default:
            throw Error("builtin id " + std::to_string(id) + " is not supported in standalone AOT; use --target=pyext");
    }
}

// ------------------------------------------------------------------ spacelang.std Helpers

template <typename T, typename CoerceFn>
inline void std_append_iterable(
    std::vector<T>& dst,
    const Value& iterable,
    CoerceFn coerce,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    if (dst.size() > max_seq_len) {
        throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
    }
    T* src_ptr = nullptr;
    std::size_t src_len = 0;
    if (std_slice<T>(iterable, src_ptr, src_len)) {
        if (src_len > max_seq_len - dst.size()) {
            throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
        }
        if (src_len > 0) {
            const T* dst_begin = dst.data();
            const T* dst_end = dst_begin + dst.size();
            if (!dst.empty()
                && std::greater_equal<const T*>{}(src_ptr, dst_begin)
                && std::less<const T*>{}(src_ptr, dst_end)) {
                std::vector<T> copy(src_ptr, src_ptr + src_len);
                dst.insert(dst.end(), copy.begin(), copy.end());
            } else {
                dst.insert(dst.end(), src_ptr, src_ptr + src_len);
            }
        }
        return;
    }
    Value it = get_iter(iterable);
    Value item;
    std::vector<T> staged;
    const std::size_t remaining = max_seq_len - dst.size();
    while (iter_next(it, item)) {
        if (staged.size() >= remaining) {
            throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
        }
        staged.push_back(coerce(item));
    }
    dst.insert(dst.end(), staged.begin(), staged.end());
}

inline Value std_hints_call(const std::string& method, const std::vector<Value>& args) {
    if (method == "likely" || method == "unlikely") {
        if (args.size() != 1) throw Error(method + "() takes exactly 1 argument");
        return Value::from_bool(truthy(args[0]));
    }
    if (method == "unroll") {
        if (args.size() != 1) throw Error("unroll() takes exactly 1 argument");
        return make_range(0, as_i64(args[0]), 1);
    }
    throw Error("unsupported spacelang.std.hints function '" + method + "'");
}

inline Value std_module_call(
    const std::string& method,
    const std::vector<Value>& args,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    if (method == "IntArray") {
        if (args.empty()) return make_int_array();
        if (args.size() > 2) throw Error(ErrorKind::TypeError, "IntArray() expects at most 2 arguments");
        if (args[0].tag == Tag::BigInt) {
            if (as_bigint(args[0]).is_negative()) throw Error(ErrorKind::ValueError, "ValueError: array length must be non-negative");
            throw Error(ErrorKind::OverflowError, "OverflowError: array length exceeds limit");
        }
        if (args[0].tag == Tag::Int) {
            const std::int64_t n = args[0].num.i;
            if (n < 0) throw Error("ValueError: array length must be non-negative");
            if (static_cast<std::uint64_t>(n) > static_cast<std::uint64_t>(max_seq_len)) {
                throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
            }
            const std::int64_t fill = args.size() == 2 ? as_i64(args[1]) : 0;
            return Value::from_obj(Tag::IntArray, make_rc<IntArrayObj>(static_cast<std::size_t>(n), fill));
        }
        if (args.size() == 2) throw Error("fill value is only accepted with integer length");
        Value out = make_int_array();
        std_append_iterable<std::int64_t>(as_int_array(out).data, args[0], [](const Value& x) { return as_i64(x); }, max_seq_len);
        return out;
    }
    if (method == "FloatArray") {
        if (args.empty()) return make_float_array();
        if (args.size() > 2) throw Error(ErrorKind::TypeError, "FloatArray() expects at most 2 arguments");
        if (args[0].tag == Tag::BigInt) {
            if (as_bigint(args[0]).is_negative()) throw Error(ErrorKind::ValueError, "ValueError: array length must be non-negative");
            throw Error(ErrorKind::OverflowError, "OverflowError: array length exceeds limit");
        }
        if (args[0].tag == Tag::Int) {
            const std::int64_t n = args[0].num.i;
            if (n < 0) throw Error("ValueError: array length must be non-negative");
            if (static_cast<std::uint64_t>(n) > static_cast<std::uint64_t>(max_seq_len)) {
                throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
            }
            const double fill = args.size() == 2 ? as_f64(args[1]) : 0.0;
            return Value::from_obj(Tag::FloatArray, make_rc<FloatArrayObj>(static_cast<std::size_t>(n), fill));
        }
        if (args.size() == 2) throw Error("fill value is only accepted with integer length");
        Value out = make_float_array();
        std_append_iterable<double>(as_float_array(out).data, args[0], [](const Value& x) { return as_f64(x); }, max_seq_len);
        return out;
    }
    if (method == "ByteBuffer") {
        if (args.empty()) return make_byte_buffer();
        if (args.size() > 2) throw Error(ErrorKind::TypeError, "ByteBuffer() expects at most 2 arguments");
        if (args[0].tag == Tag::BigInt) {
            if (as_bigint(args[0]).is_negative()) throw Error(ErrorKind::ValueError, "ValueError: array length must be non-negative");
            throw Error(ErrorKind::OverflowError, "OverflowError: array length exceeds limit");
        }
        if (args[0].tag == Tag::Int) {
            const std::int64_t n = args[0].num.i;
            if (n < 0) throw Error("ValueError: array length must be non-negative");
            if (static_cast<std::uint64_t>(n) > static_cast<std::uint64_t>(max_seq_len)) {
                throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
            }
            const std::uint8_t fill = args.size() == 2 ? as_u8(args[1]) : 0U;
            return Value::from_obj(Tag::ByteBuffer, make_rc<ByteBufferObj>(static_cast<std::size_t>(n), fill));
        }
        if (args.size() == 2) throw Error("fill value is only accepted with integer length");
        Value out = make_byte_buffer();
        std_append_iterable<std::uint8_t>(as_byte_buffer(out).data, args[0], [](const Value& x) { return as_u8(x); }, max_seq_len);
        return out;
    }
    if (method == "FastRng") {
        if (args.size() > 1) throw Error(ErrorKind::TypeError, "FastRng() expects at most 1 argument");
        const std::uint64_t seed = args.empty() ? 0ULL : as_u64_masked(args[0]);
        return make_fast_rng(seed);
    }
    if (method == "view") {
        if (args.empty() || args.size() > 3) throw Error("view() expects 1 to 3 arguments");
        const auto clamp = [&](std::size_t base_len, std::size_t& out_s, std::size_t& out_len) {
            const auto bl = static_cast<std::int64_t>(base_len);
            std::int64_t s = (args.size() >= 2 && args[1].tag != Tag::Nil) ? as_i64(args[1]) : 0;
            std::int64_t e = (args.size() >= 3 && args[2].tag != Tag::Nil) ? as_i64(args[2]) : bl;
            if (s < 0) s += bl;
            if (e < 0) e += bl;
            if (s < 0) s = 0;
            if (s > bl) s = bl;
            if (e < s) e = s;
            if (e > bl) e = bl;
            out_s = static_cast<std::size_t>(s);
            out_len = static_cast<std::size_t>(e - s);
        };
        const Value& src = args[0];
        std::size_t s = 0, len = 0;
        if (src.tag == Tag::IntArray) {
            clamp(as_int_array(src).data.size(), s, len);
            return Value::from_obj(Tag::IntView, make_rc<IntViewObj>(Rc<IntArrayObj>::retain(&as_int_array(src)), s, len));
        }
        if (src.tag == Tag::IntView) {
            auto& v = as_int_view(src);
            clamp(v.length, s, len);
            return Value::from_obj(Tag::IntView, make_rc<IntViewObj>(v.owner, v.offset + s, len));
        }
        if (src.tag == Tag::FloatArray) {
            clamp(as_float_array(src).data.size(), s, len);
            return Value::from_obj(Tag::FloatView, make_rc<FloatViewObj>(Rc<FloatArrayObj>::retain(&as_float_array(src)), s, len));
        }
        if (src.tag == Tag::FloatView) {
            auto& v = as_float_view(src);
            clamp(v.length, s, len);
            return Value::from_obj(Tag::FloatView, make_rc<FloatViewObj>(v.owner, v.offset + s, len));
        }
        if (src.tag == Tag::ByteBuffer) {
            clamp(as_byte_buffer(src).data.size(), s, len);
            return Value::from_obj(Tag::ByteView, make_rc<ByteViewObj>(Rc<ByteBufferObj>::retain(&as_byte_buffer(src)), s, len));
        }
        if (src.tag == Tag::ByteView) {
            auto& v = as_byte_view(src);
            clamp(v.length, s, len);
            return Value::from_obj(Tag::ByteView, make_rc<ByteViewObj>(v.owner, v.offset + s, len));
        }
        throw Error("view() expects IntArray, FloatArray, ByteBuffer, or view");
    }
    if (method == "sum") {
        if (args.size() != 1) throw Error("sum() takes 1 argument");
        std::int64_t* pi = nullptr; double* pf = nullptr; std::uint8_t* pb = nullptr; std::size_t n = 0;
        if (std_slice<std::int64_t>(args[0], pi, n)) {
            std::int64_t out = 0;
            if (!std_k::sum_i64_checked(std::span<const std::int64_t>{pi, n}, out)) throw Error("integer overflow");
            return Value::from_int(out);
        }
        if (std_slice<double>(args[0], pf, n)) return Value::from_float(std_k::sum_f64(std::span<const double>{pf, n}));
        if (std_slice<std::uint8_t>(args[0], pb, n)) {
            std::int64_t out = 0;
            for (std::size_t i = 0; i < n; ++i) out += pb[i];
            return Value::from_int(out);
        }
        throw Error("sum() expects typed array or view");
    }
    if (method == "dot") {
        if (args.size() != 2) throw Error("dot() takes 2 arguments");
        std::int64_t* ai = nullptr; std::int64_t* bi = nullptr;
        double* af = nullptr; double* bf = nullptr;
        std::size_t na = 0, nb = 0;
        if (std_slice<std::int64_t>(args[0], ai, na) && std_slice<std::int64_t>(args[1], bi, nb)) {
            if (na != nb) throw Error("ValueError: dot() arguments must have equal length");
            std::int64_t out = 0;
            if (!std_k::dot_i64_checked(std::span<const std::int64_t>{ai, na}, std::span<const std::int64_t>{bi, na}, out)) throw Error("integer overflow");
            return Value::from_int(out);
        }
        if (std_slice<double>(args[0], af, na) && std_slice<double>(args[1], bf, nb)) {
            if (na != nb) throw Error("ValueError: dot() arguments must have equal length");
            return Value::from_float(std_k::dot_f64(std::span<const double>{af, na}, std::span<const double>{bf, na}));
        }
        throw Error("dot() expects two IntArray/IntView or two FloatArray/FloatView arguments");
    }
    if (method == "min" || method == "max" || method == "argmin" || method == "argmax") {
        if (args.size() != 1) throw Error(method + "() takes 1 argument");
        std::int64_t* pi = nullptr; double* pf = nullptr; std::uint8_t* pb = nullptr; std::size_t n = 0;
        try {
            if (std_slice<std::int64_t>(args[0], pi, n)) {
                const std::span<const std::int64_t> sp_i{pi, n};
                if (method == "min") return Value::from_int(std_k::min_i64(sp_i));
                if (method == "max") return Value::from_int(std_k::max_i64(sp_i));
                if (method == "argmin") return Value::from_int(std_k::argmin_i64(sp_i));
                return Value::from_int(std_k::argmax_i64(sp_i));
            }
            if (std_slice<double>(args[0], pf, n)) {
                const std::span<const double> sp_f{pf, n};
                if (method == "min") return Value::from_float(std_k::min_f64(sp_f));
                if (method == "max") return Value::from_float(std_k::max_f64(sp_f));
                if (method == "argmin") return Value::from_int(std_k::argmin_f64(sp_f));
                return Value::from_int(std_k::argmax_f64(sp_f));
            }
            if (std_slice<std::uint8_t>(args[0], pb, n)) {
                if (n == 0) throw Error("ValueError: empty sequence");
                std::size_t best_i = 0;
                std::uint8_t best_v = pb[0];
                const bool is_min = (method == "min" || method == "argmin");
                for (std::size_t i = 1; i < n; ++i) {
                    if (is_min ? (pb[i] < best_v) : (pb[i] > best_v)) {
                        best_v = pb[i];
                        best_i = i;
                    }
                }
                if (method == "min" || method == "max") return Value::from_int(static_cast<std::int64_t>(best_v));
                return Value::from_int(static_cast<std::int64_t>(best_i));
            }
        } catch (const std::invalid_argument& exc) {
            throw Error(std::string("ValueError: ") + exc.what());
        }
        throw Error(method + "() expects typed array or view");
    }
    if (method == "sort") {
        if (args.size() != 1) throw Error("sort() takes 1 argument");
        std::int64_t* pi = nullptr; double* pf = nullptr; std::uint8_t* pb = nullptr; std::size_t n = 0;
        if (std_slice<std::int64_t>(args[0], pi, n)) { std_k::sort_i64(std::span{pi, n}); return Value::nil(); }
        if (std_slice<double>(args[0], pf, n)) { std_k::sort_f64(std::span{pf, n}); return Value::nil(); }
        if (std_slice<std::uint8_t>(args[0], pb, n)) { std::sort(pb, pb + n); return Value::nil(); }
        throw Error("sort() expects typed array or view");
    }
    if (method == "lower_bound") {
        if (args.size() != 2) throw Error("lower_bound() takes 2 arguments");
        std::int64_t* pi = nullptr; double* pf = nullptr; std::uint8_t* pb = nullptr; std::size_t n = 0;
        if (std_slice<std::int64_t>(args[0], pi, n)) return Value::from_int(std_k::lower_bound_i64(std::span<const std::int64_t>{pi, n}, as_i64(args[1])));
        if (std_slice<double>(args[0], pf, n)) return Value::from_int(std_k::lower_bound_f64(std::span<const double>{pf, n}, as_f64(args[1])));
        if (std_slice<std::uint8_t>(args[0], pb, n)) {
            const auto target = as_u8(args[1]);
            return Value::from_int(static_cast<std::int64_t>(std::lower_bound(pb, pb + n, target) - pb));
        }
        throw Error("lower_bound() expects typed array or view");
    }
    if (method == "prefix_sum") {
        if (args.size() != 1) throw Error("prefix_sum() takes 1 argument");
        std::int64_t* pi = nullptr; double* pf = nullptr; std::size_t n = 0;
        if (std_slice<std::int64_t>(args[0], pi, n)) {
            std::vector<std::int64_t> out(n);
            if (!std_k::prefix_sum_i64_checked(std::span<const std::int64_t>{pi, n}, out)) throw Error("integer overflow");
            return make_int_array(std::move(out));
        }
        if (std_slice<double>(args[0], pf, n)) {
            std::vector<double> out(n);
            std_k::prefix_sum_f64(std::span<const double>{pf, n}, out);
            return make_float_array(std::move(out));
        }
        throw Error("prefix_sum() expects IntArray, FloatArray, or view");
    }
    if (method == "fill") {
        if (args.size() != 2) throw Error("fill() takes 2 arguments");
        std::int64_t* pi = nullptr; double* pf = nullptr; std::uint8_t* pb = nullptr; std::size_t n = 0;
        if (std_slice<std::int64_t>(args[0], pi, n)) { std_k::fill_i64(std::span{pi, n}, as_i64(args[1])); return Value::nil(); }
        if (std_slice<double>(args[0], pf, n)) { std_k::fill_f64(std::span{pf, n}, as_f64(args[1])); return Value::nil(); }
        if (std_slice<std::uint8_t>(args[0], pb, n)) { std_k::fill_u8(std::span{pb, n}, as_u8(args[1])); return Value::nil(); }
        throw Error("fill() expects typed array or view");
    }
    if (method == "popcount") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "popcount() takes 1 argument");
        if (args[0].tag == Tag::BigInt) {
            return Value::from_bigint(BigInt::from_u64(as_bigint(args[0]).popcount_nonneg()));
        }
        const std::int64_t x = as_i64(args[0]);
        if (x < 0) throw Error(ErrorKind::ValueError, "ValueError: popcount() requires a non-negative integer");
        return Value::from_int(std_k::popcount_u64(static_cast<std::uint64_t>(x)));
    }
    if (method == "clz") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "clz() takes 1 argument");
        return Value::from_int(std_k::clz_u64(as_u64_exact(args[0])));
    }
    if (method == "ctz") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "ctz() takes 1 argument");
        return Value::from_int(std_k::ctz_u64(as_u64_exact(args[0])));
    }
    if (method == "rotl64") {
        if (args.size() != 2) throw Error(ErrorKind::TypeError, "rotl64() takes 2 arguments");
        return Value::from_bigint(BigInt::from_u64(std_k::rotl64(as_u64_masked(args[0]), as_i64(args[1]))));
    }
    if (method == "rotr64") {
        if (args.size() != 2) throw Error(ErrorKind::TypeError, "rotr64() takes 2 arguments");
        return Value::from_bigint(BigInt::from_u64(std_k::rotr64(as_u64_masked(args[0]), as_i64(args[1]))));
    }
    if (method == "gcd") {
        if (args.size() != 2) throw Error(ErrorKind::TypeError, "gcd() takes 2 arguments");
        if (args[0].tag == Tag::BigInt || args[1].tag == Tag::BigInt) {
            return Value::from_bigint(BigInt::gcd(as_bigint_val(args[0]), as_bigint_val(args[1])));
        }
        const std::uint64_t g = std_k::gcd_u64(std_k::abs_to_u64(as_i64(args[0])), std_k::abs_to_u64(as_i64(args[1])));
        return Value::from_bigint(BigInt::from_u64(g));
    }
    if (method == "isqrt") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "isqrt() takes 1 argument");
        if (args[0].tag == Tag::BigInt) {
            return Value::from_bigint(BigInt::isqrt(as_bigint(args[0])));
        }
        const std::int64_t n = as_i64(args[0]);
        if (n < 0) throw Error(ErrorKind::ValueError, "ValueError: isqrt() requires a non-negative integer");
        return Value::from_int(static_cast<std::int64_t>(std_k::isqrt_u64(static_cast<std::uint64_t>(n))));
    }
    if (method == "powmod") {
        if (args.size() != 3) throw Error(ErrorKind::TypeError, "powmod() takes 3 arguments");
        if (args[0].tag == Tag::BigInt || args[1].tag == Tag::BigInt || args[2].tag == Tag::BigInt) {
            const BigInt base = as_bigint_val(args[0]);
            const BigInt exp = as_bigint_val(args[1]);
            const BigInt mod = as_bigint_val(args[2]);
            if (exp.is_negative() || mod.sign() <= 0) {
                throw Error(ErrorKind::ValueError, "ValueError: powmod() requires exp >= 0 and mod > 0");
            }
            if (mod.limbs.size() == 1 && mod.limbs[0] == 1u) return Value::from_int(0);
            BigInt acc = BigInt::from_u64(1);
            BigInt cur = base.mod(mod);
            const std::size_t bits = exp.bit_length();
            for (std::size_t i = 0; i < bits; ++i) {
                if (((exp.limbs[i / 32u] >> (i % 32u)) & 1u) != 0u) {
                    acc = (acc * cur).mod(mod);
                }
                if (i + 1u < bits) cur = (cur * cur).mod(mod);
            }
            return Value::from_bigint(std::move(acc));
        }
        const std::int64_t base = as_i64(args[0]);
        const std::int64_t exp = as_i64(args[1]);
        const std::int64_t mod = as_i64(args[2]);
        if (exp < 0 || mod <= 0) throw Error(ErrorKind::ValueError, "ValueError: powmod() requires exp >= 0 and mod > 0");
        const auto umod = static_cast<std::uint64_t>(mod);
        std::uint64_t norm = 0ULL;
        if (base >= 0) norm = static_cast<std::uint64_t>(base) % umod;
        else {
            const std::uint64_t mag = std_k::abs_to_u64(base) % umod;
            norm = (mag == 0ULL) ? 0ULL : (umod - mag);
        }
        return Value::from_int(static_cast<std::int64_t>(std_k::powmod_u64(norm, static_cast<std::uint64_t>(exp), umod)));
    }
    if (method == "is_prime") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "is_prime() takes 1 argument");
        if (args[0].tag == Tag::BigInt) {
            const auto& bi = as_bigint(args[0]);
            if (bi.is_negative()) return Value::from_bool(false);
            std::uint64_t u = 0;
            if (!bi.try_to_u64(u)) {
                throw Error(ErrorKind::OverflowError, "OverflowError: integer exceeds 64-bit unsigned range");
            }
            return Value::from_bool(std_k::is_prime_u64(u));
        }
        const std::int64_t n = as_i64(args[0]);
        if (n < 2) return Value::from_bool(false);
        return Value::from_bool(std_k::is_prime_u64(static_cast<std::uint64_t>(n)));
    }
    throw Error("unsupported spacelang.std function '" + method + "'");
}

// ------------------------------------------------------------------ random & math Module Helpers

inline std_k::FastRng& default_random_rng() noexcept {
    static thread_local std_k::FastRng rng(0x5A17C0DECAFEBABEULL);
    return rng;
}

inline Value random_module_call(const std::string& method, const std::vector<Value>& args) {
    auto& rng = default_random_rng();
    if (method == "seed") {
        if (args.size() > 1) throw Error(ErrorKind::TypeError, "random.seed() takes at most 1 argument");
        std::uint64_t s = 0x5A17C0DECAFEBABEULL;
        if (!args.empty() && args[0].tag != Tag::Nil) {
            s = static_cast<std::uint64_t>(hash_value(args[0]));
        }
        rng.reseed(s);
        return Value::nil();
    }
    if (method == "random") {
        if (!args.empty()) throw Error(ErrorKind::TypeError, "random.random() takes no arguments");
        return Value::from_float(rng.next_f64());
    }
    if (method == "uniform") {
        if (args.size() != 2) throw Error(ErrorKind::TypeError, "random.uniform() takes 2 arguments");
        const double a = as_f64(args[0]);
        const double b = as_f64(args[1]);
        return Value::from_float(a + (b - a) * rng.next_f64());
    }
    if (method == "randint") {
        if (args.size() != 2) throw Error(ErrorKind::TypeError, "random.randint() takes 2 arguments");
        const std::int64_t lo = as_i64(args[0]);
        const std::int64_t hi = as_i64(args[1]);
        if (lo > hi) throw Error(ErrorKind::ValueError, "empty range for randint()");
        return Value::from_int(rng.randint(lo, hi));
    }
    if (method == "randrange") {
        if (args.empty() || args.size() > 3) throw Error(ErrorKind::TypeError, "random.randrange() takes 1 to 3 arguments");
        std::int64_t start = 0;
        std::int64_t stop = 0;
        std::int64_t step = 1;
        if (args.size() == 1) {
            stop = as_i64(args[0]);
        } else {
            start = as_i64(args[0]);
            stop = as_i64(args[1]);
            if (args.size() == 3) step = as_i64(args[2]);
        }
        if (step == 0) throw Error(ErrorKind::ValueError, "zero step for randrange()");
        const std::uint64_t cnt = range_count_u64(start, stop, step);
        if (cnt == 0) throw Error(ErrorKind::ValueError, "empty range for randrange()");
        const std::uint64_t idx = rng.next_u64() % cnt;
        const std::uint64_t val_u = static_cast<std::uint64_t>(start) + idx * static_cast<std::uint64_t>(step);
        return Value::from_int(static_cast<std::int64_t>(val_u));
    }
    if (method == "choice") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "random.choice() takes 1 argument");
        const std::size_t n = length_of(args[0]);
        if (n == 0) throw Error(ErrorKind::IndexError, "Cannot choose from an empty sequence");
        const std::uint64_t idx = rng.next_u64() % static_cast<std::uint64_t>(n);
        return index_get(args[0], Value::from_int(static_cast<std::int64_t>(idx)));
    }
    if (method == "shuffle") {
        if (args.size() != 1 || args[0].tag != Tag::List) {
            throw Error(ErrorKind::TypeError, "random.shuffle() requires a list");
        }
        auto& items = as_list(args[0]).items;
        for (std::size_t i = items.size(); i > 1; --i) {
            const std::size_t j = static_cast<std::size_t>(rng.next_u64() % static_cast<std::uint64_t>(i));
            std::swap(items[i - 1], items[j]);
        }
        return Value::nil();
    }
    throw Error(ErrorKind::AttributeError, "unsupported random function '" + method + "'");
}

inline Value math_module_call(const std::string& method, const std::vector<Value>& args) {
    if (method == "sqrt") return call_builtin(17, args);
    if (method == "sin") return call_builtin(18, args);
    if (method == "cos") return call_builtin(19, args);
    if (method == "tan") return call_builtin(20, args);
    if (method == "floor") return call_builtin(21, args);
    if (method == "ceil") return call_builtin(22, args);
    if (method == "fabs") return call_builtin(23, args);
    if (method == "exp") return call_builtin(24, args);
    if (method == "log") return call_builtin(25, args);
    if (method == "gcd") return std_module_call("gcd", args);
    if (method == "isqrt") return std_module_call("isqrt", args);
    if (method == "isnan") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.isnan() takes 1 argument");
        return Value::from_bool(std::isnan(as_f64(args[0])));
    }
    if (method == "isinf") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.isinf() takes 1 argument");
        return Value::from_bool(std::isinf(as_f64(args[0])));
    }
    if (method == "isfinite") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.isfinite() takes 1 argument");
        return Value::from_bool(std::isfinite(as_f64(args[0])));
    }
    if (method == "pow") {
        if (args.size() != 2) throw Error(ErrorKind::TypeError, "math.pow() takes 2 arguments");
        return Value::from_float(std::pow(as_f64(args[0]), as_f64(args[1])));
    }
    if (method == "atan2") {
        if (args.size() != 2) throw Error(ErrorKind::TypeError, "math.atan2() takes 2 arguments");
        return Value::from_float(std::atan2(as_f64(args[0]), as_f64(args[1])));
    }
    if (method == "asin") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.asin() takes 1 argument");
        const double x = as_f64(args[0]);
        if (x < -1.0 || x > 1.0) throw Error(ErrorKind::ValueError, "math domain error");
        return Value::from_float(std::asin(x));
    }
    if (method == "acos") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.acos() takes 1 argument");
        const double x = as_f64(args[0]);
        if (x < -1.0 || x > 1.0) throw Error(ErrorKind::ValueError, "math domain error");
        return Value::from_float(std::acos(x));
    }
    if (method == "atan") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.atan() takes 1 argument");
        return Value::from_float(std::atan(as_f64(args[0])));
    }
    if (method == "factorial") {
        if (args.size() != 1) throw Error(ErrorKind::TypeError, "math.factorial() takes 1 argument");
        const std::int64_t n = as_i64(args[0]);
        if (n < 0) throw Error(ErrorKind::ValueError, "factorial() not defined for negative values");
        BigInt acc = BigInt::from_u64(1);
        for (std::int64_t k = 2; k <= n; ++k) {
            acc = acc * BigInt::from_i64(k);
        }
        return Value::from_bigint(std::move(acc));
    }
    throw Error(ErrorKind::AttributeError, "unsupported math function '" + method + "'");
}

inline Value std_callable_trampoline(const std::vector<Value>& args, const std::vector<Value>& cells) {
    const std::size_t limit = cells.size() >= 2
        ? static_cast<std::size_t>(as_i64(cells[1]))
        : std::numeric_limits<std::size_t>::max();
    return std_module_call(as_str(cells[0]).text, args, limit);
}

inline Value std_hints_trampoline(const std::vector<Value>& args, const std::vector<Value>& cells) {
    return std_hints_call(as_str(cells[0]).text, args);
}

inline Value math_callable_trampoline(const std::vector<Value>& args, const std::vector<Value>& cells) {
    return math_module_call(as_str(cells[0]).text, args);
}

inline Value random_callable_trampoline(const std::vector<Value>& args, const std::vector<Value>& cells) {
    return random_module_call(as_str(cells[0]).text, args);
}

inline Value sys_callable_trampoline(const std::vector<Value>& args, const std::vector<Value>& cells) {
    const std::string& name = as_str(cells[0]).text;
    if (name == "exit") return call_builtin(30, args);
    throw Error(ErrorKind::AttributeError, "unsupported sys function '" + name + "'");
}

inline Value make_variadic_builtin(TrampolineFn fn, std::string name) {
    auto obj = make_rc<FuncObj>();
    obj->fn = fn;
    obj->variadic_builtin = true;
    obj->cells.push_back(make_str(std::move(name)));
    return Value::from_obj(Tag::Func, std::move(obj));
}

inline Value make_variadic_builtin_bounded(TrampolineFn fn, std::string name, std::size_t max_seq_len) {
    auto obj = make_rc<FuncObj>();
    obj->fn = fn;
    obj->variadic_builtin = true;
    obj->cells.push_back(make_str(std::move(name)));
    obj->cells.push_back(Value::from_int(static_cast<std::int64_t>(max_seq_len)));
    return Value::from_obj(Tag::Func, std::move(obj));
}

// ------------------------------------------------------------------ Methods

inline Value call_method(
    const Value& recv,
    const std::string& method,
    const std::vector<Value>& args,
    std::size_t max_seq_len = std::numeric_limits<std::size_t>::max()
) {
    if (recv.tag == Tag::Module) {
        const std::string& m = as_module(recv).name;
        if (m == "math") {
            return math_module_call(method, args);
        }
        if (m == "random") {
            return random_module_call(method, args);
        }
        if (m == "sys") {
            if (method == "exit") return call_builtin(30, args);
        }
        if (m == "spacelang.std") {
            return std_module_call(method, args, max_seq_len);
        }
        if (m == "spacelang.std.hints") {
            return std_hints_call(method, args);
        }
        throw Error(ErrorKind::AttributeError, "unsupported module method '" + m + "." + method + "' in standalone AOT");
    }
    if (recv.tag == Tag::FastRng) {
        auto& r = as_fast_rng(recv).rng;
        if (method == "reseed") {
            if (args.size() != 1) throw Error(ErrorKind::TypeError, "reseed() takes 1 argument");
            r.reseed(as_u64_masked(args[0]));
            return Value::nil();
        }
        if (method == "next_u64") {
            return Value::from_bigint(BigInt::from_u64(r.next_u64()));
        }
        if (method == "next_f64") {
            return Value::from_float(r.next_f64());
        }
        if (method == "randint") {
            if (args.size() != 2) throw Error("randint() takes 2 arguments");
            try {
                return Value::from_int(r.randint(as_i64(args[0]), as_i64(args[1])));
            } catch (const std::invalid_argument& exc) {
                throw Error(std::string("ValueError: ") + exc.what());
            }
        }
        throw Error("unsupported FastRng method '" + method + "'");
    }
    if (recv.tag == Tag::IntArray || recv.tag == Tag::FloatArray || recv.tag == Tag::ByteBuffer) {
        auto handle_arr = [&](auto& arr, auto coerce, auto box, auto make_copy, auto sort_fn, auto zero_val) -> Value {
            auto check_unexported = [&]() {
                if (arr.export_count > 0) {
                    throw Error("BufferError: Existing exports of data: object cannot be re-sized");
                }
            };
            if (method == "append") {
                if (args.size() != 1) throw Error("append() takes 1 argument");
                check_unexported();
                if (arr.data.size() >= max_seq_len) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: typed array length exceeds limit");
                }
                arr.data.push_back(coerce(args[0]));
                return Value::nil();
            }
            if (method == "extend") {
                if (args.size() != 1) throw Error("extend() takes 1 argument");
                check_unexported();
                using ElemT = typename std::decay_t<decltype(arr.data)>::value_type;
                std_append_iterable<ElemT>(arr.data, args[0], coerce, max_seq_len);
                return Value::nil();
            }
            if (method == "pop") {
                check_unexported();
                if (arr.data.empty()) throw Error("IndexError: pop from empty array");
                std::int64_t idx = args.empty() ? static_cast<std::int64_t>(arr.data.size()) - 1 : as_i64(args[0]);
                if (idx < 0) idx += static_cast<std::int64_t>(arr.data.size());
                if (idx < 0 || idx >= static_cast<std::int64_t>(arr.data.size())) throw Error("IndexError: index out of range");
                auto v = arr.data[static_cast<std::size_t>(idx)];
                arr.data.erase(arr.data.begin() + idx);
                return box(v);
            }
            if (method == "clear") {
                check_unexported();
                arr.data.clear();
                return Value::nil();
            }
            if (method == "resize") {
                if (args.empty() || args.size() > 2) throw Error("resize() takes 1 or 2 arguments");
                check_unexported();
                if (args[0].tag == Tag::BigInt) {
                    if (as_bigint(args[0]).is_negative()) throw Error("ValueError: resize length must be non-negative");
                    throw Error(ErrorKind::MemoryError, "resource_limit: typed array resize exceeds limit");
                }
                const std::int64_t n = as_i64(args[0]);
                if (n < 0) throw Error("ValueError: resize length must be non-negative");
                if (static_cast<std::uint64_t>(n) > static_cast<std::uint64_t>(max_seq_len)) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: typed array resize exceeds limit");
                }
                auto fv = args.size() == 2 ? coerce(args[1]) : zero_val;
                arr.data.resize(static_cast<std::size_t>(n), fv);
                return Value::nil();
            }
            if (method == "copy") return make_copy(arr.data);
            if (method == "fill") {
                if (args.size() != 1) throw Error("fill() takes 1 argument");
                std::fill(arr.data.begin(), arr.data.end(), coerce(args[0]));
                return Value::nil();
            }
            if (method == "sort") { sort_fn(arr.data.data(), arr.data.size()); return Value::nil(); }
            if (method == "to_list") {
                std::vector<Value> out;
                out.reserve(arr.data.size());
                for (auto x : arr.data) out.push_back(box(x));
                return make_list(std::move(out));
            }
            throw Error("unsupported typed array method '" + method + "'");
        };
        if (recv.tag == Tag::IntArray) {
            return handle_arr(
                as_int_array(recv),
                [](const Value& v) { return as_i64(v); },
                [](std::int64_t x) { return Value::from_int(x); },
                [](const std::vector<std::int64_t>& d) { return make_int_array(d); },
                [](std::int64_t* p, std::size_t n) { std_k::sort_i64(std::span{p, n}); },
                std::int64_t{0}
            );
        }
        if (recv.tag == Tag::FloatArray) {
            return handle_arr(
                as_float_array(recv),
                [](const Value& v) { return as_f64(v); },
                [](double x) { return Value::from_float(x); },
                [](const std::vector<double>& d) { return make_float_array(d); },
                [](double* p, std::size_t n) { std_k::sort_f64(std::span{p, n}); },
                0.0
            );
        }
        return handle_arr(
            as_byte_buffer(recv),
            [](const Value& v) { return as_u8(v); },
            [](std::uint8_t x) { return Value::from_int(static_cast<std::int64_t>(x)); },
            [](const std::vector<std::uint8_t>& d) { return make_byte_buffer(d); },
            [](std::uint8_t* p, std::size_t n) { std::sort(p, p + n); },
            std::uint8_t{0}
        );
    }
    if (recv.tag == Tag::IntView || recv.tag == Tag::FloatView || recv.tag == Tag::ByteView) {
        if (method == "fill") {
            if (args.size() != 1) throw Error("view.fill() takes exactly 1 argument");
            return std_module_call("fill", {recv, args[0]});
        }
        if (method == "sort") return std_module_call("sort", {recv});
        if (method == "to_list") {
            std::vector<Value> out;
            Value it = get_iter(recv);
            Value item;
            while (iter_next(it, item)) out.push_back(std::move(item));
            return make_list(std::move(out));
        }
        throw Error("unsupported typed view method '" + method + "'");
    }
    if (recv.tag == Tag::List) {
        auto& items = as_list(recv).items;
        if (method == "append") {
            if (args.size() != 1) throw Error("list.append() takes exactly one argument");
            if (items.size() >= max_seq_len) {
                throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
            }
            items.push_back(args[0]);
            return Value::nil();
        }
        if (method == "pop") {
            if (items.empty()) throw Error("pop from empty list");
            std::int64_t idx = args.empty() ? static_cast<std::int64_t>(items.size()) - 1 : as_i64(args[0]);
            if (idx < 0) idx += static_cast<std::int64_t>(items.size());
            if (idx < 0 || idx >= static_cast<std::int64_t>(items.size())) throw Error("pop index out of range");
            Value out = std::move(items[static_cast<std::size_t>(idx)]);
            items.erase(items.begin() + idx);
            return out;
        }
        if (method == "extend") {
            if (args.size() != 1) throw Error("list.extend() takes exactly one argument");
            list_extend(recv, args[0], max_seq_len);
            return Value::nil();
        }
        if (method == "insert") {
            if (args.size() != 2) throw Error("list.insert() takes 2 arguments");
            if (items.size() >= max_seq_len) {
                throw Error(ErrorKind::MemoryError, "resource_limit: list length exceeds limit");
            }
            std::int64_t idx = as_i64(args[0]);
            const auto len = static_cast<std::int64_t>(items.size());
            if (idx < 0) idx += len;
            if (idx < 0) idx = 0;
            if (idx > len) idx = len;
            items.insert(items.begin() + idx, args[1]);
            return Value::nil();
        }
        if (method == "clear") { items.clear(); return Value::nil(); }
        if (method == "copy") return make_list(items);
        if (method == "reverse") { std::reverse(items.begin(), items.end()); return Value::nil(); }
        if (method == "count") {
            if (args.size() != 1) throw Error("list.count() takes 1 argument");
            std::int64_t n = 0;
            for (const auto& x : items) if (values_equal(x, args[0], 1)) ++n;
            return Value::from_int(n);
        }
        if (method == "index") {
            if (args.empty()) throw Error("list.index() takes at least 1 argument");
            for (std::size_t i = 0; i < items.size(); ++i) {
                if (values_equal(items[i], args[0], 1)) return Value::from_int(static_cast<std::int64_t>(i));
            }
            throw Error("value is not in list");
        }
        if (method == "sort") {
            // Exception-safe stable bottom-up merge sort over an index permutation:
            // safe with partial-order values (e.g. NaN) and leaves `items` untouched if compare_values throws.
            const std::size_t n = items.size();
            if (n > 1) {
                std::vector<std::size_t> order(n);
                std::iota(order.begin(), order.end(), 0);
                std::vector<std::size_t> tmp(n);
                for (std::size_t width = 1; width < n; width *= 2) {
                    for (std::size_t left = 0; left < n; left += 2 * width) {
                        const std::size_t mid = std::min(left + width, n);
                        const std::size_t right = std::min(left + 2 * width, n);
                        std::size_t i = left, j = mid, k = left;
                        while (i < mid && j < right) {
                            if (compare_values(items[order[j]], items[order[i]]) == PartialOrder::Less) {
                                tmp[k++] = order[j++];
                            } else {
                                tmp[k++] = order[i++];
                            }
                        }
                        while (i < mid) tmp[k++] = order[i++];
                        while (j < right) tmp[k++] = order[j++];
                        for (std::size_t idx = left; idx < right; ++idx) {
                            order[idx] = tmp[idx];
                        }
                    }
                }
                std::vector<Value> sorted;
                sorted.reserve(n);
                for (std::size_t idx : order) {
                    sorted.push_back(std::move(items[idx]));
                }
                items.swap(sorted);
            }
            return Value::nil();
        }
        throw Error("unsupported list method '" + method + "'");
    }
    if (recv.tag == Tag::Str) {
        const std::string& text = as_str(recv).text;
        if (method == "find") {
            if (args.empty() || args[0].tag != Tag::Str) throw Error("str.find() requires str");
            const std::string& sub = as_str(args[0]).text;
            const auto cp_len = static_cast<std::int64_t>(utf8_codepoint_len(text));
            std::int64_t start_cp = args.size() >= 2 ? as_i64(args[1]) : 0;
            std::int64_t end_cp = args.size() >= 3 ? as_i64(args[2]) : cp_len;
            if (start_cp < 0) start_cp = std::max<std::int64_t>(0, start_cp + cp_len);
            if (end_cp < 0) end_cp = std::max<std::int64_t>(0, end_cp + cp_len);
            start_cp = std::min(start_cp, cp_len);
            end_cp = std::min(end_cp, cp_len);
            if (start_cp > end_cp) return Value::from_int(-1);
            const std::size_t start_b = utf8_cp_to_byte(text, static_cast<std::size_t>(start_cp));
            const std::size_t end_b = utf8_cp_to_byte(text, static_cast<std::size_t>(end_cp));
            const std::size_t found = text.find(sub, start_b);
            if (found == std::string::npos || found + sub.size() > end_b) return Value::from_int(-1);
            return Value::from_int(static_cast<std::int64_t>(utf8_byte_to_cp(text, found)));
        }
        if (method == "startswith") {
            if (args.size() != 1 || args[0].tag != Tag::Str) throw Error("startswith() requires str");
            return Value::from_bool(text.starts_with(as_str(args[0]).text));
        }
        if (method == "endswith") {
            if (args.size() != 1 || args[0].tag != Tag::Str) throw Error("endswith() requires str");
            return Value::from_bool(text.ends_with(as_str(args[0]).text));
        }
        if (method == "upper" || method == "lower") {
            std::string out = text;
            for (char& ch : out) {
                const auto uc = static_cast<unsigned char>(ch);
                ch = static_cast<char>(method == "upper" ? std::toupper(uc) : std::tolower(uc));
            }
            return make_str(std::move(out));
        }
        if (method == "strip" || method == "lstrip" || method == "rstrip") {
            if (!args.empty() && args[0].tag != Tag::Nil && args[0].tag != Tag::Str) {
                throw Error("TypeError: strip arg must be None or str");
            }
            const bool has_chars = !args.empty() && args[0].tag != Tag::Nil;
            const std::string chars_str = has_chars ? as_str(args[0]).text : " \t\r\n\v\f";
            std::vector<std::string> char_cps;
            for (std::size_t ci = 0; ci < chars_str.size();) {
                const std::size_t cw = utf8_char_width(chars_str, ci);
                char_cps.push_back(chars_str.substr(ci, cw));
                ci += cw;
            }
            const auto in_chars = [&](const std::string& cp) -> bool {
                for (const auto& c : char_cps) {
                    if (c == cp) return true;
                }
                return false;
            };
            std::vector<std::string> cps;
            for (std::size_t idx = 0; idx < text.size();) {
                const std::size_t w = utf8_char_width(text, idx);
                cps.push_back(text.substr(idx, w));
                idx += w;
            }
            std::size_t lo = 0;
            std::size_t hi = cps.size();
            if (method != "rstrip") {
                while (lo < hi && in_chars(cps[lo])) ++lo;
            }
            if (method != "lstrip") {
                while (hi > lo && in_chars(cps[hi - 1])) --hi;
            }
            std::string out;
            for (std::size_t idx = lo; idx < hi; ++idx) out += cps[idx];
            return make_str(std::move(out));
        }
        if (method == "split") {
            std::vector<Value> parts;
            std::int64_t maxsplit = args.size() >= 2 ? as_i64(args[1]) : -1;
            if (args.empty() || args[0].tag == Tag::Nil) {
                std::size_t i = 0;
                while (i < text.size()) {
                    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
                    if (i >= text.size()) break;
                    if (maxsplit == 0) {
                        parts.push_back(make_str(text.substr(i)));
                        break;
                    }
                    std::size_t j = i;
                    while (j < text.size() && !std::isspace(static_cast<unsigned char>(text[j]))) ++j;
                    parts.push_back(make_str(text.substr(i, j - i)));
                    i = j;
                    if (maxsplit > 0) --maxsplit;
                }
                return make_list(std::move(parts));
            }
            if (args[0].tag != Tag::Str) {
                throw Error("TypeError: must be str or None");
            }
            const std::string& sep = as_str(args[0]).text;
            if (sep.empty()) throw Error("empty separator");
            std::size_t start = 0;
            while (true) {
                if (maxsplit == 0) break;
                const std::size_t pos = text.find(sep, start);
                if (pos == std::string::npos) break;
                parts.push_back(make_str(text.substr(start, pos - start)));
                start = pos + sep.size();
                if (maxsplit > 0) --maxsplit;
            }
            parts.push_back(make_str(text.substr(start)));
            return make_list(std::move(parts));
        }
        if (method == "join") {
            if (args.size() != 1) throw Error("str.join() takes 1 argument");
            Value it = get_iter(args[0]);
            Value item;
            std::string out;
            bool first = true;
            std::size_t seen = 0;
            while (iter_next(it, item)) {
                if (seen >= max_seq_len) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: string length exceeds limit");
                }
                ++seen;
                if (item.tag != Tag::Str) throw Error("str.join() expects str elements");
                const std::string& piece = as_str(item).text;
                if (!first) {
                    if (text.size() > max_seq_len || out.size() > max_seq_len - text.size()) {
                        throw Error(ErrorKind::MemoryError, "resource_limit: string length exceeds limit");
                    }
                    out += text;
                }
                first = false;
                if (piece.size() > max_seq_len || out.size() > max_seq_len - piece.size()) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: string length exceeds limit");
                }
                out += piece;
            }
            return make_str(std::move(out));
        }
        if (method == "replace") {
            if (args.size() < 2 || args[0].tag != Tag::Str || args[1].tag != Tag::Str) {
                throw Error("str.replace() requires old and new strings");
            }
            const std::string& old_s = as_str(args[0]).text;
            const std::string& new_s = as_str(args[1]).text;
            std::int64_t count = args.size() >= 3 ? as_i64(args[2]) : -1;
            std::string out;
            auto append_checked = [&](const char* data, std::size_t n) {
                if (n > max_seq_len || out.size() > max_seq_len - n) {
                    throw Error(ErrorKind::MemoryError, "resource_limit: string length exceeds limit");
                }
                out.append(data, n);
            };
            if (old_s.empty()) {
                std::size_t idx = 0;
                while (idx < text.size()) {
                    if (count != 0) {
                        append_checked(new_s.data(), new_s.size());
                        if (count > 0) --count;
                    }
                    const std::size_t w = utf8_char_width(text, idx);
                    append_checked(text.data() + idx, w);
                    idx += w;
                }
                if (count != 0) append_checked(new_s.data(), new_s.size());
                return make_str(std::move(out));
            }
            std::size_t pos = 0;
            while (pos < text.size()) {
                if (count == 0) {
                    append_checked(text.data() + pos, text.size() - pos);
                    break;
                }
                const std::size_t found = text.find(old_s, pos);
                if (found == std::string::npos) {
                    append_checked(text.data() + pos, text.size() - pos);
                    break;
                }
                append_checked(text.data() + pos, found - pos);
                append_checked(new_s.data(), new_s.size());
                pos = found + old_s.size();
                if (count > 0) --count;
            }
            return make_str(std::move(out));
        }
        if (method == "count") {
            if (args.size() != 1 || args[0].tag != Tag::Str) throw Error("str.count() requires str");
            const std::string& sub = as_str(args[0]).text;
            if (sub.empty()) return Value::from_int(static_cast<std::int64_t>(utf8_codepoint_len(text)) + 1);
            std::int64_t n = 0;
            std::size_t pos = 0;
            while ((pos = text.find(sub, pos)) != std::string::npos) {
                ++n;
                pos += sub.size();
            }
            return Value::from_int(n);
        }
        throw Error("unsupported str method '" + method + "'");
    }
    if (recv.tag == Tag::Dict) {
        auto& d = as_dict(recv);
        if (method == "get") {
            if (args.empty()) throw Error("dict.get() takes at least 1 argument");
            Value* found = dict_find(d, args[0]);
            if (found != nullptr) return *found;
            return args.size() >= 2 ? args[1] : Value::nil();
        }
        if (method == "keys") {
            std::vector<Value> out;
            for (const auto& kv : d.items) out.push_back(kv.first);
            return make_list(std::move(out));
        }
        if (method == "values") {
            std::vector<Value> out;
            for (const auto& kv : d.items) out.push_back(kv.second);
            return make_list(std::move(out));
        }
        if (method == "items") {
            std::vector<Value> out;
            for (const auto& kv : d.items) out.push_back(make_tuple({kv.first, kv.second}));
            return make_list(std::move(out));
        }
        if (method == "pop") {
            if (args.empty()) throw Error("dict.pop() takes at least 1 argument");
            ensure_hashable(args[0]);
            for (auto it = d.items.begin(); it != d.items.end(); ++it) {
                if (dict_key_equal(it->first, args[0])) {
                    Value out = std::move(it->second);
                    d.items.erase(it);
                    return out;
                }
            }
            if (args.size() >= 2) return args[1];
            throw Error("KeyError");
        }
        if (method == "update") {
            if (args.size() == 1) dict_update(recv, args[0], false, max_seq_len);
            return Value::nil();
        }
        if (method == "clear") { d.items.clear(); return Value::nil(); }
        if (method == "copy") {
            Value out = make_dict();
            as_dict(out).items = d.items;
            return out;
        }
        throw Error("unsupported dict method '" + method + "'");
    }
    if (recv.tag == Tag::Set) {
        auto& s = as_set(recv);
        if (method == "add") {
            if (args.size() != 1) throw Error("set.add() takes 1 argument");
            if (!set_contains(s, args[0]) && s.items.size() >= max_seq_len) {
                throw Error(ErrorKind::MemoryError, "resource_limit: set size exceeds limit");
            }
            set_add(s, args[0]);
            return Value::nil();
        }
        if (method == "discard" || method == "remove") {
            if (args.size() != 1) throw Error("set method takes 1 argument");
            ensure_hashable(args[0]);
            for (auto it = s.items.begin(); it != s.items.end(); ++it) {
                if (dict_key_equal(*it, args[0])) {
                    s.items.erase(it);
                    return Value::nil();
                }
            }
            if (method == "remove") throw Error("KeyError");
            return Value::nil();
        }
        if (method == "clear") { s.items.clear(); return Value::nil(); }
        if (method == "copy") {
            Value out = make_set();
            as_set(out).items = s.items;
            return out;
        }
        throw Error("unsupported set method '" + method + "'");
    }
    if (recv.tag == Tag::File) {
        auto& f = as_file(recv);
        if (method == "close") {
            if (f.handle != nullptr && !f.closed) {
                std::fclose(f.handle);
                f.closed = true;
            }
            return Value::nil();
        }
        if (f.handle == nullptr || f.closed) throw Error("I/O operation on closed file");
        if (method == "write") {
            if (args.size() != 1 || args[0].tag != Tag::Str) throw Error("file.write() requires str");
            const std::string& text = as_str(args[0]).text;
            std::fwrite(text.data(), 1, text.size(), f.handle);
            return Value::from_int(static_cast<std::int64_t>(utf8_codepoint_len(text)));
        }
        if (method == "read") {
            std::string out;
            char buf[4096];
            while (true) {
                const std::size_t n = std::fread(buf, 1, sizeof(buf), f.handle);
                if (n == 0) break;
                out.append(buf, n);
            }
            return make_str(std::move(out));
        }
        if (method == "readline") {
            std::string out;
            int ch = 0;
            while ((ch = std::fgetc(f.handle)) != EOF) {
                out.push_back(static_cast<char>(ch));
                if (ch == '\n') break;
            }
            return make_str(std::move(out));
        }
        throw Error("unsupported file method '" + method + "'");
    }
    throw Error("cannot call method '" + method + "' on this value");
}

inline Value get_attr(const Value& recv, const std::string& attr) {
    if (recv.tag == Tag::Module) {
        const std::string& m = as_module(recv).name;
        if (m == "math") {
            if (attr == "pi") return Value::from_float(3.14159265358979323846);
            if (attr == "e") return Value::from_float(2.71828182845904523536);
            if (attr == "inf") return Value::from_float(std::numeric_limits<double>::infinity());
            if (attr == "nan") return Value::from_float(std::numeric_limits<double>::quiet_NaN());
            if (attr == "tau") return Value::from_float(6.28318530717958647692);
            return make_variadic_builtin(&math_callable_trampoline, attr);
        }
        if (m == "random") {
            return make_variadic_builtin(&random_callable_trampoline, attr);
        }
        if (m == "sys") {
            if (attr == "exit") return make_variadic_builtin(&sys_callable_trampoline, attr);
        }
        if (m == "spacelang.std") {
            if (attr == "hints") return make_module("spacelang.std.hints");
            if (attr == "USING_NATIVE") return Value::from_bool(true);
            return make_variadic_builtin(&std_callable_trampoline, attr);
        }
        if (m == "spacelang.std.hints") {
            return make_variadic_builtin(&std_hints_trampoline, attr);
        }
    }
    throw Error("attribute '" + attr + "' is not supported in standalone AOT; use --target=pyext");
}

// ------------------------------------------------------------------ Closure Invocation

inline Value call_obj(
    const Value& callee,
    const std::vector<Value>& positional,
    const std::vector<std::pair<std::string, Value>>& keywords = {}
) {
    if (callee.tag != Tag::Func) {
        throw Error("object is not callable");
    }
    // Pin a strong reference to FuncObj for the entire call so dropping the last external
    // reference to the closure mid-call cannot free `fn.cells` / `fn.defaults`.
    Rc<FuncObj> keep = Rc<FuncObj>::retain(&as_func(callee));
    const auto& fn = *keep;
    if (fn.variadic_builtin) {
        if (!keywords.empty()) {
            throw Error("keyword arguments are unsupported for this standalone std callable");
        }
        return fn.fn(positional, fn.cells);
    }
    if (fn.legacy) {
        if (!keywords.empty()) {
            throw Error("keyword arguments are unavailable for this legacy closure");
        }
        if (positional.size() != fn.legacy_arity) {
            throw Error("expected " + std::to_string(fn.legacy_arity) + " positional arguments");
        }
        return fn.fn(positional, fn.cells);
    }
    if (!fn.has_varargs && positional.size() > fn.positional_count) {
        throw Error("expected at most " + std::to_string(fn.positional_count) + " positional arguments");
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
                throw Error("unexpected keyword argument '" + kv.first + "'");
            }
            dict_set(as_dict(extra_kw), make_str(kv.first), kv.second);
            continue;
        }
        if (assigned[idx]) {
            throw Error("multiple values for argument '" + kv.first + "'");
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
                throw Error("missing required argument '" + fn.parameter_names[i] + "'");
            }
        }
    }
    if (fn.has_varargs) {
        std::vector<Value> varargs(positional.begin() + static_cast<std::ptrdiff_t>(npos), positional.end());
        bound.push_back(sp::make_tuple(std::move(varargs)));
    }
    if (fn.has_kwargs) {
        bound.push_back(std::move(extra_kw));
    }
    return fn.fn(bound, fn.cells);
}

inline Value call_obj_ex(const Value& callee, const Value& pos_list, const Value& kw_dict) {
    if (pos_list.tag != Tag::List || kw_dict.tag != Tag::Dict) {
        throw Error("invalid expanded call arguments");
    }
    std::vector<std::pair<std::string, Value>> kws;
    for (const auto& kv : as_dict(kw_dict).items) {
        if (kv.first.tag != Tag::Str) throw Error("keywords must be strings");
        kws.emplace_back(as_str(kv.first).text, kv.second);
    }
    return call_obj(callee, as_list(pos_list).items, kws);
}

inline Value call_builtin_ex(int id, const Value& pos_list, const Value& kw_dict) {
    if (pos_list.tag != Tag::List || kw_dict.tag != Tag::Dict) {
        throw Error("invalid expanded call arguments");
    }
    std::vector<std::pair<std::string, Value>> kws;
    for (const auto& kv : as_dict(kw_dict).items) {
        if (kv.first.tag != Tag::Str) throw Error("keywords must be strings");
        kws.emplace_back(as_str(kv.first).text, kv.second);
    }
    return call_builtin(id, as_list(pos_list).items, kws);
}

// ------------------------------------------------------------------ Cell Helpers

inline Value cell_get(const Value& slot_val) {
    if (slot_val.tag == Tag::Cell) {
        const auto& c = as_cell(slot_val);
        if (!c.initialized) throw Error("UnboundLocalError: local variable referenced before assignment");
        return c.value;
    }
    return slot_val;
}

inline void cell_set(Value& slot_val, Value v) {
    if (slot_val.tag == Tag::Cell) {
        auto& c = as_cell(slot_val);
        c.value = std::move(v);
        c.initialized = true;
    } else {
        slot_val = std::move(v);
    }
}

inline void cellify(Value& slot_val, bool& slot_init) {
    if (!slot_init || slot_val.tag != Tag::Cell) {
        Value cur = slot_init ? slot_val : Value::nil();
        slot_val = make_cell(std::move(cur), slot_init);
        slot_init = true;
    }
}

// ------------------------------------------------------------------ Unboxed Typed Buffers, Local Lists & Direct Intrinsics

struct BufIterState {
    std::size_t idx = 0;
    std::size_t len = 0;
};

inline Rc<IntArrayObj> as_int_array_rc(const Value& v) {
    if (v.tag != Tag::IntArray) [[unlikely]] throw Error("TypeError: expected IntArray");
    return Rc<IntArrayObj>::retain(&as_int_array(v));
}

inline Rc<FloatArrayObj> as_float_array_rc(const Value& v) {
    if (v.tag != Tag::FloatArray) [[unlikely]] throw Error("TypeError: expected FloatArray");
    return Rc<FloatArrayObj>::retain(&as_float_array(v));
}

inline Rc<ByteBufferObj> as_byte_buffer_rc(const Value& v) {
    if (v.tag != Tag::ByteBuffer) [[unlikely]] throw Error("TypeError: expected ByteBuffer");
    return Rc<ByteBufferObj>::retain(&as_byte_buffer(v));
}

inline Value box_buf(const Rc<IntArrayObj>& arr) noexcept {
    if (!arr) return Value::nil();
    return Value::from_obj(Tag::IntArray, arr);
}
inline Value box_buf(Rc<IntArrayObj>&& arr) noexcept {
    if (!arr) return Value::nil();
    return Value::from_obj(Tag::IntArray, std::move(arr));
}
inline Value box_buf(const Rc<FloatArrayObj>& arr) noexcept {
    if (!arr) return Value::nil();
    return Value::from_obj(Tag::FloatArray, arr);
}
inline Value box_buf(Rc<FloatArrayObj>&& arr) noexcept {
    if (!arr) return Value::nil();
    return Value::from_obj(Tag::FloatArray, std::move(arr));
}
inline Value box_buf(const Rc<ByteBufferObj>& arr) noexcept {
    if (!arr) return Value::nil();
    return Value::from_obj(Tag::ByteBuffer, arr);
}
inline Value box_buf(Rc<ByteBufferObj>&& arr) noexcept {
    if (!arr) return Value::nil();
    return Value::from_obj(Tag::ByteBuffer, std::move(arr));
}

template <typename ObjT>
inline std::int64_t buf_len(const Rc<ObjT>& arr) noexcept {
    return arr ? static_cast<std::int64_t>(arr->data.size()) : 0;
}
template <typename T>
inline std::int64_t buf_len(const std::vector<T>& v) noexcept {
    return static_cast<std::int64_t>(v.size());
}

template <typename ObjT>
inline auto* buf_data(const Rc<ObjT>& arr) noexcept {
    return arr ? arr->data.data() : nullptr;
}
template <typename T>
inline T* buf_data(std::vector<T>& v) noexcept {
    return v.data();
}
template <typename T>
inline const T* buf_data(const std::vector<T>& v) noexcept {
    return v.data();
}

template <typename ObjT>
inline bool buf_truthy(const Rc<ObjT>& arr) noexcept {
    return arr && !arr->data.empty();
}
template <typename T>
inline bool buf_truthy(const std::vector<T>& v) noexcept {
    return !v.empty();
}

inline Rc<IntArrayObj> make_int_array_rc_empty() { return make_rc<IntArrayObj>(); }
inline Rc<FloatArrayObj> make_float_array_rc_empty() { return make_rc<FloatArrayObj>(); }
inline Rc<ByteBufferObj> make_byte_buffer_rc_empty() { return make_rc<ByteBufferObj>(); }

inline Rc<IntArrayObj> make_int_array_rc_fill(std::int64_t n, std::int64_t fill = 0) {
    if (n < 0) [[unlikely]] throw Error("ValueError: array length must be non-negative");
    return make_rc<IntArrayObj>(static_cast<std::size_t>(n), fill);
}
inline Rc<FloatArrayObj> make_float_array_rc_fill(std::int64_t n, double fill = 0.0) {
    if (n < 0) [[unlikely]] throw Error("ValueError: array length must be non-negative");
    return make_rc<FloatArrayObj>(static_cast<std::size_t>(n), fill);
}
inline Rc<ByteBufferObj> make_byte_buffer_rc_fill(std::int64_t n, std::int64_t fill = 0) {
    if (n < 0) [[unlikely]] throw Error("ValueError: array length must be non-negative");
    if (fill < 0 || fill > 255) [[unlikely]] throw Error("ValueError: byte must be in range(0, 256)");
    return make_rc<ByteBufferObj>(static_cast<std::size_t>(n), static_cast<std::uint8_t>(fill));
}

inline Rc<IntArrayObj> make_int_array_rc_any(const std::vector<Value>& args) {
    return as_int_array_rc(std_module_call("IntArray", args));
}
inline Rc<FloatArrayObj> make_float_array_rc_any(const std::vector<Value>& args) {
    return as_float_array_rc(std_module_call("FloatArray", args));
}
inline Rc<ByteBufferObj> make_byte_buffer_rc_any(const std::vector<Value>& args) {
    return as_byte_buffer_rc(std_module_call("ByteBuffer", args));
}

inline std::int64_t buf_get_checked(const Rc<IntArrayObj>& arr, std::int64_t idx) {
    const std::int64_t n = static_cast<std::int64_t>(arr->data.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: index out of range");
    return arr->data[static_cast<std::size_t>(idx)];
}
inline std::int64_t buf_get_unchecked(const Rc<IntArrayObj>& arr, std::int64_t idx) noexcept {
    return arr->data[static_cast<std::size_t>(idx)];
}
inline double buf_get_checked(const Rc<FloatArrayObj>& arr, std::int64_t idx) {
    const std::int64_t n = static_cast<std::int64_t>(arr->data.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: index out of range");
    return arr->data[static_cast<std::size_t>(idx)];
}
inline double buf_get_unchecked(const Rc<FloatArrayObj>& arr, std::int64_t idx) noexcept {
    return arr->data[static_cast<std::size_t>(idx)];
}
inline std::int64_t buf_get_checked(const Rc<ByteBufferObj>& arr, std::int64_t idx) {
    const std::int64_t n = static_cast<std::int64_t>(arr->data.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: index out of range");
    return static_cast<std::int64_t>(arr->data[static_cast<std::size_t>(idx)]);
}
inline std::int64_t buf_get_unchecked(const Rc<ByteBufferObj>& arr, std::int64_t idx) noexcept {
    return static_cast<std::int64_t>(arr->data[static_cast<std::size_t>(idx)]);
}

template <typename T>
inline auto buf_get_ptr_unchecked(const T* ptr, std::int64_t idx) noexcept {
    if constexpr (std::is_same_v<T, std::uint8_t>) {
        return static_cast<std::int64_t>(ptr[static_cast<std::size_t>(idx)]);
    } else {
        return ptr[static_cast<std::size_t>(idx)];
    }
}

template <typename A, typename B>
inline bool bufs_may_alias(const Rc<A>& a, const Rc<B>& b) noexcept {
    if constexpr (std::is_same_v<A, B>) {
        return a.get() == b.get();
    } else {
        (void)a;
        (void)b;
        return false;
    }
}

inline void buf_set_checked(const Rc<IntArrayObj>& arr, std::int64_t idx, std::int64_t val) {
    const std::int64_t n = static_cast<std::int64_t>(arr->data.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: index out of range");
    arr->data[static_cast<std::size_t>(idx)] = val;
}
inline void buf_set_unchecked(const Rc<IntArrayObj>& arr, std::int64_t idx, std::int64_t val) noexcept {
    arr->data[static_cast<std::size_t>(idx)] = val;
}
inline void buf_set_checked(const Rc<FloatArrayObj>& arr, std::int64_t idx, double val) {
    const std::int64_t n = static_cast<std::int64_t>(arr->data.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: index out of range");
    arr->data[static_cast<std::size_t>(idx)] = val;
}
inline void buf_set_unchecked(const Rc<FloatArrayObj>& arr, std::int64_t idx, double val) noexcept {
    arr->data[static_cast<std::size_t>(idx)] = val;
}
inline void buf_set_checked(const Rc<ByteBufferObj>& arr, std::int64_t idx, std::int64_t val) {
    const std::int64_t n = static_cast<std::int64_t>(arr->data.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: index out of range");
    if (val < 0 || val > 255) [[unlikely]] throw Error("ValueError: byte must be in range(0, 256)");
    arr->data[static_cast<std::size_t>(idx)] = static_cast<std::uint8_t>(val);
}
inline void buf_set_unchecked(const Rc<ByteBufferObj>& arr, std::int64_t idx, std::int64_t val) {
    if (val < 0 || val > 255) [[unlikely]] throw Error("ValueError: byte must be in range(0, 256)");
    arr->data[static_cast<std::size_t>(idx)] = static_cast<std::uint8_t>(val);
}

inline void buf_append(const Rc<IntArrayObj>& arr, std::int64_t val) {
    if (arr->export_count > 0) [[unlikely]] throw Error("BufferError: Existing exports of data: object cannot be re-sized");
    arr->data.push_back(val);
}
inline void buf_append(const Rc<FloatArrayObj>& arr, double val) {
    if (arr->export_count > 0) [[unlikely]] throw Error("BufferError: Existing exports of data: object cannot be re-sized");
    arr->data.push_back(val);
}
inline void buf_append(const Rc<ByteBufferObj>& arr, std::int64_t val) {
    if (arr->export_count > 0) [[unlikely]] throw Error("BufferError: Existing exports of data: object cannot be re-sized");
    if (val < 0 || val > 255) [[unlikely]] throw Error("ValueError: byte must be in range(0, 256)");
    arr->data.push_back(static_cast<std::uint8_t>(val));
}

inline std::int64_t buf_pop(const Rc<IntArrayObj>& arr) {
    if (arr->export_count > 0) [[unlikely]] throw Error("BufferError: Existing exports of data: object cannot be re-sized");
    if (arr->data.empty()) [[unlikely]] throw Error("IndexError: pop from empty array");
    const std::int64_t out = arr->data.back();
    arr->data.pop_back();
    return out;
}
inline double buf_pop(const Rc<FloatArrayObj>& arr) {
    if (arr->export_count > 0) [[unlikely]] throw Error("BufferError: Existing exports of data: object cannot be re-sized");
    if (arr->data.empty()) [[unlikely]] throw Error("IndexError: pop from empty array");
    const double out = arr->data.back();
    arr->data.pop_back();
    return out;
}
inline std::int64_t buf_pop(const Rc<ByteBufferObj>& arr) {
    if (arr->export_count > 0) [[unlikely]] throw Error("BufferError: Existing exports of data: object cannot be re-sized");
    if (arr->data.empty()) [[unlikely]] throw Error("IndexError: pop from empty array");
    const auto out = static_cast<std::int64_t>(arr->data.back());
    arr->data.pop_back();
    return out;
}

template <typename ObjT>
inline void buf_clear(const Rc<ObjT>& arr) {
    if (arr->export_count > 0) [[unlikely]] throw Error("BufferError: Existing exports of data: object cannot be re-sized");
    arr->data.clear();
}

template <typename T>
inline std::vector<T> list_make_fill(std::int64_t n, T val) {
    if (n <= 0) return {};
    return std::vector<T>(static_cast<std::size_t>(n), val);
}

template <typename T>
inline T buf_get_checked(const std::vector<T>& v, std::int64_t idx) {
    const std::int64_t n = static_cast<std::int64_t>(v.size());
    if (idx < 0) idx += n;
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: list index out of range");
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
    if (idx < 0 || idx >= n) [[unlikely]] throw Error("IndexError: list assignment index out of range");
    v[static_cast<std::size_t>(idx)] = val;
}
template <typename T>
inline void buf_set_unchecked(std::vector<T>& v, std::int64_t idx, T val) noexcept {
    v[static_cast<std::size_t>(idx)] = val;
}
template <typename T>
inline void buf_append(std::vector<T>& v, T val) {
    v.push_back(val);
}
template <typename T>
inline T buf_pop(std::vector<T>& v) {
    if (v.empty()) [[unlikely]] throw Error("IndexError: pop from empty list");
    const T out = v.back();
    v.pop_back();
    return out;
}
template <typename T>
inline void buf_clear(std::vector<T>& v) noexcept {
    v.clear();
}

inline Value call_std_py(const char* name, const std::vector<Value>& args) {
    return std_module_call(name, args);
}

inline std::int64_t jit_popcount_i64(std::int64_t x) {
    if (x < 0) [[unlikely]] throw Error("ValueError: popcount() requires a non-negative integer");
    return std_k::popcount_u64(static_cast<std::uint64_t>(x));
}
inline std::int64_t jit_clz_i64(std::int64_t x) {
    if (x < 0) [[unlikely]] throw Error("ValueError: clz() requires a non-negative integer");
    return std_k::clz_u64(static_cast<std::uint64_t>(x));
}
inline std::int64_t jit_ctz_i64(std::int64_t x) {
    if (x < 0) [[unlikely]] throw Error("ValueError: ctz() requires a non-negative integer");
    return std_k::ctz_u64(static_cast<std::uint64_t>(x));
}
inline std::int64_t jit_isqrt_i64(std::int64_t n) {
    if (n < 0) [[unlikely]] throw Error("ValueError: isqrt() requires a non-negative integer");
    return static_cast<std::int64_t>(std_k::isqrt_u64(static_cast<std::uint64_t>(n)));
}
inline bool jit_is_prime_i64(std::int64_t n) noexcept {
    if (n < 2) return false;
    return std_k::is_prime_u64(static_cast<std::uint64_t>(n));
}
inline Value jit_rotl64(std::int64_t x, std::int64_t s) {
    return Value::from_int(static_cast<std::int64_t>(std_k::rotl64(static_cast<std::uint64_t>(x), s)));
}
inline Value jit_rotr64(std::int64_t x, std::int64_t s) {
    return Value::from_int(static_cast<std::int64_t>(std_k::rotr64(static_cast<std::uint64_t>(x), s)));
}
inline std::int64_t jit_gcd_i64(std::int64_t a, std::int64_t b, bool) {
    const std::uint64_t g = std_k::gcd_u64(std_k::abs_to_u64(a), std_k::abs_to_u64(b));
    if (g > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) [[unlikely]] {
        throw Error("integer overflow");
    }
    return static_cast<std::int64_t>(g);
}
inline std::int64_t jit_powmod_i64(std::int64_t base, std::int64_t exp, std::int64_t mod) {
    if (exp < 0 || mod <= 0) [[unlikely]] throw Error("ValueError: powmod() requires exp >= 0 and mod > 0");
    const auto umod = static_cast<std::uint64_t>(mod);
    std::uint64_t norm = 0ULL;
    if (base >= 0) norm = static_cast<std::uint64_t>(base) % umod;
    else {
        const std::uint64_t mag = std_k::abs_to_u64(base) % umod;
        norm = (mag == 0ULL) ? 0ULL : (umod - mag);
    }
    return static_cast<std::int64_t>(std_k::powmod_u64(norm, static_cast<std::uint64_t>(exp), umod));
}

inline std::int64_t jit_sum_buf(const Rc<IntArrayObj>& arr, bool fast_i64, bool) {
    if (fast_i64) {
        std::uint64_t acc = 0;
        for (const std::int64_t x : arr->data) acc += static_cast<std::uint64_t>(x);
        return static_cast<std::int64_t>(acc);
    }
    std::int64_t out = 0;
    if (!std_k::sum_i64_checked(std::span<const std::int64_t>{arr->data}, out)) [[unlikely]] {
        throw Error("integer overflow");
    }
    return out;
}
inline double jit_sum_buf(const Rc<FloatArrayObj>& arr, bool, bool) noexcept {
    return std_k::sum_f64(std::span<const double>{arr->data});
}
inline std::int64_t jit_sum_buf(const Rc<ByteBufferObj>& arr, bool, bool) noexcept {
    std::int64_t acc = 0;
    for (const std::uint8_t x : arr->data) acc += static_cast<std::int64_t>(x);
    return acc;
}

inline std::int64_t jit_dot_buf(const Rc<IntArrayObj>& a, const Rc<IntArrayObj>& b, bool fast_i64, bool) {
    if (a->data.size() != b->data.size()) [[unlikely]] throw Error("ValueError: dot() arguments must have equal length");
    if (fast_i64) {
        std::uint64_t acc = 0;
        for (std::size_t i = 0; i < a->data.size(); ++i) {
            acc += static_cast<std::uint64_t>(a->data[i]) * static_cast<std::uint64_t>(b->data[i]);
        }
        return static_cast<std::int64_t>(acc);
    }
    std::int64_t out = 0;
    if (!std_k::dot_i64_checked(std::span<const std::int64_t>{a->data}, std::span<const std::int64_t>{b->data}, out)) [[unlikely]] {
        throw Error("integer overflow");
    }
    return out;
}
inline double jit_dot_buf(const Rc<FloatArrayObj>& a, const Rc<FloatArrayObj>& b, bool, bool) {
    if (a->data.size() != b->data.size()) [[unlikely]] throw Error("ValueError: dot() arguments must have equal length");
    return std_k::dot_f64(std::span<const double>{a->data}, std::span<const double>{b->data});
}

inline std::int64_t jit_min_buf(const Rc<IntArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::min_i64(std::span<const std::int64_t>{a->data});
}
inline double jit_min_buf(const Rc<FloatArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::min_f64(std::span<const double>{a->data});
}
inline std::int64_t jit_min_buf(const Rc<ByteBufferObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    std::uint8_t best = a->data[0];
    for (std::size_t i = 1; i < a->data.size(); ++i) if (a->data[i] < best) best = a->data[i];
    return static_cast<std::int64_t>(best);
}

inline std::int64_t jit_max_buf(const Rc<IntArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::max_i64(std::span<const std::int64_t>{a->data});
}
inline double jit_max_buf(const Rc<FloatArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::max_f64(std::span<const double>{a->data});
}
inline std::int64_t jit_max_buf(const Rc<ByteBufferObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    std::uint8_t best = a->data[0];
    for (std::size_t i = 1; i < a->data.size(); ++i) if (a->data[i] > best) best = a->data[i];
    return static_cast<std::int64_t>(best);
}

inline std::int64_t jit_argmin_buf(const Rc<IntArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::argmin_i64(std::span<const std::int64_t>{a->data});
}
inline std::int64_t jit_argmin_buf(const Rc<FloatArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::argmin_f64(std::span<const double>{a->data});
}
inline std::int64_t jit_argmin_buf(const Rc<ByteBufferObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    std::size_t best_i = 0; std::uint8_t best = a->data[0];
    for (std::size_t i = 1; i < a->data.size(); ++i) if (a->data[i] < best) { best = a->data[i]; best_i = i; }
    return static_cast<std::int64_t>(best_i);
}

inline std::int64_t jit_argmax_buf(const Rc<IntArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::argmax_i64(std::span<const std::int64_t>{a->data});
}
inline std::int64_t jit_argmax_buf(const Rc<FloatArrayObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    return std_k::argmax_f64(std::span<const double>{a->data});
}
inline std::int64_t jit_argmax_buf(const Rc<ByteBufferObj>& a) {
    if (a->data.empty()) [[unlikely]] throw Error("ValueError: empty sequence");
    std::size_t best_i = 0; std::uint8_t best = a->data[0];
    for (std::size_t i = 1; i < a->data.size(); ++i) if (a->data[i] > best) { best = a->data[i]; best_i = i; }
    return static_cast<std::int64_t>(best_i);
}

inline Value jit_sort_buf(const Rc<IntArrayObj>& a) {
    std_k::sort_i64(std::span<std::int64_t>{a->data});
    return Value::nil();
}
inline Value jit_sort_buf(const Rc<FloatArrayObj>& a) {
    std_k::sort_f64(std::span<double>{a->data});
    return Value::nil();
}
inline Value jit_sort_buf(const Rc<ByteBufferObj>& a) {
    if (a->data.size() > 1) std::sort(a->data.begin(), a->data.end());
    return Value::nil();
}

inline std::int64_t jit_lower_bound_buf(const Rc<IntArrayObj>& a, std::int64_t target) noexcept {
    return std_k::lower_bound_i64(std::span<const std::int64_t>{a->data}, target);
}
inline std::int64_t jit_lower_bound_buf(const Rc<FloatArrayObj>& a, double target) noexcept {
    return std_k::lower_bound_f64(std::span<const double>{a->data}, target);
}
inline std::int64_t jit_lower_bound_buf(const Rc<ByteBufferObj>& a, std::int64_t target) noexcept {
    if (target <= 0) return 0;
    if (target > 255) return static_cast<std::int64_t>(a->data.size());
    const auto it = std::lower_bound(a->data.begin(), a->data.end(), static_cast<std::uint8_t>(target));
    return static_cast<std::int64_t>(it - a->data.begin());
}

inline Value jit_fill_buf(const Rc<IntArrayObj>& a, std::int64_t val) noexcept {
    std_k::fill_i64(std::span<std::int64_t>{a->data}, val);
    return Value::nil();
}
inline Value jit_fill_buf(const Rc<FloatArrayObj>& a, double val) noexcept {
    std_k::fill_f64(std::span<double>{a->data}, val);
    return Value::nil();
}
inline Value jit_fill_buf(const Rc<ByteBufferObj>& a, std::int64_t val) {
    if (val < 0 || val > 255) [[unlikely]] throw Error("ValueError: byte must be in range(0, 256)");
    std_k::fill_u8(std::span<std::uint8_t>{a->data}, static_cast<std::uint8_t>(val));
    return Value::nil();
}

inline double jit_math_sqrt(double x) { return sqrt_checked(x); }
inline double jit_math_log(double x) { return log_checked(x); }
inline double jit_math_exp(double x) { return std::exp(x); }
inline double jit_math_sin(double x) { return std::sin(x); }
inline double jit_math_cos(double x) { return std::cos(x); }
inline double jit_math_tan(double x) { return std::tan(x); }
inline double jit_math_fabs(double x) noexcept { return std::fabs(x); }
inline std::int64_t jit_math_floor_i64(double x, bool) { return double_to_i64_checked(std::floor(x)); }
inline std::int64_t jit_math_ceil_i64(double x, bool) { return double_to_i64_checked(std::ceil(x)); }

}  // namespace sp
