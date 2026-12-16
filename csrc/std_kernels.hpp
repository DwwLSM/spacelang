#pragma once

// =============================================================================
// Core Module: csrc/std_kernels.hpp  (SpaceLang Standard Acceleration Kernels)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Zero Python.h / CPython C-API dependency; every kernel is pure C++20
//       and shared identically by `_spacelang_std`, `@jit`/`pyext`, `standalone`
//       AOT executables, and `tests/cpp/test_std_kernels.cpp`.
//     - Bit-scan boundary values are exact: `clz_u64(0) == 64`, `ctz_u64(0) == 64`,
//       and `rotl64`/`rotr64` mask shift counts via `& 63` (zero shift UB).
//     - `sort_f64` partitions NaNs to the tail before `std::sort` so comparisons
//       satisfy strict weak ordering (zero UB on NaN inputs).
//     - Overflow-checked integer kernels (`sum_i64_checked`, `dot_i64_checked`,
//       `prefix_sum_i64_checked`) return `false` without signed overflow UB.
//   Ownership & Boundaries:
//     - Contiguous slice kernels borrow `std::span<const T>` / `std::span<T>`
//       non-owningly; callers must ensure backing storage outlives the call and
//       for binary kernels (`dot_*`, `prefix_sum_*`) pass equal-sized spans.
//     - `min_*`/`max_*`/`argmin_*`/`argmax_*` throw `std::invalid_argument` on
//       empty spans; callers translate this to Python `ValueError`.
//   Concurrency & Complexity:
//     - All free functions are stateless and re-entrant (`O(n)` reductions,
//       `O(n log n)` sort, `O(log n)` lower_bound, `O(1)` bit intrinsics).
//     - `FastRng` (`xoshiro256**` + SplitMix64 seeding) is deterministic across
//       all platforms/compilers and single-threaded per instance.
//   Why Not:
//     - Why not pass `std::span` across `csrc/std_capi.hpp`? `PyCapsule` spans
//       DLL/.so boundaries across compilers/ABIs, so the capsule stays pure C
//       (`T**`, `Py_ssize_t*`) while internal C++20 callers construct `std::span`.
//     - Why not `<ranges>`? Sticking to `<bit>`, `<span>`, and `<algorithm>`
//       protects `manylinux` GCC 10+ and macOS deployment targets and preserves
//       clean compiler diagnostics.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace sp::std_k {

// ------------------------------------------------------------------ Portable Bit Intrinsics (C++20 <bit>)

[[nodiscard]] constexpr std::int64_t popcount_u64(std::uint64_t x) noexcept {
    return static_cast<std::int64_t>(std::popcount(x));
}

[[nodiscard]] constexpr std::int64_t clz_u64(std::uint64_t x) noexcept {
    return static_cast<std::int64_t>(std::countl_zero(x));
}

[[nodiscard]] constexpr std::int64_t ctz_u64(std::uint64_t x) noexcept {
    return static_cast<std::int64_t>(std::countr_zero(x));
}

[[nodiscard]] constexpr std::uint64_t rotl64(std::uint64_t x, std::int64_t shift) noexcept {
    return std::rotl(x, static_cast<int>(static_cast<unsigned>(shift) & 63U));
}

[[nodiscard]] constexpr std::uint64_t rotr64(std::uint64_t x, std::int64_t shift) noexcept {
    return std::rotr(x, static_cast<int>(static_cast<unsigned>(shift) & 63U));
}

// ------------------------------------------------------------------ 64-Bit Number Theory

inline std::uint64_t mulmod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t mod) noexcept {
    if (mod == 0ULL) {
        return 0ULL;
    }
    a %= mod;
    b %= mod;
#if defined(__SIZEOF_INT128__)
    return static_cast<std::uint64_t>((static_cast<unsigned __int128>(a) * b) % mod);
#elif defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64) && (_MSC_VER >= 1920)
    unsigned __int64 hi = 0;
    const unsigned __int64 lo = _umul128(a, b, &hi);
    unsigned __int64 rem = 0;
    (void)_udiv128(hi, lo, mod, &rem);
    return static_cast<std::uint64_t>(rem);
#else
    std::uint64_t res = 0;
    while (b > 0) {
        if (b & 1ULL) {
            res = (res >= mod - a) ? (res - (mod - a)) : (res + a);
        }
        a = (a >= mod - a) ? (a - (mod - a)) : (a + a);
        b >>= 1;
    }
    return res;
#endif
}

inline std::uint64_t powmod_u64(std::uint64_t base, std::uint64_t exp, std::uint64_t mod) noexcept {
    if (mod == 0ULL || mod == 1ULL) {
        return 0ULL;
    }
    std::uint64_t result = 1ULL;
    base %= mod;
    while (exp > 0ULL) {
        if (exp & 1ULL) {
            result = mulmod_u64(result, base, mod);
        }
        base = mulmod_u64(base, base, mod);
        exp >>= 1;
    }
    return result;
}

inline std::uint64_t gcd_u64(std::uint64_t a, std::uint64_t b) noexcept {
    while (b != 0ULL) {
        const std::uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

inline std::uint64_t abs_to_u64(std::int64_t x) noexcept {
    return x < 0 ? (0ULL - static_cast<std::uint64_t>(x)) : static_cast<std::uint64_t>(x);
}

inline std::uint64_t isqrt_u64(std::uint64_t n) noexcept {
    if (n < 2ULL) {
        return n;
    }
    double approx = std::sqrt(static_cast<double>(n));
    std::uint64_t r = approx >= 4294967295.0
        ? 4294967295ULL
        : static_cast<std::uint64_t>(approx);
    while (r > 0ULL && r > n / r) {
        --r;
    }
    while (r < 4294967295ULL && (r + 1ULL) <= n / (r + 1ULL)) {
        ++r;
    }
    return r;
}

inline bool is_prime_u64(std::uint64_t n) noexcept {
    if (n < 2ULL) {
        return false;
    }
    static constexpr std::uint64_t kSmallPrimes[] = {
        2ULL, 3ULL, 5ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL, 31ULL, 37ULL
    };
    for (std::uint64_t p : kSmallPrimes) {
        if (n == p) {
            return true;
        }
        if (n % p == 0ULL) {
            return false;
        }
    }
    std::uint64_t d = n - 1ULL;
    unsigned s = 0;
    while ((d & 1ULL) == 0ULL) {
        d >>= 1;
        ++s;
    }
    // Deterministic 7-base Miller-Rabin set for all 64-bit unsigned integers (Sinclair 2011).
    static constexpr std::uint64_t kWitnesses[] = {
        2ULL, 325ULL, 9375ULL, 28178ULL, 450775ULL, 9780504ULL, 1795265022ULL
    };
    for (std::uint64_t a : kWitnesses) {
        if (a % n == 0ULL) {
            continue;
        }
        std::uint64_t x = powmod_u64(a, d, n);
        if (x == 1ULL || x == n - 1ULL) {
            continue;
        }
        bool composite = true;
        for (unsigned r = 1; r < s; ++r) {
            x = mulmod_u64(x, x, n);
            if (x == n - 1ULL) {
                composite = false;
                break;
            }
        }
        if (composite) {
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------------ Deterministic FastRng (xoshiro256**)

struct FastRng {
    std::uint64_t s[4]{};

    explicit FastRng(std::uint64_t seed = 0ULL) noexcept { reseed(seed); }

    static std::uint64_t splitmix64(std::uint64_t& state) noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    void reseed(std::uint64_t seed) noexcept {
        std::uint64_t st = seed;
        s[0] = splitmix64(st);
        s[1] = splitmix64(st);
        s[2] = splitmix64(st);
        s[3] = splitmix64(st);
    }

    std::uint64_t next_u64() noexcept {
        const std::uint64_t result = rotl64(s[1] * 5ULL, 7) * 9ULL;
        const std::uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl64(s[3], 45);
        return result;
    }

    double next_f64() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    std::int64_t randint(std::int64_t lo, std::int64_t hi) {
        if (lo > hi) {
            throw std::invalid_argument("FastRng.randint: empty range (lo > hi)");
        }
        const std::uint64_t span = static_cast<std::uint64_t>(hi) - static_cast<std::uint64_t>(lo);
        if (span == std::numeric_limits<std::uint64_t>::max()) {
            return static_cast<std::int64_t>(next_u64());
        }
        const std::uint64_t bound = span + 1ULL;
        const std::uint64_t threshold = (0ULL - bound) % bound;
        std::uint64_t r = 0ULL;
        do {
            r = next_u64();
        } while (r < threshold);
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(lo) + (r % bound));
    }
};

// ------------------------------------------------------------------ Overflow-Checked Scalar Helpers

[[nodiscard]] constexpr bool add_i64_ok(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) [[unlikely]] {
        return false;
    }
    out = a + b;
    return true;
}

[[nodiscard]] constexpr bool mul_i64_ok(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if ((a == -1 && b == kMin) || (b == -1 && a == kMin)) [[unlikely]] {
        return false;
    }
    if (a > 0) {
        if ((b > 0 && a > kMax / b) || (b < 0 && b < kMin / a)) [[unlikely]] {
            return false;
        }
    } else {
        if ((b > 0 && a < kMin / b) || (b < 0 && a < kMax / b)) [[unlikely]] {
            return false;
        }
    }
    out = a * b;
    return true;
}

// ------------------------------------------------------------------ Contiguous Numeric Slice Kernels (C++20 std::span)

[[nodiscard]] inline bool sum_i64_checked(std::span<const std::int64_t> data, std::int64_t& out) noexcept {
    std::int64_t acc = 0;
    for (const std::int64_t x : data) {
        if (!add_i64_ok(acc, x, acc)) [[unlikely]] {
            return false;
        }
    }
    out = acc;
    return true;
}

[[nodiscard]] inline double sum_f64(std::span<const double> data) noexcept {
    double acc = 0.0;
    for (const double x : data) {
        acc += x;
    }
    return acc;
}

[[nodiscard]] inline bool dot_i64_checked(
    std::span<const std::int64_t> a,
    std::span<const std::int64_t> b,
    std::int64_t& out
) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::int64_t prod = 0;
        if (!mul_i64_ok(a[i], b[i], prod) || !add_i64_ok(acc, prod, acc)) [[unlikely]] {
            return false;
        }
    }
    out = acc;
    return true;
}

[[nodiscard]] inline double dot_f64(
    std::span<const double> a,
    std::span<const double> b
) noexcept {
    const std::size_t n = std::min(a.size(), b.size());
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

[[nodiscard]] inline std::int64_t argmin_i64(std::span<const std::int64_t> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("argmin() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    std::int64_t best_val = data[0];
    for (std::size_t i = 1; i < data.size(); ++i) {
        if (data[i] < best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

[[nodiscard]] inline std::int64_t argmax_i64(std::span<const std::int64_t> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("argmax() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    std::int64_t best_val = data[0];
    for (std::size_t i = 1; i < data.size(); ++i) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

[[nodiscard]] inline std::int64_t min_i64(std::span<const std::int64_t> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("min() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmin_i64(data))];
}

[[nodiscard]] inline std::int64_t max_i64(std::span<const std::int64_t> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("max() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmax_i64(data))];
}

[[nodiscard]] inline std::int64_t argmin_f64(std::span<const double> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("argmin() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    double best_val = data[0];
    for (std::size_t i = 1; i < data.size(); ++i) {
        if (data[i] < best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

[[nodiscard]] inline std::int64_t argmax_f64(std::span<const double> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("argmax() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    double best_val = data[0];
    for (std::size_t i = 1; i < data.size(); ++i) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

[[nodiscard]] inline double min_f64(std::span<const double> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("min() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmin_f64(data))];
}

[[nodiscard]] inline double max_f64(std::span<const double> data) {
    if (data.empty()) [[unlikely]] {
        throw std::invalid_argument("max() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmax_f64(data))];
}

inline void sort_i64(std::span<std::int64_t> data) noexcept {
    if (data.size() > 1) {
        std::sort(data.begin(), data.end());
    }
}

inline void sort_f64(std::span<double> data) noexcept {
    if (data.size() <= 1) {
        return;
    }
    // Partition NaNs to the tail first so std::sort receives a strict weak ordering (zero UB).
    auto non_nan_end = std::stable_partition(
        data.begin(),
        data.end(),
        [](double x) noexcept { return !std::isnan(x); }
    );
    std::sort(data.begin(), non_nan_end);
}

[[nodiscard]] inline std::int64_t lower_bound_i64(
    std::span<const std::int64_t> data,
    std::int64_t target
) noexcept {
    const auto it = std::lower_bound(data.begin(), data.end(), target);
    return static_cast<std::int64_t>(it - data.begin());
}

// Binary search consistent with `sort_f64` total order: all non-NaN floats ordered normally,
// followed by NaN values at the tail (`!isnan(a) && isnan(b)` implies `a < b`).
[[nodiscard]] inline std::int64_t lower_bound_f64(
    std::span<const double> data,
    double target
) noexcept {
    const bool target_nan = std::isnan(target);
    std::size_t lo = 0;
    std::size_t hi = data.size();
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1);
        const double v = data[mid];
        const bool less = target_nan ? !std::isnan(v) : (!std::isnan(v) && v < target);
        if (less) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return static_cast<std::int64_t>(lo);
}

// Precondition: `out` must either equal `in` (in-place) or be non-overlapping with `in`
// (partial forward overlap `in.data() < out.data() < in.data() + n` is disallowed).
[[nodiscard]] inline bool prefix_sum_i64_checked(
    std::span<const std::int64_t> in,
    std::span<std::int64_t> out
) noexcept {
    const std::size_t n = std::min(in.size(), out.size());
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!add_i64_ok(acc, in[i], acc)) [[unlikely]] {
            return false;
        }
        out[i] = acc;
    }
    return true;
}

inline void prefix_sum_f64(
    std::span<const double> in,
    std::span<double> out
) noexcept {
    const std::size_t n = std::min(in.size(), out.size());
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += in[i];
        out[i] = acc;
    }
}

inline void fill_i64(std::span<std::int64_t> data, std::int64_t val) noexcept {
    std::fill(data.begin(), data.end(), val);
}

inline void fill_f64(std::span<double> data, double val) noexcept {
    std::fill(data.begin(), data.end(), val);
}

inline void fill_u8(std::span<std::uint8_t> data, std::uint8_t val) noexcept {
    if (!data.empty()) {
        std::memset(data.data(), static_cast<int>(val), data.size());
    }
}

// ------------------------------------------------------------------ SpaceLang .sp Whitespace Lexer Kernel

// Scan a valid ASCII `.sp` byte stream into token values (one per LF/CRLF-terminated line,
// plus a final token when non-empty input does not end with `\n`). Returns `false` on any
// stray `\r` or non-whitespace byte so callers can emit exact line/offset LexError diagnostics.
[[nodiscard]] inline bool lex_sp_ascii(
    std::span<const std::uint8_t> data,
    std::vector<std::int64_t>& out_values
) {
    out_values.clear();
    const std::size_t n = data.size();
    if (n == 0) {
        return true;
    }
    out_values.reserve(std::max<std::size_t>(16u, n / 24u));
    std::int64_t current = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t c = data[i];
        if (c == static_cast<std::uint8_t>(' ')) [[likely]] {
            ++current;
        } else if (c == static_cast<std::uint8_t>('\n')) {
            out_values.push_back(current);
            current = 0;
        } else if (c == static_cast<std::uint8_t>('\r')) {
            if (i + 1 < n && data[i + 1] == static_cast<std::uint8_t>('\n')) {
                ++i;
                out_values.push_back(current);
                current = 0;
            } else {
                out_values.clear();
                return false;
            }
        } else {
            out_values.clear();
            return false;
        }
    }
    if (data.back() != static_cast<std::uint8_t>('\n')) {
        out_values.push_back(current);
    }
    return true;
}

}  // namespace sp::std_k
