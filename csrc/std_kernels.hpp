#pragma once

// Single-source header-only C++17 kernels shared across:
//   1. spacelang._spacelang_std (CPython extension)
//   2. @spacelang.jit / pyext AOT extensions
//   3. standalone AOT executables
//   4. tests/cpp/ GoogleTest suite
//
// Zero Python.h dependency. Portable across GCC, Clang, and MSVC (x64/ARM64/x86).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace sp::std_k {

// ------------------------------------------------------------------ Portable Bit Intrinsics

inline std::int64_t popcount_u64(std::uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::int64_t>(__builtin_popcountll(x));
#else
    // Portable SWAR popcount (no CPUID / POPCNT ISA flag required on MSVC).
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<std::int64_t>((x * 0x0101010101010101ULL) >> 56);
#endif
}

inline std::int64_t clz_u64(std::uint64_t x) noexcept {
    if (x == 0) {
        return 64;
    }
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::int64_t>(__builtin_clzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanReverse64(&idx, x);
    return 63 - static_cast<std::int64_t>(idx);
#else
    std::int64_t n = 0;
    if ((x & 0xFFFFFFFF00000000ULL) == 0) { n += 32; x <<= 32; }
    if ((x & 0xFFFF000000000000ULL) == 0) { n += 16; x <<= 16; }
    if ((x & 0xFF00000000000000ULL) == 0) { n += 8;  x <<= 8;  }
    if ((x & 0xF000000000000000ULL) == 0) { n += 4;  x <<= 4;  }
    if ((x & 0xC000000000000000ULL) == 0) { n += 2;  x <<= 2;  }
    if ((x & 0x8000000000000000ULL) == 0) { n += 1; }
    return n;
#endif
}

inline std::int64_t ctz_u64(std::uint64_t x) noexcept {
    if (x == 0) {
        return 64;
    }
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<std::int64_t>(__builtin_ctzll(x));
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<std::int64_t>(idx);
#else
    std::int64_t n = 0;
    if ((x & 0x00000000FFFFFFFFULL) == 0) { n += 32; x >>= 32; }
    if ((x & 0x000000000000FFFFULL) == 0) { n += 16; x >>= 16; }
    if ((x & 0x00000000000000FFULL) == 0) { n += 8;  x >>= 8;  }
    if ((x & 0x000000000000000FULL) == 0) { n += 4;  x >>= 4;  }
    if ((x & 0x0000000000000003ULL) == 0) { n += 2;  x >>= 2;  }
    if ((x & 0x0000000000000001ULL) == 0) { n += 1; }
    return n;
#endif
}

inline std::uint64_t rotl64(std::uint64_t x, std::int64_t shift) noexcept {
    const unsigned s = static_cast<unsigned>(shift) & 63U;
    return s == 0U ? x : ((x << s) | (x >> (64U - s)));
}

inline std::uint64_t rotr64(std::uint64_t x, std::int64_t shift) noexcept {
    const unsigned s = static_cast<unsigned>(shift) & 63U;
    return s == 0U ? x : ((x >> s) | (x << (64U - s)));
}

// ------------------------------------------------------------------ 64-Bit Number Theory

inline std::uint64_t mulmod_u64(std::uint64_t a, std::uint64_t b, std::uint64_t mod) noexcept {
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
    if (mod == 1ULL) {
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

inline bool add_i64_ok(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool mul_i64_ok(std::int64_t a, std::int64_t b, std::int64_t& out) noexcept {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if ((a == -1 && b == kMin) || (b == -1 && a == kMin)) {
        return false;
    }
    if (a > 0) {
        if ((b > 0 && a > kMax / b) || (b < 0 && b < kMin / a)) {
            return false;
        }
    } else {
        if ((b > 0 && a < kMin / b) || (b < 0 && a < kMax / b)) {
            return false;
        }
    }
    out = a * b;
    return true;
}

// ------------------------------------------------------------------ Contiguous Numeric Slice Kernels

inline bool sum_i64_checked(const std::int64_t* data, std::size_t n, std::int64_t& out) noexcept {
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!add_i64_ok(acc, data[i], acc)) {
            return false;
        }
    }
    out = acc;
    return true;
}

inline double sum_f64(const double* data, std::size_t n) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += data[i];
    }
    return acc;
}

inline bool dot_i64_checked(
    const std::int64_t* a,
    const std::int64_t* b,
    std::size_t n,
    std::int64_t& out
) noexcept {
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        std::int64_t prod = 0;
        if (!mul_i64_ok(a[i], b[i], prod) || !add_i64_ok(acc, prod, acc)) {
            return false;
        }
    }
    out = acc;
    return true;
}

inline double dot_f64(const double* a, const double* b, std::size_t n) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline std::int64_t argmin_i64(const std::int64_t* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("argmin() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    std::int64_t best_val = data[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (data[i] < best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

inline std::int64_t argmax_i64(const std::int64_t* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("argmax() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    std::int64_t best_val = data[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

inline std::int64_t min_i64(const std::int64_t* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("min() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmin_i64(data, n))];
}

inline std::int64_t max_i64(const std::int64_t* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("max() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmax_i64(data, n))];
}

inline std::int64_t argmin_f64(const double* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("argmin() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    double best_val = data[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (data[i] < best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

inline std::int64_t argmax_f64(const double* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("argmax() arg is an empty sequence");
    }
    std::size_t best_idx = 0;
    double best_val = data[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (data[i] > best_val) {
            best_val = data[i];
            best_idx = i;
        }
    }
    return static_cast<std::int64_t>(best_idx);
}

inline double min_f64(const double* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("min() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmin_f64(data, n))];
}

inline double max_f64(const double* data, std::size_t n) {
    if (n == 0) {
        throw std::invalid_argument("max() arg is an empty sequence");
    }
    return data[static_cast<std::size_t>(argmax_f64(data, n))];
}

inline void sort_i64(std::int64_t* data, std::size_t n) noexcept {
    if (n > 1) {
        std::sort(data, data + n);
    }
}

inline void sort_f64(double* data, std::size_t n) noexcept {
    if (n <= 1) {
        return;
    }
    // Partition NaNs to the tail first so std::sort receives a strict weak ordering (zero UB).
    double* non_nan_end = std::stable_partition(
        data,
        data + n,
        [](double x) noexcept { return !std::isnan(x); }
    );
    std::sort(data, non_nan_end);
}

inline std::int64_t lower_bound_i64(
    const std::int64_t* data,
    std::size_t n,
    std::int64_t target
) noexcept {
    const std::int64_t* it = std::lower_bound(data, data + n, target);
    return static_cast<std::int64_t>(it - data);
}

inline std::int64_t lower_bound_f64(
    const double* data,
    std::size_t n,
    double target
) noexcept {
    std::size_t lo = 0;
    std::size_t hi = n;
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1);
        if (data[mid] < target) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return static_cast<std::int64_t>(lo);
}

inline bool prefix_sum_i64_checked(
    const std::int64_t* in,
    std::int64_t* out,
    std::size_t n
) noexcept {
    std::int64_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!add_i64_ok(acc, in[i], acc)) {
            return false;
        }
        out[i] = acc;
    }
    return true;
}

inline void prefix_sum_f64(const double* in, double* out, std::size_t n) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        acc += in[i];
        out[i] = acc;
    }
}

inline void fill_i64(std::int64_t* data, std::size_t n, std::int64_t val) noexcept {
    std::fill_n(data, n, val);
}

inline void fill_f64(double* data, std::size_t n, double val) noexcept {
    std::fill_n(data, n, val);
}

inline void fill_u8(std::uint8_t* data, std::size_t n, std::uint8_t val) noexcept {
    if (n > 0) {
        std::memset(data, static_cast<int>(val), n);
    }
}

}  // namespace sp::std_k
