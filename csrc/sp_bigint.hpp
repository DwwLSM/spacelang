#pragma once

// =============================================================================
// Core Module: csrc/sp_bigint.hpp  (Portable C++20 Arbitrary-Precision BigInt)
//
// Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
//   State Invariants:
//     - Sign-magnitude representation: `bool neg` + little-endian base-2^32
//       `std::vector<std::uint32_t> limbs`.
//     - Normalization invariant: `limbs.empty()` iff value == 0; zero ALWAYS
//       has `neg == false`; non-zero values ALWAYS have `limbs.back() != 0`.
//     - Canonical `sp::Value` contract (enforced by caller): `Tag::BigInt`
//       ONLY stores values strictly outside `[INT64_MIN, INT64_MAX]`. Values
//       that fit in `int64_t` demote immediately back to inline `Tag::Int`.
//     - Numeric hash contract: `hash_int64`, `hash_bigint`, and `hash_double`
//       all reduce modulo the Mersenne prime `P = (1ULL << 61) - 1`, so
//       `a == b => hash(a) == hash(b)` holds across `bool`, `int64`, `BigInt`,
//       and exact integer-valued `double` (matching CPython `_PyHASH_MODULUS`).
//   Ownership & Boundaries:
//     - Self-contained header with zero CPython or non-STL dependencies.
//     - `max_int_bits()` and `max_str_digits()` are thread-local ceilings
//       (0 = unlimited for native CLI; browser Wasm sets bounded ceilings via
//       `BigIntLimitsGuard`) preventing OOM or quadratic conversion stalls.
//   Concurrency & Complexity:
//     - Strictly single-threaded; no global mutable state beyond thread-local
//       resource ceilings.
//     - Multiplication switches from schoolbook O(n^2) to Karatsuba above 48
//       limbs; division uses Knuth Algorithm D (base-2^32); decimal formatting
//       uses divide-and-conquer above 32 limbs to prevent O(n^2) stalls.
//   Why Not:
//     - Why not GMP / Boost.Multiprecision? Both break zero-dependency single-
//       header C++20 AOT compilation and bloat WebAssembly builds.
//     - Why not `__int128`? MSVC lacks native `__int128`; base-2^32 limbs with
//       `uint64_t` intermediates compile cleanly with zero `#ifdef` divergence
//       across GCC, Clang, MSVC, and Emscripten wasm32.
// =============================================================================

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sp {

enum class ErrorKind : std::uint8_t {
    RuntimeError,
    ZeroDivisionError,
    ValueError,
    TypeError,
    IndexError,
    KeyError,
    OverflowError,
    BufferError,
    NameError,
    AttributeError,
    StopIteration,
    MemoryError,
    RecursionError,
};

inline constexpr const char* error_kind_name(ErrorKind kind) noexcept {
    switch (kind) {
        case ErrorKind::RuntimeError:      return "RuntimeError";
        case ErrorKind::ZeroDivisionError: return "ZeroDivisionError";
        case ErrorKind::ValueError:        return "ValueError";
        case ErrorKind::TypeError:         return "TypeError";
        case ErrorKind::IndexError:        return "IndexError";
        case ErrorKind::KeyError:          return "KeyError";
        case ErrorKind::OverflowError:     return "OverflowError";
        case ErrorKind::BufferError:       return "BufferError";
        case ErrorKind::NameError:         return "NameError";
        case ErrorKind::AttributeError:    return "AttributeError";
        case ErrorKind::StopIteration:     return "StopIteration";
        case ErrorKind::MemoryError:       return "MemoryError";
        case ErrorKind::RecursionError:    return "RecursionError";
    }
    return "RuntimeError";
}

struct Error : std::runtime_error {
    ErrorKind kind = ErrorKind::RuntimeError;

    explicit Error(const std::string& msg)
        : std::runtime_error(msg), kind(ErrorKind::RuntimeError) {}

    Error(ErrorKind k, const std::string& msg)
        : std::runtime_error(msg), kind(k) {}

    const char* kind_name() const noexcept { return error_kind_name(kind); }
};

struct ExitSignal {
    int code = 0;
};

[[noreturn]] inline void throw_error(const std::string& msg) {
    throw Error(ErrorKind::RuntimeError, msg);
}

[[noreturn]] inline void throw_error(ErrorKind kind, const std::string& msg) {
    throw Error(kind, msg);
}

// ------------------------------------------------------------------ Thread-local resource ceilings

inline std::size_t& max_int_bits() noexcept {
    static thread_local std::size_t limit = 0;  // 0 == unlimited (CLI default)
    return limit;
}

inline std::size_t& max_str_digits() noexcept {
    static thread_local std::size_t limit = 0;  // 0 == unlimited (CLI default)
    return limit;
}

struct BigIntLimitsGuard {
    std::size_t prev_bits;
    std::size_t prev_digits;

    BigIntLimitsGuard(std::size_t bits_limit, std::size_t digits_limit) noexcept
        : prev_bits(max_int_bits()), prev_digits(max_str_digits()) {
        max_int_bits() = bits_limit;
        max_str_digits() = digits_limit;
    }

    ~BigIntLimitsGuard() noexcept {
        max_int_bits() = prev_bits;
        max_str_digits() = prev_digits;
    }

    BigIntLimitsGuard(const BigIntLimitsGuard&) = delete;
    BigIntLimitsGuard& operator=(const BigIntLimitsGuard&) = delete;
};

inline void check_int_bit_limit(std::size_t bits) {
    const std::size_t limit = max_int_bits();
    if (limit > 0 && bits > limit) {
        throw Error(ErrorKind::OverflowError, "integer exceeds maximum bit length");
    }
    // Hard safety cap (~64 MiB integer) to prevent silent std::bad_alloc freezes even when unlimited.
    constexpr std::size_t kHardMaxBits = 536870912ULL;  // 2^29 bits (~64 MiB)
    if (bits > kHardMaxBits) {
        throw Error(ErrorKind::MemoryError, "integer exceeds hard memory limit");
    }
}

inline void check_str_digits_limit(std::size_t digits) {
    const std::size_t limit = max_str_digits();
    if (limit > 0 && digits > limit) {
        throw Error(
            ErrorKind::ValueError,
            "Exceeds the limit (" + std::to_string(limit) + " digits) for integer string conversion"
        );
    }
}

// ------------------------------------------------------------------ Unified CPython-exact numeric hash (P = 2^61 - 1)

inline constexpr std::uint64_t kHashModulus = (std::uint64_t{1} << 61) - 1;
inline constexpr std::int64_t kHashInf = 314159;

inline std::uint64_t hash_rotl61(std::uint64_t x, std::uint32_t k) noexcept {
    k %= 61u;
    if (k == 0u) return x;
    return ((x << k) & kHashModulus) | (x >> (61u - k));
}

inline std::uint64_t hash_reduce_u64(std::uint64_t v) noexcept {
    std::uint64_t h = (v >> 61) + (v & kHashModulus);
    if (h >= kHashModulus) h -= kHashModulus;
    return h;
}

inline std::int64_t hash_finalize_signed(std::uint64_t mag_mod, bool neg) noexcept {
    if (mag_mod == 0) return 0;
    const std::int64_t signed_h = neg ? -static_cast<std::int64_t>(mag_mod)
                                      : static_cast<std::int64_t>(mag_mod);
    return signed_h == -1 ? -2 : signed_h;
}

inline std::int64_t hash_int64(std::int64_t v) noexcept {
    if (v == 0) return 0;
    const bool neg = v < 0;
    const std::uint64_t mag = neg ? (std::uint64_t{0} - static_cast<std::uint64_t>(v))
                                  : static_cast<std::uint64_t>(v);
    return hash_finalize_signed(hash_reduce_u64(mag), neg);
}

inline std::int64_t hash_double(double v) noexcept {
    if (std::isnan(v)) return 0;
    if (std::isinf(v)) return std::signbit(v) ? -kHashInf : kHashInf;
    if (v == 0.0) return 0;  // +0.0 and -0.0 hash identically to 0.
    const bool neg = v < 0.0;
    int exp = 0;
    const double frac = std::frexp(std::fabs(v), &exp);  // 0.5 <= frac < 1.0
    const std::uint64_t mant = static_cast<std::uint64_t>(std::ldexp(frac, 53));  // 53-bit exact integer < P
    const int shift = exp - 53;
    std::uint32_t rot = 0;
    if (shift >= 0) {
        rot = static_cast<std::uint32_t>(shift % 61);
    } else {
        const std::uint32_t rem = static_cast<std::uint32_t>((-shift) % 61);
        rot = rem == 0u ? 0u : (61u - rem);
    }
    const std::uint64_t h = hash_rotl61(mant, rot);
    return hash_finalize_signed(h, neg);
}

// ------------------------------------------------------------------ BigInt class

class BigInt {
public:
    bool neg = false;
    std::vector<std::uint32_t> limbs;

    BigInt() = default;

    static BigInt from_u64(std::uint64_t v) {
        BigInt out;
        if (v != 0) {
            out.limbs.push_back(static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
            const std::uint32_t hi = static_cast<std::uint32_t>(v >> 32);
            if (hi != 0) out.limbs.push_back(hi);
        }
        return out;
    }

    static BigInt from_i64(std::int64_t v) {
        if (v >= 0) return from_u64(static_cast<std::uint64_t>(v));
        const std::uint64_t mag = std::uint64_t{0} - static_cast<std::uint64_t>(v);
        BigInt out = from_u64(mag);
        out.neg = true;
        return out;
    }

    void normalize() noexcept {
        while (!limbs.empty() && limbs.back() == 0u) {
            limbs.pop_back();
        }
        if (limbs.empty()) {
            neg = false;
        }
    }

    bool is_zero() const noexcept { return limbs.empty(); }
    bool is_negative() const noexcept { return neg && !limbs.empty(); }
    bool is_odd() const noexcept { return !limbs.empty() && ((limbs[0] & 1u) != 0u); }

    int sign() const noexcept {
        if (limbs.empty()) return 0;
        return neg ? -1 : 1;
    }

    std::size_t bit_length() const noexcept {
        if (limbs.empty()) return 0;
        return (limbs.size() - 1) * 32u + static_cast<std::size_t>(32 - std::countl_zero(limbs.back()));
    }

    bool try_to_i64(std::int64_t& out) const noexcept {
        if (limbs.empty()) {
            out = 0;
            return true;
        }
        if (limbs.size() > 2) return false;
        std::uint64_t mag = limbs[0];
        if (limbs.size() == 2) {
            mag |= static_cast<std::uint64_t>(limbs[1]) << 32;
        }
        if (!neg) {
            if (mag > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
                return false;
            }
            out = static_cast<std::int64_t>(mag);
            return true;
        }
        constexpr std::uint64_t kMinMag = std::uint64_t{1} << 63;
        if (mag > kMinMag) return false;
        if (mag == kMinMag) {
            out = std::numeric_limits<std::int64_t>::min();
            return true;
        }
        out = -static_cast<std::int64_t>(mag);
        return true;
    }

    bool fits_i64() const noexcept {
        std::int64_t tmp = 0;
        return try_to_i64(tmp);
    }

    bool try_to_u64(std::uint64_t& out) const noexcept {
        if (neg) return false;
        if (limbs.empty()) {
            out = 0;
            return true;
        }
        if (limbs.size() > 2) return false;
        out = limbs[0];
        if (limbs.size() == 2) {
            out |= static_cast<std::uint64_t>(limbs[1]) << 32;
        }
        return true;
    }

    BigInt abs() const {
        BigInt out = *this;
        out.neg = false;
        return out;
    }

    BigInt negated() const {
        BigInt out = *this;
        if (!out.limbs.empty()) out.neg = !out.neg;
        return out;
    }

    // ------------------------------------------------------------------ Magnitude primitives

    static int cmp_mag(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) noexcept {
        if (a.size() != b.size()) return a.size() < b.size() ? -1 : 1;
        for (std::size_t i = a.size(); i > 0; --i) {
            if (a[i - 1] != b[i - 1]) return a[i - 1] < b[i - 1] ? -1 : 1;
        }
        return 0;
    }

    static std::vector<std::uint32_t> add_mag(
        const std::vector<std::uint32_t>& a,
        const std::vector<std::uint32_t>& b
    ) {
        const std::size_t n = std::max(a.size(), b.size());
        std::vector<std::uint32_t> out(n, 0u);
        std::uint64_t carry = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t av = i < a.size() ? a[i] : 0ULL;
            const std::uint64_t bv = i < b.size() ? b[i] : 0ULL;
            const std::uint64_t sum = av + bv + carry;
            out[i] = static_cast<std::uint32_t>(sum & 0xFFFFFFFFULL);
            carry = sum >> 32;
        }
        if (carry != 0) out.push_back(static_cast<std::uint32_t>(carry));
        return out;
    }

    // Precondition: cmp_mag(a, b) >= 0.
    static std::vector<std::uint32_t> sub_mag(
        const std::vector<std::uint32_t>& a,
        const std::vector<std::uint32_t>& b
    ) {
        std::vector<std::uint32_t> out(a.size(), 0u);
        std::int64_t borrow = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const std::int64_t av = static_cast<std::int64_t>(a[i]);
            const std::int64_t bv = i < b.size() ? static_cast<std::int64_t>(b[i]) : 0LL;
            std::int64_t diff = av - bv - borrow;
            if (diff < 0) {
                diff += (std::int64_t{1} << 32);
                borrow = 1;
            } else {
                borrow = 0;
            }
            out[i] = static_cast<std::uint32_t>(diff);
        }
        while (!out.empty() && out.back() == 0u) out.pop_back();
        return out;
    }

    static void trim_vec(std::vector<std::uint32_t>& v) noexcept {
        while (!v.empty() && v.back() == 0u) v.pop_back();
    }

    static std::vector<std::uint32_t> mul_schoolbook(
        const std::vector<std::uint32_t>& a,
        const std::vector<std::uint32_t>& b
    ) {
        if (a.empty() || b.empty()) return {};
        std::vector<std::uint32_t> out(a.size() + b.size(), 0u);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const std::uint64_t av = a[i];
            if (av == 0) continue;
            std::uint64_t carry = 0;
            for (std::size_t j = 0; j < b.size(); ++j) {
                const std::uint64_t prod = av * static_cast<std::uint64_t>(b[j]) + out[i + j] + carry;
                out[i + j] = static_cast<std::uint32_t>(prod & 0xFFFFFFFFULL);
                carry = prod >> 32;
            }
            std::size_t k = i + b.size();
            while (carry != 0) {
                const std::uint64_t sum = static_cast<std::uint64_t>(out[k]) + carry;
                out[k] = static_cast<std::uint32_t>(sum & 0xFFFFFFFFULL);
                carry = sum >> 32;
                ++k;
            }
        }
        trim_vec(out);
        return out;
    }

    static std::vector<std::uint32_t> mul_mag(
        const std::vector<std::uint32_t>& a,
        const std::vector<std::uint32_t>& b
    ) {
        constexpr std::size_t kKaratsubaThreshold = 48;
        if (a.size() < kKaratsubaThreshold || b.size() < kKaratsubaThreshold) {
            return mul_schoolbook(a, b);
        }
        const std::size_t m = std::max(a.size(), b.size()) / 2;
        auto slice = [](const std::vector<std::uint32_t>& v, std::size_t lo, std::size_t hi) {
            if (lo >= v.size()) return std::vector<std::uint32_t>{};
            const std::size_t end = std::min(hi, v.size());
            std::vector<std::uint32_t> r(v.begin() + static_cast<std::ptrdiff_t>(lo),
                                         v.begin() + static_cast<std::ptrdiff_t>(end));
            trim_vec(r);
            return r;
        };
        const auto a0 = slice(a, 0, m);
        const auto a1 = slice(a, m, a.size());
        const auto b0 = slice(b, 0, m);
        const auto b1 = slice(b, m, b.size());

        const auto z0 = mul_mag(a0, b0);
        const auto z2 = mul_mag(a1, b1);
        const auto a01 = add_mag(a0, a1);
        const auto b01 = add_mag(b0, b1);
        auto z1 = mul_mag(a01, b01);
        z1 = sub_mag(z1, z0);
        z1 = sub_mag(z1, z2);

        const std::size_t out_len = std::max({z0.size(), z1.size() + m, z2.size() + 2 * m});
        std::vector<std::uint32_t> out(out_len + 1, 0u);
        auto add_shifted = [&](const std::vector<std::uint32_t>& src, std::size_t shift) {
            std::uint64_t carry = 0;
            for (std::size_t i = 0; i < src.size() || carry != 0; ++i) {
                const std::size_t idx = i + shift;
                if (idx >= out.size()) out.push_back(0u);
                const std::uint64_t sv = i < src.size() ? src[i] : 0ULL;
                const std::uint64_t sum = static_cast<std::uint64_t>(out[idx]) + sv + carry;
                out[idx] = static_cast<std::uint32_t>(sum & 0xFFFFFFFFULL);
                carry = sum >> 32;
            }
        };
        add_shifted(z0, 0);
        add_shifted(z1, m);
        add_shifted(z2, 2 * m);
        trim_vec(out);
        return out;
    }

    static std::uint32_t divmod_u32_inplace(std::vector<std::uint32_t>& a, std::uint32_t d) {
        if (d == 0u) throw Error(ErrorKind::ZeroDivisionError, "integer division or modulo by zero");
        std::uint64_t rem = 0;
        for (std::size_t i = a.size(); i > 0; --i) {
            const std::uint64_t cur = (rem << 32) | a[i - 1];
            a[i - 1] = static_cast<std::uint32_t>(cur / d);
            rem = cur % d;
        }
        trim_vec(a);
        return static_cast<std::uint32_t>(rem);
    }

    // Knuth Algorithm D (base 2^32) for unsigned multi-limb division.
    static std::pair<std::vector<std::uint32_t>, std::vector<std::uint32_t>> divmod_mag(
        const std::vector<std::uint32_t>& a,
        const std::vector<std::uint32_t>& b
    ) {
        if (b.empty()) {
            throw Error(ErrorKind::ZeroDivisionError, "integer division or modulo by zero");
        }
        const int cmp = cmp_mag(a, b);
        if (cmp < 0) return {{}, a};
        if (cmp == 0) return {{1u}, {}};
        if (b.size() == 1) {
            std::vector<std::uint32_t> q = a;
            const std::uint32_t rem = divmod_u32_inplace(q, b[0]);
            std::vector<std::uint32_t> r;
            if (rem != 0u) r.push_back(rem);
            return {std::move(q), std::move(r)};
        }

        const std::size_t n = b.size();
        const std::size_t m = a.size() - n;
        const unsigned shift = static_cast<unsigned>(std::countl_zero(b.back()));

        // Normalize divisor v and dividend u by left-shifting `shift` bits.
        std::vector<std::uint32_t> vn(n, 0u);
        std::vector<std::uint32_t> un(a.size() + 1, 0u);
        if (shift > 0) {
            for (std::size_t i = n - 1; i > 0; --i) {
                vn[i] = (b[i] << shift) | (b[i - 1] >> (32u - shift));
            }
            vn[0] = b[0] << shift;

            un[a.size()] = a.back() >> (32u - shift);
            for (std::size_t i = a.size() - 1; i > 0; --i) {
                un[i] = (a[i] << shift) | (a[i - 1] >> (32u - shift));
            }
            un[0] = a[0] << shift;
        } else {
            vn = b;
            for (std::size_t i = 0; i < a.size(); ++i) un[i] = a[i];
            un[a.size()] = 0u;
        }

        std::vector<std::uint32_t> q(m + 1, 0u);
        constexpr std::uint64_t kBase = std::uint64_t{1} << 32;
        const std::uint64_t vn1 = vn[n - 1];
        const std::uint64_t vn2 = vn[n - 2];

        for (std::size_t j_rev = 0; j_rev <= m; ++j_rev) {
            const std::size_t j = m - j_rev;
            const std::uint64_t top2 = (static_cast<std::uint64_t>(un[j + n]) << 32) | un[j + n - 1];
            std::uint64_t qhat = top2 / vn1;
            std::uint64_t rhat = top2 % vn1;
            while (qhat >= kBase || (qhat * vn2 > (rhat << 32) + un[j + n - 2])) {
                --qhat;
                rhat += vn1;
                if (rhat >= kBase) break;
            }

            // Multiply and subtract qhat * vn from un[j..j+n].
            std::int64_t borrow = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint64_t p = qhat * vn[i];
                const std::int64_t t = static_cast<std::int64_t>(un[j + i])
                                       - static_cast<std::int64_t>(p & 0xFFFFFFFFULL)
                                       - borrow;
                un[j + i] = static_cast<std::uint32_t>(t & 0xFFFFFFFFLL);
                borrow = static_cast<std::int64_t>(p >> 32) - (t >> 32);
            }
            const std::int64_t final_t = static_cast<std::int64_t>(un[j + n]) - borrow;
            un[j + n] = static_cast<std::uint32_t>(final_t & 0xFFFFFFFFLL);

            q[j] = static_cast<std::uint32_t>(qhat);
            if (final_t < 0) {
                // Qhat was 1 too large; add vn back.
                --q[j];
                std::uint64_t carry = 0;
                for (std::size_t i = 0; i < n; ++i) {
                    const std::uint64_t sum = static_cast<std::uint64_t>(un[j + i]) + vn[i] + carry;
                    un[j + i] = static_cast<std::uint32_t>(sum & 0xFFFFFFFFULL);
                    carry = sum >> 32;
                }
                un[j + n] = static_cast<std::uint32_t>(un[j + n] + carry);
            }
        }

        // Unnormalize remainder by right-shifting `shift` bits.
        std::vector<std::uint32_t> r(n, 0u);
        if (shift > 0) {
            for (std::size_t i = 0; i + 1 < n; ++i) {
                r[i] = (un[i] >> shift) | (un[i + 1] << (32u - shift));
            }
            r[n - 1] = un[n - 1] >> shift;
        } else {
            for (std::size_t i = 0; i < n; ++i) r[i] = un[i];
        }
        trim_vec(q);
        trim_vec(r);
        return {std::move(q), std::move(r)};
    }

    // ------------------------------------------------------------------ Comparisons

    static int compare(const BigInt& a, const BigInt& b) noexcept {
        if (a.neg != b.neg) return a.neg ? -1 : 1;
        const int mc = cmp_mag(a.limbs, b.limbs);
        return a.neg ? -mc : mc;
    }

    bool operator==(const BigInt& o) const noexcept { return neg == o.neg && limbs == o.limbs; }
    bool operator!=(const BigInt& o) const noexcept { return !(*this == o); }
    bool operator<(const BigInt& o) const noexcept { return compare(*this, o) < 0; }
    bool operator<=(const BigInt& o) const noexcept { return compare(*this, o) <= 0; }
    bool operator>(const BigInt& o) const noexcept { return compare(*this, o) > 0; }
    bool operator>=(const BigInt& o) const noexcept { return compare(*this, o) >= 0; }

    // ------------------------------------------------------------------ Arithmetic operators

    BigInt operator+(const BigInt& rhs) const {
        if (is_zero()) return rhs;
        if (rhs.is_zero()) return *this;
        BigInt out;
        if (neg == rhs.neg) {
            check_int_bit_limit(std::max(bit_length(), rhs.bit_length()) + 1);
            out.limbs = add_mag(limbs, rhs.limbs);
            out.neg = neg;
        } else {
            const int cmp = cmp_mag(limbs, rhs.limbs);
            if (cmp == 0) return out;
            if (cmp > 0) {
                out.limbs = sub_mag(limbs, rhs.limbs);
                out.neg = neg;
            } else {
                out.limbs = sub_mag(rhs.limbs, limbs);
                out.neg = rhs.neg;
            }
        }
        out.normalize();
        return out;
    }

    BigInt operator-(const BigInt& rhs) const {
        return *this + rhs.negated();
    }

    BigInt operator*(const BigInt& rhs) const {
        if (is_zero() || rhs.is_zero()) return BigInt();
        const std::size_t est_bits = bit_length() + rhs.bit_length();
        check_int_bit_limit(est_bits);
        BigInt out;
        out.limbs = mul_mag(limbs, rhs.limbs);
        out.neg = (neg != rhs.neg);
        out.normalize();
        check_int_bit_limit(out.bit_length());
        return out;
    }

    // Python floor divmod: a == q * b + r, with r having sign of b (or 0).
    static std::pair<BigInt, BigInt> divmod_floor(const BigInt& a, const BigInt& b) {
        if (b.is_zero()) {
            throw Error(ErrorKind::ZeroDivisionError, "integer division or modulo by zero");
        }
        if (a.is_zero()) return {BigInt(), BigInt()};
        auto [q_mag, r_mag] = divmod_mag(a.limbs, b.limbs);
        BigInt q;
        BigInt r;
        const bool diff_sign = (a.neg != b.neg);
        if (diff_sign && !r_mag.empty()) {
            q.limbs = add_mag(q_mag, {1u});
            q.neg = true;
            r.limbs = sub_mag(b.limbs, r_mag);
            r.neg = b.neg;
        } else {
            q.limbs = std::move(q_mag);
            q.neg = diff_sign;
            r.limbs = std::move(r_mag);
            r.neg = a.neg;
        }
        q.normalize();
        r.normalize();
        return {std::move(q), std::move(r)};
    }

    BigInt floordiv(const BigInt& rhs) const { return divmod_floor(*this, rhs).first; }
    BigInt mod(const BigInt& rhs) const { return divmod_floor(*this, rhs).second; }

    // Non-negative exponent integer power.
    static BigInt pow_nonneg(const BigInt& base, const BigInt& exp) {
        if (exp.is_negative()) {
            throw Error(ErrorKind::ValueError, "pow_nonneg requires non-negative exponent");
        }
        if (exp.is_zero()) return from_u64(1);
        if (base.is_zero()) return BigInt();
        if (base.limbs.size() == 1 && base.limbs[0] == 1u) {
            return (base.neg && exp.is_odd()) ? from_i64(-1) : from_u64(1);
        }
        std::uint64_t e = 0;
        if (!exp.try_to_u64(e) || e > (std::uint64_t{1} << 30)) {
            throw Error(ErrorKind::OverflowError, "exponent too large");
        }
        // Lower bound on result bit length: (bit_length(base) - 1) * e + 1.
        const std::size_t base_bits = base.bit_length();
        const std::uint64_t min_bits_per_e = base_bits > 1 ? static_cast<std::uint64_t>(base_bits - 1) : 1ULL;
        if (e > (std::numeric_limits<std::size_t>::max() / min_bits_per_e)) {
            throw Error(ErrorKind::OverflowError, "integer power exceeds maximum bit length");
        }
        check_int_bit_limit(static_cast<std::size_t>(min_bits_per_e * e) + 1);

        BigInt result = from_u64(1);
        BigInt cur = base;
        std::uint64_t rem = e;
        while (rem > 0) {
            if ((rem & 1ULL) != 0ULL) {
                result = result * cur;
            }
            rem >>= 1;
            if (rem > 0) {
                cur = cur * cur;
            }
        }
        return result;
    }

    // ------------------------------------------------------------------ Exact Python Bitwise Operators

    BigInt bit_not() const {
        // In Python's infinite two's complement: ~x == -(x + 1).
        return (*this + from_u64(1)).negated();
    }

    BigInt lshift(const BigInt& shift_bi) const {
        if (shift_bi.is_negative()) {
            throw Error(ErrorKind::ValueError, "negative shift count");
        }
        if (is_zero() || shift_bi.is_zero()) return *this;
        std::uint64_t shift = 0;
        if (!shift_bi.try_to_u64(shift) || shift > (std::uint64_t{1} << 30)) {
            throw Error(ErrorKind::OverflowError, "shift count too large");
        }
        const std::size_t new_bits = bit_length() + static_cast<std::size_t>(shift);
        check_int_bit_limit(new_bits);

        const std::size_t word_shift = static_cast<std::size_t>(shift / 32ULL);
        const unsigned bit_shift = static_cast<unsigned>(shift % 32ULL);
        BigInt out;
        out.neg = neg;
        out.limbs.assign(word_shift + limbs.size() + (bit_shift ? 1u : 0u), 0u);
        if (bit_shift == 0u) {
            for (std::size_t i = 0; i < limbs.size(); ++i) {
                out.limbs[word_shift + i] = limbs[i];
            }
        } else {
            std::uint32_t carry = 0;
            for (std::size_t i = 0; i < limbs.size(); ++i) {
                out.limbs[word_shift + i] = (limbs[i] << bit_shift) | carry;
                carry = limbs[i] >> (32u - bit_shift);
            }
            out.limbs[word_shift + limbs.size()] = carry;
        }
        out.normalize();
        return out;
    }

    BigInt rshift(const BigInt& shift_bi) const {
        if (shift_bi.is_negative()) {
            throw Error(ErrorKind::ValueError, "negative shift count");
        }
        if (is_zero() || shift_bi.is_zero()) return *this;
        std::uint64_t shift = 0;
        if (!shift_bi.try_to_u64(shift)) {
            // Huge shift: >=0 -> 0, <0 -> -1.
            return neg ? from_i64(-1) : BigInt();
        }
        if (neg) {
            // Arithmetic floor shift for negative x: -((|x| - 1) >> shift) - 1.
            BigInt mag_m1 = abs() - from_u64(1);
            BigInt shifted = mag_m1.rshift(shift_bi);
            return (shifted + from_u64(1)).negated();
        }
        if (shift >= bit_length()) return BigInt();
        const std::size_t word_shift = static_cast<std::size_t>(shift / 32ULL);
        const unsigned bit_shift = static_cast<unsigned>(shift % 32ULL);
        const std::size_t new_len = limbs.size() - word_shift;
        BigInt out;
        out.limbs.resize(new_len, 0u);
        if (bit_shift == 0u) {
            for (std::size_t i = 0; i < new_len; ++i) out.limbs[i] = limbs[i + word_shift];
        } else {
            for (std::size_t i = 0; i < new_len; ++i) {
                const std::uint32_t lo = limbs[i + word_shift] >> bit_shift;
                const std::uint32_t hi = (i + word_shift + 1 < limbs.size())
                                             ? (limbs[i + word_shift + 1] << (32u - bit_shift))
                                             : 0u;
                out.limbs[i] = lo | hi;
            }
        }
        out.normalize();
        return out;
    }

    template <typename Op>
    static BigInt bitwise_binary(const BigInt& a, const BigInt& b, Op op) {
        const std::size_t n = std::max(a.limbs.size(), b.limbs.size());
        const std::uint32_t a_ext = a.neg ? 0xFFFFFFFFu : 0u;
        const std::uint32_t b_ext = b.neg ? 0xFFFFFFFFu : 0u;
        const bool res_neg = op(a_ext, b_ext) != 0u;

        std::vector<std::uint32_t> out(n, 0u);
        std::uint64_t a_carry = a.neg ? 1ULL : 0ULL;
        std::uint64_t b_carry = b.neg ? 1ULL : 0ULL;
        for (std::size_t i = 0; i < n; ++i) {
            std::uint32_t al = i < a.limbs.size() ? a.limbs[i] : 0u;
            if (a.neg) {
                const std::uint64_t v = static_cast<std::uint64_t>(~al) + a_carry;
                al = static_cast<std::uint32_t>(v & 0xFFFFFFFFULL);
                a_carry = v >> 32;
            }
            std::uint32_t bl = i < b.limbs.size() ? b.limbs[i] : 0u;
            if (b.neg) {
                const std::uint64_t v = static_cast<std::uint64_t>(~bl) + b_carry;
                bl = static_cast<std::uint32_t>(v & 0xFFFFFFFFULL);
                b_carry = v >> 32;
            }
            out[i] = op(al, bl);
        }

        BigInt res;
        res.neg = res_neg;
        if (res_neg) {
            // Convert negative two's complement result back to sign-magnitude: (~out) + 1.
            std::uint64_t carry = 1ULL;
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint64_t v = static_cast<std::uint64_t>(~out[i]) + carry;
                out[i] = static_cast<std::uint32_t>(v & 0xFFFFFFFFULL);
                carry = v >> 32;
            }
            if (carry != 0ULL) out.push_back(static_cast<std::uint32_t>(carry));
        }
        res.limbs = std::move(out);
        res.normalize();
        return res;
    }

    BigInt operator&(const BigInt& rhs) const {
        return bitwise_binary(*this, rhs, [](std::uint32_t x, std::uint32_t y) { return x & y; });
    }
    BigInt operator|(const BigInt& rhs) const {
        return bitwise_binary(*this, rhs, [](std::uint32_t x, std::uint32_t y) { return x | y; });
    }
    BigInt operator^(const BigInt& rhs) const {
        return bitwise_binary(*this, rhs, [](std::uint32_t x, std::uint32_t y) { return x ^ y; });
    }

    // ------------------------------------------------------------------ Exact double interop & Hash

    double to_double() const {
        if (is_zero()) return 0.0;
        const std::size_t bits = bit_length();
        if (bits > 1024u) {
            throw Error(ErrorKind::OverflowError, "int too large to convert to float");
        }
        // Extract top 54 bits + sticky bit for exact IEEE-754 round-to-nearest-even.
        auto get_bit = [&](std::size_t pos) noexcept -> std::uint64_t {
            const std::size_t w = pos / 32u;
            const unsigned b = static_cast<unsigned>(pos % 32u);
            return (limbs[w] >> b) & 1ULL;
        };
        double val = 0.0;
        if (bits <= 53u) {
            std::uint64_t sig = limbs[0];
            if (limbs.size() >= 2) sig |= static_cast<std::uint64_t>(limbs[1]) << 32;
            val = static_cast<double>(sig);
        } else {
            std::uint64_t top53 = 0;
            for (std::size_t k = 0; k < 53u; ++k) {
                top53 = (top53 << 1) | get_bit(bits - 1u - k);
            }
            const std::size_t guard_pos = bits - 54u;
            const std::uint64_t guard = get_bit(guard_pos);
            bool sticky = false;
            if (guard_pos > 0) {
                const std::size_t full_words = guard_pos / 32u;
                const unsigned rem_bits = static_cast<unsigned>(guard_pos % 32u);
                for (std::size_t w = 0; w < full_words && !sticky; ++w) {
                    if (limbs[w] != 0u) sticky = true;
                }
                if (!sticky && rem_bits > 0u) {
                    const std::uint32_t mask = (std::uint32_t{1} << rem_bits) - 1u;
                    if ((limbs[full_words] & mask) != 0u) sticky = true;
                }
            }
            if (guard != 0ULL && (sticky || ((top53 & 1ULL) != 0ULL))) {
                ++top53;
            }
            val = std::ldexp(static_cast<double>(top53), static_cast<int>(bits - 53u));
        }
        if (!std::isfinite(val)) {
            throw Error(ErrorKind::OverflowError, "int too large to convert to float");
        }
        return neg ? -val : val;
    }

    // Compare *this against finite/infinite double d (precondition: !std::isnan(d)).
    int cmp_double(double d) const noexcept {
        if (std::isinf(d)) return d > 0.0 ? -1 : 1;
        if (d == 0.0) return sign();
        const bool d_neg = d < 0.0;
        if (is_zero()) return d_neg ? 1 : -1;
        if (neg != d_neg) return neg ? -1 : 1;

        int exp = 0;
        const double frac = std::frexp(std::fabs(d), &exp);  // 0.5 <= frac < 1.0
        const std::uint64_t mant = static_cast<std::uint64_t>(std::ldexp(frac, 53));
        const int shift = exp - 53;

        int mag_cmp = 0;
        if (shift >= 0) {
            // |d| is an exact integer = mant << shift.
            const std::size_t d_bits = static_cast<std::size_t>(exp);
            const std::size_t a_bits = bit_length();
            if (a_bits != d_bits) {
                mag_cmp = a_bits < d_bits ? -1 : 1;
            } else {
                // Both have exact bit length `exp` (<= 1024); compare bits MSB->LSB without heap allocation.
                auto d_limb = [&](std::size_t w) noexcept -> std::uint32_t {
                    const std::size_t bit_lo = w * 32u;
                    const std::size_t sh = static_cast<std::size_t>(shift);
                    std::uint32_t out = 0u;
                    for (unsigned b = 0u; b < 32u; ++b) {
                        const std::size_t bp = bit_lo + b;
                        if (bp >= sh && bp - sh < 53u) {
                            if (((mant >> (bp - sh)) & 1ULL) != 0ULL) {
                                out |= (std::uint32_t{1} << b);
                            }
                        }
                    }
                    return out;
                };
                mag_cmp = 0;
                for (std::size_t i = limbs.size(); i > 0; --i) {
                    const std::uint32_t al = limbs[i - 1];
                    const std::uint32_t dl = d_limb(i - 1);
                    if (al != dl) {
                        mag_cmp = al < dl ? -1 : 1;
                        break;
                    }
                }
            }
        } else {
            // |d| < 2^53. Separate integer part and fractional part.
            const int rsh = -shift;
            const std::uint64_t int_part = rsh >= 53 ? 0ULL : (mant >> rsh);
            const bool has_frac = rsh >= 53 ? (mant != 0ULL) : ((mant & ((std::uint64_t{1} << rsh) - 1ULL)) != 0ULL);
            const BigInt d_floor = from_u64(int_part);
            const int fc = cmp_mag(limbs, d_floor.limbs);
            if (fc != 0) {
                mag_cmp = fc;
            } else {
                mag_cmp = has_frac ? -1 : 0;
            }
        }
        return neg ? -mag_cmp : mag_cmp;
    }

    std::int64_t hash_i64() const noexcept {
        if (limbs.empty()) return 0;
        std::uint64_t h = 0;
        for (std::size_t i = limbs.size(); i > 0; --i) {
            // Multiply h by 2^32 mod (2^61 - 1), then add limbs[i - 1].
            h = hash_rotl61(h, 32u) + static_cast<std::uint64_t>(limbs[i - 1]);
            if (h >= kHashModulus) h -= kHashModulus;
        }
        return hash_finalize_signed(h, neg);
    }

    // ------------------------------------------------------------------ Decimal & Radix Formatting / Parsing

    static void format_dec_small(std::vector<std::uint32_t> mag, std::string& out, std::size_t pad_width) {
        constexpr std::uint32_t kChunk = 1000000000u;  // 10^9
        std::vector<std::uint32_t> chunks;
        chunks.reserve(mag.size() + 1);
        while (!mag.empty()) {
            chunks.push_back(divmod_u32_inplace(mag, kChunk));
        }
        std::string tmp;
        if (chunks.empty()) {
            tmp = "0";
        } else {
            tmp = std::to_string(chunks.back());
            for (std::size_t i = chunks.size() - 1; i > 0; --i) {
                std::string part = std::to_string(chunks[i - 1]);
                if (part.size() < 9u) tmp.append(9u - part.size(), '0');
                tmp += part;
            }
        }
        if (pad_width > tmp.size()) {
            out.append(pad_width - tmp.size(), '0');
        }
        out += tmp;
    }

    static const BigInt& dec_pow_at(std::size_t k) {
        static thread_local std::vector<BigInt> tbl = {from_u64(1000000000ULL)};
        while (tbl.size() <= k) {
            // Temporarily bypass bit limit check? No — the caller already checked max_str_digits().
            const BigInt& prev = tbl.back();
            BigInt sq;
            sq.limbs = mul_mag(prev.limbs, prev.limbs);
            sq.normalize();
            tbl.push_back(std::move(sq));
        }
        return tbl[k];
    }

    static void format_dec_dc(
        const std::vector<std::uint32_t>& mag,
        std::string& out,
        std::size_t pad_width
    ) {
        constexpr std::size_t kSmallLimbLimit = 32;
        if (mag.size() <= kSmallLimbLimit) {
            format_dec_small(mag, out, pad_width);
            return;
        }
        // Choose largest k such that (10^9)^(2^k) has roughly half as many limbs as mag.
        std::size_t k = 0;
        while (dec_pow_at(k + 1).limbs.size() * 2 <= mag.size()) {
            ++k;
        }
        const BigInt& split = dec_pow_at(k);
        const std::size_t lo_digits = std::size_t{9} * (std::size_t{1} << k);
        auto [hi, lo] = divmod_mag(mag, split.limbs);
        if (hi.empty()) {
            format_dec_dc(lo, out, pad_width);
            return;
        }
        const std::size_t hi_pad = pad_width > lo_digits ? (pad_width - lo_digits) : 0u;
        format_dec_dc(hi, out, hi_pad);
        format_dec_dc(lo, out, lo_digits);
    }

    std::string to_decimal_str() const {
        if (is_zero()) return "0";
        // Estimate decimal digits BEFORE doing conversion work to guard against stalls.
        const std::size_t bits = bit_length();
        const std::size_t est_digits = static_cast<std::size_t>((static_cast<std::uint64_t>(bits) * 30103ULL) / 100000ULL) + 1u;
        // Allow small slack (+2) on conservative lower bound before exact check.
        const std::size_t limit = max_str_digits();
        if (limit > 0 && est_digits > limit + 2u) {
            check_str_digits_limit(est_digits);
        }
        std::string digits;
        digits.reserve(est_digits + 2u);
        format_dec_dc(limbs, digits, 0u);
        check_str_digits_limit(digits.size());
        if (neg) {
            return "-" + digits;
        }
        return digits;
    }

    std::string to_radix_str(int base, bool upper = false) const {
        if (base != 2 && base != 8 && base != 16) {
            throw Error(ErrorKind::ValueError, "to_radix_str expects base 2, 8, or 16");
        }
        if (is_zero()) return "0";
        const unsigned bits_per_digit = base == 2 ? 1u : (base == 8 ? 3u : 4u);
        const std::uint32_t mask = (std::uint32_t{1} << bits_per_digit) - 1u;
        const char* alphabet = upper ? "0123456789ABCDEF" : "0123456789abcdef";
        const std::size_t total_bits = bit_length();
        const std::size_t num_digits = (total_bits + bits_per_digit - 1u) / bits_per_digit;
        std::string out;
        out.reserve(num_digits + (neg ? 1u : 0u));
        if (neg) out.push_back('-');
        for (std::size_t d = num_digits; d > 0; --d) {
            const std::size_t bit_pos = (d - 1u) * bits_per_digit;
            const std::size_t w = bit_pos / 32u;
            const unsigned b = static_cast<unsigned>(bit_pos % 32u);
            std::uint32_t val = limbs[w] >> b;
            if (b + bits_per_digit > 32u && w + 1u < limbs.size()) {
                val |= limbs[w + 1u] << (32u - b);
            }
            out.push_back(alphabet[val & mask]);
        }
        return out;
    }

    static BigInt from_string(std::string_view raw, int base = 10) {
        if (base != 0 && (base < 2 || base > 36)) {
            throw Error(ErrorKind::ValueError, "int() base must be >= 2 and <= 36, or 0");
        }
        auto is_ws = [](unsigned char c) noexcept {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
        };
        std::size_t lo = 0;
        std::size_t hi = raw.size();
        while (lo < hi && is_ws(static_cast<unsigned char>(raw[lo]))) ++lo;
        while (hi > lo && is_ws(static_cast<unsigned char>(raw[hi - 1]))) --hi;
        if (lo == hi) {
            throw Error(ErrorKind::ValueError, "invalid literal for int()");
        }
        std::string_view s = raw.substr(lo, hi - lo);
        bool is_neg = false;
        if (s[0] == '+' || s[0] == '-') {
            is_neg = (s[0] == '-');
            s.remove_prefix(1);
        }
        if (s.empty()) {
            throw Error(ErrorKind::ValueError, "invalid literal for int()");
        }

        int eff_base = base;
        bool had_prefix = false;
        if (s.size() >= 2 && s[0] == '0') {
            const char p = s[1];
            if ((p == 'x' || p == 'X') && (eff_base == 0 || eff_base == 16)) {
                eff_base = 16;
                s.remove_prefix(2);
                had_prefix = true;
            } else if ((p == 'o' || p == 'O') && (eff_base == 0 || eff_base == 8)) {
                eff_base = 8;
                s.remove_prefix(2);
                had_prefix = true;
            } else if ((p == 'b' || p == 'B') && (eff_base == 0 || eff_base == 2)) {
                eff_base = 2;
                s.remove_prefix(2);
                had_prefix = true;
            }
        }
        if (eff_base == 0) {
            eff_base = 10;
            // Python rejects leading zero in base=0 unless all digits are zero (e.g. "000").
            if (s[0] == '0') {
                bool prev_us = false;
                for (char ch : s) {
                    if (ch == '_') {
                        if (prev_us) throw Error(ErrorKind::ValueError, "invalid literal for int()");
                        prev_us = true;
                        continue;
                    }
                    prev_us = false;
                    if (ch != '0') {
                        throw Error(ErrorKind::ValueError, "invalid literal for int() with base 0");
                    }
                }
                if (prev_us) throw Error(ErrorKind::ValueError, "invalid literal for int()");
                return BigInt();
            }
        }
        if (s.empty()) {
            throw Error(ErrorKind::ValueError, "invalid literal for int()");
        }
        // Validate underscore positions & collect clean digit indices.
        if (s.back() == '_') {
            throw Error(ErrorKind::ValueError, "invalid literal for int()");
        }
        if (s.front() == '_' && !had_prefix) {
            throw Error(ErrorKind::ValueError, "invalid literal for int()");
        }
        std::string digits;
        digits.reserve(s.size());
        bool prev_us = false;
        for (char ch : s) {
            if (ch == '_') {
                if (prev_us) throw Error(ErrorKind::ValueError, "invalid literal for int()");
                prev_us = true;
                continue;
            }
            prev_us = false;
            int d = -1;
            if (ch >= '0' && ch <= '9') d = ch - '0';
            else if (ch >= 'a' && ch <= 'z') d = 10 + (ch - 'a');
            else if (ch >= 'A' && ch <= 'Z') d = 10 + (ch - 'A');
            if (d < 0 || d >= eff_base) {
                throw Error(ErrorKind::ValueError, "invalid literal for int()");
            }
            digits.push_back(static_cast<char>(d));
        }
        if (digits.empty()) {
            throw Error(ErrorKind::ValueError, "invalid literal for int()");
        }
        // Strip leading zero digits for bit-limit / digit-limit checks.
        std::size_t nz = 0;
        while (nz < digits.size() && digits[nz] == 0) ++nz;
        const bool is_pow2_base = (eff_base == 2 || eff_base == 4 || eff_base == 8 || eff_base == 16 || eff_base == 32);
        if (!is_pow2_base) {
            check_str_digits_limit(digits.size());
        }
        if (nz == digits.size()) {
            return BigInt();
        }
        const std::size_t sig_digits = digits.size() - nz;
        const double bits_per_dig = std::log2(static_cast<double>(eff_base));
        const std::size_t est_bits = static_cast<std::size_t>(std::ceil(static_cast<double>(sig_digits) * bits_per_dig));
        check_int_bit_limit(est_bits);

        // Chunked base accumulation: choose largest chunk fitting in uint32_t.
        std::uint64_t chunk_mul = 1;
        std::size_t chunk_len = 0;
        while (chunk_mul * static_cast<std::uint64_t>(eff_base) <= 0xFFFFFFFFULL) {
            chunk_mul *= static_cast<std::uint64_t>(eff_base);
            ++chunk_len;
        }
        std::vector<std::uint32_t> chunks;
        chunks.reserve((sig_digits + chunk_len - 1u) / chunk_len);
        std::size_t pos = nz;
        // Leading partial chunk so every subsequent chunk has exact length `chunk_len`.
        const std::size_t first_len = sig_digits % chunk_len == 0 ? chunk_len : (sig_digits % chunk_len);
        auto parse_chunk = [&](std::size_t start, std::size_t len) noexcept -> std::uint32_t {
            std::uint64_t acc = 0;
            for (std::size_t i = 0; i < len; ++i) {
                acc = acc * static_cast<std::uint64_t>(eff_base) + static_cast<std::uint64_t>(digits[start + i]);
            }
            return static_cast<std::uint32_t>(acc);
        };
        chunks.push_back(parse_chunk(pos, first_len));
        pos += first_len;
        while (pos < digits.size()) {
            chunks.push_back(parse_chunk(pos, chunk_len));
            pos += chunk_len;
        }

        BigInt out;
        if (chunks.size() <= 64u) {
            for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
                if (ci > 0) {
                    // Multiply out.limbs by chunk_mul.
                    std::uint64_t carry = 0;
                    for (std::uint32_t& limb : out.limbs) {
                        const std::uint64_t prod = static_cast<std::uint64_t>(limb) * chunk_mul + carry;
                        limb = static_cast<std::uint32_t>(prod & 0xFFFFFFFFULL);
                        carry = prod >> 32;
                    }
                    if (carry != 0) out.limbs.push_back(static_cast<std::uint32_t>(carry));
                }
                std::uint64_t add = chunks[ci];
                for (std::size_t i = 0; add != 0 && i < out.limbs.size(); ++i) {
                    const std::uint64_t s2 = static_cast<std::uint64_t>(out.limbs[i]) + add;
                    out.limbs[i] = static_cast<std::uint32_t>(s2 & 0xFFFFFFFFULL);
                    add = s2 >> 32;
                }
                if (add != 0) out.limbs.push_back(static_cast<std::uint32_t>(add));
            }
        } else {
            // Divide-and-conquer pairwise radix merge avoids O(n^2) string parsing on huge literals.
            std::vector<BigInt> layer;
            layer.reserve(chunks.size());
            for (std::uint32_t c : chunks) layer.push_back(from_u64(c));
            BigInt base_pow = from_u64(chunk_mul);
            while (layer.size() > 1u) {
                std::vector<BigInt> next;
                next.reserve((layer.size() + 1u) / 2u);
                // Merge from LSB (rightmost) in pairs so power aligns cleanly.
                const std::size_t n = layer.size();
                std::size_t i = 0;
                if ((n & 1u) != 0u) {
                    next.push_back(std::move(layer[0]));
                    i = 1;
                }
                for (; i + 1u < n; i += 2u) {
                    next.push_back(layer[i] * base_pow + layer[i + 1u]);
                }
                layer = std::move(next);
                if (layer.size() > 1u) {
                    base_pow = base_pow * base_pow;
                }
            }
            out = std::move(layer[0]);
        }
        out.neg = is_neg;
        out.normalize();
        check_int_bit_limit(out.bit_length());
        return out;
    }

    // ------------------------------------------------------------------ Integer GCD / ISQRT / Popcount helpers

    static BigInt gcd(BigInt a, BigInt b) {
        a.neg = false;
        b.neg = false;
        while (!b.is_zero()) {
            auto r = divmod_mag(a.limbs, b.limbs).second;
            a.limbs = std::move(b.limbs);
            b.limbs = std::move(r);
        }
        a.normalize();
        return a;
    }

    static BigInt isqrt(const BigInt& n) {
        if (n.is_negative()) {
            throw Error(ErrorKind::ValueError, "isqrt() argument must be nonnegative");
        }
        if (n.is_zero()) return BigInt();
        const std::size_t bits = n.bit_length();
        BigInt x = from_u64(1).lshift(from_i64(static_cast<std::int64_t>((bits + 1u) / 2u)));
        while (true) {
            BigInt q = divmod_floor(n, x).first;
            BigInt next = (x + q).rshift(from_u64(1));
            if (next >= x) return x;
            x = std::move(next);
        }
    }

    std::uint64_t popcount_nonneg() const {
        if (is_negative()) {
            throw Error(ErrorKind::ValueError, "popcount() expects a non-negative integer");
        }
        std::uint64_t total = 0;
        for (std::uint32_t limb : limbs) {
            total += static_cast<std::uint64_t>(std::popcount(limb));
        }
        return total;
    }
};

}  // namespace sp
