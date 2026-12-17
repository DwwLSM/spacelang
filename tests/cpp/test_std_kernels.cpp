#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "std_kernels.hpp"

namespace {

TEST(StdKernelsBits, PopcountClzCtzAndRotates) {
    EXPECT_EQ(sp::std_k::popcount_u64(0ULL), 0);
    EXPECT_EQ(sp::std_k::popcount_u64(1ULL), 1);
    EXPECT_EQ(sp::std_k::popcount_u64(0xF0F0F0F0F0F0F0F0ULL), 32);
    EXPECT_EQ(sp::std_k::popcount_u64(std::numeric_limits<std::uint64_t>::max()), 64);

    EXPECT_EQ(sp::std_k::clz_u64(0ULL), 64);
    EXPECT_EQ(sp::std_k::clz_u64(1ULL), 63);
    EXPECT_EQ(sp::std_k::clz_u64(1ULL << 63), 0);
    EXPECT_EQ(sp::std_k::clz_u64(0x00FF000000000000ULL), 8);

    EXPECT_EQ(sp::std_k::ctz_u64(0ULL), 64);
    EXPECT_EQ(sp::std_k::ctz_u64(1ULL), 0);
    EXPECT_EQ(sp::std_k::ctz_u64(1ULL << 63), 63);
    EXPECT_EQ(sp::std_k::ctz_u64(0x00100000ULL), 20);

    EXPECT_EQ(sp::std_k::rotl64(0x0123456789ABCDEFULL, 0), 0x0123456789ABCDEFULL);
    EXPECT_EQ(sp::std_k::rotl64(0x0123456789ABCDEFULL, 64), 0x0123456789ABCDEFULL);
    EXPECT_EQ(sp::std_k::rotl64(0x8000000000000001ULL, 1), 0x0000000000000003ULL);
    EXPECT_EQ(sp::std_k::rotr64(0x0000000000000003ULL, 1), 0x8000000000000001ULL);
    EXPECT_EQ(sp::std_k::rotr64(0x0123456789ABCDEFULL, 64), 0x0123456789ABCDEFULL);
}

TEST(StdKernelsMath, PowmodMulmodGcdIsqrtAndIsPrime) {
    EXPECT_EQ(sp::std_k::powmod_u64(2ULL, 10ULL, 1000ULL), 24ULL);
    EXPECT_EQ(sp::std_k::powmod_u64(5ULL, 0ULL, 1ULL), 0ULL);
    EXPECT_EQ(sp::std_k::powmod_u64(0ULL, 0ULL, 7ULL), 1ULL);
    // Large 64-bit modulus near UINT64_MAX (verifies 128-bit / overflow-safe mulmod).
    const std::uint64_t big_p = 18446744073709551557ULL;  // largest 64-bit prime (2^64 - 59)
    EXPECT_EQ(sp::std_k::powmod_u64(2ULL, big_p - 1ULL, big_p), 1ULL);
    EXPECT_TRUE(sp::std_k::is_prime_u64(big_p));
    EXPECT_FALSE(sp::std_k::is_prime_u64(big_p - 2ULL));

    // Classic primes, small numbers, and Carmichael numbers (561, 1105, 1729, 341550071728321).
    EXPECT_FALSE(sp::std_k::is_prime_u64(0ULL));
    EXPECT_FALSE(sp::std_k::is_prime_u64(1ULL));
    EXPECT_TRUE(sp::std_k::is_prime_u64(2ULL));
    EXPECT_TRUE(sp::std_k::is_prime_u64(3ULL));
    EXPECT_TRUE(sp::std_k::is_prime_u64(1000000007ULL));
    EXPECT_FALSE(sp::std_k::is_prime_u64(561ULL));
    EXPECT_FALSE(sp::std_k::is_prime_u64(1729ULL));
    EXPECT_FALSE(sp::std_k::is_prime_u64(341550071728321ULL));

    // isqrt exactness up to UINT64_MAX.
    EXPECT_EQ(sp::std_k::isqrt_u64(0ULL), 0ULL);
    EXPECT_EQ(sp::std_k::isqrt_u64(1ULL), 1ULL);
    EXPECT_EQ(sp::std_k::isqrt_u64(99ULL), 9ULL);
    EXPECT_EQ(sp::std_k::isqrt_u64(100ULL), 10ULL);
    EXPECT_EQ(sp::std_k::isqrt_u64(std::numeric_limits<std::uint64_t>::max()), 4294967295ULL);

    // gcd handles INT64_MIN magnitude cleanly without signed overflow UB.
    const auto kMin = std::numeric_limits<std::int64_t>::min();
    EXPECT_EQ(sp::std_k::gcd_u64(sp::std_k::abs_to_u64(kMin), 0ULL), (1ULL << 63));
    EXPECT_EQ(sp::std_k::gcd_u64(48ULL, 18ULL), 6ULL);
}

TEST(StdKernelsRng, DeterministicXoshiro256StarStar) {
    sp::std_k::FastRng r1(42ULL);
    sp::std_k::FastRng r2(42ULL);
    for (int i = 0; i < 16; ++i) {
        EXPECT_EQ(r1.next_u64(), r2.next_u64());
    }
    const double f = r1.next_f64();
    EXPECT_GE(f, 0.0);
    EXPECT_LT(f, 1.0);
    for (int i = 0; i < 64; ++i) {
        const std::int64_t x = r1.randint(-5, 5);
        EXPECT_GE(x, -5);
        EXPECT_LE(x, 5);
    }
    EXPECT_THROW(r1.randint(5, 4), std::invalid_argument);
}

TEST(StdKernelsSlices, NumericReductionsSortAndBounds) {
    std::vector<std::int64_t> iv = {5, -2, 10, -2, 7};
    std::int64_t sum_i = 0;
    EXPECT_TRUE(sp::std_k::sum_i64_checked(iv, sum_i));
    EXPECT_EQ(sum_i, 18);
    EXPECT_EQ(sp::std_k::min_i64(iv), -2);
    EXPECT_EQ(sp::std_k::max_i64(iv), 10);
    EXPECT_EQ(sp::std_k::argmin_i64(iv), 1);
    EXPECT_EQ(sp::std_k::argmax_i64(iv), 2);

    std::vector<std::int64_t> iv2 = {1, 2, 3, 4, 5};
    std::int64_t dot_i = 0;
    EXPECT_TRUE(sp::std_k::dot_i64_checked(iv, iv2, dot_i));
    EXPECT_EQ(dot_i, 5 - 4 + 30 - 8 + 35);

    std::vector<std::int64_t> psum(iv.size());
    EXPECT_TRUE(sp::std_k::prefix_sum_i64_checked(iv, psum));
    EXPECT_EQ(psum[4], 18);

    sp::std_k::sort_i64(iv);
    EXPECT_EQ(sp::std_k::lower_bound_i64(iv, 5), 2);
    EXPECT_EQ(sp::std_k::lower_bound_i64(iv, 6), 3);

    // Overflow detection on sum_i64_checked.
    const std::int64_t ovf_arr[2] = {std::numeric_limits<std::int64_t>::max(), 1};
    EXPECT_FALSE(sp::std_k::sum_i64_checked(ovf_arr, sum_i));

    // NaN-safe float sort & empty-slice error checks.
    std::vector<double> fv = {3.0, std::numeric_limits<double>::quiet_NaN(), 1.0, 2.0};
    sp::std_k::sort_f64(fv);
    EXPECT_DOUBLE_EQ(fv[0], 1.0);
    EXPECT_DOUBLE_EQ(fv[1], 2.0);
    EXPECT_DOUBLE_EQ(fv[2], 3.0);
    EXPECT_TRUE(std::isnan(fv[3]));

    EXPECT_THROW((void)sp::std_k::min_i64({}), std::invalid_argument);
    EXPECT_THROW((void)sp::std_k::argmax_f64({}), std::invalid_argument);
}

TEST(StdKernelsLexer, LexSpAsciiValidCrlfAndErrorRejection) {
    auto to_bytes = [](const std::string& s) {
        return std::vector<std::uint8_t>(s.begin(), s.end());
    };
    std::vector<std::int64_t> out;

    // Empty input -> empty vector.
    EXPECT_TRUE(sp::std_k::lex_sp_ascii({}, out));
    EXPECT_TRUE(out.empty());

    // LF with and without trailing newline.
    auto lf_end = to_bytes("  \n   \n");
    EXPECT_TRUE(sp::std_k::lex_sp_ascii(lf_end, out));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0], 2);
    EXPECT_EQ(out[1], 3);

    auto lf_no_end = to_bytes("  \n   ");
    EXPECT_TRUE(sp::std_k::lex_sp_ascii(lf_no_end, out));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0], 2);
    EXPECT_EQ(out[1], 3);

    auto single_nl = to_bytes("\n");
    EXPECT_TRUE(sp::std_k::lex_sp_ascii(single_nl, out));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0], 0);

    auto spaces_only = to_bytes("    ");
    EXPECT_TRUE(sp::std_k::lex_sp_ascii(spaces_only, out));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0], 4);

    // CRLF normalized identically to LF.
    auto crlf = to_bytes(" \r\n\r\n   \r\n");
    EXPECT_TRUE(sp::std_k::lex_sp_ascii(crlf, out));
    ASSERT_EQ(out.size(), 3u);
    EXPECT_EQ(out[0], 1);
    EXPECT_EQ(out[1], 0);
    EXPECT_EQ(out[2], 3);

    auto crlf_no_end = to_bytes(" \r\n  ");
    EXPECT_TRUE(sp::std_k::lex_sp_ascii(crlf_no_end, out));
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[0], 1);
    EXPECT_EQ(out[1], 2);

    // Stray CR and invalid characters return false cleanly.
    for (const char* bad : {"\r", " \r ", " \r\n\r", " \t\n", "a\n", "x\r"}) {
        auto bytes = to_bytes(bad);
        EXPECT_FALSE(sp::std_k::lex_sp_ascii(bytes, out));
        EXPECT_TRUE(out.empty());
    }
}

TEST(StdKernelsAuditRound1, ZeroModGuardAndNanLowerBound) {
    // mod == 0 must never divide by zero (SIGFPE / UB).
    EXPECT_EQ(sp::std_k::mulmod_u64(123, 456, 0ULL), 0ULL);
    EXPECT_EQ(sp::std_k::powmod_u64(2, 10, 0ULL), 0ULL);

    // lower_bound_f64(NaN) matches sort_f64 tail-partitioning.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> vals = {3.0, qnan, -1.0, 2.0, qnan, 0.5};
    sp::std_k::sort_f64(vals);
    EXPECT_EQ(sp::std_k::lower_bound_f64(vals, qnan), 4);
    EXPECT_EQ(sp::std_k::lower_bound_f64(vals, 2.0), 2);
    EXPECT_EQ(sp::std_k::lower_bound_f64(vals, 99.0), 4);

    std::vector<double> finite_only = {1.0, 2.0, 3.0};
    EXPECT_EQ(sp::std_k::lower_bound_f64(finite_only, qnan), 3);
}

}  // namespace
