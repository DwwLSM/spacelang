#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

#include "aot_runtime_standalone.hpp"

namespace {

constexpr std::int64_t kI64Min = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t kI64Max = std::numeric_limits<std::int64_t>::max();

TEST(BigIntCore, LayoutAndCanonicalPromotionDemotion) {
    static_assert(sizeof(sp::Value) <= 16);
    static_assert(sizeof(void*) != 8 || sizeof(sp::Value) == 16);

    // 1. -INT64_MIN, abs(INT64_MIN), INT64_MIN // -1 MUST all promote to Tag::BigInt(2^63).
    const sp::Value vmin = sp::Value::from_int(kI64Min);
    const sp::Value neg_min = sp::binop(2, sp::Value::from_int(0), vmin);
    ASSERT_EQ(neg_min.tag, sp::Tag::BigInt);
    EXPECT_EQ(sp::format_value(neg_min), "9223372036854775808");

    const sp::Value abs_min = sp::call_builtin(7, {vmin});
    ASSERT_EQ(abs_min.tag, sp::Tag::BigInt);
    EXPECT_EQ(sp::format_value(abs_min), "9223372036854775808");

    const sp::Value div_min = sp::binop(16, vmin, sp::Value::from_int(-1));
    ASSERT_EQ(div_min.tag, sp::Tag::BigInt);
    EXPECT_EQ(sp::format_value(div_min), "9223372036854775808");

    const sp::Value mod_min = sp::binop(5, vmin, sp::Value::from_int(-1));
    ASSERT_EQ(mod_min.tag, sp::Tag::Int);
    EXPECT_EQ(mod_min.num.i, 0);

    // 2. Canonical demotion back to inline Tag::Int whenever result fits int64_t.
    const sp::Value back_to_max = sp::binop(2, neg_min, sp::Value::from_int(1));
    ASSERT_EQ(back_to_max.tag, sp::Tag::Int);
    EXPECT_EQ(back_to_max.num.i, kI64Max);

    const sp::Value back_to_min = sp::binop(2, sp::Value::from_int(0), neg_min);
    ASSERT_EQ(back_to_min.tag, sp::Tag::Int);
    EXPECT_EQ(back_to_min.num.i, kI64Min);

    const sp::Value big100 = sp::binop(18, sp::Value::from_int(1), sp::Value::from_int(100));
    ASSERT_EQ(big100.tag, sp::Tag::BigInt);
    const sp::Value masked = sp::binop(20, sp::binop(1, big100, sp::Value::from_int(5)), sp::Value::from_int(7));
    ASSERT_EQ(masked.tag, sp::Tag::Int);
    EXPECT_EQ(masked.num.i, 5);
}

TEST(BigIntCore, UnifiedNumericHashInvariantAcrossIntBigIntFloatBool) {
    // a == b => hash_value(a) == hash_value(b) across Bool, Int, BigInt, and exact integer Float.
    auto check_pair = [](const sp::Value& a, const sp::Value& b) {
        EXPECT_TRUE(sp::values_equal(a, b));
        EXPECT_EQ(sp::hash_value(a), sp::hash_value(b));
    };

    check_pair(sp::Value::from_bool(false), sp::Value::from_int(0));
    check_pair(sp::Value::from_int(0), sp::Value::from_float(-0.0));
    check_pair(sp::Value::from_bool(true), sp::Value::from_int(1));
    check_pair(sp::Value::from_int(1), sp::Value::from_float(1.0));
    check_pair(sp::Value::from_int(-1), sp::Value::from_float(-1.0));
    EXPECT_EQ(sp::hash_value(sp::Value::from_int(-1)), -2);

    // 1 << 60 (Int) == float(1 << 60) (Float)
    const std::int64_t p60 = std::int64_t{1} << 60;
    check_pair(sp::Value::from_int(p60), sp::Value::from_float(static_cast<double>(p60)));
    check_pair(sp::Value::from_int(-p60), sp::Value::from_float(-static_cast<double>(p60)));

    // 1 << 61 (Int) == float(1 << 61) (Float) and negative (maps -1 -> -2!)
    const std::int64_t p61 = std::int64_t{1} << 61;
    check_pair(sp::Value::from_int(p61), sp::Value::from_float(static_cast<double>(p61)));
    check_pair(sp::Value::from_int(-p61), sp::Value::from_float(-static_cast<double>(p61)));
    EXPECT_EQ(sp::hash_value(sp::Value::from_int(-p61)), -2);

    // INT64_MIN (Int) == -9223372036854775808.0 (Float)
    check_pair(sp::Value::from_int(kI64Min), sp::Value::from_float(-9223372036854775808.0));

    // 1 << 100 (BigInt) == ldexp(1.0, 100) (Float), and negative
    const sp::Value b100 = sp::binop(18, sp::Value::from_int(1), sp::Value::from_int(100));
    ASSERT_EQ(b100.tag, sp::Tag::BigInt);
    check_pair(b100, sp::Value::from_float(std::ldexp(1.0, 100)));
    check_pair(sp::binop(2, sp::Value::from_int(0), b100), sp::Value::from_float(-std::ldexp(1.0, 100)));

    // 1 << 500 (BigInt) == ldexp(1.0, 500) (Float)
    const sp::Value b500 = sp::binop(18, sp::Value::from_int(1), sp::Value::from_int(500));
    check_pair(b500, sp::Value::from_float(std::ldexp(1.0, 500)));

    // Precision boundary: (1 << 53) + 1 != float(1 << 53) and (1 << 100) + 1 != ldexp(1.0, 100)
    const sp::Value b100_p1 = sp::binop(1, b100, sp::Value::from_int(1));
    EXPECT_FALSE(sp::values_equal(b100_p1, sp::Value::from_float(std::ldexp(1.0, 100))));
    EXPECT_EQ(sp::compare_values(b100_p1, sp::Value::from_float(std::ldexp(1.0, 100))), sp::PartialOrder::Greater);
}

TEST(BigIntCore, ArithmeticDivisionKaratsubaAndBitwiseTwoComplement) {
    // Karatsuba multiplication (>48 limbs = >1536 bits): (2^2000 - 1) * (2^2000 + 1) == 2^4000 - 1
    const sp::BigInt p2000 = sp::BigInt::from_u64(1).lshift(sp::BigInt::from_i64(2000));
    const sp::BigInt p4000 = sp::BigInt::from_u64(1).lshift(sp::BigInt::from_i64(4000));
    const sp::BigInt prod = (p2000 - sp::BigInt::from_u64(1)) * (p2000 + sp::BigInt::from_u64(1));
    EXPECT_EQ(prod, p4000 - sp::BigInt::from_u64(1));

    // Knuth D multi-limb division identity: a == q * b + r across all 4 sign combinations.
    const sp::BigInt big_a = sp::BigInt::from_string("12345678901234567890123456789012345678901234567890");
    const sp::BigInt big_b = sp::BigInt::from_string("98765432109876543210987654321");
    for (int sa : {1, -1}) {
        for (int sb : {1, -1}) {
            const sp::BigInt a = sa < 0 ? big_a.negated() : big_a;
            const sp::BigInt b = sb < 0 ? big_b.negated() : big_b;
            auto [q, r] = sp::BigInt::divmod_floor(a, b);
            EXPECT_EQ(q * b + r, a);
            if (!r.is_zero()) {
                EXPECT_EQ(r.is_negative(), b.is_negative());
                EXPECT_TRUE(r.abs() < b.abs());
            }
        }
    }

    // Exact Python infinite two's complement bitwise ops on negative BigInts:
    // ~x == -(x + 1), (-a) >> k == floor(-a / 2^k), De Morgan: ~(a & b) == (~a | ~b).
    const sp::BigInt neg_x = sp::BigInt::from_string("-100000000000000000000000000001");
    const sp::BigInt neg_y = sp::BigInt::from_string("-777777777777777777777777777777");
    EXPECT_EQ(neg_x.bit_not(), (neg_x + sp::BigInt::from_u64(1)).negated());
    EXPECT_EQ((neg_x & neg_y).bit_not(), neg_x.bit_not() | neg_y.bit_not());
    EXPECT_EQ((neg_x | neg_y).bit_not(), neg_x.bit_not() & neg_y.bit_not());
    EXPECT_EQ(neg_x ^ neg_y, (neg_x | neg_y) & (neg_x & neg_y).bit_not());
    EXPECT_EQ(neg_x.rshift(sp::BigInt::from_i64(1000)), sp::BigInt::from_i64(-1));

    // Scaled truediv above DBL_MAX: (10^400) / (10^399) == 10.0
    const sp::BigInt t400 = sp::BigInt::pow_nonneg(sp::BigInt::from_u64(10), sp::BigInt::from_u64(400));
    const sp::BigInt t399 = sp::BigInt::pow_nonneg(sp::BigInt::from_u64(10), sp::BigInt::from_u64(399));
    EXPECT_DOUBLE_EQ(sp::truediv_bigint(t400, t399), 10.0);
    EXPECT_DOUBLE_EQ(sp::truediv_bigint(t400.negated(), t399), -10.0);
}

TEST(BigIntCore, DivideAndConquerDecimalConversionAndResourceLimits) {
    // 10^5000 decimal round-trip via divide-and-conquer to_decimal_str() & from_string().
    const sp::BigInt p5000 = sp::BigInt::pow_nonneg(sp::BigInt::from_u64(10), sp::BigInt::from_u64(5000));
    const std::string dec = p5000.to_decimal_str();
    ASSERT_EQ(dec.size(), 5001u);
    EXPECT_EQ(dec[0], '1');
    EXPECT_EQ(dec[5000], '0');
    const sp::BigInt parsed = sp::BigInt::from_string(dec, 10);
    EXPECT_EQ(parsed, p5000);

    // max_str_digits guard rejects decimal conversion/parsing exceeding configured cap cleanly.
    {
        sp::BigIntLimitsGuard guard(/*bits_limit=*/0, /*digits_limit=*/4300);
        EXPECT_THROW(p5000.to_decimal_str(), sp::Error);
        EXPECT_THROW(sp::BigInt::from_string(dec, 10), sp::Error);
        // Hex/binary bases bypass max_str_digits just like CPython.
        const std::string hex_s = p5000.to_radix_str(16);
        EXPECT_TRUE(hex_s.size() > 4000u);
    }

    // max_int_bits guard rejects huge shifts/powers while allowing (-1)**(huge) in O(1).
    {
        sp::BigIntLimitsGuard guard(/*bits_limit=*/1024, /*digits_limit=*/0);
        EXPECT_THROW(sp::BigInt::from_u64(1).lshift(sp::BigInt::from_i64(2000)), sp::Error);
        EXPECT_THROW(sp::BigInt::pow_nonneg(sp::BigInt::from_u64(2), sp::BigInt::from_u64(2000)), sp::Error);
        const sp::BigInt huge_exp = sp::BigInt::from_u64(1).lshift(sp::BigInt::from_i64(500));
        EXPECT_EQ(sp::BigInt::pow_nonneg(sp::BigInt::from_i64(-1), huge_exp), sp::BigInt::from_u64(1));
    }
}

}  // namespace
