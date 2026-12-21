#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "aot_runtime_standalone.hpp"

namespace {

constexpr std::int64_t kI64Min = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t kI64Max = std::numeric_limits<std::int64_t>::max();

TEST(AotStandaloneArithmetic, CheckedAndFastInt64) {
    EXPECT_EQ(sp::add_checked(10, 32), 42);
    EXPECT_EQ(sp::sub_checked(10, 32), -22);
    EXPECT_EQ(sp::mul_checked(-6, 7), -42);
    EXPECT_EQ(sp::add_fast(10, 32), 42);
    EXPECT_EQ(sp::sub_fast(10, 32), -22);
    EXPECT_EQ(sp::mul_fast(-6, 7), -42);

    EXPECT_THROW(sp::add_checked(kI64Max, 1), sp::Error);
    EXPECT_THROW(sp::add_checked(kI64Min, -1), sp::Error);
    EXPECT_THROW(sp::sub_checked(kI64Min, 1), sp::Error);
    EXPECT_THROW(sp::sub_checked(kI64Max, -1), sp::Error);
    EXPECT_THROW(sp::mul_checked(kI64Min, -1), sp::Error);
    EXPECT_THROW(sp::mul_checked(kI64Max, 2), sp::Error);
}

TEST(AotStandaloneArithmetic, PythonFloorDivModAndTrueDiv) {
    EXPECT_EQ(sp::floordiv_i64(7, 2), 3);
    EXPECT_EQ(sp::floordiv_i64(-7, 2), -4);
    EXPECT_EQ(sp::floordiv_i64(7, -2), -4);
    EXPECT_EQ(sp::floordiv_i64(-7, -2), 3);
    EXPECT_EQ(sp::mod_i64(-7, 2), 1);
    EXPECT_EQ(sp::mod_i64(7, -2), -1);
    EXPECT_EQ(sp::mod_i64(-7, -2), -1);
    EXPECT_DOUBLE_EQ(sp::truediv_i64(7, 2), 3.5);

    EXPECT_THROW(sp::floordiv_i64(1, 0), sp::Error);
    EXPECT_THROW(sp::floordiv_i64(kI64Min, -1), sp::Error);
    EXPECT_EQ(sp::mod_i64(kI64Min, -1), 0);
    EXPECT_THROW(sp::mod_i64(1, 0), sp::Error);
    EXPECT_THROW(sp::truediv_i64(1, 0), sp::Error);
    EXPECT_THROW(sp::truediv_f64(1.0, 0.0), sp::Error);
}

TEST(AotStandaloneArithmetic, ShiftsPowersAndMathErrors) {
    EXPECT_EQ(sp::lshift_checked(1, 62), (std::int64_t{1} << 62));
    EXPECT_EQ(sp::lshift_checked(-1, 63), kI64Min);
    EXPECT_EQ(sp::lshift_checked(0, 1000), 0);
    EXPECT_THROW(sp::lshift_checked(2, 62), sp::Error);
    EXPECT_THROW(sp::lshift_checked(1, 63), sp::Error);
    EXPECT_THROW(sp::lshift_checked(1, -1), sp::Error);

    EXPECT_EQ(sp::rshift_i64(16, 2), 4);
    EXPECT_EQ(sp::rshift_i64(-1, 100), -1);
    EXPECT_EQ(sp::rshift_i64(42, 100), 0);
    EXPECT_THROW(sp::rshift_i64(1, -1), sp::Error);

    EXPECT_EQ(sp::invert_i64(0), -1);
    EXPECT_EQ(sp::invert_i64(-1), 0);
    EXPECT_EQ(sp::invert_i64(41), -42);

    const sp::Value p_int = sp::binop(17, sp::Value::from_int(2), sp::Value::from_int(10));
    ASSERT_EQ(p_int.tag, sp::Tag::Int);
    EXPECT_EQ(p_int.num.i, 1024);

    const sp::Value p_neg = sp::binop(17, sp::Value::from_int(2), sp::Value::from_int(-2));
    ASSERT_EQ(p_neg.tag, sp::Tag::Float);
    EXPECT_DOUBLE_EQ(p_neg.num.f, 0.25);

    EXPECT_THROW(sp::binop(17, sp::Value::from_float(0.0), sp::Value::from_float(-1.0)), sp::Error);
    const sp::Value p_big = sp::binop(17, sp::Value::from_int(2), sp::Value::from_int(63));
    ASSERT_EQ(p_big.tag, sp::Tag::BigInt);
    EXPECT_EQ(sp::format_value(p_big), "9223372036854775808");
    EXPECT_THROW(sp::sqrt_checked(-1.0), sp::Error);
    EXPECT_THROW(sp::log_checked(0.0), sp::Error);
    EXPECT_THROW(sp::log_checked(-5.0), sp::Error);
}

TEST(AotStandaloneSequences, EmptySequenceRepetitionIsO1AndBounded) {
    const sp::Value huge = sp::Value::from_int(std::int64_t{1} << 62);
    const sp::Value neg = sp::Value::from_int(-5);

    const sp::Value empty_str = sp::binop(3, sp::make_str(""), huge);
    ASSERT_EQ(empty_str.tag, sp::Tag::Str);
    EXPECT_TRUE(sp::as_str(empty_str).text.empty());

    const sp::Value empty_list = sp::binop(3, sp::make_list(), huge);
    ASSERT_EQ(empty_list.tag, sp::Tag::List);
    EXPECT_TRUE(sp::as_list(empty_list).items.empty());

    const sp::Value empty_tuple = sp::binop(3, sp::make_tuple(), huge);
    ASSERT_EQ(empty_tuple.tag, sp::Tag::Tuple);
    EXPECT_TRUE(sp::as_tuple(empty_tuple).items.empty());

    const sp::Value neg_rep = sp::binop(3, sp::make_str("abc"), neg);
    ASSERT_EQ(neg_rep.tag, sp::Tag::Str);
    EXPECT_TRUE(sp::as_str(neg_rep).text.empty());

    const sp::Value rep_str = sp::binop(3, sp::make_str("ab"), sp::Value::from_int(3));
    ASSERT_EQ(rep_str.tag, sp::Tag::Str);
    EXPECT_EQ(sp::as_str(rep_str).text, "ababab");

    const sp::Value max_i64 = sp::Value::from_int(kI64Max);
    EXPECT_THROW(sp::binop(3, sp::make_str("abc"), max_i64), sp::Error);
    EXPECT_THROW(
        sp::binop(
            3,
            sp::make_list({sp::Value::from_int(1), sp::Value::from_int(2), sp::Value::from_int(3)}),
            max_i64
        ),
        sp::Error
    );
}

TEST(AotStandaloneContainers, CyclicEqualityTerminatesSafely) {
    sp::Value a = sp::make_list();
    sp::as_list(a).items.push_back(a);
    EXPECT_TRUE(sp::values_equal(a, a));

    sp::Value b = sp::make_list();
    sp::as_list(b).items.push_back(sp::Value::from_int(1));
    EXPECT_FALSE(sp::values_equal(a, b));

    // Break self-referential shared_ptr cycle so LeakSanitizer reports zero leaks.
    sp::as_list(a).items.clear();
}

TEST(AotStandaloneContainers, SelfMutationsUtf8AndBuiltins) {
    // list.extend(self) snapshots elements first instead of invalidating iterators.
    sp::Value xs = sp::make_list({sp::Value::from_int(1), sp::Value::from_int(2)});
    sp::list_extend(xs, xs);
    EXPECT_EQ(sp::length_of(xs), 4u);
    EXPECT_EQ(sp::as_list(xs).items[2].num.i, 1);
    EXPECT_EQ(sp::as_list(xs).items[3].num.i, 2);

    // dict.update(self) succeeds cleanly.
    sp::Value d = sp::make_dict();
    sp::dict_set_val(d, sp::make_str("k"), sp::Value::from_int(9));
    sp::dict_update(d, d, false);
    EXPECT_EQ(sp::length_of(d), 1u);

    // UTF-8 codepoint indexing, length, and emoji support.
    const std::string emoji_utf8 = "a\xE4\xB8\xAD\xF0\x9F\x9A\x80";  // "a中🚀"
    const sp::Value s = sp::make_str(emoji_utf8);
    EXPECT_EQ(sp::length_of(s), 3u);
    EXPECT_EQ(sp::as_str(sp::index_get(s, sp::Value::from_int(1))).text, "\xE4\xB8\xAD");
    EXPECT_EQ(sp::as_str(sp::index_get(s, sp::Value::from_int(-1))).text, "\xF0\x9F\x9A\x80");

    // Set equality is order-independent.
    const sp::Value s1 = sp::make_set_from({sp::Value::from_int(1), sp::Value::from_int(2)});
    const sp::Value s2 = sp::make_set_from({sp::Value::from_int(2), sp::Value::from_int(1)});
    EXPECT_TRUE(sp::values_equal(s1, s2));

    // Error handling on invalid conversions and bad indices.
    EXPECT_THROW(sp::builtin_int({sp::make_str("")}), sp::Error);
    EXPECT_THROW(sp::builtin_float({sp::make_str("")}), sp::Error);
    EXPECT_THROW(sp::index_get(xs, sp::Value::from_float(1.5)), sp::Error);
    EXPECT_THROW(sp::call_method(sp::make_str("a,b"), "split", {sp::Value::from_int(123)}), sp::Error);
}

TEST(AotStandaloneRcValue, SizeInvariantsAndParentChildAssignment) {
    EXPECT_LE(sizeof(sp::Value), 16u);
    if (sizeof(void*) == 8) {
        EXPECT_EQ(sizeof(sp::Value), 16u);
    }
    EXPECT_EQ(sizeof(sp::Rc<sp::Obj>), sizeof(void*));

    const std::size_t baseline = sp::cycle_live_count();

    // Leaf objects (StrObj, RangeObj, SliceObj, ModuleObj) must not join the cycle list.
    {
        sp::Value s = sp::make_str("leaf");
        sp::Value r = sp::make_range(0, 10, 1);
        sp::Value sl = sp::build_slice(sp::Value::from_int(0), sp::Value::from_int(5), sp::Value::nil());
        sp::Value m = sp::make_module("math");
        EXPECT_EQ(sp::cycle_live_count(), baseline);
        // Self-assignment and scalar transitions.
        sp::Value& alias = s;
        s = alias;
        EXPECT_EQ(sp::as_str(s).text, "leaf");
        s = sp::Value::from_int(42);
        EXPECT_EQ(s.tag, sp::Tag::Int);
        EXPECT_EQ(s.num.i, 42);
        (void)r;
        (void)sl;
        (void)m;
    }

    // Parent-child copy assignment: v = v[0] must increment child rc before freeing parent.
    {
        sp::Value inner = sp::make_list({sp::make_str("deep_copy")});
        sp::Value mid = sp::make_list({std::move(inner)});
        sp::Value v = sp::make_list({std::move(mid)});
        v = sp::as_list(v).items[0];
        v = sp::as_list(v).items[0];
        v = sp::as_list(v).items[0];
        ASSERT_EQ(v.tag, sp::Tag::Str);
        EXPECT_EQ(sp::as_str(v).text, "deep_copy");
    }
    EXPECT_EQ(sp::cycle_live_count(), baseline);

    // Parent-child move assignment: v = std::move(v[0]) must also remain UAF-free.
    {
        sp::Value inner = sp::make_list({sp::make_str("deep_move")});
        sp::Value v = sp::make_list({std::move(inner)});
        v = std::move(sp::as_list(v).items[0]);
        v = std::move(sp::as_list(v).items[0]);
        ASSERT_EQ(v.tag, sp::Tag::Str);
        EXPECT_EQ(sp::as_str(v).text, "deep_move");
    }
    EXPECT_EQ(sp::cycle_live_count(), baseline);
}

TEST(AotStandaloneRcValue, IntrusiveCycleTeardownZeroLeaks) {
    sp::break_all_cycles();
    ASSERT_EQ(sp::cycle_live_count(), 0u);

    {
        // 1. Self-referential list + iterator cycle.
        sp::Value lst = sp::make_list();
        sp::as_list(lst).items.push_back(lst);
        sp::Value it = sp::get_iter(lst);
        sp::as_list(lst).items.push_back(std::move(it));

        // 2. Tuple-mediated cycle: a = []; t = (a,); a.append(t).
        sp::Value a = sp::make_list();
        sp::Value t = sp::make_tuple({a});
        sp::as_list(a).items.push_back(std::move(t));

        // 3. Dict self-cycle.
        sp::Value d = sp::make_dict();
        sp::dict_set_val(d, sp::make_str("self"), d);

        // 4. Recursive closure cycle: FuncObj -> CellObj -> FuncObj + default referencing FuncObj.
        sp::Value cell = sp::make_cell();
        sp::Value fn = sp::make_closure(
            nullptr,
            {cell},
            {"x"},
            {},
            1,
            0,
            false,
            "",
            false,
            ""
        );
        sp::as_cell(cell).value = fn;
        sp::as_cell(cell).initialized = true;
        sp::as_func(fn).defaults.emplace_back("x", fn);
    }

    // All cycles are now unreachable but still ref-held until break_all_cycles().
    EXPECT_GT(sp::cycle_live_count(), 0u);
    sp::break_all_cycles();
    EXPECT_EQ(sp::cycle_live_count(), 0u);

    // break_all_cycles() must also stay safe when a live stack Value still holds a cyclic object.
    {
        sp::Value live = sp::make_list();
        sp::as_list(live).items.push_back(live);
        sp::break_all_cycles();
        EXPECT_EQ(sp::cycle_live_count(), 0u);
        EXPECT_EQ(sp::length_of(live), 0u);
    }
    EXPECT_EQ(sp::cycle_live_count(), 0u);
}

TEST(AotStandaloneM2, UnboxedTypedBuffersAndLocalListHelpers) {
    // 1. Owned IntArrayObj / FloatArrayObj / ByteBufferObj unboxed helpers & export_count guard.
    auto ia = sp::make_int_array_rc_fill(3, 7);
    EXPECT_EQ(sp::buf_len(ia), 3);
    EXPECT_EQ(sp::buf_get_checked(ia, -1), 7);
    sp::buf_set_checked(ia, 1, 42);
    EXPECT_EQ(sp::buf_get_unchecked(ia, 1), 42);
    sp::buf_append(ia, 99);
    EXPECT_EQ(sp::buf_len(ia), 4);
    EXPECT_EQ(sp::buf_pop(ia), 99);
    EXPECT_EQ(sp::jit_sum_buf(ia, false, false), 56);

    // Live view increments export_count; direct buf_append/pop/clear MUST throw BufferError.
    {
        auto view = sp::make_rc<sp::IntViewObj>(ia, 0, 2);
        EXPECT_THROW(sp::buf_append(ia, 1), sp::Error);
        EXPECT_THROW(sp::buf_pop(ia), sp::Error);
        EXPECT_THROW(sp::buf_clear(ia), sp::Error);
        (void)view;
    }
    sp::buf_clear(ia);
    EXPECT_EQ(sp::buf_len(ia), 0);
    EXPECT_THROW(sp::buf_pop(ia), sp::Error);
    EXPECT_THROW(sp::make_int_array_rc_fill(-1, 0), sp::Error);
    EXPECT_THROW(sp::make_byte_buffer_rc_fill(2, 300), sp::Error);

    // 2. Local unboxed std::vector helpers (`[val] * n` fast path).
    auto empty_neg = sp::list_make_fill<std::int64_t>(-5, 1);
    EXPECT_EQ(sp::buf_len(empty_neg), 0);
    EXPECT_FALSE(sp::buf_truthy(empty_neg));
    EXPECT_THROW(sp::buf_pop(empty_neg), sp::Error);

    auto vec = sp::list_make_fill<double>(4, 1.5);
    EXPECT_EQ(sp::buf_len(vec), 4);
    EXPECT_TRUE(sp::buf_truthy(vec));
    sp::buf_set_checked(vec, -1, 9.5);
    EXPECT_DOUBLE_EQ(sp::buf_get_checked(vec, 3), 9.5);
    EXPECT_THROW(sp::buf_get_checked(vec, 4), sp::Error);
    sp::buf_append(vec, 12.0);
    EXPECT_DOUBLE_EQ(sp::buf_pop(vec), 12.0);
    sp::buf_clear(vec);
    EXPECT_EQ(sp::buf_len(vec), 0);
}

TEST(AotStandaloneAuditRound1, ExceptionSafeSortHashabilityNanDeepChainAndClosureSelfDrop) {
    // 1. Exception-safe list.sort() must leave items untouched when compare_values throws mid-sort.
    sp::Value mixed = sp::make_list({
        sp::Value::from_int(3),
        sp::Value::from_int(1),
        sp::make_str("boom"),
        sp::Value::from_int(2),
    });
    EXPECT_THROW(sp::call_method(mixed, "sort", {}), sp::Error);
    ASSERT_EQ(sp::length_of(mixed), 4u);
    EXPECT_EQ(sp::as_i64(sp::index_get(mixed, sp::Value::from_int(0))), 3);
    EXPECT_EQ(sp::as_i64(sp::index_get(mixed, sp::Value::from_int(1))), 1);
    EXPECT_EQ(sp::as_str(sp::index_get(mixed, sp::Value::from_int(2))).text, "boom");
    EXPECT_EQ(sp::as_i64(sp::index_get(mixed, sp::Value::from_int(3))), 2);

    // 2. Dict/Set reject unhashable mutable keys and handle NaN keys without unbounded duplicates.
    sp::Value d = sp::make_dict();
    sp::Value s = sp::make_set();
    sp::Value bad_list = sp::make_list({sp::Value::from_int(1)});
    sp::Value bad_tup = sp::make_tuple({bad_list});
    EXPECT_THROW(sp::dict_set_val(d, bad_list, sp::Value::from_int(1)), sp::Error);
    EXPECT_THROW(sp::dict_set_val(d, bad_tup, sp::Value::from_int(1)), sp::Error);
    EXPECT_THROW(sp::set_add(sp::as_set(s), bad_list), sp::Error);
    EXPECT_THROW(sp::set_contains(sp::as_set(s), bad_list), sp::Error);

    const sp::Value nan_v = sp::Value::from_float(std::numeric_limits<double>::quiet_NaN());
    sp::dict_set_val(d, nan_v, sp::Value::from_int(77));
    ASSERT_EQ(sp::dict_find(sp::as_dict(d), nan_v) != nullptr, true);
    EXPECT_EQ(sp::as_i64(*sp::dict_find(sp::as_dict(d), nan_v)), 77);
    sp::dict_set_val(d, nan_v, sp::Value::from_int(88));
    EXPECT_EQ(sp::length_of(d), 1u);
    EXPECT_EQ(sp::as_i64(*sp::dict_find(sp::as_dict(d), nan_v)), 88);

    sp::set_add(sp::as_set(s), nan_v);
    sp::set_add(sp::as_set(s), nan_v);
    EXPECT_EQ(sp::length_of(s), 1u);
    EXPECT_TRUE(sp::set_contains(sp::as_set(s), nan_v));

    // 3. NaN `is` NaN (op 14) and int() 64-bit base validation & missing args throw sp::Error.
    EXPECT_TRUE(sp::truthy(sp::binop(14, nan_v, nan_v)));
    EXPECT_FALSE(sp::truthy(sp::binop(15, nan_v, nan_v)));
    EXPECT_THROW(sp::builtin_int({sp::make_str("10"), sp::Value::from_int(1LL << 32)}), sp::Error);
    EXPECT_THROW(sp::call_builtin(17, {}), sp::Error);
    {
        auto arr = sp::make_int_array_rc_fill(2, 5);
        auto vw = sp::make_rc<sp::IntViewObj>(arr, 0, 2);
        sp::Value vval = sp::Value::from_obj(sp::Tag::IntView, std::move(vw));
        EXPECT_THROW(sp::call_method(vval, "fill", {}), sp::Error);
    }

    // 4. Deep acyclic chain destruction must not overflow the C stack.
    {
        sp::Value head = sp::Value::from_int(0);
        for (int i = 0; i < 60000; ++i) {
            head = sp::make_list({std::move(head)});
        }
        head = sp::Value::nil();
    }

    // 5. Closure dropping its own last external reference mid-call must NOT UAF `fn.cells`.
    {
        static sp::Value holder;
        holder = sp::make_list();
        sp::Value cell = sp::make_cell();
        sp::as_cell(cell).value = sp::Value::from_int(12345);
        sp::as_cell(cell).initialized = true;
        auto self_drop_tramp = [](const std::vector<sp::Value>&, const std::vector<sp::Value>& cells) -> sp::Value {
            // Clear the only external container holding the closure while executing!
            sp::as_list(holder).items.clear();
            return sp::cell_get(cells[0]);
        };
        sp::Value cl = sp::make_closure_legacy(self_drop_tramp, {cell}, 0);
        sp::as_list(holder).items.push_back(std::move(cl));
        sp::Value out = sp::call_obj(sp::as_list(holder).items[0], {});
        EXPECT_EQ(sp::as_i64(out), 12345);
        holder = sp::Value::nil();
    }
}

TEST(AotStandaloneRcValue, ImmortalRefcountSaturatesWithoutWraparound) {
    static_assert(sizeof(sp::Obj::rc) == 8, "Obj::rc must be 64-bit to prevent 32-bit wrap-around");
    auto* raw = new sp::StrObj("immortal");
    raw->rc = sp::kImmortalRc - 1;
    sp::add_ref(raw);
    EXPECT_EQ(raw->rc, sp::kImmortalRc);
    // Further add_ref / release_obj on an immortal object must saturate without wrapping to 0 or freeing.
    sp::add_ref(raw);
    EXPECT_EQ(raw->rc, sp::kImmortalRc);
    sp::release_obj(raw);
    EXPECT_EQ(raw->rc, sp::kImmortalRc);
    // Cleanly restore refcount to 1 and free so sanitizers observe zero leaks.
    raw->rc = 1;
    sp::release_obj(raw);
}

}  // namespace
