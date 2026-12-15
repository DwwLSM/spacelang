#include <gtest/gtest.h>

#include "sandbox_utils.hpp"

namespace {

using spacelang::is_dunder_name;

TEST(SandboxHelpersTest, IsDunderName) {
    EXPECT_TRUE(is_dunder_name("__"));
    EXPECT_TRUE(is_dunder_name("__class__"));
    EXPECT_TRUE(is_dunder_name("__globals__"));
    EXPECT_TRUE(is_dunder_name("__mangled"));
    EXPECT_TRUE(is_dunder_name("___"));

    EXPECT_FALSE(is_dunder_name(""));
    EXPECT_FALSE(is_dunder_name("_"));
    EXPECT_FALSE(is_dunder_name("_private"));
    EXPECT_FALSE(is_dunder_name("_a__"));
    EXPECT_FALSE(is_dunder_name("normal"));
    EXPECT_FALSE(is_dunder_name("a__b"));
}

}  // namespace
