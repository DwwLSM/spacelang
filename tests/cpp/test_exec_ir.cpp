#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>

#include "exec_ir.hpp"
#include "ir.hpp"

namespace {

using namespace spacelang;

TEST(ExecIrTest, BinopToExecOpCoversAll34Operators) {
    EXPECT_EQ(binop_to_exec_op(1), EXEC_ADD);
    EXPECT_EQ(binop_to_exec_op(2), EXEC_SUB);
    EXPECT_EQ(binop_to_exec_op(3), EXEC_MUL);
    EXPECT_EQ(binop_to_exec_op(4), EXEC_TRUEDIV);
    EXPECT_EQ(binop_to_exec_op(5), EXEC_MOD);
    EXPECT_EQ(binop_to_exec_op(6), EXEC_EQ);
    EXPECT_EQ(binop_to_exec_op(7), EXEC_LT);
    EXPECT_EQ(binop_to_exec_op(8), EXEC_GT);
    EXPECT_EQ(binop_to_exec_op(9), EXEC_NE);
    EXPECT_EQ(binop_to_exec_op(10), EXEC_LE);
    EXPECT_EQ(binop_to_exec_op(11), EXEC_GE);
    EXPECT_EQ(binop_to_exec_op(12), EXEC_IN);
    EXPECT_EQ(binop_to_exec_op(13), EXEC_NOT_IN);
    EXPECT_EQ(binop_to_exec_op(14), EXEC_IS);
    EXPECT_EQ(binop_to_exec_op(15), EXEC_IS_NOT);
    EXPECT_EQ(binop_to_exec_op(16), EXEC_FLOORDIV);
    EXPECT_EQ(binop_to_exec_op(17), EXEC_POW);
    EXPECT_EQ(binop_to_exec_op(18), EXEC_LSHIFT);
    EXPECT_EQ(binop_to_exec_op(19), EXEC_RSHIFT);
    EXPECT_EQ(binop_to_exec_op(20), EXEC_BITAND);
    EXPECT_EQ(binop_to_exec_op(21), EXEC_BITOR);
    EXPECT_EQ(binop_to_exec_op(22), EXEC_BITXOR);
    EXPECT_EQ(binop_to_exec_op(23), EXEC_IADD);
    EXPECT_EQ(binop_to_exec_op(24), EXEC_ISUB);
    EXPECT_EQ(binop_to_exec_op(25), EXEC_IMUL);
    EXPECT_EQ(binop_to_exec_op(26), EXEC_ITRUEDIV);
    EXPECT_EQ(binop_to_exec_op(27), EXEC_IFLOORDIV);
    EXPECT_EQ(binop_to_exec_op(28), EXEC_IMOD);
    EXPECT_EQ(binop_to_exec_op(29), EXEC_IPOW);
    EXPECT_EQ(binop_to_exec_op(30), EXEC_ILSHIFT);
    EXPECT_EQ(binop_to_exec_op(31), EXEC_IRSHIFT);
    EXPECT_EQ(binop_to_exec_op(32), EXEC_IAND);
    EXPECT_EQ(binop_to_exec_op(33), EXEC_IOR);
    EXPECT_EQ(binop_to_exec_op(34), EXEC_IXOR);
}

TEST(ExecIrTest, BinopToExecOpInvalidIdsFallBackToBadOp) {
    EXPECT_EQ(binop_to_exec_op(-100), EXEC_OP_BAD);
    EXPECT_EQ(binop_to_exec_op(-1), EXEC_OP_BAD);
    EXPECT_EQ(binop_to_exec_op(0), EXEC_OP_BAD);
    EXPECT_EQ(binop_to_exec_op(35), EXEC_OP_BAD);
    EXPECT_EQ(binop_to_exec_op(999999), EXEC_OP_BAD);
}

TEST(ExecIrTest, OpcodeAndLayoutInvariants) {
    EXPECT_EQ(CORE_NOP, 0);
    EXPECT_EQ(CORE_PUSH_STR, 15);
    EXPECT_EQ(CORE_UNARY_INVERT, 34);
    EXPECT_EQ(CORE_HALT, 48);
    EXPECT_EQ(kMaxCoreOpcode, CORE_HALT);
    EXPECT_LT(static_cast<int>(EXEC_OP_COUNT), 256);

    // Closure flag bits must be mutually disjoint powers of two.
    EXPECT_EQ(kClosureFlagVarargs & kClosureFlagKwargs, 0);
    EXPECT_EQ(kClosureFlagVarargs & kClosureFlagLegacy, 0);
    EXPECT_EQ(kClosureFlagKwargs & kClosureFlagLegacy, 0);
    EXPECT_GT(kDenseTableLimit, 0);
    EXPECT_GT(kMaxPreallocLocals, 0u);

    EXPECT_EQ(sizeof(ExecInstr), 16u);
    EXPECT_EQ(alignof(ExecInstr), 16u);
    EXPECT_TRUE(std::is_trivially_copyable_v<ExecInstr>);
}

}  // namespace
