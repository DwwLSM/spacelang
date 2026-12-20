#pragma once

#include <cstddef>
#include <cstdint>

namespace spacelang {

// v1 Core IR opcodes (loaded from Python Program).
enum CoreOpcode : std::uint8_t {
    CORE_NOP = 0,
    CORE_PUSH_INT = 1,
    CORE_LOAD_LOCAL = 2,
    CORE_STORE_LOCAL = 3,
    CORE_LOAD_GLOBAL = 4,
    CORE_STORE_GLOBAL = 5,
    CORE_OP = 6,
    CORE_CALL_USER = 7,
    CORE_CALL_BUILTIN = 8,
    CORE_CALL_METHOD = 9,
    CORE_JMP = 10,
    CORE_JZ = 11,
    CORE_JNZ = 12,
    CORE_STACK = 13,
    CORE_INDEX = 14,
    CORE_PUSH_STR = 15,
    CORE_RET = 16,
    CORE_DEF = 17,
    CORE_PUSH_NONE = 18,
    CORE_GET_ATTR = 19,
    CORE_STORE_ATTR = 20,
    CORE_STORE_INDEX = 21,
    CORE_GET_ITER = 22,
    CORE_FOR_ITER = 23,
    CORE_BUILD_LIST = 24,
    CORE_BUILD_TUPLE = 25,
    CORE_BUILD_DICT = 26,
    CORE_BUILD_SET = 27,
    CORE_BUILD_SLICE = 28,
    CORE_CONCAT = 29,
    CORE_UNPACK_SEQUENCE = 30,
    CORE_LIST_EXTEND = 31,
    CORE_DICT_MERGE = 32,
    CORE_DICT_UPDATE = 33,
    CORE_UNARY_INVERT = 34,
    CORE_CALL_OBJ = 35,
    CORE_CALL_OBJ_KW = 36,
    CORE_CALL_OBJ_EX = 37,
    CORE_CALL_BUILTIN_KW = 38,
    CORE_CALL_BUILTIN_EX = 39,
    CORE_MAKE_CLOSURE = 40,
    CORE_CELLIFY = 41,
    CORE_LOAD_CELL_REF = 42,
    CORE_LOAD_DEREF = 43,
    CORE_IMPORT = 44,
    CORE_TRY = 45,
    CORE_END_TRY = 46,
    CORE_RAISE = 47,
    CORE_HALT = 48,
};

// Lowered internal 16-byte execution opcodes.
enum ExecOp : std::uint8_t {
    EXEC_NOP = 0,
    EXEC_HALT,
    EXEC_DEF,

    EXEC_PUSH_INT,
    EXEC_PUSH_NONE,
    EXEC_PUSH_STR,
    EXEC_DUP,
    EXEC_SWAP,
    EXEC_DROP,
    EXEC_OVER,
    EXEC_ROT,
    EXEC_STACK_BAD,

    EXEC_LOAD_LOCAL,
    EXEC_STORE_LOCAL,
    EXEC_LOAD_GLOBAL,
    EXEC_STORE_GLOBAL,

    EXEC_ADD,
    EXEC_SUB,
    EXEC_MUL,
    EXEC_TRUEDIV,
    EXEC_MOD,
    EXEC_EQ,
    EXEC_LT,
    EXEC_GT,
    EXEC_NE,
    EXEC_LE,
    EXEC_GE,
    EXEC_IN,
    EXEC_NOT_IN,
    EXEC_IS,
    EXEC_IS_NOT,
    EXEC_FLOORDIV,
    EXEC_POW,
    EXEC_LSHIFT,
    EXEC_RSHIFT,
    EXEC_BITAND,
    EXEC_BITOR,
    EXEC_BITXOR,
    EXEC_IADD,
    EXEC_ISUB,
    EXEC_IMUL,
    EXEC_ITRUEDIV,
    EXEC_IFLOORDIV,
    EXEC_IMOD,
    EXEC_IPOW,
    EXEC_ILSHIFT,
    EXEC_IRSHIFT,
    EXEC_IAND,
    EXEC_IOR,
    EXEC_IXOR,
    EXEC_OP_BAD,
    EXEC_UNARY_INVERT,

    EXEC_JMP,
    EXEC_JZ,
    EXEC_JNZ,

    EXEC_CALL_USER,
    EXEC_CALL_BUILTIN,
    EXEC_CALL_BUILTIN_KW,
    EXEC_CALL_BUILTIN_EX,
    EXEC_CALL_METHOD,
    EXEC_CALL_OBJ,
    EXEC_CALL_OBJ_KW,
    EXEC_CALL_OBJ_EX,
    EXEC_RET,

    EXEC_GET_ATTR,
    EXEC_STORE_ATTR,
    EXEC_INDEX,
    EXEC_STORE_INDEX,
    EXEC_GET_ITER,
    EXEC_FOR_ITER,
    EXEC_BUILD_LIST,
    EXEC_BUILD_TUPLE,
    EXEC_BUILD_DICT,
    EXEC_BUILD_SET,
    EXEC_BUILD_SLICE,
    EXEC_CONCAT,
    EXEC_UNPACK_SEQUENCE,
    EXEC_LIST_EXTEND,
    EXEC_DICT_MERGE,
    EXEC_DICT_UPDATE,

    EXEC_MAKE_CLOSURE,
    EXEC_CELLIFY,
    EXEC_LOAD_CELL_REF,
    EXEC_LOAD_DEREF,
    EXEC_IMPORT,
    EXEC_TRY,
    EXEC_END_TRY,
    EXEC_RAISE,

    // Unsandboxed-only fused fast-path opcodes
    EXEC_FOR_RANGE_INIT,
    EXEC_FOR_RANGE_NEXT,
    EXEC_FOR_RANGE_NEXT_LOCAL,
    EXEC_FOR_RANGE_NEXT_GLOBAL,
    EXEC_LOCAL_IMM_LT_JZ,
    EXEC_LOCAL_IMM_LE_JZ,
    EXEC_LOCAL_IMM_EQ_JZ,
    EXEC_LOCAL_IMM_SUB,
    EXEC_LOCAL_IMM_ADD,
    EXEC_LOCAL_IMM_MUL,
    EXEC_LOCAL_LOCAL_ADD_STORE,
    EXEC_GLOBAL_IMM_MUL,
    EXEC_GLOBAL_IMM_ADD,
    EXEC_ADD_STORE_GLOBAL,

    EXEC_OP_COUNT
};

constexpr std::int64_t kMaxCoreOpcode = CORE_HALT;
constexpr std::int64_t kClosureFlagVarargs = 1;
constexpr std::int64_t kClosureFlagKwargs = 2;
constexpr std::int64_t kClosureFlagLegacy = 4;
constexpr std::int64_t kDenseTableLimit = 65536;
constexpr std::size_t kMaxPreallocLocals = 4096;

inline ExecOp binop_to_exec_op(std::int64_t op_id) noexcept {
    switch (op_id) {
        case 1: return EXEC_ADD;
        case 2: return EXEC_SUB;
        case 3: return EXEC_MUL;
        case 4: return EXEC_TRUEDIV;
        case 5: return EXEC_MOD;
        case 6: return EXEC_EQ;
        case 7: return EXEC_LT;
        case 8: return EXEC_GT;
        case 9: return EXEC_NE;
        case 10: return EXEC_LE;
        case 11: return EXEC_GE;
        case 12: return EXEC_IN;
        case 13: return EXEC_NOT_IN;
        case 14: return EXEC_IS;
        case 15: return EXEC_IS_NOT;
        case 16: return EXEC_FLOORDIV;
        case 17: return EXEC_POW;
        case 18: return EXEC_LSHIFT;
        case 19: return EXEC_RSHIFT;
        case 20: return EXEC_BITAND;
        case 21: return EXEC_BITOR;
        case 22: return EXEC_BITXOR;
        case 23: return EXEC_IADD;
        case 24: return EXEC_ISUB;
        case 25: return EXEC_IMUL;
        case 26: return EXEC_ITRUEDIV;
        case 27: return EXEC_IFLOORDIV;
        case 28: return EXEC_IMOD;
        case 29: return EXEC_IPOW;
        case 30: return EXEC_ILSHIFT;
        case 31: return EXEC_IRSHIFT;
        case 32: return EXEC_IAND;
        case 33: return EXEC_IOR;
        case 34: return EXEC_IXOR;
        default: return EXEC_OP_BAD;
    }
}

}  // namespace spacelang
