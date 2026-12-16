#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "sp_standalone_vm.hpp"

namespace {

TEST(StandaloneVMTest, AssembleEncodeDecodeRoundTripAndUtf8) {
    const std::string asm_src =
        ".name msg=0\n"
        "PUSH_STR \"hello 世界 🚀\\n\"\n"
        "STORE_GLOBAL msg\n"
        "LOAD_GLOBAL msg\n"
        "CALL_BUILTIN 0 1\n"
        "STACK 3\n"
        "PUSH_INT 42\n"
        "HALT\n";

    sp::IrProgram p1 = sp::assemble_spasm(asm_src);
    const std::string sp_src = sp::encode_sp(p1, true);
    sp::IrProgram p2 = sp::decode_sp(sp_src);
    ASSERT_EQ(p1.instrs.size(), p2.instrs.size());
    EXPECT_EQ(p2.names.at("msg"), 0);
    EXPECT_EQ(p2.instrs[0].str_payload, "hello 世界 🚀\n");

    const std::string dis = sp::disassemble_spasm(p2);
    EXPECT_NE(dis.find(".name msg=0"), std::string::npos);
    EXPECT_NE(dis.find("; line="), std::string::npos);
    EXPECT_NE(dis.find("spaces="), std::string::npos);

    const std::string run_json = sp::vm_run_json(sp_src, "sp");
    EXPECT_NE(run_json.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(run_json.find("\"result\":\"42\""), std::string::npos);
    EXPECT_NE(run_json.find("hello 世界 🚀\\n\\n"), std::string::npos);
}

TEST(StandaloneVMTest, BigIntCompressionAndArithmetic) {
    const std::string asm_src =
        "PUSH_INT 123456789012345678901234567890\n"
        "PUSH_INT 10\n"
        "OP 3\n"
        "HALT\n";

    const std::string run_asm = sp::vm_run_json(asm_src, "asm");
    EXPECT_NE(run_asm.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(run_asm.find("1234567890123456789012345678900"), std::string::npos);

    // Converting large PUSH_INT to .sp automatically compresses into MAX_LINE-safe ops.
    sp::IrProgram p = sp::assemble_spasm(asm_src);
    const std::string sp_src = sp::encode_sp(p, true, true);
    const std::string run_sp = sp::vm_run_json(sp_src, "sp");
    EXPECT_NE(run_sp.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(run_sp.find("1234567890123456789012345678900"), std::string::npos);
}

TEST(StandaloneVMTest, ClosuresTryFinallyAndStackOps) {
    // Iterative closure with cellified freevar + try/except/finally.
    const std::string asm_src =
        ".name acc=0\n"
        ".name out=1\n"
        "PUSH_INT 10\n"
        "PUSH_INT 20\n"
        "STACK 4\n"     // OVER -> [10, 20, 10]
        "STACK 5\n"     // ROT  -> [20, 10, 10]
        "OP 1\n"        // 10 + 10 = 20 -> [20, 20]
        "OP 1\n"        // 20 + 20 = 40
        "STORE_GLOBAL acc\n"
        "TRY L_catch L_finally\n"
        "PUSH_STR \"boom\"\n"
        "RAISE\n"
        "END_TRY\n"
        ".label L_catch\n"
        "LOAD_GLOBAL acc\n"
        "PUSH_INT 2\n"
        "OP 1\n"
        "STORE_GLOBAL acc\n"
        "END_TRY\n"
        ".label L_finally\n"
        "LOAD_GLOBAL acc\n"
        "PUSH_INT 100\n"
        "OP 1\n"
        "STORE_GLOBAL out\n"
        "END_TRY\n"
        "LOAD_GLOBAL out\n"
        "HALT\n";

    const std::string res = sp::vm_run_json(asm_src, "asm");
    EXPECT_NE(res.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(res.find("\"result\":\"142\""), std::string::npos);
}

TEST(StandaloneVMTest, TraceSchemaAndTruncation) {
    const std::string asm_src =
        ".label loop\n"
        "JMP loop\n"
        "HALT\n";
    const std::string trace_json = sp::vm_trace_json(asm_src, "asm", 5);
    EXPECT_NE(trace_json.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(trace_json.find("\"truncated\":true"), std::string::npos);
    EXPECT_NE(trace_json.find("\"step\":4"), std::string::npos);
    EXPECT_EQ(trace_json.find("\"step\":5"), std::string::npos);

    const std::string run_json = sp::vm_run_json(asm_src, "asm", 25);
    EXPECT_NE(run_json.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(run_json.find("StepLimitError"), std::string::npos);
}

TEST(StandaloneVMTest, FallbackSignalsForLegacyV0AndRegex) {
    // Legacy v0 .sp (first line does not have 55 spaces).
    const std::string v0_sp = " \n  \n";
    const std::string r1 = sp::vm_run_json(v0_sp, "sp");
    EXPECT_NE(r1.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(r1.find("\"fallback_reason\":\"legacy_v0\""), std::string::npos);

    // `import re` -> unsupported_module:re
    const std::string re_asm = "IMPORT 3\nHALT\n";
    const std::string r2 = sp::vm_run_json(re_asm, "asm");
    EXPECT_NE(r2.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(r2.find("\"fallback_reason\":\"unsupported_module:re\""), std::string::npos);

    // `import os` -> unsupported_module:os
    const std::string os_asm = "IMPORT 2\nHALT\n";
    const std::string r3 = sp::vm_trace_json(os_asm, "asm", 100);
    EXPECT_NE(r3.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(r3.find("\"fallback_reason\":\"unsupported_module:os\""), std::string::npos);
}

TEST(StandaloneVMTest, StdModuleAndCyclicHeapTraceSafety) {
    const std::string asm_src =
        ".name a=0\n"
        "BUILD_LIST 0\n"
        "STORE_GLOBAL a\n"
        "LOAD_GLOBAL a\n"
        "LOAD_GLOBAL a\n"
        "CALL_METHOD append 1\n"
        "STACK 3\n"
        "IMPORT 5\n"
        "PUSH_INT 4\n"
        "PUSH_INT 7\n"
        "CALL_METHOD IntArray 2\n"
        "HALT\n";
    const std::string tr = sp::vm_trace_json(asm_src, "asm", 100);
    EXPECT_NE(tr.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(tr.find("[[...]]"), std::string::npos);
    EXPECT_NE(tr.find("IntArray([7, 7, 7, 7])"), std::string::npos);
}

}  // namespace
