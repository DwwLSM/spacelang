#include <gtest/gtest.h>

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>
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
    EXPECT_EQ(dis.find("; line="), std::string::npos);
    EXPECT_EQ(dis.find("spaces="), std::string::npos);
    const std::string annotated = sp::disassemble_spasm(p2, true);
    EXPECT_NE(annotated.find("; line="), std::string::npos);
    EXPECT_NE(annotated.find("spaces="), std::string::npos);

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

TEST(StandaloneVMTest, StreamingTraceSessionDeterminismCyclesAndPiLimit) {
    // 1. Deterministic PRNG + canonical heap ref IDs across forward & backward scrubs,
    //    including a self-referential cyclic list so repeated backward replays exercise break_all_cycles().
    const std::string asm_src =
        ".name xs=0\n"
        ".name r1=1\n"
        ".name r2=2\n"
        "BUILD_LIST 0\n"
        "STORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\n"
        "LOAD_GLOBAL xs\n"
        "CALL_METHOD append 1\n"
        "STACK 3\n"
        "IMPORT 1\n"
        "PUSH_INT 1\n"
        "PUSH_INT 1000000\n"
        "CALL_METHOD randint 2\n"
        "STORE_GLOBAL r1\n"
        "LOAD_GLOBAL random\n"
        "PUSH_INT 1\n"
        "PUSH_INT 1000000\n"
        "CALL_METHOD randint 2\n"
        "STORE_GLOBAL r2\n"
        "LOAD_GLOBAL r1\n"
        "LOAD_GLOBAL r2\n"
        "OP 1\n"
        "CALL_BUILTIN 0 1\n"
        "STACK 3\n"
        "HALT\n";

    const std::string opened = sp::vm_trace_open_json(asm_src, "asm", sp::DEFAULT_TRACE_MAX_STEPS, 424242U);
    EXPECT_NE(opened.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(opened.find("\"truncated\":false"), std::string::npos);

    // Extract session_id
    const auto sid_pos = opened.find("\"session_id\":");
    EXPECT_NE(sid_pos, std::string::npos);
    if (sid_pos == std::string::npos) return;
    const std::uint64_t sid = std::stoull(opened.substr(sid_pos + 13));

    const std::string s5_fwd = sp::vm_trace_step_json(sid, 5);
    const std::string s12_fwd = sp::vm_trace_step_json(sid, 12);
    const std::string s17_fwd = sp::vm_trace_step_json(sid, 17);
    // Scrub backward and forward repeatedly -> step payloads must be 100% byte-identical,
    // and backward replays must populate the 32-step prefetch window!
    const std::string s5_back = sp::vm_trace_step_json(sid, 5);
    const std::string s17_again = sp::vm_trace_step_json(sid, 17);
    const std::string s12_back = sp::vm_trace_step_json(sid, 12);

    auto extract_step = [](const std::string& resp) -> std::string {
        const auto a = resp.find("\"step\":");
        const auto b = resp.find(",\"prefetch\":");
        return (a != std::string::npos && b != std::string::npos && b > a) ? resp.substr(a, b - a) : resp;
    };
    EXPECT_EQ(extract_step(s5_fwd), extract_step(s5_back));
    EXPECT_EQ(extract_step(s12_fwd), extract_step(s12_back));
    EXPECT_EQ(extract_step(s17_fwd), extract_step(s17_again));
    // Backward seek to step 5 prefetches steps 0..4 in the same replay pass.
    EXPECT_NE(s5_back.find("\"prefetch\":[{\"step\":0"), std::string::npos);
    EXPECT_NE(s5_back.find("\"step\":4"), std::string::npos);
    // Canonical heap ref ID is deterministic ("1") and self-referential ("refs":["1"]).
    EXPECT_NE(s17_fwd.find("\"ref\":\"1\""), std::string::npos);
    EXPECT_NE(s17_fwd.find("\"refs\":[\"1\"]"), std::string::npos);
    EXPECT_EQ(sp::vm_trace_close_json(), "{\"ok\":true}");

    // 2. Pi-scale 3,141,592-step infinite loop session truncates cleanly at exactly 3,141,592 steps
    //    and supports fast forward/backward seeking with 32-step backward prefetch.
    const std::string inf_asm = ".label loop\nJMP loop\nHALT\n";
    const std::string pi_open = sp::vm_trace_open_json(inf_asm, "asm", 0ULL, 1ULL);
    EXPECT_NE(pi_open.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(pi_open.find("\"total_steps\":3141592"), std::string::npos);
    EXPECT_NE(pi_open.find("\"truncated\":true"), std::string::npos);
    const auto sid2_pos = pi_open.find("\"session_id\":");
    EXPECT_NE(sid2_pos, std::string::npos);
    if (sid2_pos == std::string::npos) return;
    const std::uint64_t sid2 = std::stoull(pi_open.substr(sid2_pos + 13));
    const std::string last_step = sp::vm_trace_step_json(sid2, 3141591);
    EXPECT_NE(last_step.find("\"step\":3141591"), std::string::npos);
    const std::string back_step = sp::vm_trace_step_json(sid2, 50);
    EXPECT_NE(back_step.find("\"step\":50"), std::string::npos);
    EXPECT_NE(back_step.find("\"step\":19"), std::string::npos);  // 50 - 31 == 19 prefetched!
    EXPECT_EQ(sp::vm_trace_close_json(), "{\"ok\":true}");

    // 3. Uncaught error records the failing step so user can inspect exact crash site.
    const std::string crash_asm = "PUSH_INT 1\nPUSH_INT 0\nOP 16\nHALT\n";
    const std::string crash_open = sp::vm_trace_open_json(crash_asm, "asm", 1000, 1);
    EXPECT_NE(crash_open.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(crash_open.find("\"total_steps\":3"), std::string::npos);
    const auto sid3_pos = crash_open.find("\"session_id\":");
    EXPECT_NE(sid3_pos, std::string::npos);
    if (sid3_pos == std::string::npos) return;
    const std::uint64_t sid3 = std::stoull(crash_open.substr(sid3_pos + 13));
    const std::string err_step = sp::vm_trace_step_json(sid3, 2);
    EXPECT_NE(err_step.find("\"opcode\":\"OP\""), std::string::npos);
    EXPECT_NE(err_step.find("division"), std::string::npos);
    EXPECT_EQ(sp::vm_trace_close_json(), "{\"ok\":true}");

    // 4. Fast run error preserves executed step count (both runtime errors and StepLimitError).
    const std::string crash_run = sp::vm_run_json(crash_asm, "asm", 1000);
    EXPECT_NE(crash_run.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(crash_run.find("\"steps\":3"), std::string::npos);
    const std::string limit_run = sp::vm_run_json(inf_asm, "asm", 75);
    EXPECT_NE(limit_run.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(limit_run.find("\"steps\":75"), std::string::npos);
}

TEST(StandaloneVMTest, ConcurrentMultiThreadedCyclicWorkloads) {
    // Cyclic list + cyclic dict created and torn down concurrently across threads;
    // thread-local cycle tracking guarantees zero races, leaks, or cross-thread UAF.
    const std::string cyclic_asm =
        ".name xs=0\n"
        ".name dm=1\n"
        ".name i=2\n"
        "BUILD_LIST 0\n"
        "STORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\n"
        "LOAD_GLOBAL xs\n"
        "CALL_METHOD append 1\n"
        "STACK 3\n"
        "BUILD_DICT 0\n"
        "STORE_GLOBAL dm\n"
        "LOAD_GLOBAL xs\n"
        "LOAD_GLOBAL dm\n"
        "PUSH_STR \"self\"\n"
        "STORE_INDEX\n"
        "PUSH_INT 0\n"
        "STORE_GLOBAL i\n"
        ".label loop\n"
        "LOAD_GLOBAL i\n"
        "PUSH_INT 12\n"
        "OP 7\n"
        "JZ done\n"
        "LOAD_GLOBAL xs\n"
        "LOAD_GLOBAL i\n"
        "CALL_METHOD append 1\n"
        "STACK 3\n"
        "LOAD_GLOBAL i\n"
        "PUSH_INT 1\n"
        "OP 23\n"
        "STORE_GLOBAL i\n"
        "JMP loop\n"
        ".label done\n"
        "LOAD_GLOBAL xs\n"
        "CALL_BUILTIN 2 1\n"
        "CALL_BUILTIN 0 1\n"
        "STACK 3\n"
        "HALT\n";

    constexpr int kThreads = 6;
    constexpr int kIters = 15;
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int tid = 0; tid < kThreads; ++tid) {
        workers.emplace_back([&, tid]() {
            for (int iter = 0; iter < kIters; ++iter) {
                const std::string run_res = sp::vm_run_json(cyclic_asm, "asm", 5000);
                if (run_res.find("\"ok\":true") == std::string::npos
                    || run_res.find("\"output\":\"13\\n\"") == std::string::npos) {
                    failures.fetch_add(1);
                }
                if (sp::cycle_live_count() != 0) {
                    failures.fetch_add(1);
                }
                if ((iter + tid) % 3 == 0) {
                    const std::string tr_res = sp::vm_trace_json(cyclic_asm, "asm", 500);
                    if (tr_res.find("\"ok\":true") == std::string::npos
                        || tr_res.find("\"output\":\"13\\n\"") == std::string::npos) {
                        failures.fetch_add(1);
                    }
                    if (sp::cycle_live_count() != 0) {
                        failures.fetch_add(1);
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    EXPECT_EQ(failures.load(), 0);
    EXPECT_EQ(sp::cycle_live_count(), 0U);
}

TEST(StandaloneVMTest, PreAllocationMaxSeqLenAndBoundMethodCeiling) {
    auto run_with_limit = [](const std::string& asm_src, std::size_t max_seq) -> sp::VmRunResult {
        sp::RuntimeGuard guard;
        sp::VmConfig cfg;
        cfg.max_steps = 10000;
        cfg.max_seq_len = max_seq;
        sp::BigIntLimitsGuard bi_guard(cfg.max_int_bits, cfg.max_str_digits);
        std::string out_buf;
        sp::StdoutCaptureGuard io_guard(&out_buf, cfg.max_output_chars);
        sp::IrProgram prog = sp::assemble_spasm(asm_src);
        sp::StandaloneVM vm(prog, cfg);
        sp::VmRunResult res;
        try {
            res.return_value = vm.run_fast(&out_buf);
            res.steps = vm.steps;
            res.ok = true;
            res.output = std::move(out_buf);
        } catch (const sp::Error& err) {
            res.ok = false;
            res.error = err.what();
        }
        return res;
    };

    // 1. lst.extend(lst) exceeds max_seq_len=6 (4 + 4 = 8 > 6)
    const std::string extend_self =
        ".name xs=0\n"
        "PUSH_INT 1\nPUSH_INT 2\nPUSH_INT 3\nPUSH_INT 4\nBUILD_LIST 4\nSTORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\nLOAD_GLOBAL xs\nCALL_METHOD extend 1\nSTACK 3\nHALT\n";
    auto r_ext = run_with_limit(extend_self, 6);
    EXPECT_FALSE(r_ext.ok);
    EXPECT_NE(r_ext.error.find("resource_limit"), std::string::npos);

    // 2. lst.insert(0, 99) at max_seq_len=4 rejects before inserting
    const std::string insert_over =
        ".name xs=0\n"
        "PUSH_INT 1\nPUSH_INT 2\nPUSH_INT 3\nPUSH_INT 4\nBUILD_LIST 4\nSTORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\nPUSH_INT 0\nPUSH_INT 99\nCALL_METHOD insert 2\nSTACK 3\nHALT\n";
    auto r_ins = run_with_limit(insert_over, 4);
    EXPECT_FALSE(r_ins.ok);
    EXPECT_NE(r_ins.error.find("resource_limit"), std::string::npos);

    // 3. d.update(d2) rejects before adding keys past max_seq_len=3
    const std::string dict_upd_over =
        ".name d1=0\n.name d2=1\n"
        "PUSH_INT 1\nPUSH_INT 10\nPUSH_INT 2\nPUSH_INT 20\nBUILD_DICT 2\nSTORE_GLOBAL d1\n"
        "PUSH_INT 3\nPUSH_INT 30\nPUSH_INT 4\nPUSH_INT 40\nBUILD_DICT 2\nSTORE_GLOBAL d2\n"
        "LOAD_GLOBAL d1\nLOAD_GLOBAL d2\nCALL_METHOD update 1\nSTACK 3\nHALT\n";
    auto r_du = run_with_limit(dict_upd_over, 3);
    EXPECT_FALSE(r_du.ok);
    EXPECT_NE(r_du.error.find("resource_limit"), std::string::npos);

    // 4. LIST_EXTEND, DICT_MERGE, DICT_UPDATE all enforce pre-allocation max_seq_len
    const std::string list_extend_op =
        ".name xs=0\n"
        "PUSH_INT 1\nPUSH_INT 2\nPUSH_INT 3\nBUILD_LIST 3\nSTORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\nLOAD_GLOBAL xs\nLIST_EXTEND\nHALT\n";
    auto r_le = run_with_limit(list_extend_op, 4);
    EXPECT_FALSE(r_le.ok);
    EXPECT_NE(r_le.error.find("resource_limit"), std::string::npos);

    const std::string dict_merge_op =
        "PUSH_STR \"a\"\nPUSH_INT 1\nPUSH_STR \"b\"\nPUSH_INT 2\nBUILD_DICT 2\n"
        "PUSH_STR \"c\"\nPUSH_INT 3\nPUSH_STR \"d\"\nPUSH_INT 4\nBUILD_DICT 2\n"
        "DICT_MERGE\nHALT\n";
    auto r_dm = run_with_limit(dict_merge_op, 3);
    EXPECT_FALSE(r_dm.ok);
    EXPECT_NE(r_dm.error.find("resource_limit"), std::string::npos);

    const std::string dict_update_op =
        "PUSH_INT 1\nPUSH_INT 1\nPUSH_INT 2\nPUSH_INT 2\nBUILD_DICT 2\n"
        "PUSH_INT 3\nPUSH_INT 3\nPUSH_INT 4\nPUSH_INT 4\nBUILD_DICT 2\n"
        "DICT_UPDATE\nHALT\n";
    auto r_duo = run_with_limit(dict_update_op, 3);
    EXPECT_FALSE(r_duo.ok);
    EXPECT_NE(r_duo.error.find("resource_limit"), std::string::npos);

    // 5. Bound-method trampoline propagates custom VmConfig::max_seq_len (both GET_ATTR and getattr)
    const std::string bound_append =
        ".name xs=0\n.name f=1\n"
        "PUSH_INT 1\nPUSH_INT 2\nPUSH_INT 3\nBUILD_LIST 3\nSTORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\nGET_ATTR append\nSTORE_GLOBAL f\n"
        "LOAD_GLOBAL f\nPUSH_INT 4\nCALL_OBJ 1\nSTACK 3\nHALT\n";
    auto r_ba = run_with_limit(bound_append, 3);
    EXPECT_FALSE(r_ba.ok);
    EXPECT_NE(r_ba.error.find("resource_limit"), std::string::npos);

    const std::string getattr_append =
        ".name xs=0\n.name f=1\n"
        "PUSH_INT 1\nPUSH_INT 2\nPUSH_INT 3\nBUILD_LIST 3\nSTORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\nPUSH_STR \"append\"\nCALL_BUILTIN 11 2\nSTORE_GLOBAL f\n"
        "LOAD_GLOBAL f\nPUSH_INT 4\nCALL_OBJ 1\nSTACK 3\nHALT\n";
    auto r_ga = run_with_limit(getattr_append, 3);
    EXPECT_FALSE(r_ga.ok);
    EXPECT_NE(r_ga.error.find("resource_limit"), std::string::npos);

    // 6. In-place list *= 1000000000 rejects before allocating
    const std::string imul_bomb =
        ".name xs=0\n"
        "PUSH_INT 1\nBUILD_LIST 1\nSTORE_GLOBAL xs\n"
        "LOAD_GLOBAL xs\nPUSH_INT 1000000000\nOP 25\nSTORE_GLOBAL xs\nHALT\n";
    auto r_imul = run_with_limit(imul_bomb, 8);
    EXPECT_FALSE(r_imul.ok);
    EXPECT_NE(r_imul.error.find("resource_limit"), std::string::npos);
}

TEST(StandaloneVMTest, ContainerNanEqualityAndMembershipParity) {
    sp::RuntimeGuard guard;
    const sp::Value nan_v = sp::Value::from_float(std::numeric_limits<double>::quiet_NaN());

    // Direct scalar NaN comparison stays strictly IEEE-754.
    EXPECT_FALSE(sp::truthy(sp::binop(6, nan_v, nan_v)));  // nan == nan -> False
    EXPECT_TRUE(sp::truthy(sp::binop(9, nan_v, nan_v)));   // nan != nan -> True

    // Container equality treats unboxed NaN elements as equal across List/Tuple/Set/Dict.
    const sp::Value l1 = sp::make_list({nan_v});
    const sp::Value l2 = sp::make_list({nan_v});
    EXPECT_TRUE(sp::truthy(sp::binop(6, l1, l2)));
    EXPECT_FALSE(sp::truthy(sp::binop(9, l1, l2)));

    const sp::Value t1 = sp::make_tuple({nan_v});
    const sp::Value t2 = sp::make_tuple({nan_v});
    EXPECT_TRUE(sp::truthy(sp::binop(6, t1, t2)));

    const sp::Value d1 = sp::make_dict();
    sp::dict_set_val(d1, sp::make_str("a"), nan_v);
    const sp::Value d2 = sp::make_dict();
    sp::dict_set_val(d2, sp::make_str("a"), nan_v);
    EXPECT_TRUE(sp::truthy(sp::binop(6, d1, d2)));

    const sp::Value dk1 = sp::make_dict();
    sp::dict_set_val(dk1, nan_v, sp::Value::from_int(1));
    const sp::Value dk2 = sp::make_dict();
    sp::dict_set_val(dk2, nan_v, sp::Value::from_int(1));
    EXPECT_TRUE(sp::truthy(sp::binop(6, dk1, dk2)));

    const sp::Value s1 = sp::make_set_from({nan_v});
    const sp::Value s2 = sp::make_set_from({nan_v});
    EXPECT_TRUE(sp::truthy(sp::binop(6, s1, s2)));

    // Membership (`in` / `not in`) and search methods agree with container equality.
    EXPECT_TRUE(sp::truthy(sp::binop(12, nan_v, l1)));
    EXPECT_FALSE(sp::truthy(sp::binop(13, nan_v, l1)));
    EXPECT_TRUE(sp::truthy(sp::binop(12, nan_v, t1)));
    EXPECT_TRUE(sp::truthy(sp::binop(12, nan_v, s1)));
    EXPECT_FALSE(sp::truthy(sp::binop(13, nan_v, s1)));
    EXPECT_TRUE(sp::truthy(sp::binop(12, nan_v, dk1)));
    EXPECT_FALSE(sp::truthy(sp::binop(13, nan_v, dk1)));

    const sp::Value st = sp::make_set_from({t1});
    EXPECT_TRUE(sp::truthy(sp::binop(12, t2, st)));

    EXPECT_EQ(sp::as_i64(sp::call_method(l1, "count", {nan_v})), 1);
    EXPECT_EQ(sp::as_i64(sp::call_method(l1, "index", {nan_v})), 0);
    EXPECT_EQ(sp::as_i64(sp::detail::vm_call_method(t1, "count", {nan_v}, 100)), 1);
    EXPECT_EQ(sp::as_i64(sp::detail::vm_call_method(t1, "index", {nan_v}, 100)), 0);

    sp::Value l_rem = sp::make_list({nan_v, sp::Value::from_int(7)});
    sp::detail::vm_call_method(l_rem, "remove", {nan_v}, 100);
    EXPECT_EQ(sp::length_of(l_rem), 1u);
    EXPECT_EQ(sp::as_i64(sp::index_get(l_rem, sp::Value::from_int(0))), 7);
}

TEST(StandaloneVMTest, HostIoBoundaryCliArgsAndStrFormat) {
    // 1. Default VmConfig is strictly sandboxed: open() and sys.argv are disabled.
    const std::string open_asm =
        "PUSH_STR \"nonexistent_sandbox_probe.txt\"\n"
        "PUSH_STR \"r\"\n"
        "CALL_BUILTIN 10 2\n"
        "HALT\n";
    const std::string sandbox_open = sp::vm_run_json(open_asm, "asm");
    EXPECT_NE(sandbox_open.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(sandbox_open.find("disabled"), std::string::npos);

    const std::string sys_argv_asm =
        ".name argv=0\n"
        "IMPORT 4\n"
        "GET_ATTR argv\n"
        "HALT\n";
    const std::string sandbox_argv = sp::vm_run_json(sys_argv_asm, "asm");
    EXPECT_NE(sandbox_argv.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(sandbox_argv.find("argv"), std::string::npos);

    // 2. Trusted CLI config enables open(), __file__, __argv__, sys.argv, and global_is_nonzero().
    const auto tmp_file = std::filesystem::temp_directory_path() / "spacelang_wave3a_io_test.txt";
    std::string escaped_path;
    for (char ch : tmp_file.string()) {
        if (ch == '\\' || ch == '"') escaped_path.push_back('\\');
        escaped_path.push_back(ch);
    }
    const std::string cli_asm =
        ".name write=0\n"
        ".name close=1\n"
        ".name read=2\n"
        ".name f=3\n"
        ".name argv=4\n"
        ".name __file__=5\n"
        ".name __argv__=6\n"
        ".name BAD=7\n"
        ".name out=8\n"
        "PUSH_STR \"" + escaped_path + "\"\n"
        "PUSH_STR \"w\"\n"
        "CALL_BUILTIN 10 2\n"
        "STORE_GLOBAL f\n"
        "LOAD_GLOBAL f\n"
        "PUSH_STR \"wave3a-ok\"\n"
        "CALL_METHOD write 1\n"
        "STACK 3\n"
        "LOAD_GLOBAL f\n"
        "CALL_METHOD close 0\n"
        "STACK 3\n"
        "PUSH_STR \"" + escaped_path + "\"\n"
        "PUSH_STR \"r\"\n"
        "CALL_BUILTIN 10 2\n"
        "STORE_GLOBAL f\n"
        "LOAD_GLOBAL f\n"
        "CALL_METHOD read 0\n"
        "STORE_GLOBAL out\n"
        "LOAD_GLOBAL f\n"
        "CALL_METHOD close 0\n"
        "STACK 3\n"
        "PUSH_INT 1\n"
        "STORE_GLOBAL BAD\n"
        "IMPORT 4\n"
        "GET_ATTR argv\n"
        "LOAD_GLOBAL __argv__\n"
        "OP 14\n"
        "HALT\n";
    {
        sp::RuntimeGuard guard;
        sp::IrProgram prog = sp::assemble_spasm(cli_asm);
        sp::StandaloneVM vm(prog, sp::VmConfig::cli_trusted());
        vm.set_program_arguments("demo.sp", {"arg1", "arg2"});
        std::string captured;
        sp::StdoutCaptureGuard io(&captured);
        const sp::Value same_argv = vm.run_fast(&captured);
        EXPECT_TRUE(sp::truthy(same_argv));
        EXPECT_TRUE(vm.global_is_nonzero("BAD"));
        EXPECT_FALSE(vm.global_is_nonzero("MISSING"));
        // Verify file round-trip content via globals_list.
        bool saw_out = false;
        for (const auto& kv : vm.globals_list) {
            if (kv.first == "out") {
                EXPECT_EQ(sp::format_value(kv.second, false), "wave3a-ok");
                saw_out = true;
            }
        }
        EXPECT_TRUE(saw_out);
    }
    std::error_code ec;
    std::filesystem::remove(tmp_file, ec);

    // 3. str.format() supports {}, {0}, {!r}, {{}}, and rejects malformed specs cleanly.
    const sp::Value fmt_direct = sp::detail::vm_call_method(
        sp::make_str("{{k}}={} {!r}"),
        "format",
        {sp::Value::from_int(42), sp::make_str("hi")},
        1024
    );
    EXPECT_EQ(sp::format_value(fmt_direct, false), "{k}=42 'hi'");

    const std::string fmt_ok =
        ".name format=0\n"
        "PUSH_STR \"{{k}}={} {!r}\"\n"
        "PUSH_INT 42\n"
        "PUSH_STR \"hi\"\n"
        "CALL_METHOD format 2\n"
        "CALL_BUILTIN 0 1\n"
        "STACK 3\n"
        "HALT\n";
    const std::string fmt_res = sp::vm_run_json(fmt_ok, "asm");
    EXPECT_NE(fmt_res.find("\"ok\":true"), std::string::npos);
    EXPECT_NE(fmt_res.find("{k}=42 'hi'"), std::string::npos);

    const std::string fmt_bad =
        ".name format=0\n"
        "PUSH_STR \"{!\"\n"
        "PUSH_INT 1\n"
        "CALL_METHOD format 1\n"
        "HALT\n";
    const std::string fmt_bad_res = sp::vm_run_json(fmt_bad, "asm");
    EXPECT_NE(fmt_bad_res.find("\"ok\":false"), std::string::npos);
    EXPECT_NE(fmt_bad_res.find("bad format()"), std::string::npos);
}

TEST(StandaloneVMTest, AnnotatedLineOverflowFallsBackSafely) {
    // Oversized `; line=<digits>` annotation must not trigger signed integer overflow UB.
    const std::string asm_src =
        "PUSH_INT 42 ; line=99999999999999999999999 spaces=1,84\n"
        "HALT ; line=7 spaces=48\n"
        "PUSH_INT 2147483647 ; line=2147483647 spaces=1,10\n"
        "PUSH_INT 2147483648 ; line=2147483648 spaces=1,10\n"
        "HALT ; line=9 spaces=48\n";
    sp::IrProgram prog = sp::assemble_spasm(asm_src);
    ASSERT_EQ(prog.instrs.size(), 5u);
    EXPECT_EQ(prog.instrs[0].line, 1);  // fell back cleanly to 1-based source line
    EXPECT_EQ(prog.instrs[1].line, 7);
    EXPECT_EQ(prog.instrs[2].line, 2147483647);
    EXPECT_EQ(prog.instrs[3].line, 4);  // 32-bit overflow falls back to source line
    EXPECT_EQ(prog.instrs[4].line, 9);
}

TEST(StandaloneVMTest, MaxSeqLenOnStoreIndexJoinReplaceSetOpsAndZfill) {
    auto run_with_limit = [](const std::string& asm_src, std::size_t max_seq) -> sp::VmRunResult {
        sp::RuntimeGuard guard;
        sp::VmConfig cfg;
        cfg.max_steps = 10000;
        cfg.max_seq_len = max_seq;
        sp::BigIntLimitsGuard bi_guard(cfg.max_int_bits, cfg.max_str_digits);
        std::string out_buf;
        sp::StdoutCaptureGuard io_guard(&out_buf, cfg.max_output_chars);
        sp::IrProgram prog = sp::assemble_spasm(asm_src);
        sp::StandaloneVM vm(prog, cfg);
        sp::VmRunResult res;
        try {
            res.return_value = vm.run_fast(&out_buf);
            res.steps = vm.steps;
            res.ok = true;
            res.output = std::move(out_buf);
        } catch (const sp::Error& err) {
            res.ok = false;
            res.error = err.what();
        }
        return res;
    };

    // 1. STORE_INDEX dict insertion: updating existing keys works, inserting past max_seq_len aborts.
    {
        sp::RuntimeGuard guard;
        sp::Value d = sp::make_dict();
        for (int i = 0; i < 8; ++i) {
            sp::index_set(d, sp::Value::from_int(i), sp::Value::from_int(i), 8);
        }
        // Updating existing key at capacity is allowed.
        sp::index_set(d, sp::Value::from_int(0), sp::Value::from_int(99), 8);
        EXPECT_EQ(sp::as_dict(d).items.size(), 8u);
        // Inserting a 9th distinct key hits resource_limit.
        bool caught = false;
        try {
            sp::index_set(d, sp::Value::from_int(8), sp::Value::from_int(8), 8);
        } catch (const sp::Error& err) {
            caught = std::string(err.what()).find("resource_limit") != std::string::npos;
        }
        EXPECT_TRUE(caught);
    }

    // 2. STORE_INDEX via VM on dict and list slice replacement (step=1 and step!=1).
    {
        const std::string dict_src =
            "BUILD_DICT 0\n"
            "STORE_GLOBAL d\n"
            "PUSH_INT 0\n"
            "STORE_GLOBAL i\n"
            ".label loop\n"
            "LOAD_GLOBAL i\n"
            "PUSH_INT 12\n"
            "OP 7\n"
            "JZ done\n"
            "LOAD_GLOBAL i\n"
            "LOAD_GLOBAL d\n"
            "LOAD_GLOBAL i\n"
            "STORE_INDEX\n"
            "LOAD_GLOBAL i\n"
            "PUSH_INT 1\n"
            "OP 1\n"
            "STORE_GLOBAL i\n"
            "JMP loop\n"
            ".label done\n"
            "HALT\n";
        const auto res = run_with_limit(dict_src, 8);
        EXPECT_FALSE(res.ok);
        EXPECT_NE(res.error.find("resource_limit"), std::string::npos);
    }
    {
        sp::RuntimeGuard guard;
        // step=1 slice replacement exceeding max_seq_len (a[1:2] = range(20))
        sp::Value lst = sp::make_list({sp::Value::from_int(1), sp::Value::from_int(2), sp::Value::from_int(3)});
        sp::Value sl = sp::build_slice(sp::Value::from_int(1), sp::Value::from_int(2), sp::Value::nil());
        sp::Value big_range = sp::call_builtin(8, {sp::Value::from_int(20)});
        bool caught_step1 = false;
        try {
            sp::index_set(lst, sl, big_range, 8);
        } catch (const sp::Error& err) {
            caught_step1 = std::string(err.what()).find("resource_limit") != std::string::npos;
        }
        EXPECT_TRUE(caught_step1);

        // step=2 extended slice with huge iterable must fail with resource_limit before OOM.
        sp::Value sl2 = sp::build_slice(sp::Value::nil(), sp::Value::nil(), sp::Value::from_int(2));
        bool caught_step2 = false;
        try {
            sp::index_set(lst, sl2, big_range, 8);
        } catch (const sp::Error& err) {
            caught_step2 = std::string(err.what()).find("resource_limit") != std::string::npos;
        }
        EXPECT_TRUE(caught_step2);

        // In-bounds slice replacement still works cleanly.
        sp::Value small_repl = sp::make_list({sp::Value::from_int(10), sp::Value::from_int(20)});
        sp::index_set(lst, sl, small_repl, 8);
        EXPECT_EQ(sp::as_list(lst).items.size(), 4u);
    }

    // 3. str.join and str.replace (both empty and non-empty old) enforce max_seq_len.
    {
        const std::string join_src =
            "PUSH_STR \"----\"\n"
            "PUSH_STR \"aa\"\n"
            "PUSH_STR \"bb\"\n"
            "PUSH_STR \"cc\"\n"
            "BUILD_LIST 3\n"
            "CALL_METHOD join 1\n"
            "HALT\n";
        const auto join_res = run_with_limit(join_src, 8);
        EXPECT_FALSE(join_res.ok);
        EXPECT_NE(join_res.error.find("resource_limit"), std::string::npos);

        // Many empty strings in str.join also bounded by max_seq_len.
        {
            sp::RuntimeGuard guard;
            sp::Value empty_sep = sp::make_str("");
            std::vector<sp::Value> empties(12, sp::make_str(""));
            bool caught_empty_join = false;
            try {
                (void)sp::call_method(empty_sep, "join", {sp::make_list(std::move(empties))}, 8);
            } catch (const sp::Error& err) {
                caught_empty_join = std::string(err.what()).find("resource_limit") != std::string::npos;
            }
            EXPECT_TRUE(caught_empty_join);
        }

        const std::string rep_nonempty =
            "PUSH_STR \"aaaa\"\n"
            "PUSH_STR \"a\"\n"
            "PUSH_STR \"xxxx\"\n"
            "CALL_METHOD replace 2\n"
            "HALT\n";
        const auto rep1 = run_with_limit(rep_nonempty, 8);
        EXPECT_FALSE(rep1.ok);
        EXPECT_NE(rep1.error.find("resource_limit"), std::string::npos);

        const std::string rep_empty =
            "PUSH_STR \"abc\"\n"
            "PUSH_STR \"\"\n"
            "PUSH_STR \"xyz\"\n"
            "CALL_METHOD replace 2\n"
            "HALT\n";
        const auto rep2 = run_with_limit(rep_empty, 8);
        EXPECT_FALSE(rep2.ok);
        EXPECT_NE(rep2.error.find("resource_limit"), std::string::npos);
    }

    // 4. set.issubset / issuperset / isdisjoint enforce max_seq_len on iterables.
    for (const char* method : {"issubset", "issuperset", "isdisjoint"}) {
        const std::string set_src =
            "PUSH_INT 1\n"
            "BUILD_SET 1\n"
            "PUSH_INT 100\n"
            "CALL_BUILTIN 8 1\n"
            "CALL_METHOD " + std::string(method) + " 1\n"
            "HALT\n";
        const auto set_res = run_with_limit(set_src, 8);
        EXPECT_FALSE(set_res.ok);
        EXPECT_NE(set_res.error.find("resource_limit"), std::string::npos);
    }

    // 5. str.zfill resists 64-to-32-bit narrowing and BigInt widths.
    {
        // (1LL << 32) + 5 would wrap to 5 if narrowed to 32-bit size_t before bounds check.
        const std::string zfill_wrap =
            "PUSH_STR \"7\"\n"
            "PUSH_INT 4294967301\n"
            "CALL_METHOD zfill 1\n"
            "HALT\n";
        const auto z1 = run_with_limit(zfill_wrap, 8);
        EXPECT_FALSE(z1.ok);
        EXPECT_NE(z1.error.find("resource_limit"), std::string::npos);

        // Positive BigInt width -> resource_limit.
        const std::string zfill_big =
            "PUSH_STR \"7\"\n"
            "PUSH_INT 1000000000000000000000000000000\n"
            "CALL_METHOD zfill 1\n"
            "HALT\n";
        const auto z2 = run_with_limit(zfill_big, 8);
        EXPECT_FALSE(z2.ok);
        EXPECT_NE(z2.error.find("resource_limit"), std::string::npos);

        // Negative BigInt width -> returns original string unchanged.
        const std::string zfill_neg_big =
            "PUSH_STR \"7\"\n"
            "PUSH_INT -1000000000000000000000000000000\n"
            "CALL_METHOD zfill 1\n"
            "CALL_BUILTIN 0 1\n"
            "HALT\n";
        const auto z3 = run_with_limit(zfill_neg_big, 8);
        EXPECT_TRUE(z3.ok);
        EXPECT_EQ(z3.output, "7\n");
    }
}

TEST(StandaloneVMTest, CodecWasm32BoundsLineSplitTrailingWsAndCompressGuard) {
    // 1. decode_sp_tokens rejects 64-bit lengths > UINT32_MAX without 32-bit wraparound.
    {
        const std::int64_t wrap_len = (1LL << 32) + 1LL;
        bool caught_str = false;
        try {
            (void)sp::decode_sp_tokens({55, 2, 15, wrap_len, 65, 48});
        } catch (const sp::CodecError& err) {
            caught_str = err.codec_kind == sp::CodecErrorKind::Parse
                && err.err_msg.find("incomplete PUSH_STR") != std::string::npos;
        }
        EXPECT_TRUE(caught_str);

        const std::int64_t wrap_nt = (1LL << 32) + 2LL;
        bool caught_nt = false;
        try {
            (void)sp::decode_sp_tokens({55, 2, 48, 49, wrap_nt, '{', '}'});
        } catch (const sp::CodecError& err) {
            caught_nt = err.codec_kind == sp::CodecErrorKind::Parse
                && err.err_msg.find("invalid embedded name table length") != std::string::npos;
        }
        EXPECT_TRUE(caught_nt);
    }

    // 2. extract_annotated_line preserves valid annotations with trailing whitespace
    //    and rejects empty spaces= or trailing garbage.
    {
        const std::string asm_ws =
            "PUSH_INT 42 ; line=17 spaces=1,84   \t \n"
            "PUSH_INT 1 ; line=99 spaces=   \n"
            "PUSH_INT 2 ; line=88 spaces=1,4 extra\n"
            "HALT ; line=23 spaces=48  \n";
        sp::IrProgram prog = sp::assemble_spasm(asm_ws);
        ASSERT_EQ(prog.instrs.size(), 4u);
        EXPECT_EQ(prog.instrs[0].line, 17);
        EXPECT_EQ(prog.instrs[1].line, 2);   // empty spaces= falls back
        EXPECT_EQ(prog.instrs[2].line, 3);   // trailing non-ws falls back
        EXPECT_EQ(prog.instrs[3].line, 23);
    }

    // 3. assemble_spasm and strip_spasm_annotations agree on CR and Unicode line breaks.
    {
        const std::string cr_src = "PUSH_INT 1 ; line=5 spaces=1,2\rPUSH_INT 2\rOP 1\rHALT\r";
        const std::string stripped = sp::strip_spasm_annotations(cr_src);
        EXPECT_EQ(stripped, "PUSH_INT 1\nPUSH_INT 2\nOP 1\nHALT");
        sp::IrProgram p_raw = sp::assemble_spasm(cr_src);
        sp::IrProgram p_stripped = sp::assemble_spasm(stripped);
        ASSERT_EQ(p_raw.instrs.size(), p_stripped.instrs.size());
        EXPECT_EQ(p_raw.instrs.size(), 4u);
        EXPECT_EQ(p_raw.instrs[0].line, 5);
    }

    // 4. compress_large_ints guards against malformed empty PUSH_INT / JMP operand vectors.
    {
        sp::IrProgram malformed;
        sp::IrInstr bad_push;
        bad_push.op = sp::IrOp::PUSH_INT;
        // Intentionally empty args vector.
        malformed.instrs.push_back(bad_push);
        sp::IrInstr big_push;
        big_push.op = sp::IrOp::PUSH_INT;
        big_push.args = {100000};
        malformed.instrs.push_back(big_push);
        sp::IrInstr bad_jmp;
        bad_jmp.op = sp::IrOp::JMP;
        // Intentionally empty args vector.
        malformed.instrs.push_back(bad_jmp);
        sp::IrInstr halt;
        halt.op = sp::IrOp::HALT;
        malformed.instrs.push_back(halt);

        sp::IrProgram compressed = sp::compress_large_ints(malformed);
        EXPECT_GT(compressed.instrs.size(), malformed.instrs.size());
        EXPECT_EQ(compressed.instrs[0].op, sp::IrOp::PUSH_INT);
        EXPECT_TRUE(compressed.instrs[0].args.empty());
    }
}

TEST(StandaloneVMTest, Wave4StdBufferMaxSeqLenSymbolParityAndNameIdOverflow) {
    auto run_with_limit = [](const std::string& asm_src, std::size_t max_seq) -> sp::VmRunResult {
        sp::RuntimeGuard guard;
        sp::VmConfig cfg;
        cfg.max_steps = 10000;
        cfg.max_seq_len = max_seq;
        sp::BigIntLimitsGuard bi_guard(cfg.max_int_bits, cfg.max_str_digits);
        std::string out_buf;
        sp::StdoutCaptureGuard io_guard(&out_buf, cfg.max_output_chars);
        sp::IrProgram prog = sp::assemble_spasm(asm_src);
        sp::StandaloneVM vm(prog, cfg);
        sp::VmRunResult res;
        try {
            res.return_value = vm.run_fast(&out_buf);
            res.steps = vm.steps;
            res.ok = true;
            res.output = std::move(out_buf);
        } catch (const sp::Error& err) {
            res.ok = false;
            res.error = err.what();
        }
        return res;
    };

    // 1. [CPP2-01] Indirect GET_ATTR + CALL_OBJ on std.IntArray/FloatArray/ByteBuffer
    //    enforces max_seq_len for both sized and iterable construction.
    for (const char* ctor : {"IntArray", "FloatArray", "ByteBuffer"}) {
        const std::string indirect_sized =
            "IMPORT 5\n"
            "GET_ATTR " + std::string(ctor) + "\n"
            "PUSH_INT 20\n"
            "CALL_OBJ 1\n"
            "HALT\n";
        const auto r1 = run_with_limit(indirect_sized, 8);
        EXPECT_FALSE(r1.ok);
        EXPECT_NE(r1.error.find("resource_limit"), std::string::npos);

        const std::string indirect_iter =
            "IMPORT 5\n"
            "GET_ATTR " + std::string(ctor) + "\n"
            "PUSH_INT 20\n"
            "CALL_BUILTIN 8 1\n"
            "CALL_OBJ 1\n"
            "HALT\n";
        const auto r2 = run_with_limit(indirect_iter, 8);
        EXPECT_FALSE(r2.ok);
        EXPECT_NE(r2.error.find("resource_limit"), std::string::npos);

        // Direct construction with iterable exceeding max_seq_len also fails cleanly.
        const std::string direct_iter =
            "IMPORT 5\n"
            "PUSH_INT 20\n"
            "CALL_BUILTIN 8 1\n"
            "CALL_METHOD " + std::string(ctor) + " 1\n"
            "HALT\n";
        const auto r3 = run_with_limit(direct_iter, 8);
        EXPECT_FALSE(r3.ok);
        EXPECT_NE(r3.error.find("resource_limit"), std::string::npos);
    }

    // 2. [CPP2-01] append, extend, and resize enforce max_seq_len on all three std buffers.
    for (const char* ctor : {"IntArray", "FloatArray", "ByteBuffer"}) {
        const std::string append_src =
            "IMPORT 5\n"
            "PUSH_INT 8\n"
            "CALL_METHOD " + std::string(ctor) + " 1\n"
            "PUSH_INT 1\n"
            "CALL_METHOD append 1\n"
            "HALT\n";
        const auto ra = run_with_limit(append_src, 8);
        EXPECT_FALSE(ra.ok);
        EXPECT_NE(ra.error.find("resource_limit"), std::string::npos);

        const std::string extend_src =
            "IMPORT 5\n"
            "PUSH_INT 5\n"
            "CALL_METHOD " + std::string(ctor) + " 1\n"
            "PUSH_INT 5\n"
            "CALL_BUILTIN 8 1\n"
            "CALL_METHOD extend 1\n"
            "HALT\n";
        const auto re = run_with_limit(extend_src, 8);
        EXPECT_FALSE(re.ok);
        EXPECT_NE(re.error.find("resource_limit"), std::string::npos);

        // Indirect bound resize method (`rs = arr.resize; rs(20)`) also enforces max_seq_len.
        const std::string resize_src =
            "IMPORT 5\n"
            "PUSH_INT 2\n"
            "CALL_METHOD " + std::string(ctor) + " 1\n"
            "GET_ATTR resize\n"
            "PUSH_INT 20\n"
            "CALL_OBJ 1\n"
            "HALT\n";
        const auto rr = run_with_limit(resize_src, 8);
        EXPECT_FALSE(rr.ok);
        EXPECT_NE(rr.error.find("resource_limit"), std::string::npos);

        // In-bounds operations still succeed cleanly.
        const std::string ok_src =
            "IMPORT 5\n"
            "GET_ATTR " + std::string(ctor) + "\n"
            "PUSH_INT 4\n"
            "CALL_OBJ 1\n"
            "STORE_GLOBAL a\n"
            "LOAD_GLOBAL a\n"
            "PUSH_INT 1\n"
            "CALL_METHOD append 1\n"
            "STACK 3\n"
            "LOAD_GLOBAL a\n"
            "PUSH_INT 3\n"
            "CALL_BUILTIN 8 1\n"
            "CALL_METHOD extend 1\n"
            "STACK 3\n"
            "LOAD_GLOBAL a\n"
            "CALL_BUILTIN 2 1\n"
            "CALL_BUILTIN 0 1\n"
            "HALT\n";
        const auto rok = run_with_limit(ok_src, 8);
        EXPECT_TRUE(rok.ok);
        EXPECT_EQ(rok.output, "8\n");
    }

    // 3. [CPP2-02] validate_spasm_symbol rejects single quote (') and permits backslash (\),
    //    matching spacelang/disasm.py.
    {
        bool rejected_quote = false;
        try {
            sp::validate_spasm_symbol("bad'name", ".name");
        } catch (const sp::CodecError& err) {
            rejected_quote = err.codec_kind == sp::CodecErrorKind::Value;
        }
        EXPECT_TRUE(rejected_quote);
        bool allowed_backslash = true;
        try {
            sp::validate_spasm_symbol("ok\\name", ".name");
        } catch (...) {
            allowed_backslash = false;
        }
        EXPECT_TRUE(allowed_backslash);
    }

    // 4. [CPP2-03] assemble_spasm avoids signed int64 overflow when auto-assigning .name IDs
    //    after INT64_MAX or parsing explicit IDs > INT64_MAX.
    {
        const std::string max_auto =
            ".name a=9223372036854775807\n"
            "LOAD_GLOBAL b\n"
            "HALT\n";
        bool caught_auto = false;
        try {
            (void)sp::assemble_spasm(max_auto);
        } catch (const sp::NameIdOverflowError& err) {
            caught_auto = err.codec_kind == sp::CodecErrorKind::Parse;
        }
        EXPECT_TRUE(caught_auto);

        const std::string over_max =
            ".name a=9223372036854775808\n"
            "HALT\n";
        bool caught_explicit = false;
        try {
            (void)sp::assemble_spasm(over_max);
        } catch (const sp::NameIdOverflowError& err) {
            caught_explicit = err.codec_kind == sp::CodecErrorKind::Parse;
        }
        EXPECT_TRUE(caught_explicit);
    }
}

}  // namespace
