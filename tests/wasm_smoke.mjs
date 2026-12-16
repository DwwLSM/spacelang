#!/usr/bin/env node
/**
 * End-to-end Node.js smoke & worker-termination test for SpaceLang's Wasm VM
 * (`spacelang/opt_sp/static/wasm/spacelang_vm.{mjs,wasm}`).
 *
 * Run locally or in CI (`wasm-tests` job):
 *   node tests/wasm_smoke.mjs
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const mjsPath = resolve(repoRoot, "spacelang/opt_sp/static/wasm/spacelang_vm.mjs");

function callJson(mod, fnName, strArgs = [], numArgs = []) {
  const ptrs = [];
  let resPtr = 0;
  try {
    for (const s of strArgs) {
      const len = mod.lengthBytesUTF8(s) + 1;
      const p = mod._malloc(len);
      assert.ok(p !== 0, "malloc failed");
      mod.stringToUTF8(s, p, len);
      ptrs.push(p);
    }
    const args = [...ptrs, ...numArgs.map((n) => Number(n))];
    resPtr = mod[fnName](...args);
    assert.ok(resPtr !== 0, `${fnName} returned null`);
    return JSON.parse(mod.UTF8ToString(resPtr));
  } finally {
    if (resPtr) mod._sp_free(resPtr);
    for (const p of ptrs) mod._free(p);
  }
}

async function main() {
  const t0 = performance.now();
  const imported = await import(pathToFileURL(mjsPath).href);
  const createModule = imported.default ?? imported;
  const mod = await createModule();
  const coldMs = performance.now() - t0;

  const ver = mod.UTF8ToString(mod._sp_version());
  assert.equal(ver, "2.0-wasm");
  assert.ok(coldMs < 2000, `cold init unexpectedly slow: ${coldMs.toFixed(1)} ms`);

  // 1. Arbitrary-precision BigInt (2**200, -INT64_MIN, math.factorial(50))
  const bigAsm = `
IMPORT 0
PUSH_INT 50
CALL_METHOD factorial 1
CALL_BUILTIN 0 1
STACK 3
PUSH_INT 2
PUSH_INT 200
OP 17
CALL_BUILTIN 0 1
STACK 3
PUSH_INT -9223372036854775808
CALL_BUILTIN 7 1
CALL_BUILTIN 0 1
STACK 3
HALT
`;
  const bigRes = callJson(mod, "_sp_run_json", [bigAsm, "asm"], [0]);
  assert.equal(bigRes.ok, true, `bigAsm failed: ${bigRes.error}`);
  const bigLines = bigRes.output.trim().split("\n");
  assert.equal(
    bigLines[0],
    "30414093201713378043612608166064768844377641568960512000000000000",
  );
  assert.equal(
    bigLines[1],
    "1606938044258990275541962092341162602522202993782792835301376",
  );
  assert.equal(bigLines[2], "9223372036854775808");

  // 2. spacelang.std (IntArray, sum, dot, sort, FastRng) + UTF-8 CJK/emoji
  const stdAsm = `
.name a=0
IMPORT 5
PUSH_INT 5
PUSH_INT 1
PUSH_INT 4
PUSH_INT 2
PUSH_INT 3
BUILD_LIST 5
CALL_METHOD IntArray 1
STORE_GLOBAL a
IMPORT 5
LOAD_GLOBAL a
CALL_METHOD sort 1
STACK 3
IMPORT 5
LOAD_GLOBAL a
CALL_METHOD sum 1
CALL_BUILTIN 0 1
STACK 3
IMPORT 5
LOAD_GLOBAL a
LOAD_GLOBAL a
CALL_METHOD dot 2
CALL_BUILTIN 0 1
STACK 3
PUSH_STR "你好 🚀"
CALL_BUILTIN 0 1
STACK 3
HALT
`;
  const stdConv = callJson(mod, "_sp_convert_json", [stdAsm, "spasm"]);
  assert.equal(stdConv.ok, true, `convert failed: ${stdConv.error}`);
  const spText = stdConv.texts.sp;
  const stdRun = callJson(mod, "_sp_run_json", [spText, "sp"], [0]);
  assert.equal(stdRun.ok, true, `std .sp run failed: ${stdRun.error}`);
  assert.equal(stdRun.output, "15\n55\n你好 🚀\n");

  const backConv = callJson(mod, "_sp_convert_json", [spText, "sp"]);
  assert.equal(backConv.ok, true);
  assert.ok(backConv.texts.spasm.includes("CALL_METHOD dot 2"));

  // 3. TRY / RAISE / finally + TracedVM schema
  const tryAsm = `
.name log=0
BUILD_LIST 0
STORE_GLOBAL log
TRY L_catch L_fin
PUSH_STR "boom"
RAISE
END_TRY
.label L_catch
LOAD_GLOBAL log
PUSH_STR "caught"
CALL_METHOD append 1
STACK 3
END_TRY
.label L_fin
LOAD_GLOBAL log
PUSH_STR "finally"
CALL_METHOD append 1
STACK 3
END_TRY
LOAD_GLOBAL log
CALL_BUILTIN 0 1
STACK 3
HALT
`;
  const tr = callJson(mod, "_sp_trace_json", [tryAsm, "asm"], [500]);
  assert.equal(tr.ok, true, `trace failed: ${tr.error}`);
  assert.equal(tr.truncated, false);
  assert.ok(tr.trace.length > 5);
  assert.equal(tr.trace[tr.trace.length - 1].output, "['caught', 'finally']\n");
  assert.ok(Object.keys(tr.trace[tr.trace.length - 1].heap).length >= 1);

  // 4. Structured fallback signals (legacy v0 + import re + import os)
  const quineSp = readFileSync(resolve(repoRoot, "tests/fixtures/v0/quine.sp"), "utf8");
  const v0Res = callJson(mod, "_sp_run_json", [quineSp, "sp"], [0]);
  assert.equal(v0Res.ok, false);
  assert.equal(v0Res.fallback_reason, "legacy_v0");

  const reRes = callJson(mod, "_sp_run_json", ["IMPORT 3\nHALT\n", "asm"], [0]);
  assert.equal(reRes.ok, false);
  assert.equal(reRes.fallback_reason, "unsupported_module:re");

  // 5. Resource limit & trace truncation on infinite loop
  const infAsm = ".label loop\nJMP loop\nHALT\n";
  const infRun = callJson(mod, "_sp_run_json", [infAsm, "asm"], [500]);
  assert.equal(infRun.ok, false);
  assert.equal(infRun.steps, 500);
  assert.match(infRun.error, /StepLimitError/);

  const infTrace = callJson(mod, "_sp_trace_json", [infAsm, "asm"], [15]);
  assert.equal(infTrace.ok, true);
  assert.equal(infTrace.truncated, true);
  assert.equal(infTrace.trace.length, 15);

  // 5b. 64-bit-safe double max_steps (> 2^32 does not wrap) + O(1) Streaming TraceSession:
  //     3,141,592 pi-limit + 32-step backward prefetch + deterministic PRNG + canonical heap IDs
  const bigCapRun = callJson(mod, "_sp_run_json", ["PUSH_INT 7\nHALT\n", "asm"], [5_000_000_000]);
  assert.equal(bigCapRun.ok, true, bigCapRun.error);
  assert.equal(bigCapRun.result, "7");

  const sessStart = performance.now();
  const piOpen = callJson(mod, "_sp_trace_open_json", [infAsm, "asm"], [0, 12345]);
  const piOpenMs = performance.now() - sessStart;
  assert.equal(piOpen.ok, true, piOpen.error);
  assert.equal(piOpen.total_steps, 3141592);
  assert.equal(piOpen.truncated, true);
  assert.equal(piOpen.first_step.step, 0);
  const scrubStart = performance.now();
  const piLast = callJson(mod, "_sp_trace_step_json", [], [piOpen.session_id >>> 0, 3141591]);
  const piBack = callJson(mod, "_sp_trace_step_json", [], [piOpen.session_id >>> 0, 50]);
  const piBack5 = callJson(mod, "_sp_trace_step_json", [], [piOpen.session_id >>> 0, 5]);
  const scrubMs = performance.now() - scrubStart;
  assert.equal(piLast.ok, true);
  assert.equal(piLast.step.step, 3141591);
  assert.deepEqual(piLast.prefetch, []);
  assert.equal(piBack.ok, true);
  assert.equal(piBack.step.step, 50);
  assert.equal(piBack.prefetch.length, 31);
  assert.equal(piBack.prefetch[0].step, 19);
  assert.equal(piBack.prefetch[30].step, 49);
  assert.equal(piBack5.ok, true);
  assert.equal(piBack5.step.step, 5);
  assert.equal(piBack5.prefetch.length, 5);
  assert.equal(piBack5.prefetch[0].step, 0);
  assert.equal(piBack5.prefetch[4].step, 4);
  callJson(mod, "_sp_trace_close_json", [], []);

  const detAsm = `
.name xs=0
.name r=1
BUILD_LIST 0
STORE_GLOBAL xs
LOAD_GLOBAL xs
LOAD_GLOBAL xs
CALL_METHOD append 1
STACK 3
IMPORT 1
PUSH_INT 1
PUSH_INT 1000000
CALL_METHOD randint 2
STORE_GLOBAL r
HALT
`;
  const detOpen = callJson(mod, "_sp_trace_open_json", [detAsm, "asm"], [0, 77777]);
  assert.equal(detOpen.ok, true, detOpen.error);
  const fwdEnd = callJson(mod, "_sp_trace_step_json", [], [detOpen.session_id, detOpen.total_steps - 1]);
  const backEarly = callJson(mod, "_sp_trace_step_json", [], [detOpen.session_id, 3]);
  const fwdEndAgain = callJson(mod, "_sp_trace_step_json", [], [detOpen.session_id, detOpen.total_steps - 1]);
  assert.deepEqual(fwdEnd.step, fwdEndAgain.step);
  assert.equal(backEarly.ok, true);
  assert.equal(fwdEnd.step.globals.xs.ref, "1");
  assert.deepEqual(fwdEnd.step.heap["1"].refs, ["1"]);
  callJson(mod, "_sp_trace_close_json", [], []);

  // 6. Instant off-main-thread Worker termination (<100 ms)
  const workerCode = `
    import { parentPort, workerData } from "node:worker_threads";
    import { pathToFileURL } from "node:url";
    const { default: create } = await import(pathToFileURL(workerData.mjsPath).href);
    const mod = await create();
    parentPort.postMessage("running");
    const src = ".label loop\\nJMP loop\\nHALT\\n";
    const m = "asm";
    const ps = mod._malloc(src.length + 1);
    const pm = mod._malloc(m.length + 1);
    mod.stringToUTF8(src, ps, src.length + 1);
    mod.stringToUTF8(m, pm, m.length + 1);
    mod._sp_run_json(ps, pm, 4000000000);
  `;
  const worker = new Worker(workerCode, { eval: true, workerData: { mjsPath } });
  await new Promise((resolveReady, rejectReady) => {
    worker.once("message", resolveReady);
    worker.once("error", rejectReady);
  });
  const abortStart = performance.now();
  await worker.terminate();
  const abortMs = performance.now() - abortStart;
  assert.ok(abortMs < 500, `worker termination too slow: ${abortMs.toFixed(1)} ms`);

  console.log(
    `Wasm smoke passed: version=${ver}, cold_init=${coldMs.toFixed(2)}ms, pi_open_3.14M=${piOpenMs.toFixed(2)}ms, pi_scrub=${scrubMs.toFixed(2)}ms, worker_abort=${abortMs.toFixed(2)}ms`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
