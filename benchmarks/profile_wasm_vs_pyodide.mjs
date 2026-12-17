#!/usr/bin/env node
/**
 * Reproducible benchmark comparing SpaceLang's C++20 WebAssembly VM against
 * Pyodide (`vm_py.py`) across cold start, compute loops, BigInt, `spacelang.std`,
 * `.sp` decode, and instant Worker termination.
 *
 * Run:
 *   node benchmarks/profile_wasm_vs_pyodide.mjs
 */

import { readFileSync, statSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { Worker } from "node:worker_threads";
import { gzipSync } from "node:zlib";

const __dirname = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(__dirname, "..");
const staticDir = resolve(repoRoot, "spacelang/opt_sp/static");
const wasmDir = resolve(staticDir, "wasm");
const pyodideDir = resolve(staticDir, "pyodide");
const pkgDir = resolve(staticDir, "spacelang_pkg");

function wasmCallJson(mod, fnName, strArgs, u32Arg = null) {
  const ptrs = [];
  let resPtr = 0;
  try {
    for (const s of strArgs) {
      const len = mod.lengthBytesUTF8(s) + 1;
      const p = mod._malloc(len);
      mod.stringToUTF8(s, p, len);
      ptrs.push(p);
    }
    const args = u32Arg === null ? ptrs : [...ptrs, u32Arg >>> 0];
    resPtr = mod[fnName](...args);
    return JSON.parse(mod.UTF8ToString(resPtr));
  } finally {
    if (resPtr) mod._sp_free(resPtr);
    for (const p of ptrs) mod._free(p);
  }
}

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

function bench(fn, iters = 5) {
  fn(); // warmup
  const times = [];
  let last;
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    last = fn();
    times.push(performance.now() - t0);
  }
  return { ms: median(times), last };
}

const WORKLOADS = [
  {
    name: "loop_arith_50k",
    desc: "50,000-iteration integer accumulation loop",
    py: `
acc = 0
i = 0
while i < 50000:
    acc = acc + (i * 3 + 1)
    i = i + 1
print(acc)
`,
  },
  {
    name: "bigint_fib_500",
    desc: "Arbitrary-precision BigInt Fibonacci(500) + factorial(200)",
    py: `
import math
a, b = 0, 1
for _ in range(500):
    a, b = b, a + b
f = math.factorial(200)
print(a, f % (1 << 64))
`,
  },
  {
    name: "std_intarray_dot_sort_5k",
    desc: "spacelang.std IntArray(5000) build + sort + dot + sum",
    py: `
import spacelang.std as std
rng = std.FastRng(42)
a = std.IntArray(5000, 0)
b = std.IntArray(5000, 0)
for i in range(5000):
    a[i] = rng.randint(-1000, 1000)
    b[i] = rng.randint(-1000, 1000)
std.sort(a)
print(std.sum(a), std.dot(a, b))
`,
  },
];

async function measureWorkerAbort(mjsPath) {
  const code = `
    import { parentPort, workerData } from "node:worker_threads";
    import { pathToFileURL } from "node:url";
    const { default: create } = await import(pathToFileURL(workerData.mjsPath).href);
    const mod = await create();
    parentPort.postMessage("ready");
    const src = ".label loop\\nJMP loop\\nHALT\\n";
    const m = "asm";
    const ps = mod._malloc(src.length + 1);
    const pm = mod._malloc(m.length + 1);
    mod.stringToUTF8(src, ps, src.length + 1);
    mod.stringToUTF8(m, pm, m.length + 1);
    mod._sp_run_json(ps, pm, 4000000000);
  `;
  const worker = new Worker(code, { eval: true, workerData: { mjsPath } });
  await new Promise((res, rej) => {
    worker.once("message", res);
    worker.once("error", rej);
  });
  const t0 = performance.now();
  await worker.terminate();
  return performance.now() - t0;
}

async function main() {
  const mjsPath = resolve(wasmDir, "spacelang_vm.mjs");
  const wasmPath = resolve(wasmDir, "spacelang_vm.wasm");

  // Payload footprint
  const mjsBytes = readFileSync(mjsPath);
  const wasmBytes = readFileSync(wasmPath);
  const wasmRawKB = (mjsBytes.length + wasmBytes.length) / 1024;
  const wasmGzKB = (gzipSync(mjsBytes, { level: 9 }).length + gzipSync(wasmBytes, { level: 9 }).length) / 1024;

  // 1. Cold start: Wasm VM
  const wasmInitStart = performance.now();
  const importedWasm = await import(pathToFileURL(mjsPath).href);
  const createWasm = importedWasm.default ?? importedWasm;
  const wasmMod = await createWasm();
  const wasmColdMs = performance.now() - wasmInitStart;

  // 2. Cold start: Pyodide + spacelang_pkg (exact same boot sequence as old spacelang-kernel.js)
  const pyInitStart = performance.now();
  await import(pathToFileURL(resolve(pyodideDir, "pyodide.js")).href);
  const py = await globalThis.loadPyodide({ indexURL: `${pyodideDir}/` });
  py.FS.mkdirTree("/spacelang_pkg");
  const manifest = JSON.parse(readFileSync(resolve(pkgDir, "manifest.json"), "utf8"));
  for (const entry of manifest) {
    const fileBuf = readFileSync(resolve(staticDir, entry.url));
    const target = `/spacelang_pkg/${entry.path}`;
    py.FS.mkdirTree(target.slice(0, target.lastIndexOf("/")));
    py.FS.writeFile(target, new Uint8Array(fileBuf));
  }
  py.runPython(`
import sys
from contextlib import redirect_stdout
from io import StringIO
sys.path.insert(0, "/spacelang_pkg")
from spacelang.asm import assemble
from spacelang.decoder import decode
from spacelang.web_bridge import convert
from spacelang.vm_py import VM

def bench_compile_py(src):
    res = convert(src, "py")
    assert res["ok"], res["error"]
    return res["texts"]["spasm"], res["texts"]["sp"]

def bench_run_sp(sp_src):
    buf = StringIO()
    prog = decode(sp_src)
    with redirect_stdout(buf):
        VM(prog).run()
    return buf.getvalue()
`);
  const pyColdMs = performance.now() - pyInitStart;

  const pyodideTotalKB = [
    "pyodide.js",
    "pyodide.asm.js",
    "pyodide.asm.wasm",
    "pyodide-lock.json",
    "python_stdlib.zip",
  ].reduce((acc, f) => acc + statSync(resolve(pyodideDir, f)).size, 0) / 1024;

  const compilePy = py.globals.get("bench_compile_py");
  const runSpPy = py.globals.get("bench_run_sp");

  const results = [];
  for (const w of WORKLOADS) {
    const pair = compilePy(w.py);
    const [spasmSrc, spSrc] = pair.toJs();
    pair.destroy();

    const wasmBench = bench(() => wasmCallJson(wasmMod, "_sp_run_json", [spSrc, "sp"], 0), 5);
    const pyBench = bench(() => runSpPy(spSrc), 3);

    if (!wasmBench.last.ok) {
      throw new Error(`Wasm failed on ${w.name}: ${wasmBench.last.error}`);
    }
    if (wasmBench.last.output !== pyBench.last) {
      throw new Error(
        `Output mismatch on ${w.name}:\nWasm: ${JSON.stringify(wasmBench.last.output)}\nPy:   ${JSON.stringify(pyBench.last)}`,
      );
    }

    results.push({
      name: w.name,
      desc: w.desc,
      wasm_ms: wasmBench.ms,
      pyodide_ms: pyBench.ms,
      speedup: pyBench.ms / wasmBench.ms,
      steps: wasmBench.last.steps,
    });
  }

  compilePy.destroy();
  runSpPy.destroy();

  const abortMs = await measureWorkerAbort(mjsPath);

  console.log("\n=== SpaceLang Wasm VM vs Pyodide Benchmark ===");
  console.log(
    `Payload size:  Wasm = ${wasmRawKB.toFixed(1)} KB raw (${wasmGzKB.toFixed(1)} KB gz)  vs  Pyodide = ${pyodideTotalKB.toFixed(0)} KB raw`,
  );
  console.log(
    `Cold init:     Wasm = ${wasmColdMs.toFixed(2)} ms  vs  Pyodide = ${pyColdMs.toFixed(1)} ms  (${(pyColdMs / wasmColdMs).toFixed(1)}x faster)`,
  );
  console.log(`Worker abort:  ${abortMs.toFixed(2)} ms (infinite loop terminate)`);
  console.log("");
  console.log("| Workload | Steps | Pyodide (ms) | Wasm VM (ms) | Speedup |");
  console.log("|---|---:|---:|---:|---:|");
  for (const r of results) {
    console.log(
      `| ${r.name} | ${r.steps.toLocaleString()} | ${r.pyodide_ms.toFixed(2)} | ${r.wasm_ms.toFixed(2)} | **${r.speedup.toFixed(1)}x** |`,
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
