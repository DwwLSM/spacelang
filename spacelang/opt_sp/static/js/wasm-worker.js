/**
 * Off-main-thread WebAssembly worker for SpaceLang's unified 49-opcode C++20 VM.
 *
 * Supports both one-shot execution (`run`, `trace`, `convert`, `annotate`) and
 * O(1)-memory on-demand streaming trace sessions (`trace_open`, `trace_step`,
 * `trace_close`) up to 3,141,592+ steps with 32-step backward prefetch,
 * deterministic PRNG, and canonical heap ref IDs. Calling `worker.terminate()`
 * from the main thread aborts any long-running or infinite loop instantaneously
 * (<50 ms).
 */

const DEFAULT_RUN_MAX_STEPS = 1_618_033_988;
const DEFAULT_TRACE_MAX_STEPS = 3_141_592;

let modulePromise = null;

async function getModule() {
  if (!modulePromise) {
    modulePromise = (async () => {
      const mjsUrl = new URL("../wasm/spacelang_vm.mjs", import.meta.url).href;
      const imported = await import(mjsUrl);
      const factory = imported.default ?? imported.Module ?? imported;
      if (typeof factory !== "function") {
        throw new Error("Wasm module did not export a factory function.");
      }
      return await factory({
        locateFile: (path) => new URL(`../wasm/${path}`, import.meta.url).href,
      });
    })().catch((err) => {
      modulePromise = null;
      throw err;
    });
  }
  return modulePromise;
}

function allocUtf8(mod, text) {
  const s = typeof text === "string" ? text : String(text ?? "");
  const bytes = mod.lengthBytesUTF8(s) + 1;
  const ptr = mod._malloc(bytes);
  if (!ptr) throw new Error("Wasm heap allocation failed.");
  mod.stringToUTF8(s, ptr, bytes);
  return ptr;
}

function callJsonExport(mod, fnName, strArgs = [], numArgs = []) {
  const ptrs = [];
  let resPtr = 0;
  try {
    for (const s of strArgs) {
      ptrs.push(allocUtf8(mod, s));
    }
    const callArgs = [...ptrs, ...numArgs.map((n) => Number(n))];
    resPtr = mod[fnName](...callArgs);
    if (!resPtr) {
      throw new Error(`Wasm export ${fnName} returned null (out of memory).`);
    }
    const jsonText = mod.UTF8ToString(resPtr);
    return JSON.parse(jsonText);
  } finally {
    if (resPtr) mod._sp_free(resPtr);
    for (const p of ptrs) mod._free(p);
  }
}

self.addEventListener("message", async (event) => {
  const msg = event.data ?? {};
  const { id, cmd } = msg;
  const started = performance.now();
  try {
    const mod = await getModule();
    if (cmd === "init") {
      const verPtr = mod._sp_version();
      const version = verPtr ? mod.UTF8ToString(verPtr) : "wasm";
      self.postMessage({
        id,
        ok: true,
        engine: "wasm",
        version,
        elapsed_ms: performance.now() - started,
      });
      return;
    }

    let result;
    if (cmd === "run") {
      const maxSteps = Number.isFinite(msg.maxSteps) && msg.maxSteps > 0
        ? Math.floor(msg.maxSteps)
        : DEFAULT_RUN_MAX_STEPS;
      result = callJsonExport(mod, "_sp_run_json", [msg.source ?? "", msg.mode ?? "asm"], [maxSteps]);
    } else if (cmd === "trace") {
      const maxSteps = Number.isFinite(msg.maxSteps) && msg.maxSteps > 0
        ? Math.floor(msg.maxSteps)
        : 10_000;
      result = callJsonExport(mod, "_sp_trace_json", [msg.source ?? "", msg.mode ?? "asm"], [maxSteps]);
    } else if (cmd === "trace_open") {
      const maxSteps = Number.isFinite(msg.maxSteps) && msg.maxSteps > 0
        ? Math.floor(msg.maxSteps)
        : DEFAULT_TRACE_MAX_STEPS;
      const rngSeed = Number.isFinite(msg.rngSeed) ? (msg.rngSeed >>> 0) : 0;
      result = callJsonExport(
        mod,
        "_sp_trace_open_json",
        [msg.source ?? "", msg.mode ?? "asm"],
        [maxSteps, rngSeed],
      );
    } else if (cmd === "trace_step") {
      const sessionId = Number(msg.sessionId) >>> 0;
      const stepIndex = Number(msg.stepIndex) >>> 0;
      result = callJsonExport(mod, "_sp_trace_step_json", [], [sessionId, stepIndex]);
    } else if (cmd === "trace_close") {
      result = callJsonExport(mod, "_sp_trace_close_json", [], []);
    } else if (cmd === "convert") {
      result = callJsonExport(mod, "_sp_convert_json", [msg.source ?? "", msg.src ?? "spasm"]);
    } else if (cmd === "annotate") {
      result = callJsonExport(mod, "_sp_annotate_json", [msg.spasm ?? ""]);
    } else {
      throw new Error(`Unknown Wasm worker command: ${cmd}`);
    }

    self.postMessage({
      id,
      ok: true,
      engine: "wasm",
      result,
      elapsed_ms: performance.now() - started,
    });
  } catch (error) {
    const message = error?.message || String(error);
    const unavailable = !modulePromise;
    self.postMessage({
      id,
      ok: false,
      engine: "wasm",
      unavailable,
      error: message,
      elapsed_ms: performance.now() - started,
    });
  }
});
