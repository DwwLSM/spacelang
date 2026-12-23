/**
 * SpaceLang browser execution kernel with off-main-thread Wasm VM primary path,
 * O(1)-memory on-demand streaming trace sessions (`openTraceSession` / `getTraceStep`),
 * instant Worker termination (`abort()`), local `/api/compile-py` fast path,
 * and automatic lazy Pyodide Worker fallback for `import re`, legacy v0, or
 * environments without WebAssembly assets.
 */

import { isStaticMode } from "./runtime-env.js";

export const DEFAULT_RUN_MAX_STEPS = 1_618_033_988;
export const DEFAULT_TRACE_MAX_STEPS = 3_141_592;
export const DEFAULT_PYODIDE_TRACE_MAX_STEPS = 314_159;

export class WorkerChannel {
  constructor(scriptUrl, { WorkerCtor = null } = {}) {
    this.scriptUrl = scriptUrl;
    this.WorkerCtor = WorkerCtor;
    this.worker = null;
    this.ready = false;
    this.nextId = 1;
    this.pending = new Map();
    this.unavailable = false;
  }

  _spawn() {
    if (this.worker) return this.worker;
    const Ctor = this.WorkerCtor ?? (typeof Worker !== "undefined" ? Worker : null);
    if (typeof Ctor !== "function") {
      this.unavailable = true;
      throw new Error("Web Workers are unavailable in this browser.");
    }
    const worker = new Ctor(this.scriptUrl, { type: "module" });
    this.ready = false;
    worker.addEventListener("message", (event) => {
      const data = event.data ?? {};
      const entry = this.pending.get(data.id);
      if (!entry) return;
      this.pending.delete(data.id);
      if (data.unavailable) {
        this.unavailable = true;
        this.ready = false;
      } else {
        this.ready = true;
      }
      entry.resolve(data);
    });
    worker.addEventListener("error", (event) => {
      const message = event?.message || "Worker execution error.";
      this.terminateAll(message, { markUnavailable: !this.ready });
    });
    this.worker = worker;
    return worker;
  }

  request(payload) {
    if (this.unavailable) {
      return Promise.resolve({ ok: false, unavailable: true, error: "Worker unavailable." });
    }
    let worker;
    try {
      worker = this._spawn();
    } catch (error) {
      this.unavailable = true;
      return Promise.resolve({
        ok: false,
        unavailable: true,
        error: error?.message || String(error),
      });
    }
    const id = this.nextId++;
    return new Promise((resolve) => {
      this.pending.set(id, { resolve });
      worker.postMessage({ ...payload, id });
    });
  }

  abort(reason = "Execution stopped.") {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.ready = false;
    for (const { resolve } of this.pending.values()) {
      resolve({ ok: false, aborted: true, error: reason });
    }
    this.pending.clear();
  }

  terminateAll(reason, { markUnavailable = false } = {}) {
    if (markUnavailable) this.unavailable = true;
    this.abort(reason);
  }
}

const wasmWorker = new WorkerChannel(new URL("./wasm-worker.js", import.meta.url));
const pyodideWorker = new WorkerChannel(new URL("./pyodide-worker.js", import.meta.url));

let serverCompilePyAvailable = null;
let initPromise = null;
let activeEngine = "wasm";

/**
 * Compile Python surface syntax to `.spasm` + `.sp` via the local OPT_SP server
 * (~1-3 ms) when running under `spacelang serve`, falling back to Pyodide when
 * hosted statically without a backend.
 */
async function compilePyFast(source) {
  if (serverCompilePyAvailable === null && isStaticMode()) {
    serverCompilePyAvailable = false;
  }
  if (serverCompilePyAvailable !== false) {
    try {
      const response = await fetch("api/compile-py", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ source }),
      });
      if (response.status === 403 || response.status === 404 || response.status === 405) {
        serverCompilePyAvailable = false;
      } else {
        const data = await response.json();
        serverCompilePyAvailable = true;
        return { ...data, engine: "server-py" };
      }
    } catch {
      serverCompilePyAvailable = false;
    }
  }
  const pyReply = await pyodideWorker.request({ cmd: "convert", source, src: "py" });
  if (pyReply.aborted) {
    return { ok: false, aborted: true, texts: {}, error: pyReply.error, engine: "pyodide" };
  }
  if (!pyReply.ok) {
    return { ok: false, texts: {}, error: pyReply.error || "Python compilation failed.", engine: "pyodide" };
  }
  return { ...pyReply.result, engine: "pyodide" };
}

async function runWithFallback(cmd, params, fallbackParams = null) {
  const started = performance.now();
  const wasmReply = await wasmWorker.request({ cmd, ...params });
  if (wasmReply.aborted) {
    return {
      ok: false,
      aborted: true,
      error: wasmReply.error || "Execution stopped.",
      elapsed_ms: performance.now() - started,
      engine: "wasm",
    };
  }
  if (wasmReply.ok && wasmReply.result) {
    const res = wasmReply.result;
    if (!res.fallback_reason) {
      activeEngine = "wasm";
      return {
        ...res,
        elapsed_ms: wasmReply.elapsed_ms ?? (performance.now() - started),
        engine: "wasm",
      };
    }
    // Transparent fallback for legacy v0 or Python-only modules (`import re`, `import os`).
    const fbReason = res.fallback_reason;
    const pyReply = await pyodideWorker.request({ cmd, ...(fallbackParams ?? params) });
    if (pyReply.aborted) {
      return {
        ok: false,
        aborted: true,
        error: pyReply.error || "Execution stopped.",
        elapsed_ms: performance.now() - started,
        engine: "pyodide",
        fallback_reason: fbReason,
      };
    }
    if (!pyReply.ok) {
      return {
        ok: false,
        error: pyReply.error || "Pyodide execution failed.",
        elapsed_ms: performance.now() - started,
        engine: "pyodide",
        fallback_reason: fbReason,
      };
    }
    return {
      ...pyReply.result,
      elapsed_ms: pyReply.elapsed_ms ?? (performance.now() - started),
      engine: "pyodide",
      fallback_reason: fbReason,
    };
  }

  // Wasm worker unavailable or failed to load: fall back to Pyodide Worker.
  activeEngine = "pyodide";
  const pyReply = await pyodideWorker.request({ cmd, ...(fallbackParams ?? params) });
  if (pyReply.aborted) {
    return {
      ok: false,
      aborted: true,
      error: pyReply.error || "Execution stopped.",
      elapsed_ms: performance.now() - started,
      engine: "pyodide",
    };
  }
  if (!pyReply.ok) {
    return {
      ok: false,
      error: pyReply.error || wasmReply.error || "Execution failed.",
      elapsed_ms: performance.now() - started,
      engine: "pyodide",
    };
  }
  return {
    ...pyReply.result,
    elapsed_ms: pyReply.elapsed_ms ?? (performance.now() - started),
    engine: "pyodide",
  };
}

function makeRngSeed() {
  return (((Math.random() * 0xFFFFFFFE) >>> 0) + 1) >>> 0;
}

export const kernel = {
  get ready() {
    return this.init();
  },

  get engine() {
    return activeEngine;
  },

  init() {
    if (typeof document !== "undefined" && document.readyState === "loading") {
      throw new Error("Initialize the SpaceLang kernel after the document is ready.");
    }
    if (!initPromise) {
      initPromise = (async () => {
        const reply = await wasmWorker.request({ cmd: "init" });
        if (reply.ok) {
          activeEngine = "wasm";
          return { engine: "wasm", version: reply.version ?? "2.0-wasm" };
        }
        const pyReply = await pyodideWorker.request({ cmd: "init" });
        if (pyReply.ok) {
          activeEngine = "pyodide";
          return { engine: "pyodide" };
        }
        initPromise = null;
        throw new Error(pyReply.error || reply.error || "Failed to initialize SpaceLang runtime.");
      })().catch((error) => {
        initPromise = null;
        throw error;
      });
    }
    return initPromise;
  },

  /**
   * Immediately terminate any running Wasm/Pyodide worker and respawn cleanly
   * on the next call. Guarantees <50 ms interruption even on tight infinite loops.
   */
  abort() {
    wasmWorker.abort("Execution stopped by user.");
    pyodideWorker.abort("Execution stopped by user.");
  },

  /**
   * Fast execution (no per-step snapshots). Compiles Python via local
   * `/api/compile-py` when available and runs on the Wasm Worker.
   */
  async run(code, mode, { maxSteps = DEFAULT_RUN_MAX_STEPS } = {}) {
    const started = performance.now();
    if (mode === "python" || mode === "py") {
      const compiled = await compilePyFast(code);
      if (!compiled.ok) {
        return {
          ok: false,
          aborted: Boolean(compiled.aborted),
          output: "",
          result: null,
          result_type: null,
          steps: 0,
          error: compiled.error || "Python compilation failed.",
          elapsed_ms: performance.now() - started,
          engine: compiled.engine ?? "server-py",
        };
      }
      const spasm = compiled.texts?.spasm ?? "";
      const ran = await runWithFallback(
        "run",
        { source: spasm, mode: "asm", maxSteps },
        { source: code, mode: "python", maxSteps },
      );
      return { ...ran, elapsed_ms: performance.now() - started };
    }
    const normMode = mode === "sp" ? "sp" : "asm";
    return runWithFallback("run", { source: code, mode: normMode, maxSteps });
  },

  /**
   * Open an O(1)-memory streaming trace session inside the Wasm (or fallback
   * Pyodide) Worker. Only step 0 is returned immediately; subsequent steps are
   * fetched on demand via `getTraceStep(session, index)`.
   */
  async openTraceSession(code, mode, { maxSteps = DEFAULT_TRACE_MAX_STEPS, rngSeed = makeRngSeed() } = {}) {
    const started = performance.now();
    const pyMaxSteps = Math.min(maxSteps, DEFAULT_PYODIDE_TRACE_MAX_STEPS);
    let res;
    if (mode === "python" || mode === "py") {
      const compiled = await compilePyFast(code);
      if (!compiled.ok) {
        return {
          ok: false,
          aborted: Boolean(compiled.aborted),
          sessionId: 0,
          totalSteps: 0,
          truncated: false,
          maxStepsCap: maxSteps,
          firstStep: null,
          output: "",
          terminalError: null,
          error: compiled.error || "Python compilation failed.",
          elapsed_ms: performance.now() - started,
          engine: compiled.engine ?? "server-py",
          fallback_reason: null,
        };
      }
      const spasm = compiled.texts?.spasm ?? "";
      res = await runWithFallback(
        "trace_open",
        { source: spasm, mode: "asm", maxSteps, rngSeed },
        { source: code, mode: "python", maxSteps: pyMaxSteps, rngSeed },
      );
    } else {
      const normMode = mode === "sp" ? "sp" : "asm";
      res = await runWithFallback(
        "trace_open",
        { source: code, mode: normMode, maxSteps, rngSeed },
        { source: code, mode: normMode, maxSteps: pyMaxSteps, rngSeed },
      );
    }
    const engine = res.engine ?? activeEngine;
    const maxStepsCap = Number.isFinite(res.max_steps_cap)
      ? res.max_steps_cap
      : (engine === "pyodide" ? pyMaxSteps : maxSteps);
    return {
      ok: Boolean(res.ok),
      aborted: Boolean(res.aborted),
      sessionId: res.session_id ?? 0,
      totalSteps: res.total_steps ?? 0,
      truncated: Boolean(res.truncated),
      maxStepsCap,
      firstStep: res.first_step ?? null,
      output: res.output ?? "",
      terminalError: res.terminal_error ?? null,
      error: res.error ?? null,
      elapsed_ms: performance.now() - started,
      engine,
      fallback_reason: res.fallback_reason ?? null,
    };
  },

  /**
   * Fetch a single trace step from an open Wasm or Pyodide trace session.
   */
  async getTraceStep(session, stepIndex) {
    if (!session || !session.sessionId) {
      return { ok: false, step: null, error: "Invalid trace session." };
    }
    const channel = session.engine === "pyodide" ? pyodideWorker : wasmWorker;
    const reply = await channel.request({
      cmd: "trace_step",
      sessionId: session.sessionId,
      stepIndex,
    });
    if (reply.aborted) {
      return { ok: false, aborted: true, step: null, error: reply.error || "Execution stopped." };
    }
    if (!reply.ok || !reply.result) {
      return { ok: false, step: null, error: reply.error || "Failed to load trace step." };
    }
    return reply.result;
  },

  /**
   * Close an open trace session cleanly inside its worker.
   */
  async closeTraceSession(session) {
    if (!session || !session.sessionId) return;
    const channel = session.engine === "pyodide" ? pyodideWorker : wasmWorker;
    if (!channel.worker) return;
    try {
      await channel.request({ cmd: "trace_close" });
    } catch {
      // Ignore close errors if worker was already terminated.
    }
  },

  /**
   * Legacy full-array trace (used by `/editor`, `/visualize`, and localStorage
   * handoff where bounded <=10,000 step arrays are expected).
   */
  async trace(code, mode, { maxSteps = 10_000 } = {}) {
    const started = performance.now();
    if (mode === "python" || mode === "py") {
      const compiled = await compilePyFast(code);
      if (!compiled.ok) {
        return {
          ok: false,
          aborted: Boolean(compiled.aborted),
          trace: [],
          truncated: false,
          output: "",
          error: compiled.error || "Python compilation failed.",
          elapsed_ms: performance.now() - started,
          engine: compiled.engine ?? "server-py",
        };
      }
      const spasm = compiled.texts?.spasm ?? "";
      const traced = await runWithFallback(
        "trace",
        { source: spasm, mode: "asm", maxSteps },
        { source: code, mode: "python", maxSteps },
      );
      return { ...traced, elapsed_ms: performance.now() - started };
    }
    const normMode = mode === "sp" ? "sp" : "asm";
    return runWithFallback("trace", { source: code, mode: normMode, maxSteps });
  },

  /**
   * Convert one representation into every deterministically derivable one.
   * `.spasm` output is clean by default; call `annotate()` to opt into comments.
   */
  async convert(source, src) {
    if (src === "py") {
      return compilePyFast(source);
    }
    return runWithFallback("convert", { source, src });
  },

  /**
   * Re-render `.spasm` with `; line=... spaces=...` annotations.
   */
  async annotate(spasm) {
    return runWithFallback("annotate", { spasm });
  },

  /**
   * Verify a candidate Python mirror against target `.spasm` inside the lazy
   * Pyodide worker (reusing `spacelang.web_bridge.verify_py` — exact + behavioral).
   */
  async verifyPy(py, spasm, { mode = "behavioral" } = {}) {
    const reply = await pyodideWorker.request({
      cmd: "verify_py",
      py: String(py ?? ""),
      spasm: String(spasm ?? ""),
      mode: mode === "exact" ? "exact" : "behavioral",
    });
    if (reply.aborted) {
      return { ok: false, error: "cancelled", detail: reply.error || "Verification cancelled." };
    }
    if (!reply.ok || !reply.result) {
      return {
        ok: false,
        error: "not_verifiable",
        detail: reply.error || "Browser verification failed.",
      };
    }
    return reply.result;
  },
};
