import test from "node:test";
import assert from "node:assert/strict";
import { WorkerChannel, kernel } from "../../../spacelang/opt_sp/static/js/spacelang-kernel.js";

test("compilePyFast uses the server when available and falls back on 403", async () => {
  const originalFetch = globalThis.fetch;
  let calls = 0;
  let mode = "ok";
  globalThis.fetch = async () => {
    calls += 1;
    if (mode === "ok") {
      return {
        status: 200,
        ok: true,
        json: async () => ({ ok: true, texts: { spasm: "HALT", sp: "  " } }),
      };
    }
    return {
      status: 403,
      ok: false,
      json: async () => ({ ok: false, texts: {}, error: "local_only" }),
    };
  };
  try {
    const served = await kernel.convert("print(1)", "py");
    assert.equal(served.engine, "server-py");
    assert.equal(served.ok, true);
    assert.equal(served.texts.spasm, "HALT");

    mode = "403";
    const fallback = await kernel.convert("print(1)", "py");
    assert.equal(calls, 2);
    assert.equal(fallback.engine, "pyodide");
    assert.notEqual(fallback.error, "local_only");
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test("Wave 3B: WorkerChannel marks worker unavailable on async startup error without respawning", async () => {
  let spawnCount = 0;

  class BrokenWorker {
    constructor() {
      spawnCount += 1;
      this.listeners = new Map();
      this.terminated = false;
    }
    addEventListener(type, fn) {
      const list = this.listeners.get(type) ?? [];
      list.push(fn);
      this.listeners.set(type, list);
    }
    postMessage() {
      // Simulate async worker module/Wasm initialization crash after _spawn() returned.
      setTimeout(() => {
        for (const fn of this.listeners.get("error") ?? []) {
          fn({ message: "Failed to load wasm-worker.js" });
        }
      }, 5);
    }
    terminate() {
      this.terminated = true;
    }
  }

  const ch = new WorkerChannel("wasm-worker.js", { WorkerCtor: BrokenWorker });
  const first = await ch.request({ cmd: "init" });
  assert.equal(first.ok, false);
  assert.equal(ch.unavailable, true);
  assert.equal(spawnCount, 1);

  // Subsequent calls must short-circuit as unavailable without spawning another worker.
  const second = await ch.request({ cmd: "run" });
  assert.equal(second.ok, false);
  assert.equal(second.unavailable, true);
  assert.equal(spawnCount, 1);
});
