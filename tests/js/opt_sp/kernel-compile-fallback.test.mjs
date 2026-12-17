import test from "node:test";
import assert from "node:assert/strict";
import { kernel } from "../../../spacelang/opt_sp/static/js/spacelang-kernel.js";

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
