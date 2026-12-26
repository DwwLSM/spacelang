import test from "node:test";
import assert from "node:assert/strict";
import {
  createLocalAIPromptController,
  waitForLocalAIReady,
} from "../../../spacelang/opt_sp/static/js/llm-bridge.js";

test("prompt stays suppressed when sync mode is off or key is already present", async () => {
  let statusCalls = 0;
  const renders = [];
  const offController = createLocalAIPromptController({
    getMode: () => "off",
    fetchStatus: async () => {
      statusCalls += 1;
      return { key_present: false, local_ai: { configured: true, state: "stopped" } };
    },
    onRender: (view) => renders.push(view),
  });
  await offController.onPyStale();
  assert.equal(statusCalls, 0);
  assert.equal(renders.length, 0);

  const readyKeyController = createLocalAIPromptController({
    getMode: () => "manual",
    fetchStatus: async () => {
      statusCalls += 1;
      return { key_present: true, key_source: "env", local_ai: { configured: true, state: "stopped" } };
    },
    onRender: (view) => renders.push(view),
  });
  await readyKeyController.onPyStale();
  assert.equal(statusCalls, 1);
  assert.deepEqual(renders, [{ visible: false }]);
});

test("prompt shows once until dismissed and resets when settings close", async () => {
  let statusCalls = 0;
  const renders = [];
  const controller = createLocalAIPromptController({
    getMode: () => "manual",
    hasControlToken: () => true,
    fetchStatus: async () => {
      statusCalls += 1;
      return {
        key_present: false,
        local_ai: {
          configured: true,
          state: "stopped",
          model_name: "Qwen3.5-4B-Q4_K_M.gguf",
        },
      };
    },
    onRender: (view) => renders.push(view),
  });

  await controller.onPyStale();
  assert.equal(statusCalls, 1);
  assert.equal(renders.at(-1).visible, true);
  assert.equal(renders.at(-1).kind, "start_local");
  assert.equal(renders.at(-1).modelName, "Qwen3.5-4B-Q4_K_M.gguf");

  // Second stale event while visible / shown once does not spam /api/llm-status.
  await controller.onPyStale();
  assert.equal(statusCalls, 1);

  controller.dismiss();
  assert.equal(renders.at(-1).visible, false);

  // Dismissed stays silent until settings dialog closes (reset).
  await controller.onPyStale();
  assert.equal(statusCalls, 1);

  controller.reset();
  await controller.onPyStale();
  assert.equal(statusCalls, 2);
  assert.equal(renders.at(-1).visible, true);
  assert.equal(renders.at(-1).kind, "start_local");
});

test("prompt falls back to configure when control token is absent or sidecar is unconfigured", async () => {
  const renders = [];
  const reverseProxyController = createLocalAIPromptController({
    getMode: () => "manual",
    hasControlToken: () => false,
    fetchStatus: async () => ({
      key_present: false,
      local_ai: { configured: true, state: "stopped", model_name: "Qwen3.5-4B-Q4_K_M.gguf" },
    }),
    onRender: (view) => renders.push(view),
  });
  await reverseProxyController.onPyStale();
  assert.equal(renders.at(-1).kind, "configure");

  const unconfiguredController = createLocalAIPromptController({
    getMode: () => "manual",
    hasControlToken: () => true,
    fetchStatus: async () => ({
      key_present: false,
      local_ai: {
        configured: false,
        state: "unavailable",
        starter_model: "Qwen3.5-4B (Q4_K_M GGUF)",
      },
    }),
    onRender: (view) => renders.push(view),
  });
  await unconfiguredController.onPyStale();
  assert.equal(renders.at(-1).kind, "configure");
  assert.equal(renders.at(-1).starterModel, "Qwen3.5-4B (Q4_K_M GGUF)");
});

test("startAndSync starts sidecar, polls until ready, hides prompt, and runs syncPy", async () => {
  const renders = [];
  let startCalls = 0;
  let syncCalls = 0;
  let pollIdx = 0;
  const pollStates = [
    { key_present: false, local_ai: { configured: true, state: "starting", model_name: "Qwen3.5-4B-Q4_K_M.gguf" } },
    { key_present: true, local_ai: { configured: true, state: "ready", model_name: "Qwen3.5-4B-Q4_K_M.gguf" } },
  ];

  const controller = createLocalAIPromptController({
    getMode: () => "manual",
    hasControlToken: () => true,
    pollIntervalMs: 1,
    pollTimeoutMs: 5000,
    fetchStatus: async () => {
      if (startCalls === 0) {
        return {
          key_present: false,
          local_ai: { configured: true, state: "stopped", model_name: "Qwen3.5-4B-Q4_K_M.gguf" },
        };
      }
      const next = pollStates[Math.min(pollIdx, pollStates.length - 1)];
      pollIdx += 1;
      return next;
    },
    startSidecar: async () => {
      startCalls += 1;
      return { ok: true, local_ai: { configured: true, state: "starting", model_name: "Qwen3.5-4B-Q4_K_M.gguf" } };
    },
    onRender: (view) => renders.push(view),
    onStartSync: async () => {
      syncCalls += 1;
    },
  });

  await controller.onPyStale();
  assert.equal(renders.at(-1).kind, "start_local");

  const result = await controller.startAndSync();
  assert.equal(result.ok, true);
  assert.equal(startCalls, 1);
  assert.equal(syncCalls, 1);
  assert.equal(renders.at(-1).visible, false);
});

test("startAndSync surfaces sidecar errors with retry and aborts cleanly on dismiss", async () => {
  const renders = [];
  let syncCalls = 0;
  let failOnce = true;

  const controller = createLocalAIPromptController({
    getMode: () => "manual",
    hasControlToken: () => true,
    pollIntervalMs: 1,
    fetchStatus: async () => {
      if (failOnce) {
        return {
          key_present: false,
          local_ai: { configured: true, state: "error", error: "CUDA OOM", model_name: "Qwen3.5-4B-Q4_K_M.gguf" },
        };
      }
      return {
        key_present: true,
        local_ai: { configured: true, state: "ready", model_name: "Qwen3.5-4B-Q4_K_M.gguf" },
      };
    },
    startSidecar: async () => ({
      ok: true,
      local_ai: { configured: true, state: "starting", model_name: "Qwen3.5-4B-Q4_K_M.gguf" },
    }),
    onRender: (view) => renders.push(view),
    onStartSync: async () => {
      syncCalls += 1;
    },
  });

  const failed = await controller.startAndSync();
  assert.equal(failed.ok, false);
  assert.equal(syncCalls, 0);
  assert.equal(renders.at(-1).kind, "error");
  assert.equal(renders.at(-1).canRetry, true);
  assert.match(renders.at(-1).error, /CUDA OOM/);

  failOnce = false;
  const retried = await controller.startAndSync();
  assert.equal(retried.ok, true);
  assert.equal(syncCalls, 1);
});

test("waitForLocalAIReady enforces timeout cap and respects AbortSignal", async () => {
  let fakeTime = 0;
  const timedOut = await waitForLocalAIReady({
    fetchStatus: async () => ({ local_ai: { state: "starting" } }),
    intervalMs: 500,
    timeoutMs: 1500,
    now: () => fakeTime,
    sleep: async (ms) => {
      fakeTime += ms;
      return true;
    },
  });
  assert.equal(timedOut.ok, false);
  assert.equal(timedOut.error, "local_ai_failed");
  assert.match(timedOut.message, /Timed out/);

  const ac = new AbortController();
  const pending = waitForLocalAIReady({
    fetchStatus: async () => ({ local_ai: { state: "starting" } }),
    intervalMs: 10_000,
    timeoutMs: 90_000,
    signal: ac.signal,
  });
  setTimeout(() => ac.abort(), 15);
  const cancelled = await pending;
  assert.equal(cancelled.ok, false);
  assert.equal(cancelled.error, "cancelled");
});

test("Wave 4 [FE2-08]: thrown exceptions from startSidecar or waitForReady reset starting so retries succeed", async () => {
  let startAttempts = 0;
  let waitAttempts = 0;
  let syncCalls = 0;

  const controller = createLocalAIPromptController({
    getMode: () => "manual",
    hasControlToken: () => true,
    pollIntervalMs: 1,
    startSidecar: async () => {
      startAttempts += 1;
      if (startAttempts === 1) {
        throw new Error("transient startSidecar boom");
      }
      return { ok: true, local_ai: { configured: true, state: "starting", model_name: "local-4b" } };
    },
    waitForReady: async () => {
      waitAttempts += 1;
      if (waitAttempts === 1) {
        throw new Error("transient waitForReady boom");
      }
      return { ok: true, local_ai: { configured: true, state: "ready", model_name: "local-4b" } };
    },
    onStartSync: async () => { syncCalls += 1; },
  });

  // 1. Exception in startSidecar must NOT leave starting wedged.
  await assert.rejects(() => controller.startAndSync(), /transient startSidecar boom/);
  assert.equal(controller.getState().starting, false);

  // 2. Exception in waitForReady must NOT leave starting wedged.
  await assert.rejects(() => controller.startAndSync(), /transient waitForReady boom/);
  assert.equal(controller.getState().starting, false);

  // 3. Subsequent retry succeeds cleanly without returning { error: "busy" }.
  const okRes = await controller.startAndSync();
  assert.equal(okRes.ok, true);
  assert.equal(controller.getState().starting, false);
  assert.equal(syncCalls, 1);
});
