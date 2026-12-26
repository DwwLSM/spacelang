import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  buildLoadProfiles,
  createBrowserAIEngine,
  createNativeLogTracker,
  isUserCancellation,
  probeWebGPU,
  resolveHuggingFaceModel,
  selectGgufFromTree,
} from "../../../spacelang/opt_sp/static/js/browser-ai-engine.js";
import { createAIProvider, normaliseOpenAIBaseUrl } from "../../../spacelang/opt_sp/static/js/ai-provider.js";
import { validateTrustedWllamaUrl } from "../../../spacelang/opt_sp/static/js/runtime-env.js";
import { normalizeChatLinkHref } from "../../../spacelang/opt_sp/static/js/chat-panel.js";

function makeMemoryStorage() {
  const map = new Map();
  return {
    getItem: (k) => (map.has(k) ? map.get(k) : null),
    setItem: (k, v) => map.set(k, String(v)),
    removeItem: (k) => map.delete(k),
  };
}

function makeFakeBrowserEngine({
  webgpuSupported = true,
  cached = false,
  streamChunks = ["Hello ", "SpaceLang!"],
  refineReplies = ["print(5)"],
} = {}) {
  let loaded = false;
  let loadedModel = null;
  let loadCalls = 0;
  let unloadCalls = 0;
  let replyIndex = 0;

  return {
    stats: () => ({ loaded, loadCalls, unloadCalls }),
    probe: async () => ({
      webgpu: {
        supported: webgpuSupported,
        tier: webgpuSupported ? "webgpu" : "unavailable",
        detail: webgpuSupported ? "WebGPU ready (Test GPU)." : "WebGPU unavailable.",
      },
      resolved: {
        repo: "dawenwenL/spacelang-qwen3.5-4b-gguf",
        path: "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
        filename: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
        url: "https://huggingface.co/dawenwenL/spacelang-qwen3.5-4b-gguf/resolve/main/run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
        sizeBytes: 2_500_000_000,
      },
      cache: { cached, sizeBytes: cached ? 2_500_000_000 : 0 },
      estimatedBytes: 2_500_000_000,
      loaded,
      loadedModel,
      loadedWithWebGPU: webgpuSupported,
    }),
    load: async ({ allowCpuFallback = false, onProgress = () => {} } = {}) => {
      if (!webgpuSupported && !allowCpuFallback) {
        const err = new Error("WebGPU unavailable.");
        err.code = "webgpu_unavailable";
        throw err;
      }
      loadCalls += 1;
      onProgress({
        phase: "downloading",
        percent: 50,
        bytesDownloaded: 1_250_000_000,
        totalBytes: 2_500_000_000,
        speedMbps: 42.5,
        detail: "Fetching GGUF…",
      });
      onProgress({
        phase: "initializing",
        percent: 100,
        bytesDownloaded: 2_500_000_000,
        totalBytes: 2_500_000_000,
        speedMbps: 45.0,
        detail: "Initializing WebGPU…",
      });
      loaded = true;
      loadedModel = {
        label: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
        sizeBytes: 2_500_000_000,
      };
      return { ok: true, model: loadedModel, webgpu: webgpuSupported };
    },
    cancelLoad: () => {},
    unload: async () => {
      unloadCalls += 1;
      loaded = false;
      loadedModel = null;
    },
    chatStream: async ({ messages, signal, onDelta = () => {} } = {}) => {
      if (signal?.aborted) return { ok: false, aborted: true, text: "", truncated: false };
      const isSync = messages?.[0]?.content?.includes("Python") && !messages?.[0]?.content?.includes("assistant");
      if (isSync) {
        const out = refineReplies[Math.min(replyIndex++, refineReplies.length - 1)];
        onDelta(out, out);
        return { ok: true, aborted: false, text: out, truncated: false, model: loadedModel?.label };
      }
      let acc = "";
      for (const chunk of streamChunks) {
        if (signal?.aborted) return { ok: false, aborted: true, text: acc, truncated: false };
        acc += chunk;
        onDelta(chunk, acc);
      }
      return { ok: true, aborted: false, text: acc, truncated: false, model: loadedModel?.label };
    },
    isLoaded: () => loaded,
    getLoadedModel: () => loadedModel,
    isWebGPU: () => webgpuSupported,
  };
}

test("selectGgufFromTree prefers root over subfolders and lexicographically newest subfolder", () => {
  const entries = [
    { path: "run02_1_preview/Qwen3.5-4B.Q4_K_M.gguf", size: 2500 },
    { path: "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", size: 2600 },
    { path: "run03/mmproj-F16.gguf", size: 500 },
  ];
  const chosen = selectGgufFromTree(entries, "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf");
  assert.equal(chosen.path, "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf");

  const fallbackEntries = [
    { path: "run02_1_preview/Qwen3.5-4B.Q4_K_M.gguf", size: 2500 },
    { path: "run03/Qwen3.5-4B.Q4_K_M.gguf", size: 2600 },
  ];
  const fallbackChosen = selectGgufFromTree(fallbackEntries, "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf");
  assert.equal(fallbackChosen.path, "run03/Qwen3.5-4B.Q4_K_M.gguf");

  const withRoot = [
    ...fallbackEntries,
    { path: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", size: 2700 },
  ];
  assert.equal(
    selectGgufFromTree(withRoot, "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf").path,
    "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
  );
});

test("static mode recommends Browser AI, makes zero /api/* requests, and gates loading on explicit confirmation", async () => {
  let serverStatusCalls = 0;
  const fakeEngine = makeFakeBrowserEngine({
    streamChunks: ["Use:\n```spasm\n", "PUSH_INT 5\nHALT\n```"],
  });
  const fetchImpl = async (url) => {
    if (String(url).includes("api/")) throw new Error(`Unexpected /api/ fetch in static mode: ${url}`);
    return { ok: false, status: 404, text: async () => "", json: async () => ({}) };
  };

  const provider = createAIProvider({
    staticMode: true,
    browserEngine: fakeEngine,
    fetchImpl,
    fetchServerStatus: async () => {
      serverStatusCalls += 1;
      return null;
    },
    getKernel: async () => ({
      convert: async (src, kind) => ({
        ok: true,
        texts: kind === "spasm" ? { sp: "   \n " } : { spasm: "PUSH_INT 5\nHALT" },
      }),
      verifyPy: async () => ({ ok: true, verification: "exact" }),
    }),
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  const snap0 = await provider.probeReadiness();
  assert.equal(snap0.recommendedMode, "browser");
  assert.equal(snap0.readiness.server.reachable, false);
  assert.equal(serverStatusCalls, 0);
  assert.equal(fakeEngine.stats().loadCalls, 0);

  // Chatting before explicit Load fails cleanly without triggering download.
  await assert.rejects(
    () => provider.streamChat({ page: "studio", messages: [{ role: "user", content: "hi" }] }),
    (err) => err?.code === "browser_ai_not_loaded",
  );
  assert.equal(fakeEngine.stats().loadCalls, 0);

  // Explicit user confirmation loads Browser AI with progress events.
  const progressEvents = [];
  provider.subscribe((s) => {
    if (s.progress) progressEvents.push(s.progress.phase);
  });
  const loadRes = await provider.loadBrowserAI();
  assert.equal(loadRes.ok, true);
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "ready");
  assert.ok(progressEvents.includes("downloading"));

  // Streaming chat compiles ```spasm block to ```sp automatically via Wasm kernel.
  const deltas = [];
  const chatRes = await provider.streamChat({
    page: "studio",
    messages: [{ role: "user", content: "push 5" }],
    onDelta: (d) => deltas.push(d),
  });
  assert.equal(chatRes.ok, true);
  assert.equal(deltas.length, 2);
  assert.match(chatRes.text, /```sp\n   \n \n```/);

  // Mid-stream abort cancels cleanly.
  const ac = new AbortController();
  ac.abort();
  const aborted = await provider.streamChat({
    page: "studio",
    messages: [{ role: "user", content: "cancel me" }],
    signal: ac.signal,
  });
  assert.equal(aborted.aborted, true);

  // Unload frees browser model cleanly.
  await provider.unloadBrowserAI();
  assert.equal(fakeEngine.stats().unloadCalls, 1);
  assert.equal(provider.getState().activeMode, "none");
  assert.equal(provider.getState().status, "idle");
});

test("Browser AI refinePy runs local Pyodide verifyPy and bounded self-repair retry", async () => {
  const fakeEngine = makeFakeBrowserEngine({
    refineReplies: ["```python\nprint(999)\n```", "```python\nprint(5)\n```"],
  });
  const verifyCalls = [];
  const provider = createAIProvider({
    staticMode: true,
    browserEngine: fakeEngine,
    fetchImpl: async () => ({ ok: false, status: 404, text: async () => "", json: async () => ({}) }),
    getSettings: () => ({ verify_mode: "behavioral", max_repairs: 1, disable_thinking: true }),
    getKernel: async () => ({
      convert: async (src, kind) => ({
        ok: true,
        texts: kind === "py" ? { spasm: `PUSH_INT ${src.includes("5") ? 5 : 999}\nHALT` } : { sp: " " },
      }),
      verifyPy: async (py) => {
        verifyCalls.push(py);
        if (py.includes("999")) {
          return {
            ok: false,
            error: "not_equivalent",
            first: { index: 0, want: "PUSH_INT 5", got: "PUSH_INT 999" },
            detail: "mismatch",
          };
        }
        return { ok: true, verification: "exact" };
      },
    }),
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  await provider.loadBrowserAI();
  const res = await provider.refinePy({
    py: "",
    spasm: "PUSH_INT 5\nHALT",
  });
  assert.equal(res.ok, true);
  assert.equal(res.py, "print(5)");
  assert.equal(res.attempts, 2);
  assert.deepEqual(verifyCalls, ["print(999)", "print(5)"]);
});

test("static custom OpenAI-compatible SSE endpoint streams and disconnects cleanly", async () => {
  const ssePayload = [
    'data: {"model":"local-4b","choices":[{"delta":{"content":"Hi "},"finish_reason":null}]}\n\n',
    'data: {"model":"local-4b","choices":[{"delta":{"content":"there"},"finish_reason":"stop"}]}\n\n',
    "data: [DONE]\n\n",
  ].join("");

  const fetchImpl = async (url) => {
    if (String(url).endsWith("/chat/completions")) {
      const encoder = new TextEncoder();
      const stream = new ReadableStream({
        start(controller) {
          controller.enqueue(encoder.encode(ssePayload));
          controller.close();
        },
      });
      return {
        ok: true,
        status: 200,
        headers: new Headers({ "Content-Type": "text/event-stream" }),
        body: stream,
      };
    }
    return { ok: false, status: 404, text: async () => "", json: async () => ({}) };
  };

  const provider = createAIProvider({
    staticMode: true,
    browserEngine: makeFakeBrowserEngine({ webgpuSupported: false }),
    fetchImpl,
    getKernel: async () => ({ convert: async () => ({ ok: true, texts: {} }) }),
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  await provider.connectCustomEndpoint({
    baseUrl: "http://127.0.0.1:8080/v1",
    model: "local-4b",
  });
  assert.equal(provider.getState().activeMode, "custom");

  const deltas = [];
  const res = await provider.streamChat({
    page: "home",
    messages: [{ role: "user", content: "hello" }],
    onDelta: (d) => deltas.push(d),
  });
  assert.equal(res.ok, true);
  assert.equal(res.text, "Hi there");
  assert.deepEqual(deltas, ["Hi ", "there"]);

  provider.disconnectCustomEndpoint();
  assert.equal(provider.getState().activeMode, "none");
});

test("ASGI server mode recommends Server AI and supports switching to Browser AI", async () => {
  const fakeEngine = makeFakeBrowserEngine();
  const provider = createAIProvider({
    staticMode: false,
    browserEngine: fakeEngine,
    fetchImpl: async () => ({ ok: false, status: 404, text: async () => "", json: async () => ({}) }),
    fetchServerStatus: async () => ({
      model: "SpaceLang-Qwen3.5-4B",
      base_url: "http://127.0.0.1:8089/v1",
      key_present: true,
      local_ai: { configured: true, state: "ready", model_name: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", port: 8089 },
    }),
    getControlTokenFn: () => "tok-1234",
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  const snap = await provider.probeReadiness();
  assert.equal(snap.recommendedMode, "server");
  assert.equal(snap.activeMode, "server");
  assert.equal(snap.status, "ready");
  assert.equal(provider.resolveExecutionMode(), "server");

  // Switching to Browser AI works in full-stack mode too.
  await provider.loadBrowserAI();
  assert.equal(provider.resolveExecutionMode(), "browser");
});

test("createBrowserAIEngine reports unavailable WebGPU cleanly before importing wllama", async () => {
  let imported = false;
  const engine = createBrowserAIEngine({
    nav: {},
    importWllama: async () => {
      imported = true;
      return {};
    },
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });

  await assert.rejects(
    () => engine.load({ allowCpuFallback: false }),
    (err) => err?.code === "webgpu_unavailable",
  );
  assert.equal(imported, false);
});

test("isUserCancellation separates genuine AbortError from WllamaRuntimeError and Emscripten Aborted", () => {
  const userAbort = new Error("Operation aborted");
  userAbort.name = "AbortError";
  assert.equal(isUserCancellation(userAbort), true);

  const ac = new AbortController();
  ac.abort();
  assert.equal(isUserCancellation(new Error("anything"), ac.signal), true);

  const runtimeAbort = new Error("(ABORT) Aborted(OOM)");
  runtimeAbort.name = "RuntimeError";
  assert.equal(isUserCancellation(runtimeAbort), false);

  const bareEmscriptenAbort = new Error("Aborted(Assertion failed)");
  assert.equal(isUserCancellation(bareEmscriptenAbort), false);

  const crashed = new Error("wllama has crashed, please reload the module");
  assert.equal(isUserCancellation(crashed), false);
});

test("probeWebGPU requests high-performance adapter and checks shader-f16, buffer limits, and software fallback", async () => {
  const requestedOpts = [];
  const healthyNav = {
    userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
    gpu: {
      requestAdapter: async (opts) => {
        requestedOpts.push(opts);
        return {
          info: { description: "NVIDIA RTX 4070", vendor: "nvidia" },
          features: new Set(["shader-f16", "subgroups"]),
          limits: {
            maxBufferSize: 2 * 1024 * 1024 * 1024,
            maxStorageBufferBindingSize: 1024 * 1024 * 1024,
          },
        };
      },
    },
  };
  const healthy = await probeWebGPU(healthyNav, { WebAssembly: { Suspending: () => {} }, crossOriginIsolated: false });
  assert.deepEqual(requestedOpts[0], { powerPreference: "high-performance" });
  assert.equal(healthy.supported, true);
  assert.equal(healthy.tier, "webgpu");
  assert.equal(healthy.shaderF16, true);
  assert.equal(healthy.subgroups, true);
  assert.match(healthy.detail, /shader-f16/);

  const tightNav = {
    userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
    gpu: {
      requestAdapter: async () => ({
        info: { description: "Intel Iris Xe", vendor: "intel" },
        features: new Set([]),
        limits: {
          maxBufferSize: 512 * 1024 * 1024,
          maxStorageBufferBindingSize: 128 * 1024 * 1024,
        },
      }),
    },
  };
  const tight = await probeWebGPU(tightNav, { WebAssembly: { Suspending: () => {} } });
  assert.equal(tight.tier, "low_vram");
  assert.equal(tight.shaderF16, false);
  assert.ok(tight.warnings.some((w) => /shader-f16/i.test(w)));
  assert.ok(tight.warnings.some((w) => /maxStorageBufferBindingSize/i.test(w)));
  const tightProfiles = buildLoadProfiles({ requestedGpu: true, webgpu: tight, cfgCtxSize: 4096 });
  assert.equal(tightProfiles[0].token_embd_on_gpu, false);
  assert.equal(tightProfiles[0].n_parallel, 1);
  assert.equal(tightProfiles[0].n_ctx, 3072);

  const swNav = {
    userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
    gpu: {
      requestAdapter: async () => ({
        isFallbackAdapter: true,
        info: { description: "Google SwiftShader", vendor: "google" },
        features: new Set([]),
        limits: { maxBufferSize: 256 * 1024 * 1024, maxStorageBufferBindingSize: 128 * 1024 * 1024 },
      }),
    },
  };
  const sw = await probeWebGPU(swNav, { WebAssembly: { Suspending: () => {} } });
  assert.equal(sw.tier, "software");
  assert.equal(sw.isFallbackAdapter, true);
});

test("createNativeLogTracker parses WebGPU full offload, hybrid offload, and silent CPU fallback", () => {
  const full = createNativeLogTracker({ forwardConsole: null });
  full.logger.debug("ggml_webgpu: adapter_info: vendor_id: 4318 | vendor: nvidia | architecture: ampere | device_id: 1 | name: RTX | device_desc: NVIDIA RTX 4070");
  full.logger.debug("load_tensors: offloaded 33/33 layers to GPU");
  full.logger.debug("load_tensors:       WebGPU model buffer size =  2480.50 MiB");
  full.logger.debug("llama_kv_cache:     WebGPU KV buffer size =    64.00 MiB");
  const fullSum = full.summarizeBackend({ requestedGpu: true, ctxSize: 4096, numThreads: 1 });
  assert.equal(fullSum.backend, "webgpu");
  assert.equal(fullSum.verified, true);
  assert.equal(fullSum.silentCpuFallback, false);
  assert.equal(fullSum.offloadedLayers, 33);
  assert.equal(fullSum.totalLayers, 33);
  assert.match(fullSum.gpuDevice, /NVIDIA RTX 4070/);
  assert.match(fullSum.summary, /33\/33 GPU layers/);

  const hybrid = createNativeLogTracker({ forwardConsole: null });
  hybrid.logger.debug("load_tensors: offloaded 20/33 layers to GPU");
  const hybridSum = hybrid.summarizeBackend({ requestedGpu: true, ctxSize: 2048, numThreads: 1 });
  assert.equal(hybridSum.backend, "hybrid");
  assert.equal(hybridSum.silentCpuFallback, false);

  const fallback = createNativeLogTracker({ forwardConsole: null });
  fallback.logger.error("ggml_webgpu: Failed to get a device: adapter lost");
  fallback.logger.debug("load_tensors: offloaded 0/33 layers to GPU");
  fallback.logger.debug("load_tensors:          CPU model buffer size =  2685.00 MiB");
  const fbSum = fallback.summarizeBackend({ requestedGpu: true, ctxSize: 2048, numThreads: 1 });
  assert.equal(fbSum.backend, "cpu");
  assert.equal(fbSum.silentCpuFallback, true);
  assert.equal(fbSum.webgpuInitFailed, true);
  assert.ok(fbSum.warnings.some((w) => /fell back/i.test(w)));
});

test("WllamaRuntimeError crash during chatStream surfaces real diagnostics and resets dead worker", async () => {
  const loadCalls = [];
  let exitCalls = 0;

  class MockWllama {
    constructor(_paths, cfg) {
      this.cfg = cfg;
      this.proxy = { exited: false, failure: null };
    }
    isSupportWebGPU() { return true; }
    isMultithread() { return false; }
    getNumThreads() { return 1; }
    isModelLoaded() { return !this.proxy.exited; }
    async loadModelFromUrl(_url, params) {
      loadCalls.push({ params, suppressNativeLog: this.cfg.suppressNativeLog });
      // First attempt simulates WebGPU OOM so fallback retry is also verified.
      if (loadCalls.length === 1) {
        this.cfg.logger.error("ggml_webgpu: failed to allocate compute buffers");
        const oom = new Error("(ABORT) Aborted(OOM)");
        oom.name = "RuntimeError";
        throw oom;
      }
      this.cfg.logger.debug("ggml_webgpu: adapter_info: vendor: nvidia | device_desc: Test RTX");
      this.cfg.logger.debug("load_tensors: offloaded 33/33 layers to GPU");
      this.cfg.logger.debug("load_tensors: WebGPU model buffer size = 2500.00 MiB");
    }
    async createChatCompletion(opts) {
      if (opts.abortSignal?.aborted) {
        const ab = new Error("Operation aborted");
        ab.name = "AbortError";
        throw ab;
      }
      this.cfg.logger.error("ggml_webgpu: Device lost! Reason: 1, Message: GPU watchdog timeout");
      const crash = new Error("(ABORT) Aborted()");
      crash.name = "RuntimeError";
      this.proxy.failure = crash;
      throw crash;
    }
    async exit() {
      exitCalls += 1;
      this.proxy.exited = true;
    }
  }

  const healthyNav = {
    userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
    gpu: {
      requestAdapter: async () => ({
        info: { description: "Test RTX", vendor: "nvidia" },
        features: new Set(["shader-f16"]),
        limits: {
          maxBufferSize: 2 * 1024 * 1024 * 1024,
          maxStorageBufferBindingSize: 1024 * 1024 * 1024,
        },
      }),
    },
  };

  let fatalObserved = null;
  const engine = createBrowserAIEngine({
    nav: healthyNav,
    env: { WebAssembly: { Suspending: () => {} }, crossOriginIsolated: false },
    importWllama: async () => ({ Wllama: MockWllama }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
    onFatalError: (err) => { fatalObserved = err; },
  });

  const provider = createAIProvider({
    staticMode: true,
    browserEngine: engine,
    fetchImpl: async () => ({ ok: false, status: 404, text: async () => "", json: async () => ({}) }),
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  const loadRes = await provider.loadBrowserAI();
  assert.equal(loadRes.ok, true);
  assert.equal(loadCalls.length, 2);
  assert.equal(loadCalls[0].suppressNativeLog, false);
  assert.equal(loadCalls[0].params.n_parallel, 1);
  assert.equal(loadCalls[0].params.n_ctx, 4096);
  assert.equal(loadCalls[0].params.token_embd_on_gpu, true);
  // Second profile stepped down safely after OOM retry.
  assert.equal(loadCalls[1].params.n_parallel, 1);
  assert.equal(loadCalls[1].params.n_ctx, 3072);
  assert.equal(loadCalls[1].params.token_embd_on_gpu, false);
  assert.equal(loadCalls[1].params.n_ubatch, 128);
  assert.equal(loadCalls[1].params.n_ctx_checkpoints, 0);
  assert.equal(provider.getState().browserBackend?.backend, "webgpu");
  assert.equal(provider.getState().browserBackend?.offloadedLayers, 33);

  // Submitting a prompt that triggers a fatal WllamaRuntimeError must NOT look like user abort.
  await assert.rejects(
    () => provider.streamChat({ page: "studio", messages: [{ role: "user", content: "hi" }] }),
    (err) => {
      assert.equal(err.code, "browser_ai_oom");
      assert.equal(err.fatal, true);
      assert.match(err.message, /Device lost!/i);
      assert.ok(Array.isArray(err.diagnostics) && err.diagnostics.some((l) => /Device lost!/i.test(l)));
      return true;
    },
  );
  assert.ok(fatalObserved !== null);
  assert.equal(engine.isLoaded(), false);
  assert.ok(exitCalls >= 2);
  assert.equal(provider.getState().activeMode, "none");
  assert.equal(provider.getState().status, "error");
  assert.match(provider.getState().error, /Device lost!/i);
  assert.ok(provider.getState().diagnostics.some((l) => /Device lost!/i.test(l)));
});

test("silent CPU fallback inside wllama sets isWebGPU() to false and reports cpu backend honestly", async () => {
  class CpuFallbackWllama {
    constructor(_paths, cfg) { this.cfg = cfg; }
    isSupportWebGPU() { return true; }
    isMultithread() { return false; }
    getNumThreads() { return 1; }
    async loadModelFromUrl() {
      this.cfg.logger.error("ggml_webgpu: Failed to get a device: GPU blocked");
      this.cfg.logger.debug("load_tensors: offloaded 0/33 layers to GPU");
      this.cfg.logger.debug("load_tensors: CPU model buffer size = 2685.00 MiB");
    }
    async exit() {}
  }

  const engine = createBrowserAIEngine({
    nav: {
      userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
      gpu: {
        requestAdapter: async () => ({
          info: { description: "GPU" },
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 2 * 1024 * 1024 * 1024, maxStorageBufferBindingSize: 1024 * 1024 * 1024 },
        }),
      },
    },
    env: { WebAssembly: { Suspending: () => {} } },
    importWllama: async () => ({ Wllama: CpuFallbackWllama }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });

  const res = await engine.load();
  assert.equal(res.ok, true);
  assert.equal(res.webgpu, false);
  assert.equal(engine.isWebGPU(), false);
  assert.equal(res.backend.backend, "cpu");
  assert.equal(res.backend.silentCpuFallback, true);
});

test("normalizeChatLinkHref rewrites allowlisted routes for static subpaths and app.js avoids root-relative fibonacci fetch", () => {
  const makeDoc = (mode) => ({
    querySelector: (sel) => (sel === 'meta[name="opt-sp-runtime"]' ? { content: mode } : null),
  });
  const staticDoc = makeDoc("static");
  const serverDoc = makeDoc("server");

  assert.equal(normalizeChatLinkHref("/editor", staticDoc), "./editor.html");
  assert.equal(normalizeChatLinkHref("/studio?tab=1", staticDoc), "./studio.html?tab=1");
  assert.equal(normalizeChatLinkHref("/visualizer#step-4", staticDoc), "./visualize.html#step-4");
  assert.equal(normalizeChatLinkHref("/docs#core-ir", staticDoc), "./docs.html#core-ir");
  assert.equal(normalizeChatLinkHref("/tutorial", staticDoc), "./tutorial.html");
  assert.equal(normalizeChatLinkHref("./docs.html#intro", staticDoc), "./docs.html#intro");

  assert.equal(normalizeChatLinkHref("/studio#top", serverDoc), "/studio#top");
  assert.equal(normalizeChatLinkHref("/visualizer", serverDoc), "/visualizer");
  assert.equal(normalizeChatLinkHref("https://example.com/docs", staticDoc), "https://example.com/docs");
  assert.equal(normalizeChatLinkHref("javascript:alert(1)", staticDoc), null);
  assert.equal(normalizeChatLinkHref("/api/llm-status", staticDoc), null);

  const appSource = readFileSync(
    new URL("../../../spacelang/opt_sp/static/js/app.js", import.meta.url),
    "utf-8",
  );
  assert.doesNotMatch(appSource, /fetch\(\s*["']\/examples\/fibonacci\.sp["']\s*\)/);
  assert.match(appSource, /new URL\(\s*["']\.\.\/examples\/fibonacci\.sp["']\s*,\s*import\.meta\.url\s*\)/);
});

test("probeReadiness mid-download does not clobber activeMode='browser' or download progress", async () => {
  let resolveLoad;
  let loaded = false;
  const fakeEngine = {
    async probe() {
      return {
        webgpu: { supported: true, tier: "webgpu", detail: "WebGPU ready." },
        resolved: { filename: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", sizeBytes: 2_600_000_000 },
        cache: { cached: false, sizeBytes: 0 },
        estimatedBytes: 2_600_000_000,
      };
    },
    async load({ onProgress }) {
      onProgress({
        phase: "downloading",
        percent: 42,
        bytesDownloaded: 1_092_000_000,
        totalBytes: 2_600_000_000,
        speedMbps: 30,
        detail: "Fetching SpaceLang-Qwen3.5-4B.Q4_K_M.gguf…",
      });
      return await new Promise((resolve) => { resolveLoad = resolve; });
    },
    cancelLoad() {},
    async unload() { loaded = false; },
    isLoaded: () => loaded,
    getBackendSummary: () => ({ backend: "webgpu", summary: "WebGPU · 33/33 GPU layers" }),
    getDiagnostics: () => [],
  };

  const provider = createAIProvider({
    staticMode: false,
    browserEngine: fakeEngine,
    fetchServerStatus: async () => ({
      key_present: true,
      model: "remote-model",
      local_ai: { state: "ready", configured: true, model_name: "Local 4B" },
    }),
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  const loadPromise = provider.loadBrowserAI();
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "downloading");
  assert.equal(provider.getState().progress?.percent, 42);

  await provider.probeReadiness();
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "downloading");
  assert.equal(provider.getState().progress?.percent, 42);
  assert.equal(provider.getState().readiness.server.reachable, true);

  loaded = true;
  resolveLoad({
    ok: true,
    model: { label: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", sizeBytes: 2_600_000_000 },
    webgpu: true,
    backend: { backend: "webgpu", summary: "WebGPU · 33/33 GPU layers" },
    diagnostics: ["[debug] offloaded 33/33 layers to GPU"],
  });
  const res = await loadPromise;
  assert.equal(res.ok, true);
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "ready");
});

test("rapid loadBrowserAI -> cancelBrowserLoad -> loadBrowserAI ignores stale rejections and late fatal callbacks", async () => {
  const attempts = [];
  let loaded = false;
  let capturedFatal = null;

  const controlledEngine = {
    async probe() {
      return {
        webgpu: { supported: true, tier: "webgpu", detail: "WebGPU ready." },
        resolved: { filename: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", sizeBytes: 2_600_000_000 },
        cache: { cached: false, sizeBytes: 0 },
        estimatedBytes: 2_600_000_000,
      };
    },
    load({ onProgress }) {
      const idx = attempts.length + 1;
      return new Promise((resolve, reject) => {
        attempts.push({ idx, resolve, reject, onProgress });
        onProgress({
          phase: "downloading",
          percent: idx * 10,
          bytesDownloaded: idx * 100_000_000,
          totalBytes: 2_600_000_000,
          speedMbps: 15,
          detail: `Attempt ${idx} downloading…`,
        });
      });
    },
    cancelLoad() {},
    async unload() { loaded = false; },
    isLoaded: () => loaded,
    getBackendSummary: () => ({ backend: "webgpu", summary: "WebGPU · attempt 2" }),
    getDiagnostics: () => ["[debug] attempt 2 ok"],
  };

  const provider = createAIProvider({
    staticMode: true,
    browserEngine: controlledEngine,
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  const p1 = provider.loadBrowserAI();
  assert.equal(attempts.length, 1);
  provider.cancelBrowserLoad();
  assert.equal(provider.getState().status, "idle");

  const p2 = provider.loadBrowserAI();
  assert.equal(attempts.length, 2);
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "downloading");
  assert.equal(provider.getState().progress?.percent, 20);

  // Stale progress and late rejection from attempt #1 must NOT clobber attempt #2.
  attempts[0].onProgress({ phase: "downloading", percent: 99, detail: "stale" });
  assert.equal(provider.getState().progress?.percent, 20);

  const staleErr = new Error("late abort/crash from attempt 1");
  staleErr.code = "browser_ai_crashed";
  staleErr.fatal = true;
  staleErr.loadGen = 1;
  attempts[0].reject(staleErr);
  const r1 = await p1;
  assert.equal(r1.ok, false);
  assert.equal(r1.error, "cancelled");
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "downloading");
  assert.equal(provider.getState().progress?.percent, 20);
  assert.equal(provider.getState().error, null);

  // Complete attempt #2 and verify state is intact.
  loaded = true;
  attempts[1].resolve({
    ok: true,
    model: { label: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", sizeBytes: 2_600_000_000 },
    webgpu: true,
    backend: { backend: "webgpu", summary: "WebGPU · attempt 2" },
    diagnostics: ["[debug] attempt 2 ok"],
  });
  const r2 = await p2;
  assert.equal(r2.ok, true);
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "ready");
  assert.equal(provider.getState().browserBackend?.summary, "WebGPU · attempt 2");
  assert.deepEqual(provider.getState().diagnostics, ["[debug] attempt 2 ok"]);

  // Also test the real engine's onFatalError guard when a superseded attempt crashes late.
  const realEngine = createBrowserAIEngine({
    nav: {
      userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
      gpu: {
        requestAdapter: async () => ({
          info: { description: "GPU" },
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 2 * 1024 * 1024 * 1024, maxStorageBufferBindingSize: 1024 * 1024 * 1024 },
        }),
      },
    },
    env: { WebAssembly: { Suspending: () => {} } },
    importWllama: async () => ({
      Wllama: class {
        constructor(_p, cfg) { this.cfg = cfg; }
        isSupportWebGPU() { return true; }
        async loadModelFromUrl() {
          this.cfg.logger.debug("load_tensors: offloaded 33/33 layers to GPU");
        }
        async createChatCompletion() {
          return await new Promise((_res, rej) => {
            setTimeout(() => {
              const e = new Error("(ABORT) stale worker crash");
              e.name = "RuntimeError";
              rej(e);
            }, 25);
          });
        }
        async exit() {}
      },
    }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
    onFatalError: (err) => { capturedFatal = err; },
  });

  await realEngine.load();
  const chatP = realEngine.chatStream({ messages: [{ role: "user", content: "hi" }] }).catch((e) => e);
  // Immediately start a newer load before the old chatStream fails.
  await realEngine.load();
  await chatP;
  // Stale crash from gen 1 must NOT trigger onFatalError or wipe gen 2's live engine.
  assert.equal(capturedFatal, null);
  assert.equal(realEngine.isLoaded(), true);
});

test("concurrent browser-ai-engine load() calls exit stale workers and leave only the latest attempt loaded", async () => {
  let adapterCall = 0;
  let resolveAdapter1;
  const instances = [];

  class OverlapWllama {
    constructor(_paths, cfg) {
      this.id = instances.length + 1;
      this.cfg = cfg;
      this.exited = false;
      this.loadedUrl = null;
      instances.push(this);
    }
    isSupportWebGPU() { return true; }
    async loadModelFromUrl(url) {
      this.loadedUrl = url;
      this.cfg.logger.debug(`load_tensors: offloaded 33/33 layers to GPU`);
      if (this.id === 1) {
        await new Promise((r) => setTimeout(r, 30));
      }
    }
    async exit() {
      this.exited = true;
    }
  }

  const engine = createBrowserAIEngine({
    nav: {
      userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
      gpu: {
        requestAdapter: async () => {
          adapterCall += 1;
          const adapter = {
            info: { description: `GPU-${adapterCall}` },
            features: new Set(["shader-f16"]),
            limits: { maxBufferSize: 2 * 1024 * 1024 * 1024, maxStorageBufferBindingSize: 1024 * 1024 * 1024 },
          };
          if (adapterCall === 1) {
            return await new Promise((resolve) => { resolveAdapter1 = () => resolve(adapter); });
          }
          return adapter;
        },
      },
    },
    env: { WebAssembly: { Suspending: () => {} } },
    importWllama: async () => ({ Wllama: OverlapWllama }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });

  // Start load #1 (paused inside probeWebGPU), then immediately start load #2.
  const firstPromise = engine.load({ override: { hfFile: "first.gguf" } });
  const secondPromise = engine.load({ override: { hfFile: "second.gguf" } });

  const secondRes = await secondPromise;
  assert.equal(secondRes.ok, true);
  assert.equal(secondRes.model.filename, "second.gguf");

  // Unblock load #1's stale probeWebGPU — it must cancel without touching load #2.
  resolveAdapter1();
  await assert.rejects(() => firstPromise, (err) => err.code === "cancelled" && err.name === "AbortError");
  assert.equal(engine.isLoaded(), true);
  assert.equal(engine.getLoadedModel()?.filename, "second.gguf");
  assert.equal(instances.length, 1);
  assert.equal(instances[0].exited, false);
});

test("Wave 3B: Browser AI rejects untrusted CDN origins and non-loopback plaintext HTTP URLs", async () => {
  assert.throws(
    () => validateTrustedWllamaUrl("https://evil.example/npm/@wllama/wllama@4.1.0/esm"),
    (err) => err?.code === "untrusted_cdn",
  );
  assert.throws(
    () => validateTrustedWllamaUrl("https://cdn.jsdelivr.net/npm/@wllama/wllama@4.1.0/../evil/esm"),
    (err) => err?.code === "untrusted_cdn",
  );
  assert.throws(
    () => validateTrustedWllamaUrl("https://cdn.jsdelivr.net/npm/@wllama/wllama@9.9.9/esm"),
    (err) => err?.code === "untrusted_cdn",
  );
  assert.equal(
    validateTrustedWllamaUrl("https://cdn.jsdelivr.net/npm/@wllama/wllama@4.1.0/esm/"),
    "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.1.0/esm",
  );

  // Direct GGUF URLs and custom endpoints require https:// outside loopback.
  await assert.rejects(
    () => resolveHuggingFaceModel({ repo: "http://mirror.example/model.gguf" }),
    (err) => err?.code === "bad_config",
  );
  const localGguf = await resolveHuggingFaceModel({ repo: "http://127.0.0.1:8080/model.gguf" });
  assert.equal(localGguf.url, "http://127.0.0.1:8080/model.gguf");

  assert.throws(
    () => normaliseOpenAIBaseUrl("http://api.example.com/v1"),
    (err) => err?.code === "bad_config",
  );
  assert.equal(normaliseOpenAIBaseUrl("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080/v1");
  assert.equal(normaliseOpenAIBaseUrl("http://localhost:8080/v1"), "http://localhost:8080/v1");
  assert.equal(normaliseOpenAIBaseUrl("http://[::1]:8080/v1"), "http://[::1]:8080/v1");
  assert.equal(normaliseOpenAIBaseUrl("https://api.example.com/v1"), "https://api.example.com/v1");

  let imported = false;
  const engine = createBrowserAIEngine({
    nav: {
      userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
      gpu: {
        requestAdapter: async () => ({
          info: { description: "Test GPU" },
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 2 * 1024 * 1024 * 1024, maxStorageBufferBindingSize: 1024 * 1024 * 1024 },
        }),
      },
    },
    env: { WebAssembly: { Suspending: () => {} } },
    importWllama: async () => {
      imported = true;
      return {};
    },
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });

  await assert.rejects(
    () => engine.load({ override: { cdnBase: "https://evil.example/wllama" } }),
    (err) => err?.code === "untrusted_cdn",
  );
  assert.equal(imported, false);
});

test("Wave 3B: unload() aborts in-flight chatStream() cleanly before exiting the worker", async () => {
  const events = [];
  class StreamingWllama {
    constructor(_paths, cfg) {
      this.cfg = cfg;
    }
    isSupportWebGPU() { return true; }
    async loadModelFromUrl() {
      this.cfg.logger.debug("load_tensors: offloaded 33/33 layers to GPU");
    }
    async createChatCompletion({ abortSignal, onData }) {
      onData({ choices: [{ delta: { content: "part-" } }] });
      await new Promise((_resolve, reject) => {
        if (abortSignal?.aborted) {
          const e = new Error("Aborted");
          e.name = "AbortError";
          reject(e);
          return;
        }
        abortSignal?.addEventListener("abort", () => {
          events.push("stream_aborted");
          const e = new Error("Aborted");
          e.name = "AbortError";
          reject(e);
        }, { once: true });
      });
    }
    async exit() {
      events.push("worker_exit");
    }
  }

  const engine = createBrowserAIEngine({
    nav: {
      userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
      gpu: {
        requestAdapter: async () => ({
          info: { description: "Test GPU" },
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 2 * 1024 * 1024 * 1024, maxStorageBufferBindingSize: 1024 * 1024 * 1024 },
        }),
      },
    },
    env: { WebAssembly: { Suspending: () => {} } },
    importWllama: async () => ({ Wllama: StreamingWllama }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
  });

  await engine.load();
  const streamPromise = engine.chatStream({
    messages: [{ role: "user", content: "hello" }],
  });
  await new Promise((r) => setTimeout(r, 10));
  await engine.unload();
  const streamResult = await streamPromise;
  assert.equal(streamResult.ok, false);
  assert.equal(streamResult.aborted, true);
  assert.equal(streamResult.text, "part-");
  assert.deepEqual(events, ["stream_aborted", "worker_exit"]);
});

test("Wave 1 [FE-01]: concurrent loadBrowserAI during activateServerAI/connectCustomEndpoint unload keeps state and prefs consistent", async () => {
  // Helper: fake engine with controllable unload() barrier so we can interleave mode switches.
  function makeDeferredEngine() {
    let loaded = true;
    let releaseUnload = null;
    const unloadStarted = new Promise((resolve) => {
      releaseUnload = { markStarted: resolve, release: null };
    });
    const engine = {
      isLoaded: () => loaded,
      probe: async () => ({
        webgpu: { supported: true, tier: "supported", detail: "Mock GPU" },
        resolved: null,
        cache: { cached: true, sizeBytes: 1234 },
        estimatedBytes: 1234,
      }),
      load: async () => {
        loaded = true;
        return {
          model: { label: "SpaceLang-Qwen3.5-4B", sizeBytes: 1234 },
          webgpu: { supported: true, tier: "supported" },
          backend: { backend: "webgpu" },
          diagnostics: [],
        };
      },
      cancelLoad: () => {},
      unload: () => new Promise((resolve) => {
        releaseUnload.markStarted();
        releaseUnload.release = () => {
          loaded = false;
          resolve();
        };
      }),
      getBackendSummary: () => ({ backend: "webgpu" }),
      getDiagnostics: () => [],
    };
    return { engine, unloadStarted, release: () => releaseUnload.release?.() };
  }

  // Case 1: ASGI mode — activateServerAI starts unloading Browser AI, user clicks loadBrowserAI before unload resolves.
  {
    const localMap = new Map();
    const sessionMap = new Map();
    const localStorage = {
      getItem: (k) => (localMap.has(k) ? localMap.get(k) : null),
      setItem: (k, v) => localMap.set(k, String(v)),
      removeItem: (k) => localMap.delete(k),
    };
    const sessionStorage = {
      getItem: (k) => (sessionMap.has(k) ? sessionMap.get(k) : null),
      setItem: (k, v) => sessionMap.set(k, String(v)),
      removeItem: (k) => sessionMap.delete(k),
    };
    const { engine, unloadStarted, release } = makeDeferredEngine();
    let statusFetched = false;
    const provider = createAIProvider({
      staticMode: false,
      browserEngine: engine,
      getControlTokenFn: () => "tok",
      fetchServerStatus: async () => {
        statusFetched = true;
        return { key_present: true, model: "ServerModel", local_ai: { state: "ready" } };
      },
      localStorageImpl: localStorage,
      sessionStorageImpl: sessionStorage,
    });

    const serverPromise = provider.activateServerAI({ action: "use" });
    await unloadStarted;
    const browserPromise = provider.loadBrowserAI();
    release();

    const [serverRes, browserRes] = await Promise.all([serverPromise, browserPromise]);
    assert.equal(serverRes.ok, false);
    assert.equal(serverRes.error, "cancelled");
    assert.equal(browserRes.ok, true);
    assert.equal(statusFetched, false);
    assert.equal(provider.getState().activeMode, "browser");
    assert.equal(provider.getState().status, "ready");
    assert.equal(provider.getState().prefs.preferredMode, "browser");
    assert.equal(JSON.parse(localStorage.getItem("opt-sp-ai-loader")).preferredMode, "browser");
  }

  // Case 2: Static mode — connectCustomEndpoint starts unloading Browser AI, user clicks loadBrowserAI before unload resolves.
  {
    const localMap = new Map();
    const sessionMap = new Map();
    const localStorage = {
      getItem: (k) => (localMap.has(k) ? localMap.get(k) : null),
      setItem: (k, v) => localMap.set(k, String(v)),
      removeItem: (k) => localMap.delete(k),
    };
    const sessionStorage = {
      getItem: (k) => (sessionMap.has(k) ? sessionMap.get(k) : null),
      setItem: (k, v) => sessionMap.set(k, String(v)),
      removeItem: (k) => sessionMap.delete(k),
    };
    const { engine, unloadStarted, release } = makeDeferredEngine();
    const provider = createAIProvider({
      staticMode: true,
      browserEngine: engine,
      localStorageImpl: localStorage,
      sessionStorageImpl: sessionStorage,
    });

    const customPromise = provider.connectCustomEndpoint({
      baseUrl: "http://127.0.0.1:8080/v1",
      model: "CustomModel",
    });
    await unloadStarted;
    const browserPromise = provider.loadBrowserAI();
    release();

    const [customRes, browserRes] = await Promise.all([customPromise, browserPromise]);
    assert.equal(customRes.ok, false);
    assert.equal(customRes.error, "cancelled");
    assert.equal(browserRes.ok, true);
    assert.equal(provider.getState().activeMode, "browser");
    assert.equal(provider.getState().status, "ready");
    assert.equal(provider.getState().prefs.preferredMode, "browser");
    assert.equal(JSON.parse(localStorage.getItem("opt-sp-ai-loader")).preferredMode, "browser");
  }
});

test("Wave 4 [FE2-01..04]: fatal crash after prior Custom/Server activation, stopOrCancelServerAI concurrency, and preflight gen guard", async () => {
  // 1. [FE2-01] Provider switched to Custom (bumping provider browserLoadGen to 1), then loaded Browser AI
  //    (provider browserLoadGen=2, while engine internal loadGen=1). A fatal crash emitted by engine.onFatalError
  //    with engine loadGen=1 MUST transition provider state to error (not get dropped by cross-module gen mismatch).
  {
    let engineOnFatal = null;
    let loaded = false;
    const realLikeEngine = {
      isLoaded: () => loaded,
      probe: async () => ({
        webgpu: { supported: true, tier: "webgpu", detail: "Mock GPU" },
        resolved: null,
        cache: { cached: false, sizeBytes: 0 },
        estimatedBytes: 1000,
      }),
      load: async () => {
        loaded = true;
        return {
          ok: true,
          loadGen: 1,
          model: { label: "SpaceLang-Qwen3.5-4B", sizeBytes: 1000 },
          webgpu: true,
          backend: { backend: "webgpu" },
          diagnostics: [],
        };
      },
      cancelLoad: () => {},
      unload: async () => { loaded = false; },
      chatStream: async () => {
        loaded = false;
        const err = new Error("WebGPU device lost");
        err.code = "browser_ai_oom";
        err.fatal = true;
        err.loadGen = 1;
        engineOnFatal?.(err);
        throw err;
      },
      getBackendSummary: () => ({ backend: "webgpu" }),
      getDiagnostics: () => ["[error] device lost"],
    };

    // Exercise createAIProvider's internal engine-callback path via a real createBrowserAIEngine instance.
    class CrashingWllama {
      constructor(_paths, cfg) { this.cfg = cfg; }
      isSupportWebGPU() { return true; }
      isMultithread() { return false; }
      getNumThreads() { return 1; }
      isModelLoaded() { return true; }
      async loadModelFromUrl() {
        this.cfg.logger.debug("load_tensors: offloaded 33/33 layers to GPU");
      }
      async createChatCompletion() {
        this.cfg.logger.error("ggml_webgpu: Device lost!");
        const e = new Error("(ABORT) Aborted()");
        e.name = "RuntimeError";
        throw e;
      }
      async exit() {}
    }

    const provider = createAIProvider({
      staticMode: true,
      browserEngine: null,
      fetchImpl: async () => ({ ok: false, status: 404, text: async () => "", json: async () => ({}) }),
      localStorageImpl: makeMemoryStorage(),
      sessionStorageImpl: makeMemoryStorage(),
    });
    // Also test direct custom->browser with mock engine whose loadGen=1 while provider browserLoadGen=2.
    const provider2 = createAIProvider({
      staticMode: true,
      browserEngine: realLikeEngine,
      fetchImpl: async () => ({ ok: false, status: 404, text: async () => "", json: async () => ({}) }),
      localStorageImpl: makeMemoryStorage(),
      sessionStorageImpl: makeMemoryStorage(),
    });
    await provider2.connectCustomEndpoint({ baseUrl: "http://127.0.0.1:8080/v1", model: "local" });
    const loadRes = await provider2.loadBrowserAI();
    assert.equal(loadRes.ok, true);
    assert.equal(provider2.getState().activeMode, "browser");

    await assert.rejects(
      () => provider2.streamChat({ page: "studio", messages: [{ role: "user", content: "hi" }] }),
      (err) => err?.fatal === true,
    );
    assert.equal(provider2.getState().activeMode, "none");
    assert.equal(provider2.getState().status, "error");
    assert.match(provider2.getState().error, /WebGPU device lost/);

    // Same scenario with real createBrowserAIEngine (where onFatalError is wired internally by createAIProvider).
    let capturedOnFatal = null;
    const wiredEngine = createBrowserAIEngine({
      nav: {
        userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
        gpu: {
          requestAdapter: async () => ({
            info: { description: "Test GPU" },
            features: new Set(["shader-f16"]),
            limits: { maxBufferSize: 2 * 1024 * 1024 * 1024, maxStorageBufferBindingSize: 1024 * 1024 * 1024 },
          }),
        },
      },
      env: { WebAssembly: { Suspending: () => {} } },
      importWllama: async () => ({ Wllama: CrashingWllama }),
      fetchImpl: async () => ({ ok: false, status: 404 }),
      onFatalError: (err) => { capturedOnFatal = err; },
    });
    const provider3 = createAIProvider({
      staticMode: true,
      browserEngine: wiredEngine,
      fetchImpl: async () => ({ ok: false, status: 404, text: async () => "", json: async () => ({}) }),
      localStorageImpl: makeMemoryStorage(),
      sessionStorageImpl: makeMemoryStorage(),
    });
    await provider3.connectCustomEndpoint({ baseUrl: "http://127.0.0.1:8080/v1", model: "local" });
    await provider3.loadBrowserAI();
    await assert.rejects(
      () => provider3.streamChat({ page: "studio", messages: [{ role: "user", content: "hi" }] }),
      (err) => err?.fatal === true,
    );
    assert.ok(capturedOnFatal !== null && capturedOnFatal.loadGen === 1);
    assert.equal(provider3.getState().activeMode, "none");
    assert.equal(provider3.getState().status, "error");
    provider.dispose();
  }

  // 2. [FE2-03] Concurrent loadBrowserAI while stopOrCancelServerAI is awaiting stop()
  //    must NOT be clobbered to idle when stop() resolves.
  {
    let resolveStop;
    const stopStarted = new Promise((r) => {
      resolveStop = { mark: r, done: null };
    });
    const provider = createAIProvider({
      staticMode: false,
      browserEngine: makeFakeBrowserEngine(),
      getControlTokenFn: () => "tok-abc",
      fetchServerStatus: async () => ({
        key_present: false,
        local_ai: { state: "stopped", configured: true },
      }),
      serverControl: {
        start: async () => ({ ok: true }),
        stop: () => new Promise((resolve) => {
          resolveStop.mark();
          resolveStop.done = () => resolve({ ok: true });
        }),
        provision: async () => ({ ok: true }),
        cancelProvision: async () => ({ ok: true }),
        waitForReady: async () => ({ ok: true }),
        refinePy: async () => ({ ok: true }),
      },
      localStorageImpl: makeMemoryStorage(),
      sessionStorageImpl: makeMemoryStorage(),
    });

    const stopP = provider.stopOrCancelServerAI();
    await stopStarted;
    const loadP = provider.loadBrowserAI();
    resolveStop.done();

    await Promise.all([stopP, loadP]);
    assert.equal(provider.getState().activeMode, "browser");
    assert.equal(provider.getState().status, "ready");
  }

  // 3. [FE2-02] Switching mode during streamChat preflight (loadPromptBundle) aborts stale browser dispatch.
  {
    let releasePromptFetch;
    const promptFetchStarted = new Promise((r) => {
      releasePromptFetch = { mark: r, done: null };
    });
    let chatDispatched = 0;
    const fakeEngine = makeFakeBrowserEngine();
    const origChat = fakeEngine.chatStream;
    fakeEngine.chatStream = async (...args) => {
      chatDispatched += 1;
      return origChat(...args);
    };

    const provider = createAIProvider({
      staticMode: true,
      browserEngine: fakeEngine,
      fetchImpl: (url) => {
        if (String(url).includes("ai-prompts.json")) {
          return new Promise((resolve) => {
            releasePromptFetch.mark();
            releasePromptFetch.done = () => resolve({ ok: false, status: 404, text: async () => "", json: async () => ({}) });
          });
        }
        return Promise.resolve({ ok: false, status: 404, text: async () => "", json: async () => ({}) });
      },
      localStorageImpl: makeMemoryStorage(),
      sessionStorageImpl: makeMemoryStorage(),
    });

    await provider.loadBrowserAI();
    const chatP = provider.streamChat({
      page: "studio",
      messages: [{ role: "user", content: "hello" }],
    });
    await promptFetchStarted;
    await provider.unloadBrowserAI();
    releasePromptFetch.done();

    const chatRes = await chatP;
    assert.equal(chatRes.aborted, true);
    assert.equal(chatDispatched, 0);
  }
});

test("Wave 4.1 [W4-WEB-01]: stopOrCancelServerAI preserves active Browser AI generation state and fatal error handling", async () => {
  class DelayedCrashWllama {
    constructor(_paths, cfg) {
      this.cfg = cfg;
      this.exited = false;
    }
    isSupportWebGPU() { return true; }
    isMultithread() { return false; }
    getNumThreads() { return 1; }
    isModelLoaded() { return !this.exited; }
    async loadModelFromUrl() {
      this.cfg.logger.debug("load_tensors: offloaded 33/33 layers to GPU");
    }
    async createChatCompletion() {
      this.cfg.logger.error("ggml_webgpu: Device lost after server stop");
      const err = new Error("(ABORT) Aborted()");
      err.name = "RuntimeError";
      throw err;
    }
    async exit() {
      this.exited = true;
    }
  }

  let controlToken = "";
  let stopCalls = 0;
  let capturedFatal = null;

  const engine = createBrowserAIEngine({
    nav: {
      userAgent: "Mozilla/5.0 Chrome/137.0.0.0",
      gpu: {
        requestAdapter: async () => ({
          info: { description: "Test RTX" },
          features: new Set(["shader-f16"]),
          limits: {
            maxBufferSize: 2 * 1024 * 1024 * 1024,
            maxStorageBufferBindingSize: 1024 * 1024 * 1024,
          },
        }),
      },
    },
    env: { WebAssembly: { Suspending: () => {} } },
    importWllama: async () => ({ Wllama: DelayedCrashWllama }),
    fetchImpl: async () => ({ ok: false, status: 404 }),
    onFatalError: (err) => { capturedFatal = err; },
  });

  const provider = createAIProvider({
    staticMode: false,
    browserEngine: engine,
    getControlTokenFn: () => controlToken,
    fetchServerStatus: async () => ({
      key_present: false,
      local_ai: { state: "stopped", configured: true },
    }),
    serverControl: {
      start: async () => ({ ok: true }),
      stop: async () => {
        stopCalls += 1;
        return { ok: true };
      },
      provision: async () => ({ ok: true }),
      cancelProvision: async () => ({ ok: true }),
      waitForReady: async () => ({ ok: true }),
      refinePy: async () => ({ ok: true }),
    },
    fetchImpl: async () => ({ ok: false, status: 404, text: async () => "", json: async () => ({}) }),
    localStorageImpl: makeMemoryStorage(),
    sessionStorageImpl: makeMemoryStorage(),
  });

  const loadRes = await provider.loadBrowserAI();
  assert.equal(loadRes.ok, true);
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "ready");

  // 1. Missing control token fails closed without touching Browser AI state.
  const unauthRes = await provider.stopOrCancelServerAI();
  assert.equal(unauthRes.ok, false);
  assert.equal(unauthRes.error, "unauthorized");
  assert.equal(stopCalls, 0);
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "ready");

  // 2. Valid control token stops the background server sidecar while preserving Browser AI state.
  controlToken = "tok-live";
  const stopRes = await provider.stopOrCancelServerAI();
  assert.equal(stopRes.ok, true);
  assert.equal(stopCalls, 1);
  assert.equal(provider.getState().activeMode, "browser");
  assert.equal(provider.getState().status, "ready");

  // 3. Subsequent real WebGPU fatal crash still fires and transitions provider to error (not silently dropped).
  await assert.rejects(
    () => provider.streamChat({ page: "studio", messages: [{ role: "user", content: "hi" }] }),
    (err) => err?.fatal === true,
  );
  assert.ok(capturedFatal !== null);
  assert.equal(provider.getState().activeMode, "none");
  assert.equal(provider.getState().status, "error");
  assert.match(provider.getState().error, /Device lost|crashed|Aborted/i);
  provider.dispose();
});
