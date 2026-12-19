import test from "node:test";
import assert from "node:assert/strict";
import {
  createBrowserAIEngine,
  selectGgufFromTree,
} from "../../../spacelang/opt_sp/static/js/browser-ai-engine.js";
import { createAIProvider } from "../../../spacelang/opt_sp/static/js/ai-provider.js";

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
