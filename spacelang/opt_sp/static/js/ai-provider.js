/**
 * Unified streaming AI provider for OPT_SP (`Server AI` vs. `Browser WebGPU AI`
 * vs. static `Custom OpenAI-Compatible Endpoint`).
 *
 * Sinks all provider routing, readiness probing, download progress, SSE parsing,
 * browser-side prompt assembly, Wasm `.spasm -> .sp` compilation, and Pyodide
 * mirror verification behind one declarative contract consumed by `chat-panel.js`,
 * `app.js` (Studio mirror sync), and `ai-loader-ui.js`.
 */

import {
  buildChatMessages,
  buildRepairFeedback,
  buildSyncMessages,
  compileSpasmBlocksInReply,
  diffIsLarge,
  loadDocumentationMarkdown,
  loadPromptBundle,
  stripSpasmAnnotations,
  unwrapCodeFence,
} from "./ai-prompts.js";
import { createBrowserAIEngine } from "./browser-ai-engine.js";
import {
  cancelLocalAIProvision,
  describeError,
  fetchLlmStatus,
  formatLocalAIProvisionProgress,
  isProvisioningState,
  provisionLocalAI,
  refinePy as serverRefinePy,
  startLocalAI,
  stopLocalAI,
  waitForLocalAIReady,
} from "./llm-bridge.js";
import { llmHeaders, loadLLMSettings } from "./llm-settings.js";
import { getControlToken, getRuntimeConfig, isLoopbackHostname, isStaticMode } from "./runtime-env.js";

const PREFS_KEY = "opt-sp-ai-loader";
const CUSTOM_KEY_SECRET = "opt-sp-ai-custom-key";

function readStorage(storage, key) {
  try {
    return storage?.getItem?.(key) ?? null;
  } catch {
    return null;
  }
}

function writeStorage(storage, key, value) {
  try {
    if (value == null || value === "") storage?.removeItem?.(key);
    else storage?.setItem?.(key, value);
  } catch {
    // Persistence is optional (e.g. private browsing).
  }
}

export function loadAIPrefs(runtimeConfig = getRuntimeConfig(), { local = globalThis.localStorage, session = globalThis.sessionStorage } = {}) {
  const defaults = {
    preferredMode: runtimeConfig.recommendedAi || (runtimeConfig.mode === "static" ? "browser" : "server"),
    hfRepo: runtimeConfig.browserAi?.hfRepo || "dawenwenL/spacelang-qwen3.5-4b-gguf",
    hfFile: runtimeConfig.browserAi?.hfFile || "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
    customBaseUrl: runtimeConfig.serverAi?.defaultCustomBaseUrl || "http://127.0.0.1:8080/v1",
    customModel: runtimeConfig.serverAi?.defaultCustomModel || "SpaceLang-Qwen3.5-4B",
    customApiKey: readStorage(session, CUSTOM_KEY_SECRET) || "",
  };
  const raw = readStorage(local, PREFS_KEY);
  if (!raw) return defaults;
  try {
    const parsed = JSON.parse(raw);
    return {
      preferredMode: ["browser", "server", "custom"].includes(parsed?.preferredMode)
        ? parsed.preferredMode
        : defaults.preferredMode,
      hfRepo: typeof parsed?.hfRepo === "string" && parsed.hfRepo.trim() ? parsed.hfRepo.trim() : defaults.hfRepo,
      hfFile: typeof parsed?.hfFile === "string" && parsed.hfFile.trim() ? parsed.hfFile.trim() : defaults.hfFile,
      customBaseUrl: typeof parsed?.customBaseUrl === "string" && parsed.customBaseUrl.trim()
        ? parsed.customBaseUrl.trim()
        : defaults.customBaseUrl,
      customModel: typeof parsed?.customModel === "string" && parsed.customModel.trim()
        ? parsed.customModel.trim()
        : defaults.customModel,
      customApiKey: defaults.customApiKey,
    };
  } catch {
    return defaults;
  }
}

export function saveAIPrefs(prefs, { local = globalThis.localStorage, session = globalThis.sessionStorage } = {}) {
  const { customApiKey = "", ...nonSecret } = prefs ?? {};
  writeStorage(local, PREFS_KEY, JSON.stringify(nonSecret));
  writeStorage(session, CUSTOM_KEY_SECRET, typeof customApiKey === "string" ? customApiKey.trim() : "");
}

export function normaliseOpenAIBaseUrl(raw) {
  const trimmed = String(raw || "").trim().replace(/\/+$/, "");
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    const err = new Error("Custom endpoint URL must be a valid https:// (or localhost http://) URL.");
    err.code = "bad_config";
    throw err;
  }
  if ((parsed.protocol !== "https:" && parsed.protocol !== "http:") || !parsed.hostname) {
    const err = new Error("Custom endpoint URL must start with https:// (or http:// for localhost).");
    err.code = "bad_config";
    throw err;
  }
  if (parsed.username || parsed.password) {
    const err = new Error("Custom endpoint URL must not embed credentials.");
    err.code = "bad_config";
    throw err;
  }
  if (parsed.protocol === "http:" && !isLoopbackHostname(parsed.hostname)) {
    const err = new Error(
      "Custom endpoints outside localhost/127.0.0.1/[::1] must use https:// so API keys are never sent in plaintext.",
    );
    err.code = "bad_config";
    throw err;
  }
  return trimmed;
}

async function streamOpenAICompatibleChat({
  baseUrl,
  model,
  apiKey = "",
  messages,
  temperature = 0.2,
  maxTokens = 2048,
  disableThinking = true,
  signal,
  onDelta = () => {},
  fetchImpl = globalThis.fetch,
}) {
  const endpoint = `${normaliseOpenAIBaseUrl(baseUrl)}/chat/completions`;
  const headers = { "Content-Type": "application/json" };
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  const buildBody = (withThinkingFlag) => {
    const body = {
      model: model || "SpaceLang-Qwen3.5-4B",
      messages,
      temperature,
      max_tokens: maxTokens,
      stream: true,
    };
    if (withThinkingFlag) {
      body.chat_template_kwargs = { enable_thinking: false };
    }
    return JSON.stringify(body);
  };

  let response;
  try {
    response = await fetchImpl(endpoint, {
      method: "POST",
      headers,
      body: buildBody(disableThinking),
      signal,
    });
    // Auto-retry once without chat_template_kwargs if the endpoint rejects unknown fields.
    if (disableThinking && response.status === 400) {
      response = await fetchImpl(endpoint, {
        method: "POST",
        headers,
        body: buildBody(false),
        signal,
      });
    }
  } catch (error) {
    if (error?.name === "AbortError") {
      return { ok: false, aborted: true, text: "", truncated: false, usage: null };
    }
    const err = new Error(
      `Could not reach ${baseUrl}. Ensure the server is running and sends CORS headers (${error?.message || String(error)}).`,
    );
    err.code = "custom_endpoint_error";
    throw err;
  }

  if (!response.ok) {
    const raw = await response.text().catch(() => "");
    const err = new Error(raw.slice(0, 240) || `Endpoint returned HTTP ${response.status}.`);
    err.code = response.status === 401 ? "bad_key" : "custom_endpoint_error";
    throw err;
  }

  const contentType = (response.headers?.get?.("Content-Type") || "").toLowerCase();
  if (!contentType.includes("text/event-stream") || !response.body) {
    const payload = await response.json();
    const choice = payload?.choices?.[0];
    const text = String(choice?.message?.content ?? "");
    if (text) onDelta(text, text);
    return {
      ok: true,
      aborted: false,
      text,
      truncated: choice?.finish_reason === "length",
      usage: payload?.usage ?? null,
      model: payload?.model || model,
    };
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let text = "";
  let truncated = false;
  let usage = null;
  let resolvedModel = model;

  const handleData = (rawLine) => {
    const payloadStr = rawLine.trim();
    if (!payloadStr || payloadStr === "[DONE]") return;
    let parsed;
    try {
      parsed = JSON.parse(payloadStr);
    } catch {
      return;
    }
    if (parsed.model) resolvedModel = parsed.model;
    if (parsed.usage) usage = parsed.usage;
    const choice = parsed.choices?.[0];
    const delta = choice?.delta?.content;
    if (typeof delta === "string" && delta.length > 0) {
      text += delta;
      onDelta(delta, text);
    }
    if (choice?.finish_reason === "length") truncated = true;
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
      let nl = buffer.indexOf("\n");
      while (nl !== -1) {
        const line = buffer.slice(0, nl);
        buffer = buffer.slice(nl + 1);
        if (line.startsWith("data:")) handleData(line.slice(5));
        nl = buffer.indexOf("\n");
      }
    }
    if (buffer.startsWith("data:")) handleData(buffer.slice(5));
  } catch (error) {
    if (signal?.aborted || error?.name === "AbortError") {
      return { ok: false, aborted: true, text, truncated, usage };
    }
    throw error;
  }

  return {
    ok: true,
    aborted: false,
    text,
    truncated,
    usage,
    model: resolvedModel,
  };
}

async function streamServerChat({
  page,
  messages,
  context,
  headers,
  signal,
  onDelta = () => {},
  fetchImpl = globalThis.fetch,
}) {
  const requestBody = { page, messages };
  if (context && typeof context === "object" && Object.keys(context).length > 0) {
    requestBody.context = context;
  }

  const response = await fetchImpl("api/chat-stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...headers },
    body: JSON.stringify(requestBody),
    signal,
  });

  if (!response.ok) {
    if (response.status === 404 || response.status === 405) {
      const legacyResp = await fetchImpl("api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...headers },
        body: JSON.stringify(requestBody),
        signal,
      });
      const raw = await legacyResp.text();
      let payload;
      try {
        payload = JSON.parse(raw);
      } catch {
        throw new Error(`The server answered ${legacyResp.status} with a page instead of JSON.`);
      }
      if (!legacyResp.ok || payload.ok === false) {
        const err = new Error(payload?.error ? describeError(payload) : `Request failed (${legacyResp.status}).`);
        err.code = payload?.error || "request_failed";
        throw err;
      }
      const text = String(payload?.reply?.content ?? "");
      if (text) onDelta(text, text);
      return { ok: true, aborted: false, text, truncated: Boolean(payload.truncated), finalReply: text };
    }

    const raw = await response.text();
    let payload = null;
    try {
      payload = JSON.parse(raw);
    } catch {
      payload = null;
    }
    const err = new Error(
      payload
        ? (payload.error && payload.error !== "request_failed" ? describeError(payload) : (payload.message || payload.error))
        : `The server answered ${response.status} with a page instead of JSON.`,
    );
    err.code = payload?.error || "request_failed";
    throw err;
  }

  const contentType = (response.headers?.get?.("Content-Type") || "").toLowerCase();
  if (!contentType.includes("text/event-stream") || !response.body) {
    const payload = await response.json();
    if (payload.ok === false) {
      const err = new Error(describeError(payload));
      err.code = payload.error || "request_failed";
      throw err;
    }
    const text = String(payload?.reply?.content ?? "");
    if (text) onDelta(text, text);
    return { ok: true, aborted: false, text, truncated: Boolean(payload.truncated), finalReply: text };
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let streamedText = "";
  let finalPayload = null;
  let streamDone = false;
  let streamError = null;

  const processBlock = (block) => {
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split("\n")) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    let parsed = null;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    if (eventName === "delta" && typeof parsed?.text === "string") {
      streamedText += parsed.text;
      onDelta(parsed.text, streamedText);
    } else if (eventName === "done") {
      finalPayload = parsed;
      streamDone = true;
    } else if (eventName === "error") {
      const err = new Error(describeError(parsed));
      err.code = parsed?.error || "upstream_error";
      streamError = err;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (block.trim()) processBlock(block);
      boundary = buffer.indexOf("\n\n");
    }
    if (streamError) {
      await reader.cancel();
      throw streamError;
    }
  }
  if (buffer.trim()) processBlock(buffer);
  if (streamError) throw streamError;

  if (streamDone && finalPayload) {
    return {
      ok: true,
      aborted: false,
      text: finalPayload.reply?.content || streamedText,
      truncated: Boolean(finalPayload.truncated),
      interrupted: false,
    };
  }
  return {
    ok: true,
    aborted: false,
    text: streamedText,
    truncated: false,
    interrupted: Boolean(streamedText.trim()),
  };
}

export function createAIProvider({
  staticMode = isStaticMode(),
  runtimeConfig = getRuntimeConfig(),
  getSettings = loadLLMSettings,
  getHeaders = () => llmHeaders(loadLLMSettings()),
  getControlTokenFn = getControlToken,
  browserEngine = null,
  fetchImpl = globalThis.fetch,
  getKernel = async () => (await import("./spacelang-kernel.js")).kernel,
  fetchServerStatus = fetchLlmStatus,
  serverControl = {
    start: startLocalAI,
    stop: stopLocalAI,
    provision: provisionLocalAI,
    cancelProvision: cancelLocalAIProvision,
    waitForReady: waitForLocalAIReady,
    refinePy: serverRefinePy,
  },
  localStorageImpl = globalThis.localStorage,
  sessionStorageImpl = globalThis.sessionStorage,
} = {}) {
  let engine;
  const prefs = loadAIPrefs(runtimeConfig, {
    local: localStorageImpl,
    session: sessionStorageImpl,
  });
  const listeners = new Set();
  let serverPollController = null;
  let browserLoadGen = 0;
  let activeBrowserGen = 0;
  let activeEngineGen = null;
  let readinessProbeSeq = 0;

  const state = {
    staticMode: Boolean(staticMode),
    recommendedMode: staticMode ? "browser" : "server",
    activeMode: "none", // "none" | "browser" | "server" | "custom"
    status: "idle", // "idle" | "probing" | "downloading" | "loading" | "ready" | "error"
    modelLabel: "",
    error: null,
    progress: null,
    browserBackend: null,
    diagnostics: [],
    prefs: { ...prefs },
    readiness: {
      probed: false,
      browser: {
        webgpu: null,
        resolved: null,
        cache: { cached: false, sizeBytes: 0 },
        estimatedBytes: runtimeConfig.browserAi?.estimatedBytes || 2_650_000_000,
      },
      server: {
        reachable: !staticMode,
        status: null,
        localAi: null,
        hasControlToken: Boolean(!staticMode && getControlTokenFn()),
      },
    },
  };

  function handleBrowserFatalCrash(error, { providerGen = null, engineGen = null } = {}) {
    if (providerGen !== null && providerGen !== browserLoadGen) {
      return;
    }
    if (engineGen !== null && activeEngineGen !== null && engineGen !== activeEngineGen) {
      return;
    }
    if (state.activeMode !== "browser") {
      return;
    }
    if (activeBrowserGen === 0 || activeBrowserGen !== browserLoadGen) {
      return;
    }
    activeBrowserGen = 0;
    activeEngineGen = null;
    state.activeMode = "none";
    state.status = "error";
    state.progress = null;
    state.error = error?.message || String(error);
    state.browserBackend = null;
    state.diagnostics = Array.isArray(error?.diagnostics) && error.diagnostics.length
      ? error.diagnostics.slice(-20)
      : (typeof engine.getDiagnostics === "function" ? engine.getDiagnostics() : []);
    emit();
  }

  engine = browserEngine ?? createBrowserAIEngine({
    config: runtimeConfig.browserAi,
    fetchImpl,
    onFatalError: (err) => handleBrowserFatalCrash(err, {
      engineGen: Number.isInteger(err?.loadGen) ? err.loadGen : null,
    }),
  });

  function snapshot() {
    return {
      ...state,
      prefs: { ...state.prefs },
      progress: state.progress ? { ...state.progress } : null,
      browserBackend: state.browserBackend ? { ...state.browserBackend } : null,
      diagnostics: Array.isArray(state.diagnostics) ? [...state.diagnostics] : [],
      readiness: {
        probed: state.readiness.probed,
        browser: { ...state.readiness.browser },
        server: { ...state.readiness.server },
      },
    };
  }

  function emit() {
    const snap = snapshot();
    for (const fn of listeners) {
      try {
        fn(snap);
      } catch {
        // Never break notification fan-out.
      }
    }
  }

  function subscribe(fn) {
    if (typeof fn !== "function") return () => {};
    listeners.add(fn);
    fn(snapshot());
    return () => listeners.delete(fn);
  }

  function updatePrefs(patch = {}) {
    state.prefs = { ...state.prefs, ...patch };
    saveAIPrefs(state.prefs, { local: localStorageImpl, session: sessionStorageImpl });
    emit();
  }

  function abortServerPoll() {
    if (serverPollController) {
      serverPollController.abort();
      serverPollController = null;
    }
  }

  function applyServerStatusInfo(info, { allowModeUpdate = true } = {}) {
    state.readiness.server = {
      reachable: Boolean(info),
      status: info,
      localAi: info?.local_ai ?? null,
      hasControlToken: Boolean(!staticMode && getControlTokenFn()),
    };
    if (!allowModeUpdate) return;
    const localAi = info?.local_ai ?? null;
    const browserActiveOrLoading =
      state.activeMode === "browser"
      && (state.status === "downloading" || state.status === "loading" || state.status === "ready");
    if (info && !engine.isLoaded() && !browserActiveOrLoading && state.activeMode !== "custom") {
      if (info.key_present || localAi?.state === "ready") {
        state.activeMode = "server";
        state.status = "ready";
        state.modelLabel = localAi?.state === "ready"
          ? (localAi.model_name || info.model || "Local 4B AI")
          : (info.model || "Server AI");
        state.error = null;
        state.progress = null;
      } else if (isProvisioningState(localAi?.state) || localAi?.state === "starting") {
        state.activeMode = "server";
        state.status = isProvisioningState(localAi.state) ? "downloading" : "loading";
        state.modelLabel = localAi.model_name || localAi.starter_model || "Local 4B AI";
        const prog = formatLocalAIProvisionProgress(localAi);
        state.progress = prog.active
          ? {
            percent: prog.percent,
            meta: prog.meta,
            detail: prog.detail || "Setting up Local 4B AI\u2026",
            phase: localAi.state,
          }
          : {
            percent: null,
            meta: "",
            detail: `Starting ${state.modelLabel}\u2026`,
            phase: "starting",
          };
      }
    }
  }

  /**
   * Probe environment readiness (WebGPU + OPFS cache; plus `/api/llm-status`
   * ONLY in ASGI server mode — strictly zero `/api/*` requests in static mode).
   */
  async function probeReadiness({ signal } = {}) {
    const probeSeq = ++readinessProbeSeq;
    const probeGen = browserLoadGen;
    const browserProbePromise = engine.probe(
      {
        hfRepo: state.prefs.hfRepo,
        hfFile: state.prefs.hfFile,
      },
      { signal },
    ).catch((err) => ({
      webgpu: { supported: false, tier: "unavailable", detail: err?.message || "WebGPU probe failed." },
      resolved: null,
      cache: { cached: false, sizeBytes: 0 },
      estimatedBytes: runtimeConfig.browserAi?.estimatedBytes || 2_650_000_000,
    }));

    const serverProbePromise = staticMode
      ? Promise.resolve(null)
      : fetchServerStatus(getHeaders(), { signal }).catch(() => null);

    const [browserInfo, serverInfo] = await Promise.all([browserProbePromise, serverProbePromise]);
    if (probeSeq !== readinessProbeSeq) {
      return snapshot();
    }
    state.readiness.probed = true;
    state.readiness.browser = {
      webgpu: browserInfo.webgpu,
      resolved: browserInfo.resolved,
      cache: browserInfo.cache,
      estimatedBytes: browserInfo.estimatedBytes,
    };
    if (staticMode) {
      state.readiness.server = {
        reachable: false,
        status: null,
        localAi: null,
        hasControlToken: false,
      };
    } else {
      applyServerStatusInfo(serverInfo, { allowModeUpdate: probeGen === browserLoadGen });
    }
    emit();
    return snapshot();
  }

  /**
   * Explicitly load Browser AI weights (must only be called after user click).
   */
  async function loadBrowserAI({
    hfRepo = state.prefs.hfRepo,
    hfFile = state.prefs.hfFile,
    allowCpuFallback = false,
  } = {}) {
    const loadGen = ++browserLoadGen;
    activeBrowserGen = 0;
    activeEngineGen = null;
    abortServerPoll();
    updatePrefs({ preferredMode: "browser", hfRepo, hfFile });
    state.activeMode = "browser";
    state.status = "downloading";
    state.error = null;
    state.browserBackend = null;
    state.diagnostics = [];
    state.modelLabel = hfFile || runtimeConfig.browserAi?.modelLabel || "SpaceLang-Qwen3.5-4B";
    state.progress = {
      percent: 0,
      meta: "",
      detail: "Preparing WebGPU runtime\u2026",
      phase: "resolving",
    };
    emit();

    try {
      const res = await engine.load({
        override: { hfRepo, hfFile },
        allowCpuFallback,
        onProgress: (p) => {
          if (loadGen !== browserLoadGen) return;
          state.status = p.phase === "downloading" ? "downloading" : "loading";
          const dlMb = (Number(p.bytesDownloaded) || 0) / (1024 * 1024);
          const totMb = (Number(p.totalBytes) || 0) / (1024 * 1024);
          const parts = [];
          if (Number.isFinite(p.percent)) parts.push(`${p.percent.toFixed(1)}%`);
          if (totMb > 0) parts.push(`${dlMb.toFixed(0)} / ${totMb.toFixed(0)} MB`);
          else if (dlMb > 0) parts.push(`${dlMb.toFixed(0)} MB`);
          if (p.speedMbps > 0.05) parts.push(`${p.speedMbps.toFixed(1)} MB/s`);
          state.progress = {
            percent: p.percent,
            meta: parts.join(" \u00b7 "),
            detail: p.detail || "",
            phase: p.phase,
          };
          emit();
        },
      });
      if (loadGen !== browserLoadGen) {
        return { ok: false, error: "cancelled", message: "Cancelled." };
      }
      activeBrowserGen = loadGen;
      activeEngineGen = Number.isInteger(res?.loadGen) ? res.loadGen : null;
      state.activeMode = "browser";
      state.status = "ready";
      state.error = null;
      state.progress = null;
      state.modelLabel = res.model?.label || "SpaceLang-Qwen3.5-4B";
      state.browserBackend = res.backend ?? engine.getBackendSummary?.() ?? null;
      state.diagnostics = Array.isArray(res.diagnostics)
        ? res.diagnostics.slice(-20)
        : (engine.getDiagnostics?.() ?? []);
      state.readiness.browser.cache = {
        cached: true,
        sizeBytes: res.model?.sizeBytes || res.model?.bytesDownloaded || 0,
      };
      emit();
      return { ok: true, model: res.model, webgpu: res.webgpu, backend: state.browserBackend };
    } catch (error) {
      if (loadGen !== browserLoadGen) {
        return { ok: false, error: "cancelled", message: "Cancelled." };
      }
      activeBrowserGen = 0;
      activeEngineGen = null;
      const cancelled = error?.name === "AbortError" || error?.code === "cancelled";
      state.activeMode = "none";
      state.status = cancelled ? "idle" : "error";
      state.progress = null;
      state.browserBackend = null;
      state.error = cancelled ? null : (error?.message || String(error));
      state.diagnostics = cancelled
        ? []
        : (Array.isArray(error?.diagnostics) && error.diagnostics.length
          ? error.diagnostics.slice(-20)
          : (engine.getDiagnostics?.() ?? []));
      emit();
      return {
        ok: false,
        error: cancelled ? "cancelled" : (error?.code || "browser_ai_failed"),
        message: error?.message || String(error),
        diagnostics: state.diagnostics,
      };
    }
  }

  function cancelBrowserLoad() {
    browserLoadGen += 1;
    activeBrowserGen = 0;
    activeEngineGen = null;
    engine.cancelLoad();
    if (state.activeMode === "browser" && (state.status === "downloading" || state.status === "loading")) {
      state.activeMode = "none";
      state.status = "idle";
      state.progress = null;
      state.browserBackend = null;
      state.diagnostics = [];
      state.error = null;
      emit();
    }
  }

  async function unloadBrowserAI() {
    const unloadGen = ++browserLoadGen;
    activeBrowserGen = 0;
    activeEngineGen = null;
    await engine.unload();
    if (unloadGen !== browserLoadGen) return;
    state.browserBackend = null;
    state.diagnostics = [];
    if (state.activeMode === "browser") {
      state.activeMode = "none";
      state.status = "idle";
      state.progress = null;
      state.error = null;
      state.modelLabel = "";
      emit();
    }
    if (!staticMode) {
      await probeReadiness();
    }
  }

  /**
   * Activate or provision Server AI in ASGI mode.
   */
  async function activateServerAI({ action = "auto" } = {}) {
    if (staticMode) {
      return {
        ok: false,
        error: "local_ai_unavailable",
        message: "Server AI requires running the local OPT_SP server (`spacelang-opt-sp`).",
      };
    }
    const opGen = ++browserLoadGen;
    activeBrowserGen = 0;
    activeEngineGen = null;
    abortServerPoll();
    if (engine.isLoaded() || state.activeMode === "browser") {
      await engine.unload();
      if (opGen !== browserLoadGen) {
        return { ok: false, error: "cancelled", message: "Cancelled." };
      }
      if (state.activeMode === "browser") {
        state.activeMode = "none";
        state.status = "idle";
        state.progress = null;
        state.browserBackend = null;
      }
    }
    updatePrefs({ preferredMode: "server" });

    const info = await fetchServerStatus(getHeaders()).catch(() => null);
    if (opGen !== browserLoadGen) {
      return { ok: false, error: "cancelled", message: "Cancelled." };
    }
    applyServerStatusInfo(info);
    if (!info) {
      state.status = "error";
      state.error = "Cannot reach the local OPT_SP server.";
      emit();
      return { ok: false, error: "network_error", message: state.error };
    }

    if (action === "use" || (action === "auto" && (info.key_present || info.local_ai?.state === "ready"))) {
      state.activeMode = "server";
      state.status = (info.key_present || info.local_ai?.state === "ready") ? "ready" : "idle";
      state.error = null;
      state.progress = null;
      emit();
      return { ok: state.status === "ready", info };
    }

    const token = getControlTokenFn();
    if (!token) {
      state.status = "error";
      state.error = "Local AI sidecar controls require a direct local session.";
      emit();
      return { ok: false, error: "unauthorized", message: state.error };
    }

    const controller = new AbortController();
    serverPollController = controller;
    const localAi = info.local_ai ?? {};
    const shouldProvision = action === "provision" || (action === "auto" && !localAi.configured);

    state.activeMode = "server";
    state.status = shouldProvision ? "downloading" : "loading";
    state.error = null;
    state.progress = {
      percent: null,
      meta: "",
      detail: shouldProvision ? "Setting up Local 4B AI sidecar\u2026" : "Starting Local 4B AI sidecar\u2026",
      phase: shouldProvision ? "downloading_binary" : "starting",
    };
    emit();

    try {
      const launchRes = shouldProvision
        ? await serverControl.provision(token, { signal: controller.signal })
        : await serverControl.start(token, { signal: controller.signal });
      if (controller.signal.aborted || opGen !== browserLoadGen) {
        return { ok: false, error: "cancelled" };
      }
      if (!launchRes.ok) {
        state.status = "error";
        state.progress = null;
        state.error = launchRes.message || describeError(launchRes);
        emit();
        return launchRes;
      }
      if (launchRes.local_ai?.state === "ready") {
        await probeReadiness();
        return { ok: true, local_ai: launchRes.local_ai };
      }
      const waitRes = await serverControl.waitForReady({
        headers: getHeaders(),
        intervalMs: 500,
        timeoutMs: 90_000,
        signal: controller.signal,
        onProgress: (progInfo) => {
          if (progInfo && opGen === browserLoadGen) {
            applyServerStatusInfo(progInfo);
            emit();
          }
        },
      });
      if (controller.signal.aborted || opGen !== browserLoadGen) {
        return { ok: false, error: "cancelled" };
      }
      if (!waitRes.ok) {
        state.status = "error";
        state.progress = null;
        state.error = waitRes.message || describeError(waitRes);
        emit();
        return waitRes;
      }
      await probeReadiness();
      return waitRes;
    } finally {
      if (serverPollController === controller) serverPollController = null;
    }
  }

  async function stopOrCancelServerAI() {
    if (staticMode) return { ok: false, error: "local_ai_unavailable" };
    const opGen = ++browserLoadGen;
    activeBrowserGen = 0;
    activeEngineGen = null;
    abortServerPoll();
    const token = getControlTokenFn();
    if (!token) return { ok: false, error: "unauthorized" };
    const localState = state.readiness.server.localAi?.state;
    const res = isProvisioningState(localState)
      ? await serverControl.cancelProvision(token)
      : await serverControl.stop(token);
    if (opGen !== browserLoadGen) {
      return res;
    }
    state.status = "idle";
    state.progress = null;
    state.error = null;
    if (state.activeMode === "server") state.activeMode = "none";
    await probeReadiness();
    return res;
  }

  /**
   * Connect a custom CORS-enabled OpenAI-compatible local endpoint (e.g.
   * `http://127.0.0.1:8080/v1`) directly from static mode.
   */
  async function connectCustomEndpoint({ baseUrl, model, apiKey = "" } = {}) {
    const cleanUrl = normaliseOpenAIBaseUrl(baseUrl);
    const cleanModel = String(model || "").trim() || "SpaceLang-Qwen3.5-4B";
    const opGen = ++browserLoadGen;
    activeBrowserGen = 0;
    activeEngineGen = null;
    abortServerPoll();
    if (engine.isLoaded() || state.activeMode === "browser") {
      await engine.unload();
      if (opGen !== browserLoadGen) {
        return { ok: false, error: "cancelled", message: "Cancelled." };
      }
    }
    state.browserBackend = null;
    updatePrefs({
      preferredMode: "custom",
      customBaseUrl: cleanUrl,
      customModel: cleanModel,
      customApiKey: apiKey,
    });
    state.activeMode = "custom";
    state.status = "ready";
    state.modelLabel = `${cleanModel} (custom)`;
    state.error = null;
    state.progress = null;
    emit();
    return { ok: true, baseUrl: cleanUrl, model: cleanModel };
  }

  function disconnectCustomEndpoint() {
    if (state.activeMode === "custom") {
      state.activeMode = "none";
      state.status = "idle";
      state.modelLabel = "";
      state.error = null;
      emit();
    }
  }

  function resolveExecutionMode() {
    if (state.activeMode === "browser" && engine.isLoaded()) return "browser";
    if (state.activeMode === "custom") return "custom";
    if (!staticMode) return "server";
    return "none";
  }

  /**
   * Unified streaming chat interface consumed by `chat-panel.js`.
   */
  async function streamChat({ page, messages, context = null, signal, onDelta = () => {} } = {}) {
    const execMode = resolveExecutionMode();
    if (execMode === "none") {
      const err = new Error(
        "No AI is loaded yet. Click Load AI in the header to load SpaceLang 4B in your browser or connect a custom endpoint.",
      );
      err.code = "browser_ai_not_loaded";
      throw err;
    }

    if (execMode === "server") {
      return streamServerChat({
        page,
        messages,
        context,
        headers: getHeaders(),
        signal,
        onDelta,
        fetchImpl,
      });
    }

    const callBrowserGen = execMode === "browser" ? browserLoadGen : null;
    const loadedCtx = execMode === "browser"
      ? (Number(engine.getLoadedModel?.()?.ctxSize) || runtimeConfig.browserAi?.ctxSize || 4096)
      : 4096;
    const browserDocChars = loadedCtx <= 2048 ? 800 : (loadedCtx <= 3072 ? 1200 : 1800);
    const browserHistory = execMode === "browser" && Array.isArray(messages)
      ? messages.slice(-(loadedCtx <= 2048 ? 6 : 8))
      : messages;
    const browserMaxTokens = loadedCtx <= 2048 ? 768 : 1024;

    const settings = getSettings();
    const [bundle, docMarkdown] = await Promise.all([
      loadPromptBundle({ fetchImpl }),
      loadDocumentationMarkdown({ fetchImpl }),
    ]);
    if (execMode === "browser" && callBrowserGen !== browserLoadGen) {
      return { ok: false, aborted: true, text: "", truncated: false };
    }
    const promptMessages = buildChatMessages(bundle, {
      page,
      messages: browserHistory,
      context,
      docMarkdown,
      maxDocChars: execMode === "browser" ? browserDocChars : 4500,
    });

    let gen;
    try {
      gen = execMode === "browser"
        ? await engine.chatStream({
          messages: promptMessages,
          temperature: 0.2,
          maxTokens: browserMaxTokens,
          disableThinking: Boolean(settings?.disable_thinking ?? true),
          signal,
          onDelta,
        })
        : await streamOpenAICompatibleChat({
          baseUrl: state.prefs.customBaseUrl,
          model: state.prefs.customModel,
          apiKey: state.prefs.customApiKey,
          messages: promptMessages,
          temperature: 0.2,
          maxTokens: 1536,
          disableThinking: Boolean(settings?.disable_thinking ?? true),
          signal,
          onDelta,
          fetchImpl,
        });
    } catch (error) {
      if (execMode === "browser" && (error?.fatal || !engine.isLoaded())) {
        handleBrowserFatalCrash(error, { providerGen: callBrowserGen });
      }
      throw error;
    }

    if (gen.aborted) {
      return { ok: false, aborted: true, text: gen.text, truncated: gen.truncated };
    }

    let finalText = gen.text;
    if (finalText.trim()) {
      try {
        const k = await getKernel();
        finalText = await compileSpasmBlocksInReply(finalText, (src, kind) => k.convert(src, kind));
      } catch {
        // Keep raw model text if Wasm conversion is unavailable.
      }
    }
    return {
      ok: true,
      aborted: false,
      text: finalText,
      truncated: Boolean(gen.truncated),
      interrupted: false,
      provider: execMode,
    };
  }

  /**
   * Unified Studio Python mirror sync (`refinePy`) with local compiler/behavioral
   * verification & bounded self-repair retries across Server, Browser, and Custom AI.
   */
  async function refinePy({
    py = "",
    spasm = "",
    srcKind = "spasm",
    verifyMode,
    signal,
    onStatus = () => {},
  } = {}) {
    const execMode = resolveExecutionMode();
    if (execMode === "none") {
      return {
        ok: false,
        error: "browser_ai_not_loaded",
        message: "Click Load AI in the header to load Browser AI or connect an endpoint first.",
      };
    }

    if (execMode === "server") {
      return serverControl.refinePy({
        py,
        spasm,
        srcKind,
        verifyMode,
        headers: getHeaders(),
        signal,
      });
    }

    const callBrowserGen = execMode === "browser" ? browserLoadGen : null;
    const settings = getSettings();
    const effectiveMode = (verifyMode || settings?.verify_mode) === "exact" ? "exact" : "behavioral";
    const maxRepairs = Math.max(0, Math.min(2, Number(settings?.max_repairs ?? 1)));
    const disableThinking = Boolean(settings?.disable_thinking ?? true);
    const plainSpasm = stripSpasmAnnotations(spasm);
    const kernel = await getKernel();

    // Validate assembly first via Wasm VM before spending generation time.
    const asmCheck = await kernel.convert(plainSpasm, "spasm");
    if (!asmCheck?.ok) {
      return {
        ok: false,
        error: "assembly_unparsable",
        message: asmCheck?.error || "Assembly could not be parsed.",
      };
    }

    let previousAsm = null;
    if (py.trim()) {
      try {
        const prev = await kernel.convert(py, "py");
        if (prev?.ok && typeof prev.texts?.spasm === "string") {
          previousAsm = prev.texts.spasm;
        }
      } catch {
        previousAsm = null;
      }
    }

    const bundle = await loadPromptBundle({ fetchImpl });
    let conversation;
    try {
      conversation = buildSyncMessages(bundle, {
        py,
        spasm: plainSpasm,
        previousAsm,
        verifyMode: effectiveMode,
      });
    } catch (err) {
      return { ok: false, error: err?.code || "input_too_large", message: err?.message || String(err) };
    }

    let lastCandidate = "";
    let lastReport = {};
    let attemptsRun = 0;
    const totalUsage = {};

    const mergeUsage = (u) => {
      if (!u || typeof u !== "object") return;
      for (const key of ["prompt_tokens", "completion_tokens", "total_tokens"]) {
        if (Number.isFinite(u[key])) totalUsage[key] = (totalUsage[key] || 0) + u[key];
      }
    };

    for (let attempt = 1; attempt <= 1 + maxRepairs; attempt += 1) {
      if (signal?.aborted || (execMode === "browser" && callBrowserGen !== browserLoadGen)) {
        return { ok: false, error: "cancelled" };
      }
      onStatus(
        attempt === 1
          ? `generating Python mirror (${execMode === "browser" ? "Browser AI" : "Custom AI"})\u2026`
          : `repairing mirror (attempt ${attempt}/${1 + maxRepairs})\u2026`,
      );

      const loadedCtx = execMode === "browser"
        ? (Number(engine.getLoadedModel?.()?.ctxSize) || runtimeConfig.browserAi?.ctxSize || 4096)
        : 4096;
      let gen;
      try {
        gen = execMode === "browser"
          ? await engine.chatStream({
            messages: conversation,
            temperature: 0.2,
            maxTokens: loadedCtx <= 2048 ? 1024 : 1536,
            disableThinking,
            signal,
          })
          : await streamOpenAICompatibleChat({
            baseUrl: state.prefs.customBaseUrl,
            model: state.prefs.customModel,
            apiKey: state.prefs.customApiKey,
            messages: conversation,
            temperature: 0.2,
            maxTokens: 2048,
            disableThinking,
            signal,
            fetchImpl,
          });
      } catch (error) {
        if (signal?.aborted || (error?.name === "AbortError" && !error?.fatal)) {
          return { ok: false, error: "cancelled" };
        }
        if (execMode === "browser" && (error?.fatal || !engine.isLoaded())) {
          handleBrowserFatalCrash(error, { providerGen: callBrowserGen });
        }
        return {
          ok: false,
          error: error?.code || "browser_ai_failed",
          message: error?.message || String(error),
          diagnostics: error?.diagnostics,
        };
      }

      if (gen.aborted || signal?.aborted) return { ok: false, error: "cancelled" };
      attemptsRun = attempt;
      mergeUsage(gen.usage);

      const candidate = unwrapCodeFence(gen.text).trim();
      lastCandidate = candidate;
      if (!candidate) {
        return {
          ok: false,
          error: gen.truncated ? "truncated" : "empty_completion",
          attempts: attemptsRun,
        };
      }

      onStatus("verifying candidate in browser compiler\u2026");
      const report = await kernel.verifyPy(candidate, plainSpasm, { mode: effectiveMode });
      lastReport = report || {};
      if (report?.ok) {
        return {
          ok: true,
          py: candidate,
          verified: true,
          verification: report.verification || "exact",
          verify_mode: effectiveMode,
          behavioral: report.behavioral ?? null,
          attempts: attemptsRun,
          model: gen.model || state.modelLabel,
          usage: Object.keys(totalUsage).length ? totalUsage : undefined,
        };
      }

      const code = report?.error || "not_equivalent";
      if ((code !== "python_unparsable" && code !== "not_equivalent") || attempt >= 1 + maxRepairs) {
        break;
      }

      let candidateAsm = null;
      try {
        const candConv = await kernel.convert(candidate, "py");
        if (candConv?.ok && typeof candConv.texts?.spasm === "string") {
          candidateAsm = candConv.texts.spasm;
        }
      } catch {
        candidateAsm = null;
      }

      const feedback = buildRepairFeedback(bundle, {
        spasm: plainSpasm,
        candidateAsm,
        report,
        verifyMode: effectiveMode,
      });
      conversation = [
        ...conversation,
        { role: "assistant", content: candidate },
        { role: "user", content: feedback },
      ];
    }

    return {
      ok: false,
      error: lastReport.error || "not_equivalent",
      message: lastReport.detail || "The rewritten mirror was rejected.",
      want_len: lastReport.want_len,
      got_len: lastReport.got_len,
      first: lastReport.first,
      verify_mode: effectiveMode,
      behavioral: lastReport.behavioral,
      counterexample: lastReport.counterexample,
      large_change: previousAsm ? diffIsLarge(previousAsm, plainSpasm) : false,
      attempts: attemptsRun,
      rejected_py: lastCandidate || null,
    };
  }

  return {
    getState: snapshot,
    subscribe,
    updatePrefs,
    probeReadiness,
    loadBrowserAI,
    cancelBrowserLoad,
    unloadBrowserAI,
    activateServerAI,
    stopOrCancelServerAI,
    connectCustomEndpoint,
    disconnectCustomEndpoint,
    resolveExecutionMode,
    streamChat,
    refinePy,
    dispose: () => {
      browserLoadGen += 1;
      activeBrowserGen = 0;
      activeEngineGen = null;
      readinessProbeSeq += 1;
      abortServerPoll();
      engine.cancelLoad();
    },
  };
}

let sharedProvider = null;

export function getAIProvider() {
  if (!sharedProvider) {
    sharedProvider = createAIProvider();
  }
  return sharedProvider;
}
