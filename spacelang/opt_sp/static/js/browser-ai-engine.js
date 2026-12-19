/**
 * In-browser WebGPU GGUF inference engine powered by `@wllama/wllama` v4.
 *
 * Loads the exact same SpaceLang `.gguf` checkpoint hosted on Hugging Face Hub
 * (`dawenwenL/spacelang-qwen3.5-4b-gguf`) used by the local `llama-server`
 * sidecar — strictly on explicit user confirmation, with resumable OPFS
 * caching, real-time download progress, streaming token output, `AbortSignal`
 * cancellation, and clean `exit()` memory unload.
 */

import { DEFAULT_RUNTIME_CONFIG } from "./runtime-env.js";

const HF_ORIGIN = "https://huggingface.co";
const MIN_CACHED_GGUF_BYTES = 1024 * 1024;

function encodeUriPath(path) {
  return String(path)
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

/**
 * Select the best `.gguf` entry from a Hugging Face `/api/models/.../tree/main`
 * response, matching `local_llm_provisioner.py:_select_gguf_from_tree()`:
 * root files preferred over subfolders; among subfolders, lexicographically
 * newest wins (`run03/` > `run02_1_preview/`).
 */
export function selectGgufFromTree(entries, preferredFilename = "") {
  const ggufs = [];
  for (const item of Array.isArray(entries) ? entries : []) {
    if (!item || typeof item !== "object") continue;
    const rawPath = String(item.path || "").replace(/^\/+/, "");
    if (!rawPath) continue;
    const lower = rawPath.toLowerCase();
    if (!lower.endsWith(".gguf")) continue;
    const basename = rawPath.split("/").pop() || "";
    if (basename.toLowerCase().includes("mmproj")) continue;
    const size = Number(item.lfs?.size ?? item.size ?? 0) || 0;
    ggufs.push({ path: rawPath, basename, size });
  }
  if (!ggufs.length) return null;

  const pref = String(preferredFilename || "").trim().replace(/^\/+/, "");
  const prefLower = pref.toLowerCase();
  const prefBase = (pref.split("/").pop() || "").toLowerCase();

  // Exact relative path match (e.g. "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf").
  if (pref && pref.includes("/")) {
    const exactPath = ggufs.find((e) => e.path.toLowerCase() === prefLower);
    if (exactPath) return exactPath;
  }

  const pickBest = (pool) => {
    if (!pool.length) return null;
    const rootMatches = pool.filter((e) => !e.path.includes("/"));
    if (rootMatches.length) {
      rootMatches.sort((a, b) => a.path.localeCompare(b.path));
      return rootMatches[0];
    }
    // Prefer lexicographically newest subfolder (e.g. run03/ > run02_1_preview/).
    const sorted = [...pool].sort((a, b) => b.path.localeCompare(a.path));
    return sorted[0];
  };

  if (prefBase && prefBase !== "auto") {
    const exactName = ggufs.filter((e) => e.basename.toLowerCase() === prefBase);
    if (exactName.length) return pickBest(exactName);
  }

  const q4km = ggufs.filter((e) => e.basename.toLowerCase().includes("q4_k_m"));
  if (q4km.length) return pickBest(q4km);

  return pickBest(ggufs);
}

/**
 * Resolve the Hugging Face GGUF URL and byte size without downloading weights.
 */
export async function resolveHuggingFaceModel({
  repo = DEFAULT_RUNTIME_CONFIG.browserAi.hfRepo,
  file = DEFAULT_RUNTIME_CONFIG.browserAi.hfFile,
  hfOrigin = HF_ORIGIN,
  fetchImpl = globalThis.fetch,
  signal,
} = {}) {
  const cleanRepo = String(repo || "").trim().replace(/^\/+|\/+$/g, "");
  const cleanFile = String(file || "").trim().replace(/^\/+/, "");
  const origin = String(hfOrigin || HF_ORIGIN).replace(/\/+$/, "");

  if (!cleanRepo) {
    throw new Error("Hugging Face model repository is not configured.");
  }

  // Allow direct full HTTPS GGUF URL overrides for custom mirrors/checkpoints.
  if (/^https?:\/\//i.test(cleanRepo) && cleanRepo.toLowerCase().endsWith(".gguf")) {
    const filename = cleanRepo.split("/").pop() || "model.gguf";
    return {
      repo: cleanRepo,
      path: filename,
      filename,
      url: cleanRepo,
      sizeBytes: 0,
      source: "direct-url",
    };
  }

  const treeUrl = `${origin}/api/models/${encodeUriPath(cleanRepo)}/tree/main?recursive=true`;
  try {
    const resp = await fetchImpl(treeUrl, {
      headers: { Accept: "application/json" },
      signal,
    });
    if (resp?.ok) {
      const entries = await resp.json();
      const chosen = selectGgufFromTree(entries, cleanFile);
      if (chosen) {
        return {
          repo: cleanRepo,
          path: chosen.path,
          filename: chosen.basename,
          url: `${origin}/${cleanRepo}/resolve/main/${encodeUriPath(chosen.path)}`,
          sizeBytes: chosen.size,
          source: "hf-tree",
        };
      }
    }
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    // Offline or API error: fall back to direct filename URL so OPFS cache works offline.
  }

  const fallbackPath = cleanFile && cleanFile.toLowerCase() !== "auto"
    ? cleanFile
    : DEFAULT_RUNTIME_CONFIG.browserAi.hfFile;
  const fallbackBase = fallbackPath.split("/").pop() || fallbackPath;
  return {
    repo: cleanRepo,
    path: fallbackPath,
    filename: fallbackBase,
    url: `${origin}/${cleanRepo}/resolve/main/${encodeUriPath(fallbackPath)}`,
    sizeBytes: DEFAULT_RUNTIME_CONFIG.browserAi.estimatedBytes,
    source: "fallback-url",
  };
}

/**
 * Inspect browser WebGPU capability without allocating GPU memory or downloading
 * runtime assets.
 */
export async function probeWebGPU(nav = globalThis.navigator) {
  const isolated = Boolean(globalThis.crossOriginIsolated);
  if (!nav || !nav.gpu || typeof nav.gpu.requestAdapter !== "function") {
    return {
      supported: false,
      tier: "unavailable",
      maxBufferSize: 0,
      adapterLabel: "",
      crossOriginIsolated: isolated,
      detail: "WebGPU is unavailable in this browser (use Chrome/Edge desktop or Server AI).",
    };
  }

  try {
    const adapter = await nav.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      return {
        supported: false,
        tier: "unavailable",
        maxBufferSize: 0,
        adapterLabel: "",
        crossOriginIsolated: isolated,
        detail: "No WebGPU adapter found on this device.",
      };
    }
    const maxBufferSize = Number(adapter.limits?.maxBufferSize || 0);
    const info = adapter.info || {};
    const labelParts = [info.description || info.device, info.vendor || info.architecture]
      .map((s) => String(s || "").trim())
      .filter(Boolean);
    const adapterLabel = labelParts.join(" · ");
    const lowMem = maxBufferSize > 0 && maxBufferSize < 512 * 1024 * 1024;
    const tier = lowMem ? "low_vram" : "webgpu";
    const limitMb = maxBufferSize ? `${Math.round(maxBufferSize / (1024 * 1024))} MB max buffer` : "";
    const detail = lowMem
      ? `WebGPU available (${[adapterLabel, limitMb].filter(Boolean).join(", ")}), but memory limits may be tight for a 4B model.`
      : `WebGPU ready${adapterLabel ? ` (${adapterLabel})` : ""}.`;
    return {
      supported: true,
      tier,
      maxBufferSize,
      adapterLabel,
      crossOriginIsolated: isolated,
      detail,
    };
  } catch (err) {
    return {
      supported: false,
      tier: "unavailable",
      maxBufferSize: 0,
      adapterLabel: "",
      crossOriginIsolated: isolated,
      detail: `WebGPU probe failed (${err?.message || String(err)}).`,
    };
  }
}

/**
 * Check OPFS storage for an already-cached GGUF file matching `filename` without
 * fetching the wllama WebAssembly runtime first.
 */
export async function probeOpfsCache({
  filename = "",
  storage = globalThis.navigator?.storage,
} = {}) {
  const target = String(filename || "").trim().toLowerCase();
  if (!storage || typeof storage.getDirectory !== "function") {
    return { cached: false, sizeBytes: 0, matchedName: null };
  }

  async function scanDir(dir, depth) {
    if (!dir || depth > 2 || typeof dir.values !== "function") return null;
    for await (const handle of dir.values()) {
      if (handle.kind === "file") {
        const lower = String(handle.name || "").toLowerCase();
        const isGguf = lower.endsWith(".gguf");
        const nameMatches = target
          ? (lower === target || lower.endsWith(`_${target}`) || lower.endsWith(`/${target}`))
          : isGguf;
        if (isGguf && nameMatches) {
          try {
            const file = await handle.getFile();
            if (file && file.size >= MIN_CACHED_GGUF_BYTES) {
              return { cached: true, sizeBytes: file.size, matchedName: handle.name };
            }
          } catch {
            // Ignore unreadable OPFS handles.
          }
        }
      } else if (handle.kind === "directory" && depth < 2) {
        try {
          const found = await scanDir(handle, depth + 1);
          if (found) return found;
        } catch {
          // Ignore inaccessible subdirectories.
        }
      }
    }
    return null;
  }

  try {
    const root = await storage.getDirectory();
    const hit = await scanDir(root, 0);
    return hit || { cached: false, sizeBytes: 0, matchedName: null };
  } catch {
    return { cached: false, sizeBytes: 0, matchedName: null };
  }
}

function isAbortLike(error) {
  if (!error) return false;
  const name = String(error.name || "");
  const msg = String(error.message || "").toLowerCase();
  return name === "AbortError" || name === "WllamaAbortError" || msg.includes("aborted");
}

function classifyBrowserError(error) {
  if (isAbortLike(error)) {
    return { code: "cancelled", message: "Cancelled." };
  }
  const msg = String(error?.message || error || "Browser AI failed.");
  const lower = msg.toLowerCase();
  if (lower.includes("out of memory") || lower.includes("oom") || lower.includes("device lost") || lower.includes("allocation")) {
    return {
      code: "browser_ai_oom",
      message: `Browser GPU/RAM memory limit reached while running the 4B model (${msg}). Try unloading other tabs or switching to Server AI.`,
    };
  }
  if (lower.includes("webgpu") || lower.includes("shader") || lower.includes("adapter")) {
    return {
      code: "webgpu_unavailable",
      message: `WebGPU acceleration error (${msg}).`,
    };
  }
  return {
    code: "browser_ai_failed",
    message: msg,
  };
}

export function createBrowserAIEngine({
  config = DEFAULT_RUNTIME_CONFIG.browserAi,
  importWllama = null,
  fetchImpl = globalThis.fetch,
  nav = globalThis.navigator,
  storage = globalThis.navigator?.storage,
} = {}) {
  let wllama = null;
  let loadedModel = null;
  let loadedWithWebGPU = false;
  let loadController = null;

  const getRuntimeConfig = (override = {}) => ({
    ...DEFAULT_RUNTIME_CONFIG.browserAi,
    ...(config || {}),
    ...(override || {}),
  });

  async function probe(override = {}, { signal } = {}) {
    const cfg = getRuntimeConfig(override);
    const [webgpu, resolved] = await Promise.all([
      probeWebGPU(nav),
      resolveHuggingFaceModel({
        repo: cfg.hfRepo,
        file: cfg.hfFile,
        fetchImpl,
        signal,
      }),
    ]);
    const cache = await probeOpfsCache({ filename: resolved.filename, storage });
    return {
      webgpu,
      resolved,
      cache,
      estimatedBytes: resolved.sizeBytes || cfg.estimatedBytes || DEFAULT_RUNTIME_CONFIG.browserAi.estimatedBytes,
      loaded: Boolean(wllama && loadedModel),
      loadedModel,
      loadedWithWebGPU,
    };
  }

  async function load({
    override = {},
    allowCpuFallback = false,
    onProgress = () => {},
    signal = null,
  } = {}) {
    const cfg = getRuntimeConfig(override);
    const webgpu = await probeWebGPU(nav);
    if (!webgpu.supported && !allowCpuFallback) {
      const err = new Error(webgpu.detail || "WebGPU is unavailable in this browser.");
      err.code = "webgpu_unavailable";
      throw err;
    }

    // Cancel and tear down any prior instance before loading a new checkpoint.
    await unload();

    const controller = new AbortController();
    loadController = controller;
    const onExternalAbort = () => controller.abort();
    if (signal) {
      if (signal.aborted) controller.abort();
      else signal.addEventListener("abort", onExternalAbort, { once: true });
    }

    try {
      onProgress({
        phase: "resolving",
        percent: null,
        bytesDownloaded: 0,
        totalBytes: cfg.estimatedBytes,
        speedMbps: 0,
        detail: `Resolving ${cfg.hfRepo}\u2026`,
      });

      const resolved = await resolveHuggingFaceModel({
        repo: cfg.hfRepo,
        file: cfg.hfFile,
        fetchImpl,
        signal: controller.signal,
      });

      if (controller.signal.aborted) {
        const abortErr = new Error("Model load cancelled.");
        abortErr.name = "AbortError";
        throw abortErr;
      }

      onProgress({
        phase: "runtime",
        percent: null,
        bytesDownloaded: 0,
        totalBytes: resolved.sizeBytes || cfg.estimatedBytes,
        speedMbps: 0,
        detail: "Loading WebGPU GGUF runtime\u2026",
      });

      const cdnBase = String(cfg.cdnBase || DEFAULT_RUNTIME_CONFIG.browserAi.cdnBase).replace(/\/+$/, "");
      const mod = typeof importWllama === "function"
        ? await importWllama(cdnBase)
        : await import(`${cdnBase}/index.js`);

      const WllamaCtor = mod?.Wllama ?? mod?.default?.Wllama;
      if (typeof WllamaCtor !== "function") {
        throw new Error("Could not load Wllama WebGPU runtime module.");
      }

      const instance = new WllamaCtor(
        { default: `${cdnBase}/wasm/wllama.wasm` },
        {
          allowOffline: true,
          suppressNativeLog: true,
        },
      );
      if (typeof instance.setCompat === "function" && cfg.compatWasm) {
        instance.setCompat({ wasm: cfg.compatWasm });
      }

      const useGpu = Boolean(webgpu.supported && (typeof instance.isSupportWebGPU !== "function" || instance.isSupportWebGPU()));
      const startedAt = Date.now();
      let lastLoaded = 0;

      onProgress({
        phase: "downloading",
        percent: 0,
        bytesDownloaded: 0,
        totalBytes: resolved.sizeBytes || cfg.estimatedBytes,
        speedMbps: 0,
        detail: `Downloading ${resolved.filename} (cached locally in browser)\u2026`,
      });

      await instance.loadModelFromUrl(resolved.url, {
        n_ctx: Number(cfg.ctxSize) || DEFAULT_RUNTIME_CONFIG.browserAi.ctxSize,
        n_gpu_layers: useGpu ? 999 : 0,
        jinja: true,
        useCache: true,
        signal: controller.signal,
        progressCallback: ({ loaded = 0, total = 0 } = {}) => {
          if (controller.signal.aborted) return;
          const totalBytes = total || resolved.sizeBytes || cfg.estimatedBytes || 0;
          const elapsedSec = Math.max(0.1, (Date.now() - startedAt) / 1000);
          const speedMbps = loaded > 0 ? (loaded / (1024 * 1024)) / elapsedSec : 0;
          const percent = totalBytes > 0 ? Math.min(100, (loaded / totalBytes) * 100) : null;
          lastLoaded = loaded;
          const doneDownload = totalBytes > 0 && loaded >= totalBytes;
          onProgress({
            phase: doneDownload ? "initializing" : "downloading",
            percent,
            bytesDownloaded: loaded,
            totalBytes,
            speedMbps,
            detail: doneDownload
              ? `Initializing ${resolved.filename} on ${useGpu ? "WebGPU" : "Wasm CPU"}\u2026`
              : `Fetching ${resolved.filename}\u2026`,
          });
        },
      });

      if (controller.signal.aborted) {
        try {
          await instance.exit();
        } catch {
          // Ignore exit failures on aborted load.
        }
        const abortErr = new Error("Model load cancelled.");
        abortErr.name = "AbortError";
        throw abortErr;
      }

      wllama = instance;
      loadedModel = {
        ...resolved,
        label: resolved.filename,
        ctxSize: Number(cfg.ctxSize) || DEFAULT_RUNTIME_CONFIG.browserAi.ctxSize,
        bytesDownloaded: lastLoaded || resolved.sizeBytes,
      };
      loadedWithWebGPU = useGpu;
      return {
        ok: true,
        model: loadedModel,
        webgpu: useGpu,
      };
    } catch (error) {
      const classified = classifyBrowserError(error);
      const err = new Error(classified.message);
      err.code = classified.code;
      if (classified.code === "cancelled") err.name = "AbortError";
      throw err;
    } finally {
      if (signal) signal.removeEventListener("abort", onExternalAbort);
      if (loadController === controller) loadController = null;
    }
  }

  function cancelLoad() {
    if (loadController) {
      loadController.abort();
      loadController = null;
    }
  }

  async function unload() {
    cancelLoad();
    const current = wllama;
    wllama = null;
    loadedModel = null;
    loadedWithWebGPU = false;
    if (current && typeof current.exit === "function") {
      try {
        await current.exit();
      } catch {
        // Ignore teardown errors during unload.
      }
    }
  }

  async function chatStream({
    messages,
    temperature = 0.2,
    maxTokens = 1024,
    disableThinking = true,
    signal,
    onDelta = () => {},
  } = {}) {
    if (!wllama || !loadedModel) {
      const err = new Error("Browser AI is not loaded yet. Click Load AI to initialize it.");
      err.code = "browser_ai_not_loaded";
      throw err;
    }
    if (signal?.aborted) {
      return { ok: false, aborted: true, text: "", truncated: false, usage: null };
    }

    let text = "";
    let truncated = false;
    let usage = null;
    let sawCallbackChunk = false;

    const handleChunk = (chunk) => {
      if (!chunk || typeof chunk !== "object") return;
      const choice = Array.isArray(chunk.choices) ? chunk.choices[0] : null;
      const deltaText = choice?.delta?.content;
      if (typeof deltaText === "string" && deltaText.length > 0) {
        text += deltaText;
        onDelta(deltaText, text);
      }
      if (choice?.finish_reason === "length") truncated = true;
      if (chunk.usage && typeof chunk.usage === "object") usage = chunk.usage;
    };

    try {
      const result = await wllama.createChatCompletion({
        messages,
        stream: true,
        temperature,
        max_tokens: maxTokens,
        abortSignal: signal,
        cache_prompt: true,
        chat_template_kwargs: {
          enable_thinking: !disableThinking,
          preserve_thinking: false,
        },
        onData: (chunk) => {
          sawCallbackChunk = true;
          handleChunk(chunk);
        },
      });

      if (!sawCallbackChunk && result && typeof result[Symbol.asyncIterator] === "function") {
        for await (const chunk of result) {
          if (signal?.aborted) {
            return { ok: false, aborted: true, text, truncated, usage };
          }
          handleChunk(chunk);
        }
      } else if (!sawCallbackChunk && result?.choices?.[0]?.message?.content) {
        const whole = String(result.choices[0].message.content);
        text = whole;
        onDelta(whole, text);
        truncated = result.choices[0].finish_reason === "length";
        usage = result.usage ?? null;
      }

      if (signal?.aborted) {
        return { ok: false, aborted: true, text, truncated, usage };
      }
      return {
        ok: true,
        aborted: false,
        text,
        truncated,
        usage,
        model: loadedModel.label,
      };
    } catch (error) {
      if (signal?.aborted || isAbortLike(error)) {
        return { ok: false, aborted: true, text, truncated, usage };
      }
      const classified = classifyBrowserError(error);
      const err = new Error(classified.message);
      err.code = classified.code;
      throw err;
    }
  }

  return {
    probe,
    load,
    cancelLoad,
    unload,
    chatStream,
    isLoaded: () => Boolean(wllama && loadedModel),
    getLoadedModel: () => loadedModel,
    isWebGPU: () => loadedWithWebGPU,
  };
}
