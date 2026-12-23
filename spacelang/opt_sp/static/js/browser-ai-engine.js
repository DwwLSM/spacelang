/**
 * In-browser WebGPU GGUF inference engine powered by `@wllama/wllama` v4.
 *
 * Loads the exact same SpaceLang `.gguf` checkpoint hosted on Hugging Face Hub
 * (`dawenwenL/spacelang-qwen3.5-4b-gguf`) used by the local `llama-server`
 * sidecar — strictly on explicit user confirmation, with resumable OPFS
 * caching, real-time download progress, native `llama.cpp`/`ggml-webgpu`
 * diagnostics capture, verified GPU offload reporting, adaptive memory-safe
 * load profiles, strict cancellation vs. runtime-crash separation, and clean
 * dead-worker teardown/reset.
 */

import {
  DEFAULT_RUNTIME_CONFIG,
  isLoopbackHostname,
  validateTrustedWllamaUrl,
} from "./runtime-env.js";

const HF_ORIGIN = "https://huggingface.co";
const SHA256_HEX_RE = /^[0-9a-f]{64}$/i;

export function validateRemoteModelUrl(rawUrl, { label = "Model URL" } = {}) {
  const trimmed = String(rawUrl || "").trim();
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    const err = new Error(`${label} is invalid.`);
    err.code = "bad_config";
    throw err;
  }
  if (parsed.username || parsed.password) {
    const err = new Error(`${label} must not embed credentials.`);
    err.code = "bad_config";
    throw err;
  }
  if (parsed.protocol === "https:") {
    return trimmed;
  }
  if (parsed.protocol === "http:" && isLoopbackHostname(parsed.hostname)) {
    return trimmed;
  }
  const err = new Error(`${label} must use https:// (http:// is only allowed for localhost/127.0.0.1/[::1]).`);
  err.code = "bad_config";
  throw err;
}

async function verifyAssetSha256(url, expectedHex, { fetchImpl = globalThis.fetch, signal = null } = {}) {
  const expected = String(expectedHex || "").trim().toLowerCase();
  if (!expected) return;
  if (!SHA256_HEX_RE.test(expected)) {
    const err = new Error(`Invalid pinned SHA-256 digest configured for ${url}.`);
    err.code = "integrity_mismatch";
    throw err;
  }
  const subtle = globalThis.crypto?.subtle;
  if (typeof fetchImpl !== "function" || !subtle || typeof subtle.digest !== "function") {
    return;
  }
  const resp = await fetchImpl(url, { signal });
  if (!resp?.ok) {
    const err = new Error(`Failed to fetch ${url} for integrity verification (HTTP ${resp?.status || 0}).`);
    err.code = "integrity_mismatch";
    throw err;
  }
  const buf = await resp.arrayBuffer();
  const digest = await subtle.digest("SHA-256", buf);
  const actual = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  if (actual !== expected) {
    const err = new Error(`Integrity verification failed for ${url} (SHA-256 mismatch).`);
    err.code = "integrity_mismatch";
    throw err;
  }
}
const MIN_CACHED_GGUF_BYTES = 1024 * 1024;
const ONE_MIB = 1024 * 1024;
const ONE_GIB = 1024 * ONE_MIB;
const MIN_EMBED_BINDING_BYTES = 512 * ONE_MIB;
const ANSI_ESCAPE_RE = /\x1b\[[0-9;]*[A-Za-z]/g;

const NATIVE_ERROR_LINE_RE =
  /(?:ggml_webgpu:\s*(?:failed to get|device lost|device error|.*timed out|parameter arena exhausted)|failed to allocate|unable to allocate|out of memory|ggml_assert|cannot allocate|model does not fit|conversation does not fit|too large to process)/i;

const FATAL_RUNTIME_MSG_RE =
  /(?:\(abort\)|\baborted\s*\(|wllama has crashed|wllama worker failed|worker failed|device lost|exit\(\d+\)|memory access out of bounds|out of memory|failed to allocate|parameter arena exhausted)/i;

const RETRYABLE_LOAD_MSG_RE =
  /(?:\(abort\)|\baborted\s*\(|out of memory|\boom\b|device lost|device error|failed to allocate|unable to allocate|parameter arena|failed to load model|model does not fit|storage buffer|maxbuffersize|maxstoragebuffer|webgpu|memory access out of bounds|wllama has crashed|worker failed)/i;

function encodeUriPath(path) {
  return String(path)
    .split("/")
    .map((seg) => encodeURIComponent(seg))
    .join("/");
}

function stripAnsi(text) {
  return String(text ?? "").replace(ANSI_ESCAPE_RE, "");
}

function formatLogArg(arg) {
  if (typeof arg === "string") return arg;
  if (arg instanceof Error) return arg.message || String(arg);
  if (arg == null) return "";
  try {
    return JSON.stringify(arg);
  } catch {
    return String(arg);
  }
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
  const origin = validateRemoteModelUrl(String(hfOrigin || HF_ORIGIN).replace(/\/+$/, ""), {
    label: "Hugging Face origin",
  });

  if (!cleanRepo) {
    throw new Error("Hugging Face model repository is not configured.");
  }

  // Allow direct full GGUF URL overrides (HTTPS required outside loopback).
  if (/^https?:\/\//i.test(cleanRepo) && cleanRepo.toLowerCase().endsWith(".gguf")) {
    const safeUrl = validateRemoteModelUrl(cleanRepo, { label: "GGUF model URL" });
    const filename = new URL(safeUrl).pathname.split("/").pop() || "model.gguf";
    return {
      repo: safeUrl,
      path: filename,
      filename,
      url: safeUrl,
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
    if (isUserCancellation(err, signal)) throw err;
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
 * Inspect browser WebGPU capability, adapter features (`shader-f16`,
 * `subgroups`), buffer limits, software-fallback status, and JSPI/isolation
 * readiness without allocating GPU memory or downloading runtime assets.
 */
export async function probeWebGPU(nav = globalThis.navigator, env = globalThis) {
  const isolated = Boolean(env?.crossOriginIsolated);
  const hasJspi = Boolean(env?.WebAssembly?.Suspending);
  const isFirefox = /Firefox\//i.test(String(nav?.userAgent || ""));

  if (!nav || !nav.gpu || typeof nav.gpu.requestAdapter !== "function") {
    return {
      supported: false,
      tier: "unavailable",
      maxBufferSize: 0,
      maxStorageBufferBindingSize: 0,
      shaderF16: false,
      subgroups: false,
      isFallbackAdapter: false,
      isFirefox,
      hasJspi,
      adapterLabel: "",
      crossOriginIsolated: isolated,
      warnings: [],
      detail: "WebGPU is unavailable in this browser (use Chrome/Edge desktop or Server AI).",
    };
  }

  try {
    let adapter = await nav.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      adapter = await nav.gpu.requestAdapter();
    }
    if (!adapter) {
      return {
        supported: false,
        tier: "unavailable",
        maxBufferSize: 0,
        maxStorageBufferBindingSize: 0,
        shaderF16: false,
        subgroups: false,
        isFallbackAdapter: false,
        isFirefox,
        hasJspi,
        adapterLabel: "",
        crossOriginIsolated: isolated,
        warnings: [],
        detail: "No WebGPU adapter found on this device.",
      };
    }

    const maxBufferSize = Number(adapter.limits?.maxBufferSize || 0);
    const maxStorageBufferBindingSize = Number(adapter.limits?.maxStorageBufferBindingSize || 0);
    const hasFeature = typeof adapter.features?.has === "function"
      ? (name) => Boolean(adapter.features.has(name))
      : null;
    const shaderF16 = hasFeature ? hasFeature("shader-f16") : null;
    const subgroups = hasFeature ? hasFeature("subgroups") : null;

    let info = adapter.info || null;
    if ((!info || (!info.description && !info.device && !info.vendor)) && typeof adapter.requestAdapterInfo === "function") {
      try {
        info = await adapter.requestAdapterInfo();
      } catch {
        info = info || {};
      }
    }
    info = info || {};

    const labelParts = [info.description || info.device, info.vendor || info.architecture]
      .map((s) => String(s || "").trim())
      .filter(Boolean);
    const adapterLabel = labelParts.join(" · ");
    const isFallbackAdapter = Boolean(
      adapter.isFallbackAdapter
      || info.isFallbackAdapter
      || /swiftshader|llvmpipe|microsoft basic render|software/i.test(adapterLabel),
    );

    const warnings = [];
    const lowBuffer = maxBufferSize > 0 && maxBufferSize < ONE_GIB;
    const lowBinding = maxStorageBufferBindingSize > 0 && maxStorageBufferBindingSize < MIN_EMBED_BINDING_BYTES;

    if (isFallbackAdapter) {
      warnings.push("Software WebGPU adapter detected (runs on CPU; inference will be slow).");
    }
    if (shaderF16 === false) {
      warnings.push("Adapter lacks shader-f16 (uses slower FP32 WebGPU kernels).");
    }
    if (lowBinding) {
      warnings.push(
        `maxStorageBufferBindingSize is ${Math.round(maxStorageBufferBindingSize / ONE_MIB)} MB (< 512 MB); keeping token embeddings on CPU.`,
      );
    }
    if (lowBuffer) {
      warnings.push(
        `maxBufferSize is ${Math.round(maxBufferSize / ONE_MIB)} MB (< 1024 MB); using memory-safe context.`,
      );
    }
    if (isFirefox) {
      warnings.push("Firefox WebGPU has higher sync overhead; Chrome/Edge desktop or local Server AI is faster.");
    }
    if (!hasJspi) {
      warnings.push("WebAssembly JSPI unavailable; compatibility Wasm fallback may reduce speed.");
    }

    let tier = "webgpu";
    if (isFallbackAdapter) tier = "software";
    else if (lowBuffer || lowBinding || shaderF16 === false) tier = "low_vram";

    const caps = [];
    if (adapterLabel) caps.push(adapterLabel);
    if (shaderF16 === true) caps.push("shader-f16");
    else if (shaderF16 === false) caps.push("no shader-f16");
    if (lowBuffer) caps.push(`${Math.round(maxBufferSize / ONE_MIB)} MB max buffer`);
    else if (lowBinding) caps.push(`${Math.round(maxStorageBufferBindingSize / ONE_MIB)} MB max binding`);

    let detail;
    if (tier === "software") {
      detail = `Software WebGPU adapter (${caps.join(", ") || "CPU renderer"}) — performance will be slow; prefer Chrome/Edge with hardware GPU or local Server AI.`;
    } else if (tier === "low_vram") {
      detail = `WebGPU available (${caps.join(", ")}) — will use memory-safe GPU settings for the 4B model.`;
    } else {
      detail = `WebGPU ready${caps.length ? ` (${caps.join(", ")})` : ""}.`;
    }

    return {
      supported: true,
      tier,
      maxBufferSize,
      maxStorageBufferBindingSize,
      shaderF16,
      subgroups,
      isFallbackAdapter,
      isFirefox,
      hasJspi,
      adapterLabel,
      crossOriginIsolated: isolated,
      warnings,
      detail,
    };
  } catch (err) {
    return {
      supported: false,
      tier: "unavailable",
      maxBufferSize: 0,
      maxStorageBufferBindingSize: 0,
      shaderF16: false,
      subgroups: false,
      isFallbackAdapter: false,
      isFirefox,
      hasJspi,
      adapterLabel: "",
      crossOriginIsolated: isolated,
      warnings: [],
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

/**
 * Distinguish genuine user cancellations (`AbortSignal` / `AbortError` /
 * `WllamaAbortError`) from native runtime crashes (`WllamaRuntimeError` with
 * `name === "RuntimeError"` or Emscripten `(ABORT)` / `Aborted(...)`).
 */
export function isUserCancellation(error, signal = null) {
  if (signal?.aborted) return true;
  if (!error || typeof error !== "object") return false;
  const name = String(error.name || "");
  if (name === "RuntimeError" || name === "WllamaRuntimeError") return false;
  const msg = String(error.message || "");
  if (/\(abort\)|\baborted\s*\(|wllama has crashed|exit\(\d+\)/i.test(msg)) {
    return false;
  }
  return name === "AbortError" || name === "WllamaAbortError";
}

/**
 * Determine whether an error indicates that the underlying Wasm/WebGPU worker
 * has crashed or been terminated and must be discarded and recreated.
 */
export function isFatalRuntimeError(error, nativeLogs = []) {
  if (!error) return false;
  const name = typeof error === "object" ? String(error.name || "") : "";
  const type = typeof error === "object" ? String(error.type || "") : "";
  const msg = typeof error === "object" ? String(error.message || "") : String(error);
  if (name === "RuntimeError" || name === "WllamaRuntimeError" || type === "model_not_loaded") {
    return true;
  }
  if (FATAL_RUNTIME_MSG_RE.test(msg)) return true;
  const logText = (Array.isArray(nativeLogs) ? nativeLogs : []).join("\n");
  if (/ggml_webgpu:\s*device lost|ggml_assert|parameter arena exhausted/i.test(logText)) {
    return true;
  }
  return false;
}

function isRetryableLoadFailure(error, { signal = null, nativeLogs = [] } = {}) {
  if (isUserCancellation(error, signal)) return false;
  const name = typeof error === "object" ? String(error.name || "") : "";
  const type = typeof error === "object" ? String(error.type || "") : "";
  const msg = typeof error === "object" ? String(error.message || "") : String(error);
  if (type === "version_mismatch") return false;
  if (/failed to fetch|networkerror|http\s*40[134]|not found|cors|quotaexceeded/i.test(msg)) {
    return false;
  }
  if (name === "RuntimeError" || name === "WllamaRuntimeError" || type === "load_error") {
    return true;
  }
  if (RETRYABLE_LOAD_MSG_RE.test(msg)) return true;
  const logText = (Array.isArray(nativeLogs) ? nativeLogs : []).join("\n");
  return RETRYABLE_LOAD_MSG_RE.test(logText);
}

/**
 * Bounded ring buffer and incremental parser for `llama.cpp` / `ggml-webgpu` /
 * `wllama` native logs. Remember that `@wllama/wllama@4.1.0` routes `@@INFO@@`
 * C++ logs to `logger.debug()`, so capturing all four levels is required to
 * observe WebGPU adapter selection and GPU layer offload counts.
 */
export function createNativeLogTracker({ maxLines = 120, forwardConsole = globalThis.console } = {}) {
  const entries = [];
  let totalCount = 0;
  let gpuDevice = "";
  let offloadedLayers = null;
  let totalLayers = null;
  let compatMode = false;
  let multithread = null;
  let pthreadPoolSize = null;
  let webgpuInitFailed = false;
  const modelBuffers = Object.create(null);
  const kvBuffers = Object.create(null);
  const rsBuffers = Object.create(null);
  const computeBuffers = Object.create(null);
  const layerDevices = Object.create(null);
  const errorEntries = [];

  function parseAdapterInfo(raw) {
    const fields = Object.create(null);
    for (const part of raw.split("|")) {
      const idx = part.indexOf(":");
      if (idx === -1) continue;
      const key = part.slice(0, idx).trim().toLowerCase();
      const val = part.slice(idx + 1).trim();
      if (key && val && val !== "(null)") fields[key] = val;
    }
    const primary = fields.device_desc || fields.name || "";
    const vendor = fields.vendor || fields.architecture || "";
    if (primary && vendor && !primary.toLowerCase().includes(vendor.toLowerCase())) {
      return `${primary} · ${vendor}`;
    }
    return primary || vendor || raw.trim();
  }

  function ingestLine(level, rawLine) {
    const text = stripAnsi(rawLine).trim();
    if (!text) return;
    totalCount += 1;
    const entry = { seq: totalCount, level, text };
    entries.push(entry);
    if (entries.length > maxLines) entries.shift();

    const adapterMatch = text.match(/ggml_webgpu:\s*adapter_info:\s*(.+)$/i);
    if (adapterMatch) {
      gpuDevice = parseAdapterInfo(adapterMatch[1]);
    }

    const offloadMatch = text.match(/offloaded\s+(\d+)\s*\/\s*(\d+)\s+layers\s+to\s+GPU/i);
    if (offloadMatch) {
      offloadedLayers = Number(offloadMatch[1]);
      totalLayers = Number(offloadMatch[2]);
    }

    const layerDevMatch = text.match(/load_tensors:\s*layer\s+\d+\s+assigned\s+to\s+device\s+([^\s,]+)/i);
    if (layerDevMatch) {
      const dev = layerDevMatch[1];
      layerDevices[dev] = (layerDevices[dev] || 0) + 1;
    }

    const modelBufMatch = text.match(/:\s*([A-Za-z0-9_.-]+)\s+model\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
    if (modelBufMatch) {
      modelBuffers[modelBufMatch[1]] = Number(modelBufMatch[2]);
    }

    const kvBufMatch = text.match(/:\s*([A-Za-z0-9_.-]+)\s+KV\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
    if (kvBufMatch) {
      kvBuffers[kvBufMatch[1]] = Number(kvBufMatch[2]);
    }

    const rsBufMatch = text.match(/:\s*([A-Za-z0-9_.-]+)\s+RS\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
    if (rsBufMatch) {
      rsBuffers[rsBufMatch[1]] = Number(rsBufMatch[2]);
    }

    const compBufMatch = text.match(/:\s*([A-Za-z0-9_.-]+)\s+compute\s+buffer\s+size\s*=\s*([\d.]+)\s*MiB/i);
    if (compBufMatch) {
      computeBuffers[compBufMatch[1]] = Number(compBufMatch[2]);
    }

    if (/compatibility mode is activated/i.test(text)) {
      compatMode = true;
    }

    const mtMatch = text.match(/Multithread enabled:\s*(true|false)(?:,\s*pthreadPoolSize:\s*(\d+))?/i);
    if (mtMatch) {
      multithread = mtMatch[1].toLowerCase() === "true";
      if (mtMatch[2] != null) pthreadPoolSize = Number(mtMatch[2]);
    }

    if (/ggml_webgpu:\s*failed to get\s+(?:an adapter|a device)/i.test(text)) {
      webgpuInitFailed = true;
    }

    if (level === "error" || NATIVE_ERROR_LINE_RE.test(text)) {
      errorEntries.push(entry);
      if (errorEntries.length > 24) errorEntries.shift();
    }
  }

  function record(level, args) {
    const joined = args.map(formatLogArg).filter(Boolean).join(" ");
    if (!joined) return;
    for (const line of joined.split(/\r?\n/)) {
      ingestLine(level, line);
    }
    if (forwardConsole) {
      if (level === "error" && typeof forwardConsole.error === "function") {
        forwardConsole.error("[wllama]", ...args);
      } else if (level === "warn" && typeof forwardConsole.warn === "function") {
        forwardConsole.warn("[wllama]", ...args);
      }
    }
  }

  function sumMatching(map, re) {
    let total = 0;
    for (const [key, val] of Object.entries(map)) {
      if (re.test(key) && Number.isFinite(val)) total += val;
    }
    return Math.round(total * 10) / 10;
  }

  function getRecentLines(limit = 12) {
    return entries.slice(-Math.max(1, limit)).map((e) => `[${e.level}] ${e.text}`);
  }

  function getFailureHint(afterSeq = 0) {
    const candidates = errorEntries.filter((e) => e.seq > afterSeq);
    const pool = candidates.length ? candidates : errorEntries;
    const preferred = [...pool].reverse().find((e) => NATIVE_ERROR_LINE_RE.test(e.text));
    if (preferred) return preferred.text;
    if (pool.length) return pool[pool.length - 1].text;
    const recent = entries.filter((e) => e.seq > afterSeq);
    return recent.length ? recent[recent.length - 1].text : "";
  }

  function summarizeBackend({
    requestedGpu = true,
    webgpuProbe = null,
    isMultithread = null,
    numThreads = null,
    ctxSize = DEFAULT_RUNTIME_CONFIG.browserAi.ctxSize,
    nGpuLayersRequested = requestedGpu ? 999 : 0,
    tokenEmbdOnGpu = true,
    profileLabel = "",
  } = {}) {
    const webgpuModelMiB = sumMatching(modelBuffers, /webgpu|gpu/i);
    const cpuModelMiB = sumMatching(modelBuffers, /^cpu/i);
    const kvMiB = sumMatching(kvBuffers, /.*/);
    const rsMiB = sumMatching(rsBuffers, /.*/);
    const computeMiB = sumMatching(computeBuffers, /.*/);

    let gpuLayerCount = offloadedLayers;
    let totalLayerCount = totalLayers;
    if (gpuLayerCount === null && Object.keys(layerDevices).length > 0) {
      let gpuHits = 0;
      let allHits = 0;
      for (const [dev, count] of Object.entries(layerDevices)) {
        allHits += count;
        if (/webgpu|gpu/i.test(dev)) gpuHits += count;
      }
      if (allHits > 0) {
        gpuLayerCount = gpuHits;
        totalLayerCount = allHits;
      }
    }

    const verified =
      gpuLayerCount !== null
      || webgpuModelMiB > 0
      || cpuModelMiB > 0
      || webgpuInitFailed
      || Boolean(gpuDevice);

    let backend;
    if (!requestedGpu || nGpuLayersRequested === 0 || webgpuInitFailed) {
      backend = "cpu";
    } else if (gpuLayerCount !== null) {
      if (gpuLayerCount <= 0) backend = "cpu";
      else if (totalLayerCount && gpuLayerCount < totalLayerCount) backend = "hybrid";
      else backend = "webgpu";
    } else if (webgpuModelMiB > 0 && cpuModelMiB > 0) {
      backend = "hybrid";
    } else if (webgpuModelMiB > 0) {
      backend = "webgpu";
    } else if (cpuModelMiB > 0) {
      backend = "cpu";
    } else {
      backend = requestedGpu ? "webgpu" : "cpu";
    }

    const silentCpuFallback = Boolean(requestedGpu && nGpuLayersRequested > 0 && backend === "cpu");
    const effectiveMultithread = isMultithread !== null
      ? Boolean(isMultithread)
      : Boolean(multithread);
    const effectiveThreads = Number.isFinite(numThreads) && numThreads > 0
      ? Number(numThreads)
      : (effectiveMultithread && pthreadPoolSize ? pthreadPoolSize : 1);
    const resolvedDevice = gpuDevice || (backend !== "cpu" ? (webgpuProbe?.adapterLabel || "") : "");

    const warnings = [];
    if (silentCpuFallback) {
      const reason = getFailureHint(0);
      warnings.push(
        `WebGPU did not offload layers — fell back to ${effectiveThreads}-thread Wasm CPU`
        + `${reason ? ` (${reason})` : ""}.`,
      );
    } else if (backend === "cpu" && effectiveThreads <= 1) {
      warnings.push("Running on single-threaded Wasm CPU (static GitHub Pages has no COOP/COEP SharedArrayBuffer).");
    } else if (backend === "hybrid" && gpuLayerCount !== null && totalLayerCount) {
      warnings.push(
        `Partial GPU offload (${gpuLayerCount}/${totalLayerCount} layers on WebGPU; remaining layers run on ${effectiveThreads}-thread CPU).`,
      );
    }
    if (compatMode) {
      warnings.push("Wllama compatibility Wasm mode is active (slower than native JSPI/WebGPU).");
    }
    if (webgpuProbe?.isFallbackAdapter && backend !== "cpu") {
      warnings.push("Active WebGPU adapter is a software renderer (CPU-backed).");
    }

    const summaryParts = [];
    if (backend === "webgpu") {
      summaryParts.push("WebGPU");
      if (gpuLayerCount !== null && totalLayerCount) {
        summaryParts.push(`${gpuLayerCount}/${totalLayerCount} GPU layers`);
      } else if (!verified) {
        summaryParts.push("unverified offload");
      }
    } else if (backend === "hybrid") {
      summaryParts.push("WebGPU + CPU hybrid");
      if (gpuLayerCount !== null && totalLayerCount) {
        summaryParts.push(`${gpuLayerCount}/${totalLayerCount} GPU layers`);
      }
    } else {
      summaryParts.push(silentCpuFallback ? "CPU fallback" : "Wasm CPU");
      if (gpuLayerCount !== null && totalLayerCount) {
        summaryParts.push(`${gpuLayerCount}/${totalLayerCount} GPU layers`);
      }
      summaryParts.push(effectiveThreads > 1 ? `${effectiveThreads} threads` : "1 thread");
    }
    if (resolvedDevice) summaryParts.push(resolvedDevice);
    if (ctxSize) summaryParts.push(`ctx ${ctxSize}`);
    if (webgpuProbe?.shaderF16 === true && backend !== "cpu") summaryParts.push("shader-f16");
    if (backend !== "cpu" && tokenEmbdOnGpu === false) summaryParts.push("CPU embeddings");

    return {
      backend,
      verified,
      requestedGpu: Boolean(requestedGpu),
      silentCpuFallback,
      offloadedLayers: gpuLayerCount,
      totalLayers: totalLayerCount,
      gpuDevice: resolvedDevice,
      webgpuModelMiB,
      cpuModelMiB,
      kvMiB,
      rsMiB,
      computeMiB,
      multithread: effectiveMultithread,
      threads: effectiveThreads,
      compatMode,
      ctxSize,
      tokenEmbdOnGpu: Boolean(tokenEmbdOnGpu),
      profileLabel: profileLabel || "",
      shaderF16: webgpuProbe?.shaderF16 ?? null,
      webgpuInitFailed,
      warnings,
      summary: summaryParts.join(" · "),
    };
  }

  return {
    logger: {
      debug: (...args) => record("debug", args),
      log: (...args) => record("log", args),
      warn: (...args) => record("warn", args),
      error: (...args) => record("error", args),
    },
    getTotalCount: () => totalCount,
    getRecentLines,
    getFailureHint,
    summarizeBackend,
  };
}

/**
 * Build an ordered load-parameter ladder for single-user browser execution.
 *
 * Key Qwen3.5-4B WebGPU stability optimizations:
 * - Always pass `n_parallel: 1` (overrides wllama's default `4`, which would
 *   allocate 4× GatedDeltaNet recurrent-state slots and checkpoints).
 * - Keep `n_batch` / `n_ubatch` moderate (`512/256` or `256/128`) so prompt
 *   prefill fits comfortably within WebGPU scratch limits and Windows 2s TDR.
 * - Offload `token_embd` (248K vocab) to CPU when `maxStorageBufferBindingSize`
 *   < 512 MB or on OOM retry, then step down to partial GPU offload if needed.
 */
export function buildLoadProfiles({
  requestedGpu = true,
  webgpu = null,
  cfgCtxSize = DEFAULT_RUNTIME_CONFIG.browserAi.ctxSize,
} = {}) {
  const capCtx = Math.max(1024, Math.min(8192, Number(cfgCtxSize) || DEFAULT_RUNTIME_CONFIG.browserAi.ctxSize));

  if (!requestedGpu) {
    return [
      {
        label: "Wasm CPU",
        n_ctx: Math.min(capCtx, 2048),
        n_gpu_layers: 0,
        n_parallel: 1,
        n_batch: 256,
        n_ubatch: 128,
        n_ctx_checkpoints: 0,
        token_embd_on_gpu: false,
      },
    ];
  }

  const maxBuf = Number(webgpu?.maxBufferSize || 0);
  const maxBind = Number(webgpu?.maxStorageBufferBindingSize || 0);
  const generousGpu =
    !webgpu?.isFallbackAdapter
    && webgpu?.shaderF16 !== false
    && (maxBuf === 0 || maxBuf >= ONE_GIB)
    && (maxBind === 0 || maxBind >= MIN_EMBED_BINDING_BYTES);

  const profiles = [];
  if (generousGpu) {
    profiles.push({
      label: "WebGPU (full offload)",
      n_ctx: Math.min(capCtx, 4096),
      n_gpu_layers: 999,
      n_parallel: 1,
      n_batch: 512,
      n_ubatch: 256,
      n_ctx_checkpoints: 1,
      token_embd_on_gpu: true,
    });
  }
  profiles.push({
    label: "WebGPU (memory-safe, CPU embeddings)",
    n_ctx: Math.min(capCtx, 3072),
    n_gpu_layers: 999,
    n_parallel: 1,
    n_batch: 256,
    n_ubatch: 128,
    n_ctx_checkpoints: 0,
    token_embd_on_gpu: false,
  });
  profiles.push({
    label: "WebGPU hybrid (partial GPU offload)",
    n_ctx: Math.min(capCtx, 2048),
    n_gpu_layers: 20,
    n_parallel: 1,
    n_batch: 256,
    n_ubatch: 128,
    n_ctx_checkpoints: 0,
    token_embd_on_gpu: false,
  });
  return profiles;
}

export function classifyBrowserError(
  error,
  { signal = null, nativeLogs = [], failureHint = "" } = {},
) {
  if (isUserCancellation(error, signal)) {
    return { code: "cancelled", message: "Cancelled.", fatal: false, diagnostics: [] };
  }

  const rawMsg = String(error?.message || error || "Browser AI failed.").trim();
  const diagnostics = Array.isArray(nativeLogs) ? nativeLogs.slice(-12) : [];
  const hint = String(failureHint || "").trim();
  const isVagueCrash = /^(?:\(abort\)\s*)?(?:aborted\s*\(?\)?|exit\(\d+\)|unknown error.*|wllama runtime aborted|wllama has crashed.*)$/i.test(rawMsg);
  const detail = hint && !rawMsg.toLowerCase().includes(hint.toLowerCase())
    ? (isVagueCrash ? `${rawMsg} — ${hint}` : `${rawMsg} (${hint})`)
    : rawMsg;

  const combinedLower = `${rawMsg}\n${hint}\n${diagnostics.join("\n")}`.toLowerCase();
  const fatal = isFatalRuntimeError(error, diagnostics);

  if (
    combinedLower.includes("out of memory")
    || /\boom\b/.test(combinedLower)
    || combinedLower.includes("device lost")
    || combinedLower.includes("failed to allocate")
    || combinedLower.includes("unable to allocate")
    || combinedLower.includes("parameter arena exhausted")
    || combinedLower.includes("memory access out of bounds")
  ) {
    return {
      code: "browser_ai_oom",
      fatal,
      diagnostics,
      message:
        `Browser GPU/RAM memory or WebGPU device limit reached while running the 4B model (${detail}). `
        + (fatal ? "The browser AI worker was reset — reload with fewer tabs or switch to Server AI." : "Try unloading other tabs or switching to Server AI."),
    };
  }

  if (
    combinedLower.includes("failed to get an adapter")
    || combinedLower.includes("failed to get a device")
    || combinedLower.includes("webgpu")
    || combinedLower.includes("shader")
    || combinedLower.includes("adapter")
  ) {
    return {
      code: "webgpu_unavailable",
      fatal,
      diagnostics,
      message: `WebGPU acceleration error (${detail}).${fatal ? " The browser AI worker was reset." : ""}`,
    };
  }

  if (fatal) {
    return {
      code: "browser_ai_crashed",
      fatal: true,
      diagnostics,
      message: `Browser AI runtime crashed (${detail}). The worker has been reset — click Load AI to reload or switch to Server AI.`,
    };
  }

  return {
    code: "browser_ai_failed",
    fatal: false,
    diagnostics,
    message: detail,
  };
}

export function createBrowserAIEngine({
  config = DEFAULT_RUNTIME_CONFIG.browserAi,
  importWllama = null,
  fetchImpl = globalThis.fetch,
  nav = globalThis.navigator,
  storage = globalThis.navigator?.storage,
  env = globalThis,
  onFatalError = null,
} = {}) {
  let wllama = null;
  let loadedModel = null;
  let loadedWithWebGPU = false;
  let backendSummary = null;
  let activeLogTracker = null;
  let lastDiagnostics = [];
  let loadController = null;
  let loadGen = 0;
  let activeInstanceGen = 0;
  let teardownPromise = Promise.resolve();
  const activeStreamControllers = new Set();
  const activeStreamPromises = new Set();

  function abortActiveStreams() {
    for (const ctrl of [...activeStreamControllers]) {
      try {
        ctrl.abort();
      } catch {
        // Ignore duplicate abort errors.
      }
    }
  }

  async function drainActiveStreams(timeoutMs = 150) {
    if (!activeStreamPromises.size) return;
    const pending = [...activeStreamPromises];
    await Promise.race([
      Promise.allSettled(pending),
      new Promise((resolve) => setTimeout(resolve, timeoutMs)),
    ]);
  }

  const getRuntimeConfig = (override = {}) => ({
    ...DEFAULT_RUNTIME_CONFIG.browserAi,
    ...(config || {}),
    ...(override || {}),
  });

  function enqueueExit(instance) {
    if (!instance || typeof instance.exit !== "function") return teardownPromise;
    const next = teardownPromise.then(async () => {
      try {
        await instance.exit();
      } catch {
        // Ignore teardown errors on an already-terminated worker.
      }
    });
    teardownPromise = next.catch(() => {});
    return next;
  }

  function detachCurrentInstance(preservedLogs = []) {
    const current = wllama;
    wllama = null;
    loadedModel = null;
    loadedWithWebGPU = false;
    backendSummary = null;
    activeLogTracker = null;
    activeInstanceGen = 0;
    if (preservedLogs.length) {
      lastDiagnostics = preservedLogs.slice(-20);
    }
    return current;
  }

  async function resetDeadInstance(preservedLogs = [], expectedInstance = null) {
    if (expectedInstance && wllama !== expectedInstance) {
      return;
    }
    const current = detachCurrentInstance(preservedLogs);
    await enqueueExit(current);
  }

  function makeCancelledError(gen) {
    const err = new Error("Model load cancelled.");
    err.name = "AbortError";
    err.code = "cancelled";
    err.fatal = false;
    err.diagnostics = [];
    err.loadGen = gen;
    return err;
  }

  async function probe(override = {}, { signal } = {}) {
    const cfg = getRuntimeConfig(override);
    const [webgpu, resolved] = await Promise.all([
      probeWebGPU(nav, env),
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
      backend: backendSummary,
      diagnostics: activeLogTracker ? activeLogTracker.getRecentLines(20) : lastDiagnostics,
    };
  }

  async function load({
    override = {},
    allowCpuFallback = false,
    onProgress = () => {},
    signal = null,
  } = {}) {
    const myGen = ++loadGen;
    if (loadController) {
      loadController.abort();
      loadController = null;
    }
    const controller = new AbortController();
    loadController = controller;
    const onExternalAbort = () => controller.abort();
    if (signal) {
      if (signal.aborted) controller.abort();
      else signal.addEventListener("abort", onExternalAbort, { once: true });
    }

    const isStale = () => myGen !== loadGen || controller.signal.aborted;
    const reportProgress = (payload) => {
      if (!isStale()) onProgress(payload);
    };

    const cfg = getRuntimeConfig(override);
    let latestTracker = null;
    try {
      if (isStale()) throw makeCancelledError(myGen);

      const webgpu = await probeWebGPU(nav, env);
      if (isStale()) throw makeCancelledError(myGen);

      if (!webgpu.supported && !allowCpuFallback) {
        const err = new Error(webgpu.detail || "WebGPU is unavailable in this browser.");
        err.code = "webgpu_unavailable";
        err.loadGen = myGen;
        throw err;
      }

      // Abort any active stream, then detach and serialize teardown of any prior instance.
      abortActiveStreams();
      const priorInstance = detachCurrentInstance();
      await drainActiveStreams();
      await enqueueExit(priorInstance);
      if (isStale()) throw makeCancelledError(myGen);

      reportProgress({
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
      if (isStale()) throw makeCancelledError(myGen);

      reportProgress({
        phase: "runtime",
        percent: null,
        bytesDownloaded: 0,
        totalBytes: resolved.sizeBytes || cfg.estimatedBytes,
        speedMbps: 0,
        detail: "Loading WebGPU GGUF runtime\u2026",
      });

      const pinnedVersion = DEFAULT_RUNTIME_CONFIG.browserAi.version;
      const cdnBase = validateTrustedWllamaUrl(
        cfg.cdnBase || DEFAULT_RUNTIME_CONFIG.browserAi.cdnBase,
        { kind: "cdnBase", version: pinnedVersion },
      );
      const compatWasm = cfg.compatWasm
        ? validateTrustedWllamaUrl(cfg.compatWasm, { kind: "compatWasm", version: pinnedVersion })
        : "";
      if (cfg.wasmSha256) {
        await verifyAssetSha256(`${cdnBase}/wasm/wllama.wasm`, cfg.wasmSha256, {
          fetchImpl,
          signal: controller.signal,
        });
      }
      if (compatWasm && cfg.compatWasmSha256) {
        await verifyAssetSha256(compatWasm, cfg.compatWasmSha256, {
          fetchImpl,
          signal: controller.signal,
        });
      }
      if (isStale()) throw makeCancelledError(myGen);

      const mod = typeof importWllama === "function"
        ? await importWllama(cdnBase)
        : await import(`${cdnBase}/index.js`);
      if (isStale()) throw makeCancelledError(myGen);

      const WllamaCtor = mod?.Wllama ?? mod?.default?.Wllama;
      if (typeof WllamaCtor !== "function") {
        throw new Error("Could not load Wllama WebGPU runtime module.");
      }

      const wantGpu = Boolean(webgpu.supported);
      const profiles = buildLoadProfiles({
        requestedGpu: wantGpu,
        webgpu,
        cfgCtxSize: Number(cfg.ctxSize) || DEFAULT_RUNTIME_CONFIG.browserAi.ctxSize,
      });

      const startedAt = Date.now();
      let lastLoaded = 0;
      let loadedInstance = null;
      let chosenProfile = null;
      let chosenTracker = null;

      for (let idx = 0; idx < profiles.length; idx += 1) {
        if (isStale()) throw makeCancelledError(myGen);
        const profile = profiles[idx];
        const tracker = createNativeLogTracker({ maxLines: 120 });
        latestTracker = tracker;

        const instance = new WllamaCtor(
          { default: `${cdnBase}/wasm/wllama.wasm` },
          {
            allowOffline: true,
            suppressNativeLog: false,
            logger: tracker.logger,
          },
        );
        if (typeof instance.setCompat === "function" && compatWasm) {
          instance.setCompat({ wasm: compatWasm });
        }

        const canUseGpu = Boolean(
          wantGpu
          && profile.n_gpu_layers > 0
          && (typeof instance.isSupportWebGPU !== "function" || instance.isSupportWebGPU()),
        );
        const effectiveGpuLayers = canUseGpu ? profile.n_gpu_layers : 0;

        reportProgress({
          phase: idx === 0 ? "downloading" : "initializing",
          percent: idx === 0 ? 0 : null,
          bytesDownloaded: lastLoaded,
          totalBytes: resolved.sizeBytes || cfg.estimatedBytes,
          speedMbps: 0,
          detail: idx === 0
            ? `Downloading ${resolved.filename} (cached locally in browser)\u2026`
            : `Retrying ${resolved.filename} with ${profile.label} (ctx ${profile.n_ctx})\u2026`,
        });

        try {
          await instance.loadModelFromUrl(resolved.url, {
            n_ctx: profile.n_ctx,
            n_gpu_layers: effectiveGpuLayers,
            n_parallel: profile.n_parallel,
            n_batch: profile.n_batch,
            n_ubatch: profile.n_ubatch,
            n_ctx_checkpoints: profile.n_ctx_checkpoints,
            token_embd_on_gpu: effectiveGpuLayers > 0 ? profile.token_embd_on_gpu : false,
            log_level: 2,
            jinja: true,
            useCache: true,
            signal: controller.signal,
            progressCallback: ({ loaded = 0, total = 0 } = {}) => {
              if (isStale()) return;
              const totalBytes = total || resolved.sizeBytes || cfg.estimatedBytes || 0;
              const elapsedSec = Math.max(0.1, (Date.now() - startedAt) / 1000);
              const speedMbps = loaded > 0 ? (loaded / ONE_MIB) / elapsedSec : 0;
              const percent = totalBytes > 0 ? Math.min(100, (loaded / totalBytes) * 100) : null;
              lastLoaded = loaded;
              const doneDownload = totalBytes > 0 && loaded >= totalBytes;
              reportProgress({
                phase: doneDownload ? "initializing" : "downloading",
                percent,
                bytesDownloaded: loaded,
                totalBytes,
                speedMbps,
                detail: doneDownload
                  ? `Initializing ${resolved.filename} (${profile.label}, ctx ${profile.n_ctx})\u2026`
                  : `Fetching ${resolved.filename}\u2026`,
              });
            },
          });

          if (isStale()) {
            await enqueueExit(instance);
            throw makeCancelledError(myGen);
          }

          loadedInstance = instance;
          chosenProfile = { ...profile, n_gpu_layers: effectiveGpuLayers };
          chosenTracker = tracker;
          break;
        } catch (attemptErr) {
          await enqueueExit(instance);
          if (isStale()) {
            throw makeCancelledError(myGen);
          }
          const recentLogs = tracker.getRecentLines(15);
          const hasNext = idx + 1 < profiles.length;
          if (hasNext && isRetryableLoadFailure(attemptErr, { signal: controller.signal, nativeLogs: recentLogs })) {
            continue;
          }
          throw attemptErr;
        }
      }

      if (isStale()) {
        await enqueueExit(loadedInstance);
        throw makeCancelledError(myGen);
      }

      const isMultithread = typeof loadedInstance.isMultithread === "function"
        ? Boolean(loadedInstance.isMultithread())
        : null;
      const numThreads = typeof loadedInstance.getNumThreads === "function"
        ? Number(loadedInstance.getNumThreads())
        : null;

      const summary = chosenTracker.summarizeBackend({
        requestedGpu: Boolean(wantGpu && chosenProfile.n_gpu_layers > 0),
        webgpuProbe: webgpu,
        isMultithread,
        numThreads,
        ctxSize: chosenProfile.n_ctx,
        nGpuLayersRequested: chosenProfile.n_gpu_layers,
        tokenEmbdOnGpu: chosenProfile.token_embd_on_gpu,
        profileLabel: chosenProfile.label,
      });

      wllama = loadedInstance;
      activeInstanceGen = myGen;
      activeLogTracker = chosenTracker;
      backendSummary = summary;
      lastDiagnostics = chosenTracker.getRecentLines(20);
      loadedWithWebGPU = summary.backend === "webgpu" || summary.backend === "hybrid";
      loadedModel = {
        ...resolved,
        label: resolved.filename,
        ctxSize: chosenProfile.n_ctx,
        bytesDownloaded: lastLoaded || resolved.sizeBytes,
        profileLabel: chosenProfile.label,
        backend: summary,
      };
      return {
        ok: true,
        loadGen: myGen,
        model: loadedModel,
        webgpu: loadedWithWebGPU,
        backend: summary,
        diagnostics: lastDiagnostics,
      };
    } catch (error) {
      if (myGen !== loadGen) {
        throw makeCancelledError(myGen);
      }
      if (
        (error?.code === "webgpu_unavailable"
          || error?.code === "untrusted_cdn"
          || error?.code === "bad_config"
          || error?.code === "integrity_mismatch")
        && !latestTracker
      ) {
        throw error;
      }
      const recentLogs = latestTracker ? latestTracker.getRecentLines(15) : [];
      const failureHint = latestTracker ? latestTracker.getFailureHint(0) : "";
      if (recentLogs.length) lastDiagnostics = recentLogs;
      const classified = classifyBrowserError(error, {
        signal: controller.signal,
        nativeLogs: recentLogs,
        failureHint,
      });
      const err = new Error(classified.message);
      err.code = classified.code;
      err.fatal = classified.fatal;
      err.diagnostics = classified.diagnostics;
      err.loadGen = myGen;
      if (classified.code === "cancelled") err.name = "AbortError";
      throw err;
    } finally {
      if (signal) signal.removeEventListener("abort", onExternalAbort);
      if (loadController === controller) loadController = null;
    }
  }

  function cancelLoad() {
    loadGen += 1;
    if (loadController) {
      loadController.abort();
      loadController = null;
    }
  }

  async function unload() {
    loadGen += 1;
    if (loadController) {
      loadController.abort();
      loadController = null;
    }
    abortActiveStreams();
    const current = detachCurrentInstance();
    await drainActiveStreams();
    await enqueueExit(current);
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

    const runInst = wllama;
    const runModel = loadedModel;
    const runTracker = activeLogTracker;
    const runGen = activeInstanceGen;

    const proxyBroken = Boolean(runInst.proxy?.exited || runInst.proxy?.failure)
      || (typeof runInst.isModelLoaded === "function" && !runInst.isModelLoaded());
    if (proxyBroken) {
      const recentLogs = runTracker ? runTracker.getRecentLines(15) : lastDiagnostics;
      const failureHint = runTracker ? runTracker.getFailureHint(0) : "";
      const priorErr = runInst.proxy?.failure || new Error("Browser AI worker exited unexpectedly.");
      const stillActive = wllama === runInst && activeInstanceGen === runGen;
      if (stillActive) {
        await resetDeadInstance(recentLogs, runInst);
      }
      const classified = classifyBrowserError(priorErr, {
        nativeLogs: recentLogs,
        failureHint,
      });
      const err = new Error(classified.message);
      err.code = classified.code === "browser_ai_failed" ? "browser_ai_crashed" : classified.code;
      err.fatal = true;
      err.diagnostics = classified.diagnostics;
      err.loadGen = runGen;
      if (runGen === loadGen) {
        onFatalError?.(err);
      }
      throw err;
    }

    const streamController = new AbortController();
    const streamSignal = streamController.signal;
    const onExternalStreamAbort = () => streamController.abort();
    if (signal) {
      if (signal.aborted) streamController.abort();
      else signal.addEventListener("abort", onExternalStreamAbort, { once: true });
    }
    activeStreamControllers.add(streamController);

    const runStream = async () => {
      let text = "";
      let truncated = false;
      let usage = null;
      let sawCallbackChunk = false;
      const logStartSeq = runTracker ? runTracker.getTotalCount() : 0;

      const handleChunk = (chunk) => {
        if (!chunk || typeof chunk !== "object" || streamSignal.aborted) return;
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
        const result = await runInst.createChatCompletion({
          messages,
          stream: true,
          temperature,
          max_tokens: maxTokens,
          abortSignal: streamSignal,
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
            if (streamSignal.aborted) {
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

        if (streamSignal.aborted) {
          return { ok: false, aborted: true, text, truncated, usage };
        }
        if (runTracker && wllama === runInst) {
          lastDiagnostics = runTracker.getRecentLines(20);
        }
        return {
          ok: true,
          aborted: false,
          text,
          truncated,
          usage,
          model: runModel.label,
        };
      } catch (error) {
        if (isUserCancellation(error, streamSignal)) {
          return { ok: false, aborted: true, text, truncated, usage };
        }
        const recentLogs = runTracker ? runTracker.getRecentLines(15) : lastDiagnostics;
        const failureHint = runTracker ? runTracker.getFailureHint(logStartSeq) : "";
        const workerDead =
          isFatalRuntimeError(error, recentLogs)
          || Boolean(runInst?.proxy?.exited || runInst?.proxy?.failure)
          || (typeof runInst?.isModelLoaded === "function" && !runInst.isModelLoaded());

        const stillActive = wllama === runInst && activeInstanceGen === runGen;
        if (workerDead && stillActive) {
          await resetDeadInstance(recentLogs, runInst);
        } else if (stillActive && recentLogs.length) {
          lastDiagnostics = recentLogs;
        }

        const classified = classifyBrowserError(error, {
          signal: streamSignal,
          nativeLogs: recentLogs,
          failureHint,
        });
        const err = new Error(classified.message);
        err.code = workerDead && classified.code === "browser_ai_failed"
          ? "browser_ai_crashed"
          : classified.code;
        err.fatal = Boolean(workerDead || classified.fatal);
        err.diagnostics = classified.diagnostics;
        err.loadGen = runGen;
        if (err.fatal && runGen === loadGen) {
          onFatalError?.(err);
        }
        throw err;
      } finally {
        activeStreamControllers.delete(streamController);
        if (signal) signal.removeEventListener("abort", onExternalStreamAbort);
      }
    };

    const streamPromise = runStream();
    activeStreamPromises.add(streamPromise);
    try {
      return await streamPromise;
    } finally {
      activeStreamPromises.delete(streamPromise);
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
    getBackendSummary: () => backendSummary,
    getDiagnostics: () => (activeLogTracker ? activeLogTracker.getRecentLines(20) : lastDiagnostics),
  };
}
