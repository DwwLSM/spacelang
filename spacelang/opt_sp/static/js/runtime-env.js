/**
 * Runtime environment detection and page-injected configuration for OPT_SP.
 *
 * Separates the serverless static GitHub Pages bundle (`<meta name="opt-sp-runtime"
 * content="static">`) from the local ASGI `spacelang-opt-sp` server mode so static
 * pages make zero spurious `/api/*` or `/__opt_sp/*` requests while keeping all
 * navigation paths portable across GitHub Pages subpaths and custom domains.
 */

export const TRUSTED_WLLAMA_CDN_ORIGINS = Object.freeze([
  "https://cdn.jsdelivr.net",
]);

export const DEFAULT_RUNTIME_CONFIG = Object.freeze({
  mode: "server",
  recommendedAi: "server",
  browserAi: Object.freeze({
    engine: "wllama",
    version: "4.1.0",
    cdnBase: "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.1.0/esm",
    compatWasm: "https://cdn.jsdelivr.net/npm/@wllama/wllama-compat@4.1.0/wasm/wllama.wasm",
    wasmSha256: "",
    compatWasmSha256: "",
    hfRepo: "dawenwenL/spacelang-qwen3.5-4b-gguf",
    hfFile: "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
    modelLabel: "SpaceLang-Qwen3.5-4B (Q4_K_M GGUF)",
    estimatedBytes: 2_650_000_000,
    ctxSize: 4096,
  }),
  serverAi: Object.freeze({
    defaultCustomBaseUrl: "http://127.0.0.1:8080/v1",
    defaultCustomModel: "SpaceLang-Qwen3.5-4B",
  }),
});

export function isLoopbackHostname(hostname) {
  const clean = String(hostname || "").trim().toLowerCase().replace(/^\[|\]$/g, "");
  return clean === "localhost" || clean === "127.0.0.1" || clean === "::1";
}

/**
 * Validate that a remote `@wllama/wllama` CDN module or compat WASM URL points
 * strictly to an allowlisted HTTPS origin and the pinned package version.
 */
export function validateTrustedWllamaUrl(
  rawUrl,
  { kind = "cdnBase", version = DEFAULT_RUNTIME_CONFIG.browserAi.version } = {},
) {
  const trimmed = String(rawUrl || "").trim();
  const label = kind === "compatWasm" ? "Wllama compat WASM URL" : "Wllama CDN base URL";
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    const err = new Error(`${label} is invalid.`);
    err.code = "untrusted_cdn";
    throw err;
  }
  if (parsed.protocol !== "https:" || parsed.username || parsed.password) {
    const err = new Error(`${label} must use an allowlisted https:// CDN origin.`);
    err.code = "untrusted_cdn";
    throw err;
  }
  if (!TRUSTED_WLLAMA_CDN_ORIGINS.includes(parsed.origin)) {
    const err = new Error(
      `Untrusted ${label} origin '${parsed.origin}'. Allowed origins: ${TRUSTED_WLLAMA_CDN_ORIGINS.join(", ")}.`,
    );
    err.code = "untrusted_cdn";
    throw err;
  }
  if (parsed.search || parsed.hash) {
    const err = new Error(`${label} must not include query parameters or fragments.`);
    err.code = "untrusted_cdn";
    throw err;
  }
  let decodedPath;
  try {
    decodedPath = decodeURIComponent(parsed.pathname);
  } catch {
    const err = new Error(`${label} contains malformed percent-encoding.`);
    err.code = "untrusted_cdn";
    throw err;
  }
  const rawSegments = parsed.pathname.split("/");
  const decSegments = decodedPath.split("/");
  if (
    rawSegments.some((s) => s === ".." || s === ".")
    || decSegments.some((s) => s === ".." || s === "." || s.includes("\\"))
  ) {
    const err = new Error(`${label} must not contain path traversal segments.`);
    err.code = "untrusted_cdn";
    throw err;
  }
  const pinnedVersion = String(version || DEFAULT_RUNTIME_CONFIG.browserAi.version).trim();
  const normalizedPath = parsed.pathname.replace(/\/+$/, "");
  if (kind === "compatWasm") {
    const expectedPrefix = `/npm/@wllama/wllama-compat@${pinnedVersion}/`;
    if (!normalizedPath.startsWith(expectedPrefix) || !normalizedPath.endsWith(".wasm")) {
      const err = new Error(
        `${label} must point to a pinned @wllama/wllama-compat@${pinnedVersion} .wasm asset.`,
      );
      err.code = "untrusted_cdn";
      throw err;
    }
    return `${parsed.origin}${normalizedPath}`;
  }
  const expectedPrefix = `/npm/@wllama/wllama@${pinnedVersion}/`;
  if (!normalizedPath.startsWith(expectedPrefix)) {
    const err = new Error(
      `${label} must point to the pinned @wllama/wllama@${pinnedVersion} package.`,
    );
    err.code = "untrusted_cdn";
    throw err;
  }
  return `${parsed.origin}${normalizedPath}`;
}

const SERVER_ROUTES = Object.freeze({
  home: "/",
  editor: "/editor",
  studio: "/studio",
  visualize: "/visualizer",
  visualizer: "/visualizer",
  docs: "/docs",
  tutorial: "/tutorial",
});

const STATIC_ROUTES = Object.freeze({
  home: "./",
  editor: "./editor.html",
  studio: "./studio.html",
  visualize: "./visualize.html",
  visualizer: "./visualize.html",
  docs: "./docs.html",
  tutorial: "./tutorial.html",
});

export function getRuntimeMode(doc = globalThis.document) {
  const raw = doc?.querySelector?.('meta[name="opt-sp-runtime"]')?.content?.trim().toLowerCase();
  return raw === "static" ? "static" : "server";
}

export function isStaticMode(doc = globalThis.document) {
  return getRuntimeMode(doc) === "static";
}

export function getControlToken(doc = globalThis.document) {
  if (isStaticMode(doc)) return "";
  return doc?.querySelector?.('meta[name="opt-sp-control-token"]')?.content || "";
}

export function getRuntimeConfig(doc = globalThis.document) {
  const mode = getRuntimeMode(doc);
  let parsed = null;
  const el = doc?.querySelector?.("#opt-sp-config");
  if (el && typeof el.textContent === "string" && el.textContent.trim()) {
    try {
      const value = JSON.parse(el.textContent);
      if (value && typeof value === "object") parsed = value;
    } catch {
      parsed = null;
    }
  }
  const browserAi = {
    ...DEFAULT_RUNTIME_CONFIG.browserAi,
    ...(parsed?.browserAi && typeof parsed.browserAi === "object" ? parsed.browserAi : {}),
  };
  try {
    browserAi.cdnBase = validateTrustedWllamaUrl(browserAi.cdnBase, {
      kind: "cdnBase",
      version: DEFAULT_RUNTIME_CONFIG.browserAi.version,
    });
  } catch {
    browserAi.cdnBase = DEFAULT_RUNTIME_CONFIG.browserAi.cdnBase;
  }
  if (browserAi.compatWasm) {
    try {
      browserAi.compatWasm = validateTrustedWllamaUrl(browserAi.compatWasm, {
        kind: "compatWasm",
        version: DEFAULT_RUNTIME_CONFIG.browserAi.version,
      });
    } catch {
      browserAi.compatWasm = DEFAULT_RUNTIME_CONFIG.browserAi.compatWasm;
    }
  }
  const serverAi = {
    ...DEFAULT_RUNTIME_CONFIG.serverAi,
    ...(parsed?.serverAi && typeof parsed.serverAi === "object" ? parsed.serverAi : {}),
  };
  const recommendedAi = parsed?.recommendedAi === "browser" || parsed?.recommendedAi === "server"
    ? parsed.recommendedAi
    : (mode === "static" ? "browser" : "server");
  return {
    mode,
    recommendedAi,
    browserAi,
    serverAi,
  };
}

export function pageHref(pageName, doc = globalThis.document) {
  const key = String(pageName || "home").toLowerCase();
  const table = isStaticMode(doc) ? STATIC_ROUTES : SERVER_ROUTES;
  return table[key] ?? table.home;
}
