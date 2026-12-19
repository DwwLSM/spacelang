/**
 * Runtime environment detection and page-injected configuration for OPT_SP.
 *
 * Separates the serverless static GitHub Pages bundle (`<meta name="opt-sp-runtime"
 * content="static">`) from the local ASGI `spacelang-opt-sp` server mode so static
 * pages make zero spurious `/api/*` or `/__opt_sp/*` requests while keeping all
 * navigation paths portable across GitHub Pages subpaths and custom domains.
 */

export const DEFAULT_RUNTIME_CONFIG = Object.freeze({
  mode: "server",
  recommendedAi: "server",
  browserAi: Object.freeze({
    engine: "wllama",
    version: "4.1.0",
    cdnBase: "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.1.0/esm",
    compatWasm: "https://cdn.jsdelivr.net/npm/@wllama/wllama-compat@4.1.0/wasm/wllama.wasm",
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
