/**
 * Browser side of the AI mirror sync.
 *
 * The server verifies every answer against the assembly before returning it, so
 * `ok: true` here means "compiles to the same program", not "the model said so".
 */

const ERRORS = {
  no_key: "No API key configured. Add one in LLM settings.",
  bad_key: "API key rejected (401). Check LLM settings.",
  rate_limited: "Too many AI requests - retry shortly.",
  busy: "Another sync is already running - retry shortly.",
  truncated: "The model produced no code (truncated) - try again.",
  empty_completion: "The model returned nothing - try again.",
  input_too_large: "The program is too large for the model.",
  upstream_error: "Cannot reach the LLM endpoint.",
  bad_config: "The LLM endpoint or model name is not valid.",
  network_error: "Cannot reach the local server.",
  cancelled: "Sync cancelled.",
  python_unparsable: "The model's answer was not valid Python, so it was rejected.",
  assembly_unparsable: "The assembly could not be assembled, so nothing was sent.",
  not_verifiable_impure: "Mirror rejected: program uses file, OS, or random operations, so exact instruction equality is required.",
  not_verifiable_timeout: "Mirror rejected: behavioral testing exceeded the sandbox step or resource budget.",
  not_verifiable: "Mirror rejected: could not verify behavioral equivalence within sandbox rules.",
  local_ai_unavailable: "Local 4B AI is not configured. Pass --local-ai-model or configure an endpoint in LLM settings.",
  local_ai_failed: "Local 4B AI failed to start.",
  local_ai_provision_failed: "Local 4B AI setup failed.",
  auth_required: "Authentication required for model download.",
  insufficient_disk_space: "Insufficient disk space for Local 4B AI setup.",
  unsupported_platform: "Automatic llama-server download is unavailable on this platform.",
  integrity_error: "Downloaded file failed integrity verification.",
  archive_error: "Downloaded llama-server archive could not be extracted safely.",
  browser_ai_not_loaded: "Browser AI is not loaded yet. Click Load AI in the header to initialize it.",
  browser_ai_failed: "Browser AI failed.",
  browser_ai_crashed: "Browser AI runtime crashed and was reset.",
  browser_ai_oom: "Browser GPU/RAM memory limit reached for the 4B model.",
  webgpu_unavailable: "WebGPU is unavailable on this browser/device.",
  custom_endpoint_error: "Could not reach the custom local AI endpoint.",
};

function formatCounterexample(cx) {
  if (!cx || typeof cx !== "object") return "";
  const target = cx.target || "<module>";
  let call = target;
  if (Array.isArray(cx.args)) {
    call = `${target}(${cx.args.join(", ")})`;
  } else if (Array.isArray(cx.stdin)) {
    call = `${target} [stdin=${JSON.stringify(cx.stdin)}]`;
  }
  return `${call} returned ${cx.got} instead of ${cx.want}`;
}

export function describeError(result) {
  const base = ERRORS[result.error] || `Sync failed (${result.error || "unknown"}).`;
  if ((result.error === "rate_limited" || result.error === "busy") && result.retry_after) {
    return `${base} Retry in ${Math.ceil(result.retry_after)}s.`;
  }
  if (result.error === "not_equivalent") {
    const first = result.first;
    const hint = result.large_change
      ? " This change rewrites most of the program; smaller edits sync more reliably."
      : "";
    if (result.counterexample) {
      const cxText = formatCounterexample(result.counterexample);
      const instrHint = first
        ? ` (instruction ${Number(first.index) + 1}: "${first.want}" vs "${first.got}")`
        : "";
      return `Mirror rejected: ${cxText}${instrHint}.${hint}`;
    }
    if (first) {
      return `Mirror rejected at instruction ${Number(first.index) + 1}: `
        + `the program needs "${first.want}" but the answer compiles to "${first.got}".${hint}`;
    }
    if (result.want_len != null && result.got_len != null) {
      return `Mirror rejected - ${result.got_len}/${result.want_len} instructions differ.${hint}`;
    }
    return `Mirror rejected: the answer compiles to a different program.${hint}`;
  }
  if (
    (result.error === "not_verifiable_impure"
      || result.error === "not_verifiable_timeout"
      || result.error === "not_verifiable")
    && result.message
  ) {
    return `Mirror rejected: ${result.message}`;
  }
  if (
    (result.error === "upstream_error"
      || result.error === "bad_config"
      || result.error === "python_unparsable"
      || result.error === "bad_key"
      || result.error === "local_ai_unavailable"
      || result.error === "local_ai_failed"
      || result.error === "local_ai_provision_failed"
      || result.error === "auth_required"
      || result.error === "insufficient_disk_space"
      || result.error === "unsupported_platform"
      || result.error === "integrity_error"
      || result.error === "archive_error"
      || result.error === "network_error"
      || result.error === "browser_ai_not_loaded"
      || result.error === "browser_ai_failed"
      || result.error === "browser_ai_crashed"
      || result.error === "browser_ai_oom"
      || result.error === "webgpu_unavailable"
      || result.error === "custom_endpoint_error")
    && result.message
  ) {
    return `${base} (${result.message})`;
  }
  return base;
}

export async function refinePy({
  py,
  spasm,
  srcKind = "spasm",
  verifyMode,
  headers = {},
  signal,
} = {}) {
  const payload = { py, spasm, src_kind: srcKind };
  if (verifyMode) payload.verify_mode = verifyMode;
  let response;
  try {
    response = await fetch("api/refine-py", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") return { ok: false, error: "cancelled" };
    return { ok: false, error: "network_error", message: String(error?.message ?? error) };
  }

  let body = {};
  try {
    body = await response.json();
  } catch {
    body = {};
  }
  if (response.ok && body.ok) return body;
  return {
    ok: false,
    status: response.status,
    error: body.error || "request_failed",
    message: body.message || "",
    retry_after: body.retry_after,
    want_len: body.want_len,
    got_len: body.got_len,
    first: body.first,
    counterexample: body.counterexample,
    behavioral: body.behavioral,
    verify_mode: body.verify_mode,
    large_change: body.large_change,
    attempts: body.attempts,
    rejected_py: body.rejected_py,
  };
}

export async function fetchLlmStatus(headers = {}, { signal } = {}) {
  try {
    const response = await fetch("api/llm-status", { headers, cache: "no-store", signal });
    if (!response.ok) return null;
    return await response.json();
  } catch {
    return null;
  }
}

async function postLocalAIControl(endpoint, controlToken, { signal } = {}) {
  if (!controlToken) {
    return {
      ok: false,
      status: 403,
      error: "unauthorized",
      message: "Local AI control is only available on direct local sessions.",
      local_ai: null,
    };
  }
  let response;
  try {
    response = await fetch(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${controlToken}`,
      },
      body: "{}",
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") return { ok: false, error: "cancelled", local_ai: null };
    return {
      ok: false,
      error: "network_error",
      message: String(error?.message ?? error),
      local_ai: null,
    };
  }
  let body = {};
  try {
    body = await response.json();
  } catch {
    body = {};
  }
  if (response.ok && body.ok) {
    return { ok: true, status: response.status, local_ai: body.local_ai ?? null };
  }
  return {
    ok: false,
    status: response.status,
    error: body.error || "local_ai_failed",
    message: body.message || "",
    local_ai: body.local_ai ?? null,
  };
}

export function startLocalAI(controlToken, options = {}) {
  return postLocalAIControl("api/local-ai/start", controlToken, options);
}

export function stopLocalAI(controlToken, options = {}) {
  return postLocalAIControl("api/local-ai/stop", controlToken, options);
}

export function provisionLocalAI(controlToken, options = {}) {
  return postLocalAIControl("api/local-ai/provision", controlToken, options);
}

export function cancelLocalAIProvision(controlToken, options = {}) {
  return postLocalAIControl("api/local-ai/provision/cancel", controlToken, options);
}

export function isProvisioningState(state) {
  return state === "downloading_binary" || state === "downloading_model";
}

export function formatLocalAIProvisionProgress(localAi) {
  const prov = localAi?.provisioning;
  if (!prov || !prov.active) {
    return { active: false, percent: null, meta: "", detail: "" };
  }
  const dlMb = (Number(prov.bytes_downloaded) || 0) / (1024 * 1024);
  const totalBytes = Number(prov.total_bytes);
  const hasTotal = Number.isFinite(totalBytes) && totalBytes > 0;
  const totalMb = hasTotal ? totalBytes / (1024 * 1024) : 0;
  const rawPct = prov.percent;
  const percent = Number.isFinite(Number(rawPct)) ? Math.max(0, Math.min(100, Number(rawPct))) : null;
  const speed = Number(prov.speed_mbps) || 0;
  const parts = [];
  if (percent !== null) parts.push(`${percent.toFixed(1)}%`);
  if (hasTotal) parts.push(`${dlMb.toFixed(1)} / ${totalMb.toFixed(1)} MB`);
  else if (dlMb > 0) parts.push(`${dlMb.toFixed(1)} MB`);
  if (speed > 0.05) parts.push(`${speed.toFixed(1)} MB/s`);
  return {
    active: true,
    percent,
    meta: parts.join(" \u00b7 "),
    detail: prov.detail || "",
  };
}

function abortableSleep(ms, signal) {
  if (signal?.aborted) return Promise.resolve(false);
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve(false);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve(true);
    }, Math.max(0, ms));
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function waitForLocalAIReady({
  fetchStatus = fetchLlmStatus,
  headers = {},
  intervalMs = 500,
  timeoutMs = 90_000,
  signal,
  onProgress,
  now = Date.now,
  sleep = abortableSleep,
} = {}) {
  let startingTimerOrigin = null;
  let lastLocalAi = null;

  while (true) {
    if (signal?.aborted) {
      return { ok: false, error: "cancelled", local_ai: lastLocalAi };
    }
    const info = await fetchStatus(headers, { signal });
    if (signal?.aborted) {
      return { ok: false, error: "cancelled", local_ai: lastLocalAi };
    }
    const localAi = info?.local_ai ?? null;
    if (localAi) lastLocalAi = localAi;
    onProgress?.(info);

    const state = localAi?.state;
    if (state === "ready") {
      return { ok: true, info, local_ai: localAi };
    }
    if (state === "error") {
      return {
        ok: false,
        error: localAi.error_code || "local_ai_failed",
        message: localAi.error || "Local 4B AI exited before becoming ready.",
        local_ai: localAi,
      };
    }
    if (state === "stopping" || state === "stopped" || state === "unavailable") {
      return {
        ok: false,
        error: "local_ai_unavailable",
        message: localAi.error || "Local 4B AI stopped before becoming ready.",
        local_ai: localAi,
      };
    }
    // Multi-minute downloads (`downloading_binary` / `downloading_model`) do not count
    // against the 90 s llama-server startup readiness timeout.
    if (isProvisioningState(state)) {
      startingTimerOrigin = null;
    } else {
      if (startingTimerOrigin === null) startingTimerOrigin = now();
      if (now() - startingTimerOrigin >= timeoutMs) {
        return {
          ok: false,
          error: "local_ai_failed",
          message: "Timed out waiting for Local 4B AI to become ready.",
          local_ai: lastLocalAi,
        };
      }
    }
    const slept = await sleep(intervalMs, signal);
    if (!slept || signal?.aborted) {
      return { ok: false, error: "cancelled", local_ai: lastLocalAi };
    }
  }
}

/**
 * Pure state machine for the Studio on-demand `.spasm` stale-mirror prompt.
 *
 * Kept DOM-free so it can be unit-tested directly in Node.js while driving
 * the Studio inline banner in `app.js`.
 */
export function createLocalAIPromptController({
  getMode = () => "manual",
  getHeaders = () => ({}),
  hasControlToken = () => false,
  isSyncing = () => false,
  fetchStatus = fetchLlmStatus,
  startSidecar = () => Promise.resolve({ ok: false, error: "local_ai_unavailable" }),
  waitForReady = waitForLocalAIReady,
  onRender = () => {},
  onStartSync = () => {},
  pollIntervalMs = 500,
  pollTimeoutMs = 90_000,
} = {}) {
  let dismissed = false;
  let shownOnce = false;
  let visible = false;
  let starting = false;
  let checkSeq = 0;
  let activeModelName = null;
  let pollController = null;
  let currentView = { visible: false };

  const render = (view) => {
    currentView = view;
    visible = Boolean(view.visible);
    onRender(view);
  };

  const abortPoll = () => {
    if (pollController) {
      const controller = pollController;
      pollController = null;
      controller.abort();
    }
    starting = false;
  };

  const awaitReadyAndSync = async (controller, modelName) => {
    let waitRes;
    try {
      waitRes = await waitForReady({
        fetchStatus,
        headers: getHeaders() ?? {},
        intervalMs: pollIntervalMs,
        timeoutMs: pollTimeoutMs,
        signal: controller.signal,
        onProgress: (info) => {
          if (controller.signal.aborted) return;
          const name = info?.local_ai?.model_name || modelName;
          activeModelName = name;
          if (info?.local_ai?.state === "starting") {
            render({
              visible: true,
              kind: "starting",
              modelName: name,
              message: name
                ? `Starting local 4B AI (${name})\u2026`
                : "Starting local 4B AI\u2026",
            });
          }
        },
      });
    } finally {
      if (pollController === controller) {
        pollController = null;
        starting = false;
      }
    }
    if (controller.signal.aborted || waitRes.error === "cancelled") {
      return { ok: false, error: "cancelled" };
    }
    if (waitRes.ok) {
      render({ visible: false });
      await onStartSync();
      return waitRes;
    }
    render({
      visible: true,
      kind: "error",
      modelName: waitRes.local_ai?.model_name || activeModelName || modelName,
      error: waitRes.message || describeError(waitRes),
      canRetry: Boolean(hasControlToken()),
    });
    return waitRes;
  };

  const onPyStale = async () => {
    if (getMode() === "off" || dismissed || shownOnce || visible || starting || isSyncing()) {
      return null;
    }
    const seq = ++checkSeq;
    const info = await fetchStatus(getHeaders() ?? {});
    if (seq !== checkSeq) return null;
    if (getMode() === "off" || dismissed || starting || isSyncing()) {
      return null;
    }
    if (!info || info.key_present) {
      render({ visible: false });
      return null;
    }
    shownOnce = true;
    const localAi = info.local_ai ?? null;
    const canControlLocal = Boolean(hasControlToken()) && Boolean(localAi?.configured);
    if (canControlLocal && localAi.state === "starting") {
      const modelName = localAi.model_name || localAi.starter_model || "local 4B";
      activeModelName = modelName;
      const controller = new AbortController();
      pollController = controller;
      starting = true;
      render({
        visible: true,
        kind: "starting",
        modelName,
        message: `Starting local 4B AI (${modelName})\u2026`,
      });
      return awaitReadyAndSync(controller, modelName);
    }
    if (canControlLocal) {
      const modelName = localAi.model_name || localAi.starter_model || "local 4B";
      activeModelName = modelName;
      render({
        visible: true,
        kind: "start_local",
        modelName,
        error: localAi.state === "error" ? (localAi.error || null) : null,
      });
      return currentView;
    }
    render({
      visible: true,
      kind: "configure",
      starterModel: localAi?.starter_model || "Qwen3.5-4B (Q4_K_M GGUF)",
      reason: localAi?.reason || null,
    });
    return currentView;
  };

  const startAndSync = async () => {
    if (starting) return { ok: false, error: "busy" };
    if (!hasControlToken()) {
      return { ok: false, error: "unauthorized" };
    }
    const modelName = activeModelName || "local 4B";
    const controller = new AbortController();
    pollController = controller;
    starting = true;
    render({
      visible: true,
      kind: "starting",
      modelName,
      message: `Starting local 4B AI (${modelName})\u2026`,
    });
    try {
      const startRes = await startSidecar({ signal: controller.signal });
      if (controller.signal.aborted || startRes?.error === "cancelled") {
        return { ok: false, error: "cancelled" };
      }
      if (!startRes?.ok) {
        render({
          visible: true,
          kind: "error",
          modelName: startRes?.local_ai?.model_name || modelName,
          error: startRes?.message || describeError(startRes || { error: "local_ai_failed" }),
          canRetry: true,
        });
        return startRes ?? { ok: false, error: "local_ai_failed" };
      }
      if (startRes.local_ai?.state === "ready") {
        if (pollController === controller) {
          pollController = null;
          starting = false;
        }
        render({ visible: false });
        await onStartSync();
        return { ok: true, local_ai: startRes.local_ai };
      }
      return await awaitReadyAndSync(controller, startRes.local_ai?.model_name || modelName);
    } finally {
      if (pollController === controller) {
        pollController = null;
        starting = false;
      }
    }
  };

  const dismiss = () => {
    checkSeq += 1;
    dismissed = true;
    abortPoll();
    if (visible) render({ visible: false });
  };

  const hide = () => {
    checkSeq += 1;
    abortPoll();
    if (visible) render({ visible: false });
  };

  const onPyCleared = () => {
    hide();
  };

  const reset = () => {
    checkSeq += 1;
    dismissed = false;
    shownOnce = false;
    abortPoll();
    if (visible) render({ visible: false });
  };

  const dispose = () => {
    checkSeq += 1;
    abortPoll();
  };

  const getState = () => ({
    dismissed,
    shownOnce,
    visible,
    starting,
    view: currentView,
  });

  return {
    onPyStale,
    onPyCleared,
    startAndSync,
    dismiss,
    hide,
    reset,
    dispose,
    getState,
  };
}

export async function testLlmConnection(headers = {}) {
  let response;
  try {
    response = await fetch("api/llm-test", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...headers },
      body: "{}",
    });
  } catch (error) {
    return { ok: false, error: "network_error", message: String(error?.message ?? error) };
  }
  let body = {};
  try {
    body = await response.json();
  } catch {
    body = {};
  }
  if (response.ok && body.ok) return body;
  return {
    ok: false,
    status: response.status,
    error: body.error || "request_failed",
    message: body.message || "",
    retry_after: body.retry_after,
  };
}
