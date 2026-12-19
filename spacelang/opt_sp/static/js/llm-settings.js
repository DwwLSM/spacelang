/**
 * Per-browser LLM settings.
 *
 * Non-secret preferences live in localStorage, while API keys are scoped to
 * sessionStorage so credentials are never persisted across browser sessions.
 * Values travel as per-request headers and nothing here is persisted server-side.
 */

import {
  cancelLocalAIProvision,
  describeError,
  fetchLlmStatus,
  formatLocalAIProvisionProgress,
  isProvisioningState,
  provisionLocalAI,
  startLocalAI,
  stopLocalAI,
  testLlmConnection,
  waitForLocalAIReady,
} from "./llm-bridge.js";
import { getControlToken, isStaticMode } from "./runtime-env.js";

const KEY = "opt-sp-llm";
const SECRET_KEY = "opt-sp-llm-key";
const MODES = ["manual", "auto", "off"];
const VERIFY_MODES = ["behavioral", "exact"];

function clampRepairs(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 1;
  return Math.max(0, Math.min(2, Math.trunc(num)));
}

function loadSessionKey() {
  try {
    const raw = sessionStorage.getItem(SECRET_KEY);
    return typeof raw === "string" ? raw : "";
  } catch {
    return "";
  }
}

export function loadLLMSettings() {
  const fallback = {
    base_url: "",
    model: "",
    key: loadSessionKey(),
    mode: "manual",
    verify_mode: "behavioral",
    max_repairs: 1,
    disable_thinking: true,
  };
  try {
    const raw = localStorage.getItem(KEY);
    if (!raw) return fallback;
    const value = JSON.parse(raw);
    let sessionKey = fallback.key;
    // Migrate and scrub any legacy API key previously stored in localStorage.
    if (typeof value?.key === "string" && value.key) {
      if (!sessionKey) {
        sessionKey = value.key;
        try {
          sessionStorage.setItem(SECRET_KEY, sessionKey);
        } catch {
          // Ignore storage failures.
        }
      }
      const { key: _legacyKey, ...rest } = value;
      try {
        localStorage.setItem(KEY, JSON.stringify(rest));
      } catch {
        // Ignore storage failures.
      }
    }
    return {
      base_url: typeof value?.base_url === "string" ? value.base_url : "",
      model: typeof value?.model === "string" ? value.model : "",
      key: sessionKey,
      mode: MODES.includes(value?.mode) ? value.mode : "manual",
      verify_mode: VERIFY_MODES.includes(value?.verify_mode)
        ? value.verify_mode
        : "behavioral",
      max_repairs: value?.max_repairs != null ? clampRepairs(value.max_repairs) : 1,
      disable_thinking: typeof value?.disable_thinking === "boolean" ? value.disable_thinking : true,
    };
  } catch {
    return fallback;
  }
}

export function saveLLMSettings(settings) {
  const { key = "", ...prefs } = settings ?? {};
  try {
    localStorage.setItem(KEY, JSON.stringify(prefs));
  } catch {
    // Settings persistence is a convenience; ignore storage failures.
  }
  try {
    if (typeof key === "string" && key) {
      sessionStorage.setItem(SECRET_KEY, key);
    } else {
      sessionStorage.removeItem(SECRET_KEY);
    }
  } catch {
    // Ignore storage failures.
  }
}

export function clearLLMSettings() {
  try {
    localStorage.removeItem(KEY);
  } catch {
    // Ignore.
  }
  try {
    sessionStorage.removeItem(SECRET_KEY);
  } catch {
    // Ignore.
  }
}

export function llmHeaders(settings = loadLLMSettings()) {
  const headers = {};
  if (settings.base_url) headers["X-LLM-Base-URL"] = settings.base_url;
  if (settings.model) headers["X-LLM-Model"] = settings.model;
  if (settings.key) headers["X-LLM-Key"] = settings.key;
  if (settings.mode) headers["X-LLM-Mode"] = settings.mode;
  if (settings.verify_mode) headers["X-LLM-Verify-Mode"] = settings.verify_mode;
  if (settings.max_repairs != null) {
    headers["X-LLM-Max-Repairs"] = String(clampRepairs(settings.max_repairs));
  }
  if (typeof settings.disable_thinking === "boolean") {
    headers["X-LLM-Disable-Thinking"] = settings.disable_thinking ? "true" : "false";
  }
  return headers;
}

/**
 * Wire the settings dialog.
 *
 * `get()` is the saved configuration and is what callers should use; `read()`
 * reflects the dialog inputs and is only meaningful while editing them. Reading
 * the dialog for runtime decisions breaks after a reload, when no radio is
 * checked yet.
 */
export function initLLMSettings({
  dialog,
  openers = [],
  aiProvider = null,
  onOpenAILoader = null,
}) {
  if (!dialog) return { get: loadLLMSettings, read: loadLLMSettings, open: () => {} };
  const baseUrl = dialog.querySelector("#llm-base-url");
  const model = dialog.querySelector("#llm-model");
  const key = dialog.querySelector("#llm-key");
  const maxRepairs = dialog.querySelector("#llm-max-repairs");
  const disableThinking = dialog.querySelector("#llm-disable-thinking");
  const browserHfRepo = dialog.querySelector("#llm-browser-hf-repo");
  const browserHfFile = dialog.querySelector("#llm-browser-hf-file");
  const statusBanner = dialog.querySelector("#llm-server-status");
  const localAiBox = dialog.querySelector("#llm-local-ai-box");
  const localAiState = dialog.querySelector("#llm-local-ai-state");
  const localAiDetail = dialog.querySelector("#llm-local-ai-detail");
  const localAiProgressWrap = dialog.querySelector("#llm-local-ai-progress-wrap");
  const localAiProgress = dialog.querySelector("#llm-local-ai-progress");
  const localAiProgressMeta = dialog.querySelector("#llm-local-ai-progress-meta");
  const localAiActions = dialog.querySelector("#llm-local-ai-actions");
  const localAiProvision = dialog.querySelector("#llm-local-ai-provision");
  const localAiCancel = dialog.querySelector("#llm-local-ai-cancel");
  const localAiStart = dialog.querySelector("#llm-local-ai-start");
  const localAiStop = dialog.querySelector("#llm-local-ai-stop");
  const localAiSetup = dialog.querySelector("#llm-local-ai-setup");
  const testButton = dialog.querySelector("#llm-test");
  const testResult = dialog.querySelector("#llm-test-result");
  const save = dialog.querySelector("#llm-save");
  const clear = dialog.querySelector("#llm-clear");
  const controlToken = getControlToken();
  const staticMode = isStaticMode();
  let localAiPollController = null;

  const abortLocalAiPoll = () => {
    if (localAiPollController) {
      localAiPollController.abort();
      localAiPollController = null;
    }
  };

  const renderLocalAi = (localAi) => {
    if (!localAiBox) return;
    if (!localAi || localAi.reason === "local_only") {
      localAiBox.hidden = true;
      return;
    }
    const state = localAi.state || "stopped";
    const configured = Boolean(localAi.configured);
    const provisioning = isProvisioningState(state);
    const canControl = Boolean(controlToken) && configured;
    const hasLoader = typeof onOpenAILoader === "function";
    const canProvision = hasLoader
      ? !provisioning
      : (Boolean(controlToken) && !configured && !provisioning);
    const prog = formatLocalAIProvisionProgress(localAi);
    localAiBox.hidden = false;
    if (localAiState) {
      const stateLabel = state === "downloading_binary"
        ? "downloading binary"
        : state === "downloading_model"
          ? "downloading model"
          : state;
      localAiState.textContent = stateLabel;
      localAiState.dataset.state = state;
    }
    if (localAiDetail) {
      const modelLabel = localAi.model_name || localAi.starter_model || "local 4B";
      if (state === "ready") {
        const portPart = localAi.port ? ` on 127.0.0.1:${localAi.port}` : "";
        const idlePart = localAi.idle_timeout ? ` \u00b7 idle ${Math.round(localAi.idle_timeout)}s` : "";
        localAiDetail.textContent = `Running ${modelLabel} (ctx ${localAi.ctx_size || 8192})${portPart}${idlePart}.`;
      } else if (state === "downloading_binary") {
        localAiDetail.textContent = prog.detail || "Downloading llama-server runtime\u2026";
      } else if (state === "downloading_model") {
        localAiDetail.textContent = prog.detail || `Downloading ${modelLabel}\u2026`;
      } else if (state === "starting") {
        localAiDetail.textContent = `Loading ${modelLabel} into llama-server\u2026`;
      } else if (state === "stopping") {
        localAiDetail.textContent = `Stopping ${modelLabel}\u2026`;
      } else if (state === "error") {
        const tail = Array.isArray(localAi.stderr_tail) && localAi.stderr_tail.length
          ? ` (${localAi.stderr_tail[localAi.stderr_tail.length - 1]})`
          : "";
        localAiDetail.textContent = `${localAi.error || "Local 4B AI failed to start."}${tail}`;
      } else if (state === "stopped") {
        localAiDetail.textContent = `Ready to start ${modelLabel} on demand (ctx ${localAi.ctx_size || 8192}).`;
      } else if (canProvision) {
        localAiDetail.textContent = hasLoader
          ? "Open Load AI to pick Browser AI (WebGPU) or set up the local 4B llama-server sidecar."
          : "Install llama-server and download the SpaceLang 4B GGUF model automatically (~2.7 GB).";
      } else {
        localAiDetail.textContent = localAi.reason
          ? `Not configured (${localAi.reason}).`
          : "Not configured on this host.";
      }
    }
    if (localAiProgressWrap) {
      localAiProgressWrap.hidden = !provisioning;
      if (localAiProgress) {
        if (prog.percent !== null) localAiProgress.value = prog.percent;
        else localAiProgress.removeAttribute("value");
      }
      if (localAiProgressMeta) localAiProgressMeta.textContent = prog.meta;
    }
    if (localAiActions) localAiActions.hidden = !(canControl || canProvision || (Boolean(controlToken) && provisioning));
    if (localAiProvision) {
      localAiProvision.hidden = !canProvision;
      localAiProvision.disabled = provisioning;
      localAiProvision.textContent = hasLoader
        ? "Load AI"
        : (state === "error" ? "Retry Setup Local 4B AI" : "One-Click Setup Local 4B AI");
    }
    if (localAiCancel) {
      localAiCancel.hidden = !(Boolean(controlToken) && provisioning);
      localAiCancel.disabled = false;
    }
    if (localAiStart) {
      localAiStart.hidden = !canControl || state === "ready" || state === "stopping";
      localAiStart.disabled = state === "starting" || state === "stopping";
      localAiStart.textContent = state === "starting" ? "Starting\u2026" : "Start local AI";
    }
    if (localAiStop) {
      localAiStop.hidden = !canControl || (state !== "starting" && state !== "ready" && state !== "stopping");
      localAiStop.disabled = state === "stopping";
    }
    if (localAiSetup) localAiSetup.hidden = configured || provisioning;
  };

  const fill = () => {
    const settings = loadLLMSettings();
    baseUrl.value = settings.base_url;
    model.value = settings.model;
    key.value = settings.key;
    if (maxRepairs) maxRepairs.value = String(clampRepairs(settings.max_repairs));
    if (disableThinking) disableThinking.checked = Boolean(settings.disable_thinking);
    for (const radio of dialog.querySelectorAll("input[name='llm-mode']")) {
      radio.checked = radio.value === settings.mode;
    }
    for (const radio of dialog.querySelectorAll("input[name='llm-verify-mode']")) {
      radio.checked = radio.value === settings.verify_mode;
    }
    if (aiProvider) {
      const prefs = aiProvider.getState().prefs;
      if (browserHfRepo) browserHfRepo.value = prefs.hfRepo || "";
      if (browserHfFile) browserHfFile.value = prefs.hfFile || "";
    }
  };

  const read = () => {
    const mode = [...dialog.querySelectorAll("input[name='llm-mode']")]
      .find((radio) => radio.checked)?.value ?? "manual";
    const verifyMode = [...dialog.querySelectorAll("input[name='llm-verify-mode']")]
      .find((radio) => radio.checked)?.value ?? "behavioral";
    return {
      base_url: baseUrl.value.trim(),
      model: model.value.trim(),
      key: key.value.trim(),
      mode: MODES.includes(mode) ? mode : "manual",
      verify_mode: VERIFY_MODES.includes(verifyMode) ? verifyMode : "behavioral",
      max_repairs: maxRepairs ? clampRepairs(maxRepairs.value) : 1,
      disable_thinking: disableThinking ? Boolean(disableThinking.checked) : true,
    };
  };

  const refreshStatus = async () => {
    if (!statusBanner) return;
    if (staticMode) {
      const snap = aiProvider?.getState?.();
      if (snap?.status === "ready") {
        statusBanner.textContent = `Active (${snap.activeMode}): ${snap.modelLabel}`;
        statusBanner.dataset.state = "ok";
      } else {
        statusBanner.textContent = "Static playground mode — click Load AI for Browser WebGPU or a custom local endpoint.";
        statusBanner.dataset.state = "";
      }
      if (localAiBox && typeof onOpenAILoader === "function") {
        localAiBox.hidden = false;
        if (localAiState) {
          localAiState.textContent = snap?.status === "ready" ? snap.activeMode : "idle";
          localAiState.dataset.state = snap?.status === "ready" ? "ready" : "stopped";
        }
        if (localAiDetail) {
          localAiDetail.textContent = snap?.status === "ready"
            ? `Running ${snap.modelLabel}. Open Load AI to switch mode or unload.`
            : "Open Load AI to run SpaceLang 4B in your browser via WebGPU or connect a custom local endpoint.";
        }
        if (localAiProgressWrap) localAiProgressWrap.hidden = true;
        if (localAiActions) localAiActions.hidden = false;
        if (localAiProvision) {
          localAiProvision.hidden = false;
          localAiProvision.disabled = false;
          localAiProvision.textContent = "Load AI";
        }
        if (localAiCancel) localAiCancel.hidden = true;
        if (localAiStart) localAiStart.hidden = true;
        if (localAiStop) localAiStop.hidden = true;
        if (localAiSetup) localAiSetup.hidden = true;
      } else {
        renderLocalAi(null);
      }
      if (testButton) testButton.hidden = true;
      return;
    }
    if (testButton) testButton.hidden = false;
    statusBanner.textContent = "Checking active configuration\u2026";
    statusBanner.dataset.state = "";
    const info = await fetchLlmStatus(llmHeaders(read()));
    if (!info) {
      statusBanner.textContent = "Could not query server LLM status.";
      statusBanner.dataset.state = "warn";
      renderLocalAi(null);
      return;
    }
    const keyInfo = info.key_present
      ? `key ready (${info.key_source || "configured"})`
      : "no API key";
    const rpm = info.limits?.rpm ? ` \u00b7 ${info.limits.rpm} rpm` : "";
    statusBanner.textContent = `Active: ${info.model} @ ${info.base_url} \u00b7 ${keyInfo}${rpm}`;
    statusBanner.dataset.state = info.key_present ? "ok" : "warn";
    renderLocalAi(info.local_ai ?? null);
    if (
      (isProvisioningState(info.local_ai?.state) || info.local_ai?.state === "starting")
      && !localAiPollController
    ) {
      void pollLocalAiUntilReady();
    }
  };

  const pollLocalAiUntilReady = async () => {
    abortLocalAiPoll();
    const controller = new AbortController();
    localAiPollController = controller;
    try {
      const waitRes = await waitForLocalAIReady({
        headers: llmHeaders(read()),
        intervalMs: 500,
        timeoutMs: 90_000,
        signal: controller.signal,
        onProgress: (info) => {
          if (info?.local_ai) renderLocalAi(info.local_ai);
        },
      });
      if (controller.signal.aborted) return;
      if (!waitRes.ok && waitRes.error !== "cancelled") {
        setTestResult(describeError(waitRes), "error");
      }
      void refreshStatus();
    } finally {
      if (localAiPollController === controller) localAiPollController = null;
    }
  };

  const setTestResult = (text, state = "") => {
    if (!testResult) return;
    testResult.hidden = !text;
    testResult.textContent = text;
    testResult.dataset.state = state;
  };

  const open = () => {
    fill();
    setTestResult("");
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "");
    void refreshStatus();
  };

  for (const opener of openers) opener?.addEventListener("click", open);

  testButton?.addEventListener("click", async () => {
    testButton.disabled = true;
    setTestResult("Testing connection\u2026");
    try {
      const result = await testLlmConnection(llmHeaders(read()));
      if (result.ok) {
        setTestResult(
          result.message || `Connected to ${result.model} (${result.latency_ms} ms).`,
          "ok",
        );
      } else {
        setTestResult(describeError(result), "error");
      }
      void refreshStatus();
    } finally {
      testButton.disabled = false;
    }
  });

  save?.addEventListener("click", () => {
    saveLLMSettings(read());
    if (aiProvider && (browserHfRepo || browserHfFile)) {
      const patch = {};
      if (browserHfRepo && browserHfRepo.value.trim()) patch.hfRepo = browserHfRepo.value.trim();
      if (browserHfFile && browserHfFile.value.trim()) patch.hfFile = browserHfFile.value.trim();
      if (Object.keys(patch).length) aiProvider.updatePrefs(patch);
    }
    dialog.close?.();
  });

  dialog.addEventListener("close", abortLocalAiPoll);
  window.addEventListener("pagehide", abortLocalAiPoll);

  localAiProvision?.addEventListener("click", async () => {
    if (typeof onOpenAILoader === "function") {
      abortLocalAiPoll();
      if (dialog.open) dialog.close?.();
      else dialog.removeAttribute("open");
      onOpenAILoader();
      return;
    }
    abortLocalAiPoll();
    const controller = new AbortController();
    localAiPollController = controller;
    localAiProvision.disabled = true;
    localAiProvision.textContent = "Setting up\u2026";
    setTestResult("");
    try {
      const res = await provisionLocalAI(controlToken, { signal: controller.signal });
      if (controller.signal.aborted) return;
      if (res.local_ai) renderLocalAi(res.local_ai);
      if (!res.ok) {
        setTestResult(describeError(res), "error");
        void refreshStatus();
        return;
      }
      if (res.local_ai?.state !== "ready") {
        const waitRes = await waitForLocalAIReady({
          headers: llmHeaders(read()),
          intervalMs: 500,
          timeoutMs: 90_000,
          signal: controller.signal,
          onProgress: (info) => {
            if (info?.local_ai) renderLocalAi(info.local_ai);
          },
        });
        if (controller.signal.aborted) return;
        if (!waitRes.ok && waitRes.error !== "cancelled") {
          setTestResult(describeError(waitRes), "error");
        }
      }
      void refreshStatus();
    } finally {
      if (localAiPollController === controller) localAiPollController = null;
    }
  });

  localAiCancel?.addEventListener("click", async () => {
    abortLocalAiPoll();
    localAiCancel.disabled = true;
    try {
      const cancelRes = await cancelLocalAIProvision(controlToken);
      if (cancelRes.local_ai) renderLocalAi(cancelRes.local_ai);
      void refreshStatus();
    } finally {
      localAiCancel.disabled = false;
    }
  });

  localAiStart?.addEventListener("click", async () => {
    abortLocalAiPoll();
    const controller = new AbortController();
    localAiPollController = controller;
    localAiStart.disabled = true;
    localAiStart.textContent = "Starting\u2026";
    try {
      const startRes = await startLocalAI(controlToken, { signal: controller.signal });
      if (controller.signal.aborted) return;
      if (startRes.local_ai) renderLocalAi(startRes.local_ai);
      if (!startRes.ok) {
        setTestResult(describeError(startRes), "error");
        void refreshStatus();
        return;
      }
      if (startRes.local_ai?.state !== "ready") {
        const waitRes = await waitForLocalAIReady({
          headers: llmHeaders(read()),
          intervalMs: 500,
          timeoutMs: 90_000,
          signal: controller.signal,
          onProgress: (info) => {
            if (info?.local_ai) renderLocalAi(info.local_ai);
          },
        });
        if (controller.signal.aborted) return;
        if (!waitRes.ok) setTestResult(describeError(waitRes), "error");
      }
      void refreshStatus();
    } finally {
      if (localAiPollController === controller) localAiPollController = null;
    }
  });

  localAiStop?.addEventListener("click", async () => {
    abortLocalAiPoll();
    localAiStop.disabled = true;
    try {
      const stopRes = await stopLocalAI(controlToken);
      if (stopRes.local_ai) renderLocalAi(stopRes.local_ai);
      void refreshStatus();
    } finally {
      localAiStop.disabled = false;
    }
  });

  clear?.addEventListener("click", () => {
    clearLLMSettings();
    fill();
    setTestResult("");
    void refreshStatus();
  });

  return { get: loadLLMSettings, read, open };
}
