/**
 * Minimalist single-entry `Load AI` header button and lightweight mode chooser
 * dialog (`Browser AI (WebGPU)` vs. `Server AI` / optional custom endpoint).
 */

import { formatLocalAIProvisionProgress, isProvisioningState } from "./llm-bridge.js";

function formatGib(bytes) {
  const num = Number(bytes) || 0;
  if (num <= 0) return "~2.5 GB";
  const gb = num / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(1)} GB`;
  return `${Math.max(1, Math.round(num / (1024 * 1024)))} MB`;
}

export function initAILoaderUI({
  provider,
  trigger = document.querySelector("#ai-loader-button"),
  dialog = document.querySelector("#ai-loader-dialog"),
  onOpenAdvanced = null,
} = {}) {
  if (!provider) return { open: () => {}, close: () => {} };

  const triggerLabel = trigger?.querySelector(".ai-loader-label") ?? trigger;
  const envPill = dialog?.querySelector("#ai-loader-env-pill");
  const subtitle = dialog?.querySelector("#ai-loader-subtitle");
  const errorBanner = dialog?.querySelector("#ai-loader-error");
  const cardsWrap = dialog?.querySelector("#ai-mode-cards");

  const browserCard = dialog?.querySelector("#ai-card-browser");
  const browserRec = dialog?.querySelector("#ai-browser-recommended");
  const browserState = dialog?.querySelector("#ai-browser-state");
  const browserReadiness = dialog?.querySelector("#ai-browser-readiness");
  const browserBackend = dialog?.querySelector("#ai-browser-backend");
  const browserModel = dialog?.querySelector("#ai-browser-model");
  const browserDiagnostics = dialog?.querySelector("#ai-browser-diagnostics");
  const browserDiagnosticsLog = dialog?.querySelector("#ai-browser-diagnostics-log");
  const browserProgWrap = dialog?.querySelector("#ai-browser-progress-wrap");
  const browserProg = dialog?.querySelector("#ai-browser-progress");
  const browserProgMeta = dialog?.querySelector("#ai-browser-progress-meta");
  const browserLoadBtn = dialog?.querySelector("#ai-browser-load");
  const browserLoadCpuBtn = dialog?.querySelector("#ai-browser-load-cpu");
  const browserCancelBtn = dialog?.querySelector("#ai-browser-cancel");
  const browserUnloadBtn = dialog?.querySelector("#ai-browser-unload");

  const serverCard = dialog?.querySelector("#ai-card-server");
  const serverRec = dialog?.querySelector("#ai-server-recommended");
  const serverState = dialog?.querySelector("#ai-server-state");
  const serverReadiness = dialog?.querySelector("#ai-server-readiness");
  const serverProgWrap = dialog?.querySelector("#ai-server-progress-wrap");
  const serverProg = dialog?.querySelector("#ai-server-progress");
  const serverProgMeta = dialog?.querySelector("#ai-server-progress-meta");
  const serverActions = dialog?.querySelector("#ai-server-actions");
  const serverActivateBtn = dialog?.querySelector("#ai-server-activate");
  const serverProvisionBtn = dialog?.querySelector("#ai-server-provision");
  const serverStopBtn = dialog?.querySelector("#ai-server-stop");

  const customDetails = dialog?.querySelector("#ai-custom-endpoint-details");
  const customBaseUrl = dialog?.querySelector("#ai-custom-base-url");
  const customModel = dialog?.querySelector("#ai-custom-model");
  const customKey = dialog?.querySelector("#ai-custom-key");
  const customConnectBtn = dialog?.querySelector("#ai-custom-connect");
  const customDisconnectBtn = dialog?.querySelector("#ai-custom-disconnect");

  const advancedBtn = dialog?.querySelector("#ai-loader-advanced");
  let customFieldsSeeded = false;

  const setError = (msg) => {
    if (!errorBanner) return;
    errorBanner.hidden = !msg;
    errorBanner.textContent = msg || "";
  };

  const renderTrigger = (snap) => {
    if (!trigger) return;
    let label = "Load AI";
    let statusAttr = "idle";
    if (snap.status === "downloading" || snap.status === "loading") {
      const pct = snap.progress?.percent;
      label = Number.isFinite(pct) ? `AI \u00b7 ${Math.round(pct)}%` : "Loading AI\u2026";
      statusAttr = "loading";
    } else if (snap.status === "ready") {
      if (snap.activeMode === "browser") {
        const bMode = snap.browserBackend?.backend;
        if (bMode === "cpu") {
          label = "AI: Browser (CPU)";
          statusAttr = "warn";
        } else if (bMode === "hybrid") {
          label = "AI: Browser (Hybrid)";
          statusAttr = "ready";
        } else if (bMode === "webgpu") {
          label = "AI: WebGPU";
          statusAttr = "ready";
        } else {
          label = "AI: Browser";
          statusAttr = "ready";
        }
      } else if (snap.activeMode === "custom") {
        label = "AI: Custom";
        statusAttr = "ready";
      } else if (snap.activeMode === "server") {
        label = "AI: Server";
        statusAttr = "ready";
      } else {
        statusAttr = "ready";
      }
    } else if (snap.status === "error") {
      label = "AI: Error";
      statusAttr = "error";
    }
    if (triggerLabel) triggerLabel.textContent = label;
    trigger.dataset.aiState = statusAttr;
    trigger.dataset.aiMode = snap.activeMode;
    const backendDetail = snap.activeMode === "browser" && snap.browserBackend?.summary
      ? ` · ${snap.browserBackend.summary}`
      : "";
    trigger.title = snap.modelLabel
      ? `${label} (${snap.modelLabel}${backendDetail}) — click to switch or unload`
      : "Load or switch SpaceLang AI (Browser WebGPU or Server)";
  };

  const renderDialog = (snap) => {
    if (!dialog) return;

    const isStatic = Boolean(snap.staticMode);
    if (envPill) {
      envPill.textContent = isStatic ? "Static Playground" : "Local Server";
      envPill.dataset.env = isStatic ? "static" : "server";
    }
    if (subtitle) {
      subtitle.textContent = isStatic
        ? "Static GitHub Pages mode — Browser WebGPU runs SpaceLang 4B locally with no server. Weights download only after you click Load."
        : "Connected to local OPT_SP server — native Server AI is recommended, or load the GGUF directly in Browser WebGPU.";
    }
    setError(snap.error);

    // Put the recommended card first so the user's primary path is immediately clear.
    if (cardsWrap && browserCard && serverCard) {
      const recBrowser = snap.recommendedMode === "browser";
      browserCard.dataset.recommended = String(recBrowser);
      serverCard.dataset.recommended = String(!recBrowser);
      if (browserRec) browserRec.hidden = !recBrowser;
      if (serverRec) serverRec.hidden = recBrowser;
      if (recBrowser && cardsWrap.firstElementChild !== browserCard) {
        cardsWrap.prepend(browserCard);
      } else if (!recBrowser && cardsWrap.firstElementChild !== serverCard) {
        cardsWrap.prepend(serverCard);
      }
    }

    // --- Browser AI card ----------------------------------------------------
    const bRead = snap.readiness.browser || {};
    const webgpu = bRead.webgpu;
    const resolved = bRead.resolved;
    const cache = bRead.cache || { cached: false, sizeBytes: 0 };
    const estSize = formatGib(resolved?.sizeBytes || bRead.estimatedBytes);
    const bActive = snap.activeMode === "browser";
    const bLoading = bActive && (snap.status === "downloading" || snap.status === "loading");
    const bReady = bActive && snap.status === "ready";

    const activeBackend = snap.browserBackend;
    if (browserCard) browserCard.dataset.active = String(bReady || bLoading);
    if (browserState) {
      if (bReady) {
        if (activeBackend?.backend === "cpu") {
          browserState.textContent = activeBackend.silentCpuFallback ? "cpu fallback" : "cpu";
          browserState.dataset.state = "error";
        } else if (activeBackend?.backend === "hybrid") {
          browserState.textContent = "hybrid gpu";
          browserState.dataset.state = "starting";
        } else {
          browserState.textContent = "webgpu ready";
          browserState.dataset.state = "ready";
        }
      } else if (bLoading) {
        browserState.textContent = snap.status === "downloading" ? "downloading" : "loading";
        browserState.dataset.state = "downloading_model";
      } else if (cache.cached) {
        browserState.textContent = "cached";
        browserState.dataset.state = "stopped";
      } else {
        browserState.textContent = "idle";
        browserState.dataset.state = "stopped";
      }
    }

    if (browserReadiness) {
      if (!snap.readiness.probed) {
        browserReadiness.textContent = "Checking WebGPU availability and browser cache\u2026";
      } else {
        const gpuText = webgpu?.detail || "WebGPU status unknown.";
        const warnText = Array.isArray(webgpu?.warnings) && webgpu.warnings.length
          ? ` ${webgpu.warnings[0]}`
          : "";
        const cacheText = cache.cached
          ? `Cached locally (${formatGib(cache.sizeBytes)}) — fast reload.`
          : `First-time download ${estSize} (cached locally in browser afterwards).`;
        browserReadiness.textContent = `${gpuText}${warnText} ${cacheText}`;
      }
    }

    if (browserBackend) {
      if (bReady && activeBackend?.summary) {
        const isWarn = activeBackend.backend === "cpu" || activeBackend.silentCpuFallback || Boolean(activeBackend.warnings?.length);
        const warnSuffix = activeBackend.warnings?.length
          ? ` — ${activeBackend.warnings[0]}`
          : "";
        const serverHint = activeBackend.backend === "cpu"
          ? " For full GPU/multi-core speed, use Chrome/Edge with hardware WebGPU or run local `spacelang-opt-sp` Server AI."
          : "";
        browserBackend.hidden = false;
        browserBackend.dataset.kind = isWarn ? "warn" : "ok";
        browserBackend.textContent = `Active: ${activeBackend.summary}${warnSuffix}${serverHint}`;
      } else {
        browserBackend.hidden = true;
        browserBackend.textContent = "";
      }
    }

    if (browserDiagnostics && browserDiagnosticsLog) {
      const diagLines = Array.isArray(snap.diagnostics) ? snap.diagnostics : [];
      const showDiag = diagLines.length > 0 && (bReady || snap.status === "error");
      browserDiagnostics.hidden = !showDiag;
      if (showDiag) {
        browserDiagnosticsLog.textContent = diagLines.join("\n");
        if (snap.status === "error" || activeBackend?.silentCpuFallback) {
          browserDiagnostics.open = true;
        }
      } else {
        browserDiagnosticsLog.textContent = "";
        browserDiagnostics.open = false;
      }
    }

    if (browserModel) {
      const repo = snap.prefs.hfRepo;
      const file = resolved?.path || snap.prefs.hfFile;
      browserModel.textContent = `Model: ${file} · ${repo}`;
    }

    if (browserProgWrap) {
      browserProgWrap.hidden = !bLoading;
      if (bLoading && snap.progress) {
        if (browserProg) {
          if (Number.isFinite(snap.progress.percent)) browserProg.value = snap.progress.percent;
          else browserProg.removeAttribute("value");
        }
        if (browserProgMeta) {
          browserProgMeta.textContent = [snap.progress.detail, snap.progress.meta].filter(Boolean).join(" \u00b7 ");
        }
      }
    }

    const gpuAvailable = !snap.readiness.probed || Boolean(webgpu?.supported);
    if (browserLoadBtn) {
      browserLoadBtn.hidden = bReady || bLoading || !gpuAvailable;
      browserLoadBtn.disabled = bLoading;
      browserLoadBtn.textContent = cache.cached
        ? "Load from Browser Cache"
        : `Load in Browser (${estSize})`;
    }
    if (browserLoadCpuBtn) {
      browserLoadCpuBtn.hidden = bReady || bLoading || gpuAvailable;
      browserLoadCpuBtn.disabled = bLoading;
      browserLoadCpuBtn.textContent = cache.cached
        ? "Load on CPU from Cache (Slow)"
        : `Load on CPU (${estSize}, Slow)`;
    }
    if (browserCancelBtn) browserCancelBtn.hidden = !bLoading;
    if (browserUnloadBtn) browserUnloadBtn.hidden = !bReady;

    // --- Server AI card -----------------------------------------------------
    const sRead = snap.readiness.server || {};
    const sInfo = sRead.status;
    const localAi = sRead.localAi;
    const sActive = snap.activeMode === "server";
    const cActive = snap.activeMode === "custom";
    const sLocalState = localAi?.state || "stopped";
    const sProvisioning = isProvisioningState(sLocalState) || sLocalState === "starting";
    const sLoading = (sActive && (snap.status === "downloading" || snap.status === "loading")) || (!isStatic && sProvisioning);
    const sReady = (sActive && snap.status === "ready") || (!isStatic && !bActive && (Boolean(sInfo?.key_present) || sLocalState === "ready"));

    if (serverCard) serverCard.dataset.active = String(sReady || sLoading || cActive);

    if (isStatic) {
      if (serverState) {
        serverState.textContent = cActive ? "custom" : "unavailable";
        serverState.dataset.state = cActive ? "ready" : "stopped";
      }
      if (serverReadiness) {
        serverReadiness.textContent = cActive
          ? `Connected to custom endpoint ${snap.prefs.customBaseUrl} (${snap.prefs.customModel}).`
          : "Local OPT_SP server is unavailable in static GitHub Pages mode. Run `spacelang-opt-sp` locally for native llama-server GGUF, or connect a CORS-enabled local endpoint below.";
      }
      if (serverProgWrap) serverProgWrap.hidden = true;
      if (serverActions) serverActions.hidden = true;
      if (customDetails) {
        customDetails.hidden = false;
        if (cActive) customDetails.open = true;
      }
      if (!customFieldsSeeded) {
        if (customBaseUrl) customBaseUrl.value = snap.prefs.customBaseUrl || "";
        if (customModel) customModel.value = snap.prefs.customModel || "";
        if (customKey) customKey.value = snap.prefs.customApiKey || "";
        customFieldsSeeded = true;
      }
      if (customConnectBtn) customConnectBtn.textContent = cActive ? "Update endpoint" : "Connect endpoint";
      if (customDisconnectBtn) customDisconnectBtn.hidden = !cActive;
      return;
    }

    if (customDetails) customDetails.hidden = true;
    if (serverActions) serverActions.hidden = false;

    const canControl = Boolean(sRead.hasControlToken);
    const localConfigured = Boolean(localAi?.configured);
    const hasRemoteKey = Boolean(sInfo?.key_present);

    if (serverState) {
      if (sReady) {
        serverState.textContent = "ready";
        serverState.dataset.state = "ready";
      } else if (sLoading) {
        serverState.textContent = sLocalState === "downloading_binary"
          ? "downloading binary"
          : sLocalState === "downloading_model"
            ? "downloading model"
            : "starting";
        serverState.dataset.state = "starting";
      } else if (!sRead.reachable && snap.readiness.probed) {
        serverState.textContent = "unreachable";
        serverState.dataset.state = "error";
      } else {
        serverState.textContent = localConfigured ? "stopped" : "not set up";
        serverState.dataset.state = "stopped";
      }
    }

    if (serverReadiness) {
      if (!snap.readiness.probed) {
        serverReadiness.textContent = "Checking local OPT_SP server status\u2026";
      } else if (!sRead.reachable) {
        serverReadiness.textContent = "Could not query `/api/llm-status` on the local server.";
      } else if (sLocalState === "ready") {
        serverReadiness.textContent = `Local 4B sidecar running (${localAi.model_name || sInfo?.model || "local 4B"}) on 127.0.0.1:${localAi.port || "?"}.`;
      } else if (hasRemoteKey) {
        serverReadiness.textContent = `Server endpoint ready: ${sInfo.model} @ ${sInfo.base_url}.`;
      } else if (localConfigured) {
        serverReadiness.textContent = `Local 4B GGUF ready to start on demand (${localAi.model_name || "SpaceLang-Qwen3.5-4B"}).`;
      } else if (canControl) {
        serverReadiness.textContent = "Local 4B sidecar not installed yet. One-Click Setup downloads llama-server and the GGUF model (~2.7 GB).";
      } else {
        serverReadiness.textContent = "Configure an API endpoint in Advanced LLM settings, or use Browser AI above.";
      }
    }

    if (serverProgWrap) {
      const prog = formatLocalAIProvisionProgress(localAi);
      const showProg = sLoading || prog.active;
      serverProgWrap.hidden = !showProg;
      if (showProg) {
        const pct = prog.active ? prog.percent : snap.progress?.percent;
        if (serverProg) {
          if (Number.isFinite(pct)) serverProg.value = pct;
          else serverProg.removeAttribute("value");
        }
        if (serverProgMeta) {
          serverProgMeta.textContent = prog.active
            ? [prog.detail, prog.meta].filter(Boolean).join(" \u00b7 ")
            : (snap.progress?.detail || "Starting local 4B AI\u2026");
        }
      }
    }

    if (serverActivateBtn) {
      const showStartOrUse = !sLoading && (hasRemoteKey || localConfigured);
      serverActivateBtn.hidden = !showStartOrUse || (sReady && sActive);
      serverActivateBtn.textContent = (hasRemoteKey || sLocalState === "ready")
        ? "Use Server AI"
        : "Start Local 4B AI";
    }
    if (serverProvisionBtn) {
      serverProvisionBtn.hidden = !(!sLoading && !hasRemoteKey && !localConfigured && canControl);
    }
    if (serverStopBtn) {
      const canStop = canControl && (sLoading || sLocalState === "ready");
      serverStopBtn.hidden = !canStop;
      serverStopBtn.textContent = isProvisioningState(sLocalState) ? "Cancel setup" : "Stop local AI";
    }
  };

  provider.subscribe((snap) => {
    renderTrigger(snap);
    if (dialog?.open) renderDialog(snap);
  });

  const open = () => {
    if (!dialog) return;
    customFieldsSeeded = false;
    setError(provider.getState().error);
    if (typeof dialog.showModal === "function") {
      if (!dialog.open) dialog.showModal();
    } else {
      dialog.setAttribute("open", "");
    }
    renderDialog(provider.getState());
    void provider.probeReadiness();
  };

  const close = () => {
    dialog?.close?.();
  };

  trigger?.addEventListener("click", open);

  browserLoadBtn?.addEventListener("click", () => {
    void provider.loadBrowserAI({ allowCpuFallback: false });
  });
  browserLoadCpuBtn?.addEventListener("click", () => {
    void provider.loadBrowserAI({ allowCpuFallback: true });
  });
  browserCancelBtn?.addEventListener("click", () => {
    provider.cancelBrowserLoad();
  });
  browserUnloadBtn?.addEventListener("click", () => {
    void provider.unloadBrowserAI();
  });

  serverActivateBtn?.addEventListener("click", () => {
    void provider.activateServerAI({ action: "auto" });
  });
  serverProvisionBtn?.addEventListener("click", () => {
    void provider.activateServerAI({ action: "provision" });
  });
  serverStopBtn?.addEventListener("click", () => {
    void provider.stopOrCancelServerAI();
  });

  customConnectBtn?.addEventListener("click", async () => {
    setError("");
    try {
      await provider.connectCustomEndpoint({
        baseUrl: customBaseUrl?.value.trim() || "",
        model: customModel?.value.trim() || "",
        apiKey: customKey?.value.trim() || "",
      });
    } catch (err) {
      setError(err?.message || String(err));
    }
  });
  customDisconnectBtn?.addEventListener("click", () => {
    provider.disconnectCustomEndpoint();
  });

  advancedBtn?.addEventListener("click", () => {
    close();
    onOpenAdvanced?.();
  });

  return { open, close };
}
