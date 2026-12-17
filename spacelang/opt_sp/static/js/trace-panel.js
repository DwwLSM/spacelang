/**
 * Renders one execution trace: the source listing, the four state panels and
 * the step controls.
 *
 * Supports both legacy in-memory trace arrays (`setTrace`, used by `/editor`
 * and `/visualize`) and O(1)-memory streaming trace sessions (`setTraceSession`,
 * used by `/studio` up to 3,141,592+ steps with 512-entry LRU caching,
 * 32-step backward prefetch ingestion, and latest-request-wins slider coalescing).
 */

const STEP_CACHE_LIMIT = 512;
const PANEL_MIN_HEIGHT = 72;

export class TracePanel {
  constructor({ root, codeRoot, trace = [], sourceText = "", follow = false }) {
    this.root = root;
    this.codeRoot = codeRoot;
    this.trace = trace ?? [];
    this.session = null;
    this.totalSteps = this.trace.length;
    this.currentStep = null;
    this.stepCache = new Map();
    this.renderSeq = 0;
    this._fetchGen = 0;
    this.fetching = false;
    this.queuedStepIndex = null;
    this.sourceText = sourceText;
    this._renderedSourceText = null;
    this._codeLineEls = [];
    this._activeLineIndex = -1;
    this.follow = follow;
    this.stepIndex = 0;
    this.autoplayTimer = null;
    this._autoplayActive = false;
    this._lastAutoplayStepAt = 0;
    this.slider = root.querySelector("#step-slider");
    this.label = root.querySelector("#step-label");
    this.autoplayButton = root.querySelector("#autoplay-button");
    this.autoplaySpeed = root.querySelector("#autoplay-speed");
    this.autoplaySpeedLabel = root.querySelector("#autoplay-speed-label");
    this.syncSlider();
    this.syncSpeedLabel();
  }

  _autoplayIntervalMs() {
    if (!this.autoplaySpeed) return 1000;
    const raw = Number.isFinite(this.autoplaySpeed.valueAsNumber)
      ? this.autoplaySpeed.valueAsNumber
      : Number(this.autoplaySpeed.value);
    return Number.isFinite(raw) && raw > 0 ? raw : 1000;
  }

  syncSpeedLabel() {
    if (!this.autoplaySpeed || !this.autoplaySpeedLabel) return;
    const seconds = this._autoplayIntervalMs() / 1000;
    this.autoplaySpeedLabel.textContent = `${seconds.toFixed(2)} s / step`;
  }

  setTrace(trace, sourceText) {
    this.stopAutoplay();
    this.session = null;
    this.trace = trace ?? [];
    this.totalSteps = this.trace.length;
    this.currentStep = null;
    this.stepCache.clear();
    this.renderSeq += 1;
    this._fetchGen += 1;
    this.fetching = false;
    this.queuedStepIndex = null;
    if (typeof sourceText === "string") this.sourceText = sourceText;
    this._renderedSourceText = null;
    this._codeLineEls = [];
    this._activeLineIndex = -1;
    this.stepIndex = 0;
    this.syncSlider();
  }

  setTraceSession(session, sourceText) {
    this.stopAutoplay();
    this.trace = [];
    this.session = session ?? null;
    this.totalSteps = session?.totalSteps ?? 0;
    this.stepCache.clear();
    if (session?.firstStep) {
      this._cachePut(0, session.firstStep);
    }
    this.currentStep = session?.firstStep ?? null;
    this.renderSeq += 1;
    this._fetchGen += 1;
    this.fetching = false;
    this.queuedStepIndex = null;
    if (typeof sourceText === "string") this.sourceText = sourceText;
    this._renderedSourceText = null;
    this._codeLineEls = [];
    this._activeLineIndex = -1;
    this.stepIndex = 0;
    this.syncSlider();
  }

  getCurrentStep() {
    return this.currentStep ?? this.trace[this.stepIndex] ?? null;
  }

  _cacheGet(index) {
    if (!this.stepCache.has(index)) return null;
    const value = this.stepCache.get(index);
    this.stepCache.delete(index);
    this.stepCache.set(index, value);
    return value;
  }

  _cachePut(index, step) {
    if (this.stepCache.has(index)) {
      this.stepCache.delete(index);
    } else if (this.stepCache.size >= STEP_CACHE_LIMIT) {
      const oldestKey = this.stepCache.keys().next().value;
      this.stepCache.delete(oldestKey);
    }
    this.stepCache.set(index, step);
  }

  syncSlider() {
    if (this.slider) this.slider.max = String(Math.max(0, this.totalSteps - 1));
  }

  _panel(id) {
    return this.root.querySelector(`#${id} .panel-content`);
  }

  _element(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  _renderCode(step) {
    if (!this.codeRoot) return;
    const activeLine = Number.isInteger(step.source_line) && step.source_line > 0
      ? step.source_line - 1
      : step.ip;

    const needsRebuild =
      this._renderedSourceText !== this.sourceText
      || !this._codeLineEls.length
      || this._codeLineEls[0]?.parentNode !== this.codeRoot;

    if (needsRebuild) {
      this.codeRoot.replaceChildren();
      const lines = this.sourceText.split("\n");
      const frag = document.createDocumentFragment();
      this._codeLineEls = lines.map((text, index) => {
        const line = this._element("span", "code-line");
        line.append(this._element("span", "line-number", String(index + 1)));
        line.append(document.createTextNode(text));
        frag.append(line);
        return line;
      });
      this.codeRoot.append(frag);
      this._renderedSourceText = this.sourceText;
      this._activeLineIndex = -1;
    }

    if (this._activeLineIndex >= 0 && this._activeLineIndex < this._codeLineEls.length) {
      this._codeLineEls[this._activeLineIndex].classList.remove("active");
    }
    if (activeLine >= 0 && activeLine < this._codeLineEls.length) {
      this._codeLineEls[activeLine].classList.add("active");
      this._activeLineIndex = activeLine;
    } else {
      this._activeLineIndex = -1;
    }
  }

  _renderCallStack(frames) {
    const target = this._panel("call-stack");
    if (!target) return;
    target.replaceChildren();
    [...(frames ?? [])].reverse().forEach((frame, index) => {
      const card = this._element("article", "frame");
      if (index === 0) card.classList.add("active");
      card.append(this._element("div", "frame-title", frame.func));
      const table = this._element("table", "locals-table");
      const body = this._element("tbody");
      for (const [name, value] of Object.entries(frame.locals ?? {})) {
        const row = this._element("tr");
        row.append(this._element("td", "", name));
        row.append(this._element("td", "", value.repr));
        body.append(row);
      }
      table.append(body);
      card.append(table);
      target.append(card);
    });
  }

  _renderOperandStack(values) {
    const target = this._panel("operand-stack");
    if (!target) return;
    target.replaceChildren();
    const list = this._element("div", "stack-list");
    [...(values ?? [])].reverse().forEach((value) => {
      const pill = this._element("div", "value-pill");
      pill.append(this._element("span", "value-type", value.type));
      pill.append(this._element("span", "", value.repr));
      list.append(pill);
    });
    target.append(list);
  }

  _renderHeap(heap) {
    const target = this._panel("heap");
    if (!target) return;
    target.replaceChildren();
    for (const [id, object] of Object.entries(heap ?? {})) {
      const node = this._element("article", "heap-node");
      node.append(this._element("span", "heap-type", object.type));
      node.append(this._element("span", "ref-chip", `#${id}`));
      node.append(this._element("span", "heap-repr", object.repr));
      for (const ref of object.refs ?? []) {
        node.append(this._element("span", "ref-chip", `→ #${ref}`));
      }
      target.append(node);
    }
  }

  setFollow(follow) {
    this.follow = Boolean(follow);
  }

  /**
   * Keep the active line in view without moving the page.
   *
   * Uses bounding rects rather than offsetTop so it works no matter which
   * ancestor happens to be positioned.
   */
  _followActiveLine() {
    if (!this.follow || !this.codeRoot) return;
    const active = this.codeRoot.querySelector(".code-line.active");
    if (!active) return;
    const viewRect = this.codeRoot.getBoundingClientRect();
    const rect = active.getBoundingClientRect();
    if (rect.top >= viewRect.top && rect.bottom <= viewRect.bottom) return;
    const delta = rect.top - viewRect.top - (viewRect.height - rect.height) / 2;
    this.codeRoot.scrollTop += delta;
  }

  _renderStepObject(step) {
    if (!step) return;
    this.currentStep = step;
    this._renderCode(step);
    this._renderCallStack(step.call_stack);
    this._renderOperandStack(step.operand_stack);
    this._renderHeap(step.heap);
    const outputPanel = this._panel("output");
    if (outputPanel) {
      const previousScrollTop = outputPanel.scrollTop;
      const output = this._element("pre", "output-text", step.output ?? "");
      outputPanel.replaceChildren(output);
      outputPanel.scrollTop = previousScrollTop;
    }
    const previousError = this.root.querySelector(".trace-error");
    if (previousError) previousError.remove();
    if (step.error) {
      const banner = this._element("div", "error-banner trace-error", step.error);
      this.root.prepend(banner);
    }
    this._followActiveLine();
  }

  async _fetchAndRender(target, seq) {
    const activeSession = this.session;
    if (!activeSession || typeof activeSession.fetchStep !== "function") return null;
    const gen = this._fetchGen;
    this.fetching = true;
    this.queuedStepIndex = null;
    let reply = null;
    try {
      reply = await activeSession.fetchStep(target);
    } catch (error) {
      reply = { ok: false, step: null, error: error?.message || String(error) };
    } finally {
      if (gen === this._fetchGen) this.fetching = false;
    }
    if (gen !== this._fetchGen || this.session !== activeSession) return null;

    if (reply?.ok && reply.step) {
      if (Array.isArray(reply.prefetch)) {
        for (const prefetched of reply.prefetch) {
          if (prefetched && Number.isInteger(prefetched.step)) {
            this._cachePut(prefetched.step, prefetched);
          }
        }
      }
      this._cachePut(target, reply.step);
      if (seq === this.renderSeq) {
        this._renderStepObject(reply.step);
      }
    } else if (seq === this.renderSeq && !reply?.aborted && reply?.error) {
      const previousError = this.root.querySelector(".trace-error");
      if (previousError) previousError.remove();
      const banner = this._element("div", "error-banner trace-error", reply.error);
      this.root.prepend(banner);
    }

    if (this.queuedStepIndex !== null && this.queuedStepIndex !== target) {
      const nextTarget = this.queuedStepIndex;
      this.queuedStepIndex = null;
      return this._fetchAndRender(nextTarget, this.renderSeq);
    }
    return reply?.step ?? null;
  }

  render(stepIndex) {
    if (!this.totalSteps) return Promise.resolve(null);
    const target = Math.max(0, Math.min(stepIndex, this.totalSteps - 1));
    this.stepIndex = target;
    if (this.slider) this.slider.value = String(target);
    if (this.label) {
      this.label.textContent = `Step ${(target + 1).toLocaleString()} / ${this.totalSteps.toLocaleString()}`;
    }
    if (this.autoplayButton) {
      this.autoplayButton.disabled = target >= this.totalSteps - 1;
      if (this.autoplayButton.disabled && this._autoplayActive) {
        this.stopAutoplay();
      }
    }

    if (!this.session) {
      const step = this.trace[target];
      this._renderStepObject(step);
      return Promise.resolve(step);
    }

    const cached = this._cacheGet(target);
    if (cached) {
      this.renderSeq += 1;
      this.queuedStepIndex = null;
      this._renderStepObject(cached);
      return Promise.resolve(cached);
    }

    const seq = ++this.renderSeq;
    if (this.fetching) {
      this.queuedStepIndex = target;
      return Promise.resolve(null);
    }
    return this._fetchAndRender(target, seq);
  }

  bindControls() {
    this.root.querySelector('[data-step="first"]')?.addEventListener("click", () => void this.render(0));
    this.root.querySelector('[data-step="back"]')?.addEventListener("click", () => void this.render(this.stepIndex - 1));
    this.root.querySelector('[data-step="forward"]')?.addEventListener("click", () => void this.render(this.stepIndex + 1));
    this.root.querySelector('[data-step="last"]')?.addEventListener("click", () => void this.render(this.totalSteps - 1));
    this.slider?.addEventListener("input", () => void this.render(Number(this.slider.value)));
    this.slider?.addEventListener("change", () => {
      const target = Number(this.slider.value);
      if (target !== this.stepIndex) void this.render(target);
    });
    this.autoplayButton?.addEventListener("click", () => {
      if (!this._autoplayActive) this.startAutoplay();
      else this.stopAutoplay();
    });
    const handleSpeedChange = () => {
      this.syncSpeedLabel();
      if (this._autoplayActive && this.autoplayTimer !== null) {
        const elapsed = performance.now() - this._lastAutoplayStepAt;
        const remaining = Math.max(0, this._autoplayIntervalMs() - elapsed);
        clearTimeout(this.autoplayTimer);
        this.autoplayTimer = null;
        this.scheduleAutoplayStep(remaining);
      }
    };
    this.autoplaySpeed?.addEventListener("input", handleSpeedChange);
    this.autoplaySpeed?.addEventListener("change", handleSpeedChange);
    this.syncSpeedLabel();
    window.addEventListener("pageshow", () => this.syncSpeedLabel());
    this.bindPanelResizers();
    this.bindPanelReordering();
  }

  startAutoplay() {
    if (!this.autoplayButton) return;
    if (this.stepIndex >= this.totalSteps - 1) return;
    this._autoplayActive = true;
    this._lastAutoplayStepAt = performance.now();
    this.autoplayButton.textContent = "⏸";
    this.autoplayButton.setAttribute("aria-label", "Stop autoplay");
    this.autoplayButton.title = "Stop autoplay";
    this.autoplayButton.setAttribute("aria-pressed", "true");
    this.scheduleAutoplayStep();
  }

  scheduleAutoplayStep(delayOverride = null) {
    const interval = delayOverride === null ? this._autoplayIntervalMs() : Math.max(0, delayOverride);
    this.autoplayTimer = setTimeout(async () => {
      this.autoplayTimer = null;
      if (!this._autoplayActive) return;
      if (this.stepIndex >= this.totalSteps - 1) {
        this.stopAutoplay();
        return;
      }
      await this.render(this.stepIndex + 1);
      this._lastAutoplayStepAt = performance.now();
      if (this._autoplayActive && this.stepIndex < this.totalSteps - 1) {
        this.scheduleAutoplayStep();
      } else {
        this.stopAutoplay();
      }
    }, interval);
  }

  stopAutoplay() {
    this._autoplayActive = false;
    if (this.autoplayTimer !== null) clearTimeout(this.autoplayTimer);
    this.autoplayTimer = null;
    if (!this.autoplayButton) return;
    this.autoplayButton.textContent = "▶";
    this.autoplayButton.setAttribute("aria-label", "Autoplay");
    this.autoplayButton.title = "Autoplay";
    this.autoplayButton.setAttribute("aria-pressed", "false");
  }

  bindPanelResizers() {
    const container = this.root.querySelector(".state-panels");
    if (!container) return;
    const minHeight = PANEL_MIN_HEIGHT;
    const resizers = [...container.querySelectorAll(":scope > .panel-resizer")];

    const syncResizerAvailability = () => {
      resizers.forEach((handle) => {
        const upper = handle.previousElementSibling;
        const lower = handle.nextElementSibling;
        const available = Boolean(upper?.open && lower?.open);
        handle.classList.toggle("disabled", !available);
        handle.setAttribute("aria-disabled", String(!available));
      });
    };

    const openPanels = () => [...container.querySelectorAll(":scope > .panel[open]")];

    // Clear any legacy pixel inline heights and adjust unitless flex weights
    // (`--panel-weight`) so collapsing panels, shrinking the Execution pane, or
    // resizing the window always reclaims 100% of vertical space with zero dead zone.
    const snapshotAndAdjust = (upper, lower, targetUpperPx, pairPx, snapshotHeights) => {
      const clampedUpper = Math.max(minHeight, Math.min(pairPx - minHeight, targetUpperPx));
      const clampedLower = pairPx - clampedUpper;
      const openList = openPanels();
      const totalOpenPx = snapshotHeights.total || pairPx || 1;
      const scale = openList.length || 1;
      openList.forEach((panel) => {
        panel.style.height = "";
        let px = snapshotHeights.byPanel.get(panel) ?? (totalOpenPx / scale);
        if (panel === upper) px = clampedUpper;
        else if (panel === lower) px = clampedLower;
        const weight = Math.max(0.05, (px / totalOpenPx) * scale);
        panel.style.setProperty("--panel-weight", weight.toFixed(4));
      });
      return clampedUpper;
    };

    const captureOpenHeights = () => {
      const byPanel = new Map();
      let total = 0;
      for (const panel of openPanels()) {
        const h = panel.getBoundingClientRect().height;
        byPanel.set(panel, h);
        total += h;
      }
      return { byPanel, total };
    };

    container.querySelectorAll(":scope > .panel").forEach((panel) => {
      panel.style.height = "";
      panel.addEventListener("toggle", () => {
        panel.style.height = "";
        syncResizerAvailability();
      });
    });

    resizers.forEach((handle) => {
      handle.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || handle.getAttribute("aria-disabled") === "true") return;
        event.preventDefault();
        const upper = handle.previousElementSibling;
        const lower = handle.nextElementSibling;
        const snapshot = captureOpenHeights();
        const startY = event.clientY;
        const upperStart = snapshot.byPanel.get(upper) ?? upper.getBoundingClientRect().height;
        const lowerStart = snapshot.byPanel.get(lower) ?? lower.getBoundingClientRect().height;
        const pair = upperStart + lowerStart;
        if (pair <= minHeight * 2) return;
        handle.setPointerCapture(event.pointerId);
        const move = (moveEvent) => {
          const applied = snapshotAndAdjust(
            upper,
            lower,
            upperStart + moveEvent.clientY - startY,
            pair,
            snapshot,
          );
          handle.setAttribute("aria-valuemin", String(minHeight));
          handle.setAttribute("aria-valuemax", String(Math.round(pair - minHeight)));
          handle.setAttribute("aria-valuenow", String(Math.round(applied)));
        };
        const stop = () => {
          handle.removeEventListener("pointermove", move);
          handle.removeEventListener("pointerup", stop);
          handle.removeEventListener("pointercancel", stop);
        };
        handle.addEventListener("pointermove", move);
        handle.addEventListener("pointerup", stop);
        handle.addEventListener("pointercancel", stop);
      });

      handle.addEventListener("keydown", (event) => {
        if (handle.getAttribute("aria-disabled") === "true") return;
        const delta = event.key === "ArrowDown" ? 16 : event.key === "ArrowUp" ? -16 : 0;
        if (!delta) return;
        event.preventDefault();
        event.stopPropagation();
        const upper = handle.previousElementSibling;
        const lower = handle.nextElementSibling;
        const snapshot = captureOpenHeights();
        const upperStart = snapshot.byPanel.get(upper) ?? upper.getBoundingClientRect().height;
        const lowerStart = snapshot.byPanel.get(lower) ?? lower.getBoundingClientRect().height;
        const pair = upperStart + lowerStart;
        if (pair <= minHeight * 2) return;
        const applied = snapshotAndAdjust(upper, lower, upperStart + delta, pair, snapshot);
        handle.setAttribute("aria-valuemin", String(minHeight));
        handle.setAttribute("aria-valuemax", String(Math.round(pair - minHeight)));
        handle.setAttribute("aria-valuenow", String(Math.round(applied)));
      });
    });
    syncResizerAvailability();
  }

  bindPanelReordering() {
    const container = this.root.querySelector(".state-panels");
    if (!container) return;
    const panels = () => [...container.querySelectorAll(":scope > .panel")];
    const resizers = [...container.querySelectorAll(":scope > .panel-resizer")];
    let activeDrag = null;
    let suppressToggle = false;

    const updateResizerLabels = () => {
      resizers.forEach((handle) => {
        const upper = handle.previousElementSibling.querySelector("summary").textContent;
        const lower = handle.nextElementSibling.querySelector("summary").textContent;
        handle.setAttribute("aria-label", `Resize ${upper} and ${lower} panels`);
        const available = handle.previousElementSibling.open && handle.nextElementSibling.open;
        handle.classList.toggle("disabled", !available);
        handle.setAttribute("aria-disabled", String(!available));
      });
    };

    const placePanels = (orderedPanels) => {
      const children = orderedPanels.flatMap((panel, index) => (
        index < resizers.length ? [panel, resizers[index]] : [panel]
      ));
      container.append(...children);
      updateResizerLabels();
    };

    const reorderAt = (panel, clientX, clientY) => {
      const target = document.elementFromPoint(clientX, clientY)?.closest(".panel");
      if (!target || target === panel || target.parentElement !== container) return;

      const currentPanels = panels();
      const orderedPanels = currentPanels.filter((item) => item !== panel);
      const targetIndex = orderedPanels.indexOf(target);
      const targetBounds = target.getBoundingClientRect();
      const insertAfter = clientY >= targetBounds.top + targetBounds.height / 2;
      orderedPanels.splice(targetIndex + Number(insertAfter), 0, panel);
      if (currentPanels.some((item, index) => item !== orderedPanels[index])) {
        const previousTops = new Map(
          currentPanels.map((item) => [item, item.getBoundingClientRect().top]),
        );
        placePanels(orderedPanels);
        if (!window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
          panels().forEach((item) => {
            if (item === panel) return;
            const offset = previousTops.get(item) - item.getBoundingClientRect().top;
            if (Math.abs(offset) < 1) return;
            item.animate(
              [{ transform: `translateY(${offset}px)` }, { transform: "translateY(0)" }],
              { duration: 180, easing: "cubic-bezier(.2, .75, .3, 1)" },
            );
          });
        }
      }
    };

    const stopDragging = (event) => {
      if (!activeDrag || event.pointerId !== activeDrag.pointerId) return;
      activeDrag.panel.classList.remove("drag-placeholder");
      activeDrag.preview?.remove();
      container.classList.remove("reordering");
      if (activeDrag.moved) {
        event.preventDefault();
        setTimeout(() => { suppressToggle = false; }, 0);
      }
      activeDrag = null;
    };

    window.addEventListener("pointermove", (event) => {
      if (!activeDrag || event.pointerId !== activeDrag.pointerId) return;
      if (!activeDrag.moved
        && Math.hypot(event.clientX - activeDrag.startX, event.clientY - activeDrag.startY) < 6) return;
      activeDrag.moved = true;
      suppressToggle = true;
      event.preventDefault();
      container.classList.add("reordering");
      if (!activeDrag.preview) {
        const bounds = activeDrag.panel.getBoundingClientRect();
        const preview = activeDrag.panel.cloneNode(true);
        preview.removeAttribute("id");
        preview.querySelectorAll("[id]").forEach((element) => element.removeAttribute("id"));
        preview.setAttribute("aria-hidden", "true");
        preview.inert = true;
        preview.classList.add("drag-preview");
        Object.assign(preview.style, {
          left: `${bounds.left}px`,
          top: `${bounds.top}px`,
          width: `${bounds.width}px`,
          height: `${bounds.height}px`,
          margin: "0",
        });
        document.body.append(preview);
        activeDrag.preview = preview;
        activeDrag.panel.classList.add("drag-placeholder");
      }
      activeDrag.preview.style.left = `${event.clientX - activeDrag.grabOffsetX}px`;
      activeDrag.preview.style.top = `${event.clientY - activeDrag.grabOffsetY}px`;
      reorderAt(activeDrag.panel, event.clientX, event.clientY);
    });
    window.addEventListener("pointerup", stopDragging);
    window.addEventListener("pointercancel", stopDragging);

    container.querySelectorAll(":scope > .panel > summary").forEach((summary) => {
      const panel = summary.parentElement;
      summary.setAttribute("aria-keyshortcuts", "Alt+ArrowUp Alt+ArrowDown");

      summary.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || activeDrag) return;
        const bounds = panel.getBoundingClientRect();
        activeDrag = {
          panel,
          pointerId: event.pointerId,
          startX: event.clientX,
          startY: event.clientY,
          grabOffsetX: event.clientX - bounds.left,
          grabOffsetY: event.clientY - bounds.top,
          moved: false,
        };
      });

      summary.addEventListener("keydown", (event) => {
        if (!event.altKey || !["ArrowUp", "ArrowDown"].includes(event.key)) return;
        const orderedPanels = panels();
        const index = orderedPanels.indexOf(panel);
        const destination = Math.max(
          0,
          Math.min(orderedPanels.length - 1, index + (event.key === "ArrowUp" ? -1 : 1)),
        );
        if (destination === index) return;
        event.preventDefault();
        orderedPanels.splice(index, 1);
        orderedPanels.splice(destination, 0, panel);
        placePanels(orderedPanels);
        summary.focus({ preventScroll: true });
      });
    });

    container.addEventListener("click", (event) => {
      if (!suppressToggle) return;
      event.preventDefault();
      event.stopPropagation();
      suppressToggle = false;
    }, true);
  }
}
