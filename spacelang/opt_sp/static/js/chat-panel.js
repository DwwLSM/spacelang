/**
 * The SpaceLang assistant panel.
 *
 * One transcript per page, kept in `localStorage` so a reload does not lose the
 * conversation, and one request in flight at a time. The server owns the system
 * prompt: this module only sends the page name, sanitized transcript, and
 * optional active page context.
 *
 * Streams replies over SSE (`POST api/chat-stream`) with automatic fallback to
 * `POST api/chat` on 404/405, supports mid-stream cancellation via Stop, and
 * renders Markdown strictly through safe DOM APIs (zero innerHTML).
 */

import { writeHandout } from "./handout.js";
import { describeError } from "./llm-bridge.js";
import { llmHeaders } from "./llm-settings.js";
import { pageHref } from "./runtime-env.js";

const HISTORY_LIMIT = 40;
const SEND_HISTORY = 12;

const FENCE = /```([^\n]*)\n?([\s\S]*?)```/g;
const INLINE = /(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[^\]\n]+\]\([^)\s]+\))/g;
const SAFE_HREF = /^(?:(?:\.\/|\/)(?:docs|editor|studio|visualizer|visualize|tutorial)(?:\.html)?(?:[?#][^\s)]*)?|https?:\/\/[^\s)]+)$/i;

function appendInline(target, text) {
  if (!text) return;
  let cursor = 0;
  for (const match of text.matchAll(INLINE)) {
    if (match.index > cursor) {
      target.append(document.createTextNode(text.slice(cursor, match.index)));
    }
    const token = match[0];
    if (token.startsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      target.append(code);
    } else if (token.startsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      target.append(strong);
    } else if (token.startsWith("[")) {
      const sep = token.indexOf("](");
      const label = token.slice(1, sep);
      const href = token.slice(sep + 2, -1);
      if (SAFE_HREF.test(href)) {
        const link = document.createElement("a");
        link.href = href;
        link.textContent = label;
        if (/^https?:\/\//i.test(href)) {
          link.target = "_blank";
          link.rel = "noopener noreferrer";
        }
        target.append(link);
      } else {
        target.append(document.createTextNode(token));
      }
    }
    cursor = match.index + token.length;
  }
  if (cursor < text.length) target.append(document.createTextNode(text.slice(cursor)));
}

function appendProseBlock(target, text) {
  if (!text || !text.trim()) return;
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  let index = 0;

  while (index < lines.length) {
    const raw = lines[index];
    const trimmed = raw.trim();
    if (!trimmed) {
      index += 1;
      continue;
    }

    // Blockquotes (including compiler verdict cards).
    if (trimmed.startsWith(">")) {
      const quoteLines = [];
      while (index < lines.length && lines[index].trim().startsWith(">")) {
        quoteLines.push(lines[index].trim().replace(/^>\s?/, ""));
        index += 1;
      }
      const joined = quoteLines.join("\n");
      const quote = document.createElement("blockquote");
      quote.className = "chat-quote";
      if (/Checked by the compiler:/i.test(joined)) {
        quote.classList.add(/not equivalent/i.test(joined) ? "chat-quote--warn" : "chat-quote--ok");
      } else if (/(?:Compiler note:|Assembly check failed:)/i.test(joined)) {
        quote.classList.add("chat-quote--warn");
      }
      appendInline(quote, joined);
      target.append(quote);
      continue;
    }

    // Headings (## / ###).
    const headingMatch = trimmed.match(/^#{2,4}\s+(.+)$/);
    if (headingMatch) {
      const heading = document.createElement("h3");
      heading.className = "chat-heading";
      appendInline(heading, headingMatch[1]);
      target.append(heading);
      index += 1;
      continue;
    }

    // Unordered list.
    if (/^[-*]\s+/.test(trimmed)) {
      const ul = document.createElement("ul");
      ul.className = "chat-list";
      while (index < lines.length && /^[-*]\s+/.test(lines[index].trim())) {
        const li = document.createElement("li");
        appendInline(li, lines[index].trim().replace(/^[-*]\s+/, ""));
        ul.append(li);
        index += 1;
      }
      target.append(ul);
      continue;
    }

    // Ordered list.
    if (/^\d+\.\s+/.test(trimmed)) {
      const ol = document.createElement("ol");
      ol.className = "chat-list";
      while (index < lines.length && /^\d+\.\s+/.test(lines[index].trim())) {
        const li = document.createElement("li");
        appendInline(li, lines[index].trim().replace(/^\d+\.\s+/, ""));
        ol.append(li);
        index += 1;
      }
      target.append(ol);
      continue;
    }

    // Regular paragraph until blank line or block boundary.
    const paraLines = [];
    while (index < lines.length) {
      const cur = lines[index].trim();
      if (
        !cur ||
        cur.startsWith(">") ||
        /^#{2,4}\s+/.test(cur) ||
        /^[-*]\s+/.test(cur) ||
        /^\d+\.\s+/.test(cur)
      ) {
        break;
      }
      paraLines.push(lines[index]);
      index += 1;
    }
    const p = document.createElement("p");
    p.className = "chat-para";
    appendInline(p, paraLines.join("\n"));
    target.append(p);
  }
}

function renderRich(target, text, { onApplyCode = null } = {}) {
  target.replaceChildren();
  let cursor = 0;
  for (const match of text.matchAll(FENCE)) {
    appendProseBlock(target, text.slice(cursor, match.index));
    const info = (match[1] || "").trim().toLowerCase();
    const body = match[2].replace(/\n$/, "");
    // Only explicit ```sp blocks are rendered as visible whitespace glyphs.
    const encoded = info === "sp";
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    if (encoded) {
      pre.className = "chat-whitespace";
      code.textContent = body.replace(/ /g, "\u00b7");
      pre.append(code);
      target.append(pre);
      const note = document.createElement("p");
      note.className = "chat-note";
      note.textContent = "Encoded .sp \u00b7 each space drawn as \u00b7, line breaks kept.";
      target.append(note);
    } else {
      if (info) pre.dataset.language = info;
      code.textContent = body;
      pre.append(code);
      if (body.trim()) {
        const wrap = document.createElement("div");
        wrap.className = "chat-code-block";
        const bar = document.createElement("div");
        bar.className = "chat-code-toolbar";
        const lang = document.createElement("span");
        lang.className = "chat-code-lang";
        lang.textContent = info || "code";
        bar.append(lang);

        const actions = document.createElement("span");
        actions.className = "chat-code-actions";
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.textContent = "Copy";
        copyBtn.addEventListener("click", async () => {
          try {
            await navigator.clipboard.writeText(body);
            copyBtn.textContent = "Copied";
          } catch {
            copyBtn.textContent = "Failed";
          }
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1200);
        });
        actions.append(copyBtn);

        if (info === "spasm" || info === "asm" || info === "python" || info === "py") {
          const mode = info === "python" || info === "py" ? "python" : "asm";
          const applyBtn = document.createElement("button");
          applyBtn.type = "button";
          if (typeof onApplyCode === "function") {
            applyBtn.textContent = "Apply";
            applyBtn.addEventListener("click", () => {
              onApplyCode(mode, body);
              applyBtn.textContent = "Applied";
              setTimeout(() => { applyBtn.textContent = "Apply"; }, 1200);
            });
          } else {
            applyBtn.textContent = "Open in Editor";
            applyBtn.addEventListener("click", () => {
              writeHandout(mode, body, "editor");
              location.href = pageHref("editor");
            });
          }
          actions.append(applyBtn);
        }

        bar.append(actions);
        wrap.append(bar, pre);
        target.append(wrap);
      } else {
        target.append(pre);
      }
    }
    cursor = match.index + match[0].length;
  }
  appendProseBlock(target, text.slice(cursor));
}

const EMPTY_HINTS = {
  home: "Ask about SpaceLang, the pages, or where to start.",
  editor: "Ask about the listing, the operator codes, or why it fails.",
  studio: "Ask about the mirror, or whether it compiles to the same program.",
  visualize: "Ask what a step did, or why a value is on the stack.",
  docs: "Ask which section covers something, or to explain a term.",
  tutorial: "Ask about the step you are on, or what to try next.",
};

function storageKey(page) {
  return `opt-sp-chat:${page}`;
}

function loadHistory(page) {
  try {
    const raw = localStorage.getItem(storageKey(page));
    const parsed = raw ? JSON.parse(raw) : [];
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter(
        (message) =>
          message &&
          (message.role === "user" || message.role === "assistant") &&
          typeof message.content === "string" &&
          message.content.trim(),
      )
      .slice(-HISTORY_LIMIT);
  } catch {
    return [];
  }
}

function saveHistory(page, messages) {
  try {
    localStorage.setItem(storageKey(page), JSON.stringify(messages.slice(-HISTORY_LIMIT)));
  } catch {
    // Storage is a convenience; the transcript still lives in the DOM.
  }
}

function formatErrorPayload(status, payload) {
  if (payload && typeof payload === "object") {
    if (payload.error && payload.error !== "request_failed") {
      return describeError(payload);
    }
    if (payload.message) return payload.message;
    if (payload.error) return payload.error;
  }
  return `Request failed (${status}).`;
}

export function initChatPanel({
  root,
  page,
  drawer = false,
  getContext = null,
  onApplyCode = null,
}) {
  if (!root) return null;
  const log = root.querySelector('[data-role="log"]');
  const form = root.querySelector('[data-role="form"]');
  const input = root.querySelector('[data-role="input"]');
  const send = root.querySelector('[data-role="send"]');
  const stop = root.querySelector('[data-role="stop"]');
  const status = root.querySelector('[data-role="status"]');
  const clear = root.querySelector('[data-role="clear"]');
  const toggle = root.querySelector('[data-role="toggle"]');
  const contextWrap = root.querySelector('[data-role="context-wrap"]');
  const includeContext = root.querySelector('[data-role="include-context"]');
  const headerToggle = document.querySelector("#chat-toggle");

  let messages = loadHistory(page);
  let busy = false;
  let activeController = null;
  let generation = 0;

  if (typeof getContext === "function" && contextWrap) {
    contextWrap.hidden = false;
  }

  if (drawer) {
    root.dataset.drawer = "true";
    if (headerToggle) headerToggle.hidden = false;
  }

  function setStatus(text, kind = "") {
    if (!status) return;
    status.textContent = text;
    status.dataset.kind = kind;
  }

  function scrollToEnd() {
    if (log) log.scrollTop = log.scrollHeight;
  }

  function messageNode(message) {
    const node = document.createElement("div");
    node.className = `chat-message chat-message--${message.role}`;
    if (message.role === "error") {
      node.className = "chat-message chat-message--error";
      node.setAttribute("role", "alert");
      node.textContent = message.content;
      return node;
    }
    renderRich(node, message.content, { onApplyCode });
    return node;
  }

  function render() {
    if (!log) return;
    log.replaceChildren();
    if (messages.length === 0) {
      const empty = document.createElement("p");
      empty.className = "chat-empty";
      empty.textContent = EMPTY_HINTS[page] ?? EMPTY_HINTS.home;
      log.append(empty);
    }
    for (const message of messages) log.append(messageNode(message));
    scrollToEnd();
  }

  function setBusy(value) {
    busy = value;
    root.classList.toggle("is-busy", value);
    if (send) {
      send.disabled = value;
      send.hidden = value && Boolean(stop);
    }
    if (stop) stop.hidden = !value;
    if (input) input.disabled = value;
    if (value) setStatus("Asking\u2026");
  }

  function apiMessages() {
    return messages.filter(
      (message) =>
        message &&
        (message.role === "user" || message.role === "assistant") &&
        typeof message.content === "string" &&
        message.content.trim(),
    );
  }

  function persist() {
    saveHistory(page, apiMessages());
  }

  function append(message) {
    if (!message || !String(message.content || "").trim()) return;
    messages = [...messages, message].slice(-HISTORY_LIMIT);
    const node = messageNode(message);
    if (log?.querySelector(".chat-empty")) {
      log.replaceChildren(node);
    } else {
      log?.append(node);
    }
    scrollToEnd();
    persist();
  }

  function appendError(text) {
    // Render errors in the DOM without storing them in `messages` or
    // `localStorage`, so a transient failure never bricks subsequent turns.
    const node = messageNode({ role: "error", content: text });
    if (log?.querySelector(".chat-empty")) {
      log.replaceChildren(node);
    } else {
      log?.append(node);
    }
    scrollToEnd();
  }

  async function askLegacy(requestBody, signal, runGen) {
    const response = await fetch("api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...llmHeaders() },
      body: JSON.stringify(requestBody),
      signal,
    });
    const raw = await response.text();
    if (runGen !== generation) return;
    let payload;
    try {
      payload = JSON.parse(raw);
    } catch {
      throw new Error(
        response.status === 404 || response.status === 405
          ? "The running server does not serve this endpoint. Restart the OPT_SP server."
          : `The server answered ${response.status} with a page instead of JSON.`,
      );
    }
    if (!response.ok || payload.ok === false) {
      throw new Error(formatErrorPayload(response.status, payload));
    }
    if (runGen !== generation) return;
    append(payload.reply);
    setStatus(payload.truncated ? "The answer was cut off at the token limit." : "", payload.truncated ? "warn" : "");
  }

  async function ask(text) {
    if (busy) return;
    const runGen = generation;
    append({ role: "user", content: text });
    const controller = new AbortController();
    activeController = controller;
    setBusy(true);

    let streamNode = null;
    let streamedText = "";
    try {
      const requestBody = { page, messages: apiMessages().slice(-SEND_HISTORY) };
      if (typeof getContext === "function" && (!includeContext || includeContext.checked)) {
        const ctx = getContext();
        if (ctx && typeof ctx === "object" && Object.keys(ctx).length > 0) {
          requestBody.context = ctx;
        }
      }

      const response = await fetch("api/chat-stream", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...llmHeaders() },
        body: JSON.stringify(requestBody),
        signal: controller.signal,
      });

      // Check !response.ok BEFORE reading SSE: only 404/405 falls back to /api/chat.
      if (!response.ok) {
        if (response.status === 404 || response.status === 405) {
          await askLegacy(requestBody, controller.signal, runGen);
          return;
        }
        const raw = await response.text();
        let payload = null;
        try {
          payload = JSON.parse(raw);
        } catch {
          payload = null;
        }
        throw new Error(
          payload
            ? formatErrorPayload(response.status, payload)
            : `The server answered ${response.status} with a page instead of JSON.`,
        );
      }

      const contentType = (response.headers.get("Content-Type") || "").toLowerCase();
      if (!contentType.includes("text/event-stream") || !response.body) {
        const payload = await response.json();
        if (runGen !== generation) return;
        if (payload.ok === false) throw new Error(formatErrorPayload(response.status, payload));
        append(payload.reply);
        setStatus(payload.truncated ? "The answer was cut off at the token limit." : "", payload.truncated ? "warn" : "");
        return;
      }

      if (runGen !== generation) return;
      // Create a temporary streaming bubble; commit to `messages` only once we
      // have non-empty content or a final `done` frame.
      streamNode = document.createElement("div");
      streamNode.className = "chat-message chat-message--assistant";
      if (log?.querySelector(".chat-empty")) {
        log.replaceChildren(streamNode);
      } else {
        log?.append(streamNode);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let finalPayload = null;
      let streamDone = false;
      let streamError = null;

      const processBlock = (block) => {
        if (runGen !== generation) return;
        let eventName = "message";
        const dataLines = [];
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trimStart());
          }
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
          streamNode.textContent = streamedText;
          scrollToEnd();
        } else if (eventName === "done") {
          finalPayload = parsed;
          streamDone = true;
        } else if (eventName === "error") {
          streamError = new Error(formatErrorPayload(502, parsed));
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        if (runGen !== generation) {
          await reader.cancel();
          streamNode?.remove();
          return;
        }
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
      if (runGen !== generation) {
        streamNode?.remove();
        return;
      }
      if (buffer.trim()) processBlock(buffer);
      if (streamError) throw streamError;

      if (streamDone && finalPayload) {
        const finalText = finalPayload.reply?.content || streamedText;
        if (finalText.trim()) {
          renderRich(streamNode, finalText, { onApplyCode });
          messages = [...messages, { role: "assistant", content: finalText }].slice(-HISTORY_LIMIT);
          persist();
          scrollToEnd();
          if (finalPayload.truncated) {
            setStatus("The answer was cut off at the token limit.", "warn");
          } else {
            setStatus("");
          }
        } else {
          streamNode.remove();
          setStatus("");
        }
      } else if (streamedText.trim()) {
        renderRich(streamNode, streamedText, { onApplyCode });
        const warning = document.createElement("p");
        warning.className = "chat-note";
        warning.textContent = "Connection interrupted before the answer finished; this reply was not saved.";
        streamNode.append(warning);
        setStatus("The answer was interrupted and not saved.", "warn");
      } else {
        streamNode.remove();
        setStatus("");
      }
    } catch (error) {
      if (runGen !== generation) {
        streamNode?.remove();
        return;
      }
      if (error?.name === "AbortError") {
        if (streamNode && streamedText.trim()) {
          renderRich(streamNode, streamedText, { onApplyCode });
          messages = [...messages, { role: "assistant", content: streamedText }].slice(-HISTORY_LIMIT);
          persist();
        } else {
          streamNode?.remove();
        }
        setStatus("Stopped.");
      } else {
        if (streamNode && !streamedText.trim()) streamNode.remove();
        const errText = error.message || String(error);
        appendError(errText);
        setStatus("");
      }
    } finally {
      if (activeController === controller) {
        activeController = null;
        setBusy(false);
        if (input && !input.disabled) input.focus();
      }
    }
  }

  stop?.addEventListener("click", () => {
    activeController?.abort();
  });

  form?.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = input?.value.trim() ?? "";
    if (!text) return;
    input.value = "";
    void ask(text);
  });

  input?.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
    event.preventDefault();
    form?.requestSubmit();
  });

  clear?.addEventListener("click", () => {
    generation += 1;
    activeController?.abort();
    activeController = null;
    setBusy(false);
    messages = [];
    persist();
    render();
    setStatus("Cleared.");
    input?.focus();
  });

  function setOpen(open) {
    if (drawer) {
      root.classList.toggle("is-open", open);
      toggle?.setAttribute("aria-label", open ? "Close the assistant" : "Open the assistant");
      headerToggle?.setAttribute("aria-expanded", String(open));
      if (open) {
        input?.focus();
        scrollToEnd();
      }
    } else {
      root.classList.toggle("is-collapsed", !open);
    }
    if (toggle) {
      toggle.textContent = open ? "Hide" : "Show";
      toggle.setAttribute("aria-expanded", String(open));
    }
    try {
      localStorage.setItem(`opt-sp-chat-open:${page}`, open ? "1" : "0");
    } catch {
      // Ignore storage failures.
    }
  }

  const wasOpen = (() => {
    try {
      const stored = localStorage.getItem(`opt-sp-chat-open:${page}`);
      if (stored !== null) return stored === "1";
      return !drawer;
    } catch {
      return !drawer;
    }
  })();

  toggle?.addEventListener("click", () => {
    const open = drawer
      ? root.classList.contains("is-open")
      : !root.classList.contains("is-collapsed");
    setOpen(!open);
  });
  headerToggle?.addEventListener("click", () => {
    setOpen(!root.classList.contains("is-open"));
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && drawer && root.classList.contains("is-open")) setOpen(false);
  });

  render();
  setOpen(wasOpen);

  return { open: () => setOpen(true), close: () => setOpen(false), clear: () => clear?.click() };
}
