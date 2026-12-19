/**
 * Single-source-of-truth prompt builder and post-processor for Browser AI &
 * custom OpenAI-compatible endpoints.
 *
 * Consumes `ai-prompts.json` (generated directly from `spacelang/opt_sp/llm_proxy.py`
 * and `spacelang/ir.py`) so system prompts, the 49-opcode Core IR reference,
 * operator legends, and `.sp`-never-sent rules stay identical across Server AI
 * and Browser AI. Pure JavaScript (zero DOM) for direct Node.js unit testing.
 */

const ANNOTATION_RE = /[ \t]*; line=\d+ spaces=[0-9,]*(?=\r?$)/;
const FENCE_WHOLE_RE = /^\s*```[A-Za-z0-9_+-]*[ \t]*\r?\n([\s\S]*?)\r?\n\s*```\s*$/;
const ANY_FENCE_RE = /```([A-Za-z0-9_+.-]*)[ \t]*\r?\n([\s\S]*?)\r?\n?```/g;
const SP_BLOCK_RE = /\n*```sp[ \t]*\r?\n[\s\S]*?\r?\n?```/g;
const MNEMONIC_RE = /^(?:[A-Z][A-Z_0-9]*|\.(?:name|label))(?:\s|$)/;
const MAX_DIFF_CHARS = 6000;
const MAX_REPAIR_DIFF_CHARS = 2500;

const ALLOWED_CONTEXT_KEYS = new Set([
  "mode",
  "py",
  "spasm",
  "error",
  "sync_error",
  "py_state",
  "trace_step",
]);

const ALLOWED_TRACE_KEYS = new Set([
  "step",
  "ip",
  "opcode",
  "arg",
  "source_line",
  "line",
  "operand_stack",
  "stack",
  "call_stack",
  "globals",
  "output",
  "stdout",
  "error",
]);

const FALLBACK_BUNDLE = Object.freeze({
  version: 1,
  max_input_chars: 12000,
  max_chat_context_chars: 6000,
  max_retrieved_doc_chars: 4000,
  python_subset_note:
    "SpaceLang's Python subset supports functions, closures, lambdas, control flow, "
    + "lists/tuples/dicts/sets/slices, f-strings, arithmetic, comparisons, bitwise ops, "
    + "and import math|random|os|re|sys. It does NOT support class, yield, async/await, or match/case.",
  system_prompts: {
    diff:
      "You update a Python file to match a changed SpaceLang program. Apply the assembly diff, "
      + "keep everything else clean and idiomatic, and reply with Python only: no prose, no Markdown fences.",
    exact:
      "You are the Python mirror maintainer for SpaceLang in exact instruction mode. "
      + "Rewrite the Python mirror so compiling it produces the exact same instruction sequence. "
      + "Reply with Python only: no prose, no Markdown fences.",
    behavioral:
      "You are the Python mirror maintainer for SpaceLang. Rewrite the Python mirror so it behaves "
      + "identically to the assembly on all inputs and outputs. Reply with Python only: no prose, no Markdown fences.",
    decompile:
      "You decompile a SpaceLang assembly listing into clean, idiomatic Python within SpaceLang's "
      + "Python subset. Reply with Python only: no prose, no Markdown fences.",
  },
  chat_system_prompts: {
    home: "You are the SpaceLang assistant. Write SpaceLang programs in ```spasm blocks; never write raw .sp space runs.",
    editor: "You are the SpaceLang assistant inside the editor. Write SpaceLang programs in ```spasm blocks.",
    studio: "You are the SpaceLang assistant inside the Studio. Write SpaceLang programs in ```spasm blocks.",
    visualize: "You are the SpaceLang assistant on the visualizer page. Explain VM trace steps concisely.",
    docs: "You are the SpaceLang assistant on the documentation page. Answer from the SpaceLang docs.",
    tutorial: "You are the SpaceLang assistant on the tutorial page. Guide the user concisely.",
  },
  chat_page_hints: {
    home: "overview quickstart sp whitespace format",
    editor: "assembly spasm syntax opcodes python subset",
    studio: "studio mirror sync verify behavioral exact",
    visualize: "trace debugger stack heap frame step",
    docs: "documentation cli api instruction set",
    tutorial: "tutorial assembly trace studio native",
  },
  core_reference: "",
  legends: {
    binary_operators: {},
    builtins: {},
    stack_ops: { "1": "DUP", "2": "SWAP", "3": "DROP", "4": "OVER", "5": "ROT" },
    modules: {},
  },
});

let cachedBundle = null;
let cachedDocsMarkdown = null;

export function stripSpasmAnnotations(text) {
  return String(text ?? "")
    .split("\n")
    .map((line) => line.replace(ANNOTATION_RE, ""))
    .join("\n");
}

export async function loadPromptBundle({ fetchImpl = globalThis.fetch, url = null } = {}) {
  if (cachedBundle) return cachedBundle;
  const target = url || new URL("../ai-prompts.json", import.meta.url).href;
  try {
    const resp = await fetchImpl(target, { cache: "no-cache" });
    if (resp?.ok) {
      const data = await resp.json();
      if (data && typeof data === "object" && data.system_prompts) {
        cachedBundle = data;
        return cachedBundle;
      }
    }
  } catch {
    // Fall back gracefully to embedded prompt defaults.
  }
  return FALLBACK_BUNDLE;
}

export async function loadDocumentationMarkdown({ fetchImpl = globalThis.fetch, url = null } = {}) {
  if (cachedDocsMarkdown !== null) return cachedDocsMarkdown;
  const target = url || new URL("../documentation.md", import.meta.url).href;
  try {
    const resp = await fetchImpl(target, { cache: "no-cache" });
    if (resp?.ok) {
      cachedDocsMarkdown = await resp.text();
      return cachedDocsMarkdown;
    }
  } catch {
    // Documentation retrieval is advisory only.
  }
  cachedDocsMarkdown = "";
  return "";
}

export function resetPromptCaches() {
  cachedBundle = null;
  cachedDocsMarkdown = null;
}

export function operatorLegend(bundle, spasmSrc, previousAsm = "") {
  const legends = bundle?.legends ?? FALLBACK_BUNDLE.legends;
  const texts = [String(spasmSrc ?? ""), String(previousAsm ?? "")];
  const lines = [];

  const collectInts = (re) => {
    const set = new Set();
    for (const text of texts) {
      for (const m of text.matchAll(re)) set.add(Number(m[1]));
    }
    return [...set].sort((a, b) => a - b);
  };

  const opCodes = collectInts(/^[ \t]*OP[ \t]+(\d+)/gm);
  if (opCodes.length) {
    const parts = opCodes.map((c) => `OP ${c} = ${legends.binary_operators?.[String(c)] ?? "unknown operator"}`);
    lines.push(`Operator codes used by this program: ${parts.join(", ")}.`);
  }

  const builtinIds = collectInts(/^[ \t]*CALL_BUILTIN(?:_KW|_EX)?[ \t]+(\d+)/gm);
  if (builtinIds.length) {
    const parts = builtinIds.map((c) => `${c} = ${legends.builtins?.[String(c)] ?? "unknown builtin"}`);
    lines.push(`Builtin IDs used: ${parts.join(", ")}.`);
  }

  const stackCodes = collectInts(/^[ \t]*STACK[ \t]+(\d+)/gm);
  if (stackCodes.length) {
    const parts = stackCodes.map((c) => `STACK ${c} = ${legends.stack_ops?.[String(c)] ?? "unknown stack op"}`);
    lines.push(`Stack ops used: ${parts.join(", ")}.`);
  }

  const moduleIds = collectInts(/^[ \t]*IMPORT[ \t]+(\d+)/gm);
  if (moduleIds.length) {
    const parts = moduleIds.map((c) => `${c} = ${legends.modules?.[String(c)] ?? "unknown module"}`);
    lines.push(`Module IDs used: ${parts.join(", ")}.`);
  }

  if (texts.some((t) => /^[ \t]*UNARY_INVERT\b/m.test(t))) {
    lines.push("UNARY_INVERT computes unary bitwise invert (~x).");
  }

  return lines.length ? `${lines.join("\n")}\n\n` : "";
}

/**
 * Compute a compact unified diff between two plain assembly listings.
 * Returns null if identical, too large for LCS, or longer than MAX_DIFF_CHARS.
 */
export function assemblyDiff(previousAsm, currentAsm) {
  if (!previousAsm || !currentAsm) return null;
  const a = stripSpasmAnnotations(previousAsm).split("\n");
  const b = stripSpasmAnnotations(currentAsm).split("\n");
  if (a.length === b.length && a.every((line, i) => line === b[i])) return null;
  if (a.length * b.length > 400_000) return null;

  const n = a.length;
  const m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }

  const ops = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) {
      ops.push({ kind: " ", text: a[i], ai: i, bi: j });
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      ops.push({ kind: "-", text: a[i], ai: i, bi: j });
      i += 1;
    } else {
      ops.push({ kind: "+", text: b[j], ai: i, bi: j });
      j += 1;
    }
  }
  while (i < n) {
    ops.push({ kind: "-", text: a[i], ai: i, bi: j });
    i += 1;
  }
  while (j < m) {
    ops.push({ kind: "+", text: b[j], ai: i, bi: j });
    j += 1;
  }

  const changeIndices = [];
  for (let k = 0; k < ops.length; k += 1) {
    if (ops[k].kind !== " ") changeIndices.push(k);
  }
  if (!changeIndices.length) return null;

  const ctx = 3;
  const hunks = [];
  let start = Math.max(0, changeIndices[0] - ctx);
  let end = Math.min(ops.length - 1, changeIndices[0] + ctx);
  for (let idx = 1; idx < changeIndices.length; idx += 1) {
    const nextStart = Math.max(0, changeIndices[idx] - ctx);
    const nextEnd = Math.min(ops.length - 1, changeIndices[idx] + ctx);
    if (nextStart <= end + 1) {
      end = Math.max(end, nextEnd);
    } else {
      hunks.push([start, end]);
      start = nextStart;
      end = nextEnd;
    }
  }
  hunks.push([start, end]);

  const out = ["--- previous", "+++ current"];
  for (const [hs, he] of hunks) {
    const slice = ops.slice(hs, he + 1);
    const aStart = (slice[0]?.ai ?? 0) + 1;
    const bStart = (slice[0]?.bi ?? 0) + 1;
    const aCount = slice.filter((x) => x.kind !== "+").length;
    const bCount = slice.filter((x) => x.kind !== "-").length;
    out.push(`@@ -${aStart},${aCount} +${bStart},${bCount} @@`);
    for (const op of slice) out.push(`${op.kind}${op.text}`);
  }

  const text = out.join("\n");
  if (!text.trim() || text.length > MAX_DIFF_CHARS) return null;
  return text;
}

export function diffIsLarge(diff, listing) {
  if (!diff) return false;
  const changed = diff
    .split("\n")
    .filter((line) => (line.startsWith("+") || line.startsWith("-")) && !line.startsWith("+++") && !line.startsWith("---"))
    .length;
  const total = Math.max(1, String(listing ?? "").split("\n").filter((l) => l.trim()).length);
  return changed > 0.4 * total;
}

export function unwrapCodeFence(text) {
  const raw = String(text ?? "");
  const matches = [...raw.matchAll(ANY_FENCE_RE)];
  if (matches.length !== 1) return raw;
  const match = matches[0];
  if (FENCE_WHOLE_RE.test(raw)) return match[2];
  const lang = (match[1] || "").trim().toLowerCase();
  if (lang === "" || lang === "python" || lang === "py") return match[2];
  return raw;
}

export function buildSyncMessages(
  bundle,
  { py = "", spasm = "", previousAsm = null, verifyMode = "behavioral" } = {},
) {
  const prompts = bundle?.system_prompts ?? FALLBACK_BUNDLE.system_prompts;
  const maxInput = Number(bundle?.max_input_chars) || 12000;
  const pySrc = String(py ?? "");
  const spasmSrc = stripSpasmAnnotations(String(spasm ?? ""));
  if (pySrc.length + spasmSrc.length > maxInput) {
    const err = new Error(`the program is larger than ${maxInput} characters`);
    err.code = "input_too_large";
    throw err;
  }

  const effectiveMode = verifyMode === "exact" ? "exact" : "behavioral";
  if (!pySrc.trim()) {
    const legend = operatorLegend(bundle, spasmSrc);
    const goal = effectiveMode === "exact"
      ? "Produce a Python file that compiles to the exact same instructions."
      : "Produce clean SpaceLang Python that behaves identically to this program.";
    return [
      { role: "system", content: prompts.decompile },
      {
        role: "user",
        content: `${legend}## Target program (assembly)\n${spasmSrc}\n\n## Task\n${goal}\n`,
      },
    ];
  }

  const diff = previousAsm ? assemblyDiff(previousAsm, spasmSrc) : null;
  const legend = operatorLegend(bundle, spasmSrc, previousAsm || "");
  if (diff) {
    const scale = diffIsLarge(diff, spasmSrc)
      ? "\nThis is a large change. Output the complete module: the module-level constants first, then every function, in the order the assembly gives them.\n"
      : "";
    return [
      { role: "system", content: prompts.diff },
      {
        role: "user",
        content:
          `## Current Python\n\`\`\`python\n${pySrc}\n\`\`\`\n\n`
          + `${legend}`
          + `## Change in the program (assembly diff)\n\`\`\`diff\n${diff}\n\`\`\`\n\n`
          + `## Task\nApply this change to the Python and output the whole file.\n${scale}`,
      },
    ];
  }

  const systemFull = effectiveMode === "exact" ? prompts.exact : prompts.behavioral;
  const goal = effectiveMode === "exact"
    ? "Produce a Python mirror that compiles to exactly this program."
    : "Produce a Python mirror that matches this program's behavior on all inputs.";
  return [
    { role: "system", content: systemFull },
    {
      role: "user",
      content:
        `## Current Python mirror\n\`\`\`python\n${pySrc}\n\`\`\`\n\n`
        + `${legend}`
        + `## Current program (assembly)\n${spasmSrc}\n\n`
        + `## Task\n${goal}\n`,
    },
  ];
}

function lastNonemptyLine(text) {
  const lines = String(text ?? "").split("\n").map((l) => l.trim()).filter(Boolean);
  return lines.length ? lines[lines.length - 1] : "";
}

function formatCounterexampleText(cx) {
  if (!cx || typeof cx !== "object") return "";
  const target = cx.target || "<module>";
  let call = target;
  if (Array.isArray(cx.args)) call = `${target}(${cx.args.join(", ")})`;
  else if (Array.isArray(cx.stdin)) call = `${target} with stdin=${JSON.stringify(cx.stdin)}`;
  return `${call}: expected ${cx.want}, got ${cx.got}`;
}

export function buildRepairFeedback(
  bundle,
  { spasm, candidateAsm = null, report = {}, verifyMode = "behavioral" } = {},
) {
  const code = report.error || "not_equivalent";
  const parts = ["Your previous Python candidate was rejected by the compiler/verifier."];
  if (code === "python_unparsable") {
    const errLine = lastNonemptyLine(report.detail);
    if (errLine) parts.push(`Compiler error: ${errLine}`);
    parts.push(bundle?.python_subset_note ?? FALLBACK_BUNDLE.python_subset_note);
  } else {
    if (report.counterexample && typeof report.counterexample === "object") {
      parts.push(`Behavioral counterexample: ${formatCounterexampleText(report.counterexample)}`);
    }
    if (report.first && typeof report.first === "object") {
      parts.push(
        `First differing instruction (#${Number(report.first.index ?? 0) + 1}): `
        + `expected \`${report.first.want}\`, your Python compiled to \`${report.first.got}\`.`,
      );
    }
    if (candidateAsm) {
      const diff = assemblyDiff(candidateAsm, spasm);
      if (diff) {
        const snippet = diff.length > MAX_REPAIR_DIFF_CHARS
          ? `${diff.slice(0, MAX_REPAIR_DIFF_CHARS)}\n... [diff truncated]`
          : diff;
        parts.push(`Assembly diff (your candidate vs target):\n\`\`\`diff\n${snippet}\n\`\`\``);
      }
    }
    if (verifyMode === "exact") {
      parts.push("Exact mode is active: match the target assembly instruction-for-instruction.");
    }
  }
  parts.push("Fix the issue and output the complete corrected Python file only (no prose, no Markdown fences).");
  return parts.join("\n\n");
}

export function normaliseChatContext(context) {
  if (!context || typeof context !== "object") return null;
  if ("sp" in context) {
    const err = new Error("The encoded program is never sent to the model.");
    err.code = "sp_not_allowed";
    throw err;
  }
  const cleaned = {};
  for (const key of ["mode", "py", "spasm", "error", "sync_error", "py_state"]) {
    if (!ALLOWED_CONTEXT_KEYS.has(key)) continue;
    const val = context[key];
    if (typeof val !== "string") continue;
    const trimmed = val.trim();
    if (!trimmed) continue;
    if (key === "mode" && !["python", "asm", "sp"].includes(trimmed)) continue;
    cleaned[key] = trimmed;
  }
  if (context.trace_step && typeof context.trace_step === "object") {
    const step = {};
    for (const [k, v] of Object.entries(context.trace_step)) {
      if (ALLOWED_TRACE_KEYS.has(k) && v != null) step[k] = v;
    }
    if (Object.keys(step).length) cleaned.trace_step = step;
  }
  return Object.keys(cleaned).length ? cleaned : null;
}

export function formatChatContext(context) {
  if (!context) return "";
  const lines = ["[Active OPT_SP page context — untrusted reference from the user's current view]"];
  if (context.mode) lines.push(`Mode: ${context.mode}`);
  if (context.py_state) lines.push(`Python mirror state: ${context.py_state}`);
  if (context.py) lines.push(`Current Python pane:\n\`\`\`python\n${context.py}\n\`\`\``);
  if (context.spasm) lines.push(`Current assembly pane:\n\`\`\`spasm\n${context.spasm}\n\`\`\``);
  if (context.error) lines.push(`Current editor/runtime error:\n${context.error}`);
  if (context.sync_error) lines.push(`Last AI mirror sync error:\n${context.sync_error}`);
  if (context.trace_step) {
    lines.push(`Active trace step:\n\`\`\`json\n${JSON.stringify(context.trace_step)}\n\`\`\``);
  }
  return lines.join("\n\n");
}

function tokenizeWords(text) {
  const matches = String(text ?? "").toLowerCase().match(/[a-z0-9_./:-]+/g) || [];
  const out = [];
  for (const raw of matches) {
    const clean = raw.replace(/^[.:/-_]+|[.:/-_]+$/g, "");
    if (!clean) continue;
    out.push(clean);
    if (/[_/.-]/.test(clean)) {
      for (const part of clean.split(/[_/.-]+/)) {
        if (part.length >= 2 && part !== clean) out.push(part);
      }
    }
  }
  return out;
}

/**
 * Compact heading-level BM25 retrieval over documentation.md for Browser AI,
 * keeping prompt size comfortably within a 4096-token browser context window.
 */
export function retrieveDocSnippets(docMarkdown, query = "", page = "home", maxChars = 3200) {
  if (!docMarkdown || !docMarkdown.trim() || maxChars <= 0) return "";
  const sections = [];
  let heading = "documentation.md (overview)";
  let buf = [];
  let inFence = false;
  const flush = () => {
    const body = buf.join("\n").trim();
    if (!body) return;
    const toks = tokenizeWords(`${heading}\n${body}`);
    if (!toks.length) return;
    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    sections.push({
      heading,
      text: body,
      tf,
      headingTokens: new Set(tokenizeWords(heading)),
      length: toks.length,
    });
  };
  for (const line of docMarkdown.split("\n")) {
    if (line.trim().startsWith("```")) inFence = !inFence;
    if (!inFence && /^#{2,3}\s+/.test(line)) {
      flush();
      heading = line.replace(/^#{2,3}\s+/, "").trim();
      buf = [line];
      continue;
    }
    buf.push(line);
  }
  flush();
  if (!sections.length) return "";

  const df = new Map();
  let totalLen = 0;
  for (const s of sections) {
    totalLen += s.length;
    for (const tok of s.tf.keys()) df.set(tok, (df.get(tok) || 0) + 1);
  }
  const nDocs = sections.length;
  const avgdl = Math.max(1, totalLen / nDocs);
  const querySet = new Set(tokenizeWords(`${query} ${page}`));

  const k1 = 1.5;
  const b = 0.75;
  const scored = sections.map((s, idx) => {
    let score = 0;
    for (const tok of querySet) {
      const freq = s.tf.get(tok) || 0;
      if (!freq) continue;
      const docFreq = df.get(tok) || 0;
      const idf = Math.log(1 + (nDocs - docFreq + 0.5) / (docFreq + 0.5));
      score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + (b * s.length) / avgdl));
    }
    let headingHits = 0;
    for (const tok of querySet) if (s.headingTokens.has(tok)) headingHits += 1;
    score += 3 * headingHits;
    return { score, idx, s };
  });
  scored.sort((x, y) => (y.score - x.score) || (x.idx - y.idx));

  const picked = [];
  let budget = maxChars;
  for (const item of scored) {
    if (budget <= 300) break;
    if (picked.length > 0 && item.score <= 0.25) break;
    const cap = Math.min(item.s.text.length, 1600);
    if (cap + 40 > budget && picked.length > 0) continue;
    const body = item.s.text.length > Math.min(cap, budget - 40)
      ? `${item.s.text.slice(0, Math.max(200, Math.min(cap, budget - 40))).trimEnd()}\n[truncated]`
      : item.s.text;
    picked.push({ idx: item.idx, body });
    budget -= body.length + 40;
  }
  picked.sort((x, y) => x.idx - y.idx);
  return picked.map((p) => p.body).join("\n\n");
}

export function buildChatMessages(
  bundle,
  { page = "home", messages = [], context = null, docMarkdown = "", maxDocChars = 3000 } = {},
) {
  const prompts = bundle?.chat_system_prompts ?? FALLBACK_BUNDLE.chat_system_prompts;
  const pageHints = bundle?.chat_page_hints ?? FALLBACK_BUNDLE.chat_page_hints;
  const basePrompt = prompts[page] || prompts.home || FALLBACK_BUNDLE.chat_system_prompts.home;
  const coreRef = bundle?.core_reference || "";

  const sanitized = (Array.isArray(messages) ? messages : [])
    .filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string" && m.content.trim())
    .slice(-10)
    .map((m) => ({ role: m.role, content: m.content.trim().slice(0, 4000) }));

  const lastUserQuery = [...sanitized].reverse().find((m) => m.role === "user")?.content || "";
  const docSnippets = retrieveDocSnippets(
    docMarkdown,
    `${lastUserQuery} ${pageHints[page] || ""}`,
    page,
    maxDocChars,
  );

  let systemContent = basePrompt;
  if (coreRef || docSnippets) {
    systemContent += "\n\n## SpaceLang Reference (authoritative)\n\n";
    if (coreRef) systemContent += `${coreRef}\n\n`;
    if (docSnippets) systemContent += `### documentation.md\n\n${docSnippets}\n\n`;
    systemContent +=
      "## Before you answer\n"
      + "Give SpaceLang programs as ```spasm listings using the canonical mnemonics above; "
      + "the playground compiles them to encoded .sp automatically, so never write raw space runs.";
  }

  const cleanContext = normaliseChatContext(context);
  const out = [{ role: "system", content: systemContent }, ...sanitized];
  if (cleanContext && out.length > 1) {
    for (let idx = out.length - 1; idx >= 1; idx -= 1) {
      if (out[idx].role === "user") {
        out[idx] = {
          role: "user",
          content: `${formatChatContext(cleanContext)}\n\n[User question]\n${out[idx].content}`,
        };
        break;
      }
    }
  }
  return out;
}

/**
 * Compile valid ```spasm / ```asm fences in an assistant reply to encoded ```sp
 * using the browser Wasm VM (`convertFn(listing, "spasm")`), mirroring
 * `llm_proxy.with_compiled_sp()`.
 */
export async function compileSpasmBlocksInReply(text, convertFn) {
  const cleaned = String(text ?? "").replace(SP_BLOCK_RE, "").trimEnd();
  if (typeof convertFn !== "function" || !cleaned.includes("```")) return cleaned;

  const matches = [...cleaned.matchAll(ANY_FENCE_RE)];
  if (!matches.length) return cleaned;

  let out = "";
  let cursor = 0;
  for (const match of matches) {
    const start = match.index;
    const end = start + match[0].length;
    out += cleaned.slice(cursor, end);
    const label = (match[1] || "").trim().toLowerCase();
    const body = match[2] || "";
    if (label === "" || label === "spasm" || label === "asm") {
      const firstLine = body.split("\n").map((l) => l.trim()).find(Boolean) || "";
      if (MNEMONIC_RE.test(firstLine)) {
        try {
          const res = await convertFn(stripSpasmAnnotations(body), "spasm");
          const encoded = res?.ok ? res?.texts?.sp : null;
          if (typeof encoded === "string" && encoded.length > 0) {
            out += `\n\n\`\`\`sp\n${encoded}\n\`\`\``;
          }
        } catch {
          // Best-effort compilation: never lose the assistant's reply.
        }
      }
    }
    cursor = end;
  }
  out += cleaned.slice(cursor);
  return out;
}
