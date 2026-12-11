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
      || result.error === "bad_key")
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

export async function fetchLlmStatus(headers = {}) {
  try {
    const response = await fetch("api/llm-status", { headers, cache: "no-store" });
    if (!response.ok) return null;
    return await response.json();
  } catch {
    return null;
  }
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
