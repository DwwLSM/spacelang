# OPT_SP Review Remediation — Implementation Plan

Status: **Approved for implementation**
Scope: `spacelang/opt_sp`, `docs/ENGINEERING_PRINCIPLES.md`, tests, `.github/workflows/opt-sp-smoke.yml`
Layer: Shell (`spacelang/opt_sp/`). No Core IR, C++, `.sp` format, or opcode changes.

## Ground Rules

- Shell restraint: direct, locally readable fixes; no generic request manager/framework.
- No new runtime dependencies, no large file splits, no Playwright E2E in this round.
- Preserve public routes, CLI defaults, and existing behavior except where explicitly corrected.
- Every behavioral fix gets a Focused Tier-2 regression test where practical.
- Implementation order below is intended as a checklist; logical commits may group adjacent steps.

---

## 1. Constitution amendment (π× Time-Box)

File: `docs/ENGINEERING_PRINCIPLES.md` §2.4

- Rename heading **`Escape Hatches & 2× Time-Box`** to **`Escape Hatches & π× Time-Box`**.
- Update the clause:
  > **π× Time-Box:** If crafting an elegant abstraction takes more than **π×** the effort of a straightforward solution, ship the clean straightforward version with a targeted `TODO` and revisit only once it becomes a verified hotspot.
- Check the repo for any other "2× Time-Box" references and keep them consistent.

Acceptance:
- No stale `2× Time-Box` references remain.
- No other content in §2 changes.

---

## 2. Server hardening

File: `spacelang/opt_sp/server.py`

### 2.1 `POST /api/compile-py` — direct-local only

- Gate `_compile_py()` with `_is_direct_local_request()` (not merely `_local_only()`).
- Rejected proxied requests return `403` JSON shaped like the other compile errors:
  `{"ok": false, "texts": {}, "error": ...}`.
- **Companion frontend fix (required):** in `spacelang/opt_sp/static/js/spacelang-kernel.js`, `compilePyFast()` must treat `403` like `404/405` — mark `serverCompilePyAvailable = false` and fall back to the Pyodide worker. Also treat non-JSON responses/network failures as unavailable (existing behavior for parse errors is fine, but `!response.ok` must not be mistaken for a successful payload). Genuine payload errors such as `400/413` stay surfaced as errors.

Acceptance:
- Direct-local `POST /api/compile-py` → `200` with compiled texts.
- Proxied request (`Host: proxy.example`, `Origin: https://proxy.example`, `X-Forwarded-For: 203.0.113.9`) → `403` JSON, and no compilation happens.
- Proxied page in Python mode still runs via Pyodide fallback.
- Direct-local page in Python mode still uses `/api/compile-py`.

### 2.2 Overload path must not block the accept thread

In `_OPTSPHTTPServer.process_request()`, remove the blocking `request.settimeout(0.2); request.recv(4096)` drain from the semaphore-exhausted path. Send the `503` response and close immediately.

Acceptance:
- Rejection path does not call `recv`.
- Regression test with a fake socket asserts no blocking read and the `503` JSON response is still written.

### 2.3 `.html` aliases must render controlled pages

Add to `_PAGES` (mapped to their page files, same as `/visualize.html` and `/index.html`):
- `/home.html` → `home.html`
- `/editor.html` → `editor.html`
- `/studio.html` → `studio.html`
- `/docs.html` → `docs.html`
- `/tutorial.html` → `tutorial.html`

(`partials/` is already blocked by `_check_static_request`, no change needed there.)

Acceptance:
- Every route in `_PAGES` serves rendered HTML with no literal `<!-- #include`, no `{{...}}` template placeholders, and no literal `__OPT_SP_CONTROL_TOKEN__`.
- Regression test iterates all page routes plus the new `.html` aliases.

### 2.4 CSP additions

Append to `_CSP_HTML`:
`object-src 'none'; base-uri 'none'; form-action 'self'`.

Acceptance:
- CSP header test asserts the new directives and confirms existing directives remain.

### 2.5 `key_source` truthfulness

When a direct-local request supplies `X-LLM-Key` and that key is the effective one, `GET /api/llm-status` must report `key_source: "header"` instead of inferring `cli`/`env`/`config`.

Implementation note: pass an explicit override / header-key presence flag from `_send_llm_status()` into `status()`; do not infer the source from value comparison.

Acceptance:
- With CLI/env key also configured, a request carrying `X-LLM-Key` reports `"header"`.
- Without the header, existing `cli`/`env`/`config`/`none` reporting is unchanged.
- Key value is never returned.

### 2.6 SSE interruption handling

Server (`server.py:_chat_stream`):
- Wrap the SSE event loop so any unexpected non-socket exception after headers are sent is converted into `event: error` with `{ok:false, error, message}`.
- Preserve existing `LLMError` handling, client-disconnect handling (`BrokenPipeError`/`ConnectionResetError`/`ConnectionAbortedError`/`OSError`), and `finally: stream.close()`.

Client (`chat-panel.js`):
- Track whether a `done` event was received.
- If the stream ends without `done` and it was not a user-initiated Stop, do **not** persist the partial text as a normal complete assistant message. Show/mark it as interrupted instead.
- User-initiated Stop keeps current behavior: save partial streamed text and set status "Stopped.".

Acceptance:
- Server test with a stubbed post-processing exception after a delta emits an `error` SSE frame and closes cleanly.
- Client logic distinguishes `done`, user abort, and unexpected EOF.

---

## 3. Config structural elevation (`LLMConfig` vs overrides)

Files: `spacelang/opt_sp/llm_proxy.py`, callers in `server.py`, docs/docstrings, tests.

Contract:
- **Sparse overrides = `Mapping`**: only keys present and non-`None` override lower-precedence layers.
- **`LLMConfig(...)` passed as `llm=` = explicit full configuration**: every non-`None` field overrides env/dotenv. Because `api_key` defaults to `None`, `api_key=None` still inherits `LITELLM_API_KEY` from env/dotenv; non-`None` fields (including default-valued `mode="manual"`, `verify_mode="behavioral"`, `disable_thinking=True`, `base_url=DEFAULT_BASE_URL`, etc.) participate explicitly.
- Document clearly: for partial overrides that keep env values such as `LITELLM_BASE_URL`, pass a `dict` instead of an `LLMConfig`.
- Empty `base_url` string: normalize as unset or reject with `bad_config`; do not leave a half-valid config.
- Remove the "differs from `LLMConfig()` default" heuristic from `LLMConfig.merged()` and `_cli_has_field()`; replace with explicit presence handling.
- `_cli` keeps building a mapping containing only flags actually supplied.
- `key_source` derives from actual precedence inputs, not value comparisons.

Acceptance:
- Env `LITELLM_MODE=auto`, `LITELLM_VERIFY_MODE=exact`, `LITELLM_DISABLE_THINKING=false`, `LITELLM_MAX_REPAIRS=2` + mapping `{mode:"manual", verify_mode:"behavioral", disable_thinking:true, max_repairs:1}` → `manual / behavioral / True / 1`.
- Partial mapping (e.g. `{model:"x"}`) preserves env values for unspecified fields.
- `server(llm=LLMConfig(model="x"))`: `model` is overridden; `api_key=None` still picks up env/dotenv `LITELLM_API_KEY`; other non-`None` LLMConfig fields override env.
- Existing precedence tests pass; add tests for default-valued overrides and header key source.

---

## 4. Frontend async correctness

### 4.1 Studio AI sync race (`app.js`)

- Snapshot both `py` and `spasm` before `refinePy`.
- Add monotonic `syncSeq` (do **not** reuse `engine.revision` as the sync guard).
- Add a tiny local `invalidateSync()` helper:
  - increments `syncSeq`;
  - aborts the active `syncController`, clears it and `syncing=false`;
  - restores button/UI state (or lets the new sync take over).
- Both `py` and `spasm` input handlers use the same invalidation semantics (replacing the current spasm-only abort).
- After `await refinePy` returns and in `catch`, return silently if `seq !== syncSeq` — do not write status, rejected candidate, or UI.
- Commit `result.py` only when: seq is current **and** both `py` and `spasm` snapshots still match.
- `finally`: only when `seq === syncSeq` perform **all** cleanup — `syncing=false`, `syncController=null`, `lastSyncAt`, button enable, `updateSyncButton()`, and `scheduleAutoSync()` (if py still stale). This avoids both stale cleanup clobbering a newer sync and `syncing` getting stuck `true` after invalidation without a new request.

Acceptance:
- Editing Python or assembly while a mocked request is pending never overwrites the edit.
- After invalidation without a new request, the UI is no longer "syncing" and Sync can be started again.
- A second sync supersedes the first; old completion cannot clear new sync state.
- Existing "assembly changed while syncing" behavior is preserved.

### 4.2 Annotation toggle race (`sync-engine.js`)

- Add an incrementing `_annotationOp` token in `setAnnotations()`.
- Capture pane text before `await`; after `await`, write only if the op is still latest and pane text is unchanged.

Acceptance:
- Rapid off→on (or on→off) toggles converge to the latest requested state.
- Editing the spasm pane during `kernel.annotate()` await is not overwritten.

### 4.3 TracePanel fetch generation (`trace-panel.js`)

- Add `_fetchGen`; increment in both `setTraceSession()` and `setTrace()` (every transition that replaces or clears `this.session` invalidates outstanding fetches).
- Both entry points also clear `queuedStepIndex`.
- Capture generation at fetch start.
- In `finally`: clear `fetching` and process `queuedStepIndex` only if the captured generation is still current.
- Stale replies must not render, cache, or mutate `fetching` for a newer session/static trace.

Acceptance:
- Replacing a session while a step fetch is pending does not leave `fetching` falsely cleared during a new fetch, does not allow overlapping fetches, and does not render stale steps.

---

## 5. Tests & CI

### Python tests

`tests/test_opt_sp.py`:
- `compile-py` direct-local 200 vs proxied 403.
- Overload rejection path does not call `recv` and still returns 503.
- `.html` routes render without unresolved includes/placeholders/token placeholder.
- CSP contains the new directives.
- SSE unexpected exception emits `event: error`.

`tests/test_llm_proxy.py`:
- Mapping overrides with default-valued fields.
- Partial mapping preserves env.
- `LLMConfig` entry semantics (non-None fields explicit; `api_key=None` inherits env).
- `key_source == "header"` when `X-LLM-Key` is effective.

### Node tests (built-in `node:test`, no new dependencies)

Suggested location: `tests/js/opt_sp/` with `.test.mjs` files.

- `SyncEngine` annotation race with fake panes and stubbed `kernel.annotate` (deferred promise, toggle/edit mid-await).
- `TracePanel` session/fetch race with minimal fake UI/kernel (deferred `fetchStep` across `setTraceSession`).
- `compilePyFast` fallback: stub `fetch` to return `403` and verify the Pyodide worker path is requested (or, if impractical without heavy mocking, cover the status-handling logic in a tiny pure helper/test).
- `syncPy` race (#4.1) lives in non-importable page code: verify with a focused manual browser check; do not introduce a framework solely for testability.

### CI

`.github/workflows/opt-sp-smoke.yml`:
- Add `actions/setup-node` (Node 22).
- Run `python -m pytest tests/test_opt_sp.py tests/test_llm_proxy.py -q`.
- Run `node --check` over `spacelang/opt_sp/static/js/*.js`.
- Run `node --test tests/js/opt_sp` (or the chosen test path).

### Final verification commands

```bash
py -3.13 -m pytest tests/test_opt_sp.py tests/test_llm_proxy.py tests/test_py310_compat.py -q
node --check <each file in spacelang/opt_sp/static/js/*.js>
node --test tests/js/opt_sp
```

---

## 6. Out of scope / deferred

- Large refactor/splitting of `server.py`, `llm_proxy.py`, `app.js`.
- Playwright/headless Chromium E2E and Pyodide asset build in CI.
- Any generic request manager or frontend framework.
- A separate rate limiter for `compile-py` (endpoint is now direct-local only).
- Core IR, C++, and VM changes.

---

## 7. Delivery checklist

- [x] 1. Amend `docs/ENGINEERING_PRINCIPLES.md` to π× Time-Box.
- [x] 2.1 `compile-py` direct-local gate + `compilePyFast` 403/Pyodide fallback.
- [x] 2.2 Non-blocking overload rejection.
- [x] 2.3 Render `.html` aliases through `_PAGES`.
- [x] 2.4 CSP additions.
- [x] 2.5 `key_source` header reporting.
- [x] 2.6 SSE error frame + client incomplete-stream handling.
- [x] 3. `LLMConfig` / Mapping config split + tests.
- [x] 4.1 `syncPy` snapshot + `syncSeq` + `invalidateSync` + full `finally` guard.
- [x] 4.2 Annotation op token.
- [x] 4.3 TracePanel fetch generation.
- [x] 5. Python + Node regression tests and CI wiring.
- [x] 6. Run full verification commands and report results.
