# OPT_SP Studio

A workspace for one SpaceLang program shown three ways at once, with the classic
debugger's state panels on the right.

```
http://127.0.0.1:8000/studio
```

Open it from the **Studio** button in the header (it carries the file you are
looking at into the matching pane), from the settings menu, or from the landing
page. The pages are:

| Route | What it is |
|---|---|
| `/` | landing page with entry links |
| `/editor` | the classic editor |
| `/visualizer` | the trace player |
| `/studio` | this workspace |
| `/docs` | the language reference |
| `/tutorial` | a five-step introduction |

The editor keeps your file when you run it: `Run` moves to the visualizer, and
**← Back to editor** returns to the same source, mode and caret. Opening the
editor without a saved file asks what to start: `py`, `spasm` or `sp`.

If you arrived from the editor or the visualizer, the source you were looking at
is carried over in the `py`, `spasm` or `sp` pane depending on the mode; nothing
else is shared between tabs.

## Running it

```bash
pip install spacelanguage          # browser assets are included
spacelang-opt-sp --port 8000
```

From a source checkout, prepare the assets once:

```bash
python tools/build_static.py
spacelang-opt-sp --port 8000
```

Open the home page at `http://127.0.0.1:8000/`, or open the Studio directly at
`http://127.0.0.1:8000/studio`.

You can also start the server from Python:

```python
from spacelang import opt_sp

opt_sp.server()
```

This uses port `8000`, opens the home page in your browser, and runs until you
press **Ctrl+C**. Pass a different port with `opt_sp.server(port=8001)`. When
using a source checkout, run `python tools/build_static.py` first. The Python
server uses the same environment variables and `.env.local` defaults described
below. To pass a server-wide API key directly in Python, provide it in the
`llm` mapping:

```python
from spacelang import opt_sp

opt_sp.server(llm={"api_key": "YOUR_API_KEY"})
```

Replace the placeholder locally and do not commit a real key. You can also add
`"base_url"` and `"model"` to the mapping to select another endpoint. Browser
LLM settings override this server configuration for requests from that browser.

If the page loads but nothing runs, `http://127.0.0.1:8000/__opt_sp/health`
answers with a per-asset check, and the page shows a banner naming what is
missing. The usual cause is a checkout where `tools/build_static.py` has not run
yet.

## The three panes

| Pane | What it holds | Who can produce it |
|---|---|---|
| `py` | Python surface syntax | a person, or the model |
| `spasm` | assembly listing | the compiler, deterministically |
| `sp` | encoded token stream (spaces) | the compiler, deterministically |

Editing any pane updates the others after a 250 ms pause. The two compiler forms
convert into each other freely. Python is different: nothing in the compiler
turns a program back into Python, so after you edit `spasm` or `sp` the `py` pane
is marked **stale** and its text is left alone until you ask for a rewrite.

`sp` is whitespace, so it looks empty. **show spaces** renders a dotted preview
underneath, and **Copy raw** copies the exact text — neither changes the
contents. Nothing in the studio trims or reformats that pane.

## Running and stepping

Each pane has its own **Run** button; the pane whose trace you are looking at
keeps an accent border. The trace fills the panels on the right:

- **Call Stack**, **Operand Stack**, **Heap / Objects**, **Printed Output**
- step controls, autoplay and speed
- **follow** keeps the active line centred in the trace view; turn it off to keep
  the view where you put it

## Layout

Every divider drags: between the panes, between the editor column and the trace
column, and between the trace code and the state panels. The settings menu
switches the panes between **stacked** and **side by side**. All of it is
remembered per browser, and narrow windows always stack.

## Rewriting the Python mirror

`py` can only be rebuilt by a model, and that is optional. Point the studio at an
OpenAI-compatible endpoint with **LLM settings** in the menu, or start the server
with flags:

```bash
spacelang-opt-sp --port 8000 \
  --llm-base-url https://host/litellm/v1 \
  --llm-model ModelName \
  --llm-api-key-file ~/.config/spacelang/llm-key
```

Or with environment variables, optionally in `.env.local` next to the working
directory (it is git-ignored):

```
LITELLM_BASE_URL=https://host/litellm/v1
LITELLM_MODEL=ModelName
LITELLM_API_KEY=...
```

Set `LITELLM_API_KEY` in the environment or in `.env.local` in the directory
where you start the server to provide its default key. Alternatively, pass
`--llm-api-key-file PATH` when starting the server; the first non-empty line in
that file is used. Keep key files and `.env.local` out of source control.

Precedence for browser requests: this browser's settings dialog > Python
`llm=` argument or command-line options > environment or `.env.local` >
built-in defaults. The dialog's key is stored in this browser's `localStorage`;
it overrides the server default only for requests from that browser. Use it
and the server only for local work unless you have configured appropriate
access controls.

### Modes

| Mode | Behaviour |
|---|---|
| **Manual** (default) | a **Sync with AI** button appears while the mirror is stale |
| **Auto** | syncs about 1.5 s after you stop editing, with a cooldown |
| **Off** | no AI is ever called |

### What gets sent, and what comes back

The request carries the Python mirror and the assembly listing. The encoded `.sp`
program is never sent: the server derives the previous assembly by compiling the
stale mirror, diffs it against the current one, and asks the model to apply that
change.

Every answer is checked locally before you see it through a two-tier verification
gate (configurable under **LLM settings → Verification gate** or `--llm-verify-mode`):

1. **Exact instruction equality (always runs first):** `compile_py(answer)` is
   compared instruction for instruction against `assemble(spasm)`, ignoring line
   numbers and symbol tables. When they match, the mirror is accepted immediately
   as **synced** (`verification: "exact"`).
2. **Differential behavioral testing (`behavioral`, default):** When instructions
   differ (for example, a `while` loop refactored to `for`, commutative operand
   reordering, or helper extraction), both programs run inside a sandboxed VM
   (the native C++17 `csrc` kernel when built, with an automatic pure-Python
   `SafeVM` fallback) across top-level execution, scripted `input()` feeds, and
   generated function arguments. If every observable result agrees with at least
   one non-erroring witness, the mirror is accepted with an **equivalent** badge
   (`verification: "behavioral"`).

Programs that use impure, non-deterministic, or sandbox-restricted operations
are never executed by the behavioral tier and require exact instruction equality
(`--llm-verify-mode exact`, reported as `not_verifiable_impure`):

- Disallowed builtins and modules: `open`, `os`, `sys`, `random`, and `re`
  (removed to prevent catastrophic regex backtracking / ReDoS).
- Unrestricted `math` helpers: `math` is exposed via an isolated, read-only
  per-run module containing O(1) numeric functions and constants; super-linear
  allocators (`math.factorial`, `math.comb`, `math.perm`, `math.prod`,
  `math.fsum`, `math.sumprod`) are omitted and require exact mode.
- Dunder attributes (`__...__`) and unsafe `.format()` / `.format_map()`
  templates: attribute or subscript traversal (e.g. `{0.__self__}`,
  `{0[__globals__]}`), nested dynamic format specifications (e.g.
  `{:{width}}`), and unbound `str.format` calls require exact mode. Plain
  formatting such as `"{} + {} = {}".format(1, 2, 3)` and
  `"{name:.2f}".format_map(...)` is validated at runtime and allowed.

Each sandboxed run also enforces step limits (`50,000` steps), an in-loop
wall-clock budget (`2.0 s` total / `0.5 s` per run), output caps (`65,536`
chars), and sequence/bignum/allocator ceilings (`100,000` elements/chars,
`16,384`-bit integers). Because verification runs in-process over CPython
objects, this is an application-level guard for local developer tooling rather
than an OS-level process sandbox (a single synchronous C call cannot be
interrupted mid-call).

If a rewrite fails verification, the editor keeps your text and reports either
the concrete behavioral counterexample or the first differing instruction:

```
Mirror rejected: func#10000(0) returned 42 instead of 0 (instruction 4: "OP 3" vs "PUSH_INT 42").
```

Switch **Verification gate** to **Exact instructions only** (`--llm-verify-mode exact`)
when you require a strict 1:1 instruction mirror. Bounded differential testing is
strong empirical evidence for pure, terminating programs, not a decidable proof of
total equivalence. There is still no "accept anyway" — a gate you can bypass is
not a gate.

### Known limit: wholesale rewrites

The sync is built for **incremental** edits. Replacing an entire program at once —
for example pasting a 90-instruction assembly listing over a four-line mirror —
usually produces an answer that compiles to a *different* program, and the gate
rejects it:

```
Mirror rejected at instruction 1: the program needs "PUSH_INT 1" but the answer
compiles to "DEF 10000 1". This change rewrites most of the program; smaller
edits sync more reliably.
```

The model answers in well under a second because its hidden reasoning is turned
off; the price is that it does not plan a large rewrite. Edit in steps instead:
each accepted sync gives the next one a correct starting point.

### Limits

Requests share a token bucket of 40 per minute (burst 4) per server process,
because campus deployments often cap concurrent use. `auto` mode can hit it;
manual mode rarely does. When it happens the status line says how long to wait.

The proxy is loopback-only: `/api/refine-py` and `/api/llm-status` refuse
non-local clients, and the key never appears in a response or a log line.

## Keyboard and mouse

- Step with the buttons, the slider, or the left/right arrow keys.
- Drag a state panel's header to reorder the panels (`Alt`+arrow keys also work).
- **Ctrl+Alt+Q** / **Cmd+Option+Q** stops the server from any page.

## Related documents

- `docs/studio/PLAN.md` — the design, decisions and measured behaviour of the
  target endpoint.
- `docs/studio/PROMPT.md` — the phase-by-phase implementation order.
- `documentation.md` — the language and tooling reference.
