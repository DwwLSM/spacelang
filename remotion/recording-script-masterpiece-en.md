# SpaceLang Masterpiece — Voiceover Recording Script (2m 45s)

Composition: `SpaceLangMasterpiece` (1920×1080, 30 fps, 4,950 frames = 165.0 s).  
Tip: To render a music-free version for voiceover mixing, pass `--props='{"withAudio":false}'`.

---

### Act 01 · Cold Open — Invisible Code (`0:00 – 0:15`)
- **0:00.6** What if the invisible spaces inside a file were the entire source code?
- **0:05.8** SpaceLang encodes every token in unary runs of spaces and newlines — starting with its canonical v1 header `[55, 1]`.
- **0:10.8** Built around `.sp` is a complete, hardened compiler, virtual machine, studio, and self-hosting toolchain.

### Act 02 · Architecture — 4-Layer Stack (`0:15 – 0:32`)
- **0:15.6** `.sp` is the SpaceLang source language proper — `.py` is only an optional frontend lowered cleanly into `.sp`.
- **0:21.1** Beneath one single-source-of-truth Core IR sit four runtimes: Python reference, C++17 native extension, standalone `spvm`, and self-hosted `sp_vm.sp`.
- **0:26.8** Stacked above and around them: the Pyodide OPT_SP browser studio, an opt-in AI verifier, and a hardened security core.

### Act 03 · Core IR v1 — 11× Wire Leap (`0:32 – 0:49`)
- **0:32.6** Canonical v1 replaces bloated 10000-based IDs and absolute addresses with 0-based dense IDs and zig-zag relative jumps.
- **0:38.1** The self-compiled compiler shrinks 11× — from 5.6 MB down to 501 KB — and `sp_vm.sp` drops from 2.82 MB to 578 KB.
- **0:43.8** 49 opcodes, 22 binary ops, 31 builtins, and marker 49 embedded names — while `compat_v0` transparently lifts every legacy v0 artifact.

### Act 04 · Optional `.py` Sugar (`0:49 – 1:05`)
- **0:49.6** Want to author in Python syntax? SpaceLang's optional frontend lowers expressive Python straight into canonical `.sp`.
- **0:54.8** `pyfront_desugar` adds `@decorators`, PEP 572 walrus `:=`, lambdas, closures, comprehensions, and full bitwise operators.
- **1:00.3** All higher-level sugar lowers before Core IR emission — enriching the frontend with zero virtual-machine opcode bloat.

### Act 05 · C++17 Rocket Engine (`1:05 – 1:25`)
- **1:05.6** The C++17 VM replaces heap-allocated vectors with compact 24-byte flat `Instr` structs packed tightly for CPU caches.
- **1:11.1** Dense 0-based tables, PEP 590 Vectorcall, and GCC/Clang computed-goto dispatch drive call-heavy code to 7.4 nanoseconds per instruction.
- **1:17.5** Measured up to 114.7× faster than the Python VM — alongside `spvm`, a standalone static C++ runner with zero Python dependency.

### Act 06 · OPT_SP Live 3-Pane Studio (`1:25 – 1:43`)
- **1:25.6** OPT_SP Studio puts all three representations side by side in your browser: readable `.py`, `.spasm` assembly, and raw `.sp` whitespace.
- **1:31.5** Edit any pane and the derived panes resync automatically — while Pyodide executes and traces your program directly in the browser.
- **1:37.5** Step instruction by instruction through live operand stacks, call frames, globals, heap references, and printed output.

### Act 07 · AI Mirror Sync & Differential Proof (`1:43 – 2:00`)
- **1:43.6** Edit the assembly directly and the Python mirror turns stale — triggering SpaceLang's opt-in AI copilot and mirror sync.
- **1:49.1** Replies stream live over SSE with BM25 documentation retrieval, cancel controls, and an automated self-repair loop.
- **1:54.8** Nothing is ever trusted on faith: every candidate must pass name-aware exact IR matching or sandboxed differential behavioral tests.

### Act 08 · Security Fortress & PR #24 Hardening (`2:00 – 2:16`)
- **2:00.6** Recent deep hardening locked down every boundary across the sandbox, C++17 VM, standalone `spvm`, and OPT_SP local server.
- **2:05.8** Strict type and dunder isolation, memory-safe C++ bounds, origin-checked local APIs, no-redirect SSRF guards, and SHA-256 verified Pyodide assets.
- **2:11.3** Pinned by over 534 automated tests across 21 suites running on Python 3.10 through 3.14 on Linux, macOS, and Windows.

### Act 09 · Climax: 3-Stage Self-Hosting Ouroboros (`2:16 – 2:34`)
- **2:16.6** The ultimate test of a programming language: compiling its own compiler with itself — without Python in the loop.
- **2:22.5** Stage 0 bootstraps `compiler1`; Stage 1 compiles `spc.py` into `spc2.sp`; Stage 2 compiles `spc.py` again into `spc3.sp`.
- **2:28.5** `SHA-256(spc2.sp)` equals `SHA-256(spc3.sp)` — a byte-identical 501 KB fixed point, paired with a self-hosted 578 KB VM in `.sp`.

### Act 10 · Finale (`2:34 – 2:45`)
- **2:34.5** Install prebuilt wheels on Linux, macOS, and Windows with `pip install spacelanguage`, then launch `spacelang-opt-sp`.
- **2:39.6** SpaceLang — open-source MIT, engineered from spaces and newlines all the way to a self-hosting fixed point.
