# SpaceLang

SpaceLang is a programming language whose source language is `.sp`. The `.py` form is an optional surface syntax that is lowered to `.sp`.

`.sp` is the SpaceLang source language. `.py` is an optional surface syntax lowered to `.sp`.
Supporting `.py` input does not make SpaceLang Python.

**A small programming-language toolkit built as a university course project.**

SpaceLang explores compiler, assembly, runtime, packaging, testing, and developer-tool work. `.sp` is source; `.py` is only an optional frontend.

## Project status

Experimental and actively developed. This project does not claim completion beyond repository evidence. Optional `.py` frontend completeness is separate from the language and `.sp → .sp` self-hosting path.

## C++ analogy

| Stage | C++ | SpaceLang |
|---|---|---|
| Write source | `.cpp` | **`.sp`** (language proper) |
| Optional surface syntax | — | **`.py`** (lowered to `.sp`) |
| Compile | `C++.exe` | **`compiler.exe`** (reads `.sp` → produces `.sp` / executable artifacts) |
| Execute | OS / linker | **VM (`spvm.exe` / `sp_vm`)** |

## What you can explore

- **The `.sp` source path:** native `.sp` source, assembly tooling, and `.sp` artifacts.
- **Optional `.py` lowering:** a convenience frontend that lowers supported `.py` syntax to `.sp`.
- **Compiler and VM roles:** `compiler.exe` / `spc` compiles `.sp`; `spvm.exe` / `sp_vm` executes `.sp`.
- **Tools:** a Python reference VM, a native C++20 engine, optimizer, CLI, tests, and browser visualizer.
- **Native acceleration & AOT:** [`@spacelang.jit`, `spacelang.std`, and C++20 AOT](docs/JIT_AND_STD.md) — drop-in LLVM-free Python function acceleration, contiguous typed buffers/views and kernels, native `.sp` lexing, and standalone zero-Python or `pyext` AOT compilation (see [docs/PERF.md](docs/PERF.md) for benchmark passes).
- **Native tools:** [native/](native/README.md) for native execution and compiler work.
- **Self-hosting:** the runtime and compiler guide in [SELFHOSTING.md](SELFHOSTING.md).
- **The `.sp` format:** canonical v2 (`[55, 2]` magic header, 0-based IDs,
  zig-zag relative jumps, and UTF-8 byte-encoded `PUSH_STR` supporting full
  Unicode including emoji) encodes integer tokens as runs of spaces terminated
  by newlines; `.spz` is the gzip-compressed form. Earlier v1 (`[55, 1]`) and
  legacy v0 `.sp` files are automatically supported (see
  [LEGACY_V0.md](LEGACY_V0.md)).
- **Language features:** functions, `lambda` expressions, `@decorator` syntax,
  closures, walrus `:=` expressions, bitwise operators (`<<`, `>>`, `&`, `|`,
  `^`, `~`), loops, collections, comprehensions, argument binding, and imports
  within a bounded subset.
- **Presentation tools:** the `OPT_SP` browser visualizer and `/studio`
  playground (archived Manim and Remotion showcase sources live on the
  [`archive/remotion-video`](https://github.com/DwwLSM/spacelang/tree/archive/remotion-video)
  branch).

For the full architecture, language reference, instruction set, APIs, and
development notes, see [the project documentation](documentation.md).

For legacy `.sp` v0 format compatibility and the v0 → v1 lifting rules, see
[LEGACY_V0.md](LEGACY_V0.md).

For self-hosting, the Python-free runner, and the SpaceLang compiler, see the
complete guide: [SELFHOSTING.md](SELFHOSTING.md).

For Core runtime, compiler, and C++20 design standards (complexity sinking,
Core vs. Shell boundaries, and 3-tier Invariant Contracts), see
[docs/ENGINEERING_PRINCIPLES.md](docs/ENGINEERING_PRINCIPLES.md).

For `@spacelang.jit`, `spacelang.std`, `spacelang.std.hints`, and standalone /
`pyext` C++20 AOT usage and APIs, see [docs/JIT_AND_STD.md](docs/JIT_AND_STD.md)
(and [docs/PERF.md](docs/PERF.md) for benchmark measurements).

## Try it

Python 3.10 or later is required. PyPI provides prebuilt wheels for CPython
3.10–3.15 on x64 Windows, x86-64 and ARM64 Linux, and Intel/Apple Silicon
macOS. These installs do not need a local C++ toolchain:

```bash
python -m pip install spacelanguage
```

The default install includes pure-Python `starlette` and `uvicorn` so the
browser debugger (`spacelang-opt-sp`) works out of the box. If you only want
the zero-dependency CLI, VM, AOT, `spacelang.std`, and `@spacelang.jit` core,
install with `--no-deps`:

```bash
python -m pip install --no-deps spacelanguage
```

For other Python implementations or platforms, pip builds from the source
distribution; a C++20 compiler and CMake 3.18+ are then required.

```bash
git clone https://github.com/DwwLSM/spacelang.git
cd spacelang
python -m pip install -e ".[dev]"
```

## Optional `.py` frontend

`.py` is optional sugar. The frontend lowers `.py` source to `.sp`; after lowering, the program follows the same path as native `.sp` source.

### Optional `.py` frontend example

Create `hello.py`:

```python
def greet(name="world"):
    return f"Hello, {name}!"

print(greet())
```

Compile it to a portable SpaceLang program, then execute it with the reference
VM:

```bash
spacelang compile-py hello.py hello.sp
spacelang run hello.sp
```

Expected output:

```text
Hello, world!
```

The generated `.sp` file includes the program's name table. You can inspect it
with `spacelang disasm hello.sp`.

### Write and run assembly

```python
from spacelang import assemble
from spacelang.vm_py import VM

program = assemble("""
PUSH_INT 20
PUSH_INT 22
OP 1
HALT
""")
print(VM(program).run())
```

This prints `42`. Assembly makes the operand stack and operations explicit;
`OP 1` adds the top two values.

## See a program execute

The OPT_SP browser debugger can visualize optional `.py` frontend source, assembly, or a
`.sp` source artifact.
It shows the instruction trace, operand and call stacks,
globals, heap objects, and printed output. Its local Python server serves the
interface; execution and tracing happen in the browser with Pyodide. Edited
source can be downloaded from the editor or live visualizer. The editor also
supports explicitly overwriting a loaded source file after confirmation.

If you installed `spacelanguage` from PyPI, its browser assets are included.
Start the debugger directly:

```bash
spacelang-opt-sp --port 8000
```

Stop the foreground server from the debugger with **Stop server** or
**Ctrl+Alt+Q** (**Cmd+Option+Q** on macOS); you can close the tab after it
confirms shutdown. **Ctrl+C** in the terminal still stops it as well. To run
the server in the background and stop it later:

```bash
spacelang-opt-sp --background --port 8000
spacelang-opt-sp --stop --port 8000
```

### Optional Local 4B AI Sidecar (`llama.cpp`)

OPT_SP Studio can optionally manage a local native C++ `llama-server` (`llama.cpp`)
sidecar on `127.0.0.1` for offline `.spasm` -> `.py` mirror sync and Studio chat.
By default **no sidecar is started** until you pass `--local-ai` or click
**Start Local 4B AI** inside Studio / LLM Settings.

Install `llama-server` on `PATH` (or pass `--local-ai-bin`), download a starter
GGUF such as **`Qwen3.5-4B` (`Q4_K_M` GGUF)**, and launch:

```bash
spacelang-opt-sp --local-ai --local-ai-model path/to/Qwen3.5-4B-Q4_K_M.gguf
```

Or configure via environment variables (`SPACELANG_LOCAL_AI_MODEL`,
`SPACELANG_LOCAL_AI_BIN`, `SPACELANG_LOCAL_AI_IDLE_TIMEOUT`,
`SPACELANG_LOCAL_AI_CTX_SIZE`). The sidecar is completely model-agnostic—swap in
a SpaceLang fine-tuned GGUF later simply by pointing `--local-ai-model` (or
`SPACELANG_LOCAL_AI_MODEL`) at the new file. External API keys / `X-LLM-Base-URL`
headers always take precedence when configured, and reverse-proxy clients
(`--allowed-host`) are isolated from the local sidecar.

When running from a source checkout, first prepare the assets from the
repository root:

```bash
python tools/build_static.py
spacelang-opt-sp --port 8000
```

The build command downloads the pinned Pyodide files and prepares the browser
assets. `python tools/build_static.py --check` verifies that they are present.

### Studio: edit the same program in three representations

`/studio` opens a workspace with the program shown as `py`, `spasm` and `sp` at
the same time. Editing one pane derives the other two (250 ms debounce), each
pane has its own **Run** button that traces that pane into the shared state
panels, and every divider is draggable.

Because `.sp` and `spasm` are compiler output, the Python mirror cannot be
derived by rule; it is marked `stale` after such an edit and must be rewritten
by a model. That is the only AI-assisted step in the tool: it is opt-in, it runs
against an OpenAI-compatible endpoint you configure, and its answer is only
accepted when `compile_py(answer)` either reproduces the assembly instruction
for instruction or passes sandboxed differential behavioral tests against it
(exact-only mode is selectable in LLM settings). See the [Studio guide](docs/studio/README.md), [design plan](docs/studio/PLAN.md),
and [implementation prompt](docs/studio/PROMPT.md).

```bash
spacelang-opt-sp --port 8000 --llm-api-key-file ~/.config/spacelang/llm-key
# open http://127.0.0.1:8000/ for the home page, or /studio for the workspace
```
The interface assets and requests use paths relative to the app, so the
debugger also works when served behind a URL path prefix (such as a hosted
VS Code port proxy).

## Development

Run the tests from the repository root:

```bash
python -m pytest
```

The suite covers the assembler and file formats, compiler, Python and C++
virtual machines, optimizer, CLI, quines, debugger trace API, and differential
engine behavior. CI exercises Python 3.10–3.15 on Linux, macOS, and Windows.

To compare VM performance on the same recursive workload, or benchmark
`spacelang.std`, `@spacelang.jit`, and the native `.sp` lexer:

```bash
python -m benchmarks.benchmark_vm --n 25 --repeat 3
python benchmarks/profile_std_jit.py --rounds 3
```

The benchmarks check result parity across backends; reported timings are
observations, not performance guarantees (see [docs/PERF.md](docs/PERF.md)).

## A short presentation walkthrough

1. Use a native `.sp` program or inspect a repository `.sp` example.
2. Optionally demonstrate lowering a supported `.py` source file to `.sp`.
3. Run the `.sp` artifact in the reference VM or native VM.
4. Explain the compiler, optimizer, runtime, tests, and current status without conflating `.py` frontend completeness with the `.sp` language.

If using a PyPI installation, OPT_SP's browser assets are already included.
When demonstrating from a source checkout, prepare them first with
`python tools/build_static.py` from the repository root.

## Showcase materials

The historical Manim animation source (`scene.py`) and the Remotion English /
Chinese video project (`remotion/`) are permanently preserved on the
[`archive/remotion-video`](https://github.com/DwwLSM/spacelang/tree/archive/remotion-video)
branch to keep `main` slim and focused on the compiler, runtimes, and `OPT_SP`.

## Related work

Encoding programs or data using whitespace characters is an established idea; SpaceLang builds on that lineage rather than claiming to invent whitespace-only encoding:

- **Whitespace (Edwin Brady & Chris Morris, 2003):** An esoteric stack-based programming language whose only meaningful characters are `space`, `tab`, and `linefeed` (non-whitespace characters are ignored as comments), using prefix-coded instructions and binary space/tab numbers.
- **SNOW (Matthew Kwan, 1996):** A whitespace steganography tool (*Steganographic Nature Of Whitespace*) that conceals data in trailing spaces and tabs appended to lines of plain text.

SpaceLang differs in both encoding and engineering focus: `.sp` uses only spaces and newlines (no tabs), encodes integer tokens in unary (`N` spaces followed by a newline, rejecting non-whitespace characters), and focuses on building a full compiler/runtime toolchain around the format—including a Python-subset frontend, bidirectional assembly tools (`.spasm`), differentially tested Python and C++20 VMs, a C++20 AOT compiler and `@spacelang.jit` accelerator, a unified zero-Python C++20 standalone/Wasm VM (`csrc/sp_standalone_vm.hpp` wrapped by `native/spvm.cpp`), runtime and three-stage fixed-point compiler self-hosting, and the `OPT_SP` browser debugger and Studio. For a detailed comparison, see [Related work in `documentation.md`](documentation.md#related-work).

## Scope and safety

SpaceLang is a learning and experimentation project. The optional `.py` frontend has bounded syntax and is not full Python; consult [documentation.md](documentation.md) for the implemented frontend surface.

The VMs expose capabilities such as file access and selected operating-system functions, so do not run untrusted programs with them. Optional `.py` frontend completeness is not the boundary of the `.sp` language or a blocker for `.sp → .sp` compiler self-hosting.

## Project map

| Path | Purpose |
| --- | --- |
| `spacelang/pyfront.py`, `pyfront_desugar.py` | Optional `.py` frontend, AST desugaring (`@decorator`), and PEP 572 validation |
| `spacelang/ir.py` | Single-source-of-truth Core IR (`OPCODE_SPECS`, `BINOP_SPECS`) |
| `spacelang/compat_v0.py` | Isolated legacy `.sp`/`.spasm` v0 → v1 lifter |
| `spacelang/asm.py`, `disasm.py` | Human-readable assembly tools |
| `spacelang/encoder.py`, `lexer.py`, `parser.py` | SpaceLang artifact parsing and encoding |
| `spacelang/equivalence.py` | Sandboxed differential behavioral equivalence verifier (`SafeVM` / C++ kernel) |
| `spacelang/vm_py.py` | Reference VM |
| `csrc/`, `spacelang/vm_cpp.py` | C++20 VM, C++20 AOT runtime, `spacelang.std` native kernels, and Python wrappers |
| `spacelang/jit.py`, `spacelang/std/`, `spacelang/aot/` | `@spacelang.jit` accelerator, typed buffers/kernels/hints, and C++20 AOT compiler |
| `bootstrap/` | Runtime self-hosting experiments |
| `native/` | Thin C++20 CLI facade (`spvm.cpp`), C++20 AOT standalone runtime, and self-hosting compiler tools |
| `tests/` | Automated tests, C++20 GoogleTest suites (`tests/cpp/`), frozen v0 corpus, and language examples |
| `training/` | Isolated offline Qwen3.5-4B training/eval/export subsystem (excluded from PyPI sdist; heavy ML deps only in `training/requirements.txt`, see [`training/README.md`](training/README.md)) |
| [`documentation.md`](documentation.md) | Detailed project and technical reference |
| [`docs/JIT_AND_STD.md`](docs/JIT_AND_STD.md) | `@spacelang.jit`, `spacelang.std`, `spacelang.std.hints`, and C++20 AOT guide |
| [`docs/PERF.md`](docs/PERF.md) | VM, `.sp` lexer, `@spacelang.jit`, and `spc_aot` benchmark passes |
| [`docs/ENGINEERING_PRINCIPLES.md`](docs/ENGINEERING_PRINCIPLES.md) | Core vs. Shell architecture, portable C++20 baseline, and Invariant Contracts |
| [`LEGACY_V0.md`](LEGACY_V0.md) | Legacy `.sp` v0 format specification and v0 → v1 migration reference |
| [`SELFHOSTING.md`](SELFHOSTING.md) | Runtime, 3-stage compiler fixed point, and native `spc_aot` self-hosting guide |

## Pipeline

```
                         ┌─────────────────────────────┐
   .sp source  ─────────►│                             │
   (language proper)     │        compiler.exe         │────► .sp / executable artifacts
                         │  native .sp frontend        │
   .py source  ─lower───►│  optional .py frontend      │
   (optional sugar)      └─────────────────────────────┘
                                      │
                                      ▼
                            VM / runtime executes .sp
```

## Minimal `.sp` example

A real repository example is [`bootstrap/demos/hello.sp`](bootstrap/demos/hello.sp).
The VM/runtime executes this `.sp` artifact after the compiler/toolchain produces or supplies it.

## License

SpaceLang is released under the [MIT License](LICENSE).
