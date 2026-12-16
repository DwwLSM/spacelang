@ e15e54f835283e3ca32077e9bb062290b91d9186

# Native engine performance baseline

Measured 2026-11-20 on this machine, against the Python reference VM. This file
records one point in time; re-measure and re-pin the commit rather than editing
the numbers in place.

## What was measured

`benchmarks/profile_vm.py` runs seven programs through `spacelang.vm_py.VM` and
`spacelang.vm_cpp.VM`, reports wall time per engine, nanoseconds per *executed
instruction*, and the dynamic opcode mix.

Instruction counts are collected on the reference VM, which exposes a
`_before_step` hook. Both engines execute the same deterministic instruction
stream for these programs, so the same count is used as the denominator for
both. The count is not taken from the native engine because it has no hook.

## Results

Controlled A/B: the shipped extension and the rebuilt extension were swapped
into the same interpreter, three invocations each, each invocation a median of
nine timed runs after two warmup runs. Numbers are the median of those three.

| program | instrs | before (ns/instr) | after (ns/instr) | gain |
| --- | ---: | ---: | ---: | ---: |
| `arithmetic` | 180,007 | 27.1 | 15.9 | 1.70x |
| `calls` | 62,005 | 118.5 | 17.3 | 6.85x |
| `strings` | 21,009 | 53.3 | 32.2 | 1.66x |
| `lists` | 21,010 | 66.9 | 41.5 | 1.61x |
| `modules` | 18,011 | 64.7 | 49.9 | 1.30x |
| `closure` | 32,020 | 174.9 | 57.4 | 3.05x |
| `higher-order` | 30,022 | 159.1 | 78.5 | 2.03x |

The last two programs were added by `59e78db`. The five original programs never
reach `CALL_OBJ` or `MAKE_CLOSURE*`, which is where the second half of the win
is.

### Second pass: call frames and closure fields

`e15e54f` removes the two costs that dominated call-heavy programs afterwards:
two vector allocations per call for the locals, and four to six `Closure`
attribute reads through `PyObject_GetAttrString` per `CALL_OBJ`.

| program | pass 1 (ns/instr) | pass 2 (ns/instr) | gain |
| --- | ---: | ---: | ---: |
| `arithmetic` | 16.2 | 14.7 | 1.10x |
| `calls` | 18.1 | 12.0 | 1.51x |
| `strings` | 37.2 | 33.2 | 1.12x |
| `lists` | 53.8 | 40.4 | 1.33x |
| `modules` | 41.2 | 45.4 | 0.91x |
| `closure` | 57.0 | 28.7 | 1.99x |
| `higher-order` | 75.7 | 36.4 | 2.08x |

Only `calls`, `closure` and `higher-order` are signal here. They improved in
both measurement orders. The other four do not execute a single call, so their
moves are noise: `lists` ranged from 40 to 54 ns/instruction across invocations,
and `modules` moved in the opposite direction in the two runs. Do not quote the
non-call rows.

Cumulative, against the pre-optimisation build: `calls` 118.5 -> 12.0,
`closure` 174.9 -> 28.7, `higher-order` 159.1 -> 36.4. Those ratios multiply two
separate A/B sessions, so treat them as approximate (about 10x, 6x and 4x).

At this commit, one invocation including the Python baseline:

| program | py ms | cpp ms | speedup | cpp ns/instr |
| --- | ---: | ---: | ---: | ---: |
| `arithmetic` | 145.09 | 2.92 | 49.7x | 16.2 |
| `calls` | 60.75 | 0.72 | 84.0x | 11.7 |
| `strings` | 20.93 | 0.62 | 33.5x | 29.7 |
| `lists` | 20.52 | 0.92 | 22.2x | 44.0 |
| `modules` | 16.29 | 0.74 | 22.1x | 41.0 |
| `closure` | 34.27 | 1.08 | 31.6x | 33.8 |
| `higher-order` | 30.06 | 1.17 | 25.7x | 39.0 |

The absolute figures differ from the A/B tables because those are interleaved
medians and this table is a single invocation. Treat the A/B ratios as the claim
and the absolute numbers as representative.

Variance is worse than it first appeared: programs that finish in well under a
millisecond moved up to 30% between invocations during the second pass, and a
run that measured all of one build before all of the other produced an 11%
"regression" that interleaving turned into a 33% improvement. Compare like for
like on one machine, interleave the two builds invocation by invocation, and
ignore any single-row difference that does not reproduce in both orders. Do not
compare a number here with a number from another machine, and do not compare a
run made with the five-program harness against a run made after `59e78db`.

## What changed

`c735ce0` is the only performance commit; the others are harness and safety work.

- `LOAD_LOCAL` and `STORE_LOCAL` resolved `spacelang.vm_py.Cell` with a module
  import on every execution (about 254 ns per import+attr pair). Local variable
  access cost 155 ns/instruction against 27 ns for globals.
- Every handler dependency is now resolved once in the `VM` constructor and held
  as a strong reference: `Cell`, `Closure`, `bytes`, `spacelang.errors`,
  `SpaceError`, `RuntimeError`, `spacelang.modules.do_import`, the seventeen
  builtins, and interned names for the global table, attribute access and the
  two `Cell` attributes.
- The cell test now runs after a tag check, so an integer local is no longer
  converted to a `PyObject` (allocating a `PyLong`) just to be type-checked.
- `Frame::closure_cells` is created on demand. `pybind11::list()` default
  constructs an empty list, so every call used to allocate one.
- Globals and attributes go through `PyDict_GetItemWithError`, `PyDict_SetItem`,
  `PyObject_GetAttr` and `PyObject_SetAttr` instead of rebuilding a Python string
  per access.
- `e15e54f` recycles frame locals through a free list capped at 64 frames, and
  interns the nine `Closure` attribute names so `CALL_OBJ` reads them through
  `PyObject_GetAttr`. Pooled vectors are cleared before reuse, so no argument
  reference survives into the next call.

## Environment

| | |
| --- | --- |
| OS | Windows 10.0.26100 |
| Compiler | MSVC 19.44.35207.1, `/O2 /std:c++17 /MD /DNDEBUG` |
| Python | CPython 3.13, x64 |
| pybind11 | 2.13.6 |
| Dispatch | **switch** (MSVC defines neither `__GNUC__` nor `__clang__`) |

Two caveats matter when reading these numbers:

1. **The computed-goto dispatcher was not exercised.** `csrc/vm.cpp` uses
   `goto *dispatch_table[op]` only for GCC and Clang. Every number here is the
   portable switch path, so Linux and macOS builds should be at least this fast
   but have not been measured.
2. **The extension was built with `cl` directly, not through
   scikit-build-core.** The checkout had no CMake, no pybind11 and no reachable
   package index, so `csrc/binding.cpp` and `csrc/vm.cpp` were compiled by hand
   into the location the editable install resolves
   (`site-packages/spacelang/_spacelang_cpp.*.pyd`). Functionally equivalent, but
   this is not the wheel build and it is not bit-identical to one.

The native engine is also not a standalone runtime: it is a C++ dispatch loop
over CPython objects, so every string, container, attribute and builtin
operation is still a CPython C-API call. These numbers describe interpreter
overhead, not a departure from CPython. `native/spvm.cpp` is the runtime that
does not need Python; it is a separate line and is not measured here.

## Reproduce

```bash
python -m pip install -e .          # or rebuild the extension by any means
python benchmarks/profile_vm.py --repeat 9 --warmup 2
```

Add `--json PATH` (`-` for stdout) to write a snapshot. `benchmarks/baselines/`
holds one per platform, and `.github/workflows/perf.yml` uploads a Linux/GCC
snapshot on every change to `csrc/` or `benchmarks/`; that job is also the only
place the computed-goto dispatcher gets exercised.

To compare two builds, swap the `.pyd` between runs instead of comparing across
sessions:

```bash
cp old.so  site-packages/spacelang/_spacelang_cpp.*.pyd
python benchmarks/profile_vm.py --repeat 9 --warmup 2
cp new.so  site-packages/spacelang/_spacelang_cpp.*.pyd
python benchmarks/profile_vm.py --repeat 9 --warmup 2
```

Check the extension really changed before trusting a result: `pip install -e .`
does not always recompile, and a stale `.pyd` makes a real change look like a
non-change.

## Test status at this commit

`318 passed, 8 skipped, 1 failed, 46 errors`. The failure
(`tests/test_opt_sp.py::test_server_background_cli_start_and_stop`) and all 46
errors come from the local sandbox denying writes under `%TEMP%`; they reproduce
unchanged with the previously installed extension and are unrelated to the
native engine. `tests/test_vm_cpp.py` and `tests/test_differential.py` pass in
full (99 tests).

## Not covered, and next levers

- **GCC/Clang computed goto** — one CI job on Linux would close this.
- **Cell access is now the hot path.** A read of a cell local costs two
  attribute operations (`initialized`, then `value`) and a write costs two more.
  `LOAD_LOCAL`/`STORE_LOCAL` also still type-check every local. A per-frame
  slot-kind flag would remove the check, and reading the instance `__dict__`
  directly would halve the attribute cost — both trade a little safety for speed
  and should be measured against the parity tests, not assumed.
- **`lists` and `modules` did not move** across either pass. If they matter,
  they need their own investigation (container mutation and method dispatch),
  not another sweep over the dispatch loop.
- **The baseline is recorded but not enforced.** `benchmarks/baselines/` holds a
  snapshot per platform and the perf workflow uploads one per run, so a
  regression can be spotted and bisected. Nothing fails the build yet: a hard
  threshold on a shared runner would mostly measure the runner. Turning this
  into a gate needs stable timings first.

---

## Third pass (`51cb72c` — v1 Core IR & stateless C++17 VM)

Measured 2026-12-11 on Windows x64, CPython 3.13, MinGW-w64 UCRT64 GCC (`-O2 -std=c++17 -Wall -Wextra`, **computed-goto** dispatch enabled), comparing `87a148c` (v0 / `0.2.5` baseline) against `51cb72c` (3 uncontended invocations, median C++ `ns/instr`):

| program | instrs | `87a148c` (ns/instr) | `51cb72c` median (ns/instr) | speedup vs `87a148c` | speedup vs Python VM |
| --- | ---: | ---: | ---: | ---: | ---: |
| `arithmetic` | 180,007 | 10.9 | **7.2** | `1.51x` | `97.4x` (peak `100.7x`) |
| `calls` | 62,005 | 7.7 | **7.4** | `1.04x` | `112.2x–114.7x` |
| `strings` | 21,009 | 30.1 | **23.6** | `1.28x` | `32.2x–34.6x` |
| `lists` | 21,010 | 29.4 | **8.9** | `3.30x` | `92.8x–95.3x` |
| `modules` | 18,011 | 28.6 | **13.9** | `2.06x` | `57.0x–58.0x` |
| `closure` | 32,020 | 24.6 | **16.2** | `1.52x` | `51.4x–54.7x` |
| `higher-order` | 30,022 | 30.9 | **17.1** | `1.81x` | `50.9x–60.0x` |

### What changed in `51cb72c`

- **Flat 24-byte `Instr`** (`csrc/ir.hpp`) replacing heap-allocated `std::vector<int64_t> args`, with side-table `extra_args_` for rare >2-operand ops (`MAKE_CLOSURE`, `CALL_BUILTIN_KW`).
- **Load-time `PUSH_STR` constant pool** and **dense 0-based `std::vector` tables** for interned names, functions, and builtins (`0..30`, capped at 65,536 with sparse fallback).
- **PEP 590 Vectorcall** (`PyObject_Vectorcall` and `PyObject_VectorcallMethod` with a reserved `buf[0]` scratch slot for `PY_VECTORCALL_ARGUMENTS_OFFSET`) on `CALL_BUILTIN`, `CALL_METHOD`, and positional `CALL_OBJ` — directly addressing the `lists` and `modules` bottlenecks noted above.
- **Direct `PyList_CheckExact`/`PyTuple_CheckExact` indexing**, zero-refcount `FOR_ITER`, and a zero-dict/zero-box positional `CALL_OBJ` closure fast path paired with `__slots__` on `Cell` and `Closure` (`spacelang/vm_py.py`).

---

## Fourth pass (`97b0003` — C++20 Core, `spacelang.std`, `@spacelang.jit`, `.sp` Lexer & `spc_aot`)

Measured 2026-12-16 on Windows x64, CPython 3.13.2, MinGW-w64 UCRT64 GCC 14.2.0 (`-O2 -std=c++20 -Wall -Wextra`, 0 warnings), covering Milestones 1–5 (`sp::Rc<T>` 16-byte `sp::Value`, `spacelang.std`, `@spacelang.jit`, unboxed containers & local `[val] * n` fast path, native `.sp` lexer, and native C++20 AOT self-hosting).

### 1. Native C++20 `.sp` whitespace lexer (`_spacelang_std.tokenize_sp`)

Input: compiled `native/spc.sp` (`497,652` bytes, `16,549` tokens; 100% token- and `LexError`-identical between Stage 0 pure Python and native C++20):

| Backend | Median time | Throughput | Speedup |
| --- | ---: | ---: | ---: |
| Stage 0 pure Python (`SPACELANG_DISABLE_NATIVE=1`) | 12.47 ms | 38.1 MB/s | `1.0x` |
| Native C++20 `_spacelang_std.tokenize_sp` (`sp::std_k::lex_sp_ascii`) | **0.79 ms** | **599.4 MB/s** | **`15.8x`** |

### 2. `@spacelang.jit` kernels vs. CPython 3.13 (`benchmarks/profile_std_jit.py --rounds 3`)

Median of 3 timed rounds after warmup (`int_mode="checked-i64"`, `bounds_check=True`, sound automatic BCE active, exact result parity verified against CPython):

| Benchmark | Unboxing / BCE diagnostics | CPython 3.13 (ms) | `@spacelang.jit` (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| `dot_loop_100k` | `FloatArray` (2 unboxed bufs, `bce_active=True`) | 3.170 | **0.114** | **`27.9x`** |
| `owned_int_array_100k` | Local `IntArray(n, 1)` + `std.sum` (1 unboxed buf, `bce_active=True`) | 4.095 | **0.431** | **`9.5x`** |
| `sieve_primes_200k` | Local `[1] * (n + 1)` (`LIST_I64` + direct pointer loop, `bce_active=True`) | 10.755 | **1.070** | **`10.1x`** |
| `float_dp_smooth_100k` | Local `[0.5] * n` (`LIST_F64`, `bce_active=True`) | 4.986 | **0.612** | **`8.1x`** |

### 3. Native C++20 AOT self-hosting (`spc_aot.exe` vs. interpreted `compiler2.exe`)

Compiling `native/spc.py` to `.sp` v2 (`512,939` bytes, SHA-256 `0cf4a3ccb283abb5755ba56a8c0d1255bfeb36011d4f9c769d7a0f8af5ca01db`, `spc2.sp == spc3.sp == spc_aot.sp`, zero Python at runtime). Warm median of 5 consecutive runs (avoiding Windows Defender's one-time first-launch AV scan on a newly linked executable):

| Compiler binary | Runtime | Warm median (5 runs) | Output parity | Speedup |
| --- | --- | ---: | --- | ---: |
| `compiler2.exe` (`native/spvm.cpp`, C++17 interpreter) | Interpreted `.sp` VM | 347.1 ms | `512,939` B (`spc3.sp`) | `1.0x` |
| `spc_aot.exe` (`spacelang aot --target=standalone --std=c++20`) | Compiled native C++20 (`sp::Rc<T>`) | **170.1 ms** *(81.2 ms unloaded)* | `512,939` B (`spc_aot.sp`, byte-identical) | **`2.04x`** |

### What changed in M1–M5 (`4b8b42d`..`97b0003`)

- **Core C++20 modernization** (`CMakeLists.txt`, `csrc/`, `native/aot_runtime_standalone.hpp`, `spacelang/aot/`): upgraded Core runtime, extensions, AOT backends, and 4 GoogleTest suites (`tests/cpp/`) to portable C++20 (`std::span`, `<bit>`, `[[likely]]`/`[[unlikely]]`), while keeping `native/spvm.cpp` on C++17.
- **Intrusive `sp::Rc<T>` & 16-byte `sp::Value`** (`native/aot_runtime_standalone.hpp`): halved standalone `Value` size from 32 B to 16 B, eliminated atomic refcount bus locks, and replaced the `weak_ptr` registry with an $O(1)$ intrusive doubly-linked teardown cycle-breaker.
- **First-class `spacelang.std` & `@spacelang.jit`** (`csrc/std_kernels.hpp`, `csrc/std_binding.cpp`, `spacelang/std/`, `spacelang/jit.py`): contiguous `IntArray`/`FloatArray`/`ByteBuffer` with ~2 ns `PyCapsule` unboxing, PEP 3118 fallback, `export_count` view safety, sound automatic BCE, first-class unboxed owned containers across functions, zero-cost local `[val] * n` (`LIST_I64`/`LIST_F64`) promotion, and `checked-i64` overflow fallback with `JitMutationGuard`.
- **Dogfooding & native self-hosting** (`spacelang/lexer.py`, `tools/bootstrap_check.py --aot`): native C++20 `.sp` lexer (`_spacelang_std.tokenize_sp`) and standalone AOT `__argv__`/`__file__`/binary `open()` enabling byte-identical `spc_aot` self-hosting.

### Reproduce pass 4

```bash
python benchmarks/profile_std_jit.py --rounds 3
python tools/bootstrap_check.py --skip-determinism --aot
```

For API details, unboxing rules, and Stage 0 fallback flags (`SPACELANG_DISABLE_NATIVE=1`), see [JIT_AND_STD.md](JIT_AND_STD.md).

---

## Fifth pass (`feat/wasm-studio-and-bigint` — WebAssembly `/studio` VM & Standalone BigInt)

Measured 2026-12-16 on Windows x64, Node.js v22, Emscripten 7.0.5 (`-O3 -std=c++20 -fwasm-exceptions`), comparing SpaceLang's unified C++20 WebAssembly VM (`csrc/sp_standalone_vm.hpp` + `csrc/sp_bigint.hpp` + `native/aot_runtime_standalone.hpp`) against Pyodide 0.26.2 (`vm_py.py`) via `node benchmarks/profile_wasm_vs_pyodide.mjs`.

### 1. Payload size, cold start, and Worker abort latency

| Metric | Pyodide 0.26.2 (`vm_py.py`) | SpaceLang Wasm VM | Improvement |
| --- | ---: | ---: | ---: |
| Browser payload footprint | 13,457 KB raw | **650.2 KB raw (231.2 KB gzip)** | **`20.7x` smaller raw (`~58x` gzip)** |
| Cold initialization (`load` -> ready) | 1,103.2 ms | **8.63 ms** | **`127.8x` faster** |
| Infinite-loop abort (`worker.terminate()`) | Blocked main thread | **2.64 ms** (off-main-thread Worker) | Instant UI responsiveness |

### 2. Execution speed (`Wasm VM` vs. `Pyodide`, 100% identical stdout)

| Workload | Steps | Pyodide (ms) | Wasm VM (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `loop_arith_50k` (50k-iteration `.sp` loop) | 1,650,028 | 2,011.61 | **15.40** | **`130.7x`** |
| `bigint_fib_500` (`fib(500)` + `math.factorial(200)`) | 5,525 | 8.81 | **0.75** | **`11.7x`** |
| `std_intarray_dot_sort_5k` (`IntArray(5000)` + `sort` + `dot` + `sum`) | 105,034 | 188.29 | **2.38** | **`79.1x`** |

### Reproduce pass 5

```bash
python tools/build_wasm.py
python tools/build_wasm.py --check --strict-sources
node tests/wasm_smoke.mjs
node benchmarks/profile_wasm_vs_pyodide.mjs
```



