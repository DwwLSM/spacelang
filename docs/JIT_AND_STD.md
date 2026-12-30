# `@spacelang.jit`, `spacelang.std`, and C++20 AOT Guide

This guide documents SpaceLang's native acceleration stack:

- **`@spacelang.jit`** — a drop-in, LLVM-free C++20 AOT function accelerator for Python with automatic `int64` overflow fallback and content-addressed disk caching.
- **`spacelang.std`** — contiguous typed containers (`IntArray`, `FloatArray`, `ByteBuffer`), zero-copy views, `FastRng`, bit/math/slice kernels, and the native `.sp` lexer (`_spacelang_std.tokenize_sp`), with 1:1 pure-Python fallback parity.
- **`spacelang.std.hints`** — opt-in, zero-side-effect compiler hints (`likely`, `unlikely`, `unroll`) and pure-Python transparent immutability contracts (`unmut[T]`, `mut[T]`, `freeze(expr)`).
- **C++20 AOT (`spacelang aot`)** — compiling SpaceLang Core IR (`.sp`, `.spasm`, `.py`) to standalone zero-Python native executables or CPython extension modules (`--target=pyext`), including native self-hosting (`tools/bootstrap_check.py --aot`).

All features below preserve SpaceLang's compact 49-opcode Core IR (`.sp` v2) and follow the Core vs. Shell architecture, portable C++20 baseline, and Invariant Contracts defined in [ENGINEERING_PRINCIPLES.md](ENGINEERING_PRINCIPLES.md).

## Contents

1. [Quick start](#quick-start)
2. [`@spacelang.jit` reference](#spacelangjit-reference)
3. [`spacelang.std` reference](#spacelangstd-reference)
4. [`spacelang.std.hints` reference](#spacelangstdhints-reference)
5. [Performance model and unboxing rules](#performance-model-and-unboxing-rules)
6. [Standalone and `pyext` C++20 AOT](#standalone-and-pyext-c20-aot)
7. [Environment variables and Stage 0 fallback](#environment-variables-and-stage-0-fallback)

---

## Quick start

```python
from spacelang import jit
from spacelang import std
from spacelang.std import FloatArray, IntArray

@jit
def weighted_dot(a: FloatArray, b: FloatArray) -> float:
    acc = 0.0
    for i in range(len(a)):
        acc = acc + a[i] * b[i]
    return acc

xs = FloatArray(100_000, 1.5)
ys = FloatArray(100_000, 2.0)
print(weighted_dot(xs, ys))          # 300000.0 (compiled C++20 hot loop)
print(weighted_dot.report()["bce_active"])  # True (bounds checks elided)
```

For quick local numerical scratchpads inside a single function, `[val] * n` also unboxes automatically without changing Python syntax:

```python
@jit
def count_primes(n: int) -> int:
    is_prime = [1] * (n + 1)
    is_prime[0] = 0
    is_prime[1] = 0
    p = 2
    while p * p <= n:
        if is_prime[p]:
            j = p * p
            while j <= n:
                is_prime[j] = 0
                j = j + p
        p = p + 1
    total = 0
    for v in is_prime:
        total = total + v
    return total
```

---

## `@spacelang.jit` reference

Import via `from spacelang import jit` or `from spacelang.jit import jit`. Both `@jit` and `@jit(...)` forms are supported.

### Decorator options

| Parameter | Default | Accepted values | Behavior |
| --- | --- | --- | --- |
| `int_mode` | `"checked-i64"` | `"checked-i64"`, `"checked"`, `"fast-i64"` | Integer arithmetic semantics (see below). |
| `bounds_check` | `True` | `bool` | Enforce index bounds checks on typed buffers/lists. Sound automatic BCE still eliminates proven-safe checks when `True`; setting `False` skips remaining runtime buffer bounds checks (escape hatch). |
| `lazy` | `True` | `bool` | Compile on first call (or on `fn.report()` / `fn.inspect_cpp()` when fully annotated). Set `lazy=False` to compile eagerly at decoration time when parameter annotations are present. |
| `opt_level` | `2` | `0`, `1`, `2`, `3` | Downstream C++ compiler optimization level (`-O0`..`-O3`; MSVC `/Od` or `/O2`). |
| `std` | `"c++20"` | `"c++20"`, `"c++23"` | C++ standard passed to the compiler (`-std=c++20`/`c++23`, MSVC `/std:c++20`/`/std:c++latest`). |
| `strict` | `False` | `bool` | If `True` (or `SPACELANG_JIT_STRICT=1`), raise `AOTError` when the native C++ toolchain is unavailable instead of falling back to pure Python. |
| `fallback` | `"warn"` | `"warn"`, `"silent"` | Emit a `UserWarning` once when falling back to pure Python due to a missing toolchain or `SPACELANG_DISABLE_NATIVE=1`, or fall back silently. |
| `source` | `None` | `str \| None` | Explicit function source string when `inspect.getsource(fn)` is unavailable (e.g. `exec`-defined functions). |
| `cache_dir` | `None` | `str \| Path \| None` | Override the user-private content-addressed disk cache directory. |
| `cxx` | `None` | `str \| None` | Explicit C++ compiler executable (overrides `$CXX` and `PATH` discovery). |

### Integer modes and the `checked-i64` overflow contract

- **`"checked-i64"` (default):** Runs unboxed 64-bit signed integer math (`int64_t`) with overflow checking.
  - **Pure functions & local-only mutations:** If an intermediate integer overflows signed 64-bit range (`[-2^63, 2^63 - 1]`), the native extension returns an internal sentinel and `@jit` transparently re-executes the original pure-Python function, preserving exact arbitrary-precision Python `int` results. Functions that only mutate locally constructed `IntArray` / `FloatArray` / `ByteBuffer` / `[val] * n` scratchpads still fall back cleanly because caller state is untouched.
  - **Post-mutation & side-effect overflow contract:** Once a `@jit` invocation produces an observable side effect or writes into caller-visible mutable state (caller typed buffers/views, Python `list`/`dict`/attribute/slice mutations, `print()`/I/O, or dynamic `ANY` calls — tracked across helper calls via an RAII `JitMutationGuard`), silent re-execution would double-apply side effects or leave partial corruption. If an `int64` overflow occurs *after* such a side effect, `@jit` raises `OverflowError` explicitly instead of silently re-running. When overflowing *before* any side effect inside a `try/finally`, native `finally` unwinding is skipped so pure-Python fallback runs `finally` exactly once.
- **`"checked"`:** Keeps `int` parameters and arithmetic on boxed arbitrary-precision CPython integers (`PyObject*`) with no overflow fallback needed.
- **`"fast-i64"`:** Unboxed `int64_t` math without overflow checks (wrapping / C++ signed-int fast path; use only when domain bounds are guaranteed).

### Failure contract (Decision D2)

`@spacelang.jit` strictly separates **environment unavailability** from **invalid user code**:

| Condition | Default (`strict=False`) | Strict (`strict=True` or `SPACELANG_JIT_STRICT=1`) |
| --- | --- | --- |
| Missing C++20 compiler, `SPACELANG_DISABLE_NATIVE=1`, or Pyodide/Wasm | Falls back to pure Python (`fallback="warn"` warns once; `fallback="silent"` is quiet) | Raises `AOTError` |
| Unsupported Python syntax, `*args`, `**kwargs`, keyword-only params, `global`, `nonlocal`, invalid options, or unparseable source | **Always raises `AOTError`** | **Always raises `AOTError`** |

### Type specialization, PEP 3118 interop, and disk caching

- **Static annotations:** Annotating all parameters with `int`, `float`, `bool`, `IntArray`/`IntView`, `FloatArray`/`FloatView`, or `ByteBuffer`/`ByteView`/`bytes`/`bytearray` (including stringified annotations under `from __future__ import annotations`) enables a zero-classification fixed dispatch path.
- **Dynamic specialization:** Unannotated or partially annotated functions specialize lazily on observed argument types up to `_MAX_SPECIALIZATIONS = 8` signatures before widening new combinations to `ValType.ANY`.
- **~2 ns `PyCapsule` unboxing + PEP 3118 fallback & scoped export locks:** `IntArray`, `FloatArray`, `ByteBuffer`, and their views unbox via `spacelang._spacelang_std._C_API` (`PyCapsule`, ABI v2 with `struct_size` + `acquire_export`/`release_export`) in ~2 ns with zero cross-DLL linking. Any other C-contiguous PEP 3118 buffer (`memoryview`, `array.array`, `bytes`, `bytearray`, NumPy `ndarray`) with format `q`/`l` (8-byte signed int), `d` (`float64`), or `B` (`uint8`) unboxes automatically through the buffer protocol. Around BCE and unboxed pointer loops, a scoped `SpExportGuard` pins `export_count` so re-entrant callbacks cannot reallocate the buffer mid-loop while still permitting normal `.append()`/`.pop()` outside those loops.
- **Identity-based (`is`) intrinsic resolution & compile-time `const_globals` freezing:** References to `spacelang.std`, `spacelang.std.hints`, and `math` (`sqrt`, `sin`, `cos`, `tan`, `fabs`, `exp`, `log`, `floor`, `ceil`) are resolved by Python object identity at decoration time, so module aliases (`import spacelang.std as s`, `from spacelang.std import popcount as pc`) lower to direct C++ intrinsics without fragile name matching. Read-only scalar module globals (`int`, `float` including `inf`/`nan`, `bool`) and constant closure values are **frozen by value at decoration time** into `const_globals` so inner loops stay unboxed and vectorizable; mutating a module global later does not alter an already-decorated `@jit` function (pass mutable values as parameters instead).
- **Recursion guard, cooperative `SIGINT` polling, thread safety & wheel header bundling:** Recursive call-graph SCCs and functions with indirect calls enforce a thread-local recursion limit (`RecursionError`, preventing C++ stack overflow), and hot loops poll `PyErr_CheckSignals()` on an `[[unlikely]]` cold path every `2^20` iterations so `Ctrl-C` (`KeyboardInterrupt`) interrupts tight loops cleanly without hurting auto-vectorization. Per-function and per-cache-key locks make concurrent compilation thread-safe, cached binaries are verified with `os.lstat` before loading, and installed wheels bundle the C++20 runtime headers under `spacelang/_include/` so `@jit` and `spacelang aot` work outside the source repository.

### Inspection: `fn.report()` and `fn.inspect_cpp()`

Every `@jit`-decorated function (`JITFunction`) exposes two transparency helpers:

- **`fn.report(signature=None) -> dict`** — returns structured diagnostics without reading generated C++:
  - Status & build: `name`, `compiled`, `fallback`, `fallback_reason`, `int_mode`, `bounds_check`, `signature`, `return_type`, `unboxed`, `cache_hit`, `compile_seconds`, `compiler`, `warnings`, `specializations`.
  - Optimization & unboxing: `unboxed_range_loops`, `unboxed_buf_loops`, `unboxed_buffers`, `unboxed_lists`, `unboxed_list_slots`, `list_demotions`, `bce_elided_count`, `bce_active`, `bce_notes`, `unmut_params`, `unmut_locals`, `alias_guard_active`, `readonly_pure`, `intrinsics`, `const_globals`, `boxed_locals`.
- **`fn.inspect_cpp(signature=None) -> str`** — returns the exact generated C++20 source for the compiled specialization (or raises `AOTError` if running in fallback or not yet compiled). Pass `signature=("int64", "float_buf")` (or a `ValType` tuple) when inspecting a specific dynamic specialization.

---

## `spacelang.std` reference

`spacelang.std` provides native C++20 contiguous containers, views, PRNG, and numeric/bit kernels via `spacelang._spacelang_std` (`csrc/std_binding.cpp` + `csrc/std_kernels.hpp`), with a 1:1 semantic pure-Python fallback (`spacelang/std/_pyfallback.py`) used in Pyodide or when `SPACELANG_DISABLE_NATIVE=1`.

Check `spacelang.std.USING_NATIVE` to see whether the native C++20 extension is active.

### Typed contiguous containers

| Type | Element storage | Constructors |
| --- | --- | --- |
| `IntArray` | Contiguous `int64_t` | `IntArray()`, `IntArray(n)`, `IntArray(n, fill_value)`, `IntArray(iterable)` |
| `FloatArray` | Contiguous `double` | `FloatArray()`, `FloatArray(n)`, `FloatArray(n, fill_value)`, `FloatArray(iterable)` |
| `ByteBuffer` | Contiguous `uint8_t` | `ByteBuffer()`, `ByteBuffer(n)`, `ByteBuffer(n, fill_value)`, `ByteBuffer(iterable)` |

**Common operations on all three containers:**

- Sequence protocol: `len(a)`, `a[i]`, `a[i] = v`, `a[start:stop:step]` (returns a new owned array), slice assignment `a[start:stop] = seq`, iteration (`for x in a:`), equality (`==` against same-kind array or view).
- Methods: `append(value)`, `extend(iterable)`, `pop(index=-1)`, `clear()`, `resize(new_len[, fill_value])`, `copy()`, `fill(value)`, `sort()`, `to_list()`.
- `ByteBuffer` also exposes `to_bytes() -> bytes`.
- Native PEP 3118 buffer protocol support (`memoryview(a)`).

### Zero-copy views and `export_count` safety

```python
from spacelang.std import IntArray, view, sum as std_sum

buf = IntArray([10, 20, 30, 40, 50])
v = view(buf, 1, 4)        # IntView([20, 30, 40]) — zero copy
v[0] = 25                  # mutates buf[1] in place
assert std_sum(v) == 95
```

- `view(arr, start=0, stop=None)` returns `IntView`, `FloatView`, or `ByteView` (and accepts an existing view to sub-slice without copying).
- Views support `len`, indexing/item assignment, slicing (returns a new owned array copy), iteration, `==`, `fill(value)`, `sort()`, `to_list()`, and `to_bytes()` (`ByteView`).
- **Memory safety invariant (`export_count`):** Every live `IntView`/`FloatView`/`ByteView` and every live PEP 3118 `memoryview` increments the owner container's `export_count`. While `export_count > 0`, any capacity-mutating operation (`append`, `extend`, `pop`, `clear`, `resize`, or size-changing slice assignment) raises `BufferError` — preventing dangling pointers / use-after-free across active views.

### Slice kernels

All slice kernels operate directly on `IntArray`/`FloatArray`/`ByteBuffer` and their views (`IntView`/`FloatView`/`ByteView`) via C++20 `std::span` loops:

| Function | Accepted types | Behavior |
| --- | --- | --- |
| `sum(arr)` | Int, Float, Byte arrays/views | Exact sum (`int64` / `double` / integer byte sum). |
| `dot(a, b)` | Two Int or two Float arrays/views | Equal-length dot product (`ValueError` on length mismatch). |
| `min(arr)` / `max(arr)` | Int, Float, Byte arrays/views | Minimum / maximum element (`ValueError` on empty). |
| `argmin(arr)` / `argmax(arr)` | Int, Float, Byte arrays/views | Index of first minimum / maximum (`ValueError` on empty). |
| `sort(arr)` | Int, Float, Byte arrays/views | In-place ascending sort (`FloatArray`/`FloatView` partition `NaN` values to the tail for deterministic total ordering). |
| `lower_bound(arr, target)` | Int, Float, Byte arrays/views | Binary search returning first index `i` with `arr[i] >= target`. |
| `prefix_sum(arr)` | Int or Float arrays/views | Returns a new `IntArray` or `FloatArray` of inclusive prefix sums. |
| `fill(arr, value)` | Int, Float, Byte arrays/views | In-place fill with `value`. |

### Bit, integer, and PRNG primitives

| Symbol | Behavior | Domain / Error contract |
| --- | --- | --- |
| `popcount(x)` | Population count (number of `1` bits). | Rejects `x < 0` with `ValueError`. |
| `clz(x)` | Count leading zeros in 64-bit unsigned word (`clz(0) == 64`). | Rejects `x < 0` with `ValueError`; `> 2^64 - 1` raises `OverflowError`. |
| `ctz(x)` | Count trailing zeros in 64-bit unsigned word (`ctz(0) == 64`). | Rejects `x < 0` with `ValueError`; `> 2^64 - 1` raises `OverflowError`. |
| `rotl64(x, shift)` / `rotr64(x, shift)` | 64-bit bitwise rotate left / right (shift masked mod 64). | Masks `x` to 64 bits; returns unsigned 64-bit `int`. |
| `gcd(a, b)` | Greatest common divisor of signed 64-bit integers. | Signed 64-bit inputs. |
| `isqrt(n)` | Floor integer square root. | Rejects `n < 0` with `ValueError`. |
| `powmod(base, exp, mod)` | Modular exponentiation `(base ** exp) % mod`. | Rejects `mod == 0` with `ValueError`; non-negative `exp`, `mod`. |
| `is_prime(n)` | Deterministic 64-bit Miller-Rabin primality test. | Returns `False` for `n < 2`; `> 2^64 - 1` raises `OverflowError`. |
| `FastRng(seed=0)` | Deterministic `xoshiro256**` PRNG seeded via SplitMix64 (bit-identical in C++20 and pure Python). | Methods: `reseed(seed)`, `next_u64()`, `next_f64()` (`[0.0, 1.0)`), `randint(lo, hi)` (inclusive signed 64-bit). |

> **Unsigned-domain contract:** `popcount`, `clz`, `ctz`, and `isqrt` intentionally reject negative integers with `ValueError` in both native C++20 and pure-Python fallback, avoiding ambiguity between Python's infinite-precision negative integers and fixed 64-bit two's-complement bit widths.

### Native C++20 `.sp` lexer (`_spacelang_std.tokenize_sp`)

`spacelang.lexer.tokenize(src)` automatically delegates to `_spacelang_std.tokenize_sp(src)` (`sp::std_k::lex_sp_ascii()` in `csrc/std_kernels.hpp`) when the native extension is loaded, accelerating `.sp` whitespace scanning by **~16×** (~600 MB/s on `spc.sp`) with identical `(value, line_no)` output and identical `LexError` diagnostics (line numbers, non-whitespace rejection, `MAX_LINE = 65535` check). Setting `SPACELANG_DISABLE_NATIVE=1` transparently switches back to the pure-Python lexer.

### Native C++20 `.sp` codec and `.spasm` assembler (`_spacelang_cpp`)

`csrc/binding.cpp` exposes the existing single-source C++20 header `csrc/sp_codec_asm.hpp` directly in `_spacelang_cpp`:

| Native export | Python fast-path caller |
| --- | --- |
| `assemble_spasm` | `spacelang.asm.assemble()` |
| `disassemble_spasm` | `spacelang.disasm.disassemble()` / `disasm()` |
| `encode_sp` | `spacelang.encoder.encode()` |
| `decode_sp` | `spacelang.decoder.decode()` |
| `strip_spasm_annotations` | `training.common.strip_spasm_annotations()` |
| `annotate_spasm` | native annotation consumers / tooling |

All Python callers try the native fast path automatically and fall back transparently to the pure-Python reference implementation when `_spacelang_cpp` is missing (pure-Python installs, Pyodide), `SPACELANG_DISABLE_NATIVE=1` is set, legacy v0 input raises `sp::LegacyV0Signal`, or the native path rejects an edge-case input so the reference path produces exact `ParseError` / `LexError` / `EncodingError` diagnostics. Output equivalence is pinned by `tests/test_codec_native_parity.py` across the repository `.sp` corpus, Wave 2 `BinOp 1..34`, BigInt literals, Unicode/UTF-8 edge cases, malformed inputs, and legacy v0 fixtures. A reproducible CPU micro-benchmark lives at `benchmarks/bench_codec_asm.py`.

---

## `spacelang.std.hints` reference

`spacelang.std.hints` provides opt-in branch/loop hints and transparent immutability contracts:

| Hint | Pure-Python behavior | SpaceLang frontend / C++20 AOT lowering |
| --- | --- | --- |
| `likely(cond)` | Returns `bool(cond)` | Emits `[[likely]]` branch attribute on the `if` path |
| `unlikely(cond)` | Returns `bool(cond)` | Emits `[[unlikely]]` branch attribute on the `if` path |
| `unroll(n)` | Returns `range(n)` | Emits an unroll pragma hint for small constant loop counts |
| `unmut[T]` | Generic `TypeAlias` to `typing.Annotated[T, "unmut"]` | Enforces binding & container immutability statically; feeds read-only guarantees into AOT/JIT |
| `mut[T]` | Generic `TypeAlias` to `typing.Annotated[T, "mut"]` | Optional symmetric write-intent qualifier; rejects passing `unmut` values to `mut` parameters |
| `freeze(expr)` | Zero-copy identity (`return expr`) | Transitions a locally constructed mutable value into an `unmut` binding with zero IR overhead |

### Immutability contracts (`unmut[T]`, `mut[T]`, `freeze()`)

Python bindings and containers remain mutable (`mut`) by default. When a multi-buffer `@jit` loop reads `src` while resizing `out` (`out.append(...)`), the compiler must normally disable bounds-check elimination (BCE) and refresh `src`'s `BufSpan` on every resize to remain safe against dynamic aliasing (`f(a, a)`). Declaring read-only intent with `unmut[T]` / `freeze()` unlocks static safety checks and alias-guarded C++20 optimizations without changing `.sp` v2 or any VM backend:

```python
from spacelang import jit
from spacelang.std import IntArray
from spacelang.std.hints import freeze, mut, unmut

@jit
def filter_pos(src: unmut[IntArray], out: mut[IntArray]) -> int:
    for x in src:
        if x > 0:
            out.append(x)
    return len(out)

@jit
def lut_filter(src: unmut[IntArray], out: mut[IntArray]) -> int:
    tbl = IntArray(64, 0)
    for k in range(64):
        tbl[k] = (k * 37 + 13) & 1023
    tbl = freeze(tbl)  # seals local buffer; zero runtime cost
    total = 0
    for i in range(len(src)):
        v = tbl[src[i] & 63]
        if (v & 31) == 0:
            out.append(v)
        total = total + v
    return total
```

- **Pure-Python & static type-checker transparency:** Under plain CPython, Pyodide, `SPACELANG_DISABLE_NATIVE=1`, and `from __future__ import annotations`, `unmut[T]` and `mut[T]` evaluate to `typing.Annotated[T, "unmut" | "mut"]`, preserve `typing.get_type_hints(..., include_extras=True)`, and resolve transparently to `T` in `mypy` and `pyright`.
- **Static frontend enforcement:** Rebinding an `unmut` variable (`=`, `+=`, `:=`, `for`, unpacking, `del`), mutating an `unmut` container (including via `alias = src` or `std.view(src, ...)`), calling mutating methods (`.append`, `.sort`, etc.) or `std.sort`/`std.fill`, or passing an `unmut` buffer to a `mut` parameter raises a line-attributed compile-time `ParseError` (`AOTError` in `@jit`). Uninitialized `x: unmut[int]` is rejected.
- **Sound AOT/JIT uplift & dynamic aliasing safety:**
  - Unlocks BCE, unboxed `for x in src:` iteration, hoisted `const T* SP_RESTRICT` loads, and skipped post-call `sp::refresh_buf_span(...)` on `unmut` buffers across mutating loops (`fn.report()["bce_active"] == True`, `fn.report()["alias_guard_active"] == True`).
  - Pure read-only buffer functions (`fn.report()["readonly_pure"] == True`) streamline `JitMutationGuard` while preserving full `checked-i64` overflow fallback.
  - At runtime, mixed `unmut` + `mut` functions run an $O(1)$ entry-point identity and byte-range overlap check (`sp::bufs_may_alias`) dispatching a `template <bool SpNoAlias>` fast path (`true`) vs. a checked, export-lock-free fallback (`false`) so `filter_pos(a, a)` and overlapping views (`view(a, 0, 4)`, `view(a, 1, 5)`) match CPython exactly with zero UB and no spurious `BufferError`.

**Usage rules (aligned with [ENGINEERING_PRINCIPLES.md](ENGINEERING_PRINCIPLES.md)):**

1. **Zero semantic side effects:** Hints and immutability qualifiers are completely transparent in pure Python, Pyodide, and all SpaceLang VM backends.
2. **Rely on the compiler by default:** SpaceLang's AOT lowering and downstream C++20 `-O2`/`-O3` compilers handle single-buffer BCE, vectorization, and inlining automatically — do not sprinkle hints speculatively.
3. **Measure first:** Apply `unmut[T]` / `freeze()` where read-only contracts clarify intent or unlock multi-buffer BCE/hoisting (verified via `fn.report()` and `benchmarks/profile_std_jit.py`), and apply `likely`/`unlikely`/`unroll` only on proven branch/loop hotspots.

---

## Performance model and unboxing rules

SpaceLang follows **Intent & Guarantees Over Mechanics**: declare contiguous typed containers at API boundaries, and let the compiler infer unboxed local loops and elide bounds checks automatically.

### 1. Explicit typed containers (`IntArray`, `FloatArray`, `ByteBuffer`) — first-class everywhere

`IntArray`, `FloatArray`, and `ByteBuffer` stay unboxed across **local variables, constructor calls, intra-module helper calls, and function return values** in both `standalone` (`sp::Rc<sp::IntArrayObj>`) and `pyext` / `@spacelang.jit` (`sp::BufSpan<T>` with full Rule-of-Five ownership):

- Direct `T*` indexing, `.append()`, `.pop()`, `.clear()`, `len()`, and direct pointer iteration (`for x in buf:`).
- No escape-analysis cliffs: returning an `IntArray` or passing it to a helper never forces boxing.
- In standalone AOT, heap objects use single-threaded intrusive reference counting (`sp::Rc<T>`) and a 16-byte `sp::Value`, with an $O(1)$ intrusive doubly-linked teardown cycle-breaker (`sp::break_all_cycles()`).

### 2. Zero-cost local `[val] * n` fast path (`LIST_I64` / `LIST_F64`)

For ergonomic local scratchpads inside a single function (sieves, DP tables, histograms), SpaceLang's type inference automatically promotes `[val] * n` and `n * [val]` into a stack-owned `std::vector<int64_t>` (`LIST_I64`) or `std::vector<double>` (`LIST_F64`) when all of the following hold:

- **Strictly local, non-escaping, non-aliased:** Never returned, stored in globals/closures/outer containers, assigned to another variable, or passed to arbitrary functions (only `len(a)` and safe `for x in a:` loops).
- **Homogeneous scalar element type:** Initialized with an `int64` (`LIST_I64`) or `float64` (`LIST_F64`) expression; `bool` stays boxed, and storing an `int64` into a `LIST_F64` conservatively demotes to `ANY`.
- **Supported operations:** `a[i]`, `a[i] = v`, `len(a)`, resize-free `for x in a:`, `a.append(v)`, 0-arg `a.pop()`, and `a.clear()`. (1-arg `a.pop(i)` or other methods demote conservatively to `ANY`; negative `n` clamps to an empty vector just like Python.)

Whenever a local `[val] * n` cannot stay unboxed (for example, because it is returned or passed to another function), `fn.report()["list_demotions"]` records the exact reason and suggests switching to `IntArray(n, val)` or `FloatArray(n, val)`.

### 3. Sound automatic bounds-check elimination (BCE)

When `bounds_check=True` (the default), the AOT type/loop analyzer elides runtime bounds checks (`bce_elided_count` / `bce_active` in `fn.report()`) for:

- Direct pointer loops `for x in seq:` over unboxed typed buffers or unboxed local lists proven resize-free in the loop body.
- Indexed loops `for i in range(len(seq)):`, `for i in range(c, len(seq)):`, `for i in range(len(seq) - k):`, and `for i in range(n):` (where `seq` was constructed with length `n` and is proven non-resized and non-aliased in the loop body).

---

## Standalone and `pyext` C++20 AOT

Beyond `@spacelang.jit`, SpaceLang's AOT compiler (`spacelang/aot/`) compiles any supported `.py`, `.spasm`, `.sp`, or `.spz` program to native C++20/C++23 via the CLI or Python API.

### CLI usage

```bash
# Compile to a standalone zero-Python native executable (default: --target=standalone, --std=c++20)
spacelang aot program.py -o program.exe --int-mode checked --O 2

# Emit generated C++20 source alongside JSON optimization metrics
spacelang aot program.py --emit-cpp program.cpp --json

# Compile to a CPython extension module (.pyd / .so)
spacelang aot program.py --target pyext --int-mode fast-i64 -o mymod.pyd

# Compile-and-run any .sp/.spz directly via the cached AOT pyext engine
spacelang run program.sp --engine aot
```

Supported `spacelang aot` flags: `--target {standalone,pyext}`, `--int-mode {checked,checked-i64,fast-i64}`, `--std {c++20,c++23}`, `--O {0,1,2,3}`, `--emit-cpp PATH`, `-o/--output PATH`, `--format {auto,py,asm,sp,spz}`, `--no-optimize`, `--module-name NAME`, `--cxx PATH`, `--json`.

### Arbitrary-precision `BigInt` & unified `int_mode` in standalone AOT

Standalone C++20 AOT (`--target=standalone`) shares the same `int_mode` semantics as `pyext`:

- **`--int-mode=checked` (default):** Full arbitrary-precision Python integer semantics backed by `sp::BigInt` (`csrc/sp_bigint.hpp`). In-range 64-bit values stay on a zero-allocation `Tag::Int` fast path inside the 16-byte `sp::Value`, automatically promoting to `Tag::BigInt` on overflow (including `-INT64_MIN`, `abs(INT64_MIN)`, `INT64_MIN // -1`, shifts, `**`, and `math.factorial`) and demoting back when results fit in `int64_t`. Unified numeric hashing guarantees `a == b => hash(a) == hash(b)` across `bool`, `int`, `BigInt`, and exact integer-valued `float`. Unboxed `range` loops, `IntArray`/`FloatArray`/`ByteBuffer`, and BCE remain zero-cost.
- **`--int-mode=checked-i64`:** Bare unboxed `int64_t` scalar functions with runtime overflow checks (used by `tools/bootstrap_check.py --aot` for maximum standalone native speed).
- **`--int-mode=fast-i64`:** Bare unboxed wrapping 64-bit integers.

This exact same `sp::BigInt` + `aot_runtime_standalone.hpp` + `std_kernels.hpp` C++20 runtime also powers SpaceLang's 49-opcode WebAssembly VM (`csrc/sp_standalone_vm.hpp`) inside `/studio`.

### Python API

```python
from pathlib import Path
from spacelang import compile_py
from spacelang.aot import AOTOptions, build_aot

program = compile_py("s = 0\nfor i in range(100):\n    s = s + i\nprint(s)\n")
res = build_aot(
    program,
    AOTOptions(target="standalone", int_mode="checked", std="c++20", output_path=Path("out.exe")),
)
print(res.to_dict())
```

### Native AOT self-hosting (`spc_aot`)

Standalone C++20 AOT supports `__argv__`, `__file__`, and deterministic binary `open()` (`"r"`/`"w"`/`"a"` mapped to binary I/O matching `native/spvm.cpp`), allowing SpaceLang's self-hosted stage-1 compiler bytecode (`build/spc2.sp`) to be parsed and AOT-compiled directly into a native zero-Python executable (`spc_aot`):

```bash
python tools/bootstrap_check.py --aot
```

This verifies the three-way byte-identical fixed point **`spc2.sp == spc3.sp == spc_aot.sp`** (512,939 bytes) with zero Python at runtime and **~2.04×** warm compile speedup over the interpreted `native/spvm.cpp` compiler binary (`compiler2.exe`). See [SELFHOSTING.md](../SELFHOSTING.md) and [PERF.md](PERF.md) for measurements.

---

## Environment variables and Stage 0 fallback

| Environment variable | Effect |
| --- | --- |
| `SPACELANG_DISABLE_NATIVE=1` | Disables `_spacelang_std`, `_spacelang_cpp` codec fast paths (`asm`/`disasm`/`encoder`/`decoder`/annotation stripping), native `.sp` lexer acceleration, and native `@spacelang.jit` compilation, forcing Stage 0 pure-Python fallback everywhere with 1:1 semantic parity. |
| `SPACELANG_JIT_STRICT=1` | Forces `@spacelang.jit` to raise `AOTError` (instead of falling back) whenever a C++20 toolchain or native path is unavailable (useful in CI and benchmarks). |
| `SPACELANG_AOT_CACHE_DIR` | Overrides the default user-private disk cache directory for `@spacelang.jit` and `spacelang run --engine aot`. |
| `CXX` | Overrides automatic C++ compiler discovery (`g++`, `clang++`, `c++`, `cl`). |

### Related documentation

- [docs/ENGINEERING_PRINCIPLES.md](ENGINEERING_PRINCIPLES.md) — Core vs. Shell boundaries, portable C++20 baseline, and Invariant Contracts.
- [docs/PERF.md](PERF.md) — VM, `.sp` lexer, `@spacelang.jit`, and `spc_aot` benchmark passes and reproduction commands (`benchmarks/profile_std_jit.py`).
- [SELFHOSTING.md](../SELFHOSTING.md) — Self-hosted VM, standalone C++17 runner (`native/spvm.cpp`), 3-stage compiler fixed point, and `--aot` native `spc_aot`.
- [documentation.md](../documentation.md) — Full language, Core IR, VM, CLI, and OPT_SP reference.
