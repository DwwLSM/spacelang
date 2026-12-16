# SpaceLang Engineering Elegance Constitution

> **Guiding Thesis:** Elegance is not surface-level polish—it is **sinking complexity precisely into a stable Core** to achieve long-term anti-entropy and a high performance ceiling. Apply full rigor to Core modules and deliberate restraint to outer Shell code.

This document is the standing design specification for SpaceLang's Core runtimes, compiler passes, C++20 native extensions, and future milestones.

---

## 1. Five Core Principles

1. **Complexity Sinking:** Encapsulate intricate, error-prone mechanics inside foundational abstractions so upper-level call sites stay clean, linear, and declarative.
2. **Intent & Guarantees Over Mechanics:** Humans express *what* they want (computational intent) and *what holds true* (contiguous data layout, domain bounds, purity, runtime invariants); the compiler, type inference pass, and C++20 backend own execution mechanics and optimization (BCE, inlining, loop fusion, SIMD vectorization).
3. **Structural Elevation:** Resolve recurring pain points by elevating the data structure or architecture to eliminate accidental complexity at the root, rather than layering surface-level patches.
4. **Zero-Cost Aesthetics:** Serve both human readability and machine execution speed—high-level Core abstractions should compile down cleanly with minimal runtime overhead.
5. **Minimalism & Transparency:** Keep the Core compact (preserving SpaceLang's 49-opcode RISC Core IR discipline and `.sp` v2 self-hosting parity) and observable (`fn.report()`, `fn.inspect_cpp()`), keeping every underlying mechanism inspectable and traceable.

---

## 2. Scope Boundaries & Circuit Breakers

### 2.1 Physical Separation of Core vs. Shell

| Layer | Representative Modules | Standard |
|---|---|---|
| **Core** (high fan-in, low churn tolerance, hot-path execution) | `spacelang/ir.py`, `csrc/vm.{hpp,cpp}`, `csrc/lowering.cpp`, `csrc/sandbox.{hpp,cpp}`, `native/aot_runtime_standalone.hpp`, `csrc/aot_runtime_py.hpp`, `csrc/std_kernels.hpp`, `csrc/std_capi.hpp`, `csrc/std_binding.cpp`, `spacelang/aot/types.py`, `spacelang/aot/codegen_cpp.py`, `spacelang/jit.py` | Strictly enforce all Five Core Principles, portable C++20 discipline, and Three-Tier Invariant Contracts. |
| **Shell** (CLI glue, config parsing, scripts, studio UI, demos) | `spacelang/main.py`, `spacelang/cli_tools.py`, `spacelang/opt_sp/`, `tools/`, `benchmarks/`, `remotion/` | Prioritize clarity, directness, and delivery speed with zero unnecessary abstraction overhead. |

### 2.2 Hot/Cold Path Circuit Breaker (Transparency Before Zero-Cost)

- Favor **transparency and readability** on cold paths; pursue **zero-cost optimizations** only on profiler-verified hot paths.
- **Diagnostic Readability Red Line:** Whenever an abstraction produces unreadable Python stack traces or bloated C++ template compiler errors, simplify the implementation immediately.

### 2.3 Portable C++20 Core Subset

- SpaceLang's Core targets **C++20** (`-std=c++20` / `/std:c++20`) without dual C++17/C++20 `#ifdef` macro branches.
- Restrict Core C++20 usage to the universally supported portable subset across Linux `manylinux` (GCC 10+), macOS `universal2` (Apple Clang deployment targets), and Windows (MSVC 2022 / MinGW GCC):
  - **Use:** `<bit>` (`std::popcount`, `std::countl_zero`, `std::countr_zero`, `std::rotl`, `std::rotr`), `<span>` (`std::span`), `starts_with`/`ends_with`, `contains`, `[[likely]]`/`[[unlikely]]` on control-flow statements, `constexpr`, and `static_assert`.
  - **Avoid in Core:** `<format>`, `<ranges>`, `std::jthread`, and `std::to_chars(double)` (older macOS/libstdc++ deployment-target hazards or template-error bloat).
- Cross-DLL `PyCapsule` ABI headers (`csrc/std_capi.hpp`) stay strictly C-ABI (`T**`, `Py_ssize_t*`)—never pass `std::span` or STL types across extension boundaries.

### 2.4 Escape Hatches & 2× Time-Box

- Core abstractions provide clean, explicit escape hatches (`spacelang.std.hints`, `@jit(bounds_check=False)`, `int_mode="fast-i64"`, raw PEP 3118 buffer interop) scoped minimally with a brief inline rationale or benchmark note.
- **2× Time-Box:** If crafting an elegant abstraction takes more than **2×** the effort of a straightforward solution, ship the clean straightforward version with a targeted `TODO` and revisit only once it becomes a verified hotspot.

---

## 3. Three-Tier Invariant Contract (Invariant Docs)

Good code uses **types and names** to show *how to use it*, and **invariants** to show *what breaks if you change it*. Lock down Core assumptions in strict priority order:

1. **Tier 1 — Compile-Time Enforcement (Highest Priority):**
   Express constraints directly via the type system, ownership semantics, and `static_assert` (e.g., `static_assert(sizeof(sp::Value) == 16)`).
2. **Tier 2 — Runtime Assertions & Contract Tests (Second Priority):**
   Guard preconditions with runtime checks / `assert`, and pair every critical cross-module or memory-safety invariant with a focused regression test or ASan/UBSan test in CI (`tests/cpp/` + `tests/`).
3. **Tier 3 — Minimal 4-Part Invariant Header Comments (Fallback Contract):**
   Place a concise 4-section contract block at the top of Core modules and key data structures for assumptions that neither the compiler nor local assertions can express alone:
   - **State Invariants:** Conditions that remain true across all operations.
   - **Ownership & Boundaries:** Lifetime ownership and cross-module / cross-language caller preconditions (e.g., `PyCapsule` ABI, `export_count` resize guards).
   - **Concurrency & Complexity:** Thread-safety / GIL / non-atomic `Rc` assumptions, time/space complexity, and memory-layout dependencies.
   - **Why Not:** 1–2 sentences explaining why a seemingly simpler alternative was rejected, protecting against well-intentioned regressions.

---

## 4. Core IR 3-Tier Minimalism

Before proposing any change to SpaceLang's 49-opcode Core IR (`.sp` v2), evaluate solutions in strict tier order:

1. **Tier 1:** Frontend lowering (`spacelang/pyfront*.py`) or `spacelang.std` (`ModuleID.STD = 5`) AOT intrinsics.
2. **Tier 2:** Load-time `Exec-IR` superinstruction fusion (`csrc/lowering.cpp`).
3. **Tier 3:** A new Core IR opcode only with rigorous proof that Tiers 1 and 2 cannot achieve the required semantics or performance without violating `.sp` v2 self-hosting parity (`spc2.sp == spc3.sp`).
