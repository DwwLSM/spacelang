# SpaceLang Project Documentation

SpaceLang is a language implementation centered on `.sp` source. `.py` support is
an optional frontend that lowers `.py` syntax to `.sp`. The toolchain provides:

- A compiler that reads `.sp` source and produces `.sp` or executable artifacts.
- A bounded optional `.py` frontend.
- A human-readable assembly syntax.
- VM/runtime implementations that execute `.sp` artifacts.
- A peephole optimizer and tools to inspect, encode, compress, and run programs.

`.sp` is the SpaceLang source language. `.py` is an optional surface syntax lowered to `.sp`.
Supporting `.py` input does not make SpaceLang Python.

> **Audience:** students, instructors, contributors, and anyone evaluating the
> package. This guide describes the checked-in implementation and current
> behavior; it is not a promise of full Python compatibility.

## Contents

1. [Project at a glance](#project-at-a-glance)
2. [Learning goals and design](#learning-goals-and-design)
3. [Related work](#related-work)
4. [Quick start](#quick-start)
5. [Compiler and execution pipeline](#compiler-and-execution-pipeline)
6. [Python-subset reference](#python-subset-reference)
7. [Assembly language](#assembly-language)
8. [Internal compiler representation](#internal-compiler-representation)
9. [Instruction set reference](#instruction-set-reference)
10. [SpaceLang file format](#spacelang-file-format)
11. [Optimization](#optimization)
12. [Virtual machines](#virtual-machines)
13. [Builtins, imports, and safety](#builtins-imports-and-safety)
14. [Command-line reference](#command-line-reference)
15. [Python API reference](#python-api-reference)
16. [OPT_SP visual debugger](#opt_sp-visual-debugger)
17. [Benchmark and animation](#benchmark-and-animation)
18. [Tests, CI, and packaging](#tests-ci-and-packaging)
19. [Known limitations and extension ideas](#known-limitations-and-extension-ideas)
20. [Glossary](#glossary)

---

## Project at a glance

SpaceLang is a Python package and experimental language implementation created
to explore programming-language construction. It provides:

- A compiler for a deliberately limited subset of Python.
- A compact instruction model and stack-based instruction set.
- A `.sp` source representation with whitespace-token serialization; `.spz` is a gzip container.
- A Python reference VM used to execute `.sp` artifacts.
- A native C++20 virtual machine (`_spacelang_cpp`) and standard-kernel extension (`_spacelang_std`) exposed through pybind11 / the CPython C-API.
- A C++20 AOT compiler (`spacelang aot`, targeting standalone executables or CPython extensions), a drop-in `@spacelang.jit` function accelerator, and contiguous typed containers (`spacelang.std`).
- A peephole optimizer and tooling to inspect, encode, compress, run, and
  self-copy programs.
- An optional browser visualizer, benchmark, and introduction animation.

The package metadata names the distribution `spacelanguage` (version defined in
`pyproject.toml`) and the import package `spacelang`. The project requires Python
3.10 or later. PyPI provides prebuilt wheels for CPython 3.10–3.14 on x64
Windows, x86-64 and ARM64 Linux, and universal2 macOS (Intel and Apple Silicon).
Installing one of these wheels does not require a local compiler. Building the
native extension from source requires CMake 3.18 or later, a C++20-capable
compiler, and pybind11 (provided by the package build configuration).

For the legacy `.sp` v0 format (`0.1.0`–`0.2.5`) and its automatic lifting rules
into canonical v1 Core IR, see [LEGACY_V0.md](LEGACY_V0.md).

For SpaceLang's standing Core architecture standards (complexity sinking,
Core vs. Shell boundaries, portable C++20 subset, and Invariant Contracts),
see [docs/ENGINEERING_PRINCIPLES.md](docs/ENGINEERING_PRINCIPLES.md).

For `@spacelang.jit`, `spacelang.std` (`IntArray`, `FloatArray`, `ByteBuffer`,
views, kernels, native `.sp` lexer), `spacelang.std.hints`, and C++20 AOT
(`spacelang aot` and `spc_aot`), see [docs/JIT_AND_STD.md](docs/JIT_AND_STD.md)
and the benchmark records in [docs/PERF.md](docs/PERF.md).

The implementation is experimental. The compiler does not accept arbitrary
Python programs, and the native VM is not a drop-in replacement for the
reference engine in all environments or for all behavior.

## Learning goals and design

The codebase is useful as a course-project showcase because it connects
multiple layers that are often taught separately:

1. **Parsing source syntax** with Python's built-in `ast` module.
2. **Compiling syntax trees** into a custom instruction sequence.
3. **Representing programs** with explicit instructions, names, labels, and
   function metadata.
4. **Executing a stack machine**, including calls, local frames, closures, and
   control flow.
5. **Designing a serialized format** that can be inspected as whitespace.
6. **Building and integrating a native extension** with CMake and pybind11.
7. **Testing two implementations** against common cases and each other.
8. **Packaging and presenting software** with a CLI, web debugger, CI, and
   supplementary media.

### Design choices

- **A Python reference engine comes first.** The Python VM makes semantics and
  instruction behavior easier to inspect while the C++ implementation evolves.
- **The `.sp` representation has a readable assembly view.** Assembly makes instruction structure easier to inspect; it is not a replacement or alternative definition of `.sp` source.
- **The encoded file uses only spaces and newlines as token delimiters.** It
  demonstrates a custom serialization scheme, not an attempt to execute
  whitespace one character at a time.
- **The language subset is explicit.** Unsupported AST forms fail during
  compilation instead of being silently approximated.
- **The browser debugger uses Pyodide.** The local Python server supplies its
  static page and assets; program tracing is performed by Python running in the
  browser.
- **`.sp` is source.** The whitespace token format is one representation of `.sp`, not the definition of the language.
- **The `.py` frontend is optional sugar.** It lowers supported syntax to `.sp` and does not define the language identity.
- **The Python VM is a readable reference implementation.** It is not the compiler or the language core.
- **Assembly is a human-readable view.** It is not the `.sp` source language.

## Related work

Representing programs or hidden payloads exclusively with whitespace characters predates SpaceLang. Two key prior projects define the space this project sits in:

### Whitespace (Edwin Brady & Chris Morris, 2003)

**Whitespace**, created by Edwin Brady and Chris Morris (Durham University, 2003), is the canonical whitespace-only programming language. It defines a stack-and-heap virtual machine whose syntax uses only `space`, `tab`, and `linefeed`:

- Instructions are prefix-coded using an Instruction Modification Parameter (IMP) followed by command sequences of spaces, tabs, and linefeeds.
- Numbers and labels are encoded in binary (`space` = `0`, `tab` = `1`, `linefeed` = terminator), so integer size grows logarithmically with value.
- All non-whitespace characters are ignored as comments, allowing polyglot programs embedded inside visible source code.

### SNOW (Matthew Kwan, 1996)

**SNOW** (*Steganographic Nature Of Whitespace*, Matthew Kwan, 1996) encodes arbitrary binary messages in trailing spaces and tabs appended to lines of plain-text cover documents, using tab-delimited runs of 0–7 spaces (3 bits per group) with optional compression and encryption. SNOW is a steganographic data carrier rather than an executable programming language.

### How SpaceLang compares

| Dimension | Whitespace (2003) | SNOW (1996) | SpaceLang |
| --- | --- | --- | --- |
| **Primary goal** | Esoteric stack-based programming language | Whitespace steganography in cover text | End-to-end compiler, VM, bootstrap, and debugger toolkit |
| **Alphabet** | `space`, `tab`, `LF` (other chars ignored as comments) | Trailing `space` and `tab` appended to text lines | `space` and `LF`/`CRLF` only (non-whitespace rejected) |
| **Number / token encoding** | Binary (`space`/`tab`), logarithmic length | 3-bit space runs separated by tabs | Unary (`N` spaces per integer token; capped at `MAX_LINE = 65535`) |
| **High-level frontend** | None built in (third-party assemblers/compilers exist) | N/A (data encoder/decoder) | Built-in Python-subset compiler (`pyfront.py`), bidirectional `.spasm` assembler/disassembler, peephole optimizer |
| **Execution engines** | Reference Haskell interpreter (and community VMs) | N/A | Python reference VM, differentially tested `pybind11` C++20 VM, C++20 AOT compiler (`standalone`/`pyext`/`@spacelang.jit`), and standalone zero-Python C++17 VM (`native/spvm.cpp`) |
| **Self-hosting** | Not part of the original distribution | N/A | Depth-2 self-hosted VM (`bootstrap/sp_vm.sp`) and three-stage byte-identical compiler fixed point (`native/spc.py` / `compiler.exe`) |
| **Interactive tooling** | External / community tools | CLI only | Pyodide browser debugger (`OPT_SP`) and three-pane `/studio` with compiler-verified AI mirror sync |

### What SpaceLang adds beyond Whitespace

SpaceLang does not claim novelty for encoding instructions in whitespace; in fact, its unary space-count encoding is deliberately simpler and significantly larger per token than Whitespace's binary `{space, tab}` encoding (for instance, integer literals above `32767` exceed `MAX_LINE = 65535` unless transformed with `--compress-source`, while `.sp` v2 UTF-8 byte-encoding keeps every string payload byte within `0..255` spaces so full Unicode including CJK and astral emoji fits compactly). SpaceLang's contribution is the **full systems and developer-tooling pipeline** built around the format:

1. **Bounded Python-subset frontend and assembly tooling:** `spacelang/pyfront.py` compiles functions, closures, loops, collections, comprehensions, slicing, bitwise operations, and `*args`/`**kwargs` into a contiguous 49-opcode stack-machine Core IR (`0..48`, with `49` as the embedded name-table trailer and `[55, 2]` as the canonical v2 whitespace magic header with UTF-8 `PUSH_STR`; v1 `[55, 1]` and legacy v0 `.sp` files are automatically decoded/lifted), paired with a peephole optimizer (`peephole.py`), bidirectional mnemonic assembly (`.spasm`), and gzip container support (`.spz`).
2. **Multi-engine verification:** Differential test suites (`tests/test_differential.py`) cross-check the Python reference VM against the `pybind11` C++20 engine (`csrc/`) and C++20 AOT backends (`spacelang/aot/`), alongside a standalone Python-free C++17 runner (`native/spvm.cpp`).
3. **Verified runtime and compiler bootstrapping:** Both a self-hosted interpreter (`bootstrap/sp_vm.sp`, demonstrated to depth 2) and a standalone self-hosting compiler (`native/spc.py` embedded in `compiler.exe`) that reproduces itself to a byte-identical fixed point (`stage2 == stage3`).
4. **Browser-based visual debugging and verified sync:** The `OPT_SP` web debugger and `/studio` workspace run the reference toolchain in-browser via Pyodide, visualizing stacks, frames, and heap objects step by step and gating optional LLM-assisted Python mirror rewrites behind a two-tier verifier (exact instruction equality first, followed by sandboxed differential behavioral testing on generated inputs).

## Quick start

### Install from PyPI

For supported CPython and platform combinations, install the prebuilt wheel:

```bash
python -m pip install spacelanguage
```

### Install from a checkout

```bash
git clone https://github.com/DwwLSM/spacelang.git
cd spacelang
python -m pip install -e ".[dev]"
```

Editable installation builds the C++ extensions as part of package
installation, so a usable C++20 toolchain and CMake 3.18+ are required. The
same applies when installing from a source distribution or local checkout
without editable mode (`python -m pip install .`); supported PyPI wheel installs
do not need these build tools.

### Compile a Python-subset file

Create `hello.py`:

```python
def greet(name="world"):
    return f"Hello, {name}!"

print(greet())
```

Compile and run:

```bash
spacelang compile-py hello.py hello.sp
spacelang disasm hello.sp
spacelang run hello.sp
```

Expected output:

```text
Hello, world!
```

`compile-py` optimizes by default and embeds the program name table in the
output. `disasm` shows the decoded instructions. `run` prefers the native
engine when it is built and falls back to the Python reference VM otherwise;
`--engine py` and `--engine cpp` force one engine.

### Compile and execute in Python

```python
from spacelang.pyfront import compile_py
from spacelang.vm_py import VM

source = """
def square(value):
    return value * value

total = 0
for number in range(1, 5):
    total = total + square(number)
print(total)
"""

program = compile_py(source)
vm = VM(program)
vm.run()
```

This prints `30`. `compile_py` returns a `Program`; it does not run or
automatically optimize it. Apply `spacelang.optimize(program)` if you want to
use the optimizer in a Python script.

### Assemble directly

```python
from spacelang import assemble
from spacelang.vm_py import VM

program = assemble("""
PUSH_INT 20
PUSH_INT 22
OP 1
HALT
""")
assert VM(program).run() == 42
```

### Inspect an encoded program

```python
from spacelang import assemble, disassemble, encode, parse, tokenize

program = assemble("PUSH_INT 2\nPUSH_INT 3\nOP 1\nHALT\n")
encoded = encode(program)
decoded = parse(tokenize(encoded))
print(disassemble(decoded))
```

The core stages are individually callable, which is useful for classroom
demonstrations and experiments.

## Compiler and execution pipeline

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

`compiler.exe` is a compiler, not a VM or interpreter. `spvm.exe` and `sp_vm` are the VM/runtime implementations that execute `.sp`.

## Python-subset reference

The compiler uses Python's AST as a parser, then visits only supported nodes.
The list below summarizes supported constructs in this version. Some
constructs are supported only in combinations that the compiler knows how to
lower; a successful parse by Python itself does not imply SpaceLang support.

### Values and expressions

Supported values include:

- Integers, booleans, floating-point literals, strings, and `None`.
- Lists, tuples, dictionaries, and sets.
- Names, attribute reads, indexing, and slices.
- F-strings without format specifications; conversions are limited to default,
  `!s`, and `!r`.
- Conditional expressions (`a if test else b`).
- Unary plus (`+x`), unary minus (`-x`), bitwise invert (`~x`), and logical `not`.
- Boolean `and` and `or` (with short-circuit evaluation).
- Arithmetic: `+`, `-`, `*`, `/`, `%`, `//`, and `**`.
- Bitwise and set operators: `<<`, `>>`, `&`, `|`, and `^` (plus augmented
  assignments `<<=`, `>>=`, `&=`, `|=`, and `^=`).
- Comparisons: equality and ordering (including chained comparisons), membership
  (`in`, `not in`), and identity (`is`, `is not`).
- Assignment expressions / walrus operator (`:=`, `ast.NamedExpr`), preserving
  left-to-right order, short-circuiting (`False and (x := 1)` does not bind `x`),
  `global`/`nonlocal`/closure cell targets, and PEP 572 comprehension
  outer-scope binding (rebinding a comprehension iteration variable is rejected
  with `ParseError`).
- Anonymous functions (`lambda`, `ast.Lambda`), including default arguments
  (with enclosing-scope default capture), `*args`/`**kwargs`, nested closures
  (`lambda x: lambda y: x + y`), and `:=` scoped inside the lambda body.
- Calls, including supported positional and keyword argument binding, `*args`
  expansion, and `**kwargs` expansion.
- List, dictionary, and set comprehensions with synchronous iteration,
  name/unpacking targets, `if` filters, and PEP 572 walrus expressions.

Supported mutation and assignment includes assignment to names, attributes,
and indexes; supported augmented assignment (arithmetic and bitwise); unpacking
sequences; and slice assignment. Dictionary construction supports mapping
unpacking (`**mapping`), and dictionary comprehensions can use name or unpacking
loop targets.

### Statements and functions

- Expression statements, `pass`, and `return`.
- `if`/`else`, `while`, and synchronous `for` loops (including `else` clauses).
- `break` and `continue` within supported loops.
- Top-level and nested `def` functions, plus first-class top-level function
  values (`g = f`, `f is f`) and dynamic rebinding/redefinition (`f = 42` or
  conditional/redefined `def f`).
- Function decorators (`@dec`, stacked `@a @b`, parameterized `@dec(arg)`, and
  decorators returning non-callable values such as `@lambda f: 42`) on both
  module-level and nested functions. Decorators are lowered purely in the
  frontend (`spacelang/pyfront_desugar.py`) using CPython's evaluation order
  (top-down decorator evaluation → default arguments → bottom-up wrapper
  application), and decorated functions bypass static `CALL_USER` dispatch so
  both external calls and recursive self-calls (such as `@memoize def fib(n)`)
  invoke the decorated binding.
- Positional and keyword arguments, positional-only parameters (`/`),
  keyword-only parameters (`*`), default values, `*args`, and `**kwargs`.
- Captured variables in nested functions and `nonlocal` updates.
- `global` declarations.
- Supported `import` and `from ... import ...` forms for the fixed module
  table described in [Builtins, imports, and safety](#builtins-imports-and-safety).

Default expressions are compiled and evaluated at function definition time;
for nested functions and lambdas, defaults are captured when the closure is
created. Function-local names are determined statically. Argument binding is
implemented by SpaceLang, not by executing the function body as native Python.

### Important unsupported syntax

The current frontend is not full Python. Among the unsupported features are:

- Classes, class definitions, and async functions/syntax (`async def`, `await`).
- Structural pattern matching (`match`/`case`).
- Source-level `try`/`except`/`finally` and `with` statements.
- Generators, `yield`, generator expressions, and asynchronous iteration.
- Starred unpacking/targets in assignments, `for` loops, and comprehensions.
- Set unpacking.
- Explicit keyword arguments to methods (except dynamic call expressions such as
  chained calls or bound-method calls).
- F-string format specifications and conversions other than the limited forms
  above.

The IR contains exception-related operations (`TRY`, `END_TRY`, `RAISE`), but
that does not imply that the Python frontend compiles Python `try`/`except`
statements. Compilation errors are preferable to silently producing a different
program.

## Assembly language

Assembly is line-oriented, with one mnemonic instruction per line. A typical
canonical v1 program is:

```text
PUSH_INT 2
PUSH_INT 3
OP 1
CALL_BUILTIN 0 1
STACK 3
HALT
```

`CALL_BUILTIN 0 1` invokes builtin ID 0 (`print`) with one positional argument.
`STACK 3` drops the return value produced by the builtin. `HALT` ends the
program.

The assembler supports the canonical v1 mnemonics in the instruction table
below, plus legacy v0 aliases (such as `CALL`, `CALL_KW`, `LOAD_ARG`, and the
five `MAKE_CLOSURE*` variants) lifted via `spacelang/compat_v0.py` (mixing v0
and v1 mnemonics in the same file is rejected; see [LEGACY_V0.md](LEGACY_V0.md)).
`.label` marks a jump destination; `.name` associates source-level names with
numeric IDs; `.enddef` closes a function definition region. These are assembler
conveniences and do not have opcode IDs.

Jump targets are instruction indices after assembly resolution. Name operands
refer to the program name table. The precise accepted forms and argument
validation are implemented by `spacelang/asm.py`; use `assemble()` or the CLI
instead of assuming that Python syntax can be pasted into assembly.

## Internal compiler representation

`spacelang/ir.py` acts as the single source of truth for both instructions
(`OPCODE_SPECS`) and binary operators (`BINOP_SPECS`). Before scope analysis and
IR emission, `spacelang/pyfront_desugar.py` runs pure-frontend AST desugaring
(decorators) and PEP 572 static checks so higher-level syntax lowers without
modifying any VM backend. Legacy v0 `.sp` and `.spasm` inputs are lifted into
this same Core IR by `spacelang/compat_v0.py` (see [LEGACY_V0.md](LEGACY_V0.md)).

The IR is intentionally small:

```python
from spacelang.ir import Instr, OP, Program

program = Program(
    instrs=[
        Instr(OP.PUSH_INT, [42]),
        Instr(OP.HALT),
    ]
)
```

`Instr` stores:

- `op`: an `OP` value (or integer opcode).
- `args`: a list of integer or string operands.
- `line`: optional source-line information, used in diagnostics and traces.

`Program` stores:

- `instrs`: instruction sequence.
- `names`: mapping from source names to integer IDs.
- `labels`: mapping from assembler labels to instruction indices.
- `funcs`: mapping from function IDs to entry/end instruction indices.
- `try_table`: metadata tuples used by exception-oriented VM operations.

The encoder validates opcode and operand shapes, then emits only integer tokens;
name and label concepts are resolved before serialization.

## Instruction set reference

This table describes the canonical v1 Core IR instruction IDs (`0..48`) defined
in `OPCODE_SPECS` inside `spacelang/ir.py`. Stack effects are described from the
perspective of the Python VM. `name_id` refers to an entry in the `Program` name
table; `func_id` is 0-based; `target` is an absolute instruction index in Core IR
(encoded as a zig-zag relative offset `target - ip` in the v1 `.sp` wire format).
Legacy v0 `.sp` files (no magic header) and v0 `.spasm` mnemonics are lifted into
this single Core IR by `spacelang/compat_v0.py`.

| ID | Mnemonic | Arguments | Summary |
| ---: | --- | --- | --- |
| 0 | `NOP` | — | No operation. |
| 1 | `PUSH_INT` | `integer` | Push a signed integer (zig-zag encoded in the token stream). |
| 2 | `LOAD_LOCAL` | `slot` | Push a local variable (or unboxed closure cell) by slot index. |
| 3 | `STORE_LOCAL` | `slot` | Pop and store a local variable (updating cell if cellified). |
| 4 | `LOAD_GLOBAL` | `name_id` | Push a global value. |
| 5 | `STORE_GLOBAL` | `name_id` | Pop and store a global value. |
| 6 | `OP` | `operation_id` | Apply a binary operation (`BinOp`, `1..34`) to the top two values. |
| 7 | `CALL_USER` | `func_id, nargs` | Call a 0-based user function defined by `DEF` with positional arguments. |
| 8 | `CALL_BUILTIN` | `builtin_id, nargs` | Call a builtin (`BuiltinID`, `0..30`) with positional arguments. |
| 9 | `CALL_METHOD` | `name_id, nargs` | Call a named method on a receiver. |
| 10 | `JMP` | `target` | Unconditional jump (v1 wire: zig-zag `target - ip`). |
| 11 | `JZ` | `target` | Pop a value; jump if falsy (v1 wire: zig-zag `target - ip`). |
| 12 | `JNZ` | `target` | Pop a value; jump if truthy (v1 wire: zig-zag `target - ip`). |
| 13 | `STACK` | `stack_operation_id` | Apply a stack manipulation operation (`1..5`). |
| 14 | `INDEX` | — | Pop key and container, then push `container[key]`. |
| 15 | `PUSH_STR` | `length, codepoint...` | Push a string from Unicode code points. |
| 16 | `RET` | — | Return the top value from the active function. |
| 17 | `DEF` | `func_id, nargs` | Define a 0-based function body and skip over it in normal flow. |
| 18 | `PUSH_NONE` | — | Push `None`. |
| 19 | `GET_ATTR` | `name_id` | Replace an object on the stack with its named attribute. |
| 20 | `STORE_ATTR` | `name_id` | Pop object and value, then assign the named attribute. |
| 21 | `STORE_INDEX` | — | Pop key, container, and value; assign `container[key] = value`. |
| 22 | `GET_ITER` | — | Replace an iterable with its iterator. |
| 23 | `FOR_ITER` | `target` | Push the next iterator value, or pop exhausted iterator and jump (v1 wire: zig-zag `target - ip`). |
| 24 | `BUILD_LIST` | `count` | Pop values and build a list in source order. |
| 25 | `BUILD_TUPLE` | `count` | Pop values and build a tuple in source order. |
| 26 | `BUILD_DICT` | `count` | Pop key/value pairs and build a dictionary. |
| 27 | `BUILD_SET` | `count` | Pop values and build a set. |
| 28 | `BUILD_SLICE` | — | Pop lower, upper, and step values; push a Python slice object. |
| 29 | `CONCAT` | `count` | Pop and concatenate homogeneous strings, bytes, lists, or tuples. |
| 30 | `UNPACK_SEQUENCE` | `count` | Unpack exactly `count` iterable values onto the stack. |
| 31 | `LIST_EXTEND` | — | Extend the list below the stack top with the iterable at the top. |
| 32 | `DICT_MERGE` | — | Merge a mapping into a keyword dictionary; duplicate or non-string keys are rejected. |
| 33 | `DICT_UPDATE` | — | Pop a mapping and target dictionary, then update the target with mapping values. |
| 34 | `UNARY_INVERT` | — | Pop one value and push its bitwise inversion (`~value`). |
| 35 | `CALL_OBJ` | `nargs` | Call a callable popped from the stack with positional arguments. |
| 36 | `CALL_OBJ_KW` | `npos, nkw` | Call a stack-provided callable with positional and named arguments. |
| 37 | `CALL_OBJ_EX` | — | Call a stack-provided callable with expanded positional and keyword containers. |
| 38 | `CALL_BUILTIN_KW` | `builtin_id, npos, nkw` | Call a builtin with positional and keyword arguments. |
| 39 | `CALL_BUILTIN_EX` | `builtin_id` | Call a builtin with expanded positional and keyword containers. |
| 40 | `MAKE_CLOSURE` | `func_id, nfree, nposonly, npos, nkwonly, npos_def, nkw_def, flags` | Create a closure (`flags`: `1=*args`, `2=**kwargs`, `4=legacy positional-only`). |
| 41 | `CELLIFY` | `local_slot` | Wrap a local slot in a shared closure cell. |
| 42 | `LOAD_CELL_REF` | `local_slot` | Push the cell object in a local slot. |
| 43 | `LOAD_DEREF` | `closure_index` | Push a captured cell reference. |
| 44 | `IMPORT` | `module_id` | Import a module from the fixed module table. |
| 45 | `TRY` | `catch_ip, finally_ip` | Enter a protected region; zero indicates an absent handler (v1 wire: `0` or zig-zag `target - ip`). |
| 46 | `END_TRY` | — | Finish a protected region. |
| 47 | `RAISE` | — | Pop and raise an exception through active VM handlers. |
| 48 | `HALT` | — | Stop; return the top stack value if available. |

Marker `49` (`NAME_TABLE_MARKER = 49`) is **not** an executable instruction: it
marks the optional embedded JSON name-table trailer immediately after `HALT` in
versioned `.sp` files. Prefix token `55` (`SP_MAGIC_PREFIX = 55`) followed by
`2` (`SP_FORMAT_VERSION = 2`) is the canonical v2 whitespace-only file header
(UTF-8 byte-encoded `PUSH_STR`); earlier v1 `[55, 1]` files (raw code points)
and legacy v0 files (starting directly with a v0 opcode in `0..52` or `54` and
using marker `53`) are auto-detected by `spacelang/parser.py` and lifted by
`spacelang/compat_v0.py` (full v0 specification in [LEGACY_V0.md](LEGACY_V0.md)).

### Binary operation IDs

`OP` means a binary operation; these IDs are separate from instruction IDs.
The left operand is popped before the right operand is applied as shown.

| ID | Operation |
| ---: | --- |
| 1 | Addition (`left + right`) |
| 2 | Subtraction (`left - right`) |
| 3 | Multiplication (`left * right`) |
| 4 | True division (`left / right`) |
| 5 | Modulo (`left % right`) |
| 6 | Equal (`left == right`) |
| 7 | Less than (`left < right`) |
| 8 | Greater than (`left > right`) |
| 9 | Not equal (`left != right`) |
| 10 | Less than or equal (`left <= right`) |
| 11 | Greater than or equal (`left >= right`) |
| 12 | Membership (`left in right`) |
| 13 | Non-membership (`left not in right`) |
| 14 | Identity (`left is right`, using VM identity semantics) |
| 15 | Non-identity (`left is not right`) |
| 16 | Floor division (`left // right`) |
| 17 | Exponentiation (`left ** right`) |
| 18 | Bitwise left shift (`left << right`) |
| 19 | Bitwise right shift (`left >> right`) |
| 20 | Bitwise AND / set intersection (`left & right`) |
| 21 | Bitwise OR / dict or set union (`left \| right`) |
| 22 | Bitwise XOR / set symmetric difference (`left ^ right`) |
| 23 | In-place addition / list extend (`left += right`) |
| 24 | In-place subtraction / set difference (`left -= right`) |
| 25 | In-place multiplication / list repeat (`left *= right`) |
| 26 | In-place true division (`left /= right`) |
| 27 | In-place floor division (`left //= right`) |
| 28 | In-place modulo (`left %= right`) |
| 29 | In-place exponentiation (`left **= right`) |
| 30 | In-place bitwise left shift (`left <<= right`) |
| 31 | In-place bitwise right shift (`left >>= right`) |
| 32 | In-place bitwise AND / set intersection (`left &= right`) |
| 33 | In-place bitwise OR / dict or set union (`left \|= right`) |
| 34 | In-place bitwise XOR / set symmetric difference (`left ^= right`) |

### Stack operation IDs

The stack top is the rightmost element:

| ID | Name | Effect |
| ---: | --- | --- |
| 1 | `DUP` | Duplicate the top value. |
| 2 | `SWAP` | Swap the top two values. |
| 3 | `DROP` | Remove the top value. |
| 4 | `OVER` | Copy the second value to the top. |
| 5 | `ROT` | Rotate `[a, b, c]` to `[b, c, a]`. |

### Module IDs

The `IMPORT` instruction uses this fixed mapping:

| ID | Module |
| ---: | --- |
| 0 | `math` |
| 1 | `random` |
| 2 | `os` |
| 3 | `re` |
| 4 | `sys` |

## SpaceLang file format

### Whitespace token stream

Each token is represented as a run of spaces followed by a newline. The token's
integer value is the number of spaces in that run. The newline terminates a
token; instructions are reconstructed from opcode IDs and the known number of
operands for each opcode.

Every canonical v2 `.sp` file begins with the two-token whitespace magic header
`55, 2` (`SP_MAGIC_PREFIX = 55`, `SP_FORMAT_VERSION = 2`) and encodes `PUSH_STR`
payloads as UTF-8 bytes (`0..255` spaces per byte, supporting full Unicode
`U+0000..U+10FFFF` excluding lone surrogates). Earlier v1 `[55, 1]` streams (raw
code points) are also accepted, and files without the leading `55` header are
automatically treated as legacy v0 and lifted into Core IR by
`spacelang/compat_v0.py` (see [LEGACY_V0.md](LEGACY_V0.md) for the complete v0
token layout and migration details).

For example:

```text
PUSH_INT 2
```

is encoded as token values `1, 4`: `1` is the v1 `PUSH_INT` opcode, and `4` is
the zig-zag representation of positive integer `2`. Similarly `OP 1` becomes
`6, 1`.

The assembly example:

```text
PUSH_INT 2
PUSH_INT 3
OP 1
CALL_BUILTIN 0 1
STACK 3
HALT
```

has token groups (preceded by the `[55, 2]` header):

| Assembly | Tokens |
| --- | --- |
| *(v2 header)* | `55, 2` |
| `PUSH_INT 2` | `1, 4` |
| `PUSH_INT 3` | `1, 6` |
| `OP 1` | `6, 1` |
| `CALL_BUILTIN 0 1` | `8, 0, 1` |
| `STACK 3` | `13, 3` |
| `HALT` | `48` |

Branch operands (`JMP`, `JZ`, `JNZ`, `FOR_ITER`, and non-zero `TRY` handlers)
store zig-zag relative offsets (`target - ip`) in v1 `.sp` streams and are
resolved back to absolute instruction pointers during parsing.

The lexer accepts spaces and newlines (and normalizes CRLF); other characters
raise `LexError`. A final token without a trailing newline is accepted, but
canonical output terminates every token with a newline. Encoded files should
therefore be treated as data, not as a visually meaningful text listing.

### Integer and string constraints

- A token can contain at most 65,535 spaces (`MAX_LINE`).
- `PUSH_INT` values use signed 64-bit zig-zag encoding. Large positive
  constants may not fit in a single token.
- The encoder limits a single `PUSH_STR` payload to 1,000 code points.
- The Python frontend emits long strings as chunks and concatenates chunks.
- `--compress-source` can factorize large integer constants into smaller
  representable values and operations; it does not gzip the source.

### Embedded names and `.names.json`

Names in instructions are stored by numeric ID. CLI output embeds the name
table after the final `HALT`, using marker `49` (`NAME_TABLE_MARKER = 49`;
legacy v0 files used `53`), a JSON payload length, and the payload's
character-code tokens. The parser recognizes this as metadata, not executable
code. This makes normal compiled `.sp` and `.spz` files self-describing for
disassembly and execution.

Some quine workflows also emit a companion `.names.json` file for SpaceLang
programs. The CLI loader can read this sidecar when an encoded program has no
embedded name table.

### `.spz` compression

`.spz` is a gzip-compressed `.sp` stream. Packing and unpacking do not compile
or transform the underlying instructions. The package uses deterministic gzip
timestamps for generated outputs where applicable.

## Optimization

The optimizer is implemented in `spacelang/peephole.py` and is exposed as
`spacelang.optimize(program, ...)`. The `compile-py` CLI command invokes it by
default; `compile_py()` itself returns the unoptimized frontend IR.

Available passes:

1. **Constant folding:** folds recognized sequences of integer constants and
   operations, while respecting branch targets and avoiding selected
   operations that could raise during folding.
2. **Dead-code removal:** removes instructions that are unreachable from the
   program's reachable control flow, remapping instruction references.
3. **Integer constant pooling:** shares repeated integer constants when the
   transformation is applicable.
4. **Source constant compression:** optional factorization of oversized
   integer constants into smaller literals and operations.

The public parameters are `constant_pool=True`, `dead_code=True`, and
`compress_source=False`. The CLI provides `--no-optimize` to skip all optimizer
passes and `--compress-source` to enable integer source compression. These
switches apply to `compile-py`.

When developing an optimizer pass, preserve jump targets, function ranges,
labels, try-table references, and source-line metadata. Optimized output should
be validated by running the same test inputs through the reference VM.

## Virtual machines

### Python reference VM

`spacelang.vm_py.VM` executes a `Program`. The VM owns an operand stack, globals,
instruction pointer, function metadata, and frames for active calls. Functions
use local slots and argument binding; nested closures share cells for captured
variables. Iteration and collection operations use Python object behavior for
the supported runtime values.

Basic usage:

```python
from spacelang import assemble
from spacelang.vm_py import VM

vm = VM(assemble("PUSH_INT 6\nPUSH_INT 7\nOP 3\nHALT\n"))
result = vm.run()
assert result == 42
```

The `VM` exposes `stack`, `globals_`, and `run()`. The CLI sets `__file__` to
the input program path before execution.

### Native C++ VM

The native engine is implemented in `csrc/vm.cpp` and exposed as
`spacelang.vm_cpp.VM`. It uses pybind11 to exchange Python objects and is built
through `CMakeLists.txt` and scikit-build-core. GCC and Clang builds use
computed-goto dispatch; other compilers use a portable switch dispatcher.
The execution loop is templated on a compile-time `Sandboxed` boolean so normal
runs pay zero sandbox overhead while sharing one unified opcode implementation
with `run_sandboxed()` / `call_function_sandboxed()`.

Key stateless performance mechanisms in `csrc/`:

- **Flat 24-byte `Instr`** (`csrc/ir.hpp`) with side-table storage (`extra_args_`)
  for rare >2-operand instructions (`MAKE_CLOSURE`, `CALL_BUILTIN_KW`).
- **Load-time `PUSH_STR` constant pool** and **dense 0-based `std::vector` tables**
  for names, functions, and builtins (capped at 65,536 with sparse map fallback
  for synthetic high IDs).
- **PEP 590 Vectorcall** (`PyObject_Vectorcall` / `PyObject_VectorcallMethod`)
  for `CALL_BUILTIN`, `CALL_METHOD`, and positional `CALL_OBJ`, avoiding bound
  method and argument tuple allocations.
- **Direct exact `list`/`tuple` indexing**, zero-refcount `FOR_ITER`, pooled
  call frames, and a zero-dict/zero-box positional `CALL_OBJ` fast path for
  `__slots__`-backed `Closure` / `Cell` objects.

See [docs/PERF.md](docs/PERF.md) for recorded `benchmarks/profile_vm.py`
measurements across optimization passes.

The native engine is the default when it is built:

```bash
spacelang run program.sp          # native engine when available
spacelang run program.sp --engine py
spacelang run program.sp --engine cpp
```

If the extension is missing, `--engine auto` (the default) prints one warning
and runs on the Python engine; `--engine cpp` fails instead of falling back.

It is experimental. The Python VM is the reference behavior for cases that
have not been checked for parity. The differential tests and benchmark compare
both engines on selected workloads; passing those tests is not a guarantee of
identical behavior for every Python object or input.

### Errors and source locations

`spacelang.errors.SpaceError` is the base class for package-defined errors.
Subclasses include `LexError`, `ParseError`, `RuntimeError`, `TypeError`,
`StackUnderflow`, `UndefinedFunc`, `UndefinedName`, `UndefinedModule`,
`JumpOutOfRange`, and `EncodingError`. Where available, errors carry a source
`line`, instruction pointer `ip`, and message `msg`.

## Builtins, imports, and safety

The VM exposes a selected Python builtin set:

| Builtin ID | Name |
| ---: | --- |
| 0 | `print` |
| 1 | `input` |
| 2 | `len` |
| 3 | `int` |
| 4 | `float` |
| 5 | `str` |
| 6 | `bool` |
| 7 | `abs` |
| 8 | `range` |
| 9 | `type` |
| 10 | `open` |
| 11 | `getattr` |
| 12 | `setattr` |
| 13 | `callable` |
| 14 | `repr` |
| 15 | `isinstance` |
| 16 | `set` |
| 17 | `math.sqrt` |
| 18 | `math.sin` |
| 19 | `math.cos` |
| 20 | `math.tan` |
| 21 | `math.floor` |
| 22 | `math.ceil` |
| 23 | `math.fabs` |
| 24 | `math.exp` |
| 25 | `math.log` |
| 26 | `random.random` |
| 27 | `random.randint` |
| 28 | `os.system` |
| 29 | `re.compile` |
| 30 | `sys.exit` |

In legacy `.sp` v0 files, module builtins `17..30` used sparse IDs (`1000..5000`);
`spacelang/compat_v0.py` remaps them automatically (see [LEGACY_V0.md](LEGACY_V0.md#5-legacy-v0-module-builtin-id-remapping)).

**This is not a sandbox.** Programs can call `open`, `input`, `os.system`,
`sys.exit`, and functions or methods available on Python objects. The native
VM also interoperates with Python objects. Do not execute untrusted `.sp` source or
`.py` frontend input. OPT_SP's browser-side execution is for visualization and should not
be relied on as a security boundary.

## Command-line reference

The installed entry point is `spacelang`; the source-checkout form is
`python -m spacelang.main`. Use `spacelang --help` and subcommand `--help` for
the live argument parser.

| Command | Purpose |
| --- | --- |
| `spacelang compile-py SRC DST` | Compile supported Python source to `.sp` or `.spz`. |
| `spacelang asm SRC DST` | Assemble mnemonic source into encoded program output. |
| `spacelang disasm SRC [-o OUTPUT]` | Disassemble a `.sp` or `.spz` file to stdout or a file. |
| `spacelang run SRC [--engine auto\|py\|cpp]` | Execute a `.sp` or `.spz` program; uses the native engine when built, otherwise the Python engine. |
| `spacelang pack SRC [DST]` | Gzip a `.sp` file into `.spz`; default destination uses `.spz`. |
| `spacelang unpack SRC [DST]` | Decompress `.spz`; default destination uses `.sp`. |

`compile-py` options:

- `--no-optimize`: do not run the default optimization pipeline.
- `--compress-source`: factorize otherwise-too-large integer constants.

Examples:

```bash
spacelang compile-py source.py output.sp
spacelang compile-py source.py output.sp --no-optimize
spacelang compile-py source.py output.sp --compress-source
spacelang run output.sp
spacelang run output.sp --engine py
spacelang run output.sp --engine cpp
spacelang pack output.sp
spacelang unpack output.spz
```

## Python API reference

### Package-level exports

`import spacelang` exposes the following core classes, errors, and functions:

| Export | Purpose |
| --- | --- |
| `Program`, `Instr`, `OP` | IR program, instruction, and opcode enum. |
| `NameTable` | Interns names and resolves IDs. |
| `assemble` | Assembly text to `Program`. |
| `disassemble`, `disasm` | `Program` to assembly text. |
| `encode` | `Program` to whitespace-only text. |
| `tokenize` | Whitespace text to `(value, line)` tokens. |
| `parse` | Tokens to `Program`. |
| `decode` | Whitespace text directly to `Program`. |
| `compile_py` | Supported Python-subset source to `Program`. |
| `optimize` | Optimized copy of a `Program` according to enabled passes. |
| `pack_bytes`, `unpack_bytes` | Gzip compression and decompression for byte strings. |
| `pack_file`, `unpack_file` | Gzip compression and decompression for files. |
| `quine` | Generate a self-copying output file from a source file. |

The package also exports error types: `SpaceError`, `LexError`, `ParseError`,
`RuntimeError`, `TypeError`, `StackUnderflow`, `UndefinedFunc`,
`UndefinedName`, `UndefinedModule`, `JumpOutOfRange`, and `EncodingError`.

### Useful module-level APIs

| API | Module | Notes |
| --- | --- | --- |
| `VM(program)` | `spacelang.vm_py` | Python reference VM. |
| `VM(program)` | `spacelang.vm_cpp` | Native VM wrapper; requires compiled extension. |
| `desugar_module(tree)` | `spacelang.pyfront_desugar` | Pure-frontend AST desugaring (`@decorator`) and PEP 572 validation. |
| `verify_behavioral(want, got, ...)` | `spacelang.equivalence` | Sandboxed differential behavioral equivalence checker (`SafeVM` / C++ kernel). |
| `lift_v0_program(...)` | `spacelang.compat_v0` | Isolated legacy v0 `.sp`/`.spasm` lifter into v1 Core IR. |
| `trace_program(source, is_asm=True, is_sp=False)` | `spacelang.web_bridge` | Run source through traced reference VM; returns a JSON-compatible result dictionary. |
| `TracedVM(program)` | `spacelang.vm_trace` | Reference VM subclass that collects step snapshots. |
| `server(port=8000, host="127.0.0.1", open_browser=True, blocking=True)` | `spacelang.opt_sp` | Start local static debugger server. |
| `open_browser(port=8000)` | `spacelang.opt_sp` | Open the debugger URL in a browser. |

`trace_program` treats input as assembly by default. Set `is_asm=False` for
Python-subset source or `is_sp=True` for encoded whitespace source. On success
it returns `{"ok": True, "trace": ..., "error": None}`. On failure it returns
`{"ok": False, "trace": [], "error": <traceback text>}`.

### Trace shape

Each recorded step contains the instruction step number and instruction
pointer, opcode and argument, source-line information, operand stack, call
stack, globals, reachable heap objects, captured output, and optional error
text. Values are represented by type, representation, and a reference ID for
heap objects. The trace is designed for browser visualization rather than as
a stable interchange format.

## OPT_SP visual debugger

OPT_SP is the browser-based visual debugger. It offers input modes for:

- SpaceLang assembly (`.spasm`).
- Python-subset source.
- Encoded `.sp` whitespace source, entered in the editor or opened using the
  file picker.

The editor can load built-in examples. The visualizer presents program text,
call stack, operand stack, heap/object graph, printed output, and controls for
moving through the trace. Drag the vertical divider between the Program and
state panels to adjust their widths, or drag the dividers between state panels
to adjust their heights. Focused dividers can also be resized with the arrow
keys. Long printed output can be scrolled independently. Select **Live edit**
to edit the source beside the trace; OPT_SP automatically refreshes the
visualization after edits. Select **Exit live edit** to return to the
read-only program view. Live editing uses the source mode selected in the
editor. In either editor, typing `(`, `[`, `{`, `'`, or `"` inserts the
matching closer; typing one of these characters with text selected wraps that
selection. Typing an existing closer skips over it, and Backspace removes an
empty pair. Tab inserts four spaces; with lines selected, Tab indents each line
and Shift+Tab removes up to one indentation level (four spaces or one tab).
Shift+Tab also outdents the current line when there is no selection. Drag
selected text with the mouse to move it
to another position in either editor. A shadowed copy follows the pointer, and
pausing briefly previews
the drop position without moving the editor text until you release the mouse;
the original text stays highlighted throughout the drag. Small pointer
movements do not dismiss the preview; moving outside the editor hides the drag
feedback until the pointer returns. Undo with `Ctrl+Z` (or `Cmd+Z`
on macOS); redo with `Ctrl+Shift+Z` / `Cmd+Shift+Z` or `Ctrl+Y`. Undo and redo
also work in Live edit.

The editor lists `.py`, `.sp`, and `.spasm` files under the directory where
the OPT_SP server was started, including files in subfolders. Nothing is
opened automatically: the page starts empty and asks for a new or existing
file, so a visit never silently replaces the work you left behind. Hidden
files and common environment or dependency folders, including generated
Pyodide module copies, are excluded.
Project-file access is limited to UTF-8 `.py`, `.sp`, and `.spasm` files up to
1 MiB beneath that directory. **Download** saves the current editor contents
to your browser's downloads. **Overwrite** replaces the currently loaded
project file after confirmation. Files opened from your computer can also be
overwritten after confirmation in browsers that support the File System Access
API; otherwise, use Download to save an edited copy. In Live edit, Overwrite is
available while editing a loaded file and writes the live editor contents to
that source after confirmation. The overwrite action is unavailable for
examples.

A buffer that belongs to no file — a fresh "Start a file" choice, an example,
or text carried back from the Studio — has nothing to overwrite, so the button
reads **New file** and the file picker reads *New Python file*, *New Assembly
file* or *New Encoded file*. New file asks for a name, writes it under the
project folder, and refuses to replace an existing path; the editor then treats
the result as the loaded file. The server endpoint behind it is
`POST /api/file/new`, loopback only like the overwrite endpoint.

**Back to editor** in the Studio header asks which representation to carry — the
pane that was being edited is preselected — and opens it in the editor, so the
text moves with you instead of being left behind. It arrives as an unsaved
buffer: same representation, no file path, and the **New file** action to save
it. An empty Studio carries nothing and the editor keeps its own workspace.

### Pages

The server serves one page per task; the home page links all of them.

| Route | Page |
|---|---|
| `/` | home page |
| `/editor` | source editor and visualizer (`/index.html` is an alias) |
| `/visualize` | trace-only view (`/visualize.html` is an alias) |
| `/studio` | three-pane workspace |
| `/docs` | this document, rendered in the browser |
| `/tutorial` | five-minute walkthrough |

`/docs` is rendered on the server from `documentation.md` at request time:
headings, lists, fenced code blocks, tables and links become HTML, and the
table of contents is built from the same pass. Anchors follow GitHub's slug
rules, so the links written inside the document keep working on both sites,
and raw HTML in the document is escaped rather than inserted. Editing
`documentation.md` changes the page on the next request; there is no build
step. The copy that an installed wheel renders is produced by
`tools/build_static.py`, described under *Prepare browser assets*.

The header's **Settings** menu is on every page: **Home** (left out on the home
page itself), **Studio (new tab)**, **LLM settings**, **Reload page** and
**Stop server**, plus the entries that only make sense where they apply —
**New file…** in the editor, the pane layout switch and the editor/visualizer
shortcuts in the studio. The LLM settings dialog is the same one the studio
uses for the mirror sync, so the endpoint, model and key can be set before any
editor tab is open; they live in `localStorage` and travel as request headers.

### Home scene

The home page's art column runs an animated ASCII scene instead of a static
drawing. Two styles are registered: `christmas-tree`, which is the software 3D
point cloud from `design/ascii-christmas-tree.html` ported to a component, and
`token-rain`, in which SpaceLang tokens fall onto a skyline of landed
instructions. The switcher in the corner of the panel remembers the choice in
`localStorage`.

The factory is `static/js/ascii-scene.js`. It sizes the canvas to its container,
follows layout changes with a `ResizeObserver`, stops the render loop while the
tab is hidden or the panel is scrolled out of view, and releases observers,
listeners and buffers on `destroy()`. A style only projects and shades into the
shared character grid, which is what keeps the two so different scenes on one
lifecycle. The home page imports the scene with a dynamic `import()`, so the
editor and studio pages never download it, and the static tree in `home.html`
stays in the DOM as the no-script fallback.

### Assistant

Every page carries the assistant: the home page in its right column, the others
in a drawer that **Assistant** in the header folds open and shut. The
transcript is per page and lives in `localStorage`: forty messages are kept, the
last twelve travel with the next request, and **Clear** forgets the
conversation.

The system prompt is chosen by the server from the page name (`home`, `editor`,
`studio`, `visualize`, `docs`, `tutorial`) and never comes from the browser, so
the assistant answers as that page's helper rather than as a generic chatbot.
`README.md` and `documentation.md` are appended to it — re-read only when they
change, capped at 80 000 characters — because the answers live there: the
instruction table, the operator codes and the `.sp` format. That is why a turn
carries roughly 19 000 prompt tokens even before the conversation. A short
reminder closes the prompt, after the documents, so a conversation that started
with a refusal ("I have no instruction table") does not stay anchored to it.
It is asked to answer in assembly (`spasm`), because that is the readable form
of the language; the encoded `.sp` block under each listing is produced by
compiling that listing on the server, never written by the model, and a guessed
`.sp` block is dropped. The panel draws those runs of spaces as `·` so the
encoded form is visible at all.

The reverse direction is checked rather than trusted. When the question contains
an assembly listing and the answer offers Python, the server compiles both and
appends the verdict: either the two compile to the same instructions, pass
sandboxed differential behavioral testing across generated inputs, or the answer
is called a sketch with the mismatch reason or counterexample. Suggested mirrors
are often wrong — `result = 2 + 3` adds `STORE_GLOBAL`, and a bare `2 + 3` adds
`STACK 3` — so a listing with no value-consuming instruction has no equivalent
Python source, and the Studio's sync rejects every candidate.

Requests share the mirror sync's key, token bucket and single-flight gate, and
switch the model's hidden reasoning off; an answer cut off by the token limit is
still shown, with a note next to the input. Like the other model endpoints it is
loopback only, and the page never sends the encoded `.sp` program because it
never has it: the transcript is whatever the user typed.

### Start the server

The installed entry point is:

```bash
spacelang-opt-sp --port 8000
```

Useful options:

```bash
spacelang-opt-sp --help
spacelang-opt-sp --host 127.0.0.1 --port 8000 --no-browser
spacelang-opt-sp --background --port 8000
spacelang-opt-sp --stop --port 8000
```

Stop a foreground server from either debugger page with **Stop server** or
**Ctrl+Alt+Q** (**Cmd+Option+Q** on macOS); confirm the prompt, then close the
tab. **Ctrl+C** in the terminal remains available. Use `--background` to
detach the server; `--stop` shuts down the background server on the specified
port. Background mode is limited to loopback hosts, and its log is written to
the system temporary directory.

From Python:

```python
from spacelang.opt_sp import server

server(port=8000)
```

By default the server binds to loopback (`127.0.0.1`), opens a browser, and
blocks until interrupted. For embedding, `blocking=False` starts a daemon
server thread and returns the server object and URL; callers are responsible
for closing the returned server when finished.

The server process serves files from `spacelang/opt_sp/static`; the browser
loads Pyodide and executes the traced Python implementation in-browser. The
server is not a remote code execution API. Its project file picker is enabled
by default only when bound to loopback. Binding to a non-loopback host changes
network exposure; enable project file access there only if intended:

```bash
spacelang-opt-sp --host 0.0.0.0 --allow-project-files
```

The file picker exposes supported source files beneath the server's working
directory to clients that can reach it. Avoid enabling it on an untrusted
network.

Published PyPI wheels include the prepared browser assets, so no asset build
step is needed after a wheel installation.

### Studio, the multi-pane workspace

`http://127.0.0.1:8000/studio` (or the **Studio (new tab)** item in the settings
menu) shows one program in three representations at once:

| Pane | Content | Produced by |
|---|---|---|
| `py` | Python surface syntax | a person, or the model |
| `spasm` | assembly text | `disassemble(program)` |
| `sp` | encoded token stream | `encode(program)` |

Editing a pane re-derives the others after a 250 ms pause. The forward
direction is deterministic (`py` compiles to a program, which disassembles and
encodes); there is no rule that turns a program back into Python, so editing
`spasm` or `sp` marks `py` as `stale` and leaves its text untouched. The
`annotations` button on the assembly pane hides or restores the
`; line=N spaces=...` comments; the `follow` button keeps the active line of a
trace in view; every divider is draggable and remembered, and the settings menu
switches the panes between stacked and side by side.

Each pane carries its own **Run** button. Tracing happens in the browser and
fills the shared Call Stack, Operand Stack, Heap and Printed Output panels, so
the same page works for a `.py` source, an assembly listing and an encoded
artifact.

#### Rewriting the Python mirror

The `stale` mirror can be rewritten by a model, once you point the studio at an
OpenAI-compatible endpoint. Configuration is layered, highest first: the **LLM
settings** dialog (stored in `localStorage`), the command line, the environment
or a `.env.local` file in the working directory, then built-in defaults.

```bash
spacelang-opt-sp --port 8000 \
  --llm-base-url https://host/litellm/v1 \
  --llm-model ModelName \
  --llm-api-key-file ~/.config/spacelang/llm-key
```

The equivalent environment variables are `LITELLM_BASE_URL`, `LITELLM_MODEL` and
`LITELLM_API_KEY`; `.env.local` is read in the same order and never overrides a
real environment variable. There is deliberately no `--llm-api-key` flag: keys on
a command line end up in process listings and shell history.

Three modes are offered: `manual` (a **Sync with AI** button appears while the
mirror is stale, and nothing runs until it is clicked), `auto` (sync about 1.5 s
after an edit stops, with a cooldown) and `off`. Requests are capped by a shared
token bucket, 40 per minute by default, and `busy`/`rate_limited` answers carry a
`retry_after`.

Every answer is verified locally before it is shown through a two-tier gate
(`--llm-verify-mode behavioral|exact`, defaulting to `behavioral`):

1. **Exact instruction equality** runs first: `compile_py(answer)` is compared
   instruction for instruction against `assemble(spasm)`, ignoring line numbers
   and symbol tables.
2. **Sandboxed differential behavioral testing** (`behavioral` mode) runs when
   instructions differ, executing both programs on top-level code, scripted
   `input()` feeds, and generated function arguments using the native C++20
   `csrc` sandboxed kernel (with an automatic pure-Python `SafeVM` fallback).
   Impure, non-deterministic, or sandbox-restricted programs — including `open`,
   `os`, `sys`, `random`, `re` (omitted to prevent ReDoS), super-linear `math`
   helpers (`math.factorial`, `math.comb`, `math.perm`, `math.prod`,
   `math.fsum`, `math.sumprod`), dunder attributes, attribute/subscript
   traversal in `.format()` / `.format_map()` (such as `{0.__self__}`), and
   nested dynamic format specs (`{:{width}}`) — require `--llm-verify-mode
   exact`. Runs enforce step budgets, in-loop wall-clock timeouts (`2.7 s`
   total / `1.0 s` per run), and sequence/allocator/bignum ceilings (`100,000`
   elements, `16,384`-bit integers); as an in-process CPython sandbox, it is an
   application-level developer guard rather than an OS-isolated process sandbox
   (individual synchronous C calls cannot be preempted mid-call).

A mismatch is reported as `not_equivalent` with the first differing instruction
and any behavioral counterexample, and the editor keeps its text. There is no
way to accept an unverified answer.

The encoded `.sp` program is never sent to the model: the request carries the
Python mirror and the assembly only, and the server derives the previous
assembly by compiling the stale mirror itself. The endpoint is loopback-only;
binding the server to a non-loopback host disables both `/api/refine-py` and
`/api/llm-status`.

### Prepare browser assets

Generated Pyodide, WebAssembly VM, and SpaceLang module assets are excluded from Git. Contributors
working from a source checkout prepare them from the repository root with:

```bash
python tools/build_wasm.py --optional   # optional: compiles C++20 Wasm VM when em++ is installed
python tools/build_static.py
python tools/build_static.py --check
```

When Emscripten (`em++`) is available, `tools/build_wasm.py` compiles SpaceLang's unified
49-opcode C++20 VM (`wasm/spvm_wasm.cpp` + `csrc/sp_standalone_vm.hpp` + `csrc/sp_bigint.hpp`)
into `spacelang/opt_sp/static/wasm/spacelang_vm.{mjs,wasm}` (~231 KB gzipped). Inside `/studio`,
execution runs off the main thread in a dedicated Web Worker (`js/wasm-worker.js`) with **Run**
(fast execution, ~8–10 ms cold start, up to 130× faster than Pyodide), **Trace** (interactive
step-by-step inspection), and an inline **Stop** button (`worker.terminate()`, <5 ms abort even on
infinite loops). Python panes compile locally via loopback-only `POST /api/compile-py`, while
Python-only modules (`import re`, `import os`), legacy v0 `.sp`/`.spasm` programs, or static
deployments without Wasm transparently fall back to a lazy off-main-thread Pyodide Worker
(`js/pyodide-worker.js`).

`tools/build_static.py` pins Pyodide 0.26.2, downloads a subset of its distribution,
copies the pure-Python SpaceLang modules, generates a module manifest, verifies any built Wasm
manifest, and copies `documentation.md` so an installed wheel can render `/docs` without the
repository root. `--check` verifies expected files, a non-empty module
manifest, and that the copied document still matches its source; edit the
Markdown at the root and rerun the helper rather than the copy. The smoke
workflow prepares and checks these files before running `tests/test_opt_sp.py`.
Generated assets are sizeable and are not necessary for the core compiler or
VM tests.

## Benchmark and animation

### VM benchmark

The benchmark lives in `benchmarks/benchmark_vm.py`:

```bash
python -m benchmarks.benchmark_vm --n 25 --repeat 3
```

It compiles a recursive workload, runs both VM engines, verifies equal results,
and reports median execution time and relative speedup. Timing depends on
hardware, build options, Python version, and system load. It is an experiment,
not a performance guarantee or a general-purpose benchmark suite.

### Project presentation and animation

`scene.py` contains a Manim introduction scene and four language/subtitle
variants:

- `SpacelangIntroEnglishWithSubtitle`
- `SpacelangIntroEnglishWithoutSubtitle`
- `SpacelangIntroChineseWithSubtitle`
- `SpacelangIntroChineseWithoutSubtitle`

Install the project's optional extra and Manim's required native/system
dependencies:

```bash
python -m pip install -e ".[animation]"
```

Render a variant:

```bash
manim -ql scene.py SpacelangIntroEnglishWithSubtitle
```

The output is written under Manim's `media/` directory, which is ignored by
Git. Refer to the official Manim installation guide for system dependencies.

The separate `remotion/` project preserves the Manim scenes and provides both
a 60-second English introduction and a 56-second engineering tour. The tour
opens on whitespace-encoded source, then covers the compiler, debugger,
verified mirror sync, runtime implementations, self-hosting, and CI. From that
directory, run `npm ci` and `npm run dev` to preview; use `npm run render` for
the introduction or `npm run render:tour` for the tour. Both MP4s are written
under `remotion/out/`. See `remotion/README.md` for Node.js requirements and
details.

### Suggested course-project walkthrough

A short demonstration can follow the same path as the implementation:

1. **Show the source example** and explain that `compile_py()` accepts a
   documented subset rather than all of Python.
2. **Compile and disassemble it** to show how source-level statements become
   stack instructions and control-flow jumps.
3. **Run the program in the reference VM**, then use `--engine cpp` to explain
   the native implementation and the role of differential tests.
4. **Open OPT_SP** and step through the operand stack, call stack, globals, and
   heap snapshots.
5. **Close with engineering work:** the encoded `.sp` format, optimization
   passes, automated test matrix, package build, and the boundaries that remain
   experimental.

For the browser portion, generate the optional static assets before the
presentation with `python tools/build_static.py`. For a concise initial
presentation, the examples in the root README are sufficient; the detailed
tables in this document are useful for questions and technical follow-up.

## Tests, CI, and packaging

### Run tests

Install development dependencies and run the complete test suite:

```bash
python -m pip install -e ".[dev]"
python -m pytest -m "not slow" -q   # fast inner loop (zero C++ compiler calls)
python -m pytest -n auto -q         # full suite in parallel
```

The pytest configuration sets the repository root on the import path and uses
`tests/` as the test directory. Legacy example programs remain in
`test_spaclang/`.

### Test organization

| Test file/group | Coverage area |
| --- | --- |
| `tests/test_m1.py`, `tests/test_m2.py` | Core IR invariants, NameTable, VM, assembly, encoding, and control-flow behavior. |
| `tests/test_vm_py.py` | Python VM execution, calls, locals, collections, and runtime semantics. |
| `tests/test_vm_cpp.py` | Native VM behavior. |
| `tests/test_differential.py` | Selected Python/native parity cases (including bitwise, walrus, decorators, and lambdas). |
| `tests/test_equivalence.py` | Sandboxed behavioral equivalence, resource/security guards, and `py`/`cpp` backend parity. |
| `tests/test_compat_v0.py`, `tests/fixtures/v0/` | Legacy `.sp` v0 & `.spasm` compatibility lifting and frozen v0 regression corpus. |
| `tests/test_pyfront.py` | Python-subset compilation, AST desugaring, and syntax behavior. |
| `tests/test_selfhost.py`, `tests/test_native.py`, `tests/test_bootstrap.py` | Self-hosted VM (`sp_vm.sp`), standalone C++ runner (`spvm.cpp`), and 3-stage compiler bootstrap. |
| `tests/test_peephole.py` | Optimization transformations and behavior. |
| `tests/test_compress.py` | Gzip byte and file helpers. |
| `tests/test_main.py` | Command-line behavior and program file handling. |
| `tests/test_opt_sp.py` | Trace API and debugger server smoke tests. |
| `tests/test_quine.py` | Python and SpaceLang quine generation. |

### Continuous integration

- `.github/workflows/tests.yml` uses a three-tier layout: a PR fast gate
  (`pytest -m "not slow"`, JS unit tests, 3-OS C++20 GoogleTest with ASan/UBSan
  on Linux, and the Wasm VM check), a PR core E2E matrix on boundary Python
  versions (`3.10` and `3.15` across Linux, macOS, and Windows), and a full
  compatibility matrix across Python `3.10`–`3.15` on `main` pushes, release
  tags, nightly schedules, and manual dispatches.
- `.github/workflows/opt-sp-smoke.yml` builds and verifies the Pyodide/OPT_SP
  static bundle (`tools/build_static.py --check`), static asset smoke test, and
  frontend JS checks on Ubuntu.
- `.github/workflows/publish-testpypi.yml` is manually dispatched. It prepares
  static assets, runs tests, builds distributions, validates them with Twine,
  and publishes to TestPyPI using a repository secret.
- `.github/workflows/publish-pypi.yml` builds and tests the source distribution
  and wheels for CPython 3.10–3.15 on Linux x86-64/ARM64, Windows x64, and
  universal2 macOS. It validates packaged assets and smoke-tests each wheel;
  publishing is a separate, explicitly enabled workflow step.

CI describes configured coverage, not certification or a guarantee that every
optional toolchain is installed on every contributor machine.

### Build and distribution

The build backend is `scikit-build-core`; build requirements include pybind11.
`CMakeLists.txt` builds `_spacelang_cpp` (from `csrc/binding.cpp`,
`csrc/lowering.cpp`, `csrc/sandbox.cpp`, and `csrc/vm.cpp`) and
`_spacelang_std` (from `csrc/std_binding.cpp`), requests C++20, and installs
both extensions into `spacelang` (plus an opt-in `SPACELANG_BUILD_CPP_TESTS`
C++20 GoogleTest target for `tests/cpp/`).
`pyproject.toml` configures wheel package selection, release metadata, CLI
entry points, and optional dependency groups. `MANIFEST.in` includes OPT_SP
static files in source distributions.

To build a local source and wheel distribution (requires the `build` package):

```bash
python -m pip install build
python -m build
```

The wheel built locally targets the current Python and platform. Release wheels
for supported platforms and Python versions are built by
`.github/workflows/publish-pypi.yml`. Building from source requires the native
compiler toolchain described above; installing a matching published wheel does
not.

To inspect package contents, validate that the expected Python modules,
compiled extension, and any prepared static assets are included. Static
debugger assets must be generated before a release build if that distribution
is expected to ship the browser application.

## Known limitations and extension ideas

These are current boundaries and natural areas for future work, not claims that
they are already implemented:

- Expand Python syntax only with matching compiler, VM, and test coverage.
- Improve diagnostics to identify unsupported syntax and parameter errors with
  precise source spans.
- Extend native/reference differential tests whenever VM features change.
- Keep `.sp` wire format evolution explicitly versioned via the `[55, <version>]`
  magic header (currently v2 `[55, 2]`) and isolated entry-point lifters (see
  [LEGACY_V0.md](LEGACY_V0.md) for how v0 is preserved without complicating VM
  hot loops).
- Expand installed-wheel tests to cover user-facing CLI behavior and execution,
  in addition to the current native-extension and OPT_SP asset smoke checks.
- Document platform/compiler combinations for the C++ extension and benchmark
  reproducibility more fully.
- Keep the language subset and package maturity clearly stated for users.

When adding an instruction or binary operator, update the single-source-of-truth
tables (`OPCODE_SPECS` / `BINOP_SPECS`) in `spacelang/ir.py`, the VM backends,
documentation tables, and tests. Prefer lowering new Python surface syntax
purely in `spacelang/pyfront_desugar.py` / `spacelang/pyfront.py` whenever
existing Core IR instructions suffice, and include positive tests, invalid-input
cases, differential `py == cpp` tests, and `verify_behavioral` cases.

## Glossary

| Term | Meaning in this project |
| --- | --- |
| **AST** | Python abstract syntax tree parsed from source by the standard library. |
| **Instruction sequence** | Stack-machine instructions executed by a VM. |
| **Closure** | Function value that retains references to captured local cells. |
| **IR** | Internal compiler representation: `Program` plus instructions and metadata. |
| **SpaceLang source** | `.sp` source / the language's source representation. |
| **Instruction pointer (`ip`)** | Index of the instruction currently being executed. |
| **Name table** | Mapping between source identifiers and numeric operands. |
| **Operand stack** | Runtime stack holding intermediate values and call operands. |
| **Reference VM** | Python implementation used as the semantic baseline. |
| **`.sp`** | SpaceLang whitespace-token program format. |
| **`.spasm`** | Human-readable mnemonic assembly source. |
| **`.spz`** | Gzip-compressed `.sp` file. |
| **OPT_SP** | Browser-based SpaceLang instruction visualizer/debugger. |
