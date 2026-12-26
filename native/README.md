# A native runner: `.sp` without Python

SpaceLang is a programming language whose source language is `.sp`. The `.py` form is an optional surface syntax that is lowered to `.sp`.

`.sp` is the SpaceLang source language. `.py` is an optional surface syntax lowered to `.sp`.
Supporting `.py` input does not make SpaceLang Python.

> New here? Read [../SELFHOSTING.md](../SELFHOSTING.md) first: it explains the
> whole pipeline, including the SpaceLang compiler (`compiler.exe`). This file
> documents the native tools themselves.

`native/spvm.cpp` is a thin C++20 CLI and embeddable facade over SpaceLang's
single authoritative standalone VM (`csrc/sp_standalone_vm.hpp`). It reads a
compiled `.sp` file and executes it with **no Python at runtime**: no CPython,
no pybind11, no DLLs beyond `KERNEL32`/`msvcrt`.

```bash
powershell -ExecutionPolicy Bypass -File native/build.ps1   # or: sh native/build.sh
native/spvm.exe bootstrap/demos/fib.sp
```

That is the "`xxx.exe xxx.sp`" shape:

```
compiler.sp --compile-py--> compiler.sp   (already the artifact)
spvm.exe    compiler.sp                    (run it)
```

## What you get

| Command | Result |
| --- | --- |
| `spvm.exe PROGRAM.sp [ARG ...]` | Runs any `.sp` the Python frontend can emit; `ARG`s become `__argv__[1:]` |
| `python native/embed.py PROGRAM.sp` | A **single-file** `<name>.exe` containing the VM *and* the program — no `.sp` file needed |
| `compiler.exe PROGRAM.py` | **Compiles Python source with a compiler written in SpaceLang, then runs it** — no Python |

```bash
python native/embed.py bootstrap/demos/fib.sp -o fib.exe
./fib.exe          # 2.6 MB, runs the program directly
```

`embed.py` emits a small C++ file with the `.sp` bytes as an array and compiles
it together with the VM. This is the ahead-of-time path: program and runtime in
one binary, so you can ship it to a machine with no toolchain and no `.sp` file.

## A compiler written in SpaceLang: `compiler.exe`

`native/spc.py` implements a compiler with tokenizer, indentation-aware parser,
code generator, and `.sp` producer. It is written in a bounded `.py` surface
syntax and lowered to `.sp`.
Like the
self-hosted VM, it is compiled into `.sp` and then runs without Python:

```
spc.py --compile-py--> spc.sp --embedded--> compiler.exe
                                              |
                                    program.py --compile--> program.sp --run--> output
```

```bash
powershell -ExecutionPolicy Bypass -File native/build_compiler.ps1
native/compiler.exe native/examples/tour.py      # compiles, then runs
native/compiler.exe native/examples/flow.py out.sp   # compile only
```

`build_compiler.ps1` does the whole bootstrap: it runs the ordinary toolchain
once (`compile-py native/spc.py native/spc.sp`), bakes the resulting `.sp` into
a C++ header, and links it with the native VM. From then on `compiler.exe`
needs neither Python nor any `.sp` file.

### Input language

| Feature | Example |
| --- | --- |
| Functions | `def add(a, b): return a + b`, `return`, `global` |
| Assignment, arithmetic | `x = 2 + 3 * 4`, `//`, `%`, `**` |
| Output and conversions | `print(a, b)`, `len`, `str`, `int`, `float`, `bool`, `abs` |
| Conditions | `if` / `elif` / `else`, `== != < > <= >=`, `in`, `not in`, `is`, `is not`, `and`, `or`, `not` |
| Loops | `while`, `for x in ITERABLE` (list, dict, string, `range(...)`), `break`, `continue` |
| Data | list literals `[1, 2]`, dict literals `{"a": 1}`, indexing `a[i]`, slices `s[1:3]`, method calls `xs.append(v)` |
| Strings | `"text"`, `+`, escapes `\n \t \r \\`, `#` comments |
| Assignment targets | names, subscripts (including nested `m[i][j] = v`) |

Not in the input language (reported as `spc: ...`, exit 1, no output file):
classes, imports, tuples, sets, comprehensions, f-strings, lambdas,
augmented assignment (`+=`), keyword arguments, tabs for indentation.

The input language is now large enough to write the compiler itself, so
`compiler.exe` bootstraps: it compiles `native/spc.py` and reaches a
byte-identical fixed point (`stage2 == stage3`, see `SELFHOSTING.md` §8.5).
Reproduce the whole chain with:

```bash
py -S tools/bootstrap_check.py
```

`native/build_compiler.ps1` remains the "stage 0 + embed" step: it produces the
first native compiler. The fixed-point check builds the second and third
compiler from the artifacts the first one produces.

## Verified on this checkout

Identical stdout to the Python reference VM (`spacelang run`) for:

- `bootstrap/demos/{hello,fib,collections,closure}.sp`
- `tests/fixtures/v0/quine.sp` (exercises the `*.names.json` sidecar path)

Rough speed on a 20,000-iteration arithmetic loop (same `.sp`, same machine):

| Engine | Time |
| --- | --- |
| `spacelang run` (Python reference VM) | 375 ms |
| `spvm.exe` (this native VM) | 11 ms |

So the machine is ~25–34× faster than the Python VM and starts in ~2 ms
instead of ~90 ms. The `csrc/` pybind11 engine is a different thing: it needs
Python and calls back into it for globals, cells, closures and builtins.

## Supported

- Canonical **`.sp` v2** (`[55, 2]` header, UTF-8 byte-encoded `PUSH_STR`, zig-zag relative jumps, marker `49`; v1 `[55, 1]` also accepted by `spvm.cpp`)
  name table). Legacy v0 files are lifted by `spacelang/compat_v0.py` in the
  Python toolchain; see [../LEGACY_V0.md](../LEGACY_V0.md).
- The full 49-opcode Core IR (0..48) shared with `csrc/sp_standalone_vm.hpp`:
  `PUSH_INT`/`PUSH_STR` (with arbitrary-precision `BigInt`), globals, locals,
  cells, unified `MAKE_CLOSURE` (full argument binding), `OP` ids `1–34`
  (including in-place augmented ops `23–34`) plus `UNARY_INVERT`, `STACK`,
  jumps, `GET_ITER`/`FOR_ITER`, `UNPACK_SEQUENCE`, `BUILD_*`, `CONCAT`,
  `LIST_EXTEND`, `DICT_MERGE`/`UPDATE`, `BUILD_SLICE`, `CALL_USER`/
  `CALL_BUILTIN*`/`CALL_OBJ*`, `IMPORT` (`math`, `random`, `sys`,
  `spacelang.std`), `GET_ATTR`, `TRY`/`END_TRY`/`RAISE`, `DEF`/`RET`/`HALT`.
- Builtins: `print` (with `sep`/`end`), `input`, `len`, `int`, `float`, `str`,
  `bool`, `abs`, `range`, `type`, `open`, `getattr`, `callable`, `repr`,
  `isinstance`, `set`.
- Methods: full standalone `str`/`list`/`tuple`/`dict`/`set`/`int`/`File` and
  `spacelang.std` typed-array methods (including `str.format`).
- Python-compatible printing of containers (`{'a': 1}`, `[(1, 2)]`, `(1,)`,
  `set()`), floor division/modulo sign rules, UTF-8 codepoint indexing/length,
  container `NaN` equality, and `RuntimeGuard` cycle cleanup.

## Not supported (fails with a clear message)

- Host-Python-only modules (`os`, `re`, `os.system`, `re.compile`) and
  `STORE_ATTR` / `setattr()` on built-in objects. Use the Python or pybind11
  engines for those.
- `type(x)` returns a type *name* string (there are no first-class type
  objects); `%`-style formatting is absent.
- Dictionaries use insertion-ordered linear lookup (fine for program-sized
  dicts, not for large tables).

## Executing `.sp` in native form

The VM executes `.sp` source artifacts. `embed.py` creates a single executable
by linking the native VM and program artifact together. Direct machine-code
translation is a separate implementation choice.

## Layout

| File | Purpose |
| --- | --- |
| `spvm.cpp` | Thin C++20 CLI & embeddable facade over `csrc/sp_standalone_vm.hpp` |
| `spvm.exe` | Built artifact (2.7 MB, static) |
| `spc.py` | The compiler, written in the SpaceLang subset |
| `spc.sp` | Compiled `.sp` artifact for the compiler (build output, gitignored) |
| `compiler.cpp` | `compiler.exe` entry point: embedded `spc.sp` + VM |
| `build.ps1`, `build.sh` | Build the runner |
| `build_compiler.ps1` | Build `compiler.exe` (stage 0 + blob + link) |
| `embed.py` | Program + VM → single-file executable |
| `make_blob.py` | `.sp` bytes → C++ header |
| `examples/` | `tour.py`, `flow.py` — sample inputs for `compiler.exe` |
