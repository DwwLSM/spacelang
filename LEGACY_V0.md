# SpaceLang Legacy Format Reference (`.sp` v0)

This document preserves the complete specification of **SpaceLang `.sp` v0** (the original wire format and opcode table used in versions `0.1.0` through `0.2.5`) and explains how it maps to the canonical Core IR (encoded as `.sp` v1 `[55, 1]` and v2 `[55, 2]` with UTF-8 `PUSH_STR`).

> **Looking for the current format?** See [documentation.md](documentation.md#instruction-set-reference) for the canonical Core IR (`0..48`), `[55, 2]` v2 magic header (UTF-8 byte-encoded `PUSH_STR`), and zig-zag relative jumps.

---

## 1. Why `.sp` v0 was replaced by v1

In SpaceLang's unary whitespace encoding, every numeric token `N` is serialized as `N` ASCII spaces followed by a newline. Four historical design choices in v0 caused severe whitespace bloat and multi-file maintenance friction:

1. **`USER_FUNC_ID_BASE = 10000`:** User-defined functions started at ID `10000` (`CALL 10000 n`, `DEF 10000 n`) to share a single `CALL` opcode with builtins (`0..16`, `1000..5000`). Every single user function call site or `DEF` header emitted **10,000+ spaces**.
2. **Absolute jump targets:** `JMP`, `JZ`, `JNZ`, `FOR_ITER`, and `TRY` encoded absolute instruction indices (`0..N-1`). In large programs like the self-hosted VM (`sp_vm.sp`) or compiler (`spc.sp`), loops near instruction 8,000 emitted **~8,000 spaces per branch**.
3. **Sparse module builtin IDs (`1000..5000`):** `math.*` used `1000..1008`, `random.*` used `2000..2001`, `os.system` used `3000`, `re.compile` used `4000`, and `sys.exit` used `5000` — thousands of spaces per call.
4. **Fragmented opcodes & the `53` gap:** Five historical `MAKE_CLOSURE*` variants (`36`, `41`, `42`, `43`, `49`), redundant `LOAD_ARG` (`19`) / `SETUP_WITH` (`28`) / 1-arg `INDEX` (`13`), and reserving opcode `53` for the name-table trailer left an awkward gap before `UNARY_INVERT` (`54`).

### Measured size impact (v0 vs. v1)

| Artifact | Legacy v0 (`0.2.5`) | Canonical v1 | Reduction |
| --- | ---: | ---: | ---: |
| `bootstrap/sp_vm.sp` | `2,821,323` B | `534,897` B | **-81.04%** (`5.27×` smaller) |
| `spc2.sp` / `spc3.sp` (self-hosted compiler) | `5,598,651` B | `501,437` B | **-91.04%** (`11.17×` smaller) |
| `bootstrap/demos/closure.sp` | `101,251` B | `9,894` B | -90.2% |
| `bootstrap/demos/fib.sp` | `49,671` B | `6,095` B | -87.7% |
| `bootstrap/demos/hello.sp` | `26,887` B | `6,904` B | -74.3% |

---

## 2. Automatic backward compatibility (`spacelang/compat_v0.py`)

The Python toolchain (`spacelang run`, `spacelang disasm`, `decode()`, `parse()`, `assemble()`, OPT_SP, and `verify_behavioral`) continues to load and run legacy v0 `.sp` files and v0 `.spasm` listings automatically:

- **Unambiguous detection:** Versioned `.sp` files start with the two-token whitespace magic header `55, <version>` (`SP_MAGIC_PREFIX = 55`; currently v2 `[55, 2]`, with v1 `[55, 1]` also supported). Because every valid v0 `.sp` file begins with an opcode in `0..52` or `54`, any non-empty stream whose first token is not `55` is automatically routed to `spacelang/compat_v0.py`.
- **Strict error on bad headers:** A truncated `[55]` stream or unknown version `[55, version]` (outside `{1, 2}`) raises `ParseError` rather than falling back to v0.
- **Single-IR isolation:** `spacelang/compat_v0.py` lifts v0 tokens (and v0 `.spasm` mnemonics) into the single canonical Core IR `Program` at the entry boundary. Neither `peephole.py`, `vm_py.py`, `equivalence.py`, nor `csrc/vm.cpp` contains any v0 special cases.
- **Standalone/self-hosted runtimes accept v1 and v2 only:** `native/spvm.cpp` and `bootstrap/sp_vm.py` accept `[55, 1]` and `[55, 2]` files to stay lightweight. To upgrade an old v0 `.sp` file to v2:

```python
from pathlib import Path
from spacelang import decode, encode

program = decode(Path("legacy_v0.sp").read_text(encoding="utf-8"))
Path("upgraded_v1.sp").write_text(encode(program, include_names=bool(program.names)), encoding="utf-8")
```

Or via the CLI:

```bash
spacelang disasm legacy_v0.sp -o upgraded.spasm
spacelang asm upgraded.spasm upgraded_v1.sp
```

---

## 3. Side-by-side wire format comparison

| Property | Legacy `.sp` v0 | Canonical `.sp` v1 |
| --- | --- | --- |
| File header | *(none — starts directly at first opcode)* | `55, 1` (55 spaces + `\n` + 1 space + `\n`) |
| Opcode range | `0..52`, `54` (gap at `53`) | Contiguous `0..48` (`0..15` = hottest ops) |
| User function IDs | `10000+` (`USER_FUNC_ID_BASE = 10000`) | Dense 0-based `0..F-1` |
| Calls | Shared `CALL` (`1`) / `CALL_KW` (`2`) | Split `CALL_USER` (`7`) vs. `CALL_BUILTIN` (`8`) / `CALL_BUILTIN_KW` (`38`) |
| Jump targets | Absolute instruction index `target` | Zig-zag relative offset `encode_zigzag(target - ip)` |
| `TRY` targets | `0` (absent) or absolute `target` | `0` (absent) or zig-zag `target - ip` (non-zero `target != ip`) |
| `INDEX` operands | 1 unused operand (`INDEX 0`) | 0 operands (`INDEX`) |
| Closure creation | 5 opcodes (`36`, `41`, `42`, `43`, `49`) | Single unified 8-arg `MAKE_CLOSURE` (`40`) with `flags` |
| Module builtins | Sparse `1000..5000` | Dense `17..30` |
| Name-table trailer | Marker `53` (`V0_NAME_TABLE_OPCODE`) | Marker `49` (`NAME_TABLE_MARKER`) |

### Concrete token example (`print(2 + 3)`)

**Legacy v0 assembly & tokens:**

| v0 Assembly | v0 Tokens |
| --- | --- |
| `PUSH_INT 2` | `7, 4` |
| `PUSH_INT 3` | `7, 6` |
| `OP 1` | `5, 1` |
| `CALL 0 1` | `1, 0, 1` |
| `STACK 3` | `6, 3` |
| `HALT` | `29` |

**Canonical v1 assembly & tokens:**

| v1 Assembly | v1 Tokens |
| --- | --- |
| *(v1 header)* | `55, 1` |
| `PUSH_INT 2` | `1, 4` |
| `PUSH_INT 3` | `1, 6` |
| `OP 1` | `6, 1` |
| `CALL_BUILTIN 0 1` | `8, 0, 1` |
| `STACK 3` | `13, 3` |
| `HALT` | `48` |

---

## 4. Complete legacy v0 opcode table (`0..52, 54`) and v1 lifting map

All definitions below match `V0_OP` and `lift_v0_program()` in [spacelang/compat_v0.py](spacelang/compat_v0.py).

| v0 ID | v0 Mnemonic | v0 Operands | Lifted v1 Instruction |
| ---: | --- | --- | --- |
| 0 | `NOP` | — | `0 NOP` |
| 1 | `CALL` | `id, nargs` | `id >= 10000` → `7 CALL_USER (fid', nargs)`; else `8 CALL_BUILTIN (bid', nargs)` |
| 2 | `CALL_KW` | `id, npos, nkw` | `38 CALL_BUILTIN_KW (bid', npos, nkw)` |
| 3 | `CALL_OBJ` | `nargs` | `35 CALL_OBJ (nargs)` |
| 4 | `IMPORT` | `module_id` | `44 IMPORT (module_id)` |
| 5 | `OP` | `op_id` | `6 OP (op_id)` |
| 6 | `STACK` | `subop` | `13 STACK (subop)` |
| 7 | `PUSH_INT` | `zigzag_int` | `1 PUSH_INT (zigzag_int)` |
| 8 | `PUSH_STR` | `len, codepoint...` | `15 PUSH_STR (len, codepoint...)` |
| 9 | `LOAD_GLOBAL` | `name_id` | `4 LOAD_GLOBAL (name_id)` |
| 10 | `STORE_GLOBAL` | `name_id` | `5 STORE_GLOBAL (name_id)` |
| 11 | `GET_ATTR` | `name_id` | `19 GET_ATTR (name_id)` |
| 12 | `CALL_METHOD` | `name_id, nargs` | `9 CALL_METHOD (name_id, nargs)` |
| 13 | `INDEX` | `unused` | `14 INDEX` *(drops unused operand)* |
| 14 | `BUILD_LIST` | `count` | `24 BUILD_LIST (count)` |
| 15 | `BUILD_TUPLE` | `count` | `25 BUILD_TUPLE (count)` |
| 16 | `CONCAT` | `count` | `29 CONCAT (count)` |
| 17 | `DEF` | `func_id, nargs` | `17 DEF (fid', nargs)` *(sorted compaction to `0..F-1`)* |
| 18 | `RET` | — | `16 RET` |
| 19 | `LOAD_ARG` | `slot` | `2 LOAD_LOCAL (slot)` |
| 20 | `LOAD_LOCAL` | `slot` | `2 LOAD_LOCAL (slot)` |
| 21 | `STORE_LOCAL` | `slot` | `3 STORE_LOCAL (slot)` |
| 22 | `JMP` | `abs_target` | `10 JMP (target)` |
| 23 | `JZ` | `abs_target` | `11 JZ (target)` |
| 24 | `JNZ` | `abs_target` | `12 JNZ (target)` |
| 25 | `RAISE` | — | `47 RAISE` |
| 26 | `TRY` | `abs_catch, abs_finally` | `45 TRY (catch, finally)` |
| 27 | `END_TRY` | — | `46 END_TRY` |
| 28 | `SETUP_WITH` | — | `13 STACK 3` *(`DROP`)* |
| 29 | `HALT` | — | `48 HALT` |
| 30 | `GET_ITER` | — | `22 GET_ITER` |
| 31 | `FOR_ITER` | `abs_target` | `23 FOR_ITER (target)` |
| 32 | `STORE_ATTR` | `name_id` | `20 STORE_ATTR (name_id)` |
| 33 | `STORE_INDEX` | — | `21 STORE_INDEX` |
| 34 | `UNPACK_SEQUENCE` | `count` | `30 UNPACK_SEQUENCE (count)` |
| 35 | `PUSH_NONE` | — | `18 PUSH_NONE` |
| 36 | `MAKE_CLOSURE` | `fid, nfree, nargs` | `40 MAKE_CLOSURE (fid', nfree, 0, nargs, 0, 0, 0, 4)` *(legacy flag `4`)* |
| 37 | `CELLIFY` | `slot` | `41 CELLIFY (slot)` |
| 38 | `LOAD_CELL_REF` | `slot` | `42 LOAD_CELL_REF (slot)` |
| 39 | `LOAD_DEREF` | `index` | `43 LOAD_DEREF (index)` |
| 40 | `CALL_OBJ_KW` | `npos, nkw` | `36 CALL_OBJ_KW (npos, nkw)` |
| 41 | `MAKE_CLOSURE_SIG` | `fid, nfree, npos, ndef` | `40 MAKE_CLOSURE (fid', nfree, 0, npos, 0, ndef, 0, 0)` |
| 42 | `MAKE_CLOSURE_KWONLY` | `fid, nfree, npos, nkwonly, npos_def, nkw_def` | `40 MAKE_CLOSURE (fid', nfree, 0, npos, nkwonly, npos_def, nkw_def, 0)` |
| 43 | `MAKE_CLOSURE_ARGS` | `fid, nfree, npos, nkwonly, npos_def, nkw_def, varargs, kwargs` | `40 MAKE_CLOSURE (fid', nfree, 0, npos, nkwonly, npos_def, nkw_def, flags)` |
| 44 | `BUILD_DICT` | `count` | `26 BUILD_DICT (count)` |
| 45 | `CALL_OBJ_EX` | — | `37 CALL_OBJ_EX` |
| 46 | `CALL_BUILTIN_EX` | `bid` | `39 CALL_BUILTIN_EX (bid')` |
| 47 | `LIST_EXTEND` | — | `31 LIST_EXTEND` |
| 48 | `DICT_MERGE` | — | `32 DICT_MERGE` |
| 49 | `MAKE_CLOSURE_POSONLY` | `fid, nfree, nposonly, npos, nkwonly, npos_def, nkw_def, varargs, kwargs` | `40 MAKE_CLOSURE (fid', nfree, nposonly, npos, nkwonly, npos_def, nkw_def, flags)` |
| 50 | `DICT_UPDATE` | — | `33 DICT_UPDATE` |
| 51 | `BUILD_SET` | `count` | `27 BUILD_SET (count)` |
| 52 | `BUILD_SLICE` | — | `28 BUILD_SLICE` |
| *(53)* | *(name-table trailer)* | `len, json_codepoint...` | Decoded into `Program.names` *(v1 uses marker `49`)* |
| 54 | `UNARY_INVERT` | — | `34 UNARY_INVERT` |

### Function ID compaction rules

- Defined `DEF` function IDs in a v0 program (typically `10000, 10001, ...`) are sorted ascending and deterministically compacted to `0, 1, ..., F-1`, preserving original declaration ordering and `verify_behavioral` function pairing.
- References to undefined user function IDs (in `CALL >= 10000` or `MAKE_CLOSURE*`) are mapped to out-of-range sentinel IDs (`>= F`) so they still raise `UndefinedFunc` instead of aliasing a valid `0..F-1` function.

---

## 5. Legacy v0 module builtin ID remapping

Core builtins `0..16` (`print` through `set`) are identical in v0 and v1. Legacy sparse module builtin IDs (`1000..5000`) are remapped to dense v1 `BuiltinID` values (`17..30`):

| v0 Builtin ID | v1 Builtin ID | Function |
| ---: | ---: | --- |
| 1000 | 17 | `math.sqrt` |
| 1001 | 18 | `math.sin` |
| 1002 | 19 | `math.cos` |
| 1003 | 20 | `math.tan` |
| 1004 | 21 | `math.floor` |
| 1005 | 22 | `math.ceil` |
| 1006 | 23 | `math.fabs` |
| 1007 | 24 | `math.exp` |
| 1008 | 25 | `math.log` |
| 2000 | 26 | `random.random` |
| 2001 | 27 | `random.randint` |
| 3000 | 28 | `os.system` |
| 4000 | 29 | `re.compile` |
| 5000 | 30 | `sys.exit` |

**Anti-aliasing guard:** In v0, builtin IDs `17..30` were undefined. `remap_v0_builtin()` maps any raw v0 builtin ID in `17..30` to `1000 + id` so a broken v0 file calling `CALL 17 1` still raises `UndefinedFunc` rather than silently invoking v1 `math.sqrt`.

---

## 6. Legacy v0 `.spasm` assembly aliases

`spacelang/asm.py` accepts legacy v0 assembly listings and lifts them through `spacelang/compat_v0.py`, while `spacelang/disasm.py` always emits canonical v1 assembly:

- Supported v0-only mnemonics: `CALL`, `CALL_KW`, `LOAD_ARG`, `SETUP_WITH`, `MAKE_CLOSURE_SIG`, `MAKE_CLOSURE_KWONLY`, `MAKE_CLOSURE_ARGS`, `MAKE_CLOSURE_POSONLY`, as well as 1-arg `INDEX 0` and 3-arg `MAKE_CLOSURE fid nfree nargs`.
- **No mixing:** Mixing v0-only mnemonics (`CALL`, `LOAD_ARG`, `MAKE_CLOSURE_SIG`, ...) and v1-only mnemonics (`CALL_USER`, `CALL_BUILTIN`, `CALL_BUILTIN_KW`) in the same `.spasm` file is rejected with `ParseError` to prevent `func_id` remapping collisions.

---

## 7. Frozen v0 regression corpus

Backward compatibility is continuously verified against real v0 `.sp` artifacts checked into the repository:

- `tests/fixtures/v0/hello.sp`
- `tests/fixtures/v0/fib.sp`
- `tests/fixtures/v0/collections.sp`
- `tests/fixtures/v0/closure.sp`
- `tests/fixtures/v0/quine.sp` (v0 quine with `.names.json` sidecar)
- `tests/test_compat_v0.py` (covers frozen fixtures, handcrafted v0 opcodes `LOAD_ARG`/`SETUP_WITH`/all 5 `MAKE_CLOSURE*`/`UNARY_INVERT = 54`/`CALL 1000..5000`, `17..30` anti-aliasing, bad magic headers `[55]`/`[55, 2]`, v0 `.spasm` lifting, `py == cpp` parity, and `verify_behavioral` between v0 and v1 builds)
