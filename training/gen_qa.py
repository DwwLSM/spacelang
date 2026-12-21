"""Grounded SpaceLang natural-language Q&A & Studio-context chat generator (Tiers A + B).

Generates compiler-grounded, non-thinking prose Q&A records for the `spacelang_qa`
SFT bucket with zero external ML dependencies:
  - Tier A (`doc_qa`): Deterministic ISA, language, `.sp` v2 wire format, `pyfront`
    subset, `spacelang.std`, `@spacelang.jit`, AOT, self-hosting, and `OPT_SP`
    Q&A synthesized directly from `spacelang/ir.py` and checked-in project specs.
    ~60% are paired with an *unrelated* Studio/Editor `(py, spasm)` pane via
    `spacelang.opt_sp.llm_proxy`'s exact `[Active OPT_SP page context] ... [User question]`
    format so the model learns to answer `[User question]` in prose instead of
    reflexively mirroring the active pane.
  - Tier B (`context_qa_*`): Scalable (30k-100k+) compiler-verified context-aware
    code explanation and debugging Q&A over `collected_python.jsonl` (or built-in
    seeds in `--dry-run`), where every factual claim (opcodes, `OP`/`STACK` codes,
    functions, printed output, `pyfront` error diagnostics) is derived directly from
    SpaceLang's AST, assembler, and `SafeCppVM`.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacelang.asm import assemble  # noqa: E402
from spacelang.disasm import disassemble  # noqa: E402
from spacelang.ir import (  # noqa: E402
    BINOP_SPECS,
    BuiltinID,
    ModuleID,
    NAME_TABLE_MARKER,
    OP,
    OPCODE_BY_ID,
    OPCODE_SPECS,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
)
from spacelang.opt_sp.llm_proxy import (  # noqa: E402
    MAX_CHAT_CONTEXT_CHARS,
    _build_chat_messages_for_model,
    _format_chat_context,
    chat_system_prompt,
    generated_core_reference,
)
from spacelang.pyfront import compile_py  # noqa: E402
from training.common import (  # noqa: E402
    append_jsonl,
    canonical_ast_hash,
    iter_jsonl,
    strip_spasm_annotations,
)
from training.gen_synthetic import (  # noqa: E402
    inject_forbidden_construct,
    mutate_program_semantics,
)
from training.verifier import verify_python_program  # noqa: E402

# Authoritative STACK 1..5 semantics matching `spacelang/vm_py.py`.
STACK_OP_DETAILS: dict[int, tuple[str, str, str]] = {
    1: ("dup", "[..., a] -> [..., a, a]", "duplicates the top value on the operand stack"),
    2: ("swap", "[..., a, b] -> [..., b, a]", "swaps the top two values on the operand stack"),
    3: ("drop", "[..., a] -> [...]", "pops and discards the top value on the operand stack"),
    4: ("over", "[..., a, b] -> [..., a, b, a]", "copies the second-from-top value onto the top of the operand stack"),
    5: ("rot", "[..., a, b, c] -> [..., b, c, a]", "rotates the top three stack values so the third moves to the top"),
}

BINOP_BY_ID: dict[int, tuple[str, str]] = {
    int(spec.op): (spec.op.name, spec.symbol) for spec in BINOP_SPECS
}
BINOP_MIN = min(BINOP_BY_ID)
BINOP_MAX = max(BINOP_BY_ID)
BINOP_COUNT = len(BINOP_BY_ID)
BINOP_RANGE_TEXT = f"{BINOP_MIN}..{BINOP_MAX}"

BUILTIN_NAME_BY_ID: dict[int, str] = {
    int(b): b.name.lower().replace("math_", "math.").replace("random_", "random.").replace("os_", "os.").replace("re_", "re.").replace("sys_", "sys.")
    for b in BuiltinID
}

MODULE_NAME_BY_ID: dict[int, str] = {
    0: "math",
    1: "random",
    2: "os",
    3: "re",
    4: "sys",
    5: "spacelang.std",
}

OPCODE_EXPLANATIONS: dict[str, str] = {
    "NOP": "performs no operation and advances the instruction pointer by one",
    "PUSH_INT": "pushes a signed integer literal (zigzag-encoded in `.sp` wire format) onto the operand stack",
    "LOAD_LOCAL": "pushes the value of a local variable slot in the active call frame (dereferencing a Cell if cellified)",
    "STORE_LOCAL": "pops the top stack value and stores it into a local variable slot in the active call frame",
    "LOAD_GLOBAL": "looks up a global variable by name table ID and pushes its value onto the stack",
    "STORE_GLOBAL": "pops the top stack value and binds it to a global name table ID",
    "OP": f"pops two operands (`rhs`, then `lhs`), applies binary operator code `{BINOP_RANGE_TEXT}` (arithmetic, comparison, membership/identity, bitwise, or in-place augmented assignment), and pushes the result",
    "CALL_USER": "calls a defined user function by `func_id` with `argc` positional arguments popped from the stack",
    "CALL_BUILTIN": "invokes a built-in function by `BuiltinID` (`0..30`, e.g., `0=print`, `2=len`, `8=range`) with `argc` positional arguments",
    "CALL_METHOD": "pops a receiver object and `argc` arguments and invokes a named method (e.g., `append`, `get`, `split`)",
    "JMP": "unconditionally jumps to a target instruction/label (stored as a zigzag relative offset in `.sp`)",
    "JZ": "pops the top stack value and jumps to the target label/IP if the value is falsy",
    "JNZ": "pops the top stack value and jumps to the target label/IP if the value is truthy",
    "STACK": "manipulates the operand stack using code `1..5` (`1=dup`, `2=swap`, `3=drop`, `4=over`, `5=rot`)",
    "INDEX": "pops a key/index and a container, then pushes `container[key]` (supports slices created by `BUILD_SLICE`)",
    "PUSH_STR": "pushes a Unicode string constant onto the stack (UTF-8 byte tokens `0..255` in `.sp` v2)",
    "RET": "pops the return value, exits the active user function frame, and pushes the return value onto the caller's stack",
    "DEF": "marks the entry point of a user function (`func_id` and parameter count) used to build the function table",
    "PUSH_NONE": "pushes the singleton `None` value onto the operand stack",
    "GET_ATTR": "pops an object and pushes the named attribute `obj.attr`",
    "STORE_ATTR": "pops a value and target object and assigns `obj.attr = value`",
    "STORE_INDEX": "pops a value, index/slice, and container, then performs `container[index] = value`",
    "GET_ITER": "pops an iterable and pushes an iterator object for loop traversal",
    "FOR_ITER": "advances the iterator on top of the stack and pushes the next item, or pops the iterator and jumps to the loop exit when exhausted",
    "BUILD_LIST": "pops `count` items from the stack and pushes a new list preserving push order",
    "BUILD_TUPLE": "pops `count` items from the stack and pushes a new tuple preserving push order",
    "BUILD_DICT": "pops `count` key-value pairs from the stack and pushes a new dict",
    "BUILD_SET": "pops `count` items from the stack and pushes a new set",
    "BUILD_SLICE": "pops `step`, `upper`, and `lower` from the stack and pushes a `slice(lower, upper, step)` object",
    "CONCAT": "pops `count` homogeneous values (strings, bytes, lists, or tuples) and pushes their concatenation",
    "UNPACK_SEQUENCE": "pops an iterable of exact length `count` and pushes its unpacked elements onto the stack",
    "LIST_EXTEND": "pops an iterable and extends the list beneath it on the stack in place (used for list unpacking `[*a, *b]`)",
    "DICT_MERGE": "pops a mapping and merges its entries into the dict beneath it, raising on duplicate keyword keys",
    "DICT_UPDATE": "pops a mapping and updates the dict beneath it in place (used for dict literal unpacking `{**a, **b}`)",
    "UNARY_INVERT": "pops an integer/bool operand and pushes its bitwise complement `~x`",
    "CALL_OBJ": "pops a callable object (such as a closure, lambda, or imported function) and `argc` positional arguments, then calls it",
    "CALL_OBJ_KW": "calls a callable object with both positional arguments and named keyword arguments",
    "CALL_OBJ_EX": "calls a callable object using dynamically unpacked `*args` tuple and `**kwargs` dict",
    "CALL_BUILTIN_KW": "invokes a built-in function by `BuiltinID` with positional and keyword arguments",
    "CALL_BUILTIN_EX": "invokes a built-in function by `BuiltinID` with unpacked `*args` and `**kwargs`",
    "MAKE_CLOSURE": "constructs a closure object capturing `cell_count` outer cells plus parameter signature metadata, defaults, and varargs/kwargs flags",
    "CELLIFY": "wraps a local variable slot in a mutable `Cell` container so nested functions can capture and update it via `nonlocal`",
    "LOAD_CELL_REF": "pushes the `Cell` reference itself (rather than its value) from a local slot so `MAKE_CLOSURE` can capture it",
    "LOAD_DEREF": "pushes a captured closure `Cell` object from the active frame's closure cell list",
    "IMPORT": "imports a supported built-in SpaceLang module by `ModuleID` (`0=math`, `1=random`, `2=os`, `3=re`, `4=sys`, `5=spacelang.std`) and pushes the module object",
    "TRY": "begins a Core IR exception-handling region specifying optional `catch` and `finally` jump targets",
    "END_TRY": "marks the end of a `TRY`, catch, or finally handler block in Core IR",
    "RAISE": "pops an exception value/message and unwinds the active Core IR `TRY` handler stack (or aborts if uncaught)",
    "HALT": "stops VM execution; if a value remains on top of the operand stack, it becomes the program's return value",
}

# Distractor programs attached to Studio/Editor context traps (includes the canonical Studio starter!).
_DISTRACTOR_PY_SNIPPETS: tuple[str, ...] = (
    "r = (3 - 4) / 5\nprint(r)\n",
    "x = 6 * 7\nprint(x)\n",
    "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n - 1) + fib(n - 2)\nprint(fib(8))\n",
    "xs = [i * i for i in range(5)]\nprint(sum(xs))\n",
    "def clamp(v, lo, hi):\n    if v < lo:\n        return lo\n    if v > hi:\n        return hi\n    return v\nprint(clamp(12, 0, 10))\n",
    "import math\nprint(math.gcd(48, 18))\n",
    "d = {'a': 1, 'b': 2}\nprint(d['a'] + d['b'])\n",
    "def make_adder(k):\n    def add(x):\n        return x + k\n    return add\nf = make_adder(5)\nprint(f(7))\n",
    "a = 15\nb = 6\nprint((a ^ b) << 1)\n",
    "import spacelang.std as std\narr = std.IntArray([3, 1, 4, 1, 5])\nstd.sort(arr)\nprint(std.sum(arr))\n",
    "s = 'space'\nprint(s + 'lang', len(s))\n",
    "total = 0\nfor i in range(1, 6):\n    total += i\nprint(total)\n",
)

_CORE_REF_BEFORE_YOU_ANSWER = (
    "\n\n## Before you answer\n"
    "The text above is this project's own README and documentation: it holds "
    "the instruction set with its OP codes, the .sp file format and the "
    "assembly syntax. Answer from it. Give a program as a ```spasm listing "
    "using those mnemonics; the server compiles it to the encoded form, so "
    "you never write runs of spaces. If an earlier turn of this conversation "
    "claimed the instruction set or the token table was unavailable, that turn "
    "was wrong — you have it above. If the documents genuinely do not cover "
    "something, say so plainly instead of inventing operands."
)


# Curated QA prompts must leave room for prose answers inside the 4096-token SFT window.
# ~11.5k chars of docs + context (~3.2k-3.8k tokens for mixed English/code) stays safely
# under the window after the assistant target is appended.
MAX_QA_PROMPT_CHARS = 11_500


def build_chat_prompt_messages(
    page: str,
    question: str,
    context: dict[str, Any] | None = None,
    *,
    prompt_style: str = "system_only",
) -> list[dict[str, str]]:
    """Build exact OPT_SP chat messages in `system_only`, `core_ref`, or `full_live` style.

    All three styles use `llm_proxy._format_chat_context(context)` and the exact
    `[User question]` delimiter whenever `context` is non-empty.
    """
    history = [{"role": "user", "content": question}]
    if prompt_style == "full_live":
        return _build_chat_messages_for_model(page, history, context)

    sys_prompt = chat_system_prompt(page)
    if prompt_style == "core_ref":
        sys_prompt = (
            sys_prompt
            + "\n\n## Project README and documentation (authoritative)\n\n"
            + generated_core_reference()
            + _CORE_REF_BEFORE_YOU_ANSWER
        )
    user_content = question
    if context:
        user_content = f"{_format_chat_context(context)}\n\n[User question]\n{question}"
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]


def _compile_distractor_bank() -> list[dict[str, str]]:
    bank: list[dict[str, str]] = []
    for py_src in _DISTRACTOR_PY_SNIPPETS:
        prog = compile_py(py_src)
        ann = disassemble(prog).strip()
        clean = strip_spasm_annotations(ann)
        bank.append({"py": py_src.strip(), "spasm_clean": clean, "spasm_annotated": ann})
    return bank


def _make_studio_context(
    entry: Mapping[str, str],
    *,
    rng: random.Random,
    annotated_input_ratio: float,
    page: str,
) -> dict[str, Any]:
    use_ann = (
        annotated_input_ratio > 0.0
        and entry["spasm_annotated"] != entry["spasm_clean"]
        and rng.random() < annotated_input_ratio
    )
    spasm_text = entry["spasm_annotated"] if use_ann else entry["spasm_clean"]
    if page == "studio":
        return {
            "mode": "studio",
            "py_state": rng.choice(("synced", "synced", "stale")),
            "py": entry["py"],
            "spasm": spasm_text,
        }
    return {
        "mode": "spasm",
        "spasm": spasm_text,
    }


def _pick_prompt_style(rng: random.Random, *, tier: str) -> str:
    # `full_live` injects 19.6k-22.5k chars (~5k-6k tokens), which overflows a 4096-token
    # SFT window and is silently dropped by train_sft.py. Its share is folded into
    # `core_ref` (the authoritative doc wrapper) so every generated prompt fits safely.
    r = rng.random()
    if tier == "a":
        if r < 0.50:
            return "core_ref"
        return "system_only"
    # Tier B scales to 30k-100k+ rows: keep token lengths compact while preserving live parity.
    if r < 0.23:
        return "core_ref"
    return "system_only"


def _prompt_char_count(messages: Sequence[Mapping[str, str]]) -> int:
    """Total characters of the prompt (everything except the final assistant target)."""
    return sum(
        len(str(m.get("content") or ""))
        for m in messages
        if str(m.get("role") or "") != "assistant"
    )


def _build_budgeted_qa_messages(
    page: str,
    question: str,
    context: dict[str, Any] | None,
    *,
    prompt_style: str,
) -> tuple[list[dict[str, str]], str]:
    """Build messages and downgrade `core_ref` -> `system_only` if the prompt budget is exceeded."""
    messages = build_chat_prompt_messages(page, question, context, prompt_style=prompt_style)
    if prompt_style == "core_ref" and _prompt_char_count(messages) > MAX_QA_PROMPT_CHARS:
        prompt_style = "system_only"
        messages = build_chat_prompt_messages(page, question, context, prompt_style=prompt_style)
    return messages, prompt_style


# ------------------------------------------------------------------ Tier A: Authoritative ISA & Docs Q&A


def _build_tier_a_catalog() -> list[tuple[str, tuple[str, ...], str]]:
    """Return `(slug, question_variants, grounded_prose_answer)` from live repo truth."""
    items: list[tuple[str, tuple[str, ...], str]] = []

    # 1. STACK overview & individual STACK 1..5 codes.
    stack_summary = (
        "In SpaceLang Core IR, `STACK <code>` (opcode 13) performs direct operand-stack manipulation "
        "without touching locals or globals. There are five stack operation codes:\n"
        "- `STACK 1` (`dup`): duplicates the top stack value (`[..., a] -> [..., a, a]`).\n"
        "- `STACK 2` (`swap`): swaps the top two stack values (`[..., a, b] -> [..., b, a]`).\n"
        "- `STACK 3` (`drop`): pops and discards the top stack value (`[..., a] -> [...]`).\n"
        "- `STACK 4` (`over`): copies the second-from-top value to the top (`[..., a, b] -> [..., a, b, a]`).\n"
        "- `STACK 5` (`rot`): rotates the top three values so the third moves to the top (`[..., a, b, c] -> [..., b, c, a]`).\n\n"
        "For example, statements that ignore a function's return value (such as `print(...)`) emit `STACK 3` to drop the unused `None` result."
    )
    items.append(
        (
            "stack_overview",
            (
                "what does stack do",
                "What does the STACK instruction do in SpaceLang?",
                "List all STACK operation codes in SpaceLang assembly.",
                "How does STACK work in .spasm?",
            ),
            stack_summary,
        )
    )
    for code, (name, effect, desc) in STACK_OP_DETAILS.items():
        ans = (
            f"`STACK {code}` is the `{name}` stack instruction in SpaceLang Core IR (opcode 13). "
            f"It {desc}, transforming the operand stack as `{effect}`."
        )
        items.append(
            (
                f"stack_{code}_{name}",
                (
                    f"what does STACK {code} do?",
                    f"Explain `STACK {code}` in SpaceLang assembly.",
                    f"Which STACK code performs `{name}` in SpaceLang?",
                ),
                ans,
            )
        )

    # 2. Binary OP overview & individual codes, derived from BINOP_SPECS.
    op_list_str = ", ".join(f"`{code}` (`{sym}`)" for code, (_nm, sym) in sorted(BINOP_BY_ID.items()))
    items.append(
        (
            "binop_overview",
            (
                "What does the OP instruction do in SpaceLang?",
                "List all binary OP codes in SpaceLang Core IR.",
                "what are the OP numbers in spasm?",
            ),
            (
                "In SpaceLang Core IR, `OP <code>` (opcode 6) pops two operands from the stack (`rhs` first, then `lhs`), "
                f"applies the binary operator identified by `code` (`{BINOP_RANGE_TEXT}`), and pushes the result. "
                f"The {BINOP_COUNT} operator codes are: {op_list_str}."
            ),
        )
    )
    for code, (enum_name, sym) in sorted(BINOP_BY_ID.items()):
        if sym.endswith("="):
            ans = (
                f"In SpaceLang assembly, `OP {code}` (`BinOp.{enum_name}`) applies the in-place `{sym}` operator. "
                f"It pops `rhs`, then `lhs` from the operand stack, evaluates `lhs {sym} rhs` "
                "(mutating mutable operands in place), and pushes the result."
            )
        else:
            ans = (
                f"In SpaceLang assembly, `OP {code}` (`BinOp.{enum_name}`) applies the `{sym}` operator. "
                f"It pops `rhs`, then `lhs` from the operand stack, evaluates `lhs {sym} rhs`, and pushes the result."
            )
        items.append(
            (
                f"binop_{code}_{enum_name.lower()}",
                (
                    f"what does OP {code} do?",
                    f"What operator is `OP {code}` in SpaceLang `.spasm`?",
                    f"Which `OP` code represents `{sym}` in SpaceLang?",
                ),
                ans,
            )
        )

    # 3. Every one of the 49 Core IR opcodes (0..48).
    for spec in OPCODE_SPECS:
        op_id = int(spec.op)
        op_name = spec.op.name
        desc = OPCODE_EXPLANATIONS.get(op_name, "is a canonical SpaceLang v1 Core IR instruction")
        arg_note = (
            f"It takes {len(spec.arg_kinds)} operand(s) ({', '.join(k.value for k in spec.arg_kinds)})."
            if spec.arg_kinds
            else "It takes no operands."
        )
        ans = f"`{op_name}` is SpaceLang Core IR opcode `{op_id}` (out of 49 opcodes, `0..48`). It {desc}. {arg_note}"
        items.append(
            (
                f"opcode_{op_id}_{op_name.lower()}",
                (
                    f"What does `{op_name}` do in SpaceLang?",
                    f"Explain opcode {op_id} (`{op_name}`) in SpaceLang assembly.",
                ),
                ans,
            )
        )

    # 4. ModuleID (IMPORT 0..5) & key CALL_BUILTIN IDs.
    mod_str = ", ".join(f"`{mid}` = `{name}`" for mid, name in sorted(MODULE_NAME_BY_ID.items()))
    items.append(
        (
            "import_modules",
            (
                "Which modules can be imported in SpaceLang?",
                "What are the IMPORT module IDs in SpaceLang assembly?",
                "what modules does spacelang support",
            ),
            (
                f"SpaceLang's `IMPORT <id>` instruction (opcode 44) supports 6 built-in module IDs: {mod_str}. "
                "Third-party packages and other standard-library modules like `collections`, `itertools`, or `numpy` "
                "are not supported in `pyfront`."
            ),
        )
    )
    builtin_highlights = ", ".join(
        f"`{bid}`=`{BUILTIN_NAME_BY_ID[bid]}`" for bid in (0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 17, 26, 27)
    )
    items.append(
        (
            "builtins_overview",
            (
                "How does CALL_BUILTIN work in SpaceLang?",
                "What builtin IDs are used by CALL_BUILTIN?",
                "what does CALL_BUILTIN 0 1 mean",
            ),
            (
                "In SpaceLang Core IR, `CALL_BUILTIN <id> <argc>` (opcode 8) pops `argc` positional arguments and invokes "
                f"built-in function `<id>` (`0..30`). Common IDs include {builtin_highlights}. "
                "For example, `CALL_BUILTIN 0 1` calls `print` with 1 argument and pushes `None` (usually followed by `STACK 3` to drop it)."
            ),
        )
    )

    # 5. Core conceptual, architecture, tooling, std, JIT, AOT, self-hosting Q&A.
    conceptual_items: tuple[tuple[str, tuple[str, ...], str], ...] = (
        (
            "what_is_spacelang",
            (
                "what is spacelang",
                "What is SpaceLang?",
                "Give me a quick overview of SpaceLang.",
                "Explain SpaceLang in plain English.",
            ),
            (
                "SpaceLang is a compact stack-based programming language and compiler toolkit whose canonical source "
                "format is `.sp`—a whitespace-encoded representation of a 49-opcode Core IR (`0..48`). "
                "It provides a readable assembly view (`.spasm`), an optional Python-subset frontend (`pyfront.py`), "
                "a peephole optimizer, multiple verified execution engines (Python reference VM, C++20 native VM, "
                "in-browser Wasm VM, and C++20 AOT compiler with `@spacelang.jit` and `spacelang.std`), "
                "a self-hosting compiler fixed point, and the `OPT_SP` visual debugger and Studio."
            ),
        ),
        (
            "sp_vs_spasm_vs_py",
            (
                "What is the difference between .sp, .spasm, and .py in SpaceLang?",
                "difference between .sp and .spasm",
                "How do .sp, .spasm, .spz, and .py relate to each other?",
            ),
            (
                "In SpaceLang, `.sp` is the canonical whitespace-encoded source format (runs of spaces and newlines), "
                "`.spz` is a gzip-compressed `.sp` container, `.spasm` is a human-readable mnemonic assembly view of the "
                "exact same 49-opcode Core IR (bidirectional with `.sp`), and `.py` is an optional bounded Python-subset "
                "surface syntax that `pyfront.py` lowers into Core IR. Supporting `.py` input is convenience sugar—it does "
                "not make SpaceLang full CPython."
            ),
        ),
        (
            "sp_v2_wire_format",
            (
                "How does the .sp v2 whitespace wire format encode instructions?",
                "Explain the .sp v2 file format and header.",
                "what is the 55 spaces header in .sp files",
            ),
            (
                f"A `.sp` v{SP_FORMAT_VERSION} file encodes each integer token as a run of ASCII spaces separated by newlines. "
                f"It starts with the magic header `[{SP_MAGIC_PREFIX}, {SP_FORMAT_VERSION}]` ({SP_MAGIC_PREFIX} spaces, then "
                f"{SP_FORMAT_VERSION} spaces), followed by instruction opcodes (`0..{len(OPCODE_SPECS) - 1}`) and operands. "
                "`PUSH_INT` and relative jump offsets (`JMP`, `JZ`, `JNZ`, `FOR_ITER`, `TRY`) use zigzag encoding for signed "
                "integers; `PUSH_STR` encodes strings as UTF-8 byte values (`0..255` spaces per byte) so full Unicode including "
                f"CJK and emoji fits compactly; and marker `{NAME_TABLE_MARKER}` (49 spaces) introduces the embedded name table. "
                "Older v1 (`[55, 1]`) and legacy v0 `.sp` files are auto-detected and lifted into canonical Core IR."
            ),
        ),
        (
            "pyfront_unsupported_features",
            (
                "Why are Python classes, generators, and async not supported in SpaceLang?",
                "What Python features are NOT supported by SpaceLang?",
                "why can't I use class or yield in spacelang",
            ),
            (
                "SpaceLang's `pyfront.py` compiles a deliberately bounded Python subset so the Core IR stays at 49 opcodes "
                "and remains clean across the Python, C++20, Wasm, AOT, and self-hosted backends. Because of this, `pyfront` "
                "rejects `class` definitions, `yield` / generator expressions, `async`/`await`, `with` context managers, "
                "`match`/`case`, `assert`, `del`, and arbitrary third-party or unsupported stdlib imports (such as `typing` or "
                "`collections`). Use plain functions, closures, lists/dicts/tuples/sets, and `spacelang.std` containers instead."
            ),
        ),
        (
            "pyfront_supported_features",
            (
                "What Python syntax does SpaceLang support?",
                "Which Python features work in SpaceLang pyfront?",
                "what python subset does spacelang accept",
            ),
            (
                "SpaceLang's `pyfront` supports functions (`def`, defaults, `*args`, `**kwargs`, keyword-only args, nested `def`, "
                "closures with `nonlocal`, `@decorator`, `lambda`), walrus `:=`, `if`/`elif`/`else`, `while`, `for` loops, "
                "list/dict/set comprehensions, lists, tuples, dicts, sets, slicing, f-strings, arithmetic, comparisons "
                "(`in`, `not in`, `is`, `is not`), bitwise operators (`<<`, `>>`, `&`, `|`, `^`, `~`), and imports of "
                "`math`, `random`, `os`, `re`, `sys`, and `spacelang.std`."
            ),
        ),
        (
            "opt_sp_studio_mirror",
            (
                "How does the Python mirror work in OPT_SP Studio?",
                "What does stale mean in OPT_SP /studio?",
                "Explain how Studio verifies AI mirror sync.",
            ),
            (
                "In `OPT_SP` `/studio`, Python, `.spasm` assembly, and `.sp` are shown side by side for the same program. "
                "Compilation flows one way (Python -> Core IR -> `.spasm`/`.sp`), so editing the `.spasm` or `.sp` pane directly "
                "marks the Python mirror as stale. When you trigger AI mirror sync, the model rewrites the Python pane, and "
                "SpaceLang only accepts the candidate after verifying it with the compiler: either exact instruction equality "
                "(in exact mode) or sandboxed differential behavioral testing across generated inputs (in behavioral mode)."
            ),
        ),
        (
            "opt_sp_pages_and_wasm",
            (
                "What pages are in OPT_SP and how does browser execution work?",
                "How does /studio run SpaceLang in the browser?",
                "Why is /studio fast in the browser?",
            ),
            (
                "`OPT_SP` provides `/home`, `/editor` (edit and run `.py`, `.spasm`, or `.sp`), `/studio` (three-pane editor "
                "with verified AI mirror sync and step tracing), `/visualizer` (trace replay), `/docs`, and `/tutorial`. "
                "In the browser, `/studio` executes SpaceLang primarily on a compiled C++20 WebAssembly VM inside a Web Worker "
                "(with arbitrary-precision BigInt, `spacelang.std`, fast step limits, and instant Stop cancellation), falling "
                "back automatically to Pyodide when Wasm assets are unavailable."
            ),
        ),
        (
            "spacelang_std_containers",
            (
                "What is spacelang.std and what containers does it provide?",
                "Explain IntArray, FloatArray, and ByteBuffer in spacelang.std.",
                "what is IntArray in spacelang",
            ),
            (
                "`spacelang.std` is SpaceLang's typed standard library providing contiguous native containers—`IntArray` "
                "(64-bit signed integers), `FloatArray` (64-bit IEEE floats), and `ByteBuffer` (unsigned bytes)—along with "
                "zero-copy slice views (`view()`), `FastRng`, bit/math/array kernels (`sum`, `dot`, `sort`, `popcount`, "
                "`powmod`, `is_prime`), and a native `.sp` lexer. Views pin an internal `export_count` so a container cannot "
                "be resized while views are active, and setting `SPACELANG_DISABLE_NATIVE=1` switches transparently to the "
                "1:1 pure-Python fallback."
            ),
        ),
        (
            "spacelang_jit_overview",
            (
                "How does @spacelang.jit work?",
                "Explain @spacelang.jit and checked-i64 overflow fallback.",
                "what does @spacelang.jit do",
            ),
            (
                "`@spacelang.jit` is an LLVM-free C++20 AOT function accelerator for Python. It lowers a decorated function "
                "through SpaceLang's Core IR into specialized C++20 code (cached on disk by content hash) with unboxed "
                "`int64`/`float64` scalars, contiguous `IntArray`/`FloatArray`/`ByteBuffer` views, zero-cost local `[val] * n` "
                "scratchpads, and sound bounds-check elimination (BCE). In its default `int_mode='checked-i64'` mode, "
                "overflows before any caller-visible side effect transparently re-run the original Python function for exact "
                "arbitrary-precision results, while overflows *after* mutating caller state or printing raise `OverflowError`. "
                "You can inspect diagnostics with `fn.report()` and the generated C++20 with `fn.inspect_cpp()`."
            ),
        ),
        (
            "spacelang_jit_hints",
            (
                "What is spacelang.std.hints?",
                "How do likely, unlikely, and unroll work in SpaceLang?",
            ),
            (
                "`spacelang.std.hints` provides zero-side-effect compiler hints—`likely(cond)`, `unlikely(cond)`, and "
                "`unroll(n)`—that act as identity/no-op helpers in pure Python and lower to C++20 branch-likelihood "
                "attributes (`[[likely]]`/`[[unlikely]]`) and loop-unroll pragmas when compiled by `@spacelang.jit` or "
                "`spacelang aot`."
            ),
        ),
        (
            "spacelang_aot_modes",
            (
                "What is the difference between standalone and pyext targets in spacelang aot?",
                "How does spacelang aot compile programs to C++20?",
            ),
            (
                "`spacelang aot` compiles SpaceLang Core IR (`.sp`, `.spasm`, or `.py`) into C++20 in two target modes: "
                "`--target=standalone` builds a self-contained native executable with zero Python dependency (using a compact "
                "16-byte tagged `sp::Value` with arbitrary-precision `sp::BigInt` promotion on 64-bit overflow), while "
                "`--target=pyext` builds a CPython extension module (`.pyd`/`.so`) that interoperates directly with Python "
                "objects and PEP 3118 / `spacelang.std` buffers."
            ),
        ),
        (
            "self_hosting_and_bootstrap",
            (
                "How does SpaceLang self-hosting work?",
                "What does spc2.sp == spc3.sp mean in SpaceLang?",
                "Explain SpaceLang's bootstrap fixed point.",
            ),
            (
                "SpaceLang verifies self-hosting in two ways: a self-hosted VM (`bootstrap/sp_vm.sp`) that can interpret "
                "`.sp` programs to depth 2, and a three-stage compiler bootstrap (`native/spc.py`, checked via "
                "`tools/bootstrap_check.py`) where Stage 1 compiles the compiler into `spc1.sp`, Stage 2 runs `spc1.sp` to "
                "compile itself into `spc2.sp`, and Stage 3 runs `spc2.sp` to produce `spc3.sp`. A byte-identical fixed "
                "point (`spc2.sp == spc3.sp`) proves compiler determinism; `--aot` additionally verifies the standalone C++20 "
                "AOT-compiled compiler (`spc_aot`)."
            ),
        ),
        (
            "closures_and_cells",
            (
                "How do closures and nonlocal variables work in SpaceLang Core IR?",
                "Explain CELLIFY, LOAD_CELL_REF, LOAD_DEREF, and MAKE_CLOSURE.",
            ),
            (
                "When a nested function captures an enclosing local variable, SpaceLang emits `CELLIFY <slot>` in the outer "
                "function to wrap that local in a shared mutable `Cell` object. Before constructing the nested function, "
                "`LOAD_CELL_REF <slot>` pushes the `Cell` reference itself (rather than its value), and `MAKE_CLOSURE` binds "
                "those captured cells together with the function ID, parameter counts, default values, and `*args`/`**kwargs` "
                "flags. Inside the inner function, `LOAD_DEREF` reads the captured cell and `LOAD_LOCAL`/`STORE_LOCAL` "
                "transparently dereference `Cell` slots for `nonlocal` reads and writes."
            ),
        ),
        (
            "control_flow_and_loops",
            (
                "How do for loops and if statements compile in SpaceLang assembly?",
                "Explain GET_ITER, FOR_ITER, JZ, JNZ, and JMP in .spasm.",
            ),
            (
                "Conditional branches compile using `JZ <label>` (pop condition, jump if falsy), `JNZ <label>` (jump if "
                "truthy), and unconditional `JMP <label>`. A `for` loop pushes its iterable, runs `GET_ITER` to create an "
                "iterator on the stack, and loops at a `.label` with `FOR_ITER <end_label>`: on each iteration `FOR_ITER` "
                "pushes the next item onto the stack, and when the iterator is exhausted it pops the iterator and jumps to "
                "`<end_label>`."
            ),
        ),
        (
            "peephole_and_engines",
            (
                "What execution engines and optimizations does SpaceLang have?",
                "How do the Python VM and C++20 VM stay consistent?",
            ),
            (
                "SpaceLang includes a peephole optimizer (`spacelang/peephole.py`, performing constant folding and dead-code "
                "cleanup on Core IR) and executes Core IR across four engines: the readable Python reference VM (`vm_py.py`), "
                "the pybind11 C++20 native VM (`_spacelang_cpp`), the standalone C++20 AOT / browser Wasm runtime "
                "(`aot_runtime_standalone.hpp`), and the self-hosted interpreter (`bootstrap/sp_vm.sp`). Differential test "
                "suites verify identical outputs, return values, and exceptions across engines."
            ),
        ),
        (
            "calling_conventions",
            (
                "What is the difference between CALL_USER, CALL_BUILTIN, CALL_METHOD, and CALL_OBJ?",
                "Explain the function call opcodes in SpaceLang.",
            ),
            (
                "SpaceLang separates direct static calls from dynamic calls: `CALL_USER <func_id> <argc>` calls a statically "
                "defined top-level function by ID; `CALL_BUILTIN <builtin_id> <argc>` invokes one of the 31 built-in functions "
                "(`0..30`); `CALL_METHOD <name> <argc>` dispatches a named method on a receiver object; and `CALL_OBJ <argc>` "
                "(plus `CALL_OBJ_KW` and `CALL_OBJ_EX`) calls any first-class callable object such as a closure, lambda, "
                "decorated function, or imported module function."
            ),
        ),
        (
            "try_except_ir_vs_pyfront",
            (
                "Why do TRY, END_TRY, and RAISE exist in Core IR if pyfront rejects try/except?",
                "Explain TRY, END_TRY, and RAISE in SpaceLang.",
            ),
            (
                "SpaceLang's 49-opcode Core IR includes `TRY <catch> <finally>` (opcode 45), `END_TRY` (opcode 46), and "
                "`RAISE` (opcode 47) as low-level structured exception primitives executed by the Python, C++20, Wasm, and "
                "AOT runtimes. However, the bounded `.py` frontend (`pyfront.py`) deliberately restricts `try`/`except` and "
                "`raise` statements to keep the Python-to-IR lowering simple and deterministic."
            ),
        ),
        (
            "name_and_label_directives",
            (
                "What do .name and .label directives mean in .spasm files?",
                "How do labels and global names work in SpaceLang assembly?",
            ),
            (
                "In `.spasm` assembly, `.name <identifier>=<id>` maps a global/attribute/method identifier string to its "
                "numeric name-table ID (used by `LOAD_GLOBAL`, `STORE_GLOBAL`, `GET_ATTR`, `STORE_ATTR`, and `CALL_METHOD`), "
                "and `.label <name>` marks an instruction offset that jump instructions (`JMP`, `JZ`, `JNZ`, `FOR_ITER`) can "
                "target symbolically instead of using raw numeric offsets. Semicolon comments (`; ...`) are ignored by the assembler."
            ),
        ),
        (
            "why_never_guess_sp",
            (
                "Should I write raw .sp spaces by hand?",
                "How do I convert .spasm or .py into .sp?",
            ),
            (
                "You should never hand-count spaces to write `.sp` by eye—a single missing or extra space changes the opcode "
                "or operand value. Instead, author programs in `.spasm` assembly or SpaceLang's Python subset (`.py`) and "
                "let the SpaceLang compiler/assembler (`spacelang compile` / `spacelang asm`, or the OPT_SP Editor/Studio) "
                "generate the deterministic `.sp` whitespace encoding automatically."
            ),
        ),
    )
    items.extend(conceptual_items)
    return items


def build_tier_a_records(
    *,
    distractor_bank: Sequence[Mapping[str, str]],
    rng: random.Random,
    annotated_input_ratio: float = 0.10,
    context_ratio: float = 0.60,
) -> list[dict[str, Any]]:
    """Build Tier A deterministic SpaceLang ISA & documentation Q&A records."""
    catalog = _build_tier_a_catalog()
    records: list[dict[str, Any]] = []
    standalone_pages = ("home", "docs", "studio", "editor", "tutorial")

    for slug, questions, answer in catalog:
        for q_idx, question in enumerate(questions):
            attach_context = rng.random() < context_ratio
            # Guarantee key Studio-trap concepts always include at least one Studio-context variant
            # AND one standalone variant when multiple phrasings exist.
            if len(questions) >= 2:
                if q_idx == 0:
                    attach_context = True
                elif q_idx == 1:
                    attach_context = False

            if attach_context and distractor_bank:
                page = "studio" if rng.random() < 0.80 else "editor"
                # Ensure `r = (3 - 4) / 5` (index 0) gets regular coverage alongside diverse panes.
                entry = distractor_bank[0] if rng.random() < 0.25 else rng.choice(distractor_bank)
                ctx = _make_studio_context(
                    entry,
                    rng=rng,
                    annotated_input_ratio=annotated_input_ratio,
                    page=page,
                )
            else:
                page = rng.choice(standalone_pages)
                ctx = None

            style = _pick_prompt_style(rng, tier="a")
            messages, style = _build_budgeted_qa_messages(page, question, ctx, prompt_style=style)
            messages.append({"role": "assistant", "content": answer})
            records.append(
                {
                    "id": f"qa_a_{slug}_{q_idx}",
                    "bucket": "spacelang_qa",
                    "task_type": "doc_qa",
                    "source": "gen_qa_tier_a",
                    "has_context": ctx is not None,
                    "prompt_style": style,
                    "messages": messages,
                }
            )
    return records


# ------------------------------------------------------------------ Tier B: Compiler-Verified Context Q&A


def _analyze_program_facts(py_src: str, clean_spasm: str) -> dict[str, Any] | None:
    """Extract 100% compiler-verified AST + Core IR facts for a SpaceLang program."""
    try:
        tree = ast.parse(py_src)
        prog = assemble(clean_spasm)
    except Exception:  # noqa: BLE001
        return None

    fn_infos: list[dict[str, Any]] = []
    top_vars: list[str] = []
    imports: list[str] = []
    has_for = False
    has_while = False
    has_comp = False
    has_lambda = False

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            args = [a.arg for a in node.args.args]
            calls_self = any(
                isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == node.name
                for sub in ast.walk(node)
            )
            has_nested = any(isinstance(sub, ast.FunctionDef) and sub is not node for sub in ast.walk(node))
            fn_infos.append(
                {
                    "name": node.name,
                    "args": args,
                    "recursive": calls_self,
                    "nested": has_nested,
                }
            )
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id not in top_vars:
                    top_vars.append(tgt.id)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in imports:
                    imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module not in imports:
                imports.append(node.module)

    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            has_for = True
        elif isinstance(node, ast.While):
            has_while = True
        elif isinstance(node, (ast.ListComp, ast.DictComp, ast.SetComp)):
            has_comp = True
        elif isinstance(node, ast.Lambda):
            has_lambda = True

    op_counts: Counter[str] = Counter()
    binop_ids: list[int] = []
    stack_ids: list[int] = []
    builtin_ids: list[int] = []
    module_ids: list[int] = []
    for instr in prog.instrs:
        op_code = int(instr.op)
        spec = OPCODE_BY_ID.get(op_code)
        op_name = spec.op.name if spec is not None else str(op_code)
        op_counts[op_name] += 1
        if op_code == int(OP.OP) and instr.args:
            bid = int(instr.args[0])
            if bid not in binop_ids:
                binop_ids.append(bid)
        elif op_code == int(OP.STACK) and instr.args:
            sid = int(instr.args[0])
            if sid not in stack_ids:
                stack_ids.append(sid)
        elif op_code in (int(OP.CALL_BUILTIN), int(OP.CALL_BUILTIN_KW), int(OP.CALL_BUILTIN_EX)) and instr.args:
            cid = int(instr.args[0])
            if cid not in builtin_ids:
                builtin_ids.append(cid)
        elif op_code == int(OP.IMPORT) and instr.args:
            mid = int(instr.args[0])
            if mid not in module_ids:
                module_ids.append(mid)

    return {
        "fn_infos": fn_infos,
        "top_vars": top_vars,
        "imports": imports,
        "has_for": has_for,
        "has_while": has_while,
        "has_comp": has_comp,
        "has_lambda": has_lambda,
        "instr_count": len(prog.instrs),
        "names": sorted(prog.names.keys()),
        "op_counts": op_counts,
        "binop_ids": binop_ids,
        "stack_ids": stack_ids,
        "builtin_ids": builtin_ids,
        "module_ids": module_ids,
    }


def _describe_asm_line(line: str) -> str:
    """Produce a concise, accurate one-phrase explanation for a single clean `.spasm` line."""
    parts = line.strip().split()
    if not parts:
        return ""
    head = parts[0]
    if head == ".name":
        return f"`{line}` registers global/symbol name mapping `{parts[1]}` in the name table."
    if head == ".label":
        return f"`{line}` marks jump target label `{parts[1]}`."
    if head == "PUSH_INT" and len(parts) >= 2:
        return f"`{line}` pushes integer `{parts[1]}` onto the operand stack."
    if head == "PUSH_STR":
        return f"`{line}` pushes the string literal onto the operand stack."
    if head == "PUSH_NONE":
        return "`PUSH_NONE` pushes `None` onto the operand stack."
    if head == "OP" and len(parts) >= 2 and parts[1].isdigit():
        code = int(parts[1])
        info = BINOP_BY_ID.get(code)
        if info:
            return f"`OP {code}` pops `rhs` and `lhs`, computes `lhs {info[1]} rhs`, and pushes the result."
    if head == "STACK" and len(parts) >= 2 and parts[1].isdigit():
        code = int(parts[1])
        info = STACK_OP_DETAILS.get(code)
        if info:
            return f"`STACK {code}` (`{info[0]}`) {info[2]} (`{info[1]}`)."
    if head == "CALL_BUILTIN" and len(parts) >= 3 and parts[1].isdigit():
        bid = int(parts[1])
        bname = BUILTIN_NAME_BY_ID.get(bid, f"builtin#{bid}")
        return f"`{line}` invokes built-in `{bname}` with {parts[2]} argument(s)."
    if head == "LOAD_GLOBAL" and len(parts) >= 2:
        return f"`{line}` loads global `{parts[1]}` onto the stack."
    if head == "STORE_GLOBAL" and len(parts) >= 2:
        return f"`{line}` pops the top value and stores it into global `{parts[1]}`."
    if head == "LOAD_LOCAL" and len(parts) >= 2:
        return f"`{line}` pushes local slot `{parts[1]}` onto the stack."
    if head == "STORE_LOCAL" and len(parts) >= 2:
        return f"`{line}` pops the top value into local slot `{parts[1]}`."
    if head == "IMPORT" and len(parts) >= 2 and parts[1].isdigit():
        mname = MODULE_NAME_BY_ID.get(int(parts[1]), f"module#{parts[1]}")
        return f"`{line}` imports `{mname}` and pushes the module object."
    desc = OPCODE_EXPLANATIONS.get(head)
    if desc:
        return f"`{line}` {desc}."
    return f"`{line}` executes the `{head}` instruction."


def _build_tier_b_for_program(
    *,
    prog_id: str,
    py_src: str,
    spasm_src: str,
    stdout: str,
    rng: random.Random,
    annotated_input_ratio: float,
    max_per_program: int = 2,
) -> list[dict[str, Any]]:
    clean_py = py_src.strip()
    clean_spasm = strip_spasm_annotations(spasm_src)
    annotated_spasm = spasm_src.strip()
    if not clean_py or not clean_spasm:
        return []
    if len(clean_py) + len(clean_spasm) > MAX_CHAT_CONTEXT_CHARS - 400:
        return []

    facts = _analyze_program_facts(clean_py, clean_spasm)
    if facts is None:
        return []

    use_ann = (
        annotated_input_ratio > 0.0
        and annotated_spasm != clean_spasm
        and len(clean_py) + len(annotated_spasm) <= MAX_CHAT_CONTEXT_CHARS - 400
        and rng.random() < annotated_input_ratio
    )
    ctx_spasm = annotated_spasm if use_ann else clean_spasm
    base_ctx: dict[str, Any] = {
        "mode": "studio",
        "py_state": "synced",
        "py": clean_py,
        "spasm": ctx_spasm,
    }

    candidates: list[tuple[str, str, dict[str, Any], str, str]] = []

    # Family 1: OP & STACK instruction breakdown (high relevance to Studio users).
    if facts["binop_ids"] or facts["stack_ids"]:
        q = rng.choice(
            (
                "Which OP and STACK instructions are used in the current assembly pane, and what do they do?",
                "Explain the OP and STACK codes in my current .spasm listing.",
                "What do the OP and STACK instructions in this assembly do?",
            )
        )
        parts_ans: list[str] = [
            f"The current assembly listing has {facts['instr_count']} Core IR instructions."
        ]
        if facts["binop_ids"]:
            op_descs = []
            for bid in facts["binop_ids"]:
                if bid in BINOP_BY_ID:
                    nm, sym = BINOP_BY_ID[bid]
                    op_descs.append(f"`OP {bid}` (`{sym}`, {nm})")
            if op_descs:
                parts_ans.append("Binary `OP` codes used: " + ", ".join(op_descs) + ".")
        else:
            parts_ans.append("It does not use any binary `OP` instructions.")
        if facts["stack_ids"]:
            st_descs = []
            for sid in facts["stack_ids"]:
                if sid in STACK_OP_DETAILS:
                    nm, eff, _desc = STACK_OP_DETAILS[sid]
                    st_descs.append(f"`STACK {sid}` (`{nm}`: `{eff}`)")
            if st_descs:
                parts_ans.append("Stack operations used: " + ", ".join(st_descs) + ".")
        else:
            parts_ans.append("It does not use any `STACK` instructions.")
        if facts["builtin_ids"]:
            b_descs = [f"`{cid}` (`{BUILTIN_NAME_BY_ID.get(cid, str(cid))}`)" for cid in facts["builtin_ids"][:6]]
            parts_ans.append("Built-in calls (`CALL_BUILTIN`): " + ", ".join(b_descs) + ".")
        candidates.append(("context_qa_ops", "studio", base_ctx, q, " ".join(parts_ans)))

    # Family 2: Execution output explanation.
    clean_out = stdout.strip()
    if clean_out and len(clean_out) <= 400:
        q = rng.choice(
            (
                "What does the current program print when run?",
                "Explain what this Studio program outputs.",
                "What output does the current pane produce when executed?",
            )
        )
        fn_summary = ""
        if facts["fn_infos"]:
            fn_names = ", ".join(f"`{f['name']}({', '.join(f['args'])})`" for f in facts["fn_infos"][:4])
            fn_summary = f" It defines {fn_names}."
        elif facts["top_vars"]:
            var_names = ", ".join(f"`{v}`" for v in facts["top_vars"][:5])
            fn_summary = f" It computes top-level variable(s) {var_names}."
        ans = (
            f"When executed on the SpaceLang VM ({facts['instr_count']} Core IR instructions), "
            f"the program prints:\n\n```\n{clean_out}\n```\n\n"
            f"{fn_summary.strip()} The `CALL_BUILTIN 0 ...` instruction emits the printed line(s) before `HALT` finishes execution."
        ).strip()
        candidates.append(("context_qa_output", "studio", base_ctx, q, ans))

    # Family 3: Step-by-step assembly walkthrough of the first K instructions.
    asm_lines = [ln.strip() for ln in clean_spasm.splitlines() if ln.strip()]
    if len(asm_lines) >= 3:
        k = min(len(asm_lines), rng.randint(4, 7))
        q = rng.choice(
            (
                f"Walk me through the first {k} lines of the current assembly pane.",
                f"Explain lines 1 to {k} of the .spasm listing in plain English.",
            )
        )
        bullet_lines = [f"{idx}. {_describe_asm_line(ln)}" for idx, ln in enumerate(asm_lines[:k], 1)]
        ans = (
            f"Here is what the first {k} line(s) of the current `.spasm` listing do:\n"
            + "\n".join(bullet_lines)
        )
        candidates.append(("context_qa_walkthrough", "editor", {"mode": "spasm", "spasm": ctx_spasm}, q, ans))

    # Family 4: Structural Python/IR summary.
    q_sum = rng.choice(
        (
            "Summarize the structure and SpaceLang features used in the current pane.",
            "What functions, variables, and control-flow constructs does this program use?",
        )
    )
    summary_bits: list[str] = [
        f"This SpaceLang program lowers to {facts['instr_count']} Core IR instructions."
    ]
    if facts["fn_infos"]:
        fn_parts = []
        for f in facts["fn_infos"][:5]:
            flags = []
            if f["recursive"]:
                flags.append("recursive")
            if f["nested"]:
                flags.append("with nested closure")
            flag_txt = f" ({', '.join(flags)})" if flags else ""
            fn_parts.append(f"`{f['name']}({', '.join(f['args'])})`{flag_txt}")
        summary_bits.append("Functions defined: " + ", ".join(fn_parts) + ".")
    if facts["top_vars"]:
        summary_bits.append("Top-level variables: " + ", ".join(f"`{v}`" for v in facts["top_vars"][:6]) + ".")
    if facts["imports"]:
        summary_bits.append("Imports: " + ", ".join(f"`{m}`" for m in facts["imports"]) + ".")
    features: list[str] = []
    if facts["has_for"]:
        features.append("`for` loops (`GET_ITER`/`FOR_ITER`)")
    if facts["has_while"]:
        features.append("`while` loops (`JZ`/`JMP`)")
    if facts["has_comp"]:
        features.append("comprehensions")
    if facts["has_lambda"]:
        features.append("`lambda` closures")
    if features:
        summary_bits.append("Control-flow/language constructs used: " + ", ".join(features) + ".")
    candidates.append(("context_qa_summary", "studio", base_ctx, q_sum, " ".join(summary_bits)))

    # Family 5: Compiler error debugging Q&A (real pyfront error in context!).
    if rng.random() < 0.35:
        broken_py = inject_forbidden_construct(clean_py, rng)
        try:
            compile_py(broken_py)
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc).strip() or type(exc).__name__
            err_ctx = {
                "mode": "python",
                "py": broken_py.strip(),
                "error": err_msg,
            }
            q_err = rng.choice(
                (
                    "Why did SpaceLang reject my Python code, and how should I fix it?",
                    "Explain the compiler error in my current pane.",
                )
            )
            ans_err = (
                f"SpaceLang's `pyfront` compiler rejected the code with `{err_msg}` because it uses a Python construct "
                "outside SpaceLang's bounded Python subset (`pyfront` omits `class`, `try`/`except`, `yield`, `async`/`await`, "
                "`with`, and unsupported imports like `typing` or `collections`). "
                "Remove or rewrite that unsupported construct using plain functions, loops, lists/dicts/tuples/sets, "
                "or supported imports (`math`, `random`, `os`, `re`, `sys`, `spacelang.std`) so the program lowers cleanly to Core IR."
            )
            candidates.append(("context_qa_error", "editor", err_ctx, q_err, ans_err))

    # Family 6: Stale Studio mirror explanation Q&A.
    if rng.random() < 0.30:
        stale_py = mutate_program_semantics(clean_py, rng)
        if stale_py:
            stale_ctx = {
                "mode": "studio",
                "py_state": "stale",
                "py": stale_py.strip(),
                "spasm": ctx_spasm,
            }
            q_stale = rng.choice(
                (
                    "Why is the Python mirror marked stale in Studio, and what does that mean?",
                    "My Studio Python pane says stale—what happened?",
                )
            )
            ans_stale = (
                "The Python pane is marked `stale` because it no longer matches the active `.spasm` assembly listing "
                "(for example, an operator, comparison, or constant differs between the Python mirror and the compiled assembly). "
                "Because the `.spasm`/`.sp` Core IR is authoritative in Studio and compilation only flows from Python to Core IR, "
                "you can either edit the Python pane manually or run Studio's AI Mirror Sync, which verifies the updated Python "
                "against the assembly before accepting it."
            )
            candidates.append(("context_qa_stale", "studio", stale_ctx, q_stale, ans_stale))

    if not candidates:
        return []
    rng.shuffle(candidates)
    chosen = candidates[: max(1, max_per_program)]
    out: list[dict[str, Any]] = []
    for idx, (task_type, page, ctx, question, answer) in enumerate(chosen):
        style = _pick_prompt_style(rng, tier="b")
        messages, style = _build_budgeted_qa_messages(page, question, ctx, prompt_style=style)
        messages.append({"role": "assistant", "content": answer})
        out.append(
            {
                "id": f"qa_b_{prog_id}_{idx}_{task_type}",
                "bucket": "spacelang_qa",
                "task_type": task_type,
                "source": "gen_qa_tier_b",
                "has_context": True,
                "prompt_style": style,
                "messages": messages,
            }
        )
    return out


def generate_qa_dataset(
    *,
    out_path: Path,
    collected_path: Path | None = None,
    limit: int = 0,
    seed: int = 2026,
    annotated_input_ratio: float = 0.10,
    max_per_program: int = 2,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Generate Tiers A + B SpaceLang natural-language Q&A records into `out_path`."""
    if out_path.exists():
        out_path.unlink()

    rng = random.Random(seed)
    distractor_bank = _compile_distractor_bank()

    tier_a_records = build_tier_a_records(
        distractor_bank=distractor_bank,
        rng=rng,
        annotated_input_ratio=annotated_input_ratio,
    )
    rng.shuffle(tier_a_records)

    written = 0
    tier_a_written = 0
    tier_b_written = 0
    by_task: Counter[str] = Counter()

    def _emit(batch: list[dict[str, Any]], *, is_tier_a: bool) -> bool:
        nonlocal written, tier_a_written, tier_b_written
        if not batch:
            return False
        if limit > 0:
            rem = limit - written
            if rem <= 0:
                return True
            batch = batch[:rem]
        append_jsonl(out_path, batch)
        written += len(batch)
        if is_tier_a:
            tier_a_written += len(batch)
        else:
            tier_b_written += len(batch)
        for rec in batch:
            by_task[str(rec["task_type"])] += 1
        return limit > 0 and written >= limit

    # Reserve room for Tier B if `--limit` is small (e.g., `--dry-run` or smoke tests).
    tier_a_cap = len(tier_a_records)
    if dry_run:
        tier_a_cap = min(tier_a_cap, 24)
        if limit <= 0:
            limit = 48
    elif limit > 0 and limit < len(tier_a_records) * 2:
        tier_a_cap = max(1, int(round(limit * 0.30)))

    if _emit(tier_a_records[:tier_a_cap], is_tier_a=True):
        return {
            "out": str(out_path),
            "records_written": written,
            "tier_a_written": tier_a_written,
            "tier_b_written": tier_b_written,
            "by_task_type": dict(by_task),
        }

    # Tier B: stream from `--collected` if provided, else synthesize from built-in distractor seeds.
    seen_ast: set[str] = set()
    buf: list[dict[str, Any]] = []

    if collected_path is not None and collected_path.is_file() and not dry_run:
        for row in iter_jsonl(collected_path):
            if limit > 0 and written + len(buf) >= limit:
                break
            py_src = str(row.get("python") or "")
            spasm_src = str(row.get("spasm") or "")
            if not py_src or not spasm_src:
                continue
            ast_h = str(row.get("ast_hash") or canonical_ast_hash(py_src))
            if ast_h in seen_ast:
                continue
            seen_ast.add(ast_h)
            pid = str(row.get("id") or f"col_{ast_h[:12]}")
            recs = _build_tier_b_for_program(
                prog_id=pid,
                py_src=py_src,
                spasm_src=spasm_src,
                stdout=str(row.get("stdout") or ""),
                rng=rng,
                annotated_input_ratio=annotated_input_ratio,
                max_per_program=max_per_program,
            )
            buf.extend(recs)
            if len(buf) >= 256:
                if _emit(buf, is_tier_a=False):
                    buf.clear()
                    break
                buf.clear()
    else:
        for idx, entry in enumerate(distractor_bank):
            if limit > 0 and written + len(buf) >= limit:
                break
            vres = verify_python_program(entry["py"], include_spasm=True)
            if not vres.ok or not vres.spasm:
                continue
            recs = _build_tier_b_for_program(
                prog_id=f"seed_{idx:03d}",
                py_src=entry["py"],
                spasm_src=vres.spasm,
                stdout=vres.stdout or "",
                rng=rng,
                annotated_input_ratio=annotated_input_ratio,
                max_per_program=max_per_program,
            )
            buf.extend(recs)

    if buf:
        _emit(buf, is_tier_a=False)

    return {
        "out": str(out_path),
        "records_written": written,
        "tier_a_written": tier_a_written,
        "tier_b_written": tier_b_written,
        "by_task_type": dict(by_task),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate SpaceLang natural-language ISA & Studio-context Q&A dataset (Tiers A + B)"
    )
    parser.add_argument("--collected", type=Path, default=None, help="Optional collected_python.jsonl for scalable Tier B Q&A")
    parser.add_argument("--out", type=Path, default=Path("training/data/spacelang_qa.jsonl"))
    parser.add_argument("--limit", type=int, default=0, help="Maximum total Q&A records to write (0 = all)")
    parser.add_argument("--max-per-program", type=int, default=2, help="Max Tier B Q&A rows generated per collected program")
    parser.add_argument(
        "--annotated-input-ratio",
        type=float,
        default=0.10,
        help="Fraction of context .spasm panes retaining `; line=N spaces=...` annotations (default: 0.10)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true", help="Generate a small CPU-only offline Q&A sample")
    args = parser.parse_args(argv)

    stats = generate_qa_dataset(
        out_path=args.out,
        collected_path=args.collected,
        limit=args.limit,
        seed=args.seed,
        annotated_input_ratio=max(0.0, min(1.0, float(args.annotated_input_ratio))),
        max_per_program=max(1, int(args.max_per_program)),
        dry_run=args.dry_run,
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
