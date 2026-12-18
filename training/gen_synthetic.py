"""Zero-API programmatic AST synthesizer & compiler-reversed multi-task dataset builder.

Generates structurally diverse SpaceLang programs across all 49 Core IR capabilities
(arithmetic, bitwise/UNARY_INVERT, loops, closures/decorators, walrus, comprehensions,
slices, recursion, strings, math, spacelang.std) and multiplies both synthetic and
collected Python programs into exact `spacelang.opt_sp.llm_proxy` conversations:
  - mirror_diff     (Studio unified-diff sync: raw Python output)
  - decompile       (Studio from-scratch .spasm -> Python: raw Python output)
  - spacelang_codegen (SpaceLang Python + direct .spasm + execution trace chat)
  - error_repair    (pyfront subset errors + behavioral counterexample 2-turn repairs)

Designed to scale smoothly to 50k–100k+ verified samples on CPU with `SafeCppVM`.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacelang.opt_sp.llm_proxy import (  # noqa: E402
    LLMError,
    MAX_INPUT_CHARS,
    _build_repair_feedback,
    build_messages,
    chat_system_prompt,
)
from spacelang.web_bridge import verify_py  # noqa: E402
from training.common import (  # noqa: E402
    append_jsonl,
    canonical_ast_hash,
    canonical_spasm_hash,
    iter_jsonl,
    strip_spasm_annotations,
)
from training.verifier import verify_batch, verify_python_program  # noqa: E402

_FN_NAMES = (
    "compute", "solve", "transform", "evaluate", "process", "calc", "fold_vals",
    "score_seq", "blend", "combine", "mix_bits", "reduce_num", "scan_vals",
    "step_calc", "map_nums", "filter_seq", "pack_vals", "run_kernel",
)
_VAR_NAMES = ("a", "b", "c", "x", "y", "n", "k", "m", "v", "p", "q", "r", "acc", "res", "val")


# ------------------------------------------------------------------ Programmatic SpaceLang Generators


def _gen_arith_fn(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(_FN_NAMES)
    p1, p2 = rng.sample(("a", "b", "x", "y", "u", "v"), 2)
    c1, c2, c3 = rng.randint(1, 15), rng.randint(2, 9), rng.randint(1, 20)
    op1 = rng.choice(("+", "-", "*"))
    op2 = rng.choice(("+", "-"))
    v1, v2 = rng.randint(2, 25), rng.randint(2, 25)
    src = (
        f"def {fn}({p1}, {p2}):\n"
        f"    t = ({p1} * {c1}) {op1} ({p2} * {c2})\n"
        f"    return t {op2} {c3}\n"
        f"print({fn}({v1}, {v2}))\n"
    )
    spec = (
        f"Write a SpaceLang-compatible Python function `{fn}({p1}, {p2})` returning "
        f"`(({p1} * {c1}) {op1} ({p2} * {c2})) {op2} {c3}`, and print `{fn}({v1}, {v2})`."
    )
    return src, spec


def _gen_bitwise_fn(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(_FN_NAMES)
    p1, p2 = rng.sample(("a", "b", "x", "y", "mask", "bits"), 2)
    sh = rng.randint(1, 5)
    mask = rng.choice((15, 31, 63, 127, 255, 1023))
    bop = rng.choice(("&", "|", "^"))
    use_inv = rng.choice((True, False))
    expr = f"((~{p1}) & {mask}) {bop} ({p2} << {sh})" if use_inv else f"(({p1} << {sh}) {bop} {p2}) & {mask}"
    v1, v2 = rng.randint(1, 120), rng.randint(1, 60)
    src = f"def {fn}({p1}, {p2}):\n    return {expr}\nprint({fn}({v1}, {v2}))\n"
    spec = f"Write a SpaceLang Python function `{fn}({p1}, {p2})` returning `{expr}`, and print `{fn}({v1}, {v2})`."
    return src, spec


def _gen_loop_accum(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(_FN_NAMES)
    start = rng.randint(0, 4)
    stop = rng.randint(8, 30)
    step = rng.choice((1, 2, 3))
    mod = rng.choice((2, 3, 4, 5))
    rem = rng.randint(0, mod - 1)
    mult = rng.randint(1, 5)
    src = (
        f"def {fn}(limit):\n"
        f"    acc = 0\n"
        f"    for i in range({start}, limit, {step}):\n"
        f"        if i % {mod} == {rem}:\n"
        f"            acc += i * {mult}\n"
        f"    return acc\n"
        f"print({fn}({stop}))\n"
    )
    spec = (
        f"Write a SpaceLang Python function `{fn}(limit)` summing `i * {mult}` for "
        f"`i` in `range({start}, limit, {step})` where `i % {mod} == {rem}`, then print `{fn}({stop})`."
    )
    return src, spec


def _gen_while_reduce(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(_FN_NAMES)
    div = rng.choice((2, 3, 5, 10))
    init = rng.randint(20, 400)
    src = (
        f"def {fn}(n):\n"
        f"    total = 0\n"
        f"    while n > 0:\n"
        f"        total += n % {div}\n"
        f"        n = n // {div}\n"
        f"    return total\n"
        f"print({fn}({init}))\n"
    )
    spec = f"Write a SpaceLang Python function `{fn}(n)` computing the base-{div} digit sum of `n`, then print `{fn}({init})`."
    return src, spec


def _gen_comp_walrus(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(_FN_NAMES)
    a, b = rng.randint(2, 6), rng.randint(1, 9)
    lim = rng.randint(6, 16)
    thresh = rng.randint(5, 25)
    use_walrus = rng.choice((True, False))
    if use_walrus:
        body = f"return [y for x in range(1, n + 1) if (y := x * {a} + {b}) > {thresh}]"
    else:
        body = f"return [x * {a} + {b} for x in range(1, n + 1) if x * {a} + {b} > {thresh}]"
    src = f"def {fn}(n):\n    {body}\nprint({fn}({lim}))\n"
    spec = f"Write a SpaceLang Python function `{fn}(n)` using a list comprehension returning `{body[7:]}` and print `{fn}({lim})`."
    return src, spec


def _gen_dict_set_slice(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(_FN_NAMES)
    n = rng.randint(5, 12)
    k = rng.randint(2, 4)
    src = (
        f"def {fn}(n):\n"
        f"    d = {{i: i * {k} for i in range(n)}}\n"
        f"    xs = [d[i] for i in range(n)]\n"
        f"    return (len(d), xs[::-2], d.get(n - 1, -1))\n"
        f"print({fn}({n}))\n"
    )
    spec = f"Write a SpaceLang Python function `{fn}(n)` building a dict mapping `i -> i * {k}` for `range(n)`, slicing values by `[::-2]`, and returning `(len(d), xs[::-2], d.get(n - 1, -1))`."
    return src, spec


def _gen_closure_decorator(rng: random.Random) -> tuple[str, str]:
    init = rng.randint(1, 20)
    d1, d2 = rng.randint(1, 7), rng.randint(2, 9)
    mult = rng.randint(2, 5)
    if rng.choice((True, False)):
        src = (
            f"def make_counter(start):\n"
            f"    cur = start\n"
            f"    def bump(step={d1}):\n"
            f"        nonlocal cur\n"
            f"        cur += step\n"
            f"        return cur\n"
            f"    return bump\n"
            f"c = make_counter({init})\n"
            f"print(c(), c({d2}))\n"
        )
        spec = f"Write a SpaceLang closure `make_counter(start)` returning `bump(step={d1})` using `nonlocal`, then print `c(), c({d2})` starting from `{init}`."
    else:
        src = (
            f"def scale_out(fn):\n"
            f"    def wrapped(x):\n"
            f"        return fn(x) * {mult}\n"
            f"    return wrapped\n"
            f"@scale_out\n"
            f"def base(x):\n"
            f"    return x + {init}\n"
            f"print(base({d1}), base({d2}))\n"
        )
        spec = f"Write a SpaceLang `@scale_out` decorator multiplying a function's result by `{mult}`, decorate `base(x)` returning `x + {init}`, and print `base({d1}), base({d2})`."
    return src, spec


def _gen_recursion(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(("recur", "series", "steps", "accum"))
    base_val = rng.randint(1, 4)
    k = rng.randint(1, 3)
    n = rng.randint(4, 12)
    src = (
        f"def {fn}(n):\n"
        f"    if n <= 1:\n"
        f"        return {base_val}\n"
        f"    return n * {k} + {fn}(n - 1)\n"
        f"print({fn}({n}))\n"
    )
    spec = f"Write a recursive SpaceLang Python function `{fn}(n)` with base `n <= 1 -> {base_val}` and step `n * {k} + {fn}(n - 1)`, then print `{fn}({n})`."
    return src, spec


def _gen_std_kernel(rng: random.Random) -> tuple[str, str]:
    vals1 = [rng.randint(1, 20) for _ in range(rng.randint(4, 7))]
    vals2 = [rng.randint(1, 15) for _ in range(len(vals1))]
    choice = rng.randint(0, 2)
    if choice == 0:
        src = (
            f"import spacelang.std as std\n"
            f"a = std.IntArray({vals1})\n"
            f"b = std.IntArray({vals2})\n"
            f"std.sort(a)\n"
            f"print(std.sum(a), std.dot(a, b))\n"
        )
        spec = f"Using `import spacelang.std as std`, sort `IntArray({vals1})` and print its `std.sum` and `std.dot` with `IntArray({vals2})`."
    elif choice == 1:
        x = rng.randint(10, 5000)
        base, exp, mod = rng.randint(2, 9), rng.randint(3, 14), rng.choice((97, 1000, 1000000007))
        src = (
            f"import spacelang.std as std\n"
            f"print(std.popcount({x}), std.powmod({base}, {exp}, {mod}), std.is_prime({mod}))\n"
        )
        spec = f"Using `import spacelang.std as std`, print `std.popcount({x})`, `std.powmod({base}, {exp}, {mod})`, and `std.is_prime({mod})`."
    else:
        n = rng.randint(5, 12)
        fill = rng.randint(1, 5)
        src = (
            f"import spacelang.std as std\n"
            f"a = std.IntArray({n}, {fill})\n"
            f"for i in range(len(a)):\n"
            f"    a[i] = a[i] + i * 2\n"
            f"print(std.sum(a), a[-1])\n"
        )
        spec = f"Using `import spacelang.std as std`, build `IntArray({n}, {fill})`, add `i * 2` to each element `i`, and print `std.sum(a), a[-1]`."
    return src, spec


def _gen_math_and_strings(rng: random.Random) -> tuple[str, str]:
    a, b = rng.randint(12, 96), rng.randint(8, 64)
    sq = rng.randint(3, 20)
    tag = rng.choice(("sum", "val", "out", "res"))
    src = (
        f"import math\n"
        f"g = math.gcd({a}, {b})\n"
        f"r = int(math.sqrt({sq * sq}))\n"
        f"print(f'{tag}={{g + r}}')\n"
    )
    spec = f"Using `import math`, compute `g = math.gcd({a}, {b})` and `r = int(math.sqrt({sq * sq}))`, then print `f'{tag}={{g + r}}'`."
    return src, spec


def _gen_varargs_defaults(rng: random.Random) -> tuple[str, str]:
    fn = rng.choice(_FN_NAMES)
    d = rng.randint(1, 8)
    s = rng.randint(2, 5)
    args_vals = [rng.randint(1, 10) for _ in range(rng.randint(2, 4))]
    args_str = ", ".join(str(v) for v in args_vals)
    src = (
        f"def {fn}(first, *rest, scale={s}, bias={d}):\n"
        f"    tot = first\n"
        f"    for v in rest:\n"
        f"        tot += v\n"
        f"    return tot * scale + bias\n"
        f"print({fn}({args_str}), {fn}({args_str}, scale={s + 1}))\n"
    )
    spec = f"Write a SpaceLang function `{fn}(first, *rest, scale={s}, bias={d})` summing `first` and `rest`, then returning `tot * scale + bias`."
    return src, spec


_PROGRAM_GENERATORS = (
    _gen_arith_fn,
    _gen_bitwise_fn,
    _gen_loop_accum,
    _gen_while_reduce,
    _gen_comp_walrus,
    _gen_dict_set_slice,
    _gen_closure_decorator,
    _gen_recursion,
    _gen_std_kernel,
    _gen_math_and_strings,
    _gen_varargs_defaults,
)


# ------------------------------------------------------------------ AST Mutators (Diff Sync & Repairs)


def mutate_program_semantics(py_src: str, rng: random.Random) -> str | None:
    """Create a nearby valid Python variant with a genuine semantic/instruction delta."""
    try:
        tree = ast.parse(py_src)
    except SyntaxError:
        return None
    tree = copy.deepcopy(tree)

    mutated = False
    binop_swaps: dict[type[ast.operator], tuple[type[ast.operator], ...]] = {
        ast.Add: (ast.Sub, ast.Mult),
        ast.Sub: (ast.Add,),
        ast.Mult: (ast.Add, ast.Sub),
        ast.BitAnd: (ast.BitOr, ast.BitXor),
        ast.BitOr: (ast.BitAnd, ast.BitXor),
        ast.BitXor: (ast.BitAnd, ast.BitOr),
        ast.LShift: (ast.Add,),
    }
    cmp_swaps: dict[type[ast.cmpop], type[ast.cmpop]] = {
        ast.Lt: ast.LtE,
        ast.LtE: ast.Lt,
        ast.Gt: ast.GtE,
        ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq,
    }

    candidates: list[tuple[str, ast.AST]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and type(node.op) in binop_swaps:
            candidates.append(("binop", node))
        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in cmp_swaps:
            candidates.append(("cmp", node))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and 1 <= abs(node.value) <= 500
        ):
            candidates.append(("const", node))

    if not candidates:
        return None
    rng.shuffle(candidates)
    n_edits = min(len(candidates), rng.choice((1, 1, 2)))
    for kind, node in candidates[:n_edits]:
        if kind == "binop" and isinstance(node, ast.BinOp):
            choices = binop_swaps[type(node.op)]
            node.op = rng.choice(choices)()
            mutated = True
        elif kind == "cmp" and isinstance(node, ast.Compare):
            node.ops[0] = cmp_swaps[type(node.ops[0])]()
            mutated = True
        elif kind == "const" and isinstance(node, ast.Constant) and isinstance(node.value, int):
            delta = rng.choice((-2, -1, 1, 2, 3))
            new_val = node.value + delta
            if new_val != 0 and new_val != node.value:
                node.value = new_val
                mutated = True

    if not mutated:
        return None
    ast.fix_missing_locations(tree)
    out = ast.unparse(tree).strip() + "\n"
    return out if out != py_src.strip() + "\n" else None


def inject_forbidden_construct(py_src: str, rng: random.Random) -> str:
    """Wrap or prepend a realistic `pyfront`-unsupported construct for compiler-error repair."""
    kind = rng.choice(("typing", "class", "try", "yield", "collections"))
    if kind == "typing":
        return "from typing import List\n" + py_src
    if kind == "class":
        return "class _Helper:\n    def __init__(self, x):\n        self.x = x\n" + py_src
    if kind == "try":
        indented = "\n".join("    " + ln for ln in py_src.splitlines())
        return f"try:\n{indented}\nexcept Exception:\n    print(-1)\n"
    if kind == "yield":
        return "def _gen(n):\n    for i in range(n):\n        yield i\n" + py_src
    return "from collections import Counter\n" + py_src


def _safe_build_messages(
    py_src: str,
    spasm_src: str,
    *,
    verify_mode: str = "behavioral",
) -> list[dict[str, str]] | None:
    """Call `llm_proxy.build_messages` safely, returning None on `LLMError` (e.g. >12k chars)."""
    try:
        return build_messages(py_src, spasm_src, verify_mode=verify_mode)
    except LLMError:
        return None


def _build_tasks_for_program(
    *,
    prog_id: str,
    py_src: str,
    spasm_src: str,
    stdout: str,
    prompt_spec: str,
    rng: random.Random,
    studio_sys: str,
    editor_sys: str,
    annotated_input_ratio: float = 0.10,
) -> list[dict[str, Any]]:
    clean_spasm = strip_spasm_annotations(spasm_src)
    annotated_spasm = spasm_src.strip()
    if not clean_spasm or len(py_src) > MAX_INPUT_CHARS or len(clean_spasm) > MAX_INPUT_CHARS:
        return []

    def _pick_input_spasm() -> str:
        if (
            annotated_input_ratio > 0.0
            and annotated_spasm != clean_spasm
            and len(annotated_spasm) <= MAX_INPUT_CHARS
            and rng.random() < annotated_input_ratio
        ):
            return annotated_spasm
        return clean_spasm

    records: list[dict[str, Any]] = []
    ast_h = canonical_ast_hash(py_src)
    spasm_h = canonical_spasm_hash(clean_spasm)
    clean_py = py_src.strip()

    # 1a. Mirror Diff Sync (exact `llm_proxy.build_messages(stale_py, target_spasm)`).
    stale_py = mutate_program_semantics(py_src, rng)
    if stale_py:
        diff_in_spasm = _pick_input_spasm()
        diff_msgs = _safe_build_messages(stale_py, diff_in_spasm, verify_mode="behavioral")
        if diff_msgs is not None:
            records.append(
                {
                    "id": f"{prog_id}_diff",
                    "bucket": "mirror_sync",
                    "task_type": "mirror_diff",
                    "messages": [*diff_msgs, {"role": "assistant", "content": clean_py}],
                    "target_spasm": clean_spasm,
                    "ast_hash": ast_h,
                    "spasm_hash": spasm_h,
                }
            )

    # 1b. From-Scratch Decompilation (exact `llm_proxy.build_messages("", target_spasm)`).
    dec_in_spasm = _pick_input_spasm()
    dec_msgs = _safe_build_messages("", dec_in_spasm, verify_mode="behavioral")
    if dec_msgs is not None:
        records.append(
            {
                "id": f"{prog_id}_dec",
                "bucket": "mirror_sync",
                "task_type": "decompile",
                "messages": [*dec_msgs, {"role": "assistant", "content": clean_py}],
                "target_spasm": clean_spasm,
                "ast_hash": ast_h,
                "spasm_hash": spasm_h,
            }
        )

    # 2a. SpaceLang Python Codegen (Studio chat persona).
    if prompt_spec:
        records.append(
            {
                "id": f"{prog_id}_pygen",
                "bucket": "spacelang_codegen",
                "task_type": "python_codegen",
                "messages": [
                    {"role": "system", "content": studio_sys},
                    {"role": "user", "content": prompt_spec},
                    {"role": "assistant", "content": f"```python\n{clean_py}\n```"},
                ],
                "ast_hash": ast_h,
                "spasm_hash": spasm_h,
            }
        )

    # 2b. Python -> .spasm assembly (100% clean unannotated target) or execution-trace reasoning.
    if len(clean_spasm) <= 3200:
        if rng.random() < 0.65:
            records.append(
                {
                    "id": f"{prog_id}_spasmgen",
                    "bucket": "spacelang_codegen",
                    "task_type": "spasm_gen",
                    "messages": [
                        {"role": "system", "content": editor_sys},
                        {
                            "role": "user",
                            "content": (
                                "Compile this SpaceLang Python program into valid `.spasm` assembly "
                                "(reply with a ```spasm block only; do not guess raw `.sp` spaces):\n\n"
                                f"```python\n{clean_py}\n```"
                            ),
                        },
                        {"role": "assistant", "content": f"```spasm\n{clean_spasm}\n```"},
                    ],
                    "expected_stdout": stdout.strip() if stdout else None,
                    "ast_hash": ast_h,
                    "spasm_hash": spasm_h,
                }
            )
        elif stdout.strip():
            trace_in_spasm = _pick_input_spasm()
            records.append(
                {
                    "id": f"{prog_id}_trace",
                    "bucket": "spacelang_codegen",
                    "task_type": "trace_reasoning",
                    "messages": [
                        {"role": "system", "content": editor_sys},
                        {
                            "role": "user",
                            "content": (
                                "What does this SpaceLang `.spasm` program print when executed?\n\n"
                                f"```spasm\n{trace_in_spasm}\n```"
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": f"When executed, this program prints:\n\n```\n{stdout.strip()}\n```",
                        },
                    ],
                    "ast_hash": ast_h,
                    "spasm_hash": spasm_h,
                }
            )

    # 3a. Compiler-error repair (exact `_build_repair_feedback` on `python_unparsable`).
    if dec_msgs is not None:
        broken_py = inject_forbidden_construct(py_src, rng)
        rep_cmp = verify_py(broken_py, dec_in_spasm, mode="behavioral")
        if not rep_cmp.get("ok") and rep_cmp.get("error") == "python_unparsable":
            fb = _build_repair_feedback(
                candidate=broken_py,
                spasm_src=dec_in_spasm,
                report=rep_cmp,
                verify_mode="behavioral",
            )
            records.append(
                {
                    "id": f"{prog_id}_repcmp",
                    "bucket": "error_repair",
                    "task_type": "error_repair",
                    "messages": [
                        *dec_msgs,
                        {"role": "assistant", "content": broken_py.strip()},
                        {"role": "user", "content": fb},
                        {"role": "assistant", "content": clean_py},
                    ],
                    "target_spasm": clean_spasm,
                    "ast_hash": ast_h,
                    "spasm_hash": spasm_h,
                }
            )

    # 3b. Counterexample repair (exact `_build_repair_feedback` on `not_equivalent`).
    if stale_py:
        cx_in_spasm = _pick_input_spasm()
        diff_base = _safe_build_messages(stale_py, cx_in_spasm, verify_mode="behavioral")
        if diff_base is not None:
            rep_cx = verify_py(stale_py, cx_in_spasm, mode="behavioral")
            if not rep_cx.get("ok") and rep_cx.get("error") == "not_equivalent":
                fb_cx = _build_repair_feedback(
                    candidate=stale_py,
                    spasm_src=cx_in_spasm,
                    report=rep_cx,
                    verify_mode="behavioral",
                )
                records.append(
                    {
                        "id": f"{prog_id}_repcx",
                        "bucket": "error_repair",
                        "task_type": "error_repair",
                        "messages": [
                            *diff_base,
                            {"role": "assistant", "content": stale_py.strip()},
                            {"role": "user", "content": fb_cx},
                            {"role": "assistant", "content": clean_py},
                        ],
                        "target_spasm": clean_spasm,
                        "ast_hash": ast_h,
                        "spasm_hash": spasm_h,
                    }
                )

    return records


def generate_synthetic_tasks(
    *,
    out_path: Path,
    target_programs: int,
    collected_path: Path | None,
    seed: int,
    workers: int | None,
    batch_size: int,
    limit: int,
    annotated_input_ratio: float = 0.10,
) -> dict[str, int]:
    """Generate and verify multi-task SpaceLang training records cleanly at scale."""
    if out_path.exists():
        out_path.unlink()

    rng = random.Random(seed)
    studio_sys = chat_system_prompt("studio")
    editor_sys = chat_system_prompt("editor")
    seen_ast: set[str] = set()
    counts: dict[str, int] = {
        "programs_used": 0,
        "programs_skipped": 0,
        "records_written": 0,
        "mirror_sync": 0,
        "spacelang_codegen": 0,
        "error_repair": 0,
    }

    def _emit_batch(verified_progs: list[tuple[str, str, str, str, str]]) -> bool:
        out_records: list[dict[str, Any]] = []
        for pid, py_src, spasm_src, stdout, spec in verified_progs:
            recs = _build_tasks_for_program(
                prog_id=pid,
                py_src=py_src,
                spasm_src=spasm_src,
                stdout=stdout,
                prompt_spec=spec,
                rng=rng,
                studio_sys=studio_sys,
                editor_sys=editor_sys,
                annotated_input_ratio=annotated_input_ratio,
            )
            if not recs:
                counts["programs_skipped"] += 1
                continue
            counts["programs_used"] += 1
            for r in recs:
                out_records.append(r)
                counts["records_written"] += 1
                b = str(r["bucket"])
                counts[b] = counts.get(b, 0) + 1
                if limit > 0 and counts["records_written"] >= limit:
                    break
            if limit > 0 and counts["records_written"] >= limit:
                break
        if out_records:
            append_jsonl(out_path, out_records)
        return limit > 0 and counts["records_written"] >= limit

    # Phase 1: Multiply collected real-world Python programs first (highest natural diversity).
    if collected_path is not None and collected_path.is_file():
        batch_col: list[tuple[str, str, str, str, str]] = []
        for row in iter_jsonl(collected_path):
            py_src = str(row.get("python") or "")
            spasm_src = str(row.get("spasm") or "")
            if not py_src or not spasm_src:
                continue
            ast_h = str(row.get("ast_hash") or canonical_ast_hash(py_src))
            if ast_h in seen_ast:
                continue
            seen_ast.add(ast_h)
            batch_col.append(
                (
                    str(row.get("id") or f"col_{ast_h[:12]}"),
                    py_src,
                    spasm_src,
                    str(row.get("stdout") or ""),
                    str(row.get("prompt") or ""),
                )
            )
            if len(batch_col) >= batch_size:
                if _emit_batch(batch_col):
                    return counts
                batch_col.clear()
        if batch_col and _emit_batch(batch_col):
            return counts

    # Phase 2: Programmatically synthesize & C++20-verify additional SpaceLang programs.
    synth_done = 0
    attempts = 0
    max_attempts = max(target_programs * 4, 200)
    while synth_done < target_programs and attempts < max_attempts:
        if limit > 0 and counts["records_written"] >= limit:
            break
        raw_candidates: list[tuple[str, str, str]] = []
        while len(raw_candidates) < batch_size and attempts < max_attempts:
            attempts += 1
            gen_fn = rng.choice(_PROGRAM_GENERATORS)
            py_src, spec = gen_fn(rng)
            ast_h = canonical_ast_hash(py_src)
            if ast_h in seen_ast:
                continue
            seen_ast.add(ast_h)
            raw_candidates.append((f"syn_{synth_done + len(raw_candidates):06d}", py_src, spec))

        if not raw_candidates:
            break
        v_items = [{"op": "python", "py_src": py_src, "include_spasm": True} for _, py_src, _ in raw_candidates]
        v_res = verify_batch(v_items, workers=workers)
        verified_progs: list[tuple[str, str, str, str, str]] = []
        for (pid, py_src, spec), res in zip(raw_candidates, v_res):
            if res.get("ok") and res.get("spasm"):
                verified_progs.append((pid, py_src, str(res["spasm"]), str(res.get("stdout") or ""), spec))
                synth_done += 1
                if synth_done >= target_programs:
                    break
        if verified_progs and _emit_batch(verified_progs):
            break

    return counts


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-API SpaceLang synthetic & compiler-reversed task generator")
    parser.add_argument("--out", type=Path, default=Path("training/data/synthetic_tasks.jsonl"))
    parser.add_argument("--collected", type=Path, default=None, help="Optional collected_python.jsonl to multiply")
    parser.add_argument("--target-programs", type=int, default=12_000, help="Synthetic programs to generate (~4–5 tasks each)")
    parser.add_argument("--limit", type=int, default=0, help="Hard cap on total output task records (0 = unlimited)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=None, help="C++20 verifier worker processes")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--annotated-input-ratio",
        type=float,
        default=0.10,
        help="Fraction of .spasm inputs that retain `; line=N spaces=...` comments (spasm_gen targets are always 100%% clean)",
    )
    args = parser.parse_args(argv)

    effective_programs = args.target_programs
    if args.limit > 0:
        effective_programs = min(effective_programs, max(args.limit, 32))

    stats = generate_synthetic_tasks(
        out_path=args.out,
        target_programs=effective_programs,
        collected_path=args.collected,
        seed=args.seed,
        workers=args.workers,
        batch_size=args.batch_size,
        limit=args.limit,
        annotated_input_ratio=max(0.0, min(1.0, float(args.annotated_input_ratio))),
    )
    print(json.dumps({"out": str(args.out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
