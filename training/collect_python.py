"""Zero-API streaming Python corpus collector & SpaceLang AST normalizer.

Streams open-source Python datasets (MBPP train, KodCode, APPS train, Python instruction
sets) or local `.py` files, normalizes ASTs for SpaceLang `pyfront`, verifies in parallel
with C++20 `SafeCppVM` (`training/verifier.py`), and writes deduplicated resumable JSONL.
Also supports `--mode replay` to collect general-Python anti-forgetting replay samples.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    append_jsonl,
    canonical_ast_hash,
    canonical_spasm_hash,
    extract_code_block,
    has_think_leak,
    iter_jsonl,
)
from training.verifier import (  # noqa: E402
    BatchVerifierPool,
    DEFAULT_MAX_TASKS_PER_CHILD,
    verify_batch,
)

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset({"math", "random", "re", "spacelang"})
STRIPPED_IMPORT_ROOTS: frozenset[str] = frozenset({"typing", "__future__"})
DEFAULT_SPACELANG_SOURCES: tuple[str, ...] = (
    "mbpp",
    "kodcode",
    "self_oss_instruct",
    "opc_stage2",
    "magicoder_oss",
    "python_instructions",
    "code_instructions_122k",
)
DEFAULT_REPLAY_SOURCES: tuple[str, ...] = (
    "python_instructions",
    "self_oss_instruct",
    "magicoder_oss",
    "opc_stage2",
    "code_instructions_122k",
)
DEFAULT_CHAT_REPLAY_SOURCES: tuple[str, ...] = ("ultrachat_200k",)
KNOWN_HF_SOURCES: frozenset[str] = frozenset(
    {
        "mbpp",
        "kodcode",
        "apps",
        "python_instructions",
        "self_oss_instruct",
        "opc_stage2",
        "magicoder_oss",
        "code_instructions_122k",
        "ultrachat_200k",
    }
)
_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\b", re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```([A-Za-z0-9_+#.-]*)[ \t]*\r?\n", re.IGNORECASE)
_NON_PYTHON_LANGS: frozenset[str] = frozenset(
    {
        "java", "javascript", "js", "typescript", "ts", "cpp", "c++", "c", "csharp", "c#",
        "go", "golang", "rust", "ruby", "php", "sql", "html", "css", "bash", "sh", "shell",
        "matlab", "r", "swift", "kotlin", "scala", "perl", "lua", "dart", "haskell", "elixir",
    }
)
_PYTHON_STMT_TYPES: tuple[type[ast.AST], ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Import,
    ast.ImportFrom,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Return,
    ast.With,
    ast.Try,
)

DEFAULT_COLLECT_MAX_SECONDS = 0.7
DEFAULT_COLLECT_HARD_TIMEOUT = 2.5
MAX_RAW_CHARS = 8_000
MAX_RAW_LINES = 180

# Fast line-anchored pre-AST rejection patterns (avoid false rejects inside prose/docstrings).
_PRE_AST_UNSUPPORTED_STMT_RE = re.compile(
    r"^[ \t]*(?:"
    r"class\s+[A-Za-z_]\w*\s*[:(]|"
    r"async\s+(?:def|for|with)\b|"
    r"try\s*:|"
    r"with\s+[^:\n]+:|"
    r"(?:yield|raise)\b"
    r")",
    re.MULTILINE,
)
_PRE_AST_UNSUPPORTED_IMPORT_RE = re.compile(
    r"^[ \t]*(?:import|from)\s+(?!(?:math|random|re|spacelang|typing|__future__)\b)[A-Za-z_]",
    re.MULTILINE,
)
_INCOMPATIBLE_HARNESS_RE = re.compile(
    r"\b(?:pytest|unittest)\b|^[ \t]*(?:from\s+solution\s+import|import\s+solution\b)",
    re.MULTILINE,
)

_UNSUPPORTED_AST_NODES: tuple[type[ast.AST], ...] = (
    ast.ClassDef,
    ast.Try,
    ast.Yield,
    ast.YieldFrom,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.With,
    ast.Raise,
    ast.Assert,
    ast.Delete,
    ast.GeneratorExp,
)
if hasattr(ast, "Match"):
    _UNSUPPORTED_AST_NODES = (*_UNSUPPORTED_AST_NODES, ast.Match)  # type: ignore[attr-defined]
if hasattr(ast, "TryStar"):
    _UNSUPPORTED_AST_NODES = (*_UNSUPPORTED_AST_NODES, ast.TryStar)  # type: ignore[attr-defined]


class _SpaceLangNormalizer(ast.NodeTransformer):
    """Gentle AST cleanup to maximize valid yield from open-source Python corpora."""

    def __init__(self) -> None:
        self.rejected: str | None = None

    @staticmethod
    def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
            and len(body) > 1
        ):
            return body[1:]
        return body

    def visit(self, node: ast.AST) -> Any:
        if self.rejected is not None:
            return None
        if isinstance(node, _UNSUPPORTED_AST_NODES):
            self.rejected = type(node).__name__
            return None
        return super().visit(node)

    def visit_Module(self, node: ast.Module) -> ast.AST:
        new_body: list[ast.stmt] = []
        for stmt in self._strip_docstring(node.body):
            # Unwrap `if __name__ == "__main__":` guards cleanly.
            if (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Compare)
                and isinstance(stmt.test.left, ast.Name)
                and stmt.test.left.id == "__name__"
            ):
                for inner in stmt.body:
                    res = self.visit(inner)
                    if isinstance(res, ast.stmt):
                        new_body.append(res)
                continue
            res = self.visit(stmt)
            if isinstance(res, ast.stmt):
                new_body.append(res)
        node.body = new_body
        return node

    def visit_Import(self, node: ast.Import) -> ast.AST | None:
        kept: list[ast.alias] = []
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root in STRIPPED_IMPORT_ROOTS:
                continue
            if root not in ALLOWED_IMPORT_ROOTS:
                self.rejected = f"import:{alias.name}"
                return None
            kept.append(alias)
        if not kept:
            return None
        node.names = kept
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST | None:
        mod = node.module or ""
        root = mod.split(".", 1)[0]
        if root in STRIPPED_IMPORT_ROOTS:
            return None
        if root not in ALLOWED_IMPORT_ROOTS:
            self.rejected = f"from_import:{mod}"
            return None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.returns = None
        for arg in (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ):
            arg.annotation = None
        if node.args.vararg:
            node.args.vararg.annotation = None
        if node.args.kwarg:
            node.args.kwarg.annotation = None
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST | None:
        if node.value is None:
            return None
        return self.visit(ast.Assign(targets=[node.target], value=node.value))


def _fast_pre_ast_reject(text: str) -> str | None:
    """Cheap string/regex filter before `ast.parse` to drop incompatible open-source files."""
    if not text or len(text) > MAX_RAW_CHARS:
        return "size"
    if text.count("\n") > MAX_RAW_LINES:
        return "lines"
    if _PRE_AST_UNSUPPORTED_IMPORT_RE.search(text):
        return "import"
    if _PRE_AST_UNSUPPORTED_STMT_RE.search(text):
        return "stmt"
    return None


def _sanitize_test_harness(harness: str) -> str:
    """Keep SpaceLang-compatible assert harnesses (e.g. MBPP); drop pytest suites (e.g. KodCode)."""
    raw = (harness or "").strip()
    if not raw or len(raw) > 4_000:
        return ""
    if _INCOMPATIBLE_HARNESS_RE.search(raw):
        return ""
    if _PRE_AST_UNSUPPORTED_IMPORT_RE.search(raw) or _PRE_AST_UNSUPPORTED_STMT_RE.search(raw):
        return ""
    return raw


def normalize_for_spacelang(py_src: str) -> str | None:
    """Return normalized SpaceLang-compatible Python source, or None if unsupported."""
    text = (py_src or "").strip()
    if _fast_pre_ast_reject(text) is not None:
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    norm = _SpaceLangNormalizer()
    new_tree = norm.visit(tree)
    if norm.rejected is not None or new_tree is None or not getattr(new_tree, "body", None):
        return None
    ast.fix_missing_locations(new_tree)
    try:
        out = ast.unparse(new_tree).strip() + "\n"
    except Exception:  # noqa: BLE001
        return None
    if len(out.splitlines()) > 140 or len(out) > 6_000:
        return None
    return out


# Built-in offline dry-run seed pool (used only when --dry-run is passed for CPU smoke tests).
_DRY_RUN_SPACELANG_SEEDS: tuple[dict[str, str], ...] = (
    {
        "source": "dry_run",
        "prompt": "Write a function `sum_even(n)` returning the sum of even integers from `0` to `n` inclusive.",
        "python": "def sum_even(n):\n    total = 0\n    for i in range(0, n + 1, 2):\n        total += i\n    return total\nprint(sum_even(10))\n",
        "test_harness": "assert sum_even(10) == 30\nassert sum_even(1) == 0\n",
    },
    {
        "source": "dry_run",
        "prompt": "Write a function `reverse_words(s)` reversing the order of whitespace-separated words.",
        "python": "def reverse_words(s):\n    parts = s.split()\n    return ' '.join(parts[::-1])\nprint(reverse_words('one two three'))\n",
        "test_harness": "assert reverse_words('a b c') == 'c b a'\n",
    },
    {
        "source": "dry_run",
        "prompt": "Write a function `dot_pairs(xs, ys)` computing the dot product of two equal-length integer lists.",
        "python": "def dot_pairs(xs, ys):\n    acc = 0\n    for i in range(len(xs)):\n        acc += xs[i] * ys[i]\n    return acc\nprint(dot_pairs([1, 2, 3], [4, 5, 6]))\n",
        "test_harness": "assert dot_pairs([1, 2, 3], [4, 5, 6]) == 32\n",
    },
    {
        "source": "dry_run",
        "prompt": "Write a function `count_set_bits(n)` returning the popcount of non-negative integer `n`.",
        "python": "def count_set_bits(n):\n    c = 0\n    while n > 0:\n        c += n & 1\n        n = n >> 1\n    return c\nprint(count_set_bits(45))\n",
        "test_harness": "assert count_set_bits(0) == 0 and count_set_bits(15) == 4\n",
    },
)

_DRY_RUN_REPLAY_SEEDS: tuple[dict[str, str], ...] = (
    {
        "source": "dry_run_replay",
        "prompt": "Write a Python class `Stack` with `push`, `pop`, and `is_empty` methods.",
        "answer": "```python\nclass Stack:\n    def __init__(self):\n        self._items = []\n    def push(self, item):\n        self._items.append(item)\n    def pop(self):\n        return self._items.pop()\n    def is_empty(self):\n        return len(self._items) == 0\n```",
    },
    {
        "source": "dry_run_replay",
        "prompt": "Write a Python generator `chunks(seq, size)` yielding slices of length `size`.",
        "answer": "```python\ndef chunks(seq, size):\n    for i in range(0, len(seq), size):\n        yield seq[i : i + size]\n```",
    },
    {
        "source": "dry_run_replay",
        "prompt": "Write a Python function `safe_int(s, default=0)` using `try/except ValueError`.",
        "answer": "```python\ndef safe_int(s, default=0):\n    try:\n        return int(s)\n    except ValueError:\n        return default\n```",
    },
)

_DRY_RUN_CHAT_SEEDS: tuple[dict[str, str], ...] = (
    {
        "source": "ultrachat_200k",
        "prompt": "In two sentences, what is the difference between a stack and a queue?",
        "answer": (
            "A stack is a Last-In, First-Out (LIFO) data structure where the most recently pushed element is popped first. "
            "A queue is a First-In, First-Out (FIFO) structure where elements leave in the exact order they arrived."
        ),
    },
    {
        "source": "ultrachat_200k",
        "prompt": "Why do compilers use an intermediate representation (IR) instead of generating machine code directly from source?",
        "answer": (
            "An intermediate representation decouples front-end language parsing from back-end code generation. "
            "Optimizations like constant folding and dead-code elimination can be implemented once on the IR and shared across every target backend."
        ),
    },
    {
        "source": "ultrachat_200k",
        "prompt": "What does big-O notation O(n log n) mean in practice?",
        "answer": (
            "O(n log n) describes algorithms whose runtime grows slightly faster than linear as input size n increases, "
            "typically because they split work logarithmically across n items—like merge sort or heap sort."
        ),
    },
    {
        "source": "ultrachat_200k",
        "prompt": "Explain what UTF-8 encoding is and why it is ASCII-compatible.",
        "answer": (
            "UTF-8 is a variable-width character encoding that represents every Unicode code point using one to four bytes. "
            "Code points 0 through 127 are encoded as identical single bytes, so every valid ASCII string is also valid UTF-8."
        ),
    },
    {
        "source": "ultrachat_200k",
        "prompt": "What is the purpose of a hash table collision resolution strategy?",
        "answer": (
            "Because distinct keys can hash to the same bucket index, a hash table needs a collision strategy—such as "
            "separate chaining or open addressing—to store and retrieve both keys accurately without overwriting data."
        ),
    },
    {
        "source": "ultrachat_200k",
        "prompt": "Briefly explain what deterministic execution means for software testing.",
        "answer": (
            "Deterministic execution means running the same program on the same inputs always produces the exact same "
            "outputs and state transitions, making bugs reproducible and regression tests reliable."
        ),
    },
)

_FENCED_BLOCK_STRIP_RE = re.compile(r"```[^\n]*\r?\n.*?\r?\n```", re.DOTALL)


def _is_clean_chat_prose(prompt: str, answer: str, *, max_chars: int = 2_000) -> bool:
    """Keep concise, non-thinking natural-language prose Q&A (drop pure code dumps)."""
    if not prompt or not answer:
        return False
    if len(prompt) < 4 or len(answer) < 20:
        return False
    if len(prompt) > max_chars or len(answer) > max_chars:
        return False
    if has_think_leak(prompt) or has_think_leak(answer):
        return False
    prose_only = _FENCED_BLOCK_STRIP_RE.sub(" ", answer)
    alpha_count = sum(1 for ch in prose_only if ch.isalpha())
    return alpha_count >= 20


def _extract_python_code(raw: str) -> str:
    """Extract Python code from prose/markdown fences; return empty string for non-Python fences."""
    text = (raw or "").strip()
    if not text:
        return ""
    fences = [m.group(1).strip().lower() for m in _ANY_FENCE_RE.finditer(text)]
    if fences:
        if any(lang in ("python", "py", "python3") for lang in fences):
            return extract_code_block(text, prefer_langs=("python", "py", "python3"))
        if all(lang in _NON_PYTHON_LANGS for lang in fences if lang) and any(fences):
            return ""
        return extract_code_block(text, prefer_langs=("python", "py", ""))
    return text


def _is_python_replay_sample(
    prompt: str,
    answer: str,
    *,
    explicit_lang: str | None = None,
) -> bool:
    """Return True iff a replay sample is valid Python (keeping Java/C++/SQL/MATLAB out)."""
    del prompt
    if explicit_lang is not None and explicit_lang.strip():
        return explicit_lang.strip().lower() in ("python", "py", "python3")

    if _PYTHON_FENCE_RE.search(answer):
        code = extract_code_block(answer, prefer_langs=("python", "py", "python3"))
        if not code:
            return False
        try:
            tree = ast.parse(code)
            return bool(tree.body)
        except SyntaxError:
            return False

    fences = [m.group(1).strip().lower() for m in _ANY_FENCE_RE.finditer(answer)]
    if fences and all(lang in _NON_PYTHON_LANGS for lang in fences if lang) and any(fences):
        return False

    code = _extract_python_code(answer)
    if not code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(node, _PYTHON_STMT_TYPES) for node in tree.body)


def _iter_hf_source(source_name: str, *, mode: str) -> Iterator[dict[str, str]]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    if source_name == "mbpp":
        # Strictly train split only (never validation/test).
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train", streaming=True)
        for row in ds:
            tests = "\n".join(row.get("test_list") or [])
            yield {
                "source": "mbpp",
                "lang": "python",
                "prompt": str(row.get("prompt") or row.get("text") or "").strip(),
                "python": str(row.get("code") or ""),
                "test_harness": tests,
            }
    elif source_name == "kodcode":
        ds = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
        for row in ds:
            yield {
                "source": "kodcode",
                "lang": "python",
                "prompt": str(row.get("question") or "").strip(),
                "python": str(row.get("solution") or ""),
                "test_harness": str(row.get("test") or ""),
            }
    elif source_name == "self_oss_instruct":
        ds = load_dataset(
            "bigcode/self-oss-instruct-sc2-exec-filter-50k",
            split="train",
            streaming=True,
        )
        for row in ds:
            prompt = str(row.get("instruction") or "").strip()
            resp = str(row.get("response") or "").strip()
            if not prompt or not resp:
                continue
            if mode == "replay":
                yield {"source": "self_oss_instruct", "lang": "python", "prompt": prompt, "answer": resp}
            else:
                yield {
                    "source": "self_oss_instruct",
                    "lang": "python",
                    "prompt": prompt,
                    "python": resp,
                    "test_harness": "",
                }
    elif source_name == "opc_stage2":
        loaded_any = False
        last_exc: Exception | None = None
        for subset in ("educational_instruct", "evol_instruct"):
            try:
                ds = load_dataset("OpenCoder-LLM/opc-sft-stage2", subset, split="train", streaming=True)
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                print(
                    f"[collect] skipping opc_stage2/{subset} ({type(exc).__name__}: {exc})",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            loaded_any = True
            is_edu = subset == "educational_instruct"
            for row in ds:
                prompt = str(row.get("instruction") or "").strip()
                if mode == "replay":
                    raw_out = str(row.get("output") or row.get("code") or "").strip()
                else:
                    raw_out = str(row.get("code") or row.get("output") or "").strip()
                if not prompt or not raw_out:
                    continue
                tc_raw = row.get("testcase") or row.get("tests") or ""
                if isinstance(tc_raw, list):
                    tests = "\n".join(str(t) for t in tc_raw if t)
                else:
                    tests = str(tc_raw or "")
                lang_tag = "python" if is_edu else ""
                if mode == "replay":
                    yield {
                        "source": f"opc_stage2:{subset}",
                        "lang": lang_tag,
                        "prompt": prompt,
                        "answer": raw_out,
                    }
                else:
                    yield {
                        "source": f"opc_stage2:{subset}",
                        "lang": lang_tag,
                        "prompt": prompt,
                        "python": raw_out,
                        "test_harness": tests,
                    }
        if not loaded_any and last_exc is not None:
            raise last_exc
    elif source_name == "magicoder_oss":
        ds = load_dataset("ise-uiuc/Magicoder-OSS-Instruct-75K", split="train", streaming=True)
        for row in ds:
            lang = str(row.get("lang") or "").strip().lower()
            if lang not in ("python", "py", "python3"):
                continue
            prompt = str(row.get("problem") or "").strip()
            sol = str(row.get("solution") or "").strip()
            if not prompt or not sol:
                continue
            if mode == "replay":
                yield {"source": "magicoder_oss", "lang": "python", "prompt": prompt, "answer": sol}
            else:
                yield {
                    "source": "magicoder_oss",
                    "lang": "python",
                    "prompt": prompt,
                    "python": sol,
                    "test_harness": "",
                }
    elif source_name == "code_instructions_122k":
        ds = load_dataset("TokenBender/code_instructions_122k_alpaca_style", split="train", streaming=True)
        for row in ds:
            instr = str(row.get("instruction") or "").strip()
            inp = str(row.get("input") or "").strip()
            prompt = f"{instr}\n\nInput:\n{inp}" if inp else instr
            out = str(row.get("output") or "").strip()
            if not prompt or not out:
                continue
            if mode == "replay":
                yield {"source": "code_instructions_122k", "lang": "", "prompt": prompt, "answer": out}
            else:
                yield {
                    "source": "code_instructions_122k",
                    "lang": "",
                    "prompt": prompt,
                    "python": out,
                    "test_harness": "",
                }
    elif source_name == "apps":
        # `codeparrot/apps` ships a legacy loading script rejected by `datasets>=4.x`;
        # prefer Hugging Face's auto-converted Parquet branch when available.
        ds = load_dataset(
            "codeparrot/apps",
            split="train",
            streaming=True,
            revision="refs/convert/parquet",
        )
        for row in ds:
            sols_raw = row.get("solutions") or ""
            try:
                sols = json.loads(sols_raw) if isinstance(sols_raw, str) and sols_raw.strip() else []
            except json.JSONDecodeError:
                sols = []
            if not sols:
                continue
            yield {
                "source": "apps",
                "lang": "python",
                "prompt": str(row.get("question") or "").strip()[:2000],
                "python": str(sols[0]),
                "test_harness": "",
            }
    elif source_name == "python_instructions":
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        for row in ds:
            instr = str(row.get("instruction") or "").strip()
            inp = str(row.get("input") or "").strip()
            prompt = f"{instr}\n\nInput:\n{inp}" if inp else instr
            out = str(row.get("output") or "").strip()
            if mode == "replay":
                yield {"source": "python_instructions", "lang": "python", "prompt": prompt, "answer": out}
            else:
                yield {
                    "source": "python_instructions",
                    "lang": "python",
                    "prompt": prompt,
                    "python": out,
                    "test_harness": "",
                }
    elif source_name == "ultrachat_200k":
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds:
            msgs = row.get("messages") or []
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            u_text = ""
            a_text = ""
            for idx in range(len(msgs) - 1):
                m0, m1 = msgs[idx], msgs[idx + 1]
                if (
                    isinstance(m0, Mapping)
                    and isinstance(m1, Mapping)
                    and m0.get("role") == "user"
                    and m1.get("role") == "assistant"
                ):
                    u_text = str(m0.get("content") or "").strip()
                    a_text = str(m1.get("content") or "").strip()
                    break
            if not u_text or not a_text:
                continue
            yield {
                "source": "ultrachat_200k",
                "prompt": u_text,
                "answer": a_text,
            }
    else:
        raise ValueError(f"unsupported source preset: {source_name!r}")


def _iter_hf_sources_safe(
    sources: Sequence[str],
    *,
    mode: str,
    skipped_sources: dict[str, str],
) -> Iterator[dict[str, str]]:
    """Stream HF presets while skipping legacy-script (`datasets>=4.x`) or transient load errors."""
    for src in sources:
        if src not in KNOWN_HF_SOURCES:
            raise ValueError(f"unsupported source preset: {src!r}")
        try:
            yield from _iter_hf_source(src, mode=mode)
        except Exception as exc:  # noqa: BLE001
            msg = f"{type(exc).__name__}: {exc}"
            skipped_sources[src] = msg[:300]
            print(
                f"[collect] skipping source={src} ({msg[:200]}); continuing to remaining sources.",
                file=sys.stderr,
                flush=True,
            )


def _iter_local_dir(local_dir: Path) -> Iterator[dict[str, str]]:
    for py_file in sorted(local_dir.rglob("*.py")):
        try:
            text = py_file.read_text(encoding="utf-8")
        except OSError:
            continue
        yield {
            "source": f"local:{local_dir.name}",
            "prompt": f"Write a SpaceLang-compatible Python module implementing `{py_file.stem}`.",
            "python": text,
            "test_harness": "",
        }


def _load_existing_state(out_path: Path) -> tuple[set[str], int]:
    if not out_path.is_file():
        return set(), 0
    seen: set[str] = set()
    count = 0
    for rec in iter_jsonl(out_path):
        count += 1
        if rec.get("ast_hash"):
            seen.add(str(rec["ast_hash"]))
        if rec.get("id"):
            seen.add(str(rec["id"]))
    return seen, count


def collect_spacelang_corpus(
    *,
    sources: Sequence[str],
    local_dir: Path | None,
    out_path: Path,
    limit: int,
    workers: int | None,
    batch_size: int,
    resume: bool,
    dry_run: bool,
    max_seconds: float = DEFAULT_COLLECT_MAX_SECONDS,
    hard_timeout: float = DEFAULT_COLLECT_HARD_TIMEOUT,
    max_tasks_per_child: int = DEFAULT_MAX_TASKS_PER_CHILD,
    progress_interval: float = 10.0,
) -> dict[str, Any]:
    seen_hashes, resumed_existing = _load_existing_state(out_path) if resume else (set(), 0)
    if not resume and out_path.exists():
        out_path.unlink()

    t_start = time.monotonic()
    last_progress_ts = t_start
    current_source = "dry_run" if dry_run else (f"local:{local_dir.name}" if local_dir else (sources[0] if sources else "none"))

    scanned = 0
    prefilter_skipped = 0
    normalized_ok = 0
    verified_ok = resumed_existing
    newly_verified = 0
    skipped_sources: dict[str, str] = {}
    pending: list[tuple[dict[str, str], str, str, str]] = []

    def _emit_progress(*, force: bool = False) -> None:
        nonlocal last_progress_ts
        if dry_run or progress_interval <= 0:
            return
        now = time.monotonic()
        if not force and (now - last_progress_ts) < progress_interval:
            return
        last_progress_ts = now
        elapsed = max(0.001, now - t_start)
        rate = newly_verified / elapsed
        lim_str = str(limit) if limit > 0 else "inf"
        print(
            f"[collect] source={current_source} scanned={scanned} "
            f"prefilter_skip={prefilter_skipped} norm={normalized_ok} "
            f"verified={verified_ok}/{lim_str} (+{newly_verified}, {rate:.1f}/s, elapsed={elapsed:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

    if limit > 0 and verified_ok >= limit:
        _emit_progress(force=True)
        return {
            "scanned": 0,
            "prefilter_skipped": 0,
            "normalized_ok": 0,
            "resumed_existing": resumed_existing,
            "newly_verified": 0,
            "verified_ok": verified_ok,
            "elapsed_seconds": 0.0,
        }

    def _raw_stream() -> Iterator[dict[str, str]]:
        if dry_run:
            yield from _DRY_RUN_SPACELANG_SEEDS
            return
        if local_dir is not None:
            yield from _iter_local_dir(local_dir)
        yield from _iter_hf_sources_safe(sources, mode="spacelang", skipped_sources=skipped_sources)

    cpu_count = os.cpu_count() or 2
    eff_workers = max(1, workers if workers is not None else min(cpu_count, 8))
    pool_ctx: BatchVerifierPool | None = (
        BatchVerifierPool(max_workers=eff_workers, max_tasks_per_child=max_tasks_per_child)
        if eff_workers > 1
        else None
    )

    def _flush_pending() -> None:
        nonlocal verified_ok, newly_verified
        if not pending:
            return
        verify_items = [
            {
                "op": "python",
                "py_src": norm_py,
                "test_harness": safe_harness,
                "max_seconds": max_seconds,
                "include_spasm": True,
            }
            for _row, norm_py, _ast_h, safe_harness in pending
        ]
        results = verify_batch(
            verify_items,
            workers=eff_workers,
            hard_timeout=hard_timeout,
            max_tasks_per_child=max_tasks_per_child,
            pool=pool_ctx,
        )
        accepted: list[dict[str, Any]] = []
        for (row, norm_py, ast_h, safe_harness), res in zip(pending, results):
            if not res.get("ok") or not res.get("spasm"):
                continue
            spasm_text = str(res["spasm"])
            accepted.append(
                {
                    "id": f"col_{ast_h[:16]}",
                    "source": row["source"],
                    "prompt": row.get("prompt", ""),
                    "python": norm_py,
                    "spasm": spasm_text,
                    "stdout": res.get("stdout") or "",
                    "test_harness": safe_harness,
                    "ast_hash": ast_h,
                    "spasm_hash": canonical_spasm_hash(spasm_text),
                }
            )
            verified_ok += 1
            newly_verified += 1
            if limit > 0 and verified_ok >= limit:
                break
        if accepted:
            append_jsonl(out_path, accepted)
        pending.clear()
        _emit_progress(force=False)

    try:
        for row in _raw_stream():
            if limit > 0 and verified_ok >= limit:
                break
            row_src = str(row.get("source") or current_source)
            if row_src != current_source:
                _flush_pending()
                current_source = row_src
                _emit_progress(force=True)
            scanned += 1
            raw_py = _extract_python_code(row.get("python", ""))
            if _fast_pre_ast_reject(raw_py) is not None:
                prefilter_skipped += 1
                _emit_progress(force=False)
                continue
            norm_py = normalize_for_spacelang(raw_py)
            if norm_py is None:
                _emit_progress(force=False)
                continue
            ast_h = canonical_ast_hash(norm_py)
            if ast_h in seen_hashes:
                continue
            seen_hashes.add(ast_h)
            normalized_ok += 1
            safe_harness = _sanitize_test_harness(row.get("test_harness", ""))
            pending.append((row, norm_py, ast_h, safe_harness))
            if len(pending) >= batch_size:
                _flush_pending()

        _flush_pending()
    finally:
        if pool_ctx is not None:
            pool_ctx.close(force=False)

    _emit_progress(force=True)
    elapsed = round(time.monotonic() - t_start, 2)
    return {
        "scanned": scanned,
        "prefilter_skipped": prefilter_skipped,
        "normalized_ok": normalized_ok,
        "resumed_existing": resumed_existing,
        "newly_verified": newly_verified,
        "verified_ok": verified_ok,
        "skipped_sources": skipped_sources,
        "elapsed_seconds": elapsed,
    }


def collect_general_replay(
    *,
    sources: Sequence[str],
    out_path: Path,
    limit: int,
    resume: bool,
    dry_run: bool,
    progress_interval: float = 10.0,
) -> dict[str, Any]:
    seen_ids, resumed_existing = _load_existing_state(out_path) if resume else (set(), 0)
    if not resume and out_path.exists():
        out_path.unlink()

    t_start = time.monotonic()
    last_progress_ts = t_start
    written = resumed_existing
    newly_written = 0
    skipped_sources: dict[str, str] = {}

    if limit > 0 and written >= limit:
        return {
            "resumed_existing": resumed_existing,
            "newly_written": 0,
            "written": written,
            "skipped_sources": skipped_sources,
            "elapsed_seconds": 0.0,
        }

    def _raw_stream() -> Iterator[dict[str, str]]:
        if dry_run:
            yield from _DRY_RUN_REPLAY_SEEDS
            return
        yield from _iter_hf_sources_safe(sources, mode="replay", skipped_sources=skipped_sources)

    py_sys = "You are a helpful Python assistant. Reply with clean, working Python code."
    non_python_skipped = 0
    buf: list[dict[str, Any]] = []
    for row in _raw_stream():
        if limit > 0 and written >= limit:
            break
        prompt = row.get("prompt", "").strip()
        answer = row.get("answer") or row.get("python") or ""
        answer = answer.strip()
        if not prompt or not answer or len(prompt) + len(answer) > 12_000:
            continue
        if not _is_python_replay_sample(prompt, answer, explicit_lang=row.get("lang")):
            non_python_skipped += 1
            continue
        rid = hashlib.sha256(f"{prompt}\n{answer}".encode("utf-8")).hexdigest()[:16]
        full_rid = f"replay_{rid}"
        code_for_hash = _extract_python_code(answer) or answer
        ast_h = canonical_ast_hash(code_for_hash)
        if rid in seen_ids or full_rid in seen_ids or ast_h in seen_ids:
            continue
        seen_ids.add(rid)
        seen_ids.add(full_rid)
        seen_ids.add(ast_h)
        if "```" not in answer:
            answer = f"```python\n{answer}\n```"
        buf.append(
            {
                "id": full_rid,
                "bucket": "general_python_replay",
                "task_type": "general_python_replay",
                "source": row["source"],
                "messages": [
                    {"role": "system", "content": py_sys},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ],
                "ast_hash": ast_h,
            }
        )
        written += 1
        newly_written += 1
        if len(buf) >= 256:
            append_jsonl(out_path, buf)
            buf.clear()
            if not dry_run and progress_interval > 0:
                now = time.monotonic()
                if (now - last_progress_ts) >= progress_interval:
                    last_progress_ts = now
                    lim_str = str(limit) if limit > 0 else "inf"
                    print(
                        f"[collect:replay] source={row['source']} written={written}/{lim_str} "
                        f"(+{newly_written}, elapsed={now - t_start:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
    if buf:
        append_jsonl(out_path, buf)
    return {
        "resumed_existing": resumed_existing,
        "newly_written": newly_written,
        "written": written,
        "non_python_skipped": non_python_skipped,
        "skipped_sources": skipped_sources,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
    }


def collect_chat_replay(
    *,
    sources: Sequence[str],
    out_path: Path,
    limit: int,
    resume: bool,
    dry_run: bool,
    max_chars: int = 2_000,
    progress_interval: float = 10.0,
) -> dict[str, Any]:
    """Stream concise non-thinking general prose Q&A (Tier C, swappable) for `spacelang_qa`."""
    seen_ids, resumed_existing = _load_existing_state(out_path) if resume else (set(), 0)
    if not resume and out_path.exists():
        out_path.unlink()

    t_start = time.monotonic()
    last_progress_ts = t_start
    written = resumed_existing
    newly_written = 0
    filtered_skipped = 0
    skipped_sources: dict[str, str] = {}

    if limit > 0 and written >= limit:
        return {
            "resumed_existing": resumed_existing,
            "newly_written": 0,
            "written": written,
            "filtered_skipped": 0,
            "skipped_sources": skipped_sources,
            "elapsed_seconds": 0.0,
        }

    def _raw_stream() -> Iterator[dict[str, str]]:
        if dry_run:
            yield from _DRY_RUN_CHAT_SEEDS
            return
        yield from _iter_hf_sources_safe(sources, mode="chat_replay", skipped_sources=skipped_sources)

    chat_sys = "You are a helpful, concise assistant. Answer the user's question clearly in plain prose."
    buf: list[dict[str, Any]] = []
    for row in _raw_stream():
        if limit > 0 and written >= limit:
            break
        prompt = str(row.get("prompt") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not _is_clean_chat_prose(prompt, answer, max_chars=max_chars):
            filtered_skipped += 1
            continue
        rid = hashlib.sha256(f"{prompt}\n{answer}".encode("utf-8")).hexdigest()[:16]
        full_rid = f"chat_{rid}"
        if rid in seen_ids or full_rid in seen_ids:
            continue
        seen_ids.add(rid)
        seen_ids.add(full_rid)
        buf.append(
            {
                "id": full_rid,
                "bucket": "spacelang_qa",
                "task_type": "general_chat_replay",
                "source": str(row.get("source") or "ultrachat_200k"),
                "messages": [
                    {"role": "system", "content": chat_sys},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
        written += 1
        newly_written += 1
        if len(buf) >= 256:
            append_jsonl(out_path, buf)
            buf.clear()
            if not dry_run and progress_interval > 0:
                now = time.monotonic()
                if (now - last_progress_ts) >= progress_interval:
                    last_progress_ts = now
                    lim_str = str(limit) if limit > 0 else "inf"
                    print(
                        f"[collect:chat_replay] source={row.get('source')} written={written}/{lim_str} "
                        f"(+{newly_written}, elapsed={now - t_start:.1f}s)",
                        file=sys.stderr,
                        flush=True,
                    )
    if buf:
        append_jsonl(out_path, buf)
    return {
        "resumed_existing": resumed_existing,
        "newly_written": newly_written,
        "written": written,
        "filtered_skipped": filtered_skipped,
        "skipped_sources": skipped_sources,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream & verify open-source Python/chat corpora for SpaceLang")
    parser.add_argument("--mode", choices=("spacelang", "replay", "chat_replay"), default="spacelang")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="HF dataset presets (defaults: multi-source Parquet/JSON pools per mode)",
    )
    parser.add_argument("--local-dir", type=Path, default=None, help="Optional local directory of .py files")
    parser.add_argument("--out", type=Path, default=Path("training/data/collected_python.jsonl"))
    parser.add_argument("--limit", type=int, default=20_000, help="Maximum verified samples to collect (0 = unlimited)")
    parser.add_argument("--workers", type=int, default=None, help="C++20 verifier worker processes")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=DEFAULT_COLLECT_MAX_SECONDS,
        help="Per-sample SafeCppVM execution timeout in seconds (default: 0.7)",
    )
    parser.add_argument(
        "--hard-timeout",
        type=float,
        default=DEFAULT_COLLECT_HARD_TIMEOUT,
        help="Per-task worker hard-kill timeout in seconds (default: 2.5)",
    )
    parser.add_argument(
        "--max-tasks-per-child",
        type=int,
        default=DEFAULT_MAX_TASKS_PER_CHILD,
        help="Recycle worker processes after N tasks to bound memory (default: 512)",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=10.0,
        help="Periodic stderr progress reporting interval in seconds (0 = quiet)",
    )
    parser.add_argument("--resume", action="store_true", help="Resume appending to --out skipping seen AST hashes")
    parser.add_argument("--dry-run", action="store_true", help="Run offline CPU smoke collection on built-in seeds")
    args = parser.parse_args(argv)

    if args.mode == "replay":
        replay_sources = list(args.sources) if args.sources else list(DEFAULT_REPLAY_SOURCES)
        stats = collect_general_replay(
            sources=replay_sources,
            out_path=args.out,
            limit=args.limit,
            resume=args.resume,
            dry_run=args.dry_run,
            progress_interval=args.progress_interval,
        )
    elif args.mode == "chat_replay":
        chat_sources = list(args.sources) if args.sources else list(DEFAULT_CHAT_REPLAY_SOURCES)
        stats = collect_chat_replay(
            sources=chat_sources,
            out_path=args.out,
            limit=args.limit,
            resume=args.resume,
            dry_run=args.dry_run,
            progress_interval=args.progress_interval,
        )
    else:
        sp_sources = list(args.sources) if args.sources else list(DEFAULT_SPACELANG_SOURCES)
        stats = collect_spacelang_corpus(
            sources=sp_sources,
            local_dir=args.local_dir,
            out_path=args.out,
            limit=args.limit,
            workers=args.workers,
            batch_size=args.batch_size,
            resume=args.resume,
            dry_run=args.dry_run,
            max_seconds=args.max_seconds,
            hard_timeout=args.hard_timeout,
            max_tasks_per_child=args.max_tasks_per_child,
            progress_interval=args.progress_interval,
        )
    print(json.dumps({"mode": args.mode, "out": str(args.out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
