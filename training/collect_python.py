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
from pathlib import Path
import sys
from typing import Any, Iterator, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    append_jsonl,
    canonical_ast_hash,
    canonical_spasm_hash,
    iter_jsonl,
)
from training.verifier import verify_batch  # noqa: E402

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset({"math", "random", "re", "spacelang"})
STRIPPED_IMPORT_ROOTS: frozenset[str] = frozenset({"typing", "__future__"})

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


def normalize_for_spacelang(py_src: str) -> str | None:
    """Return normalized SpaceLang-compatible Python source, or None if unsupported."""
    text = (py_src or "").strip()
    if not text or len(text) > 8_000:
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


def _iter_hf_source(source_name: str, *, mode: str) -> Iterator[dict[str, str]]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    if source_name == "mbpp":
        # Strictly train split only (never validation/test).
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split="train", streaming=True)
        for row in ds:
            tests = "\n".join(row.get("test_list") or [])
            yield {
                "source": "mbpp",
                "prompt": str(row.get("prompt") or row.get("text") or "").strip(),
                "python": str(row.get("code") or ""),
                "test_harness": tests,
            }
    elif source_name == "kodcode":
        ds = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
        for row in ds:
            yield {
                "source": "kodcode",
                "prompt": str(row.get("question") or "").strip(),
                "python": str(row.get("solution") or ""),
                "test_harness": str(row.get("test") or ""),
            }
    elif source_name == "apps":
        ds = load_dataset("codeparrot/apps", split="train", streaming=True)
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
                yield {"source": "python_instructions", "prompt": prompt, "answer": out}
            else:
                yield {"source": "python_instructions", "prompt": prompt, "python": out, "test_harness": ""}
    else:
        raise ValueError(f"unsupported source preset: {source_name!r}")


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


def _load_existing_hashes(out_path: Path) -> set[str]:
    if not out_path.is_file():
        return set()
    seen: set[str] = set()
    for rec in iter_jsonl(out_path):
        h = rec.get("ast_hash") or rec.get("id")
        if h:
            seen.add(str(h))
    return seen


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
) -> dict[str, int]:
    seen_hashes = _load_existing_hashes(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()

    def _raw_stream() -> Iterator[dict[str, str]]:
        if dry_run:
            yield from _DRY_RUN_SPACELANG_SEEDS
            return
        if local_dir is not None:
            yield from _iter_local_dir(local_dir)
        for src in sources:
            yield from _iter_hf_source(src, mode="spacelang")

    scanned = 0
    normalized_ok = 0
    verified_ok = 0
    pending: list[tuple[dict[str, str], str, str]] = []

    def _flush_pending() -> None:
        nonlocal verified_ok
        if not pending:
            return
        verify_items = [
            {
                "op": "python",
                "py_src": norm_py,
                "test_harness": row.get("test_harness", ""),
                "include_spasm": True,
            }
            for row, norm_py, _ in pending
        ]
        results = verify_batch(verify_items, workers=workers)
        accepted: list[dict[str, Any]] = []
        for (row, norm_py, ast_h), res in zip(pending, results):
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
                    "test_harness": row.get("test_harness", ""),
                    "ast_hash": ast_h,
                    "spasm_hash": canonical_spasm_hash(spasm_text),
                }
            )
            verified_ok += 1
            if limit > 0 and verified_ok >= limit:
                break
        if accepted:
            append_jsonl(out_path, accepted)
        pending.clear()

    for row in _raw_stream():
        if limit > 0 and verified_ok >= limit:
            break
        scanned += 1
        norm_py = normalize_for_spacelang(row.get("python", ""))
        if norm_py is None:
            continue
        ast_h = canonical_ast_hash(norm_py)
        if ast_h in seen_hashes:
            continue
        seen_hashes.add(ast_h)
        normalized_ok += 1
        pending.append((row, norm_py, ast_h))
        if len(pending) >= batch_size:
            _flush_pending()

    _flush_pending()
    return {
        "scanned": scanned,
        "normalized_ok": normalized_ok,
        "verified_ok": verified_ok,
    }


def collect_general_replay(
    *,
    sources: Sequence[str],
    out_path: Path,
    limit: int,
    resume: bool,
    dry_run: bool,
) -> dict[str, int]:
    seen_ids = _load_existing_hashes(out_path) if resume else set()
    if not resume and out_path.exists():
        out_path.unlink()

    def _raw_stream() -> Iterator[dict[str, str]]:
        if dry_run:
            yield from _DRY_RUN_REPLAY_SEEDS
            return
        for src in sources:
            yield from _iter_hf_source(src, mode="replay")

    py_sys = "You are a helpful Python assistant. Reply with clean, working Python code."
    written = 0
    buf: list[dict[str, Any]] = []
    for row in _raw_stream():
        if limit > 0 and written >= limit:
            break
        prompt = row.get("prompt", "").strip()
        answer = row.get("answer") or row.get("python") or ""
        answer = answer.strip()
        if not prompt or not answer or len(prompt) + len(answer) > 12_000:
            continue
        rid = hashlib.sha256(f"{prompt}\n{answer}".encode("utf-8")).hexdigest()[:16]
        if rid in seen_ids:
            continue
        seen_ids.add(rid)
        if "```" not in answer:
            answer = f"```python\n{answer}\n```"
        buf.append(
            {
                "id": f"replay_{rid}",
                "bucket": "general_python_replay",
                "task_type": "general_python_replay",
                "source": row["source"],
                "messages": [
                    {"role": "system", "content": py_sys},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ],
                "ast_hash": canonical_ast_hash(answer),
            }
        )
        written += 1
        if len(buf) >= 256:
            append_jsonl(out_path, buf)
            buf.clear()
    if buf:
        append_jsonl(out_path, buf)
    return {"written": written}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream & verify open-source Python corpora for SpaceLang")
    parser.add_argument("--mode", choices=("spacelang", "replay"), default="spacelang")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["mbpp", "kodcode", "apps"],
        help="HF dataset presets (mbpp, kodcode, apps, python_instructions)",
    )
    parser.add_argument("--local-dir", type=Path, default=None, help="Optional local directory of .py files")
    parser.add_argument("--out", type=Path, default=Path("training/data/collected_python.jsonl"))
    parser.add_argument("--limit", type=int, default=20_000, help="Maximum verified samples to collect (0 = unlimited)")
    parser.add_argument("--workers", type=int, default=None, help="C++20 verifier worker processes")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--resume", action="store_true", help="Resume appending to --out skipping seen AST hashes")
    parser.add_argument("--dry-run", action="store_true", help="Run offline CPU smoke collection on built-in seeds")
    args = parser.parse_args(argv)

    if args.mode == "replay":
        stats = collect_general_replay(
            sources=args.sources if args.sources != ["mbpp", "kodcode", "apps"] else ["python_instructions"],
            out_path=args.out,
            limit=args.limit,
            resume=args.resume,
            dry_run=args.dry_run,
        )
    else:
        stats = collect_spacelang_corpus(
            sources=args.sources,
            local_dir=args.local_dir,
            out_path=args.out,
            limit=args.limit,
            workers=args.workers,
            batch_size=args.batch_size,
            resume=args.resume,
            dry_run=args.dry_run,
        )
    print(json.dumps({"mode": args.mode, "out": str(args.out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
