"""High-throughput process-isolated C++20 verifier for SpaceLang training & RL rewards.

Wraps the repository's hardened `spacelang.equivalence` (`SafeCppVM` with pure-Python
`SafeVM` fallback) and `spacelang.web_bridge.verify_py` inside bounded worker processes
so malformed, infinite-looping, or resource-abusive model generations can never wedge
dataset generation, evaluation, ReST^EM filtering, or online GRPO reward computation.
"""

from __future__ import annotations

import argparse
import ast
import atexit
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    TimeoutError as FutureTimeoutError,
    wait as futures_wait,
)
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence

# Ensure repo root is importable in both main and spawned worker processes.
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import extract_code_block, has_think_leak  # noqa: E402

DEFAULT_MAX_STEPS = 50_000
DEFAULT_MAX_SECONDS = 1.5
DEFAULT_HARD_TIMEOUT = 5.0
DEFAULT_MAX_TASKS_PER_CHILD = 512

_HAS_MAX_TASKS_PER_CHILD = (
    "max_tasks_per_child" in inspect.signature(ProcessPoolExecutor.__init__).parameters
)


@dataclass(frozen=True)
class VerifyResult:
    ok: bool
    kind: str
    engine: str = "auto"
    error: str | None = None
    detail: str | None = None
    spasm: str | None = None
    stdout: str | None = None
    verification: str | None = None
    first: dict[str, Any] | None = None
    counterexample: dict[str, Any] | None = None
    reward: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def active_vm_engine() -> str:
    """Return `'cpp'` if native C++20 `_spacelang_cpp` is available, else `'py'`."""
    from spacelang.equivalence import select_backend

    return select_backend("auto").name


def _make_sandbox_config(max_steps: int, max_seconds: float) -> Any:
    from spacelang.equivalence import SandboxConfig

    return SandboxConfig(
        max_steps=max_steps,
        max_seconds=max_seconds,
        max_output_chars=16_384,
        max_seq_len=50_000,
        max_int_bits=8_192,
    )


def _lower_assert_harness(harness_src: str) -> str:
    """Rewrite Python `assert cond` statements in test harnesses for SpaceLang `pyfront`."""
    try:
        tree = ast.parse(harness_src)
    except SyntaxError:
        return harness_src

    class _AssertRewriter(ast.NodeTransformer):
        def visit_Assert(self, node: ast.Assert) -> ast.AST:
            fail_stmt = ast.Assign(
                targets=[ast.Name(id="__sp_assert_fail__", ctx=ast.Store())],
                value=ast.BinOp(
                    left=ast.Constant(value=1),
                    op=ast.FloorDiv(),
                    right=ast.Constant(value=0),
                ),
            )
            return ast.If(
                test=ast.UnaryOp(op=ast.Not(), operand=node.test),
                body=[fail_stmt],
                orelse=[],
            )

    rewritten = _AssertRewriter().visit(tree)
    ast.fix_missing_locations(rewritten)
    return ast.unparse(rewritten)


def verify_python_program(
    py_src: str,
    *,
    test_harness: str = "",
    expected_stdout: str | None = None,
    engine: str = "auto",
    max_steps: int = DEFAULT_MAX_STEPS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    include_spasm: bool = True,
) -> VerifyResult:
    """Compile Python in SpaceLang's subset and execute safely in `SafeCppVM`."""
    from spacelang.disasm import disassemble
    from spacelang.equivalence import select_backend
    from spacelang.pyfront import compile_py

    lowered_harness = _lower_assert_harness(test_harness) if test_harness.strip() else ""
    full_src = f"{py_src.rstrip()}\n\n{lowered_harness.lstrip()}" if lowered_harness else py_src
    try:
        program = compile_py(py_src)
        spasm_text = disassemble(program) if include_spasm else None
    except Exception as exc:  # noqa: BLE001
        return VerifyResult(
            ok=False,
            kind="python",
            engine=engine,
            error="compile_error",
            detail=f"{type(exc).__name__}: {exc}",
            reward=0.0,
        )

    try:
        run_program = compile_py(full_src) if test_harness.strip() else program
    except Exception as exc:  # noqa: BLE001
        return VerifyResult(
            ok=False,
            kind="python",
            engine=engine,
            error="harness_compile_error",
            detail=f"{type(exc).__name__}: {exc}",
            spasm=spasm_text,
            reward=0.1,
        )

    backend = select_backend(engine)
    cfg = _make_sandbox_config(max_steps, max_seconds)
    out = backend.run_toplevel(run_program, config=cfg)
    if not out.ok:
        return VerifyResult(
            ok=False,
            kind="python",
            engine=backend.name,
            error=out.abort_code or out.error_type or "runtime_error",
            detail=out.error_msg,
            spasm=spasm_text,
            stdout=out.stdout,
            reward=0.25,
        )

    if expected_stdout is not None and out.stdout.strip() != expected_stdout.strip():
        return VerifyResult(
            ok=False,
            kind="python",
            engine=backend.name,
            error="stdout_mismatch",
            detail=f"expected {expected_stdout!r}, got {out.stdout!r}",
            spasm=spasm_text,
            stdout=out.stdout,
            reward=0.35,
        )

    return VerifyResult(
        ok=True,
        kind="python",
        engine=backend.name,
        spasm=spasm_text,
        stdout=out.stdout,
        verification="passed",
        reward=1.0,
    )


def verify_spasm_listing(
    spasm_src: str,
    *,
    expected_stdout: str | None = None,
    engine: str = "auto",
    max_steps: int = DEFAULT_MAX_STEPS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> VerifyResult:
    """Assemble `.spasm`, encode `.sp`, and execute safely in `SafeCppVM`."""
    from spacelang.asm import assemble
    from spacelang.encoder import encode
    from spacelang.equivalence import select_backend

    try:
        program = assemble(spasm_src)
        _ = encode(program)
    except Exception as exc:  # noqa: BLE001
        return VerifyResult(
            ok=False,
            kind="spasm",
            engine=engine,
            error="assembly_error",
            detail=f"{type(exc).__name__}: {exc}",
            reward=0.0,
        )

    backend = select_backend(engine)
    cfg = _make_sandbox_config(max_steps, max_seconds)
    out = backend.run_toplevel(program, config=cfg)
    if not out.ok:
        return VerifyResult(
            ok=False,
            kind="spasm",
            engine=backend.name,
            error=out.abort_code or out.error_type or "runtime_error",
            detail=out.error_msg,
            stdout=out.stdout,
            reward=0.25,
        )

    if expected_stdout is not None and out.stdout.strip() != expected_stdout.strip():
        return VerifyResult(
            ok=False,
            kind="spasm",
            engine=backend.name,
            error="stdout_mismatch",
            detail=f"expected {expected_stdout!r}, got {out.stdout!r}",
            stdout=out.stdout,
            reward=0.35,
        )

    return VerifyResult(
        ok=True,
        kind="spasm",
        engine=backend.name,
        stdout=out.stdout,
        verification="passed",
        reward=1.0,
    )


def verify_mirror_equivalence(
    candidate_py: str,
    target_spasm: str,
    *,
    mode: str = "behavioral",
    engine: str = "auto",
    max_steps: int = DEFAULT_MAX_STEPS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> VerifyResult:
    """Verify Python mirror equivalence against target `.spasm` via `web_bridge.verify_py`."""
    from spacelang.opt_sp.llm_proxy import _unwrap_fences
    from spacelang.web_bridge import verify_py

    unwrapped = _unwrap_fences(candidate_py)
    had_fence = unwrapped != candidate_py
    report = verify_py(
        unwrapped,
        target_spasm,
        mode=mode,
        engine=engine,
        max_steps=max_steps,
        max_seconds=max_seconds,
    )
    if report.get("ok"):
        verification = str(report.get("verification") or "exact")
        # Small preference for raw fence-free output (matching OPT_SP mirror contract).
        reward = 1.0 if not had_fence else 0.9
        return VerifyResult(
            ok=True,
            kind="mirror",
            engine=active_vm_engine() if engine == "auto" else engine,
            verification=verification,
            reward=reward,
        )

    err = str(report.get("error") or "not_equivalent")
    reward = 0.0 if err in ("python_unparsable", "assembly_unparsable") else 0.25
    return VerifyResult(
        ok=False,
        kind="mirror",
        engine=active_vm_engine() if engine == "auto" else engine,
        error=err,
        detail=report.get("detail"),
        first=report.get("first"),
        counterexample=report.get("counterexample"),
        reward=reward,
    )


def verify_cpython_canary(
    candidate_py: str,
    test_harness: str,
    *,
    timeout: float = 4.0,
) -> VerifyResult:
    """Verify a general-Python anti-regression canary task in an isolated CPython subprocess."""
    code = extract_code_block(candidate_py, prefer_langs=("python", "py", ""))
    script = f"{code.rstrip()}\n\n{test_harness.lstrip()}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return VerifyResult(
            ok=False,
            kind="canary",
            engine="cpython",
            error="timeout",
            detail=f"canary timed out after {timeout:.1f}s",
            reward=0.0,
        )
    if proc.returncode == 0:
        return VerifyResult(
            ok=True,
            kind="canary",
            engine="cpython",
            stdout=proc.stdout,
            verification="passed",
            reward=1.0,
        )
    detail = (proc.stderr or proc.stdout or "").strip().splitlines()
    last_line = detail[-1] if detail else f"exit code {proc.returncode}"
    return VerifyResult(
        ok=False,
        kind="canary",
        engine="cpython",
        error="test_failed",
        detail=last_line,
        stdout=proc.stdout,
        reward=0.0,
    )


_QA_FENCE_RE = re.compile(r"```[^\n]*\r?\n.*?\r?\n?```", re.DOTALL)
_QA_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def _looks_like_raw_python_code(text: str) -> bool:
    """Return True if an unfenced reply parses cleanly as executable Python statements."""
    raw = (text or "").strip()
    if not raw or "```" in raw:
        return False
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        return False
    if not tree.body:
        return False
    code_stmt_types = (
        ast.Assign,
        ast.AugAssign,
        ast.AnnAssign,
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Import,
        ast.ImportFrom,
        ast.For,
        ast.While,
        ast.If,
        ast.Return,
        ast.With,
        ast.Try,
    )
    for stmt in tree.body:
        if isinstance(stmt, code_stmt_types):
            return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            return True
    return False


def verify_spacelang_qa(
    completion: str,
    *,
    required_any_groups: Sequence[Sequence[str]],
    forbidden_substrings: Sequence[str] = (),
    reject_code_only: bool = True,
) -> VerifyResult:
    """Verify a natural-language SpaceLang Q&A canary completion in pure Python.

    Rejects empty replies, bare code-only dumps (e.g. reflexively echoing the active
    Studio pane), and forbidden hallucinations, while checking that every required
    keyword group appears in a prose answer.
    """
    raw = (completion or "").strip()
    if not raw:
        return VerifyResult(
            ok=False,
            kind="qa",
            engine="rule",
            error="empty_response",
            detail="completion is empty",
            reward=0.0,
        )

    if reject_code_only:
        if _looks_like_raw_python_code(raw):
            return VerifyResult(
                ok=False,
                kind="qa",
                engine="rule",
                error="code_only_response",
                detail="completion is raw Python code instead of natural-language prose",
                reward=0.0,
            )
        prose_only = _QA_FENCE_RE.sub(" ", raw).strip()
        prose_alpha = sum(1 for ch in prose_only if ch.isalpha())
        prose_words = len(_QA_WORD_RE.findall(prose_only))
        if prose_alpha < 20 or prose_words < 4:
            return VerifyResult(
                ok=False,
                kind="qa",
                engine="rule",
                error="code_only_response",
                detail="completion lacks sufficient natural-language prose outside code fences",
                reward=0.0,
            )

    low = raw.lower()
    for forb in forbidden_substrings:
        needle = str(forb or "").strip().lower()
        if needle and needle in low:
            return VerifyResult(
                ok=False,
                kind="qa",
                engine="rule",
                error="forbidden_content",
                detail=f"completion contained forbidden substring {forb!r}",
                reward=0.0,
            )

    groups = [tuple(str(kw).lower() for kw in grp if str(kw).strip()) for grp in required_any_groups]
    groups = [g for g in groups if g]
    if not groups:
        return VerifyResult(
            ok=True,
            kind="qa",
            engine="rule",
            verification="passed",
            reward=1.0,
        )

    matched = 0
    missing: list[str] = []
    for grp in groups:
        if any(kw in low for kw in grp):
            matched += 1
        else:
            missing.append("/".join(grp[:3]))

    if matched < len(groups):
        partial = round(0.5 * (matched / len(groups)), 4)
        return VerifyResult(
            ok=False,
            kind="qa",
            engine="rule",
            error="missing_facts",
            detail=f"missed {len(missing)}/{len(groups)} required fact group(s): {', '.join(missing[:4])}",
            reward=partial,
        )

    return VerifyResult(
        ok=True,
        kind="qa",
        engine="rule",
        verification="passed",
        reward=1.0,
    )


def score_completion_reward(
    completion: str,
    task: Mapping[str, Any],
    *,
    engine: str = "auto",
    max_steps: int = DEFAULT_MAX_STEPS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
) -> dict[str, Any]:
    """Deterministic multi-component reward for GRPO / ReST^EM / eval_gate."""
    think_leaked = has_think_leak(completion)
    task_type = str(task.get("task_type") or task.get("slice") or "mirror_sync")
    raw_stripped = (completion or "").strip()

    if task_type in ("mirror_diff", "decompile", "mirror_sync", "error_repair"):
        target_spasm = str(task.get("target_spasm") or "")
        if target_spasm:
            res = verify_mirror_equivalence(
                completion,
                target_spasm,
                mode=str(task.get("verify_mode") or "behavioral"),
                engine=engine,
                max_steps=max_steps,
                max_seconds=max_seconds,
            )
            fence_violation = "```" in raw_stripped
            format_bonus = 0.15 if (not fence_violation and not think_leaked) else 0.0
            think_penalty = -0.5 if think_leaked else 0.0
            total = max(0.0, res.reward + format_bonus + think_penalty) if res.ok else max(0.0, res.reward + think_penalty)
            return {
                "ok": res.ok and not think_leaked,
                "reward": round(total, 4),
                "think_leak": think_leaked,
                "fence_violation": fence_violation,
                "result": res.to_dict(),
            }
        # Error-repair task without target_spasm (compile + test_harness check).
        code = extract_code_block(completion, prefer_langs=("python", "py", ""))
        res = verify_python_program(
            code,
            test_harness=str(task.get("test_harness") or ""),
            expected_stdout=task.get("expected_stdout"),
            engine=engine,
            max_steps=max_steps,
            max_seconds=max_seconds,
            include_spasm=False,
        )
        think_penalty = -0.5 if think_leaked else 0.0
        return {
            "ok": res.ok and not think_leaked,
            "reward": round(max(0.0, res.reward + think_penalty), 4),
            "think_leak": think_leaked,
            "fence_violation": False,
            "result": res.to_dict(),
        }

    if task_type in ("spasm_gen", "spasm_chat"):
        spasm_code = extract_code_block(completion, prefer_langs=("spasm", "asm", ""))
        guessed_sp = "```sp\n" in raw_stripped or "```sp\r\n" in raw_stripped
        res = verify_spasm_listing(
            spasm_code,
            expected_stdout=task.get("expected_stdout"),
            engine=engine,
            max_steps=max_steps,
            max_seconds=max_seconds,
        )
        penalty = (-0.5 if think_leaked else 0.0) + (-0.3 if guessed_sp else 0.0)
        return {
            "ok": res.ok and not think_leaked and not guessed_sp,
            "reward": round(max(0.0, res.reward + penalty), 4),
            "think_leak": think_leaked,
            "fence_violation": guessed_sp,
            "result": res.to_dict(),
        }

    if task_type == "general_python_canary":
        res = verify_cpython_canary(
            completion,
            str(task.get("test_harness") or ""),
        )
        think_penalty = -0.5 if think_leaked else 0.0
        return {
            "ok": res.ok and not think_leaked,
            "reward": round(max(0.0, res.reward + think_penalty), 4),
            "think_leak": think_leaked,
            "fence_violation": False,
            "result": res.to_dict(),
        }

    if task_type in ("spacelang_qa", "spacelang_qa_canary"):
        res = verify_spacelang_qa(
            completion,
            required_any_groups=task.get("required_any_groups") or (),
            forbidden_substrings=task.get("forbidden_substrings") or (),
            reject_code_only=bool(task.get("reject_code_only", True)),
        )
        think_penalty = -0.5 if think_leaked else 0.0
        return {
            "ok": res.ok and not think_leaked,
            "reward": round(max(0.0, res.reward + think_penalty), 4),
            "think_leak": think_leaked,
            "fence_violation": False,
            "result": res.to_dict(),
        }

    # Default: SpaceLang-subset Python generation (`spacelang_codegen`).
    code = extract_code_block(completion, prefer_langs=("python", "py", ""))
    res = verify_python_program(
        code,
        test_harness=str(task.get("test_harness") or ""),
        expected_stdout=task.get("expected_stdout"),
        engine=engine,
        max_steps=max_steps,
        max_seconds=max_seconds,
        include_spasm=False,
    )
    think_penalty = -0.5 if think_leaked else 0.0
    return {
        "ok": res.ok and not think_leaked,
        "reward": round(max(0.0, res.reward + think_penalty), 4),
        "think_leak": think_leaked,
        "fence_violation": False,
        "result": res.to_dict(),
    }


def _worker_dispatch(item: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker entry point for `ProcessPoolExecutor`."""
    op = item["op"]
    if op == "python":
        return verify_python_program(
            item["py_src"],
            test_harness=item.get("test_harness", ""),
            expected_stdout=item.get("expected_stdout"),
            engine=item.get("engine", "auto"),
            max_steps=int(item.get("max_steps", DEFAULT_MAX_STEPS)),
            max_seconds=float(item.get("max_seconds", DEFAULT_MAX_SECONDS)),
            include_spasm=bool(item.get("include_spasm", True)),
        ).to_dict()
    if op == "spasm":
        return verify_spasm_listing(
            item["spasm_src"],
            expected_stdout=item.get("expected_stdout"),
            engine=item.get("engine", "auto"),
            max_steps=int(item.get("max_steps", DEFAULT_MAX_STEPS)),
            max_seconds=float(item.get("max_seconds", DEFAULT_MAX_SECONDS)),
        ).to_dict()
    if op == "mirror":
        return verify_mirror_equivalence(
            item["candidate_py"],
            item["target_spasm"],
            mode=item.get("mode", "behavioral"),
            engine=item.get("engine", "auto"),
            max_steps=int(item.get("max_steps", DEFAULT_MAX_STEPS)),
            max_seconds=float(item.get("max_seconds", DEFAULT_MAX_SECONDS)),
        ).to_dict()
    if op == "reward":
        return score_completion_reward(
            item["completion"],
            item["task"],
            engine=item.get("engine", "auto"),
            max_steps=int(item.get("max_steps", DEFAULT_MAX_STEPS)),
            max_seconds=float(item.get("max_seconds", DEFAULT_MAX_SECONDS)),
        )
    if op == "_sleep":
        # Internal test op for verifying hard-timeout kill & pool recovery in `--smoke`.
        time.sleep(float(item.get("seconds", 1.0)))
        return {"ok": True, "kind": "_sleep", "reward": 1.0}
    raise ValueError(f"unknown verifier op: {op!r}")


def _terminate_executor(executor: ProcessPoolExecutor) -> None:
    """Force-terminate worker processes cleanly so hung tasks never block shutdown or leak zombies."""
    procs_map = getattr(executor, "_processes", None)
    procs = list(procs_map.values()) if isinstance(procs_map, dict) else []
    for proc in procs:
        try:
            if proc.is_alive():
                proc.terminate()
        except Exception:  # noqa: BLE001
            pass
    deadline = time.monotonic() + 0.5
    for proc in procs:
        try:
            rem = max(0.0, deadline - time.monotonic())
            proc.join(timeout=rem)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=0.5)
        except Exception:  # noqa: BLE001
            pass
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except Exception:  # noqa: BLE001
        pass


class BatchVerifierPool:
    """Persistent process pool for high-throughput isolated verification.

    Reuses spawned worker processes across `verify_batch` calls with periodic child
    recycling (`max_tasks_per_child=512`), active PID termination on hard timeout or
    broken workers, and clean `atexit` / context-manager teardown.
    """

    def __init__(
        self,
        *,
        max_workers: int,
        max_tasks_per_child: int = DEFAULT_MAX_TASKS_PER_CHILD,
    ) -> None:
        self.max_workers = max(1, int(max_workers))
        self.max_tasks_per_child = max(1, int(max_tasks_per_child))
        self._lock = threading.Lock()
        self._executor: ProcessPoolExecutor | None = None
        self._tasks_since_spawn = 0
        self.spawn_count = 0
        self.recycle_count = 0

    def _create_executor(self) -> ProcessPoolExecutor:
        ctx = multiprocessing.get_context("spawn")
        kwargs: dict[str, Any] = {
            "max_workers": self.max_workers,
            "mp_context": ctx,
        }
        if _HAS_MAX_TASKS_PER_CHILD:
            kwargs["max_tasks_per_child"] = self.max_tasks_per_child
        self._tasks_since_spawn = 0
        self.spawn_count += 1
        return ProcessPoolExecutor(**kwargs)

    def _ensure_executor(self) -> ProcessPoolExecutor:
        # On Python 3.10 (no native max_tasks_per_child), recycle cleanly between batches.
        if (
            self._executor is not None
            and not _HAS_MAX_TASKS_PER_CHILD
            and self._tasks_since_spawn >= self.max_tasks_per_child * self.max_workers
        ):
            self._close_executor(force=False)
            self.recycle_count += 1
        if self._executor is None:
            self._executor = self._create_executor()
        return self._executor

    def _close_executor(self, *, force: bool) -> None:
        ex = self._executor
        self._executor = None
        self._tasks_since_spawn = 0
        if ex is None:
            return
        if force:
            _terminate_executor(ex)
        else:
            try:
                ex.shutdown(wait=True, cancel_futures=True)
            except Exception:  # noqa: BLE001
                _terminate_executor(ex)

    def close(self, *, force: bool = False) -> None:
        with self._lock:
            self._close_executor(force=force)

    def __enter__(self) -> BatchVerifierPool:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(force=False)

    def run(
        self,
        items: Sequence[dict[str, Any]],
        *,
        hard_timeout: float = DEFAULT_HARD_TIMEOUT,
    ) -> list[dict[str, Any]]:
        n = len(items)
        if n == 0:
            return []
        if self.max_workers == 1:
            return [_worker_dispatch(item) for item in items]

        timeout_s = max(0.1, float(hard_timeout))
        results: list[dict[str, Any] | None] = [None] * n
        attempts = [0] * n
        queue: deque[int] = deque(range(n))

        with self._lock:
            in_flight: dict[Future[dict[str, Any]], tuple[int, float]] = {}
            poll_interval = min(0.25, max(0.05, timeout_s / 5.0))

            while queue or in_flight:
                executor = self._ensure_executor()

                # Keep at most `max_workers` tasks in flight so every active future maps 1:1
                # to a worker and a hung task never falsely blames queued healthy tasks.
                while queue and len(in_flight) < self.max_workers:
                    idx = queue.popleft()
                    try:
                        fut = executor.submit(_worker_dispatch, items[idx])
                        in_flight[fut] = (idx, time.monotonic())
                        self._tasks_since_spawn += 1
                    except BrokenProcessPool:
                        self._close_executor(force=True)
                        self.recycle_count += 1
                        queue.appendleft(idx)
                        executor = self._ensure_executor()

                if not in_flight:
                    continue

                done, _ = futures_wait(
                    list(in_flight.keys()),
                    timeout=poll_interval,
                    return_when=FIRST_COMPLETED,
                )

                pool_broken = False
                for fut in done:
                    idx, _ = in_flight.pop(fut)
                    try:
                        results[idx] = fut.result()
                    except BrokenProcessPool as exc:
                        pool_broken = True
                        if attempts[idx] == 0:
                            attempts[idx] += 1
                            queue.appendleft(idx)
                        else:
                            results[idx] = {
                                "ok": False,
                                "error": "worker_crashed",
                                "detail": f"{type(exc).__name__}: {exc}",
                                "reward": 0.0,
                            }
                    except Exception as exc:  # noqa: BLE001
                        results[idx] = {
                            "ok": False,
                            "error": "worker_error",
                            "detail": f"{type(exc).__name__}: {exc}",
                            "reward": 0.0,
                        }

                if pool_broken:
                    # Re-queue surviving in-flight tasks on a fresh pool (up to 1 retry).
                    for rem_fut, (rem_idx, _) in list(in_flight.items()):
                        if attempts[rem_idx] == 0:
                            attempts[rem_idx] += 1
                            queue.appendleft(rem_idx)
                        else:
                            results[rem_idx] = {
                                "ok": False,
                                "error": "worker_crashed",
                                "detail": "worker pool terminated while running task",
                                "reward": 0.0,
                            }
                    in_flight.clear()
                    self._close_executor(force=True)
                    self.recycle_count += 1
                    continue

                # Check for any task that exceeded `hard_timeout`.
                now = time.monotonic()
                expired = [
                    (fut, idx)
                    for fut, (idx, started_at) in in_flight.items()
                    if (now - started_at) >= timeout_s
                ]
                if expired:
                    expired_futs = {fut for fut, _ in expired}
                    for fut, idx in expired:
                        in_flight.pop(fut, None)
                        results[idx] = {
                            "ok": False,
                            "error": "hard_timeout",
                            "detail": f"worker exceeded {timeout_s:.1f}s",
                            "reward": 0.0,
                        }
                    # Re-queue innocent concurrent tasks that were interrupted by pool kill.
                    for rem_fut, (rem_idx, _) in list(in_flight.items()):
                        if rem_fut in expired_futs:
                            continue
                        if rem_fut.done():
                            try:
                                results[rem_idx] = rem_fut.result()
                                continue
                            except Exception:  # noqa: BLE001
                                pass
                        if attempts[rem_idx] == 0:
                            attempts[rem_idx] += 1
                            queue.appendleft(rem_idx)
                        else:
                            results[rem_idx] = {
                                "ok": False,
                                "error": "hard_timeout",
                                "detail": f"worker exceeded {timeout_s:.1f}s",
                                "reward": 0.0,
                            }
                    in_flight.clear()
                    self._close_executor(force=True)
                    self.recycle_count += 1

        return [r if r is not None else {"ok": False, "error": "missing", "reward": 0.0} for r in results]


_POOL_CACHE_LOCK = threading.Lock()
_POOL_CACHE: dict[tuple[int, int], BatchVerifierPool] = {}


def get_shared_verifier_pool(
    *,
    workers: int | None = None,
    max_tasks_per_child: int = DEFAULT_MAX_TASKS_PER_CHILD,
) -> BatchVerifierPool:
    """Return a cached persistent `BatchVerifierPool` cleaned up automatically at process exit."""
    cpu_count = os.cpu_count() or 2
    max_workers = max(1, workers if workers is not None else min(cpu_count, 8))
    key = (max_workers, max(1, int(max_tasks_per_child)))
    with _POOL_CACHE_LOCK:
        pool = _POOL_CACHE.get(key)
        if pool is None:
            pool = BatchVerifierPool(max_workers=key[0], max_tasks_per_child=key[1])
            _POOL_CACHE[key] = pool
        return pool


def shutdown_verifier_pools(*, force: bool = False) -> None:
    """Shut down all cached persistent verifier pools cleanly."""
    with _POOL_CACHE_LOCK:
        pools = list(_POOL_CACHE.values())
        _POOL_CACHE.clear()
    for pool in pools:
        pool.close(force=force)


atexit.register(shutdown_verifier_pools)


def verify_batch(
    items: Sequence[dict[str, Any]],
    *,
    workers: int | None = None,
    hard_timeout: float = DEFAULT_HARD_TIMEOUT,
    max_tasks_per_child: int = DEFAULT_MAX_TASKS_PER_CHILD,
    pool: BatchVerifierPool | None = None,
) -> list[dict[str, Any]]:
    """Verify a batch of tasks safely across persistent isolated worker processes.

    Falls back to in-process execution when `workers == 1` or `len(items) <= 4`
    (unless an explicit `pool` is supplied). Reuses a persistent worker pool across
    calls with `max_tasks_per_child` recycling and kills/recovers hung workers cleanly.
    """
    n = len(items)
    if n == 0:
        return []
    if pool is not None:
        return pool.run(items, hard_timeout=hard_timeout)

    cpu_count = os.cpu_count() or 2
    max_workers = max(1, workers if workers is not None else min(cpu_count, 8))
    if max_workers == 1 or n <= 4:
        return [_worker_dispatch(item) for item in items]

    shared = get_shared_verifier_pool(
        workers=max_workers,
        max_tasks_per_child=max_tasks_per_child,
    )
    return shared.run(items, hard_timeout=hard_timeout)


def _run_smoke() -> int:
    eng = active_vm_engine()
    ok_py = verify_python_program("def sq(x):\n    return x * x\nprint(sq(7))\n", expected_stdout="49")
    assert ok_py.ok and ok_py.spasm, ok_py

    mirror_ok = verify_mirror_equivalence("def sq(n):\n    return n ** 2\nprint(sq(7))\n", ok_py.spasm)
    assert mirror_ok.ok and mirror_ok.reward >= 0.9, mirror_ok

    inf_loop = verify_python_program("while True:\n    pass\n", max_steps=500)
    assert not inf_loop.ok and inf_loop.error in ("step_limit", "timeout"), inf_loop

    impure = verify_python_program("import os\nos.system('echo hi')\n")
    assert not impure.ok, impure

    spasm_ok = verify_spasm_listing("PUSH_INT 6\nPUSH_INT 7\nOP 3\nCALL_BUILTIN 0 1\nHALT\n", expected_stdout="42")
    assert spasm_ok.ok, spasm_ok

    canary_ok = verify_cpython_canary(
        "class Box:\n    def __init__(self, v):\n        self.v = v\n",
        "assert Box(9).v == 9",
    )
    assert canary_ok.ok, canary_ok

    # Verify persistent pool reuse across batches + active kill & recovery on hard_timeout.
    with BatchVerifierPool(max_workers=2, max_tasks_per_child=DEFAULT_MAX_TASKS_PER_CHILD) as pool:
        batch_items = [
            {"op": "python", "py_src": f"print({i} * 2)\n", "expected_stdout": str(i * 2)}
            for i in range(6)
        ]
        batch_out = verify_batch(batch_items, pool=pool)
        assert all(r["ok"] for r in batch_out), batch_out
        batch_out2 = verify_batch(batch_items, pool=pool)
        assert all(r["ok"] for r in batch_out2), batch_out2
        assert pool.spawn_count == 1, f"expected pool reuse (spawn_count=1), got {pool.spawn_count}"

        # Trigger a real hard timeout on one item alongside healthy items and verify recovery.
        timeout_batch = [
            {"op": "python", "py_src": "print(10)\n", "expected_stdout": "10"},
            {"op": "_sleep", "seconds": 5.0},
            {"op": "python", "py_src": "print(20)\n", "expected_stdout": "20"},
            {"op": "python", "py_src": "print(30)\n", "expected_stdout": "30"},
            {"op": "python", "py_src": "print(40)\n", "expected_stdout": "40"},
        ]
        rec_out = verify_batch(timeout_batch, hard_timeout=0.4, pool=pool)
        assert rec_out[1]["error"] == "hard_timeout", rec_out
        assert all(rec_out[i]["ok"] for i in (0, 2, 3, 4)), rec_out
        assert pool.recycle_count >= 1
        # Confirm recovered pool still serves subsequent batches cleanly.
        after_out = verify_batch(batch_items, pool=pool)
        assert all(r["ok"] for r in after_out), after_out

    print(
        json.dumps(
            {
                "smoke": "ok",
                "engine": eng,
                "mirror_verification": mirror_ok.verification,
                "loop_abort": inf_loop.error,
                "batch_passed": sum(1 for r in batch_out if r["ok"]),
                "pool_reused": True,
                "timeout_recovery": "ok",
                "max_tasks_per_child": DEFAULT_MAX_TASKS_PER_CHILD,
            }
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceLang C++20 batch verifier")
    parser.add_argument("--smoke", action="store_true", help="Run built-in verifier smoke tests")
    args = parser.parse_args(argv)
    if args.smoke:
        return _run_smoke()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
