"""High-throughput process-isolated C++20 verifier for SpaceLang training & RL rewards.

Wraps the repository's hardened `spacelang.equivalence` (`SafeCppVM` with pure-Python
`SafeVM` fallback) and `spacelang.web_bridge.verify_py` inside bounded worker processes
so malformed, infinite-looping, or resource-abusive model generations can never wedge
dataset generation, evaluation, ReST^EM filtering, or online GRPO reward computation.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

# Ensure repo root is importable in both main and spawned worker processes.
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import extract_code_block, has_think_leak  # noqa: E402

DEFAULT_MAX_STEPS = 50_000
DEFAULT_MAX_SECONDS = 1.5
DEFAULT_HARD_TIMEOUT = 5.0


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
    raise ValueError(f"unknown verifier op: {op!r}")


def verify_batch(
    items: Sequence[dict[str, Any]],
    *,
    workers: int | None = None,
    hard_timeout: float = DEFAULT_HARD_TIMEOUT,
) -> list[dict[str, Any]]:
    """Verify a batch of tasks safely across isolated worker processes.

    Falls back to in-process execution when `workers == 1` or `len(items) <= 4`.
    Any task exceeding `hard_timeout` returns a structured timeout error without
    crashing the batch.
    """
    n = len(items)
    if n == 0:
        return []
    cpu_count = os.cpu_count() or 2
    max_workers = max(1, workers if workers is not None else min(cpu_count, 8))
    if max_workers == 1 or n <= 4:
        return [_worker_dispatch(item) for item in items]

    results: list[dict[str, Any] | None] = [None] * n
    # Process in bounded waves so a stuck worker only impacts a tiny slice.
    wave_size = max(max_workers * 8, 32)
    for start in range(0, n, wave_size):
        end = min(n, start + wave_size)
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [(idx, pool.submit(_worker_dispatch, items[idx])) for idx in range(start, end)]
            for idx, fut in futures:
                try:
                    results[idx] = fut.result(timeout=hard_timeout)
                except FutureTimeoutError:
                    fut.cancel()
                    results[idx] = {
                        "ok": False,
                        "error": "hard_timeout",
                        "detail": f"worker exceeded {hard_timeout:.1f}s",
                        "reward": 0.0,
                    }
                except Exception as exc:  # noqa: BLE001
                    results[idx] = {
                        "ok": False,
                        "error": "worker_error",
                        "detail": f"{type(exc).__name__}: {exc}",
                        "reward": 0.0,
                    }
    return [r if r is not None else {"ok": False, "error": "missing", "reward": 0.0} for r in results]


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

    batch_out = verify_batch(
        [
            {"op": "python", "py_src": f"print({i} * 2)\n", "expected_stdout": str(i * 2)}
            for i in range(6)
        ],
        workers=2,
    )
    assert all(r["ok"] for r in batch_out), batch_out

    print(
        json.dumps(
            {
                "smoke": "ok",
                "engine": eng,
                "mirror_verification": mirror_ok.verification,
                "loop_abort": inf_loop.error,
                "batch_passed": sum(1 for r in batch_out if r["ok"]),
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
