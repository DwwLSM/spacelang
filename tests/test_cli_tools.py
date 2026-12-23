"""Tests for Phase 1 headless AI-ready CLI commands (verify, trace, opt-report, convert)."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys

import pytest

from spacelang.cli_tools import EXIT_FAIL, EXIT_LIMIT, EXIT_OK, EXIT_PARSE, EXIT_USAGE
from spacelang.main import main
from spacelang.pyfront import compile_py
from spacelang.vm_trace import SafeTracedVM

ROOT = Path(__file__).resolve().parents[1]


def _run_cli_json(argv: list[str], *, stdin_text: str | None = None) -> tuple[int, dict]:
    out = StringIO()
    if stdin_text is not None:
        original_stdin = sys.stdin
        sys.stdin = StringIO(stdin_text)
    try:
        with redirect_stdout(out):
            rc = main(argv)
    finally:
        if stdin_text is not None:
            sys.stdin = original_stdin
    return rc, json.loads(out.getvalue())


def test_traced_vm_max_steps_truncates_infinite_loop() -> None:
    import spacelang.vm_trace as vm_trace_mod

    assert vm_trace_mod.__all__ == ["SafeTracedVM"]
    assert not hasattr(vm_trace_mod, "TracedVM")

    prog = compile_py("x = 0\nwhile True:\n    x += 1\n")
    vm = SafeTracedVM(prog, max_steps=15, include_heap=False)
    vm.run()
    assert vm.truncated is True
    assert len(vm.get_trace()) == 15
    assert all(step["heap"] == {} for step in vm.get_trace())


def test_cli_verify_exact_behavioral_mismatch_and_exit_codes(tmp_path: Path) -> None:
    target_py = tmp_path / "target.py"
    exact_py = tmp_path / "exact.py"
    refactor_py = tmp_path / "refactor.py"
    wrong_py = tmp_path / "wrong.py"
    bad_py = tmp_path / "bad.py"
    loop_py = tmp_path / "loop.py"

    target_py.write_text("def double(n):\n    return n + n\nprint(double(7))\n", encoding="utf-8")
    exact_py.write_text("def double(n):\n    return n + n\nprint(double(7))\n", encoding="utf-8")
    refactor_py.write_text("def double(x):\n    return x * 2\nprint(double(7))\n", encoding="utf-8")
    wrong_py.write_text("def double(x):\n    return x * 3\nprint(double(7))\n", encoding="utf-8")
    bad_py.write_text("def broken(:\n    pass\n", encoding="utf-8")
    loop_py.write_text("while True:\n    pass\n", encoding="utf-8")

    # Exact match -> exit 0.
    rc, data = _run_cli_json(["verify", str(exact_py), str(target_py), "--mode", "exact", "--json"])
    assert rc == EXIT_OK
    assert data["schema_version"] == 1
    assert data["ok"] is True
    assert data["verification"] == "exact"

    # Refactor fails exact -> exit 1, passes behavioral -> exit 0.
    rc, data = _run_cli_json(["verify", str(refactor_py), str(target_py), "--mode", "exact", "--json"])
    assert rc == EXIT_FAIL
    assert data["ok"] is False
    assert data["error"] == "not_equivalent"
    assert data["first"] is not None

    rc, data = _run_cli_json(["verify", str(refactor_py), str(target_py), "--mode", "behavioral", "--json"])
    assert rc == EXIT_OK
    assert data["ok"] is True
    assert data["verification"] == "behavioral"
    assert data["behavioral"]["cases_passed"] >= 1

    # Wrong behavior -> exit 1 with counterexample.
    rc, data = _run_cli_json(["verify", str(wrong_py), str(target_py), "--json"])
    assert rc == EXIT_FAIL
    assert data["ok"] is False
    assert data["error"] == "not_equivalent"
    assert data["counterexample"] is not None

    # Syntax error -> exit 3.
    rc, data = _run_cli_json(["verify", str(bad_py), str(target_py), "--json"])
    assert rc == EXIT_PARSE
    assert data["error"] == "candidate_unparsable"

    # One side infinite loop vs terminating target -> genuine divergence (exit 1).
    rc, data = _run_cli_json(
        ["verify", str(loop_py), str(target_py), "--max-steps", "200", "--json"]
    )
    assert rc == EXIT_FAIL
    assert data["error"] == "not_equivalent"

    # Both sides hit step limit -> unverifiable (exit 4).
    loop2_py = tmp_path / "loop2.py"
    loop2_py.write_text("x = 0\nwhile True:\n    x = x + 1\n", encoding="utf-8")
    rc, data = _run_cli_json(
        ["verify", str(loop_py), str(loop2_py), "--max-steps", "200", "--json"]
    )
    assert rc == EXIT_LIMIT
    assert data["error"] == "not_verifiable_timeout"

    # Impure program (import os) -> unverifiable (exit 4).
    impure_py = tmp_path / "impure.py"
    impure_py.write_text("import os\nprint(1)\n", encoding="utf-8")
    rc, data = _run_cli_json(["verify", str(impure_py), str(target_py), "--json"])
    assert rc == EXIT_LIMIT
    assert data["error"] == "not_verifiable_impure"

    # Missing file -> exit 2.
    rc, data = _run_cli_json(["verify", str(tmp_path / "missing.py"), str(target_py), "--json"])
    assert rc == EXIT_USAGE
    assert data["error"] == "bad_config"

    # Cross-format stdin ('-') verification against compiled .sp file.
    target_sp = tmp_path / "target.sp"
    assert main(["compile-py", str(target_py), str(target_sp)]) == 0
    rc, data = _run_cli_json(
        ["verify", "-", str(target_sp), "--cand-format", "py", "--json"],
        stdin_text="def double(x):\n    return 2 * x\nprint(double(7))\n",
    )
    assert rc == EXIT_OK
    assert data["ok"] is True


def test_cli_trace_compact_tail_slice_stdin_and_limit(tmp_path: Path) -> None:
    prog = tmp_path / "greet.py"
    prog.write_text("name = input()\nitems = [1, 2]\nprint('hi', name, len(items))\n", encoding="utf-8")
    stdin_file = tmp_path / "in.txt"
    stdin_file.write_text("Ada\n", encoding="utf-8")

    rc, data = _run_cli_json(
        ["trace", str(prog), "--stdin", str(stdin_file), "--compact", "--tail", "3", "--json"]
    )
    assert rc == EXIT_OK
    assert data["schema_version"] == 1
    assert data["ok"] is True
    assert data["truncated"] is False
    assert data["output"] == "hi Ada 2\n"
    assert data["shown_steps"] == 3
    assert data["total_steps"] >= 3
    assert all("heap" not in step for step in data["trace"])

    # --slice START:END
    rc, sliced = _run_cli_json(
        ["trace", str(prog), "--stdin", str(stdin_file), "--slice", "0:2", "--json"]
    )
    assert rc == EXIT_OK
    assert sliced["shown_steps"] == 2
    assert [s["step"] for s in sliced["trace"]] == [0, 1]

    # Infinite loop hits --max-steps -> exit 4 with truncated=True.
    inf = tmp_path / "inf.py"
    inf.write_text("while True:\n    x = 1\n", encoding="utf-8")
    rc, lim = _run_cli_json(["trace", str(inf), "--max-steps", "12", "--compact", "--json"])
    assert rc == EXIT_LIMIT
    assert lim["ok"] is False
    assert lim["truncated"] is True
    assert lim["total_steps"] == 12

    # Runtime error -> exit 1 with partial trace captured.
    boom = tmp_path / "boom.py"
    boom.write_text("x = 1 // 0\n", encoding="utf-8")
    rc, err = _run_cli_json(["trace", str(boom), "--json"])
    assert rc == EXIT_FAIL
    assert err["ok"] is False
    assert err["error"] is not None
    assert err["total_steps"] >= 1


def test_cli_opt_report_passes_diff_verify_and_bench_steps(tmp_path: Path) -> None:
    prog = tmp_path / "opt.py"
    prog.write_text(
        "x = 2 + 3 * 4\n"
        "y = 500\n"
        "z = 500 + 500\n"
        "if False:\n"
        "    print(999)\n"
        "print(x, y, z)\n",
        encoding="utf-8",
    )
    rc, data = _run_cli_json(
        ["opt-report", str(prog), "--diff", "--verify", "--bench-steps", "--json"]
    )
    assert rc == EXIT_OK
    assert data["schema_version"] == 1
    assert data["ok"] is True
    assert [p["pass"] for p in data["passes"]] == ["fold", "dead_code", "constant_pool"]
    assert data["after"]["instructions"] < data["before"]["instructions"]
    assert data["verification"]["ok"] is True
    assert data["bench_steps"]["before_ok"] is True
    assert data["bench_steps"]["after_ok"] is True
    assert data["bench_steps"]["steps_after"] <= data["bench_steps"]["steps_before"]
    assert "--- before.spasm" in data["diff"]


def test_cli_convert_py_to_sp_and_spasm_json(tmp_path: Path) -> None:
    prog = tmp_path / "demo.py"
    prog.write_text("print(2 + 3)\n", encoding="utf-8")

    rc, data = _run_cli_json(["convert", str(prog), "--to", "all", "--json"])
    assert rc == EXIT_OK
    assert data["ok"] is True
    assert "sp" in data["texts"] and "spasm" in data["texts"]
    assert "CALL_BUILTIN 0 1" in data["texts"]["spasm"]
    assert "; line=" not in data["texts"]["spasm"] and "spaces=" not in data["texts"]["spasm"]

    rc_ann, data_ann = _run_cli_json(["convert", str(prog), "--to", "spasm", "--annotate", "--json"])
    assert rc_ann == EXIT_OK
    assert "; line=" in data_ann["texts"]["spasm"] and "spaces=" in data_ann["texts"]["spasm"]

    out_spasm = tmp_path / "demo.spasm"
    rc, data2 = _run_cli_json(["convert", str(prog), "--to", "spasm", "-o", str(out_spasm), "--json"])
    assert rc == EXIT_OK
    assert out_spasm.is_file()
    out_text = out_spasm.read_text(encoding="utf-8")
    assert "CALL_BUILTIN 0 1" in out_text
    assert "; line=" not in out_text


def test_cli_subprocess_entrypoint_exit_code(tmp_path: Path) -> None:
    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    a.write_text("print(1)\n", encoding="utf-8")
    b.write_text("print(2)\n", encoding="utf-8")
    res = subprocess.run(
        [sys.executable, "-S", "-m", "spacelang.main", "verify", str(a), str(b), "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res.returncode == EXIT_FAIL
    payload = json.loads(res.stdout)
    assert payload["ok"] is False
    assert payload["error"] == "not_equivalent"


def test_cli_trace_sandbox_default_allow_unsafe_and_json_hardening(tmp_path: Path) -> None:
    from spacelang.vm_trace import SafeTracedVM
    from spacelang.web_bridge import trace_program

    # 1. Default trace is sandboxed and blocks unsafe imports (`import os`).
    unsafe_prog = tmp_path / "unsafe.py"
    unsafe_prog.write_text("import os\nprint(1)\n", encoding="utf-8")
    rc, data = _run_cli_json(["trace", str(unsafe_prog), "--json"])
    assert rc == EXIT_LIMIT
    assert data["ok"] is False
    assert data["sandboxed"] is True
    assert data["abort_code"] == "unsafe_operation"

    # 2. --allow-unsafe allows trusted sys.exit(5) and still emits valid JSON!
    exit_prog = tmp_path / "ex.py"
    exit_prog.write_text("import sys\nsys.exit(5)\n", encoding="utf-8")
    rc_exit, data_exit = _run_cli_json(["trace", str(exit_prog), "--allow-unsafe", "--json"])
    assert rc_exit == EXIT_FAIL
    assert data_exit["ok"] is False
    assert data_exit["sandboxed"] is False
    assert "SystemExit: 5" in (data_exit["error"] or "")

    # 3. Negative --tail is rejected with EXIT_USAGE and valid JSON.
    ok_prog = tmp_path / "ok.py"
    ok_prog.write_text("x = 1\n", encoding="utf-8")
    rc_tail, data_tail = _run_cli_json(["trace", str(ok_prog), "--tail", "-1", "--json"])
    assert rc_tail == EXIT_USAGE
    assert data_tail["ok"] is False
    assert data_tail["error"] == "bad_config"

    # 4. opt-report --bench-steps on an infinite loop reports ok=False and EXIT_LIMIT.
    inf_prog = tmp_path / "inf.py"
    inf_prog.write_text("while True:\n    x = 1\n", encoding="utf-8")
    rc_opt, data_opt = _run_cli_json(
        ["opt-report", str(inf_prog), "--bench-steps", "--max-steps", "20", "--json"]
    )
    assert rc_opt == EXIT_LIMIT
    assert data_opt["ok"] is False
    assert data_opt["bench_steps"]["before_ok"] is False

    # 5. web_bridge.trace_program truncates infinite loops cleanly via default/explicit max_steps.
    wb = trace_program("while True:\n    x = 1\n", is_asm=False, max_steps=30)
    assert wb["ok"] is True
    assert wb["truncated"] is True
    assert len(wb["trace"]) == 30

    # 6. SafeTracedVM bounds _safe_repr length and caps heap snapshot at 256 objects.
    from spacelang.equivalence import SandboxConfig
    from spacelang.errors import SandboxAbort
    from spacelang.pyfront import compile_py

    big_heap = compile_py("xs = [[i] for i in range(400)]\ns = 'a' * 500\n")
    tvm = SafeTracedVM(big_heap, max_steps=5000)
    tvm.run()
    last = tvm.get_trace()[-1]
    assert len(last["heap"]) <= 256
    assert len(last["globals"]["s"]["repr"]) <= 220

    # 7. SafeTracedVM honors an explicit SandboxConfig.max_steps when max_steps is None.
    inf_compiled = compile_py("while True:\n    x = 1\n")
    tvm_cfg = SafeTracedVM(
        inf_compiled,
        max_steps=None,
        config=SandboxConfig(max_steps=25, max_seconds=0.0),
    )
    with pytest.raises(SandboxAbort) as abort_exc:
        tvm_cfg.run()
    assert abort_exc.value.code == "step_limit"
    assert len(tvm_cfg.get_trace()) <= 25
