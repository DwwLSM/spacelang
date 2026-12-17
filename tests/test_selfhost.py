"""Tests for the self-hosted SpaceLang VM (bootstrap/sp_vm.py)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VM_SOURCE = ROOT / "bootstrap" / "sp_vm.py"

pytestmark = pytest.mark.slow

HELLO = """
def greet(name="world"):
    return f"Hello, {name}!"

print(greet())
"""


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def cli(*args: object) -> subprocess.CompletedProcess[str]:
    """Run the SpaceLang CLI against this checkout, isolated from site-packages."""
    command = [sys.executable, "-S", "-m", "spacelang.main", *(str(arg) for arg in args)]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 0, f"{command} failed:\n{result.stdout}{result.stderr}"
    return result


@pytest.fixture(scope="module")
def vm_program(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Compile the self-hosted VM once for the whole module."""
    program = tmp_path_factory.mktemp("bootstrap") / "sp_vm.sp"
    cli("compile-py", VM_SOURCE, program)
    return program


def compile_source(tmp_path: Path, name: str, source: str) -> Path:
    python_source = tmp_path / f"{name}.py"
    python_source.write_text(source, encoding="utf-8")
    program = tmp_path / f"{name}.sp"
    cli("compile-py", python_source, program)
    return program


def test_self_hosted_vm_matches_reference_vm(vm_program: Path, tmp_path: Path) -> None:
    program = compile_source(tmp_path, "hello", HELLO)
    reference = cli("run", program).stdout
    assert reference == "Hello, world!\n"
    assert cli("run", vm_program, program).stdout == reference


def test_self_hosted_vm_runs_a_compiled_copy_of_itself(
    vm_program: Path, tmp_path: Path
) -> None:
    """Depth 2: the VM interprets its own program, which interprets a target."""
    program = compile_source(tmp_path, "hello", HELLO)
    assert cli("run", vm_program, vm_program, program).stdout == "Hello, world!\n"


def test_run_passes_trailing_arguments_as_argv(tmp_path: Path) -> None:
    program = compile_source(tmp_path, "argv", "print(__argv__[1])\n")
    assert cli("run", program, "payload").stdout == "payload\n"


def test_vm_forwards_argv_to_the_program_it_runs(
    vm_program: Path, tmp_path: Path
) -> None:
    program = compile_source(
        tmp_path,
        "echo",
        "print(__argv__[0])\nprint(__argv__[1])\n",
    )
    lines = cli("run", vm_program, program, "first").stdout.splitlines()
    assert lines[0].endswith("echo.sp")
    assert lines[1] == "first"


def test_self_hosted_vm_runs_a_program_that_uses_sidecar_names(
    vm_program: Path, tmp_path: Path
) -> None:
    """v1 .sp programs without embedded names resolve them from a sidecar .names.json."""
    import json
    from spacelang import compile_py, encode

    program = compile_py('greeting = "sidecar"\nprint(greeting.upper())\n')
    sp_path = tmp_path / "sidecar_demo.sp"
    sp_path.write_text(encode(program, include_names=False), encoding="utf-8")
    sp_path.with_suffix(".names.json").write_text(
        json.dumps(program.names), encoding="utf-8"
    )
    reference = cli("run", sp_path).stdout
    assert reference == "SIDECAR\n"
    assert cli("run", vm_program, sp_path).stdout == reference


def test_self_hosted_vm_executes_bitwise_and_unary_invert(
    vm_program: Path, tmp_path: Path
) -> None:
    """Depth 1 & depth 2: sp_vm.sp executes OP 18..22 and OP.UNARY_INVERT (54)."""
    program = compile_source(
        tmp_path,
        "bitwise",
        (
            "print(1 << 4, 32 >> 2, -8 >> 1, 6 & 3, 6 | 3, 6 ^ 3)\n"
            "print(~0, ~5, ~(-1), ~2 ** 2)\n"
        ),
    )
    reference = cli("run", program).stdout
    assert reference == "16 8 -4 2 7 5\n-1 -6 0 -5\n"
    assert cli("run", vm_program, program).stdout == reference
    assert cli("run", vm_program, vm_program, program).stdout == reference


def test_self_hosted_vm_handles_crlf_sp_files(vm_program: Path, tmp_path: Path) -> None:
    """sp_vm.py/sp_vm.sp tokenize CRLF .sp streams without inflating token lengths."""
    program = compile_source(tmp_path, "hello_lf", HELLO)
    lf_text = program.read_text(encoding="utf-8")
    crlf_text = lf_text.replace("\r\n", "\n").replace("\n", "\r\n")
    crlf_sp = tmp_path / "hello_crlf.sp"
    crlf_sp.write_bytes(crlf_text.encode("utf-8"))

    # Verify tokenize() directly with raw \r\n (covers Linux/macOS where text mode keeps \r).
    ns: dict[str, object] = {"__argv__": ["sp_vm.py"]}
    source = VM_SOURCE.read_text(encoding="utf-8")
    # Load helper definitions without triggering top-level main() execution.
    marker = "\nstatus = main()"
    assert marker in source
    exec(compile(source.split(marker)[0], str(VM_SOURCE), "exec"), ns)
    tokenize_fn = ns["tokenize"]
    assert callable(tokenize_fn)
    assert tokenize_fn(crlf_text) == tokenize_fn(lf_text)
    assert ns["FAILED"] == 0

    assert cli("run", vm_program, crlf_sp).stdout == "Hello, world!\n"


def test_self_hosted_vm_exits_nonzero_on_failure(vm_program: Path, tmp_path: Path) -> None:
    """sp_vm.sp must exit non-zero on invalid .sp headers, characters, or opcodes."""
    cases = [
        ("bad_header", "   \n \n"),
        ("bad_char", " " * 55 + "\n \nabc\n"),
        ("truncated", " " * 55 + "\n \n \n"),
        ("bad_opcode", " " * 55 + "\n \n" + " " * 99 + "\n"),
    ]
    for label, content in cases:
        bad_sp = tmp_path / f"{label}.sp"
        bad_sp.write_bytes(content.encode("utf-8"))
        for engine in ("py", "auto"):
            res = subprocess.run(
                [sys.executable, "-S", "-m", "spacelang.main", "run", "--engine", engine, str(vm_program), str(bad_sp)],
                cwd=ROOT,
                env=_env(),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert res.returncode != 0, f"{label} ({engine}): expected non-zero exit"
            assert "sp_vm:" in res.stderr, f"{label} ({engine}): missing sp_vm diagnostic in {res.stderr!r}"


def test_self_hosted_vm_unwinds_frame_stack_on_ret(vm_program: Path, tmp_path: Path) -> None:
    """sp_vm.sp truncates leaked callee stack values back to Frame stack_depth on RET."""
    from spacelang.encoder import encode
    from spacelang.ir import Instr, OP, Program

    prog = Program(
        instrs=[
            Instr(OP.DEF, [0, 0]),
            Instr(OP.PUSH_INT, [999]),
            Instr(OP.PUSH_INT, [7]),
            Instr(OP.RET),
            Instr(OP.CALL_USER, [0, 0]),
            Instr(OP.CALL_USER, [0, 0]),
            Instr(OP.OP, [1]),
            Instr(OP.CALL_BUILTIN, [0, 1]),
            Instr(OP.HALT),
        ]
    )
    leak_sp = tmp_path / "leak.sp"
    leak_sp.write_text(encode(prog, include_names=True), encoding="utf-8")
    assert cli("run", vm_program, leak_sp).stdout.strip() == "14"


def test_bootstrap_driver_rejects_nonzero_or_stderr_on_selfhost(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """bootstrap/bootstrap.py selfhost() fails if returncode != 0 or stderr is non-empty."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("bootstrap_driver", ROOT / "bootstrap" / "bootstrap.py")
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)

    dummy_prog = tmp_path / "demo.sp"
    dummy_prog.write_text("", encoding="utf-8")

    def fake_cli_bad_rc(*args: object, check: bool = True) -> subprocess.CompletedProcess[str]:
        if len(args) == 2:
            return subprocess.CompletedProcess(["cli"], 0, stdout="ok\n", stderr="")
        return subprocess.CompletedProcess(["cli"], 1, stdout="ok\n", stderr="")

    monkeypatch.setattr(driver, "cli", fake_cli_bad_rc)
    assert driver.selfhost(2, dummy_prog) is False

    def fake_cli_bad_stderr(*args: object, check: bool = True) -> subprocess.CompletedProcess[str]:
        if len(args) == 2:
            return subprocess.CompletedProcess(["cli"], 0, stdout="ok\n", stderr="")
        return subprocess.CompletedProcess(["cli"], 0, stdout="ok\n", stderr="sp_vm: error\n")

    monkeypatch.setattr(driver, "cli", fake_cli_bad_stderr)
    assert driver.selfhost(2, dummy_prog) is False


def test_self_hosted_vm_handles_v2_emoji_utf8_and_v1_compat(vm_program: Path, tmp_path: Path) -> None:
    """bootstrap/sp_vm.py executes v2 UTF-8 emoji/CJK, v1 raw codepoints, and rejects bad UTF-8."""
    emoji_prog = compile_source(tmp_path, "emoji_v2", 'print("Hello 🚀😀 你好" + "!")\n')
    assert cli("run", vm_program, emoji_prog).stdout == "Hello 🚀😀 你好!\n"

    # v1 [55, 1] raw codepoint stream still works on sp_vm.sp.
    v1_tokens = [55, 1, 15, 2, ord("A"), ord("中"), 8, 0, 1, 13, 3, 48]
    v1_sp = tmp_path / "v1_compat.sp"
    v1_sp.write_text("".join(" " * t + "\n" for t in v1_tokens), encoding="ascii")
    assert cli("run", vm_program, v1_sp).stdout == "A中\n"

    # Malformed UTF-8 payload in v2 fails cleanly via sp_vm diagnostic.
    bad_tokens = [55, 2, 15, 2, 0xC0, 0xAF, 48]
    bad_sp = tmp_path / "bad_v2.sp"
    bad_sp.write_text("".join(" " * t + "\n" for t in bad_tokens), encoding="ascii")
    res = subprocess.run(
        [sys.executable, "-S", "-m", "spacelang.main", "run", str(vm_program), str(bad_sp)],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert res.returncode != 0
    assert "sp_vm:" in res.stderr
