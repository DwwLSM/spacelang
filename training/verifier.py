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
import math
import multiprocessing
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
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


_CANARY_MAX_MEMORY_BYTES = 512 * 1024 * 1024
_CANARY_MAX_FILE_BYTES = 1 * 1024 * 1024
_CANARY_MAX_OPEN_FILES = 64
_ENV_ALLOW_UNSANDBOXED_CANARY = "SPACELANG_ALLOW_UNSANDBOXED_CANARY"
_CANARY_SENTINEL_PREFIX = "__SPACELANG_CANARY_OK__:"

_BWRAP_PROBE_CACHE: dict[str, str | None] = {}


def _reset_canary_isolation_cache() -> None:
    """Clear cached Linux bwrap probe results (intended for unit tests)."""
    _BWRAP_PROBE_CACHE.clear()


def _canary_python_executable() -> str:
    """Return a direct Python interpreter executable (bypassing Windows venv launcher stub)."""
    if os.name == "nt":
        base_exe = getattr(sys, "_base_executable", None)
        if base_exe and Path(base_exe).is_file():
            return str(Path(base_exe).resolve())
    return sys.executable


def _build_canary_env(
    tmp_dir: Path,
    py_exe: str | None = None,
    *,
    bwrap: bool = False,
) -> dict[str, str]:
    """Build a minimal scrubbed environment for untrusted CPython canary execution."""
    tmp_s = "/tmp" if bwrap else str(tmp_dir)
    home_s = "/work" if bwrap else str(tmp_dir)
    env: dict[str, str] = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "TMPDIR": tmp_s,
        "TEMP": tmp_s,
        "TMP": tmp_s,
        "HOME": home_s,
    }
    if os.name == "nt":
        sysroot = os.environ.get("SYSTEMROOT") or r"C:\Windows"
        windir = os.environ.get("WINDIR") or sysroot
        py_dir = str(Path(py_exe or _canary_python_executable()).resolve().parent)
        env["USERPROFILE"] = home_s
        env["SYSTEMROOT"] = sysroot
        env["WINDIR"] = windir
        env["PATH"] = f"{py_dir};{sysroot}\\System32"
    else:
        env["PATH"] = "/usr/bin:/bin"
    return env


_BROAD_BWRAP_MOUNT_ROOTS: frozenset[str] = frozenset(
    {
        "/",
        "/bin",
        "/dev",
        "/etc",
        "/home",
        "/lib",
        "/lib64",
        "/media",
        "/mnt",
        "/opt",
        "/proc",
        "/root",
        "/run",
        "/sbin",
        "/srv",
        "/sys",
        "/tmp",
        "/usr",
        "/Users",
        "/var",
    }
)


def _is_broad_bwrap_mount_root(path: Path) -> bool:
    """Return True if mounting `path` read-only would expose `/`, `$HOME`, or another broad host root."""
    try:
        resolved = path.resolve()
    except OSError:
        return True
    if resolved == resolved.parent:
        return True
    if str(resolved) in _BROAD_BWRAP_MOUNT_ROOTS or resolved.as_posix() in _BROAD_BWRAP_MOUNT_ROOTS:
        return True
    home_candidates: list[Path] = []
    env_home = os.environ.get("HOME", "").strip()
    if env_home:
        try:
            home_candidates.append(Path(env_home).resolve())
        except OSError:
            pass
    try:
        home_candidates.append(Path.home().resolve())
    except RuntimeError:
        pass
    for home in home_candidates:
        if resolved == home or resolved in home.parents:
            return True
    return False


def _is_covered_by_mounted_dirs(path: Path, mounted_dirs: Sequence[Path]) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    return any(resolved == d or d in resolved.parents for d in mounted_dirs)


def _build_linux_bwrap_cmd(
    bwrap_bin: str,
    py_exe: str,
    tmp_dir: Path,
    *,
    python_args: Sequence[str] = ("-I", "-S", "-"),
) -> list[str]:
    """Build a Linux `bwrap --unshare-all` command with minimal read-only runtime mounts and zero network."""
    cmd: list[str] = [
        bwrap_bin,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    system_ro_candidates: list[Path] = [
        Path("/usr"),
        Path("/lib"),
        Path("/lib64"),
        Path("/bin"),
        Path("/sbin"),
        Path("/etc/alternatives"),
        Path("/etc/ld.so.cache"),
        Path("/etc/ld.so.conf"),
        Path("/etc/ld.so.conf.d"),
    ]
    seen_ro: set[str] = set()
    mounted_dirs: list[Path] = []
    for p in system_ro_candidates:
        ps = str(p)
        if ps in seen_ro or not p.exists():
            continue
        seen_ro.add(ps)
        cmd.extend(["--ro-bind", ps, ps])
        if p.is_dir():
            try:
                mounted_dirs.append(p.resolve())
            except OSError:
                pass

    py_resolved = Path(py_exe).resolve()
    extra_ro_candidates: list[Path] = [py_resolved]
    for prefix in (py_resolved.parent.parent, Path(sys.base_prefix).resolve()):
        if not prefix.is_dir() or _is_broad_bwrap_mount_root(prefix):
            continue
        for sub in ("lib", "lib64", "DLLs"):
            sub_path = prefix / sub
            if sub_path.is_dir():
                extra_ro_candidates.append(sub_path)

    for p in extra_ro_candidates:
        ps = str(p)
        if ps in seen_ro or not p.exists():
            continue
        if _is_covered_by_mounted_dirs(p, mounted_dirs):
            continue
        seen_ro.add(ps)
        cmd.extend(["--ro-bind", ps, ps])
        if p.is_dir():
            try:
                mounted_dirs.append(p.resolve())
            except OSError:
                pass

    cmd.extend(["--bind", str(tmp_dir), "/work", "--chdir", "/work", "--", str(py_resolved), *python_args])
    return cmd


def _probe_linux_bwrap(py_exe: str | None = None) -> str | None:
    """Return usable `bwrap` binary path on Linux if `--unshare-all` succeeds, else `None`."""
    if not sys.platform.startswith("linux"):
        return None
    resolved_py = py_exe or _canary_python_executable()
    if resolved_py in _BWRAP_PROBE_CACHE:
        return _BWRAP_PROBE_CACHE[resolved_py]
    bwrap_bin = shutil.which("bwrap")
    if not bwrap_bin:
        _BWRAP_PROBE_CACHE[resolved_py] = None
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="spacelang_bwrap_probe_") as td:
            cmd = _build_linux_bwrap_cmd(bwrap_bin, resolved_py, Path(td), python_args=("-I", "-S", "-c", ""))
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=3.0,
                check=False,
                env=_build_canary_env(Path(td), resolved_py, bwrap=True),
            )
            usable = bwrap_bin if proc.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        usable = None
    _BWRAP_PROBE_CACHE[resolved_py] = usable
    return usable


def detect_canary_isolation() -> str | None:
    """Return active OS-level isolation mode (`linux_bwrap`, `posix_rlimits`, or `windows_job_object`), or `None`."""
    if os.name == "nt":
        try:
            import ctypes

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            for fn in (
                "CreateJobObjectW",
                "SetInformationJobObject",
                "AssignProcessToJobObject",
                "CloseHandle",
            ):
                if not hasattr(k32, fn):
                    return None
            return "windows_job_object"
        except Exception:  # noqa: BLE001
            return None
    if sys.platform.startswith("linux") and _probe_linux_bwrap() is not None:
        return "linux_bwrap"
    try:
        import resource  # noqa: F401

        return "posix_rlimits"
    except Exception:  # noqa: BLE001
        return None


def _make_posix_canary_preexec(
    timeout: float,
    max_memory_bytes: int = _CANARY_MAX_MEMORY_BYTES,
) -> Any:
    import resource

    cpu_limit = max(1, int(math.ceil(max(0.5, float(timeout)))) + 1)

    def _apply() -> None:
        def _clamp_set(res_id: int, soft: int) -> None:
            try:
                _cur_soft, cur_hard = resource.getrlimit(res_id)
                if cur_hard != resource.RLIM_INFINITY:
                    target = min(soft, cur_hard)
                else:
                    target = soft
                resource.setrlimit(res_id, (target, target))
            except (OSError, ValueError):
                pass

        _clamp_set(resource.RLIMIT_CPU, cpu_limit)
        _clamp_set(resource.RLIMIT_FSIZE, _CANARY_MAX_FILE_BYTES)
        _clamp_set(resource.RLIMIT_NOFILE, _CANARY_MAX_OPEN_FILES)
        if hasattr(resource, "RLIMIT_CORE"):
            _clamp_set(resource.RLIMIT_CORE, 0)
        if hasattr(resource, "RLIMIT_NPROC"):
            _clamp_set(resource.RLIMIT_NPROC, 0)
        if sys.platform.startswith("linux") and hasattr(resource, "RLIMIT_AS"):
            _clamp_set(resource.RLIMIT_AS, max_memory_bytes)
        elif hasattr(resource, "RLIMIT_DATA"):
            _clamp_set(resource.RLIMIT_DATA, max_memory_bytes)

    return _apply


def _attach_windows_canary_job(
    proc_handle: int,
    *,
    timeout: float = 4.0,
    max_memory_bytes: int = _CANARY_MAX_MEMORY_BYTES,
) -> int | None:
    """Attach a Windows Job Object enforcing CPU time, memory, active-process (=1), and kill-on-close limits."""
    import ctypes
    import ctypes.wintypes as wt

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wt.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wt.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wt.DWORD),
            ("SchedulingClass", wt.DWORD),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    k32.CreateJobObjectW.restype = wt.HANDLE
    k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.SetInformationJobObject.restype = wt.BOOL
    k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    k32.AssignProcessToJobObject.restype = wt.BOOL
    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL

    job = k32.CreateJobObjectW(None, None)
    if not job:
        return None
    try:
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE (0x2000) | PROCESS_MEMORY (0x0100) |
        # ACTIVE_PROCESS (0x0008) | DIE_ON_UNHANDLED_EXCEPTION (0x0400) | PROCESS_TIME (0x0002)
        info.BasicLimitInformation.LimitFlags = 0x2000 | 0x0100 | 0x0008 | 0x0400 | 0x0002
        info.BasicLimitInformation.ActiveProcessLimit = 1
        cpu_secs = max(1, int(math.ceil(max(0.5, float(timeout)))) + 1)
        info.BasicLimitInformation.PerProcessUserTimeLimit = cpu_secs * 10_000_000
        info.ProcessMemoryLimit = int(max_memory_bytes)
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            return None
        if not k32.AssignProcessToJobObject(job, wt.HANDLE(int(proc_handle))):
            k32.CloseHandle(job)
            return None
        return int(job)
    except Exception:  # noqa: BLE001
        try:
            k32.CloseHandle(job)
        except Exception:  # noqa: BLE001
            pass
        return None


def _close_windows_handle(handle: int | None) -> None:
    if not handle:
        return
    try:
        import ctypes
        import ctypes.wintypes as wt

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CloseHandle.argtypes = [wt.HANDLE]
        k32.CloseHandle.restype = wt.BOOL
        k32.CloseHandle(wt.HANDLE(int(handle)))
    except Exception:  # noqa: BLE001
        pass


def _build_canary_wrapper_script(
    code: str,
    test_harness: str,
    nonce: str,
    *,
    apply_posix_rlimits: bool = False,
    timeout: float = 4.0,
    max_memory_bytes: int = _CANARY_MAX_MEMORY_BYTES,
) -> str:
    """Wrap candidate + harness execution and emit an unforgeable nonce only after harness passes."""
    cpu_limit = max(1, int(math.ceil(max(0.5, float(timeout)))) + 1)
    rlimit_block = ""
    if apply_posix_rlimits:
        rlimit_block = (
            "    import resource as _r\n"
            "    def _cset(_id, _soft):\n"
            "        try:\n"
            "            _cs, _ch = _r.getrlimit(_id)\n"
            "            _t = min(_soft, _ch) if _ch != _r.RLIM_INFINITY else _soft\n"
            "            _r.setrlimit(_id, (_t, _t))\n"
            "        except (OSError, ValueError):\n"
            "            pass\n"
            f"    _cset(_r.RLIMIT_CPU, {cpu_limit})\n"
            f"    _cset(_r.RLIMIT_FSIZE, {_CANARY_MAX_FILE_BYTES})\n"
            f"    _cset(_r.RLIMIT_NOFILE, {_CANARY_MAX_OPEN_FILES})\n"
            "    if hasattr(_r, 'RLIMIT_CORE'):\n"
            "        _cset(_r.RLIMIT_CORE, 0)\n"
            "    if hasattr(_r, 'RLIMIT_NPROC'):\n"
            "        _cset(_r.RLIMIT_NPROC, 0)\n"
            "    if hasattr(_r, 'RLIMIT_AS'):\n"
            f"        _cset(_r.RLIMIT_AS, {int(max_memory_bytes)})\n"
            "    del _r, _cset\n"
        )
    sentinel = f"{_CANARY_SENTINEL_PREFIX}{nonce}"
    return (
        "def __sp_canary_entry():\n"
        "    import sys as _s\n"
        "    _out = _s.__stdout__\n"
        "    del _s\n"
        f"{rlimit_block}"
        "    _ns = {'__name__': '__main__'}\n"
        f"    exec(compile({code!r}, '<candidate>', 'exec'), _ns)\n"
        f"    exec(compile({test_harness!r}, '<harness>', 'exec'), _ns)\n"
        f"    _out.write('\\n' + {sentinel!r} + '\\n')\n"
        "    _out.flush()\n"
        "__sp_canary_entry()\n"
    )


def verify_cpython_canary(
    candidate_py: str,
    test_harness: str,
    *,
    timeout: float = 4.0,
    allow_unsandboxed: bool | None = None,
) -> VerifyResult:
    """Verify a general-Python anti-regression canary task in a scrubbed, isolated CPython subprocess."""
    code = extract_code_block(candidate_py, prefer_langs=("python", "py", ""))
    opt_in = (
        bool(allow_unsandboxed)
        if allow_unsandboxed is not None
        else (os.environ.get(_ENV_ALLOW_UNSANDBOXED_CANARY, "").strip().lower() in ("1", "true", "yes"))
    )
    isolation = detect_canary_isolation()
    if isolation is None and not opt_in:
        return VerifyResult(
            ok=False,
            kind="canary",
            engine="cpython",
            error="sandbox_unavailable",
            detail=(
                "No OS-level canary isolation is available on this host "
                f"(set {_ENV_ALLOW_UNSANDBOXED_CANARY}=1 or allow_unsandboxed=True to opt in explicitly)."
            ),
            reward=0.0,
        )

    nonce = secrets.token_hex(16)
    expected_marker = f"{_CANARY_SENTINEL_PREFIX}{nonce}"
    wrapper_script = _build_canary_wrapper_script(
        code,
        test_harness,
        nonce,
        apply_posix_rlimits=(isolation == "linux_bwrap"),
        timeout=timeout,
    )

    py_exe = _canary_python_executable()
    with tempfile.TemporaryDirectory(prefix="spacelang_canary_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        env = _build_canary_env(tmp_dir, py_exe, bwrap=(isolation == "linux_bwrap"))

        if isolation == "windows_job_object":
            proc = subprocess.Popen(
                [py_exe, "-I", "-S", "-"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(tmp_dir),
                env=env,
            )
            job_handle: int | None = None
            try:
                # Attach Job Object BEFORE streaming a single byte of untrusted code to stdin.
                job_handle = _attach_windows_canary_job(
                    int(proc._handle),  # noqa: SLF001
                    timeout=timeout,
                )
                if job_handle is None and not opt_in:
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
                    return VerifyResult(
                        ok=False,
                        kind="canary",
                        engine="cpython",
                        error="sandbox_unavailable",
                        detail="Failed to attach Windows Job Object limits before executing canary code.",
                        reward=0.0,
                    )
                try:
                    stdout, stderr = proc.communicate(input=wrapper_script, timeout=timeout)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.communicate(timeout=2.0)
                    except Exception:  # noqa: BLE001
                        pass
                    return VerifyResult(
                        ok=False,
                        kind="canary",
                        engine="cpython",
                        error="timeout",
                        detail=f"canary timed out after {timeout:.1f}s",
                        reward=0.0,
                    )
                returncode = proc.returncode
            finally:
                _close_windows_handle(job_handle)
        else:
            run_kwargs: dict[str, Any] = {
                "input": wrapper_script,
                "capture_output": True,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "cwd": str(tmp_dir),
                "env": env,
                "timeout": timeout,
                "check": False,
            }
            if isolation == "linux_bwrap":
                bwrap_bin = _probe_linux_bwrap(py_exe)
                if not bwrap_bin:
                    return VerifyResult(
                        ok=False,
                        kind="canary",
                        engine="cpython",
                        error="sandbox_unavailable",
                        detail="bwrap binary became unavailable before executing canary code.",
                        reward=0.0,
                    )
                cmd = _build_linux_bwrap_cmd(bwrap_bin, py_exe, tmp_dir)
            else:
                cmd = [py_exe, "-I", "-S", "-"]
                if isolation == "posix_rlimits":
                    run_kwargs["preexec_fn"] = _make_posix_canary_preexec(timeout)
            try:
                proc_res = subprocess.run(cmd, **run_kwargs)
            except subprocess.TimeoutExpired:
                return VerifyResult(
                    ok=False,
                    kind="canary",
                    engine="cpython",
                    error="timeout",
                    detail=f"canary timed out after {timeout:.1f}s",
                    reward=0.0,
                )
            returncode = proc_res.returncode
            stdout = proc_res.stdout
            stderr = proc_res.stderr

    marker_found = expected_marker in (stdout or "")
    cleaned_stdout = (stdout or "").replace(f"\n{expected_marker}\n", "\n").replace(expected_marker, "")

    if returncode == 0 and marker_found:
        return VerifyResult(
            ok=True,
            kind="canary",
            engine="cpython",
            stdout=cleaned_stdout,
            verification="passed",
            reward=1.0,
        )
    if returncode == 0 and not marker_found:
        return VerifyResult(
            ok=False,
            kind="canary",
            engine="cpython",
            error="premature_exit",
            detail="canary exited with code 0 before completing test harness",
            stdout=cleaned_stdout,
            reward=0.0,
        )
    detail = (stderr or cleaned_stdout or "").strip().splitlines()
    last_line = detail[-1] if detail else f"exit code {returncode}"
    return VerifyResult(
        ok=False,
        kind="canary",
        engine="cpython",
        error="test_failed",
        detail=last_line,
        stdout=cleaned_stdout,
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
    in_process: bool = False,
) -> list[dict[str, Any]]:
    """Verify a batch of tasks safely across persistent isolated worker processes.

    Always preserves process isolation and `hard_timeout` enforcement — including for
    small batches (`<= 4` items) and `workers == 1` — unless `in_process=True` is
    explicitly requested by trusted callers.
    """
    n = len(items)
    if n == 0:
        return []
    if in_process:
        return [_worker_dispatch(item) for item in items]
    if pool is not None:
        return pool.run(items, hard_timeout=hard_timeout)

    cpu_count = os.cpu_count() or 2
    max_workers = max(1, workers if workers is not None else min(cpu_count, 8))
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
