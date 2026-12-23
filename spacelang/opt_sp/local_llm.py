"""Managed native ``llama-server`` (llama.cpp) sidecar for OPT_SP local AI.

Invariant Contract (see docs/ENGINEERING_PRINCIPLES.md):
  State Invariants:
    - Model-agnostic: works with any GGUF file (stock ``Qwen3.5-4B`` ``Q4_K_M``
      by default in docs, or a fine-tuned SpaceLang GGUF via ``--local-ai-model``
      / ``SPACELANG_LOCAL_AI_MODEL``).
    - Never accepts executable paths, model paths, or CLI flags from HTTP
      requests; paths are resolved strictly from local CLI flags, environment
      variables, or the user's trusted non-symlink config file.
    - Binds strictly to ``127.0.0.1`` on an ephemeral loopback port with a
      per-session random ``LLAMA_API_KEY`` passed via environment variable
      (never in process argv).
    - Always drains child stdout/stderr continuously into a bounded ring buffer
      on a daemon reader thread to prevent Windows 4 KiB pipe deadlocks.
  Ownership & Boundaries:
    - Standard library only (zero third-party runtime dependencies).
    - Fault-isolated: child crashes (OOM, bad GGUF) transition state to
      ``error`` with a bounded stderr tail without taking down OPT_SP.
    - Orphan prevention: ``stop()`` terminates cleanly, with best-effort Win32
      Job Object (``KILL_ON_JOB_CLOSE``) on Windows and ``PR_SET_PDEATHSIG``
      on Linux so abrupt host exits reclaim VRAM.
"""

from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
from threading import Event, Lock, RLock, Thread, Timer
import time
from typing import Any, Callable, Mapping

ENV_MODEL = "SPACELANG_LOCAL_AI_MODEL"
ENV_BIN = "SPACELANG_LOCAL_AI_BIN"
ENV_CTX_SIZE = "SPACELANG_LOCAL_AI_CTX_SIZE"
ENV_IDLE_TIMEOUT = "SPACELANG_LOCAL_AI_IDLE_TIMEOUT"
ENV_CONFIG = "SPACELANG_LOCAL_AI_CONFIG"

DEFAULT_CTX_SIZE = 8192
MIN_CTX_SIZE = 512
MAX_CTX_SIZE = 131072
DEFAULT_STARTUP_TIMEOUT = 90.0
DEFAULT_STARTER_MODEL = "Qwen3.5-4B (Q4_K_M GGUF)"

_RING_BUFFER_LINES = 200
_STATUS_TAIL_LINES = 15
_MAX_LOG_LINE_CHARS = 400
_HEALTH_POLL_INTERVAL = 0.15
_MAX_PORT_RETRIES = 3

_BIND_COLLISION_PATTERNS: tuple[str, ...] = (
    "address already in use",
    "eaddrinuse",
    "wsaeaddrinuse",
    "failed to bind",
    "could not bind",
    "cannot bind",
    "bind failed",
    "only one usage of each socket address",
)


def _clamp_ctx_size(raw: Any, default: int = DEFAULT_CTX_SIZE) -> int:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(MIN_CTX_SIZE, min(MAX_CTX_SIZE, value))


def _parse_idle_timeout(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value > 0 else None


def _default_config_path() -> Path:
    override = os.environ.get(ENV_CONFIG, "").strip()
    if override:
        return Path(override)
    if os.name == "nt":
        base = os.environ.get("APPDATA", "").strip()
        if base:
            return Path(base) / "spacelang" / "local_ai.json"
        return Path.home() / ".config" / "spacelang" / "local_ai.json"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base_dir = Path(xdg) if xdg else (Path.home() / ".config")
    return base_dir / "spacelang" / "local_ai.json"


def _load_trusted_local_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or _default_config_path()
    try:
        st = os.lstat(cfg_path)
    except OSError:
        return {}
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return {}
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return {}
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(cfg_path, flags)
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


_MIN_CACHED_LLAMA_BUILD = 7973
_CACHED_LLAMA_DIR_RE = re.compile(r"^llama-cpp-b(\d+)$", re.IGNORECASE)


def _find_llama_server_binary() -> Path | None:
    names = ("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)
    for name in names:
        found = shutil.which(name)
        if found:
            return Path(found)
    # Fallback to user-scoped SpaceLang cache (`~/.spacelang/bin/llama-cpp-b<num>/`),
    # enforcing `>= b7973` (required for Qwen3.5) and rejecting symlinks.
    cache_env = os.environ.get("SPACELANG_CACHE_DIR", "").strip()
    cache_bin = (Path(cache_env).expanduser() if cache_env else (Path.home() / ".spacelang")) / "bin"
    if cache_bin.is_dir():
        try:
            eligible: list[tuple[int, float, Path]] = []
            for d in cache_bin.iterdir():
                if d.is_symlink() or not d.is_dir():
                    continue
                m = _CACHED_LLAMA_DIR_RE.match(d.name)
                if not m:
                    continue
                build_num = int(m.group(1))
                if build_num < _MIN_CACHED_LLAMA_BUILD:
                    continue
                eligible.append((build_num, d.stat().st_mtime, d))
            eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _, _, d in eligible:
                d_resolved = d.resolve()
                for name in names:
                    for hit in d.rglob(name):
                        if not hit.is_symlink() and hit.is_file() and hit.resolve().is_relative_to(d_resolved):
                            return hit
        except OSError:
            pass
    return None


@dataclass(frozen=True)
class LocalAIConfig:
    enabled: bool = False
    model_path: Path | None = None
    binary_path: Path | None = None
    ctx_size: int = DEFAULT_CTX_SIZE
    idle_timeout: float | None = None
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT
    # Internal-only launcher prefix (e.g. `(sys.executable,)` in mocked tests);
    # never populated from HTTP, env, or config files.
    _launcher_prefix: tuple[str, ...] = ()

    @property
    def model_name(self) -> str:
        if self.model_path is None:
            return ""
        return self.model_path.stem or self.model_path.name

    def availability(self) -> tuple[bool, str | None]:
        """Return ``(configured, unavailability_reason)``."""
        if self.model_path is None:
            return False, "model_not_configured"
        try:
            if not self.model_path.is_file():
                return False, "model_not_found"
        except OSError:
            return False, "model_not_found"
        if self.model_path.suffix.lower() != ".gguf":
            return False, "model_not_gguf"
        if self.binary_path is None:
            return False, "binary_not_found"
        try:
            if not self.binary_path.is_file():
                return False, "binary_not_found"
        except OSError:
            return False, "binary_not_found"
        return True, None


def resolve_local_ai_config(
    *,
    enabled: bool = False,
    model_path: str | Path | None = None,
    binary_path: str | Path | None = None,
    ctx_size: int | None = None,
    idle_timeout: float | None = None,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT,
    config_path: Path | None = None,
    _launcher_prefix: tuple[str, ...] = (),
) -> LocalAIConfig:
    """Resolve local AI config: explicit args > env vars > trusted local config > PATH."""
    file_cfg = _load_trusted_local_config(config_path)

    raw_model = (
        str(model_path).strip()
        if model_path is not None and str(model_path).strip()
        else (os.environ.get(ENV_MODEL, "").strip() or str(file_cfg.get("model_path") or "").strip())
    )
    resolved_model = Path(raw_model).expanduser() if raw_model else None

    raw_bin = (
        str(binary_path).strip()
        if binary_path is not None and str(binary_path).strip()
        else (os.environ.get(ENV_BIN, "").strip() or str(file_cfg.get("binary_path") or "").strip())
    )
    if raw_bin:
        candidate = Path(raw_bin).expanduser()
        if not candidate.is_file():
            which_hit = shutil.which(raw_bin)
            resolved_bin = Path(which_hit) if which_hit else candidate
        else:
            resolved_bin = candidate
    else:
        resolved_bin = _find_llama_server_binary()

    eff_ctx = (
        _clamp_ctx_size(ctx_size)
        if ctx_size is not None
        else _clamp_ctx_size(os.environ.get(ENV_CTX_SIZE) or file_cfg.get("ctx_size"))
    )

    if idle_timeout is not None:
        eff_idle = _parse_idle_timeout(idle_timeout)
    else:
        env_idle = os.environ.get(ENV_IDLE_TIMEOUT)
        eff_idle = _parse_idle_timeout(
            env_idle if env_idle is not None else file_cfg.get("idle_timeout")
        )

    return LocalAIConfig(
        enabled=bool(enabled),
        model_path=resolved_model,
        binary_path=resolved_bin,
        ctx_size=eff_ctx,
        idle_timeout=eff_idle,
        startup_timeout=max(1.0, float(startup_timeout)),
        _launcher_prefix=_launcher_prefix,
    )


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _attach_windows_job_object(proc: subprocess.Popen[bytes]) -> Any:
    """Best-effort Win32 Job Object with KILL_ON_JOB_CLOSE so crashes never leak VRAM."""
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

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
                ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
                ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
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

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000; JobObjectExtendedLimitInformation = 9.
        info.BasicLimitInformation.LimitFlags = 0x2000
        ok_set = kernel32.SetInformationJobObject(
            job,
            9,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        proc_handle = getattr(proc, "_handle", None)
        if not ok_set or not proc_handle:
            kernel32.CloseHandle(job)
            return None
        ok_assign = kernel32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc_handle)))
        if not ok_assign:
            kernel32.CloseHandle(job)
            return None
        return job
    except Exception:  # noqa: BLE001 - best-effort OS hygiene
        return None


def _close_windows_job_object(job: Any) -> None:
    if os.name != "nt" or not job:
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(job))
    except Exception:  # noqa: BLE001
        pass


def _linux_pdeathsig_preexec() -> Any:
    if not sys.platform.startswith("linux"):
        return None

    def _set_pdeathsig() -> None:
        try:
            libc = ctypes.CDLL("libc.so.6")
            # PR_SET_PDEATHSIG = 1
            libc.prctl(1, int(signal.SIGTERM))
        except Exception:  # noqa: BLE001
            pass

    return _set_pdeathsig


def _probe_health(port: int, timeout: float = 1.5) -> str:
    """Return ``'ok'``, ``'loading'``, or ``'down'`` from direct loopback ``GET /health``."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("GET", "/health", headers={"Connection": "close"})
        resp = conn.getresponse()
        status = resp.status
        body = resp.read(4096)
        if status == 200:
            if body:
                try:
                    parsed = json.loads(body.decode("utf-8", errors="replace"))
                    if isinstance(parsed, dict) and parsed.get("status") == "loading model":
                        return "loading"
                except ValueError:
                    pass
            return "ok"
        if status == 503:
            return "loading"
        return "down"
    except (http.client.HTTPException, OSError, TimeoutError):
        return "down"
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _probe_models_request(port: int, auth_header: str, timeout: float = 1.5) -> tuple[int | None, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(
            "GET",
            "/v1/models",
            headers={"Authorization": auth_header, "Connection": "close"},
        )
        resp = conn.getresponse()
        return resp.status, resp.read(16384)
    except (http.client.HTTPException, OSError, TimeoutError):
        return None, b""
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _process_tree_pids(root_pid: int) -> set[int]:
    """Return ``{root_pid}`` plus any descendant PIDs (handles Windows venv launcher stubs)."""
    pids: set[int] = {int(root_pid)}
    if root_pid <= 0:
        return pids
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _PROCESSENTRY32W(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", wintypes.WCHAR * 260),
                ]

            k32 = ctypes.windll.kernel32
            k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
            k32.Process32FirstW.restype = wintypes.BOOL
            k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]
            k32.Process32NextW.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            # TH32CS_SNAPPROCESS = 0x2; INVALID_HANDLE_VALUE = -1
            snap = k32.CreateToolhelp32Snapshot(0x2, 0)
            if not snap or int(snap) == (ctypes.c_void_p(-1).value or -1):
                return pids
            children_by_parent: dict[int, list[int]] = {}
            try:
                entry = _PROCESSENTRY32W()
                entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
                if k32.Process32FirstW(snap, ctypes.byref(entry)):
                    while True:
                        children_by_parent.setdefault(int(entry.th32ParentProcessID), []).append(
                            int(entry.th32ProcessID)
                        )
                        if not k32.Process32NextW(snap, ctypes.byref(entry)):
                            break
            finally:
                k32.CloseHandle(snap)
            queue = [int(root_pid)]
            while queue:
                cur = queue.pop()
                for child in children_by_parent.get(cur, ()):
                    if child not in pids:
                        pids.add(child)
                        queue.append(child)
        except Exception:  # noqa: BLE001
            pass
        return pids

    if sys.platform.startswith("linux"):
        queue = [int(root_pid)]
        while queue:
            cur = queue.pop()
            task_dir = Path(f"/proc/{cur}/task")
            try:
                for tid_dir in task_dir.iterdir():
                    children_file = tid_dir / "children"
                    try:
                        raw = children_file.read_text(encoding="ascii", errors="ignore")
                    except OSError:
                        continue
                    for tok in raw.split():
                        try:
                            cpid = int(tok)
                        except ValueError:
                            continue
                        if cpid not in pids:
                            pids.add(cpid)
                            queue.append(cpid)
            except OSError:
                pass
        return pids

    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["ps", "-eo", "pid=,ppid="],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0:
                children_by_parent_mac: dict[int, list[int]] = {}
                for line in proc.stdout.splitlines():
                    parts = line.split()
                    if len(parts) == 2:
                        try:
                            cpid = int(parts[0])
                            ppid = int(parts[1])
                        except ValueError:
                            continue
                        children_by_parent_mac.setdefault(ppid, []).append(cpid)
                queue = [int(root_pid)]
                while queue:
                    cur = queue.pop()
                    for child in children_by_parent_mac.get(cur, ()):
                        if child not in pids:
                            pids.add(child)
                            queue.append(child)
        except (OSError, subprocess.SubprocessError):
            pass
    return pids


def _check_loopback_port_owner(port: int, expected_pid: int) -> bool | None:
    """Confirm via OS socket tables whether ``expected_pid`` (or a child) listens on ``port``.

    Returns ``True`` if owned by ``expected_pid``'s process tree, ``False`` if a foreign
    process owns the listening socket on ``port``, or ``None`` if OS inspection is unavailable.
    """
    if port <= 0 or expected_pid <= 0:
        return None
    allowed_pids = _process_tree_pids(expected_pid)

    if os.name == "nt":
        try:
            from ctypes import wintypes

            class _MIB_TCPROW_OWNER_PID(ctypes.Structure):
                _fields_ = [
                    ("dwState", wintypes.DWORD),
                    ("dwLocalAddr", wintypes.DWORD),
                    ("dwLocalPort", wintypes.DWORD),
                    ("dwRemoteAddr", wintypes.DWORD),
                    ("dwRemotePort", wintypes.DWORD),
                    ("dwOwningPid", wintypes.DWORD),
                ]

            iphlpapi = ctypes.windll.iphlpapi
            iphlpapi.GetExtendedTcpTable.argtypes = [
                wintypes.LPVOID,
                ctypes.POINTER(wintypes.DWORD),
                wintypes.BOOL,
                wintypes.ULONG,
                ctypes.c_int,
                wintypes.ULONG,
            ]
            iphlpapi.GetExtendedTcpTable.restype = wintypes.DWORD

            # AF_INET = 2; TCP_TABLE_OWNER_PID_LISTENER = 3; ERROR_INSUFFICIENT_BUFFER = 122
            buf_size = wintypes.DWORD(0)
            rc = iphlpapi.GetExtendedTcpTable(None, ctypes.byref(buf_size), False, 2, 3, 0)
            if rc not in (0, 122) or buf_size.value < 4:
                return None
            buf = ctypes.create_string_buffer(buf_size.value)
            rc = iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(buf_size), False, 2, 3, 0)
            if rc != 0:
                return None
            num_entries = struct.unpack_from("<I", buf.raw, 0)[0]
            row_size = ctypes.sizeof(_MIB_TCPROW_OWNER_PID)
            owners: set[int] = set()
            for idx in range(num_entries):
                offset = 4 + idx * row_size
                if offset + row_size > buf_size.value:
                    break
                row = _MIB_TCPROW_OWNER_PID.from_buffer_copy(buf.raw, offset)
                if row.dwState != 2:  # MIB_TCP_STATE_LISTEN
                    continue
                local_port = socket.ntohs(row.dwLocalPort & 0xFFFF)
                if local_port != port:
                    continue
                local_ip = socket.inet_ntoa(struct.pack("<I", row.dwLocalAddr))
                if local_ip in ("127.0.0.1", "0.0.0.0"):
                    owners.add(int(row.dwOwningPid))
            if not owners:
                return None
            return bool(owners & allowed_pids)
        except Exception:  # noqa: BLE001
            return None

    if sys.platform.startswith("linux"):
        try:
            inodes: set[str] = set()
            hex_port = f"{port:04X}"
            for proc_net_path, valid_addrs in (
                (Path("/proc/net/tcp"), ("0100007F", "00000000")),
                (
                    Path("/proc/net/tcp6"),
                    (
                        "0000000000000000FFFF00000100007F",
                        "00000000000000000000000000000000",
                    ),
                ),
            ):
                if not proc_net_path.is_file():
                    continue
                lines = proc_net_path.read_text(encoding="ascii", errors="ignore").splitlines()[1:]
                for line in lines:
                    cols = line.split()
                    if len(cols) < 10 or cols[3] != "0A":  # TCP_LISTEN
                        continue
                    addr_hex, _, port_hex = cols[1].partition(":")
                    if port_hex.upper() == hex_port and addr_hex.upper() in valid_addrs:
                        inodes.add(cols[9])
            if not inodes:
                return None
            for pid in allowed_pids:
                fd_dir = Path(f"/proc/{pid}/fd")
                try:
                    for fd_entry in fd_dir.iterdir():
                        try:
                            target = os.readlink(fd_entry)
                        except OSError:
                            continue
                        if target.startswith("socket:[") and target.endswith("]"):
                            if target[8:-1] in inodes:
                                return True
                except OSError:
                    continue
            return False
        except OSError:
            return None

    if sys.platform == "darwin":
        lsof_bin = shutil.which("lsof") or ("/usr/sbin/lsof" if Path("/usr/sbin/lsof").is_file() else None)
        if not lsof_bin:
            return None
        try:
            proc = subprocess.run(
                [lsof_bin, "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode not in (0, 1):
                return None
            owners_mac: set[int] = set()
            for line in proc.stdout.splitlines():
                line = line.strip()
                if line.isdigit():
                    owners_mac.add(int(line))
            if not owners_mac:
                return None
            return bool(owners_mac & allowed_pids)
        except (OSError, subprocess.SubprocessError):
            return None

    return None


def _verify_session_ownership(
    port: int,
    session_key: str,
    timeout: float = 1.5,
    *,
    expected_pid: int | None = None,
) -> str:
    """Verify the server listening on ``port`` belongs to this session's ``LLAMA_API_KEY``.

    Returns ``'ok'``, ``'loading'``, ``'mismatch'``, or ``'down'``.
    Checks OS-level listening-port PID ownership (when supported) and challenges with a
    decoy Bearer token before ever sending ``session_key``, then requires an OpenAI-shaped
    ``/v1/models`` JSON payload (``{"data": [...]}``).
    """
    if expected_pid is not None:
        pid_ok = _check_loopback_port_owner(port, expected_pid)
        if pid_ok is False:
            return "mismatch"

    decoy_status, _ = _probe_models_request(
        port,
        f"Bearer invalid-{secrets.token_hex(8)}",
        timeout=timeout,
    )
    if decoy_status is None:
        return "down"
    if decoy_status == 503:
        return "loading"
    if decoy_status not in (401, 403):
        return "mismatch"

    real_status, real_body = _probe_models_request(
        port,
        f"Bearer {session_key}",
        timeout=timeout,
    )
    if real_status is None:
        return "down"
    if real_status == 503:
        return "loading"
    if real_status != 200:
        return "mismatch"
    if not real_body:
        return "mismatch"
    try:
        parsed = json.loads(real_body.decode("utf-8", errors="replace"))
    except ValueError:
        return "mismatch"
    if not isinstance(parsed, dict) or not isinstance(parsed.get("data"), list):
        return "mismatch"
    return "ok"


def _is_port_bind_collision(tail: list[str]) -> bool:
    for line in tail:
        lower = line.lower()
        if any(pat in lower for pat in _BIND_COLLISION_PATTERNS):
            return True
    return False


_CHILD_ENV_EXACT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "TMP",
        "TEMP",
        "TMPDIR",
        "SYSTEMROOT",
        "WINDIR",
        "SYSTEMDRIVE",
        "COMSPEC",
        "NUMBER_OF_PROCESSORS",
        "PROCESSOR_ARCHITECTURE",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "XDG_CACHE_HOME",
        "XDG_RUNTIME_DIR",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "DYLD_FALLBACK_LIBRARY_PATH",
        "VULKAN_SDK",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
    }
)
_CHILD_ENV_PREFIX_ALLOWLIST: tuple[str, ...] = (
    "LC_",
    "VK_",
    "GGML_",
    "LLAMA_",
    "METAL_",
    "MTL_",
)
_TEST_HARNESS_ENV_PREFIXES: tuple[str, ...] = ("MOCK_LLAMA_", "PYTHON")


def _build_llama_child_env(
    session_key: str,
    *,
    base_env: Mapping[str, str] | None = None,
    include_test_harness_env: bool = False,
) -> dict[str, str]:
    """Construct a least-privilege environment for the managed ``llama-server`` child."""
    src = os.environ if base_env is None else base_env
    child_env: dict[str, str] = {}
    for key, value in src.items():
        upper = key.upper()
        if (
            upper in _CHILD_ENV_EXACT_ALLOWLIST
            or upper.startswith(_CHILD_ENV_PREFIX_ALLOWLIST)
            or (include_test_harness_env and upper.startswith(_TEST_HARNESS_ENV_PREFIXES))
        ):
            child_env[key] = value
    # Always override LLAMA_API_KEY with the freshly generated per-session token.
    for existing in [k for k in child_env if k.upper() == "LLAMA_API_KEY"]:
        del child_env[existing]
    child_env["LLAMA_API_KEY"] = session_key
    return child_env


class LocalAIManager:
    """Thread-safe lifecycle controller for a single managed ``llama-server`` subprocess."""

    def __init__(
        self,
        config: LocalAIConfig,
        *,
        _provision_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._provision_fn = _provision_fn
        self._configured, self._unavailability_reason = config.availability()
        self._lock = RLock()
        self._log_lock = Lock()
        self._log_ring: deque[str] = deque(maxlen=_RING_BUFFER_LINES)
        self._state: str = "stopped" if self._configured else "unavailable"
        self._error: str | None = None
        self._error_code: str | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._job_handle: Any = None
        self._port: int | None = None
        self._session_key: str | None = None
        self._reader_thread: Thread | None = None
        self._owner_thread: Thread | None = None
        self._startup_thread: Thread | None = None
        self._ready_event = Event()
        self._stop_done = Event()
        self._stop_done.set()
        self._provision_thread: Thread | None = None
        self._provision_cancel: Event | None = None
        self._provision_done = Event()
        self._provision_done.set()
        self._provisioning: dict[str, Any] | None = None
        self._generation = 0
        self._last_activity = 0.0
        self._idle_timer: Timer | None = None

    @property
    def configured(self) -> bool:
        return self._configured

    def _append_log_line(self, raw_line: bytes) -> None:
        text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if not text:
            return
        if len(text) > _MAX_LOG_LINE_CHARS:
            text = text[: _MAX_LOG_LINE_CHARS - 3] + "..."
        with self._log_lock:
            self._log_ring.append(text)

    def _stderr_tail(self, limit: int = _STATUS_TAIL_LINES) -> list[str]:
        with self._log_lock:
            if not self._log_ring:
                return []
            return list(self._log_ring)[-limit:]

    def _drain_pipe(self, pipe: Any) -> None:
        try:
            while True:
                line = pipe.readline()
                if not line:
                    break
                self._append_log_line(line)
        except (OSError, ValueError):
            pass
        finally:
            try:
                pipe.close()
            except Exception:  # noqa: BLE001
                pass

    def _reconcile_live_process_locked(self) -> None:
        """Detect unexpected mid-session crashes (e.g., OOM) and isolate the fault."""
        if self._state == "ready" and self._proc is not None:
            rc = self._proc.poll()
            if rc is not None:
                self._cancel_idle_timer_locked()
                reader = self._reader_thread
                if reader is not None and reader.is_alive():
                    reader.join(timeout=0.3)
                tail = self._stderr_tail(3)
                detail = f": {tail[-1]}" if tail else ""
                self._state = "error"
                self._error = f"llama-server exited unexpectedly (code {rc}){detail}"
                self._proc = None
                self._port = None
                self._session_key = None
                self._reader_thread = None
                self._owner_thread = None
                job = self._job_handle
                self._job_handle = None
                _close_windows_job_object(job)

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _arm_idle_watchdog_locked(self, gen: int) -> None:
        self._cancel_idle_timer_locked()
        idle_limit = self.config.idle_timeout
        if idle_limit is None or idle_limit <= 0:
            return

        def _check_idle() -> None:
            should_stop = False
            with self._lock:
                if self._generation != gen or self._state != "ready":
                    return
                elapsed = time.monotonic() - self._last_activity
                if elapsed >= idle_limit:
                    should_stop = True
                else:
                    remaining = max(0.05, idle_limit - elapsed)
                    self._idle_timer = Timer(remaining, _check_idle)
                    self._idle_timer.daemon = True
                    self._idle_timer.start()
            if should_stop:
                self._stop_if_generation(gen)

        self._idle_timer = Timer(idle_limit, _check_idle)
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def touch(self) -> None:
        """Record sidecar inference activity to reset the idle-timeout clock."""
        with self._lock:
            if self._state == "ready":
                self._last_activity = time.monotonic()

    def is_ready(self) -> bool:
        with self._lock:
            self._reconcile_live_process_locked()
            return (
                self._state == "ready"
                and self._port is not None
                and self._session_key is not None
            )

    def active_endpoint(self, *, touch: bool = True) -> tuple[str, str, str] | None:
        """Return ``(base_url, api_key, model_name)`` if ready, else ``None``."""
        with self._lock:
            self._reconcile_live_process_locked()
            if self._state != "ready" or self._port is None or not self._session_key:
                return None
            if touch:
                self._last_activity = time.monotonic()
            return (
                f"http://127.0.0.1:{self._port}/v1",
                self._session_key,
                self.config.model_name or "local-4b",
            )

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            self._reconcile_live_process_locked()
            tail = self._stderr_tail() if self._state == "error" else []
            can_provision = (not self._configured) and self._state not in (
                "starting",
                "ready",
                "stopping",
                "downloading_binary",
                "downloading_model",
            )
            return {
                "state": self._state,
                "configured": self._configured,
                "reason": self._unavailability_reason if not self._configured else None,
                "model_name": self.config.model_name or None,
                "ctx_size": self.config.ctx_size,
                "idle_timeout": self.config.idle_timeout,
                "port": self._port if self._state in ("starting", "ready") else None,
                "error": self._error,
                "error_code": self._error_code,
                "stderr_tail": tail,
                "starter_model": DEFAULT_STARTER_MODEL,
                "can_provision": can_provision,
                "provisioning": dict(self._provisioning) if self._provisioning is not None else None,
            }

    def reconfigure(self, new_config: LocalAIConfig) -> dict[str, Any]:
        """Thread-safely replace `self.config` when idle and recompute availability."""
        with self._lock:
            self._reconcile_live_process_locked()
            if self._state in (
                "downloading_binary",
                "downloading_model",
                "starting",
                "ready",
                "stopping",
            ) or (self._provision_thread is not None and self._provision_thread.is_alive()):
                raise RuntimeError(
                    f"Cannot reconfigure LocalAIManager while active (state={self._state!r})."
                )
            self.config = new_config
            self._configured, self._unavailability_reason = new_config.availability()
            if self._state in ("unavailable", "stopped", "error"):
                self._state = "stopped" if self._configured else "unavailable"
                self._error = None
                self._error_code = None
            return self.status_dict()

    def start_provision_async(
        self,
        *,
        auto_start: bool = True,
        cleanup_part_on_cancel: bool = False,
        provision_kwargs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Idempotently download missing `llama-server`/GGUF in the background and boot ready."""
        with self._lock:
            self._reconcile_live_process_locked()
            if self._state in ("downloading_binary", "downloading_model", "starting", "ready"):
                return self.status_dict()
            if self._provision_thread is not None and self._provision_thread.is_alive():
                self._error = "Previous local AI setup is still shutting down; please retry shortly."
                self._error_code = "provision_busy"
                return self.status_dict()
            if self._configured:
                return self.start_async() if auto_start else self.status_dict()

            self._generation += 1
            gen = self._generation
            cancel_ev = Event()
            done_ev = Event()
            self._provision_cancel = cancel_ev
            self._provision_done = done_ev
            self._error = None
            self._error_code = None

            has_bin = self.config.binary_path is not None and self.config.binary_path.is_file()
            initial_phase = "downloading_model" if has_bin else "downloading_binary"
            self._state = initial_phase
            self._provisioning = {
                "active": True,
                "phase": initial_phase,
                "asset_name": "",
                "bytes_downloaded": 0,
                "total_bytes": None,
                "percent": None,
                "speed_mbps": 0.0,
                "detail": "Preparing local 4B AI setup...",
                "cancellable": True,
            }

            worker = Thread(
                target=self._run_provision,
                args=(gen, cancel_ev, done_ev, auto_start, cleanup_part_on_cancel, dict(provision_kwargs or {})),
                name=f"spacelang-local-ai-provision-{gen}",
                daemon=True,
            )
            self._provision_thread = worker
            worker.start()
            return self.status_dict()

    def _run_provision(
        self,
        gen: int,
        cancel_ev: Event,
        done_ev: Event,
        auto_start: bool,
        cleanup_part_on_cancel: bool,
        extra_kwargs: dict[str, Any],
    ) -> None:
        from .local_llm_provisioner import ProvisionCancelled, ProvisionError, provision_local_ai

        provision_fn = self._provision_fn or provision_local_ai

        def _on_progress(phase: str, info: dict[str, Any]) -> None:
            with self._lock:
                if self._generation != gen or cancel_ev.is_set():
                    return
                if phase in ("downloading_binary", "downloading_model"):
                    self._state = phase
                self._provisioning = {
                    "active": True,
                    "phase": phase,
                    "asset_name": str(info.get("asset_name") or ""),
                    "bytes_downloaded": int(info.get("bytes_downloaded") or 0),
                    "total_bytes": info.get("total_bytes"),
                    "percent": info.get("percent"),
                    "speed_mbps": float(info.get("speed_mbps") or 0.0),
                    "detail": str(info.get("detail") or ""),
                    "cancellable": True,
                }

        try:
            call_kwargs: dict[str, Any] = {
                "existing_model_path": self.config.model_path,
                "existing_binary_path": self.config.binary_path,
                "cancel_event": cancel_ev,
                "cleanup_part_on_cancel": cleanup_part_on_cancel,
                "progress_cb": _on_progress,
                **extra_kwargs,
            }
            result = provision_fn(**call_kwargs)
            with self._lock:
                if self._generation != gen or cancel_ev.is_set():
                    return
                updated = LocalAIConfig(
                    enabled=self.config.enabled,
                    model_path=result.model_path,
                    binary_path=result.binary_path,
                    ctx_size=self.config.ctx_size,
                    idle_timeout=self.config.idle_timeout,
                    startup_timeout=self.config.startup_timeout,
                    _launcher_prefix=self.config._launcher_prefix,
                )
                self.config = updated
                self._configured, self._unavailability_reason = updated.availability()
                self._provisioning = None
                self._error = None
                self._error_code = None
                self._state = "stopped" if self._configured else "unavailable"
                if auto_start and self._configured:
                    self.start_async()
        except ProvisionCancelled:
            with self._lock:
                if self._generation == gen:
                    self._provisioning = None
                    self._error = None
                    self._error_code = None
                    self._state = "stopped" if self._configured else "unavailable"
        except ProvisionError as exc:
            with self._lock:
                if self._generation == gen:
                    self._provisioning = None
                    self._state = "error"
                    self._error = exc.message
                    self._error_code = exc.code
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                if self._generation == gen:
                    self._provisioning = None
                    self._state = "error"
                    self._error = f"Local AI setup failed: {exc}"
                    self._error_code = "provision_failed"
        finally:
            with self._lock:
                if self._provision_cancel is cancel_ev:
                    self._provision_cancel = None
            done_ev.set()

    def cancel_provision(self, *, wait: bool = True, timeout: float = 5.0) -> dict[str, Any]:
        """Cancel any active provisioning download cleanly."""
        done_ev: Event | None = None
        worker: Thread | None = None
        with self._lock:
            if self._provision_cancel is not None:
                self._provision_cancel.set()
                done_ev = self._provision_done
                worker = self._provision_thread
        if wait and done_ev is not None:
            finished = done_ev.wait(timeout=max(0.1, float(timeout)))
            if finished and worker is not None and worker.is_alive():
                worker.join(timeout=0.5)
        with self._lock:
            if self._state in ("downloading_binary", "downloading_model"):
                self._generation += 1
                self._provisioning = None
                self._error = None
                self._error_code = None
                self._state = "stopped" if self._configured else "unavailable"
            return self.status_dict()

    def _spawn_process_on_port(
        self,
        gen: int,
        port: int,
        session_key: str,
    ) -> tuple[subprocess.Popen[bytes] | None, Any, Thread | None, Thread | None, str | None]:
        assert self.config.binary_path is not None
        assert self.config.model_path is not None
        cmd = [
            *self.config._launcher_prefix,
            str(self.config.binary_path),
            "--model",
            str(self.config.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--ctx-size",
            str(self.config.ctx_size),
            "--jinja",
        ]
        child_env = _build_llama_child_env(
            session_key,
            include_test_harness_env=bool(self.config._launcher_prefix),
        )
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
            "env": child_env,
            "close_fds": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            preexec = _linux_pdeathsig_preexec()
            if preexec is not None:
                popen_kwargs["preexec_fn"] = preexec

        spawn_done = Event()
        spawn_abandoned = Event()
        spawn_result: list[Any] = [None, None]

        def _spawn_and_reap() -> None:
            try:
                spawned = subprocess.Popen(cmd, **popen_kwargs)
            except OSError as exc:
                spawn_result[1] = exc
                spawn_done.set()
                return
            if spawn_abandoned.is_set():
                self._terminate_process(spawned, None, None)
                spawn_done.set()
                return
            spawn_result[0] = spawned
            spawn_done.set()
            # Stay alive for the lifetime of `llama-server` so Linux `PR_SET_PDEATHSIG`
            # (which tracks the spawning thread TID, not the parent PID) only fires if
            # the OPT_SP process itself dies abruptly.
            try:
                spawned.wait()
            except OSError:
                pass

        owner = Thread(
            target=_spawn_and_reap,
            name=f"spacelang-local-ai-owner-{gen}",
            daemon=True,
        )
        owner.start()
        completed = spawn_done.wait(timeout=15.0)
        if not completed:
            spawn_abandoned.set()
        proc, spawn_err = spawn_result[0], spawn_result[1]
        if not completed and proc is not None:
            self._terminate_process(proc, None, None)
            proc = None
        if spawn_err is not None or proc is None:
            return None, None, None, None, f"Failed to spawn llama-server: {spawn_err or 'spawn timed out'}"

        job = _attach_windows_job_object(proc)
        reader = Thread(
            target=self._drain_pipe,
            args=(proc.stdout,),
            name=f"spacelang-local-ai-log-{gen}",
            daemon=True,
        )
        reader.start()
        return proc, job, owner, reader, None

    def start_async(self) -> dict[str, Any]:
        """Idempotently begin starting ``llama-server`` in the background without holding ``_lock`` across spawn."""
        old_job = None
        with self._lock:
            self._reconcile_live_process_locked()
            if not self._configured:
                return self.status_dict()
            # Single-flight guard: never launch a duplicate sidecar while starting (including
            # during port-collision retries when `_proc` is transiently None) or provisioning.
            if self._state in ("starting", "downloading_binary", "downloading_model"):
                return self.status_dict()
            if self._state == "ready" and self._proc is not None and self._proc.poll() is None:
                return self.status_dict()

            old_job = self._job_handle
            self._job_handle = None
            self._cancel_idle_timer_locked()
            with self._log_lock:
                self._log_ring.clear()

            self._generation += 1
            gen = self._generation
            self._proc = None
            self._owner_thread = None
            self._reader_thread = None
            self._port = None
            self._session_key = None
            self._state = "starting"
            self._error = None
            self._error_code = None
            self._ready_event = Event()

            poller = Thread(
                target=self._start_and_poll,
                args=(gen,),
                name=f"spacelang-local-ai-health-{gen}",
                daemon=True,
            )
            self._startup_thread = poller
            snapshot = self.status_dict()
            poller.start()

        _close_windows_job_object(old_job)
        return snapshot

    def start(self, *, wait: bool = True, timeout: float | None = None) -> dict[str, Any]:
        status = self.start_async()
        if not wait or status["state"] != "starting":
            return status
        wait_limit = self.config.startup_timeout + 2.0 if timeout is None else max(0.1, float(timeout))
        ev = self._ready_event
        ev.wait(timeout=wait_limit)
        return self.status_dict()

    def _detach_attempt_handles_locked(self) -> tuple[Any, Thread | None, Thread | None]:
        old_job = self._job_handle
        old_reader = self._reader_thread
        old_owner = self._owner_thread
        self._proc = None
        self._job_handle = None
        self._reader_thread = None
        self._owner_thread = None
        self._port = None
        self._session_key = None
        return old_job, old_reader, old_owner

    def _start_and_poll(self, gen: int) -> None:
        deadline = time.monotonic() + self.config.startup_timeout
        active_proc: subprocess.Popen[bytes] | None = None
        try:
            for attempt in range(1, _MAX_PORT_RETRIES + 1):
                with self._lock:
                    if self._generation != gen:
                        self._ready_event.set()
                        return
                with self._log_lock:
                    self._log_ring.clear()
                port = _pick_free_loopback_port()
                session_key = secrets.token_urlsafe(24)

                # Spawn strictly outside `self._lock` so status polls and stop() never block.
                proc, job, owner, reader, spawn_error = self._spawn_process_on_port(
                    gen,
                    port,
                    session_key,
                )
                if spawn_error is not None or proc is None:
                    self._fail_generation(gen, None, spawn_error or "Failed to spawn llama-server")
                    return

                cancelled_during_spawn = False
                with self._lock:
                    if self._generation != gen:
                        cancelled_during_spawn = True
                    else:
                        self._proc = proc
                        self._job_handle = job
                        self._owner_thread = owner
                        self._reader_thread = reader
                        self._port = port
                        self._session_key = session_key
                        active_proc = proc
                if cancelled_during_spawn:
                    self._terminate_process(proc, reader, job, owner)
                    return

                retry_next_port = False
                while time.monotonic() < deadline:
                    with self._lock:
                        if self._generation != gen:
                            self._ready_event.set()
                            return
                        cur_reader = self._reader_thread

                    rc = proc.poll()
                    if rc is not None:
                        if cur_reader is not None and cur_reader.is_alive():
                            cur_reader.join(timeout=0.5)
                        tail = self._stderr_tail(10)
                        if attempt < _MAX_PORT_RETRIES and _is_port_bind_collision(tail):
                            with self._lock:
                                if self._generation != gen:
                                    self._ready_event.set()
                                    return
                                old_job, old_reader, old_owner = self._detach_attempt_handles_locked()
                            self._terminate_process(proc, old_reader, old_job, old_owner)
                            active_proc = None
                            retry_next_port = True
                            break
                        detail = f": {tail[-1]}" if tail else ""
                        self._fail_generation(gen, proc, f"llama-server exited with code {rc}{detail}")
                        return

                    probe = _probe_health(port)
                    if probe == "ok":
                        # Confirm our spawned child is still alive, owns this loopback port at OS level,
                        # and proves knowledge of our per-session LLAMA_API_KEY via /v1/models.
                        ownership = (
                            "mismatch"
                            if proc.poll() is not None
                            else _verify_session_ownership(port, session_key, expected_pid=proc.pid)
                        )
                        if ownership == "ok" and proc.poll() is None:
                            with self._lock:
                                if self._generation != gen:
                                    self._ready_event.set()
                                    return
                                self._state = "ready"
                                self._error = None
                                self._last_activity = time.monotonic()
                                self._arm_idle_watchdog_locked(gen)
                                self._ready_event.set()
                            return
                        if ownership == "mismatch":
                            if attempt < _MAX_PORT_RETRIES:
                                with self._lock:
                                    if self._generation != gen:
                                        self._ready_event.set()
                                        return
                                    old_job, old_reader, old_owner = self._detach_attempt_handles_locked()
                                self._terminate_process(proc, old_reader, old_job, old_owner)
                                active_proc = None
                                retry_next_port = True
                                break
                            self._fail_generation(
                                gen,
                                proc,
                                f"Port {port} answered by an unrecognized local server (session verification failed)",
                            )
                            return
                    time.sleep(_HEALTH_POLL_INTERVAL)

                if not retry_next_port:
                    self._fail_generation(
                        gen,
                        proc,
                        f"llama-server did not become ready within {int(self.config.startup_timeout)}s",
                    )
                    return

            self._fail_generation(
                gen,
                active_proc,
                f"llama-server did not become ready within {int(self.config.startup_timeout)}s",
            )
        except Exception as exc:  # noqa: BLE001
            self._fail_generation(gen, active_proc, f"llama-server health poller failed: {exc}")

    def _fail_generation(self, gen: int, proc: subprocess.Popen[bytes] | None, message: str) -> None:
        job = None
        reader = None
        owner = None
        with self._lock:
            if self._generation != gen:
                self._ready_event.set()
                return
            self._cancel_idle_timer_locked()
            self._state = "error"
            self._error = message
            self._proc = None
            self._port = None
            self._session_key = None
            job = self._job_handle
            self._job_handle = None
            reader = self._reader_thread
            self._reader_thread = None
            owner = self._owner_thread
            self._owner_thread = None
            self._ready_event.set()
        if proc is not None:
            self._terminate_process(proc, reader, job, owner)
        else:
            _close_windows_job_object(job)

    def _stop_internal(self, expected_gen: int | None = None) -> None:
        proc = None
        reader = None
        owner = None
        job = None
        stop_gen = 0
        stop_done: Event | None = None
        pending_stop: Event | None = None
        provision_done: Event | None = None
        with self._lock:
            if expected_gen is not None and self._generation != expected_gen:
                return
            if self._provision_cancel is not None:
                self._provision_cancel.set()
                provision_done = self._provision_done
                self._provisioning = None
            if self._proc is None and self._state == "stopping" and not self._stop_done.is_set():
                pending_stop = self._stop_done
            else:
                self._generation += 1
                stop_gen = self._generation
                self._cancel_idle_timer_locked()
                proc = self._proc
                reader = self._reader_thread
                owner = self._owner_thread
                job = self._job_handle
                self._proc = None
                self._reader_thread = None
                self._owner_thread = None
                self._job_handle = None
                self._port = None
                self._session_key = None
                self._error = None
                self._error_code = None
                self._provisioning = None
                if proc is not None:
                    self._state = "stopping"
                    stop_done = Event()
                    self._stop_done = stop_done
                else:
                    self._state = "stopped" if self._configured else "unavailable"
                self._ready_event.set()
        if provision_done is not None:
            provision_done.wait(timeout=3.0)
        if pending_stop is not None:
            pending_stop.wait(timeout=8.0)
            return
        if proc is not None:
            try:
                self._terminate_process(proc, reader, job, owner)
            finally:
                with self._lock:
                    if self._generation == stop_gen:
                        self._state = "stopped" if self._configured else "unavailable"
                    if stop_done is not None:
                        stop_done.set()
        else:
            _close_windows_job_object(job)

    def _stop_if_generation(self, expected_gen: int) -> None:
        self._stop_internal(expected_gen=expected_gen)

    def stop(self) -> dict[str, Any]:
        """Idempotently stop any running or starting ``llama-server`` and reclaim VRAM."""
        self._stop_internal(expected_gen=None)
        return self.status_dict()

    @staticmethod
    def _terminate_process(
        proc: subprocess.Popen[bytes],
        reader: Thread | None,
        job: Any,
        owner: Thread | None = None,
    ) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:  # noqa: BLE001
                    pass
            if reader is not None and reader.is_alive():
                reader.join(timeout=1.0)
            if owner is not None and owner.is_alive():
                owner.join(timeout=1.0)
            _close_windows_job_object(job)


__all__ = [
    "DEFAULT_CTX_SIZE",
    "DEFAULT_STARTER_MODEL",
    "DEFAULT_STARTUP_TIMEOUT",
    "ENV_BIN",
    "ENV_CONFIG",
    "ENV_CTX_SIZE",
    "ENV_IDLE_TIMEOUT",
    "ENV_MODEL",
    "LocalAIConfig",
    "LocalAIManager",
    "resolve_local_ai_config",
]
