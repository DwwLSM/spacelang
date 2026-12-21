"""On-demand C++20 compiler & ctypes loader for `training/_near_dedup.cpp`.

Compiles `training/_near_dedup.cpp` once into a cached shared library under
`training/.cache/` (keyed by source SHA-256, OS, and machine arch) using `$CXX`,
`g++`, `clang++`, or Windows MSVC `cl`. Falls back cleanly to `None` whenever no
compiler is available or compilation fails so callers drop gracefully to Python.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tempfile
import threading
from typing import Any

_EXPECTED_ABI_VERSION = 1
_TRAINING_DIR = Path(__file__).resolve().parent
_SOURCE_PATH = _TRAINING_DIR / "_near_dedup.cpp"
_CACHE_DIR = _TRAINING_DIR / ".cache"

_LOAD_LOCK = threading.Lock()
_LOADED_ATTEMPTED = False
_LOADED_LIB: ctypes.CDLL | None = None
_DLL_DIR_HANDLES: list[Any] = []


def _shared_lib_suffix() -> str:
    if os.name == "nt":
        return ".dll"
    if platform.system() == "Darwin":
        return ".dylib"
    return ".so"


def _discover_compiler() -> tuple[str, list[str], Path | None] | None:
    """Return `(kind, argv_prefix, bin_dir)` where kind is `'gnu'` or `'msvc'`."""
    env_cxx = os.environ.get("CXX", "").strip()
    candidates: list[list[str]] = []
    if env_cxx:
        try:
            parts = shlex.split(env_cxx, posix=(os.name != "nt"))
        except ValueError:
            parts = [env_cxx]
        if parts:
            parts[0] = parts[0].strip('"').strip("'")
            candidates.append(parts)

    default_names = ("g++", "clang++", "cl") if os.name == "nt" else ("g++", "clang++", "c++")
    for name in default_names:
        candidates.append([name])

    for argv in candidates:
        exe = argv[0]
        resolved = Path(exe) if Path(exe).is_file() else None
        if resolved is None:
            hit = shutil.which(exe)
            if hit:
                resolved = Path(hit)
        if resolved is None:
            continue
        stem = resolved.stem.lower()
        kind = "msvc" if stem in ("cl", "clang-cl") else "gnu"
        return kind, [str(resolved), *argv[1:]], resolved.parent
    return None


def _configure_cdll(lib: ctypes.CDLL) -> ctypes.CDLL | None:
    try:
        lib.nd_abi_version.argtypes = []
        lib.nd_abi_version.restype = ctypes.c_uint32

        if int(lib.nd_abi_version()) != _EXPECTED_ABI_VERSION:
            return None

        lib.nd_create.argtypes = [
            ctypes.c_double,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        lib.nd_create.restype = ctypes.c_void_p

        lib.nd_destroy.argtypes = [ctypes.c_void_p]
        lib.nd_destroy.restype = None

        lib.nd_is_duplicate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.nd_is_duplicate.restype = ctypes.c_int32

        lib.nd_add.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.nd_add.restype = ctypes.c_int32

        lib.nd_len.argtypes = [ctypes.c_void_p]
        lib.nd_len.restype = ctypes.c_uint64
        return lib
    except (AttributeError, OSError, ValueError):
        return None


def _try_load_cdll(lib_path: Path, compiler_dir: Path | None = None) -> ctypes.CDLL | None:
    if os.name == "nt" and compiler_dir is not None and hasattr(os, "add_dll_directory"):
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(compiler_dir)))
        except OSError:
            pass
    try:
        lib = ctypes.CDLL(str(lib_path))
    except OSError:
        return None
    return _configure_cdll(lib)


def _compile_shared_lib(target_path: Path, kind: str, argv_prefix: list[str]) -> bool:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = target_path.suffix
    tmp_path = target_path.with_name(f"{target_path.stem}.tmp.{os.getpid()}{suffix}")

    try:
        if kind == "msvc":
            with tempfile.TemporaryDirectory(prefix="nd_build_") as stage:
                stage_dir = Path(stage)
                staged_dll = stage_dir / f"near_dedup{suffix}"
                cmd = [
                    *argv_prefix,
                    "/nologo",
                    "/O2",
                    "/std:c++20",
                    "/EHsc",
                    "/LD",
                    str(_SOURCE_PATH),
                    f"/Fe:{staged_dll}",
                    f"/Fo:{stage_dir}\\",
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=str(stage_dir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=90,
                    check=False,
                )
                if proc.returncode != 0 or not staged_dll.is_file():
                    return False
                shutil.copy2(staged_dll, tmp_path)
        else:
            cmd = [
                *argv_prefix,
                "-O3",
                "-std=c++20",
                "-shared",
            ]
            if os.name != "nt":
                cmd.append("-fPIC")
            else:
                cmd.extend(["-static-libgcc", "-static-libstdc++"])
            cmd.extend([str(_SOURCE_PATH), "-o", str(tmp_path)])
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
                check=False,
            )
            if proc.returncode != 0 or not tmp_path.is_file():
                tmp_path.unlink(missing_ok=True)
                return False

        os.replace(tmp_path, target_path)
        return True
    except (OSError, subprocess.SubprocessError):
        tmp_path.unlink(missing_ok=True)
        return False


def load_native_near_dedup(*, force_reload: bool = False) -> ctypes.CDLL | None:
    """Return the loaded C++20 `NearDedupIndex` ctypes library, or `None` on fallback."""
    global _LOADED_ATTEMPTED, _LOADED_LIB
    with _LOAD_LOCK:
        if _LOADED_ATTEMPTED and not force_reload:
            return _LOADED_LIB

        _LOADED_ATTEMPTED = True
        _LOADED_LIB = None

        if not _SOURCE_PATH.is_file():
            return None

        src_hash = hashlib.sha256(_SOURCE_PATH.read_bytes()).hexdigest()[:12]
        sys_tag = platform.system().lower() or os.name
        arch_tag = (platform.machine() or "unknown").lower()
        cache_name = f"near_dedup_abi{_EXPECTED_ABI_VERSION}_{src_hash}_{sys_tag}_{arch_tag}{_shared_lib_suffix()}"
        cache_path = _CACHE_DIR / cache_name

        # Fast path: reuse existing cached binary without invoking the compiler.
        if cache_path.is_file():
            loaded = _try_load_cdll(cache_path)
            if loaded is not None:
                _LOADED_LIB = loaded
                return _LOADED_LIB

        compiler = _discover_compiler()
        if compiler is None:
            return None
        kind, argv_prefix, bin_dir = compiler

        # On Windows MinGW, retry loading an already-cached DLL once compiler_dir is registered.
        if cache_path.is_file():
            loaded = _try_load_cdll(cache_path, compiler_dir=bin_dir)
            if loaded is not None:
                _LOADED_LIB = loaded
                return _LOADED_LIB

        if not _compile_shared_lib(cache_path, kind, argv_prefix):
            return None

        _LOADED_LIB = _try_load_cdll(cache_path, compiler_dir=bin_dir)
        return _LOADED_LIB
