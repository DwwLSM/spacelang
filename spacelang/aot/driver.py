"""C++ compiler discovery and invocation driver for SpaceLang AOT."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from typing import Any

from ..ir import Program
from ..peephole import optimize as optimize_program
from .cfg_ir import AOTError, lower_program_to_mid_ir
from .codegen_cpp import CodegenResult, emit_cpp_from_mid, sanitize_module_name
from .types import ModuleTypes, ValType

_VALID_TARGETS = ("standalone", "pyext")
_VALID_INT_MODES = ("checked", "checked-i64", "fast-i64")
_VALID_STDS = ("c++20", "c++23")

_COMPILER_VERSION_CACHE: dict[tuple[str, ...], str] = {}
_LOADED_JIT_MODULES: dict[str, Any] = {}
_JIT_CACHE_LOCK = threading.RLock()
_JIT_KEY_LOCKS: dict[str, threading.RLock] = {}


def _key_lock(key: str) -> threading.RLock:
    with _JIT_CACHE_LOCK:
        lk = _JIT_KEY_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _JIT_KEY_LOCKS[key] = lk
        return lk


@dataclass(frozen=True, slots=True)
class AOTOptions:
    target: str = "standalone"
    int_mode: str = "checked"
    std: str = "c++20"
    opt_level: int = 2
    optimize_ir: bool = True
    emit_cpp_path: Path | None = None
    output_path: Path | None = None
    module_name: str | None = None
    cxx: str | None = None


@dataclass(slots=True)
class AOTResult:
    target: str
    int_mode: str
    std: str
    cpp_path: Path | None
    output_path: Path | None
    module_name: str
    cpp_source: str
    compile_seconds: float = 0.0
    compiler: str = ""
    warnings: list[str] | None = None
    unboxed_functions: int = 0
    unboxed_range_loops: int = 0
    unboxed_buf_loops: int = 0
    unboxed_lists: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "int_mode": self.int_mode,
            "std": self.std,
            "cpp_path": str(self.cpp_path) if self.cpp_path is not None else None,
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "module_name": self.module_name,
            "compile_seconds": round(self.compile_seconds, 4),
            "compiler": self.compiler,
            "warnings": self.warnings or [],
            "unboxed_functions": self.unboxed_functions,
            "unboxed_range_loops": self.unboxed_range_loops,
            "unboxed_buf_loops": self.unboxed_buf_loops,
            "unboxed_lists": self.unboxed_lists,
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _is_windows() -> bool:
    return os.name == "nt"


def _unquote_win_token(tok: str) -> str:
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
        return tok[1:-1]
    return tok


def _resolve_cxx_argv(explicit: str | None = None) -> list[str]:
    """Locate a C++ compiler invocation (`explicit`, `$CXX`, or system PATH), supporting wrapper flags."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        candidates.append(env_cxx)
    candidates.extend(["g++", "clang++", "c++", "cl"])

    is_win = _is_windows()
    for cand in candidates:
        cand_path = Path(cand)
        if cand_path.is_file():
            return [str(cand_path)]
        found = shutil.which(cand)
        if found:
            return [found]
        try:
            parts = shlex.split(cand, posix=not is_win)
        except ValueError:
            parts = []
        if is_win:
            parts = [_unquote_win_token(tok) for tok in parts]
        if parts:
            exe = parts[0]
            if Path(exe).is_file():
                return [str(Path(exe)), *parts[1:]]
            found_exe = shutil.which(exe)
            if found_exe:
                return [found_exe, *parts[1:]]
    raise AOTError("no C++ compiler found (set CXX or install g++/clang++/MSVC)")


def find_cxx_compiler(explicit: str | None = None) -> str:
    """Locate a C++ compiler binary (`explicit`, `$CXX`, or system PATH)."""
    return _resolve_cxx_argv(explicit)[0]


def _is_msvc(compiler: str) -> bool:
    name = Path(compiler).name.lower()
    return name in ("cl", "cl.exe")


def _sanitize_module_name(raw: str) -> str:
    return sanitize_module_name(raw)


def _validate_options(opts: AOTOptions) -> None:
    if opts.target not in _VALID_TARGETS:
        raise AOTError(f"unsupported target {opts.target!r}; expected one of {_VALID_TARGETS}")
    if opts.int_mode not in _VALID_INT_MODES:
        raise AOTError(f"unsupported int-mode {opts.int_mode!r}; expected one of {_VALID_INT_MODES}")
    if opts.std not in _VALID_STDS:
        raise AOTError(f"unsupported C++ standard {opts.std!r}; expected one of {_VALID_STDS}")
    if opts.opt_level not in (0, 1, 2, 3):
        raise AOTError(f"unsupported optimization level {opts.opt_level!r}; expected 0..3")


def emit_cpp(program: Program, opts: AOTOptions | None = None) -> CodegenResult:
    """Lower `program` to Mid-IR, infer types, and generate C++ source code without compiling."""
    options = opts or AOTOptions()
    _validate_options(options)
    ir_prog = optimize_program(program, constant_pool=False) if options.optimize_ir else program
    mid = lower_program_to_mid_ir(ir_prog)
    mod_name = _sanitize_module_name(options.module_name or "spacelang_aot_mod")
    return emit_cpp_from_mid(
        mid,
        target=options.target,
        int_mode=options.int_mode,
        module_name=mod_name,
    )


def _windows_mingw_static_flags(compiler: str) -> list[str]:
    if not _is_windows() or _is_msvc(compiler):
        return []
    flags = ["-static-libgcc", "-static-libstdc++"]
    comp_lower = compiler.lower()
    if "ucrt64" in comp_lower or "mingw" in comp_lower or "msys" in comp_lower:
        flags.extend(["-Wl,-Bstatic,--whole-archive", "-lwinpthread", "-Wl,--no-whole-archive,-Bdynamic"])
    return flags


def _packaged_include_dir() -> Path:
    """Return the wheel-installed `spacelang/_include` runtime header directory."""
    return Path(__file__).resolve().parents[1] / "_include"


_CPP_HEADER_SUFFIXES = frozenset({".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".ipp"})


def _discover_runtime_header_files() -> list[tuple[str, Path]]:
    """Return deterministic (display_path, path) pairs for local AOT runtime headers.

    Repository checkouts hash every discovered header under ``csrc/`` and
    ``native/`` so extracted or reorganized headers invalidate caches. Installed
    wheels fall back to every header packaged in ``spacelang/_include/``.
    """
    repo_root = _repo_root()
    csrc_dir = repo_root / "csrc"
    native_dir = repo_root / "native"
    pkg_inc = _packaged_include_dir()
    if (csrc_dir / "aot_runtime_py.hpp").is_file() or (native_dir / "aot_runtime_standalone.hpp").is_file():
        roots = [d for d in (csrc_dir, native_dir) if d.is_dir()]
    elif pkg_inc.is_dir():
        roots = [pkg_inc]
    else:
        roots = [d for d in (csrc_dir, native_dir) if d.is_dir()]
    found: dict[str, Path] = {}
    for root in roots:
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in _CPP_HEADER_SUFFIXES:
                continue
            try:
                key = path.relative_to(repo_root).as_posix()
            except ValueError:
                try:
                    key = path.relative_to(pkg_inc).as_posix()
                except ValueError:
                    key = path.name
            found[key] = path
    return [(key, found[key]) for key in sorted(found)]


def _resolve_runtime_include_dirs(target: str) -> list[Path]:
    """Resolve C++ runtime header directories (editable repo tree first, wheel `_include` fallback)."""
    root = _repo_root()
    native_dir = root / "native"
    csrc_dir = root / "csrc"
    pkg_inc = _packaged_include_dir()
    dirs: list[Path] = []
    if target == "standalone":
        has_native = (native_dir / "aot_runtime_standalone.hpp").is_file()
        has_csrc = (csrc_dir / "std_kernels.hpp").is_file()
        if has_native:
            dirs.append(native_dir)
        if has_csrc:
            dirs.append(csrc_dir)
        if pkg_inc.is_dir() and (not has_native or not has_csrc):
            dirs.append(pkg_inc)
        if not dirs:
            dirs.extend([native_dir, csrc_dir])
    else:
        if (csrc_dir / "aot_runtime_py.hpp").is_file():
            dirs.append(csrc_dir)
        elif pkg_inc.is_dir():
            dirs.append(pkg_inc)
        else:
            dirs.append(csrc_dir)
    return dirs


def _build_compile_command(
    compiler_argv: list[str],
    cpp_path: Path,
    out_path: Path,
    options: AOTOptions,
    *,
    msvc_obj_path: Path | None = None,
    msvc_implib_path: Path | None = None,
) -> list[str]:
    inc_dirs = _resolve_runtime_include_dirs(options.target)
    compiler = compiler_argv[0]
    cpp_path = cpp_path.resolve()
    out_path = out_path.resolve()

    if _is_msvc(compiler):
        std_flag = {
            "c++20": "/std:c++20",
            "c++23": "/std:c++latest",
        }[options.std]
        opt_flag = "/Od" if options.opt_level == 0 else "/O2"
        cmd = [*compiler_argv, "/nologo", "/utf-8", "/EHsc", "/W3", std_flag, opt_flag]
        if msvc_obj_path is not None:
            cmd.append(f"/Fo:{msvc_obj_path}")
        if options.target == "standalone":
            cmd.extend([*(f"/I{d}" for d in inc_dirs), str(cpp_path), f"/Fe:{out_path}"])
        else:
            inc = sysconfig.get_paths().get("include", "")
            ver = f"{sys.version_info.major}{sys.version_info.minor}"
            lib_file = Path(sys.base_prefix) / "libs" / f"python{ver}.lib"
            cmd.extend(
                [
                    "/LD",
                    *(f"/I{d}" for d in inc_dirs),
                    f"/I{inc}",
                    str(cpp_path),
                    str(lib_file),
                    f"/Fe:{out_path}",
                ]
            )
            if msvc_implib_path is not None:
                cmd.extend(["/link", f"/IMPLIB:{msvc_implib_path}"])
        return cmd

    cmd = [
        *compiler_argv,
        f"-O{options.opt_level}",
        f"-std={options.std}",
        "-Wall",
        "-Wextra",
    ]
    if options.target == "standalone":
        for d in inc_dirs:
            cmd.extend(["-I", str(d)])
        cmd.append(str(cpp_path))
        cmd.extend(_windows_mingw_static_flags(compiler))
        cmd.extend(["-o", str(out_path)])
    else:
        is_win = _is_windows()
        cmd.extend(["-shared"])
        if not is_win:
            cmd.append("-fPIC")
        if is_win and sys.maxsize > 2**32 and sys.version_info < (3, 12):
            # Python <3.12 pyconfig.h expects MS_WIN64 under MinGW64; 3.12+ defines it unconditionally.
            cmd.append("-DMS_WIN64")
        for d in inc_dirs:
            cmd.extend(["-I", str(d)])
        inc = sysconfig.get_paths().get("include")
        if inc:
            cmd.extend(["-I", inc])
        cmd.append(str(cpp_path))
        if is_win:
            libs_dir = Path(sys.base_prefix) / "libs"
            ver = f"{sys.version_info.major}{sys.version_info.minor}"
            cmd.extend(["-L", str(libs_dir), f"-lpython{ver}"])
            cmd.extend(_windows_mingw_static_flags(compiler))
        elif sys.platform == "darwin":
            cmd.extend(["-undefined", "dynamic_lookup"])
        cmd.extend(["-o", str(out_path)])
    return cmd


def default_output_path(source_stem: str, target: str, directory: Path) -> Path:
    if target == "standalone":
        suffix = ".exe" if _is_windows() else ""
        return directory / f"{source_stem}{suffix}"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if _is_windows() else ".so")
    return directory / f"{_sanitize_module_name(source_stem)}{ext_suffix}"


def build_aot(program: Program, opts: AOTOptions | None = None) -> AOTResult:
    """Compile a SpaceLang `Program` to C++ and optionally invoke the native C++ compiler."""
    options = opts or AOTOptions()
    _validate_options(options)

    ir_prog = optimize_program(program, constant_pool=False) if options.optimize_ir else program
    mid = lower_program_to_mid_ir(ir_prog)

    out_path = options.output_path
    if options.module_name:
        mod_name = _sanitize_module_name(options.module_name)
    elif out_path is not None:
        stem = out_path.name.split(".", 1)[0]
        mod_name = _sanitize_module_name(stem)
    else:
        mod_name = "spacelang_aot_mod"

    cg = emit_cpp_from_mid(
        mid,
        target=options.target,
        int_mode=options.int_mode,
        module_name=mod_name,
    )

    unboxed_funcs = sum(
        1
        for ft in cg.module_types.func_types.values()
        if ft.return_type.value in ("int64", "double", "bool", "int_buf", "float_buf", "byte_buf")
    )
    unboxed_loops = len(cg.module_types.main_types.unboxed_range_loops) + sum(
        len(ft.unboxed_range_loops) for ft in cg.module_types.func_types.values()
    )
    unboxed_buf_loops = len(cg.module_types.main_types.unboxed_buf_loops) + sum(
        len(ft.unboxed_buf_loops) for ft in cg.module_types.func_types.values()
    )
    unboxed_lists = len(cg.module_types.main_types.unboxed_list_slots) + sum(
        len(ft.unboxed_list_slots) for ft in cg.module_types.func_types.values()
    )

    # Emit-C++-only mode (when emit_cpp_path is given and output_path is None).
    if options.emit_cpp_path is not None and out_path is None:
        options.emit_cpp_path.parent.mkdir(parents=True, exist_ok=True)
        options.emit_cpp_path.write_text(cg.cpp_source, encoding="utf-8")
        return AOTResult(
            target=options.target,
            int_mode=options.int_mode,
            std=options.std,
            cpp_path=options.emit_cpp_path,
            output_path=None,
            module_name=mod_name,
            cpp_source=cg.cpp_source,
            unboxed_functions=unboxed_funcs,
            unboxed_range_loops=unboxed_loops,
            unboxed_buf_loops=unboxed_buf_loops,
            unboxed_lists=unboxed_lists,
        )

    compiler_argv = _resolve_cxx_argv(options.cxx)
    compiler = compiler_argv[0]
    auto_tmp_dir: Path | None = None
    if out_path is None:
        auto_tmp_dir = Path(tempfile.mkdtemp(prefix="spacelang_aot_"))
        out_path = default_output_path(mod_name, options.target, auto_tmp_dir)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    temp_cpp: Path | None = None
    msvc_obj: Path | None = None
    msvc_implib: Path | None = None
    if options.emit_cpp_path is not None:
        cpp_path = options.emit_cpp_path
        cpp_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="spacelang_aot_", suffix=".cpp")
        os.close(tmp_fd)
        temp_cpp = Path(tmp_name)
        cpp_path = temp_cpp

    if _is_msvc(compiler):
        obj_fd, obj_name = tempfile.mkstemp(prefix="spacelang_aot_", suffix=".obj")
        os.close(obj_fd)
        msvc_obj = Path(obj_name)
        if options.target == "pyext":
            msvc_implib = msvc_obj.with_suffix(".lib")

    succeeded = False
    try:
        cpp_path.write_text(cg.cpp_source, encoding="utf-8")
        cmd = _build_compile_command(
            compiler_argv,
            cpp_path,
            out_path,
            options,
            msvc_obj_path=msvc_obj,
            msvc_implib_path=msvc_implib,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            raise AOTError(f"C++ compilation failed (exit {proc.returncode}):\n{stderr}")
        warnings = [line for line in (proc.stderr or "").splitlines() if line.strip()]
        succeeded = True
    finally:
        for tmp_path in (
            temp_cpp,
            msvc_obj,
            msvc_implib,
            msvc_implib.with_suffix(".exp") if msvc_implib is not None else None,
        ):
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        if not succeeded and auto_tmp_dir is not None:
            shutil.rmtree(auto_tmp_dir, ignore_errors=True)

    return AOTResult(
        target=options.target,
        int_mode=options.int_mode,
        std=options.std,
        cpp_path=options.emit_cpp_path,
        output_path=out_path,
        module_name=mod_name,
        cpp_source=cg.cpp_source,
        compile_seconds=elapsed,
        compiler=" ".join(compiler_argv),
        warnings=warnings,
        unboxed_functions=unboxed_funcs,
        unboxed_range_loops=unboxed_loops,
        unboxed_buf_loops=unboxed_buf_loops,
        unboxed_lists=unboxed_lists,
    )


def _compiler_version_string(compiler_argv: list[str]) -> str:
    """Return a cached compiler version identifier for disk cache invalidation."""
    key = tuple(compiler_argv)
    cached = _COMPILER_VERSION_CACHE.get(key)
    if cached is not None:
        return cached
    compiler = compiler_argv[0]
    cmd = [compiler] if _is_msvc(compiler) else [compiler, "--version"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=5,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        first_line = out.splitlines()[0].strip() if out else ""
    except (OSError, subprocess.SubprocessError):
        first_line = ""
    _COMPILER_VERSION_CACHE[key] = first_line
    return first_line


def _aot_toolchain_fingerprint(compiler_argv: list[str]) -> bytes:
    """Hash SpaceLang frontend/optimizer/AOT Python sources, pyext C++ headers, compiler version, and ABI."""
    h = hashlib.sha256()
    aot_dir = Path(__file__).resolve().parent
    pkg_dir = aot_dir.parent
    for base_dir, fname in (
        (pkg_dir, "ir.py"),
        (pkg_dir, "pyfront.py"),
        (pkg_dir, "pyfront_contracts.py"),
        (pkg_dir, "pyfront_desugar.py"),
        (pkg_dir, "peephole.py"),
        (pkg_dir, "jit.py"),
        (aot_dir, "cfg_ir.py"),
        (aot_dir, "types.py"),
        (aot_dir, "codegen_cpp.py"),
        (aot_dir, "driver.py"),
    ):
        fpath = base_dir / fname
        if fpath.is_file():
            h.update(fname.encode("utf-8"))
            h.update(b"\x00")
            h.update(fpath.read_bytes())
            h.update(b"\x00")
    for hname, hpath in _discover_runtime_header_files():
        h.update(hname.encode("utf-8"))
        h.update(b"\x00")
        h.update(hpath.read_bytes())
        h.update(b"\x00")
    abi = getattr(sys, "abiflags", "")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    comp_ver = _compiler_version_string(compiler_argv)
    h.update(
        f"|{' '.join(compiler_argv)}|{comp_ver}|{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{abi}|{ext_suffix}".encode(
            "utf-8"
        )
    )
    return h.digest()


def _default_cache_dir_candidates() -> list[Path]:
    """Return user-private cache directory candidates (never a shared world-writable /tmp path)."""
    env_override = os.environ.get("SPACELANG_AOT_CACHE_DIR")
    if env_override:
        return [Path(env_override)]
    if _is_windows():
        base = os.environ.get("LOCALAPPDATA")
        primary = (Path(base) if base else (Path.home() / "AppData" / "Local")) / "spacelang" / "aot_cache"
        fallback = Path(tempfile.gettempdir()) / "spacelang_aot_cache"
        return [primary, fallback]
    xdg = os.environ.get("XDG_CACHE_HOME")
    primary = (Path(xdg) if xdg else (Path.home() / ".cache")) / "spacelang" / "aot"
    uid = os.getuid() if hasattr(os, "getuid") else 0
    fallback = Path(tempfile.gettempdir()) / f"spacelang_aot_cache_{uid}"
    return [primary, fallback]


def _default_cache_dir() -> Path:
    return _default_cache_dir_candidates()[0]


def _resolve_cache_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return _ensure_private_cache_dir(explicit, enforce_mode=False)
    last_os_err: OSError | None = None
    for cand in _default_cache_dir_candidates():
        try:
            return _ensure_private_cache_dir(cand, enforce_mode=True)
        except PermissionError as exc:
            last_os_err = exc
            continue
        except OSError as exc:
            last_os_err = exc
            continue
    raise AOTError(f"unable to create private AOT cache directory: {last_os_err}")


def _ensure_private_cache_dir(cdir: Path, *, enforce_mode: bool) -> Path:
    created = False
    if cdir.exists() or cdir.is_symlink():
        st = os.lstat(cdir)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise AOTError(f"AOT cache path is not a regular directory: {cdir}")
    else:
        created = True
        if not _is_windows():
            cdir.mkdir(parents=True, exist_ok=True, mode=0o700)
        else:
            cdir.mkdir(parents=True, exist_ok=True)
    st = os.lstat(cdir)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise AOTError(f"AOT cache path is not a regular directory: {cdir}")
    if not _is_windows():
        getuid = getattr(os, "getuid", None)
        if getuid is not None and st.st_uid != getuid():
            raise AOTError(f"AOT cache directory is not owned by current user: {cdir}")
        if (enforce_mode or created) and (st.st_mode & 0o077) != 0:
            try:
                os.chmod(cdir, 0o700)
                st = os.lstat(cdir)
            except OSError as exc:
                raise AOTError(f"failed to tighten AOT cache permissions on {cdir}: {exc}") from exc
            if (st.st_mode & 0o077) != 0:
                raise AOTError(f"AOT cache directory has unsafe permissions: {cdir}")
    return cdir


def aot_cache_key(program_bytes: bytes, *, target: str, int_mode: str, std: str, opt_level: int) -> str:
    h = hashlib.sha256()
    h.update(program_bytes)
    abi = getattr(sys, "abiflags", "")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ""
    h.update(
        f"|{target}|{int_mode}|{std}|{opt_level}|{sys.version_info.major}.{sys.version_info.minor}|{abi}|{ext_suffix}".encode(
            "utf-8"
        )
    )
    return h.hexdigest()[:16]


def _verify_cached_extension_file(ext_path: Path) -> None:
    """Verify `ext_path` is a real regular file (never a symlink) owned by current user on POSIX."""
    try:
        st = os.lstat(ext_path)
    except OSError as exc:
        raise AOTError(f"cached AOT extension is unreadable: {ext_path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise AOTError(f"cached AOT extension is not a regular file: {ext_path}")
    if not _is_windows():
        getuid = getattr(os, "getuid", None)
        if getuid is not None and st.st_uid != getuid():
            raise AOTError(f"cached AOT extension is not owned by current user: {ext_path}")


def load_pyext_module(ext_path: Path, module_name: str):
    """Dynamically load a compiled SpaceLang CPython extension module."""
    spec = importlib.util.spec_from_file_location(module_name, str(ext_path))
    if spec is None or spec.loader is None:
        raise AOTError(f"failed to load AOT extension module {ext_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _canonical_ir_signature(program: Program) -> bytes:
    """Serialize IR structure canonically for AOT cache keying without raw disasm formatting."""
    payload: dict[str, Any] = {
        "names": [[str(k), int(v)] for k, v in sorted(program.names.items(), key=lambda item: (item[1], item[0]))],
        "labels": [[str(k), int(v)] for k, v in sorted(program.labels.items(), key=lambda item: (item[1], item[0]))],
        "instrs": [[int(ins.op), [int(a) for a in ins.args]] for ins in program.instrs],
    }
    if program.mutability_meta:
        payload["mutability"] = [
            [
                int(fid),
                sorted(meta.unmut_params),
                sorted(meta.mut_params),
                sorted(meta.unmut_locals),
                sorted(meta.deep_unmut_locals),
            ]
            for fid, meta in sorted(program.mutability_meta.items())
        ]
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def run_aot_cached(
    program: Program,
    *,
    init_globals: dict[str, Any] | None = None,
    int_mode: str = "checked",
    std: str = "c++20",
    opt_level: int = 2,
    optimize_ir: bool = True,
    cache_dir: Path | None = None,
    cxx: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Compile `program` to a cached CPython extension (`--target=pyext`) and run it."""
    compiler_argv = _resolve_cxx_argv(cxx)
    ir_prog = optimize_program(program, constant_pool=False) if optimize_ir else program
    ir_sig = _canonical_ir_signature(ir_prog)
    toolchain_fp = _aot_toolchain_fingerprint(compiler_argv)
    key = aot_cache_key(
        ir_sig + b"|" + toolchain_fp,
        target="pyext",
        int_mode=int_mode,
        std=std,
        opt_level=opt_level,
    )
    mod_name = f"spacelang_aot_{key}"
    cdir = _resolve_cache_dir(cache_dir)
    ext_path = default_output_path(mod_name, "pyext", cdir)
    ext_key = str(ext_path)

    with _key_lock(ext_key):
        if not ext_path.exists() and not ext_path.is_symlink():
            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if _is_windows() else ".so")
            stage_path = cdir / f".tmp_{mod_name}_{os.getpid()}_{secrets.token_hex(6)}{ext_suffix}"
            try:
                build_aot(
                    ir_prog,
                    AOTOptions(
                        target="pyext",
                        int_mode=int_mode,
                        std=std,
                        opt_level=opt_level,
                        optimize_ir=False,
                        output_path=stage_path,
                        module_name=mod_name,
                        cxx=cxx,
                    ),
                )
                try:
                    os.replace(stage_path, ext_path)
                except PermissionError:
                    # On Windows, a concurrent process may have loaded ext_path already.
                    if not ext_path.is_file():
                        raise
                    try:
                        stage_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            except BaseException:
                try:
                    stage_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            finally:
                for sidecar_suffix in (".exp", ".lib"):
                    try:
                        stage_path.with_suffix(sidecar_suffix).unlink(missing_ok=True)
                    except OSError:
                        pass

        _verify_cached_extension_file(ext_path)
        with _JIT_CACHE_LOCK:
            mod = _LOADED_JIT_MODULES.get(ext_key)
            if mod is None:
                mod = load_pyext_module(ext_path, mod_name)
                _LOADED_JIT_MODULES[ext_key] = mod
    return mod.run(init_globals)


@dataclass(slots=True)
class JITBuildResult:
    module: Any
    ext_path: Path
    module_name: str
    cpp_source: str
    module_types: ModuleTypes
    cache_hit: bool
    compile_seconds: float
    compiler: str
    warnings: list[str]


def build_jit_pyext(
    program: Program,
    *,
    entry_func_id: int,
    param_types: list[ValType],
    cache_payload: bytes,
    intrinsic_globals: dict[str, str] | None = None,
    const_globals: dict[str, int | float | bool] | None = None,
    int_mode: str = "checked-i64",
    bounds_check: bool = True,
    std: str = "c++20",
    opt_level: int = 2,
    optimize_ir: bool = True,
    cache_dir: Path | None = None,
    cxx: str | None = None,
) -> JITBuildResult:
    """Compile (or load from disk cache) a specialized `@spacelang.jit` CPython extension."""
    options = AOTOptions(
        target="pyext",
        int_mode=int_mode,
        std=std,
        opt_level=opt_level,
        optimize_ir=optimize_ir,
        cxx=cxx,
    )
    _validate_options(options)

    ir_prog = optimize_program(program, constant_pool=False) if optimize_ir else program
    mid = lower_program_to_mid_ir(ir_prog)
    if entry_func_id not in mid.functions:
        raise AOTError(f"@jit entry func_id {entry_func_id} not found in compiled module")

    compiler_argv = _resolve_cxx_argv(cxx)
    compiler = compiler_argv[0]
    toolchain_fp = _aot_toolchain_fingerprint(compiler_argv)
    key = aot_cache_key(
        cache_payload + f"|opt_ir={int(optimize_ir)}|".encode("utf-8") + toolchain_fp,
        target="pyext",
        int_mode=int_mode,
        std=std,
        opt_level=opt_level,
    )
    mod_name = f"spacelang_jit_{key}"

    cg = emit_cpp_from_mid(
        mid,
        target="pyext",
        int_mode=int_mode,
        module_name=mod_name,
        jit_entry_fid=entry_func_id,
        param_type_seeds={entry_func_id: list(param_types)},
        intrinsic_globals=intrinsic_globals,
        const_globals=const_globals,
        bounds_check=bounds_check,
    )

    cdir = _resolve_cache_dir(cache_dir)
    ext_path = default_output_path(mod_name, "pyext", cdir)
    ext_key = str(ext_path)

    warnings_out: list[str] = []
    compile_seconds = 0.0

    with _key_lock(ext_key):
        cache_hit = ext_path.exists() or ext_path.is_symlink()
        if not cache_hit:
            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if _is_windows() else ".so")
            stage_path = cdir / f".tmp_{mod_name}_{os.getpid()}_{secrets.token_hex(6)}{ext_suffix}"
            tmp_fd, tmp_name = tempfile.mkstemp(prefix="spacelang_jit_", suffix=".cpp")
            os.close(tmp_fd)
            temp_cpp = Path(tmp_name)
            msvc_obj: Path | None = None
            msvc_implib: Path | None = None
            if _is_msvc(compiler):
                obj_fd, obj_name = tempfile.mkstemp(prefix="spacelang_jit_", suffix=".obj")
                os.close(obj_fd)
                msvc_obj = Path(obj_name)
                msvc_implib = msvc_obj.with_suffix(".lib")
            try:
                temp_cpp.write_text(cg.cpp_source, encoding="utf-8")
                cmd = _build_compile_command(
                    compiler_argv,
                    temp_cpp,
                    stage_path,
                    options,
                    msvc_obj_path=msvc_obj,
                    msvc_implib_path=msvc_implib,
                )
                t0 = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                )
                compile_seconds = time.perf_counter() - t0
                if proc.returncode != 0:
                    stderr = (proc.stderr or proc.stdout or "").strip()
                    raise AOTError(f"@jit C++ compilation failed (exit {proc.returncode}):\n{stderr}")
                warnings_out = [line for line in (proc.stderr or "").splitlines() if line.strip()]
                try:
                    os.replace(stage_path, ext_path)
                except PermissionError:
                    if not ext_path.is_file():
                        raise
                    try:
                        stage_path.unlink(missing_ok=True)
                    except OSError:
                        pass
            except BaseException:
                try:
                    stage_path.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            finally:
                for tmp_path in (
                    temp_cpp,
                    msvc_obj,
                    msvc_implib,
                    msvc_implib.with_suffix(".exp") if msvc_implib is not None else None,
                ):
                    if tmp_path is not None:
                        try:
                            tmp_path.unlink(missing_ok=True)
                        except OSError:
                            pass
                for sidecar_suffix in (".exp", ".lib"):
                    try:
                        stage_path.with_suffix(sidecar_suffix).unlink(missing_ok=True)
                    except OSError:
                        pass

        _verify_cached_extension_file(ext_path)
        with _JIT_CACHE_LOCK:
            mod = _LOADED_JIT_MODULES.get(ext_key)
            if mod is None:
                mod = load_pyext_module(ext_path, mod_name)
                _LOADED_JIT_MODULES[ext_key] = mod

    return JITBuildResult(
        module=mod,
        ext_path=ext_path,
        module_name=mod_name,
        cpp_source=cg.cpp_source,
        module_types=cg.module_types,
        cache_hit=cache_hit,
        compile_seconds=compile_seconds,
        compiler=" ".join(compiler_argv),
        warnings=warnings_out,
    )
