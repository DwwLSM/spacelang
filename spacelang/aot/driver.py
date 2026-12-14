"""C++ compiler discovery and invocation driver for SpaceLang AOT."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
from typing import Any

from ..ir import Program
from ..peephole import optimize as optimize_program
from .cfg_ir import AOTError, lower_program_to_mid_ir
from .codegen_cpp import CodegenResult, emit_cpp_from_mid

_VALID_TARGETS = ("standalone", "pyext")
_VALID_INT_MODES = ("checked", "fast-i64")
_VALID_STDS = ("c++17", "c++20", "c++23")


@dataclass(frozen=True, slots=True)
class AOTOptions:
    target: str = "standalone"
    int_mode: str = "checked"
    std: str = "c++17"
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
        }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def find_cxx_compiler(explicit: str | None = None) -> str:
    """Locate a C++ compiler binary (`explicit`, `$CXX`, or system PATH)."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        candidates.append(env_cxx)
    candidates.extend(["g++", "clang++", "c++", "cl"])

    for cand in candidates:
        cand_path = Path(cand)
        if cand_path.is_file():
            return str(cand_path)
        found = shutil.which(cand)
        if found:
            return found
    raise AOTError("no C++ compiler found (set CXX or install g++/clang++/MSVC)")


def _is_msvc(compiler: str) -> bool:
    name = Path(compiler).name.lower()
    return name in ("cl", "cl.exe")


def _sanitize_module_name(raw: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]", "_", raw)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "sp_" + cleaned
    return cleaned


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


def _python_link_flags_gnu() -> list[str]:
    flags: list[str] = []
    inc = sysconfig.get_paths().get("include")
    if inc:
        flags.extend(["-I", inc])
    if os.name == "nt":
        libs_dir = Path(sys.base_prefix) / "libs"
        ver = f"{sys.version_info.major}{sys.version_info.minor}"
        flags.extend(["-L", str(libs_dir), f"-lpython{ver}"])
    elif sys.platform == "darwin":
        flags.extend(["-undefined", "dynamic_lookup"])
    return flags


def _windows_mingw_static_flags(compiler: str) -> list[str]:
    if os.name != "nt" or _is_msvc(compiler):
        return []
    flags = ["-static-libgcc", "-static-libstdc++"]
    comp_lower = compiler.lower()
    if "ucrt64" in comp_lower or "mingw" in comp_lower or "msys" in comp_lower:
        flags.extend(["-Wl,-Bstatic,--whole-archive", "-lwinpthread", "-Wl,--no-whole-archive,-Bdynamic"])
    return flags


def _build_compile_command(
    compiler: str,
    cpp_path: Path,
    out_path: Path,
    options: AOTOptions,
) -> list[str]:
    root = _repo_root()
    native_dir = root / "native"
    csrc_dir = root / "csrc"

    if _is_msvc(compiler):
        std_flag = {
            "c++17": "/std:c++17",
            "c++20": "/std:c++20",
            "c++23": "/std:c++latest",
        }[options.std]
        opt_flag = "/Od" if options.opt_level == 0 else "/O2"
        cmd = [compiler, "/nologo", "/EHsc", "/W3", std_flag, opt_flag]
        if options.target == "standalone":
            cmd.extend([f"/I{native_dir}", str(cpp_path), f"/Fe:{out_path}"])
        else:
            inc = sysconfig.get_paths().get("include", "")
            ver = f"{sys.version_info.major}{sys.version_info.minor}"
            lib_file = Path(sys.base_prefix) / "libs" / f"python{ver}.lib"
            cmd.extend(
                [
                    "/LD",
                    f"/I{csrc_dir}",
                    f"/I{inc}",
                    str(cpp_path),
                    str(lib_file),
                    f"/Fe:{out_path}",
                ]
            )
        return cmd

    cmd = [
        compiler,
        f"-O{options.opt_level}",
        f"-std={options.std}",
        "-Wall",
        "-Wextra",
    ]
    if options.target == "standalone":
        cmd.extend(["-I", str(native_dir), str(cpp_path)])
        cmd.extend(_windows_mingw_static_flags(compiler))
        cmd.extend(["-o", str(out_path)])
    else:
        cmd.extend(["-shared"])
        if os.name != "nt":
            cmd.append("-fPIC")
        cmd.extend(["-I", str(csrc_dir)])
        inc = sysconfig.get_paths().get("include")
        if inc:
            cmd.extend(["-I", inc])
        cmd.append(str(cpp_path))
        if os.name == "nt":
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
        suffix = ".exe" if os.name == "nt" else ""
        return directory / f"{source_stem}{suffix}"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")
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
        if ft.return_type.value in ("int64", "double", "bool")
    )
    unboxed_loops = len(cg.module_types.main_types.unboxed_range_loops) + sum(
        len(ft.unboxed_range_loops) for ft in cg.module_types.func_types.values()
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
        )

    compiler = find_cxx_compiler(options.cxx)
    if out_path is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="spacelang_aot_"))
        out_path = default_output_path(mod_name, options.target, tmp_dir)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    temp_cpp: Path | None = None
    if options.emit_cpp_path is not None:
        cpp_path = options.emit_cpp_path
        cpp_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        tmp_fd, tmp_name = tempfile.mkstemp(prefix="spacelang_aot_", suffix=".cpp")
        os.close(tmp_fd)
        temp_cpp = Path(tmp_name)
        cpp_path = temp_cpp

    try:
        cpp_path.write_text(cg.cpp_source, encoding="utf-8")
        cmd = _build_compile_command(compiler, cpp_path, out_path, options)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            stderr = (proc.stderr or proc.stdout or "").strip()
            raise AOTError(f"C++ compilation failed (exit {proc.returncode}):\n{stderr}")
        warnings = [line for line in (proc.stderr or "").splitlines() if line.strip()]
    finally:
        if temp_cpp is not None:
            try:
                temp_cpp.unlink(missing_ok=True)
            except OSError:
                pass

    return AOTResult(
        target=options.target,
        int_mode=options.int_mode,
        std=options.std,
        cpp_path=options.emit_cpp_path,
        output_path=out_path,
        module_name=mod_name,
        cpp_source=cg.cpp_source,
        compile_seconds=elapsed,
        compiler=compiler,
        warnings=warnings,
        unboxed_functions=unboxed_funcs,
        unboxed_range_loops=unboxed_loops,
    )


def aot_cache_key(program_bytes: bytes, *, target: str, int_mode: str, std: str, opt_level: int) -> str:
    h = hashlib.sha256()
    h.update(program_bytes)
    h.update(f"|{target}|{int_mode}|{std}|{opt_level}|{sys.version_info.major}.{sys.version_info.minor}".encode("utf-8"))
    return h.hexdigest()[:16]


def load_pyext_module(ext_path: Path, module_name: str):
    """Dynamically load a compiled SpaceLang CPython extension module."""
    spec = importlib.util.spec_from_file_location(module_name, str(ext_path))
    if spec is None or spec.loader is None:
        raise AOTError(f"failed to load AOT extension module {ext_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_aot_cached(
    program: Program,
    *,
    init_globals: dict[str, Any] | None = None,
    int_mode: str = "checked",
    std: str = "c++17",
    opt_level: int = 2,
    optimize_ir: bool = True,
    cache_dir: Path | None = None,
    cxx: str | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Compile `program` to a cached CPython extension (`--target=pyext`) and run it."""
    from ..disasm import disassemble

    ir_prog = optimize_program(program, constant_pool=False) if optimize_ir else program
    ir_sig = disassemble(ir_prog).encode("utf-8")
    runtime_header = _repo_root() / "csrc" / "aot_runtime_py.hpp"
    header_bytes = runtime_header.read_bytes() if runtime_header.is_file() else b""
    key = aot_cache_key(
        ir_sig + b"|" + hashlib.sha256(header_bytes).digest(),
        target="pyext",
        int_mode=int_mode,
        std=std,
        opt_level=opt_level,
    )
    mod_name = f"spacelang_aot_{key}"
    cdir = cache_dir or (Path(tempfile.gettempdir()) / "spacelang_aot_cache")
    cdir.mkdir(parents=True, exist_ok=True)
    ext_path = default_output_path(mod_name, "pyext", cdir)

    if not ext_path.is_file():
        build_aot(
            ir_prog,
            AOTOptions(
                target="pyext",
                int_mode=int_mode,
                std=std,
                opt_level=opt_level,
                optimize_ir=False,
                output_path=ext_path,
                module_name=mod_name,
                cxx=cxx,
            ),
        )

    mod = load_pyext_module(ext_path, mod_name)
    return mod.run(init_globals)
