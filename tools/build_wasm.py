#!/usr/bin/env python3
"""Compile SpaceLang's unified C++20 standalone VM to WebAssembly for OPT_SP `/studio`."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WASM_SRC = ROOT / "wasm" / "spvm_wasm.cpp"
WASM_OUT_DIR = ROOT / "spacelang" / "opt_sp" / "static" / "wasm"
WASM_MJS = WASM_OUT_DIR / "spacelang_vm.mjs"
WASM_BIN = WASM_OUT_DIR / "spacelang_vm.wasm"
WASM_MANIFEST = WASM_OUT_DIR / "manifest.json"
_CPP_HEADER_SUFFIXES = frozenset({".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".ipp"})


def _wasm_input_files() -> tuple[Path, ...]:
    """Discover the Wasm entry source and every local C++ header in stable order."""
    paths: set[Path] = {WASM_SRC}
    for root in (ROOT / "wasm", ROOT / "csrc", ROOT / "native"):
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _CPP_HEADER_SUFFIXES:
                paths.add(path)
    return tuple(sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix()))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    for path in _wasm_input_files():
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _resolve_emxx(emsdk_dir: Path | None = None) -> tuple[list[str], dict[str, str]] | None:
    env = dict(os.environ)

    def _from_emsdk(base: Path) -> tuple[list[str], dict[str, str]] | None:
        upstream_em = base / "upstream" / "emscripten"
        candidates = (
            (upstream_em / "em++.exe", upstream_em / "em++.bat", upstream_em / "em++")
            if os.name == "nt"
            else (upstream_em / "em++",)
        )
        for cand in candidates:
            if cand.is_file():
                env_copy = dict(env)
                env_copy["EMSDK"] = str(base)
                em_config = base / ".emscripten"
                if em_config.is_file():
                    env_copy["EM_CONFIG"] = str(em_config)
                path_parts = [str(base), str(upstream_em), str(base / "upstream" / "bin")]
                for sub in ("node", "python"):
                    sub_dir = base / sub
                    if sub_dir.is_dir():
                        for child in sorted(sub_dir.iterdir()):
                            if (child / "bin").is_dir():
                                path_parts.append(str(child / "bin"))
                            elif child.is_dir():
                                path_parts.append(str(child))
                env_copy["PATH"] = os.pathsep.join(path_parts + [env_copy.get("PATH", "")])
                return [str(cand)], env_copy
        return None

    if emsdk_dir is not None:
        found = _from_emsdk(emsdk_dir)
        if found is not None:
            return found

    env_emxx = env.get("EMXX", "").strip()
    if env_emxx:
        p = Path(env_emxx)
        if p.is_file():
            return [str(p)], env
        which = shutil.which(env_emxx)
        if which:
            return [which], env

    env_emsdk = env.get("EMSDK", "").strip()
    if env_emsdk:
        found = _from_emsdk(Path(env_emsdk))
        if found is not None:
            return found

    for name in ("em++.exe", "em++.bat", "em++") if os.name == "nt" else ("em++",):
        which = shutil.which(name)
        if which:
            return [which], env

    return None


def _check(*, strict_sources: bool = False) -> int:
    if not WASM_MANIFEST.is_file():
        print("Wasm VM manifest not found: spacelang/opt_sp/static/wasm/manifest.json")
        return 1
    try:
        manifest = json.loads(WASM_MANIFEST.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Invalid Wasm manifest: {exc}")
        return 1
    files = manifest.get("files")
    if not isinstance(files, dict):
        print("Wasm manifest missing 'files' table.")
        return 1
    for name in ("spacelang_vm.mjs", "spacelang_vm.wasm"):
        path = WASM_OUT_DIR / name
        if not path.is_file() or path.stat().st_size == 0:
            print(f"Missing or empty Wasm artifact: spacelang/opt_sp/static/wasm/{name}")
            return 1
        expected = files.get(name)
        actual = _sha256_file(path)
        if expected != actual:
            print(f"SHA-256 mismatch for wasm/{name}; rerun tools/build_wasm.py.")
            return 1
    if strict_sources:
        expected_src = manifest.get("source_sha256")
        actual_src = _source_fingerprint()
        if expected_src != actual_src:
            print("Stale Wasm VM artifacts: C++ sources changed since build; rerun tools/build_wasm.py.")
            return 1
    print(
        f"OPT_SP Wasm VM verified (mjs={WASM_MJS.stat().st_size:,} B, "
        f"wasm={WASM_BIN.stat().st_size:,} B)."
    )
    return 0


def _build(emsdk_dir: Path | None, *, optional: bool) -> int:
    resolved = _resolve_emxx(emsdk_dir)
    if resolved is None:
        msg = "Emscripten (em++) not found. Install emsdk or pass --emsdk <dir>."
        if optional:
            print(f"[optional] {msg} Skipping Wasm build.")
            return 0
        print(msg, file=sys.stderr)
        return 1

    emxx_argv, env = resolved
    WASM_OUT_DIR.mkdir(parents=True, exist_ok=True)
    exported_fns = (
        "['_sp_version','_sp_run_json','_sp_trace_json',"
        "'_sp_trace_open_json','_sp_trace_step_json','_sp_trace_close_json',"
        "'_sp_convert_json','_sp_annotate_json','_sp_free','_malloc','_free']"
    )
    exported_rt = "['UTF8ToString','stringToUTF8','lengthBytesUTF8']"

    cmd = [
        *emxx_argv,
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-fwasm-exceptions",
        f"-I{ROOT / 'csrc'}",
        f"-I{ROOT / 'native'}",
        str(WASM_SRC),
        "-o",
        str(WASM_MJS),
        "-sMODULARIZE=1",
        "-sEXPORT_ES6=1",
        "-sENVIRONMENT=web,worker,node",
        "-sALLOW_MEMORY_GROWTH=1",
        "-sMAXIMUM_MEMORY=268435456",
        "-sSTACK_SIZE=2097152",
        f"-sEXPORTED_FUNCTIONS={exported_fns}",
        f"-sEXPORTED_RUNTIME_METHODS={exported_rt}",
    ]
    print(f"Building SpaceLang Wasm VM with {emxx_argv[0]}...")
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        print(proc.stdout, file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        return proc.returncode

    ver_proc = subprocess.run(
        [*emxx_argv, "--version"],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    compiler_line = (ver_proc.stdout.splitlines() or ["em++"])[0].strip()

    manifest = {
        "version": "2.0-wasm",
        "compiler": compiler_line,
        "source_sha256": _source_fingerprint(),
        "files": {
            "spacelang_vm.mjs": _sha256_file(WASM_MJS),
            "spacelang_vm.wasm": _sha256_file(WASM_BIN),
        },
        "sizes": {
            "spacelang_vm.mjs": WASM_MJS.stat().st_size,
            "spacelang_vm.wasm": WASM_BIN.stat().st_size,
        },
    }
    WASM_MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Built {WASM_MJS.relative_to(ROOT)} ({WASM_MJS.stat().st_size:,} B) and "
        f"{WASM_BIN.relative_to(ROOT)} ({WASM_BIN.stat().st_size:,} B)."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify existing Wasm artifacts and SHA-256 manifest.")
    parser.add_argument("--strict-sources", action="store_true", help="With --check, also verify C++ sources match manifest.")
    parser.add_argument("--optional", action="store_true", help="Exit 0 instead of failing when em++ is not installed.")
    parser.add_argument("--emsdk", type=Path, default=None, help="Path to an isolated emsdk installation directory.")
    args = parser.parse_args(argv)
    if args.check:
        return _check(strict_sources=args.strict_sources)
    return _build(args.emsdk, optional=args.optional)


if __name__ == "__main__":
    raise SystemExit(main())
