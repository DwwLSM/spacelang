from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
_CPP_HEADER_SUFFIXES = frozenset({".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".ipp"})
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _local_include_closure(entry: Path, include_dirs: tuple[Path, ...]) -> set[str]:
    resolved = entry.resolve()
    pending = [resolved]
    seen: set[Path] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        try:
            text = current.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for include_name in _INCLUDE_RE.findall(text):
            for candidate in (current.parent / include_name, *(base / include_name for base in include_dirs)):
                if candidate.is_file():
                    target = candidate.resolve()
                    if target not in seen:
                        pending.append(target)
                    break
    return {
        path.relative_to(REPO_ROOT.resolve()).as_posix()
        for path in seen
        if path.is_relative_to(REPO_ROOT.resolve())
    }


def _local_headers() -> set[str]:
    headers: set[str] = set()
    for group in ("csrc", "native"):
        root = REPO_ROOT / group
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _CPP_HEADER_SUFFIXES:
                headers.add(path.relative_to(REPO_ROOT).as_posix())
    return headers


def test_local_header_dependency_closures_include_codec_headers() -> None:
    probe = _local_include_closure(
        REPO_ROOT / "tests" / "cpp" / "spvm_probe.cpp",
        (REPO_ROOT / "csrc", REPO_ROOT / "native"),
    )
    assert {
        "tests/cpp/spvm_probe.cpp",
        "csrc/sp_standalone_vm.hpp",
        "csrc/sp_codec_asm.hpp",
        "csrc/sp_json.hpp",
        "csrc/sp_bigint.hpp",
        "csrc/std_kernels.hpp",
        "native/aot_runtime_standalone.hpp",
    } <= probe

    wasm = _local_include_closure(
        REPO_ROOT / "wasm" / "spvm_wasm.cpp",
        (REPO_ROOT / "wasm", REPO_ROOT / "csrc", REPO_ROOT / "native"),
    )
    assert (probe - {"tests/cpp/spvm_probe.cpp"}) <= wasm

    standalone = _local_include_closure(
        REPO_ROOT / "native" / "aot_runtime_standalone.hpp",
        (REPO_ROOT / "native", REPO_ROOT / "csrc"),
    )
    assert {"native/aot_runtime_standalone.hpp", "csrc/std_kernels.hpp", "csrc/sp_bigint.hpp"} <= standalone

    pyext = _local_include_closure(
        REPO_ROOT / "csrc" / "aot_runtime_py.hpp",
        (REPO_ROOT / "csrc", REPO_ROOT / "native"),
    )
    assert {"csrc/aot_runtime_py.hpp", "csrc/std_capi.hpp", "csrc/std_kernels.hpp"} <= pyext


def test_four_fingerprints_track_actual_local_cpp_headers() -> None:
    probe = _local_include_closure(
        REPO_ROOT / "tests" / "cpp" / "spvm_probe.cpp",
        (REPO_ROOT / "csrc", REPO_ROOT / "native"),
    )
    standalone = _local_include_closure(
        REPO_ROOT / "native" / "aot_runtime_standalone.hpp",
        (REPO_ROOT / "native", REPO_ROOT / "csrc"),
    )
    wasm = _local_include_closure(
        REPO_ROOT / "wasm" / "spvm_wasm.cpp",
        (REPO_ROOT / "wasm", REPO_ROOT / "csrc", REPO_ROOT / "native"),
    )
    pyext = _local_include_closure(
        REPO_ROOT / "csrc" / "aot_runtime_py.hpp",
        (REPO_ROOT / "csrc", REPO_ROOT / "native"),
    )

    conftest = _load_module("_header_coverage_conftest", REPO_ROOT / "tests" / "conftest.py")
    probe_inputs = {
        path.relative_to(REPO_ROOT).as_posix() for path in conftest._spvm_probe_input_files()
    }
    standalone_inputs = {
        path.relative_to(REPO_ROOT).as_posix() for path in conftest._standalone_input_files()
    }
    assert probe <= probe_inputs
    assert standalone <= standalone_inputs
    assert {"csrc/sp_codec_asm.hpp", "csrc/sp_json.hpp"} <= probe_inputs

    build_wasm = _load_module("_header_coverage_build_wasm", REPO_ROOT / "tools" / "build_wasm.py")
    wasm_inputs = {
        path.relative_to(REPO_ROOT).as_posix() for path in build_wasm._wasm_input_files()
    }
    assert wasm <= wasm_inputs
    assert {"wasm/spvm_wasm.cpp", "csrc/sp_codec_asm.hpp", "csrc/sp_json.hpp"} <= wasm_inputs

    aot_driver = importlib.import_module("spacelang.aot.driver")
    runtime_inputs = {key for key, _path in aot_driver._discover_runtime_header_files()}
    assert pyext <= runtime_inputs
    assert standalone <= runtime_inputs
    assert {"csrc/sp_codec_asm.hpp", "csrc/sp_json.hpp"} <= runtime_inputs


def test_fingerprints_invalidate_on_header_edit_addition_and_subdir(
    tmp_path: Path, monkeypatch
) -> None:
    # Shared temporary repo layout with nested headers.
    (tmp_path / "tests" / "cpp").mkdir(parents=True)
    (tmp_path / "csrc" / "nested").mkdir(parents=True)
    (tmp_path / "native").mkdir(parents=True)
    (tmp_path / "wasm").mkdir(parents=True)
    probe_src = tmp_path / "tests" / "cpp" / "spvm_probe.cpp"
    probe_src.write_text('#include "sp_standalone_vm.hpp"\n', encoding="utf-8")
    wasm_src = tmp_path / "wasm" / "spvm_wasm.cpp"
    wasm_src.write_text('#include "sp_standalone_vm.hpp"\n', encoding="utf-8")
    (tmp_path / "csrc" / "sp_standalone_vm.hpp").write_text(
        '#include "sp_codec_asm.hpp"\n#include "../native/aot_runtime_standalone.hpp"\n',
        encoding="utf-8",
    )
    (tmp_path / "csrc" / "sp_codec_asm.hpp").write_text(
        '#include "sp_json.hpp"\n#include "sp_bigint.hpp"\n#include "std_kernels.hpp"\n',
        encoding="utf-8",
    )
    (tmp_path / "csrc" / "sp_json.hpp").write_text('#include "sp_bigint.hpp"\n', encoding="utf-8")
    (tmp_path / "csrc" / "sp_bigint.hpp").write_text("// bigint\n", encoding="utf-8")
    (tmp_path / "csrc" / "std_kernels.hpp").write_text("// kernels\n", encoding="utf-8")
    (tmp_path / "csrc" / "aot_runtime_py.hpp").write_text(
        '#include "std_capi.hpp"\n#include "std_kernels.hpp"\n', encoding="utf-8"
    )
    (tmp_path / "csrc" / "std_capi.hpp").write_text("// capi\n", encoding="utf-8")
    (tmp_path / "native" / "aot_runtime_standalone.hpp").write_text(
        '#include "std_kernels.hpp"\n#include "sp_bigint.hpp"\n', encoding="utf-8"
    )

    conftest = _load_module("_header_coverage_conftest_mut", REPO_ROOT / "tests" / "conftest.py")
    monkeypatch.setattr(conftest, "REPO_ROOT", tmp_path)
    probe_hash = conftest._spvm_probe_header_hash()
    standalone_hash = conftest._standalone_header_hash()
    (tmp_path / "csrc" / "sp_codec_asm.hpp").write_text("// changed codec\n", encoding="utf-8")
    assert conftest._spvm_probe_header_hash() != probe_hash
    assert conftest._standalone_header_hash() != standalone_hash
    probe_hash = conftest._spvm_probe_header_hash()
    standalone_hash = conftest._standalone_header_hash()
    (tmp_path / "csrc" / "sp_json.hpp").write_text("// changed json\n", encoding="utf-8")
    assert conftest._spvm_probe_header_hash() != probe_hash
    assert conftest._standalone_header_hash() != standalone_hash
    probe_hash = conftest._spvm_probe_header_hash()
    (tmp_path / "csrc" / "nested" / "new_header.hpp").write_text("// new\n", encoding="utf-8")
    assert conftest._spvm_probe_header_hash() != probe_hash

    aot_driver = importlib.import_module("spacelang.aot.driver")
    monkeypatch.setattr(aot_driver, "_repo_root", lambda: tmp_path)
    monkeypatch.setattr(aot_driver, "_packaged_include_dir", lambda: tmp_path / "missing_include")
    driver_fp = aot_driver._aot_toolchain_fingerprint(["g++"])
    (tmp_path / "csrc" / "sp_codec_asm.hpp").write_text("// changed again\n", encoding="utf-8")
    assert aot_driver._aot_toolchain_fingerprint(["g++"]) != driver_fp
    driver_fp = aot_driver._aot_toolchain_fingerprint(["g++"])
    (tmp_path / "csrc" / "nested" / "new_header.hpp").write_text("// new2\n", encoding="utf-8")
    assert aot_driver._aot_toolchain_fingerprint(["g++"]) != driver_fp

    # Installed-wheel behavior: repo tree absent -> discover packaged _include headers.
    wheel_root = tmp_path / "wheel_repo"
    wheel_root.mkdir()
    pkg_inc = tmp_path / "wheel_pkg" / "_include"
    pkg_inc.mkdir(parents=True)
    for name in (
        "aot_runtime_py.hpp",
        "aot_runtime_standalone.hpp",
        "sp_bigint.hpp",
        "std_capi.hpp",
        "std_kernels.hpp",
    ):
        (pkg_inc / name).write_text(f"// stub {name}\n", encoding="utf-8")
    monkeypatch.setattr(aot_driver, "_repo_root", lambda: wheel_root)
    monkeypatch.setattr(aot_driver, "_packaged_include_dir", lambda: pkg_inc)
    wheel_fp = aot_driver._aot_toolchain_fingerprint(["g++"])
    (pkg_inc / "sp_bigint.hpp").write_text("// changed stub\n", encoding="utf-8")
    assert aot_driver._aot_toolchain_fingerprint(["g++"]) != wheel_fp
    wheel_fp = aot_driver._aot_toolchain_fingerprint(["g++"])
    (pkg_inc / "new_packaged_header.hpp").write_text("// new\n", encoding="utf-8")
    assert aot_driver._aot_toolchain_fingerprint(["g++"]) != wheel_fp

    build_wasm = _load_module("_header_coverage_build_wasm_mut", REPO_ROOT / "tools" / "build_wasm.py")
    monkeypatch.setattr(build_wasm, "ROOT", tmp_path)
    monkeypatch.setattr(build_wasm, "WASM_SRC", wasm_src)
    wasm_fp = build_wasm._source_fingerprint()
    assert build_wasm._source_fingerprint() == wasm_fp
    (tmp_path / "csrc" / "sp_codec_asm.hpp").write_text("// wasm changed\n", encoding="utf-8")
    assert build_wasm._source_fingerprint() != wasm_fp
    wasm_fp = build_wasm._source_fingerprint()
    (tmp_path / "csrc" / "nested" / "new_header.hpp").write_text("// new3\n", encoding="utf-8")
    assert build_wasm._source_fingerprint() != wasm_fp


def test_wasm_strict_source_check_accepts_fresh_and_rejects_stale_artifacts(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    (tmp_path / "wasm").mkdir()
    (tmp_path / "csrc").mkdir()
    (tmp_path / "native").mkdir()
    (tmp_path / "out").mkdir()
    wasm_src = tmp_path / "wasm" / "spvm_wasm.cpp"
    wasm_src.write_text('#include "sp_standalone_vm.hpp"\n', encoding="utf-8")
    (tmp_path / "csrc" / "sp_standalone_vm.hpp").write_text(
        '#include "sp_codec_asm.hpp"\n', encoding="utf-8"
    )
    (tmp_path / "csrc" / "sp_codec_asm.hpp").write_text(
        '#include "sp_json.hpp"\n', encoding="utf-8"
    )
    (tmp_path / "csrc" / "sp_json.hpp").write_text("// json\n", encoding="utf-8")
    (tmp_path / "native" / "aot_runtime_standalone.hpp").write_text("// runtime\n", encoding="utf-8")

    build_wasm = _load_module("_header_coverage_build_wasm_check", REPO_ROOT / "tools" / "build_wasm.py")
    out_dir = tmp_path / "out"
    mjs = out_dir / "spacelang_vm.mjs"
    wasm_bin = out_dir / "spacelang_vm.wasm"
    manifest = out_dir / "manifest.json"
    mjs.write_bytes(b"export default 1;\n")
    wasm_bin.write_bytes(b"\x00asm\x01\x00\x00\x00")
    monkeypatch.setattr(build_wasm, "ROOT", tmp_path)
    monkeypatch.setattr(build_wasm, "WASM_SRC", wasm_src)
    monkeypatch.setattr(build_wasm, "WASM_OUT_DIR", out_dir)
    monkeypatch.setattr(build_wasm, "WASM_MJS", mjs)
    monkeypatch.setattr(build_wasm, "WASM_BIN", wasm_bin)
    monkeypatch.setattr(build_wasm, "WASM_MANIFEST", manifest)
    manifest.write_text(
        json.dumps(
            {
                "version": "2.0-wasm",
                "compiler": "test",
                "source_sha256": build_wasm._source_fingerprint(),
                "files": {
                    "spacelang_vm.mjs": build_wasm._sha256_file(mjs),
                    "spacelang_vm.wasm": build_wasm._sha256_file(wasm_bin),
                },
            }
        ),
        encoding="utf-8",
    )
    assert build_wasm._check(strict_sources=True) == 0
    (tmp_path / "csrc" / "sp_json.hpp").write_text("// changed json\n", encoding="utf-8")
    assert build_wasm._check(strict_sources=True) == 1
    capsys.readouterr()


def test_cmake_include_headers_cover_all_local_cpp_headers() -> None:
    cmake = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    installed: set[str] = set()
    for block in re.findall(r"install\s*\((.*?)\)", cmake, re.DOTALL):
        if "DESTINATION spacelang/_include" not in block:
            continue
        installed.update(
            re.findall(
                r"(?:csrc|native)/[A-Za-z0-9_./-]+\.(?:hpp|hxx|hh|h|inc|inl|ipp)(?![A-Za-z0-9_])",
                block,
            )
        )
    local_headers = _local_headers()
    assert local_headers <= installed
    assert {
        "csrc/aot_runtime_py.hpp",
        "csrc/sp_bigint.hpp",
        "csrc/sp_codec_asm.hpp",
        "csrc/sp_json.hpp",
        "csrc/std_capi.hpp",
        "csrc/std_kernels.hpp",
        "native/aot_runtime_standalone.hpp",
    } <= installed
