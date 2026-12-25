"""Regression tests for Round 3 (wheel header packaging, _pyfallback parity, pyfront hints import, scripts)."""

from __future__ import annotations

import inspect
import math
from pathlib import Path
import sys

import pytest

from spacelang import compile_py
from spacelang.aot import AOTOptions
from spacelang.aot import driver as aot_driver
from spacelang.errors import ParseError
from spacelang.std import _pyfallback as py_std
from spacelang import std as live_std
from spacelang.vm_py import VM as PythonVM


REPO_ROOT = Path(__file__).resolve().parents[1]


class _CustomIdx:
    def __init__(self, n: int) -> None:
        self.n = n

    def __index__(self) -> int:
        return self.n


class _CustomFloat:
    def __init__(self, v: float) -> None:
        self.v = v

    def __float__(self) -> float:
        return self.v


# ------------------------------------------------------------------ 3.1 Wheel & Sdist Packaging


def test_r3_wheel_include_fallback_and_fingerprint(tmp_path: Path, monkeypatch) -> None:
    """When repo csrc/native are absent (installed wheel), driver falls back to spacelang/_include."""
    fake_repo = tmp_path / "no_repo"
    fake_repo.mkdir()
    pkg_inc = tmp_path / "installed_pkg" / "_include"
    pkg_inc.mkdir(parents=True)
    for hdr in (
        "aot_runtime_py.hpp",
        "sp_bigint.hpp",
        "std_capi.hpp",
        "std_kernels.hpp",
        "aot_runtime_standalone.hpp",
    ):
        (pkg_inc / hdr).write_text(f"// stub {hdr}\n", encoding="utf-8")

    monkeypatch.setattr(aot_driver, "_repo_root", lambda: fake_repo)
    monkeypatch.setattr(aot_driver, "_packaged_include_dir", lambda: pkg_inc)

    assert aot_driver._resolve_runtime_include_dirs("pyext") == [pkg_inc]
    assert aot_driver._resolve_runtime_include_dirs("standalone") == [pkg_inc]

    cpp_file = tmp_path / "dummy.cpp"
    cpp_file.write_text("int main(){return 0;}\n", encoding="utf-8")
    out_file = tmp_path / "dummy.out"
    cmd_pyext = aot_driver._build_compile_command(
        ["g++"], cpp_file, out_file, AOTOptions(target="pyext")
    )
    cmd_sa = aot_driver._build_compile_command(
        ["g++"], cpp_file, out_file, AOTOptions(target="standalone")
    )
    assert str(pkg_inc) in cmd_pyext
    assert str(pkg_inc) in cmd_sa

    fp1 = aot_driver._aot_toolchain_fingerprint(["g++"])
    (pkg_inc / "aot_runtime_py.hpp").write_text("// modified header\n", encoding="utf-8")
    fp2 = aot_driver._aot_toolchain_fingerprint(["g++"])
    assert fp1 != fp2


def test_r3_packaging_metadata_includes_headers_and_warnings() -> None:
    """CMakeLists.txt, pyproject.toml, MANIFEST.in, and build_static.py cover runtime headers cleanly."""
    cmake = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    for hdr in (
        "csrc/aot_runtime_py.hpp",
        "csrc/sp_bigint.hpp",
        "csrc/std_capi.hpp",
        "csrc/std_kernels.hpp",
        "native/aot_runtime_standalone.hpp",
    ):
        assert hdr in cmake
    assert "DESTINATION spacelang/_include" in cmake
    assert cmake.count("-Wall -Wextra") >= 3
    assert cmake.count("/W3 /utf-8") >= 3

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"native/aot_runtime_standalone.hpp"' in pyproject
    manifest_in = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "native/aot_runtime_standalone.hpp" in manifest_in

    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import build_static

    init_text = build_static._pyodide_init_bytes().decode("utf-8")
    assert build_static._project_version() in init_text
    assert "from .jit import jit" in init_text
    assert "_include" in build_static.PYODIDE_EXCLUDED_DIRS


# ------------------------------------------------------------------ 3.2 _pyfallback.py Parity


@pytest.mark.parametrize("mod", [py_std, live_std], ids=["pyfallback", "live"])
def test_r3_std_pyfallback_and_native_parity(mod) -> None:
    """_pyfallback.py matches native C++20 on _to_f64, NaN equality, _UNSET None rejection, and __index__."""
    # 1. FloatArray rejects str/bytes/bytearray (matching PyFloat_AsDouble), accepts __float__ & __index__.
    for bad in ("1.5", b"1.5", bytearray(b"1.5")):
        with pytest.raises(TypeError):
            mod.FloatArray([bad])
    fa = mod.FloatArray([_CustomFloat(2.5), _CustomIdx(3), True, 4])
    assert fa.to_list() == [2.5, 3.0, 1.0, 4.0]

    # 2. FloatArray/FloatView NaN self-equality is always False (no Python list `is` shortcut!).
    nan_arr = mod.FloatArray([float("nan")])
    assert math.isnan(nan_arr[0])
    assert (nan_arr == nan_arr) is False
    nan_view = mod.view(nan_arr)
    assert (nan_view == nan_arr) is False
    assert (nan_arr == nan_view) is False
    assert (nan_view == nan_view) is False

    # 3. Explicit None for init or fill_value raises TypeError across all three containers.
    for cls in (mod.IntArray, mod.FloatArray, mod.ByteBuffer):
        with pytest.raises(TypeError):
            cls(None)
        with pytest.raises(TypeError):
            cls(3, None)
        arr = cls([1, 2])
        with pytest.raises(TypeError):
            arr.resize(4, None)

    # 4. __index__ objects construct sized arrays; bool is NOT treated as integer length.
    assert mod.IntArray(_CustomIdx(4)).to_list() == [0, 0, 0, 0]
    assert mod.FloatArray(_CustomIdx(3), 1.5).to_list() == [1.5, 1.5, 1.5]
    assert mod.ByteBuffer(_CustomIdx(3), 7).to_list() == [7, 7, 7]
    with pytest.raises(TypeError):
        mod.IntArray(True)


# ------------------------------------------------------------------ 3.3 pyfront hints import & scripts


def test_r3_pyfront_import_spacelang_std_hints_alias() -> None:
    """`import spacelang.std.hints as h` compiles and runs identically across Python & C++ VMs."""
    src = (
        "import spacelang.std.hints as h\n"
        "acc = 0\n"
        "for i in h.unroll(5):\n"
        "    if h.likely(i > 1):\n"
        "        acc = acc + i\n"
        "    elif h.unlikely(i == 0):\n"
        "        acc = acc + 10\n"
    )
    prog = compile_py(src)
    py_vm = PythonVM(prog)
    py_vm.run()
    assert py_vm.globals_["acc"] == 19

    try:
        from spacelang.vm_cpp import VM as CppVM
    except ImportError:
        CppVM = None
    if CppVM is not None:
        cpp_vm = CppVM(prog)
        cpp_vm.run()
        assert cpp_vm.globals_["acc"] == 19

    # Bare dotted import without alias raises a clear ParseError.
    with pytest.raises(ParseError, match="import spacelang.std.hints as"):
        compile_py("import spacelang.std.hints\n")


def test_r3_native_scripts_use_cpp20_and_bootstrap_aot_uses_spc2() -> None:
    """Native spvm/compiler scripts stay aligned on C++20 (-Icsrc) and bootstrap_check AOT compiles spc2.sp."""
    for rel in (
        "native/build.sh",
        "native/build.ps1",
        "native/build_compiler.sh",
        "native/build_compiler.ps1",
        "native/embed.py",
        "tools/bootstrap_check.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "c++20" in text, f"{rel} should target C++20"
        assert "c++17" not in text, f"{rel} should not reference legacy C++17"
        assert "csrc" in text, f"{rel} should pass the csrc include path"

    build_sh = (REPO_ROOT / "native/build.sh").read_text(encoding="utf-8")
    assert "Darwin" in build_sh
    assert '"$cxx"' in build_sh
    embed_py = (REPO_ROOT / "native/embed.py").read_text(encoding="utf-8")
    assert 'os.name == "nt"' in embed_py

    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import bootstrap_check

    src_aot = inspect.getsource(bootstrap_check.build_spc_aot)
    assert "parse(tokenize(" in src_aot
    assert "compile_py(" not in src_aot


def test_wave3b_disasm_injection_surrogates_and_canonical_aot_signature() -> None:
    """Wave 3B: disassemble rejects unsafe symbols, asm rejects \\u surrogates, AOT hashes canonical IR."""
    from spacelang.aot.driver import _canonical_ir_signature
    from spacelang.asm import assemble
    from spacelang.disasm import disassemble
    from spacelang.errors import ParseError
    from spacelang.ir import Instr, OP, Program

    # 1. Crafted .name or .label entries cannot inject .spasm instructions or directives.
    for bad_name in ("x=0\nPUSH_INT 1\nHALT", "a b", "foo;comment", "bad=name", "q\"uote", ""):
        prog = Program(instrs=[Instr(OP.HALT)], names={bad_name: 0})
        with pytest.raises(ValueError, match="unsafe|empty"):
            disassemble(prog)

    bad_label_prog = Program(instrs=[Instr(OP.HALT)], labels={"ok\nHALT": 0})
    with pytest.raises(ValueError, match="unsafe"):
        disassemble(bad_label_prog)

    # 2. asm.py rejects lone UTF-16 surrogates in \uXXXX escapes (matching \UXXXXXXXX & encoder.py).
    for esc in (r'PUSH_STR "\ud800"', r'PUSH_STR "\udfff"'):
        with pytest.raises(ParseError, match="Unicode scalar"):
            assemble(esc + "\nHALT\n")

    # 3. Canonical AOT cache signature is deterministic JSON independent of disassemble().
    p1 = Program(instrs=[Instr(OP.PUSH_INT, [7]), Instr(OP.HALT)], names={"x": 0})
    p2 = Program(instrs=[Instr(OP.PUSH_INT, [8]), Instr(OP.HALT)], names={"x": 0})
    assert _canonical_ir_signature(p1) == _canonical_ir_signature(p1)
    assert _canonical_ir_signature(p1) != _canonical_ir_signature(p2)
    assert b'"instrs"' in _canonical_ir_signature(p1)


def test_wave3_aot_toolchain_fingerprint_delimiter_and_ci_hygiene() -> None:
    """Wave 3: _aot_toolchain_fingerprint frames every file with NUL; CI runs bootstrap and OIDC PyPI."""
    from spacelang.aot import driver

    src_fp = inspect.getsource(driver._aot_toolchain_fingerprint)
    # Both Python source loop and header loop emit a trailing NUL delimiter after read_bytes().
    assert src_fp.count('h.update(b"\\x00")') >= 4 or src_fp.count("h.update(b'\\x00')") >= 4
    assert "h.update(fpath.read_bytes())\n            h.update(b\"\\x00\")" in src_fp

    tests_yml = (REPO_ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
    assert "native-bootstrap:" in tests_yml
    assert "sh native/build.sh" in tests_yml
    assert "sh native/build_compiler.sh" in tests_yml
    assert "tests/test_bootstrap.py" in tests_yml
    assert "assert skipped == 0" in tests_yml

    for wf_name, env_name in (
        ("publish-pypi.yml", "pypi"),
        ("publish-testpypi.yml", "testpypi"),
    ):
        wf = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
        # id-token: write must be scoped to the publish job (never top-level workflow permissions).
        top_part, jobs_part = wf.split("jobs:", 1)
        assert "id-token: write" not in top_part
        assert "id-token: write" in jobs_part
        assert f"environment: {env_name}" in jobs_part
        assert "OIDC Trusted Publishing" in jobs_part
        assert "secrets." not in "\n".join(line for line in wf.splitlines() if line.strip().startswith("if:"))


def test_wave4_oidc_least_privilege_static_manifest_and_gtest_sha_pin(tmp_path: Path) -> None:
    """[INFRA2-01, INFRA2-03] Verify least-privilege OIDC publish jobs, offline static manifest, and GTest SHA pin."""
    import json
    import re
    import zipfile

    # 1. [INFRA2-03] CMakeLists.txt pins GoogleTest FetchContent to an immutable 40-char commit SHA.
    cmake = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"GIT_TAG\s+([0-9a-f]{40})\b", cmake)
    assert m is not None, "CMakeLists.txt must pin GoogleTest GIT_TAG to a 40-char commit SHA"
    assert m.group(1) == "b514bdc898e2951020cbdca1304b75f5950d1f59"
    assert "GIT_SHALLOW TRUE" not in cmake

    # 2. [INFRA2-01] Neither publish-pypi.yml nor publish-testpypi.yml runs build_static.py, pip install,
    #    cibuildwheel, or pytest inside the privileged id-token: write publish job.
    for wf_name in ("publish-pypi.yml", "publish-testpypi.yml"):
        wf = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
        before_publish, sep, publish_job = wf.partition("\n  publish:\n")
        assert sep, f"{wf_name} missing publish job"
        assert "id-token: write" not in before_publish, f"{wf_name} leaked id-token: write outside publish job"
        assert "id-token: write" in publish_job
        assert "--static-manifest" in publish_job
        assert "tools/build_static.py" not in publish_job
        assert "pip install" not in publish_job
        assert "cibuildwheel" not in publish_job
        assert "pytest" not in publish_job

    testpypi_wf = (REPO_ROOT / ".github" / "workflows" / "publish-testpypi.yml").read_text(encoding="utf-8")
    assert "\n  build:\n" in testpypi_wf
    assert "needs: [build]" in testpypi_wf

    # 3. tools/check_distribution.py supports --static-manifest and --write-static-manifest offline.
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import check_distribution
    from spacelang._version import __version__ as pkg_ver

    classifiers = check_distribution._expected_classifiers()
    meta_lines = ["Metadata-Version: 2.1", "Name: spacelanguage", *(f"Classifier: {c}" for c in classifiers)]
    whl = tmp_path / f"spacelanguage-{pkg_ver}-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr(f"spacelanguage-{pkg_ver}.dist-info/METADATA", "\n".join(meta_lines) + "\n")
        zf.writestr(f"spacelanguage-{pkg_ver}.dist-info/LICENSE", "MIT License\n")
        zf.writestr("spacelang/opt_sp/static/js/app.js", "// ok\n")
        zf.writestr("spacelang/opt_sp/static/wasm/spacelang_vm.mjs", "export default {};\n")
        zf.writestr("spacelang/opt_sp/static/wasm/spacelang_vm.wasm", b"\x00asm\x01\x00\x00\x00")

    manifest_ok = tmp_path / "manifest_ok.json"
    manifest_ok.write_text(json.dumps(["js/app.js"]), encoding="utf-8")
    manifest_out = tmp_path / "manifest_out.json"
    rc_ok = check_distribution.main(
        [
            "--require-wasm",
            "--static-manifest",
            str(manifest_ok),
            "--write-static-manifest",
            str(manifest_out),
            str(whl),
        ]
    )
    assert rc_ok == 0
    written = json.loads(manifest_out.read_text(encoding="utf-8"))
    assert "js/app.js" in written and "wasm/spacelang_vm.wasm" in written

    manifest_missing = tmp_path / "manifest_missing.json"
    manifest_missing.write_text(json.dumps(["js/app.js", "pyodide/pyodide.js"]), encoding="utf-8")
    rc_fail = check_distribution.main(
        ["--require-wasm", "--static-manifest", str(manifest_missing), str(whl)]
    )
    assert rc_fail == 1

