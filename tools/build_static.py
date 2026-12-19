#!/usr/bin/env python3
"""Prepare pinned Pyodide and pure-Python SpaceLang files for OPT_SP."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
import tempfile
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PACKAGE = ROOT / "spacelang"
STATIC = PACKAGE / "opt_sp" / "static"
PYODIDE_VERSION = "0.26.2"
PYODIDE_SHA256 = {
    "pyodide.js": "037907919d58ac79dbee2eee57e96507b79fad58260ab847dc6200443915c20f",
    "pyodide.asm.wasm": "8f631d8453672664131b2d4c9c41f3adf5d32e9efda2cb421d3fdf38cab57a21",
    "pyodide.asm.js": "704e56d209d8b867c8dd42e754a246db0175e448d59a46530803bdddfdfc78e0",
    "pyodide-lock.json": "0cb7ca8faf9c35af92b4d261996ddd51dd9a6c1074ee59279f1570d67af29644",
    "python_stdlib.zip": "0dd443755a0244ae3052f2e0834413d68c43f362c651edd47b785ea9d26e4853",
}
PYODIDE_FILES = tuple(PYODIDE_SHA256)
# Server-, CLI-, and native-extension-only modules that are never imported in Pyodide.
PYODIDE_EXCLUDED_MODULES = frozenset(
    {
        "cli_tools.py",
        "compress.py",
        "llm_client.py",
        "main.py",
        "quine.py",
        "vm_cpp.py",
    }
)
PYODIDE_EXCLUDED_DIRS = frozenset({"_include", "aot", "opt_sp"})


def _project_version() -> str:
    pyproject = ROOT / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(text)
        ver = data.get("project", {}).get("version")
        if isinstance(ver, str) and ver:
            return ver
    except ModuleNotFoundError:
        pass
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    if match:
        return match.group(1)
    return "0.2.5"


def _pyodide_init_bytes() -> bytes:
    version = _project_version()
    return (
        f"__version__ = {version!r}\n"
        "from .jit import jit\n\n"
        "__all__ = ['__version__', 'jit']\n"
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _check() -> int:
    required = [
        STATIC / "home.html",
        STATIC / "editor.html",
        STATIC / "visualize.html",
        STATIC / "studio.html",
        STATIC / "docs.html",
        STATIC / "tutorial.html",
        STATIC / "css" / "opt-sp.css",
        STATIC / "css" / "studio.css",
        STATIC / "css" / "home.css",
        STATIC / "css" / "doc.css",
        STATIC / "js" / "ai-loader-ui.js",
        STATIC / "js" / "ai-prompts.js",
        STATIC / "js" / "ai-provider.js",
        STATIC / "js" / "app.js",
        STATIC / "js" / "ascii-scene.js",
        STATIC / "js" / "browser-ai-engine.js",
        STATIC / "js" / "chat-panel.js",
        STATIC / "js" / "docs.js",
        STATIC / "js" / "download.js",
        STATIC / "js" / "editor.js",
        STATIC / "js" / "file-handles.js",
        STATIC / "js" / "handout.js",
        STATIC / "js" / "health.js",
        STATIC / "js" / "home.js",
        STATIC / "js" / "llm-bridge.js",
        STATIC / "js" / "llm-settings.js",
        STATIC / "js" / "pyodide-loader.js",
        STATIC / "js" / "pyodide-worker.js",
        STATIC / "js" / "runtime-env.js",
        STATIC / "js" / "scene-christmas-tree.js",
        STATIC / "js" / "scene-token-rain.js",
        STATIC / "js" / "visualizer.js",
        STATIC / "js" / "spacelang-kernel.js",
        STATIC / "js" / "studio-layout.js",
        STATIC / "js" / "sync-engine.js",
        STATIC / "js" / "trace-panel.js",
        STATIC / "js" / "wasm-worker.js",
        STATIC / "js" / "workspace.js",
        STATIC / "partials" / "ai-loader.html",
        STATIC / "partials" / "app-header.html",
        STATIC / "partials" / "chat-panel.html",
        STATIC / "partials" / "llm-settings.html",
        STATIC / "partials" / "settings-menu.html",
        STATIC / "partials" / "state-panels.html",
        STATIC / "partials" / "step-controls.html",
        STATIC / "ai-prompts.json",
        STATIC / "documentation.md",
        STATIC / "spacelang_pkg" / "manifest.json",
        *(STATIC / "pyodide" / name for name in PYODIDE_FILES),
    ]
    missing = [path for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        for path in missing:
            print(f"Missing or empty: {_display_path(path)}")
        return 1
    source_document = ROOT / "documentation.md"
    copied_document = STATIC / "documentation.md"
    if source_document.is_file() and copied_document.read_bytes() != source_document.read_bytes():
        print(
            "Stale: spacelang/opt_sp/static/documentation.md no longer matches "
            "documentation.md; rerun tools/build_static.py."
        )
        return 1
    from spacelang.opt_sp._pages import export_ai_prompts_json_bytes

    expected_prompts = export_ai_prompts_json_bytes()
    copied_prompts = STATIC / "ai-prompts.json"
    if copied_prompts.read_bytes() != expected_prompts:
        print(
            "Stale: spacelang/opt_sp/static/ai-prompts.json no longer matches "
            "spacelang/opt_sp/llm_proxy.py; rerun tools/build_static.py."
        )
        return 1
    for name, expected_hash in PYODIDE_SHA256.items():
        actual_hash = _sha256_file(STATIC / "pyodide" / name)
        if actual_hash != expected_hash:
            print(
                f"SHA-256 mismatch for pyodide/{name}: expected {expected_hash}, got {actual_hash}"
            )
            return 1
    manifest = json.loads((STATIC / "spacelang_pkg" / "manifest.json").read_text(encoding="utf-8"))
    if not manifest:
        print("SpaceLang module manifest is empty.")
        return 1
    if any(
        not isinstance(entry.get("url"), str) or entry["url"].startswith("/")
        for entry in manifest
    ):
        print("SpaceLang module manifest URLs must be relative.")
        return 1
    pkg_dir = STATIC / "spacelang_pkg" / "spacelang"
    listed_paths: set[Path] = set()
    for entry in manifest:
        rel_path = entry.get("path", "")
        module = STATIC / "spacelang_pkg" / rel_path
        if not module.is_file() or module.stat().st_size == 0:
            print(f"Missing or empty: {_display_path(module)}")
            return 1
        if module.name in PYODIDE_EXCLUDED_MODULES and module.parent == pkg_dir:
            print(f"Excluded module listed in manifest: {_display_path(module)}")
            return 1
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            print(f"Missing SHA-256 in manifest for {rel_path}; rerun tools/build_static.py.")
            return 1
        actual_sha = _sha256_file(module)
        if actual_sha != expected_sha:
            print(f"SHA-256 mismatch for {_display_path(module)}; rerun tools/build_static.py.")
            return 1
        rel_in_pkg = module.relative_to(pkg_dir).as_posix()
        top_part = rel_in_pkg.split("/", 1)[0]
        if top_part in PYODIDE_EXCLUDED_DIRS:
            print(f"Excluded directory listed in manifest: {_display_path(module)}")
            return 1
        if rel_in_pkg == "__init__.py":
            if module.read_bytes() != _pyodide_init_bytes():
                print(
                    f"Stale: {_display_path(module)} does not match generated Pyodide __init__.py; "
                    "rerun tools/build_static.py."
                )
                return 1
        else:
            live_source = PACKAGE / rel_in_pkg
            if not live_source.is_file() or module.read_bytes() != live_source.read_bytes():
                print(
                    f"Stale: {_display_path(module)} no longer matches "
                    f"spacelang/{rel_in_pkg}; rerun tools/build_static.py."
                )
                return 1
        listed_paths.add(module.resolve())
    if pkg_dir.is_dir():
        for excl_dir in sorted(PYODIDE_EXCLUDED_DIRS):
            if (pkg_dir / excl_dir).exists():
                print(f"Excluded directory present in spacelang_pkg: {_display_path(pkg_dir / excl_dir)}")
                return 1
        for existing in sorted(pkg_dir.rglob("*.py")):
            if existing.resolve() not in listed_paths:
                print(f"Unreferenced module in spacelang_pkg: {_display_path(existing)}")
                return 1
    expected_rel_paths = {
        source.name
        for source in PACKAGE.glob("*.py")
        if source.name not in PYODIDE_EXCLUDED_MODULES
    }
    std_dir = PACKAGE / "std"
    if std_dir.is_dir():
        for source in sorted(std_dir.glob("*.py")):
            expected_rel_paths.add(f"std/{source.name}")
    listed_rel_paths = {path.relative_to(pkg_dir.resolve()).as_posix() for path in listed_paths}
    missing_modules = sorted(expected_rel_paths - listed_rel_paths)
    if missing_modules:
        print(
            "Missing modules in spacelang_pkg manifest: "
            + ", ".join(missing_modules)
            + "; rerun tools/build_static.py."
        )
        return 1
    wasm_manifest_path = STATIC / "wasm" / "manifest.json"
    wasm_checked = 0
    if wasm_manifest_path.is_file():
        wasm_manifest = json.loads(wasm_manifest_path.read_text(encoding="utf-8"))
        wasm_files = wasm_manifest.get("files") if isinstance(wasm_manifest, dict) else None
        if not isinstance(wasm_files, dict):
            print("Invalid wasm/manifest.json; rerun tools/build_wasm.py.")
            return 1
        for name in ("spacelang_vm.mjs", "spacelang_vm.wasm"):
            wpath = STATIC / "wasm" / name
            if not wpath.is_file() or wpath.stat().st_size == 0:
                print(f"Missing or empty: {_display_path(wpath)}")
                return 1
            if wasm_files.get(name) != _sha256_file(wpath):
                print(f"SHA-256 mismatch for {_display_path(wpath)}; rerun tools/build_wasm.py.")
                return 1
            wasm_checked += 1
    print(
        f"OPT_SP static files verified ({len(required) + len(manifest) + wasm_checked} required files)."
    )
    return 0


def _copy_pyodide_distribution() -> None:
    url = (
        "https://github.com/pyodide/pyodide/releases/download/"
        f"{PYODIDE_VERSION}/pyodide-{PYODIDE_VERSION}.tar.bz2"
    )
    with tempfile.TemporaryDirectory(prefix="opt-sp-pyodide-") as temp_dir:
        archive_path = Path(temp_dir) / "pyodide.tar.bz2"
        staged_dir = Path(temp_dir) / "staged"
        staged_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Pyodide {PYODIDE_VERSION}…")
        urlretrieve(url, archive_path)
        found = set()
        with tarfile.open(archive_path, "r:bz2") as archive:
            for member in archive.getmembers():
                filename = Path(member.name).name
                if filename not in PYODIDE_SHA256 or not member.isfile():
                    continue
                source = archive.extractfile(member)
                if source is None:
                    continue
                payload = source.read()
                actual_hash = _sha256_bytes(payload)
                expected_hash = PYODIDE_SHA256[filename]
                if actual_hash != expected_hash:
                    raise ValueError(
                        f"SHA-256 mismatch for Pyodide {PYODIDE_VERSION} file {filename}: "
                        f"expected {expected_hash}, got {actual_hash}"
                    )
                (staged_dir / filename).write_bytes(payload)
                found.add(filename)
        missing = set(PYODIDE_FILES) - found
        if missing:
            raise FileNotFoundError(
                f"Pyodide {PYODIDE_VERSION} archive is missing: {', '.join(sorted(missing))}"
            )
        destination = STATIC / "pyodide"
        destination.mkdir(parents=True, exist_ok=True)
        for filename in PYODIDE_FILES:
            shutil.copyfile(staged_dir / filename, destination / filename)


def _copy_spacelang_modules(dest_root: Path | None = None) -> None:
    root = STATIC if dest_root is None else dest_root
    destination = root / "spacelang_pkg" / "spacelang"
    if destination.is_dir():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for source in sorted(PACKAGE.glob("*.py")):
        if source.name in PYODIDE_EXCLUDED_MODULES:
            continue
        if source.name == "__init__.py":
            raw = _pyodide_init_bytes()
        else:
            raw = source.read_bytes()
        target = destination / source.name
        target.write_bytes(raw)
        relative = f"spacelang/{source.name}"
        manifest.append({
            "path": relative,
            "url": f"spacelang_pkg/{relative}",
            "sha256": _sha256_bytes(raw),
        })
    std_dir = PACKAGE / "std"
    if std_dir.is_dir():
        std_dest = destination / "std"
        std_dest.mkdir(parents=True, exist_ok=True)
        for source in sorted(std_dir.glob("*.py")):
            raw = source.read_bytes()
            target = std_dest / source.name
            target.write_bytes(raw)
            relative = f"spacelang/std/{source.name}"
            manifest.append({
                "path": relative,
                "url": f"spacelang_pkg/{relative}",
                "sha256": _sha256_bytes(raw),
            })
    manifest_path = root / "spacelang_pkg" / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def _copy_documentation(dest_root: Path | None = None) -> None:
    """Ship the Markdown that /docs renders inside the package tree.

    A wheel contains only ``spacelang/``, so the document kept at the
    repository root must also exist under ``spacelang/opt_sp/static/``.
    """
    source = ROOT / "documentation.md"
    if not source.is_file():
        raise FileNotFoundError(f"Missing documentation source: {source}")
    root = STATIC if dest_root is None else dest_root
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, root / "documentation.md")


def _write_ai_prompts_json(dest_root: Path | None = None) -> None:
    """Export authoritative LLM prompt & Core IR metadata for Browser AI."""
    from spacelang.opt_sp._pages import export_ai_prompts_json_bytes

    root = STATIC if dest_root is None else dest_root
    root.mkdir(parents=True, exist_ok=True)
    (root / "ai-prompts.json").write_bytes(export_ai_prompts_json_bytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only verify built static assets")
    parser.add_argument(
        "--no-pyodide",
        action="store_true",
        help="skip re-downloading the Pyodide distribution",
    )
    args = parser.parse_args()
    if args.check:
        return _check()

    if not args.no_pyodide:
        _copy_pyodide_distribution()
    _copy_spacelang_modules()
    _copy_documentation()
    _write_ai_prompts_json()
    total_size = sum(path.stat().st_size for path in STATIC.rglob("*") if path.is_file())
    file_count = sum(1 for path in STATIC.rglob("*") if path.is_file())
    print(f"Prepared {file_count} files ({total_size / (1024 * 1024):.1f} MiB).")
    return _check()


if __name__ == "__main__":
    raise SystemExit(main())
