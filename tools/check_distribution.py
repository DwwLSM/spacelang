#!/usr/bin/env python3
"""Verify built package archives contain OPT_SP static assets, MIT LICENSE, and PyPI classifiers."""

from __future__ import annotations

import argparse
import ast
from email.parser import Parser as EmailHeaderParser
import json
from pathlib import Path
import re
import sys
import tarfile
import zipfile

TOOLS_DIR = Path(__file__).resolve().parent
ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from build_static import STATIC


PACKAGE_STATIC = "spacelang/opt_sp/static/"
REQUIRED_WASM_STATIC: frozenset[str] = frozenset(
    {
        "wasm/spacelang_vm.mjs",
        "wasm/spacelang_vm.wasm",
    }
)
PYPROJECT = ROOT / "pyproject.toml"
SDIST_FORBIDDEN_SUBPATHS = ("tests/cpp/", "build-cpp-tests/")


def _expected_classifiers(pyproject_path: Path = PYPROJECT) -> list[str]:
    text = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(text)
        return list(data.get("project", {}).get("classifiers", []))
    except ModuleNotFoundError:
        match = re.search(r"(?ms)^classifiers\s*=\s*(\[.*?\])", text)
        if not match:
            return []
        return list(ast.literal_eval(match.group(1)))


def _static_files() -> set[str]:
    return {
        path.relative_to(STATIC).as_posix()
        for path in STATIC.rglob("*")
        if path.is_file()
    }


def _parse_metadata_classifiers(metadata_text: str) -> set[str]:
    msg = EmailHeaderParser().parsestr(metadata_text)
    return set(msg.get_all("Classifier") or [])


def _is_wheel_license(name: str) -> bool:
    parts = name.split("/")
    if len(parts) < 2 or not parts[0].endswith(".dist-info"):
        return False
    return parts[-1] == "LICENSE"


def _inspect_archive(
    path: Path,
) -> tuple[set[str], str | None, str | None, list[str]]:
    """Return (static_files, metadata_text, license_text, forbidden_hits)."""
    static_files: set[str] = set()
    metadata_text: str | None = None
    license_text: str | None = None
    forbidden_hits: list[str] = []

    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                name = info.filename
                if name.startswith(PACKAGE_STATIC) and info.file_size > 0:
                    static_files.add(name[len(PACKAGE_STATIC) :])
                elif (
                    metadata_text is None
                    and name.endswith(".dist-info/METADATA")
                    and name.count("/") == 1
                ):
                    metadata_text = archive.read(info).decode("utf-8", errors="replace")
                elif license_text is None and _is_wheel_license(name) and info.file_size > 0:
                    license_text = archive.read(info).decode("utf-8", errors="replace")
        return static_files, metadata_text, license_text, forbidden_hits

    if path.name.endswith((".tar.gz", ".tgz")):
        with tarfile.open(path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                name = member.name.lstrip("./")
                for forbidden in SDIST_FORBIDDEN_SUBPATHS:
                    if f"/{forbidden}" in name or name.startswith(forbidden):
                        forbidden_hits.append(name)
                if member.size > 0 and PACKAGE_STATIC in name:
                    static_files.add(name.split(PACKAGE_STATIC, 1)[1])
                parts = name.split("/")
                if metadata_text is None and len(parts) == 2 and parts[1] == "PKG-INFO":
                    handle = archive.extractfile(member)
                    if handle is not None:
                        metadata_text = handle.read().decode("utf-8", errors="replace")
                elif license_text is None and len(parts) == 2 and parts[1] == "LICENSE" and member.size > 0:
                    handle = archive.extractfile(member)
                    if handle is not None:
                        license_text = handle.read().decode("utf-8", errors="replace")
        return static_files, metadata_text, license_text, forbidden_hits

    raise ValueError(f"Unsupported distribution archive: {path}")


def check_archive(
    path: Path,
    *,
    required_static: set[str] | None = None,
    expected_classifiers: list[str] | None = None,
    require_wasm: bool = False,
) -> list[str]:
    """Return a list of verification error messages (empty list means pass)."""
    errors: list[str] = []
    req_static = set(_static_files() if required_static is None else required_static)
    if require_wasm:
        req_static.update(REQUIRED_WASM_STATIC)
    exp_classifiers = _expected_classifiers() if expected_classifiers is None else expected_classifiers

    present_static, metadata_text, license_text, forbidden_hits = _inspect_archive(path)
    for name in sorted(req_static - present_static):
        errors.append(f"{path}: missing {PACKAGE_STATIC}{name}")
    for hit in sorted(forbidden_hits):
        errors.append(f"{path}: unexpected excluded file {hit}")

    if not license_text or "MIT License" not in license_text:
        errors.append(f"{path}: missing or invalid MIT LICENSE file")

    if metadata_text is None:
        errors.append(f"{path}: missing METADATA / PKG-INFO")
    else:
        present_classifiers = _parse_metadata_classifiers(metadata_text)
        for classifier in exp_classifiers:
            if classifier not in present_classifiers:
                errors.append(f"{path}: missing Classifier: {classifier}")
    return errors


def _load_static_manifest(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data or not all(isinstance(item, str) and item for item in data):
        raise ValueError(f"Invalid static manifest {path}: expected a non-empty JSON list of file paths")
    return set(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument(
        "--require-wasm",
        action="store_true",
        help="fail unless the built Wasm VM bundle (wasm/spacelang_vm.{mjs,wasm}) is included",
    )
    parser.add_argument(
        "--static-manifest",
        type=Path,
        default=None,
        help="JSON manifest listing required OPT_SP static files (avoids reading local static tree)",
    )
    parser.add_argument(
        "--write-static-manifest",
        type=Path,
        default=None,
        help="write the verified OPT_SP static file list as JSON to PATH for downstream publish jobs",
    )
    args = parser.parse_args(argv)

    archives: list[Path] = []
    for path in args.archives:
        if path.is_dir():
            archives.extend(
                sorted(
                    archive
                    for archive in path.iterdir()
                    if archive.suffix == ".whl" or archive.name.endswith((".tar.gz", ".tgz"))
                )
            )
        else:
            archives.append(path)

    required = _load_static_manifest(args.static_manifest) if args.static_manifest else _static_files()
    if args.require_wasm:
        required |= REQUIRED_WASM_STATIC
    expected_classifiers = _expected_classifiers()
    if not archives:
        parser.error("no distribution archives found")
    for path in archives:
        errors = check_archive(
            path,
            required_static=required,
            expected_classifiers=expected_classifiers,
            require_wasm=args.require_wasm,
        )
        if errors:
            for line in errors:
                print(line)
            return 1
        print(
            f"{path}: verified {len(required)} OPT_SP static files, "
            f"MIT LICENSE, and {len(expected_classifiers)} classifiers."
        )
    if args.write_static_manifest is not None:
        args.write_static_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_static_manifest.write_text(
            json.dumps(sorted(required), indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
