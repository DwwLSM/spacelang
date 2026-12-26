#!/usr/bin/env python3
"""Build a self-contained static GitHub Pages bundle for the SpaceLang OPT_SP Playground.

Reuses ``spacelang.opt_sp._pages`` so static pages share the exact HTML partial
expansion, ``documentation.md`` Markdown rendering, and ``ai-prompts.json``
export used by the ASGI server while staying 100% serverless and subpath-portable.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spacelang.opt_sp import _pages
from tools import build_static

STATIC = build_static.STATIC
DEFAULT_OUTPUT = ROOT / "dist" / "pages"
ASSET_DIRS = ("css", "js", "wasm", "spacelang_pkg", "pyodide", "examples")
ASSET_FILES = ("documentation.md", "ai-prompts.json")

_FORBIDDEN_STATIC_HREF_RE = re.compile(
    r'href="/(?:editor|studio|visualizer|visualize|docs|tutorial|home)(?:\.html)?"'
)
_UNRESOLVED_MARKERS = (
    "<!-- #include",
    "{{back_link}}",
    "{{page_title}}",
    "{{doc_body}}",
    "{{doc_toc}}",
    "__OPT_SP_CONTROL_TOKEN__",
)


def _redirect_html(target: str, label: str) -> str:
    safe_target = html.escape(target, quote=True)
    safe_label = html.escape(label)
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        f'  <meta http-equiv="refresh" content="0; url={safe_target}">\n'
        f"  <title>Redirecting to {safe_label}</title>\n"
        "</head>\n"
        "<body>\n"
        f'  <p>Redirecting to <a href="{safe_target}">{safe_label}</a>…</p>\n'
        f"  <script>location.replace({json.dumps(target)});</script>\n"
        "</body>\n"
        "</html>\n"
    )


_PROTECTED_REPO_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        "benchmarks",
        "bootstrap",
        "csrc",
        "design",
        "docs",
        "native",
        "scripts",
        "spacelang",
        "tests",
        "tools",
        "training",
        "wasm",
    }
)


def _has_git_tracked_files(repo_root: Path, candidate: Path) -> bool:
    """Return True when ``candidate`` under ``repo_root`` contains any git-tracked paths.

    Fails closed (returns True) when ``.git`` is present and ``git ls-files`` fails or times out,
    preventing destructive cleanup when tracked status cannot be verified.
    """
    if not (repo_root / ".git").exists():
        return False
    try:
        rel = candidate.relative_to(repo_root).as_posix()
    except ValueError:
        return False
    if not rel or rel == ".":
        return True
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--", rel],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    if proc.returncode != 0:
        return True
    return bool(proc.stdout.strip())


def _validate_safe_output_dir(output_dir: Path) -> Path:
    """Refuse destructive cleanup if ``output_dir`` targets a root, home, source, or tracked tree."""
    out = output_dir.resolve()
    repo_root = ROOT.resolve()
    static_root = STATIC.resolve()
    try:
        home_dir: Path | None = Path.home().resolve()
    except RuntimeError:
        home_dir = None

    if out == out.parent:
        raise ValueError(f"Refusing to overwrite filesystem root as --output: {out}")
    if home_dir is not None and out == home_dir:
        raise ValueError(f"Refusing to overwrite user home directory as --output: {out}")
    if out == repo_root or out in repo_root.parents:
        raise ValueError(f"Refusing to overwrite repository root or ancestor as --output: {out}")
    if out == static_root or out in static_root.parents or static_root in out.parents:
        raise ValueError(f"Refusing to overwrite OPT_SP static source tree as --output: {out}")
    if out.is_relative_to(repo_root):
        rel_parts = out.relative_to(repo_root).parts
        if rel_parts and rel_parts[0].lower() in _PROTECTED_REPO_DIRS:
            raise ValueError(f"Refusing to overwrite protected repository directory as --output: {out}")
        if _has_git_tracked_files(repo_root, out):
            raise ValueError(f"Refusing to overwrite tracked repository subdirectory as --output: {out}")
    return out


def build_pages(
    output_dir: Path,
    *,
    cname: str | None = None,
    hf_repo: str | None = None,
    hf_file: str | None = None,
    cdn_base: str | None = None,
    compat_wasm: str | None = None,
    ctx_size: int | None = None,
    require_wasm: bool = True,
    sync_static: bool = True,
    skip_pyodide_download: bool = True,
) -> Path:
    """Emit a deployable static GitHub Pages bundle under ``output_dir``."""
    out = _validate_safe_output_dir(output_dir)

    if sync_static:
        if not skip_pyodide_download:
            build_static._copy_pyodide_distribution()
        build_static._copy_spacelang_modules()
        build_static._copy_documentation()
        build_static._write_ai_prompts_json()

    if require_wasm:
        for name in ("spacelang_vm.mjs", "spacelang_vm.wasm"):
            wpath = STATIC / "wasm" / name
            if not wpath.is_file() or wpath.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Missing Wasm VM artifact {wpath}. Run `python tools/build_wasm.py` first."
                )

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    # Copy runtime static directories (skipping server-side `partials/` and Node ESM `package.json`).
    for dirname in ASSET_DIRS:
        src = STATIC / dirname
        if src.is_dir():
            shutil.copytree(src, out / dirname, ignore=shutil.ignore_patterns("package.json"))

    for filename in ASSET_FILES:
        src = STATIC / filename
        if src.is_file():
            shutil.copyfile(src, out / filename)

    # When running with sync_static=False (e.g. isolated unit tests), populate
    # generated pure-Python / Markdown / prompt assets directly in `out` so we
    # never mutate `spacelang/opt_sp/static/` in the working tree.
    if not sync_static:
        build_static._copy_spacelang_modules(out)
        build_static._copy_documentation(out)
        build_static._write_ai_prompts_json(out)

    runtime_cfg = _pages.default_runtime_config(
        runtime_mode="static",
        hf_repo=hf_repo,
        hf_file=hf_file,
        cdn_base=cdn_base,
        compat_wasm=compat_wasm,
        ctx_size=ctx_size,
    )

    rendered_pages: list[str] = []
    for template_name, out_name in _pages.STATIC_PAGE_SPECS:
        body = _pages.render_page(
            STATIC,
            template_name,
            stop_token="",
            direct_local=False,
            runtime_mode="static",
            runtime_config=runtime_cfg,
        )
        (out / out_name).write_bytes(body)
        rendered_pages.append(out_name)

    for route_dir, target in _pages.STATIC_REDIRECTS.items():
        rdir = out / route_dir
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "index.html").write_text(
            _redirect_html(target, f"SpaceLang {route_dir}"),
            encoding="utf-8",
        )

    # Prevent GitHub Pages Jekyll processing from ignoring `_`-prefixed files
    # such as `spacelang_pkg/spacelang/__init__.py`.
    (out / ".nojekyll").write_text("", encoding="utf-8")

    clean_cname = (cname or "").strip()
    if clean_cname:
        (out / "CNAME").write_text(clean_cname + "\n", encoding="utf-8")

    manifest = {
        "runtime": "static",
        "pages": rendered_pages,
        "redirects": sorted(_pages.STATIC_REDIRECTS),
        "cname": clean_cname or None,
        "wasm_vm": (out / "wasm" / "spacelang_vm.wasm").is_file(),
        "pyodide": (out / "pyodide" / "pyodide.js").is_file(),
        "ai_config": runtime_cfg["browserAi"],
    }
    (out / "pages-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out


def check_pages(output_dir: Path, *, require_wasm: bool = True, require_pyodide: bool = True) -> int:
    """Verify a built static GitHub Pages bundle for completeness and portability."""
    out = output_dir.resolve()
    errors: list[str] = []

    required_files = [
        out / ".nojekyll",
        out / "pages-manifest.json",
        out / "ai-prompts.json",
        out / "documentation.md",
        out / "spacelang_pkg" / "manifest.json",
        out / "spacelang_pkg" / "spacelang" / "__init__.py",
        *(out / out_name for _, out_name in _pages.STATIC_PAGE_SPECS),
        *(out / route / "index.html" for route in _pages.STATIC_REDIRECTS),
    ]
    if require_wasm:
        required_files.extend(
            [
                out / "wasm" / "spacelang_vm.mjs",
                out / "wasm" / "spacelang_vm.wasm",
            ]
        )
    if require_pyodide:
        required_files.extend(out / "pyodide" / name for name in build_static.PYODIDE_FILES)

    for path in required_files:
        if not path.is_file():
            errors.append(f"Missing required static file: {path.relative_to(out)}")
        elif path.name != ".nojekyll" and path.stat().st_size == 0:
            errors.append(f"Empty static file: {path.relative_to(out)}")

    if (out / "partials").exists():
        errors.append("Raw server partials/ directory must not be shipped in static pages bundle.")
    if any(out.rglob("package.json")):
        errors.append("Node ESM package.json marker must not be shipped in static pages bundle.")

    for _, out_name in _pages.STATIC_PAGE_SPECS:
        page_path = out / out_name
        if not page_path.is_file():
            continue
        text = page_path.read_text(encoding="utf-8")
        for marker in _UNRESOLVED_MARKERS:
            if marker in text:
                errors.append(f"{out_name}: unresolved template marker {marker!r}")
        if '<meta name="opt-sp-runtime" content="static">' not in text:
            errors.append(f"{out_name}: missing static runtime meta tag")
        if 'id="opt-sp-config"' not in text:
            errors.append(f"{out_name}: missing #opt-sp-config JSON script")
        bad_href = _FORBIDDEN_STATIC_HREF_RE.search(text)
        if bad_href:
            errors.append(f"{out_name}: non-portable root-relative link {bad_href.group(0)}")

    docs_path = out / "docs.html"
    if docs_path.is_file():
        docs_text = docs_path.read_text(encoding="utf-8")
        if '<h1 id="spacelang-project-documentation">' not in docs_text:
            errors.append("docs.html: documentation.md was not rendered into #doc-body")

    if errors:
        for err in errors:
            print(f"[build_pages] ERROR: {err}", file=sys.stderr)
        return 1

    total_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    file_count = sum(1 for p in out.rglob("*") if p.is_file())
    print(
        f"Static GitHub Pages bundle verified: {out} "
        f"({file_count} files, {total_bytes / (1024 * 1024):.1f} MiB)."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination directory for the static GitHub Pages bundle (default: dist/pages).",
    )
    parser.add_argument("--cname", default="", help="Optional custom domain to write to CNAME.")
    parser.add_argument("--ai-hf-repo", default=None, help="Override default Browser AI Hugging Face repo.")
    parser.add_argument("--ai-hf-file", default=None, help="Override default Browser AI GGUF filename.")
    parser.add_argument("--ai-cdn-base", default=None, help="Override pinned @wllama/wllama ESM CDN base URL.")
    parser.add_argument("--ai-compat-wasm", default=None, help="Override @wllama/wllama-compat Wasm URL.")
    parser.add_argument("--ai-ctx-size", type=int, default=None, help="Override default Browser AI n_ctx.")
    parser.add_argument(
        "--skip-pyodide-download",
        action="store_true",
        help="Reuse existing spacelang/opt_sp/static/pyodide assets instead of downloading.",
    )
    parser.add_argument(
        "--no-sync-static",
        action="store_true",
        help="Do not regenerate spacelang_pkg/documentation/ai-prompts before copying.",
    )
    parser.add_argument(
        "--allow-missing-wasm",
        action="store_true",
        help="Allow building/checking without wasm/spacelang_vm.wasm (for unit tests only).",
    )
    parser.add_argument(
        "--allow-missing-pyodide",
        action="store_true",
        help="Allow checking without pyodide/ assets (for lightweight tests only).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify an existing built bundle at --output without rebuilding.",
    )
    args = parser.parse_args(argv)

    if args.check:
        return check_pages(
            args.output,
            require_wasm=not args.allow_missing_wasm,
            require_pyodide=not args.allow_missing_pyodide,
        )

    build_pages(
        args.output,
        cname=args.cname or None,
        hf_repo=args.ai_hf_repo,
        hf_file=args.ai_hf_file,
        cdn_base=args.ai_cdn_base,
        compat_wasm=args.ai_compat_wasm,
        ctx_size=args.ai_ctx_size,
        require_wasm=not args.allow_missing_wasm,
        sync_static=not args.no_sync_static,
        skip_pyodide_download=args.skip_pyodide_download,
    )
    return check_pages(
        args.output,
        require_wasm=not args.allow_missing_wasm,
        require_pyodide=not args.allow_missing_pyodide,
    )


if __name__ == "__main__":
    raise SystemExit(main())
