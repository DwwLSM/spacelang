"""Tests for the static GitHub Pages bundle, shared page renderer, and unified AI UI."""

from __future__ import annotations

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from threading import Thread
from urllib.request import urlopen

from spacelang.opt_sp import _pages, llm_proxy, server
from tools import build_pages, build_static


def test_ai_prompts_export_matches_llm_proxy_and_ir():
    payload = _pages.export_ai_prompts_payload()
    assert payload["version"] == 1
    assert payload["max_input_chars"] == llm_proxy.MAX_INPUT_CHARS
    assert payload["system_prompts"]["diff"] == llm_proxy.SYSTEM_PROMPT
    assert payload["system_prompts"]["decompile"] == llm_proxy.SYSTEM_PROMPT_DECOMPILE
    assert payload["system_prompts"]["behavioral"] == llm_proxy.SYSTEM_PROMPT_BEHAVIORAL
    assert payload["system_prompts"]["exact"] == llm_proxy.SYSTEM_PROMPT_EXACT
    assert set(payload["chat_system_prompts"]) == set(llm_proxy.CHAT_SYSTEM_PROMPTS)
    assert payload["core_reference"] == llm_proxy.generated_core_reference()
    assert len(payload["legends"]["binary_operators"]) == len(llm_proxy.BINARY_OPERATORS)
    assert len(payload["legends"]["builtins"]) == len(llm_proxy.BUILTIN_LEGEND)
    assert len(payload["legends"]["modules"]) == len(llm_proxy.MODULE_LEGEND)
    assert payload["default_model"]["hf_repo"] == "dawenwenL/spacelang-qwen3.5-4b-gguf"


def test_build_pages_creates_portable_subpath_safe_bundle_and_cname(tmp_path):
    out = tmp_path / "site"
    has_wasm = (build_static.STATIC / "wasm" / "spacelang_vm.wasm").is_file()
    has_pyodide = (build_static.STATIC / "pyodide" / "pyodide.js").is_file()

    build_pages.build_pages(
        out,
        cname="play.spacelang.dev",
        hf_repo="dawenwenL/spacelang-qwen3.5-4b-gguf",
        hf_file="run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
        require_wasm=has_wasm,
        sync_static=False,
        skip_pyodide_download=True,
    )
    assert build_pages.check_pages(
        out,
        require_wasm=has_wasm,
        require_pyodide=has_pyodide,
    ) == 0

    assert (out / ".nojekyll").is_file()
    assert (out / "CNAME").read_text(encoding="utf-8").strip() == "play.spacelang.dev"
    assert not (out / "partials").exists()
    assert not (out / "js" / "package.json").exists()

    # index.html on GitHub Pages is the Home landing page with relative navigation.
    index_html = (out / "index.html").read_text(encoding="utf-8")
    assert 'data-page="home"' in index_html
    assert '<meta name="opt-sp-runtime" content="static">' in index_html
    assert 'href="./studio.html"' in index_html
    assert 'href="./editor.html"' in index_html
    assert 'href="./docs.html"' in index_html
    assert 'id="ai-loader-button"' in index_html
    assert 'id="ai-loader-dialog"' in index_html
    assert 'id="llm-settings-button"' in index_html
    assert '>LLM settings</button>' in index_html
    assert 'id="llm-local-ai-provision"' in index_html
    assert '>Load AI</button>' in index_html

    # Config JSON preserves custom HF override cleanly.
    cfg_match = re.search(
        r'<script id="opt-sp-config" type="application/json">(.*?)</script>',
        index_html,
    )
    assert cfg_match is not None
    cfg = json.loads(cfg_match.group(1))
    assert cfg["mode"] == "static"
    assert cfg["recommendedAi"] == "browser"
    assert cfg["browserAi"]["engine"] == "wllama"
    assert cfg["browserAi"]["hfFile"] == "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"

    # Studio page has zero control token and relative back-link.
    studio_html = (out / "studio.html").read_text(encoding="utf-8")
    assert '<meta name="opt-sp-control-token" content="">' in studio_html
    assert 'href="./editor.html"' in studio_html
    assert 'id="ai-loader-button"' in studio_html
    assert 'id="ai-loader-dialog"' in studio_html

    # Redirect stubs exist for pretty routes (/studio -> ../studio.html).
    redirect_studio = (out / "studio" / "index.html").read_text(encoding="utf-8")
    assert "../studio.html" in redirect_studio


def test_static_pages_serve_cleanly_under_github_pages_subpath(tmp_path):
    """Serve the built bundle under `/spacelang/` from a dumb static server with zero `/api/*`."""
    subpath_root = tmp_path / "webroot"
    site_dir = subpath_root / "spacelang"
    has_wasm = (build_static.STATIC / "wasm" / "spacelang_vm.wasm").is_file()

    build_pages.build_pages(
        site_dir,
        require_wasm=has_wasm,
        sync_static=False,
        skip_pyodide_download=True,
    )

    class _QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

    handler = partial(_QuietHandler, directory=str(subpath_root))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}/spacelang"
        for rel in (
            "/",
            "/studio.html",
            "/editor.html",
            "/visualize.html",
            "/docs.html",
            "/tutorial.html",
            "/studio/",
            "/ai-prompts.json",
            "/documentation.md",
            "/spacelang_pkg/manifest.json",
            "/spacelang_pkg/spacelang/__init__.py",
            "/js/runtime-env.js",
            "/js/ai-provider.js",
            "/js/ai-prompts.js",
            "/js/browser-ai-engine.js",
            "/js/ai-loader-ui.js",
        ):
            with urlopen(f"{base}{rel}", timeout=5) as resp:
                assert resp.status == 200, rel
                data = resp.read()
                assert data, rel
        if has_wasm:
            with urlopen(f"{base}/wasm/spacelang_vm.wasm", timeout=5) as resp:
                assert resp.status == 200
                assert resp.read()[:4] == b"\x00asm"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_asgi_server_includes_unified_ai_loader_and_serves_ai_prompts():
    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        for path in ("/", "/studio", "/editor", "/docs", "/tutorial", "/visualize.html"):
            with urlopen(f"{url}{path}", timeout=5) as resp:
                assert resp.status == 200, path
                csp = resp.headers.get("Content-Security-Policy") or ""
                assert "default-src 'self'" in csp
                assert "https://cdn.jsdelivr.net" in csp
                assert "https://huggingface.co" in csp
                body = resp.read().decode("utf-8")
            assert '<meta name="opt-sp-runtime" content="server">' in body, path
            assert body.count('id="ai-loader-button"') == 1, path
            assert body.count('id="ai-loader-dialog"') == 1, path
            assert 'id="llm-settings-button"' in body and ">LLM settings</button>" in body, path
            assert 'id="llm-local-ai-provision"' in body and ">Load AI</button>" in body, path
            assert 'id="opt-sp-config"' in body, path

        with urlopen(f"{url}/ai-prompts.json", timeout=5) as resp:
            assert resp.status == 200
            prompts = json.loads(resp.read().decode("utf-8"))
        assert prompts["version"] == 1
        assert "PUSH_INT" in prompts["core_reference"]

        from urllib.error import HTTPError
        import pytest

        with pytest.raises(HTTPError) as pkg_exc:
            urlopen(f"{url}/js/package.json", timeout=5)
        assert pkg_exc.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_wave3b_build_pages_safe_output_guard_workflows_and_dist_wasm(tmp_path):
    import zipfile
    import pytest
    from tools import check_distribution

    # 1. build_pages refuses destructive output directories without touching repository files.
    for bad_out in (
        Path("."),
        build_pages.ROOT,
        build_pages.ROOT.parent,
        Path.home(),
        build_pages.STATIC,
        build_pages.STATIC / "js",
        build_pages.ROOT / "csrc",
        build_pages.ROOT / "CSRC",
        build_pages.ROOT / "tests",
        build_pages.ROOT / "Tests",
        build_pages.ROOT / ".git",
    ):
        with pytest.raises(ValueError, match="Refusing to overwrite"):
            build_pages.build_pages(bad_out, require_wasm=False, sync_static=False)
    assert (build_pages.ROOT / "pyproject.toml").is_file()
    assert (build_pages.STATIC / "js" / "app.js").is_file()
    assert (build_pages.ROOT / "csrc" / "vm.cpp").is_file()
    assert build_pages._validate_safe_output_dir(build_pages.DEFAULT_OUTPUT) == build_pages.DEFAULT_OUTPUT.resolve()

    # [FE2-06] Fail closed when git ls-files errors or times out inside the repo checkout.
    import subprocess
    from unittest import mock

    with mock.patch.object(build_pages.subprocess, "run", side_effect=subprocess.TimeoutExpired("git", 5.0)):
        with pytest.raises(ValueError, match="Refusing to overwrite tracked repository subdirectory"):
            build_pages._validate_safe_output_dir(build_pages.DEFAULT_OUTPUT)
    with mock.patch.object(
        build_pages.subprocess,
        "run",
        return_value=subprocess.CompletedProcess(["git"], 128, "", "fatal: not a git repo"),
    ):
        with pytest.raises(ValueError, match="Refusing to overwrite tracked repository subdirectory"):
            build_pages._validate_safe_output_dir(build_pages.DEFAULT_OUTPUT)

    # [W4-WEB-03] Unsafe --output fails fast BEFORE sync_static writes any files into static/.
    with (
        mock.patch.object(build_pages.build_static, "_copy_pyodide_distribution") as m_pyodide,
        mock.patch.object(build_pages.build_static, "_copy_spacelang_modules") as m_mods,
        mock.patch.object(build_pages.build_static, "_copy_documentation") as m_docs,
        mock.patch.object(build_pages.build_static, "_write_ai_prompts_json") as m_prompts,
    ):
        with pytest.raises(ValueError, match="Refusing to overwrite"):
            build_pages.build_pages(
                build_pages.ROOT / "csrc",
                require_wasm=False,
                sync_static=True,
                skip_pyodide_download=False,
            )
        m_pyodide.assert_not_called()
        m_mods.assert_not_called()
        m_docs.assert_not_called()
        m_prompts.assert_not_called()

    # 2. _pages.default_runtime_config rejects untrusted Wllama CDN origins.
    with pytest.raises(ValueError, match="Untrusted Wllama"):
        _pages.default_runtime_config(
            runtime_mode="static",
            cdn_base="https://evil.example/npm/@wllama/wllama@4.1.0/esm",
        )

    # 3. check_distribution --require-wasm fails closed if spacelang_vm.{mjs,wasm} are absent.
    from spacelang._version import __version__ as pkg_ver

    whl_no_wasm = tmp_path / f"spacelanguage-{pkg_ver}-py3-none-any.whl"
    with zipfile.ZipFile(whl_no_wasm, "w") as zf:
        zf.writestr(f"spacelanguage-{pkg_ver}.dist-info/METADATA", "Metadata-Version: 2.1\nName: spacelanguage\n")
        zf.writestr(f"spacelanguage-{pkg_ver}.dist-info/LICENSE", "MIT License\n")
        zf.writestr("spacelang/opt_sp/static/js/app.js", "// ok\n")
    errs_missing = check_distribution.check_archive(
        whl_no_wasm,
        required_static={"js/app.js"},
        expected_classifiers=[],
        require_wasm=True,
    )
    assert any("wasm/spacelang_vm.wasm" in e for e in errs_missing)
    assert any("wasm/spacelang_vm.mjs" in e for e in errs_missing)

    whl_with_wasm = tmp_path / f"spacelanguage-{pkg_ver}-cp313-cp313-manylinux_x86_64.whl"
    with zipfile.ZipFile(whl_with_wasm, "w") as zf:
        zf.writestr(f"spacelanguage-{pkg_ver}.dist-info/METADATA", "Metadata-Version: 2.1\nName: spacelanguage\n")
        zf.writestr(f"spacelanguage-{pkg_ver}.dist-info/LICENSE", "MIT License\n")
        zf.writestr("spacelang/opt_sp/static/js/app.js", "// ok\n")
        zf.writestr("spacelang/opt_sp/static/wasm/spacelang_vm.mjs", "export default {};\n")
        zf.writestr("spacelang/opt_sp/static/wasm/spacelang_vm.wasm", b"\x00asm\x01\x00\x00\x00")
    errs_ok = check_distribution.check_archive(
        whl_with_wasm,
        required_static={"js/app.js"},
        expected_classifiers=[],
        require_wasm=True,
    )
    assert errs_ok == []

    # 4. All GitHub Actions workflows enforce top-level contents:read and 40-char SHA-pinned actions.
    wf_dir = build_pages.ROOT / ".github" / "workflows"
    workflows = sorted(wf_dir.glob("*.yml"))
    assert len(workflows) >= 6
    uses_re = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)", re.MULTILINE)
    sha_pin_re = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    for wf_path in workflows:
        text = wf_path.read_text(encoding="utf-8")
        assert re.search(r"(?m)^permissions:\s*\n\s+contents:\s*read\b", text), wf_path.name
        refs = uses_re.findall(text)
        assert refs, f"{wf_path.name} has no action refs"
        for ref in refs:
            assert sha_pin_re.fullmatch(ref), f"{wf_path.name}: unpinned action {ref!r}"

    # deploy-pages.yml must scope pages:write + id-token:write to the deploy job only.
    pages_wf = (wf_dir / "deploy-pages.yml").read_text(encoding="utf-8")
    before_jobs, _, _ = pages_wf.partition("\njobs:")
    assert "pages: write" not in before_jobs
    assert "id-token: write" not in before_jobs
    _, _, deploy_section = pages_wf.partition("\n  deploy:")
    assert "pages: write" in deploy_section
    assert "id-token: write" in deploy_section

    # publish-testpypi.yml must build and verify the Wasm VM bundle like publish-pypi.yml.
    testpypi_wf = (wf_dir / "publish-testpypi.yml").read_text(encoding="utf-8")
    assert "tools/build_wasm.py" in testpypi_wf
    assert "wasm_smoke.mjs" in testpypi_wf
    assert "--require-wasm" in testpypi_wf
