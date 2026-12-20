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
