import json
import os
import re
import socket
import subprocess
import sys
import time
import importlib.util
from importlib import import_module
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from spacelang.encoder import encode
from spacelang.pyfront import compile_py
from spacelang.opt_sp.server import _management_file
from spacelang.web_bridge import trace_program
from spacelang.opt_sp import markdown_doc
from spacelang.opt_sp import server

# The package exports the *function* `server`, which shadows the module of the
# same name, so helpers have to be reached through the import system.
server_module = import_module("spacelang.opt_sp.server")


@pytest.fixture(scope="module")
def opt_sp_url():
    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        yield url
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_trace_program_basic():
    result = trace_program("PUSH_INT 2\nPUSH_INT 3\nOP 1\nHALT", is_asm=True)
    assert result["ok"] is True
    assert len(result["trace"]) >= 3
    required = {"ip", "opcode", "operand_stack", "call_stack", "globals", "heap", "output"}
    assert all(required <= step.keys() for step in result["trace"])


def test_trace_program_error():
    result = trace_program("BOGUS", is_asm=True)
    assert result["ok"] is False
    assert result["error"]


def test_trace_jsonable():
    result = trace_program("PUSH_INT 2\nPUSH_INT 3\nOP 1\nHALT", is_asm=True)
    json.dumps(result)


def test_trace_captures_output_and_nested_heap():
    result = trace_program("answer = [[1, 2], [3, 4]]\nprint(answer)", is_asm=False)
    assert result["ok"] is True
    assert result["trace"][-1]["output"] == "[[1, 2], [3, 4]]\n"
    heap = result["trace"][-1]["heap"]
    assert any(node["type"] == "list" and node["refs"] for node in heap.values())


def test_trace_program_encoded_sp():
    source = encode(compile_py("print(2 + 3)"), include_names=True)
    result = trace_program(source, is_sp=True)
    assert result["ok"] is True
    assert result["trace"][-1]["output"] == "5\n"


def test_server_returns_url(opt_sp_url):
    with urlopen(f"{opt_sp_url}/index.html") as response:
        assert response.status == 200
        assert b"OPT_SP" in response.read()


def test_health_reports_state(opt_sp_url):
    with urlopen(f"{opt_sp_url}/__opt_sp/health") as response:
        assert response.status == 200
        report = json.loads(response.read())
    assert set(report["checks"]) == {
        "pyodide_js",
        "python_stdlib",
        "spacelang_pkg",
        "studio_page",
    }
    assert report["ok"] == all(report["checks"].values())
    # studio.html is tracked, so it must be found. The Pyodide bundle and the
    # packaged SpaceLang modules are build artifacts (see .gitignore) and are
    # absent on a clean checkout, so their presence is not asserted here.
    assert report["checks"]["studio_page"] is True


def test_health_marks_missing_asset(monkeypatch):
    missing_root = Path(__file__).resolve().parent / "__missing_opt_sp_static__"
    # `spacelang.opt_sp.server` is shadowed by the exported `server` function,
    # so resolve the module through sys.modules instead of attribute access.
    server_module = import_module("spacelang.opt_sp.server")
    monkeypatch.setattr(server_module, "static_dir", lambda: missing_root)
    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        with urlopen(f"{url}/__opt_sp/health") as response:
            report = json.loads(response.read())
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert report["ok"] is False
    assert report["checks"]["pyodide_js"] is False
    assert "build_static" in (report["hint"] or "")


def test_studio_route_serves_page(opt_sp_url):
    with urlopen(f"{opt_sp_url}/studio") as response:
        assert response.status == 200
        page = response.read().decode("utf-8")
    assert "studio-layout" in page
    assert 'id="sp-editor"' in page
    assert "__OPT_SP_CONTROL_TOKEN__" not in page
    # "Back to editor" asks which representation to carry, instead of guessing.
    assert 'id="carry-dialog"' in page
    for pane in ("py", "spasm", "sp"):
        assert f'data-pane="{pane}"' in page, pane
    # The menu item belongs to the editor page only; it ships hidden, and the
    # stylesheet reset makes `hidden` beat `display: flex` on the menu items.
    assert 'id="new-file-button"' in page
    assert not [
        line
        for line in page.splitlines()
        if 'id="new-file-button"' in line and "hidden" not in line
    ]


def test_every_page_shares_the_settings_menu(opt_sp_url):
    for path in ("/", "/editor", "/visualize.html", "/studio", "/docs", "/tutorial"):
        with urlopen(f"{opt_sp_url}{path}") as response:
            page = response.read().decode("utf-8")
        # Home and the LLM settings dialog are global; the dialog is a
        # partial, so it must be included exactly once per page.
        assert 'id="home-menu-link"' in page, path
        assert 'id="llm-settings-button"' in page, path
        assert page.count('id="llm-settings"') == 1, path
        assert page.count('id="llm-base-url"') == 1, path


def test_pages_have_no_unresolved_includes(opt_sp_url):
    for path in ("/", "/editor", "/visualize.html", "/studio", "/docs", "/tutorial"):
        with urlopen(f"{opt_sp_url}{path}") as response:
            page = response.read().decode("utf-8")
        assert "<!-- #include" not in page, path
        assert "{{back_link}}" not in page, path
        assert "{{page_title}}" not in page, path


def test_home_page_links_the_workspace(opt_sp_url):
    with urlopen(f"{opt_sp_url}/") as response:
        page = response.read().decode("utf-8")
    for target in ("/editor", "/studio", "/visualizer", "/docs", "/tutorial"):
        assert f'href="{target}"' in page, target
    assert "github.com/DwwLSM/spacelang" in page


def test_assistant_ships_with_every_page(opt_sp_url):
    for path in ("/", "/editor", "/visualize.html", "/studio", "/docs", "/tutorial"):
        with urlopen(f"{opt_sp_url}{path}") as response:
            page = response.read().decode("utf-8")
        assert page.count('id="chat-panel"') == 1, path
        assert 'id="chat-input"' in page, path
        assert 'data-role="log"' in page, path
        # The header toggle is shared, so every page can fold the drawer.
        assert 'id="chat-toggle"' in page, path


def test_home_page_offers_scene_styles(opt_sp_url):
    with urlopen(f"{opt_sp_url}/") as response:
        page = response.read().decode("utf-8")
    # The static tree remains the no-script fallback; the switcher only works
    # once home.js has started the scene, which draws behind the three columns.
    assert 'id="home-art"' in page
    assert 'id="home-scene"' in page
    assert 'id="scene-styles"' in page
    assert 'data-style="christmas-tree"' in page
    assert 'data-style="token-rain"' in page


def test_scene_modules_are_served(opt_sp_url):
    for path in (
        "/js/ascii-scene.js",
        "/js/scene-christmas-tree.js",
        "/js/scene-token-rain.js",
        "/js/home.js",
    ):
        with urlopen(f"{opt_sp_url}{path}") as response:
            assert response.status == 200, path
            assert response.headers.get("Cache-Control") == "no-cache", path
            assert response.read(), path


def test_editor_offers_a_new_file_dialog(opt_sp_url):
    with urlopen(f"{opt_sp_url}/editor") as response:
        page = response.read().decode("utf-8")
    assert 'id="new-file-dialog"' in page
    for mode in ("python", "asm", "sp"):
        assert f'data-mode="{mode}"' in page, mode
    assert 'id="new-file-open"' in page


def test_editor_offers_and_serves_encoded_fibonacci_example():
    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        with urlopen(f"{url}/editor") as response:
            page = response.read().decode("utf-8")
        with urlopen(f"{url}/examples/fibonacci.sp") as response:
            source = response.read().decode("utf-8")
    finally:
        httpd.shutdown()
        httpd.server_close()

    assert '<option value="fibonacci">Encoded: Fibonacci</option>' in page
    result = trace_program(source, is_sp=True)
    assert result["ok"] is True
    output = result["trace"][-1]["output"]
    assert [line for line in output.splitlines() if line.isdigit()] == [
        "0", "1", "1", "2", "3", "5",
    ]


def test_legacy_index_alias_serves_the_editor(opt_sp_url):
    with urlopen(f"{opt_sp_url}/index.html") as response:
        page = response.read().decode("utf-8")
    assert 'id="code-editor"' in page


def test_back_link_only_on_secondary_pages(opt_sp_url):
    for path in ("/", "/editor"):
        with urlopen(f"{opt_sp_url}{path}") as response:
            assert "back-link" not in response.read().decode("utf-8"), path
    for path in ("/visualize.html", "/studio", "/docs", "/tutorial"):
        with urlopen(f"{opt_sp_url}{path}") as response:
            assert "back-link" in response.read().decode("utf-8"), path


def test_docs_page_renders_the_documentation(opt_sp_url):
    with urlopen(f"{opt_sp_url}/docs") as response:
        assert response.status == 200
        page = response.read().decode("utf-8")
    assert "{{doc_body}}" not in page
    assert "{{doc_toc}}" not in page
    assert '<h1 id="spacelang-project-documentation">' in page
    assert '<h2 id="project-at-a-glance">' in page
    assert '<a class="toc-h2" href="#project-at-a-glance">Project at a glance</a>' in page
    assert "<table>" in page
    assert '<code class="language-bash">' in page


def test_docs_page_reports_a_missing_document(monkeypatch):
    monkeypatch.setattr(server_module, "_document_path", lambda: None)
    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        with urlopen(f"{url}/docs") as response:
            assert response.status == 200
            page = response.read().decode("utf-8")
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert "Documentation is unavailable" in page
    assert "build_static" in page


def test_markdown_escapes_raw_html():
    body, toc = markdown_doc.render_document("## Title\n\n<script>alert(1)</script>\n")
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in body
    assert "<script>" not in body
    assert toc == [markdown_doc.TocEntry(2, "Title", "title")]


def test_markdown_tables_keep_escaped_pipes_in_one_cell():
    body, _ = markdown_doc.render_document(
        "| left | right |\n| :--- | ---: |\n| `a\\|b` | **c** |\n"
    )
    assert "<th>left</th>" in body
    assert '<th style="text-align:right">right</th>' in body
    assert "<td><code>a|b</code></td>" in body
    assert '<td style="text-align:right"><strong>c</strong></td>' in body


def test_markdown_nests_lists_by_indentation():
    body, _ = markdown_doc.render_document("- one\n  - two\n- three\n")
    assert "<li>one<ul><li>two</li></ul></li>" in body
    assert body.count("<ul>") == 2


def test_markdown_heading_anchors_are_unique():
    _, toc = markdown_doc.render_document("## Same\n\n## Same\n\n### Same\n")
    assert [entry.anchor for entry in toc] == ["same", "same-1", "same-2"]


def test_documentation_internal_anchors_resolve():
    path = server_module._document_path()
    if path is None:
        pytest.skip("documentation.md is not installed next to this package")
    body, toc = markdown_doc.render_document(path.read_text(encoding="utf-8"))
    anchors = set(re.findall(r'id="([^"]+)"', body))
    targets = set(re.findall(r'href="#([^"]+)"', body))
    assert targets <= anchors
    assert len(toc) >= 20
    # The document has its own "Contents" section; the sidebar replaces it, so
    # it must not be listed twice.
    assert all(entry.anchor != "contents" for entry in toc)


STATIC_ROOT = Path(__file__).resolve().parents[1] / "spacelang" / "opt_sp" / "static"
BUILT_ASSETS = (
    STATIC_ROOT / "pyodide" / "pyodide.js",
    STATIC_ROOT / "spacelang_pkg" / "manifest.json",
)


@pytest.mark.skipif(
    not all(path.is_file() for path in BUILT_ASSETS),
    reason="OPT_SP static assets are produced by tools/build_static.py",
)
def test_static_check_passes():
    tools = Path(__file__).resolve().parents[1] / "tools"
    spec = importlib.util.spec_from_file_location(
        "_opt_sp_build_static", tools / "build_static.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module._check() == 0


def test_static_scripts_must_revalidate(opt_sp_url):
    # ES module imports carry no version query, so js/ and css/ must not be
    # served from cache without checking; otherwise a version bump on the page
    # leaves the browser running an older module.
    for path in ("/js/app.js", "/js/sync-engine.js", "/css/opt-sp.css"):
        with urlopen(f"{opt_sp_url}{path}") as response:
            assert response.headers.get("Cache-Control") == "no-cache", path


def test_server_assets_use_paths_relative_to_app(opt_sp_url):
    with urlopen(f"{opt_sp_url}/editor") as response:
        page = response.read().decode("utf-8")
    assert re.search(r'href="css/opt-sp\.css\?v=\d+"', page), page
    assert re.search(r'src="js/app\.js\?v=\d+"', page), page
    assert 'for="open-project-file-browser">File</label>' in page
    assert 'id="open-project-file-browser"' in page
    assert 'id="project-file-browser"' in page
    assert 'id="close-project-file-browser"' in page
    with urlopen(f"{opt_sp_url}/js/app.js") as response:
        app = response.read().decode("utf-8")
    assert 'fetch("api/files")' in app
    assert 'fetch("__opt_sp/stop"' in app
    assert 'openProjectFileBrowserButton.addEventListener("click"' in app
    assert 'closeProjectFileBrowserButton.addEventListener("click"' in app
    assert 'function updateFileButtonLabel()' in app
    assert 'function updateFileActions()' in app
    assert 'fetch("api/file/new"' in app

    with urlopen(f"{opt_sp_url}/js/spacelang-kernel.js") as response:
        kernel = response.read().decode("utf-8")
    assert 'fetch("api/compile-py"' in kernel
    assert 'new URL("./wasm-worker.js", import.meta.url)' in kernel
    assert 'new URL("./pyodide-worker.js", import.meta.url)' in kernel

    with urlopen(f"{opt_sp_url}/js/pyodide-worker.js") as response:
        py_worker = response.read().decode("utf-8")
    assert 'new URL("../spacelang_pkg/manifest.json", import.meta.url)' in py_worker

    with urlopen(f"{opt_sp_url}/js/wasm-worker.js") as response:
        wasm_worker_src = response.read().decode("utf-8")
    assert 'new URL("../wasm/spacelang_vm.mjs", import.meta.url)' in wasm_worker_src


def test_server_does_not_require_reverse_dns(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getfqdn",
        lambda host: pytest.fail("OPT_SP server binding must not perform reverse DNS"),
    )
    httpd, _ = server(open_browser=False, blocking=False, port=0)
    httpd.shutdown()
    httpd.server_close()


def test_server_page_can_stop_server_with_control_token():
    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        with urlopen(f"{url}/editor") as response:
            page = response.read()
        token = page.split(
            b'<meta name="opt-sp-control-token" content="', 1
        )[1].split(b'"', 1)[0].decode("ascii")
        assert len(token) >= 32
        with urlopen(f"{url}/visualize.html") as response:
            assert token.encode("ascii") in response.read()

        unauthorized = Request(
            f"{url}/__opt_sp/stop",
            data=b"",
            headers={"Authorization": "Bearer invalid"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(unauthorized)
        assert error.value.code == 403

        stop = Request(
            f"{url}/__opt_sp/stop",
            data=b"",
            headers={"Authorization": f"Bearer {token}"},
            method="POST",
        )
        with urlopen(stop) as response:
            assert response.status == 202
        for _ in range(50):
            try:
                urlopen(url, timeout=0.1)
            except OSError:
                break
            time.sleep(0.1)
        else:
            pytest.fail("OPT_SP server did not stop.")
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.slow
def test_server_background_cli_start_and_stop():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [
        sys.executable,
        "-c",
        "from spacelang.opt_sp.server import _cli; _cli()",
    ]
    state_file = _management_file(port)
    environment = os.environ.copy()
    environment["http_proxy"] = "http://127.0.0.1:1"
    environment.pop("no_proxy", None)
    environment.pop("NO_PROXY", None)
    start = subprocess.run(
        command + ["--port", str(port), "--background", "--no-browser"],
        capture_output=True,
        text=True,
        timeout=20,
        env=environment,
    )
    try:
        assert start.returncode == 0, start.stderr
        assert f"http://127.0.0.1:{port}" in start.stdout
        stop = subprocess.run(
            command + ["--port", str(port), "--stop"],
            capture_output=True,
            text=True,
            timeout=10,
            env=environment,
        )
        assert stop.returncode == 0, stop.stderr
        assert f"stopped on port {port}" in stop.stdout

        for _ in range(50):
            if not state_file.exists():
                break
            time.sleep(0.1)
        assert not state_file.exists()
    finally:
        subprocess.run(
            command + ["--port", str(port), "--stop"],
            capture_output=True,
            text=True,
            timeout=10,
            env=environment,
        )
        state_file.unlink(missing_ok=True)
        state_file.with_suffix(".log").unlink(missing_ok=True)
        state_file.with_suffix(".ready").unlink(missing_ok=True)


def test_server_lists_and_reads_project_files(tmp_path, monkeypatch):
    (tmp_path / "zeta.spasm").write_text("HALT", encoding="utf-8")
    (tmp_path / "alpha.py").write_text("print(1)", encoding="utf-8")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "demo.sp").write_text("encoded", encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.py").write_text("secret", encoding="utf-8")
    (tmp_path / ".secret.py").write_text("secret", encoding="utf-8")
    (tmp_path / "notes.md").write_text("not a supported source", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        with urlopen(f"{url}/api/files") as response:
            listing = json.load(response)
        assert [item["path"] for item in listing["files"]] == [
            "alpha.py",
            "nested/demo.sp",
            "zeta.spasm",
        ]
        assert [item["mode"] for item in listing["files"]] == [
            "python",
            "sp",
            "asm",
        ]

        with urlopen(f"{url}/api/file?path=nested%2Fdemo.sp") as response:
            source = json.load(response)
        assert source == {
            "path": "nested/demo.sp",
            "mode": "sp",
            "code": "encoded",
        }

        with pytest.raises(HTTPError) as error:
            urlopen(f"{url}/api/file?path=..%2Foutside.py")
        assert error.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_creates_new_project_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    httpd, url = server(open_browser=False, blocking=False, port=0)

    def create(payload):
        request = Request(
            f"{url}/api/file/new",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        return urlopen(request)

    try:
        with create({"path": "hello.py", "code": "print('hi')\n"}) as response:
            assert response.status == 201
            result = json.load(response)
        assert result == {
            "path": "hello.py",
            "mode": "python",
            "message": "Project file created.",
        }
        assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"

        # Creating never replaces: the same name is a conflict, and the original
        # contents survive.
        with pytest.raises(HTTPError) as error:
            create({"path": "hello.py", "code": "print('replaced')\n"})
        assert error.value.code == 409
        assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"
    finally:
        httpd.shutdown()
        httpd.server_close()

    httpd, url = server(
        open_browser=False,
        blocking=False,
        port=0,
        allow_project_files=False,
    )
    try:
        request = Request(
            f"{url}/api/file/new",
            data=json.dumps({"path": "hello.py", "code": "x"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_server_rejects_unsafe_new_file_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        cases = (
            ({"path": "notes.txt", "code": "x"}, 415),
            ({"path": "../outside.py", "code": "x"}, 400),
            ({"path": "missing-dir/a.py", "code": "x"}, 404),
        )
        for payload, expected in cases:
            request = Request(
                f"{url}/api/file/new",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as error:
                urlopen(request)
            assert error.value.code == expected, payload
    finally:
        httpd.shutdown()
        httpd.server_close()
    assert not (tmp_path / "notes.txt").exists()


def test_server_overwrites_project_file_atomically(tmp_path, monkeypatch):
    source = tmp_path / "program.py"
    source.write_text("print(1)\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        request = Request(
            f"{url}/api/file",
            data=json.dumps({
                "path": "program.py",
                "code": "print('updated')\n",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            result = json.load(response)
        assert result == {
            "path": "program.py",
            "message": "Project file overwritten.",
        }
        assert source.read_text(encoding="utf-8") == "print('updated')\n"

        invalid_path = Request(
            f"{url}/api/file",
            data=json.dumps({"path": "../outside.py", "code": "changed"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(invalid_path)
        assert error.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()

    httpd, url = server(
        open_browser=False,
        blocking=False,
        port=0,
        allow_project_files=False,
    )
    try:
        request = Request(
            f"{url}/api/file",
            data=json.dumps({"path": "program.py", "code": "changed"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as error:
            urlopen(request)
        assert error.value.code == 403
        assert source.read_text(encoding="utf-8") == "print('updated')\n"
    finally:
        httpd.shutdown()
        httpd.server_close()

    httpd, url = server(
        open_browser=False,
        blocking=False,
        port=0,
        allow_project_files=False,
    )
    try:
        with pytest.raises(HTTPError) as error:
            urlopen(f"{url}/api/files")
        assert error.value.code == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_batch1_project_file_endpoints_block_hidden_and_ignored_dirs(tmp_path, monkeypatch):
    (tmp_path / ".hidden").mkdir()
    (tmp_path / ".hidden" / "secret.py").write_text("secret = 1\n", encoding="utf-8")
    (tmp_path / ".dot.py").write_text("secret = 2\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "sitecustomize.py").write_text("pass\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        # Security headers present on HTML pages.
        with urlopen(f"{url}/editor") as resp:
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert resp.headers.get("X-Frame-Options") == "DENY"
            assert "default-src 'self'" in (resp.headers.get("Content-Security-Policy") or "")

        # Reading hidden/ignored files is blocked with 403.
        for bad_path in (".hidden/secret.py", ".dot.py", ".venv/sitecustomize.py"):
            with pytest.raises(HTTPError) as err:
                urlopen(f"{url}/api/file?path={bad_path}")
            assert err.value.code == 403, bad_path

        # Overwriting or creating inside ignored/hidden dirs is blocked with 403.
        for endpoint, payload in (
            ("/api/file", {"path": ".hidden/secret.py", "code": "x = 1"}),
            ("/api/file/new", {"path": ".venv/pwn.py", "code": "x = 1"}),
        ):
            req = Request(
                f"{url}{endpoint}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as err:
                urlopen(req)
            assert err.value.code == 403, (endpoint, payload)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_batch1_publish_workflow_downloads_sdist_and_wheels():
    wf = Path(".github/workflows/publish-pypi.yml").read_text(encoding="utf-8")
    assert "name: source-distribution" in wf
    assert 'pattern: "wheels-*"' in wf
    assert "missing sdist" in wf


def test_batch4_markdown_no_double_escape_and_no_em_in_href():
    body, _ = markdown_doc.render_document(
        "[query](https://example.com/?a=1&b=2) "
        "[glob](https://example.com/*foo*/**bar**) "
        "[**bold** *em*](https://example.com/p?x=1&y=2) "
        "[proto](//evil.example/p)"
    )
    assert 'href="https://example.com/?a=1&amp;b=2"' in body
    assert "&amp;amp;" not in body
    assert 'href="https://example.com/*foo*/**bar**">glob</a>' in body
    assert '<a href="https://example.com/p?x=1&amp;y=2"><strong>bold</strong> <em>em</em></a>' in body
    assert 'href="//evil.example' not in body


def test_batch4_ci_and_pyproject_packaging_config():
    import importlib.metadata
    import re
    import spacelang
    import spacelang._version
    import spacelang.opt_sp
    from spacelang.opt_sp import local_llm_provisioner

    wf = Path(".github/workflows/publish-testpypi.yml").read_text(encoding="utf-8")
    assert "cibuildwheel" in wf
    assert "--sdist" in wf
    assert "manylinux" in wf
    assert "TEST_PYPI_API_TOKEN" in wf
    assert "tools/build_wasm.py" in wf
    assert "--require-wasm" in wf

    pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in pyproject
    assert not re.search(r'(?m)^version\s*=', pyproject)
    assert "[tool.scikit-build.metadata.version]" in pyproject
    assert 'provider = "scikit_build_core.metadata.regex"' in pyproject
    assert 'input = "spacelang/_version.py"' in pyproject
    assert "sdist.exclude = [" in pyproject
    for pattern in ('"build/**"', '"spacelang/*.pyd"', '"native/*.exe"'):
        assert pattern in pyproject
    assert '"remotion/**"' not in pyproject
    assert '"scene.py"' not in pyproject

    tools = Path(__file__).resolve().parents[1] / "tools"
    spec = importlib.util.spec_from_file_location("_opt_sp_build_static_ver", tools / "build_static.py")
    assert spec is not None and spec.loader is not None
    build_static = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build_static)

    canonical = spacelang._version.__version__
    assert isinstance(canonical, str) and canonical
    assert importlib.metadata.version("spacelanguage") == canonical
    assert spacelang.__version__ == canonical
    assert spacelang.opt_sp.__version__ == canonical
    assert local_llm_provisioner._USER_AGENT == f"SpaceLang-OPT-SP/{canonical}"
    assert build_static._project_version() == canonical


def test_batch4_build_static_sha256_pruning_and_stale_detection(tmp_path, monkeypatch):
    import shutil

    tools = Path(__file__).resolve().parents[1] / "tools"
    spec = importlib.util.spec_from_file_location("_opt_sp_build_static_b4", tools / "build_static.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Build a synthetic copy of STATIC inside tmp_path so we never mutate the checkout.
    fake_static = tmp_path / "static"
    shutil.copytree(
        STATIC_ROOT,
        fake_static,
        ignore=shutil.ignore_patterns("pyodide", "spacelang_pkg", "documentation.md", "ai-prompts.json"),
    )
    pyodide_dir = fake_static / "pyodide"
    pyodide_dir.mkdir(parents=True)
    fake_hashes: dict[str, str] = {}
    for name in mod.PYODIDE_FILES:
        payload = f"stub-{name}".encode("utf-8")
        (pyodide_dir / name).write_bytes(payload)
        fake_hashes[name] = mod._sha256_bytes(payload)

    # Plant a stale excluded file and an unreferenced leftover file before rebuild.
    stale_dir = fake_static / "spacelang_pkg" / "spacelang"
    stale_dir.mkdir(parents=True)
    (stale_dir / "llm_client.py").write_text("# stale", encoding="utf-8")
    (stale_dir / "orphan_old.py").write_text("# orphan", encoding="utf-8")

    monkeypatch.setattr(mod, "STATIC", fake_static)
    monkeypatch.setattr(mod, "PYODIDE_SHA256", fake_hashes)

    mod._copy_spacelang_modules()
    mod._copy_documentation()
    mod._write_ai_prompts_json()
    assert mod._check() == 0

    for excluded in mod.PYODIDE_EXCLUDED_MODULES:
        assert not (stale_dir / excluded).exists(), excluded
    assert not (stale_dir / "orphan_old.py").exists()

    manifest = json.loads((fake_static / "spacelang_pkg" / "manifest.json").read_text(encoding="utf-8"))
    assert all(len(entry.get("sha256", "")) == 64 for entry in manifest)

    # Unreferenced stray file causes _check() to fail.
    (stale_dir / "stray.py").write_text("# stray", encoding="utf-8")
    assert mod._check() == 1
    (stale_dir / "stray.py").unlink()
    assert mod._check() == 0

    # Tampering with a bundled module causes _check() SHA-256 check to fail.
    ir_copy = stale_dir / "ir.py"
    original = ir_copy.read_bytes()
    ir_copy.write_bytes(original + b"\n# tampered\n")
    assert mod._check() == 1
    ir_copy.write_bytes(original)
    assert mod._check() == 0

    # Tampering with ai-prompts.json causes _check() staleness check to fail.
    prompts_copy = fake_static / "ai-prompts.json"
    orig_prompts = prompts_copy.read_bytes()
    prompts_copy.write_bytes(b"{}\n")
    assert mod._check() == 1
    prompts_copy.write_bytes(orig_prompts)
    assert mod._check() == 0

    # Tampering with a Pyodide asset causes _check() SHA-256 check to fail.
    (pyodide_dir / "pyodide.js").write_bytes(b"corrupted")
    assert mod._check() == 1


def test_batch4_opt_sp_html_and_js_bug_fixes():
    import shutil

    settings_menu = (STATIC_ROOT / "partials" / "settings-menu.html").read_text(encoding="utf-8")
    assert 'id="opt-sp-link"' in settings_menu
    assert re.search(r'id="opt-sp-link"[^>]*href="/editor"', settings_menu)

    editor_html = (STATIC_ROOT / "editor.html").read_text(encoding="utf-8")
    assert "CALL_BUILTIN 0 1" in editor_html
    assert "CALL 0 1" not in editor_html
    textarea_match = re.search(r'<textarea id="code-editor"[^>]*>(.*?)</textarea>', editor_html, re.S)
    assert textarea_match is not None
    traced = trace_program(textarea_match.group(1), is_asm=True)
    assert traced["ok"] is True
    assert traced["trace"][-1]["output"] == "5\n"

    visualizer_js = (STATIC_ROOT / "js" / "visualizer.js").read_text(encoding="utf-8")
    assert "this.liveEditor.value = source;" not in visualizer_js

    app_js = (STATIC_ROOT / "js" / "app.js").read_text(encoding="utf-8")
    assert "runButton.disabled = false;" in app_js

    kernel_js = (STATIC_ROOT / "js" / "spacelang-kernel.js").read_text(encoding="utf-8")
    assert "initPromise = null;" in kernel_js
    wasm_worker_js = (STATIC_ROOT / "js" / "wasm-worker.js").read_text(encoding="utf-8")
    assert "modulePromise = null;" in wasm_worker_js
    py_worker_js = (STATIC_ROOT / "js" / "pyodide-worker.js").read_text(encoding="utf-8")
    assert "pyPromise = null;" in py_worker_js

    editor_js = (STATIC_ROOT / "js" / "editor.js").read_text(encoding="utf-8")
    assert "destination === null" in editor_js

    chat_js = (STATIC_ROOT / "js" / "chat-panel.js").read_text(encoding="utf-8")
    assert "runGen !== generation" in chat_js

    llm_settings_js = (STATIC_ROOT / "js" / "llm-settings.js").read_text(encoding="utf-8")
    assert "sessionStorage" in llm_settings_js

    node = shutil.which("node")
    if node:
        script = (
            "const makeStore = () => { const m = new Map(); return {"
            " getItem: (k) => (m.has(k) ? m.get(k) : null),"
            " setItem: (k, v) => m.set(k, String(v)),"
            " removeItem: (k) => m.delete(k),"
            " _map: m }; };"
            "globalThis.localStorage = makeStore();"
            "globalThis.sessionStorage = makeStore();"
            f"const mod = await import({(STATIC_ROOT / 'js' / 'llm-settings.js').as_uri()!r});"
            "mod.saveLLMSettings({ base_url: 'http://localhost:11434/v1', model: 'm', key: 'sk-secret', mode: 'manual', verify_mode: 'behavioral', max_repairs: 1, disable_thinking: true });"
            "const rawLocal = localStorage.getItem('opt-sp-llm');"
            "if (rawLocal.includes('sk-secret')) throw new Error('key leaked to localStorage');"
            "if (sessionStorage.getItem('opt-sp-llm-key') !== 'sk-secret') throw new Error('key missing from sessionStorage');"
            "if (mod.loadLLMSettings().key !== 'sk-secret') throw new Error('key not loaded');"
            "mod.clearLLMSettings();"
            "if (sessionStorage.getItem('opt-sp-llm-key') !== null) throw new Error('key not cleared');"
            # Legacy migration from localStorage -> sessionStorage with scrub:
            "localStorage.setItem('opt-sp-llm', JSON.stringify({ model: 'm', key: 'sk-legacy' }));"
            "const migrated = mod.loadLLMSettings();"
            "if (migrated.key !== 'sk-legacy') throw new Error('legacy key not migrated');"
            "if (localStorage.getItem('opt-sp-llm').includes('sk-legacy')) throw new Error('legacy key not scrubbed');"
            "if (sessionStorage.getItem('opt-sp-llm-key') !== 'sk-legacy') throw new Error('legacy key missing in sessionStorage');"
        )
        res = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr


def test_check_distribution_verifies_license_and_classifiers(tmp_path: Path):
    import io
    import tarfile
    import zipfile

    tools = Path(__file__).resolve().parents[1] / "tools"
    spec = importlib.util.spec_from_file_location(
        "_check_distribution", tools / "check_distribution.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    classifiers = mod._expected_classifiers()
    assert "License :: OSI Approved :: MIT License" in classifiers
    assert len(classifiers) >= 15
    license_bytes = (Path(__file__).resolve().parents[1] / "LICENSE").read_bytes()
    meta_text = (
        "Metadata-Version: 2.3\nName: spacelanguage\nVersion: 0.2.5\n"
        + "".join(f"Classifier: {c}\n" for c in classifiers)
    )

    # 1. Valid wheel passes; wheel missing LICENSE or a classifier fails.
    good_whl = tmp_path / "spacelanguage-0.2.5-py3-none-any.whl"
    with zipfile.ZipFile(good_whl, "w") as zf:
        zf.writestr("spacelang/opt_sp/static/dummy.txt", b"ok")
        zf.writestr("spacelanguage-0.2.5.dist-info/METADATA", meta_text.encode("utf-8"))
        zf.writestr("spacelanguage-0.2.5.dist-info/licenses/LICENSE", license_bytes)
    assert mod.check_archive(good_whl, required_static={"dummy.txt"}, expected_classifiers=classifiers) == []

    bad_whl = tmp_path / "bad-0.2.5-py3-none-any.whl"
    with zipfile.ZipFile(bad_whl, "w") as zf:
        zf.writestr("spacelang/opt_sp/static/dummy.txt", b"ok")
        zf.writestr("spacelanguage-0.2.5.dist-info/METADATA", b"Metadata-Version: 2.3\nName: spacelanguage\n")
    errs = mod.check_archive(bad_whl, required_static={"dummy.txt"}, expected_classifiers=classifiers)
    assert any("MIT LICENSE" in e for e in errs)
    assert any("missing Classifier:" in e for e in errs)

    # 2. Valid sdist passes; sdist bundling excluded tests/cpp/ fails.
    good_sdist = tmp_path / "spacelanguage-0.2.5.tar.gz"
    with tarfile.open(good_sdist, "w:gz") as tf:
        for arcname, payload in (
            ("spacelanguage-0.2.5/PKG-INFO", meta_text.encode("utf-8")),
            ("spacelanguage-0.2.5/LICENSE", license_bytes),
            ("spacelanguage-0.2.5/spacelang/opt_sp/static/dummy.txt", b"ok"),
        ):
            info = tarfile.TarInfo(arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    assert mod.check_archive(good_sdist, required_static={"dummy.txt"}, expected_classifiers=classifiers) == []

    bad_sdist = tmp_path / "bad-0.2.5.tar.gz"
    with tarfile.open(bad_sdist, "w:gz") as tf:
        for arcname, payload in (
            ("spacelanguage-0.2.5/PKG-INFO", meta_text.encode("utf-8")),
            ("spacelanguage-0.2.5/LICENSE", license_bytes),
            ("spacelanguage-0.2.5/spacelang/opt_sp/static/dummy.txt", b"ok"),
            ("spacelanguage-0.2.5/tests/cpp/test_exec_ir.cpp", b"// excluded"),
        ):
            info = tarfile.TarInfo(arcname)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    sdist_errs = mod.check_archive(bad_sdist, required_static={"dummy.txt"}, expected_classifiers=classifiers)
    assert any("tests/cpp/" in e for e in sdist_errs)


def test_pr1c_static_hardening_head_partials_csp_markdown_and_web_bridge(tmp_path, monkeypatch):
    import http.client
    from spacelang.web_bridge import annotate, convert, trace_program, verify_py

    # 1. markdown_doc rejects backslash protocol-relative URLs (/\evil.com, \\evil.com).
    body, _ = markdown_doc.render_document("[a](/\\evil.example/p) [b](\\\\evil.example/p)")
    assert "href=" not in body

    # 2. web_bridge errors are concise and never leak Python tracebacks or local file paths.
    for report in (
        trace_program("def (bad", is_asm=False),
        convert("def (bad", "py"),
        annotate("INVALID_OPCODE 999"),
        verify_py("def (bad", "HALT"),
    ):
        assert report["ok"] is False
        err_text = report.get("error") or ""
        detail_text = report.get("detail") or ""
        combined = f"{err_text}\n{detail_text}"
        assert "Traceback (most recent call last)" not in combined
        assert 'File "' not in combined

    # 3. Server static hardening: HEAD Host/Origin checks, /partials/ 404, directory listing 403, direct .html CSP.
    httpd, url = server(open_browser=False, blocking=False, port=0)
    port = httpd.server_address[1]
    try:
        def _req(method: str, path: str, headers: dict[str, str] | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.putrequest(method, path, skip_host=True)
                hdrs = {"Host": f"127.0.0.1:{port}", **(headers or {})}
                for k, v in hdrs.items():
                    conn.putheader(k, v)
                conn.endheaders()
                resp = conn.getresponse()
                data = resp.read()
                return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
            finally:
                conn.close()

        # do_HEAD enforces Host header and blocks /partials/.
        assert _req("HEAD", "/editor", {"Host": "evil.example"})[0] == 403
        assert _req("HEAD", "/partials/app-header.html")[0] == 404
        st_head, hdrs_head, data_head = _req("HEAD", "/editor")
        assert st_head == 200 and data_head == b""
        assert "default-src 'self'" in (hdrs_head.get("content-security-policy") or "")

        # Direct GET /partials/* returns 404; directory listing returns 403.
        assert _req("GET", "/partials/app-header.html")[0] == 404
        assert _req("GET", "/js/")[0] == 403

        # Direct static .html file gets CSP header too.
        st_html, hdrs_html, _ = _req("GET", "/home.html")
        assert st_html == 200
        assert "default-src 'self'" in (hdrs_html.get("content-security-policy") or "")

        # Single-pass {{doc_body}}/{{doc_toc}} replacement doesn't expand literal {{doc_toc}} inside body.
        import importlib
        srv_mod = importlib.import_module("spacelang.opt_sp.server")
        with monkeypatch.context() as mp:
            mp.setattr(srv_mod, "_render_documentation", lambda: ("<p>literal {{doc_toc}}</p>", "<li>TOC_ITEM</li>"))
            st_doc, _, body_doc = _req("GET", "/docs")
            assert st_doc == 200
            doc_text = body_doc.decode("utf-8")
            assert "<p>literal {{doc_toc}}</p>" in doc_text
            assert doc_text.count("TOC_ITEM") == 1
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 4. _management_file rejects a non-directory / file at the management directory path.
    import importlib
    srv_mod = importlib.import_module("spacelang.opt_sp.server")
    fake_tmp = tmp_path / "tmp_root"
    fake_tmp.mkdir()
    with monkeypatch.context() as mp:
        mp.setattr(srv_mod.tempfile, "gettempdir", lambda: str(fake_tmp))
        # Pre-create the management path as a regular file -> mkdir/lstat must reject it.
        expected_dir = _management_file(12345).parent
        expected_dir.rmdir()
        expected_dir.write_text("not a dir", encoding="utf-8")
        with pytest.raises((OSError, RuntimeError)):
            _management_file(12345)


def test_pr1_review_remediation_server_framing_static_concurrency_and_markdown():
    import http.client
    import socket

    # 1. markdown_doc rejects C0 control characters in link targets ([x](\x01//evil.com)).
    body_ctrl, _ = markdown_doc.render_document("[x](\x01//evil.com) [y](\x7f//evil.com)")
    assert "href=" not in body_ctrl

    httpd, url = server(open_browser=False, blocking=False, port=0, allow_project_files=True)
    port = httpd.server_address[1]
    try:
        def _send_raw(raw_req: bytes) -> bytes:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
                sock.sendall(raw_req)
                chunks: list[bytes] = []
                while True:
                    data = sock.recv(4096)
                    if not data:
                        break
                    chunks.append(data)
                return b"".join(chunks)

        # 2. Case-insensitive /Partials/* -> 404; NUL byte /%00 -> 400 (no 500 traceback).
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request("GET", "/Partials/app-header.html")
            resp_p = conn.getresponse()
            resp_p.read()
            assert resp_p.status == 404
        finally:
            conn.close()

        raw_nul = _send_raw(f"GET /%00 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode("ascii"))
        assert raw_nul.startswith(b"HTTP/1.0 400") or raw_nul.startswith(b"HTTP/1.1 400"), raw_nul[:80]

        # 3. Duplicate Host, duplicate Content-Length, and Transfer-Encoding rejected with 400.
        raw_dup_host = _send_raw(
            f"GET /editor HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: evil.example\r\nConnection: close\r\n\r\n".encode("ascii")
        )
        assert b" 400 " in raw_dup_host.splitlines()[0], raw_dup_host[:80]

        raw_dup_cl = _send_raw(
            f"POST /api/llm-test HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 2\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}".encode("ascii")
        )
        assert b" 400 " in raw_dup_cl.splitlines()[0], raw_dup_cl[:80]

        raw_te = _send_raw(
            f"POST /api/llm-test HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n0\r\n\r\n".encode("ascii")
        )
        assert b" 400 " in raw_te.splitlines()[0], raw_te[:80]

        # 4. /api/llm-test invalid non-integer Content-Length -> 400 (rejected by h11 parser or route).
        raw_bad_cl = _send_raw(
            f"POST /api/llm-test HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: abc\r\nConnection: close\r\n\r\n".encode("ascii")
        )
        assert b" 400 " in raw_bad_cl.splitlines()[0], raw_bad_cl[:120]

        # 5. Huge Content-Length on /api/chat returns 413 immediately without draining > 64 KiB.
        raw_huge = _send_raw(
            f"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: 500000\r\nConnection: close\r\n\r\n".encode("ascii")
        )
        assert b" 413 " in raw_huge.splitlines()[0] and b"input_too_large" in raw_huge

        # 6. Windows drive-relative path ("C:foo.py") rejected cleanly with 400 on /api/file/new.
        drive_body = json.dumps({"path": "C:foo.py", "code": "x = 1\n"}).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.request(
                "POST",
                "/api/file/new",
                body=drive_body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(drive_body))},
            )
            resp_drv = conn.getresponse()
            resp_drv.read()
            assert resp_drv.status == 400
        finally:
            conn.close()

        # 7. ASGI concurrency guard returns 503 immediately when saturated and recovers cleanly.
        orig_limit = httpd._ctx.max_concurrent_requests
        httpd._ctx.max_concurrent_requests = 0
        try:
            raw_503 = _send_raw(
                f"GET /editor HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            assert b" 503 " in raw_503.splitlines()[0] and b"server_overloaded" in raw_503
        finally:
            httpd._ctx.max_concurrent_requests = orig_limit
        raw_200 = _send_raw(
            f"GET /editor HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n".encode("ascii")
        )
        assert b" 200 " in raw_200.splitlines()[0]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_pr1_round2_server_ipv6_and_fast_413():
    import socket
    import time as _time
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    # 2.4 Header-only huge Content-Length returns 413 immediately (no drain timeout stall).
    httpd, url = server(open_browser=False, blocking=False, port=0)
    port = httpd.server_address[1]
    try:
        t0 = _time.monotonic()
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(
                f"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: 500000\r\n"
                f"Connection: close\r\n\r\n".encode("ascii")
            )
            chunks: list[bytes] = []
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        elapsed = _time.monotonic() - t0
        raw_resp = b"".join(chunks)
        assert elapsed < 0.5, f"413 response stalled for {elapsed:.2f}s"
        assert b" 413 " in raw_resp.splitlines()[0] and b"input_too_large" in raw_resp

        # Real oversized body (> 64 KiB) via urlopen also receives clean 413.
        big_body = json.dumps({"messages": [{"role": "user", "content": "a" * 70_000}]}).encode("utf-8")
        req = Request(f"{url}/api/chat", data=big_body, headers={"Content-Type": "application/json"}, method="POST")
        with pytest.raises(HTTPError) as exc_413:
            urlopen(req, timeout=5)
        assert exc_413.value.code == 413
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 2.5 server(host="::1") and server(host="[::1]") bind AF_INET6 and serve pages.
    if not socket.has_ipv6:
        pytest.skip("IPv6 not supported in this Python build")
    for ipv6_host in ("::1", "[::1]"):
        try:
            httpd6, url6 = server(host=ipv6_host, port=0, blocking=False, open_browser=False)
        except OSError as exc:
            pytest.skip(f"IPv6 loopback unavailable: {exc}")
        try:
            assert httpd6.address_family == socket.AF_INET6
            assert url6.startswith("http://[::1]:")
            with urlopen(f"{url6}/editor", timeout=5) as resp:
                assert resp.status == 200
        finally:
            httpd6.shutdown()
            httpd6.server_close()


def test_compile_py_endpoint_health_wasm_flag_and_mime_types():
    from urllib.error import HTTPError
    from urllib.request import Request, urlopen

    httpd, url = server(open_browser=False, blocking=False, port=0)
    try:
        # 1. /__opt_sp/health exposes boolean `wasm_vm` without breaking `ok`
        with urlopen(f"{url}/__opt_sp/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
        assert isinstance(health.get("wasm_vm"), bool)

        # 2. POST /api/compile-py compiles Python -> spasm + sp without executing code
        body = json.dumps({"source": "x = 2 ** 80\nprint(x)\n"}).encode("utf-8")
        req = Request(
            f"{url}/api/compile-py",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
        assert data["ok"] is True
        assert "PUSH_INT" in data["texts"]["spasm"]
        assert "; line=" not in data["texts"]["spasm"] and "spaces=" not in data["texts"]["spasm"]
        assert data["texts"]["sp"].startswith(" " * 55 + "\n")

        # 3. Compile syntax error returns ok=False cleanly
        bad_body = json.dumps({"source": "def broken(:\n"}).encode("utf-8")
        req_bad = Request(
            f"{url}/api/compile-py",
            data=bad_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_bad, timeout=5) as resp:
            assert resp.status == 200
            bad_data = json.loads(resp.read().decode("utf-8"))
        assert bad_data["ok"] is False
        assert bad_data["error"]

        # 4. Security guards: non-JSON -> 415, unknown field -> 400, cross-origin -> 403
        req_ct = Request(
            f"{url}/api/compile-py",
            data=body,
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_415:
            urlopen(req_ct, timeout=5)
        assert exc_415.value.code == 415

        req_extra = Request(
            f"{url}/api/compile-py",
            data=json.dumps({"source": "x = 1", "extra": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_400:
            urlopen(req_extra, timeout=5)
        assert exc_400.value.code == 400

        req_csrf = Request(
            f"{url}/api/compile-py",
            data=body,
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_403:
            urlopen(req_csrf, timeout=5)
        assert exc_403.value.code == 403

        # 5. Studio page includes Run, Trace, Stop, Execution collapse controls and proportional flex layout
        with urlopen(f"{url}/studio", timeout=5) as resp:
            studio_html = resp.read().decode("utf-8")
        assert 'id="py-run-button"' in studio_html
        assert 'id="py-trace-button"' in studio_html
        assert 'id="run-stop-button"' in studio_html
        assert 'id="execution-collapse-toggle"' in studio_html
        assert 'id="spasm-annotations-toggle" type="button" aria-pressed="false"' in studio_html

        # 5b. Proportional flex layout, streaming trace limits, prefetch LRU, speed fix, & live timer
        opt_css = (STATIC_ROOT / "css" / "opt-sp.css").read_text(encoding="utf-8")
        assert "flex: var(--panel-weight, 1) 1 0px;" in opt_css
        assert "height: calc((100% - 1.4rem - 12px) / 4);" not in opt_css
        assert "font-variant-numeric: tabular-nums;" in opt_css
        trace_panel_js = (STATIC_ROOT / "js" / "trace-panel.js").read_text(encoding="utf-8")
        assert "STEP_CACHE_LIMIT = 512" in trace_panel_js
        assert "reply.prefetch" in trace_panel_js
        assert "setTraceSession(" in trace_panel_js
        assert "syncSpeedLabel(" in trace_panel_js
        assert "--panel-weight" in trace_panel_js
        step_controls_html = (STATIC_ROOT / "partials" / "step-controls.html").read_text(encoding="utf-8")
        assert 'min="10" max="1500" step="10" value="1000"' in step_controls_html
        assert "1.00 s / step" in step_controls_html
        sync_engine_js = (STATIC_ROOT / "js" / "sync-engine.js").read_text(encoding="utf-8")
        assert "annotations = false" in sync_engine_js
        assert "this.annotated = text;" in sync_engine_js
        app_js = (STATIC_ROOT / "js" / "app.js").read_text(encoding="utf-8")
        assert "startElapsedTimer(" in app_js
        assert "maxStepsCap" in app_js
        assert 'name === "spasm" ? stripAnnotations(source) : source' in app_js
        kernel_js = (STATIC_ROOT / "js" / "spacelang-kernel.js").read_text(encoding="utf-8")
        assert "DEFAULT_RUN_MAX_STEPS = 1_618_033_988" in kernel_js
        assert "DEFAULT_TRACE_MAX_STEPS = 3_141_592" in kernel_js
        assert "DEFAULT_PYODIDE_TRACE_MAX_STEPS = 314_159" in kernel_js
        assert "openTraceSession(" in kernel_js
        py_worker_js = (STATIC_ROOT / "js" / "pyodide-worker.js").read_text(encoding="utf-8")
        assert '"steps": steps,' in py_worker_js
        assert '"steps": 0,' not in py_worker_js

        # 6. Worker scripts served with JavaScript MIME type
        for js_name in ("wasm-worker.js", "pyodide-worker.js", "spacelang-kernel.js"):
            with urlopen(f"{url}/js/{js_name}", timeout=5) as resp:
                assert resp.status == 200
                ctype = resp.headers.get("Content-Type", "")
                assert "javascript" in ctype.lower(), (js_name, ctype)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_remediation_compile_py_gate_overload_csp_and_html_routes():
    import http.client

    httpd, url = server(
        open_browser=False,
        blocking=False,
        port=0,
        allowed_hosts=("proxy.example",),
    )
    port = httpd.server_address[1]

    def _raw(method, path, headers=None, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            conn.putrequest(method, path, skip_host=True)
            hdrs = {"Host": f"127.0.0.1:{port}", **(headers or {})}
            for k, v in hdrs.items():
                conn.putheader(k, v)
            if body is not None:
                conn.putheader("Content-Length", str(len(body)))
            conn.endheaders(body)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data
        finally:
            conn.close()

    try:
        payload = json.dumps({"source": "print(2 + 3)"}).encode("utf-8")
        st, _, body = _raw(
            "POST",
            "/api/compile-py",
            {"Content-Type": "application/json"},
            payload,
        )
        assert st == 200
        compiled = json.loads(body)
        assert compiled["ok"] is True
        assert compiled["texts"]["spasm"]

        st_proxy, _, body_proxy = _raw(
            "POST",
            "/api/compile-py",
            {
                "Host": "proxy.example",
                "Origin": "https://proxy.example",
                "Sec-Fetch-Site": "same-origin",
                "X-Forwarded-For": "203.0.113.9",
                "Content-Type": "application/json",
            },
            payload,
        )
        assert st_proxy == 403
        assert json.loads(body_proxy)["error"] == "local_only"

        # Every page route, including the .html aliases, is a rendered controlled page.
        for path in server_module._PAGES:
            st_page, hdrs_page, page_bytes = _raw("GET", path)
            assert st_page == 200, path
            page = page_bytes.decode("utf-8")
            for marker in (
                "<!-- #include",
                "{{back_link}}",
                "{{page_title}}",
                "{{doc_body}}",
                "{{doc_toc}}",
                "__OPT_SP_CONTROL_TOKEN__",
            ):
                assert marker not in page, (path, marker)
            csp = hdrs_page.get("content-security-policy") or ""
            assert "object-src 'none'" in csp, path
            assert "base-uri 'none'" in csp, path
            assert "form-action 'self'" in csp, path

        # Overload rejection must not block on idle connections: hold an idle
        # socket open while saturated and verify a concurrent request still
        # gets 503 server_overloaded immediately (< 0.5s).
        orig_limit = httpd._ctx.max_concurrent_requests
        httpd._ctx.max_concurrent_requests = 0
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=5) as idle_sock:
                t0 = time.monotonic()
                st_503, _, body_503 = _raw("GET", "/editor")
                elapsed_503 = time.monotonic() - t0
                assert st_503 == 503
                assert json.loads(body_503)["error"] == "server_overloaded"
                assert elapsed_503 < 0.5, f"503 response stalled: {elapsed_503:.2f}s"
                del idle_sock
        finally:
            httpd._ctx.max_concurrent_requests = orig_limit
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_asgi_template_cache_invalidation_token_isolation_and_case_insensitive_pages(tmp_path, monkeypatch):
    import http.client

    partials = tmp_path / "partials"
    partials.mkdir()
    partial_file = partials / "app-header.html"
    partial_file.write_text("<header>V1 {{back_link}}</header>\n", encoding="utf-8")
    studio_file = tmp_path / "studio.html"
    studio_file.write_text(
        '<!doctype html><meta name="opt-sp-control-token" content="__OPT_SP_CONTROL_TOKEN__">\n'
        "<!-- #include partials/app-header.html -->\n<main>STUDIO_BODY</main>\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(server_module, "static_dir", lambda: tmp_path)
    server_module._PAGE_CACHE.clear()

    httpd, url = server(
        open_browser=False,
        blocking=False,
        port=0,
        allowed_hosts=("proxy.example",),
    )
    port = httpd.server_address[1]
    try:
        def _get(path: str, extra_headers: dict[str, str] | None = None):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.putrequest("GET", path, skip_host=True)
                hdrs = {"Host": f"127.0.0.1:{port}", **(extra_headers or {})}
                for k, v in hdrs.items():
                    conn.putheader(k, v)
                conn.endheaders()
                resp = conn.getresponse()
                body = resp.read().decode("utf-8")
                return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body
            finally:
                conn.close()

        # 1. Direct local request populates template cache and gets real control token.
        st1, hdrs1, body1 = _get("/studio")
        assert st1 == 200
        assert "V1" in body1
        assert "<!-- #include" not in body1
        assert "__OPT_SP_CONTROL_TOKEN__" not in body1
        token = body1.split('content="', 1)[1].split('"', 1)[0]
        assert len(token) >= 32
        assert "default-src 'self'" in (hdrs1.get("content-security-policy") or "")

        # 2. Reverse-proxy request hits cached template but MUST NOT receive control_token.
        st2, _, body2 = _get("/studio", {"Host": "proxy.example", "X-Forwarded-For": "203.0.113.5"})
        assert st2 == 200
        assert token not in body2
        assert 'content=""' in body2

        # 3. Mixed-case .html path still resolves through controlled renderer (no raw template leak).
        st3, hdrs3, body3 = _get("/STUDIO.HTML")
        assert st3 == 200
        assert "<!-- #include" not in body3
        assert "__OPT_SP_CONTROL_TOKEN__" not in body3
        assert "default-src 'self'" in (hdrs3.get("content-security-policy") or "")

        # 4. Modifying included partial invalidates template cache immediately.
        partial_file.write_text("<header>V2_UPDATED_PARTIAL {{back_link}}</header>\n", encoding="utf-8")
        st4, _, body4 = _get("/studio")
        assert st4 == 200
        assert "V2_UPDATED_PARTIAL" in body4
        assert token in body4
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_asgi_sse_disconnect_cancels_upstream_and_releases_chat_gate():
    from http.server import BaseHTTPRequestHandler
    import threading
    from conftest import FastThreadingHTTPServer

    first_chunk_sent = threading.Event()
    upstream_unblocked = threading.Event()
    request_counter = {"n": 0}

    class _SlowSSEUpstream(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            request_counter["n"] += 1
            req_num = request_counter["n"]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.end_headers()
            chunk1 = json.dumps({
                "model": "stub",
                "choices": [{"delta": {"content": f"hello-{req_num}"}, "finish_reason": None}],
            })
            self.wfile.write(f"data: {chunk1}\n\n".encode("utf-8"))
            self.wfile.flush()
            if req_num == 1:
                first_chunk_sent.set()
                # Keep writing small keep-alives / sleep briefly until peer drops connection.
                deadline = time.monotonic() + 10.0
                try:
                    while time.monotonic() < deadline:
                        time.sleep(0.05)
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                except OSError:
                    upstream_unblocked.set()
                return
            done_chunk = json.dumps({
                "model": "stub",
                "choices": [{"delta": {}, "finish_reason": "stop"}],
            })
            self.wfile.write(f"data: {done_chunk}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    upstream = FastThreadingHTTPServer(("127.0.0.1", 0), _SlowSSEUpstream)
    up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    up_thread.start()
    up_url = f"http://127.0.0.1:{upstream.server_address[1]}/v1"

    httpd, url = server(
        open_browser=False,
        blocking=False,
        port=0,
        llm={"base_url": up_url, "api_key": "test-key", "model": "stub"},
    )
    port = httpd.server_address[1]
    try:
        # 1. Start streaming request, receive first delta, then abruptly drop client socket.
        body = json.dumps({
            "page": "studio",
            "messages": [{"role": "user", "content": "hi"}],
        }).encode("utf-8")
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(
                f"POST /api/chat-stream HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n".encode("ascii")
                + body
            )
            received = b""
            deadline = time.monotonic() + 5.0
            while b"hello-1" not in received and time.monotonic() < deadline:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                received += chunk
            assert b"hello-1" in received
        assert first_chunk_sent.wait(timeout=2.0)

        # 2. Immediately send a second chat-stream request; chat_gate must release quickly (<< 10s).
        t0 = time.monotonic()
        req2 = Request(
            f"{url}/api/chat-stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_status = None
        for _ in range(30):
            try:
                with urlopen(req2, timeout=5) as resp2:
                    last_status = resp2.status
                    sse_body = resp2.read().decode("utf-8")
                    assert "hello-2" in sse_body
                    break
            except HTTPError as err:
                last_status = err.code
                if err.code == 429:
                    time.sleep(0.05)
                    continue
                raise
        elapsed = time.monotonic() - t0
        assert last_status == 200
        assert elapsed < 3.0, f"chat_gate took too long to release after disconnect ({elapsed:.2f}s)"
        assert upstream_unblocked.wait(timeout=2.0)
    finally:
        httpd.shutdown()
        httpd.server_close()
        upstream.shutdown()
        upstream.server_close()


def test_asgi_lazy_import_allows_core_without_starlette_uvicorn():
    script = (
        "import sys\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        top = fullname.split('.', 1)[0]\n"
        "        if top in ('starlette', 'uvicorn', 'anyio'):\n"
        "            raise ModuleNotFoundError(f'blocked {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "import spacelang\n"
        "import spacelang.std\n"
        "import spacelang.opt_sp\n"
        "from spacelang.opt_sp._locate import static_dir\n"
        "assert static_dir().is_dir()\n"
        "prog = spacelang.compile_py('x = 2 + 3\\n')\n"
        "assert len(prog.instrs) > 0\n"
        "try:\n"
        "    spacelang.opt_sp.server(open_browser=False, blocking=False, port=0)\n"
        "except RuntimeError as exc:\n"
        "    assert 'pip install starlette uvicorn' in str(exc), str(exc)\n"
        "else:\n"
        "    raise AssertionError('expected RuntimeError when starlette/uvicorn are missing')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pyodide_worker_runtime_enforces_sandbox_limits(capsys):
    """Execute the Python runtime embedded in pyodide-worker.js directly under CPython."""
    worker_src = (
        Path(__file__).resolve().parents[1]
        / "spacelang"
        / "opt_sp"
        / "static"
        / "js"
        / "pyodide-worker.js"
    ).read_text(encoding="utf-8")
    assert "class _WindowTracedVM(SafeTracedVM):" in worker_src
    assert "SafeVM" in worker_src
    assert "(TracedVM)" not in worker_src
    assert "import TracedVM" not in worker_src
    assert "VM(prog)" not in worker_src

    match = re.search(r"py\.runPython\(`(.*?)`\);", worker_src, re.S)
    assert match is not None
    py_code = match.group(1)

    ns: dict[str, object] = {}
    orig_sys_path = list(sys.path)
    try:
        exec(compile(py_code, "pyodide-worker.js", "exec"), ns)

        worker_run = ns["_sp_worker_run"]
        worker_trace_open = ns["_sp_worker_trace_open"]
        worker_trace_step = ns["_sp_worker_trace_step"]
        worker_trace_close = ns["_sp_worker_trace_close"]
        worker_trace = ns["_sp_worker_trace"]

        try:
            # 1. _sp_worker_run blocks unsafe imports, memory bombs, big ints, and enforces step caps.
            r_os = json.loads(worker_run("import os\nprint(os.name)\n", "python", 1000))
            assert r_os["ok"] is False
            assert "unsafe_operation" in (r_os["error"] or "")
            assert r_os["output"] == ""
            assert capsys.readouterr().out == ""

            r_seq = json.loads(worker_run("xs = [0] * 500000\n", "python", 1000))
            assert r_seq["ok"] is False
            assert "resource_limit" in (r_seq["error"] or "")

            r_bits = json.loads(worker_run("n = 1 << 50000\n", "python", 1000))
            assert r_bits["ok"] is False
            assert "resource_limit" in (r_bits["error"] or "")

            r_steps = json.loads(worker_run("while True:\n    x = 1\n", "python", 40))
            assert r_steps["ok"] is False
            assert "step_limit" in (r_steps["error"] or "")
            assert r_steps["steps"] == 40

            r_ok = json.loads(worker_run("import math\nprint(int(math.sqrt(36)))\n", "python", 1000))
            assert r_ok["ok"] is True, r_ok
            assert r_ok["output"] == "6\n"
            assert r_ok["steps"] > 0

            # 2. _sp_worker_trace_open & windowed replay enforce the same SandboxConfig limits.
            t_os = json.loads(worker_trace_open("import os\nprint(os.name)\n", "python", 1000, 1234))
            assert t_os["ok"] is False
            assert "unsafe_operation" in (t_os["error"] or "")
            assert t_os["output"] == ""

            t_seq = json.loads(worker_trace_open("x = 1\nxs = [0] * 500000\n", "python", 1000, 1234))
            assert t_seq["terminal_error"] is not None
            assert "resource_limit" in t_seq["terminal_error"]

            t_loop = json.loads(worker_trace_open("while True:\n    x = 1\n", "python", 25, 1234))
            assert t_loop["ok"] is True
            assert t_loop["truncated"] is True
            assert t_loop["total_steps"] == 25

            t_ok = json.loads(worker_trace_open("xs = [1, 2]\nxs.append(3)\nprint(xs)\n", "python", 1000, 1234))
            assert t_ok["ok"] is True
            assert t_ok["truncated"] is False
            assert t_ok["output"] == "[1, 2, 3]\n"
            assert t_ok["total_steps"] > 0
            last_step = json.loads(worker_trace_step(t_ok["session_id"], t_ok["total_steps"] - 1))
            assert last_step["ok"] is True
            assert last_step["step"]["output"] == "[1, 2, 3]\n"
            assert last_step["step"]["globals"]["xs"]["ref"] in last_step["step"]["heap"]

            # 3. _sp_worker_trace delegates to sandboxed web_bridge.trace_program.
            t_legacy = json.loads(worker_trace("import os\nprint(os.name)\n", "python", 1000))
            assert t_legacy["ok"] is False
            assert "unsafe_operation" in (t_legacy["error"] or "")
        finally:
            worker_trace_close()
    finally:
        sys.path[:] = orig_sys_path







