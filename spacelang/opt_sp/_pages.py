"""Shared HTML page template expansion, docs rendering, and AI prompt export.

Used by both the ASGI OPT_SP server (``spacelang/opt_sp/server.py``) and the
static GitHub Pages site builder (``tools/build_pages.py``) so page markup,
documentation rendering, and AI prompt metadata remain single-source-of-truth.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
import re
from threading import Lock
from typing import Any, Mapping
from urllib.parse import unquote, urlsplit

from . import markdown_doc

PAGES: dict[str, str] = {
    "/": "home.html",
    "/home": "home.html",
    "/home.html": "home.html",
    "/editor": "editor.html",
    "/editor.html": "editor.html",
    "/index.html": "editor.html",
    "/visualizer": "visualize.html",
    "/visualize": "visualize.html",
    "/visualize.html": "visualize.html",
    "/studio": "studio.html",
    "/studio.html": "studio.html",
    "/docs": "docs.html",
    "/docs.html": "docs.html",
    "/tutorial": "tutorial.html",
    "/tutorial.html": "tutorial.html",
}

STATIC_PAGE_SPECS: tuple[tuple[str, str], ...] = (
    ("home.html", "index.html"),
    ("home.html", "home.html"),
    ("studio.html", "studio.html"),
    ("editor.html", "editor.html"),
    ("visualize.html", "visualize.html"),
    ("docs.html", "docs.html"),
    ("tutorial.html", "tutorial.html"),
)

STATIC_REDIRECTS: dict[str, str] = {
    "studio": "../studio.html",
    "editor": "../editor.html",
    "docs": "../docs.html",
    "tutorial": "../tutorial.html",
    "visualizer": "../visualize.html",
    "visualize": "../visualize.html",
}

PAGE_TITLES: dict[str, str] = {
    "home.html": "SpaceLang",
    "docs.html": "SpaceLang \u00b7 Documentation",
    "tutorial.html": "SpaceLang \u00b7 Tutorial",
}
DEFAULT_PAGE_TITLE = "OPT_SP \u2014 SpaceLang Visual Debugger"
DOCUMENTED_PAGES: frozenset[str] = frozenset({"docs.html"})
NO_BACK_LINK: frozenset[str] = frozenset({"editor.html", "home.html"})

BACK_LINK_SERVER = '<a class="back-link" href="/editor">\u2190 Back to editor</a>'
BACK_LINK_STATIC = '<a class="back-link" href="./editor.html">\u2190 Back to editor</a>'

DOCUMENT_FILENAME = "documentation.md"
DOCUMENT_MISSING = (
    "<h1>Documentation is unavailable</h1>"
    "<p>This page renders <code>documentation.md</code>, which this installation "
    "does not ship. From a checkout, run <code>python tools/build_static.py</code> "
    "to bake a copy into the served static files.</p>"
)

DEFAULT_WLLAMA_VERSION = "4.1.0"
TRUSTED_WLLAMA_CDN_ORIGINS: frozenset[str] = frozenset({"https://cdn.jsdelivr.net"})
DEFAULT_WLLAMA_CDN_BASE = (
    f"https://cdn.jsdelivr.net/npm/@wllama/wllama@{DEFAULT_WLLAMA_VERSION}/esm"
)
DEFAULT_WLLAMA_COMPAT_WASM = (
    f"https://cdn.jsdelivr.net/npm/@wllama/wllama-compat@{DEFAULT_WLLAMA_VERSION}/wasm/wllama.wasm"
)
DEFAULT_BROWSER_ESTIMATED_BYTES = 2_650_000_000
DEFAULT_BROWSER_CTX_SIZE = 4096


def validate_trusted_wllama_url(raw_url: str, *, kind: str = "cdn_base") -> str:
    """Ensure Browser AI runtime URLs stay on allowlisted HTTPS CDN origins and pinned version."""
    trimmed = raw_url.strip()
    parsed = urlsplit(trimmed)
    origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or origin not in TRUSTED_WLLAMA_CDN_ORIGINS
    ):
        raise ValueError(
            f"Untrusted Wllama {kind} URL {raw_url!r}; allowed origins: {sorted(TRUSTED_WLLAMA_CDN_ORIGINS)}"
        )
    if parsed.query or parsed.fragment:
        raise ValueError(f"Wllama {kind} URL must not include query parameters or fragments: {raw_url!r}")
    decoded_path = unquote(parsed.path)
    if (
        any(seg in (".", "..") for seg in parsed.path.split("/"))
        or any(seg in (".", "..") or "\\" in seg for seg in decoded_path.split("/"))
    ):
        raise ValueError(f"Wllama {kind} URL must not contain path traversal segments: {raw_url!r}")
    norm_path = parsed.path.rstrip("/")
    if kind == "compat_wasm":
        prefix = f"/npm/@wllama/wllama-compat@{DEFAULT_WLLAMA_VERSION}/"
        if not norm_path.startswith(prefix) or not norm_path.endswith(".wasm"):
            raise ValueError(f"Wllama compat WASM URL must target pinned {prefix}*.wasm: {raw_url!r}")
    else:
        prefix = f"/npm/@wllama/wllama@{DEFAULT_WLLAMA_VERSION}/"
        if not norm_path.startswith(prefix):
            raise ValueError(f"Wllama CDN base URL must target pinned {prefix}: {raw_url!r}")
    return f"{origin}{norm_path}"

_INCLUDE_RE = re.compile(
    r"[ \t]*<!-- #include (partials/[A-Za-z0-9_\-/]+\.html) -->[ \t]*\r?\n?"
)
_PARTIAL_RE = re.compile(r"partials/[A-Za-z0-9_\-/]+\.html")
_DOC_PLACEHOLDER_RE = re.compile(r"\{\{doc_(?:body|toc)\}\}")
_MAX_INCLUDE_PASSES = 2

_STATIC_HREF_MAP: dict[str, str] = {
    "/": "./",
    "/home": "./",
    "/home.html": "./",
    "/editor": "./editor.html",
    "/editor.html": "./editor.html",
    "/studio": "./studio.html",
    "/studio.html": "./studio.html",
    "/visualizer": "./visualize.html",
    "/visualize": "./visualize.html",
    "/visualize.html": "./visualize.html",
    "/docs": "./docs.html",
    "/docs.html": "./docs.html",
    "/tutorial": "./tutorial.html",
    "/tutorial.html": "./tutorial.html",
}
_STATIC_HREF_RE = re.compile(
    r'href="(/(?:home(?:\.html)?|editor(?:\.html)?|studio(?:\.html)?|'
    r'visualizer|visualize(?:\.html)?|docs(?:\.html)?|tutorial(?:\.html)?)?)"'
)

DOCUMENT_CACHE: tuple[tuple[str, int, int], tuple[str, str]] | None = None
PAGE_CACHE_LOCK = Lock()
PAGE_CACHE: dict[tuple[str, str, str], tuple[tuple[tuple[str, int, int], ...], str]] = {}


def document_path(static_root: Path | None = None) -> Path | None:
    """Return the Markdown file behind ``/docs``, if this installation has one."""
    candidates: list[Path] = [Path(__file__).resolve().parents[2] / DOCUMENT_FILENAME]
    if static_root is not None:
        candidates.append(Path(static_root) / DOCUMENT_FILENAME)
    else:
        from ._locate import static_dir

        candidates.append(Path(static_dir()) / DOCUMENT_FILENAME)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def render_documentation(
    static_root: Path | None = None,
    *,
    doc_path_resolver: Any = None,
) -> tuple[str, str]:
    """Render ``documentation.md`` to ``(body, table of contents)`` with mtime caching."""
    global DOCUMENT_CACHE

    path = doc_path_resolver() if callable(doc_path_resolver) else document_path(static_root)
    if path is None:
        return DOCUMENT_MISSING, ""
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if DOCUMENT_CACHE is not None and DOCUMENT_CACHE[0] == key:
            return DOCUMENT_CACHE[1]
        source = path.read_text(encoding="utf-8")
    except OSError:
        return DOCUMENT_MISSING, ""

    body, toc = markdown_doc.render_document(source)
    rendered = (body, markdown_doc.render_toc(toc))
    DOCUMENT_CACHE = (key, rendered)
    return rendered


def _read_partial_with_stat(
    root: Path,
    relative: str,
    deps: list[tuple[str, int, int]],
) -> str:
    if not _PARTIAL_RE.fullmatch(relative):
        return ""
    resolved_root = root.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(resolved_root) or not path.is_file():
        return ""
    try:
        st = path.stat()
        content = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    deps.append((str(path), st.st_mtime_ns, st.st_size))
    return content


def _rewrite_static_links(text: str) -> str:
    """Rewrite root-relative OPT_SP route links to subpath-safe relative URLs."""
    return _STATIC_HREF_RE.sub(
        lambda m: f'href="{_STATIC_HREF_MAP.get(m.group(1), m.group(1))}"',
        text,
    )


def default_runtime_config(
    *,
    runtime_mode: str = "server",
    hf_repo: str | None = None,
    hf_file: str | None = None,
    cdn_base: str | None = None,
    compat_wasm: str | None = None,
    ctx_size: int | None = None,
) -> dict[str, Any]:
    """Build the client-visible runtime configuration injected into page ``<head>``."""
    from .local_llm_provisioner import (
        DEFAULT_HF_MODEL_FILENAME,
        DEFAULT_HF_MODEL_REPO,
    )

    mode = "static" if runtime_mode == "static" else "server"
    repo = (hf_repo or DEFAULT_HF_MODEL_REPO).strip()
    filename = (hf_file or DEFAULT_HF_MODEL_FILENAME).strip()
    cdn = validate_trusted_wllama_url(cdn_base or DEFAULT_WLLAMA_CDN_BASE, kind="cdn_base")
    compat = validate_trusted_wllama_url(compat_wasm or DEFAULT_WLLAMA_COMPAT_WASM, kind="compat_wasm")
    n_ctx = int(ctx_size) if ctx_size and int(ctx_size) >= 512 else DEFAULT_BROWSER_CTX_SIZE
    return {
        "mode": mode,
        "recommendedAi": "browser" if mode == "static" else "server",
        "browserAi": {
            "engine": "wllama",
            "version": DEFAULT_WLLAMA_VERSION,
            "cdnBase": cdn,
            "compatWasm": compat,
            "hfRepo": repo,
            "hfFile": filename,
            "modelLabel": "SpaceLang-Qwen3.5-4B (Q4_K_M GGUF)",
            "estimatedBytes": DEFAULT_BROWSER_ESTIMATED_BYTES,
            "ctxSize": n_ctx,
        },
        "serverAi": {
            "defaultCustomBaseUrl": "http://127.0.0.1:8080/v1",
            "defaultCustomModel": "SpaceLang-Qwen3.5-4B",
        },
    }


def _safe_inline_json(data: Mapping[str, Any]) -> str:
    """Serialize JSON safely for embedding inside ``<script type="application/json">``."""
    raw = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return raw.replace("</", "<\\/").replace("<!--", "<\\!--")


def _inject_runtime_head(
    text: str,
    *,
    runtime_mode: str,
    runtime_config: Mapping[str, Any] | None,
) -> str:
    """Inject runtime mode meta and config JSON before ``</head>`` if present.

    Leaves minimal test templates without ``</head>`` untouched so synthetic
    token-isolation tests that split on the first ``content="`` continue to
    observe ``opt-sp-control-token`` first.
    """
    head_close = text.find("</head>")
    if head_close == -1:
        return text
    mode_val = html.escape("static" if runtime_mode == "static" else "server", quote=True)
    tags = [f'  <meta name="opt-sp-runtime" content="{mode_val}">']
    if runtime_config is not None:
        tags.append(
            f'  <script id="opt-sp-config" type="application/json">{_safe_inline_json(runtime_config)}</script>'
        )
    block = "\n".join(tags) + "\n"
    return text[:head_close] + block + text[head_close:]


def load_page_template(
    root: Path,
    filename: str,
    *,
    runtime_mode: str = "server",
) -> str:
    """Expand static HTML includes with mtime-based invalidation."""
    mode = "static" if runtime_mode == "static" else "server"
    cache_key = (str(root), filename, mode)
    with PAGE_CACHE_LOCK:
        cached = PAGE_CACHE.get(cache_key)
    if cached is not None:
        dep_stats, cached_text = cached
        fresh = True
        for dep_path, old_mtime_ns, old_size in dep_stats:
            try:
                st = os.stat(dep_path)
            except OSError:
                fresh = False
                break
            if st.st_mtime_ns != old_mtime_ns or st.st_size != old_size:
                fresh = False
                break
        if fresh:
            return cached_text

    page_path = root / filename
    st = page_path.stat()
    deps: list[tuple[str, int, int]] = [(str(page_path), st.st_mtime_ns, st.st_size)]
    text = page_path.read_text(encoding="utf-8")
    for _ in range(_MAX_INCLUDE_PASSES):
        text, replaced = _INCLUDE_RE.subn(
            lambda match: _read_partial_with_stat(root, match.group(1), deps),
            text,
        )
        if not replaced:
            break
    back_link_html = BACK_LINK_STATIC if mode == "static" else BACK_LINK_SERVER
    back_link = "" if filename in NO_BACK_LINK else back_link_html
    text = text.replace("{{back_link}}", back_link)
    text = text.replace(
        "{{page_title}}",
        html.escape(PAGE_TITLES.get(filename, DEFAULT_PAGE_TITLE)),
    )
    if mode == "static":
        text = _rewrite_static_links(text)
    dep_tuple = tuple(dict.fromkeys(deps))
    with PAGE_CACHE_LOCK:
        PAGE_CACHE[cache_key] = (dep_tuple, text)
    return text


def render_page(
    root: Path,
    filename: str,
    *,
    stop_token: str | None = None,
    direct_local: bool = False,
    runtime_mode: str = "server",
    runtime_config: Mapping[str, Any] | None = None,
    doc_renderer: Any = None,
) -> bytes:
    """Render an HTML page for either the ASGI server or static GitHub Pages."""
    mode = "static" if runtime_mode == "static" else "server"
    text = load_page_template(root, filename, runtime_mode=mode)
    control_token = (stop_token or "") if (mode == "server" and direct_local) else ""
    text = text.replace("__OPT_SP_CONTROL_TOKEN__", control_token)
    effective_cfg = (
        runtime_config
        if runtime_config is not None
        else default_runtime_config(runtime_mode=mode)
    )
    text = _inject_runtime_head(
        text,
        runtime_mode=mode,
        runtime_config=effective_cfg,
    )
    if filename in DOCUMENTED_PAGES:
        body, toc = doc_renderer() if callable(doc_renderer) else render_documentation(root)
        doc_slots = {"{{doc_body}}": body, "{{doc_toc}}": toc}
        text = _DOC_PLACEHOLDER_RE.sub(lambda match: doc_slots[match.group(0)], text)
    return text.encode("utf-8")


def export_ai_prompts_payload() -> dict[str, Any]:
    """Export authoritative OPT_SP prompt templates and IR tables for browser AI."""
    from . import llm_proxy
    from .local_llm_provisioner import (
        DEFAULT_HF_MODEL_FILENAME,
        DEFAULT_HF_MODEL_REPO,
    )

    return {
        "version": 1,
        "max_input_chars": llm_proxy.MAX_INPUT_CHARS,
        "max_chat_context_chars": llm_proxy.MAX_CHAT_CONTEXT_CHARS,
        "max_retrieved_doc_chars": llm_proxy.MAX_RETRIEVED_DOC_CHARS,
        "python_subset_note": llm_proxy._PYTHON_SUBSET_NOTE,
        "system_prompts": {
            "diff": llm_proxy.SYSTEM_PROMPT,
            "exact": llm_proxy.SYSTEM_PROMPT_EXACT,
            "behavioral": llm_proxy.SYSTEM_PROMPT_BEHAVIORAL,
            "decompile": llm_proxy.SYSTEM_PROMPT_DECOMPILE,
        },
        "chat_system_prompts": dict(llm_proxy.CHAT_SYSTEM_PROMPTS),
        "chat_page_hints": dict(llm_proxy._PAGE_HINTS),
        "core_reference": llm_proxy.generated_core_reference(),
        "legends": {
            "binary_operators": {
                str(code): sym for code, sym in llm_proxy.BINARY_OPERATORS.items()
            },
            "builtins": {
                str(code): name for code, name in llm_proxy.BUILTIN_LEGEND.items()
            },
            "stack_ops": {
                str(code): name for code, name in llm_proxy.STACK_OP_LEGEND.items()
            },
            "modules": {
                str(code): name for code, name in llm_proxy.MODULE_LEGEND.items()
            },
        },
        "default_model": {
            "hf_repo": DEFAULT_HF_MODEL_REPO,
            "hf_file": DEFAULT_HF_MODEL_FILENAME,
            "starter_model": "SpaceLang-Qwen3.5-4B (Q4_K_M GGUF)",
        },
    }


def export_ai_prompts_json_bytes() -> bytes:
    """Deterministic UTF-8 JSON bytes for ``ai-prompts.json``."""
    payload = export_ai_prompts_payload()
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(
        "utf-8"
    )
