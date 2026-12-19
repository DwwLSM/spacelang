from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
import getpass
import hashlib
import hmac
import html
import ipaddress
import json
import mimetypes
import os
from pathlib import Path
import posixpath
import re
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
from threading import Event, Lock, Thread, Timer
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import ProxyHandler, Request as UrllibRequest, build_opener
import webbrowser

from . import markdown_doc
from ._locate import static_dir
from .. import web_bridge
from ..llm_client import LLMError, StreamCancelHandle
from .llm_proxy import (
    HEADER_BASE_URL,
    HEADER_KEY,
    HEADER_MODEL,
    MODES,
    VERIFY_MODES,
    Gate,
    LLMConfig,
    TokenBucket,
    chat_reply,
    chat_reply_stream,
    is_loopback,
    refine_py,
    resolve_config,
    status as llm_status,
    test_llm_connection,
)
from .local_llm import (
    DEFAULT_STARTER_MODEL,
    LocalAIConfig,
    LocalAIManager,
    resolve_local_ai_config,
)

_SOURCE_MODES = {".py": "python", ".sp": "sp", ".spasm": "asm"}
_IGNORED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "__pycache__",
    "node_modules",
    "spacelang_pkg",
    "venv",
}
_STATIC_MIME_OVERRIDES = {
    ".js": "application/javascript",
    ".mjs": "application/javascript",
    ".wasm": "application/wasm",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
}
_MAX_SOURCE_FILE_SIZE = 1024 * 1024
_MAX_LLM_REQUEST = 64 * 1024
_MAX_CHAT_REQUEST = 64 * 1024
_MAX_CONCURRENT_REQUESTS = 64
_LLM_STATUS = {
    "bad_config": 400,
    "bad_context": 400,
    "bad_history": 400,
    "no_key": 400,
    "sp_not_allowed": 400,
    "unknown_field": 400,
    "input_too_large": 413,
    "rate_limited": 429,
    "busy": 429,
    "not_equivalent": 422,
    "not_verifiable_impure": 422,
    "not_verifiable_timeout": 422,
    "not_verifiable": 422,
    "python_unparsable": 422,
    "assembly_unparsable": 400,
    "bad_key": 502,
    "truncated": 502,
    "empty_completion": 502,
    "upstream_error": 502,
}
_PAGES = {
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
_INCLUDE_RE = re.compile(
    r"[ \t]*<!-- #include (partials/[A-Za-z0-9_\-/]+\.html) -->[ \t]*\r?\n?"
)
_PARTIAL_RE = re.compile(r"partials/[A-Za-z0-9_\-/]+\.html")
_DOC_PLACEHOLDER_RE = re.compile(r"\{\{doc_(?:body|toc)\}\}")
_FORWARDED_HEADERS = (
    "X-Forwarded-For",
    "Forwarded",
    "X-Real-IP",
    "X-Forwarded-Host",
    "X-Forwarded-Proto",
    "CF-Connecting-IP",
    "True-Client-IP",
    "Via",
)
_MAX_INCLUDE_PASSES = 2
_BACK_LINK = '<a class="back-link" href="/editor">\u2190 Back to editor</a>'
_NO_BACK_LINK = frozenset({"editor.html", "home.html"})
_PAGE_TITLES = {
    "home.html": "SpaceLang",
    "docs.html": "SpaceLang \u00b7 Documentation",
    "tutorial.html": "SpaceLang \u00b7 Tutorial",
}
_DEFAULT_PAGE_TITLE = "OPT_SP \u2014 SpaceLang Visual Debugger"
_DOCUMENTED_PAGES = frozenset({"docs.html"})
_DOCUMENT = "documentation.md"
_DOCUMENT_MISSING = (
    "<h1>Documentation is unavailable</h1>"
    "<p>This page renders <code>documentation.md</code>, which this installation "
    "does not ship. From a checkout, run <code>python tools/build_static.py</code> "
    "to bake a copy into the served static files.</p>"
)
_DOCUMENT_CACHE: tuple[tuple[str, int, int], tuple[str, str]] | None = None
_PAGE_CACHE_LOCK = Lock()
_PAGE_CACHE: dict[tuple[str, str], tuple[tuple[tuple[str, int, int], ...], str]] = {}

_CSP_HTML = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-eval' 'wasm-unsafe-eval' blob:; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self' data: blob:; "
    "worker-src 'self' blob:; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)


def _require_asgi_deps() -> dict[str, Any]:
    """Lazily import ASGI runtime dependencies so core `--no-deps` installs stay zero-dep."""
    try:
        import anyio
        from starlette.applications import Starlette
        from starlette.background import BackgroundTask
        from starlette.requests import Request
        from starlette.responses import (
            FileResponse,
            JSONResponse,
            PlainTextResponse,
            Response,
            StreamingResponse,
        )
        from starlette.routing import Route
        import uvicorn
    except ImportError as exc:
        raise RuntimeError(
            "OPT_SP server requires 'starlette' and 'uvicorn'. "
            "Install them with: pip install starlette uvicorn"
        ) from exc
    return {
        "anyio": anyio,
        "Starlette": Starlette,
        "BackgroundTask": BackgroundTask,
        "Request": Request,
        "FileResponse": FileResponse,
        "JSONResponse": JSONResponse,
        "PlainTextResponse": PlainTextResponse,
        "Response": Response,
        "StreamingResponse": StreamingResponse,
        "Route": Route,
        "uvicorn": uvicorn,
    }


def _document_path() -> Path | None:
    """Return the Markdown file behind ``/docs``, if this installation has one.

    A checkout keeps the document at the repository root. An installed wheel
    cannot ship the root file, so ``tools/build_static.py`` copies it next to
    the static pages; prefer the checkout copy so an edit never serves a stale
    build.
    """
    candidates = (
        Path(__file__).resolve().parents[2] / _DOCUMENT,
        Path(static_dir()) / _DOCUMENT,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _render_documentation() -> tuple[str, str]:
    """Render ``documentation.md`` to ``(body, table of contents)``.

    The result is cached against the file's modification time: the page is
    re-read only when the document changes, so browsing costs one render.
    """
    global _DOCUMENT_CACHE

    path = _document_path()
    if path is None:
        return _DOCUMENT_MISSING, ""
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        if _DOCUMENT_CACHE is not None and _DOCUMENT_CACHE[0] == key:
            return _DOCUMENT_CACHE[1]
        source = path.read_text(encoding="utf-8")
    except OSError:
        return _DOCUMENT_MISSING, ""

    body, toc = markdown_doc.render_document(source)
    rendered = (body, markdown_doc.render_toc(toc))
    _DOCUMENT_CACHE = (key, rendered)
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


def _load_page_template(root: Path, filename: str) -> str:
    """Expand static HTML includes with mtime-based invalidation.

    Leaves ``__OPT_SP_CONTROL_TOKEN__`` and ``{{doc_*}}`` placeholders intact
    so per-request authorization tokens and dynamic docs never leak across
    cached responses.
    """
    cache_key = (str(root), filename)
    with _PAGE_CACHE_LOCK:
        cached = _PAGE_CACHE.get(cache_key)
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
    # Includes first: {{back_link}} lives inside partials/app-header.html.
    for _ in range(_MAX_INCLUDE_PASSES):
        text, replaced = _INCLUDE_RE.subn(
            lambda match: _read_partial_with_stat(root, match.group(1), deps),
            text,
        )
        if not replaced:
            break
    back_link = "" if filename in _NO_BACK_LINK else _BACK_LINK
    text = text.replace("{{back_link}}", back_link)
    text = text.replace(
        "{{page_title}}",
        html.escape(_PAGE_TITLES.get(filename, _DEFAULT_PAGE_TITLE)),
    )
    dep_tuple = tuple(dict.fromkeys(deps))
    with _PAGE_CACHE_LOCK:
        _PAGE_CACHE[cache_key] = (dep_tuple, text)
    return text


def _render_page(
    filename: str,
    *,
    stop_token: str | None,
    direct_local: bool,
) -> bytes:
    """Render a controlled HTML page with per-request token injection."""
    root = Path(static_dir())
    text = _load_page_template(root, filename)
    control_token = (stop_token or "") if direct_local else ""
    text = text.replace("__OPT_SP_CONTROL_TOKEN__", control_token)
    if filename in _DOCUMENTED_PAGES:
        body, toc = _render_documentation()
        doc_slots = {"{{doc_body}}": body, "{{doc_toc}}": toc}
        text = _DOC_PLACEHOLDER_RE.sub(lambda match: doc_slots[match.group(0)], text)
    return text.encode("utf-8")


def _normalize_host_header(raw_host: str) -> tuple[str, int | None] | None:
    text = raw_host.strip()
    if not text or any(ch in text for ch in ("/", "\\", "@", " ", "\t")):
        return None
    try:
        parsed = urlsplit(f"http://{text}")
        port = parsed.port
    except ValueError:
        return None
    if not parsed.hostname or parsed.path or parsed.query or parsed.fragment:
        return None
    return parsed.hostname.lower(), port


def _path_has_disallowed_component(path: Path, root: Path) -> bool:
    try:
        rel = path.relative_to(root)
    except ValueError:
        return True
    return any(part.startswith(".") or part in _IGNORED_DIRECTORIES for part in rel.parts)


def _content_type_mime(headers: Any) -> str:
    raw = headers.get("content-type") or ""
    return raw.split(";", 1)[0].strip().lower()


def _guess_static_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _STATIC_MIME_OVERRIDES:
        return _STATIC_MIME_OVERRIDES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _header_values(scope: dict[str, Any], name_lower: bytes) -> list[str]:
    return [
        value.decode("latin-1")
        for key, value in (scope.get("headers") or ())
        if key == name_lower
    ]


def _first_header(scope: dict[str, Any], name_lower: bytes) -> str:
    for key, value in scope.get("headers") or ():
        if key == name_lower:
            return value.decode("latin-1")
    return ""


def _client_host_from_scope(scope: dict[str, Any]) -> str:
    client = scope.get("client")
    if not client:
        return ""
    return str(client[0])


def _is_direct_local_scope(scope: dict[str, Any], ctx: _RuntimeContext) -> bool:
    """True only for direct loopback clients (not reverse-proxied requests)."""
    if not is_loopback(_client_host_from_scope(scope)):
        return False
    for header in _FORWARDED_HEADERS:
        if _first_header(scope, header.lower().encode("ascii")):
            return False
    host_info = _normalize_host_header(_first_header(scope, b"host"))
    if host_info is None:
        return False
    hostname, _port = host_info
    return (hostname == "localhost" or is_loopback(hostname)) and hostname not in ctx.proxy_hosts


def _same_origin_error(scope: dict[str, Any], ctx: _RuntimeContext) -> str | None:
    sec_fetch_site = _first_header(scope, b"sec-fetch-site").strip().lower()
    if sec_fetch_site and sec_fetch_site not in ("same-origin", "none"):
        return "Cross-site requests are disallowed."
    origin = _first_header(scope, b"origin").strip()
    if origin:
        try:
            parsed_origin = urlsplit(origin)
            origin_port = parsed_origin.port
        except ValueError:
            return "Invalid Origin header."
        origin_host = (parsed_origin.hostname or "").lower()
        host_info = _normalize_host_header(_first_header(scope, b"host"))
        if (
            parsed_origin.scheme.lower() not in ("http", "https")
            or not origin_host
            or host_info is None
        ):
            return "Cross-origin requests are disallowed."
        req_host, req_port = host_info
        origin_scheme = parsed_origin.scheme.lower()
        default_origin_port = 443 if origin_scheme == "https" else 80
        eff_origin_port = origin_port or default_origin_port
        if req_host == "localhost" or is_loopback(req_host) or req_host not in ctx.proxy_hosts:
            eff_req_port = req_port or ctx.server_port
        else:
            eff_req_port = req_port or default_origin_port
        if origin_host != req_host or eff_origin_port != eff_req_port:
            return "Cross-origin requests are disallowed."
    return None


@dataclass
class _RuntimeContext:
    project_root: Path
    project_files_enabled: bool
    stop_token: str | None
    allowed_hosts: frozenset[str]
    proxy_hosts: frozenset[str]
    llm_config: LLMConfig | dict[str, Any] | None
    llm_bucket: TokenBucket
    sync_gate: Gate
    chat_gate: Gate
    server_port: int
    local_ai: LocalAIManager | None = None
    max_concurrent_requests: int = _MAX_CONCURRENT_REQUESTS
    active_requests: int = 0
    uvicorn_server: Any = None


async def _send_raw_json(
    send: Any,
    status: int,
    payload: dict[str, Any],
    *,
    close_connection: bool = False,
) -> None:
    body = json.dumps(payload).encode("utf-8")
    headers = [
        (b"content-type", b"application/json; charset=utf-8"),
        (b"content-length", str(len(body)).encode("ascii")),
        (b"cache-control", b"no-store"),
        (b"x-content-type-options", b"nosniff"),
        (b"x-frame-options", b"DENY"),
        (b"referrer-policy", b"same-origin"),
    ]
    if close_connection:
        headers.append((b"connection", b"close"))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class _ConcurrencyLimitMiddleware:
    """Pure ASGI concurrency guard returning 503 immediately when saturated."""

    def __init__(self, app: Any, ctx: _RuntimeContext) -> None:
        self.app = app
        self.ctx = ctx

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if self.ctx.active_requests >= self.ctx.max_concurrent_requests:
            await _send_raw_json(
                send,
                503,
                {"ok": False, "error": "server_overloaded"},
                close_connection=True,
            )
            return
        self.ctx.active_requests += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.ctx.active_requests = max(0, self.ctx.active_requests - 1)


def _request_may_have_body(scope: dict[str, Any]) -> bool:
    method = (scope.get("method") or "GET").upper()
    if method in ("GET", "HEAD", "OPTIONS", "TRACE"):
        return False
    if _header_values(scope, b"transfer-encoding"):
        return True
    cl_vals = _header_values(scope, b"content-length")
    if not cl_vals:
        return False
    try:
        return int(cl_vals[0].strip()) > 0
    except ValueError:
        return False


async def _drain_receive_bounded(
    receive: Any,
    *,
    max_bytes: int = 262_144,
    total_timeout: float = 0.15,
    chunk_timeout: float = 0.05,
) -> None:
    """Best-effort bounded body drain before early responses/closes (RFC 9112 §9.6)."""
    drained = 0
    deadline = time.monotonic() + total_timeout
    while drained < max_bytes:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            msg = await asyncio.wait_for(
                receive(),
                timeout=min(chunk_timeout, remaining),
            )
        except (asyncio.TimeoutError, OSError):
            break
        if msg.get("type") != "http.request":
            break
        drained += len(msg.get("body") or b"")
        if not msg.get("more_body", False):
            break


class _SecurityMiddleware:
    """Pure ASGI host, framing, Same-Origin, and security-header middleware."""

    def __init__(self, app: Any, ctx: _RuntimeContext) -> None:
        self.app = app
        self.ctx = ctx

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        if _header_values(scope, b"transfer-encoding"):
            await _send_raw_json(
                send,
                400,
                {"error": "Transfer-Encoding is not supported."},
                close_connection=True,
            )
            return
        if len(_header_values(scope, b"content-length")) > 1:
            await _send_raw_json(
                send,
                400,
                {"error": "Duplicate Content-Length header."},
                close_connection=True,
            )
            return
        host_values = _header_values(scope, b"host")
        if len(host_values) > 1:
            await _send_raw_json(
                send,
                400,
                {"error": "Duplicate Host header."},
                close_connection=True,
            )
            return
        raw_host = host_values[0] if host_values else ""
        parsed_host = _normalize_host_header(raw_host)
        if parsed_host is None:
            if _request_may_have_body(scope):
                await _drain_receive_bounded(receive)
            await _send_raw_json(send, 403, {"error": "Invalid or missing Host header."})
            return
        hostname, _port = parsed_host
        if not (
            hostname == "localhost"
            or is_loopback(hostname)
            or hostname in self.ctx.allowed_hosts
        ):
            if _request_may_have_body(scope):
                await _drain_receive_bounded(receive)
            await _send_raw_json(send, 403, {"error": f"Host {hostname!r} is not allowed."})
            return

        method = (scope.get("method") or "GET").upper()
        req_path = scope.get("path") or "/"
        needs_same_origin = method == "POST" or req_path.startswith(("/api/", "/__opt_sp/"))
        if needs_same_origin:
            origin_err = _same_origin_error(scope, self.ctx)
            if origin_err is not None:
                if _request_may_have_body(scope):
                    await _drain_receive_bounded(receive)
                await _send_raw_json(send, 403, {"error": origin_err})
                return

        # Match prior handler behavior: HEAD on /api/* or /__opt_sp/* returns 405.
        if method == "HEAD" and req_path.startswith(("/api/", "/__opt_sp/")):
            await send({
                "type": "http.response.start",
                "status": 405,
                "headers": [
                    (b"content-length", b"0"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"same-origin"),
                ],
            })
            await send({"type": "http.response.body", "body": b""})
            return

        body_drained = not _request_may_have_body(scope)

        async def wrapped_receive() -> dict[str, Any]:
            nonlocal body_drained
            msg = await receive()
            msg_type = msg.get("type")
            if msg_type == "http.request" and not msg.get("more_body", False):
                body_drained = True
            elif msg_type == "http.disconnect":
                body_drained = True
            return msg

        async def send_with_security_headers(message: dict[str, Any]) -> None:
            nonlocal body_drained
            if message.get("type") == "http.response.start":
                if not body_drained and not scope.get("_opt_sp_body_drained"):
                    body_drained = True
                    await _drain_receive_bounded(wrapped_receive)
                headers = list(message.get("headers") or ())
                existing = {k.lower() for k, _ in headers}
                if req_path.startswith(("/js/", "/css/", "/wasm/")) and b"cache-control" not in existing:
                    headers.append((b"cache-control", b"no-cache"))
                    existing.add(b"cache-control")
                content_type = ""
                for k, v in headers:
                    if k.lower() == b"content-type":
                        content_type = v.decode("latin-1").lower()
                        break
                if (
                    b"content-security-policy" not in existing
                    and (
                        content_type.startswith("text/html")
                        or req_path.lower().endswith((".html", ".htm"))
                    )
                ):
                    headers.append((b"content-security-policy", _CSP_HTML.encode("ascii")))
                if b"x-content-type-options" not in existing:
                    headers.append((b"x-content-type-options", b"nosniff"))
                if b"x-frame-options" not in existing:
                    headers.append((b"x-frame-options", b"DENY"))
                if b"referrer-policy" not in existing:
                    headers.append((b"referrer-policy", b"same-origin"))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, wrapped_receive, send_with_security_headers)


def _create_asgi_app(
    ctx: _RuntimeContext,
    *,
    ready_file: Path | None = None,
    started_event: Event | None = None,
) -> Any:
    deps = _require_asgi_deps()
    anyio = deps["anyio"]
    Starlette = deps["Starlette"]
    BackgroundTask = deps["BackgroundTask"]
    Request = deps["Request"]
    FileResponse = deps["FileResponse"]
    JSONResponse = deps["JSONResponse"]
    PlainTextResponse = deps["PlainTextResponse"]
    Response = deps["Response"]
    StreamingResponse = deps["StreamingResponse"]
    Route = deps["Route"]

    def json_resp(
        payload: dict[str, Any],
        status_code: int = 200,
        *,
        close_connection: bool = False,
    ) -> Any:
        headers = {"Cache-Control": "no-store"}
        if close_connection:
            headers["Connection"] = "close"
        return JSONResponse(payload, status_code=status_code, headers=headers)

    def local_only_error(request: Any) -> Any | None:
        if is_loopback(_client_host_from_scope(request.scope)):
            return None
        return json_resp({"error": "This endpoint is only available locally."}, 403)

    def authorized_control(request: Any) -> bool:
        if not _is_direct_local_scope(request.scope, ctx):
            return False
        auth = request.headers.get("authorization", "")
        if not auth.startswith("Bearer "):
            return False
        provided_token = auth[len("Bearer "):]
        return ctx.stop_token is not None and hmac.compare_digest(provided_token, ctx.stop_token)

    def project_files_allowed(request: Any) -> bool:
        return ctx.project_files_enabled and _is_direct_local_scope(request.scope, ctx)

    def resolve_request_llm_with_source(
        request: Any,
        *,
        redact_private_base_url: bool = False,
        touch_sidecar: bool = True,
    ) -> tuple[LLMConfig, bool]:
        direct_local = _is_direct_local_scope(request.scope, ctx)
        config = resolve_config(
            ctx.llm_config,
            request.headers,
            allow_host_key=direct_local,
            allow_private_custom_urls=direct_local,
            redact_private_base_url=redact_private_base_url and not direct_local,
        )
        # Explicit external endpoint or configured API key always wins over the
        # managed local 4B sidecar, and remote/proxied callers never touch host VRAM.
        has_header_base = bool((request.headers.get(HEADER_BASE_URL) or "").strip())
        has_header_key = bool((request.headers.get(HEADER_KEY) or "").strip())
        if (
            direct_local
            and not has_header_base
            and not has_header_key
            and not config.api_key
            and ctx.local_ai is not None
        ):
            sidecar = ctx.local_ai.active_endpoint(touch=touch_sidecar)
            if sidecar is not None:
                sidecar_url, sidecar_key, sidecar_model = sidecar
                header_model = (request.headers.get(HEADER_MODEL) or "").strip()
                config = replace(
                    config,
                    base_url=sidecar_url,
                    api_key=sidecar_key,
                    model=header_model or sidecar_model,
                    allow_private_ips=True,
                    custom_base_url=True,
                )
                return config, True
        return config, False

    def resolve_request_llm(request: Any, *, redact_private_base_url: bool = False) -> LLMConfig:
        config, _ = resolve_request_llm_with_source(
            request,
            redact_private_base_url=redact_private_base_url,
            touch_sidecar=True,
        )
        return config

    def local_ai_public_status(direct_local: bool) -> dict[str, Any]:
        if direct_local and ctx.local_ai is not None:
            return ctx.local_ai.status_dict()
        return {
            "state": "unavailable",
            "configured": False,
            "reason": "local_only" if not direct_local else "not_configured",
            "model_name": None,
            "ctx_size": None,
            "idle_timeout": None,
            "port": None,
            "error": None,
            "error_code": None,
            "stderr_tail": [],
            "starter_model": DEFAULT_STARTER_MODEL,
            "can_provision": False,
            "provisioning": None,
        }

    def llm_error_resp(error: LLMError) -> Any:
        detail: dict[str, Any] = {"ok": False, "error": error.code}
        if error.message:
            detail["message"] = error.message
        if error.retry_after is not None:
            detail["retry_after"] = error.retry_after
        detail.update(error.details)
        return json_resp(detail, _LLM_STATUS.get(error.code, 502))

    async def read_body_bounded(
        request: Any,
        *,
        max_bytes: int,
        allow_empty: bool = False,
        bad_size_payload: dict[str, Any],
        too_large_payload: dict[str, Any],
    ) -> tuple[bytes | None, Any | None]:
        raw_cl = request.headers.get("content-length")
        if raw_cl is None:
            if not allow_empty:
                return None, json_resp(bad_size_payload, 400)
            expected_len = 0
        else:
            try:
                expected_len = int(raw_cl)
            except ValueError:
                return None, json_resp(bad_size_payload, 400)
        if expected_len < 0 or expected_len > max_bytes:
            # Drain a bounded slice of any already-in-flight body bytes before
            # returning 413 + Connection: close so macOS/Windows peers writing
            # moderately oversized bodies receive a clean FIN instead of TCP RST
            # (RFC 9112 §9.6), while header-only oversized requests still finish
            # in ~50 ms (well under 0.5s).
            if expected_len > max_bytes:
                drain_limit = 256 * 1024
                drain_deadline = time.monotonic() + 0.15
                drained = 0
                stream_it = request.stream()
                while drained < drain_limit:
                    remaining = drain_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        chunk = await asyncio.wait_for(
                            stream_it.__anext__(),
                            timeout=min(0.05, remaining),
                        )
                    except (asyncio.TimeoutError, StopAsyncIteration, OSError):
                        break
                    if not chunk:
                        break
                    drained += len(chunk)
            request.scope["_opt_sp_body_drained"] = True
            return None, json_resp(too_large_payload, 413, close_connection=True)
        if expected_len == 0 and allow_empty:
            return b"", None

        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                request.scope["_opt_sp_body_drained"] = True
                return None, json_resp(too_large_payload, 413, close_connection=True)
            chunks.append(chunk)
        return b"".join(chunks), None

    def _list_project_files_sync() -> dict[str, Any]:
        files = []
        for directory, subdirectories, filenames in os.walk(ctx.project_root):
            subdirectories[:] = sorted(
                name
                for name in subdirectories
                if name not in _IGNORED_DIRECTORIES and not name.startswith(".")
            )
            parent = Path(directory)
            for filename in filenames:
                if filename.startswith("."):
                    continue
                path = parent / filename
                mode = _SOURCE_MODES.get(path.suffix.lower())
                if mode is None or path.is_symlink():
                    continue
                try:
                    resolved = path.resolve(strict=True)
                    if not resolved.is_relative_to(ctx.project_root):
                        continue
                    if resolved.stat().st_size > _MAX_SOURCE_FILE_SIZE:
                        continue
                except OSError:
                    continue
                files.append({
                    "path": path.relative_to(ctx.project_root).as_posix(),
                    "mode": mode,
                })
        files.sort(key=lambda item: (item["path"].casefold(), item["path"]))
        return {
            "root": ctx.project_root.name or str(ctx.project_root),
            "files": files,
        }

    def _read_project_file_sync(relative_path: str) -> tuple[int, dict[str, Any]]:
        if not relative_path or "\\" in relative_path or "\0" in relative_path:
            return 400, {"error": "Invalid project file path."}
        candidate = ctx.project_root / relative_path
        try:
            path = candidate.resolve(strict=True)
            if not path.is_relative_to(ctx.project_root) or not path.is_file():
                return 404, {"error": "Project file not found."}
            if _path_has_disallowed_component(path, ctx.project_root):
                return 403, {"error": "Access to hidden or ignored directories is disallowed."}
            mode = _SOURCE_MODES.get(path.suffix.lower())
            if mode is None:
                return 415, {"error": "Unsupported project file type."}
            if path.stat().st_size > _MAX_SOURCE_FILE_SIZE:
                return 413, {"error": "Project file is larger than 1 MiB."}
            code = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return 404, {"error": "Project file not found."}
        except (OSError, UnicodeError, ValueError):
            return 400, {"error": "Could not read the project file as UTF-8 text."}
        return 200, {
            "path": path.relative_to(ctx.project_root).as_posix(),
            "mode": mode,
            "code": code,
        }

    async def parse_source_payload(request: Any) -> tuple[tuple[str, bytes] | None, Any | None]:
        if _content_type_mime(request.headers) != "application/json":
            return None, json_resp({"error": "Expected a JSON request."}, 415)
        raw, err = await read_body_bounded(
            request,
            max_bytes=_MAX_SOURCE_FILE_SIZE + 8192,
            bad_size_payload={"error": "Invalid request size."},
            too_large_payload={"error": "Request is too large."},
        )
        if err is not None:
            return None, err
        assert raw is not None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return None, json_resp({"error": "Invalid JSON request."}, 400)
        if not isinstance(payload, dict):
            return None, json_resp({"error": "Invalid project file request."}, 400)
        relative_path = payload.get("path")
        code = payload.get("code")
        if not isinstance(relative_path, str) or not isinstance(code, str):
            return None, json_resp({"error": "A project path and source text are required."}, 400)
        try:
            encoded = code.encode("utf-8")
        except UnicodeError:
            return None, json_resp({"error": "Source text must be valid UTF-8."}, 400)
        if len(encoded) > _MAX_SOURCE_FILE_SIZE:
            return None, json_resp({"error": "Edited source is larger than 1 MiB."}, 413)
        relative = Path(relative_path)
        if (
            not relative_path
            or relative.is_absolute()
            or bool(relative.drive)
            or ":" in relative_path
            or relative_path.startswith("/")
            or ".." in relative.parts
            or "\\" in relative_path
            or "\0" in relative_path
        ):
            return None, json_resp({"error": "Invalid project file path."}, 400)
        return (relative_path, encoded), None

    def _overwrite_project_file_sync(
        relative_path: str,
        encoded: bytes,
    ) -> tuple[int, dict[str, Any]]:
        candidate = ctx.project_root / relative_path
        try:
            if candidate.is_symlink():
                return 404, {"error": "Project file not found."}
            path = candidate.resolve(strict=True)
            if not path.is_relative_to(ctx.project_root) or not path.is_file():
                return 404, {"error": "Project file not found."}
            if _path_has_disallowed_component(path, ctx.project_root):
                return 403, {"error": "Overwriting files in hidden or ignored directories is disallowed."}
            if path.suffix.lower() not in _SOURCE_MODES:
                return 415, {"error": "Unsupported project file type."}
            if path.stat().st_size > _MAX_SOURCE_FILE_SIZE:
                return 413, {"error": "Project file is larger than 1 MiB."}

            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.",
                dir=path.parent,
            )
            try:
                with os.fdopen(descriptor, "wb") as output:
                    output.write(encoded)
                    output.flush()
                    os.fsync(output.fileno())
                os.chmod(temporary_name, stat.S_IMODE(path.stat().st_mode))
                os.replace(temporary_name, path)
            except BaseException:
                Path(temporary_name).unlink(missing_ok=True)
                raise
        except FileNotFoundError:
            return 404, {"error": "Project file not found."}
        except (OSError, ValueError):
            return 500, {"error": "Could not overwrite the project file."}
        return 200, {
            "path": path.relative_to(ctx.project_root).as_posix(),
            "message": "Project file overwritten.",
        }

    def _create_project_file_sync(
        relative_path: str,
        encoded: bytes,
    ) -> tuple[int, dict[str, Any]]:
        relative = Path(relative_path)
        if relative.suffix.lower() not in _SOURCE_MODES:
            return 415, {"error": "Unsupported project file type."}
        candidate = ctx.project_root / relative_path
        try:
            parent = candidate.parent.resolve(strict=True)
        except (OSError, ValueError):
            return 404, {"error": "Project folder not found."}
        if not parent.is_relative_to(ctx.project_root) or not parent.is_dir():
            return 404, {"error": "Project folder not found."}

        target = parent / candidate.name
        if _path_has_disallowed_component(target, ctx.project_root):
            return 403, {"error": "Creating files in hidden or ignored directories is disallowed."}
        exists = {"error": "exists", "message": f"{relative_path} already exists."}
        if target.exists() or target.is_symlink():
            return 409, exists
        try:
            with open(target, "xb") as output:
                output.write(encoded)
                output.flush()
                os.fsync(output.fileno())
        except FileExistsError:
            return 409, exists
        except OSError:
            return 500, {"error": "Could not create the project file."}
        return 201, {
            "path": target.relative_to(ctx.project_root).as_posix(),
            "mode": _SOURCE_MODES[target.suffix.lower()],
            "message": "Project file created.",
        }

    async def read_chat_payload(request: Any) -> tuple[dict[str, Any] | None, Any | None]:
        err_local = local_only_error(request)
        if err_local is not None:
            return None, err_local
        raw, err = await read_body_bounded(
            request,
            max_bytes=_MAX_CHAT_REQUEST,
            bad_size_payload={"ok": False, "error": "bad_request_size"},
            too_large_payload={"ok": False, "error": "input_too_large"},
        )
        if err is not None:
            return None, err
        if _content_type_mime(request.headers) != "application/json":
            return None, json_resp({"ok": False, "error": "expected_json"}, 415)
        assert raw is not None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return None, json_resp({"ok": False, "error": "invalid_json"}, 400)
        if not isinstance(payload, dict):
            return None, json_resp({"ok": False, "error": "invalid_json"}, 400)
        extra = set(payload) - {"messages", "page", "context"}
        if extra:
            return None, json_resp(
                {
                    "ok": False,
                    "error": "unknown_field",
                    "message": f"unsupported fields: {', '.join(sorted(extra))}",
                },
                400,
            )
        return payload, None

    # ---- Route handlers ----------------------------------------------------

    async def ep_status(request: Any) -> Any:
        if not authorized_control(request):
            return json_resp({"error": "Server control is not authorized."}, 403)
        return json_resp({"pid": os.getpid(), "port": ctx.server_port})

    async def ep_health(request: Any) -> Any:
        if not _is_direct_local_scope(request.scope, ctx):
            return json_resp({"error": "Health information is only available locally."}, 403)
        root = Path(static_dir())
        checks = {
            "pyodide_js": (root / "pyodide" / "pyodide.js").is_file(),
            "python_stdlib": (root / "pyodide" / "python_stdlib.zip").is_file(),
            "spacelang_pkg": (root / "spacelang_pkg" / "manifest.json").is_file(),
            "studio_page": (root / "studio.html").is_file(),
        }
        wasm_vm = (
            (root / "wasm" / "spacelang_vm.mjs").is_file()
            and (root / "wasm" / "spacelang_vm.wasm").is_file()
        )
        ok = all(checks.values())
        return json_resp({
            "ok": ok,
            "checks": checks,
            "wasm_vm": wasm_vm,
            "hint": None if ok else "Run: python tools/build_static.py",
        })

    async def ep_stop(request: Any) -> Any:
        if not authorized_control(request):
            return json_resp({"error": "Server control is not authorized."}, 403)

        def _trigger_exit() -> None:
            if ctx.uvicorn_server is not None:
                ctx.uvicorn_server.should_exit = True

        return JSONResponse(
            {"message": "OPT_SP server is stopping."},
            status_code=202,
            headers={"Cache-Control": "no-store"},
            background=BackgroundTask(_trigger_exit),
        )

    async def ep_project_files(request: Any) -> Any:
        if not project_files_allowed(request):
            return json_resp({"error": "Project file browsing is disabled."}, 403)
        result = await anyio.to_thread.run_sync(_list_project_files_sync)
        return json_resp(result)

    async def ep_project_file_get(request: Any) -> Any:
        if not project_files_allowed(request):
            return json_resp({"error": "Project file browsing is disabled."}, 403)
        rel_path = request.query_params.get("path", "")
        status_code, payload = await anyio.to_thread.run_sync(_read_project_file_sync, rel_path)
        return json_resp(payload, status_code)

    async def ep_project_file_overwrite(request: Any) -> Any:
        if not project_files_allowed(request):
            return json_resp({"error": "Project file browsing is disabled."}, 403)
        if not _is_direct_local_scope(request.scope, ctx):
            return json_resp({"error": "Project files can only be overwritten locally."}, 403)
        parsed, err = await parse_source_payload(request)
        if err is not None:
            return err
        assert parsed is not None
        status_code, payload = await anyio.to_thread.run_sync(
            _overwrite_project_file_sync,
            parsed[0],
            parsed[1],
        )
        return json_resp(payload, status_code)

    async def ep_project_file_create(request: Any) -> Any:
        if not project_files_allowed(request):
            return json_resp({"error": "Project file browsing is disabled."}, 403)
        if not _is_direct_local_scope(request.scope, ctx):
            return json_resp({"error": "Project files can only be created locally."}, 403)
        parsed, err = await parse_source_payload(request)
        if err is not None:
            return err
        assert parsed is not None
        status_code, payload = await anyio.to_thread.run_sync(
            _create_project_file_sync,
            parsed[0],
            parsed[1],
        )
        return json_resp(payload, status_code)

    async def ep_compile_py(request: Any) -> Any:
        if not _is_direct_local_scope(request.scope, ctx):
            return json_resp({"ok": False, "texts": {}, "error": "local_only"}, 403)
        if _content_type_mime(request.headers) != "application/json":
            return json_resp({"ok": False, "texts": {}, "error": "expected_json"}, 415)
        raw, err = await read_body_bounded(
            request,
            max_bytes=_MAX_SOURCE_FILE_SIZE + 8192,
            bad_size_payload={"ok": False, "texts": {}, "error": "bad_request_size"},
            too_large_payload={"ok": False, "texts": {}, "error": "input_too_large"},
        )
        if err is not None:
            return err
        assert raw is not None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return json_resp({"ok": False, "texts": {}, "error": "invalid_json"}, 400)
        if not isinstance(payload, dict):
            return json_resp({"ok": False, "texts": {}, "error": "invalid_json"}, 400)
        extra = set(payload) - {"source"}
        if extra:
            return json_resp(
                {
                    "ok": False,
                    "texts": {},
                    "error": f"unsupported fields: {', '.join(sorted(extra))}",
                },
                400,
            )
        source = payload.get("source")
        if not isinstance(source, str):
            return json_resp({"ok": False, "texts": {}, "error": "source must be a string"}, 400)
        try:
            encoded = source.encode("utf-8")
        except UnicodeError:
            return json_resp(
                {"ok": False, "texts": {}, "error": "source must be valid UTF-8"},
                400,
            )
        if len(encoded) > _MAX_SOURCE_FILE_SIZE:
            return json_resp({"ok": False, "texts": {}, "error": "input_too_large"}, 413)
        result = await anyio.to_thread.run_sync(web_bridge.convert, source, "py")
        return json_resp(result)

    async def ep_llm_status(request: Any) -> Any:
        err_local = local_only_error(request)
        if err_local is not None:
            return err_local
        direct_local = _is_direct_local_scope(request.scope, ctx)
        try:
            config, using_local_ai = resolve_request_llm_with_source(
                request,
                redact_private_base_url=not direct_local,
                touch_sidecar=False,
            )
        except LLMError as error:
            return json_resp({"ok": False, "error": error.code, "message": error.message}, 400)
        if direct_local:
            if using_local_ai:
                payload = llm_status(config, ctx.llm_config, key_source_override="local_ai")
            else:
                supplied_key = request.headers.get(HEADER_KEY)
                override = "header" if supplied_key and config.api_key == supplied_key else None
                payload = llm_status(config, ctx.llm_config, key_source_override=override)
        else:
            ks = "header" if config.api_key else "none"
            payload = llm_status(config, None, key_source_override=ks)
        payload["local_ai"] = local_ai_public_status(direct_local)
        return json_resp(payload)

    async def ep_local_ai_start(request: Any) -> Any:
        if not authorized_control(request):
            return json_resp({"ok": False, "error": "Server control is not authorized."}, 403)
        if ctx.local_ai is None or not ctx.local_ai.configured:
            status_obj = local_ai_public_status(True)
            return json_resp(
                {
                    "ok": False,
                    "error": "local_ai_unavailable",
                    "message": (
                        "Local 4B AI is not configured. Provide --local-ai-model "
                        "(e.g. Qwen3.5-4B Q4_K_M GGUF) and ensure llama-server is available."
                    ),
                    "local_ai": status_obj,
                },
                400,
            )
        status_obj = await anyio.to_thread.run_sync(ctx.local_ai.start_async)
        if status_obj["state"] == "error":
            return json_resp(
                {
                    "ok": False,
                    "error": "local_ai_failed",
                    "message": status_obj.get("error") or "Local 4B AI failed to start.",
                    "local_ai": status_obj,
                },
                502,
            )
        code = 200 if status_obj["state"] == "ready" else 202
        return json_resp({"ok": True, "local_ai": status_obj}, code)

    async def ep_local_ai_stop(request: Any) -> Any:
        if not authorized_control(request):
            return json_resp({"ok": False, "error": "Server control is not authorized."}, 403)
        if ctx.local_ai is None:
            return json_resp({"ok": True, "local_ai": local_ai_public_status(True)})
        status_obj = await anyio.to_thread.run_sync(ctx.local_ai.stop)
        return json_resp({"ok": True, "local_ai": status_obj})

    async def ep_local_ai_provision(request: Any) -> Any:
        if not authorized_control(request):
            return json_resp({"ok": False, "error": "Server control is not authorized."}, 403)
        if ctx.local_ai is None:
            return json_resp(
                {
                    "ok": False,
                    "error": "local_ai_unavailable",
                    "message": "Local 4B AI manager is unavailable on this server.",
                    "local_ai": local_ai_public_status(True),
                },
                400,
            )
        # Never accept paths, model URLs, or CLI overrides from HTTP request bodies.
        status_obj = await anyio.to_thread.run_sync(ctx.local_ai.start_provision_async)
        if status_obj["state"] == "error":
            return json_resp(
                {
                    "ok": False,
                    "error": status_obj.get("error_code") or "local_ai_provision_failed",
                    "message": status_obj.get("error") or "Local 4B AI setup failed.",
                    "local_ai": status_obj,
                },
                502,
            )
        code = 200 if status_obj["state"] == "ready" else 202
        return json_resp({"ok": True, "local_ai": status_obj}, code)

    async def ep_local_ai_provision_cancel(request: Any) -> Any:
        if not authorized_control(request):
            return json_resp({"ok": False, "error": "Server control is not authorized."}, 403)
        if ctx.local_ai is None:
            return json_resp({"ok": True, "local_ai": local_ai_public_status(True)})
        status_obj = await anyio.to_thread.run_sync(ctx.local_ai.cancel_provision)
        return json_resp({"ok": True, "local_ai": status_obj})

    async def ep_llm_test(request: Any) -> Any:
        err_local = local_only_error(request)
        if err_local is not None:
            return err_local
        if _content_type_mime(request.headers) != "application/json":
            return json_resp({"ok": False, "error": "expected_json"}, 415)
        _raw, err = await read_body_bounded(
            request,
            max_bytes=_MAX_LLM_REQUEST,
            allow_empty=True,
            bad_size_payload={"ok": False, "error": "bad_request_size"},
            too_large_payload={"ok": False, "error": "input_too_large"},
        )
        if err is not None:
            return err
        try:
            config = resolve_request_llm(request)
            result = await anyio.to_thread.run_sync(
                lambda: test_llm_connection(
                    config,
                    bucket=ctx.llm_bucket,
                    gate=ctx.chat_gate,
                )
            )
        except LLMError as error:
            return llm_error_resp(error)
        return json_resp(result)

    async def ep_refine_py(request: Any) -> Any:
        err_local = local_only_error(request)
        if err_local is not None:
            return err_local
        raw, err = await read_body_bounded(
            request,
            max_bytes=_MAX_LLM_REQUEST,
            bad_size_payload={"ok": False, "error": "bad_request_size"},
            too_large_payload={"ok": False, "error": "input_too_large"},
        )
        if err is not None:
            return err
        if _content_type_mime(request.headers) != "application/json":
            return json_resp({"ok": False, "error": "expected_json"}, 415)
        assert raw is not None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return json_resp({"ok": False, "error": "invalid_json"}, 400)
        if not isinstance(payload, dict):
            return json_resp({"ok": False, "error": "invalid_json"}, 400)
        if "sp" in payload:
            return json_resp(
                {
                    "ok": False,
                    "error": "sp_not_allowed",
                    "message": "The encoded program is never sent to the model.",
                },
                400,
            )
        extra = set(payload) - {"py", "spasm", "src_kind", "verify_mode"}
        if extra:
            return json_resp(
                {
                    "ok": False,
                    "error": "unknown_field",
                    "message": f"unsupported fields: {', '.join(sorted(extra))}",
                },
                400,
            )
        py_src = payload.get("py")
        spasm_src = payload.get("spasm")
        verify_mode = payload.get("verify_mode")
        if verify_mode is not None and verify_mode not in VERIFY_MODES:
            return json_resp(
                {
                    "ok": False,
                    "error": "bad_config",
                    "message": f"verify_mode must be one of: {', '.join(VERIFY_MODES)}",
                },
                400,
            )
        if not isinstance(py_src, str) or not isinstance(spasm_src, str):
            return json_resp({"ok": False, "error": "py_and_spasm_required"}, 400)

        try:
            config = resolve_request_llm(request)
            result = await anyio.to_thread.run_sync(
                lambda: refine_py(
                    config,
                    py_src,
                    spasm_src,
                    bucket=ctx.llm_bucket,
                    gate=ctx.sync_gate,
                    verify_mode=verify_mode,
                )
            )
        except LLMError as error:
            return llm_error_resp(error)
        return json_resp(result)

    async def ep_chat(request: Any) -> Any:
        payload, err = await read_chat_payload(request)
        if err is not None:
            return err
        assert payload is not None
        try:
            config = resolve_request_llm(request)
            result = await anyio.to_thread.run_sync(
                lambda: chat_reply(
                    config,
                    payload.get("page"),
                    payload.get("messages"),
                    context=payload.get("context"),
                    bucket=ctx.llm_bucket,
                    gate=ctx.chat_gate,
                )
            )
        except LLMError as error:
            return llm_error_resp(error)
        return json_resp(result)

    def _sse_frame(event: str, data: object) -> bytes:
        encoded = json.dumps(data, ensure_ascii=False)
        return f"event: {event}\ndata: {encoded}\n\n".encode("utf-8")

    async def ep_chat_stream(request: Any) -> Any:
        payload, err = await read_chat_payload(request)
        if err is not None:
            return err
        assert payload is not None

        cancel_handle = StreamCancelHandle()
        stream: Any = None

        def _open_first_event() -> tuple[Any, tuple[str, Any]]:
            config = resolve_request_llm(request)
            it = chat_reply_stream(
                config,
                payload.get("page"),
                payload.get("messages"),
                context=payload.get("context"),
                bucket=ctx.llm_bucket,
                gate=ctx.chat_gate,
                cancel_handle=cancel_handle,
            )
            try:
                first_item = next(it)
            except BaseException:
                close_fn = getattr(it, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:  # noqa: BLE001
                        pass
                raise
            return it, first_item

        try:
            stream, first = await anyio.to_thread.run_sync(
                _open_first_event,
                abandon_on_cancel=True,
            )
        except LLMError as error:
            cancel_handle.cancel()
            return llm_error_resp(error)
        except StopIteration:
            cancel_handle.cancel()
            return json_resp({"ok": False, "error": "empty_completion"}, 502)
        except BaseException:
            cancel_handle.cancel()
            raise

        _END = object()

        def _next_item(it: Any) -> Any:
            try:
                return next(it)
            except StopIteration:
                return _END

        def _try_close_stream(it: Any) -> None:
            close_fn = getattr(it, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:  # noqa: BLE001 - worker thread may already be unwinding on cancel
                    pass

        async def _sse_generator() -> Any:
            try:
                if first[0] == "delta":
                    yield _sse_frame("delta", {"text": first[1]})
                elif first[0] == "done":
                    yield _sse_frame("done", first[1])
                while True:
                    if await request.is_disconnected():
                        cancel_handle.cancel()
                        break
                    item = await anyio.to_thread.run_sync(
                        _next_item,
                        stream,
                        abandon_on_cancel=True,
                    )
                    if item is _END:
                        break
                    event_name, event_data = item
                    if event_name == "delta":
                        yield _sse_frame("delta", {"text": event_data})
                    elif event_name == "done":
                        yield _sse_frame("done", event_data)
            except LLMError as error:
                if not cancel_handle.cancelled:
                    yield _sse_frame(
                        "error",
                        {"ok": False, "error": error.code, "message": error.message},
                    )
            except (asyncio.CancelledError, BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                cancel_handle.cancel()
                raise
            except Exception as error:
                if not cancel_handle.cancelled:
                    yield _sse_frame(
                        "error",
                        {
                            "ok": False,
                            "error": "upstream_error",
                            "message": str(error) or type(error).__name__,
                        },
                    )
            finally:
                cancel_handle.cancel()
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(_try_close_stream, stream)

        return StreamingResponse(
            _sse_generator(),
            status_code=200,
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
            },
        )

    async def ep_page_or_static(request: Any) -> Any:
        req_path = request.url.path
        page_filename = _PAGES.get(req_path.lower())
        if page_filename is not None:
            direct_local = _is_direct_local_scope(request.scope, ctx)
            try:
                body = await anyio.to_thread.run_sync(
                    lambda: _render_page(
                        page_filename,
                        stop_token=ctx.stop_token,
                        direct_local=direct_local,
                    )
                )
            except OSError:
                return PlainTextResponse("Not Found", status_code=404)
            return Response(
                content=body,
                status_code=200,
                media_type="text/html; charset=utf-8",
                headers={
                    "Cache-Control": "no-store",
                    "Content-Security-Policy": _CSP_HTML,
                },
            )

        raw_path_bytes = request.scope.get("raw_path")
        raw_path = (
            raw_path_bytes.decode("latin-1")
            if isinstance(raw_path_bytes, (bytes, bytearray)) and raw_path_bytes
            else req_path
        )
        decoded = unquote(raw_path)
        if "\0" in decoded:
            return PlainTextResponse("Bad Request", status_code=400)
        norm = posixpath.normpath(decoded.replace("\\", "/"))
        parts = [part for part in norm.split("/") if part and part != "."]
        if any(part == ".." for part in parts):
            return PlainTextResponse("Forbidden", status_code=403)
        if any(part.casefold() == "partials" for part in parts):
            return PlainTextResponse("Not Found", status_code=404)

        static_root = Path(static_dir()).resolve()
        walk = static_root
        try:
            for part in parts:
                walk = walk / part
                if walk.is_symlink():
                    return PlainTextResponse("Forbidden", status_code=403)
            resolved = walk.resolve(strict=False)
        except (OSError, ValueError):
            return PlainTextResponse("Forbidden", status_code=403)
        if not resolved.is_relative_to(static_root):
            return PlainTextResponse("Forbidden", status_code=403)
        if resolved.is_dir():
            return PlainTextResponse("Directory listing is disabled.", status_code=403)
        if not resolved.is_file():
            return PlainTextResponse("Not Found", status_code=404)
        return FileResponse(resolved, media_type=_guess_static_mime(resolved))

    @asynccontextmanager
    async def lifespan(app: Any) -> Any:
        del app
        if ctx.local_ai is not None and ctx.local_ai.config.enabled and ctx.local_ai.configured:
            ctx.local_ai.start_async()
        if ready_file is not None:
            fd = os.open(ready_file, _open_nofollow_flags(os.O_CREAT | os.O_WRONLY), 0o600)
            os.close(fd)
        if started_event is not None:
            started_event.set()
        try:
            yield
        finally:
            if ctx.local_ai is not None:
                await anyio.to_thread.run_sync(ctx.local_ai.stop)

    routes = [
        Route("/__opt_sp/status", ep_status, methods=["GET"]),
        Route("/__opt_sp/health", ep_health, methods=["GET"]),
        Route("/__opt_sp/stop", ep_stop, methods=["POST"]),
        Route("/api/files", ep_project_files, methods=["GET"]),
        Route("/api/file", ep_project_file_get, methods=["GET"]),
        Route("/api/file", ep_project_file_overwrite, methods=["POST"]),
        Route("/api/file/new", ep_project_file_create, methods=["POST"]),
        Route("/api/compile-py", ep_compile_py, methods=["POST"]),
        Route("/api/llm-status", ep_llm_status, methods=["GET"]),
        Route("/api/llm-test", ep_llm_test, methods=["POST"]),
        Route("/api/local-ai/start", ep_local_ai_start, methods=["POST"]),
        Route("/api/local-ai/stop", ep_local_ai_stop, methods=["POST"]),
        Route("/api/local-ai/provision", ep_local_ai_provision, methods=["POST"]),
        Route("/api/local-ai/provision/cancel", ep_local_ai_provision_cancel, methods=["POST"]),
        Route("/api/refine-py", ep_refine_py, methods=["POST"]),
        Route("/api/chat", ep_chat, methods=["POST"]),
        Route("/api/chat-stream", ep_chat_stream, methods=["POST"]),
        Route("/", ep_page_or_static, methods=["GET", "HEAD"]),
        Route("/{path:path}", ep_page_or_static, methods=["GET", "HEAD"]),
    ]

    starlette_app = Starlette(routes=routes, lifespan=lifespan)
    # Outermost -> innermost: concurrency guard -> security/framing/headers -> Starlette router.
    asgi_app: Any = _SecurityMiddleware(starlette_app, ctx)
    asgi_app = _ConcurrencyLimitMiddleware(asgi_app, ctx)
    return asgi_app


class _ASGIHandle:
    """Embedded server handle compatible with existing `httpd.shutdown()` / `server_close()` callers."""

    def __init__(
        self,
        *,
        sock: socket.socket,
        uvicorn_server: Any,
        thread: Thread,
        ctx: _RuntimeContext,
    ) -> None:
        self._sock = sock
        self._uvicorn_server = uvicorn_server
        self._thread = thread
        self._ctx = ctx
        self._closed = False
        self.server_address = sock.getsockname()
        self.address_family = sock.family

    def shutdown(self) -> None:
        self._uvicorn_server.should_exit = True
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._ctx.local_ai is not None:
            self._ctx.local_ai.stop()

    def server_close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass


def _bind_listening_socket(bind_host: str, port: int) -> socket.socket:
    family = socket.AF_INET
    try:
        if ipaddress.ip_address(bind_host).version == 6:
            family = socket.AF_INET6
    except ValueError:
        pass
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((bind_host, port))
        sock.listen(128)
    except BaseException:
        sock.close()
        raise
    return sock


def open_browser(port: int = 8000) -> None:
    webbrowser.open(f"http://127.0.0.1:{port}/")


def server(
    port: int = 8000,
    host: str = "127.0.0.1",
    open_browser: bool = True,
    blocking: bool = True,
    allow_project_files: bool | None = None,
    _stop_token: str | None = None,
    _ready_file: Path | None = None,
    llm: "LLMConfig | dict | None" = None,
    allowed_hosts: tuple[str, ...] | list[str] | None = None,
    local_ai: bool = False,
    local_ai_model: str | Path | None = None,
    local_ai_bin: str | Path | None = None,
    local_ai_idle_timeout: float | None = None,
    local_ai_ctx_size: int | None = None,
    _local_ai_config: LocalAIConfig | None = None,
    _local_ai_provision_fn: Any = None,
) -> tuple[_ASGIHandle, str] | None:
    deps = _require_asgi_deps()
    uvicorn = deps["uvicorn"]

    if _stop_token is None:
        _stop_token = secrets.token_urlsafe(32)
    bind_host = host.strip().strip("[]")
    if allow_project_files is None:
        try:
            allow_project_files = ipaddress.ip_address(bind_host).is_loopback
        except ValueError:
            allow_project_files = bind_host.lower() == "localhost"
    try:
        effective_llm = resolve_config(llm)
    except LLMError:
        effective_llm = LLMConfig()
    normalized_allowed: set[str] = set()
    if bind_host and bind_host not in ("0.0.0.0", "::"):
        normalized_allowed.add(bind_host.lower())
    explicit_proxy_hosts: set[str] = set()
    for item in allowed_hosts or ():
        parsed_allowed = _normalize_host_header(item)
        cleaned = parsed_allowed[0] if parsed_allowed is not None else item.strip().lower().strip("[]")
        if cleaned:
            normalized_allowed.add(cleaned)
            if cleaned != "localhost" and not is_loopback(cleaned):
                explicit_proxy_hosts.add(cleaned)

    if _local_ai_config is not None:
        local_ai_cfg = LocalAIConfig(
            enabled=bool(local_ai or _local_ai_config.enabled),
            model_path=_local_ai_config.model_path,
            binary_path=_local_ai_config.binary_path,
            ctx_size=_local_ai_config.ctx_size,
            idle_timeout=_local_ai_config.idle_timeout,
            startup_timeout=_local_ai_config.startup_timeout,
            _launcher_prefix=_local_ai_config._launcher_prefix,
        )
    else:
        local_ai_cfg = resolve_local_ai_config(
            enabled=local_ai,
            model_path=local_ai_model,
            binary_path=local_ai_bin,
            ctx_size=local_ai_ctx_size,
            idle_timeout=local_ai_idle_timeout,
        )
    local_ai_manager = LocalAIManager(local_ai_cfg, _provision_fn=_local_ai_provision_fn)

    sock = _bind_listening_socket(bind_host, port)
    bound_port = int(sock.getsockname()[1])

    sync_gate = Gate()
    chat_gate = Gate()
    ctx = _RuntimeContext(
        project_root=Path.cwd().resolve(),
        project_files_enabled=allow_project_files,
        stop_token=_stop_token,
        allowed_hosts=frozenset(normalized_allowed),
        proxy_hosts=frozenset(explicit_proxy_hosts),
        llm_config=llm,
        llm_bucket=TokenBucket(effective_llm.rate_limit_rpm, effective_llm.rate_limit_burst),
        sync_gate=sync_gate,
        chat_gate=chat_gate,
        server_port=bound_port,
        local_ai=local_ai_manager,
    )

    started_event = Event()
    app = _create_asgi_app(ctx, ready_file=_ready_file, started_event=started_event)
    verbose = os.environ.get("SPACELANG_OPT_SP_VERBOSE") == "1"
    config = uvicorn.Config(
        app=app,
        host=bind_host,
        port=bound_port,
        log_level="info" if verbose else "warning",
        access_log=verbose,
        http="h11",
        loop="asyncio",
        ws="none",
        lifespan="on",
        timeout_keep_alive=2 if not blocking else 5,
        timeout_graceful_shutdown=2 if not blocking else 5,
    )

    class _EmbeddedUvicornServer(uvicorn.Server):
        def install_signal_handlers(self) -> None:
            return None

    server_cls = uvicorn.Server if blocking else _EmbeddedUvicornServer
    uvicorn_server = server_cls(config)
    ctx.uvicorn_server = uvicorn_server

    try:
        host_ip = ipaddress.ip_address(bind_host)
        url_host = f"[{host_ip}]" if host_ip.version == 6 else str(host_ip)
    except ValueError:
        url_host = bind_host
    url = f"http://{url_host}:{bound_port}"
    if open_browser:
        Timer(0.8, webbrowser.open, args=(url + "/",)).start()

    if not blocking:
        startup_error: list[BaseException] = []

        def _run_embedded() -> None:
            try:
                asyncio.run(uvicorn_server.serve(sockets=[sock]))
            except BaseException as exc:  # noqa: BLE001
                startup_error.append(exc)
            finally:
                started_event.set()
                try:
                    sock.close()
                except OSError:
                    pass

        thread = Thread(target=_run_embedded, daemon=True)
        thread.start()
        if not started_event.wait(timeout=10.0):
            uvicorn_server.should_exit = True
            thread.join(timeout=2.0)
            sock.close()
            raise RuntimeError("OPT_SP ASGI server failed to start within 10 seconds.")
        if startup_error:
            sock.close()
            raise startup_error[0]
        return _ASGIHandle(sock=sock, uvicorn_server=uvicorn_server, thread=thread, ctx=ctx), url

    try:
        asyncio.run(uvicorn_server.serve(sockets=[sock]))
    except KeyboardInterrupt:
        pass
    finally:
        try:
            sock.close()
        except OSError:
            pass
    return None


def _open_nofollow_flags(flags: int) -> int:
    return flags | getattr(os, "O_NOFOLLOW", 0)


def _management_file(port: int) -> Path:
    if hasattr(os, "getuid"):
        user = str(os.getuid())
    else:
        user = hashlib.sha256(getpass.getuser().encode("utf-8")).hexdigest()[:16]
    directory = Path(tempfile.gettempdir()) / f"spacelang-opt-sp-{user}"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = os.lstat(directory)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"Refusing to use non-directory or symlink management path: {directory}")
    if hasattr(os, "getuid"):
        if st.st_uid != os.getuid():
            raise RuntimeError(f"Refusing to use management directory not owned by current user: {directory}")
        if stat.S_IMODE(st.st_mode) & 0o077:
            os.chmod(directory, 0o700)
            st = os.lstat(directory)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
                raise RuntimeError(f"Unsafe management directory detected: {directory}")
    return directory / f"{port}.json"


def _is_loopback_host(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
        return address.version == 4 and address.is_loopback
    except ValueError:
        return host.lower() == "localhost"


def _control_url(host: str, port: int, endpoint: str) -> str:
    try:
        address = ipaddress.ip_address(host)
        connect_host = str(address)
        netloc = f"[{connect_host}]" if address.version == 6 else connect_host
    except ValueError:
        connect_host = "127.0.0.1" if host.lower() == "localhost" else host
        netloc = connect_host
    return f"http://{netloc}:{port}/{endpoint}"


def _control_request(
    host: str,
    port: int,
    endpoint: str,
    token: str,
    method: str,
    timeout: float = 1,
) -> dict[str, Any]:
    request = UrllibRequest(
        _control_url(host, port, endpoint),
        headers={"Authorization": f"Bearer {token}"},
        method=method,
    )
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.load(response)


def _load_management_file(path: Path) -> str:
    try:
        fd = os.open(path, _open_nofollow_flags(os.O_RDONLY))
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        token = record["token"]
        if not isinstance(token, str) or len(token) < 32:
            raise ValueError("invalid token")
        return token
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Could not read OPT_SP server state at {path}: {error}") from error


def _serve_background(
    host: str,
    port: int,
    state_file: Path,
    ready_file: Path,
    *,
    llm: "LLMConfig | dict | None" = None,
    allowed_hosts: tuple[str, ...] | list[str] | None = None,
    local_ai: bool = False,
    local_ai_model: str | Path | None = None,
    local_ai_bin: str | Path | None = None,
    local_ai_idle_timeout: float | None = None,
    local_ai_ctx_size: int | None = None,
) -> None:
    token = _load_management_file(state_file)
    try:
        server(
            port=port,
            host=host,
            open_browser=False,
            blocking=True,
            _stop_token=token,
            _ready_file=ready_file,
            llm=llm,
            allowed_hosts=allowed_hosts,
            local_ai=local_ai,
            local_ai_model=local_ai_model,
            local_ai_bin=local_ai_bin,
            local_ai_idle_timeout=local_ai_idle_timeout,
            local_ai_ctx_size=local_ai_ctx_size,
        )
    finally:
        ready_file.unlink(missing_ok=True)
        try:
            current_state = state_file.read_text(encoding="utf-8")
        except FileNotFoundError:
            current_state = None
        if current_state is not None:
            current_token = json.loads(current_state).get("token")
            if current_token == token:
                state_file.unlink(missing_ok=True)


def _start_background(host: str, port: int, open_browser: bool, llm_flags: list[str] | None = None) -> None:
    if not _is_loopback_host(host):
        raise RuntimeError("Background mode is limited to localhost or IPv4 loopback hosts.")
    if not 0 < port < 65536:
        raise RuntimeError("Background mode requires a port between 1 and 65535.")

    state_file = _management_file(port)
    if state_file.exists():
        token = _load_management_file(state_file)
        try:
            _control_request(host, port, "__opt_sp/status", token, "GET")
        except HTTPError as error:
            raise RuntimeError(
                f"Could not verify the OPT_SP server already using port {port}."
            ) from error
        except URLError:
            state_file.unlink(missing_ok=True)
        else:
            raise RuntimeError(f"OPT_SP is already running on {host}:{port}.")

    token = secrets.token_urlsafe(32)
    descriptor = os.open(
        state_file,
        _open_nofollow_flags(os.O_CREAT | os.O_EXCL | os.O_WRONLY),
        0o600,
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as state:
        json.dump({"token": token}, state)

    log_file = state_file.with_suffix(".log")
    ready_file = state_file.with_suffix(".ready")
    ready_file.unlink(missing_ok=True)
    process = None
    command = [
        sys.executable,
        "-c",
        "from spacelang.opt_sp.server import _cli; _cli()",
        "--host",
        host,
        "--port",
        str(port),
        "--_background-token-file",
        str(state_file),
        "--_background-ready-file",
        str(ready_file),
        *(llm_flags or []),
    ]
    try:
        if os.name == "nt":
            process_options: dict[str, Any] = {
                "creationflags": (
                    subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                )
            }
        else:
            process_options = {"start_new_session": True}
        log_fd = os.open(
            log_file,
            _open_nofollow_flags(
                os.O_CREAT | os.O_WRONLY | os.O_APPEND | getattr(os, "O_BINARY", 0)
            ),
            0o600,
        )
        with os.fdopen(log_fd, "ab") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                **process_options,
            )
        startup_deadline = time.monotonic() + 15
        while not ready_file.exists() and time.monotonic() < startup_deadline:
            if process.poll() is not None:
                raise RuntimeError(
                    f"OPT_SP failed to start. See server log: {log_file}"
                )
            time.sleep(0.05)
        if not ready_file.exists():
            try:
                log_output = log_file.read_text(encoding="utf-8").strip()
            except OSError as error:
                log_output = f"Could not read server log: {error}"
            if not log_output:
                log_output = "(server log is empty)"
            raise RuntimeError(
                "OPT_SP did not become ready within 15 seconds."
                f" See server log: {log_file}\n{log_output}"
            )
    except Exception:
        state_file.unlink(missing_ok=True)
        ready_file.unlink(missing_ok=True)
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=2)
        raise

    url = _control_url(host, port, "").rstrip("/")
    print(f"OPT_SP running in background at {url}")
    print(f"Stop it with: spacelang-opt-sp --stop --host {host} --port {port}")
    print(f"Server log: {log_file}")
    if open_browser:
        Timer(0.8, webbrowser.open, args=(url + "/",)).start()


def _stop_background(host: str, port: int) -> None:
    if not _is_loopback_host(host):
        raise RuntimeError(
            "Background servers can only be stopped via localhost or IPv4 loopback."
        )
    state_file = _management_file(port)
    if not state_file.exists():
        raise RuntimeError(f"No background OPT_SP server found for port {port}.")
    token = _load_management_file(state_file)
    try:
        _control_request(host, port, "__opt_sp/stop", token, "POST")
    except HTTPError as error:
        raise RuntimeError(
            f"Could not authorize stopping OPT_SP on port {port}."
        ) from error
    except URLError as error:
        raise RuntimeError(
            f"Could not stop OPT_SP on {host}:{port}; it may not be running."
        ) from error
    deadline = time.monotonic() + 5
    while state_file.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    if state_file.exists():
        raise RuntimeError(f"OPT_SP on port {port} did not stop within 5 seconds.")
    print(f"OPT_SP stopped on port {port}.")


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run the OPT_SP visual debugger.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    lifecycle = parser.add_mutually_exclusive_group()
    lifecycle.add_argument(
        "--background",
        action="store_true",
        help="Run as a detached background server.",
    )
    lifecycle.add_argument(
        "--stop",
        action="store_true",
        help="Stop a background server on this port.",
    )
    parser.add_argument(
        "--allow-project-files",
        action="store_true",
        help="Allow project file browsing when binding to a non-loopback host.",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Additional Host header value allowed to reach OPT_SP (e.g. a port-forwarding proxy host).",
    )
    parser.add_argument("--_background-token-file", help=argparse.SUPPRESS)
    parser.add_argument("--_background-ready-file", help=argparse.SUPPRESS)
    parser.add_argument("--llm-base-url", help="OpenAI-compatible endpoint for the AI mirror sync.")
    parser.add_argument("--llm-model", help="Model name served by that endpoint.")
    parser.add_argument(
        "--llm-api-key-file",
        help="Read the API key from this file (first non-empty line).",
    )
    parser.add_argument("--llm-mode", choices=MODES, help="manual, auto or off.")
    parser.add_argument(
        "--llm-verify-mode",
        choices=VERIFY_MODES,
        help="behavioral (exact first, then differential tests) or exact.",
    )
    parser.add_argument(
        "--local-ai",
        action="store_true",
        help="Start the managed local 4B llama-server sidecar automatically on startup.",
    )
    parser.add_argument(
        "--local-ai-model",
        help="Path to a local GGUF model file (e.g. Qwen3.5-4B-Q4_K_M.gguf).",
    )
    parser.add_argument(
        "--local-ai-bin",
        help="Path to the llama-server executable (defaults to PATH lookup).",
    )
    parser.add_argument(
        "--local-ai-idle-timeout",
        type=float,
        help="Automatically stop the local llama-server after this many idle seconds to free VRAM.",
    )
    parser.add_argument(
        "--local-ai-ctx-size",
        type=int,
        help="Context window size passed to llama-server --ctx-size (default: 8192).",
    )
    parser.add_argument(
        "--setup-local-ai",
        action="store_true",
        help="Download llama-server and the default SpaceLang 4B GGUF model, persist local_ai.json, and exit (unless --local-ai is also set).",
    )
    args = parser.parse_args()

    if args.setup_local_ai:
        from .local_llm_provisioner import ProvisionError, provision_local_ai

        last_printed = {"phase": "", "pct": -1}

        def _cli_progress(phase: str, info: dict[str, Any]) -> None:
            pct = info.get("percent")
            pct_i = int(pct) if pct is not None else -1
            if phase != last_printed["phase"] or (pct_i >= 0 and abs(pct_i - last_printed["pct"]) >= 5) or pct_i == 100:
                last_printed["phase"] = phase
                last_printed["pct"] = pct_i
                dl_mb = (info.get("bytes_downloaded") or 0) / (1024 * 1024)
                tot = info.get("total_bytes")
                spd = info.get("speed_mbps") or 0.0
                if tot:
                    tot_mb = tot / (1024 * 1024)
                    print(
                        f"[local-ai] {phase}: {pct:.1f}% ({dl_mb:.1f}/{tot_mb:.1f} MB, {spd:.1f} MB/s)",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(f"[local-ai] {phase}: {info.get('detail') or '...'}", file=sys.stderr, flush=True)

        try:
            res = provision_local_ai(
                existing_model_path=Path(args.local_ai_model).expanduser() if args.local_ai_model else None,
                existing_binary_path=Path(args.local_ai_bin).expanduser() if args.local_ai_bin else None,
                progress_cb=_cli_progress,
            )
        except ProvisionError as exc:
            print(f"Local 4B AI setup failed ({exc.code}): {exc.message}", file=sys.stderr)
            raise SystemExit(2) from None
        print(
            f"Local 4B AI ready:\n"
            f"  llama-server: {res.binary_path}\n"
            f"  model:        {res.model_path}\n"
            f"  config:       {res.config_path}",
            flush=True,
        )
        if not args.local_ai:
            return

    llm_overrides: dict[str, object] = {}
    if args.llm_base_url:
        llm_overrides["base_url"] = args.llm_base_url
    if args.llm_model:
        llm_overrides["model"] = args.llm_model
    if args.llm_mode:
        llm_overrides["mode"] = args.llm_mode
    if args.llm_verify_mode:
        llm_overrides["verify_mode"] = args.llm_verify_mode
    if args.llm_api_key_file:
        try:
            contents = Path(args.llm_api_key_file).read_text(encoding="utf-8")
        except OSError as error:
            parser.error(f"Could not read the API key file: {error}")
        lines = [line.strip() for line in contents.splitlines() if line.strip()]
        if not lines:
            parser.error("The API key file is empty.")
        llm_overrides["api_key"] = lines[0]

    if args._background_token_file:
        if not args._background_ready_file:
            parser.error("Background server readiness file is required.")
        _serve_background(
            args.host,
            args.port,
            Path(args._background_token_file),
            Path(args._background_ready_file),
            llm=llm_overrides or None,
            allowed_hosts=args.allowed_host or None,
            local_ai=args.local_ai,
            local_ai_model=args.local_ai_model,
            local_ai_bin=args.local_ai_bin,
            local_ai_idle_timeout=args.local_ai_idle_timeout,
            local_ai_ctx_size=args.local_ai_ctx_size,
        )
        return
    if args.stop:
        _stop_background(args.host, args.port)
        return
    if args.background:
        llm_flags: list[str] = []
        if args.llm_base_url:
            llm_flags += ["--llm-base-url", args.llm_base_url]
        if args.llm_model:
            llm_flags += ["--llm-model", args.llm_model]
        if args.llm_mode:
            llm_flags += ["--llm-mode", args.llm_mode]
        if args.llm_verify_mode:
            llm_flags += ["--llm-verify-mode", args.llm_verify_mode]
        if args.llm_api_key_file:
            llm_flags += ["--llm-api-key-file", args.llm_api_key_file]
        for allowed in args.allowed_host:
            llm_flags += ["--allowed-host", allowed]
        if args.local_ai:
            llm_flags.append("--local-ai")
        if args.local_ai_model:
            llm_flags += ["--local-ai-model", args.local_ai_model]
        if args.local_ai_bin:
            llm_flags += ["--local-ai-bin", args.local_ai_bin]
        if args.local_ai_idle_timeout is not None:
            llm_flags += ["--local-ai-idle-timeout", str(args.local_ai_idle_timeout)]
        if args.local_ai_ctx_size is not None:
            llm_flags += ["--local-ai-ctx-size", str(args.local_ai_ctx_size)]
        _start_background(args.host, args.port, not args.no_browser, llm_flags)
        return
    server(
        port=args.port,
        host=args.host,
        open_browser=not args.no_browser,
        allow_project_files=True if args.allow_project_files else None,
        llm=llm_overrides or None,
        allowed_hosts=args.allowed_host or None,
        local_ai=args.local_ai,
        local_ai_model=args.local_ai_model,
        local_ai_bin=args.local_ai_bin,
        local_ai_idle_timeout=args.local_ai_idle_timeout,
        local_ai_ctx_size=args.local_ai_ctx_size,
    )


if __name__ == "__main__":
    _cli()


__all__ = ["server", "open_browser"]
