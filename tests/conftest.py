"""Shared pytest fixtures and test helpers for SpaceLang.

Testing conventions (please follow in new tests):
1. AOT / @jit caching: Use the session-scoped ``jit_cache_dir`` fixture (for ``@jit`` /
   ``build_jit_pyext``) or ``cached_build_aot`` (for ``build_aot``) so repeat runs and CI
   caches skip redundant C++20 recompilations. Use an isolated per-test ``tmp_path`` ONLY
   for tests that explicitly assert cache miss, invalidation, concurrency, or symlink errors.
2. Fast vs. slow layering: Mark every test that invokes an external C++ compiler
   (``g++``/``clang++``/``cl``), multi-stage bootstrap, nested self-hosted VM, or
   multi-process E2E harness with ``@pytest.mark.slow`` so ``pytest -m "not slow" -q`` stays
   fast with zero external compiler calls.
3. OPT_SP / ASGI testing: Prefer ``asgi_request`` (zero-dependency in-process ASGI) or
   shared module-scoped server fixtures for pure request validation and read-only checks;
   reserve fresh ``server(blocking=False)`` sockets for raw HTTP framing, TCP-RST, IPv6,
   SSE streaming, concurrency, and ``--background`` CLI E2E tests.
"""

from __future__ import annotations

import hashlib
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import socketserver
import subprocess
import sys
from typing import Any
from urllib.parse import urlsplit

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

_CPP_HEADER_SUFFIXES = frozenset({".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".ipp"})


class FastThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that skips socket.getfqdn() to avoid macOS mDNS stalls."""

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


def _resolve_persistent_cache_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a persistent, writable, xdist-safe cache directory for test build artifacts."""
    candidates: list[Path] = []
    env_dir = os.environ.get("SPACELANG_TEST_CACHE_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / ".pytest_cache" / "spacelang_aot_cache")

    for cand in candidates:
        try:
            if os.name != "nt":
                cand.mkdir(parents=True, exist_ok=True, mode=0o700)
            else:
                cand.mkdir(parents=True, exist_ok=True)
            probe = cand / f".write_probe_{os.getpid()}_{secrets.token_hex(4)}"
            probe.write_bytes(b"ok")
            probe.unlink(missing_ok=True)
            return cand.resolve()
        except OSError:
            continue
    return tmp_path_factory.mktemp("spacelang_aot_cache").resolve()


def _relative_file_key(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def _cpp_headers_under(*roots: Path) -> tuple[Path, ...]:
    """Discover C++ headers recursively under the given roots in stable POSIX order."""
    paths: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in _CPP_HEADER_SUFFIXES:
                paths.add(path)
    return tuple(sorted(paths, key=_relative_file_key))


def _hash_files(paths: tuple[Path, ...]) -> str:
    h = hashlib.sha256()
    for p in paths:
        if p.is_file():
            h.update(_relative_file_key(p).encode("utf-8"))
            h.update(b"\x00")
            h.update(p.read_bytes())
            h.update(b"\x00")
    return h.hexdigest()


def _standalone_input_files() -> tuple[Path, ...]:
    return _cpp_headers_under(REPO_ROOT / "native", REPO_ROOT / "csrc")


def _spvm_probe_input_files() -> tuple[Path, ...]:
    return (
        REPO_ROOT / "tests" / "cpp" / "spvm_probe.cpp",
        *_cpp_headers_under(REPO_ROOT / "csrc", REPO_ROOT / "native"),
    )


def _standalone_header_hash() -> str:
    return _hash_files(_standalone_input_files())


def _spvm_probe_header_hash() -> str:
    return _hash_files(_spvm_probe_input_files())


def cached_build_aot(
    program: Any,
    opts: Any,
    cache_root: Path,
) -> Any:
    """Content-addressed, xdist-safe test cache wrapper around ``spacelang.aot.build_aot``.

    Preserves exact compiler warnings and codegen metrics via a sidecar JSON file, and
    materializes ``opts.output_path`` / ``opts.emit_cpp_path`` identically on cache hits.
    """
    from spacelang.aot.driver import (
        AOTOptions,
        AOTResult,
        _aot_toolchain_fingerprint,
        _resolve_cxx_argv,
        _sanitize_module_name,
        build_aot,
        default_output_path,
        emit_cpp,
    )

    # Emit-only mode requires no C++ compilation; delegate directly.
    if opts.emit_cpp_path is not None and opts.output_path is None:
        return build_aot(program, opts)

    out_path: Path | None = opts.output_path
    if opts.module_name:
        mod_name = _sanitize_module_name(opts.module_name)
    elif out_path is not None:
        mod_name = _sanitize_module_name(out_path.name.split(".", 1)[0])
    else:
        mod_name = "spacelang_aot_mod"

    emit_opts = AOTOptions(
        target=opts.target,
        int_mode=opts.int_mode,
        std=opts.std,
        opt_level=opts.opt_level,
        optimize_ir=opts.optimize_ir,
        module_name=mod_name,
        cxx=opts.cxx,
    )
    cg = emit_cpp(program, emit_opts)
    compiler_argv = _resolve_cxx_argv(opts.cxx)
    toolchain_fp = _aot_toolchain_fingerprint(compiler_argv)

    h = hashlib.sha256()
    h.update(cg.cpp_source.encode("utf-8"))
    h.update(b"\x00")
    h.update(toolchain_fp)
    if opts.target == "standalone":
        h.update(_standalone_header_hash().encode("ascii"))
    h.update(
        f"|{opts.target}|{opts.int_mode}|{opts.std}|{opts.opt_level}|{mod_name}".encode("utf-8")
    )
    key = h.hexdigest()[:24]

    entry_dir = cache_root / "aot_builds" / key
    entry_dir.mkdir(parents=True, exist_ok=True)
    cached_bin = default_output_path(mod_name, opts.target, entry_dir)
    meta_path = entry_dir / "meta.json"

    if not (meta_path.is_file() and cached_bin.is_file()):
        suffix = cached_bin.name[len(mod_name) :]
        stage_bin = entry_dir / f".tmp_{mod_name}_{os.getpid()}_{secrets.token_hex(6)}{suffix}"
        stage_meta = entry_dir / f".tmp_meta_{os.getpid()}_{secrets.token_hex(6)}.json"
        build_opts = AOTOptions(
            target=opts.target,
            int_mode=opts.int_mode,
            std=opts.std,
            opt_level=opts.opt_level,
            optimize_ir=opts.optimize_ir,
            emit_cpp_path=opts.emit_cpp_path,
            output_path=stage_bin,
            module_name=mod_name,
            cxx=opts.cxx,
        )
        try:
            res = build_aot(program, build_opts)
            try:
                os.replace(stage_bin, cached_bin)
            except PermissionError:
                if not cached_bin.is_file():
                    raise
                stage_bin.unlink(missing_ok=True)
            meta_payload = {
                "target": res.target,
                "int_mode": res.int_mode,
                "std": res.std,
                "module_name": res.module_name,
                "compiler": res.compiler,
                "warnings": res.warnings or [],
                "unboxed_functions": res.unboxed_functions,
                "unboxed_range_loops": res.unboxed_range_loops,
                "unboxed_buf_loops": res.unboxed_buf_loops,
                "unboxed_lists": res.unboxed_lists,
            }
            stage_meta.write_text(json.dumps(meta_payload), encoding="utf-8")
            try:
                os.replace(stage_meta, meta_path)
            except PermissionError:
                if not meta_path.is_file():
                    raise
                stage_meta.unlink(missing_ok=True)
        except BaseException:
            stage_bin.unlink(missing_ok=True)
            stage_meta.unlink(missing_ok=True)
            raise
        finally:
            for sidecar_suffix in (".exp", ".lib"):
                try:
                    stage_bin.with_suffix(sidecar_suffix).unlink(missing_ok=True)
                except OSError:
                    pass

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if opts.emit_cpp_path is not None:
        opts.emit_cpp_path.parent.mkdir(parents=True, exist_ok=True)
        opts.emit_cpp_path.write_text(cg.cpp_source, encoding="utf-8")

    final_out = cached_bin
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.resolve() != cached_bin.resolve():
            shutil.copy2(cached_bin, out_path)
        final_out = out_path

    return AOTResult(
        target=meta["target"],
        int_mode=meta["int_mode"],
        std=meta["std"],
        cpp_path=opts.emit_cpp_path,
        output_path=final_out,
        module_name=meta["module_name"],
        cpp_source=cg.cpp_source,
        compile_seconds=0.0,
        compiler=meta["compiler"],
        warnings=list(meta["warnings"]),
        unboxed_functions=meta["unboxed_functions"],
        unboxed_range_loops=meta["unboxed_range_loops"],
        unboxed_buf_loops=meta["unboxed_buf_loops"],
        unboxed_lists=meta["unboxed_lists"],
    )


def cached_build_spvm_probe(cache_root: Path) -> Path:
    """Build or reuse the cached standalone ``spvm_probe`` C++20 binary (xdist-safe)."""
    from spacelang.aot.driver import AOTError, _compiler_version_string, _resolve_cxx_argv

    try:
        cxx_argv = _resolve_cxx_argv()
    except AOTError:
        pytest.skip("C++20 compiler not available")

    comp_ver = _compiler_version_string(cxx_argv)
    h = hashlib.sha256()
    h.update(_spvm_probe_header_hash().encode("ascii"))
    h.update(f"|{' '.join(cxx_argv)}|{comp_ver}|{sys.platform}".encode("utf-8"))
    key = h.hexdigest()[:24]

    entry_dir = cache_root / "spvm_probe" / key
    entry_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "spvm_probe.exe" if os.name == "nt" else "spvm_probe"
    out_exe = entry_dir / exe_name
    done_marker = entry_dir / "ready.ok"

    if done_marker.is_file() and out_exe.is_file():
        return out_exe

    suffix = ".exe" if os.name == "nt" else ""
    stage_exe = entry_dir / f".tmp_spvm_probe_{os.getpid()}_{secrets.token_hex(6)}{suffix}"
    probe_src = REPO_ROOT / "tests" / "cpp" / "spvm_probe.cpp"
    csrc_dir = REPO_ROOT / "csrc"
    native_dir = REPO_ROOT / "native"

    compiler_name = Path(cxx_argv[0]).name.lower()
    obj_path = entry_dir / f".tmp_spvm_probe_{os.getpid()}_{secrets.token_hex(6)}.obj"
    if compiler_name in ("cl", "cl.exe"):
        cmd = [
            *cxx_argv,
            "/nologo",
            "/O2",
            "/std:c++20",
            "/EHsc",
            "/utf-8",
            f"/Fo:{obj_path}",
            f"/I{csrc_dir}",
            f"/I{native_dir}",
            str(probe_src),
            f"/Fe:{stage_exe}",
        ]
    else:
        cmd = [
            *cxx_argv,
            "-O2",
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{csrc_dir}",
            f"-I{native_dir}",
            str(probe_src),
            "-o",
            str(stage_exe),
        ]

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(entry_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert proc.returncode == 0, f"failed to build spvm_probe:\n{proc.stdout}\n{proc.stderr}"
        try:
            os.replace(stage_exe, out_exe)
        except PermissionError:
            if not out_exe.is_file():
                raise
            stage_exe.unlink(missing_ok=True)
        stage_marker = entry_dir / f".tmp_ready_{os.getpid()}_{secrets.token_hex(6)}.ok"
        stage_marker.write_text("ok\n", encoding="utf-8")
        try:
            os.replace(stage_marker, done_marker)
        except PermissionError:
            if not done_marker.is_file():
                raise
            stage_marker.unlink(missing_ok=True)
    except BaseException:
        stage_exe.unlink(missing_ok=True)
        raise
    finally:
        obj_path.unlink(missing_ok=True)

    return out_exe


def asgi_request(
    app: Any,
    method: str,
    url_path: str,
    *,
    headers: dict[str, str] | list[tuple[str, str]] | None = None,
    body: bytes = b"",
    client: tuple[str, int] = ("127.0.0.1", 12345),
    server_addr: tuple[str, int] = ("127.0.0.1", 8000),
) -> tuple[int, dict[str, str], bytes]:
    """Send a single HTTP request directly to an ASGI app via anyio (no httpx or sockets)."""
    import anyio

    parsed = urlsplit(url_path)
    raw_headers: list[tuple[bytes, bytes]] = []
    has_host = False
    items = headers.items() if isinstance(headers, dict) else (headers or [])
    for k, v in items:
        kl = k.lower()
        if kl == "host":
            has_host = True
        raw_headers.append((kl.encode("latin-1"), v.encode("latin-1")))
    if not has_host:
        raw_headers.insert(0, (b"host", f"{server_addr[0]}:{server_addr[1]}".encode("latin-1")))
    if body and not any(k == b"content-length" for k, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("ascii")))

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": parsed.path or "/",
        "raw_path": (parsed.path or "/").encode("latin-1"),
        "query_string": parsed.query.encode("latin-1"),
        "root_path": "",
        "headers": raw_headers,
        "client": client,
        "server": server_addr,
    }

    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        msg_type = message["type"]
        if msg_type == "http.response.start":
            status_code = int(message["status"])
            for hk, hv in message.get("headers", ()):
                resp_headers[hk.decode("latin-1").lower()] = hv.decode("latin-1")
        elif msg_type == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)

    async def _run() -> None:
        await app(scope, receive, send)

    anyio.run(_run)
    return status_code, resp_headers, b"".join(chunks)


@pytest.fixture(scope="session")
def aot_cache_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Session-scoped persistent cache root shared across AOT/JIT tests."""
    return _resolve_persistent_cache_root(tmp_path_factory)


@pytest.fixture(scope="session")
def jit_cache_dir(aot_cache_dir: Path) -> Path:
    """Session-scoped persistent cache directory for ``@spacelang.jit`` tests."""
    jit_dir = aot_cache_dir / "jit"
    if os.name != "nt":
        jit_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    else:
        jit_dir.mkdir(parents=True, exist_ok=True)
    return jit_dir


@pytest.fixture(scope="session")
def aot_builder(aot_cache_dir: Path):
    """Callable ``(program, opts) -> AOTResult`` backed by the persistent test AOT cache."""

    def _build(program: Any, opts: Any) -> Any:
        return cached_build_aot(program, opts, aot_cache_dir)

    return _build
