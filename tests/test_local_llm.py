"""Cross-platform tests for the managed ``llama-server`` local 4B AI sidecar."""

from __future__ import annotations

import http.client
import importlib
import json
import os
from pathlib import Path
import stat
import sys
import textwrap
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import pytest

from spacelang.opt_sp import local_llm
from spacelang.opt_sp.llm_proxy import LLMConfig

opt_sp_server = importlib.import_module("spacelang.opt_sp.server")


_MOCK_LLAMA_SERVER_SRC = textwrap.dedent(
    '''\
    import argparse
    import json
    import os
    import signal
    import socketserver
    import sys
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class FastThreadingHTTPServer(ThreadingHTTPServer):
        def server_bind(self):
            # Skip HTTPServer.server_bind()'s socket.getfqdn(), which can stall
            # for 15-30s on macOS CI runners waiting on mDNSResponder.
            socketserver.TCPServer.server_bind(self)
            host, port = self.server_address[:2]
            self.server_name = host
            self.server_port = port

    def log_event(path, event):
        if not path:
            return
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event) + "\\n")

    def main():
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--model", required=True)
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, required=True)
        parser.add_argument("--ctx-size", type=int, default=8192)
        parser.add_argument("--jinja", action="store_true")
        args, extra = parser.parse_known_args()

        log_path = os.environ.get("MOCK_LLAMA_LOG", "")
        mode = os.environ.get("MOCK_LLAMA_MODE", "normal")
        expected_key = os.environ.get("LLAMA_API_KEY", "")
        loading_polls = int(os.environ.get("MOCK_LLAMA_LOADING_POLLS", "1"))
        reply_py = os.environ.get("MOCK_LLAMA_REPLY", "print(2 + 3)\\n")

        log_event(log_path, {
            "event": "spawn",
            "pid": os.getpid(),
            "argv": sys.argv[1:],
            "host": args.host,
            "port": args.port,
            "model": args.model,
            "ctx_size": args.ctx_size,
            "jinja": args.jinja,
            "extra": extra,
            "has_api_key_env": bool(expected_key),
            "api_key_in_argv": bool(expected_key and any(expected_key in a for a in sys.argv)),
        })

        if mode == "crash":
            sys.stderr.write("llama_model_load: loading tensors...\\n")
            sys.stderr.write("CUDA out of memory while loading bad.gguf\\n")
            sys.stderr.flush()
            sys.exit(2)

        if mode == "bind_fail_once":
            flag_path = os.environ.get("MOCK_LLAMA_BIND_FAIL_FLAG", "")
            if flag_path and not os.path.exists(flag_path):
                with open(flag_path, "w", encoding="utf-8") as fh:
                    fh.write("failed_once\\n")
                sys.stderr.write("error: failed to bind 127.0.0.1:%d: Address already in use\\n" % args.port)
                sys.stderr.flush()
                sys.exit(1)

        if mode == "noisy":
            # Exceed Windows 4 KiB and POSIX 64 KiB pipe buffers before serving /health.
            line = "llama_kv_cache: " + ("x" * 96) + "\\n"
            for _ in range(1600):
                sys.stdout.write(line)
            sys.stdout.flush()

        lock = threading.Lock()
        health_calls = {"count": 0}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *a):
                return

            def _send_json(self, status, payload):
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    with lock:
                        health_calls["count"] += 1
                        n = health_calls["count"]
                    if n <= loading_polls:
                        self._send_json(503, {"status": "loading model"})
                    else:
                        self._send_json(200, {"status": "ok"})
                    return
                if self.path == "/v1/models":
                    auth = self.headers.get("Authorization", "")
                    if expected_key and auth != f"Bearer {expected_key}":
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": os.path.basename(args.model)}]},
                    )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                auth = self.headers.get("Authorization", "")
                if expected_key and auth != f"Bearer {expected_key}":
                    self._send_json(401, {"error": "unauthorized"})
                    return
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except Exception:
                    parsed = {}
                log_event(log_path, {
                    "event": "chat_completion",
                    "path": self.path,
                    "auth_ok": True,
                    "model": parsed.get("model"),
                    "chat_template_kwargs": parsed.get("chat_template_kwargs"),
                })
                if self.path == "/v1/chat/completions":
                    content = f"```python\\n{reply_py}```"
                    self._send_json(200, {
                        "id": "mock-cmpl-1",
                        "object": "chat.completion",
                        "model": parsed.get("model") or "local-4b",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                    })
                    return
                self._send_json(404, {"error": "not_found"})

        httpd = FastThreadingHTTPServer((args.host, args.port), Handler)
        httpd.daemon_threads = True

        def _handle_term(signum, frame):
            threading.Thread(target=httpd.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, _handle_term)
        if hasattr(signal, "SIGINT"):
            signal.signal(signal.SIGINT, _handle_term)

        try:
            httpd.serve_forever(poll_interval=0.05)
        finally:
            httpd.server_close()

    if __name__ == "__main__":
        main()
    '''
)


def _make_mock_local_config(
    tmp_path: Path,
    *,
    idle_timeout: float | None = None,
    ctx_size: int = 8192,
    startup_timeout: float = 15.0,
) -> tuple[local_llm.LocalAIConfig, Path]:
    script = tmp_path / "mock_llama_server.py"
    script.write_text(_MOCK_LLAMA_SERVER_SRC, encoding="utf-8")
    model = tmp_path / "Qwen3.5-4B-Q4_K_M.gguf"
    model.write_bytes(b"GGUF\x03\x00\x00\x00")
    log_path = tmp_path / "mock_llama.jsonl"
    cfg = local_llm.LocalAIConfig(
        binary_path=script,
        model_path=model,
        ctx_size=ctx_size,
        idle_timeout=idle_timeout,
        startup_timeout=startup_timeout,
        _launcher_prefix=(sys.executable,),
    )
    return cfg, log_path


def _read_log_events(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    events = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def _http_json(
    base_url: str,
    method: str,
    path: str,
    *,
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    parsed = urlsplit(base_url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=15)
    req_headers: dict[str, str] = {"Origin": base_url}
    if headers:
        req_headers.update(headers)
    raw = b""
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    try:
        conn.request(method, path, body=raw if body is not None else None, headers=req_headers)
        resp = conn.getresponse()
        data = resp.read()
        try:
            payload = json.loads(data.decode("utf-8")) if data else {}
        except ValueError:
            payload = {"raw": data.decode("utf-8", errors="replace")}
        return resp.status, payload
    finally:
        conn.close()


def _wait_local_ai_state(
    base_url: str,
    target_states: set[str],
    *,
    timeout: float = 15.0,
    httpd: Any = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status, payload = _http_json(base_url, "GET", "/api/llm-status")
        assert status == 200
        last = payload
        if payload.get("local_ai", {}).get("state") in target_states:
            return payload
        time.sleep(0.05)
    diag: dict[str, Any] = {"last": last}
    if httpd is not None and getattr(httpd, "_ctx", None) is not None and httpd._ctx.local_ai is not None:
        mgr = httpd._ctx.local_ai
        diag["stderr_tail"] = mgr._stderr_tail(20)
        diag["proc_poll"] = mgr._proc.poll() if mgr._proc is not None else None
    if log_path is not None:
        diag["mock_events"] = _read_log_events(log_path)
    raise AssertionError(f"Timed out waiting for {target_states}, diag={diag}")


def test_resolve_local_ai_config_precedence_and_symlink_rejection(tmp_path: Path, monkeypatch) -> None:
    bin_a = tmp_path / "llama-a"
    bin_b = tmp_path / "llama-b"
    bin_a.write_text("a", encoding="utf-8")
    bin_b.write_text("b", encoding="utf-8")
    model_a = tmp_path / "model-a.gguf"
    model_b = tmp_path / "model-b.gguf"
    model_c = tmp_path / "model-c.gguf"
    for p in (model_a, model_b, model_c):
        p.write_bytes(b"GGUF")

    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    cfg_file = cfg_dir / "local_ai.json"
    cfg_file.write_text(
        json.dumps({
            "binary_path": str(bin_a),
            "model_path": str(model_a),
            "ctx_size": 4096,
            "idle_timeout": 120,
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(local_llm, "_default_config_path", lambda: cfg_file)
    monkeypatch.delenv(local_llm.ENV_BIN, raising=False)
    monkeypatch.delenv(local_llm.ENV_MODEL, raising=False)
    monkeypatch.delenv(local_llm.ENV_CTX_SIZE, raising=False)
    monkeypatch.delenv(local_llm.ENV_IDLE_TIMEOUT, raising=False)
    monkeypatch.delenv(local_llm.ENV_CONFIG, raising=False)

    # 1. Config file used when no env/explicit args are provided.
    resolved = local_llm.resolve_local_ai_config()
    assert resolved.binary_path is not None and resolved.binary_path.resolve() == bin_a.resolve()
    assert resolved.model_path is not None and resolved.model_path.resolve() == model_a.resolve()
    assert resolved.ctx_size == 4096
    assert resolved.idle_timeout == 120.0

    # 2. Env overrides config file.
    monkeypatch.setenv(local_llm.ENV_BIN, str(bin_b))
    monkeypatch.setenv(local_llm.ENV_MODEL, str(model_b))
    monkeypatch.setenv(local_llm.ENV_CTX_SIZE, "6144")
    resolved_env = local_llm.resolve_local_ai_config()
    assert resolved_env.binary_path is not None and resolved_env.binary_path.resolve() == bin_b.resolve()
    assert resolved_env.model_path is not None and resolved_env.model_path.resolve() == model_b.resolve()
    assert resolved_env.ctx_size == 6144

    # 3. Explicit args override env.
    resolved_cli = local_llm.resolve_local_ai_config(
        binary_path=bin_a,
        model_path=model_c,
        ctx_size=16384,
        idle_timeout=45.0,
    )
    assert resolved_cli.binary_path is not None and resolved_cli.binary_path.resolve() == bin_a.resolve()
    assert resolved_cli.model_path is not None and resolved_cli.model_path.resolve() == model_c.resolve()
    assert resolved_cli.ctx_size == 16384
    assert resolved_cli.idle_timeout == 45.0

    # 4. Symlinked local_ai.json is ignored safely (verified cross-platform).
    real_lstat = os.lstat

    class _FakeSymlinkStat:
        st_mode = stat.S_IFLNK | 0o777
        st_uid = os.getuid() if hasattr(os, "getuid") else 0

    monkeypatch.setattr(local_llm.os, "lstat", lambda p: _FakeSymlinkStat() if Path(p) == cfg_file else real_lstat(p))
    assert local_llm._load_trusted_local_config(cfg_file) == {}


@pytest.mark.slow
def test_default_server_spawns_no_sidecar(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        status, payload = _http_json(url, "GET", "/api/llm-status")
        assert status == 200
        assert payload["key_present"] is False
        assert payload["local_ai"]["configured"] is True
        assert payload["local_ai"]["state"] == "stopped"
        assert payload["local_ai"]["port"] is None
        assert _read_log_events(log_path) == []
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.slow
def test_local_ai_startup_auth_routing_verify_py_and_proxy_bypass(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path, ctx_size=8192)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "2")
    monkeypatch.setenv("MOCK_LLAMA_REPLY", "print(2 + 3)\n")
    # Point system HTTP_PROXY at a dead loopback port to prove both /health
    # polling and sidecar /v1/chat/completions bypass OS proxies.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("LITELLM_API_KEY", raising=False)

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        local_ai=True,
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    proc = None
    try:
        ready_status = _wait_local_ai_state(url, {"ready"}, httpd=httpd, log_path=log_path)
        assert ready_status["key_present"] is True
        assert ready_status["key_source"] == "local_ai"
        assert ready_status["model"] == "Qwen3.5-4B-Q4_K_M"
        assert ready_status["local_ai"]["state"] == "ready"
        assert ready_status["local_ai"]["ctx_size"] == 8192
        assert isinstance(ready_status["local_ai"]["port"], int)
        # Never expose the ephemeral LLAMA_API_KEY in /api/llm-status.
        session_key = httpd._ctx.local_ai._session_key
        assert session_key and session_key not in json.dumps(ready_status)
        proc = httpd._ctx.local_ai._proc
        assert proc is not None

        # Route /api/refine-py through the local sidecar + verify_py.
        spasm = "PUSH_INT 2\nPUSH_INT 3\nOP 1\nCALL_BUILTIN 0 1\nHALT\n"
        status, refined = _http_json(
            url,
            "POST",
            "/api/refine-py",
            body={"py": "print(1)\n", "spasm": spasm, "src_kind": "spasm"},
            headers={"X-LLM-Disable-Thinking": "true"},
        )
        assert status == 200, refined
        assert refined["ok"] is True
        assert refined["py"].strip() == "print(2 + 3)"

        events = _read_log_events(log_path)
        spawns = [e for e in events if e["event"] == "spawn"]
        assert len(spawns) == 1
        assert spawns[0]["host"] == "127.0.0.1"
        assert spawns[0]["ctx_size"] == 8192
        assert spawns[0]["jinja"] is True
        assert spawns[0]["has_api_key_env"] is True
        assert spawns[0]["api_key_in_argv"] is False

        completions = [e for e in events if e["event"] == "chat_completion"]
        assert len(completions) == 1
        assert completions[0]["auth_ok"] is True
        assert completions[0]["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        httpd.shutdown()
        httpd.server_close()

    assert proc is not None
    assert proc.poll() is not None


@pytest.mark.slow
def test_local_ai_concurrent_start_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "2")

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        _stop_token="test-control-token",
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        headers = {"Authorization": "Bearer test-control-token"}
        results: list[tuple[int, dict[str, Any]]] = []
        barrier = threading.Barrier(6)

        def _worker() -> None:
            barrier.wait()
            results.append(_http_json(url, "POST", "/api/local-ai/start", body={}, headers=headers))

        threads = [threading.Thread(target=_worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        assert len(results) == 6
        assert all(code in (200, 202) and body.get("ok") is True for code, body in results)

        _wait_local_ai_state(url, {"ready"}, httpd=httpd, log_path=log_path)
        proc = httpd._ctx.local_ai._proc
        assert proc is not None

        spawns = [e for e in _read_log_events(log_path) if e["event"] == "spawn"]
        assert len(spawns) == 1

        # Stop cleanly via API.
        code, stopped = _http_json(url, "POST", "/api/local-ai/stop", body={}, headers=headers)
        assert code == 200
        assert stopped["ok"] is True
        assert stopped["local_ai"]["state"] == "stopped"
        assert proc.poll() is not None
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.slow
def test_local_ai_control_auth_and_reverse_proxy_isolation(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        local_ai=True,
        _stop_token="test-control-token",
        allowed_hosts=["proxy.example"],
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        _wait_local_ai_state(url, {"ready"}, httpd=httpd, log_path=log_path)

        # Missing or wrong Bearer token on direct local fails with 403.
        code, _ = _http_json(url, "POST", "/api/local-ai/start", body={})
        assert code == 403
        code, _ = _http_json(
            url,
            "POST",
            "/api/local-ai/stop",
            body={},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert code == 403

        # Reverse-proxy requests are strictly isolated from local sidecar control and VRAM.
        proxy_headers = {
            "Host": "proxy.example",
            "Origin": "https://proxy.example",
            "Authorization": "Bearer test-control-token",
        }
        code, _ = _http_json(url, "POST", "/api/local-ai/start", body={}, headers=proxy_headers)
        assert code == 403
        code, _ = _http_json(url, "POST", "/api/local-ai/stop", body={}, headers=proxy_headers)
        assert code == 403

        code, proxy_status = _http_json(
            url,
            "GET",
            "/api/llm-status",
            headers={"Host": "proxy.example", "Origin": "https://proxy.example"},
        )
        assert code == 200
        assert proxy_status["key_present"] is False
        assert proxy_status["local_ai"]["state"] == "unavailable"
        assert proxy_status["local_ai"]["configured"] is False
        assert proxy_status["local_ai"]["reason"] == "local_only"

        spasm = "PUSH_INT 2\nPUSH_INT 3\nOP 1\nCALL_BUILTIN 0 1\nHALT\n"
        code, proxy_refine = _http_json(
            url,
            "POST",
            "/api/refine-py",
            body={"py": "print(1)\n", "spasm": spasm, "src_kind": "spasm"},
            headers={"Host": "proxy.example", "Origin": "https://proxy.example"},
        )
        assert code == 400
        assert proxy_refine["error"] == "no_key"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.slow
def test_explicit_external_provider_takes_precedence_over_local_sidecar(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

    # 1. Per-request X-LLM-Base-URL / X-LLM-Key wins over ready local sidecar.
    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        local_ai=True,
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        _wait_local_ai_state(url, {"ready"}, httpd=httpd, log_path=log_path)
        code, status = _http_json(
            url,
            "GET",
            "/api/llm-status",
            headers={
                "X-LLM-Base-URL": "https://remote.example/v1",
                "X-LLM-Model": "remote-model",
                "X-LLM-Key": "sk-remote",
            },
        )
        assert code == 200
        assert status["base_url"] == "https://remote.example/v1"
        assert status["model"] == "remote-model"
        assert status["key_present"] is True
        assert status["key_source"] == "header"
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 2. Explicit configured server remote API key also wins over ready local sidecar.
    httpd2, url2 = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        local_ai=True,
        llm=LLMConfig(
            base_url="https://remote.example/v1",
            api_key="server-remote-key",
            model="remote-model",
        ),
        _local_ai_config=cfg,
    )
    try:
        _wait_local_ai_state(url2, {"ready"}, httpd=httpd2, log_path=log_path)
        code, status = _http_json(url2, "GET", "/api/llm-status")
        assert code == 200
        assert status["base_url"] == "https://remote.example/v1"
        assert status["model"] == "remote-model"
        assert status["key_source"] != "local_ai"
    finally:
        httpd2.shutdown()
        httpd2.server_close()


@pytest.mark.slow
def test_local_ai_crash_fault_isolation_and_retry(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "crash")

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        _stop_token="test-control-token",
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        headers = {"Authorization": "Bearer test-control-token"}
        code, _ = _http_json(url, "POST", "/api/local-ai/start", body={}, headers=headers)
        assert code in (202, 502)

        err_status = _wait_local_ai_state(url, {"error"}, httpd=httpd, log_path=log_path)
        assert err_status["key_present"] is False
        assert "CUDA out of memory" in (err_status["local_ai"].get("error") or "")
        assert any("CUDA out of memory" in line for line in err_status["local_ai"].get("stderr_tail", []))

        # Starlette OPT_SP server remains healthy after sidecar crash.
        h_code, health = _http_json(url, "GET", "/__opt_sp/health")
        assert h_code == 200
        assert "checks" in health

        # Retry succeeds once the underlying error condition is resolved.
        monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
        monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")
        code, retry_resp = _http_json(url, "POST", "/api/local-ai/start", body={}, headers=headers)
        assert code in (200, 202)
        assert retry_resp["ok"] is True

        ready_status = _wait_local_ai_state(url, {"ready"}, httpd=httpd, log_path=log_path)
        assert ready_status["key_present"] is True
        assert ready_status["local_ai"]["state"] == "ready"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.slow
def test_local_ai_noisy_stdout_does_not_deadlock(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "noisy")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        local_ai=True,
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        ready_status = _wait_local_ai_state(url, {"ready"}, timeout=15.0, httpd=httpd, log_path=log_path)
        assert ready_status["local_ai"]["state"] == "ready"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.slow
def test_local_ai_idle_timeout_stops_sidecar_and_status_polls_do_not_reset_clock(
    tmp_path: Path,
    monkeypatch,
) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path, idle_timeout=0.7)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        local_ai=True,
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        _wait_local_ai_state(url, {"ready"}, httpd=httpd, log_path=log_path)
        proc = httpd._ctx.local_ai._proc
        assert proc is not None

        # Continuous /api/llm-status polling (touch_sidecar=False) must NOT keep it alive forever.
        stopped = _wait_local_ai_state(url, {"stopped"}, timeout=5.0, httpd=httpd, log_path=log_path)
        assert stopped["local_ai"]["state"] == "stopped"
        assert stopped["key_present"] is False
        assert proc.poll() is not None
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.slow
def test_opt_sp_stop_endpoint_terminates_local_ai_sidecar(tmp_path: Path, monkeypatch) -> None:
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        local_ai=True,
        _stop_token="test-control-token",
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=cfg,
    )
    try:
        _wait_local_ai_state(url, {"ready"}, httpd=httpd, log_path=log_path)
        proc = httpd._ctx.local_ai._proc
        assert proc is not None

        code, body = _http_json(
            url,
            "POST",
            "/__opt_sp/stop",
            headers={"Authorization": "Bearer test-control-token"},
        )
        assert code == 202, body

        httpd._thread.join(timeout=10.0)
        assert not httpd._thread.is_alive()
        assert proc.poll() is not None
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_cli_local_ai_flags_forward_in_background_mode(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_start_background(host: str, port: int, open_browser: bool, extra_flags: list[str] | None = None) -> None:
        captured["host"] = host
        captured["port"] = port
        captured["open_browser"] = open_browser
        captured["extra_flags"] = list(extra_flags or [])

    monkeypatch.setattr(opt_sp_server, "_start_background", fake_start_background)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "spacelang-opt-sp",
            "--background",
            "--no-browser",
            "--port", "8123",
            "--local-ai",
            "--local-ai-model", "models/Qwen3.5-4B-Q4_K_M.gguf",
            "--local-ai-bin", "/usr/local/bin/llama-server",
            "--local-ai-idle-timeout", "300",
            "--local-ai-ctx-size", "4096",
        ],
    )
    opt_sp_server._cli()
    assert captured["port"] == 8123
    assert captured["open_browser"] is False
    flags = captured["extra_flags"]
    assert "--local-ai" in flags
    assert flags[flags.index("--local-ai-model") + 1] == "models/Qwen3.5-4B-Q4_K_M.gguf"
    assert flags[flags.index("--local-ai-bin") + 1] == "/usr/local/bin/llama-server"
    assert flags[flags.index("--local-ai-idle-timeout") + 1] == "300.0"
    assert flags[flags.index("--local-ai-ctx-size") + 1] == "4096"


# ------------------------------------------------------------------ One-Click Provisioning Tests


def test_provisioner_host_platform_detection_and_release_selection() -> None:
    from spacelang.opt_sp import local_llm_provisioner as prov

    mac_arm = prov.detect_host_platform(system_override="darwin", machine_override="arm64")
    assert (mac_arm.os_family, mac_arm.arch, mac_arm.accelerator) == ("darwin", "arm64", "metal")
    assert "-bin-macos-arm64.tar.gz" in mac_arm.asset_suffixes

    mac_x64 = prov.detect_host_platform(system_override="darwin", machine_override="x86_64")
    assert (mac_x64.os_family, mac_x64.arch, mac_x64.accelerator) == ("darwin", "x86_64", "cpu")

    win_vk = prov.detect_host_platform(system_override="win32", machine_override="AMD64", has_vulkan_override=True)
    assert (win_vk.os_family, win_vk.arch, win_vk.accelerator, win_vk.binary_name) == (
        "windows",
        "x86_64",
        "vulkan",
        "llama-server.exe",
    )
    assert win_vk.asset_suffixes[0] == "-bin-win-vulkan-x64.zip"

    win_cpu = prov.detect_host_platform(system_override="win32", machine_override="AMD64", has_vulkan_override=False)
    assert win_cpu.accelerator == "cpu" and win_cpu.asset_suffixes[0] == "-bin-win-cpu-x64.zip"

    lin_vk = prov.detect_host_platform(system_override="linux", machine_override="x86_64", has_vulkan_override=True)
    assert lin_vk.accelerator == "vulkan" and lin_vk.asset_suffixes[0] == "-bin-ubuntu-vulkan-x64.tar.gz"

    lin_cpu = prov.detect_host_platform(system_override="linux", machine_override="x86_64", has_vulkan_override=False)
    assert lin_cpu.accelerator == "cpu" and lin_cpu.asset_suffixes[0] == "-bin-ubuntu-x64.tar.gz"

    with pytest.raises(prov.ProvisionError) as exc_info:
        prov.detect_host_platform(system_override="freebsd", machine_override="x86_64")
    assert exc_info.value.code == "unsupported_platform"

    # Reject ancient llama.cpp builds older than Qwen3.5 support (b7973).
    with pytest.raises(prov.ProvisionError) as old_exc:
        prov._select_release_asset({"tag_name": "b5000", "assets": []}, mac_arm)
    assert old_exc.value.code == "unsupported_platform"

    # Verify asset selection picks Vulkan over CPU when available and captures SHA-256 digest.
    fake_sha = "a" * 64
    rel = {
        "tag_name": "b8550",
        "assets": [
            {
                "name": "llama-b8550-bin-win-cpu-x64.zip",
                "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b8550/llama-b8550-bin-win-cpu-x64.zip",
                "size": 1000,
                "digest": f"sha256:{'b' * 64}",
            },
            {
                "name": "llama-b8550-bin-win-vulkan-x64.zip",
                "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b8550/llama-b8550-bin-win-vulkan-x64.zip",
                "size": 2000,
                "digest": f"sha256:{fake_sha}",
            },
        ],
    }
    chosen = prov._select_release_asset(rel, win_vk)
    assert chosen.asset_name == "llama-b8550-bin-win-vulkan-x64.zip"
    assert chosen.sha256 == fake_sha and chosen.size == 2000

    # Regression: GitHub /releases?per_page=15 skips metadata-only semver releases (v1.2.0 with
    # only nightly-tag.txt), drafts, old builds (< b7973), and incomplete CI builds to pick b13435.
    releases_list = [
        {
            "tag_name": "v1.2.0",
            "draft": False,
            "assets": [
                {
                    "name": "nightly-tag.txt",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/v1.2.0/nightly-tag.txt",
                    "size": 12,
                }
            ],
        },
        {
            "tag_name": "b13436",
            "draft": True,
            "assets": [
                {
                    "name": "llama-b13436-bin-win-vulkan-x64.zip",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13436/llama-b13436-bin-win-vulkan-x64.zip",
                    "size": 2500,
                }
            ],
        },
        {
            "tag_name": "b13435",
            "draft": False,
            "assets": [
                {
                    "name": "llama-b13435-bin-win-vulkan-x64.zip",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-win-vulkan-x64.zip",
                    "size": 3000,
                    "digest": f"sha256:{'c' * 64}",
                },
                {
                    "name": "llama-b13435-bin-macos-arm64.tar.gz",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-macos-arm64.tar.gz",
                    "size": 2800,
                    "digest": f"sha256:{'d' * 64}",
                },
            ],
        },
        {
            "tag_name": "b13433",
            "draft": False,
            "assets": [
                {
                    "name": "llama-b13433-bin-win-vulkan-x64.zip",
                    "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13433/llama-b13433-bin-win-vulkan-x64.zip",
                    "size": 2900,
                    "digest": f"sha256:{'e' * 64}",
                }
            ],
        },
    ]
    picked_win = prov._select_asset_from_releases(releases_list, win_vk)
    assert picked_win.tag == "b13435"
    assert picked_win.asset_name == "llama-b13435-bin-win-vulkan-x64.zip"
    assert picked_win.sha256 == "c" * 64

    picked_mac = prov._select_asset_from_releases(releases_list, mac_arm)
    assert picked_mac.tag == "b13435"
    assert picked_mac.asset_name == "llama-b13435-bin-macos-arm64.tar.gz"
    assert picked_mac.sha256 == "d" * 64

    # HF tree GGUF discovery: prefers branded SpaceLang-Qwen3.5-4B.Q4_K_M.gguf (root over
    # subfolders, lexicographically newest subfolder), while cleanly falling back to legacy
    # Qwen3.5-4B.Q4_K_M.gguf / Q4_K_M uploads when no SpaceLang-branded file is present yet.
    assert prov.DEFAULT_HF_MODEL_FILENAME == "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"
    tree_subfolders = [
        {"type": "file", "path": "run01/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", "lfs": {"size": 100, "oid": "1" * 64}},
        {"type": "file", "path": "run02_1_preview/Qwen3.5-4B.Q4_K_M.gguf", "lfs": {"size": 200, "oid": "2" * 64}},
        {"type": "file", "path": "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", "lfs": {"size": 300, "oid": "3" * 64}},
    ]
    picked_base = prov._select_gguf_from_tree(
        tree_subfolders,
        repo=prov.DEFAULT_HF_MODEL_REPO,
        preferred_filename=prov.DEFAULT_HF_MODEL_FILENAME,
    )
    assert picked_base.filename == "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"
    assert picked_base.sha256 == "3" * 64

    # Fallback pool: compatible with current run02_1_preview/Qwen3.5-4B.Q4_K_M.gguf uploads.
    tree_fallback = [
        {"type": "file", "path": "run02_1_preview/Qwen3.5-4B.Q4_K_M.gguf", "lfs": {"size": 200, "oid": "2" * 64}},
        {"type": "file", "path": "run03/spacelang-qwen3.5-4b-q4_k_m.gguf", "lfs": {"size": 300, "oid": "3" * 64}},
    ]
    picked_fb = prov._select_gguf_from_tree(
        tree_fallback,
        repo=prov.DEFAULT_HF_MODEL_REPO,
        preferred_filename=prov.DEFAULT_HF_MODEL_FILENAME,
    )
    assert picked_fb.filename == "run03/spacelang-qwen3.5-4b-q4_k_m.gguf"

    # Root file still takes priority over versioned subfolders when present.
    tree_with_root = [
        *tree_subfolders,
        {"type": "file", "path": "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf", "lfs": {"size": 400, "oid": "4" * 64}},
    ]
    picked_root = prov._select_gguf_from_tree(
        tree_with_root,
        repo=prov.DEFAULT_HF_MODEL_REPO,
        preferred_filename=prov.DEFAULT_HF_MODEL_FILENAME,
    )
    assert picked_root.filename == "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"

    # Explicit subfolder pin selects that exact subfolder even if a newer one exists.
    picked_exact = prov._select_gguf_from_tree(
        tree_subfolders,
        repo=prov.DEFAULT_HF_MODEL_REPO,
        preferred_filename="run02_1_preview/Qwen3.5-4B.Q4_K_M.gguf",
    )
    assert picked_exact.filename == "run02_1_preview/Qwen3.5-4B.Q4_K_M.gguf"


def test_provisioner_archive_extraction_preserves_libs_and_blocks_traversal(tmp_path: Path) -> None:
    import io
    import tarfile
    import zipfile
    from spacelang.opt_sp import local_llm_provisioner as prov

    # 1. Multi-file Windows zip preserves sibling DLLs next to llama-server.exe.
    good_zip = tmp_path / "llama-b8550-bin-win-vulkan-x64.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("llama-server.exe", b"MZ-mock-binary")
        zf.writestr("ggml.dll", b"MZ-ggml")
        zf.writestr("llama.dll", b"MZ-llama")
    extracted_win = prov.extract_llama_archive(
        good_zip, tmp_path / "bin_win", binary_name="llama-server.exe"
    )
    assert extracted_win == tmp_path / "bin_win" / "llama-server.exe"
    assert (tmp_path / "bin_win" / "ggml.dll").is_file()
    assert (tmp_path / "bin_win" / "llama.dll").is_file()

    # 2. Multi-file tar.gz preserves nested shared libs next to llama-server.
    good_tar = tmp_path / "llama-b8550-bin-ubuntu-x64.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        for rel_name, payload in (("build/bin/llama-server", b"#!/bin/sh\n"), ("build/bin/libggml.so", b"ELF")):
            ti = tarfile.TarInfo(rel_name)
            ti.size = len(payload)
            ti.mode = 0o755
            tf.addfile(ti, io.BytesIO(payload))
    extracted_lin = prov.extract_llama_archive(
        good_tar, tmp_path / "bin_lin", binary_name="llama-server"
    )
    assert extracted_lin.name == "llama-server" and extracted_lin.is_file()
    assert (extracted_lin.parent / "libggml.so").is_file()

    # 3. Zip-slip traversal rejected.
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", b"pwn")
    with pytest.raises(prov.ProvisionError) as z_exc:
        prov.extract_llama_archive(bad_zip, tmp_path / "out_z", binary_name="llama-server.exe")
    assert z_exc.value.code == "archive_error"

    # 4. Tar symlink rejected.
    bad_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        sym = tarfile.TarInfo("llama-server")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/bin/sh"
        tf.addfile(sym)
    with pytest.raises(prov.ProvisionError) as t_exc:
        prov.extract_llama_archive(bad_tar, tmp_path / "out_t", binary_name="llama-server")
    assert t_exc.value.code == "archive_error"


def test_provisioner_resumable_download_redirect_auth_strip_and_integrity(tmp_path: Path) -> None:
    import hashlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import socketserver
    from threading import Event, Thread
    from spacelang.opt_sp import local_llm_provisioner as prov

    # 1. URL allowlist enforcement.
    prov.validate_download_url("https://huggingface.co/dawenwenL/spacelang-qwen3.5-4b-gguf/resolve/main/a.gguf")
    prov.validate_download_url("https://cdn-lfs-us-1.hf.co/obj/abc")
    prov.validate_download_url("https://objects.githubusercontent.com/github-production-release-asset/1")
    with pytest.raises(prov.ProvisionError):
        prov.validate_download_url("http://huggingface.co/insecure.gguf")
    with pytest.raises(prov.ProvisionError):
        prov.validate_download_url("https://evil.example/model.gguf")

    payload = b"GGUF" + (b"0123456789abcdef" * 8192)  # ~131 KiB
    payload_sha = hashlib.sha256(payload).hexdigest()
    recorded_auth: dict[str, str | None] = {}
    recorded_ranges: list[str | None] = []

    class _FastServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def server_bind(self) -> None:
            socketserver.TCPServer.server_bind(self)
            self.server_name = self.server_address[0]
            self.server_port = self.server_address[1]

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            del fmt, args

        def do_GET(self) -> None:
            if self.path == "/private":
                self.send_response(401)
                self.end_headers()
                return
            if self.path == "/hf-redirect":
                recorded_auth["origin"] = self.headers.get("Authorization")
                port = self.server.server_port
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{port}/cdn-model")
                self.end_headers()
                return
            if self.path == "/cdn-model":
                recorded_auth["cdn"] = self.headers.get("Authorization")
                rng = self.headers.get("Range")
                recorded_ranges.append(rng)
                if rng and rng.startswith("bytes="):
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    chunk = payload[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path == "/bad-magic":
                bad = b"NOTG" + b"x" * 64
                self.send_response(200)
                self.send_header("Content-Length", str(len(bad)))
                self.end_headers()
                self.wfile.write(bad)
                return
            self.send_response(404)
            self.end_headers()

    srv = _FastServer(("127.0.0.1", 0), _Handler)
    port = srv.server_port
    th = Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # 2. Cross-origin redirect strips Authorization (127.0.0.1 -> localhost) + Range resume from .part.
        dest = tmp_path / "Qwen3.5-4B.Q4_K_M.gguf"
        part = dest.with_name(dest.name + ".part")
        half = len(payload) // 2
        part.write_bytes(payload[:half])

        got = prov.download_file_resumable(
            f"http://127.0.0.1:{port}/hf-redirect",
            dest,
            expected_size=len(payload),
            expected_sha256=payload_sha,
            require_gguf_magic=True,
            token="secret-hf-tok",
            auth_hosts=frozenset({"127.0.0.1"}),
            min_free_buffer_bytes=0,
            allow_loopback_http=True,
        )
        assert got == dest and dest.read_bytes() == payload
        assert not part.exists()
        assert recorded_auth["origin"] == "Bearer secret-hf-tok"
        assert recorded_auth["cdn"] is None
        assert recorded_ranges[-1] == f"bytes={half}-"

        # 3. Bad SHA-256 and bad GGUF magic reject cleanly and delete corrupt .part.
        bad_sha_dest = tmp_path / "bad_sha.gguf"
        with pytest.raises(prov.ProvisionError) as sha_exc:
            prov.download_file_resumable(
                f"http://127.0.0.1:{port}/cdn-model",
                bad_sha_dest,
                expected_sha256="0" * 64,
                require_gguf_magic=True,
                min_free_buffer_bytes=0,
                allow_loopback_http=True,
            )
        assert sha_exc.value.code == "integrity_error"
        assert not bad_sha_dest.exists()
        assert not bad_sha_dest.with_name(bad_sha_dest.name + ".part").exists()

        bad_magic_dest = tmp_path / "bad_magic.gguf"
        bad_magic_sha = hashlib.sha256(b"NOTG" + b"x" * 64).hexdigest()
        with pytest.raises(prov.ProvisionError) as mag_exc:
            prov.download_file_resumable(
                f"http://127.0.0.1:{port}/bad-magic",
                bad_magic_dest,
                expected_sha256=bad_magic_sha,
                require_gguf_magic=True,
                min_free_buffer_bytes=0,
                allow_loopback_http=True,
            )
        assert mag_exc.value.code == "integrity_error"

        # 4. 401 returns actionable auth_required error mentioning HF_TOKEN.
        with pytest.raises(prov.ProvisionError) as auth_exc:
            prov.download_file_resumable(
                f"http://127.0.0.1:{port}/private",
                tmp_path / "priv.gguf",
                expected_sha256=payload_sha,
                min_free_buffer_bytes=0,
                allow_loopback_http=True,
            )
        assert auth_exc.value.code == "auth_required"
        assert "HF_TOKEN" in auth_exc.value.message

        # 5. Cancellation mid-download leaves .part intact for seamless resume.
        cancel_ev = Event()
        cancel_dest = tmp_path / "cancelled.gguf"

        def _cancel_on_first_chunk(dl: int, _tot: int | None, _spd: float) -> None:
            if dl > 0:
                cancel_ev.set()

        with pytest.raises(prov.ProvisionCancelled):
            prov.download_file_resumable(
                f"http://127.0.0.1:{port}/cdn-model",
                cancel_dest,
                expected_sha256=payload_sha,
                cancel_event=cancel_ev,
                progress_cb=_cancel_on_first_chunk,
                min_free_buffer_bytes=0,
                allow_loopback_http=True,
            )
        assert not cancel_dest.exists()
        assert cancel_dest.with_name(cancel_dest.name + ".part").is_file()
    finally:
        srv.shutdown()
        srv.server_close()


def test_provisioner_supply_chain_traversal_fail_closed_and_verified_cache(tmp_path: Path) -> None:
    import hashlib
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import io
    import socketserver
    from threading import Thread
    import zipfile
    from spacelang.opt_sp import local_llm_provisioner as prov

    win_vk = prov.detect_host_platform(system_override="win32", machine_override="AMD64", has_vulkan_override=True)

    # 1. Crafted release metadata with path-traversal asset_name is rejected before any file write/unlink.
    sentinel_outside = tmp_path / "escape-bin-win-vulkan-x64.zip"
    sentinel_outside.write_bytes(b"keep-me-intact")
    crafted_release = {
        "tag_name": "b13547",
        "assets": [
            {
                "name": "llama-../../escape-bin-win-vulkan-x64.zip",
                "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13547/x.zip",
                "size": 123,
                "digest": f"sha256:{'a' * 64}",
            }
        ],
    }
    with pytest.raises(prov.ProvisionError) as trav_exc:
        prov._select_release_asset(crafted_release, win_vk)
    assert trav_exc.value.code == "archive_error"
    assert sentinel_outside.read_bytes() == b"keep-me-intact"

    # Also reject traversal directly in _resolve_contained_path and HF model paths.
    with pytest.raises(prov.ProvisionError) as cont_exc:
        prov._resolve_contained_path(tmp_path / "downloads", "llama-../../escape.zip")
    assert cont_exc.value.code == "archive_error"
    with pytest.raises(prov.ProvisionError) as hf_trav_exc:
        prov._select_gguf_from_tree(
            [{"type": "file", "path": "../evil.gguf", "lfs": {"size": 100, "oid": "1" * 64}}],
            repo="owner/repo",
            preferred_filename=None,
        )
    assert hf_trav_exc.value.code == "archive_error"

    # 2. Missing digest fails closed by default in release resolution and download_file_resumable.
    no_digest_release = {
        "tag_name": "b13547",
        "assets": [
            {
                "name": "llama-b13547-bin-win-vulkan-x64.zip",
                "browser_download_url": "https://github.com/ggml-org/llama.cpp/releases/download/b13547/llama-b13547-bin-win-vulkan-x64.zip",
                "size": 100,
            }
        ],
    }
    with pytest.raises(prov.ProvisionError) as nod_exc:
        prov._select_release_asset(no_digest_release, win_vk)
    assert nod_exc.value.code == "integrity_error"
    # Explicit opt-in still allows custom unsigned releases.
    opt_in = prov._select_release_asset(no_digest_release, win_vk, require_sha256=False)
    assert opt_in.sha256 is None

    # Build a mock loopback GitHub + Hugging Face server to test full provision_local_ai end-to-end.
    zip_buf = io.BytesIO()
    bin_bytes = b"MZ-verified-llama-server-b13547"
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("llama-server.exe", bin_bytes)
        zf.writestr("ggml.dll", b"MZ-ggml-lib")
    zip_bytes = zip_buf.getvalue()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    model_bytes = b"GGUF" + b"spacelang-4b-weights-payload" * 256
    model_sha = hashlib.sha256(model_bytes).hexdigest()
    hits = {"zip": 0, "model": 0}
    mode = {"omit_bin_digest": False}

    class _FastServer(ThreadingHTTPServer):
        allow_reuse_address = True

        def server_bind(self) -> None:
            socketserver.TCPServer.server_bind(self)
            self.server_name = self.server_address[0]
            self.server_port = self.server_address[1]

    class _ProvHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            del fmt, args

        def do_GET(self) -> None:
            port = self.server.server_port
            if self.path.startswith("/repos/ggml-org/llama.cpp/releases"):
                asset: dict[str, Any] = {
                    "name": "llama-b13547-bin-win-vulkan-x64.zip",
                    "browser_download_url": f"http://127.0.0.1:{port}/dl/llama-b13547-bin-win-vulkan-x64.zip",
                    "size": len(zip_bytes),
                }
                if not mode["omit_bin_digest"]:
                    asset["digest"] = f"sha256:{zip_sha}"
                body = json.dumps([{"tag_name": "b13547", "draft": False, "assets": [asset]}]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/dl/llama-b13547-bin-win-vulkan-x64.zip":
                hits["zip"] += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(zip_bytes)))
                # Even if the download endpoint sends a self-attested X-Linked-Etag,
                # download_file_resumable must never trust it in place of metadata digest.
                self.send_header("X-Linked-Etag", f'"{zip_sha}"')
                self.end_headers()
                self.wfile.write(zip_bytes)
                return
            if self.path.startswith("/api/models/dawenwenL/spacelang-qwen3.5-4b-gguf/tree/main"):
                body = json.dumps(
                    [
                        {
                            "type": "file",
                            "path": "run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
                            "lfs": {"size": len(model_bytes), "oid": model_sha},
                        }
                    ]
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/dawenwenL/spacelang-qwen3.5-4b-gguf/resolve/main/run03/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf":
                hits["model"] += 1
                self.send_response(200)
                self.send_header("Content-Length", str(len(model_bytes)))
                self.send_header("X-Linked-Etag", f'"{model_sha}"')
                self.end_headers()
                self.wfile.write(model_bytes)
                return
            self.send_response(404)
            self.end_headers()

    srv = _FastServer(("127.0.0.1", 0), _ProvHandler)
    port = srv.server_port
    th = Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        cache_dir = tmp_path / "cache"
        cfg_path = tmp_path / "local_ai.json"

        # 3. Direct download without expected_sha256 fails closed even if X-Linked-Etag is present.
        no_sha_dest = tmp_path / "unverified.zip"
        with pytest.raises(prov.ProvisionError) as x_exc:
            prov.download_file_resumable(
                f"{base}/dl/llama-b13547-bin-win-vulkan-x64.zip",
                no_sha_dest,
                min_free_buffer_bytes=0,
                allow_loopback_http=True,
            )
        assert x_exc.value.code == "integrity_error"
        assert not no_sha_dest.exists()
        assert hits["zip"] == 0

        # 4. Provisioning against a release omitting digest fails closed and leaves no promoted binary.
        mode["omit_bin_digest"] = True
        with pytest.raises(prov.ProvisionError) as p_nod_exc:
            prov.provision_local_ai(
                cache_dir=cache_dir,
                config_path=cfg_path,
                host_platform=win_vk,
                github_api_base=base,
                hf_base_url=base,
                min_free_buffer_bytes=0,
                allow_loopback_http=True,
                search_system_path=False,
            )
        assert p_nod_exc.value.code == "integrity_error"
        assert not (cache_dir / "bin").exists()

        # 5. Full verified provision succeeds and persists SHA-256 provenance to local_ai.json.
        mode["omit_bin_digest"] = False
        res1 = prov.provision_local_ai(
            cache_dir=cache_dir,
            config_path=cfg_path,
            host_platform=win_vk,
            github_api_base=base,
            hf_base_url=base,
            min_free_buffer_bytes=0,
            allow_loopback_http=True,
            search_system_path=False,
        )
        assert res1.binary_reused is False and res1.model_reused is False
        assert hits == {"zip": 1, "model": 1}
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert saved["provisioned_tag"] == "b13547"
        assert saved["provisioned_binary_sha256"] == hashlib.sha256(bin_bytes).hexdigest()
        assert saved["provisioned_archive_sha256"] == zip_sha
        assert saved["provisioned_model_sha256"] == model_sha

        # 6. Second run reuses both verified cached binary and verified cached GGUF without re-downloading.
        res2 = prov.provision_local_ai(
            cache_dir=cache_dir,
            config_path=cfg_path,
            host_platform=win_vk,
            github_api_base=base,
            hf_base_url=base,
            min_free_buffer_bytes=0,
            allow_loopback_http=True,
            search_system_path=False,
        )
        assert res2.binary_reused is True and res2.model_reused is True
        assert hits == {"zip": 1, "model": 1}

        # 7. Tampering with cached binary (or cached GGUF keeping exact size & 'GGUF' magic) forces re-download.
        res1.binary_path.write_bytes(b"MZ-TAMPERED-BINARY-PAYLOAD-0000")
        tampered_model = bytearray(model_bytes)
        tampered_model[-1] ^= 0xFF
        res1.model_path.write_bytes(bytes(tampered_model))

        res3 = prov.provision_local_ai(
            existing_binary_path=res1.binary_path,
            existing_model_path=res1.model_path,
            cache_dir=cache_dir,
            config_path=cfg_path,
            host_platform=win_vk,
            github_api_base=base,
            hf_base_url=base,
            min_free_buffer_bytes=0,
            allow_loopback_http=True,
            search_system_path=False,
        )
        assert res3.binary_reused is False and res3.model_reused is False
        assert hits == {"zip": 2, "model": 2}
        assert res3.binary_path.read_bytes() == bin_bytes
        assert res3.model_path.read_bytes() == model_bytes

        # 8. Cached binary older than MIN_QWEN35_LLAMA_BUILD (b5000) is never reused even if listed in config.
        old_cache = tmp_path / "old_cache"
        old_bin = old_cache / "bin" / "llama-cpp-b5000" / "llama-server.exe"
        old_bin.parent.mkdir(parents=True)
        old_bin.write_bytes(b"MZ-ancient")
        assert prov.find_cached_llama_binary(old_cache, binary_name="llama-server.exe") is None
        old_cfg = tmp_path / "old_local_ai.json"
        prov.save_trusted_local_config(
            model_path=res3.model_path,
            binary_path=old_bin,
            config_path=old_cfg,
            extra_meta={
                "provisioned_tag": "b5000",
                "provisioned_binary_sha256": hashlib.sha256(b"MZ-ancient").hexdigest(),
            },
        )
        res4 = prov.provision_local_ai(
            existing_binary_path=old_bin,
            cache_dir=old_cache,
            config_path=old_cfg,
            host_platform=win_vk,
            github_api_base=base,
            hf_base_url=base,
            min_free_buffer_bytes=0,
            allow_loopback_http=True,
            search_system_path=False,
        )
        assert res4.binary_reused is False
        assert res4.release_tag == "b13547"
        assert hits["zip"] == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_local_ai_provision_state_machine_cancel_error_and_security(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from threading import Event
    from spacelang.opt_sp import local_llm_provisioner as prov

    mock_cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

    unconfigured = local_llm.LocalAIConfig(
        enabled=False,
        model_path=None,
        binary_path=None,
        ctx_size=8192,
        startup_timeout=10.0,
        _launcher_prefix=(sys.executable,),
    )

    gate_bin = Event()
    gate_model = Event()
    seen_phases: list[str] = []
    mode_box = {"mode": "happy"}

    def _fake_provision(**kwargs: Any) -> prov.ProvisionResult:
        cb = kwargs.get("progress_cb")
        cancel_ev: Event = kwargs["cancel_event"]
        if mode_box["mode"] == "auth_error":
            raise prov.ProvisionError("auth_required", "Access denied (HTTP 401). Set HF_TOKEN.")
        if cb:
            cb("downloading_binary", {"bytes_downloaded": 5 * 1024 * 1024, "total_bytes": 10 * 1024 * 1024, "percent": 50.0, "speed_mbps": 12.5, "detail": "Downloading llama-server..."})
        seen_phases.append("downloading_binary")
        while not gate_bin.is_set():
            if cancel_ev.is_set():
                raise prov.ProvisionCancelled()
            time.sleep(0.02)
        if cancel_ev.is_set():
            raise prov.ProvisionCancelled()

        if cb:
            cb("downloading_model", {"bytes_downloaded": 100 * 1024 * 1024, "total_bytes": 200 * 1024 * 1024, "percent": 50.0, "speed_mbps": 25.0, "detail": "Downloading Qwen3.5-4B.Q4_K_M.gguf..."})
        seen_phases.append("downloading_model")
        while not gate_model.is_set():
            if cancel_ev.is_set():
                raise prov.ProvisionCancelled()
            time.sleep(0.02)
        if cancel_ev.is_set():
            raise prov.ProvisionCancelled()

        cfg_path = prov.save_trusted_local_config(
            model_path=mock_cfg.model_path,
            binary_path=mock_cfg.binary_path,
            config_path=tmp_path / "local_ai.json",
        )
        return prov.ProvisionResult(
            binary_path=mock_cfg.binary_path,
            model_path=mock_cfg.model_path,
            config_path=cfg_path,
            release_tag="b8550",
            model_repo=prov.DEFAULT_HF_MODEL_REPO,
            model_file="Qwen3.5-4B.Q4_K_M.gguf",
            binary_reused=False,
            model_reused=False,
        )

    httpd, url = opt_sp_server.server(
        port=0,
        open_browser=False,
        blocking=False,
        _stop_token="prov-ctrl-token",
        allowed_hosts=["studio.example.com"],
        llm=LLMConfig(base_url="https://api.example/v1", api_key=None, model="remote"),
        _local_ai_config=unconfigured,
        _local_ai_provision_fn=_fake_provision,
    )
    try:
        # 1. Security: missing token / wrong token / reverse-proxied host all rejected with 403.
        c_no_tok, _ = _http_json(url, "POST", "/api/local-ai/provision")
        assert c_no_tok == 403
        c_bad_tok, _ = _http_json(
            url, "POST", "/api/local-ai/provision", headers={"Authorization": "Bearer wrong"}
        )
        assert c_bad_tok == 403
        proxy_headers = {
            "Host": "studio.example.com",
            "Origin": "https://studio.example.com",
        }
        c_proxy, _ = _http_json(
            url,
            "POST",
            "/api/local-ai/provision",
            headers={**proxy_headers, "Authorization": "Bearer prov-ctrl-token"},
        )
        assert c_proxy == 403
        c_remote_st, remote_st = _http_json(
            url, "GET", "/api/llm-status", headers=proxy_headers
        )
        assert c_remote_st == 200
        assert remote_st["local_ai"]["can_provision"] is False
        assert remote_st["local_ai"]["reason"] == "local_only"

        # 2. Auth error surfaces actionable error_code + message via /api/llm-status.
        mode_box["mode"] = "auth_error"
        c_err, _ = _http_json(
            url, "POST", "/api/local-ai/provision", headers={"Authorization": "Bearer prov-ctrl-token"}
        )
        assert c_err in (202, 502)
        err_st = _wait_local_ai_state(url, {"error"}, timeout=5.0, httpd=httpd, log_path=log_path)
        assert err_st["local_ai"]["error_code"] == "auth_required"
        assert "HF_TOKEN" in (err_st["local_ai"]["error"] or "")

        # 3. Cancel mid-download cleanly returns to unavailable without crashing.
        mode_box["mode"] = "happy"
        gate_bin.clear()
        gate_model.clear()
        c_p1, b_p1 = _http_json(
            url, "POST", "/api/local-ai/provision", headers={"Authorization": "Bearer prov-ctrl-token"}
        )
        assert c_p1 == 202 and b_p1["ok"] is True
        dl_st = _wait_local_ai_state(url, {"downloading_binary"}, timeout=5.0, httpd=httpd, log_path=log_path)
        assert dl_st["local_ai"]["provisioning"]["active"] is True

        c_can, b_can = _http_json(
            url, "POST", "/api/local-ai/provision/cancel", headers={"Authorization": "Bearer prov-ctrl-token"}
        )
        assert c_can == 200 and b_can["local_ai"]["state"] == "unavailable"
        assert b_can["local_ai"]["provisioning"] is None

        # 4. Full happy path: unavailable -> downloading_binary -> downloading_model -> starting -> ready.
        c_p2, _ = _http_json(
            url, "POST", "/api/local-ai/provision", headers={"Authorization": "Bearer prov-ctrl-token"}
        )
        assert c_p2 == 202
        _wait_local_ai_state(url, {"downloading_binary"}, timeout=5.0, httpd=httpd, log_path=log_path)
        gate_bin.set()
        m_st = _wait_local_ai_state(url, {"downloading_model"}, timeout=5.0, httpd=httpd, log_path=log_path)
        assert m_st["local_ai"]["provisioning"]["percent"] == 50.0
        assert m_st["local_ai"]["provisioning"]["speed_mbps"] == 25.0
        gate_model.set()

        ready_st = _wait_local_ai_state(url, {"ready"}, timeout=15.0, httpd=httpd, log_path=log_path)
        assert ready_st["local_ai"]["state"] == "ready"
        assert ready_st["local_ai"]["configured"] is True
        assert ready_st["key_source"] == "local_ai"
        assert (tmp_path / "local_ai.json").is_file()
        # Dedicated owner thread must remain alive for the lifetime of llama-server
        # (critical for Linux PR_SET_PDEATHSIG which tracks spawning TID, not PID).
        assert httpd._ctx.local_ai._owner_thread is not None
        assert httpd._ctx.local_ai._owner_thread.is_alive()

        # 5. Explicit manual CLI overrides still take precedence over provisioned local_ai.json.
        manual_model = tmp_path / "manual_override.gguf"
        manual_model.write_bytes(b"GGUF-manual")
        resolved = local_llm.resolve_local_ai_config(
            model_path=manual_model,
            config_path=tmp_path / "local_ai.json",
        )
        assert resolved.model_path == manual_model
    finally:
        gate_bin.set()
        gate_model.set()
        httpd.shutdown()
        httpd.server_close()


def test_cli_setup_local_ai_flag_runs_provisioner_and_exits(tmp_path: Path, monkeypatch, capsys) -> None:
    from spacelang.opt_sp import local_llm_provisioner as prov

    called: dict[str, Any] = {}

    def _fake_prov(**kwargs: Any) -> prov.ProvisionResult:
        called.update(kwargs)
        cb = kwargs.get("progress_cb")
        if cb:
            cb("downloading_model", {"bytes_downloaded": 1024 * 1024, "total_bytes": 2 * 1024 * 1024, "percent": 50.0, "speed_mbps": 10.0, "detail": "Downloading..."})
        return prov.ProvisionResult(
            binary_path=tmp_path / "llama-server",
            model_path=tmp_path / "Qwen3.5-4B.Q4_K_M.gguf",
            config_path=tmp_path / "local_ai.json",
            release_tag="b8550",
            model_repo=prov.DEFAULT_HF_MODEL_REPO,
            model_file="Qwen3.5-4B.Q4_K_M.gguf",
            binary_reused=False,
            model_reused=False,
        )

    monkeypatch.setattr(prov, "provision_local_ai", _fake_prov)
    monkeypatch.setattr(sys, "argv", ["spacelang-opt-sp", "--setup-local-ai"])
    opt_sp_server._cli()
    out = capsys.readouterr().out
    assert "Local 4B AI ready:" in out
    assert str(tmp_path / "llama-server") in out
    assert "progress_cb" in called


def test_local_ai_one_click_ui_bridge_provisioning_transitions_in_node() -> None:
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    bridge_uri = (Path(__file__).resolve().parents[1] / "spacelang" / "opt_sp" / "static" / "js" / "llm-bridge.js").as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{
  describeError,
  formatLocalAIProvisionProgress,
  isProvisioningState,
  waitForLocalAIReady,
}} from {json.dumps(bridge_uri)};

assert.equal(isProvisioningState("downloading_binary"), true);
assert.equal(isProvisioningState("downloading_model"), true);
assert.equal(isProvisioningState("starting"), false);

const prog = formatLocalAIProvisionProgress({{
  state: "downloading_model",
  provisioning: {{
    active: true,
    phase: "downloading_model",
    bytes_downloaded: 1024 * 1024 * 500,
    total_bytes: 1024 * 1024 * 1000,
    percent: 50.0,
    speed_mbps: 18.4,
    detail: "Downloading model...",
  }},
}});
assert.equal(prog.active, true);
assert.equal(prog.percent, 50.0);
assert.ok(prog.meta.includes("50.0%"));
assert.ok(prog.meta.includes("18.4 MB/s"));

// Multi-minute downloads (> 90s) must NOT trip the 90s startup timeout, and transition cleanly to ready.
const states = [
  {{ state: "downloading_binary", configured: false, provisioning: {{ active: true, percent: 40 }} }},
  {{ state: "downloading_model", configured: false, provisioning: {{ active: true, percent: 80 }} }},
  {{ state: "starting", configured: true, provisioning: null }},
  {{ state: "ready", configured: true, port: 43210, provisioning: null }},
];
let idx = 0;
let fakeNow = 0;
const seen = [];
const res = await waitForLocalAIReady({{
  fetchStatus: async () => ({{ local_ai: states[Math.min(idx++, states.length - 1)] }}),
  timeoutMs: 90_000,
  intervalMs: 1,
  now: () => fakeNow,
  sleep: async () => {{ fakeNow += 120_000; return true; }},
  onProgress: (info) => seen.push(info.local_ai.state),
}});
assert.equal(res.ok, true);
assert.deepEqual(seen, ["downloading_binary", "downloading_model", "starting", "ready"]);

// Hanging in `starting` beyond timeoutMs DOES time out.
let hangNow = 0;
const hangRes = await waitForLocalAIReady({{
  fetchStatus: async () => ({{ local_ai: {{ state: "starting", configured: true }} }}),
  timeoutMs: 5_000,
  intervalMs: 1,
  now: () => hangNow,
  sleep: async () => {{ hangNow += 6_000; return true; }},
}});
assert.equal(hangRes.ok, false);
assert.equal(hangRes.error, "local_ai_failed");

// Actionable error messages preserved in describeError.
assert.ok(describeError({{ error: "auth_required", message: "Set HF_TOKEN" }}).includes("HF_TOKEN"));
assert.ok(describeError({{ error: "insufficient_disk_space", message: "Need 3.2 GB" }}).includes("3.2 GB"));
console.log("UI_PROVISION_OK");
"""
    proc = subprocess.run([node_bin, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "UI_PROVISION_OK" in proc.stdout


def test_local_ai_ephemeral_caller_thread_exit_keeps_sidecar_alive(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Regression for Linux PR_SET_PDEATHSIG (-15): starting from a short-lived thread must not kill child."""
    cfg, log_path = _make_mock_local_config(tmp_path)
    monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path))
    monkeypatch.setenv("MOCK_LLAMA_MODE", "normal")
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

    mgr = local_llm.LocalAIManager(cfg)
    try:
        # Start from an ephemeral worker thread that immediately exits (like provision/anyio worker).
        caller = threading.Thread(target=mgr.start_async)
        caller.start()
        caller.join(timeout=5.0)
        assert not caller.is_alive()

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and mgr.status_dict()["state"] == "starting":
            time.sleep(0.05)

        st = mgr.status_dict()
        assert st["state"] == "ready", st
        assert mgr._owner_thread is not None and mgr._owner_thread.is_alive()
        assert mgr._proc is not None and mgr._proc.poll() is None
    finally:
        owner = mgr._owner_thread
        mgr.stop()
        if owner is not None:
            owner.join(timeout=2.0)
            assert not owner.is_alive()


def test_wave3b_proxy_local_gate_child_env_repo_validation_and_provision_guards(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Wave 3B: X-Forwarded-For gate, minimal child env, strict repo slugs, reconfigure & provision guards."""
    from spacelang import __version__
    from spacelang.opt_sp import local_llm_provisioner as prov

    # 1. User-Agent tracks package version (not stale 0.2.5).
    assert prov._USER_AGENT == f"SpaceLang-OPT-SP/{__version__}"
    assert "0.2.5" not in prov._USER_AGENT

    # 2. Least-privilege child environment strips secrets while keeping runtime/GPU vars + LLAMA_API_KEY.
    fake_env = {
        "PATH": "/usr/bin",
        "HOME": "/home/user",
        "CUDA_VISIBLE_DEVICES": "0",
        "VK_ICD_FILENAMES": "/etc/vulkan/icd.json",
        "HF_TOKEN": "hf_secret_token",
        "GITHUB_TOKEN": "ghp_secret_token",
        "OPENAI_API_KEY": "sk-secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "LLAMA_API_KEY": "old-key",
    }
    child_env = local_llm._build_llama_child_env("fresh-session-key", base_env=fake_env)
    assert child_env["LLAMA_API_KEY"] == "fresh-session-key"
    assert child_env["PATH"] == "/usr/bin"
    assert child_env["CUDA_VISIBLE_DEVICES"] == "0"
    assert child_env["VK_ICD_FILENAMES"] == "/etc/vulkan/icd.json"
    for leaked in ("HF_TOKEN", "GITHUB_TOKEN", "OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY"):
        assert leaked not in child_env

    # 3. Strict owner/name repo validation rejects traversal/query/fragment before any network call.
    def _fail_if_network(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("network must not be called for malformed repo slug")

    monkeypatch.setattr(prov, "_fetch_json", _fail_if_network)
    plat = prov.HostPlatform("linux", "x86_64", "cpu", ("-bin-ubuntu-x64.tar.gz",), "llama-server")
    for bad_repo in ("../evil/repo", "owner/repo?foo=1", "owner/repo#frag", "owner/..", "noslash", "a/b/c"):
        with pytest.raises(prov.ProvisionError) as gh_exc:
            prov.resolve_llama_release_asset(plat, repo=bad_repo)
        assert gh_exc.value.code == "invalid_repo"
        with pytest.raises(prov.ProvisionError) as hf_exc:
            prov.resolve_hf_model_asset(repo=bad_repo)
        assert hf_exc.value.code == "invalid_repo"

    # 4. Overlapping provision after timed-out cancel is blocked, and reconfigure() refuses active states.
    stuck_gate = threading.Event()
    started_gate = threading.Event()

    def _stuck_provision(**_kwargs: Any) -> Any:
        started_gate.set()
        stuck_gate.wait(timeout=5.0)
        raise prov.ProvisionCancelled()

    unconfigured = local_llm.LocalAIConfig(enabled=False, model_path=None, binary_path=None)
    mgr = local_llm.LocalAIManager(unconfigured, _provision_fn=_stuck_provision)
    try:
        st1 = mgr.start_provision_async(auto_start=False)
        assert st1["state"] in ("downloading_binary", "downloading_model")
        assert started_gate.wait(timeout=2.0)

        with pytest.raises(RuntimeError, match="Cannot reconfigure"):
            mgr.reconfigure(unconfigured)

        # Cancel with very short timeout while worker ignores cancel_event -> worker stays alive.
        mgr.cancel_provision(wait=True, timeout=0.1)
        st_busy = mgr.start_provision_async(auto_start=False)
        assert st_busy["error_code"] == "provision_busy"
    finally:
        stuck_gate.set()
        if mgr._provision_thread is not None:
            mgr._provision_thread.join(timeout=2.0)

    # Once idle again, reconfigure() succeeds cleanly.
    st_reconf = mgr.reconfigure(unconfigured)
    assert st_reconf["state"] == "unavailable"

    # 5. local_only_error rejects loopback reverse-proxied requests carrying X-Forwarded-For.
    httpd, url = opt_sp_server.server(port=0, open_browser=False, blocking=False)
    try:
        code_direct, _ = _http_json(url, "GET", "/api/llm-status")
        assert code_direct == 200
        code_proxied_status, body_proxied_status = _http_json(
            url,
            "GET",
            "/api/llm-status",
            headers={"X-Forwarded-For": "203.0.113.42"},
        )
        assert code_proxied_status == 403
        assert "locally" in str(body_proxied_status.get("error", "")).lower()

        code_proxied_compile, _ = _http_json(
            url,
            "POST",
            "/api/compile-py",
            body={"source": "x = 1\n"},
            headers={"X-Forwarded-For": "203.0.113.42"},
        )
        assert code_proxied_compile == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_local_ai_session_ownership_verification_and_port_collision_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[BACK-01] Verify /v1/models session ownership, never leak keys to foreign listeners, and retry collisions."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import socketserver

    class _FastServer(ThreadingHTTPServer):
        def server_bind(self):
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    # 1. Unauthenticated rogue listener answering 200 to /health and 200 to /v1/models
    #    must be rejected via the decoy probe without ever receiving session_key, and
    #    LocalAIManager must retry on a fresh port and become ready.
    rogue_auth_headers: list[str] = []

    class _RogueOpenHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                rogue_auth_headers.append(self.headers.get("Authorization", ""))
            raw = json.dumps({"status": "ok", "data": []}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    rogue_open = _FastServer(("127.0.0.1", 0), _RogueOpenHandler)
    rogue_open_port = rogue_open.server_address[1]
    rogue_open_thread = threading.Thread(target=rogue_open.serve_forever, daemon=True)
    rogue_open_thread.start()

    # 2. Foreign authenticated listener answering 200 to /health and 401 to all /v1/models.
    class _RogueAuthHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_GET(self):
            if self.path == "/health":
                raw = json.dumps({"status": "ok"}).encode("utf-8")
                status = 200
            else:
                raw = json.dumps({"error": "unauthorized"}).encode("utf-8")
                status = 401
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    rogue_auth = _FastServer(("127.0.0.1", 0), _RogueAuthHandler)
    rogue_auth_port = rogue_auth.server_address[1]
    rogue_auth_thread = threading.Thread(target=rogue_auth.serve_forever, daemon=True)
    rogue_auth_thread.start()

    try:
        # Direct unit check of _verify_session_ownership against both rogue servers.
        assert local_llm._verify_session_ownership(rogue_open_port, "secret-key-xyz") == "mismatch"
        assert rogue_auth_headers and all("secret-key-xyz" not in h for h in rogue_auth_headers)
        assert local_llm._verify_session_ownership(rogue_auth_port, "secret-key-xyz") == "mismatch"

        # End-to-end retry when first picked port hits a rogue open listener, then succeeds on a clean port.
        real_pick = local_llm._pick_free_loopback_port
        clean_port = real_pick()
        picked = iter([rogue_open_port, clean_port])
        monkeypatch.setattr(local_llm, "_pick_free_loopback_port", lambda: next(picked, real_pick()))
        monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")

        d1 = tmp_path / "hijack_retry"
        d1.mkdir()
        cfg, log_path = _make_mock_local_config(d1, startup_timeout=15.0)
        mgr = local_llm.LocalAIManager(cfg)
        try:
            st = mgr.start(wait=True, timeout=15.0)
            assert st["state"] == "ready", st
            assert st["port"] == clean_port
            ep = mgr.active_endpoint(touch=False)
            assert ep is not None
            _, active_key, _ = ep
            # Rogue server never saw our real session key.
            assert all(active_key not in h for h in rogue_auth_headers)
        finally:
            mgr.stop()

        # End-to-end retry on bind-collision stderr exit (`Address already in use`).
        monkeypatch.setattr(local_llm, "_pick_free_loopback_port", real_pick)
        fail_flag = tmp_path / "bind_fail_once.flag"
        monkeypatch.setenv("MOCK_LLAMA_MODE", "bind_fail_once")
        monkeypatch.setenv("MOCK_LLAMA_BIND_FAIL_FLAG", str(fail_flag))
        d2 = tmp_path / "bind_retry"
        d2.mkdir()
        cfg2, log_path2 = _make_mock_local_config(d2, startup_timeout=15.0)
        monkeypatch.setenv("MOCK_LLAMA_LOG", str(log_path2))
        mgr2 = local_llm.LocalAIManager(cfg2)
        try:
            st2 = mgr2.start(wait=True, timeout=15.0)
            assert st2["state"] == "ready", st2
            assert fail_flag.is_file()
            spawns = [e for e in _read_log_events(log_path2) if e.get("event") == "spawn"]
            assert len(spawns) == 2
        finally:
            mgr2.stop()

        # Fail closed if all 3 attempts hit foreign servers.
        monkeypatch.delenv("MOCK_LLAMA_MODE", raising=False)
        monkeypatch.delenv("MOCK_LLAMA_BIND_FAIL_FLAG", raising=False)
        monkeypatch.delenv("MOCK_LLAMA_LOG", raising=False)
        monkeypatch.setattr(local_llm, "_pick_free_loopback_port", lambda: rogue_auth_port)
        d3 = tmp_path / "all_foreign"
        d3.mkdir()
        cfg3, _ = _make_mock_local_config(d3, startup_timeout=15.0)
        mgr3 = local_llm.LocalAIManager(cfg3)
        try:
            st3 = mgr3.start(wait=True, timeout=15.0)
            assert st3["state"] == "error", st3
            assert "session verification failed" in str(st3.get("error", "")).lower()
        finally:
            mgr3.stop()
    finally:
        rogue_open.shutdown()
        rogue_open.server_close()
        rogue_auth.shutdown()
        rogue_auth.server_close()


def test_wave4_local_ai_pid_ownership_models_schema_and_nonblocking_single_flight_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """[BACK2-01, BACK2-02] Verify OS-level PID check, OpenAI /v1/models schema, and non-blocking start_async."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import socketserver

    class _FastServer(ThreadingHTTPServer):
        def server_bind(self):
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    # 1. [BACK2-01] OS-level PID ownership detects our own listener vs a foreign PID,
    #    and rejects a foreign-PID listener BEFORE sending the real session_key.
    seen_headers: list[str] = []

    class _BadSchemaHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            return

        def do_GET(self):
            auth = self.headers.get("Authorization", "")
            seen_headers.append(auth)
            if auth == "Bearer expected-secret":
                # 200 OK JSON dict, but missing OpenAI-shaped `"data": [...]` list!
                raw = json.dumps({"status": "ok"}).encode("utf-8")
                status = 200
            else:
                raw = json.dumps({"error": "unauthorized"}).encode("utf-8")
                status = 401
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

    srv = _FastServer(("127.0.0.1", 0), _BadSchemaHandler)
    srv_port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # Real OS check on this host: our own PID owns srv_port, a bogus PID does not.
        own_check = local_llm._check_loopback_port_owner(srv_port, os.getpid())
        foreign_check = local_llm._check_loopback_port_owner(srv_port, 999_999_991)
        if own_check is not None:
            assert own_check is True
            assert foreign_check is False

        # Foreign PID mismatch short-circuits BEFORE any HTTP request or session_key leak.
        seen_headers.clear()
        monkeypatch.setattr(local_llm, "_check_loopback_port_owner", lambda p, pid: False)
        assert (
            local_llm._verify_session_ownership(srv_port, "expected-secret", expected_pid=12345)
            == "mismatch"
        )
        assert seen_headers == []

        # Even when PID matches, a non-OpenAI /v1/models payload (missing `data` list) is rejected.
        monkeypatch.setattr(local_llm, "_check_loopback_port_owner", lambda p, pid: True)
        assert (
            local_llm._verify_session_ownership(srv_port, "expected-secret", expected_pid=os.getpid())
            == "mismatch"
        )
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. [BACK2-02] start_async() must NOT hold _lock across slow spawn waits, and concurrent
    #    start_async() calls during spawn/retry must never spawn a second sidecar process.
    monkeypatch.undo()
    spawn_entered = threading.Event()
    release_spawn = threading.Event()
    spawn_count = {"n": 0}
    orig_spawn = local_llm.LocalAIManager._spawn_process_on_port

    def _slow_spawn(self, gen, port, session_key):
        spawn_count["n"] += 1
        spawn_entered.set()
        release_spawn.wait(timeout=5.0)
        return orig_spawn(self, gen, port, session_key)

    monkeypatch.setattr(local_llm.LocalAIManager, "_spawn_process_on_port", _slow_spawn)
    monkeypatch.setenv("MOCK_LLAMA_LOADING_POLLS", "0")
    d = tmp_path / "nonblocking_start"
    d.mkdir()
    cfg, _ = _make_mock_local_config(d, startup_timeout=15.0)
    mgr = local_llm.LocalAIManager(cfg)
    try:
        t0 = time.monotonic()
        st0 = mgr.start_async()
        dt_start = time.monotonic() - t0
        assert st0["state"] == "starting"
        assert dt_start < 1.0, f"start_async() blocked for {dt_start:.2f}s"

        assert spawn_entered.wait(timeout=3.0)
        # While _spawn_process_on_port is blocked, status_dict() and duplicate start_async()
        # must return immediately without waiting on spawn and without triggering a second spawn.
        t_poll = time.monotonic()
        st_mid = mgr.status_dict()
        st_dup = mgr.start_async()
        assert time.monotonic() - t_poll < 0.5
        assert st_mid["state"] == "starting"
        assert st_dup["state"] == "starting"

        release_spawn.set()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and mgr.status_dict()["state"] == "starting":
            time.sleep(0.05)
        st_final = mgr.status_dict()
        assert st_final["state"] == "ready", st_final
        assert spawn_count["n"] == 1
    finally:
        release_spawn.set()
        mgr.stop()
