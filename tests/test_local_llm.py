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
