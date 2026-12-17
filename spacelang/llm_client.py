"""Minimal OpenAI-compatible chat client, standard library only.

The deployment this targets is a LiteLLM gateway in front of a reasoning model:
the response carries ``message.reasoning_content`` next to ``message.content``,
and the reasoning budget is charged to ``max_tokens``. Only ``content`` is ever
treated as code.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
from typing import Any, Iterator

DEFAULT_TIMEOUT = 90.0
_MAX_ERROR_BODY = 4096
_MAX_ERROR_DETAIL = 240
_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_SSE_LINE_BYTES = 256 * 1024
_MAX_TEMPLATE_CACHE_SIZE = 256
_WHITESPACE_RUN = re.compile(r"\s+")
_NO_TEMPLATE_KWARGS_ENDPOINTS: set[str] = set()
_NO_TEMPLATE_KWARGS_LOCK = threading.Lock()


_BLOCKED_METADATA_HOSTS = frozenset({
    "metadata.google.internal",
    "metadata.goog",
    "metadata.azure.internal",
    "instance-data",
})
_BLOCKED_METADATA_IPS = frozenset({
    ipaddress.ip_address("100.100.100.200"),  # Alibaba Cloud IMDS
    ipaddress.ip_address("fd00:ec2::254"),  # AWS IPv6 IMDS
})
_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_THIS_NET = ipaddress.ip_network("0.0.0.0/8")
_NAT64_NET = ipaddress.ip_network("64:ff9b::/96")
_SECRET_PATTERNS = (
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"(?i)\b(?:sk|pk|rk|api|key)[-_][A-Za-z0-9_\-]{12,}\b"), "[REDACTED]"),
)


def _redact_secrets(text: str, *, api_key: str | None = None) -> str:
    redacted = text
    if api_key and len(api_key) >= 6:
        redacted = redacted.replace(api_key, "[REDACTED]")
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse HTTP 3xx redirects so API keys and requests never bounce off-origin."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        if fp is not None:
            try:
                fp.close()
            except Exception:  # noqa: BLE001
                pass
        raise LLMError(
            "upstream_error",
            f"upstream returned redirect HTTP {code}, which is disallowed",
            status=code,
        )


def _build_safe_opener() -> urllib.request.OpenerDirector:
    """Build an OpenerDirector that permits only HTTP/HTTPS and blocks redirects."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler(),
        urllib.request.HTTPHandler(),
        urllib.request.HTTPSHandler(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        _NoRedirectHandler(),
    ):
        opener.add_handler(handler)
    return opener


_OPENER = _build_safe_opener()


def _is_disallowed_ip(
    raw_addr: str,
    *,
    allow_private: bool = True,
    fail_closed_on_invalid: bool = False,
) -> bool:
    try:
        ip = ipaddress.ip_address(raw_addr.split("%", 1)[0])
    except ValueError:
        return fail_closed_on_invalid
    if ip in _BLOCKED_METADATA_IPS:
        return True
    candidates: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [ip]
    for attr in ("ipv4_mapped", "sixtofour"):
        unwrapped = getattr(ip, attr, None)
        if unwrapped is not None:
            candidates.append(unwrapped)
    teredo = getattr(ip, "teredo", None)
    if teredo is not None:
        candidates.extend(teredo)
    if ip.version == 6 and ip in _NAT64_NET:
        candidates.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    for effective in candidates:
        if effective in _BLOCKED_METADATA_IPS:
            return True
        if effective.version == 4 and effective in _THIS_NET:
            return True
        if effective.is_link_local or effective.is_unspecified or effective.is_multicast:
            return True
        if not allow_private:
            if (
                effective.is_loopback
                or effective.is_private
                or effective.is_reserved
                or (effective.version == 4 and effective in _CGNAT_NET)
            ):
                return True
    return False


def _resolve_and_validate_url(
    url: str,
    *,
    allow_private: bool = True,
) -> tuple[tuple[str, ...], str, int]:
    """Validate URL, resolve DNS fail-closed, and return ``(pinned_ips, orig_host, port)``."""
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise LLMError("bad_config", "base URL must be http:// or https://")
    if not parsed.hostname:
        raise LLMError("bad_config", "base URL must include a hostname")
    host_lower = parsed.hostname.lower().rstrip(".")
    if host_lower in _BLOCKED_METADATA_HOSTS:
        raise LLMError("bad_config", "cloud metadata hostnames are disallowed for LLM base URLs")
    if _is_disallowed_ip(parsed.hostname, allow_private=allow_private, fail_closed_on_invalid=False):
        raise LLMError(
            "bad_config",
            "disallowed IP address for LLM base URL",
        )
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as error:
        raise LLMError("bad_config", "base URL has an invalid port") from error
    try:
        infos = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except OSError as error:
        raise LLMError(
            "upstream_error",
            f"failed to resolve host {parsed.hostname!r}: {_redact_secrets(str(error))}",
        ) from error
    if not infos:
        raise LLMError("upstream_error", f"no addresses resolved for host {parsed.hostname!r}")
    pinned_ips: list[str] = []
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        addr = str(sockaddr[0])
        if _is_disallowed_ip(addr, allow_private=allow_private, fail_closed_on_invalid=True):
            raise LLMError(
                "bad_config",
                "resolved IP address is disallowed for LLM base URL",
            )
        if addr not in pinned_ips:
            pinned_ips.append(addr)
    if not pinned_ips:
        raise LLMError("upstream_error", f"no usable address resolved for host {parsed.hostname!r}")
    return tuple(pinned_ips), parsed.hostname, port


def _validate_connect_url(url: str, *, allow_private: bool = True) -> tuple[tuple[str, ...], str, int]:
    return _resolve_and_validate_url(url, allow_private=allow_private)


def _build_pinned_opener(
    pinned_ips: str | tuple[str, ...],
    orig_host: str,
    port: int,
) -> urllib.request.OpenerDirector:
    """Build a per-request OpenerDirector pinned to validated IP address(es)."""
    targets = (pinned_ips,) if isinstance(pinned_ips, str) else tuple(pinned_ips)

    def _connect_any(timeout: Any, source_address: Any) -> socket.socket:
        last_error: OSError | None = None
        for ip in targets:
            try:
                return socket.create_connection((ip, port), timeout, source_address)
            except OSError as err:
                last_error = err
        assert last_error is not None
        raise last_error

    class _PinnedHTTPConnection(http.client.HTTPConnection):
        def connect(self) -> None:
            self.sock = _connect_any(self.timeout, self.source_address)

    class _PinnedHTTPSConnection(http.client.HTTPSConnection):
        def connect(self) -> None:
            raw_sock = _connect_any(self.timeout, self.source_address)
            try:
                self.sock = self._context.wrap_socket(raw_sock, server_hostname=orig_host)
            except BaseException:
                raw_sock.close()
                raise

    class _PinnedHTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, req: urllib.request.Request):
            return self.do_open(_PinnedHTTPConnection, req)

    class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req: urllib.request.Request):
            return self.do_open(
                _PinnedHTTPSConnection,
                req,
                context=self._context or ssl.create_default_context(),
            )

    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.ProxyHandler({}),
        _PinnedHTTPHandler(),
        _PinnedHTTPSHandler(context=ssl.create_default_context()),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.HTTPErrorProcessor(),
        _NoRedirectHandler(),
    ):
        opener.add_handler(handler)
    return opener


def _open_validated(
    url: str,
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    allow_private_ips: bool = True,
    bypass_proxy: bool = False,
):
    pinned_ips, orig_host, port = _validate_connect_url(url, allow_private=allow_private_ips)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
    )
    request.add_header("Content-Type", "application/json")
    request.add_header("Authorization", f"Bearer {api_key}")
    scheme = urlsplit(url.strip()).scheme.lower()
    use_ambient_proxy = (
        (not bypass_proxy)
        and bool(urllib.request.getproxies().get(scheme))
        and not urllib.request.proxy_bypass(request.host)
    )
    if use_ambient_proxy:
        return _OPENER.open(request, timeout=timeout)
    opener = _build_pinned_opener(pinned_ips, orig_host, port)
    return opener.open(request, timeout=timeout)


class LLMError(Exception):
    """A failure with a stable, client-facing code."""

    def __init__(
        self,
        code: str,
        message: str = "",
        *,
        status: int | None = None,
        retry_after: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message or code)
        self.code = code
        self.message = message
        self.status = status
        self.retry_after = retry_after
        self.details = details or {}


def _retry_after(error: urllib.error.HTTPError) -> float | None:
    value = error.headers.get("Retry-After") if error.headers else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def _endpoint_key(base_url: str) -> str:
    return base_url.rstrip("/").lower()


def _extract_error_detail(
    error: urllib.error.HTTPError,
    *,
    api_key: str | None = None,
) -> str:
    """Read a bounded slice of an upstream HTTP error body for diagnostics."""
    try:
        raw = error.read(_MAX_ERROR_BODY)
    except Exception:  # noqa: BLE001 - best-effort diagnostic extraction
        return ""
    if not raw:
        return ""
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return ""
    detail = ""
    try:
        parsed = json.loads(text)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        err_field = parsed.get("error")
        if isinstance(err_field, dict) and isinstance(err_field.get("message"), str):
            detail = err_field["message"]
        elif isinstance(err_field, str):
            detail = err_field
        elif isinstance(parsed.get("message"), str):
            detail = parsed["message"]
        elif isinstance(parsed.get("detail"), str):
            detail = parsed["detail"]
    if not detail:
        detail = text
    detail = _redact_secrets(_WHITESPACE_RUN.sub(" ", detail).strip(), api_key=api_key)
    if len(detail) > _MAX_ERROR_DETAIL:
        detail = detail[: _MAX_ERROR_DETAIL - 3] + "..."
    return detail


def _http_error_to_llm_error(error: urllib.error.HTTPError, detail: str = "") -> LLMError:
    suffix = f": {detail}" if detail else ""
    if error.code in (401, 403):
        return LLMError("bad_key", f"HTTP {error.code}{suffix}", status=error.code)
    if error.code == 429:
        return LLMError(
            "rate_limited",
            f"HTTP 429{suffix}",
            status=429,
            retry_after=_retry_after(error),
        )
    return LLMError("upstream_error", f"HTTP {error.code}{suffix}", status=error.code)


def _should_send_template_kwargs(base_url: str, disable_thinking: bool) -> bool:
    if not disable_thinking:
        return False
    key = _endpoint_key(base_url)
    with _NO_TEMPLATE_KWARGS_LOCK:
        return key not in _NO_TEMPLATE_KWARGS_ENDPOINTS


def _remember_no_template_kwargs(base_url: str) -> None:
    key = _endpoint_key(base_url)
    with _NO_TEMPLATE_KWARGS_LOCK:
        if len(_NO_TEMPLATE_KWARGS_ENDPOINTS) >= _MAX_TEMPLATE_CACHE_SIZE:
            _NO_TEMPLATE_KWARGS_ENDPOINTS.clear()
        _NO_TEMPLATE_KWARGS_ENDPOINTS.add(key)


def _read_bounded(response: Any, limit: int = _MAX_RESPONSE_BYTES) -> bytes:
    data = response.read(limit + 1)
    if len(data) > limit:
        raise LLMError("upstream_error", "upstream response exceeded size limit")
    return data


def _build_chat_request(url: str, api_key: str, payload: dict[str, Any]) -> urllib.request.Request:
    _validate_connect_url(url)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
    )
    request.add_header("Content-Type", "application/json")
    request.add_header("Authorization", f"Bearer {api_key}")
    return request


def chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    timeout: float = DEFAULT_TIMEOUT,
    disable_thinking: bool = True,
    allow_truncation: bool = False,
    allow_private_ips: bool = True,
    bypass_proxy: bool = False,
) -> dict[str, Any]:
    """Call ``/chat/completions`` and return the answer plus usage.

    ``allow_truncation`` exists for conversations: a reply cut off by
    ``max_tokens`` is still a usable answer with a visible cut, while a rewritten
    source file that stops mid-line is garbage, so the mirror path keeps it as an
    error.
    """
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    sent_template_kwargs = _should_send_template_kwargs(base_url, disable_thinking)
    if sent_template_kwargs:
        # This deployment burns its whole budget on hidden reasoning otherwise:
        # measured 42 s and 6000 reasoning tokens for a five-line file, with no
        # code emitted at all.
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    def _send(req_payload: dict[str, Any]) -> bytes:
        with _open_validated(
            url,
            api_key,
            req_payload,
            timeout=timeout,
            allow_private_ips=allow_private_ips,
            bypass_proxy=bypass_proxy,
        ) as response:
            return _read_bounded(response, _MAX_RESPONSE_BYTES)

    try:
        body = _send(payload)
    except urllib.error.HTTPError as error:
        detail = _extract_error_detail(error, api_key=api_key)
        if error.code == 400 and sent_template_kwargs:
            # Many OpenAI-compatible providers (OpenAI, Groq, DeepSeek, Gemini)
            # reject vendor-specific chat_template_kwargs with HTTP 400. Retry
            # once without it and cache the endpoint if the retry succeeds.
            retry_payload = {k: v for k, v in payload.items() if k != "chat_template_kwargs"}
            try:
                body = _send(retry_payload)
            except urllib.error.HTTPError as retry_error:
                retry_detail = _extract_error_detail(retry_error, api_key=api_key)
                raise _http_error_to_llm_error(retry_error, retry_detail) from retry_error
            except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as retry_error:
                raise LLMError("upstream_error", _redact_secrets(str(retry_error), api_key=api_key)) from retry_error
            _remember_no_template_kwargs(base_url)
        else:
            raise _http_error_to_llm_error(error, detail) from error
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as error:
        raise LLMError("upstream_error", _redact_secrets(str(error), api_key=api_key)) from error

    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeError, ValueError) as error:
        raise LLMError("upstream_error", "response was not JSON") from error

    choices = data.get("choices") or []
    if not choices:
        raise LLMError("upstream_error", "response had no choices")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    finish_reason = choice.get("finish_reason")

    usage = data.get("usage") or {}
    truncated = finish_reason == "length"
    if truncated and not allow_truncation:
        raise LLMError(
            "truncated",
            "the model exhausted max_tokens before writing code",
            status=200,
        )
    if not content.strip():
        raise LLMError("empty_completion", "the model returned no code", status=200)

    return {
        "content": content,
        "reasoning": message.get("reasoning_content") or "",
        "finish_reason": finish_reason,
        "truncated": truncated,
        "usage": usage,
        "model": data.get("model") or model,
    }


def _open_response_with_fallback(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    disable_thinking: bool,
    allow_private_ips: bool = True,
    bypass_proxy: bool = False,
):
    url = base_url.rstrip("/") + "/chat/completions"
    req_payload = dict(payload)
    sent_template_kwargs = _should_send_template_kwargs(base_url, disable_thinking)
    if sent_template_kwargs:
        req_payload["chat_template_kwargs"] = {"enable_thinking": False}

    def _open(body_payload: dict[str, Any]):
        return _open_validated(
            url,
            api_key,
            body_payload,
            timeout=timeout,
            allow_private_ips=allow_private_ips,
            bypass_proxy=bypass_proxy,
        )

    try:
        return _open(req_payload)
    except urllib.error.HTTPError as error:
        detail = _extract_error_detail(error, api_key=api_key)
        if error.code == 400 and sent_template_kwargs:
            retry_payload = {k: v for k, v in req_payload.items() if k != "chat_template_kwargs"}
            try:
                response = _open(retry_payload)
            except urllib.error.HTTPError as retry_error:
                retry_detail = _extract_error_detail(retry_error, api_key=api_key)
                raise _http_error_to_llm_error(retry_error, retry_detail) from retry_error
            except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as retry_error:
                raise LLMError("upstream_error", _redact_secrets(str(retry_error), api_key=api_key)) from retry_error
            _remember_no_template_kwargs(base_url)
            return response
        raise _http_error_to_llm_error(error, detail) from error
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as error:
        raise LLMError("upstream_error", _redact_secrets(str(error), api_key=api_key)) from error


def _extract_raw_socket(response: Any) -> Any:
    """Best-effort extraction of the underlying socket from a urllib/http.client response."""
    for candidate in (
        getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None),
        getattr(getattr(response, "fp", None), "_sock", None),
        getattr(getattr(response, "raw", None), "_sock", None),
        getattr(response, "_sock", None),
    ):
        if candidate is not None and hasattr(candidate, "shutdown"):
            return candidate
    return None


class StreamCancelHandle:
    """Thread-safe cancellation handle that unblocks a streaming upstream read.

    Shuts down the raw socket (``SHUT_RDWR``) before closing the HTTP response
    so a worker thread blocked in ``readline()`` / ``recv()`` wakes up
    immediately on Windows as well as POSIX.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._response: Any = None
        self._raw_sock: Any = None

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def attach(self, response: Any) -> None:
        raw_sock = _extract_raw_socket(response)
        with self._lock:
            self._response = response
            self._raw_sock = raw_sock
            should_close = self._cancelled
        if should_close:
            self._close_targets(response, raw_sock)

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            response = self._response
            raw_sock = self._raw_sock
        self._close_targets(response, raw_sock)

    @staticmethod
    def _close_targets(response: Any, raw_sock: Any) -> None:
        if raw_sock is not None:
            try:
                raw_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                raw_sock.close()
            except OSError:
                pass
        if response is not None:
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass


def chat_stream(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 4096,
    temperature: float = 0.2,
    timeout: float = DEFAULT_TIMEOUT,
    disable_thinking: bool = True,
    allow_truncation: bool = True,
    allow_private_ips: bool = True,
    bypass_proxy: bool = False,
    cancel_handle: StreamCancelHandle | None = None,
) -> Iterator[tuple[str, Any]]:
    """Stream ``/chat/completions`` yielding ``("delta", text)`` and final ``("done", info)``.

    Opens the upstream HTTP response eagerly before returning the iterator so
    connection, auth, and HTTP 4xx/5xx errors surface before SSE headers are sent.
    """
    if cancel_handle is not None and cancel_handle.cancelled:
        return iter(())
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }
    response = _open_response_with_fallback(
        base_url,
        api_key,
        payload,
        timeout=timeout,
        disable_thinking=disable_thinking,
        allow_private_ips=allow_private_ips,
        bypass_proxy=bypass_proxy,
    )
    if cancel_handle is not None:
        cancel_handle.attach(response)
        if cancel_handle.cancelled:
            return iter(())

    def _iterate() -> Iterator[tuple[str, Any]]:
        chunks: list[str] = []
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        final_model = model
        stream_deadline = time.monotonic() + max(5.0, float(timeout))
        total_bytes = 0
        try:
            content_type = (response.headers.get("Content-Type") or "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                raw_body = _read_bounded(response, _MAX_RESPONSE_BYTES)
                try:
                    data = json.loads(raw_body.decode("utf-8"))
                except (UnicodeError, ValueError) as error:
                    raise LLMError("upstream_error", "response was not JSON") from error
                choices = data.get("choices") or []
                if not choices:
                    raise LLMError("upstream_error", "response had no choices")
                choice = choices[0]
                message = choice.get("message") or {}
                content = message.get("content") or ""
                finish_reason = choice.get("finish_reason")
                usage = data.get("usage") or {}
                final_model = data.get("model") or model
                if content:
                    chunks.append(content)
                    yield ("delta", content)
            else:
                while True:
                    if cancel_handle is not None and cancel_handle.cancelled:
                        return
                    if time.monotonic() > stream_deadline:
                        raise LLMError("upstream_error", "upstream stream exceeded wall-clock timeout")
                    raw_line = response.readline(_MAX_SSE_LINE_BYTES + 1)
                    if cancel_handle is not None and cancel_handle.cancelled:
                        return
                    if not raw_line:
                        break
                    if len(raw_line) > _MAX_SSE_LINE_BYTES:
                        raise LLMError("upstream_error", "upstream SSE line exceeded size limit")
                    total_bytes += len(raw_line)
                    if total_bytes > _MAX_RESPONSE_BYTES:
                        raise LLMError("upstream_error", "upstream stream exceeded size limit")
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except ValueError:
                        continue
                    if not isinstance(chunk, dict):
                        continue
                    if isinstance(chunk.get("model"), str) and chunk["model"]:
                        final_model = chunk["model"]
                    if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        chunks.append(text)
                        yield ("delta", text)
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError, ValueError) as error:
            if cancel_handle is not None and cancel_handle.cancelled:
                return
            if isinstance(error, ValueError):
                raise
            raise LLMError("upstream_error", _redact_secrets(str(error), api_key=api_key)) from error
        finally:
            try:
                response.close()
            except Exception:  # noqa: BLE001
                pass

        if cancel_handle is not None and cancel_handle.cancelled:
            return

        full_content = "".join(chunks)
        truncated = finish_reason == "length"
        if truncated and not allow_truncation:
            raise LLMError(
                "truncated",
                "the model exhausted max_tokens before writing code",
                status=200,
            )
        if not full_content.strip():
            raise LLMError("empty_completion", "the model returned no code", status=200)
        yield (
            "done",
            {
                "content": full_content,
                "finish_reason": finish_reason,
                "truncated": truncated,
                "usage": usage,
                "model": final_model,
            },
        )

    return _iterate()


def test_connection(
    base_url: str,
    api_key: str,
    model: str,
    *,
    timeout: float = 20.0,
    disable_thinking: bool = True,
    allow_private_ips: bool = True,
    bypass_proxy: bool = False,
) -> dict[str, Any]:
    """Verify endpoint reachability, API key, and model with a minimal chat ping."""
    started = time.monotonic()
    answer = chat(
        base_url,
        api_key,
        model,
        [{"role": "user", "content": "Reply with OK."}],
        max_tokens=16,
        temperature=0.0,
        timeout=min(timeout, 25.0),
        disable_thinking=disable_thinking,
        allow_truncation=True,
        allow_private_ips=allow_private_ips,
        bypass_proxy=bypass_proxy,
    )
    latency_ms = int((time.monotonic() - started) * 1000)
    resolved_model = answer.get("model") or model
    return {
        "ok": True,
        "model": resolved_model,
        "latency_ms": latency_ms,
        "message": f"Connected to {resolved_model} ({latency_ms} ms).",
    }


__all__ = [
    "LLMError",
    "StreamCancelHandle",
    "chat",
    "chat_stream",
    "test_connection",
    "DEFAULT_TIMEOUT",
]
