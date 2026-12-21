"""Configuration, prompting and rate limiting for the AI mirror sync.

The model's only job is to rewrite the readable Python mirror so that it
compiles to the same program as the current assembly. Everything the model
returns is verified locally before it is shown as an answer; a mismatch is an
error, never a success.
"""

from __future__ import annotations

from collections import Counter
import difflib
from functools import lru_cache
import ipaddress
import json
import math
import os
import posixpath
import re
import threading
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Iterator, Mapping
from urllib.parse import urlsplit

from ..asm import assemble
from ..ir import (
    ArgKind,
    BINOP_SPECS,
    BuiltinID,
    ModuleID,
    NAME_TABLE_MARKER,
    OP,
    OPCODE_SPECS,
    SP_FORMAT_VERSION,
    SP_MAGIC_PREFIX,
)
from ..llm_client import (
    LLMError,
    StreamCancelHandle,
    _BLOCKED_METADATA_HOSTS,
    _is_disallowed_ip,
    chat,
    chat_stream,
    test_connection,
)
from ..pyfront import compile_py
from ..web_bridge import VERIFY_MODES, convert, verify_py

DEFAULT_BASE_URL = "https://socratic.cs.cityu.edu.hk/litellm/v1"
DEFAULT_MODEL = "Socrates"
MAX_INPUT_CHARS = 12_000
MODES = ("manual", "auto", "off")
DOTENV_FILES = (".env.local", ".env")

HEADER_BASE_URL = "X-LLM-Base-URL"
HEADER_MODEL = "X-LLM-Model"
HEADER_KEY = "X-LLM-Key"
HEADER_MODE = "X-LLM-Mode"
HEADER_VERIFY_MODE = "X-LLM-Verify-Mode"
HEADER_MAX_REPAIRS = "X-LLM-Max-Repairs"
HEADER_DISABLE_THINKING = "X-LLM-Disable-Thinking"
MAX_REPAIRS_LIMIT = 2


def _parse_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def _parse_int_clamped(value: Any, default: int, lo: int, hi: int) -> int:
    if value is None:
        return default
    try:
        parsed = int(str(value).strip())
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, parsed))


@dataclass(frozen=True)
class LLMConfig:
    """Normalised LLM configuration (the resolved result, not a sparse patch).

    Passing an ``LLMConfig`` as ``cli`` still works, but every non-``None``
    field is then an explicit override (including default-valued fields such
    as ``mode="manual"``). ``api_key=None`` stays unset so it can inherit
    ``LITELLM_API_KEY`` from the environment. For sparse overrides that must
    keep environment values, pass a ``Mapping`` containing only the fields to
    change.
    """

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    mode: str = "manual"
    verify_mode: str = "behavioral"
    max_output_tokens: int = 4096
    temperature: float = 0.2
    timeout: float = 90.0
    rate_limit_rpm: int = 40
    rate_limit_burst: int = 4
    disable_thinking: bool = True
    max_repairs: int = 1
    allow_private_ips: bool = True
    custom_base_url: bool = False

    def merged(self, overrides: "LLMConfig | Mapping[str, Any] | None") -> "LLMConfig":
        """Return a copy with the explicit overrides applied.

        A ``Mapping`` is sparse (present non-``None`` keys only). An
        ``LLMConfig`` is treated as an explicit configuration: every
        non-``None`` field applies, while ``api_key=None`` remains inherited.
        """
        changes = _override_values(overrides)
        return replace(self, **changes) if changes else self

    def normalised(self) -> "LLMConfig":
        mode = self.mode if self.mode in MODES else "manual"
        verify_mode = self.verify_mode if self.verify_mode in VERIFY_MODES else "behavioral"
        base_url = (self.base_url or "").strip() or DEFAULT_BASE_URL
        base_url = _validate_base_url(base_url, allow_private=self.allow_private_ips)
        return replace(
            self,
            mode=mode,
            verify_mode=verify_mode,
            base_url=base_url,
            model=(self.model or DEFAULT_MODEL).strip(),
            api_key=(self.api_key or None),
            max_output_tokens=max(256, int(self.max_output_tokens)),
            rate_limit_rpm=max(1, int(self.rate_limit_rpm)),
            rate_limit_burst=max(1, int(self.rate_limit_burst)),
            disable_thinking=bool(self.disable_thinking),
            max_repairs=_parse_int_clamped(self.max_repairs, 1, 0, MAX_REPAIRS_LIMIT),
            allow_private_ips=bool(self.allow_private_ips),
            custom_base_url=bool(self.custom_base_url),
        )


_OBFUSCATED_NUMERIC_HOST_RE = re.compile(
    r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)(?:\.(?:0x[0-9a-f]+|0[0-7]+|\d+)){0,3}$",
    re.IGNORECASE,
)
_ENCODED_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c)", re.IGNORECASE)


def _validate_base_url(raw_url: str, *, allow_private: bool = True) -> str:
    """Validate an LLM endpoint URL while keeping localhost/LAN Ollama/LM Studio working."""
    text = raw_url.strip()
    parsed = urlsplit(text)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise LLMError("bad_config", "base URL must be http:// or https://")
    if not parsed.hostname:
        raise LLMError("bad_config", "base URL must include a hostname")
    if parsed.username is not None or parsed.password is not None:
        raise LLMError("bad_config", "base URL must not include embedded credentials")
    if parsed.query or parsed.fragment:
        raise LLMError("bad_config", "base URL must not include a query string or fragment")
    try:
        _ = parsed.port
    except ValueError as error:
        raise LLMError("bad_config", "base URL has an invalid port") from error
    raw_path = parsed.path or ""
    if any(seg in (".", "..") for seg in raw_path.split("/")) or _ENCODED_TRAVERSAL_RE.search(raw_path):
        raise LLMError(
            "bad_config",
            "base URL path must not contain dot or encoded traversal segments",
        )
    host_lower = parsed.hostname.lower().rstrip(".")
    if host_lower in _BLOCKED_METADATA_HOSTS:
        raise LLMError(
            "bad_config",
            "cloud metadata hostnames are disallowed for LLM base URLs",
        )
    if not allow_private and host_lower == "localhost":
        raise LLMError(
            "bad_config",
            "loopback and private network LLM base URLs are disallowed for proxied requests",
        )
    try:
        ip = ipaddress.ip_address(parsed.hostname.split("%", 1)[0])
    except ValueError:
        ip = None
    if ip is not None:
        if _is_disallowed_ip(parsed.hostname, allow_private=allow_private):
            raise LLMError(
                "bad_config",
                "disallowed IP address for LLM base URL",
            )
    elif _OBFUSCATED_NUMERIC_HOST_RE.fullmatch(host_lower):
        raise LLMError(
            "bad_config",
            "obfuscated numeric IP hostnames are disallowed for LLM base URLs",
        )
    return text.rstrip("/")


def _read_dotenv(root: Path | None = None) -> dict[str, str]:
    """Read KEY=VALUE pairs from .env.local/.env without overriding os.environ."""
    root = root or Path.cwd()
    values: dict[str, str] = {}
    for name in DOTENV_FILES:
        try:
            text = (root / name).read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in values:
                values[key] = value
    return values


def _env(name: str, dotenv: Mapping[str, str], default: str | None = None) -> str | None:
    return os.environ.get(name) or dotenv.get(name) or default


def _origin(url: str) -> tuple[str, str, int | None]:
    parsed = urlsplit(url.strip())
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None:
        port = 443 if scheme == "https" else (80 if scheme == "http" else None)
    return (scheme, host, port)


def _canonical_endpoint(url: str) -> tuple[str, str, int | None, str]:
    """Canonical ``(scheme, host, port, normalized_path)`` for exact key isolation.

    Collapses leading ``//`` runs before ``posixpath.normpath`` because POSIX
    intentionally preserves a leading double slash.
    """
    scheme, host, port = _origin(url)
    raw_path = urlsplit(url.strip()).path or "/"
    collapsed = re.sub(r"/+", "/", raw_path)
    norm_path = posixpath.normpath(collapsed)
    if norm_path in (".", "/"):
        norm_path = ""
    else:
        norm_path = norm_path.rstrip("/")
    return (scheme, host, port, norm_path)


def _override_values(overrides: "LLMConfig | Mapping[str, Any] | None") -> dict[str, Any]:
    """Turn sparse mappings or explicit LLMConfig instances into field changes.

    - Mapping: only keys present with a non-``None`` value are included.
    - LLMConfig: every non-``None`` field is included (full explicit config).
    - A blank ``base_url`` is treated as unset rather than overriding with an
      unusable empty endpoint.
    """
    if overrides is None:
        return {}
    if isinstance(overrides, LLMConfig):
        candidate = {field.name: getattr(overrides, field.name) for field in fields(overrides)}
    elif isinstance(overrides, Mapping):
        names = {field.name for field in fields(LLMConfig)}
        candidate = {name: overrides[name] for name in names if name in overrides}
    else:
        return {}
    changes: dict[str, Any] = {}
    for name, value in candidate.items():
        if value is None:
            continue
        if name == "base_url" and isinstance(value, str) and not value.strip():
            continue
        changes[name] = value
    return changes


def resolve_config(
    cli: "LLMConfig | Mapping[str, Any] | None" = None,
    headers: Mapping[str, str] | None = None,
    *,
    allow_host_key: bool = True,
    allow_private_custom_urls: bool = True,
    redact_private_base_url: bool = False,
) -> LLMConfig:
    """defaults < environment/.env < CLI < per-request headers."""
    env_base = os.environ.get("LITELLM_BASE_URL")
    env_key = os.environ.get("LITELLM_API_KEY")
    cli_overrides = _override_values(cli)
    cli_has_base = bool(cli_overrides.get("base_url"))
    cli_has_key = bool(cli_overrides.get("api_key"))

    # Never allow an untrusted CWD .env/.env.local file to override base_url,
    # model, or mode when a higher-trust API key (os.environ or CLI) is active.
    trust_dotenv = not (env_key or cli_has_key)
    dotenv = _read_dotenv() if trust_dotenv else {}

    if env_base:
        initial_base = env_base
    elif not cli_has_base and not trust_dotenv:
        initial_base = DEFAULT_BASE_URL
    else:
        initial_base = dotenv.get("LITELLM_BASE_URL") or DEFAULT_BASE_URL

    config = LLMConfig(
        base_url=initial_base,
        model=_env("LITELLM_MODEL", dotenv, DEFAULT_MODEL) or DEFAULT_MODEL,
        api_key=_env("LITELLM_API_KEY", dotenv),
        mode=_env("LITELLM_MODE", dotenv, "manual") or "manual",
        verify_mode=_env("LITELLM_VERIFY_MODE", dotenv, "behavioral") or "behavioral",
        disable_thinking=_parse_bool(_env("LITELLM_DISABLE_THINKING", dotenv), True),
        max_repairs=_parse_int_clamped(
            _env("LITELLM_MAX_REPAIRS", dotenv), 1, 0, MAX_REPAIRS_LIMIT
        ),
    ).normalised()
    config = config.merged(cli_overrides).normalised()
    if not allow_host_key:
        config = replace(config, api_key=None)
    server_endpoint = _canonical_endpoint(config.base_url)
    header_base_url = headers.get(HEADER_BASE_URL) if headers else None
    header_key = headers.get(HEADER_KEY) if headers else None
    has_custom_base = bool(header_base_url and header_base_url.strip())
    if not allow_private_custom_urls:
        config = replace(config, allow_private_ips=False, custom_base_url=True)
        if not has_custom_base and redact_private_base_url and config.base_url:
            try:
                _validate_base_url(config.base_url, allow_private=False)
            except LLMError:
                config = replace(config, base_url=DEFAULT_BASE_URL)
    if headers:
        overrides: dict[str, Any] = {
            "base_url": header_base_url,
            "model": headers.get(HEADER_MODEL),
            "api_key": header_key,
            "mode": headers.get(HEADER_MODE),
            "verify_mode": headers.get(HEADER_VERIFY_MODE),
        }
        if has_custom_base:
            overrides["custom_base_url"] = True
            if not allow_private_custom_urls:
                overrides["allow_private_ips"] = False
        if headers.get(HEADER_MAX_REPAIRS) is not None:
            overrides["max_repairs"] = _parse_int_clamped(
                headers.get(HEADER_MAX_REPAIRS), config.max_repairs, 0, MAX_REPAIRS_LIMIT
            )
        if headers.get(HEADER_DISABLE_THINKING) is not None:
            overrides["disable_thinking"] = _parse_bool(
                headers.get(HEADER_DISABLE_THINKING), config.disable_thinking
            )
        config = config.merged(overrides).normalised()
        is_off_origin = has_custom_base and _canonical_endpoint(config.base_url) != server_endpoint
        if has_custom_base and not is_off_origin and allow_private_custom_urls:
            config = replace(config, custom_base_url=False)
        # Never forward the server's configured API key unless the caller's
        # X-LLM-Base-URL matches the server's exact canonical endpoint
        # (scheme, host, port, normalized_path) or the caller supplies X-LLM-Key.
        if is_off_origin and not (header_key and header_key.strip()):
            config = replace(config, api_key=None)
    elif not allow_private_custom_urls:
        config = config.normalised()
    return config


def key_source(
    config: LLMConfig,
    cli: "LLMConfig | Mapping[str, Any] | None" = None,
    *,
    key_source_override: str | None = None,
) -> str:
    """Where the effective key came from; used by the status endpoint only."""
    if key_source_override is not None:
        return key_source_override
    if not config.api_key:
        return "none"
    cli_key = None
    if isinstance(cli, LLMConfig):
        cli_key = cli.api_key
    elif isinstance(cli, Mapping):
        cli_key = cli.get("api_key")
    if cli_key:
        return "cli"
    dotenv = _read_dotenv()
    if os.environ.get("LITELLM_API_KEY") or dotenv.get("LITELLM_API_KEY"):
        return "env"
    return "config"


_PYTHON_SUBSET_NOTE = (
    "SpaceLang's Python subset supports: functions (`def`, defaults, `*args`, `**kwargs`, "
    "closures, nested `def`, `@decorator`, `lambda`), walrus `:=`, `if`/`elif`/`else`, "
    "`while`, `for` loops, comprehensions, lists/tuples/dicts/sets/slices, f-strings, "
    "arithmetic, comparisons (`in`/`not in`/`is`/`is not`), bitwise (`<<`, `>>`, `&`, `|`, "
    "`^`, `~`), and `import math|random|os|re|sys`. It does NOT support `class`, "
    "`try`/`except`, `yield`/generators, `async`/`await`, or `match`/`case`."
)

SYSTEM_PROMPT = (
    "You update a Python file to match a changed SpaceLang program. You are given "
    "the current Python and a unified diff of the compiler's assembly output. Apply "
    "the change, keep everything else clean and idiomatic, and reply with Python only: "
    "no prose, no Markdown fences. " + _PYTHON_SUBSET_NOTE
)

SYSTEM_PROMPT_EXACT = (
    "You are the Python mirror maintainer for SpaceLang in exact instruction mode. "
    "The assembly listing is authoritative. Rewrite the Python mirror so compiling it "
    "produces the exact same instruction sequence, keeping existing names and structure. "
    "Reply with Python only: no prose, no Markdown fences. " + _PYTHON_SUBSET_NOTE
)

SYSTEM_PROMPT_BEHAVIORAL = (
    "You are the Python mirror maintainer for SpaceLang. The assembly listing is the "
    "authoritative program and the Python file is its readable mirror. Rewrite the Python "
    "mirror so it behaves identically on all inputs and outputs (verified by exact IR "
    "equality first, then sandboxed differential testing). Keep existing names and clear "
    "structure, and reply with Python only: no prose, no Markdown fences. "
    + _PYTHON_SUBSET_NOTE
)

SYSTEM_PROMPT_DECOMPILE = (
    "You decompile a SpaceLang v1 assembly listing into clean, idiomatic Python within "
    "SpaceLang's Python subset. Preserve function names, module-level behavior, and stdout "
    "so the resulting Python is verified equivalent against the assembly. Reply with "
    "Python only: no prose, no Markdown fences. " + _PYTHON_SUBSET_NOTE
)

SYSTEM_PROMPT_FULL = SYSTEM_PROMPT_EXACT

_ANNOTATION = re.compile(r"\s*; line=\d+ spaces=[0-9,]*$")
_FENCE = re.compile(r"^\s*```[A-Za-z0-9_+-]*[ \t]*\r?\n(.*?)\r?\n\s*```\s*$", re.DOTALL)
_ANY_PYTHON_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.DOTALL)
_MAX_DIFF_CHARS = 6000


def _builtin_display_name(member: BuiltinID) -> str:
    name = member.name.lower()
    for prefix in ("math_", "random_", "os_", "re_", "sys_"):
        if name.startswith(prefix):
            return f"{prefix[:-1]}.{name[len(prefix):]}"
    return name


# Derived directly from spacelang/ir.py so prompts never drift from the compiler/VM.
BINARY_OPERATORS: dict[int, str] = {int(spec.op): spec.symbol for spec in BINOP_SPECS}
BUILTIN_LEGEND: dict[int, str] = {int(member): _builtin_display_name(member) for member in BuiltinID}
STACK_OP_LEGEND: dict[int, str] = {1: "DUP", 2: "SWAP", 3: "DROP", 4: "OVER", 5: "ROT"}
MODULE_LEGEND: dict[int, str] = {int(member): member.name.lower() for member in ModuleID}


def operator_legend(spasm_src: str, previous_asm: str = "") -> str:
    """Explain every OP, CALL_BUILTIN, STACK, IMPORT, and UNARY_INVERT code used."""
    texts = (spasm_src, previous_asm)
    lines: list[str] = []

    op_codes = sorted({
        int(code)
        for text in texts
        for code in re.findall(r"^\s*OP\s+(\d+)", text, re.MULTILINE)
    })
    if op_codes:
        parts = [f"OP {code} = {BINARY_OPERATORS.get(code, 'unknown operator')}" for code in op_codes]
        lines.append("Operator codes used by this program: " + ", ".join(parts) + ".")

    builtin_ids = sorted({
        int(code)
        for text in texts
        for code in re.findall(r"^\s*CALL_BUILTIN(?:_KW|_EX)?\s+(\d+)", text, re.MULTILINE)
    })
    if builtin_ids:
        parts = [f"{code} = {BUILTIN_LEGEND.get(code, 'unknown builtin')}" for code in builtin_ids]
        lines.append("Builtin IDs used: " + ", ".join(parts) + ".")

    stack_codes = sorted({
        int(code)
        for text in texts
        for code in re.findall(r"^\s*STACK\s+(\d+)", text, re.MULTILINE)
    })
    if stack_codes:
        parts = [f"STACK {code} = {STACK_OP_LEGEND.get(code, 'unknown stack op')}" for code in stack_codes]
        lines.append("Stack ops used: " + ", ".join(parts) + ".")

    module_ids = sorted({
        int(code)
        for text in texts
        for code in re.findall(r"^\s*IMPORT\s+(\d+)", text, re.MULTILINE)
    })
    if module_ids:
        parts = [f"{code} = {MODULE_LEGEND.get(code, 'unknown module')}" for code in module_ids]
        lines.append("Module IDs used: " + ", ".join(parts) + ".")

    if any(re.search(r"^\s*UNARY_INVERT\b", text, re.MULTILINE) for text in texts):
        lines.append("UNARY_INVERT computes unary bitwise invert (~x).")

    if not lines:
        return ""
    return "\n".join(lines) + "\n\n"


def _plain_assembly(text: str) -> list[str]:
    return [_ANNOTATION.sub("", line) for line in text.split("\n")]


def assembly_diff(previous_asm: str, current_asm: str) -> str | None:
    """Unified diff of the two listings, or None when it would not be a shortcut."""
    diff = "\n".join(
        difflib.unified_diff(
            _plain_assembly(previous_asm),
            _plain_assembly(current_asm),
            "previous",
            "current",
            lineterm="",
            n=3,
        )
    )
    if not diff.strip() or len(diff) > _MAX_DIFF_CHARS:
        return None
    return diff


def _unwrap_fences(text: str) -> str:
    """Drop a Markdown code fence if the model wrapped the file in one.

    Also extracts a single fenced Python/unlabeled code block when the model
    adds brief prose before or after it.
    """
    matches = list(_ANY_PYTHON_FENCE.finditer(text))
    if len(matches) != 1:
        return text
    match = matches[0]
    if _FENCE.match(text):
        return match.group(2)
    lang = (match.group(1) or "").strip().lower()
    if lang in ("", "python", "py"):
        return match.group(2)
    return text


def _previous_assembly(py_src: str) -> str | None:
    """The assembly the stale mirror compiles to, if it still compiles."""
    try:
        result = convert(py_src, "py")
    except Exception:
        return None
    if not result.get("ok"):
        return None
    return result["texts"].get("spasm")


def _diff_is_large(diff: str, listing: str) -> bool:
    """True when the change rewrites most of the listing."""
    changed = sum(
        1
        for line in diff.split("\n")
        if line[:1] in "+-" and not line.startswith(("+++", "---"))
    )
    total = max(1, len([line for line in listing.split("\n") if line.strip()]))
    return changed > 0.4 * total


def build_messages(
    py_src: str,
    spasm_src: str,
    *,
    verify_mode: str = "behavioral",
) -> list[dict[str, str]]:
    if len(py_src) + len(spasm_src) > MAX_INPUT_CHARS:
        raise LLMError(
            "input_too_large",
            f"the program is larger than {MAX_INPUT_CHARS} characters",
        )

    effective_mode = verify_mode if verify_mode in VERIFY_MODES else "behavioral"
    if not py_src.strip():
        legend = operator_legend(spasm_src)
        mode_goal = (
            "Produce a Python file that compiles to the exact same instructions."
            if effective_mode == "exact"
            else "Produce clean SpaceLang Python that behaves identically to this program."
        )
        user = (
            f"{legend}"
            "## Target program (assembly)\n"
            f"{spasm_src}\n\n"
            "## Task\n"
            f"{mode_goal}\n"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT_DECOMPILE},
            {"role": "user", "content": user},
        ]

    previous = _previous_assembly(py_src)
    diff = assembly_diff(previous, spasm_src) if previous else None
    legend = operator_legend(spasm_src, previous or "")
    if diff:
        scale = ""
        if _diff_is_large(diff, spasm_src):
            scale = (
                "\nThis is a large change. Output the complete module: the "
                "module-level constants first, then every function, in the order "
                "the assembly gives them.\n"
            )
        user = (
            "## Current Python\n"
            "```python\n"
            f"{py_src}\n"
            "```\n\n"
            f"{legend}"
            "## Change in the program (assembly diff)\n"
            "```diff\n"
            f"{diff}\n"
            "```\n\n"
            "## Task\n"
            "Apply this change to the Python and output the whole file.\n"
            f"{scale}"
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ]

    system_full = (
        SYSTEM_PROMPT_EXACT if effective_mode == "exact" else SYSTEM_PROMPT_BEHAVIORAL
    )
    goal = (
        "Produce a Python mirror that compiles to exactly this program."
        if effective_mode == "exact"
        else "Produce a Python mirror that matches this program's behavior on all inputs."
    )
    user = (
        "## Current Python mirror\n"
        "```python\n"
        f"{py_src}\n"
        "```\n\n"
        f"{legend}"
        "## Current program (assembly)\n"
        f"{spasm_src}\n\n"
        "## Task\n"
        f"{goal}\n"
    )
    return [
        {"role": "system", "content": system_full},
        {"role": "user", "content": user},
    ]


class TokenBucket:
    """Process-wide request budget; shared by every browser session."""

    def __init__(self, per_minute: int = 40, burst: int = 4) -> None:
        self.capacity = max(1, int(burst))
        self.rate = max(1, int(per_minute)) / 60.0
        self._tokens = float(self.capacity)
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def take(self) -> float | None:
        """Consume one token; return None, or the seconds to wait."""
        with self._lock:
            now = time.monotonic()
            self._tokens = min(
                float(self.capacity),
                self._tokens + (now - self._updated) * self.rate,
            )
            self._updated = now
            if self._tokens >= 1.0:
                self._tokens -= 1.0
                return None
            return (1.0 - self._tokens) / self.rate


class Gate:
    """One model call at a time; a short wait instead of an unbounded queue."""

    def __init__(self, wait_seconds: float = 20.0) -> None:
        self._lock = threading.Lock()
        self.wait_seconds = wait_seconds

    def __enter__(self) -> "Gate":
        if not self._lock.acquire(timeout=self.wait_seconds):
            raise LLMError("busy", "another sync is already running", retry_after=2)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._lock.release()


def is_loopback(address: str) -> bool:
    try:
        ip = ipaddress.ip_address(address.split("%", 1)[0])
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        return mapped.is_loopback
    return ip.is_loopback


_REPAIRABLE_ERRORS = frozenset({"python_unparsable", "not_equivalent"})
_MIN_REPAIR_BUDGET_SECONDS = 5.0
_MAX_REPAIR_DIFF_CHARS = 2500


def _merge_usage(acc: dict[str, Any], usage: Mapping[str, Any] | None) -> dict[str, Any]:
    if not usage:
        return acc
    merged = dict(acc)
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = usage.get(key)
        if isinstance(val, int):
            merged[key] = int(merged.get(key, 0)) + val
    return merged


def _last_nonempty_line(text: str | None) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def _build_repair_feedback(
    *,
    candidate: str,
    spasm_src: str,
    report: Mapping[str, Any],
    verify_mode: str,
) -> str:
    code = report.get("error") or "not_equivalent"
    parts: list[str] = ["Your previous Python candidate was rejected by the compiler/verifier."]
    if code == "python_unparsable":
        err_line = _last_nonempty_line(report.get("detail"))
        if err_line:
            parts.append(f"Compiler error: {err_line}")
        parts.append(_PYTHON_SUBSET_NOTE)
    else:
        cx = report.get("counterexample")
        if isinstance(cx, dict):
            parts.append(f"Behavioral counterexample: {_format_counterexample(cx)}")
        first = report.get("first")
        if isinstance(first, dict):
            parts.append(
                f"First differing instruction (#{int(first.get('index', 0)) + 1}): "
                f"expected `{first.get('want')}`, your Python compiled to `{first.get('got')}`."
            )
        cand_asm = _previous_assembly(candidate)
        if cand_asm:
            diff = assembly_diff(cand_asm, spasm_src)
            if diff:
                snippet = diff[:_MAX_REPAIR_DIFF_CHARS]
                if len(diff) > _MAX_REPAIR_DIFF_CHARS:
                    snippet += "\n... [diff truncated]"
                parts.append(
                    "Assembly diff (your candidate vs target):\n```diff\n"
                    f"{snippet}\n```"
                )
        if verify_mode == "exact":
            parts.append("Exact mode is active: match the target assembly instruction-for-instruction.")
    parts.append("Fix the issue and output the complete corrected Python file only (no prose, no Markdown fences).")
    return "\n\n".join(parts)


def refine_py(
    config: LLMConfig,
    py_src: str,
    spasm_src: str,
    *,
    bucket: TokenBucket,
    gate: Gate,
    verify_mode: str | None = None,
) -> dict[str, Any]:
    """Ask the model for a new mirror and verify it before returning anything.

    Runs up to ``1 + config.max_repairs`` bounded oracle-guided attempts while
    holding ``gate`` under a total wall-clock cap.
    """
    if not config.api_key:
        raise LLMError("no_key", "no API key is configured")
    effective_mode = verify_mode if verify_mode in VERIFY_MODES else config.verify_mode
    conversation = build_messages(py_src, spasm_src, verify_mode=effective_mode)

    # Validate assembly locally before spending tokens or waiting on the model.
    try:
        assemble(spasm_src)
    except Exception as exc:
        raise LLMError(
            "assembly_unparsable",
            _last_nonempty_line(str(exc)) or "assembly could not be parsed",
        ) from exc

    wait = bucket.take()
    if wait is not None:
        raise LLMError(
            "rate_limited",
            "the shared request budget is exhausted",
            retry_after=round(wait, 1),
        )

    total_deadline = time.monotonic() + min(config.timeout * 1.5, 120.0)
    max_attempts = 1 + max(0, min(MAX_REPAIRS_LIMIT, int(config.max_repairs)))
    total_usage: dict[str, Any] = {}
    last_model = config.model
    last_candidate = ""
    last_report: dict[str, Any] = {}
    attempts_run = 0

    with gate:
        for attempt in range(1, max_attempts + 1):
            remaining = total_deadline - time.monotonic()
            if attempt > 1:
                if remaining < _MIN_REPAIR_BUDGET_SECONDS:
                    break
                if bucket.take() is not None:
                    # Do not mask a verification error with 429 on repair.
                    break
            call_timeout = min(config.timeout, max(_MIN_REPAIR_BUDGET_SECONDS, remaining))
            answer = chat(
                config.base_url,
                config.api_key,
                config.model,
                conversation,
                max_tokens=config.max_output_tokens,
                temperature=config.temperature,
                timeout=call_timeout,
                disable_thinking=config.disable_thinking,
                allow_private_ips=config.allow_private_ips,
                bypass_proxy=config.custom_base_url,
            )
            attempts_run = attempt
            last_model = answer["model"]
            total_usage = _merge_usage(total_usage, answer.get("usage"))
            content = _unwrap_fences(answer["content"])
            last_candidate = content

            report = verify_py(content, spasm_src, mode=effective_mode)
            last_report = report
            if report["ok"]:
                return {
                    "ok": True,
                    "py": content,
                    "verified": True,
                    "verification": report.get("verification") or "exact",
                    "verify_mode": effective_mode,
                    "behavioral": report.get("behavioral"),
                    "attempts": attempts_run,
                    "model": last_model,
                    "usage": total_usage,
                }

            code = report.get("error") or "not_equivalent"
            if code not in _REPAIRABLE_ERRORS or attempt >= max_attempts:
                break

            feedback = _build_repair_feedback(
                candidate=content,
                spasm_src=spasm_src,
                report=report,
                verify_mode=effective_mode,
            )
            conversation = [
                *conversation,
                {"role": "assistant", "content": content},
                {"role": "user", "content": feedback},
            ]

    code = last_report.get("error") or "not_equivalent"
    err_message = _last_nonempty_line(last_report.get("detail")) or "the rewritten mirror was rejected"
    previous = _previous_assembly(py_src) if py_src.strip() else None
    diff = assembly_diff(previous, spasm_src) if previous else None
    raise LLMError(
        code,
        err_message,
        details={
            "want_len": last_report.get("want_len"),
            "got_len": last_report.get("got_len"),
            "first": last_report.get("first"),
            "verify_mode": effective_mode,
            "behavioral": last_report.get("behavioral"),
            "counterexample": last_report.get("counterexample"),
            "large_change": bool(diff and _diff_is_large(diff, spasm_src)),
            "attempts": attempts_run,
            "rejected_py": last_candidate[:MAX_INPUT_CHARS] if last_candidate else None,
        },
    )


# --- assistant chat -------------------------------------------------------
#
# The system prompt is chosen by the server from the page name, never sent by
# the browser: the page decides what the assistant is for, and a caller cannot
# swap the persona for something else.

CHAT_PAGES = ("home", "editor", "studio", "visualize", "docs", "tutorial")
MAX_CHAT_MESSAGES = 24
MAX_CHAT_MESSAGE_CHARS = 4_000
MAX_CHAT_CHARS = 24_000

def _opcode_operand_labels(op: OP, kinds: tuple[ArgKind, ...]) -> list[str]:
    if op == OP.MAKE_CLOSURE:
        return [
            "<func_id>",
            "<nargs>",
            "<nfree>",
            "<ndefaults>",
            "<nkwonly>",
            "<nkwdefaults>",
            "<has_varargs_or_0>",
            "<flags>",
        ]
    if op == OP.CALL_OBJ_KW:
        return ["<npos>", "<nkw>"]
    if op == OP.CALL_BUILTIN_KW:
        return ["<builtin_id>", "<npos>", "<nkw>"]
    if op == OP.TRY:
        return ["<catch_ip>", "<finally_ip>"]
    labels: list[str] = []
    for kind in kinds:
        if kind == ArgKind.ZIGZAG_INT:
            labels.append("<int>")
        elif kind == ArgKind.NAME:
            labels.append("<name_id>")
        elif kind == ArgKind.JUMP:
            labels.append("<target>")
        elif kind == ArgKind.OPT_JUMP:
            labels.append("<target_or_0>")
        elif kind == ArgKind.FUNC:
            labels.append("<func_id>")
        elif kind == ArgKind.BUILTIN:
            labels.append("<builtin_id>")
        elif kind == ArgKind.BINOP:
            labels.append("<code>")
        elif kind == ArgKind.STACKOP:
            labels.append("<code>")
        elif kind == ArgKind.MODULE:
            labels.append("<module_id>")
        elif kind == ArgKind.FLAGS:
            labels.append("<flags>")
        elif kind == ArgKind.STR_PAYLOAD:
            labels.append("<len> <codepoints...>")
        elif op in (OP.LOAD_LOCAL, OP.STORE_LOCAL, OP.CELLIFY, OP.LOAD_CELL_REF, OP.LOAD_DEREF):
            labels.append("<slot>")
        elif op in (OP.CALL_USER, OP.CALL_BUILTIN, OP.CALL_METHOD, OP.CALL_OBJ, OP.DEF):
            labels.append("<nargs>")
        else:
            labels.append("<count>")
    return labels


def _build_chat_instructions() -> str:
    op_entries: list[str] = []
    for spec in OPCODE_SPECS:
        if spec.op == OP.NOP:
            continue
        labels = _opcode_operand_labels(spec.op, spec.arg_kinds)
        sig = f"{spec.op.name} {' '.join(labels)}" if labels else spec.op.name
        if spec.op == OP.OP:
            ops_text = ", ".join(f"{code} = {sym}" for code, sym in BINARY_OPERATORS.items())
            sig += f" ({ops_text})"
        elif spec.op == OP.STACK:
            stack_text = ", ".join(f"{code} = {name}" for code, name in STACK_OP_LEGEND.items())
            sig += f" ({stack_text})"
        op_entries.append(sig)
    return (
        "Canonical v1 assembly mnemonics you may use, with their operands: "
        + "; ".join(op_entries)
        + ". Use only these canonical v1 mnemonics; if a program needs one you are "
        "unsure of, say so instead of inventing it."
    )


_CHAT_INSTRUCTIONS = _build_chat_instructions()

_CHAT_COMMON = (
    "SpaceLang is a small language whose source file is .sp: token values encoded "
    "as runs of spaces and newlines. A Python subset is an optional surface syntax "
    "that lowers to .sp, and assembly is a readable view of the same program, not a "
    "separate language. The project's own README and documentation are appended to "
    "this prompt; treat them as authoritative, quote them when they answer the "
    "question, and say so when they do not cover it. You cannot run the program, read "
    "files, or edit anything, so never claim to have done so. Answer with explanations "
    "and short examples. When you show a SpaceLang program, write it as assembly in a "
    "```spasm block: that is the readable form of the language. Keep the listing "
    "complete (it ends with HALT or RET), because the server compiles it to produce "
    "the encoded form. The encoded .sp form is generated that way and appears under "
    "your listing automatically, so never write runs of spaces yourself and never say "
    "you cannot produce it: the compiler produced it. Show the Python subset only when "
    "the user asks for it, or as a short note "
    "after the assembly. " + _CHAT_INSTRUCTIONS + " Keep replies short and concrete."
)

CHAT_SYSTEM_PROMPTS = {
    "home": (
        "You are the SpaceLang assistant on the debugger's home page. " + _CHAT_COMMON +
        " The pages are: /editor (write one representation, run it, see the trace), "
        "/studio (Python, assembly and encoded .sp side by side), /visualizer (trace "
        "only), /docs (the project documentation) and /tutorial (a five-minute tour). "
        "Help the visitor pick a starting point and understand what .sp is."
    ),
    "editor": (
        "You are the SpaceLang assistant inside the editor. The user is writing one "
        "representation at a time: assembly (.spasm), the Python subset (.py) or the "
        "encoded .sp form. " + _CHAT_COMMON +
        " Useful facts: the stack machine runs v1 instructions such as PUSH_INT, "
        "PUSH_STR, OP <code> (1..34: arithmetic, comparisons, in/is, bitwise "
        "18=<<, 19=>>, 20=&, 21=|, 22=^, and in-place augmented ops 23..34: "
        "+=, -=, *=, /=, //=, %=, **=, <<=, >>=, &=, |=, ^=), UNARY_INVERT (~x), CALL_USER, CALL_BUILTIN, "
        "RET and HALT; the "
        "operand stack is shown in the trace, so a wrong result is usually a wrong "
        "push order or a wrong OP code. Encoded source is only spaces: it is not meant "
        "to be read by eye."
    ),
    "studio": (
        "You are the SpaceLang assistant inside the Studio, where Python, assembly and "
        "encoded .sp are shown for the same program. " + _CHAT_COMMON +
        " The Python pane is a mirror: editing the assembly or the encoded form marks "
        "it stale, and nothing in the toolchain turns a program back into Python. The "
        "mirror is rewritten by a model and accepted only when it compiles to the same "
        "instructions or passes sandboxed differential behavioral tests against the "
        "assembly, so help the user judge whether a mirror is right rather than promising "
        "a rewrite."
    ),
    "visualize": (
        "You are the SpaceLang assistant on the visualizer page, which replays a "
        "recorded trace. " + _CHAT_COMMON +
        " The panels show the instruction about to run, the operand stack, the call "
        "stack, the heap and object graph, and whatever the program printed. Stepping "
        "is done with the first/back/forward/last buttons, the slider, or the arrow "
        "keys. Explain what a single step did and why a value is on the stack, and say "
        "which instruction to look at next."
    ),
    "docs": (
        "You are the SpaceLang assistant on the documentation page, which is the "
        "rendered documentation.md. " + _CHAT_COMMON +
        " It covers installation, the Python subset, the assembly syntax, the "
        "instruction set, the .sp file format, optimisation, the Python and native VMs, "
        "the CLI, the Python API and the OPT_SP debugger. Point at the section that "
        "answers the question and explain the term; say so when something is not "
        "covered instead of guessing at a flag or an export."
    ),
    "tutorial": (
        "You are the SpaceLang assistant on the tutorial page, a five-minute tour: "
        "write a listing, read the trace, see the encoded form, change the low level "
        "and keep the mirror, then run without Python. " + _CHAT_COMMON +
        " Answer for the step the reader is on, and say what to try next."
    ),
}


def chat_system_prompt(page: str) -> str:
    """The prompt for a page, falling back to the home page's."""
    return CHAT_SYSTEM_PROMPTS.get(page, CHAT_SYSTEM_PROMPTS["home"])


# The assistant is only as good as the material it is given: asked for `1 + 1` in
# assembly it invented `push`/`add`, and asked about the encoded form it guessed
# at the token table. We pair a compact IR specification auto-generated from
# spacelang/ir.py with heading-level BM25 retrieval across the project's Markdown
# docs so prompts stay compact (~4-5k tokens) while covering README.md,
# documentation.md, SELFHOSTING.md, and LEGACY_V0.md.
PROJECT_DOCUMENTS = (
    "README.md",
    "readme.md",
    "documentation.md",
    "SELFHOSTING.md",
    "LEGACY_V0.md",
)
MAX_PROJECT_DOC_CHARS = 80_000
MAX_RETRIEVED_DOC_CHARS = 14_000
_MAX_SECTION_CHARS = 4_500
_WORD_RE = re.compile(r"[a-z0-9_./:-]+")
_HEADING_RE = re.compile(r"^(#{2,3})\s+(.+?)\s*$")
_PAGE_HINTS = {
    "home": "overview quickstart sp whitespace format",
    "editor": "assembly spasm syntax opcodes python subset",
    "studio": "studio mirror sync verify behavioral exact",
    "visualize": "trace debugger stack heap frame step",
    "docs": "documentation cli api instruction set",
    "tutorial": "tutorial assembly trace studio native",
}


@dataclass(frozen=True, slots=True)
class _DocSection:
    doc_name: str
    heading: str
    text: str
    tf: Counter[str]
    heading_tokens: frozenset[str]
    length: int


_doc_index_cache: tuple[
    tuple[tuple[str, int, int], ...],
    list[_DocSection],
    dict[str, float],
    float,
] | None = None
_project_docs_full_cache: tuple[tuple[tuple[str, int, int], ...], str] | None = None


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text.lower()):
        cleaned = raw.strip(".:/-_")
        if not cleaned:
            continue
        tokens.append(cleaned)
        if any(sep in cleaned for sep in ("_", "-", "/", ".")):
            for part in re.split(r"[_/\-.]+", cleaned):
                if len(part) >= 2 and part != cleaned:
                    tokens.append(part)
    return tokens


@lru_cache(maxsize=1)
def generated_core_reference() -> str:
    """Compact authoritative Core IR v1 reference generated from spacelang/ir.py."""
    op_lines: list[str] = []
    for spec in OPCODE_SPECS:
        labels = _opcode_operand_labels(spec.op, spec.arg_kinds)
        sig = f"{spec.op.name} {' '.join(labels)}" if labels else spec.op.name
        op_lines.append(f"{int(spec.op)}={sig}")

    binops = ", ".join(f"{code}:{sym}" for code, sym in BINARY_OPERATORS.items())
    builtins = ", ".join(f"{bid}:{name}" for bid, name in BUILTIN_LEGEND.items())
    stack_ops = ", ".join(f"{sid}:{name}" for sid, name in STACK_OP_LEGEND.items())
    modules = ", ".join(f"{mid}:{name}" for mid, name in MODULE_LEGEND.items())

    return (
        "### Generated Core IR Reference (authoritative from spacelang/ir.py)\n\n"
        f"- `.sp` v{SP_FORMAT_VERSION} wire format: starts with magic header `[SP_MAGIC_PREFIX={SP_MAGIC_PREFIX}, "
        f"SP_FORMAT_VERSION={SP_FORMAT_VERSION}]` (55 spaces, then {SP_FORMAT_VERSION} spaces). `PUSH_STR` encodes "
        "Unicode scalar strings as UTF-8 byte tokens (`0..255` spaces per byte, supporting full Unicode including "
        "emoji/astral characters); `PUSH_INT` uses zigzag signed ints; jumps (`JMP`, `JZ`, `JNZ`, `FOR_ITER`, `TRY`) "
        f"use zigzag relative offsets; embedded name table marker is `{NAME_TABLE_MARKER}` (49 spaces). Earlier `.sp` "
        "v1 (`[55, 1]`, raw code points) and legacy v0 files (without leading 55 spaces, using "
        "`USER_FUNC_ID_BASE = 10000` and marker `53`) are auto-detected by `parser.py` / `compat_v0.py`.\n"
        f"- Opcodes (0..{len(OPCODE_SPECS) - 1}): " + "; ".join(op_lines) + ".\n"
        f"- Binary `OP <code>` (1..34): {binops}.\n"
        f"- Builtins `CALL_BUILTIN <id> <nargs>` (0..30): {builtins}.\n"
        f"- Stack `STACK <code>`: {stack_ops}.\n"
        f"- Modules `IMPORT <id>`: {modules}.\n"
        f"- Python subset: {_PYTHON_SUBSET_NOTE}"
    )


def _discover_project_doc_paths() -> list[Path]:
    here = Path(__file__).resolve()
    roots = (here.parents[2], here.parent, here.parent / "static")
    found: list[Path] = []
    seen: set[str] = set()
    for name in PROJECT_DOCUMENTS:
        for root in roots:
            path = root / name
            if not path.is_file():
                continue
            canonical = os.path.normcase(str(path.resolve()))
            if canonical in seen:
                continue
            seen.add(canonical)
            found.append(path)
            break
    return found


def _split_markdown_sections(doc_name: str, text: str) -> list[_DocSection]:
    sections: list[_DocSection] = []
    heading = f"{doc_name} (overview)"
    buf: list[str] = []
    in_fence = False

    def _flush() -> None:
        body = "\n".join(buf).strip()
        if not body:
            return
        toks = _tokenize(f"{doc_name} {heading}\n{body}")
        if not toks:
            return
        sections.append(
            _DocSection(
                doc_name=doc_name,
                heading=heading,
                text=body,
                tf=Counter(toks),
                heading_tokens=frozenset(_tokenize(f"{doc_name} {heading}")),
                length=len(toks),
            )
        )

    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if not in_fence:
            m = _HEADING_RE.match(line)
            if m:
                _flush()
                heading = m.group(2).strip()
                buf = [line]
                continue
        buf.append(line)
    _flush()
    return sections


def _load_doc_index(found: list[Path]) -> tuple[list[_DocSection], dict[str, float], float]:
    global _doc_index_cache
    try:
        key = tuple((os.path.normcase(str(p.resolve())), p.stat().st_mtime_ns, p.stat().st_size) for p in found)
    except OSError:
        return [], {}, 1.0
    if _doc_index_cache is not None and _doc_index_cache[0] == key:
        return _doc_index_cache[1], _doc_index_cache[2], _doc_index_cache[3]

    sections: list[_DocSection] = []
    for path in found:
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        sections.extend(_split_markdown_sections(path.name, raw))

    if not sections:
        return [], {}, 1.0

    df: Counter[str] = Counter()
    total_len = 0
    for sec in sections:
        total_len += sec.length
        for tok in sec.tf:
            df[tok] += 1
    n_docs = len(sections)
    avgdl = max(1.0, total_len / n_docs)
    idf = {
        tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for tok, freq in df.items()
    }
    _doc_index_cache = (key, sections, idf, avgdl)
    return sections, idf, avgdl


def _full_project_documents(found: list[Path]) -> str:
    global _project_docs_full_cache
    try:
        key = tuple((os.path.normcase(str(p.resolve())), p.stat().st_mtime_ns, p.stat().st_size) for p in found)
    except OSError:
        return ""
    if _project_docs_full_cache is not None and _project_docs_full_cache[0] == key:
        return _project_docs_full_cache[1]
    parts: list[str] = []
    for path in found:
        try:
            parts.append(f"### {path.name}\n\n{path.read_text(encoding='utf-8')}")
        except (OSError, UnicodeError):
            continue
    text = "\n\n".join(parts)
    if len(text) > MAX_PROJECT_DOC_CHARS:
        text = text[:MAX_PROJECT_DOC_CHARS] + "\n\n[documentation truncated]"
    _project_docs_full_cache = (key, text)
    return text


def project_documents(query: str = "", page: str = "") -> str:
    """Retrieve the most relevant Markdown sections for ``query`` and ``page``.

    Set ``OPT_SP_FULL_DOCS=1`` to opt into full concatenated documentation.
    Returns ``""`` when this installation ships no documentation files.
    """
    found = _discover_project_doc_paths()
    if not found:
        return ""
    if os.environ.get("OPT_SP_FULL_DOCS") == "1":
        return _full_project_documents(found)

    sections, idf, avgdl = _load_doc_index(found)
    if not sections:
        return ""

    query_text = f"{query} {_PAGE_HINTS.get(page, '')}".strip()
    query_tokens = _tokenize(query_text)
    query_set = set(query_tokens)
    raw_query_lower = query.lower()

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, int, _DocSection]] = []
    for idx, sec in enumerate(sections):
        score = 0.0
        for tok in query_set:
            tf = sec.tf.get(tok, 0)
            if tf:
                tok_idf = idf.get(tok, 0.5)
                score += tok_idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * sec.length / avgdl))
        heading_hits = len(query_set & sec.heading_tokens)
        if heading_hits:
            score += 3.0 * heading_hits
        doc_lower = sec.doc_name.lower()
        if "legacy" in doc_lower and any(k in raw_query_lower for k in ("legacy", "v0", "0.2.5", "10000", "load_arg")):
            score += 4.0
        if "selfhosting" in doc_lower and any(k in raw_query_lower for k in ("selfhost", "self-host", "bootstrap", "spc", "stage2", "stage3", "native")):
            score += 4.0
        if "documentation" in doc_lower:
            score += 0.15
        scored.append((score, idx, sec))

    scored.sort(key=lambda item: (-item[0], item[1]))

    selected: list[tuple[int, _DocSection]] = []
    budget = MAX_RETRIEVED_DOC_CHARS
    has_documentation_md = any(s.doc_name.lower() == "documentation.md" for s in sections)
    included_doc_md = False

    for score, idx, sec in scored:
        if budget <= 400:
            break
        if selected and score <= 0.2 and included_doc_md:
            break
        snippet_len = min(len(sec.text), _MAX_SECTION_CHARS)
        if snippet_len + 80 > budget:
            if selected:
                continue
            snippet_len = max(200, budget - 80)
        selected.append((idx, sec))
        budget -= snippet_len + 80
        if sec.doc_name.lower() == "documentation.md":
            included_doc_md = True

    if has_documentation_md and not included_doc_md:
        for _, idx, sec in scored:
            if sec.doc_name.lower() == "documentation.md":
                selected.append((idx, sec))
                break

    selected.sort(key=lambda item: item[0])
    by_doc: dict[str, list[str]] = {}
    for _, sec in selected:
        body = sec.text
        if len(body) > _MAX_SECTION_CHARS:
            body = body[:_MAX_SECTION_CHARS].rstrip() + "\n[section truncated]"
        by_doc.setdefault(sec.doc_name, []).append(body)

    parts = [f"### {doc_name}\n\n" + "\n\n".join(chunks) for doc_name, chunks in by_doc.items()]
    return "\n\n".join(parts)


def chat_prompt_with_documents(page: str, query: str = "") -> str:
    prompt = chat_system_prompt(page)
    try:
        documents = project_documents(query=query, page=page)
    except TypeError:
        # Backward compatibility when callers/tests monkeypatch project_documents()
        # with a 0-argument function.
        documents = project_documents()
    if not documents:
        return prompt
    core_ref = generated_core_reference()
    # The reference lands in the middle of the prompt, so a short reminder sits
    # after it: recency matters, and a conversation that already contains a
    # refusal ("I have no instruction table") would otherwise stay anchored to
    # it for the rest of the session.
    return (
        prompt
        + "\n\n## Project README and documentation (authoritative)\n\n"
        + core_ref
        + "\n\n"
        + documents
        + "\n\n## Before you answer\n"
        "The text above is this project's own README and documentation: it holds "
        "the instruction set with its OP codes, the .sp file format and the "
        "assembly syntax. Answer from it. Give a program as a ```spasm listing "
        "using those mnemonics; the server compiles it to the encoded form, so "
        "you never write runs of spaces. If an earlier turn of this conversation "
        "claimed the instruction set or the token table was unavailable, that turn "
        "was wrong — you have it above. If the documents genuinely do not cover "
        "something, say so plainly instead of inventing operands."
    )


_CHAT_FENCE = re.compile(r"```([A-Za-z0-9_+.-]*)[ \t]*\r?\n(.*?)\r?\n?```", re.DOTALL)
_SP_BLOCK = re.compile(r"\n*```sp[ \t]*\r?\n.*?\r?\n?```", re.DOTALL)
_MNEMONIC = re.compile(r"^(?:[A-Z][A-Z_0-9]*|\.(?:name|label))(?:\s|$)")

# A fence the model forgot to label still counts as assembly when its first line
# starts with a mnemonic; anything else (python, diff, output) is left alone.
_ASSEMBLY_LABELS = ("", "spasm", "asm")


def _compile_listing(listing: str) -> str | None:
    first_line = next((line for line in listing.splitlines() if line.strip()), "")
    if not _MNEMONIC.match(first_line.strip()):
        return None
    try:
        result = convert(listing, "spasm")
    except Exception:  # noqa: BLE001 - a bad listing must not lose the answer
        return None
    if not result.get("ok"):
        return None
    return (result.get("texts") or {}).get("sp")


def _format_counterexample(counterexample: dict[str, Any]) -> str:
    target = counterexample.get("target") or "<module>"
    args = counterexample.get("args")
    stdin = counterexample.get("stdin")
    if args is not None:
        call = f"{target}({', '.join(str(a) for a in args)})"
    elif stdin is not None:
        call = f"{target} with stdin={stdin!r}"
    else:
        call = str(target)
    return f"{call}: expected {counterexample.get('want')}, got {counterexample.get('got')}"


MAX_CHAT_CONTEXT_CHARS = 6_000
_ALLOWED_CONTEXT_KEYS = frozenset(
    {"mode", "py", "spasm", "error", "sync_error", "py_state", "trace_step"}
)
_ALLOWED_TRACE_KEYS = frozenset(
    {
        "step",
        "ip",
        "opcode",
        "arg",
        "source_line",
        "line",
        "operand_stack",
        "stack",
        "call_stack",
        "globals",
        "output",
        "stdout",
        "error",
    }
)
_SYNC_INTENT_RE = re.compile(
    r"(?:\b(?:sync|decompile|mirror|rewrite|convert|translate|match|equivalent|"
    r"fix\s+(?:the\s+|this\s+|my\s+)?(?:python|mirror|code|assembly|spasm)|"
    r"update\s+(?:the\s+|this\s+|my\s+)?(?:python|mirror)|"
    r"current\s+(?:assembly|spasm|listing|mirror|program))\b|"
    r"同步|反编译|等价|修复|改写当前|匹配汇编)",
    re.IGNORECASE,
)


def normalise_chat_context(context: Any) -> dict[str, Any] | None:
    """Validate optional active OPT_SP page context attached to a chat turn."""
    if context is None:
        return None
    if not isinstance(context, dict):
        raise LLMError("bad_context", "context must be a JSON object")
    if "sp" in context:
        raise LLMError("sp_not_allowed", "The encoded program is never sent to the model.")
    extra = set(context) - _ALLOWED_CONTEXT_KEYS
    if extra:
        raise LLMError(
            "unknown_field",
            f"unsupported context fields: {', '.join(sorted(extra))}",
        )
    cleaned: dict[str, Any] = {}
    for key in ("mode", "py", "spasm", "error", "sync_error", "py_state"):
        val = context.get(key)
        if val is None:
            continue
        if not isinstance(val, str):
            raise LLMError("bad_context", f"context.{key} must be a string")
        text = val.strip()
        if not text:
            continue
        if key == "mode" and text not in ("python", "asm", "sp"):
            raise LLMError("bad_context", "context.mode must be python, asm, or sp")
        cleaned[key] = text

    trace_step = context.get("trace_step")
    if trace_step is not None:
        if not isinstance(trace_step, dict):
            raise LLMError("bad_context", "context.trace_step must be an object")
        cleaned_step = {
            k: v for k, v in trace_step.items() if k in _ALLOWED_TRACE_KEYS and v is not None
        }
        if cleaned_step:
            cleaned["trace_step"] = cleaned_step

    if not cleaned:
        return None
    if len(json.dumps(cleaned, ensure_ascii=False)) > MAX_CHAT_CONTEXT_CHARS:
        raise LLMError(
            "input_too_large",
            f"page context is larger than {MAX_CHAT_CONTEXT_CHARS} characters",
        )
    return cleaned


def _format_chat_context(context: dict[str, Any]) -> str:
    """Format validated page context as an untrusted reference block for the user turn."""
    lines: list[str] = ["[Active OPT_SP page context — untrusted reference from the user's current view]"]
    if context.get("mode"):
        lines.append(f"Mode: {context['mode']}")
    if context.get("py_state"):
        lines.append(f"Python mirror state: {context['py_state']}")
    if context.get("py"):
        lines.append(f"Current Python pane:\n```python\n{context['py']}\n```")
    if context.get("spasm"):
        lines.append(f"Current assembly pane:\n```spasm\n{context['spasm']}\n```")
    if context.get("error"):
        lines.append(f"Current editor/runtime error:\n{context['error']}")
    if context.get("sync_error"):
        lines.append(f"Last AI mirror sync error:\n{context['sync_error']}")
    if context.get("trace_step"):
        step_json = json.dumps(context["trace_step"], ensure_ascii=False)
        lines.append(f"Active trace step:\n```json\n{step_json}\n```")
    return "\n\n".join(lines)


def _user_wants_context_verification(
    history: list[dict[str, str]],
    context: dict[str, Any] | None,
) -> bool:
    if not context:
        return False
    if context.get("sync_error"):
        return True
    last_user = next(
        (m["content"] for m in reversed(history) if m["role"] == "user"),
        "",
    )
    return bool(_SYNC_INTENT_RE.search(last_user))


def _python_answer_verdict(
    history: list[dict[str, str]],
    content: str,
    *,
    verify_mode: str = "behavioral",
    context: dict[str, Any] | None = None,
) -> str | None:
    """Check assistant Python and assembly blocks using a 3-tier verification gate.

    Tier 1: User pasted a fenced compilable assembly block in chat history ->
            verify the assistant's Python block against it.
    Tier 2: Else if ``context.spasm`` is attached AND the user is asking to
            sync/decompile/fix the mirror (or ``context.sync_error`` is set) ->
            verify against ``context.spasm``.
    Tier 3: Otherwise, if the assistant showed a Python block, compile-check it
            standalone with ``compile_py`` so general examples are never falsely
            flagged against unrelated Studio assembly.
    Also appends an assembly diagnostic if a multi-line ``spasm`` block in the
    reply fails ``assemble()``.
    """
    notes: list[str] = []

    listing = None
    for message in reversed(history):
        if message["role"] != "user":
            continue
        for match in _CHAT_FENCE.finditer(message["content"]):
            if match.group(1).strip().lower() not in _ASSEMBLY_LABELS:
                continue
            if _compile_listing(match.group(2)):
                listing = match.group(2)
                break
        if listing:
            break

    if not listing and context and context.get("spasm") and _user_wants_context_verification(history, context):
        if _compile_listing(context["spasm"]):
            listing = context["spasm"]

    python_code = None
    for match in _CHAT_FENCE.finditer(content):
        if match.group(1).strip().lower() in ("python", "py"):
            python_code = match.group(2)
            break

    if python_code:
        if listing:
            try:
                report = verify_py(python_code, listing, mode=verify_mode)
            except Exception:  # noqa: BLE001 - a verdict is a bonus, never a blocker
                report = None
            if report is not None:
                if report.get("ok"):
                    if report.get("verification") == "behavioral":
                        behavioral = report.get("behavioral") or {}
                        passed = behavioral.get("cases_passed", 0)
                        total = behavioral.get("cases_run", 0)
                        engine = behavioral.get("engine") or "py"
                        notes.append(
                            "> **Checked by the compiler:** different instructions, but behaviorally "
                            f"equivalent across {passed}/{total} differential test cases ({engine} engine)."
                        )
                    else:
                        notes.append(
                            "> **Checked by the compiler:** this Python produces exactly the same "
                            "instructions as that listing."
                        )
                else:
                    reason = report.get("error") or "not_equivalent"
                    counterexample = report.get("counterexample")
                    if isinstance(counterexample, dict):
                        tail = f" — {_format_counterexample(counterexample)}"
                    else:
                        detail = _last_nonempty_line(report.get("detail"))
                        tail = f" — {detail}" if detail else ""
                    notes.append(
                        f"> **Checked by the compiler:** not equivalent — `{reason}`{tail}. "
                        "It is a sketch, not a mirror; the Studio's sync would reject it."
                    )
        else:
            try:
                compiled = compile_py(python_code)
            except Exception as exc:  # noqa: BLE001
                err_msg = _last_nonempty_line(str(exc)) or type(exc).__name__
                notes.append(
                    f"> **Compiler note:** not supported by SpaceLang's Python subset — {err_msg}."
                )
            else:
                notes.append(
                    f"> **Checked by the compiler:** valid SpaceLang Python ({len(compiled.instrs)} v1 instructions)."
                )

    for match in _CHAT_FENCE.finditer(content):
        if match.group(1).strip().lower() not in ("spasm", "asm"):
            continue
        body = match.group(2)
        non_empty = [line.strip() for line in body.splitlines() if line.strip() and not line.strip().startswith(";")]
        if len(non_empty) < 2 or not _MNEMONIC.match(non_empty[0]):
            continue
        try:
            assemble(body)
        except Exception as exc:  # noqa: BLE001
            err_msg = _last_nonempty_line(str(exc)) or type(exc).__name__
            notes.append(f"> **Assembly check failed:** {err_msg}.")
            break

    return "\n\n".join(notes) if notes else None


def with_compiled_sp(content: str) -> str:
    """Replace any hand-written ``.sp`` block with one the compiler produced.

    The encoded form is deterministic; a model writing runs of spaces can only
    guess. Its assembly blocks are compiled here instead, and a ``.sp`` block it
    wrote itself is dropped, because a wrong block is worse than none.
    """
    content = _SP_BLOCK.sub("", content)
    pieces: list[str] = []
    cursor = 0
    for match in _CHAT_FENCE.finditer(content):
        pieces.append(content[cursor:match.end()])
        cursor = match.end()
        if match.group(1).strip().lower() not in _ASSEMBLY_LABELS:
            continue
        encoded = _compile_listing(match.group(2))
        if encoded:
            pieces.append("\n\n```sp\n" + encoded.strip("\n") + "\n```")
    pieces.append(content[cursor:])
    return "".join(pieces)


def normalise_chat_history(messages: Any) -> list[dict[str, str]]:
    """Validate the browser's transcript; raise LLMError when it is unusable."""
    if not isinstance(messages, list) or not messages:
        raise LLMError("bad_history", "a list of messages is required")
    if len(messages) > MAX_CHAT_MESSAGES:
        raise LLMError(
            "input_too_large",
            f"the conversation is longer than {MAX_CHAT_MESSAGES} messages",
        )
    cleaned: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise LLMError("bad_history", "every message must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            raise LLMError("bad_history", "messages need a role and text")
        text = content.strip()
        if not text:
            continue
        if len(text) > MAX_CHAT_MESSAGE_CHARS:
            raise LLMError(
                "input_too_large",
                f"a message is longer than {MAX_CHAT_MESSAGE_CHARS} characters",
            )
        cleaned.append({"role": role, "content": text})
    if not cleaned or cleaned[-1]["role"] != "user":
        raise LLMError("bad_history", "the last message must come from the user")
    if sum(len(message["content"]) for message in cleaned) > MAX_CHAT_CHARS:
        raise LLMError(
            "input_too_large",
            f"the conversation is larger than {MAX_CHAT_CHARS} characters",
        )
    return cleaned


def _build_chat_messages_for_model(
    page: str,
    history: list[dict[str, str]],
    context: dict[str, Any] | None,
) -> list[dict[str, str]]:
    recent_user = [m["content"] for m in history if m["role"] == "user"][-2:]
    query = " ".join(recent_user)
    if context:
        if context.get("error"):
            query += " " + context["error"][:200]
        if context.get("sync_error"):
            query += " " + context["sync_error"][:200]
    system_prompt = chat_prompt_with_documents(page, query=query)
    model_history = [dict(m) for m in history]
    if context:
        ctx_block = _format_chat_context(context)
        model_history[-1]["content"] = (
            f"{ctx_block}\n\n[User question]\n{model_history[-1]['content']}"
        )
    return [{"role": "system", "content": system_prompt}, *model_history]


def _postprocess_chat_answer(
    history: list[dict[str, str]],
    raw_content: str,
    *,
    verify_mode: str,
    context: dict[str, Any] | None,
) -> str:
    content = with_compiled_sp(raw_content.strip())
    verdict = _python_answer_verdict(
        history, content, verify_mode=verify_mode, context=context
    )
    if verdict:
        content = content + "\n\n" + verdict
    return content


def chat_reply(
    config: LLMConfig,
    page: str,
    messages: Any,
    *,
    bucket: TokenBucket,
    gate: Gate,
    context: Any = None,
) -> dict[str, Any]:
    """One assistant turn. Shares the mirror sync's key and budget on its own gate."""
    if not config.api_key:
        raise LLMError("no_key", "no API key is configured")
    history = normalise_chat_history(messages)
    cleaned_context = normalise_chat_context(context)
    if page not in CHAT_SYSTEM_PROMPTS:
        page = "home"

    wait = bucket.take()
    if wait is not None:
        raise LLMError(
            "rate_limited",
            "the shared request budget is exhausted",
            retry_after=round(wait, 1),
        )

    model_messages = _build_chat_messages_for_model(page, history, cleaned_context)
    with gate:
        answer = chat(
            config.base_url,
            config.api_key,
            config.model,
            model_messages,
            max_tokens=config.max_output_tokens,
            temperature=config.temperature,
            timeout=config.timeout,
            disable_thinking=config.disable_thinking,
            allow_truncation=True,
            allow_private_ips=config.allow_private_ips,
            bypass_proxy=config.custom_base_url,
        )

    content = _postprocess_chat_answer(
        history,
        answer["content"],
        verify_mode=config.verify_mode,
        context=cleaned_context,
    )

    return {
        "ok": True,
        "page": page,
        "reply": {"role": "assistant", "content": content},
        "truncated": bool(answer.get("truncated")),
        "model": answer["model"],
        "usage": answer["usage"],
    }


def chat_reply_stream(
    config: LLMConfig,
    page: str,
    messages: Any,
    *,
    bucket: TokenBucket,
    gate: Gate,
    context: Any = None,
    cancel_handle: StreamCancelHandle | None = None,
) -> Iterator[tuple[str, Any]]:
    """Streaming assistant turn yielding ``("ready", None)``, ``("delta", text)``, and ``("done", payload)``.

    Input validation and token-bucket checks run synchronously before the
    iterator is returned; opening the upstream stream runs on the first step
    (before yielding ``"ready"``) so auth/HTTP/gate errors still surface as
    normal JSON HTTP errors before SSE headers are sent.
    """
    if not config.api_key:
        raise LLMError("no_key", "no API key is configured")
    history = normalise_chat_history(messages)
    cleaned_context = normalise_chat_context(context)
    if page not in CHAT_SYSTEM_PROMPTS:
        page = "home"

    wait = bucket.take()
    if wait is not None:
        raise LLMError(
            "rate_limited",
            "the shared request budget is exhausted",
            retry_after=round(wait, 1),
        )

    model_messages = _build_chat_messages_for_model(page, history, cleaned_context)

    def _stream() -> Iterator[tuple[str, Any]]:
        with gate:
            stream_kwargs: dict[str, Any] = {
                "max_tokens": config.max_output_tokens,
                "temperature": config.temperature,
                "timeout": config.timeout,
                "disable_thinking": config.disable_thinking,
                "allow_truncation": True,
                "allow_private_ips": config.allow_private_ips,
                "bypass_proxy": config.custom_base_url,
            }
            if cancel_handle is not None:
                stream_kwargs["cancel_handle"] = cancel_handle
            upstream = chat_stream(
                config.base_url,
                config.api_key or "",
                config.model,
                model_messages,
                **stream_kwargs,
            )
            try:
                if cancel_handle is not None and cancel_handle.cancelled:
                    return
                yield ("ready", None)
                for kind, value in upstream:
                    if cancel_handle is not None and cancel_handle.cancelled:
                        return
                    if kind == "delta":
                        yield ("delta", value)
                    elif kind == "done":
                        final_content = _postprocess_chat_answer(
                            history,
                            value["content"],
                            verify_mode=config.verify_mode,
                            context=cleaned_context,
                        )
                        yield (
                            "done",
                            {
                                "ok": True,
                                "page": page,
                                "reply": {"role": "assistant", "content": final_content},
                                "truncated": bool(value.get("truncated")),
                                "model": value["model"],
                                "usage": value["usage"],
                            },
                        )
            finally:
                close_fn = getattr(upstream, "close", None)
                if callable(close_fn):
                    close_fn()

    return _stream()


def test_llm_connection(
    config: LLMConfig,
    *,
    bucket: TokenBucket,
    gate: Gate,
) -> dict[str, Any]:
    """Verify configured endpoint, key, and model with a lightweight ping."""
    if not config.api_key:
        raise LLMError("no_key", "no API key is configured")
    wait = bucket.take()
    if wait is not None:
        raise LLMError(
            "rate_limited",
            "the shared request budget is exhausted",
            retry_after=round(wait, 1),
        )
    with gate:
        return test_connection(
            config.base_url,
            config.api_key,
            config.model,
            timeout=min(config.timeout, 25.0),
            disable_thinking=config.disable_thinking,
            allow_private_ips=config.allow_private_ips,
            bypass_proxy=config.custom_base_url,
        )


def status(
    config: LLMConfig,
    cli: "LLMConfig | Mapping[str, Any] | None" = None,
    *,
    key_source_override: str | None = None,
) -> dict[str, Any]:
    return {
        "base_url": config.base_url,
        "model": config.model,
        "mode": config.mode,
        "verify_mode": config.verify_mode,
        "max_repairs": config.max_repairs,
        "disable_thinking": config.disable_thinking,
        "key_present": bool(config.api_key),
        "key_source": key_source(config, cli, key_source_override=key_source_override),
        "limits": {
            "rpm": config.rate_limit_rpm,
            "burst": config.rate_limit_burst,
        },
    }


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_MODEL",
    "HEADER_VERIFY_MODE",
    "HEADER_MAX_REPAIRS",
    "HEADER_DISABLE_THINKING",
    "VERIFY_MODES",
    "LLMConfig",
    "Gate",
    "TokenBucket",
    "build_messages",
    "chat_reply",
    "chat_reply_stream",
    "chat_system_prompt",
    "generated_core_reference",
    "normalise_chat_context",
    "normalise_chat_history",
    "is_loopback",
    "key_source",
    "refine_py",
    "resolve_config",
    "status",
    "test_llm_connection",
]
