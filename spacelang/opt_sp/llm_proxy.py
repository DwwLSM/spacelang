"""Configuration, prompting and rate limiting for the AI mirror sync.

The model's only job is to rewrite the readable Python mirror so that it
compiles to the same program as the current assembly. Everything the model
returns is verified locally before it is shown as an answer; a mismatch is an
error, never a success.
"""

from __future__ import annotations

import difflib
import ipaddress
import os
import re
import threading
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from ..ir import (
    ArgKind,
    BINOP_SPECS,
    BuiltinID,
    ModuleID,
    OP,
    OPCODE_SPECS,
)
from ..llm_client import LLMError, chat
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

    def merged(self, overrides: "LLMConfig | Mapping[str, Any] | None") -> "LLMConfig":
        """Return a copy with every non-None override applied."""
        if overrides is None:
            return self
        if isinstance(overrides, LLMConfig):
            values = {field.name: getattr(overrides, field.name) for field in fields(self)}
            # A dataclass always carries values, so treat its defaults as "unset"
            # only for the fields the caller cannot distinguish anyway.
            changes = {
                name: value
                for name, value in values.items()
                if value is not None and value != getattr(LLMConfig(), name)
            }
            return replace(self, **changes) if changes else self
        changes = {
            field.name: overrides[field.name]
            for field in fields(self)
            if field.name in overrides and overrides[field.name] is not None
        }
        return replace(self, **changes) if changes else self

    def normalised(self) -> "LLMConfig":
        mode = self.mode if self.mode in MODES else "manual"
        verify_mode = self.verify_mode if self.verify_mode in VERIFY_MODES else "behavioral"
        base_url = (self.base_url or "").strip()
        if base_url and not base_url.split("://", 1)[0] in ("http", "https"):
            raise LLMError("bad_config", "base URL must be http:// or https://")
        return replace(
            self,
            mode=mode,
            verify_mode=verify_mode,
            base_url=base_url.rstrip("/"),
            model=(self.model or DEFAULT_MODEL).strip(),
            api_key=(self.api_key or None),
            max_output_tokens=max(256, int(self.max_output_tokens)),
            rate_limit_rpm=max(1, int(self.rate_limit_rpm)),
            rate_limit_burst=max(1, int(self.rate_limit_burst)),
            disable_thinking=bool(self.disable_thinking),
            max_repairs=_parse_int_clamped(self.max_repairs, 1, 0, MAX_REPAIRS_LIMIT),
        )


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


def resolve_config(
    cli: "LLMConfig | Mapping[str, Any] | None" = None,
    headers: Mapping[str, str] | None = None,
) -> LLMConfig:
    """defaults < environment/.env < CLI < per-request headers."""
    dotenv = _read_dotenv()
    config = LLMConfig(
        base_url=_env("LITELLM_BASE_URL", dotenv, DEFAULT_BASE_URL) or DEFAULT_BASE_URL,
        model=_env("LITELLM_MODEL", dotenv, DEFAULT_MODEL) or DEFAULT_MODEL,
        api_key=_env("LITELLM_API_KEY", dotenv),
        mode=_env("LITELLM_MODE", dotenv, "manual") or "manual",
        verify_mode=_env("LITELLM_VERIFY_MODE", dotenv, "behavioral") or "behavioral",
        disable_thinking=_parse_bool(_env("LITELLM_DISABLE_THINKING", dotenv), True),
        max_repairs=_parse_int_clamped(
            _env("LITELLM_MAX_REPAIRS", dotenv), 1, 0, MAX_REPAIRS_LIMIT
        ),
    ).normalised()
    config = config.merged(cli).normalised()
    if headers:
        server_origin = _origin(config.base_url)
        header_base_url = headers.get(HEADER_BASE_URL)
        header_key = headers.get(HEADER_KEY)
        overrides: dict[str, Any] = {
            "base_url": header_base_url,
            "model": headers.get(HEADER_MODEL),
            "api_key": header_key,
            "mode": headers.get(HEADER_MODE),
            "verify_mode": headers.get(HEADER_VERIFY_MODE),
        }
        if headers.get(HEADER_MAX_REPAIRS) is not None:
            overrides["max_repairs"] = _parse_int_clamped(
                headers.get(HEADER_MAX_REPAIRS), config.max_repairs, 0, MAX_REPAIRS_LIMIT
            )
        if headers.get(HEADER_DISABLE_THINKING) is not None:
            overrides["disable_thinking"] = _parse_bool(
                headers.get(HEADER_DISABLE_THINKING), config.disable_thinking
            )
        config = config.merged(overrides).normalised()
        # Never forward the server's configured API key to a caller-supplied
        # origin when the request did not also provide its own X-LLM-Key.
        if (
            header_base_url
            and header_base_url.strip()
            and not (header_key and header_key.strip())
            and _origin(config.base_url) != server_origin
        ):
            config = replace(config, api_key=None)
    return config


def key_source(config: LLMConfig, cli: "LLMConfig | Mapping[str, Any] | None" = None) -> str:
    """Where the effective key came from; used by the status endpoint only."""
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


SYSTEM_PROMPT = (
    "You update a Python file to match a changed SpaceLang program. You are given "
    "the current Python and a unified diff of the compiler's assembly output. Apply "
    "the change, keep everything else exactly as it is, and reply with Python only: "
    "no prose, no Markdown fences."
)

SYSTEM_PROMPT_FULL = (
    "You are the Python mirror maintainer for SpaceLang. The assembly listing is the "
    "authoritative form of the program and the Python file is a readable mirror of it. "
    "Rewrite the mirror so that compiling it produces exactly the same program, keeping "
    "existing names and structure. Reply with Python only: no prose, no Markdown fences."
)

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


def build_messages(py_src: str, spasm_src: str) -> list[dict[str, str]]:
    if len(py_src) + len(spasm_src) > MAX_INPUT_CHARS:
        raise LLMError(
            "input_too_large",
            f"the program is larger than {MAX_INPUT_CHARS} characters",
        )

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

    user = (
        "## Current Python mirror\n"
        "```python\n"
        f"{py_src}\n"
        "```\n\n"
        f"{legend}"
        "## Current program (assembly)\n"
        f"{spasm_src}\n\n"
        "## Task\n"
        "Produce a Python mirror that compiles to exactly this program.\n"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT_FULL},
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
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


def refine_py(
    config: LLMConfig,
    py_src: str,
    spasm_src: str,
    *,
    bucket: TokenBucket,
    gate: Gate,
    verify_mode: str | None = None,
) -> dict[str, Any]:
    """Ask the model for a new mirror and verify it before returning anything."""
    if not config.api_key:
        raise LLMError("no_key", "no API key is configured")
    effective_mode = verify_mode if verify_mode in VERIFY_MODES else config.verify_mode
    messages = build_messages(py_src, spasm_src)

    wait = bucket.take()
    if wait is not None:
        raise LLMError(
            "rate_limited",
            "the shared request budget is exhausted",
            retry_after=round(wait, 1),
        )

    with gate:
        answer = chat(
            config.base_url,
            config.api_key,
            config.model,
            messages,
            max_tokens=config.max_output_tokens,
            temperature=config.temperature,
            timeout=config.timeout,
            disable_thinking=config.disable_thinking,
        )

    content = _unwrap_fences(answer["content"])
    report = verify_py(content, spasm_src, mode=effective_mode)
    if not report["ok"]:
        # Report the real reason: an answer that does not compile is a different
        # failure from one that compiles to another program.
        code = report.get("error") or "not_equivalent"
        detail_lines = [
            line for line in (report.get("detail") or "").strip().splitlines() if line.strip()
        ]
        previous = _previous_assembly(py_src)
        diff = assembly_diff(previous, spasm_src) if previous else None
        raise LLMError(
            code,
            detail_lines[-1] if detail_lines else "the rewritten mirror was rejected",
            details={
                "want_len": report.get("want_len"),
                "got_len": report.get("got_len"),
                "first": report.get("first"),
                "verify_mode": effective_mode,
                "behavioral": report.get("behavioral"),
                "counterexample": report.get("counterexample"),
                "large_change": bool(diff and _diff_is_large(diff, spasm_src)),
            },
        )

    return {
        "ok": True,
        "py": content,
        "verified": True,
        "verification": report.get("verification") or "exact",
        "verify_mode": effective_mode,
        "behavioral": report.get("behavioral"),
        "model": answer["model"],
        "usage": answer["usage"],
    }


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
        "PUSH_STR, OP <code> (1..22: arithmetic, comparisons, in/is, and bitwise "
        "18=<<, 19=>>, 20=&, 21=|, 22=^), UNARY_INVERT (~x), CALL_USER, CALL_BUILTIN, "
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
# at the token table. Both are in the project's own Markdown, so the conversation
# carries it. Read once per file change, capped so a huge document cannot grow
# every request without bound.
PROJECT_DOCUMENTS = ("README.md", "readme.md", "documentation.md")
MAX_PROJECT_DOC_CHARS = 80_000
_project_docs_cache: tuple[tuple[tuple[str, int, int], ...], str] | None = None


def project_documents() -> str:
    """README and documentation, or "" when this installation has neither."""
    global _project_docs_cache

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
    if not found:
        return ""
    try:
        key = tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in found)
    except OSError:
        return ""
    if _project_docs_cache is not None and _project_docs_cache[0] == key:
        return _project_docs_cache[1]

    parts: list[str] = []
    for path in found:
        try:
            parts.append(f"### {path.name}\n\n{path.read_text(encoding='utf-8')}")
        except (OSError, UnicodeError):
            continue
    text = "\n\n".join(parts)
    if len(text) > MAX_PROJECT_DOC_CHARS:
        text = text[:MAX_PROJECT_DOC_CHARS] + "\n\n[documentation truncated]"
    _project_docs_cache = (key, text)
    return text


def chat_prompt_with_documents(page: str) -> str:
    prompt = chat_system_prompt(page)
    documents = project_documents()
    if not documents:
        return prompt
    # The reference lands in the middle of the prompt, so a short reminder sits
    # after it: recency matters, and a conversation that already contains a
    # refusal ("I have no instruction table") would otherwise stay anchored to
    # it for the rest of the session.
    return (
        prompt
        + "\n\n## Project README and documentation (authoritative)\n\n"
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


def _python_answer_verdict(
    history: list[dict[str, str]],
    content: str,
    *,
    verify_mode: str = "behavioral",
) -> str | None:
    """Check a spasm-to-Python answer with the same gate the Studio uses.

    The chat can suggest a mirror but cannot compile it, and the one I sampled
    for `1 + 1` was not equivalent: `result = 2 + 3` also stores the value. When
    the user pasted assembly and the answer offers Python, the server compiles
    both and says whether instructions match exactly, match behaviorally, or
    diverge with a concrete counterexample.
    """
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
    if not listing:
        return None

    python_code = None
    for match in _CHAT_FENCE.finditer(content):
        if match.group(1).strip().lower() in ("python", "py"):
            python_code = match.group(2)
            break
    if not python_code:
        return None

    try:
        report = verify_py(python_code, listing, mode=verify_mode)
    except Exception:  # noqa: BLE001 - a verdict is a bonus, never a blocker
        return None
    if report.get("ok"):
        if report.get("verification") == "behavioral":
            behavioral = report.get("behavioral") or {}
            passed = behavioral.get("cases_passed", 0)
            total = behavioral.get("cases_run", 0)
            engine = behavioral.get("engine") or "py"
            return (
                "> **Checked by the compiler:** different instructions, but behaviorally "
                f"equivalent across {passed}/{total} differential test cases ({engine} engine)."
            )
        return (
            "> **Checked by the compiler:** this Python produces exactly the same "
            "instructions as that listing."
        )
    reason = report.get("error") or "not_equivalent"
    counterexample = report.get("counterexample")
    if isinstance(counterexample, dict):
        tail = f" — {_format_counterexample(counterexample)}"
    else:
        detail = [line for line in (report.get("detail") or "").splitlines() if line.strip()]
        tail = f" — {detail[-1].strip()}" if detail else ""
    return (
        f"> **Checked by the compiler:** not equivalent — `{reason}`{tail}. "
        "It is a sketch, not a mirror; the Studio's sync would reject it."
    )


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


def chat_reply(
    config: LLMConfig,
    page: str,
    messages: Any,
    *,
    bucket: TokenBucket,
    gate: Gate,
) -> dict[str, Any]:
    """One assistant turn. Shares the mirror sync's key, budget and gate."""
    if not config.api_key:
        raise LLMError("no_key", "no API key is configured")
    history = normalise_chat_history(messages)
    if page not in CHAT_SYSTEM_PROMPTS:
        page = "home"

    wait = bucket.take()
    if wait is not None:
        raise LLMError(
            "rate_limited",
            "the shared request budget is exhausted",
            retry_after=round(wait, 1),
        )

    with gate:
        answer = chat(
            config.base_url,
            config.api_key,
            config.model,
            [{"role": "system", "content": chat_prompt_with_documents(page)}, *history],
            max_tokens=config.max_output_tokens,
            temperature=config.temperature,
            timeout=config.timeout,
            disable_thinking=config.disable_thinking,
            allow_truncation=True,
        )

    content = with_compiled_sp(answer["content"].strip())
    verdict = _python_answer_verdict(history, content, verify_mode=config.verify_mode)
    if verdict:
        content = content + "\n\n" + verdict

    return {
        "ok": True,
        "page": page,
        "reply": {"role": "assistant", "content": content},
        "truncated": bool(answer.get("truncated")),
        "model": answer["model"],
        "usage": answer["usage"],
    }


def status(config: LLMConfig, cli: "LLMConfig | Mapping[str, Any] | None" = None) -> dict[str, Any]:
    return {
        "base_url": config.base_url,
        "model": config.model,
        "mode": config.mode,
        "verify_mode": config.verify_mode,
        "max_repairs": config.max_repairs,
        "disable_thinking": config.disable_thinking,
        "key_present": bool(config.api_key),
        "key_source": key_source(config, cli),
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
    "chat_system_prompt",
    "normalise_chat_history",
    "is_loopback",
    "key_source",
    "refine_py",
    "resolve_config",
    "status",
]
