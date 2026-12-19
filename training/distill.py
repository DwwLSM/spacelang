"""Optional provider-agnostic OpenAI-compatible distillation & explanation enricher.

Not required for Run 01 (which is 100% zero-API). For Run 02+, enriches natural-language
chat/explanation prompts using any OpenAI-compatible endpoint (`OPENAI_BASE_URL`,
`OPENAI_MODEL`, `OPENAI_API_KEY`, falling back to `LITELLM_*` env vars), with
token-bucket `--rpm` throttling, resumable JSONL output, and mandatory C++20 verification.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacelang.opt_sp.llm_proxy import chat_system_prompt  # noqa: E402
from training.common import (  # noqa: E402
    append_jsonl,
    canonical_ast_hash,
    extract_code_block,
    has_think_leak,
    iter_jsonl,
)
from training.verifier import verify_python_program  # noqa: E402


class _RPMThrottle:
    def __init__(self, rpm: int) -> None:
        self.interval = 60.0 / max(1, rpm)
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next_allowed:
                sleep_s = self._next_allowed - now
                self._next_allowed += self.interval
            else:
                sleep_s = 0.0
                self._next_allowed = now + self.interval
        if sleep_s > 0:
            time.sleep(sleep_s)


def _call_openai_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: float,
) -> str:
    parsed = urlsplit(base_url.rstrip("/") + "/chat/completions")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    payload = {
        "model": model,
        "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_exc: Exception | None = None
    for attempt in range(4):
        conn: http.client.HTTPConnection | None = None
        try:
            conn = (
                http.client.HTTPSConnection(host, port, timeout=timeout)
                if parsed.scheme == "https"
                else http.client.HTTPConnection(host, port, timeout=timeout)
            )
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status == 429 or resp.status >= 500:
                raise RuntimeError(f"HTTP {resp.status}: {raw[:200]}")
            if resp.status != 200:
                raise ValueError(f"HTTP {resp.status}: {raw[:300]}")
            data = json.loads(raw)
            choices = data.get("choices") or []
            if not choices:
                return ""
            return str((choices[0].get("message") or {}).get("content") or "")
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < 3:
                time.sleep(min(20.0, 1.5 * (2**attempt)))
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
    raise RuntimeError(f"distill upstream failed after retries: {last_exc}")


def _build_distill_prompt(seed: Mapping[str, Any]) -> list[dict[str, str]]:
    py_src = str(seed.get("python") or "").strip()
    spasm_src = str(seed.get("spasm") or "").strip()
    return [
        {"role": "system", "content": chat_system_prompt("studio")},
        {
            "role": "user",
            "content": (
                "Explain concisely how this SpaceLang `.spasm` assembly executes and provide "
                "the verified SpaceLang-compatible Python equivalent in a ```python block "
                "(do not output raw `.sp` whitespace).\n\n"
                f"```spasm\n{spasm_src[:3000]}\n```"
                + (f"\n\nReference Python hint:\n```python\n{py_src[:1500]}\n```" if py_src else "")
            ),
        },
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Optional OpenAI-compatible SpaceLang distillation script")
    parser.add_argument("--input", type=Path, default=Path("training/data/collected_python.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("training/data/distilled_chat.jsonl"))
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL")
        or os.environ.get("LITELLM_BASE_URL")
        or "https://api.openai.com/v1",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL") or os.environ.get("LITELLM_MODEL") or "gpt-4o-mini",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY") or os.environ.get("LITELLM_API_KEY") or "",
    )
    parser.add_argument("--rpm", type=int, default=20, help="Requests-per-minute throttle")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate prompts & verifier without making HTTP calls")
    args = parser.parse_args(argv)

    if args.dry_run:
        sample = {
            "id": "dry_distill_1",
            "python": "def double(x):\n    return x * 2\nprint(double(21))\n",
            "spasm": "PUSH_INT 21\nPUSH_INT 2\nOP 3\nCALL_BUILTIN 0 1\nSTACK 3\nHALT\n",
        }
        msgs = _build_distill_prompt(sample)
        v = verify_python_program(sample["python"], include_spasm=False)
        assert v.ok, v
        print(
            json.dumps(
                {
                    "dry_run": "ok",
                    "base_url": args.base_url,
                    "model": args.model,
                    "rpm": args.rpm,
                    "prompt_chars": sum(len(m["content"]) for m in msgs),
                    "verifier_engine": v.engine,
                },
                indent=2,
            )
        )
        return 0

    if not args.api_key:
        print("Error: set OPENAI_API_KEY (or LITELLM_API_KEY) or pass --api-key.", file=sys.stderr)
        return 2
    if not args.input.is_file():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 2

    seen_ids: set[str] = set()
    if args.resume and args.out.is_file():
        for rec in iter_jsonl(args.out):
            if rec.get("id"):
                seen_ids.add(str(rec["id"]))
    elif not args.resume and args.out.exists():
        args.out.unlink()

    seeds: list[dict[str, Any]] = []
    for row in iter_jsonl(args.input):
        sid = str(row.get("id") or "")
        if not sid or sid in seen_ids:
            continue
        seeds.append(row)
        if args.limit > 0 and len(seeds) >= args.limit:
            break

    throttle = _RPMThrottle(args.rpm)
    write_lock = threading.Lock()
    stats = {"attempted": 0, "accepted": 0, "rejected": 0, "errors": 0}

    def _process_one(row: dict[str, Any]) -> None:
        throttle.acquire()
        msgs = _build_distill_prompt(row)
        try:
            reply = _call_openai_chat(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                messages=msgs,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
            ).strip()
        except Exception:  # noqa: BLE001
            with write_lock:
                stats["attempted"] += 1
                stats["errors"] += 1
            return

        ok = bool(reply) and not has_think_leak(reply) and "```sp\n" not in reply
        if ok:
            code = extract_code_block(reply, prefer_langs=("python", "py", ""))
            ver = verify_python_program(code, include_spasm=False)
            ok = ver.ok

        with write_lock:
            stats["attempted"] += 1
            if not ok:
                stats["rejected"] += 1
                return
            # Strip the internal reference hint from the final training user turn.
            user_clean = msgs[1]["content"].split("\n\nReference Python hint:", 1)[0]
            rec = {
                "id": f"dist_{row['id']}",
                "bucket": "spacelang_codegen",
                "task_type": "distilled_chat",
                "source": f"distill:{args.model}",
                "messages": [
                    msgs[0],
                    {"role": "user", "content": user_clean},
                    {"role": "assistant", "content": reply},
                ],
                "ast_hash": canonical_ast_hash(extract_code_block(reply)),
            }
            append_jsonl(args.out, [rec])
            stats["accepted"] += 1

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        list(pool.map(_process_one, seeds))

    print(json.dumps({"out": str(args.out), **stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
