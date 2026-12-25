"""Two-stage TFX-style Model Blessing Gate for SpaceLang Qwen3.5-4B.

Evaluates a model (BF16 LoRA via Unsloth/HF, quantized GGUF via llama-server OpenAI API,
or deterministic mock on CPU) on the held-out `training/eval_golden.jsonl` benchmark
across 5 explicit slices:
  1. mirror_sync           (Studio unified-diff sync + from-scratch .spasm -> Python)
  2. spacelang_codegen     (SpaceLang-subset Python + direct .spasm authoring)
  3. error_repair          (pyfront compiler-error + behavioral counterexample repair)
  4. general_python_canary (standard CPython anti-forgetting canary)
  5. spacelang_qa_canary   (natural-language SpaceLang Q&A & Studio-context trap canary)

Exit codes:
  0 = BLESSED (or BASELINE captured)
  2 = REJECTED (failed improvement threshold, slice guard, canary guard, or think leak)
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    GOLDEN_EVAL_PATH,
    format_messages_qwen35,
    load_jsonl,
    unwrap_text_tokenizer,
    write_json_atomic,
)
from training.verifier import active_vm_engine, verify_batch  # noqa: E402

SPACELANG_SLICE_WEIGHTS: dict[str, float] = {
    "mirror_sync": 0.45,
    "spacelang_codegen": 0.30,
    "error_repair": 0.25,
}
CANARY_SLICES: tuple[str, ...] = (
    "general_python_canary",
    "spacelang_qa_canary",
)
ALL_SLICES: tuple[str, ...] = (
    "mirror_sync",
    "spacelang_codegen",
    "error_repair",
    "general_python_canary",
    "spacelang_qa_canary",
)


def _generate_mock(cases: Sequence[dict[str, Any]], mock_mode: str) -> list[str]:
    outputs: list[str] = []
    for idx, case in enumerate(cases):
        ref = str(case.get("reference") or "")
        sl = str(case.get("slice") or "")
        if mock_mode == "perfect":
            outputs.append(ref)
        elif mock_mode == "baseline":
            # Simulates a realistic stock model (~50% SpaceLang, ~90% canaries).
            if sl == "general_python_canary":
                outputs.append(ref if (idx % 10 != 0) else "def broken():\n    return None\n")
            elif sl == "spacelang_qa_canary":
                outputs.append(ref if (idx % 10 != 0) else "r = (3 - 4) / 5\nprint(r)")
            else:
                outputs.append(ref if (idx % 2 == 0) else "invalid syntax (((")
        elif mock_mode == "canary_regress":
            # Improves SpaceLang to 100% but regresses general Python canary to 60% -> REJECTED.
            if sl == "general_python_canary":
                outputs.append(ref if (idx % 5 < 3) else "def broken():\n    return None\n")
            else:
                outputs.append(ref)
        elif mock_mode == "qa_canary_regress":
            # Improves SpaceLang & general Python to 100% but collapses QA canary into pane echo -> REJECTED.
            if sl == "spacelang_qa_canary":
                outputs.append("r = (3 - 4) / 5\nprint(r)")
            else:
                outputs.append(ref)
        elif mock_mode == "think_leak":
            outputs.append(f"<think>reasoning</think>\n{ref}")
        else:
            raise ValueError(f"unsupported mock_mode: {mock_mode!r}")
    return outputs


def _openai_single_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int,
    timeout: float,
) -> str:
    parsed = urlsplit(base_url.rstrip("/") + "/chat/completions")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    payload = {
        "model": model,
        "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
        "temperature": 0.0,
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

    last_err: Exception | None = None
    for attempt in range(3):
        conn: http.client.HTTPConnection | None = None
        try:
            if parsed.scheme == "https":
                conn = http.client.HTTPSConnection(host, port, timeout=timeout)
            else:
                conn = http.client.HTTPConnection(host, port, timeout=timeout)
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            if resp.status >= 500 or resp.status == 429:
                raise RuntimeError(f"HTTP {resp.status}: {raw[:200]}")
            if resp.status != 200:
                raise ValueError(f"HTTP {resp.status}: {raw[:300]}")
            data = json.loads(raw)
            choices = data.get("choices") or []
            if not choices:
                return ""
            msg = choices[0].get("message") or {}
            return str(msg.get("content") or "")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < 2:
                time.sleep(0.5 * (attempt + 1))
        finally:
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
    return f"# EVAL_HTTP_ERROR: {last_err}"


def _generate_openai(
    cases: Sequence[dict[str, Any]],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    timeout: float,
    concurrency: int,
) -> list[str]:
    def _one(case: dict[str, Any]) -> str:
        return _openai_single_chat(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=case["messages"],
            max_tokens=max_tokens,
            timeout=timeout,
        )

    if concurrency <= 1:
        return [_one(c) for c in cases]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(_one, cases))


def _generate_hf_or_unsloth(
    cases: Sequence[dict[str, Any]],
    *,
    backend: str,
    model_path: str,
    adapter_path: str | None,
    max_seq_length: int,
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    import torch  # type: ignore[import-not-found]

    if backend == "unsloth":
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]

        load_target = adapter_path if (adapter_path and Path(adapter_path).exists()) else model_path
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_target,
            max_seq_length=max_seq_length,
            dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            load_in_4bit=False,
        )
        FastLanguageModel.for_inference(model)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16,
            device_map="auto",
        )
        if adapter_path:
            from peft import PeftModel  # type: ignore[import-not-found]

            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()

    tokenizer = unwrap_text_tokenizer(tokenizer)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [
        format_messages_qwen35(
            tokenizer,
            case["messages"],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for case in cases
    ]

    completions: list[str] = []
    device = next(model.parameters()).device
    bs = max(1, batch_size)
    with torch.inference_mode():
        for start in range(0, len(prompts), bs):
            batch_prompts = prompts[start : start + bs]
            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max(256, max_seq_length - max_new_tokens),
            ).to(device)
            input_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for row in gen:
                text = tokenizer.decode(row[input_len:], skip_special_tokens=True)
                completions.append(text.strip())

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return completions


def validate_baseline_capture(
    metrics: Mapping[str, Any],
    *,
    max_think_leak: float = 0.01,
) -> tuple[bool, list[str]]:
    """Verify basic health and slice/canary completeness before recording a baseline."""
    reasons: list[str] = []
    total_cases = int(metrics.get("total_cases") or 0)
    if total_cases <= 0:
        reasons.append("baseline capture evaluated 0 cases")

    think_rate = float(metrics.get("think_leak_rate", 0.0))
    if think_rate > max_think_leak:
        reasons.append(
            f"think_leak_rate {think_rate:.4f} exceeds max_think_leak {max_think_leak:.4f}"
        )

    cand_slices = metrics.get("slices", {})
    missing_sl = [
        sl
        for sl in SPACELANG_SLICE_WEIGHTS
        if sl not in cand_slices or int((cand_slices.get(sl) or {}).get("total") or 0) <= 0
    ]
    if missing_sl:
        reasons.append(
            "required SpaceLang slices missing from baseline capture: "
            + ", ".join(repr(sl) for sl in missing_sl)
        )

    missing_canaries = [
        sl
        for sl in CANARY_SLICES
        if sl not in cand_slices or int((cand_slices.get(sl) or {}).get("total") or 0) <= 0
    ]
    if missing_canaries:
        reasons.append(
            "required canary slices missing from baseline capture: "
            + ", ".join(repr(sl) for sl in missing_canaries)
        )

    overall = float(metrics.get("spacelang_overall", 0.0))
    canary_rates = [
        float((cand_slices.get(sl) or {}).get("pass_rate", 0.0))
        for sl in CANARY_SLICES
        if sl in cand_slices
    ]
    if total_cases > 0 and overall <= 0.0 and (not canary_rates or all(r <= 0.0 for r in canary_rates)):
        reasons.append("degenerate baseline: 0.0% pass rate across SpaceLang overall and all canary slices")

    if reasons:
        return False, reasons
    return True, ["baseline captured"]


def evaluate_blessing(
    metrics: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    *,
    min_gain: float = 0.02,
    max_slice_regression: float = 0.02,
    max_canary_drop: float = 0.03,
    max_think_leak: float = 0.01,
) -> tuple[str, list[str]]:
    """Compute TFX-style BLESSED vs REJECTED verdict with explicit failure reasons."""
    reasons: list[str] = []
    think_rate = float(metrics.get("think_leak_rate", 0.0))
    if think_rate > max_think_leak:
        reasons.append(
            f"think_leak_rate {think_rate:.4f} exceeds max_think_leak {max_think_leak:.4f}"
        )

    cand_slices = metrics.get("slices", {})
    missing_required = [sl for sl in SPACELANG_SLICE_WEIGHTS if sl not in cand_slices]
    if missing_required:
        reasons.append(
            "required slices missing from candidate evaluation: "
            + ", ".join(repr(sl) for sl in missing_required)
        )

    if baseline is None:
        return ("REJECTED", reasons) if reasons else ("BLESSED", ["no prior baseline; candidate meets hygiene checks"])

    base_metrics = baseline.get("metrics", baseline)
    cand_overall = float(metrics.get("spacelang_overall", 0.0))
    base_overall = float(base_metrics.get("spacelang_overall", 0.0))
    gain = cand_overall - base_overall
    if gain < min_gain - 1e-9:
        reasons.append(
            f"spacelang_overall gain {gain:+.4f} ({base_overall:.4f} -> {cand_overall:.4f}) "
            f"is below required min_gain {min_gain:+.4f}"
        )

    base_slices = base_metrics.get("slices", {})
    for sl in SPACELANG_SLICE_WEIGHTS:
        if sl in cand_slices and sl in base_slices:
            c_rate = float(cand_slices[sl]["pass_rate"])
            b_rate = float(base_slices[sl]["pass_rate"])
            if b_rate - c_rate > max_slice_regression + 1e-9:
                reasons.append(
                    f"slice {sl!r} regressed from {b_rate:.4f} to {c_rate:.4f} "
                    f"(drop {b_rate - c_rate:.4f} > {max_slice_regression:.4f})"
                )

    for canary_sl in CANARY_SLICES:
        if canary_sl in base_slices and canary_sl not in cand_slices:
            reasons.append(
                f"canary slice {canary_sl!r} present in baseline is missing from candidate evaluation"
            )
        elif canary_sl in cand_slices and canary_sl in base_slices:
            c_can = float(cand_slices[canary_sl]["pass_rate"])
            b_can = float(base_slices[canary_sl]["pass_rate"])
            if b_can - c_can > max_canary_drop + 1e-9:
                reasons.append(
                    f"{canary_sl} regressed from {b_can:.4f} to {c_can:.4f} "
                    f"(drop {b_can - c_can:.4f} > {max_canary_drop:.4f})"
                )

    if reasons:
        return "REJECTED", reasons
    return "BLESSED", [
        f"spacelang_overall improved {base_overall:.4f} -> {cand_overall:.4f} ({gain:+.4f}) "
        f"with canaries preserved"
    ]


def run_evaluation(
    cases: Sequence[dict[str, Any]],
    completions: Sequence[str],
    *,
    workers: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score completions in parallel via C++20 `verifier.py` and aggregate slice metrics."""
    assert len(cases) == len(completions)
    batch_items = [
        {"op": "reward", "completion": comp, "task": case}
        for case, comp in zip(cases, completions)
    ]
    scored = verify_batch(batch_items, workers=workers)

    slice_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    subslice_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    failure_counts: Counter[str] = Counter()
    think_leaks = 0
    fence_violations = 0
    exact_matches = 0
    mirror_total = 0
    per_case_records: list[dict[str, Any]] = []

    for case, comp, score in zip(cases, completions, scored):
        sl = str(case.get("slice") or "unknown")
        sub = str(case.get("task_type") or sl)
        ok = bool(score.get("ok"))
        slice_stats[sl]["total"] += 1
        subslice_stats[sub]["total"] += 1
        if ok:
            slice_stats[sl]["passed"] += 1
            subslice_stats[sub]["passed"] += 1
        if score.get("think_leak"):
            think_leaks += 1
            failure_counts["think_leak"] += 1
        if score.get("fence_violation"):
            fence_violations += 1
            failure_counts["fence_violation"] += 1

        inner = score.get("result") or {}
        if sl == "mirror_sync":
            mirror_total += 1
            if ok and inner.get("verification") == "exact":
                exact_matches += 1
        if not ok:
            err_code = str(inner.get("error") or score.get("error") or "failed")
            failure_counts[err_code] += 1

        per_case_records.append(
            {
                "id": case.get("id"),
                "slice": sl,
                "task_type": sub,
                "ok": ok,
                "reward": score.get("reward", 0.0),
                "think_leak": bool(score.get("think_leak")),
                "fence_violation": bool(score.get("fence_violation")),
                "error": None if ok else (inner.get("error") or score.get("error")),
                "detail": None if ok else inner.get("detail"),
                "completion_preview": comp[:200],
            }
        )

    slices_out: dict[str, dict[str, Any]] = {}
    for sl in ALL_SLICES:
        st = slice_stats.get(sl)
        if st and st["total"] > 0:
            slices_out[sl] = {
                "passed": st["passed"],
                "total": st["total"],
                "pass_rate": round(st["passed"] / st["total"], 4),
            }

    sub_out = {
        sub: {
            "passed": st["passed"],
            "total": st["total"],
            "pass_rate": round(st["passed"] / st["total"], 4),
        }
        for sub, st in sorted(subslice_stats.items())
        if st["total"] > 0
    }

    weighted_num = 0.0
    missing_slices: list[str] = []
    for sl, w in SPACELANG_SLICE_WEIGHTS.items():
        if sl in slices_out:
            weighted_num += w * slices_out[sl]["pass_rate"]
        else:
            missing_slices.append(sl)
    total_weight = sum(SPACELANG_SLICE_WEIGHTS.values())
    spacelang_overall = round(weighted_num / total_weight, 4) if total_weight > 0 else 0.0
    total_n = max(1, len(cases))

    metrics = {
        "total_cases": len(cases),
        "spacelang_overall": spacelang_overall,
        "missing_slices": missing_slices,
        "mirror_exact_rate": round(exact_matches / max(1, mirror_total), 4) if mirror_total else 0.0,
        "think_leak_rate": round(think_leaks / total_n, 4),
        "fence_violation_rate": round(fence_violations / total_n, 4),
        "slices": slices_out,
        "sub_slices": sub_out,
        "failure_counts": dict(failure_counts.most_common()),
        "verifier_engine": active_vm_engine(),
    }
    return metrics, per_case_records


def _select_stratified(cases: Sequence[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(cases):
        return list(cases)
    by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases:
        by_slice[str(c.get("slice") or "other")].append(c)
    selected: list[dict[str, Any]] = []
    keys = [sl for sl in ALL_SLICES if sl in by_slice] + [
        k for k in by_slice if k not in ALL_SLICES
    ]
    idx = 0
    while len(selected) < limit:
        added = False
        for k in keys:
            bucket = by_slice[k]
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceLang TFX-style Model Blessing Gate")
    parser.add_argument("--golden", type=Path, default=GOLDEN_EVAL_PATH, help="Held-out eval_golden.jsonl path")
    parser.add_argument("--backend", choices=("mock", "openai", "unsloth", "hf"), default="openai")
    parser.add_argument(
        "--mock-mode",
        choices=("perfect", "baseline", "canary_regress", "qa_canary_regress", "think_leak"),
        default="perfect",
        help="Deterministic completion mode when --backend=mock",
    )
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL, help="Model ID or path (or OpenAI model name)")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory for unsloth/hf backend")
    parser.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY") or os.environ.get("LLAMA_API_KEY") or "",
    )
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4, help="Concurrent HTTP requests for --backend=openai")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--workers", type=int, default=None, help="C++20 verifier worker processes")
    parser.add_argument("--limit", type=int, default=0, help="Stratified subset size for fast smoke runs (0 = all)")
    parser.add_argument("--stage", choices=("baseline", "bf16", "gguf_q4_k_m"), default="bf16")
    parser.add_argument("--baseline", type=Path, default=None, help="Path to blessed_baseline.json for gating")
    parser.add_argument("--capture-baseline", action="store_true", help="Record run as baseline (exits 0 if healthy, 2 if rejected)")
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--max-slice-regression", type=float, default=0.02)
    parser.add_argument("--max-canary-drop", type=float, default=0.03)
    parser.add_argument("--max-think-leak", type=float, default=0.01)
    parser.add_argument("--out", type=Path, default=None, help="Output eval_report.json path")
    parser.add_argument("--update-baseline", action="store_true", help="Overwrite --baseline if BLESSED")
    args = parser.parse_args(argv)

    if args.limit > 0 and (args.capture_baseline or args.update_baseline):
        print(
            json.dumps(
                {
                    "status": "blocked_partial_eval_baseline",
                    "limit": int(args.limit),
                    "reason": (
                        "Refusing to combine --limit > 0 with --capture-baseline or --update-baseline; "
                        "baselines must be recorded on the full golden benchmark."
                    ),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    all_cases = load_jsonl(args.golden)
    cases = _select_stratified(all_cases, args.limit)
    t0 = time.perf_counter()

    if args.backend == "mock":
        completions = _generate_mock(cases, args.mock_mode)
    elif args.backend == "openai":
        completions = _generate_openai(
            cases,
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            max_tokens=args.max_new_tokens,
            timeout=args.timeout,
            concurrency=args.concurrency,
        )
    else:
        completions = _generate_hf_or_unsloth(
            cases,
            backend=args.backend,
            model_path=args.model,
            adapter_path=args.adapter,
            max_seq_length=args.max_seq_length,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )

    metrics, per_case = run_evaluation(cases, completions, workers=args.workers)
    elapsed = round(time.perf_counter() - t0, 2)

    baseline_data: dict[str, Any] | None = None
    if args.baseline is not None and args.baseline.is_file():
        baseline_data = json.loads(args.baseline.read_text(encoding="utf-8"))

    if args.capture_baseline:
        base_ok, base_reasons = validate_baseline_capture(
            metrics,
            max_think_leak=args.max_think_leak,
        )
        verdict = "BASELINE" if base_ok else "REJECTED"
        reasons = base_reasons
    else:
        verdict, reasons = evaluate_blessing(
            metrics,
            baseline_data,
            min_gain=args.min_gain,
            max_slice_regression=args.max_slice_regression,
            max_canary_drop=args.max_canary_drop,
            max_think_leak=args.max_think_leak,
        )

    report = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "baseline" if args.capture_baseline else args.stage,
        "backend": args.backend,
        "model": args.model,
        "adapter": args.adapter,
        "golden_path": str(args.golden),
        "verdict": verdict,
        "reasons": reasons,
        "elapsed_seconds": elapsed,
        "metrics": metrics,
        "cases": per_case,
    }

    if args.out is not None:
        write_json_atomic(args.out, report)
    if args.capture_baseline and verdict == "BASELINE" and args.baseline is not None:
        write_json_atomic(args.baseline, report)
    elif args.update_baseline and verdict == "BLESSED" and args.baseline is not None:
        write_json_atomic(args.baseline, report)

    summary = {
        "verdict": verdict,
        "stage": report["stage"],
        "spacelang_overall": metrics["spacelang_overall"],
        "slices": {k: v["pass_rate"] for k, v in metrics["slices"].items()},
        "think_leak_rate": metrics["think_leak_rate"],
        "reasons": reasons,
        "elapsed_seconds": elapsed,
    }
    print(json.dumps(summary, indent=2))
    return 0 if verdict in ("BLESSED", "BASELINE") else 2


if __name__ == "__main__":
    raise SystemExit(main())
