"""Post-SFT verifier-guided refinement: Offline ReST^EM (L4 default) & Online GRPO (A100/L4).

Two modes wired to SpaceLang's C++20 process-isolated verifier (`training/verifier.py`):
  1. `--mode rest-em` (Recommended on L4 24 GB):
     Samples `K=8` candidate completions per verifiable prompt (`enable_thinking=False`),
     scores every completion in parallel through C++20 `SafeCppVM`, keeps deduplicated
     verified winners (`canonical_ast_hash`), mixes 30% SFT anchor examples to prevent
     forgetting, and optionally runs a clean re-SFT round from the base model.
  2. `--mode grpo` (A100 40/80 GB or L4-safe online RL):
     Uses Unsloth `PatchFastRL("GRPO", FastLanguageModel)` + TRL `GRPOTrainer` with
     Dr. GRPO / length-debiased stability defaults (`beta=0.02`, `lr=5e-6`,
     `scale_rewards=False`, `loss_type="dr_grpo"`) driven by 3 deterministic verifier
     reward functions (equivalence, format/no-think, subset compliance).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    GOLDEN_EVAL_PATH,
    NearDedupIndex,
    append_jsonl,
    canonical_ast_hash,
    configure_pytorch_cuda_alloc_conf,
    detect_gpu_profile,
    extract_code_block,
    format_messages_qwen35,
    has_think_leak,
    iter_jsonl,
    load_jsonl,
    resolve_load_in_4bit,
    resolve_qwen35_language_target_modules,
    unwrap_text_tokenizer,
    write_json_atomic,
    write_jsonl_atomic,
)
from training.verifier import (  # noqa: E402
    active_vm_engine,
    verify_batch,
    verify_python_program,
    verify_spasm_listing,
)


# ------------------------------------------------------------------ Verifier Reward Bridge


def _extract_completion_text(completion: Any) -> str:
    """Handle both plain string completions and conversational TRL completion lists."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, Mapping):
            return str(last.get("content") or "")
        return str(last)
    if isinstance(completion, Mapping):
        return str(completion.get("content") or "")
    return str(completion or "")


def compute_decomposed_rewards(
    completions: Sequence[Any],
    tasks: Sequence[Mapping[str, Any]],
    *,
    workers: int | None = None,
) -> dict[str, list[float]]:
    """Evaluate completions in parallel on C++20 SafeCppVM and return 3 reward channels."""
    texts = [_extract_completion_text(c) for c in completions]
    items = [
        {"op": "reward", "completion": text, "task": dict(task)}
        for text, task in zip(texts, tasks)
    ]
    ver_results = verify_batch(items, workers=workers)

    eq_rewards: list[float] = []
    fmt_rewards: list[float] = []
    subset_rewards: list[float] = []

    for text, task, res in zip(texts, tasks, ver_results):
        eq_rewards.append(round(float(res.get("reward", 0.0)), 4))

        # Format + strict non-thinking reward channel.
        if has_think_leak(text):
            fmt_rewards.append(-0.5)
        else:
            kind = str(task.get("task_type") or task.get("kind") or "")
            raw = text.strip()
            has_sp_hallucination = "```sp\n" in raw or "```spacelang\n" in raw
            if has_sp_hallucination:
                fmt_rewards.append(-0.2)
            elif kind in ("mirror_diff", "decompile", "compile_repair", "counterexample_repair", "error_repair"):
                fmt_rewards.append(0.15 if (raw and "```" not in raw) else 0.0)
            elif kind == "spasm_gen":
                fmt_rewards.append(0.15 if "```spasm" in raw.lower() else 0.0)
            else:
                fmt_rewards.append(0.10 if raw else -0.1)

        # Subset compliance channel: compiles cleanly without forbidden Python constructs.
        nested = res.get("result") if isinstance(res.get("result"), Mapping) else res
        err = str((nested or {}).get("error") or "")
        if res.get("ok"):
            subset_rewards.append(0.10)
        elif err in ("not_equivalent", "output_mismatch", "test_failed"):
            # Compiled and ran in SafeCppVM, just wrong logic -> partial compliance credit.
            subset_rewards.append(0.04)
        else:
            subset_rewards.append(0.0)

    return {
        "equivalence": eq_rewards,
        "format_no_think": fmt_rewards,
        "subset_compliance": subset_rewards,
        "raw_results": ver_results,
    }


# ------------------------------------------------------------------ Rollout Backend & Overlapped Verify

ROLLOUT_BACKENDS: tuple[str, ...] = ("auto", "vllm", "hf")


def detect_vllm_availability() -> bool:
    """Non-blocking spec check for optional vLLM rollout backend."""
    return importlib.util.find_spec("vllm") is not None


def resolve_rollout_backend(
    requested: str,
    *,
    vllm_available: bool | None = None,
    cuda_available: bool = True,
    gpu_profile: Any | None = None,
    load_in_4bit: bool = False,
    has_adapter: bool = False,
) -> dict[str, Any]:
    """Pick the ReST^EM rollout backend; transparently fall back to HF when unsupported."""
    req = (requested or "auto").strip().lower()
    if req not in ROLLOUT_BACKENDS:
        req = "auto"
    avail = detect_vllm_availability() if vllm_available is None else bool(vllm_available)
    info: dict[str, Any] = {
        "requested": req,
        "selected": "hf",
        "vllm_available": avail,
        "reason": None,
        "adapter_mode": "lora" if (has_adapter and not load_in_4bit) else "none",
    }
    if req == "hf":
        info["reason"] = "requested_hf"
        return info
    if not avail:
        info["reason"] = "vllm_not_installed"
        return info
    if not cuda_available:
        info["reason"] = "cuda_unavailable"
        return info
    if load_in_4bit:
        info["reason"] = "qlora_4bit_adapter_unsupported"
        return info
    if gpu_profile is not None and not bool(getattr(gpu_profile, "bf16", True)):
        info["reason"] = "profile_precision_unsupported"
        return info
    info["selected"] = "vllm"
    info["reason"] = "requested_vllm" if req == "vllm" else "auto_selected"
    return info


def release_vllm_engine(llm_obj: Any) -> None:
    """Release vLLM GPU memory / process groups before the SFT update phase."""
    if llm_obj is not None:
        try:
            del llm_obj
        except Exception:  # noqa: BLE001
            pass
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass
            try:
                torch.cuda.ipc_collect()
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass
    try:
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory  # type: ignore[import-not-found]

        cleanup_dist_env_and_memory()
    except Exception:  # noqa: BLE001
        pass


class OverlappedVerifyPipeline:
    """Run CPU SafeCppVM verification in a background thread while GPU generates next batches."""

    _CHANNELS: tuple[str, ...] = ("equivalence", "format_no_think", "subset_compliance", "raw_results")

    def __init__(
        self,
        *,
        score_fn: Callable[..., Mapping[str, Any]] | None = None,
        workers: int | None = None,
    ) -> None:
        self._score_fn = score_fn or compute_decomposed_rewards
        self._workers = workers
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spacelang-verify")
        self._jobs: list[tuple[list[str], Future[Mapping[str, Any]]]] = []
        self._closed = False

    def submit_batch(
        self,
        items: Sequence[Mapping[str, Any]],
        completions_per_item: Sequence[Sequence[str]],
    ) -> int:
        if self._closed:
            raise RuntimeError("OverlappedVerifyPipeline is closed")
        task_keys: list[str] = []
        texts: list[str] = []
        tasks_expanded: list[dict[str, Any]] = []
        for item, comps in zip(items, completions_per_item):
            key = str(item["task_key"])
            for comp in comps:
                task_keys.append(key)
                texts.append(str(comp))
                tasks_expanded.append(dict(item["task"]))
        if not texts:
            return 0
        future = self._executor.submit(self._score_fn, texts, tasks_expanded, workers=self._workers)
        self._jobs.append((task_keys, future))
        return len(texts)

    def close(self, *, wait: bool = False, cancel_futures: bool = True) -> None:
        """Idempotently shut down the background verification executor."""
        if self._closed:
            return
        self._closed = True
        if cancel_futures:
            for _keys, fut in self._jobs:
                fut.cancel()
        self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)

    def __enter__(self) -> OverlappedVerifyPipeline:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc, tb
        self.close(wait=(exc_type is None), cancel_futures=(exc_type is not None))

    def collect(
        self,
        sorted_items: Sequence[Mapping[str, Any]],
        completed_by_key: Mapping[str, Mapping[str, Any]],
    ) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]], dict[str, list[Any]]]:
        """Assemble scored results in exact deterministic sorted_items order (sequential parity)."""
        self.close(wait=True, cancel_futures=False)
        by_key: dict[str, dict[str, list[Any]]] = {}
        for task_keys, future in self._jobs:
            scored = future.result()
            for channel in self._CHANNELS:
                values = scored.get(channel, [])
                if len(values) != len(task_keys):
                    raise RuntimeError(
                        f"verifier returned {len(values)} values for channel {channel!r}, expected {len(task_keys)}"
                    )
            for idx, key in enumerate(task_keys):
                bucket = by_key.setdefault(key, {channel: [] for channel in self._CHANNELS})
                for channel in self._CHANNELS:
                    bucket[channel].append(scored[channel][idx])

        all_completions: list[str] = []
        all_tasks_expanded: list[dict[str, Any]] = []
        all_records_expanded: list[dict[str, Any]] = []
        merged: dict[str, list[Any]] = {channel: [] for channel in self._CHANNELS}
        for item in sorted_items:
            key = str(item["task_key"])
            entry = completed_by_key.get(key)
            if entry is None:
                continue
            comps = entry["completions"]
            scores = by_key.get(key)
            if scores is None or len(scores["equivalence"]) != len(comps):
                raise RuntimeError(
                    f"missing overlapped verify scores for task {key!r} ({len(comps)} completions)"
                )
            for idx, gen_text in enumerate(comps):
                all_completions.append(str(gen_text))
                all_tasks_expanded.append(dict(item["task"]))
                all_records_expanded.append(dict(item))
                for channel in self._CHANNELS:
                    merged[channel].append(scores[channel][idx])
        return all_completions, all_tasks_expanded, all_records_expanded, merged


def _build_golden_blocklist(golden_path: Path) -> tuple[set[str], NearDedupIndex]:
    ast_hashes: set[str] = set()
    near = NearDedupIndex(threshold=0.65)
    if not golden_path.is_file():
        return ast_hashes, near
    for g in load_jsonl(golden_path):
        ref = str(g.get("reference") or "")
        code = extract_code_block(ref)
        if code:
            ast_hashes.add(canonical_ast_hash(code))
        for m in g.get("messages") or []:
            if m.get("role") == "user":
                near.add(str(m.get("content") or ""))
    return ast_hashes, near


def _load_rl_tasks(
    prompts_file: Path,
    *,
    golden_path: Path,
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Load verifiable RL prompts (excluding any record colliding with `eval_golden.jsonl`)."""
    golden_hashes, golden_near = _build_golden_blocklist(golden_path)
    tasks: list[dict[str, Any]] = []
    for rec in iter_jsonl(prompts_file):
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        # Strip trailing assistant target so only system + user prompt remains.
        prompt_msgs = [dict(m) for m in msgs if m.get("role") != "assistant"]
        if not prompt_msgs:
            continue
        user_blob = "\n".join(str(m.get("content") or "") for m in prompt_msgs if m.get("role") == "user")
        if golden_near.is_duplicate(user_blob):
            continue

        task_type = str(rec.get("task_type") or rec.get("kind") or "")
        target_spasm = str(rec.get("target_spasm") or "")
        asst_ref = ""
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                asst_ref = str(m.get("content") or "")
                break
        if asst_ref:
            ref_code = extract_code_block(asst_ref)
            if ref_code and canonical_ast_hash(ref_code) in golden_hashes:
                continue

        # Infer verifiable task metadata matching `verifier.score_completion_reward`.
        task_meta: dict[str, Any]
        if not target_spasm and task_type in (
            "mirror_diff",
            "decompile",
            "mirror_sync",
            "compile_repair",
            "counterexample_repair",
            "error_repair",
        ):
            if "```spasm" in user_blob.lower():
                target_spasm = extract_code_block(user_blob, prefer_langs=("spasm",))
            elif asst_ref:
                ref_py = extract_code_block(asst_ref, prefer_langs=("python", "py", ""))
                ref_check = verify_python_program(ref_py, include_spasm=True)
                if ref_check.ok and ref_check.spasm:
                    target_spasm = ref_check.spasm

        if target_spasm:
            kind = task_type if task_type in (
                "mirror_diff", "decompile", "error_repair"
            ) else "mirror_diff"
            task_meta = {
                "task_type": kind,
                "target_spasm": target_spasm,
                "verify_mode": "behavioral",
            }
        elif task_type == "spasm_gen" and asst_ref:
            ref_spasm = extract_code_block(asst_ref, prefer_langs=("spasm",))
            check = verify_spasm_listing(ref_spasm)
            if not check.ok:
                continue
            task_meta = {"task_type": "spasm_gen", "expected_stdout": check.stdout.strip()}
        elif asst_ref and task_type in ("python_codegen", "spacelang_codegen", "trace_reasoning"):
            ref_py = extract_code_block(asst_ref, prefer_langs=("python", "py", ""))
            check = verify_python_program(ref_py, include_spasm=True)
            if not check.ok or not check.spasm:
                continue
            task_meta = {
                "task_type": "spacelang_codegen",
                "expected_stdout": check.stdout.strip(),
            }
        else:
            continue

        tasks.append(
            {
                "id": str(rec.get("id") or f"rl_{len(tasks)}"),
                "bucket": str(rec.get("bucket") or "mirror_sync"),
                "task_type": task_meta["task_type"],
                "prompt_messages": prompt_msgs,
                "task": task_meta,
            }
        )

    rng = random.Random(seed)
    rng.shuffle(tasks)
    if limit > 0:
        tasks = tasks[:limit]
    return tasks


# ------------------------------------------------------------------ Offline ReST^EM (L4 / A100 / G4 Safe)

_REST_EM_TOKENS_PER_GB = 2200.0
_REST_EM_DEFAULT_PAD_RATIO = 1.35
_REST_EM_PAD_GRACE_TOKENS = 64


def resolve_max_prompt_tokens(requested: int, *, profile: Any) -> int:
    """Resolve `--max-prompt-tokens`: `0` -> profile-safe cap (2048 L4 / 3072 A100-40 / 4096 80-96GB)."""
    if int(requested) > 0:
        return int(requested)
    vram = float(getattr(profile, "vram_gb", 0.0) or 0.0)
    if vram >= 70.0:
        return 4096
    if vram >= 34.0:
        return 3072
    if vram >= 16.0:
        return 2048
    return 1024


def compute_task_resume_key(rec: Mapping[str, Any]) -> str:
    """Content-addressed 16-hex key for deterministic incremental ReST^EM resume."""
    payload = json.dumps(
        {
            "bucket": str(rec.get("bucket") or ""),
            "task_type": str(rec.get("task_type") or ""),
            "prompt_messages": rec.get("prompt_messages") or [],
            "task": rec.get("task") or {},
        },
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def compute_safe_rest_em_batch_size(
    *,
    profile: Any,
    k_samples: int,
    requested_batch_size: int = 0,
    free_vram_gb: float | None = None,
    prompt_len: int = 2048,
    max_new_tokens: int = 1024,
) -> int:
    """Choose an OOM-safe prompt batch size for `generate(..., num_return_sequences=k)`.

    Respects explicit `--sample-batch-size > 0`; otherwise scales conservatively against
    available VRAM and total sequence length `(prompt_len + max_new_tokens)` to keep
    Qwen3.5-4B hybrid GatedDeltaNet + Full Attention KV caches and 248k-vocab logits well
    within VRAM headroom across L4 / A100-40 / A100-80 / G4-96.
    """
    if requested_batch_size > 0:
        return int(requested_batch_size)
    k = max(1, int(k_samples))
    base_bs = max(1, int(getattr(profile, "rest_em_batch_size", 2)))
    vram = float(free_vram_gb) if free_vram_gb is not None else float(getattr(profile, "vram_gb", 0.0))
    if vram <= 0.0:
        return 1
    # Reserve ~9.5 GB for BF16 weights + CUDA context on total VRAM, or ~4.0 GB headroom on live free VRAM.
    usable_gb = max(2.0, vram - 9.5) if free_vram_gb is None else max(2.0, vram - 4.0)
    total_seq_len = max(512, int(prompt_len) + max(128, int(max_new_tokens)))
    token_budget = usable_gb * _REST_EM_TOKENS_PER_GB
    max_concurrent_seqs = max(1, int(token_budget // total_seq_len))
    vram_safe_bs = max(1, max_concurrent_seqs // k)
    return max(1, min(base_bs, vram_safe_bs))


def filter_and_sort_rest_em_prompts(
    tasks: Sequence[Mapping[str, Any]],
    prompt_texts: Sequence[str],
    prompt_lengths: Sequence[int],
    *,
    max_prompt_tokens: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter prompts exceeding `max_prompt_tokens` (never truncating) and sort ascending by length."""
    kept: list[dict[str, Any]] = []
    filtered = 0
    seen_keys: set[str] = set()
    cap = max(0, int(max_prompt_tokens))

    for task, text, raw_len in zip(tasks, prompt_texts, prompt_lengths):
        plen = max(1, int(raw_len))
        if cap > 0 and plen > cap:
            filtered += 1
            continue
        key = compute_task_resume_key(task)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        kept.append(
            {
                "id": str(task.get("id") or f"rl_{key}"),
                "task_key": key,
                "bucket": str(task.get("bucket") or "mirror_sync"),
                "task_type": str(task.get("task_type") or ""),
                "prompt_messages": list(task.get("prompt_messages") or []),
                "task": dict(task.get("task") or {}),
                "prompt_text": str(text),
                "prompt_len": plen,
            }
        )

    kept.sort(key=lambda item: (item["prompt_len"], item["task_key"]))
    stats = {
        "total_input": len(tasks),
        "kept": len(kept),
        "filtered_over_max_prompt_tokens": filtered,
        "max_prompt_tokens": cap,
        "max_kept_prompt_len": max((it["prompt_len"] for it in kept), default=0),
    }
    return kept, stats


def build_length_aware_rest_em_batches(
    sorted_items: Sequence[Mapping[str, Any]],
    *,
    profile: Any,
    k_samples: int,
    requested_batch_size: int = 0,
    free_vram_gb: float | None = None,
    max_new_tokens: int = 1024,
    max_pad_ratio: float = _REST_EM_DEFAULT_PAD_RATIO,
    active_bs_cap: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Pack length-sorted ReST^EM prompts into tight batches honoring VRAM token budgets & pad ratio."""
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_min_len = 0

    for raw_item in sorted_items:
        item = dict(raw_item)
        plen = max(1, int(item.get("prompt_len") or 1))
        if not cur:
            cur = [item]
            cur_min_len = plen
            continue

        cand_max_len = max(cur_min_len, plen)
        target_bs = compute_safe_rest_em_batch_size(
            profile=profile,
            k_samples=k_samples,
            requested_batch_size=requested_batch_size,
            free_vram_gb=free_vram_gb,
            prompt_len=cand_max_len,
            max_new_tokens=max_new_tokens,
        )
        if active_bs_cap is not None and active_bs_cap > 0:
            target_bs = min(target_bs, int(active_bs_cap))

        pad_ok = (cand_max_len - cur_min_len) <= _REST_EM_PAD_GRACE_TOKENS or (
            cand_max_len / max(1, cur_min_len) <= max_pad_ratio
        )
        if len(cur) < target_bs and pad_ok:
            cur.append(item)
        else:
            batches.append(cur)
            cur = [item]
            cur_min_len = plen

    if cur:
        batches.append(cur)
    return batches


def _is_cuda_oom_error(exc: BaseException) -> bool:
    cls_name = type(exc).__name__.lower()
    if "outofmemory" in cls_name:
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cudaerrormemoryallocation" in msg or "expandable_segments" in msg


def generate_rest_em_batch_with_oom_backoff(
    batch_items: Sequence[Mapping[str, Any]],
    *,
    k_samples: int,
    generate_fn: Callable[[Sequence[Mapping[str, Any]], int], list[list[str]]],
    on_oom_cleanup: Callable[[], None] | None = None,
    is_oom_fn: Callable[[BaseException], bool] | None = None,
    active_bs_cap: int | None = None,
) -> tuple[list[list[str]], dict[str, Any]]:
    """Run generation on `batch_items` with graceful OOM recovery (halve `bs` -> split `k`)."""
    if not batch_items:
        return [], {"oom_recoveries": 0, "new_bs_cap": active_bs_cap, "k_chunk_used": k_samples}

    check_oom = is_oom_fn or _is_cuda_oom_error
    eff_k = max(1, int(k_samples))
    sub_bs = len(batch_items)
    if active_bs_cap is not None and active_bs_cap > 0:
        sub_bs = min(sub_bs, int(active_bs_cap))
    new_bs_cap = active_bs_cap
    k_chunk = eff_k
    oom_recoveries = 0

    results: list[list[str]] = []
    idx = 0
    while idx < len(batch_items):
        sub = list(batch_items[idx : idx + sub_bs])
        per_item: list[list[str]] = [[] for _ in sub]
        remaining_k = eff_k

        while remaining_k > 0:
            cur_k = min(k_chunk, remaining_k)
            try:
                chunk_out = generate_fn(sub, cur_k)
                if len(chunk_out) != len(sub):
                    raise RuntimeError(
                        f"generate_fn returned {len(chunk_out)} items for batch of {len(sub)}"
                    )
                for slot, gens in enumerate(chunk_out):
                    per_item[slot].extend(str(g) for g in gens)
                remaining_k -= cur_k
                if remaining_k > 0 and on_oom_cleanup is not None:
                    on_oom_cleanup()
            except Exception as exc:  # noqa: BLE001
                if not check_oom(exc):
                    raise
                oom_recoveries += 1
                if on_oom_cleanup is not None:
                    on_oom_cleanup()
                if len(sub) > 1:
                    sub_bs = max(1, len(sub) // 2)
                    new_bs_cap = sub_bs if new_bs_cap is None else min(new_bs_cap, sub_bs)
                    sub = list(batch_items[idx : idx + sub_bs])
                    per_item = [[] for _ in sub]
                    remaining_k = eff_k
                    continue
                if k_chunk > 1:
                    k_chunk = max(1, k_chunk // 2)
                    new_bs_cap = 1
                    continue
                raise

        results.extend(per_item)
        idx += len(sub)

    return results, {
        "oom_recoveries": oom_recoveries,
        "new_bs_cap": new_bs_cap,
        "k_chunk_used": k_chunk,
    }


def load_rest_em_rollouts_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    """Load incrementally persisted ReST^EM rollouts, tolerating torn trailing lines."""
    loaded: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return loaded
    try:
        with path.open("r", encoding="utf-8-sig") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(rec, dict):
                    continue
                key = str(rec.get("task_key") or "").strip()
                comps = rec.get("completions")
                if not key or not isinstance(comps, list) or not comps:
                    continue
                loaded[key] = rec
    except OSError:
        return loaded
    return loaded


def append_rest_em_rollout_records(
    path: Path,
    items: Sequence[Mapping[str, Any]],
    completions_per_item: Sequence[Sequence[str]],
) -> list[dict[str, Any]]:
    """Append completed prompt rollouts incrementally to the JSONL checkpoint."""
    ts = datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    for item, comps in zip(items, completions_per_item):
        rows.append(
            {
                "task_key": str(item["task_key"]),
                "task_id": str(item["id"]),
                "prompt_len": int(item.get("prompt_len") or 0),
                "completions": [str(c) for c in comps],
                "record": {
                    "id": str(item["id"]),
                    "bucket": str(item["bucket"]),
                    "task_type": str(item["task_type"]),
                    "prompt_messages": list(item["prompt_messages"]),
                    "task": dict(item["task"]),
                },
                "timestamp_utc": ts,
            }
        )
    if rows:
        append_jsonl(path, rows)
    return rows


def select_rest_em_winners(
    all_completions: Sequence[str],
    all_records_expanded: Sequence[Mapping[str, Any]],
    scored: Mapping[str, Any],
    *,
    round_num: int,
    max_per_prompt: int,
) -> tuple[list[dict[str, Any]], int]:
    """Deduplicate verified passing ReST^EM winners deterministically per prompt."""
    winners_by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_hashes_per_prompt: dict[str, set[str]] = defaultdict(set)

    for text, rec, eq_r, fmt_r, raw in zip(
        all_completions,
        all_records_expanded,
        scored["equivalence"],
        scored["format_no_think"],
        scored["raw_results"],
    ):
        if not raw.get("ok") or eq_r < 0.9 or fmt_r < 0.0 or has_think_leak(text):
            continue
        pid = str(rec.get("task_key") or rec["id"])
        code = extract_code_block(text)
        h = canonical_ast_hash(code) if code else canonical_ast_hash(text)
        if h in seen_hashes_per_prompt[pid]:
            continue
        if len(winners_by_prompt[pid]) >= max_per_prompt:
            continue
        seen_hashes_per_prompt[pid].add(h)
        winners_by_prompt[pid].append(
            {
                "id": f"restem_r{round_num}_{rec['id']}_{len(winners_by_prompt[pid])}",
                "bucket": rec["bucket"],
                "task_type": rec["task_type"],
                "source": f"rest_em_round{round_num}",
                "messages": [*rec["prompt_messages"], {"role": "assistant", "content": text}],
                "reward": eq_r,
            }
        )

    winner_rows = [row for rows in winners_by_prompt.values() for row in rows]
    return winner_rows, len(winners_by_prompt)


def _format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds != seconds:
        return "0s"
    sec = int(round(seconds))
    mins, s = divmod(sec, 60)
    hrs, m = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs}h{m:02d}m"
    if mins > 0:
        return f"{mins}m{s:02d}s"
    return f"{s}s"


def _run_rest_em(args: argparse.Namespace, profile: Any) -> int:
    import torch  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    tasks = _load_rl_tasks(
        args.prompts_file,
        golden_path=args.golden,
        limit=args.max_prompts,
        seed=args.seed,
    )
    if not tasks:
        print(f"Error: no verifiable RL prompts found in {args.prompts_file}", file=sys.stderr)
        return 2

    eff_seq = args.max_seq_length or profile.sft_max_seq_length
    eff_k = args.k_samples or profile.rest_em_k
    load_4bit = bool(getattr(args, "load_in_4bit_resolved", profile.load_in_4bit))
    max_prompt_cap = resolve_max_prompt_tokens(args.max_prompt_tokens, profile=profile)
    # Never let prompt + completion exceed model max_seq_length.
    max_prompt_cap = min(max_prompt_cap, max(512, eff_seq - args.max_new_tokens))
    model_src = str(args.adapter) if args.adapter else args.model

    def _cuda_cleanup() -> None:
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    backend_info = resolve_rollout_backend(
        getattr(args, "rollout_backend", "auto"),
        cuda_available=bool(torch.cuda.is_available()),
        gpu_profile=profile,
        load_in_4bit=load_4bit,
        has_adapter=bool(args.adapter),
    )
    backend_selected = str(backend_info["selected"])

    trust_remote_code = bool(getattr(args, "trust_remote_code", False))

    def _load_tokenizer_only() -> Any:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        tok = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=trust_remote_code)
        tok = unwrap_text_tokenizer(tok)
        tok.padding_side = "left"
        if tok.pad_token_id is None and tok.eos_token_id is not None:
            tok.pad_token = tok.eos_token
        return tok

    def _load_hf_model_and_tokenizer() -> tuple[Any, Any]:
        loaded_model, loaded_tok = FastLanguageModel.from_pretrained(
            model_name=model_src,
            max_seq_length=eff_seq,
            dtype=torch.bfloat16 if profile.bf16 else (torch.float16 if load_4bit else None),
            load_in_4bit=load_4bit,
        )
        FastLanguageModel.for_inference(loaded_model)
        loaded_tok = unwrap_text_tokenizer(loaded_tok)
        loaded_tok.padding_side = "left"
        if loaded_tok.pad_token_id is None and loaded_tok.eos_token_id is not None:
            loaded_tok.pad_token = loaded_tok.eos_token
        return loaded_model, loaded_tok

    model: Any = None
    tokenizer: Any = None
    vllm_llm: Any = None
    vllm_lora_request: Any = None
    vllm_sampling_params_cls: Any = None
    if backend_selected == "vllm":
        try:
            tokenizer = _load_tokenizer_only()
        except Exception as exc:  # noqa: BLE001
            backend_info.update({"selected": "hf", "reason": f"tokenizer_load_failed:{type(exc).__name__}"})
            backend_selected = "hf"
    if backend_selected == "vllm":
        try:
            from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
            from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]

            vllm_kwargs: dict[str, Any] = {
                "model": str(args.model),
                "trust_remote_code": trust_remote_code,
                "dtype": "bfloat16" if profile.bf16 else "float16",
                "max_model_len": int(eff_seq),
                "gpu_memory_utilization": 0.85,
                "enable_prefix_caching": True,
            }
            lora_request = None
            if args.adapter is not None:
                adapter_path = Path(args.adapter)
                if not adapter_path.is_dir():
                    raise FileNotFoundError(f"adapter path not found: {adapter_path}")
                vllm_kwargs["enable_lora"] = True
                vllm_kwargs["max_lora_rank"] = int(max(1, getattr(profile, "lora_r", 64)))
                lora_request = LoRARequest("spacelang_adapter", 1, str(adapter_path))
            vllm_llm = LLM(**vllm_kwargs)
            vllm_lora_request = lora_request
            vllm_sampling_params_cls = SamplingParams
        except Exception as exc:  # noqa: BLE001
            backend_info.update({"selected": "hf", "reason": f"vllm_init_failed:{type(exc).__name__}"})
            backend_selected = "hf"
            vllm_llm = None
            vllm_lora_request = None
            vllm_sampling_params_cls = None
            _cuda_cleanup()
    if backend_selected == "hf":
        model, tokenizer = _load_hf_model_and_tokenizer()
    print(
        f"[rest_em] Rollout backend: selected={backend_selected} requested={backend_info['requested']} "
        f"reason={backend_info['reason']} vllm_available={backend_info['vllm_available']}",
        file=sys.stderr,
        flush=True,
    )

    free_vram_gb: float | None = None
    total_vram_gb = 0.0
    if torch.cuda.is_available():
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            free_vram_gb = free_bytes / (1024**3)
            total_vram_gb = total_bytes / (1024**3)
            torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001
            free_vram_gb = None

    prompts_text = [
        format_messages_qwen35(
            tokenizer,
            t["prompt_messages"],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in tasks
    ]
    # Measure exact tokenized prompt lengths in one batched Rust tokenizer pass.
    try:
        tok_lens = [
            len(ids)
            for ids in tokenizer(prompts_text, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
        ]
    except Exception:  # noqa: BLE001
        tok_lens = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts_text]

    sorted_items, filter_stats = filter_and_sort_rest_em_prompts(
        tasks,
        prompts_text,
        tok_lens,
        max_prompt_tokens=max_prompt_cap,
    )
    if not sorted_items:
        print(
            f"Error: all {len(tasks)} RL prompts exceeded --max-prompt-tokens={max_prompt_cap}",
            file=sys.stderr,
        )
        return 2

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = args.output_dir / f"rest_em_round{args.round}_rollouts.jsonl"
    completed_by_key: dict[str, dict[str, Any]] = {}
    if args.resume_rollouts:
        completed_by_key = load_rest_em_rollouts_checkpoint(rollouts_path)

    pending_items = [it for it in sorted_items if it["task_key"] not in completed_by_key]
    resumed_count = len(sorted_items) - len(pending_items)

    with OverlappedVerifyPipeline(workers=args.workers) as verify_pipeline:
        resumed_items = [it for it in sorted_items if it["task_key"] in completed_by_key]
        if resumed_items:
            verify_pipeline.submit_batch(
                resumed_items,
                [completed_by_key[str(it["task_key"])]["completions"] for it in resumed_items],
            )

        print(
            f"[rest_em] Round {args.round}: {len(sorted_items)}/{len(tasks)} prompts kept "
            f"(filtered>{max_prompt_cap}={filter_stats['filtered_over_max_prompt_tokens']}, "
            f"max_prompt_len={filter_stats['max_kept_prompt_len']}, k={eff_k}, "
            f"resumed={resumed_count}, pending={len(pending_items)}, "
            f"free_vram={f'{free_vram_gb:.1f}/{total_vram_gb:.1f} GB' if free_vram_gb is not None else 'n/a'})",
            file=sys.stderr,
            flush=True,
        )

        def _generate_subbatch_hf(sub_items: Sequence[Mapping[str, Any]], k_chunk: int) -> list[list[str]]:
            batch_texts = [str(it["prompt_text"]) for it in sub_items]
            enc = None
            out_ids = None
            try:
                enc = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_prompt_cap,
                )
                enc = {k: v.to(model.device) for k, v in enc.items()}
                prompt_len = int(enc["input_ids"].shape[1])

                with torch.inference_mode():
                    out_ids = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        num_return_sequences=k_chunk,
                        use_cache=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )

                decoded: list[list[str]] = []
                for local_idx in range(len(sub_items)):
                    item_gens: list[str] = []
                    for k_idx in range(k_chunk):
                        seq = out_ids[local_idx * k_chunk + k_idx]
                        gen_text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                        item_gens.append(gen_text)
                    decoded.append(item_gens)
                return decoded
            finally:
                if out_ids is not None:
                    del out_ids
                if enc is not None:
                    del enc

        def _generate_subbatch_vllm(sub_items: Sequence[Mapping[str, Any]], k_chunk: int) -> list[list[str]]:
            if vllm_llm is None or vllm_sampling_params_cls is None:
                raise RuntimeError("vLLM rollout engine is not initialized")
            sampling = vllm_sampling_params_cls(
                n=int(k_chunk),
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                max_tokens=int(args.max_new_tokens),
            )
            batch_texts = [str(it["prompt_text"]) for it in sub_items]
            outputs = vllm_llm.generate(batch_texts, sampling, lora_request=vllm_lora_request)
            if len(outputs) != len(sub_items):
                raise RuntimeError(f"vLLM generate returned {len(outputs)} outputs for batch of {len(sub_items)}")
            decoded: list[list[str]] = []
            for out in outputs:
                gen_list = [str(item.text).strip() for item in (getattr(out, "outputs", None) or [])]
                if len(gen_list) != int(k_chunk):
                    raise RuntimeError(f"vLLM returned {len(gen_list)} samples for k={k_chunk}")
                decoded.append(gen_list)
            return decoded

        _generate_subbatch = _generate_subbatch_vllm if backend_selected == "vllm" else _generate_subbatch_hf

        t_gen_start = time.monotonic()
        last_log_t = t_gen_start
        total_oom_recoveries = 0
        active_bs_cap: int | None = None
        done_new = 0
        batch_idx = 0

        try:
            remaining_pending = list(pending_items)
            while remaining_pending:
                batches = build_length_aware_rest_em_batches(
                    remaining_pending,
                    profile=profile,
                    k_samples=eff_k,
                    requested_batch_size=args.sample_batch_size,
                    free_vram_gb=free_vram_gb,
                    max_new_tokens=args.max_new_tokens,
                    active_bs_cap=active_bs_cap,
                )
                batch = batches[0]
                remaining_pending = remaining_pending[len(batch) :]
                batch_idx += 1

                comps_per_item, b_meta = generate_rest_em_batch_with_oom_backoff(
                    batch,
                    k_samples=eff_k,
                    generate_fn=_generate_subbatch,
                    on_oom_cleanup=_cuda_cleanup,
                    active_bs_cap=active_bs_cap,
                )
                total_oom_recoveries += int(b_meta["oom_recoveries"])
                if b_meta["new_bs_cap"] is not None:
                    active_bs_cap = int(b_meta["new_bs_cap"])

                appended = append_rest_em_rollout_records(rollouts_path, batch, comps_per_item)
                for row in appended:
                    completed_by_key[row["task_key"]] = row
                verify_pipeline.submit_batch(batch, comps_per_item)
                done_new += len(batch)

                # Periodically reclaim allocator cache (every 8 batches or under high reserved VRAM pressure).
                high_pressure = False
                peak_vram_gb = 0.0
                if torch.cuda.is_available():
                    try:
                        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
                        reserved_gb = torch.cuda.memory_reserved() / (1024**3)
                        high_pressure = total_vram_gb > 0.0 and (reserved_gb / total_vram_gb) >= 0.85
                    except Exception:  # noqa: BLE001
                        pass
                if high_pressure or (batch_idx % 8 == 0):
                    _cuda_cleanup()

                now = time.monotonic()
                if (
                    done_new == len(pending_items)
                    or batch_idx == 1
                    or (now - last_log_t) >= 15.0
                    or (batch_idx % 10 == 0)
                ):
                    elapsed = now - t_gen_start
                    rate = done_new / max(1e-3, elapsed)
                    eta_s = (len(pending_items) - done_new) / max(1e-3, rate)
                    max_b_len = max(int(it["prompt_len"]) for it in batch)
                    print(
                        f"[rest_em] {resumed_count + done_new}/{len(sorted_items)} prompts "
                        f"(new={done_new}/{len(pending_items)}, bs={len(batch)}, "
                        f"prompt_len<={max_b_len}, peak_vram={peak_vram_gb:.1f} GB, "
                        f"oom_recoveries={total_oom_recoveries}, elapsed={_format_eta(elapsed)}, "
                        f"eta={_format_eta(eta_s)})",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_log_t = now
        finally:
            if backend_selected == "vllm":
                engine_obj = vllm_llm
                vllm_llm = None
                vllm_lora_request = None
                vllm_sampling_params_cls = None
                release_vllm_engine(engine_obj)
                engine_obj = None
            elif model is not None:
                del model
                model = None
            _cuda_cleanup()

        # Assemble overlapped verify results in exact deterministic `sorted_items` order (sequential parity).
        all_completions, all_tasks_expanded, all_records_expanded, scored = verify_pipeline.collect(
            sorted_items,
            completed_by_key,
        )
    winner_rows, prompts_solved = select_rest_em_winners(
        all_completions,
        all_records_expanded,
        scored,
        round_num=args.round,
        max_per_prompt=args.max_per_prompt,
    )
    rng = random.Random(args.seed + args.round)

    anchor_rows: list[dict[str, Any]] = []
    if args.sft_anchor is not None and args.sft_anchor.is_file() and winner_rows and args.anchor_ratio > 0:
        pool = load_jsonl(args.sft_anchor)
        rng.shuffle(pool)
        want_anchor = int(round(len(winner_rows) * args.anchor_ratio / max(1e-6, 1.0 - args.anchor_ratio)))
        anchor_rows = pool[: min(len(pool), want_anchor)]

    merged = winner_rows + anchor_rows
    rng.shuffle(merged)

    out_jsonl = args.output_dir / f"rest_em_round{args.round}.jsonl"
    write_jsonl_atomic(out_jsonl, merged)

    stats = {
        "mode": "rest-em",
        "round": args.round,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "load_in_4bit": load_4bit,
        "gpu_profile": profile.to_dict(),
        "rollout_backend": backend_info,
        "overlapped_verify": True,
        "prompts_loaded": len(tasks),
        "prompts_filtered_over_max_prompt_tokens": filter_stats["filtered_over_max_prompt_tokens"],
        "max_prompt_tokens": max_prompt_cap,
        "prompts_sampled": len(sorted_items),
        "prompts_resumed": resumed_count,
        "oom_recoveries": total_oom_recoveries,
        "k_samples": eff_k,
        "total_completions": len(all_completions),
        "prompts_solved": prompts_solved,
        "solve_rate": round(prompts_solved / max(1, len(sorted_items)), 4),
        "verified_winners": len(winner_rows),
        "anchor_rows_mixed": len(anchor_rows),
        "rollouts_checkpoint": str(rollouts_path),
        "dataset_out": str(out_jsonl),
    }
    write_json_atomic(args.output_dir / f"rest_em_round{args.round}_stats.json", stats)
    print(json.dumps(stats, indent=2))

    if args.run_sft and merged:
        sft_out = args.output_dir / f"sft_after_rest_em_r{args.round}"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "train_sft.py"),
            "--model",
            args.model,
            "--train-file",
            str(out_jsonl),
            "--output-dir",
            str(sft_out),
            "--epochs",
            "1.0",
            "--lr",
            "5e-5",
            "--gpu-profile",
            args.gpu_profile,
            "--load-in-4bit",
            "true" if load_4bit else "false",
        ]
        if args.val_file is not None and args.val_file.is_file():
            cmd.extend(["--val-file", str(args.val_file)])
        proc = subprocess.run(cmd, check=False)
        return proc.returncode
    return 0


# ------------------------------------------------------------------ Online GRPO (A100 / L4-Safe)


def _build_grpo_config(
    GRPOConfig: Any,
    *,
    output_dir: Path,
    profile: Any,
    lr: float,
    beta: float,
    max_steps: int,
    save_steps: int,
    num_generations: int,
    max_prompt_length: int,
    max_completion_length: int,
    seed: int,
    report_to: str = "none",
) -> Any:
    """Construct `trl.GRPOConfig` with DAPO / Dr. GRPO length-debiased stability defaults."""
    params = inspect.signature(GRPOConfig.__init__).parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "optim": "adamw_8bit",
        "bf16": profile.bf16,
        "fp16": not profile.bf16,
        "per_device_train_batch_size": profile.grpo_batch_size,
        "gradient_accumulation_steps": profile.grpo_grad_accum,
        "num_generations": num_generations,
        "max_prompt_length": max_prompt_length,
        "max_completion_length": max_completion_length,
        "max_steps": max_steps,
        "save_steps": save_steps,
        "logging_steps": 5,
        "beta": beta,
        "loss_type": "dr_grpo",
        "scale_rewards": False,
        "seed": seed,
        "report_to": report_to,
    }
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return GRPOConfig(**kwargs)


def _run_online_grpo(args: argparse.Namespace, profile: Any) -> int:
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel, PatchFastRL  # type: ignore[import-not-found]
    from trl import GRPOConfig, GRPOTrainer  # type: ignore[import-not-found]

    PatchFastRL("GRPO", FastLanguageModel)

    tasks = _load_rl_tasks(
        args.prompts_file,
        golden_path=args.golden,
        limit=args.max_prompts,
        seed=args.seed,
    )
    if not tasks:
        print(f"Error: no verifiable RL prompts found in {args.prompts_file}", file=sys.stderr)
        return 2

    eff_num_gen = args.num_generations or profile.grpo_num_generations
    eff_prompt_len = args.max_prompt_length or profile.grpo_max_prompt_length
    eff_comp_len = args.max_completion_length or profile.grpo_max_completion_length
    eff_seq = max(eff_prompt_len + eff_comp_len, args.max_seq_length or profile.sft_max_seq_length)
    load_4bit = bool(getattr(args, "load_in_4bit_resolved", profile.load_in_4bit))

    model_src = str(args.adapter) if args.adapter else args.model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_src,
        max_seq_length=eff_seq,
        dtype=torch.bfloat16 if profile.bf16 else (torch.float16 if load_4bit else None),
        load_in_4bit=load_4bit,
    )
    tokenizer = unwrap_text_tokenizer(tokenizer)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Attach fresh language-backbone-only LoRA if starting from base weights rather than existing adapter.
    if not hasattr(model, "peft_config"):
        target_modules = resolve_qwen35_language_target_modules(model)
        model = FastLanguageModel.get_peft_model(
            model,
            r=profile.lora_r,
            target_modules=target_modules,
            lora_alpha=profile.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=args.seed,
        )

    rows = []
    for t in tasks:
        prompt_text = format_messages_qwen35(
            tokenizer,
            t["prompt_messages"],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        rows.append({"prompt": prompt_text, "task_json": json.dumps(t["task"], ensure_ascii=False)})
    train_ds = Dataset.from_list(rows)

    # Memoize batch verification across the 3 reward callbacks for each rollout step.
    last_cache: dict[str, Any] = {"key": None, "scores": None}

    def _get_scores(completions: Sequence[Any], task_json: Sequence[str]) -> dict[str, list[float]]:
        key = (tuple(_extract_completion_text(c) for c in completions), tuple(task_json))
        if last_cache["key"] != key:
            parsed_tasks = [json.loads(s) for s in task_json]
            last_cache["scores"] = compute_decomposed_rewards(completions, parsed_tasks, workers=args.workers)
            last_cache["key"] = key
        return last_cache["scores"]

    def equivalence_reward_func(completions: list[Any], task_json: list[str], **_: Any) -> list[float]:
        return _get_scores(completions, task_json)["equivalence"]

    def format_no_think_reward_func(completions: list[Any], task_json: list[str], **_: Any) -> list[float]:
        return _get_scores(completions, task_json)["format_no_think"]

    def subset_compliance_reward_func(completions: list[Any], task_json: list[str], **_: Any) -> list[float]:
        return _get_scores(completions, task_json)["subset_compliance"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    grpo_cfg = _build_grpo_config(
        GRPOConfig,
        output_dir=args.output_dir,
        profile=profile,
        lr=args.lr,
        beta=args.beta,
        max_steps=args.max_steps,
        save_steps=args.save_steps,
        num_generations=eff_num_gen,
        max_prompt_length=eff_prompt_len,
        max_completion_length=eff_comp_len,
        seed=args.seed,
        report_to=args.report_to,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "reward_funcs": [
            equivalence_reward_func,
            format_no_think_reward_func,
            subset_compliance_reward_func,
        ],
        "args": grpo_cfg,
        "train_dataset": train_ds,
    }
    trainer_params = inspect.signature(GRPOTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = GRPOTrainer(**trainer_kwargs)
    trainer.train()

    final_adapter = args.output_dir / "grpo_adapter"
    final_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))

    summary = {
        "mode": "grpo",
        "status": "ok",
        "grpo_adapter": str(final_adapter),
        "num_prompts": len(tasks),
        "num_generations": eff_num_gen,
        "max_steps": args.max_steps,
        "load_in_4bit": load_4bit,
        "gpu_profile": profile.to_dict(),
    }
    write_json_atomic(args.output_dir / "grpo_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def _run_dry_run(
    mode: str,
    profile: Any,
    *,
    load_in_4bit: bool | None = None,
    rollout_backend: str = "auto",
) -> int:
    """Exercise the real C++20 verifier reward channels on CPU with zero GPU imports."""
    backend_info = resolve_rollout_backend(
        rollout_backend,
        vllm_available=detect_vllm_availability(),
        cuda_available=False,
        gpu_profile=profile,
        load_in_4bit=bool(profile.load_in_4bit if load_in_4bit is None else load_in_4bit),
    )
    ref_ver = verify_python_program("def sq(x):\n    return x * x\nprint(sq(9))\n", include_spasm=True)
    assert ref_ver.ok and ref_ver.spasm
    sample_tasks = [
        {"task_type": "mirror_diff", "target_spasm": ref_ver.spasm, "verify_mode": "behavioral"},
        {"task_type": "mirror_diff", "target_spasm": ref_ver.spasm, "verify_mode": "behavioral"},
        {"task_type": "spacelang_codegen", "expected_stdout": "81"},
        {"task_type": "spacelang_codegen", "expected_stdout": "81"},
        {"task_type": "spacelang_codegen", "expected_stdout": "81"},
    ]
    sample_completions = [
        "def sq(n):\n    return n ** 2\nprint(sq(9))\n",  # equivalent clean raw Python
        "<think>hidden</think>\ndef sq(x):\n    return x * x\nprint(sq(9))\n",  # think leak penalized
        "class Box:\n    pass\nprint(81)\n",  # forbidden class rejected by pyfront
        "import os\nos.system('echo 81')\n",  # blocked at SafeCppVM sandbox runtime
        "while True:\n    pass\n",  # infinite loop bounded cleanly by step_limit
    ]
    scored = compute_decomposed_rewards(sample_completions, sample_tasks, workers=1)
    raw = scored["raw_results"]
    assert raw[0]["ok"] and scored["equivalence"][0] >= 0.9 and scored["format_no_think"][0] > 0.0
    assert (not raw[1]["ok"]) and scored["format_no_think"][1] < 0.0
    assert (not raw[2]["ok"]) and scored["equivalence"][2] == 0.0
    assert (not raw[3]["ok"]) and scored["equivalence"][3] < 0.5
    assert (not raw[4]["ok"]) and scored["equivalence"][4] < 0.5
    print(
        json.dumps(
            {
                "dry_run": "ok",
                "mode": mode,
                "verifier_engine": active_vm_engine(),
                "gpu_profile": profile.to_dict(),
                "load_in_4bit": profile.load_in_4bit if load_in_4bit is None else bool(load_in_4bit),
                "rollout_backend": backend_info,
                "reward_channels": {
                    "equivalence": scored["equivalence"],
                    "format_no_think": scored["format_no_think"],
                    "subset_compliance": scored["subset_compliance"],
                    "ok_flags": [bool(r["ok"]) for r in raw],
                },
            },
            indent=2,
        )
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceLang Post-SFT Verifier Refinement (ReST^EM / GRPO)")
    parser.add_argument("--mode", choices=("rest-em", "grpo"), default="rest-em")
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter", type=Path, default=None, help="Starting SFT LoRA adapter path")
    parser.add_argument("--prompts-file", type=Path, default=Path("training/data/dataset_v1/train.jsonl"))
    parser.add_argument("--sft-anchor", type=Path, default=Path("training/data/dataset_v1/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("training/data/dataset_v1/val.jsonl"))
    parser.add_argument("--golden", type=Path, default=GOLDEN_EVAL_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("training/outputs/rl_run01"))
    parser.add_argument(
        "--gpu-profile",
        default="auto",
        choices=(
            "auto",
            "l4",
            "l4-24gb",
            "a100",
            "a100-40",
            "a100-40gb",
            "a100-80",
            "a100-80gb",
            "g4",
            "g4-96",
            "g4-96gb",
            "t4",
            "t4-16gb",
            "rtx4060",
            "rtx4060-8gb",
            "8gb",
            "cpu",
        ),
    )
    parser.add_argument(
        "--load-in-4bit",
        default="auto",
        choices=("auto", "true", "false"),
        help="4-bit QLoRA base quantization: auto = active GPU profile",
    )
    parser.add_argument(
        "--report-to",
        default="none",
        choices=("none", "wandb", "tensorboard"),
        help="Optional external tracker pass-through for online GRPO (default: none)",
    )
    parser.add_argument(
        "--rollout-backend",
        choices=ROLLOUT_BACKENDS,
        default="auto",
        help="ReST^EM rollout backend: auto prefers vLLM when installed/compatible, else HF model.generate",
    )
    parser.add_argument("--max-prompts", type=int, default=2000)
    parser.add_argument("--max-seq-length", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None, help="C++20 verifier worker processes")
    # ReST^EM options
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--k-samples", type=int, default=0, help="0 = auto from GPU profile (8 on L4/A100)")
    parser.add_argument("--sample-batch-size", type=int, default=0)
    parser.add_argument(
        "--max-prompt-tokens",
        type=int,
        default=0,
        help="Filter (never truncate) ReST^EM prompts above this token length (0 = auto: 2048 L4 / 3072 A100-40 / 4096 80-96GB)",
    )
    parser.add_argument(
        "--resume-rollouts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from incremental rest_em_round{r}_rollouts.jsonl checkpoint if present (default: True)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-per-prompt", type=int, default=2)
    parser.add_argument("--anchor-ratio", type=float, default=0.30)
    parser.add_argument("--run-sft", action="store_true", help="Automatically trigger clean re-SFT on winners")
    # Online GRPO options
    parser.add_argument("--num-generations", type=int, default=0, help="0 = auto (4 L4 / 8 A100)")
    parser.add_argument("--max-prompt-length", type=int, default=0)
    parser.add_argument("--max-completion-length", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Allow execution of custom remote Hugging Face model/tokenizer code (default: False)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Exercise C++20 reward functions on CPU")
    args = parser.parse_args(argv)

    configure_pytorch_cuda_alloc_conf()
    profile = detect_gpu_profile(args.gpu_profile)
    args.load_in_4bit_resolved = resolve_load_in_4bit(args.load_in_4bit, profile)
    if args.dry_run:
        return _run_dry_run(
            args.mode,
            profile,
            load_in_4bit=args.load_in_4bit_resolved,
            rollout_backend=args.rollout_backend,
        )
    if args.mode == "rest-em":
        return _run_rest_em(args, profile)
    return _run_online_grpo(args, profile)


if __name__ == "__main__":
    raise SystemExit(main())
