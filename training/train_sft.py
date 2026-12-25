"""Unsloth BF16 LoRA SFT trainer for SpaceLang Qwen3.5-4B (L4 / A100 / Colab G4 96 GB).

Key Run 02 design guarantees:
  - Always uses BF16 LoRA (`load_in_4bit=False`) on the language backbone ONLY
    (vision/mmproj/embed/lm_head excluded via `resolve_qwen35_language_target_modules`).
  - Strict `enable_thinking=False` chat template formatting and exact token-level
    final-assistant-only label masking (`--mask-prior-assistant-turns`, default True)
    so multi-turn `error_repair` examples never train on intentionally broken turn-1 code.
  - Qwen3.5-safe `--packing auto|on|off`: automatically selects zero-leakage
    `packing=False` + `group_by_length=True` when hybrid linear-attention layers
    (`GatedDeltaNet` / `causal_conv1d`) lack verified `cu_seqlens` boundary isolation,
    while still supporting explicit `--packing on` with resetting `position_ids` for A/B tests.
  - VRAM-adaptive compute ladder probed at constant `effective_batch_size` (targeting
    <= 80% VRAM ceiling), plus local Drive staging, host-RAM-scaled DataLoader settings,
    `telemetry.jsonl` hardware/throughput logging, and checkpoint-resume config integrity.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import heapq
import importlib.util
import inspect
import json
import os
from pathlib import Path
import math
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    GOLDEN_EVAL_PATH,
    GPUProfile,
    SystemResources,
    append_jsonl,
    configure_pytorch_cuda_alloc_conf,
    detect_gpu_profile,
    detect_optional_kernels,
    detect_system_resources,
    format_messages_qwen35,
    has_think_leak,
    iter_jsonl,
    read_host_memory_gb,
    resolve_load_in_4bit,
    resolve_qwen35_language_target_modules,
    unwrap_text_tokenizer,
    write_json_atomic,
)
from training.pretokenize import (  # noqa: E402
    AOT_MANIFEST_FILENAME,
    compute_length_stats_and_buckets,
    compute_tokenizer_fingerprint,
    validate_aot_manifest_detailed,
)

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
_HYBRID_FRAGMENTS: tuple[str, ...] = (
    "linear_attn",
    "gateddeltanet",
    "gated_delta",
    "causal_conv1d",
    "qwen3_5",
    "qwen3_next",
    "mamba",
)
_CU_SEQLENS_PARAMS: frozenset[str] = frozenset({"cu_seqlens", "cu_seq_lens_q", "seq_idx"})
_MODEL_KEYS_UNPACKED: tuple[str, ...] = ("input_ids", "attention_mask", "labels")
_MODEL_KEYS_PACKED: tuple[str, ...] = ("input_ids", "labels", "position_ids")

_TOK_STATUS_KEPT = 0
_TOK_STATUS_INVALID = 1
_TOK_STATUS_ZERO_TARGET = 2
_TOK_STATUS_TRUNCATED_TARGET = 3


# ------------------------------------------------------------------ Checkpoints & Resume


def find_checkpoints(output_dir: Path) -> list[Path]:
    """Return `checkpoint-<step>` directories sorted by ascending step number."""
    if not output_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if not child.is_dir():
            continue
        m = _CKPT_RE.match(child.name)
        if m:
            found.append((int(m.group(1)), child))
    found.sort(key=lambda pair: pair[0])
    return [p for _, p in found]


def resolve_resume_checkpoint(output_dir: Path, spec: str) -> str | None:
    """Resolve `--resume-from-checkpoint` (`auto`, `none`, or explicit path)."""
    norm = (spec or "auto").strip()
    if not norm or norm.lower() in ("none", "false", "0"):
        return None
    if norm.lower() == "auto":
        ckpts = find_checkpoints(output_dir)
        return str(ckpts[-1]) if ckpts else None
    path = Path(norm)
    return str(path) if path.is_dir() else None


def load_resume_preserved_config(
    output_dir: Path,
    resume_ckpt: str | None,
) -> dict[str, Any]:
    """Load invariant fields from prior `train_config.json` when resuming from a checkpoint."""
    if not resume_ckpt:
        return {}
    cfg_path = output_dir / "train_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        saved = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(saved, dict):
        return {}

    hp = saved.get("effective_hparams") if isinstance(saved.get("effective_hparams"), dict) else {}
    preserved: dict[str, Any] = {}
    if isinstance(hp.get("effective_batch_size"), int) and hp["effective_batch_size"] > 0:
        preserved["effective_batch_size"] = int(hp["effective_batch_size"])
    if isinstance(hp.get("max_seq_length"), int) and hp["max_seq_length"] > 0:
        preserved["max_seq_length"] = int(hp["max_seq_length"])
    if isinstance(hp.get("packing"), bool):
        preserved["packing"] = bool(hp["packing"])
    elif isinstance(saved.get("packing"), bool):
        preserved["packing"] = bool(saved["packing"])
    if isinstance(hp.get("group_by_length"), bool):
        preserved["group_by_length"] = bool(hp["group_by_length"])
    if isinstance(hp.get("mask_prior_assistant_turns"), bool):
        preserved["mask_prior_assistant_turns"] = bool(hp["mask_prior_assistant_turns"])
    if isinstance(hp.get("drop_truncated_target"), bool):
        preserved["drop_truncated_target"] = bool(hp["drop_truncated_target"])
    if isinstance(hp.get("load_in_4bit"), bool):
        preserved["load_in_4bit"] = bool(hp["load_in_4bit"])
    elif isinstance(saved.get("load_in_4bit"), bool):
        preserved["load_in_4bit"] = bool(saved["load_in_4bit"])
    return preserved


# ------------------------------------------------------------------ Tokenization, Masking & Packing


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    tok = unwrap_text_tokenizer(tokenizer)
    try:
        ids = tok.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tok.encode(text)
    return [int(x) for x in ids]


def _encode_batch_no_special(tokenizer: Any, texts: Sequence[str]) -> list[list[int]]:
    """Use batched Rust tokenization when available, falling back to per-item `.encode()`."""
    if not texts:
        return []
    tok = unwrap_text_tokenizer(tokenizer)
    if callable(tok):
        try:
            enc = tok(
                list(texts),
                add_special_tokens=False,
                padding=False,
                truncation=False,
            )
            if isinstance(enc, Mapping) and "input_ids" in enc:
                return [[int(x) for x in row] for row in enc["input_ids"]]
        except TypeError:
            pass
    return [_encode_no_special(tok, t) for t in texts]


def _init_truncation_stats() -> dict[str, int]:
    return {
        "rows_input": 0,
        "rows_kept": 0,
        "rows_dropped_invalid": 0,
        "rows_dropped_zero_target": 0,
        "rows_dropped_truncated_target": 0,
        "rows_dropped_total": 0,
    }


def _record_truncation_status(stats: dict[str, int] | None, status: int) -> None:
    if stats is None:
        return
    stats["rows_input"] = stats.get("rows_input", 0) + 1
    if status == _TOK_STATUS_KEPT:
        stats["rows_kept"] = stats.get("rows_kept", 0) + 1
    else:
        stats["rows_dropped_total"] = stats.get("rows_dropped_total", 0) + 1
        if status == _TOK_STATUS_INVALID:
            stats["rows_dropped_invalid"] = stats.get("rows_dropped_invalid", 0) + 1
        elif status == _TOK_STATUS_ZERO_TARGET:
            stats["rows_dropped_zero_target"] = stats.get("rows_dropped_zero_target", 0) + 1
        elif status == _TOK_STATUS_TRUNCATED_TARGET:
            stats["rows_dropped_truncated_target"] = stats.get("rows_dropped_truncated_target", 0) + 1


def summarize_tokenization_statuses(statuses: Sequence[int]) -> dict[str, Any]:
    """Summarize per-row tokenization status codes into exact drop counters + ratio."""
    counts = _init_truncation_stats()
    for st in statuses:
        _record_truncation_status(counts, int(st))
    total = counts["rows_input"]
    return {
        **counts,
        "dropped_ratio": round(counts["rows_dropped_total"] / total, 4) if total > 0 else 0.0,
    }


def finalize_tokenized_dataset(ds: Any) -> tuple[Any, dict[str, Any]]:
    """Tally `_status` counters in C++ PyArrow (or pure Python) and drop non-kept rows + `_status`."""
    # 1. Pure-Python dict-of-lists path (CPU tests or fallback).
    if isinstance(ds, Mapping):
        statuses = [int(x) for x in ds.get("_status", [])]
        summary = summarize_tokenization_statuses(statuses)
        keep_idx = [i for i, st in enumerate(statuses) if st == _TOK_STATUS_KEPT]
        filtered = {
            k: [v[i] for i in keep_idx]
            for k, v in ds.items()
            if k != "_status"
        }
        return filtered, summary

    # 2. Hugging Face Arrow Dataset fast path.
    col_names = list(getattr(ds, "column_names", []) or [])
    if "_status" not in col_names:
        n = len(ds)
        return ds, {
            "rows_input": n,
            "rows_kept": n,
            "rows_dropped_invalid": 0,
            "rows_dropped_zero_target": 0,
            "rows_dropped_truncated_target": 0,
            "rows_dropped_total": 0,
            "dropped_ratio": 0.0,
        }

    try:
        import pyarrow.compute as pc  # type: ignore[import-not-found]

        status_col = ds.data.column("_status")
        vc = pc.value_counts(status_col)
        counts = _init_truncation_stats()
        counts["rows_input"] = len(status_col)
        for item in vc.to_pylist():
            val = int(item["values"])
            cnt = int(item["counts"])
            if val == _TOK_STATUS_KEPT:
                counts["rows_kept"] += cnt
            else:
                counts["rows_dropped_total"] += cnt
                if val == _TOK_STATUS_INVALID:
                    counts["rows_dropped_invalid"] += cnt
                elif val == _TOK_STATUS_ZERO_TARGET:
                    counts["rows_dropped_zero_target"] += cnt
                elif val == _TOK_STATUS_TRUNCATED_TARGET:
                    counts["rows_dropped_truncated_target"] += cnt
        total = counts["rows_input"]
        summary: dict[str, Any] = {
            **counts,
            "dropped_ratio": round(counts["rows_dropped_total"] / total, 4) if total > 0 else 0.0,
        }
        if counts["rows_dropped_total"] == 0:
            return ds.remove_columns(["_status"]), summary
        keep_indices = pc.indices_nonzero(pc.equal(status_col, _TOK_STATUS_KEPT)).to_pylist()
        return ds.select(keep_indices).remove_columns(["_status"]), summary
    except Exception:  # noqa: BLE001
        statuses = [int(x) for x in ds["_status"]]
        summary = summarize_tokenization_statuses(statuses)
        if summary["rows_dropped_total"] == 0:
            return ds.remove_columns(["_status"]), summary
        keep_indices = [i for i, st in enumerate(statuses) if st == _TOK_STATUS_KEPT]
        return ds.select(keep_indices).remove_columns(["_status"]), summary


def tokenize_and_mask_batch(
    tokenizer: Any,
    batch_messages: Sequence[Any],
    *,
    max_seq_length: int,
    mask_prior_assistant_turns: bool = True,
    drop_truncated_target: bool = True,
    include_status: bool = False,
    stats: dict[str, int] | None = None,
) -> dict[str, list[Any]]:
    """Batched equivalent of `tokenize_and_mask_conversation` (bit-for-bit identical output).

    Formats all conversations & prompt prefixes in a batch and encodes them in two batched
    Rust tokenizer calls. By default (`drop_truncated_target=True`), drops any row whose
    final assistant target + EOS overflows `max_seq_length` rather than supervising on a
    mid-answer truncation.
    """
    n_in = len(batch_messages)
    valid_convs: list[tuple[int, list[dict[str, str]], list[int]]] = []
    full_texts: list[str] = []
    span_texts: list[str] = []
    # Each span entry: `(conv_slot, prefix_idx, upto_idx_or_none, is_final_turn)`
    span_refs: list[tuple[int, int, int | None, bool]] = []
    statuses = [_TOK_STATUS_INVALID] * n_in

    for raw_idx, raw_msgs in enumerate(batch_messages):
        if not isinstance(raw_msgs, (list, tuple)) or len(raw_msgs) < 2:
            continue
        msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in raw_msgs]
        if msg_list[-1]["role"] != "assistant":
            continue
        assistant_indices = [i for i, m in enumerate(msg_list) if m["role"] == "assistant"]
        if not assistant_indices:
            continue
        final_asst_idx = assistant_indices[-1]
        target_indices = [final_asst_idx] if mask_prior_assistant_turns else assistant_indices

        conv_slot = len(valid_convs)
        valid_convs.append((raw_idx, msg_list, target_indices))
        full_texts.append(
            format_messages_qwen35(
                tokenizer,
                msg_list,
                add_generation_prompt=False,
                enable_thinking=False,
            )
        )
        for idx in target_indices:
            prefix_i = len(span_texts)
            span_texts.append(
                format_messages_qwen35(
                    tokenizer,
                    msg_list[:idx],
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )
            upto_i: int | None = None
            if idx != len(msg_list) - 1:
                upto_i = len(span_texts)
                span_texts.append(
                    format_messages_qwen35(
                        tokenizer,
                        msg_list[: idx + 1],
                        add_generation_prompt=False,
                        enable_thinking=False,
                    )
                )
            span_refs.append((conv_slot, prefix_i, upto_i, idx == final_asst_idx))

    if not valid_convs:
        for st in statuses:
            _record_truncation_status(stats, st)
        if include_status:
            return {
                "input_ids": [[] for _ in range(n_in)],
                "labels": [[] for _ in range(n_in)],
                "attention_mask": [[] for _ in range(n_in)],
                "length": [0] * n_in,
                "_status": statuses,
            }
        return {"input_ids": [], "labels": [], "attention_mask": [], "length": []}

    full_ids_batch = _encode_batch_no_special(tokenizer, full_texts)
    span_ids_batch = _encode_batch_no_special(tokenizer, span_texts)

    # Group span descriptors by conv_slot.
    spans_by_conv: list[list[tuple[int, int | None, bool]]] = [[] for _ in range(len(valid_convs))]
    for conv_slot, prefix_i, upto_i, is_final in span_refs:
        spans_by_conv[conv_slot].append((prefix_i, upto_i, is_final))

    kept_by_raw: dict[int, tuple[list[int], list[int]]] = {}

    for conv_slot, full_ids in enumerate(full_ids_batch):
        raw_idx = valid_convs[conv_slot][0]
        if not full_ids:
            statuses[raw_idx] = _TOK_STATUS_INVALID
            continue
        labels = [-100] * len(full_ids)
        final_target_start = len(full_ids)
        for prefix_i, upto_i, is_final in spans_by_conv[conv_slot]:
            start = _common_prefix_len(full_ids, span_ids_batch[prefix_i])
            if is_final:
                final_target_start = start
            end = len(full_ids) if upto_i is None else _common_prefix_len(full_ids, span_ids_batch[upto_i])
            for pos in range(start, min(end, len(full_ids))):
                labels[pos] = full_ids[pos]

        if max_seq_length > 0 and len(full_ids) > max_seq_length:
            if final_target_start >= max_seq_length:
                statuses[raw_idx] = _TOK_STATUS_ZERO_TARGET
                continue
            if drop_truncated_target:
                statuses[raw_idx] = _TOK_STATUS_TRUNCATED_TARGET
                continue
            full_ids = full_ids[:max_seq_length]
            labels = labels[:max_seq_length]

        if not any(lbl != -100 for lbl in labels):
            statuses[raw_idx] = _TOK_STATUS_ZERO_TARGET
            continue

        statuses[raw_idx] = _TOK_STATUS_KEPT
        kept_by_raw[raw_idx] = (full_ids, labels)

    for st in statuses:
        _record_truncation_status(stats, st)

    out_ids: list[list[int]] = []
    out_labels: list[list[int]] = []
    out_mask: list[list[int]] = []
    out_len: list[int] = []

    if include_status:
        for raw_idx in range(n_in):
            pair = kept_by_raw.get(raw_idx)
            if pair is None:
                out_ids.append([])
                out_labels.append([])
                out_mask.append([])
                out_len.append(0)
            else:
                f_ids, f_lbls = pair
                out_ids.append(f_ids)
                out_labels.append(f_lbls)
                out_mask.append([1] * len(f_ids))
                out_len.append(len(f_ids))
        return {
            "input_ids": out_ids,
            "labels": out_labels,
            "attention_mask": out_mask,
            "length": out_len,
            "_status": statuses,
        }

    for raw_idx in range(n_in):
        pair = kept_by_raw.get(raw_idx)
        if pair is None:
            continue
        f_ids, f_lbls = pair
        out_ids.append(f_ids)
        out_labels.append(f_lbls)
        out_mask.append([1] * len(f_ids))
        out_len.append(len(f_ids))

    return {
        "input_ids": out_ids,
        "labels": out_labels,
        "attention_mask": out_mask,
        "length": out_len,
    }


def _map_tokenize_batch(
    batch: Mapping[str, Any],
    *,
    tokenizer: Any,
    max_seq_length: int,
    mask_prior_assistant_turns: bool,
    drop_truncated_target: bool = True,
    include_status: bool = False,
) -> dict[str, list[Any]]:
    """Top-level picklable adapter for `datasets.Dataset.map(batched=True, num_proc=...)`."""
    return tokenize_and_mask_batch(
        tokenizer,
        batch.get("messages") or [],
        max_seq_length=max_seq_length,
        mask_prior_assistant_turns=mask_prior_assistant_turns,
        drop_truncated_target=drop_truncated_target,
        include_status=include_status,
    )


def detect_kernel_availability() -> dict[str, bool]:
    """Non-blocking spec check for optional CUDA kernels (zero imports, zero source builds)."""
    return detect_optional_kernels()


def tokenize_and_mask_conversation(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    max_seq_length: int,
    mask_prior_assistant_turns: bool = True,
    drop_truncated_target: bool = True,
    stats: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    """Tokenize a Qwen3.5 non-thinking conversation with exact assistant-only label masking.

    When `mask_prior_assistant_turns=True` (default), masks ALL system/user turns AND
    any earlier assistant turns (e.g. intentionally broken turn-1 code in `error_repair`)
    with `-100`, computing loss strictly on the final verified assistant turn + EOS.
    When `drop_truncated_target=True` (default), drops rows whose final assistant target
    (including EOS) overflows `max_seq_length` instead of supervising on partial answers.
    """
    msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    if len(msg_list) < 2 or msg_list[-1]["role"] != "assistant":
        _record_truncation_status(stats, _TOK_STATUS_INVALID)
        return None

    full_text = format_messages_qwen35(
        tokenizer,
        msg_list,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    full_ids = _encode_no_special(tokenizer, full_text)
    if not full_ids:
        _record_truncation_status(stats, _TOK_STATUS_INVALID)
        return None

    labels = [-100] * len(full_ids)
    assistant_indices = [i for i, m in enumerate(msg_list) if m["role"] == "assistant"]
    final_asst_idx = assistant_indices[-1]
    target_indices = [final_asst_idx] if mask_prior_assistant_turns else assistant_indices
    final_target_start = len(full_ids)

    for idx in target_indices:
        prefix_text = format_messages_qwen35(
            tokenizer,
            msg_list[:idx],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prefix_ids = _encode_no_special(tokenizer, prefix_text)
        start = _common_prefix_len(full_ids, prefix_ids)
        if idx == final_asst_idx:
            final_target_start = start

        if idx == len(msg_list) - 1:
            end = len(full_ids)
        else:
            upto_text = format_messages_qwen35(
                tokenizer,
                msg_list[: idx + 1],
                add_generation_prompt=False,
                enable_thinking=False,
            )
            upto_ids = _encode_no_special(tokenizer, upto_text)
            end = _common_prefix_len(full_ids, upto_ids)

        for pos in range(start, min(end, len(full_ids))):
            labels[pos] = full_ids[pos]

    if max_seq_length > 0 and len(full_ids) > max_seq_length:
        if final_target_start >= max_seq_length:
            _record_truncation_status(stats, _TOK_STATUS_ZERO_TARGET)
            return None
        if drop_truncated_target:
            _record_truncation_status(stats, _TOK_STATUS_TRUNCATED_TARGET)
            return None
        full_ids = full_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    if not any(lbl != -100 for lbl in labels):
        _record_truncation_status(stats, _TOK_STATUS_ZERO_TARGET)
        return None

    _record_truncation_status(stats, _TOK_STATUS_KEPT)
    return {
        "input_ids": full_ids,
        "labels": labels,
        "attention_mask": [1] * len(full_ids),
        "length": len(full_ids),
    }


def pack_tokenized_examples(
    examples: Sequence[Mapping[str, Any]],
    *,
    max_seq_length: int,
) -> list[dict[str, Any]]:
    """Bin-pack tokenized examples without splitting any example across bin boundaries.

    Produces resetting `position_ids` (`0..len_i-1` per packed document) and omits
    `attention_mask` so `transformers` SDPA / FA2 builds block-diagonal causal masks.
    """
    if not examples:
        return []
    cap = max(1, int(max_seq_length))
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]), reverse=True)

    # Min-heap of `(used_len, bin_idx)` for O(N log N) high-utilization packing.
    heap: list[tuple[int, int]] = []
    bins: list[list[Mapping[str, Any]]] = []

    for idx in order:
        ex = examples[idx]
        ex_len = len(ex["input_ids"])
        if ex_len == 0:
            continue
        if heap and heap[0][0] + ex_len <= cap:
            used, bin_idx = heapq.heappop(heap)
            bins[bin_idx].append(ex)
            heapq.heappush(heap, (used + ex_len, bin_idx))
        else:
            bin_idx = len(bins)
            bins.append([ex])
            if ex_len < cap:
                heapq.heappush(heap, (ex_len, bin_idx))

    packed: list[dict[str, Any]] = []
    for bucket in bins:
        p_ids: list[int] = []
        p_labels: list[int] = []
        p_pos: list[int] = []
        for ex in bucket:
            ids = ex["input_ids"]
            lbls = ex["labels"]
            p_ids.extend(ids)
            p_labels.extend(lbls)
            p_pos.extend(range(len(ids)))
        packed.append(
            {
                "input_ids": p_ids,
                "labels": p_labels,
                "position_ids": p_pos,
                "length": len(p_ids),
            }
        )
    return packed


class AssistantOnlyCollator:
    """Strict key-whitelisting dynamic-pad collator for unpacked and packed SFT batches.

    Strips helper columns (`length`, metadata, etc.) before `model.forward()` so
    `group_by_length=True` never leaks unexpected kwargs into the model.
    """

    def __init__(
        self,
        *,
        pad_token_id: int,
        packed: bool = False,
        pad_to_multiple_of: int = 64,
        return_tensors: str = "pt",
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.packed = bool(packed)
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))
        self.return_tensors = return_tensors

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not features:
            return {}
        max_len = max(len(f["input_ids"]) for f in features)
        mult = self.pad_to_multiple_of
        if mult > 1 and (max_len % mult) != 0:
            max_len = ((max_len + mult - 1) // mult) * mult

        batch_ids: list[list[int]] = []
        batch_labels: list[list[int]] = []
        batch_mask: list[list[int]] = []
        batch_pos: list[list[int]] = []

        for f in features:
            ids = [int(x) for x in f["input_ids"]]
            lbls = [int(x) for x in f["labels"]]
            pad_n = max_len - len(ids)
            batch_ids.append(ids + [self.pad_token_id] * pad_n)
            batch_labels.append(lbls + [-100] * pad_n)
            if self.packed:
                raw_pos = f.get("position_ids")
                pos = [int(x) for x in raw_pos] if raw_pos is not None else list(range(len(ids)))
                batch_pos.append(pos + [0] * pad_n)
            else:
                raw_mask = f.get("attention_mask")
                mask = [int(x) for x in raw_mask] if raw_mask is not None else [1] * len(ids)
                batch_mask.append(mask + [0] * pad_n)

        if self.packed:
            out: dict[str, Any] = {
                "input_ids": batch_ids,
                "labels": batch_labels,
                "position_ids": batch_pos,
            }
        else:
            out = {
                "input_ids": batch_ids,
                "attention_mask": batch_mask,
                "labels": batch_labels,
            }

        if self.return_tensors == "pt":
            import torch  # type: ignore[import-not-found]

            return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}
        return out


# ------------------------------------------------------------------ Hybrid Packing & Adaptive VRAM


def detect_hybrid_linear_attention(model: Any) -> dict[str, Any]:
    """Inspect a model for Qwen3.5-style hybrid linear-attention (`GatedDeltaNet`/`causal_conv1d`)."""
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "") or "").lower()
    attn_impl = str(getattr(cfg, "_attn_implementation", "") or "").lower()
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types is None and cfg is not None and hasattr(cfg, "text_config"):
        layer_types = getattr(cfg.text_config, "layer_types", None)

    is_hybrid = any(frag in model_type for frag in _HYBRID_FRAGMENTS)
    if isinstance(layer_types, (list, tuple)) and any("linear" in str(t).lower() for t in layer_types):
        is_hybrid = True

    linear_modules: list[Any] = []
    if hasattr(model, "named_modules"):
        for name, mod in model.named_modules():
            low = name.lower()
            cls_low = type(mod).__name__.lower()
            if any(frag in low or frag in cls_low for frag in _HYBRID_FRAGMENTS):
                is_hybrid = True
                if "linear_attn" in low or "gateddeltanet" in cls_low:
                    linear_modules.append(mod)

    supports_cu_seqlens = False
    if linear_modules:
        try:
            params = inspect.signature(linear_modules[0].forward).parameters
            supports_cu_seqlens = bool(_CU_SEQLENS_PARAMS.intersection(params.keys()))
        except (TypeError, ValueError):
            supports_cu_seqlens = False

    return {
        "model_type": model_type,
        "attn_implementation": attn_impl or "sdpa",
        "is_hybrid_linear_attention": is_hybrid,
        "supports_packed_cu_seqlens": supports_cu_seqlens and attn_impl == "flash_attention_2",
    }


def resolve_packing_mode(
    requested: str,
    *,
    hybrid_info: Mapping[str, Any],
    group_by_length_requested: bool = True,
) -> dict[str, Any]:
    """Resolve `--packing auto|on|off` conservatively until collator mask isolation is verified.

    `AssistantOnlyCollator` emits resetting `position_ids` without explicit `cu_seqlens` or
    4D block-diagonal attention masks. Therefore `--packing auto` defaults to unpacked
    (`packing=False`, `group_by_length=True`) across both hybrid linear-attention and standard
    attention paths, while `--packing on` remains available as an explicit override with warning.
    """
    req = (requested or "auto").strip().lower()
    is_hybrid = bool(hybrid_info.get("is_hybrid_linear_attention", False))

    if req == "off":
        return {
            "packing": False,
            "group_by_length": bool(group_by_length_requested),
            "reason": "explicit_off",
            "warning": None,
        }
    if req == "on":
        if is_hybrid:
            warn = (
                "Hybrid linear-attention (GatedDeltaNet/causal_conv1d) detected and collator does "
                "not pass explicit cu_seqlens/block-diagonal masks; packing=True is enabled by "
                "explicit --packing on override."
            )
        else:
            warn = (
                "Collator emits resetting position_ids without explicit cu_seqlens or 4D "
                "block-diagonal attention masks; packing=True is enabled by explicit --packing on override."
            )
        return {
            "packing": True,
            "group_by_length": False,
            "reason": "explicit_on",
            "warning": warn,
        }
    # auto — conservative unpacked default across all attention architectures.
    reason = (
        "auto_disabled_for_hybrid_linear_attention_sdpa_using_group_by_length"
        if is_hybrid
        else "auto_unpacked_group_by_length_until_verified_mask_isolation"
    )
    return {
        "packing": False,
        "group_by_length": bool(group_by_length_requested),
        "reason": reason,
        "warning": None,
    }


def _divisors_desc(n: int, *, max_val: int) -> list[int]:
    return [d for d in range(min(n, max_val), 0, -1) if n % d == 0]


def build_compute_candidates(
    *,
    effective_batch_size: int,
    profile: GPUProfile,
    max_seq_length: int,
    explicit_batch_size: int = 0,
    explicit_grad_accum: int = 0,
    explicit_optim: str = "auto",
    explicit_grad_ckpt: str = "auto",
) -> list[dict[str, Any]]:
    """Build a throughput-tiered compute ladder preserving `effective_batch_size`.

    Ranks high micro-batch parallelism (`bs >= 4`) with `grad_ckpt="unsloth"` ahead of
    kernel-launch-bound `bs=1/2` with `grad_ckpt="none"`, reserving `bs=1` strictly as
    a last-resort OOM fallback.
    """
    del max_seq_length
    eff_total = max(1, int(effective_batch_size))
    if explicit_batch_size > 0 and explicit_grad_accum > 0:
        bs_options = [explicit_batch_size]
        eff_total = explicit_batch_size * explicit_grad_accum
    elif explicit_batch_size > 0:
        bs_options = [explicit_batch_size]
        eff_total = max(explicit_batch_size, eff_total)
    else:
        if profile.vram_gb >= 90.0:
            max_bs = min(eff_total, 32)
        elif profile.vram_gb >= 70.0:
            max_bs = min(eff_total, 16)
        elif profile.vram_gb >= 34.0:
            max_bs = min(eff_total, 8)
        elif profile.vram_gb >= 16.0:
            max_bs = min(eff_total, 4)
        else:
            max_bs = min(eff_total, max(1, profile.sft_batch_size))
        bs_options = _divisors_desc(eff_total, max_val=max_bs) or [1]

    allow_none_ckpt = explicit_grad_ckpt == "none" or (explicit_grad_ckpt == "auto" and profile.vram_gb >= 34.0)
    allow_unsloth_ckpt = explicit_grad_ckpt != "none"

    if explicit_optim != "auto":
        optim_modes = [explicit_optim]
    elif profile.vram_gb >= 34.0:
        optim_modes = ["adamw_torch_fused", "adamw_8bit"]
    else:
        optim_modes = ["adamw_8bit"]

    high_bs = [b for b in bs_options if b >= 4]
    med_bs = [b for b in bs_options if b == 2]
    low_bs = [b for b in bs_options if b == 1]

    candidates: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str, str]] = set()

    def _emit(bs_list: Sequence[int], ckpt: str, opt: str) -> None:
        for bs in bs_list:
            ga = (
                explicit_grad_accum
                if (explicit_batch_size > 0 and explicit_grad_accum > 0)
                else max(1, eff_total // bs)
            )
            if bs * ga != eff_total and not (explicit_batch_size > 0):
                continue
            key = (bs, ga, ckpt, opt)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(
                {
                    "per_device_train_batch_size": bs,
                    "gradient_accumulation_steps": ga,
                    "effective_batch_size": bs * ga,
                    "gradient_checkpointing": ckpt,
                    "optim": opt,
                }
            )

    primary_opt = optim_modes[0]
    secondary_opts = optim_modes[1:]

    # Tier 1: High micro-batch (bs >= 4), grad_ckpt="none", fastest optimizer.
    if allow_none_ckpt:
        _emit(high_bs, "none", primary_opt)
        if explicit_grad_ckpt == "none":
            for opt in secondary_opts:
                _emit(high_bs, "none", opt)

    # Tier 2: High micro-batch (bs >= 4), grad_ckpt="unsloth", fastest optimizer.
    if allow_unsloth_ckpt:
        _emit(high_bs, "unsloth", primary_opt)

    # Tier 3: High micro-batch + secondary optim, then medium micro-batch (bs == 2) with unsloth.
    if allow_unsloth_ckpt:
        for opt in secondary_opts:
            _emit(high_bs, "unsloth", opt)
        for opt in optim_modes:
            _emit(med_bs, "unsloth", opt)

    # Explicit `--grad-ckpt none` fallback for bs == 2 / bs == 1 only when explicitly requested.
    if explicit_grad_ckpt == "none":
        for opt in optim_modes:
            _emit(med_bs, "none", opt)
            _emit(low_bs, "none", opt)

    # Tier 4: Last-resort OOM floor (bs == 1 with unsloth).
    if allow_unsloth_ckpt:
        for opt in optim_modes:
            _emit(low_bs, "unsloth", opt)

    if not candidates:
        candidates.append(
            {
                "per_device_train_batch_size": profile.sft_batch_size,
                "gradient_accumulation_steps": profile.sft_grad_accum,
                "effective_batch_size": profile.sft_batch_size * profile.sft_grad_accum,
                "gradient_checkpointing": "unsloth",
                "optim": "adamw_8bit",
            }
        )
    return candidates


# ------------------------------------------------------------------ Lossless Efficiency Helpers


def resolve_eval_batch_size(
    train_batch_size: int,
    profile: GPUProfile,
    *,
    multiplier: int = 2,
    max_batch_size: int = 64,
) -> int:
    """Auto-size eval micro-batch upward (no backward activations) within a safe cap."""
    train_bs = max(1, int(train_batch_size))
    base = max(1, int(getattr(profile, "eval_batch_size", 1)))
    candidate = max(base, train_bs * max(1, int(multiplier)))
    cap = max(base, int(max_batch_size))
    return int(min(candidate, cap))


def configure_tf32(torch_module: Any, *, enabled: bool, bf16_capable: bool) -> bool:
    """Enable TF32 matmul/cuDNN on Ampere+ BF16-capable GPUs; no-op when disabled."""
    if not enabled or not bf16_capable:
        return False
    try:
        torch_module.backends.cuda.matmul.allow_tf32 = True
        torch_module.backends.cudnn.allow_tf32 = True
        return True
    except Exception:  # noqa: BLE001
        return False


def normalize_profile_steps(value: int | None) -> int:
    try:
        steps = int(value or 0)
    except (TypeError, ValueError):
        steps = 0
    return max(0, steps)


def _profile_attr(event: Any, *names: str) -> Any:
    if isinstance(event, Mapping):
        for name in names:
            if name in event:
                return event[name]
        return None
    for name in names:
        if hasattr(event, name):
            return getattr(event, name)
    return None


def summarize_cuda_profile_key_averages(key_averages: Iterable[Any], *, top_n: int = 15) -> dict[str, Any]:
    n = max(1, int(top_n))
    kernels: list[dict[str, Any]] = []
    total_us = 0.0
    for event in key_averages:
        raw_time = _profile_attr(event, "self_device_time_total", "self_cuda_time_total", "cuda_time_total")
        if raw_time is None:
            continue
        try:
            cuda_us = float(raw_time)
        except (TypeError, ValueError):
            continue
        if cuda_us <= 0.0:
            continue
        raw_count = _profile_attr(event, "count") or 1
        try:
            count = int(raw_count)
        except (TypeError, ValueError):
            count = 1
        name = _profile_attr(event, "key", "name") or "<unknown>"
        total_us += cuda_us
        kernels.append(
            {
                "name": str(name),
                "cuda_time_us": round(cuda_us, 3),
                "cuda_time_ms": round(cuda_us / 1000.0, 3),
                "count": count,
            }
        )
    kernels.sort(key=lambda item: (-float(item["cuda_time_us"]), str(item["name"])))
    return {
        "top_n": n,
        "total_cuda_time_us": round(total_us, 3),
        "total_cuda_time_ms": round(total_us / 1000.0, 3),
        "kernels": kernels[:n],
    }


def write_cuda_profile_top15(output_path: Path, key_averages: Iterable[Any], *, top_n: int = 15) -> dict[str, Any]:
    summary = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        **summarize_cuda_profile_key_averages(key_averages, top_n=top_n),
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, summary)
    return summary


def _build_cuda_profile_callback(
    TrainerCallback: Any,
    profiler_obj: Any,
    output_path: Path,
    profile_steps: int,
) -> Any:
    steps_limit = normalize_profile_steps(profile_steps)

    class _CudaProfileCallback(TrainerCallback):
        def __init__(self) -> None:
            self.steps = 0
            self.finished = False
            self.summary: dict[str, Any] | None = None
            self.error: str | None = None

        def finish(self) -> dict[str, Any] | None:
            if self.finished:
                return self.summary
            self.finished = True
            try:
                profiler_obj.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)[:200]
            try:
                self.summary = write_cuda_profile_top15(output_path, profiler_obj.key_averages(), top_n=15)
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)[:200]
            return self.summary

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            del args, state, kwargs
            self.steps += 1
            if steps_limit > 0 and self.steps >= steps_limit:
                self.finish()
            return control

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            del args, state, kwargs
            if steps_limit > 0:
                self.finish()
            return control

    return _CudaProfileCallback()


def plan_checkpoint_io(
    output_dir: Path,
    fast_stage_dir: str | Path,
    *,
    local_first: bool = True,
    is_remote_fn: Callable[[Path], bool] | None = None,
) -> dict[str, Any]:
    """Plan local-NVMe-first checkpointing + background sync for remote/Drive output dirs."""
    remote = Path(output_dir)
    is_remote = is_remote_fn or _is_remote_or_drive_path
    plan: dict[str, Any] = {
        "local_first": bool(local_first),
        "enabled": False,
        "reason": None,
        "remote_output_dir": str(remote),
        "trainer_dir": str(remote),
        "sync_dir": None,
    }
    if not local_first:
        plan["reason"] = "disabled_by_flag"
        return plan
    if not is_remote(remote):
        plan["reason"] = "output_dir_is_local"
        return plan
    try:
        stage_root = Path(fast_stage_dir) / "spacelang_sft_checkpoints"
        key = hashlib.sha256(str(remote.resolve()).encode("utf-8")).hexdigest()[:12]
        trainer_dir = stage_root / key
        probe = stage_root
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free_gb = shutil.disk_usage(probe).free / (1024**3)
        if free_gb < 2.0:
            plan["reason"] = "local_stage_low_disk"
            return plan
        plan.update(
            {
                "enabled": True,
                "reason": "remote_output_dir",
                "trainer_dir": str(trainer_dir),
                "sync_dir": str(remote),
            }
        )
    except OSError:
        plan["reason"] = "local_stage_unavailable"
    return plan


CHECKPOINT_COMPLETE_MARKER = ".spacelang_ckpt_complete"


def _write_checkpoint_complete_marker(ckpt_dir: Path, *, source: str) -> None:
    marker = ckpt_dir / CHECKPOINT_COMPLETE_MARKER
    payload = {
        "schema_version": 1,
        "complete": True,
        "source": str(source),
        "written_utc": datetime.now(timezone.utc).isoformat(),
    }
    marker.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")


def _has_checkpoint_complete_marker(ckpt_dir: Path) -> bool:
    return (ckpt_dir / CHECKPOINT_COMPLETE_MARKER).is_file()


def _is_valid_checkpoint_dir(ckpt_dir: Path, *, require_marker: bool = False) -> bool:
    if not ckpt_dir.is_dir():
        return False
    if _has_checkpoint_complete_marker(ckpt_dir):
        return True
    if require_marker:
        return False
    state_path = ckpt_dir / "trainer_state.json"
    if not state_path.is_file():
        return False
    try:
        data = json.loads(state_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict)


def _atomic_swap_entry(tmp: Path, dst: Path) -> None:
    """Replace `dst` with `tmp` safely without deleting prior valid `dst` before swap succeeds."""
    if not dst.exists():
        os.replace(tmp, dst)
        return
    backup = dst.with_name(f".{dst.name}.bak.{os.getpid()}.{threading.get_ident()}")
    if backup.exists():
        if backup.is_dir():
            shutil.rmtree(backup, ignore_errors=True)
        else:
            backup.unlink(missing_ok=True)
    os.replace(dst, backup)
    try:
        os.replace(tmp, dst)
    except Exception:
        try:
            os.replace(backup, dst)
        except OSError:
            pass
        raise
    if backup.is_dir():
        shutil.rmtree(backup, ignore_errors=True)
    else:
        backup.unlink(missing_ok=True)


_STALE_SYNC_ARTIFACT_RE = re.compile(r"^\.(.+)\.(tmp|bak)\.(\d+)\.(\d+)$")
DEFAULT_STALE_SYNC_MIN_AGE_SECONDS = 300.0


def _pid_is_alive(pid: int) -> bool:
    """Return True if process `pid` appears to be alive on the local host."""
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        if pid > 0xFFFFFFFF:
            return False
        try:
            import ctypes
            import ctypes.wintypes as wt

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
            k32.OpenProcess.restype = wt.HANDLE
            k32.GetExitCodeProcess.argtypes = [wt.HANDLE, ctypes.POINTER(wt.DWORD)]
            k32.GetExitCodeProcess.restype = wt.BOOL
            k32.CloseHandle.argtypes = [wt.HANDLE]
            k32.CloseHandle.restype = wt.BOOL

            # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000; ERROR_ACCESS_DENIED = 5; STILL_ACTIVE = 259
            handle = k32.OpenProcess(0x1000, False, int(pid))
            if not handle:
                return ctypes.get_last_error() == 5
            try:
                exit_code = wt.DWORD(0)
                if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return True
                return int(exit_code.value) == 259
            finally:
                k32.CloseHandle(handle)
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OSError, OverflowError):
        return False


def _entry_latest_mtime(entry: Path) -> float | None:
    """Return latest mtime across `entry` (and nested files if a non-symlink directory), or None on error."""
    try:
        st = entry.lstat()
    except OSError:
        return None
    latest = float(st.st_mtime)
    if entry.is_dir() and not entry.is_symlink():
        stack = [entry]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for child in it:
                        try:
                            cst = child.stat(follow_symlinks=False)
                            if cst.st_mtime > latest:
                                latest = float(cst.st_mtime)
                            if child.is_dir(follow_symlinks=False):
                                stack.append(Path(child.path))
                        except OSError:
                            continue
            except OSError:
                continue
    return latest


def cleanup_stale_sync_artifacts(
    directory: Path,
    *,
    active_pids: set[int] | None = None,
    min_age_seconds: float = DEFAULT_STALE_SYNC_MIN_AGE_SECONDS,
    now: float | None = None,
) -> dict[str, int]:
    """Safely remove stale `.tmp.*`/`.bak.*` sync artifacts and recover orphaned valid backups.

    Preserves artifacts tagged with a live local PID or modified within `min_age_seconds`
    (default 5 minutes) so concurrent local or shared-filesystem sync writers are never disrupted.
    """
    removed = 0
    restored = 0
    target_dir = Path(directory)
    if not target_dir.is_dir():
        return {"removed": 0, "restored": 0}
    skip_pids = {os.getpid()} if active_pids is None else set(active_pids)
    cur_now = time.time() if now is None else float(now)
    grace = max(0.0, float(min_age_seconds))
    try:
        entries = list(target_dir.iterdir())
    except OSError:
        return {"removed": 0, "restored": 0}
    for entry in entries:
        m = _STALE_SYNC_ARTIFACT_RE.match(entry.name)
        if not m:
            continue
        base_name, kind, pid_s, _tid_s = m.groups()
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        if pid in skip_pids or _pid_is_alive(pid):
            continue
        if grace > 0.0:
            latest_mtime = _entry_latest_mtime(entry)
            if latest_mtime is None or (cur_now - latest_mtime) < grace:
                continue
        if entry.is_symlink():
            try:
                entry.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
            continue
        if kind == "bak":
            dst = target_dir / base_name
            if not dst.exists():
                can_restore = entry.is_file() or (entry.is_dir() and _is_valid_checkpoint_dir(entry))
                if can_restore:
                    try:
                        os.replace(entry, dst)
                        restored += 1
                        continue
                    except OSError:
                        pass
        try:
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return {"removed": removed, "restored": restored}


def make_preemption_signal_handler(
    preempted_signals: list[int] | None = None,
    *,
    flushing_event: threading.Event | None = None,
) -> Callable[[int, Any], None]:
    """Return a lock-free preemption signal handler that defers flush to the main-thread `finally`.

    Once ``flushing_event`` is set during final checkpoint drain, repeated ``SIGTERM`` signals
    are recorded without raising a second ``KeyboardInterrupt`` that would abort the flush.
    """
    sigterm = getattr(signal, "SIGTERM", None)

    def _handler(signum: int, frame: Any) -> None:
        del frame
        if preempted_signals is not None:
            preempted_signals.append(int(signum))
        if (
            flushing_event is not None
            and flushing_event.is_set()
            and sigterm is not None
            and signum == sigterm
        ):
            return
        raise KeyboardInterrupt

    return _handler


def _checkpoint_step(path: Path) -> int:
    m = _CKPT_RE.match(path.name)
    return int(m.group(1)) if m else -1


def resolve_local_first_resume(
    output_dir: Path,
    trainer_dir: Path,
    spec: str,
) -> tuple[str | None, dict[str, Any]]:
    """Resolve the checkpoint for trainer.train, staging remote checkpoints into local NVMe."""
    norm = (spec or "auto").strip()
    info: dict[str, Any] = {
        "spec": norm,
        "source": None,
        "staged": False,
        "restaged_incomplete": False,
    }
    if not norm or norm.lower() in ("none", "false", "0"):
        return None, info
    trainer_dir = Path(trainer_dir)
    trainer_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_sync_artifacts(trainer_dir)
    chosen: Path | None = None
    if norm.lower() == "auto":
        remote_candidates = [c for c in find_checkpoints(Path(output_dir)) if _is_valid_checkpoint_dir(c)]
        local_candidates = [c for c in find_checkpoints(trainer_dir) if _is_valid_checkpoint_dir(c)]
        candidates = remote_candidates + local_candidates
        if candidates:
            chosen = max(candidates, key=_checkpoint_step)
    else:
        explicit = Path(norm)
        if explicit.is_dir():
            chosen = explicit
    if chosen is None:
        return None, info
    try:
        in_local = chosen.parent.resolve() == trainer_dir.resolve()
    except OSError:
        in_local = False
    if in_local:
        info["source"] = str(chosen)
        return str(chosen), info
    dest = trainer_dir / chosen.name
    needs_stage = not dest.is_dir() or not _has_checkpoint_complete_marker(dest)
    if needs_stage:
        was_incomplete = dest.is_dir()
        tmp = trainer_dir / f".{chosen.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        try:
            shutil.copytree(chosen, tmp)
            _write_checkpoint_complete_marker(tmp, source=str(chosen))
            _atomic_swap_entry(tmp, dest)
        except Exception:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            raise
        info["staged"] = True
        info["restaged_incomplete"] = was_incomplete
    info["source"] = str(chosen)
    return str(dest), info


class BackgroundCheckpointSyncer:
    """Copy local NVMe checkpoint dirs to Drive/network output in a background thread."""

    def __init__(
        self,
        *,
        local_dir: Path,
        remote_dir: Path,
        on_error: Callable[[str, Exception], None] | None = None,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.remote_dir = Path(remote_dir)
        cleanup_stale_sync_artifacts(self.remote_dir)
        self._on_error = on_error
        self._queue: queue.Queue[tuple[str, str] | None] = queue.Queue()
        self._cond = threading.Condition()
        self._pending = 0
        self._copied = 0
        self._errors: list[str] = []
        self._closed = False
        self._thread = threading.Thread(target=self._worker, name="spacelang-ckpt-sync", daemon=True)
        self._thread.start()

    def submit(self, local_path: Path | str, remote_name: str | None = None) -> None:
        src = Path(local_path)
        name = remote_name or src.name
        with self._cond:
            self._pending += 1
        self._queue.put((str(src), name))

    def _copy_entry(self, src: Path, name: str) -> None:
        self.remote_dir.mkdir(parents=True, exist_ok=True)
        dst = self.remote_dir / name
        tmp = self.remote_dir / f".{name}.tmp.{os.getpid()}.{threading.get_ident()}"
        if tmp.exists():
            if tmp.is_dir():
                shutil.rmtree(tmp, ignore_errors=True)
            else:
                tmp.unlink(missing_ok=True)
        try:
            if src.is_dir():
                shutil.copytree(src, tmp)
                _write_checkpoint_complete_marker(tmp, source=str(src))
            else:
                shutil.copy2(src, tmp)
            _atomic_swap_entry(tmp, dst)
        except Exception:
            if tmp.exists():
                if tmp.is_dir():
                    shutil.rmtree(tmp, ignore_errors=True)
                else:
                    tmp.unlink(missing_ok=True)
            raise

    def _worker(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                src_s, name = item
                try:
                    self._copy_entry(Path(src_s), name)
                    with self._cond:
                        self._copied += 1
                except Exception as exc:  # noqa: BLE001
                    with self._cond:
                        self._errors.append(f"{name}: {exc}")
                    print(
                        f"[checkpoint_sync] ERROR syncing {name} -> {self.remote_dir}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    if self._on_error is not None:
                        try:
                            self._on_error(name, exc)
                        except Exception:  # noqa: BLE001
                            pass
            finally:
                with self._cond:
                    if item is not None:
                        self._pending -= 1
                    self._cond.notify_all()
                self._queue.task_done()

    @property
    def pending(self) -> int:
        with self._cond:
            return self._pending

    @property
    def errors(self) -> list[str]:
        with self._cond:
            return list(self._errors)

    def flush(self, timeout: float | None = None) -> dict[str, Any]:
        with self._cond:
            flushed = self._cond.wait_for(lambda: self._pending == 0, timeout=timeout)
            return {
                "flushed": bool(flushed),
                "pending": self._pending,
                "copied": self._copied,
                "errors": list(self._errors),
            }

    def close(self, timeout: float | None = None) -> dict[str, Any]:
        result = self.flush(timeout=timeout)
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join(timeout=5.0)
        return result

    def __enter__(self) -> BackgroundCheckpointSyncer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def submit_checkpoint_step(syncer: BackgroundCheckpointSyncer, local_output_dir: Path, global_step: int) -> bool:
    ckpt = Path(local_output_dir) / f"checkpoint-{int(global_step)}"
    if ckpt.is_dir():
        syncer.submit(ckpt, ckpt.name)
        return True
    return False


def _snapshot_gradient_checkpointing_funcs(model: Any) -> dict[int, Any]:
    """Capture original `_gradient_checkpointing_func` callables (e.g. Unsloth offloaded)."""
    saved: dict[int, Any] = {}
    if not hasattr(model, "modules"):
        return saved
    for mod in model.modules():
        fn = getattr(mod, "_gradient_checkpointing_func", None)
        if fn is not None:
            saved[id(mod)] = fn
    return saved


def _set_model_gradient_checkpointing(
    model: Any,
    mode: str,
    *,
    saved_funcs: Mapping[int, Any] | None = None,
) -> None:
    """Toggle gradient checkpointing cleanly while preserving Unsloth's custom offloaded func."""
    norm = (mode or "unsloth").strip().lower()
    enable = norm not in ("none", "off", "false")
    toggled_any = False

    if hasattr(model, "modules"):
        for mod in model.modules():
            if hasattr(mod, "gradient_checkpointing"):
                mod.gradient_checkpointing = enable
                toggled_any = True
                if enable and saved_funcs is not None and id(mod) in saved_funcs:
                    mod._gradient_checkpointing_func = saved_funcs[id(mod)]

    if not toggled_any:
        if enable:
            if hasattr(model, "gradient_checkpointing_enable"):
                try:
                    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    model.gradient_checkpointing_enable()
        else:
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False


def probe_best_compute_config(
    model: Any,
    candidates: Sequence[Mapping[str, Any]],
    *,
    probe_seq_len: int,
    vram_target_ratio: float,
    packed: bool,
    saved_funcs: Mapping[int, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Probe the compute ladder with 1 worst-case synthetic forward+backward step."""
    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available() or not candidates:
        chosen = dict(candidates[-1]) if candidates else {}
        return chosen, {"skipped": True, "reason": "no_cuda"}

    saved_ckpt_funcs = dict(saved_funcs) if saved_funcs is not None else _snapshot_gradient_checkpointing_funcs(model)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ceiling_gb = total_gb * max(0.5, min(0.95, float(vram_target_ratio)))
    device = next(model.parameters()).device
    attempts: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None

    model.train()
    for cand in candidates:
        bs = int(cand["per_device_train_batch_size"])
        ckpt = str(cand["gradient_checkpointing"])
        opt = str(cand["optim"])
        _set_model_gradient_checkpointing(model, ckpt, saved_funcs=saved_ckpt_funcs)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Reserve a modest optimizer-state buffer on top of forward+backward activation peak.
        opt_reserve_gb = 0.7 if opt == "adamw_torch_fused" else 0.3
        try:
            ids = torch.full((bs, probe_seq_len), 1, dtype=torch.long, device=device)
            labels = ids.clone()
            fwd_kwargs: dict[str, Any] = {"input_ids": ids, "labels": labels}
            if packed:
                fwd_kwargs["position_ids"] = torch.arange(probe_seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bs, -1)
            else:
                fwd_kwargs["attention_mask"] = torch.ones_like(ids)
            out = model(**fwd_kwargs)
            loss = out.loss
            loss.backward()
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
            ok = (peak_gb + opt_reserve_gb) <= ceiling_gb
            attempts.append(
                {
                    "bs": bs,
                    "grad_ckpt": ckpt,
                    "optim": opt,
                    "peak_vram_gb": round(peak_gb, 2),
                    "est_total_gb": round(peak_gb + opt_reserve_gb, 2),
                    "ceiling_gb": round(ceiling_gb, 2),
                    "accepted": ok,
                }
            )
            del out, loss, ids, labels, fwd_kwargs
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if ok:
                chosen = dict(cand)
                break
        except RuntimeError as exc:
            err_str = str(exc).lower()
            attempts.append(
                {
                    "bs": bs,
                    "grad_ckpt": ckpt,
                    "optim": opt,
                    "accepted": False,
                    "error": "oom" if "out of memory" in err_str else str(exc)[:160],
                }
            )
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if "out of memory" not in err_str:
                break

    if chosen is None:
        chosen = dict(candidates[-1])
    _set_model_gradient_checkpointing(model, str(chosen["gradient_checkpointing"]), saved_funcs=saved_ckpt_funcs)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    return chosen, {
        "skipped": False,
        "probe_seq_len": probe_seq_len,
        "total_vram_gb": round(total_gb, 2),
        "ceiling_gb": round(ceiling_gb, 2),
        "preserved_unsloth_checkpointer": bool(saved_ckpt_funcs),
        "attempts": attempts,
    }


# ------------------------------------------------------------------ Stage II AOT Pre-Tokenized & Strategy C


DEFAULT_AOT_CUTOFF_CANDIDATES: tuple[int, ...] = (4096, 2048, 1024)


def resolve_pretokenized_dir(spec: str, train_file: Path) -> Path | None:
    """Resolve `--pretokenized-dir` (`auto`, `none`, or explicit directory path)."""
    norm = (spec or "auto").strip()
    if not norm or norm.lower() in ("none", "off", "false", "0"):
        return None
    if norm.lower() == "auto":
        candidate = train_file.parent / "aot_pretokenized"
        return candidate if (candidate / AOT_MANIFEST_FILENAME).is_file() else None
    return Path(norm)


def inspect_pretokenized_dir(
    pretok_dir: Path | None,
    *,
    model: str,
    max_seq_length: int,
    mask_prior_assistant_turns: bool,
    packing: bool,
    train_file: Path | None = None,
    val_file: Path | None = None,
    tokenizer: Any = None,
    drop_truncated_target: bool = True,
) -> dict[str, Any]:
    """Validate an AOT pre-tokenized directory and manifest (zero ML imports)."""
    if pretok_dir is None:
        return {
            "configured": False,
            "usable": False,
            "path": None,
            "reasons": ["disabled_or_not_found"],
            "warnings": [],
            "manifest": None,
        }
    manifest_path = pretok_dir / AOT_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {
            "configured": True,
            "usable": False,
            "path": str(pretok_dir),
            "reasons": [f"missing {AOT_MANIFEST_FILENAME}"],
            "warnings": [],
            "manifest": None,
        }
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return {
            "configured": True,
            "usable": False,
            "path": str(pretok_dir),
            "reasons": [f"unreadable {AOT_MANIFEST_FILENAME}: {exc}"],
            "warnings": [],
            "manifest": None,
        }

    res = validate_aot_manifest_detailed(
        manifest,
        model=model,
        max_seq_length=max_seq_length,
        mask_prior_assistant_turns=mask_prior_assistant_turns,
        packing=packing,
        train_file=train_file,
        val_file=val_file,
        tokenizer=tokenizer,
        drop_truncated_target=drop_truncated_target,
    )
    ok = bool(res["ok"])
    reasons = list(res["reasons"])
    warnings = list(res["warnings"])
    train_arrow_name = str(manifest.get("train_arrow") or "train_arrow")
    if ok and not (pretok_dir / train_arrow_name).is_dir():
        ok = False
        reasons.append(f"missing Arrow directory: {train_arrow_name}")

    return {
        "configured": True,
        "usable": ok,
        "path": str(pretok_dir),
        "reasons": reasons,
        "warnings": warnings,
        "manifest": manifest if ok else None,
    }


def plan_aot_schedule_buckets(
    lengths_or_buckets: Sequence[Any],
    *,
    max_seq_length: int,
    max_train_len: int | None = None,
    candidate_ceilings: Sequence[int] = DEFAULT_AOT_CUTOFF_CANDIDATES,
    min_covered_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Plan descending Strategy C `no_ckpt_max_seq_len` probe candidates from lengths or AOT buckets."""
    if not lengths_or_buckets:
        return []

    first = lengths_or_buckets[0]
    is_bucket_dicts = isinstance(first, Mapping)
    if is_bucket_dicts:
        buckets = [dict(b) for b in lengths_or_buckets if isinstance(b, Mapping)]
        total_rows = sum(int(b.get("count") or 0) for b in buckets)
        total_tokens = sum(int(b.get("total_tokens") or 0) for b in buckets)
        inferred_max = max(
            (int(b.get("actual_max") or b.get("ceiling") or b.get("max_len") or 0) for b in buckets),
            default=0,
        )
        raw_lengths: list[int] | None = None
    else:
        raw_lengths = [int(x) for x in lengths_or_buckets if int(x) > 0]
        total_rows = len(raw_lengths)
        total_tokens = sum(raw_lengths)
        inferred_max = max(raw_lengths, default=0)
        buckets = []

    if total_rows <= 0:
        return []

    eff_max_train = int(max_train_len) if max_train_len is not None and max_train_len > 0 else inferred_max
    cap = int(max_seq_length) if max_seq_length > 0 else eff_max_train
    planned: list[dict[str, Any]] = []

    for cutoff in sorted({int(c) for c in candidate_ceilings if int(c) > 0}, reverse=True):
        if cutoff > cap or cutoff >= eff_max_train:
            continue
        if raw_lengths is not None:
            covered_rows = sum(1 for length in raw_lengths if length <= cutoff)
            covered_tokens = sum(length for length in raw_lengths if length <= cutoff)
        else:
            covered_rows = sum(
                int(b.get("count") or 0)
                for b in buckets
                if int(b.get("ceiling") or b.get("max_len") or 0) <= cutoff
            )
            covered_tokens = sum(
                int(b.get("total_tokens") or 0)
                for b in buckets
                if int(b.get("ceiling") or b.get("max_len") or 0) <= cutoff
            )
        ratio = covered_rows / total_rows
        if covered_rows <= 0 or ratio < float(min_covered_ratio):
            continue
        planned.append(
            {
                "cutoff_seq_len": cutoff,
                "covered_rows": covered_rows,
                "covered_row_ratio": round(ratio, 4),
                "covered_token_share": round(covered_tokens / max(1, total_tokens), 4),
            }
        )
    return planned


class AOTGradCkptController:
    """Strategy C pre-forward hook toggling gradient checkpointing by batch `seq_len`.

    Skips toggling whenever `not model.training` or `not torch.is_grad_enabled()` so
    validation passes stay completely overhead-free, and only mutates module flags on
    bucket transitions while preserving Unsloth's custom `_gradient_checkpointing_func`.
    """

    def __init__(
        self,
        model: Any,
        *,
        no_ckpt_max_seq_len: int,
        baseline_mode: str = "unsloth",
        saved_funcs: Mapping[int, Any] | None = None,
        grad_enabled_fn: Any = None,
    ) -> None:
        self.model = model
        self.no_ckpt_max_seq_len = int(no_ckpt_max_seq_len)
        self.baseline_mode = str(baseline_mode or "unsloth")
        self.saved_funcs: dict[int, Any] = (
            dict(saved_funcs) if saved_funcs is not None else _snapshot_gradient_checkpointing_funcs(model)
        )
        self._grad_enabled_fn = grad_enabled_fn
        self._handle: Any = None
        self._last_enable: bool | None = None
        self.steps_no_ckpt: int = 0
        self.steps_with_ckpt: int = 0
        self.toggles: int = 0
        self.eval_skips: int = 0

    def _is_grad_enabled(self) -> bool:
        if self._grad_enabled_fn is not None:
            return bool(self._grad_enabled_fn())
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "is_grad_enabled"):
            return bool(torch_mod.is_grad_enabled())
        return True

    @staticmethod
    def _extract_seq_len(obj: Any) -> int:
        if obj is None:
            return 0
        shape = getattr(obj, "shape", None)
        if shape is not None:
            if len(shape) >= 2:
                return int(shape[1])
            if len(shape) == 1:
                return int(shape[0])
            return 0
        if isinstance(obj, (list, tuple)) and obj:
            first = obj[0]
            if isinstance(first, (list, tuple)):
                return len(first)
            return len(obj)
        return 0

    def pre_forward_hook(
        self,
        module: Any,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        del module
        if not bool(getattr(self.model, "training", True)) or not self._is_grad_enabled():
            self.eval_skips += 1
            return

        tensor_obj = None
        if isinstance(kwargs, Mapping):
            tensor_obj = kwargs.get("input_ids")
            if tensor_obj is None:
                tensor_obj = kwargs.get("inputs_embeds")
        if tensor_obj is None and args:
            tensor_obj = args[0]

        seq_len = self._extract_seq_len(tensor_obj)
        if seq_len <= 0:
            return

        want_enable = seq_len > self.no_ckpt_max_seq_len
        if want_enable:
            self.steps_with_ckpt += 1
        else:
            self.steps_no_ckpt += 1

        if self._last_enable is None or want_enable != self._last_enable:
            mode = self.baseline_mode if want_enable else "none"
            _set_model_gradient_checkpointing(self.model, mode, saved_funcs=self.saved_funcs)
            self._last_enable = want_enable
            self.toggles += 1

    def attach(self) -> "AOTGradCkptController":
        if self._handle is not None:
            return self
        reg = getattr(self.model, "register_forward_pre_hook", None)
        if reg is None:
            return self
        try:
            self._handle = reg(self.pre_forward_hook, with_kwargs=True)
        except TypeError:
            self._handle = reg(lambda mod, args: self.pre_forward_hook(mod, args, None))
        return self

    def detach(self) -> None:
        if self._handle is not None:
            try:
                self._handle.remove()
            finally:
                self._handle = None
        _set_model_gradient_checkpointing(self.model, self.baseline_mode, saved_funcs=self.saved_funcs)
        self._last_enable = self.baseline_mode.strip().lower() not in ("none", "off", "false")

    def stats(self) -> dict[str, Any]:
        return {
            "no_ckpt_max_seq_len": self.no_ckpt_max_seq_len,
            "baseline_mode": self.baseline_mode,
            "steps_no_ckpt": self.steps_no_ckpt,
            "steps_with_ckpt": self.steps_with_ckpt,
            "toggles": self.toggles,
            "eval_skips": self.eval_skips,
        }


def _read_dynamo_compile_count() -> int:
    """Read cumulative TorchDynamo compiled frame counter (returns 0 if unavailable)."""
    try:
        import torch._dynamo.utils as dynamo_utils  # type: ignore[import-not-found]

        counters = getattr(dynamo_utils, "counters", None)
        if isinstance(counters, Mapping):
            frames = counters.get("frames")
            if isinstance(frames, Mapping):
                return int(frames.get("total", 0))
    except Exception:  # noqa: BLE001
        pass
    return 0


def probe_aot_grad_ckpt_schedule(
    model: Any,
    *,
    chosen_compute: Mapping[str, Any],
    lengths_or_buckets: Sequence[Any],
    max_seq_length: int,
    max_train_len: int,
    vram_target_ratio: float,
    packed: bool,
    saved_funcs: Mapping[int, Any] | None = None,
    schedule_mode: str = "auto",
) -> dict[str, Any]:
    """Strategy C probe: find highest OOM-safe `grad_ckpt="none"` cutoff and verify Dynamo stability."""
    mode = (schedule_mode or "auto").strip().lower()
    baseline_ckpt = str(chosen_compute.get("gradient_checkpointing") or "unsloth")
    if mode == "off":
        return {"active": False, "mode": mode, "reason": "disabled_by_flag", "no_ckpt_max_seq_len": 0}
    if baseline_ckpt.lower() in ("none", "off", "false"):
        return {
            "active": False,
            "mode": mode,
            "reason": "already_static_grad_ckpt_none",
            "no_ckpt_max_seq_len": max_train_len,
        }

    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        return {"active": False, "mode": mode, "reason": "no_cuda", "no_ckpt_max_seq_len": 0}

    candidates = plan_aot_schedule_buckets(
        lengths_or_buckets,
        max_seq_length=max_seq_length,
        max_train_len=max_train_len,
    )
    if not candidates:
        return {
            "active": False,
            "mode": mode,
            "reason": "no_eligible_short_buckets",
            "no_ckpt_max_seq_len": 0,
            "bucket_probes": [],
        }

    saved_ckpt_funcs = dict(saved_funcs) if saved_funcs is not None else _snapshot_gradient_checkpointing_funcs(model)
    bs = int(chosen_compute["per_device_train_batch_size"])
    opt = str(chosen_compute.get("optim") or "adamw_8bit")
    opt_reserve_gb = 0.7 if opt == "adamw_torch_fused" else 0.3
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    ceiling_gb = total_gb * max(0.5, min(0.95, float(vram_target_ratio)))
    device = next(model.parameters()).device
    max_probe_len = min(max_seq_length, max(256, int(max_train_len)))

    def _run_step(ckpt_mode: str, seq_len: int) -> tuple[float, float]:
        _set_model_gradient_checkpointing(model, ckpt_mode, saved_funcs=saved_ckpt_funcs)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ids = torch.full((bs, seq_len), 1, dtype=torch.long, device=device)
        labels = ids.clone()
        fwd_kwargs: dict[str, Any] = {"input_ids": ids, "labels": labels}
        if packed:
            fwd_kwargs["position_ids"] = torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0).expand(bs, -1)
        else:
            fwd_kwargs["attention_mask"] = torch.ones_like(ids)
        out = model(**fwd_kwargs)
        loss = out.loss
        loss.backward()
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
        del out, loss, ids, labels, fwd_kwargs
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        return peak_gb, elapsed_ms

    model.train()
    bucket_probes: list[dict[str, Any]] = []
    selected_cand: dict[str, Any] | None = None

    for cand in candidates:
        cutoff = int(cand["cutoff_seq_len"])
        probe_len = ((cutoff + 7) // 8) * 8
        try:
            peak_gb, elapsed_ms = _run_step("none", probe_len)
            ok = (peak_gb + opt_reserve_gb) <= ceiling_gb
            bucket_probes.append(
                {
                    "cutoff_seq_len": cutoff,
                    "probe_seq_len": probe_len,
                    "covered_row_ratio": cand["covered_row_ratio"],
                    "covered_token_share": cand["covered_token_share"],
                    "peak_vram_gb": round(peak_gb, 2),
                    "est_total_gb": round(peak_gb + opt_reserve_gb, 2),
                    "ceiling_gb": round(ceiling_gb, 2),
                    "step_ms": round(elapsed_ms, 1),
                    "accepted": ok,
                }
            )
            if ok:
                selected_cand = cand
                break
        except RuntimeError as exc:
            err_str = str(exc).lower()
            bucket_probes.append(
                {
                    "cutoff_seq_len": cutoff,
                    "probe_seq_len": probe_len,
                    "covered_row_ratio": cand["covered_row_ratio"],
                    "covered_token_share": cand["covered_token_share"],
                    "accepted": False,
                    "error": "oom" if "out of memory" in err_str else str(exc)[:160],
                }
            )
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            if "out of memory" not in err_str:
                break

    if selected_cand is None:
        _set_model_gradient_checkpointing(model, baseline_ckpt, saved_funcs=saved_ckpt_funcs)
        return {
            "active": False,
            "mode": mode,
            "reason": "no_bucket_fit_vram_ceiling",
            "no_ckpt_max_seq_len": 0,
            "bs": bs,
            "ceiling_gb": round(ceiling_gb, 2),
            "bucket_probes": bucket_probes,
        }

    fast_len = int(selected_cand["cutoff_seq_len"])
    fast_probe_len = ((fast_len + 7) // 8) * 8
    dynamo_check: dict[str, Any] = {"ok": False}
    try:
        # Round 1: warm up both transition endpoints (absorbs one-time SymInt specialization).
        _run_step(baseline_ckpt, max_probe_len)
        _run_step("none", fast_probe_len)

        # Round 2: steady-state toggle check — verify zero TorchDynamo recompiles.
        frames_before = _read_dynamo_compile_count()
        _run_step(baseline_ckpt, max_probe_len)
        _, none_fast_ms = _run_step("none", fast_probe_len)
        frames_after = _read_dynamo_compile_count()
        delta_recompiles = max(0, frames_after - frames_before)

        # Speedup verification at identical `fast_probe_len` (1 warmup + 1 timed baseline).
        _run_step(baseline_ckpt, fast_probe_len)
        _, ckpt_fast_ms = _run_step(baseline_ckpt, fast_probe_len)
        speedup = round(ckpt_fast_ms / max(1e-3, none_fast_ms), 3)
        faster_ok = none_fast_ms < ckpt_fast_ms * 0.97

        dynamo_check = {
            "ok": delta_recompiles == 0 and (faster_ok or mode == "on"),
            "frames_before_round2": frames_before,
            "frames_after_round2": frames_after,
            "delta_recompiles": delta_recompiles,
            "none_fast_ms": round(none_fast_ms, 1),
            "ckpt_fast_ms": round(ckpt_fast_ms, 1),
            "speedup": speedup,
            "faster_threshold_met": faster_ok,
        }
    except Exception as exc:  # noqa: BLE001
        dynamo_check = {
            "ok": False,
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
        }
    finally:
        _set_model_gradient_checkpointing(model, baseline_ckpt, saved_funcs=saved_ckpt_funcs)
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    if not dynamo_check.get("ok"):
        reason = (
            "dynamo_recompiled_on_toggle"
            if dynamo_check.get("delta_recompiles", 0) > 0
            else ("no_measured_speedup" if "error" not in dynamo_check else "transition_check_error")
        )
        return {
            "active": False,
            "mode": mode,
            "reason": reason,
            "no_ckpt_max_seq_len": 0,
            "candidate_cutoff_seq_len": fast_len,
            "bs": bs,
            "ceiling_gb": round(ceiling_gb, 2),
            "bucket_probes": bucket_probes,
            "dynamo_check": dynamo_check,
        }

    return {
        "active": True,
        "mode": mode,
        "reason": "verified_vram_and_dynamo_safe",
        "no_ckpt_max_seq_len": fast_len,
        "covered_row_ratio": selected_cand["covered_row_ratio"],
        "covered_token_share": selected_cand["covered_token_share"],
        "bs": bs,
        "baseline_grad_ckpt": baseline_ckpt,
        "ceiling_gb": round(ceiling_gb, 2),
        "bucket_probes": bucket_probes,
        "dynamo_check": dynamo_check,
    }


# ------------------------------------------------------------------ Local Staging & Telemetry


def _is_remote_or_drive_path(path: Path) -> bool:
    norm = str(path).replace("\\", "/").lower()
    return any(tok in norm for tok in ("/content/drive/", "/gdrive/", "/mnt/drive/")) or str(path).startswith("\\\\")


def maybe_stage_file_locally(
    src: Path,
    *,
    stage_mode: str,
    stage_dir: str,
) -> tuple[Path, bool]:
    """Copy Drive-mounted training JSONL to fast local storage when headroom allows."""
    if not src.is_file():
        return src, False
    mode = (stage_mode or "auto").strip().lower()
    if mode == "off":
        return src, False
    if mode == "auto" and not _is_remote_or_drive_path(src):
        return src, False

    try:
        src_stat = src.stat()
        dest_root = Path(stage_dir) / "spacelang_sft_stage"
        dest_root.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(dest_root).free
        needed = int(src_stat.st_size * 2.5) + 512 * 1024 * 1024
        if free_bytes < needed:
            return src, False
        key = hashlib.sha256(f"{src.resolve()}:{src_stat.st_size}:{int(src_stat.st_mtime)}".encode("utf-8")).hexdigest()[:12]
        dest = dest_root / f"{key}_{src.name}"
        if dest.is_file() and dest.stat().st_size == src_stat.st_size:
            return dest, True
        tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
        shutil.copy2(src, tmp)
        os.replace(tmp, dest)
        return dest, True
    except OSError:
        return src, False


def maybe_stage_dir_locally(
    src_dir: Path,
    *,
    stage_mode: str,
    stage_dir: str,
) -> tuple[Path, bool]:
    """Copy a Drive-mounted pre-tokenized Arrow directory to fast local storage when headroom allows."""
    if not src_dir.is_dir():
        return src_dir, False
    mode = (stage_mode or "auto").strip().lower()
    if mode == "off":
        return src_dir, False
    if mode == "auto" and not _is_remote_or_drive_path(src_dir):
        return src_dir, False

    try:
        total_bytes = sum(p.stat().st_size for p in src_dir.rglob("*") if p.is_file())
        dest_root = Path(stage_dir) / "spacelang_sft_stage"
        dest_root.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(dest_root).free
        needed = int(total_bytes * 2.0) + 512 * 1024 * 1024
        if free_bytes < needed:
            return src_dir, False
        manifest_path = src_dir / AOT_MANIFEST_FILENAME
        m_mtime = int(manifest_path.stat().st_mtime) if manifest_path.is_file() else 0
        key = hashlib.sha256(f"{src_dir.resolve()}:{total_bytes}:{m_mtime}".encode("utf-8")).hexdigest()[:12]
        dest = dest_root / f"{key}_{src_dir.name}"
        marker = dest / ".staged_ok"
        if dest.is_dir() and marker.is_file():
            return dest, True
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(src_dir, tmp)
        (tmp / ".staged_ok").write_text("ok\n", encoding="utf-8")
        if dest.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            os.replace(tmp, dest)
        return dest, True
    except OSError:
        return src_dir, False


def estimate_total_optimizer_steps(
    train_rows: int,
    effective_batch_size: int,
    epochs: float,
    max_steps: int = 0,
) -> int:
    """Estimate total optimizer steps for startup logging/config (ceil(rows / eff_bs) * epochs)."""
    if int(max_steps) > 0:
        return int(max_steps)
    rows = max(1, int(train_rows))
    bs = max(1, int(effective_batch_size))
    epochs_f = float(epochs)
    if epochs_f <= 0:
        return 0
    steps_per_epoch = (rows + bs - 1) // bs
    return int(math.ceil(steps_per_epoch * epochs_f))


def format_telemetry_record(
    *,
    step: int,
    epoch: float | None,
    logs: Mapping[str, Any],
    interval_wall_s: float,
    interval_steps: int,
    effective_batch_size: int,
    mean_seq_len: float,
    vram_stats: Mapping[str, float] | None = None,
    host_mem: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Build one JSONL telemetry record (zero ML-library dependency; CPU unit-testable)."""
    mem = dict(host_mem) if host_mem is not None else read_host_memory_gb()
    vram = dict(vram_stats) if vram_stats is not None else {}
    wall = max(1e-6, float(interval_wall_s))
    steps_delta = max(0, int(interval_steps))
    sps = round(steps_delta / wall, 4) if steps_delta > 0 else 0.0
    tps = round(sps * max(1, int(effective_batch_size)) * max(1.0, float(mean_seq_len)), 1) if sps > 0 else 0.0

    rec: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "step": int(step),
        "epoch": round(float(epoch), 4) if epoch is not None else None,
        "loss": float(logs["loss"]) if "loss" in logs and logs["loss"] is not None else None,
        "eval_loss": float(logs["eval_loss"]) if "eval_loss" in logs and logs["eval_loss"] is not None else None,
        "learning_rate": float(logs["learning_rate"]) if "learning_rate" in logs and logs["learning_rate"] is not None else None,
        "grad_norm": float(logs["grad_norm"]) if "grad_norm" in logs and logs["grad_norm"] is not None else None,
        "vram_alloc_gb": round(float(vram.get("vram_alloc_gb", 0.0)), 3),
        "vram_reserved_gb": round(float(vram.get("vram_reserved_gb", 0.0)), 3),
        "vram_interval_peak_gb": round(float(vram.get("vram_interval_peak_gb", 0.0)), 3),
        "ram_used_gb": round(float(mem.get("ram_used_gb", 0.0)), 3),
        "ram_avail_gb": round(float(mem.get("ram_avail_gb", 0.0)), 3),
        "ram_total_gb": round(float(mem.get("ram_total_gb", 0.0)), 3),
        "interval_wall_s": round(float(interval_wall_s), 3),
        "steps_per_sec": sps,
        "approx_tokens_per_sec": tps,
    }
    return rec


def _build_telemetry_callback(
    *,
    telemetry_path: Path,
    effective_batch_size: int,
    mean_seq_len: float,
) -> Any:
    import torch  # type: ignore[import-not-found]
    from transformers import TrainerCallback  # type: ignore[import-not-found]

    class _TelemetryCallback(TrainerCallback):
        def __init__(self) -> None:
            self._last_t = time.monotonic()
            self._last_step = 0

        def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            self._last_t = time.monotonic()
            self._last_step = int(getattr(state, "global_step", 0))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        def on_log(self, args: Any, state: Any, control: Any, logs: Mapping[str, Any] | None = None, **kwargs: Any) -> None:
            if not logs:
                return
            now = time.monotonic()
            step = int(getattr(state, "global_step", 0))
            wall = max(0.0, now - self._last_t)
            step_delta = max(0, step - self._last_step)
            self._last_t = now
            self._last_step = step

            vram_stats: dict[str, float] = {}
            if torch.cuda.is_available():
                vram_stats = {
                    "vram_alloc_gb": torch.cuda.memory_allocated() / (1024**3),
                    "vram_reserved_gb": torch.cuda.memory_reserved() / (1024**3),
                    "vram_interval_peak_gb": torch.cuda.max_memory_allocated() / (1024**3),
                }
                torch.cuda.reset_peak_memory_stats()

            rec = format_telemetry_record(
                step=step,
                epoch=getattr(state, "epoch", None),
                logs=logs,
                interval_wall_s=wall,
                interval_steps=step_delta,
                effective_batch_size=effective_batch_size,
                mean_seq_len=mean_seq_len,
                vram_stats=vram_stats,
            )
            append_jsonl(telemetry_path, [rec])

    return _TelemetryCallback()


# ------------------------------------------------------------------ Validation & Checkpoint Selection


def _validate_dataset_file(path: Path, *, max_check: int = 200) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False, "rows_checked": 0}
    rows = 0
    bad = 0
    think_leaks = 0
    total_chars = 0
    for rec in iter_jsonl(path):
        rows += 1
        msgs = rec.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2 or msgs[-1].get("role") != "assistant":
            bad += 1
            continue
        for m in msgs:
            content = str(m.get("content") or "")
            total_chars += len(content)
            if has_think_leak(content):
                think_leaks += 1
        if max_check > 0 and rows >= max_check:
            break
    return {
        "path": str(path),
        "exists": True,
        "rows_checked": rows,
        "bad_rows": bad,
        "think_leaks": think_leaks,
        "avg_chars": round(total_chars / max(1, rows), 1),
    }


def _select_best_checkpoint(
    *,
    base_model: str,
    output_dir: Path,
    final_adapter: Path,
    golden_path: Path,
    baseline_path: Path | None,
    max_seq_length: int,
    eval_batch_size: int,
    eval_limit: int,
    max_candidates: int,
) -> dict[str, Any]:
    """Evaluate saved checkpoints in isolated subprocesses and copy the best to `best_adapter/`."""
    candidates = find_checkpoints(output_dir)
    if max_candidates > 0 and len(candidates) > max_candidates:
        candidates = candidates[-max_candidates:]
    if final_adapter.is_dir() and final_adapter not in candidates:
        candidates.append(final_adapter)

    eval_dir = output_dir / "checkpoint_evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None

    for ckpt in candidates:
        report_path = eval_dir / f"eval_{ckpt.name}.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve().parent / "eval_gate.py"),
            "--golden",
            str(golden_path),
            "--backend",
            "unsloth",
            "--model",
            base_model,
            "--adapter",
            str(ckpt),
            "--max-seq-length",
            str(max_seq_length),
            "--batch-size",
            str(eval_batch_size),
            "--stage",
            "bf16",
            "--out",
            str(report_path),
        ]
        if baseline_path is not None and baseline_path.is_file():
            cmd.extend(["--baseline", str(baseline_path)])
        if eval_limit > 0:
            cmd.extend(["--limit", str(eval_limit)])

        proc = subprocess.run(cmd, check=False)
        if not report_path.is_file():
            summaries.append({"checkpoint": str(ckpt), "exit_code": proc.returncode, "error": "missing_report"})
            continue
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
        metrics = report.get("metrics") or {}
        score = float(metrics.get("spacelang_overall", 0.0))
        canary = float(((metrics.get("slices") or {}).get("general_python_canary") or {}).get("pass_rate", 0.0))
        verdict = str(report.get("verdict") or "REJECTED")
        entry = {
            "checkpoint": str(ckpt),
            "report_path": str(report_path),
            "verdict": verdict,
            "spacelang_overall": score,
            "canary_pass_rate": canary,
            "think_leak_rate": float(metrics.get("think_leak_rate", 0.0)),
        }
        summaries.append(entry)

        def _rank_key(item: dict[str, Any]) -> tuple[int, float, float]:
            return (1 if item["verdict"] == "BLESSED" else 0, item["spacelang_overall"], item["canary_pass_rate"])

        if best_entry is None or _rank_key(entry) > _rank_key(best_entry):
            best_entry = entry

    best_adapter_dir = output_dir / "best_adapter"
    if best_entry is not None:
        src = Path(best_entry["checkpoint"])
        if best_adapter_dir.exists():
            shutil.rmtree(best_adapter_dir)
        shutil.copytree(src, best_adapter_dir)
        shutil.copy2(Path(best_entry["report_path"]), output_dir / "best_eval_report.json")

    selection = {
        "evaluated": summaries,
        "selected": best_entry,
        "best_adapter_dir": str(best_adapter_dir) if best_entry is not None else None,
    }
    write_json_atomic(output_dir / "checkpoint_selection.json", selection)
    return selection


def resolve_eval_steps(eval_steps: int, *, save_steps: int) -> int | None:
    """Resolve `--eval-steps`: `0` -> auto `max(save_steps * 2, 500)`, `>0` -> exact, `<0` -> disabled."""
    raw = int(eval_steps)
    if raw < 0:
        return None
    if raw == 0:
        return max(int(save_steps) * 2, 500)
    return raw


def subsample_eval_indices(total: int, max_samples: int) -> list[int]:
    """Return deterministic uniform-stride validation indices (`max_samples <= 0` -> full set)."""
    n = max(0, int(total))
    if n == 0:
        return []
    cap = int(max_samples)
    if cap <= 0 or cap >= n:
        return list(range(n))
    return [int(i * n / cap) for i in range(cap)]


def _build_sft_config(
    SFTConfig: Any,
    *,
    output_dir: Path,
    max_seq_length: int,
    batch_size: int,
    grad_accum: int,
    epochs: float,
    max_steps: int,
    lr: float,
    warmup_ratio: float,
    weight_decay: float,
    bf16: bool,
    optim: str,
    group_by_length: bool,
    sys_res: SystemResources,
    save_steps: int,
    save_total_limit: int,
    logging_steps: int,
    has_val: bool,
    seed: int,
    eval_steps: int | None = 0,
    eval_batch_size: int = 0,
    report_to: str = "none",
) -> Any:
    """Construct `trl.SFTConfig` safely across TRL 0.16–0.25+ parameter renames."""
    sig = inspect.signature(SFTConfig.__init__)
    params = sig.parameters
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "lr_scheduler_type": "cosine",
        "weight_decay": weight_decay,
        "optim": optim,
        "bf16": bf16,
        "fp16": not bf16,
        "logging_steps": logging_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": save_total_limit,
        "seed": seed,
        "report_to": report_to,
        # Pre-packed/pre-tokenized datasets already hold final input_ids & labels.
        "packing": False,
        "dataloader_num_workers": sys_res.dataloader_num_workers,
        "dataloader_pin_memory": sys_res.dataloader_pin_memory,
    }
    if group_by_length:
        if "train_sampling_strategy" in params:
            # Transformers 5.18+ replaced `group_by_length=True` with `train_sampling_strategy`.
            kwargs["train_sampling_strategy"] = "group_by_length"
        elif "group_by_length" in params:
            kwargs["group_by_length"] = True
    if "dataset_kwargs" in params:
        # Skip SFTTrainer's redundant second Map pass over already-tokenized datasets.
        kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if sys_res.dataloader_num_workers > 0 and sys_res.dataloader_prefetch_factor is not None:
        kwargs["dataloader_prefetch_factor"] = sys_res.dataloader_prefetch_factor
    if sys_res.dataloader_num_workers > 0:
        kwargs["dataloader_persistent_workers"] = True
    if int(eval_batch_size) > 0:
        kwargs["per_device_eval_batch_size"] = int(eval_batch_size)
    if group_by_length and "length_column_name" in params:
        kwargs["length_column_name"] = "length"
    if "remove_unused_columns" in params:
        kwargs["remove_unused_columns"] = False
    if max_steps > 0:
        kwargs["max_steps"] = max_steps
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = warmup_ratio
    if "max_length" in params:
        kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = max_seq_length
    if "dataset_num_proc" in params:
        kwargs["dataset_num_proc"] = sys_res.dataset_num_proc

    eff_eval_steps = (
        resolve_eval_steps(0, save_steps=save_steps)
        if eval_steps == 0
        else (None if eval_steps is None or int(eval_steps) < 0 else int(eval_steps))
    )
    if has_val and eff_eval_steps is not None:
        if "eval_strategy" in params:
            kwargs["eval_strategy"] = "steps"
            kwargs["eval_steps"] = eff_eval_steps
        elif "evaluation_strategy" in params:
            kwargs["evaluation_strategy"] = "steps"
            kwargs["eval_steps"] = eff_eval_steps
    else:
        if "eval_strategy" in params:
            kwargs["eval_strategy"] = "no"
        elif "evaluation_strategy" in params:
            kwargs["evaluation_strategy"] = "no"
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return SFTConfig(**kwargs)


# ------------------------------------------------------------------ CLI Entry Point


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceLang Qwen3.5-4B BF16/4-bit QLoRA SFT Trainer")
    parser.add_argument("--train-file", type=Path, default=Path("training/data/dataset_v1/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("training/data/dataset_v1/val.jsonl"))
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("training/outputs/sft_run01"))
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
        help="4-bit QLoRA base quantization: auto = active GPU profile (t4-16gb / rtx4060-8gb -> True)",
    )
    parser.add_argument(
        "--report-to",
        default="none",
        choices=("none", "wandb", "tensorboard"),
        help="Optional external tracker pass-through (default: none)",
    )
    parser.add_argument("--max-seq-length", type=int, default=0, help="0 = auto from GPU profile (4096 L4 / 8192 A100/G4)")
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto/VRAM-probed at constant effective_batch_size")
    parser.add_argument("--grad-accum", type=int, default=0, help="0 = auto from effective_batch_size // batch_size")
    parser.add_argument("--effective-batch-size", type=int, default=0, help="Invariant effective batch size (0 = profile default)")
    parser.add_argument("--lora-r", type=int, default=0, help="0 = auto from GPU profile")
    parser.add_argument("--lora-alpha", type=int, default=0, help="0 = auto from GPU profile")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap for smoke runs")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optim", default="auto", choices=("auto", "adamw_8bit", "adamw_torch_fused", "adamw_torch"))
    parser.add_argument("--grad-ckpt", default="auto", choices=("auto", "unsloth", "none"))
    parser.add_argument("--packing", default="auto", choices=("auto", "on", "off"))
    parser.add_argument(
        "--group-by-length",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Length-bucket unpacked batches to minimize padding without cross-doc leakage (default: True)",
    )
    parser.add_argument(
        "--mask-prior-assistant-turns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask non-final assistant turns (e.g. broken error_repair turn 1) to -100 (default: True)",
    )
    parser.add_argument(
        "--drop-truncated-target",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows whose final assistant target + EOS overflows max_seq_length (default: True)",
    )
    parser.add_argument("--vram-target-ratio", type=float, default=0.80, help="Max VRAM fraction for compute ladder probe")
    parser.add_argument(
        "--vram-probe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run 1-step synthetic VRAM probe before training to pick fastest safe micro-batch/grad_ckpt",
    )
    parser.add_argument("--stage-local", default="auto", choices=("auto", "on", "off"), help="Stage Drive files locally")
    parser.add_argument(
        "--pretokenized-dir",
        default="auto",
        help="Stage I AOT pre-tokenized dir ('auto' checks <train_file.parent>/aot_pretokenized, 'none' disables, or path)",
    )
    parser.add_argument(
        "--aot-schedule",
        default="auto",
        choices=("auto", "on", "off"),
        help="Strategy C dynamic gradient checkpointing per sequence length bucket (default: auto)",
    )
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=0,
        help="Mid-run eval cadence: 0 = auto max(save_steps*2, 500), >0 = exact steps, -1 = disable mid-run eval",
    )
    parser.add_argument(
        "--eval-max-samples",
        type=int,
        default=0,
        help="Optional deterministic uniform-stride cap on mid-run eval samples (0 = full validation set)",
    )
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--resume-from-checkpoint", default="auto", help="'auto', 'none', or checkpoint path")
    parser.add_argument("--select-best-by-eval", action="store_true", help="Select best checkpoint via eval_gate.py")
    parser.add_argument("--golden", type=Path, default=GOLDEN_EVAL_PATH)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--max-eval-checkpoints", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--pad-to-multiple-of",
        type=int,
        default=64,
        help="Collator dynamic-pad alignment for Tensor Core efficiency (default: 64; labels/mask pads stay strictly masked)",
    )
    parser.add_argument(
        "--tf32",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable TF32 matmul/cuDNN on Ampere+ BF16-capable GPUs (default: True; use --no-tf32 to disable)",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="When > 0, profile the first N SFT steps with torch.profiler and write <output_dir>/cuda_profile_top15.json",
    )
    parser.add_argument(
        "--local-first-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write checkpoints to local NVMe and background-sync to Drive/network output dirs (default: True)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate config & data on CPU without torch/unsloth")
    args = parser.parse_args(argv)

    alloc_conf = configure_pytorch_cuda_alloc_conf()
    profile_steps = normalize_profile_steps(args.profile_steps)
    pad_multiple = max(1, int(args.pad_to_multiple_of))
    profile = detect_gpu_profile(args.gpu_profile)
    sys_res = detect_system_resources(has_cuda=(profile.vram_gb > 0.0))
    checkpoint_io_plan = plan_checkpoint_io(
        args.output_dir,
        sys_res.fast_stage_dir,
        local_first=bool(args.local_first_checkpoints),
    )
    resume_ckpt = resolve_resume_checkpoint(args.output_dir, args.resume_from_checkpoint)
    trainer_resume_ckpt = resume_ckpt
    if checkpoint_io_plan["enabled"] and not args.dry_run:
        trainer_resume_ckpt, resume_info = resolve_local_first_resume(
            args.output_dir,
            Path(checkpoint_io_plan["trainer_dir"]),
            args.resume_from_checkpoint,
        )
        checkpoint_io_plan["resume"] = resume_info
    else:
        checkpoint_io_plan["resume"] = {
            "spec": (args.resume_from_checkpoint or "auto").strip(),
            "source": resume_ckpt,
            "staged": False,
        }
    preserved = load_resume_preserved_config(args.output_dir, resume_ckpt or trainer_resume_ckpt)

    eff_seq = preserved.get("max_seq_length") or args.max_seq_length or profile.sft_max_seq_length
    default_eff_bs = (
        (args.batch_size * args.grad_accum)
        if (args.batch_size > 0 and args.grad_accum > 0)
        else (args.effective_batch_size or (profile.sft_batch_size * profile.sft_grad_accum))
    )
    eff_total_bs = int(preserved.get("effective_batch_size") or default_eff_bs)
    eff_r = args.lora_r or profile.lora_r
    eff_alpha = args.lora_alpha or profile.lora_alpha
    eff_load_in_4bit = resolve_load_in_4bit(preserved.get("load_in_4bit", args.load_in_4bit), profile)
    mask_prior = bool(preserved.get("mask_prior_assistant_turns", args.mask_prior_assistant_turns))
    drop_truncated_target = bool(preserved.get("drop_truncated_target", args.drop_truncated_target))
    eff_eval_steps = resolve_eval_steps(args.eval_steps, save_steps=args.save_steps)

    if "packing" in preserved:
        packing_spec = "on" if preserved["packing"] else "off"
    else:
        packing_spec = args.packing
    group_by_len_req = bool(preserved.get("group_by_length", args.group_by_length))

    # Dry-run heuristic for hybrid linear attention based on model name (exact module check runs on GPU).
    dry_hybrid_info = {
        "model_type": "qwen3_5" if "qwen3.5" in args.model.lower() or "qwen3_5" in args.model.lower() else "unknown",
        "attn_implementation": "sdpa",
        "is_hybrid_linear_attention": any(tok in args.model.lower() for tok in ("qwen3.5", "qwen3_5", "qwen3-next")),
        "supports_packed_cu_seqlens": False,
    }
    packing_plan = resolve_packing_mode(
        packing_spec,
        hybrid_info=dry_hybrid_info,
        group_by_length_requested=group_by_len_req,
    )
    candidates = build_compute_candidates(
        effective_batch_size=eff_total_bs,
        profile=profile,
        max_seq_length=eff_seq,
        explicit_batch_size=args.batch_size,
        explicit_grad_accum=args.grad_accum,
        explicit_optim=args.optim,
        explicit_grad_ckpt=args.grad_ckpt,
    )
    initial_compute = candidates[0]

    kernel_avail = detect_kernel_availability()
    pretok_dir = resolve_pretokenized_dir(args.pretokenized_dir, args.train_file)
    pretok_check = inspect_pretokenized_dir(
        pretok_dir,
        model=args.model,
        max_seq_length=eff_seq,
        mask_prior_assistant_turns=mask_prior,
        packing=bool(packing_plan["packing"]),
        train_file=args.train_file if args.train_file.is_file() else None,
        val_file=args.val_file if args.val_file.is_file() else None,
        drop_truncated_target=drop_truncated_target,
    )
    pretok_manifest_preview = pretok_check.get("manifest") or {}
    pretok_init_status = (
        "hit_pending_live_tokenizer"
        if pretok_check["usable"]
        else ("fallback" if pretok_check["configured"] else "disabled")
    )
    plan: dict[str, Any] = {
        "mode": "sft_qlora_4bit" if eff_load_in_4bit else "sft_bf16_lora",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "load_in_4bit": eff_load_in_4bit,
        "report_to": args.report_to,
        "enable_thinking": False,
        "language_backbone_only_lora": True,
        "gpu_profile": profile.to_dict(),
        "system_resources": sys_res.to_dict(),
        "kernel_availability": kernel_avail,
        "pytorch_cuda_alloc_conf": alloc_conf,
        "tf32_requested": bool(args.tf32),
        "cuda_profiler": {
            "profile_steps": profile_steps,
            "output_path": str(args.output_dir / "cuda_profile_top15.json") if profile_steps > 0 else None,
        },
        "checkpoint_io": dict(checkpoint_io_plan),
        "packing_decision": packing_plan,
        "compute_candidates": candidates,
        "resumed_preserved_fields": preserved,
        "pretokenized_aot": {
            "status": pretok_init_status,
            "configured": pretok_check["configured"],
            "usable": pretok_check["usable"],
            "loaded": False,
            "path": pretok_check["path"],
            "reasons": pretok_check["reasons"],
            "warnings": pretok_check["warnings"],
            "train_stats": pretok_manifest_preview.get("train_stats"),
            "train_buckets": pretok_manifest_preview.get("train_buckets"),
            "train_truncation_stats": pretok_manifest_preview.get("train_truncation_stats"),
            "val_truncation_stats": pretok_manifest_preview.get("val_truncation_stats"),
        },
        "aot_schedule_mode": args.aot_schedule,
        "effective_hparams": {
            "max_seq_length": eff_seq,
            "per_device_train_batch_size": initial_compute["per_device_train_batch_size"],
            "gradient_accumulation_steps": initial_compute["gradient_accumulation_steps"],
            "effective_batch_size": initial_compute["effective_batch_size"],
            "optim": initial_compute["optim"],
            "gradient_checkpointing": initial_compute["gradient_checkpointing"],
            "packing": packing_plan["packing"],
            "group_by_length": packing_plan["group_by_length"],
            "mask_prior_assistant_turns": mask_prior,
            "drop_truncated_target": drop_truncated_target,
            "lora_r": eff_r,
            "lora_alpha": eff_alpha,
            "load_in_4bit": eff_load_in_4bit,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "learning_rate": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "save_steps": args.save_steps,
            "eval_steps": eff_eval_steps,
            "eval_max_samples": int(args.eval_max_samples),
            "per_device_eval_batch_size": resolve_eval_batch_size(
                int(initial_compute["per_device_train_batch_size"]), profile
            ),
            "pad_to_multiple_of": pad_multiple,
            "persistent_workers": bool(sys_res.dataloader_num_workers > 0),
            "tf32_requested": bool(args.tf32),
            "profile_steps": profile_steps,
            "local_first_checkpoints": bool(checkpoint_io_plan["enabled"]),
            "resume_from_checkpoint": resume_ckpt,
        },
        "train_check": _validate_dataset_file(args.train_file),
        "val_check": _validate_dataset_file(args.val_file),
        "output_dir": str(args.output_dir),
        "telemetry_path": str(args.output_dir / "telemetry.jsonl"),
        "select_best_by_eval": bool(args.select_best_by_eval),
    }

    if args.dry_run:
        if plan["train_check"]["exists"] and (
            plan["train_check"]["bad_rows"] > 0 or plan["train_check"]["think_leaks"] > 0
        ):
            print(json.dumps({"dry_run": "failed", **plan}, indent=2), file=sys.stderr)
            return 2
        print(json.dumps({"dry_run": "ok", **plan}, indent=2))
        return 0

    if not args.train_file.is_file() and not pretok_check["usable"]:
        print(f"Error: training dataset not found: {args.train_file}", file=sys.stderr)
        return 2

    print(
        f"[train_sft] Startup: gpu={profile.name} ({profile.gpu_name}, {profile.vram_gb:.1f} GB) "
        f"| cpu={sys_res.cpu_count} cores | ram={sys_res.ram_avail_gb:.1f}/{sys_res.ram_total_gb:.1f} GB "
        f"| stage_dir={sys_res.fast_stage_dir} | ds_num_proc={sys_res.dataset_num_proc} "
        f"| kernels={kernel_avail} | aot_schedule={args.aot_schedule}",
        file=sys.stderr,
        flush=True,
    )

    print(
        f"[train_sft] Kernel availability: causal_conv1d={kernel_avail.get('causal_conv1d')} "
        f"fla={kernel_avail.get('fla')} flash_attn={kernel_avail.get('flash_attn')} "
        f"| alloc_conf={alloc_conf['action']} ({alloc_conf['setting']}) "
        f"| tf32_requested={bool(args.tf32)} pad_to_multiple_of={pad_multiple} "
        f"profile_steps={profile_steps} "
        f"| checkpoint_io={'local_first_sync' if checkpoint_io_plan['enabled'] else 'direct'} "
        f"({checkpoint_io_plan['reason']})",
        file=sys.stderr,
        flush=True,
    )

    if preserved:
        print(
            f"[train_sft] Resuming {trainer_resume_ckpt or resume_ckpt}; preserved from train_config.json: {preserved}",
            file=sys.stderr,
            flush=True,
        )

    # Lazy GPU imports so CPU dry-runs have zero torch/unsloth dependency.
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset, load_from_disk  # type: ignore[import-not-found]
    from transformers import TrainerCallback  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    tf32_enabled = configure_tf32(
        torch,
        enabled=bool(args.tf32),
        bf16_capable=bool(profile.bf16 and torch.cuda.is_available()),
    )
    plan["tf32_enabled"] = tf32_enabled

    dtype = torch.bfloat16 if profile.bf16 else (torch.float16 if eff_load_in_4bit else None)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=eff_seq,
        dtype=dtype,
        load_in_4bit=eff_load_in_4bit,
    )
    tokenizer = unwrap_text_tokenizer(tokenizer)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    # Re-resolve packing mode using the actual loaded model architecture.
    live_hybrid_info = detect_hybrid_linear_attention(model)
    packing_plan = resolve_packing_mode(
        packing_spec,
        hybrid_info=live_hybrid_info,
        group_by_length_requested=group_by_len_req,
    )
    plan["hybrid_attention_info"] = live_hybrid_info
    plan["packing_decision"] = packing_plan
    if packing_plan.get("warning"):
        print(f"[train_sft] WARNING: {packing_plan['warning']}", file=sys.stderr, flush=True)

    target_modules = resolve_qwen35_language_target_modules(model)
    plan["resolved_target_modules"] = target_modules
    model = FastLanguageModel.get_peft_model(
        model,
        r=eff_r,
        target_modules=target_modules,
        lora_alpha=eff_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
        use_rslora=False,
    )
    # Capture Unsloth's original offloaded gradient-checkpointing callables once before any probes.
    saved_ckpt_funcs = _snapshot_gradient_checkpointing_funcs(model)

    use_packing = bool(packing_plan["packing"])
    use_group_by_len = bool(packing_plan["group_by_length"])
    live_tok_fp = compute_tokenizer_fingerprint(tokenizer)
    plan["tokenizer_fingerprint"] = live_tok_fp

    # Stage II zero-wait AOT Arrow loading (re-validated against live tokenizer & packing mode).
    live_pretok = inspect_pretokenized_dir(
        pretok_dir,
        model=args.model,
        max_seq_length=eff_seq,
        mask_prior_assistant_turns=mask_prior,
        packing=use_packing,
        train_file=args.train_file if args.train_file.is_file() else None,
        val_file=args.val_file if args.val_file.is_file() else None,
        tokenizer=tokenizer,
        drop_truncated_target=drop_truncated_target,
    )
    for warn in live_pretok["warnings"]:
        print(f"[train_sft] AOT manifest notice: {warn}", file=sys.stderr, flush=True)
    plan["pretokenized_aot"].update(
        {
            "configured": live_pretok["configured"],
            "usable": live_pretok["usable"],
            "path": live_pretok["path"],
            "reasons": live_pretok["reasons"],
            "warnings": live_pretok["warnings"],
        }
    )

    def _build_tokenized_dataset(path: Path, *, pack: bool, label: str) -> tuple[Any, float, int, dict[str, Any]]:
        t_tok0 = time.monotonic()
        st = path.stat()
        tok_fp_key = str(live_tok_fp.get("tokenizer_template_fingerprint") or "none")
        cache_key = hashlib.sha256(
            f"{path.name}:{st.st_size}:{int(st.st_mtime)}:{args.model}:{tok_fp_key}:"
            f"{eff_seq}:{mask_prior}:{drop_truncated_target}:{pack}:v3".encode("utf-8")
        ).hexdigest()[:16]
        tok_cache_dir = Path(sys_res.fast_stage_dir) / "spacelang_tok_cache" / cache_key

        if tok_cache_dir.is_dir() and (tok_cache_dir / "dataset_info.json").is_file():
            try:
                ds = load_from_disk(str(tok_cache_dir))
                lengths = ds["length"] if "length" in ds.column_names else [len(x) for x in ds["input_ids"]]
                mean_len = sum(lengths) / max(1, len(lengths))
                max_len = max(lengths, default=eff_seq)
                trunc_sidecar = tok_cache_dir / "truncation_stats.json"
                cached_trunc = (
                    json.loads(trunc_sidecar.read_text(encoding="utf-8-sig"))
                    if trunc_sidecar.is_file()
                    else {
                        "rows_input": len(ds),
                        "rows_kept": len(ds),
                        "rows_dropped_invalid": 0,
                        "rows_dropped_zero_target": 0,
                        "rows_dropped_truncated_target": 0,
                        "rows_dropped_total": 0,
                        "dropped_ratio": 0.0,
                    }
                )
                print(
                    f"[train_sft] Loaded cached tokenized {label} dataset ({len(ds)} rows, "
                    f"mean_len={mean_len:.1f}, max_len={max_len}) in {time.monotonic() - t_tok0:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )
                return ds, mean_len, max_len, cached_trunc
            except Exception:  # noqa: BLE001
                pass

        raw_ds = Dataset.from_json(str(path))
        num_proc = sys_res.dataset_num_proc if len(raw_ds) >= 512 else 1
        print(
            f"[train_sft] Tokenizing {label} ({len(raw_ds)} rows, batched=2048, num_proc={num_proc}, "
            f"pack={pack}, mask_prior={mask_prior}, drop_truncated_target={drop_truncated_target})...",
            file=sys.stderr,
            flush=True,
        )
        map_kwargs: dict[str, Any] = {
            "batched": True,
            "batch_size": 2048,
            "remove_columns": list(raw_ds.column_names),
            "fn_kwargs": {
                "tokenizer": tokenizer,
                "max_seq_length": eff_seq,
                "mask_prior_assistant_turns": mask_prior,
                "drop_truncated_target": drop_truncated_target,
                "include_status": True,
            },
            "desc": f"Tokenize {label}",
        }
        prev_tok_par = os.environ.get("TOKENIZERS_PARALLELISM")
        try:
            if num_proc > 1:
                # Avoid Rust tokenizer thread oversubscription inside multi-proc workers.
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                try:
                    ds = raw_ds.map(_map_tokenize_batch, num_proc=num_proc, **map_kwargs)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[train_sft] Multi-proc map fallback to batched Rust single-proc ({type(exc).__name__}: {exc})",
                        file=sys.stderr,
                        flush=True,
                    )
                    os.environ["TOKENIZERS_PARALLELISM"] = "true"
                    ds = raw_ds.map(_map_tokenize_batch, **map_kwargs)
            else:
                os.environ["TOKENIZERS_PARALLELISM"] = "true"
                ds = raw_ds.map(_map_tokenize_batch, **map_kwargs)
        finally:
            if prev_tok_par is None:
                os.environ.pop("TOKENIZERS_PARALLELISM", None)
            else:
                os.environ["TOKENIZERS_PARALLELISM"] = prev_tok_par

        ds, trunc_stats = finalize_tokenized_dataset(ds)

        if pack:
            packed_rows = pack_tokenized_examples(ds.to_list(), max_seq_length=eff_seq)
            ds = Dataset.from_list(packed_rows)

        lengths = ds["length"] if len(ds) > 0 and "length" in ds.column_names else []
        mean_len = sum(lengths) / max(1, len(lengths))
        max_len = max(lengths, default=eff_seq)
        elapsed_tok = time.monotonic() - t_tok0
        print(
            f"[train_sft] Tokenized {label}: kept {trunc_stats['rows_kept']}/{trunc_stats['rows_input']} rows "
            f"(dropped: truncated_target={trunc_stats['rows_dropped_truncated_target']}, "
            f"zero_target={trunc_stats['rows_dropped_zero_target']}, "
            f"invalid={trunc_stats['rows_dropped_invalid']}, "
            f"ratio={trunc_stats['dropped_ratio'] * 100:.2f}%) in {elapsed_tok:.1f}s "
            f"({len(ds) / max(1e-3, elapsed_tok):.0f} rows/s, mean_len={mean_len:.1f}, max_len={max_len})",
            file=sys.stderr,
            flush=True,
        )

        # Save to fast local Arrow cache when >= 2 GB free so restarts/resumes are instant.
        try:
            tok_cache_dir.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(tok_cache_dir.parent).free >= 2 * 1024**3:
                tmp_dir = tok_cache_dir.with_name(f"{tok_cache_dir.name}.tmp.{os.getpid()}")
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                ds.save_to_disk(str(tmp_dir))
                write_json_atomic(tmp_dir / "truncation_stats.json", trunc_stats)
                if not tok_cache_dir.exists():
                    os.replace(tmp_dir, tok_cache_dir)
                else:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
        except OSError:
            pass

        return ds, mean_len, max_len, trunc_stats

    train_ds = None
    val_ds = None
    train_lengths: list[int] = []
    train_stats: dict[str, Any] = {}
    train_buckets: list[dict[str, Any]] = []
    train_trunc_stats: dict[str, Any] | None = None
    val_trunc_stats: dict[str, Any] | None = None
    mean_train_len = 0.0
    max_train_len = eff_seq

    if live_pretok["usable"] and pretok_dir is not None:
        t_aot0 = time.monotonic()
        staged_pretok, pretok_was_staged = maybe_stage_dir_locally(
            pretok_dir, stage_mode=args.stage_local, stage_dir=sys_res.fast_stage_dir
        )
        manifest = live_pretok["manifest"] or {}
        train_arrow_path = staged_pretok / str(manifest.get("train_arrow") or "train_arrow")
        val_arrow_name = manifest.get("val_arrow")
        val_arrow_path = (staged_pretok / str(val_arrow_name)) if val_arrow_name else None
        try:
            train_ds = load_from_disk(str(train_arrow_path))
            if val_arrow_path is not None and val_arrow_path.is_dir():
                loaded_val = load_from_disk(str(val_arrow_path))
                val_ds = loaded_val if len(loaded_val) > 0 else None
            train_lengths = (
                [int(x) for x in train_ds["length"]]
                if len(train_ds) > 0 and "length" in train_ds.column_names
                else [len(x) for x in train_ds["input_ids"]]
            )
            train_stats, train_buckets = compute_length_stats_and_buckets(
                train_lengths,
                max_seq_length=eff_seq,
            )
            train_trunc_stats = manifest.get("train_truncation_stats")
            val_trunc_stats = manifest.get("val_truncation_stats")
            mean_train_len = float(train_stats["mean"])
            max_train_len = int(train_stats["max"] or eff_seq)
            load_s = round(time.monotonic() - t_aot0, 2)
            plan["local_staging"] = {
                "pretokenized_staged": pretok_was_staged,
                "pretokenized_path_used": str(staged_pretok),
                "stage_and_load_seconds": load_s,
            }
            plan["pretokenized_aot"].update(
                {
                    "status": "hit",
                    "loaded": True,
                    "staged_locally": pretok_was_staged,
                    "load_seconds": load_s,
                    "train_stats": train_stats,
                    "train_buckets": train_buckets,
                    "train_truncation_stats": train_trunc_stats,
                    "val_truncation_stats": val_trunc_stats,
                }
            )
            trunc_msg = ""
            if isinstance(train_trunc_stats, Mapping):
                trunc_msg = (
                    f", dropped_truncated={train_trunc_stats.get('rows_dropped_truncated_target', 0)}"
                    f", dropped_zero={train_trunc_stats.get('rows_dropped_zero_target', 0)}"
                )
            print(
                f"[train_sft] Loaded Stage I AOT pre-tokenized dataset ({len(train_ds)} train"
                f"{f', {len(val_ds)} val' if val_ds is not None else ''}, "
                f"mean_len={mean_train_len:.1f}, p95={train_stats['p95']}, max_len={max_train_len}{trunc_msg}) "
                f"in {load_s:.2f}s (staged={pretok_was_staged})",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"[train_sft] Stage I AOT Arrow load failed ({type(exc).__name__}: {exc}); falling back to live tokenization",
                file=sys.stderr,
                flush=True,
            )
            train_ds = None
            val_ds = None
            plan["pretokenized_aot"]["status"] = "fallback"
            plan["pretokenized_aot"]["loaded"] = False
            plan["pretokenized_aot"]["reasons"] = [*live_pretok["reasons"], f"load_error: {exc}"]
    elif live_pretok["configured"]:
        print(
            f"[train_sft] Pre-tokenized dir skipped ({'; '.join(live_pretok['reasons'])}); falling back to live tokenization",
            file=sys.stderr,
            flush=True,
        )
        plan["pretokenized_aot"]["status"] = "fallback"
        plan["pretokenized_aot"]["loaded"] = False
    else:
        plan["pretokenized_aot"]["status"] = "disabled"
        plan["pretokenized_aot"]["loaded"] = False

    if train_ds is None:
        if not args.train_file.is_file():
            print(f"Error: training dataset not found: {args.train_file}", file=sys.stderr)
            return 2
        # Stage Drive-mounted JSONL datasets to local fast storage before live tokenization.
        t_stage0 = time.monotonic()
        staged_train, train_was_staged = maybe_stage_file_locally(
            args.train_file, stage_mode=args.stage_local, stage_dir=sys_res.fast_stage_dir
        )
        staged_val, val_was_staged = (
            maybe_stage_file_locally(args.val_file, stage_mode=args.stage_local, stage_dir=sys_res.fast_stage_dir)
            if args.val_file.is_file()
            else (args.val_file, False)
        )
        plan["local_staging"] = {
            "train_staged": train_was_staged,
            "train_path_used": str(staged_train),
            "val_staged": val_was_staged,
            "val_path_used": str(staged_val) if args.val_file.is_file() else None,
            "stage_seconds": round(time.monotonic() - t_stage0, 2),
        }
        if train_was_staged or val_was_staged:
            print(
                f"[train_sft] Local staging ready in {plan['local_staging']['stage_seconds']:.1f}s "
                f"(train={staged_train})",
                file=sys.stderr,
                flush=True,
            )

        train_ds, mean_train_len, max_train_len, train_trunc_stats = _build_tokenized_dataset(
            staged_train, pack=use_packing, label="train"
        )
        train_lengths = (
            [int(x) for x in train_ds["length"]]
            if len(train_ds) > 0 and "length" in train_ds.column_names
            else [len(x) for x in train_ds["input_ids"]]
        )
        train_stats, train_buckets = compute_length_stats_and_buckets(
            train_lengths,
            max_seq_length=eff_seq,
        )
        val_ds = None
        if args.val_file.is_file():
            val_ds, _, _, val_trunc_stats = _build_tokenized_dataset(staged_val, pack=False, label="val")
            if len(val_ds) == 0:
                val_ds = None

    # Prepare mid-run eval dataset (optional deterministic uniform-stride cap; full val stays intact on disk).
    val_rows_total = len(val_ds) if val_ds is not None else 0
    eval_ds_for_trainer = None
    if val_ds is not None and eff_eval_steps is not None:
        if args.eval_max_samples > 0 and len(val_ds) > args.eval_max_samples:
            eval_indices = subsample_eval_indices(len(val_ds), args.eval_max_samples)
            eval_ds_for_trainer = val_ds.select(eval_indices)
            print(
                f"[train_sft] Mid-run eval: {len(eval_ds_for_trainer)}/{len(val_ds)} uniform-stride rows "
                f"every {eff_eval_steps} steps (save_steps={args.save_steps})",
                file=sys.stderr,
                flush=True,
            )
        else:
            eval_ds_for_trainer = val_ds
            print(
                f"[train_sft] Mid-run eval: full {len(val_ds)} val rows every {eff_eval_steps} steps "
                f"(save_steps={args.save_steps})",
                file=sys.stderr,
                flush=True,
            )
    elif val_ds is not None and eff_eval_steps is None:
        print(
            "[train_sft] Mid-run eval disabled (--eval-steps -1); val set preserved for post-run eval.",
            file=sys.stderr,
            flush=True,
        )

    # Run 1-step worst-case VRAM probe on the compute ladder (unless disabled).
    if args.vram_probe and torch.cuda.is_available():
        probe_len = min(eff_seq, max(256, max_train_len))
        chosen_compute, probe_report = probe_best_compute_config(
            model,
            candidates,
            probe_seq_len=probe_len,
            vram_target_ratio=args.vram_target_ratio,
            packed=use_packing,
            saved_funcs=saved_ckpt_funcs,
        )
        print(
            f"[train_sft] VRAM probe selected: bs={chosen_compute['per_device_train_batch_size']} "
            f"ga={chosen_compute['gradient_accumulation_steps']} "
            f"grad_ckpt={chosen_compute['gradient_checkpointing']} "
            f"optim={chosen_compute['optim']} (probe_len={probe_len})",
            file=sys.stderr,
            flush=True,
        )
    else:
        chosen_compute = dict(candidates[-1])
        _set_model_gradient_checkpointing(
            model, str(chosen_compute["gradient_checkpointing"]), saved_funcs=saved_ckpt_funcs
        )
        probe_report = {"skipped": True, "reason": "disabled_or_no_cuda"}

    # Strategy C: probe highest OOM-safe `grad_ckpt="none"` bucket cutoff & verify Dynamo stability.
    aot_schedule = probe_aot_grad_ckpt_schedule(
        model,
        chosen_compute=chosen_compute,
        lengths_or_buckets=train_lengths if train_lengths else train_buckets,
        max_seq_length=eff_seq,
        max_train_len=max_train_len,
        vram_target_ratio=args.vram_target_ratio,
        packed=use_packing,
        saved_funcs=saved_ckpt_funcs,
        schedule_mode=args.aot_schedule,
    )
    if aot_schedule.get("active"):
        dc = aot_schedule.get("dynamo_check") or {}
        print(
            f"[train_sft] Strategy C AOT schedule ACTIVE: no_ckpt_max_seq_len={aot_schedule['no_ckpt_max_seq_len']} "
            f"(covered_rows={aot_schedule['covered_row_ratio']*100:.1f}%, "
            f"speedup={dc.get('speedup')}x, delta_recompiles={dc.get('delta_recompiles')})",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            f"[train_sft] Strategy C AOT schedule inactive ({aot_schedule.get('reason')}); "
            f"using static grad_ckpt={chosen_compute['gradient_checkpointing']}",
            file=sys.stderr,
            flush=True,
        )

    plan["vram_probe"] = probe_report
    plan["aot_schedule"] = aot_schedule
    plan["assistant_only_loss"] = True
    plan["dataset_token_stats"] = {
        "train_rows": len(train_ds),
        "val_rows": val_rows_total,
        "val_rows_total": val_rows_total,
        "val_rows_used": len(eval_ds_for_trainer) if eval_ds_for_trainer is not None else 0,
        "mean_train_seq_len": round(mean_train_len, 1),
        "max_train_seq_len": max_train_len,
        "percentiles": train_stats,
        "buckets": train_buckets,
        "train_truncation_stats": train_trunc_stats,
        "val_truncation_stats": val_trunc_stats,
    }
    eval_batch_size = resolve_eval_batch_size(int(chosen_compute["per_device_train_batch_size"]), profile)
    plan["effective_hparams"].update(
        {
            "per_device_train_batch_size": chosen_compute["per_device_train_batch_size"],
            "gradient_accumulation_steps": chosen_compute["gradient_accumulation_steps"],
            "effective_batch_size": chosen_compute["effective_batch_size"],
            "optim": chosen_compute["optim"],
            "gradient_checkpointing": chosen_compute["gradient_checkpointing"],
            "aot_no_ckpt_max_seq_len": int(aot_schedule.get("no_ckpt_max_seq_len") or 0),
            "packing": use_packing,
            "group_by_length": use_group_by_len,
            "mask_prior_assistant_turns": mask_prior,
            "drop_truncated_target": drop_truncated_target,
            "eval_steps": eff_eval_steps,
            "eval_max_samples": int(args.eval_max_samples),
            "per_device_eval_batch_size": eval_batch_size,
            "pad_to_multiple_of": pad_multiple,
            "persistent_workers": bool(sys_res.dataloader_num_workers > 0),
            "tf32_enabled": bool(plan.get("tf32_enabled", False)),
            "profile_steps": profile_steps,
            "local_first_checkpoints": bool(checkpoint_io_plan["enabled"]),
            "resume_from_checkpoint": trainer_resume_ckpt,
            "save_total_limit": int(args.save_total_limit),
            "max_eval_checkpoints": int(args.max_eval_checkpoints),
        }
    )
    estimated_total_steps = estimate_total_optimizer_steps(
        len(train_ds),
        int(chosen_compute["effective_batch_size"]),
        float(args.epochs),
        int(args.max_steps),
    )
    plan["effective_hparams"]["estimated_total_optimizer_steps"] = estimated_total_steps
    print(
        f"[train_sft] Effective schedule: effective_batch_size={int(chosen_compute['effective_batch_size'])} "
        f"per_device_bs={int(chosen_compute['per_device_train_batch_size'])} "
        f"grad_accum={int(chosen_compute['gradient_accumulation_steps'])} "
        f"epochs={args.epochs} lr={args.lr:.12g} save_steps={args.save_steps} "
        f"eval_steps={eff_eval_steps} save_total_limit={args.save_total_limit} "
        f"max_seq_length={eff_seq} load_in_4bit={eff_load_in_4bit} "
        f"eval_bs={eval_batch_size} pad_multiple={pad_multiple} "
        f"tf32={plan.get('tf32_enabled', False)} profile_steps={profile_steps} "
        f"persistent_workers={bool(sys_res.dataloader_num_workers > 0)} "
        f"train_rows={len(train_ds)} estimated_total_optimizer_steps={estimated_total_steps}",
        file=sys.stderr,
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trainer_output_dir = Path(checkpoint_io_plan["trainer_dir"]) if checkpoint_io_plan["enabled"] else args.output_dir
    if checkpoint_io_plan["enabled"]:
        trainer_output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_dir / "aot_schedule.json", aot_schedule)
    write_json_atomic(args.output_dir / "train_config.json", plan)

    sft_cfg = _build_sft_config(
        SFTConfig,
        output_dir=trainer_output_dir,
        max_seq_length=eff_seq,
        batch_size=int(chosen_compute["per_device_train_batch_size"]),
        grad_accum=int(chosen_compute["gradient_accumulation_steps"]),
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=profile.bf16,
        optim=str(chosen_compute["optim"]),
        group_by_length=use_group_by_len,
        sys_res=sys_res,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        has_val=eval_ds_for_trainer is not None,
        seed=args.seed,
        eval_steps=eff_eval_steps,
        eval_batch_size=eval_batch_size,
        report_to=args.report_to,
    )

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    collator = AssistantOnlyCollator(
        pad_token_id=pad_id,
        packed=use_packing,
        pad_to_multiple_of=pad_multiple,
    )
    telemetry_cb = _build_telemetry_callback(
        telemetry_path=args.output_dir / "telemetry.jsonl",
        effective_batch_size=int(chosen_compute["effective_batch_size"]),
        mean_seq_len=mean_train_len,
    )
    callbacks: list[Any] = [telemetry_cb]

    checkpoint_syncer: BackgroundCheckpointSyncer | None = None
    if checkpoint_io_plan["enabled"]:
        checkpoint_syncer = BackgroundCheckpointSyncer(
            local_dir=trainer_output_dir,
            remote_dir=args.output_dir,
        )

        class _LocalFirstCheckpointSyncCallback(TrainerCallback):
            def __init__(self) -> None:
                self._seen_error_count = 0

            def on_save(self, args_: Any, state: Any, control: Any, **kwargs: Any) -> Any:
                del kwargs
                errs = checkpoint_syncer.errors
                if len(errs) > self._seen_error_count:
                    new_errs = errs[self._seen_error_count :]
                    self._seen_error_count = len(errs)
                    print(
                        f"[checkpoint_sync] WARNING: {len(new_errs)} prior background sync failure(s): "
                        + "; ".join(new_errs),
                        file=sys.stderr,
                        flush=True,
                    )
                submit_checkpoint_step(
                    checkpoint_syncer,
                    Path(args_.output_dir),
                    int(getattr(state, "global_step", 0) or 0),
                )
                return control

        callbacks.append(_LocalFirstCheckpointSyncCallback())

    profile_cb: Any = None
    profile_summary_path = args.output_dir / "cuda_profile_top15.json"
    if profile_steps > 0:
        try:
            from torch.profiler import ProfilerActivity, profile as torch_profile

            activities = [ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(ProfilerActivity.CUDA)
            profiler_obj = torch_profile(
                activities=activities,
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
            )
            profiler_obj.__enter__()
            profile_cb = _build_cuda_profile_callback(
                TrainerCallback,
                profiler_obj,
                profile_summary_path,
                profile_steps,
            )
            callbacks.append(profile_cb)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[train_sft] CUDA profiler unavailable ({type(exc).__name__}: {exc}); continuing without profiling",
                file=sys.stderr,
                flush=True,
            )
            profile_cb = None

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds_for_trainer,
        "args": sft_cfg,
        "data_collator": collator,
        "callbacks": callbacks,
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    aot_controller: AOTGradCkptController | None = None
    if aot_schedule.get("active") and int(aot_schedule.get("no_ckpt_max_seq_len") or 0) > 0:
        aot_controller = AOTGradCkptController(
            model,
            no_ckpt_max_seq_len=int(aot_schedule["no_ckpt_max_seq_len"]),
            baseline_mode=str(chosen_compute["gradient_checkpointing"]),
            saved_funcs=saved_ckpt_funcs,
        ).attach()

    prev_signal_handlers: dict[Any, Any] = {}
    preempted_signals: list[int] = []
    flushing_event = threading.Event()
    if checkpoint_syncer is not None:
        # Never acquire `checkpoint_syncer._cond` inside a signal handler (re-entrant deadlock risk);
        # raise KeyboardInterrupt so the main-thread `finally:` block flushes and closes cleanly,
        # and ignore repeated SIGTERMs once `flushing_event` is set during the final drain.
        _checkpoint_sync_signal = make_preemption_signal_handler(
            preempted_signals,
            flushing_event=flushing_event,
        )

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                prev_signal_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _checkpoint_sync_signal)
            except (ValueError, OSError):
                pass

    train_result: Any = None
    try:
        train_result = trainer.train(resume_from_checkpoint=trainer_resume_ckpt)
    finally:
        flushing_event.set()
        try:
            if aot_controller is not None:
                aot_controller.detach()
            if profile_cb is not None:
                profiler_summary = profile_cb.finish()
                if profiler_summary is not None:
                    plan["cuda_profiler"]["completed"] = True
                    plan["cuda_profiler"]["summary_path"] = str(profile_summary_path)
                    plan["cuda_profiler"]["top_kernel_count"] = len(profiler_summary.get("kernels", []))
            if checkpoint_syncer is not None:
                sync_timeout = 30.0 if preempted_signals else None
                sync_result = checkpoint_syncer.close(timeout=sync_timeout)
                if preempted_signals:
                    sync_result["preempted_signals"] = list(preempted_signals)
                checkpoint_io_plan["sync_result"] = sync_result
                plan["checkpoint_io"] = dict(checkpoint_io_plan)
                trainer_state_src = trainer_output_dir / "trainer_state.json"
                if trainer_state_src.is_file():
                    try:
                        shutil.copy2(trainer_state_src, args.output_dir / "trainer_state.json")
                    except OSError:
                        pass
            write_json_atomic(args.output_dir / "train_config.json", plan)
        finally:
            for sig, handler in prev_signal_handlers.items():
                try:
                    signal.signal(sig, handler)
                except (ValueError, OSError):
                    pass

    if aot_controller is not None:
        aot_schedule = {**aot_schedule, "runtime_stats": aot_controller.stats()}
        write_json_atomic(args.output_dir / "aot_schedule.json", aot_schedule)

    final_adapter = args.output_dir / "final_adapter"
    final_adapter.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_adapter))
    tokenizer.save_pretrained(str(final_adapter))

    summary: dict[str, Any] = {
        "status": "ok",
        "final_adapter": str(final_adapter),
        "global_step": int(getattr(train_result, "global_step", 0)),
        "training_loss": float(getattr(train_result, "training_loss", 0.0)),
        "target_modules": target_modules,
        "load_in_4bit": eff_load_in_4bit,
        "assistant_only_loss": True,
        "mask_prior_assistant_turns": mask_prior,
        "packing": use_packing,
        "group_by_length": use_group_by_len,
        "chosen_compute": chosen_compute,
        "aot_schedule": aot_schedule,
        "kernel_availability": kernel_avail,
        "tf32_enabled": bool(plan.get("tf32_enabled", False)),
        "per_device_eval_batch_size": eval_batch_size,
        "pad_to_multiple_of": pad_multiple,
        "profile_steps": profile_steps,
        "cuda_profile_top15": str(profile_summary_path) if profile_cb is not None else None,
        "checkpoint_io": plan.get("checkpoint_io"),
        "pretokenized_aot_loaded": bool(plan["pretokenized_aot"].get("loaded")),
        "telemetry_path": str(args.output_dir / "telemetry.jsonl"),
    }

    del trainer
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    if args.select_best_by_eval:
        selection = _select_best_checkpoint(
            base_model=args.model,
            output_dir=args.output_dir,
            final_adapter=final_adapter,
            golden_path=args.golden,
            baseline_path=args.baseline,
            max_seq_length=eff_seq,
            eval_batch_size=profile.eval_batch_size,
            eval_limit=args.eval_limit,
            max_candidates=args.max_eval_checkpoints,
        )
        summary["checkpoint_selection"] = selection

    write_json_atomic(args.output_dir / "train_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
