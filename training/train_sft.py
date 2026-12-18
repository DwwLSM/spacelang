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
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    GOLDEN_EVAL_PATH,
    GPUProfile,
    SystemResources,
    append_jsonl,
    detect_gpu_profile,
    detect_system_resources,
    format_messages_qwen35,
    has_think_leak,
    iter_jsonl,
    read_host_memory_gb,
    resolve_qwen35_language_target_modules,
    unwrap_text_tokenizer,
    write_json_atomic,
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


def tokenize_and_mask_batch(
    tokenizer: Any,
    batch_messages: Sequence[Any],
    *,
    max_seq_length: int,
    mask_prior_assistant_turns: bool = True,
) -> dict[str, list[Any]]:
    """Batched equivalent of `tokenize_and_mask_conversation` (bit-for-bit identical output).

    Formats all conversations & prompt prefixes in a batch and encodes them in two batched
    Rust tokenizer calls, giving 10-30x speedup over per-row `tok.encode()` loops while
    preserving exact `-100` masking on system/user and non-final `error_repair` turns.
    """
    valid_convs: list[tuple[list[dict[str, str]], list[int]]] = []
    full_texts: list[str] = []
    span_texts: list[str] = []
    # Each span entry: `(conv_slot, prefix_idx, upto_idx_or_none)`
    span_refs: list[tuple[int, int, int | None]] = []

    for raw_msgs in batch_messages:
        if not isinstance(raw_msgs, (list, tuple)) or len(raw_msgs) < 2:
            continue
        msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in raw_msgs]
        if msg_list[-1]["role"] != "assistant":
            continue
        assistant_indices = [i for i, m in enumerate(msg_list) if m["role"] == "assistant"]
        if not assistant_indices:
            continue
        target_indices = [assistant_indices[-1]] if mask_prior_assistant_turns else assistant_indices

        conv_slot = len(valid_convs)
        valid_convs.append((msg_list, target_indices))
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
            span_refs.append((conv_slot, prefix_i, upto_i))

    if not valid_convs:
        return {"input_ids": [], "labels": [], "attention_mask": [], "length": []}

    full_ids_batch = _encode_batch_no_special(tokenizer, full_texts)
    span_ids_batch = _encode_batch_no_special(tokenizer, span_texts)

    # Group span descriptors by conv_slot.
    spans_by_conv: list[list[tuple[int, int | None]]] = [[] for _ in range(len(valid_convs))]
    for conv_slot, prefix_i, upto_i in span_refs:
        spans_by_conv[conv_slot].append((prefix_i, upto_i))

    out_ids: list[list[int]] = []
    out_labels: list[list[int]] = []
    out_mask: list[list[int]] = []
    out_len: list[int] = []

    for conv_slot, full_ids in enumerate(full_ids_batch):
        if not full_ids:
            continue
        labels = [-100] * len(full_ids)
        for prefix_i, upto_i in spans_by_conv[conv_slot]:
            start = _common_prefix_len(full_ids, span_ids_batch[prefix_i])
            end = len(full_ids) if upto_i is None else _common_prefix_len(full_ids, span_ids_batch[upto_i])
            for pos in range(start, min(end, len(full_ids))):
                labels[pos] = full_ids[pos]

        if max_seq_length > 0 and len(full_ids) > max_seq_length:
            full_ids = full_ids[:max_seq_length]
            labels = labels[:max_seq_length]

        if not any(lbl != -100 for lbl in labels):
            continue

        out_ids.append(full_ids)
        out_labels.append(labels)
        out_mask.append([1] * len(full_ids))
        out_len.append(len(full_ids))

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
) -> dict[str, list[Any]]:
    """Top-level picklable adapter for `datasets.Dataset.map(batched=True, num_proc=...)`."""
    return tokenize_and_mask_batch(
        tokenizer,
        batch.get("messages") or [],
        max_seq_length=max_seq_length,
        mask_prior_assistant_turns=mask_prior_assistant_turns,
    )


def detect_kernel_availability() -> dict[str, bool]:
    """Non-blocking spec check for optional CUDA kernels (zero imports, zero source builds)."""
    return {
        name: (importlib.util.find_spec(name) is not None)
        for name in ("causal_conv1d", "fla", "flash_attn", "xformers")
    }


def tokenize_and_mask_conversation(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    max_seq_length: int,
    mask_prior_assistant_turns: bool = True,
) -> dict[str, Any] | None:
    """Tokenize a Qwen3.5 non-thinking conversation with exact assistant-only label masking.

    When `mask_prior_assistant_turns=True` (default), masks ALL system/user turns AND
    any earlier assistant turns (e.g. intentionally broken turn-1 code in `error_repair`)
    with `-100`, computing loss strictly on the final verified assistant turn + EOS.
    """
    msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    if len(msg_list) < 2 or msg_list[-1]["role"] != "assistant":
        return None

    full_text = format_messages_qwen35(
        tokenizer,
        msg_list,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    full_ids = _encode_no_special(tokenizer, full_text)
    if not full_ids:
        return None

    labels = [-100] * len(full_ids)
    assistant_indices = [i for i, m in enumerate(msg_list) if m["role"] == "assistant"]
    target_indices = [assistant_indices[-1]] if mask_prior_assistant_turns else assistant_indices

    for idx in target_indices:
        prefix_text = format_messages_qwen35(
            tokenizer,
            msg_list[:idx],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prefix_ids = _encode_no_special(tokenizer, prefix_text)
        start = _common_prefix_len(full_ids, prefix_ids)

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
        full_ids = full_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    if not any(lbl != -100 for lbl in labels):
        return None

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
        pad_to_multiple_of: int = 8,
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
    """Resolve `--packing auto|on|off` safely for hybrid linear-attention vs. full-attention."""
    req = (requested or "auto").strip().lower()
    is_hybrid = bool(hybrid_info.get("is_hybrid_linear_attention", False))
    safe_hybrid_pack = bool(hybrid_info.get("supports_packed_cu_seqlens", False))

    if req == "off":
        return {
            "packing": False,
            "group_by_length": bool(group_by_length_requested),
            "reason": "explicit_off",
            "warning": None,
        }
    if req == "on":
        warn = None
        if is_hybrid and not safe_hybrid_pack:
            warn = (
                "Hybrid linear-attention (GatedDeltaNet/causal_conv1d) detected without verified "
                "FA2 cu_seqlens isolation; packing=True is enabled by explicit --packing on override."
            )
        return {
            "packing": True,
            "group_by_length": False,
            "reason": "explicit_on",
            "warning": warn,
        }
    # auto
    if is_hybrid and not safe_hybrid_pack:
        return {
            "packing": False,
            "group_by_length": bool(group_by_length_requested),
            "reason": "auto_disabled_for_hybrid_linear_attention_sdpa_using_group_by_length",
            "warning": None,
        }
    return {
        "packing": True,
        "group_by_length": False,
        "reason": "auto_enabled_verified_safe",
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
        if profile.vram_gb >= 70.0:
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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Probe the compute ladder with 1 worst-case synthetic forward+backward step."""
    import torch  # type: ignore[import-not-found]

    if not torch.cuda.is_available() or not candidates:
        chosen = dict(candidates[-1]) if candidates else {}
        return chosen, {"skipped": True, "reason": "no_cuda"}

    saved_ckpt_funcs = _snapshot_gradient_checkpointing_funcs(model)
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
        "report_to": "none",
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
    if has_val:
        if "eval_strategy" in params:
            kwargs["eval_strategy"] = "steps"
            kwargs["eval_steps"] = save_steps
        elif "evaluation_strategy" in params:
            kwargs["evaluation_strategy"] = "steps"
            kwargs["eval_steps"] = save_steps
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return SFTConfig(**kwargs)


# ------------------------------------------------------------------ CLI Entry Point


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceLang Qwen3.5-4B BF16 LoRA SFT Trainer")
    parser.add_argument("--train-file", type=Path, default=Path("training/data/dataset_v1/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("training/data/dataset_v1/val.jsonl"))
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("training/outputs/sft_run01"))
    parser.add_argument(
        "--gpu-profile",
        default="auto",
        choices=("auto", "l4", "a100", "a100-40", "a100-80", "g4", "g4-96", "cpu"),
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
    parser.add_argument("--vram-target-ratio", type=float, default=0.80, help="Max VRAM fraction for compute ladder probe")
    parser.add_argument(
        "--vram-probe",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run 1-step synthetic VRAM probe before training to pick fastest safe micro-batch/grad_ckpt",
    )
    parser.add_argument("--stage-local", default="auto", choices=("auto", "on", "off"), help="Stage Drive files locally")
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--resume-from-checkpoint", default="auto", help="'auto', 'none', or checkpoint path")
    parser.add_argument("--select-best-by-eval", action="store_true", help="Select best checkpoint via eval_gate.py")
    parser.add_argument("--golden", type=Path, default=GOLDEN_EVAL_PATH)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--eval-limit", type=int, default=0)
    parser.add_argument("--max-eval-checkpoints", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--dry-run", action="store_true", help="Validate config & data on CPU without torch/unsloth")
    args = parser.parse_args(argv)

    profile = detect_gpu_profile(args.gpu_profile)
    sys_res = detect_system_resources(has_cuda=(profile.vram_gb > 0.0))
    resume_ckpt = resolve_resume_checkpoint(args.output_dir, args.resume_from_checkpoint)
    preserved = load_resume_preserved_config(args.output_dir, resume_ckpt)

    eff_seq = preserved.get("max_seq_length") or args.max_seq_length or profile.sft_max_seq_length
    default_eff_bs = (
        (args.batch_size * args.grad_accum)
        if (args.batch_size > 0 and args.grad_accum > 0)
        else (args.effective_batch_size or (profile.sft_batch_size * profile.sft_grad_accum))
    )
    eff_total_bs = int(preserved.get("effective_batch_size") or default_eff_bs)
    eff_r = args.lora_r or profile.lora_r
    eff_alpha = args.lora_alpha or profile.lora_alpha
    mask_prior = bool(preserved.get("mask_prior_assistant_turns", args.mask_prior_assistant_turns))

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
    plan: dict[str, Any] = {
        "mode": "sft_bf16_lora",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "load_in_4bit": False,
        "enable_thinking": False,
        "language_backbone_only_lora": True,
        "gpu_profile": profile.to_dict(),
        "system_resources": sys_res.to_dict(),
        "kernel_availability": kernel_avail,
        "packing_decision": packing_plan,
        "compute_candidates": candidates,
        "resumed_preserved_fields": preserved,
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
            "lora_r": eff_r,
            "lora_alpha": eff_alpha,
            "epochs": args.epochs,
            "max_steps": args.max_steps,
            "learning_rate": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "weight_decay": args.weight_decay,
            "save_steps": args.save_steps,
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

    if not args.train_file.is_file():
        print(f"Error: training dataset not found: {args.train_file}", file=sys.stderr)
        return 2

    print(
        f"[train_sft] Startup: gpu={profile.name} ({profile.gpu_name}, {profile.vram_gb:.1f} GB) "
        f"| cpu={sys_res.cpu_count} cores | ram={sys_res.ram_avail_gb:.1f}/{sys_res.ram_total_gb:.1f} GB "
        f"| stage_dir={sys_res.fast_stage_dir} | ds_num_proc={sys_res.dataset_num_proc} "
        f"| kernels={kernel_avail}",
        file=sys.stderr,
        flush=True,
    )

    if preserved:
        print(
            f"[train_sft] Resuming {resume_ckpt}; preserved from train_config.json: {preserved}",
            file=sys.stderr,
            flush=True,
        )

    # Stage Drive-mounted datasets to local fast storage before tokenization.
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

    # Lazy GPU imports so CPU dry-runs have zero torch/unsloth dependency.
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset, load_from_disk  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    dtype = torch.bfloat16 if profile.bf16 else None
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=eff_seq,
        dtype=dtype,
        load_in_4bit=False,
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

    use_packing = bool(packing_plan["packing"])
    use_group_by_len = bool(packing_plan["group_by_length"])

    def _build_tokenized_dataset(path: Path, *, pack: bool, label: str) -> tuple[Any, float, int]:
        t_tok0 = time.monotonic()
        st = path.stat()
        cache_key = hashlib.sha256(
            f"{path.name}:{st.st_size}:{int(st.st_mtime)}:{args.model}:{eff_seq}:{mask_prior}:{pack}:v2".encode("utf-8")
        ).hexdigest()[:16]
        tok_cache_dir = Path(sys_res.fast_stage_dir) / "spacelang_tok_cache" / cache_key

        if tok_cache_dir.is_dir() and (tok_cache_dir / "dataset_info.json").is_file():
            try:
                ds = load_from_disk(str(tok_cache_dir))
                lengths = ds["length"] if "length" in ds.column_names else [len(x) for x in ds["input_ids"]]
                mean_len = sum(lengths) / max(1, len(lengths))
                max_len = max(lengths, default=eff_seq)
                print(
                    f"[train_sft] Loaded cached tokenized {label} dataset ({len(ds)} rows, "
                    f"mean_len={mean_len:.1f}, max_len={max_len}) in {time.monotonic() - t_tok0:.2f}s",
                    file=sys.stderr,
                    flush=True,
                )
                return ds, mean_len, max_len
            except Exception:  # noqa: BLE001
                pass

        raw_ds = Dataset.from_json(str(path))
        num_proc = sys_res.dataset_num_proc if len(raw_ds) >= 512 else 1
        print(
            f"[train_sft] Tokenizing {label} ({len(raw_ds)} rows, batched=2048, num_proc={num_proc}, "
            f"pack={pack}, mask_prior={mask_prior})...",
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

        if pack:
            packed_rows = pack_tokenized_examples(ds.to_list(), max_seq_length=eff_seq)
            ds = Dataset.from_list(packed_rows)

        lengths = ds["length"] if len(ds) > 0 and "length" in ds.column_names else []
        mean_len = sum(lengths) / max(1, len(lengths))
        max_len = max(lengths, default=eff_seq)
        elapsed_tok = time.monotonic() - t_tok0
        print(
            f"[train_sft] Tokenized {label}: {len(ds)} rows in {elapsed_tok:.1f}s "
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
                if not tok_cache_dir.exists():
                    os.replace(tmp_dir, tok_cache_dir)
                else:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
        except OSError:
            pass

        return ds, mean_len, max_len

    train_ds, mean_train_len, max_train_len = _build_tokenized_dataset(staged_train, pack=use_packing, label="train")
    val_ds = None
    if args.val_file.is_file():
        val_ds, _, _ = _build_tokenized_dataset(staged_val, pack=False, label="val")
        if len(val_ds) == 0:
            val_ds = None

    # Run 1-step worst-case VRAM probe on the compute ladder (unless disabled).
    if args.vram_probe and torch.cuda.is_available():
        probe_len = min(eff_seq, max(256, max_train_len))
        chosen_compute, probe_report = probe_best_compute_config(
            model,
            candidates,
            probe_seq_len=probe_len,
            vram_target_ratio=args.vram_target_ratio,
            packed=use_packing,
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
        _set_model_gradient_checkpointing(model, str(chosen_compute["gradient_checkpointing"]))
        probe_report = {"skipped": True, "reason": "disabled_or_no_cuda"}

    plan["vram_probe"] = probe_report
    plan["assistant_only_loss"] = True
    plan["dataset_token_stats"] = {
        "train_rows": len(train_ds),
        "val_rows": len(val_ds) if val_ds is not None else 0,
        "mean_train_seq_len": round(mean_train_len, 1),
        "max_train_seq_len": max_train_len,
    }
    plan["effective_hparams"].update(
        {
            "per_device_train_batch_size": chosen_compute["per_device_train_batch_size"],
            "gradient_accumulation_steps": chosen_compute["gradient_accumulation_steps"],
            "effective_batch_size": chosen_compute["effective_batch_size"],
            "optim": chosen_compute["optim"],
            "gradient_checkpointing": chosen_compute["gradient_checkpointing"],
            "packing": use_packing,
            "group_by_length": use_group_by_len,
            "mask_prior_assistant_turns": mask_prior,
        }
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_dir / "train_config.json", plan)

    sft_cfg = _build_sft_config(
        SFTConfig,
        output_dir=args.output_dir,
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
        has_val=val_ds is not None,
        seed=args.seed,
    )

    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0))
    collator = AssistantOnlyCollator(pad_token_id=pad_id, packed=use_packing, pad_to_multiple_of=8)
    telemetry_cb = _build_telemetry_callback(
        telemetry_path=args.output_dir / "telemetry.jsonl",
        effective_batch_size=int(chosen_compute["effective_batch_size"]),
        mean_seq_len=mean_train_len,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": sft_cfg,
        "data_collator": collator,
        "callbacks": [telemetry_cb],
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)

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
        "assistant_only_loss": True,
        "mask_prior_assistant_turns": mask_prior,
        "packing": use_packing,
        "group_by_length": use_group_by_len,
        "chosen_compute": chosen_compute,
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
