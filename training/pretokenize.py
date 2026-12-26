"""Stage I Zero-Torch CPU AOT Pre-Compiler for SpaceLang Qwen3.5-4B SFT.

Tokenizes `train.jsonl` / `val.jsonl` offline on a cheap CPU runtime using only
`transformers.AutoTokenizer` + Hugging Face `datasets` (zero `torch`, zero `unsloth`,
zero GPU compute units). Emits memory-mapped Arrow datasets (`train_arrow/`,
`val_arrow/`) alongside an `aot_manifest.json` contract containing:
  - Compatibility fingerprint (model, tokenizer IDs, max_seq_length, masking, packing,
    non-thinking mode, and O(1) head+tail SHA-256 source fingerprints),
  - Exact token-length percentiles (`mean`, `p50`, `p90`, `p95`, `p99`, `max`),
  - Pre-computed AOT length buckets (`S <= 2048`, `M 2049..4096`, `L 4097..8192`)
    consumed by Stage II (`training/train_sft.py`) for zero-wait startup and
    Strategy C dynamic gradient-checkpointing scheduling.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Iterator, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    detect_system_resources,
    format_messages_qwen35,
    unwrap_text_tokenizer,
    write_json_atomic,
)

AOT_MANIFEST_SCHEMA_VERSION = 1
AOT_MANIFEST_FILENAME = "aot_manifest.json"
CHAT_TEMPLATE_CONTRACT_VERSION = "qwen35_nothink_v1"
DEFAULT_AOT_BUCKET_SPECS: tuple[tuple[str, int, int], ...] = (
    ("S", 1, 2048),
    ("M", 2049, 4096),
    ("L", 4097, 8192),
)
_FINGERPRINT_CHUNK_BYTES = 64 * 1024
_HASH_STREAM_CHUNK_BYTES = 1024 * 1024
PACK_CHUNK_SIZE = 8192
_CANARY_CONVERSATION: tuple[dict[str, str], ...] = (
    {"role": "system", "content": "SpaceLang AOT tokenizer canary."},
    {"role": "user", "content": "def f(x): return x + 1"},
    {"role": "assistant", "content": "```python\ndef f(x):\n    return x + 1\n```"},
)


# ------------------------------------------------------------------ Pure CPU Manifest & Buckets


def _legacy_head_tail_sha256(path: Path) -> str:
    """Legacy head+tail 64 KB digest used solely to validate pre-Wave 2 AOT manifests."""
    size = int(path.stat().st_size)
    h = hashlib.sha256()
    h.update(f"size={size}\n".encode("ascii"))
    with path.open("rb") as fh:
        if size <= _FINGERPRINT_CHUNK_BYTES * 2:
            h.update(fh.read())
        else:
            h.update(fh.read(_FINGERPRINT_CHUNK_BYTES))
            h.update(b"\n--tail--\n")
            fh.seek(size - _FINGERPRINT_CHUNK_BYTES)
            h.update(fh.read(_FINGERPRINT_CHUNK_BYTES))
    return h.hexdigest()


def fingerprint_source_file(path: Path) -> dict[str, Any]:
    """Compute a streaming full-file SHA-256 source fingerprint (collision-free across mid-file edits)."""
    st = path.stat()
    size = int(st.st_size)
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    return {
        "name": path.name,
        "size": size,
        "sha256": digest,
        "head_tail_sha256": digest,
        "hash_mode": "full_sha256",
    }


def compute_tokenizer_fingerprint(tokenizer: Any) -> dict[str, Any]:
    """Compute a deterministic tokenizer + chat-template fingerprint via a fixed canary encode."""
    tok = unwrap_text_tokenizer(tokenizer)
    vocab_size: int | None = None
    try:
        vocab_size = int(len(tok))
    except Exception:  # noqa: BLE001
        raw_vocab = getattr(tok, "vocab_size", None)
        vocab_size = int(raw_vocab) if raw_vocab is not None else None

    raw_eos = getattr(tok, "eos_token_id", None)
    raw_pad = getattr(tok, "pad_token_id", None)
    eos_id = int(raw_eos) if raw_eos is not None else None
    pad_id = int(raw_pad) if raw_pad is not None else None

    raw_tpl = getattr(tok, "chat_template", None)
    tpl_sha = hashlib.sha256(str(raw_tpl).encode("utf-8")).hexdigest()[:16] if raw_tpl else None

    canary_text = format_messages_qwen35(
        tok,
        _CANARY_CONVERSATION,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    try:
        canary_ids = [int(x) for x in tok.encode(canary_text, add_special_tokens=False)]
    except TypeError:
        canary_ids = [int(x) for x in tok.encode(canary_text)]

    payload = json.dumps(
        {
            "chat_template_version": CHAT_TEMPLATE_CONTRACT_VERSION,
            "tokenizer_vocab_size": vocab_size,
            "eos_token_id": eos_id,
            "pad_token_id": pad_id,
            "chat_template_sha256": tpl_sha,
            "canary_ids": canary_ids,
        },
        sort_keys=True,
    ).encode("utf-8")
    combined_fp = hashlib.sha256(payload).hexdigest()[:16]

    return {
        "tokenizer_vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "chat_template_version": CHAT_TEMPLATE_CONTRACT_VERSION,
        "chat_template_sha256": tpl_sha,
        "tokenizer_template_fingerprint": combined_fp,
    }


def _nearest_rank_percentile(sorted_vals: Sequence[int], q: float) -> int:
    n = len(sorted_vals)
    if n == 0:
        return 0
    idx = min(n - 1, max(0, int(math.ceil(q * n)) - 1))
    return int(sorted_vals[idx])


def compute_length_stats_and_buckets(
    lengths: Sequence[int],
    *,
    max_seq_length: int,
    bucket_specs: Sequence[tuple[str, int, int]] = DEFAULT_AOT_BUCKET_SPECS,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute exact length percentiles and AOT length buckets (`S`, `M`, `L`, ...)."""
    vals = sorted(int(x) for x in lengths if int(x) > 0)
    if not vals:
        empty_stats = {
            "count": 0,
            "total_tokens": 0,
            "mean": 0.0,
            "p50": 0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
        }
        return empty_stats, []

    total_count = len(vals)
    total_tokens = sum(vals)
    stats = {
        "count": total_count,
        "total_tokens": total_tokens,
        "mean": round(total_tokens / total_count, 2),
        "p50": _nearest_rank_percentile(vals, 0.50),
        "p90": _nearest_rank_percentile(vals, 0.90),
        "p95": _nearest_rank_percentile(vals, 0.95),
        "p99": _nearest_rank_percentile(vals, 0.99),
        "max": int(vals[-1]),
    }

    cap = max(int(max_seq_length), int(vals[-1])) if max_seq_length > 0 else int(vals[-1])
    specs: list[tuple[str, int, int]] = []
    for name, lo, hi in bucket_specs:
        if lo > cap:
            continue
        specs.append((name, lo, min(hi, cap)))
    if specs and specs[-1][2] < cap:
        specs.append(("XL", specs[-1][2] + 1, cap))
    elif not specs:
        specs.append(("ALL", 1, cap))

    buckets: list[dict[str, Any]] = []
    for name, lo, hi in specs:
        b_count = 0
        b_tokens = 0
        b_max = 0
        for length in vals:
            if lo <= length <= hi:
                b_count += 1
                b_tokens += length
                if length > b_max:
                    b_max = length
        buckets.append(
            {
                "name": name,
                "min_len": lo,
                "max_len": hi,
                "ceiling": hi,
                "actual_max": b_max,
                "count": b_count,
                "total_tokens": b_tokens,
                "row_ratio": round(b_count / total_count, 4),
                "token_share": round(b_tokens / max(1, total_tokens), 4),
            }
        )
    return stats, buckets


def build_aot_manifest(
    *,
    model: str,
    tokenizer_vocab_size: int | None,
    eos_token_id: int | None,
    pad_token_id: int | None,
    max_seq_length: int,
    mask_prior_assistant_turns: bool,
    packing: bool,
    train_source: Mapping[str, Any] | None,
    val_source: Mapping[str, Any] | None,
    train_lengths: Sequence[int],
    val_lengths: Sequence[int] | None = None,
    train_arrow_name: str = "train_arrow",
    val_arrow_name: str | None = "val_arrow",
    tokenizer_fingerprint: Mapping[str, Any] | None = None,
    drop_truncated_target: bool = True,
    train_truncation_stats: Mapping[str, Any] | None = None,
    val_truncation_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the AOT pre-tokenization manifest written next to Arrow outputs."""
    train_stats, train_buckets = compute_length_stats_and_buckets(
        train_lengths,
        max_seq_length=max_seq_length,
    )
    val_stats: dict[str, Any] | None = None
    if val_lengths is not None:
        val_stats, _ = compute_length_stats_and_buckets(val_lengths, max_seq_length=max_seq_length)

    fp = dict(tokenizer_fingerprint) if tokenizer_fingerprint is not None else {}
    eff_vocab = tokenizer_vocab_size if tokenizer_vocab_size is not None else fp.get("tokenizer_vocab_size")
    eff_eos = eos_token_id if eos_token_id is not None else fp.get("eos_token_id")
    eff_pad = pad_token_id if pad_token_id is not None else fp.get("pad_token_id")

    return {
        "schema_version": AOT_MANIFEST_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model),
        "tokenizer_vocab_size": int(eff_vocab) if eff_vocab is not None else None,
        "eos_token_id": int(eff_eos) if eff_eos is not None else None,
        "pad_token_id": int(eff_pad) if eff_pad is not None else None,
        "chat_template_version": str(fp.get("chat_template_version") or CHAT_TEMPLATE_CONTRACT_VERSION),
        "chat_template_sha256": fp.get("chat_template_sha256"),
        "tokenizer_template_fingerprint": fp.get("tokenizer_template_fingerprint"),
        "max_seq_length": int(max_seq_length),
        "mask_prior_assistant_turns": bool(mask_prior_assistant_turns),
        "drop_truncated_target": bool(drop_truncated_target),
        "packing": bool(packing),
        "enable_thinking": False,
        "train_arrow": train_arrow_name,
        "val_arrow": val_arrow_name if val_lengths is not None else None,
        "train_source": dict(train_source) if train_source is not None else None,
        "val_source": dict(val_source) if val_source is not None else None,
        "train_stats": train_stats,
        "train_buckets": train_buckets,
        "train_truncation_stats": dict(train_truncation_stats) if train_truncation_stats is not None else None,
        "val_stats": val_stats,
        "val_truncation_stats": dict(val_truncation_stats) if val_truncation_stats is not None else None,
    }


def validate_aot_manifest_detailed(
    manifest: Mapping[str, Any],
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
    """Verify an `aot_manifest.json` contract, returning `{ok, reasons, warnings}`.

    Maintains backward compatibility with `schema_version == 1` manifests emitted by
    `31b724e` (such as live `v8` pre-tokenization runs): vocab/EOS/PAD IDs are checked
    strictly when a live tokenizer is supplied, while missing new fingerprint/truncation
    fields produce non-fatal compatibility warnings instead of rejecting the cache.
    """
    reasons: list[str] = []
    warnings: list[str] = []
    if not isinstance(manifest, Mapping):
        return {"ok": False, "reasons": ["manifest is not a JSON object"], "warnings": []}

    schema_ver = int(manifest.get("schema_version") or 0)
    if schema_ver != AOT_MANIFEST_SCHEMA_VERSION:
        reasons.append(
            f"schema_version mismatch: got {manifest.get('schema_version')!r}, expected {AOT_MANIFEST_SCHEMA_VERSION}"
        )
    if manifest.get("enable_thinking") is not False:
        reasons.append(f"enable_thinking mismatch: got {manifest.get('enable_thinking')!r}, expected False")
    if str(manifest.get("model") or "") != str(model):
        reasons.append(f"model mismatch: got {manifest.get('model')!r}, expected {model!r}")
    if int(manifest.get("max_seq_length") or 0) != int(max_seq_length):
        reasons.append(
            f"max_seq_length mismatch: got {manifest.get('max_seq_length')!r}, expected {int(max_seq_length)}"
        )
    if bool(manifest.get("mask_prior_assistant_turns")) != bool(mask_prior_assistant_turns):
        reasons.append(
            f"mask_prior_assistant_turns mismatch: got {manifest.get('mask_prior_assistant_turns')!r}, "
            f"expected {bool(mask_prior_assistant_turns)!r}"
        )
    if bool(manifest.get("packing")) != bool(packing):
        reasons.append(
            f"packing mismatch: got {manifest.get('packing')!r}, expected {bool(packing)!r}"
        )

    if manifest.get("drop_truncated_target") is not None:
        if bool(manifest.get("drop_truncated_target")) != bool(drop_truncated_target):
            reasons.append(
                f"drop_truncated_target mismatch: got {manifest.get('drop_truncated_target')!r}, "
                f"expected {bool(drop_truncated_target)!r}"
            )
    elif schema_ver == AOT_MANIFEST_SCHEMA_VERSION:
        warnings.append(
            "legacy schema_version=1 manifest missing drop_truncated_target; reusing cache with compatibility notice"
        )

    # Tokenizer & chat-template verification.
    live_fp = compute_tokenizer_fingerprint(tokenizer) if tokenizer is not None else None
    if live_fp is not None:
        for field in ("tokenizer_vocab_size", "eos_token_id", "pad_token_id"):
            m_val = manifest.get(field)
            l_val = live_fp.get(field)
            if m_val is not None and l_val is not None and int(m_val) != int(l_val):
                reasons.append(f"{field} mismatch: manifest={int(m_val)} vs live_tokenizer={int(l_val)}")

    m_tpl_ver = manifest.get("chat_template_version")
    if m_tpl_ver:
        expected_ver = str(live_fp["chat_template_version"]) if live_fp is not None else CHAT_TEMPLATE_CONTRACT_VERSION
        if str(m_tpl_ver) != expected_ver:
            reasons.append(f"chat_template_version mismatch: got {m_tpl_ver!r}, expected {expected_ver!r}")
    elif schema_ver == AOT_MANIFEST_SCHEMA_VERSION:
        warnings.append(
            "legacy schema_version=1 manifest missing chat_template_version; reusing cache with compatibility notice"
        )

    m_tok_fp = manifest.get("tokenizer_template_fingerprint")
    if m_tok_fp:
        if live_fp is not None and str(m_tok_fp) != str(live_fp["tokenizer_template_fingerprint"]):
            reasons.append(
                f"tokenizer_template_fingerprint mismatch: manifest={m_tok_fp!r} vs "
                f"live_tokenizer={live_fp['tokenizer_template_fingerprint']!r}"
            )
    elif schema_ver == AOT_MANIFEST_SCHEMA_VERSION:
        warnings.append(
            "legacy schema_version=1 manifest missing tokenizer_template_fingerprint; "
            "reusing cache with compatibility notice"
        )

    def _check_source(label: str, src_path: Path | None, expected: Any) -> None:
        if src_path is None or not src_path.is_file() or not isinstance(expected, Mapping):
            return
        actual = fingerprint_source_file(src_path)
        if int(expected.get("size", -1)) != actual["size"]:
            reasons.append(
                f"{label} size mismatch: manifest={expected.get('size')} vs file={actual['size']}"
            )
            return
        expected_full = expected.get("sha256")
        if expected_full:
            if str(expected_full) != actual["sha256"]:
                reasons.append(f"{label} content fingerprint mismatch ({src_path.name})")
            return
        expected_legacy = str(expected.get("head_tail_sha256") or "")
        if expected_legacy:
            if expected_legacy != actual["sha256"] and expected_legacy != _legacy_head_tail_sha256(src_path):
                reasons.append(f"{label} content fingerprint mismatch ({src_path.name})")
            else:
                warnings.append(
                    f"legacy {label} fingerprint uses head_tail_sha256 only; re-run pretokenize.py for full-file SHA-256"
                )

    _check_source("train_source", train_file, manifest.get("train_source"))
    _check_source("val_source", val_file, manifest.get("val_source"))
    return {"ok": len(reasons) == 0, "reasons": reasons, "warnings": warnings}


def validate_aot_manifest(
    manifest: Mapping[str, Any],
    *,
    model: str,
    max_seq_length: int,
    mask_prior_assistant_turns: bool,
    packing: bool,
    train_file: Path | None = None,
    val_file: Path | None = None,
    tokenizer: Any = None,
    drop_truncated_target: bool = True,
    warnings_out: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Backward-compatible wrapper returning `(ok, reasons)` (populating `warnings_out` if given)."""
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
    if warnings_out is not None:
        warnings_out.extend(res["warnings"])
    return bool(res["ok"]), list(res["reasons"])


# ------------------------------------------------------------------ Live Stage I Pre-Compilation


def _save_dataset_atomic(ds: Any, target_dir: Path) -> None:
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir.with_name(f"{target_dir.name}.tmp.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    ds.save_to_disk(str(tmp_dir))
    if target_dir.exists():
        backup = target_dir.with_name(f"{target_dir.name}.old.{os.getpid()}")
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        os.replace(target_dir, backup)
        try:
            os.replace(tmp_dir, target_dir)
        except Exception:
            os.replace(backup, target_dir)
            raise
        shutil.rmtree(backup, ignore_errors=True)
    else:
        os.replace(tmp_dir, target_dir)


def iter_packed_dataset_chunks(
    ds: Any,
    *,
    max_seq_length: int,
    chunk_size: int = PACK_CHUNK_SIZE,
) -> Iterator[dict[str, Any]]:
    """Stream bin-packed examples from an Arrow dataset in bounded chunks without `ds.to_list()`."""
    from training.train_sft import pack_tokenized_examples

    n = len(ds)
    step = max(1, int(chunk_size))
    for start in range(0, n, step):
        end = min(n, start + step)
        batch = ds[start:end]
        if isinstance(batch, Mapping):
            ids_col = batch["input_ids"]
            lbl_col = batch["labels"]
            chunk_rows = [
                {"input_ids": ids, "labels": lbls}
                for ids, lbls in zip(ids_col, lbl_col)
            ]
        else:
            chunk_rows = list(batch)
        for packed_row in pack_tokenized_examples(chunk_rows, max_seq_length=max_seq_length):
            yield packed_row


def pack_tokenized_dataset(
    ds: Any,
    *,
    max_seq_length: int,
    chunk_size: int = PACK_CHUNK_SIZE,
) -> Any:
    """Materialize a packed Hugging Face Arrow `Dataset` via streaming generator (low peak RAM)."""
    from datasets import Dataset  # type: ignore[import-not-found]

    if len(ds) == 0:
        return Dataset.from_dict({"input_ids": [], "labels": [], "position_ids": [], "length": []})

    def _gen() -> Iterator[dict[str, Any]]:
        yield from iter_packed_dataset_chunks(
            ds,
            max_seq_length=max_seq_length,
            chunk_size=chunk_size,
        )

    return Dataset.from_generator(_gen)


def _pretokenize_split(
    path: Path,
    *,
    tokenizer: Any,
    max_seq_length: int,
    mask_prior_assistant_turns: bool,
    drop_truncated_target: bool,
    pack: bool,
    num_proc: int,
    label: str,
) -> tuple[Any, list[int], dict[str, Any]]:
    from datasets import Dataset  # type: ignore[import-not-found]
    from training.train_sft import (
        _map_tokenize_batch,
        finalize_tokenized_dataset,
    )

    t0 = time.monotonic()
    raw_ds = Dataset.from_json(str(path))
    eff_proc = num_proc if len(raw_ds) >= 512 else 1
    print(
        f"[pretokenize] {label}: {len(raw_ds)} rows (batched=2048, num_proc={eff_proc}, "
        f"max_seq_length={max_seq_length}, mask_prior={mask_prior_assistant_turns}, "
        f"drop_truncated_target={drop_truncated_target}, pack={pack})...",
        file=sys.stderr,
        flush=True,
    )
    map_kwargs: dict[str, Any] = {
        "batched": True,
        "batch_size": 2048,
        "remove_columns": list(raw_ds.column_names),
        "fn_kwargs": {
            "tokenizer": tokenizer,
            "max_seq_length": max_seq_length,
            "mask_prior_assistant_turns": mask_prior_assistant_turns,
            "drop_truncated_target": drop_truncated_target,
            "include_status": True,
        },
        "desc": f"AOT pretokenize {label}",
    }

    prev_tok_par = os.environ.get("TOKENIZERS_PARALLELISM")
    try:
        if eff_proc > 1:
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            try:
                ds = raw_ds.map(_map_tokenize_batch, num_proc=eff_proc, **map_kwargs)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[pretokenize] multi-proc fallback to batched Rust single-proc ({type(exc).__name__}: {exc})",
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
        ds = pack_tokenized_dataset(ds, max_seq_length=max_seq_length)

    lengths = [int(x) for x in ds["length"]] if len(ds) > 0 and "length" in ds.column_names else []
    elapsed = time.monotonic() - t0
    print(
        f"[pretokenize] {label}: kept {trunc_stats['rows_kept']}/{trunc_stats['rows_input']} rows "
        f"(dropped: truncated_target={trunc_stats['rows_dropped_truncated_target']}, "
        f"zero_target={trunc_stats['rows_dropped_zero_target']}, "
        f"invalid={trunc_stats['rows_dropped_invalid']}, "
        f"ratio={trunc_stats['dropped_ratio'] * 100:.2f}%) in {elapsed:.1f}s "
        f"({len(ds) / max(1e-3, elapsed):.0f} rows/s)",
        file=sys.stderr,
        flush=True,
    )
    return ds, lengths, trunc_stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage I zero-torch CPU AOT pre-compiler for SpaceLang Qwen3.5-4B SFT"
    )
    parser.add_argument("--train-file", type=Path, default=Path("training/data/dataset_v1/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("training/data/dataset_v1/val.jsonl"))
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <train_file.parent>/aot_pretokenized)",
    )
    parser.add_argument("--max-seq-length", type=int, default=8192)
    parser.add_argument(
        "--mask-prior-assistant-turns",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask non-final assistant turns to -100 (default: True)",
    )
    parser.add_argument(
        "--drop-truncated-target",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop rows whose final assistant target + EOS overflows max_seq_length (default: True)",
    )
    parser.add_argument(
        "--packing",
        action="store_true",
        help="Pre-pack train split into bin-packed sequences (default: False for Qwen3.5 hybrid SDPA safety)",
    )
    parser.add_argument("--num-proc", type=int, default=0, help="0 = auto from CPU/RAM detection")
    parser.add_argument("--dry-run", action="store_true", help="Verify paths and manifest contract with zero ML imports")
    args = parser.parse_args(argv)

    out_dir = args.out_dir if args.out_dir is not None else (args.train_file.parent / "aot_pretokenized")
    sys_res = detect_system_resources(has_cuda=False)
    num_proc = args.num_proc if args.num_proc > 0 else sys_res.dataset_num_proc

    if args.dry_run:
        train_fp = fingerprint_source_file(args.train_file) if args.train_file.is_file() else None
        val_fp = fingerprint_source_file(args.val_file) if args.val_file.is_file() else None
        preview = build_aot_manifest(
            model=args.model,
            tokenizer_vocab_size=None,
            eos_token_id=None,
            pad_token_id=None,
            max_seq_length=args.max_seq_length,
            mask_prior_assistant_turns=args.mask_prior_assistant_turns,
            packing=args.packing,
            train_source=train_fp,
            val_source=val_fp,
            train_lengths=[],
            val_lengths=[] if val_fp is not None else None,
            drop_truncated_target=args.drop_truncated_target,
        )
        summary = {
            "dry_run": "ok",
            "torch_loaded": "torch" in sys.modules,
            "unsloth_loaded": "unsloth" in sys.modules,
            "out_dir": str(out_dir),
            "num_proc": num_proc,
            "system_resources": sys_res.to_dict(),
            "manifest_preview": preview,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if not args.train_file.is_file():
        print(f"Error: training dataset not found: {args.train_file}", file=sys.stderr)
        return 2

    t_start = time.monotonic()
    # Zero torch/unsloth: load ONLY the fast text tokenizer + datasets.
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    print(f"[pretokenize] Loading tokenizer only: {args.model}", file=sys.stderr, flush=True)
    tokenizer = unwrap_text_tokenizer(AutoTokenizer.from_pretrained(args.model))
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tok_fp = compute_tokenizer_fingerprint(tokenizer)

    train_fp = fingerprint_source_file(args.train_file)
    train_ds, train_lengths, train_trunc_stats = _pretokenize_split(
        args.train_file,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        mask_prior_assistant_turns=args.mask_prior_assistant_turns,
        drop_truncated_target=args.drop_truncated_target,
        pack=args.packing,
        num_proc=num_proc,
        label="train",
    )

    val_fp: dict[str, Any] | None = None
    val_ds = None
    val_lengths: list[int] | None = None
    val_trunc_stats: dict[str, Any] | None = None
    if args.val_file is not None and args.val_file.is_file():
        val_fp = fingerprint_source_file(args.val_file)
        val_ds, val_lengths, val_trunc_stats = _pretokenize_split(
            args.val_file,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            mask_prior_assistant_turns=args.mask_prior_assistant_turns,
            drop_truncated_target=args.drop_truncated_target,
            pack=False,
            num_proc=num_proc,
            label="val",
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    _save_dataset_atomic(train_ds, out_dir / "train_arrow")
    if val_ds is not None and len(val_ds) > 0:
        _save_dataset_atomic(val_ds, out_dir / "val_arrow")
    else:
        val_lengths = None

    manifest = build_aot_manifest(
        model=args.model,
        tokenizer_vocab_size=tok_fp["tokenizer_vocab_size"],
        eos_token_id=tok_fp["eos_token_id"],
        pad_token_id=tok_fp["pad_token_id"],
        max_seq_length=args.max_seq_length,
        mask_prior_assistant_turns=args.mask_prior_assistant_turns,
        packing=args.packing,
        train_source=train_fp,
        val_source=val_fp,
        train_lengths=train_lengths,
        val_lengths=val_lengths,
        tokenizer_fingerprint=tok_fp,
        drop_truncated_target=args.drop_truncated_target,
        train_truncation_stats=train_trunc_stats,
        val_truncation_stats=val_trunc_stats,
    )
    manifest["elapsed_seconds"] = round(time.monotonic() - t_start, 2)
    write_json_atomic(out_dir / AOT_MANIFEST_FILENAME, manifest)

    print(
        json.dumps(
            {
                "status": "ok",
                "out_dir": str(out_dir),
                "manifest_path": str(out_dir / AOT_MANIFEST_FILENAME),
                "tokenizer_template_fingerprint": manifest["tokenizer_template_fingerprint"],
                "train_stats": manifest["train_stats"],
                "train_buckets": manifest["train_buckets"],
                "train_truncation_stats": manifest["train_truncation_stats"],
                "val_stats": manifest["val_stats"],
                "val_truncation_stats": manifest["val_truncation_stats"],
                "elapsed_seconds": manifest["elapsed_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
