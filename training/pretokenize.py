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
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    detect_system_resources,
    unwrap_text_tokenizer,
    write_json_atomic,
)

AOT_MANIFEST_SCHEMA_VERSION = 1
AOT_MANIFEST_FILENAME = "aot_manifest.json"
DEFAULT_AOT_BUCKET_SPECS: tuple[tuple[str, int, int], ...] = (
    ("S", 1, 2048),
    ("M", 2049, 4096),
    ("L", 4097, 8192),
)
_FINGERPRINT_CHUNK_BYTES = 64 * 1024


# ------------------------------------------------------------------ Pure CPU Manifest & Buckets


def fingerprint_source_file(path: Path) -> dict[str, Any]:
    """Compute a fast O(1) source fingerprint (`size` + head/tail 64 KB SHA-256)."""
    st = path.stat()
    size = int(st.st_size)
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
    return {
        "name": path.name,
        "size": size,
        "head_tail_sha256": h.hexdigest(),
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
) -> dict[str, Any]:
    """Build the AOT pre-tokenization manifest written next to Arrow outputs."""
    train_stats, train_buckets = compute_length_stats_and_buckets(
        train_lengths,
        max_seq_length=max_seq_length,
    )
    val_stats: dict[str, Any] | None = None
    if val_lengths is not None:
        val_stats, _ = compute_length_stats_and_buckets(val_lengths, max_seq_length=max_seq_length)

    return {
        "schema_version": AOT_MANIFEST_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model),
        "tokenizer_vocab_size": int(tokenizer_vocab_size) if tokenizer_vocab_size is not None else None,
        "eos_token_id": int(eos_token_id) if eos_token_id is not None else None,
        "pad_token_id": int(pad_token_id) if pad_token_id is not None else None,
        "max_seq_length": int(max_seq_length),
        "mask_prior_assistant_turns": bool(mask_prior_assistant_turns),
        "packing": bool(packing),
        "enable_thinking": False,
        "train_arrow": train_arrow_name,
        "val_arrow": val_arrow_name if val_lengths is not None else None,
        "train_source": dict(train_source) if train_source is not None else None,
        "val_source": dict(val_source) if val_source is not None else None,
        "train_stats": train_stats,
        "train_buckets": train_buckets,
        "val_stats": val_stats,
    }


def validate_aot_manifest(
    manifest: Mapping[str, Any],
    *,
    model: str,
    max_seq_length: int,
    mask_prior_assistant_turns: bool,
    packing: bool,
    train_file: Path | None = None,
    val_file: Path | None = None,
) -> tuple[bool, list[str]]:
    """Verify an `aot_manifest.json` matches the active training contract."""
    reasons: list[str] = []
    if not isinstance(manifest, Mapping):
        return False, ["manifest is not a JSON object"]

    if int(manifest.get("schema_version") or 0) != AOT_MANIFEST_SCHEMA_VERSION:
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

    def _check_source(label: str, src_path: Path | None, expected: Any) -> None:
        if src_path is None or not src_path.is_file() or not isinstance(expected, Mapping):
            return
        actual = fingerprint_source_file(src_path)
        if int(expected.get("size", -1)) != actual["size"]:
            reasons.append(
                f"{label} size mismatch: manifest={expected.get('size')} vs file={actual['size']}"
            )
            return
        if str(expected.get("head_tail_sha256") or "") != actual["head_tail_sha256"]:
            reasons.append(f"{label} content fingerprint mismatch ({src_path.name})")

    _check_source("train_source", train_file, manifest.get("train_source"))
    _check_source("val_source", val_file, manifest.get("val_source"))
    return len(reasons) == 0, reasons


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


def _pretokenize_split(
    path: Path,
    *,
    tokenizer: Any,
    max_seq_length: int,
    mask_prior_assistant_turns: bool,
    pack: bool,
    num_proc: int,
    label: str,
) -> tuple[Any, list[int]]:
    from datasets import Dataset  # type: ignore[import-not-found]
    from training.train_sft import _map_tokenize_batch, pack_tokenized_examples

    t0 = time.monotonic()
    raw_ds = Dataset.from_json(str(path))
    eff_proc = num_proc if len(raw_ds) >= 512 else 1
    print(
        f"[pretokenize] {label}: {len(raw_ds)} rows (batched=2048, num_proc={eff_proc}, "
        f"max_seq_length={max_seq_length}, mask_prior={mask_prior_assistant_turns}, pack={pack})...",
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

    if pack:
        packed_rows = pack_tokenized_examples(ds.to_list(), max_seq_length=max_seq_length)
        ds = Dataset.from_list(packed_rows)

    lengths = [int(x) for x in ds["length"]] if len(ds) > 0 and "length" in ds.column_names else []
    elapsed = time.monotonic() - t0
    print(
        f"[pretokenize] {label}: wrote {len(ds)} rows in {elapsed:.1f}s "
        f"({len(ds) / max(1e-3, elapsed):.0f} rows/s)",
        file=sys.stderr,
        flush=True,
    )
    return ds, lengths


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

    train_fp = fingerprint_source_file(args.train_file)
    train_ds, train_lengths = _pretokenize_split(
        args.train_file,
        tokenizer=tokenizer,
        max_seq_length=args.max_seq_length,
        mask_prior_assistant_turns=args.mask_prior_assistant_turns,
        pack=args.packing,
        num_proc=num_proc,
        label="train",
    )

    val_fp: dict[str, Any] | None = None
    val_ds = None
    val_lengths: list[int] | None = None
    if args.val_file is not None and args.val_file.is_file():
        val_fp = fingerprint_source_file(args.val_file)
        val_ds, val_lengths = _pretokenize_split(
            args.val_file,
            tokenizer=tokenizer,
            max_seq_length=args.max_seq_length,
            mask_prior_assistant_turns=args.mask_prior_assistant_turns,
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

    vocab_size: int | None = None
    try:
        vocab_size = len(tokenizer)
    except Exception:  # noqa: BLE001
        vocab_size = getattr(tokenizer, "vocab_size", None)

    manifest = build_aot_manifest(
        model=args.model,
        tokenizer_vocab_size=vocab_size,
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        pad_token_id=getattr(tokenizer, "pad_token_id", None),
        max_seq_length=args.max_seq_length,
        mask_prior_assistant_turns=args.mask_prior_assistant_turns,
        packing=args.packing,
        train_source=train_fp,
        val_source=val_fp,
        train_lengths=train_lengths,
        val_lengths=val_lengths,
    )
    manifest["elapsed_seconds"] = round(time.monotonic() - t_start, 2)
    write_json_atomic(out_dir / AOT_MANIFEST_FILENAME, manifest)

    print(
        json.dumps(
            {
                "status": "ok",
                "out_dir": str(out_dir),
                "manifest_path": str(out_dir / AOT_MANIFEST_FILENAME),
                "train_stats": manifest["train_stats"],
                "train_buckets": manifest["train_buckets"],
                "val_stats": manifest["val_stats"],
                "elapsed_seconds": manifest["elapsed_seconds"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
