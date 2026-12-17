"""Anti-contamination deduplication, ratio mixer, and train/val/HF dataset publisher.

Combines synthetic, collected, optional distilled, and general-Python replay JSONL pools:
  1. Drops every sample colliding with `training/eval_golden.jsonl` via canonicalized
     AST hash, canonical `.spasm` hash, OR 5-gram Jaccard near-duplicate index (>= 0.65).
  2. Deduplicates within the training pool using the same AST + near-duplicate filters.
  3. Mixes according to `--mix 40,25,20,15` (mirror_sync, spacelang_codegen,
     error_repair, general_python_replay) with deterministic stratified train/val splits.
  4. Optionally pushes/pulls the resulting dataset to a private Hugging Face Dataset repo
     (`dawenwenL/spacelang-qwen3.5-4b-dataset`) for fast Colab startup.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_HF_DATASET_REPO,
    GOLDEN_EVAL_PATH,
    NearDedupIndex,
    canonical_ast_hash,
    canonical_spasm_hash,
    extract_code_block,
    has_think_leak,
    iter_jsonl,
    load_jsonl,
    write_json_atomic,
    write_jsonl_atomic,
)

BUCKET_ORDER: tuple[str, ...] = (
    "mirror_sync",
    "spacelang_codegen",
    "error_repair",
    "general_python_replay",
)


def _extract_texts_for_dedup(rec: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """Return `(user_text, assistant_text, ast_hash, spasm_hash)` for dedup & leak checks."""
    msgs = rec.get("messages") or []
    user_parts = [str(m.get("content") or "") for m in msgs if m.get("role") == "user"]
    asst_parts = [str(m.get("content") or "") for m in msgs if m.get("role") == "assistant"]
    user_text = "\n".join(user_parts).strip()
    asst_text = asst_parts[-1].strip() if asst_parts else str(rec.get("reference") or "").strip()

    code_for_ast = extract_code_block(asst_text, prefer_langs=("python", "py", ""))
    ast_h = str(rec.get("ast_hash") or (canonical_ast_hash(code_for_ast) if code_for_ast else ""))
    spasm_raw = str(rec.get("target_spasm") or "")
    if not spasm_raw:
        # Also catch fenced ```spasm blocks embedded in user prompts or assistant outputs.
        for blob in (asst_text, user_text):
            if "```spasm" in blob.lower():
                spasm_raw = extract_code_block(blob, prefer_langs=("spasm",))
                if spasm_raw:
                    break
    spasm_h = str(rec.get("spasm_hash") or (canonical_spasm_hash(spasm_raw) if spasm_raw else ""))
    return user_text, asst_text, ast_h, spasm_h


def _build_golden_guard(
    golden_path: Path,
    *,
    near_threshold: float,
) -> tuple[set[str], set[str], NearDedupIndex]:
    ast_hashes: set[str] = set()
    spasm_hashes: set[str] = set()
    near_idx = NearDedupIndex(threshold=near_threshold)
    if not golden_path.is_file():
        return ast_hashes, spasm_hashes, near_idx

    for case in load_jsonl(golden_path):
        user_t, asst_t, ast_h, spasm_h = _extract_texts_for_dedup(case)
        if ast_h:
            ast_hashes.add(ast_h)
        if spasm_h:
            spasm_hashes.add(spasm_h)
        if user_t:
            near_idx.add(user_t)
        if asst_t:
            near_idx.add(asst_t)
    return ast_hashes, spasm_hashes, near_idx


def _parse_mix(raw: str) -> dict[str, float]:
    parts = [float(p.strip()) for p in raw.split(",") if p.strip()]
    if len(parts) != 4 or any(p < 0 for p in parts) or sum(parts) <= 0:
        raise ValueError(f"--mix must be 4 non-negative numbers (mirror,codegen,repair,replay); got {raw!r}")
    total = sum(parts)
    return {b: parts[i] / total for i, b in enumerate(BUCKET_ORDER)}


def _normalize_record_bucket(rec: Mapping[str, Any]) -> str:
    b = str(rec.get("bucket") or rec.get("slice") or rec.get("task_type") or "")
    if b in ("mirror_sync", "mirror_diff", "decompile"):
        return "mirror_sync"
    if b in ("spacelang_codegen", "python_codegen", "spasm_gen", "trace_reasoning", "distilled_chat"):
        return "spacelang_codegen"
    if b in ("error_repair", "compile_repair", "counterexample_repair"):
        return "error_repair"
    if b in ("general_python_replay", "general_python_canary", "replay"):
        return "general_python_replay"
    return "spacelang_codegen"


def build_dataset(
    *,
    inputs: Sequence[Path],
    golden_path: Path,
    out_dir: Path,
    mix_spec: str,
    target_total: int,
    val_ratio: float,
    max_val: int,
    max_chars: int,
    near_threshold: float,
    seed: int,
    strict_mix: bool = True,
    progress_interval: float = 5.0,
) -> dict[str, Any]:
    ratios = _parse_mix(mix_spec)
    t_start = time.monotonic()
    last_progress = t_start
    golden_ast, golden_spasm, golden_near = _build_golden_guard(
        golden_path, near_threshold=near_threshold
    )

    train_near = NearDedupIndex(threshold=0.85)
    dedup_backend = train_near.backend_name
    seen_exact_pair: set[str] = set()
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    drops: Counter[str] = Counter()
    loaded = 0
    kept = 0

    def _log_progress(*, force: bool = False) -> None:
        nonlocal last_progress
        if progress_interval <= 0:
            return
        now = time.monotonic()
        if not force and (now - last_progress) < progress_interval:
            return
        last_progress = now
        elapsed = max(0.001, now - t_start)
        print(
            f"[build_dataset] backend={dedup_backend} loaded={loaded} kept={kept} "
            f"drops={sum(drops.values())} ({loaded / elapsed:.0f} rec/s, elapsed={elapsed:.1f}s)",
            file=sys.stderr,
            flush=True,
        )

    try:
        for path in inputs:
            if not path.is_file():
                continue
            for rec in iter_jsonl(path):
                loaded += 1
                if loaded % 500 == 0:
                    _log_progress(force=False)
                msgs = rec.get("messages")
                if not isinstance(msgs, list) or len(msgs) < 2:
                    drops["bad_schema"] += 1
                    continue
                if msgs[-1].get("role") != "assistant":
                    drops["no_assistant_target"] += 1
                    continue
                total_chars = sum(len(str(m.get("content") or "")) for m in msgs)
                if total_chars > max_chars:
                    drops["too_long"] += 1
                    continue
                if any(has_think_leak(str(m.get("content") or "")) for m in msgs):
                    drops["think_leak"] += 1
                    continue

                user_t, asst_t, ast_h, spasm_h = _extract_texts_for_dedup(rec)
                # Strict anti-contamination against held-out eval_golden.jsonl.
                if (ast_h and ast_h in golden_ast) or (spasm_h and spasm_h in golden_spasm):
                    drops["golden_hash_leak"] += 1
                    continue
                if (user_t and golden_near.is_duplicate(user_t)) or (asst_t and golden_near.is_duplicate(asst_t)):
                    drops["golden_ngram_leak"] += 1
                    continue

                bucket = _normalize_record_bucket(rec)
                # Within-pool dedup: allow the same program across DIFFERENT tasks (e.g. diff vs repair),
                # but deduplicate identical (task_type, ast_hash) and near-duplicate conversations.
                task_type = str(rec.get("task_type") or bucket)
                pair_key = f"{task_type}:{ast_h}:{spasm_h}"
                if ast_h and pair_key in seen_exact_pair:
                    drops["duplicate_task_ast"] += 1
                    continue
                conv_sig = f"{task_type}\n{user_t}\n{asst_t}"
                if not train_near.add(conv_sig):
                    drops["near_duplicate_train"] += 1
                    continue
                seen_exact_pair.add(pair_key)
                kept += 1

                by_bucket[bucket].append(
                    {
                        "id": str(rec.get("id") or f"ds_{loaded}"),
                        "bucket": bucket,
                        "task_type": task_type,
                        "messages": [
                            {"role": str(m["role"]), "content": str(m["content"])}
                            for m in msgs
                        ],
                    }
                )
    finally:
        golden_near.close()
        train_near.close()

    _log_progress(force=True)

    rng = random.Random(seed)
    for b in BUCKET_ORDER:
        rng.shuffle(by_bucket[b])

    available_counts = {b: len(by_bucket[b]) for b in BUCKET_ORDER}
    available_total = sum(available_counts.values())
    if available_total == 0:
        raise RuntimeError("No valid training records survived filtering; check input JSONL files.")

    # Compute per-bucket quotas honoring target ratios without oversampling empty buckets.
    non_empty = [b for b in BUCKET_ORDER if ratios[b] > 0.0 and len(by_bucket[b]) > 0]
    norm_sum = sum(ratios[b] for b in non_empty) or 1.0
    eff_ratios = {b: (ratios[b] / norm_sum if b in non_empty else 0.0) for b in BUCKET_ORDER}
    max_balanced = (
        min(int(len(by_bucket[b]) / eff_ratios[b]) for b in non_empty)
        if non_empty
        else 0
    )

    if strict_mix and target_total <= 0 and max_balanced > 0:
        effective_total = min(available_total, max_balanced)
    elif target_total > 0:
        effective_total = min(target_total, available_total)
    else:
        effective_total = available_total

    selected_by_bucket: dict[str, list[dict[str, Any]]] = {}
    remaining_budget = effective_total
    unfilled: list[str] = []
    for b in BUCKET_ORDER:
        want = int(round(effective_total * eff_ratios[b])) if eff_ratios[b] > 0.0 else 0
        take = min(want, len(by_bucket[b]))
        selected_by_bucket[b] = by_bucket[b][:take]
        remaining_budget -= take
        if len(by_bucket[b]) > take and eff_ratios[b] > 0.0:
            unfilled.append(b)

    # Redistribute leftover quota only when strict_mix is disabled or an explicit
    # target_total exceeds the balanced cap (or for +-1 rounding residuals).
    if not strict_mix or target_total > 0:
        while remaining_budget > 0 and unfilled:
            progressed = False
            for b in list(unfilled):
                cur_n = len(selected_by_bucket[b])
                if cur_n < len(by_bucket[b]) and remaining_budget > 0:
                    selected_by_bucket[b].append(by_bucket[b][cur_n])
                    remaining_budget -= 1
                    progressed = True
                if len(selected_by_bucket[b]) >= len(by_bucket[b]):
                    unfilled.remove(b)
            if not progressed:
                break

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    total_selected = sum(len(v) for v in selected_by_bucket.values())
    val_budget = min(max_val, max(1, int(round(total_selected * val_ratio)))) if total_selected >= 10 else 0

    for b in BUCKET_ORDER:
        rows = selected_by_bucket[b]
        if not rows:
            continue
        b_val = min(len(rows) // 5, max(1, int(round(val_budget * (len(rows) / max(1, total_selected)))))) if val_budget > 0 and len(rows) >= 5 else 0
        val_rows.extend(rows[:b_val])
        train_rows.extend(rows[b_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    write_jsonl_atomic(train_path, train_rows)
    write_jsonl_atomic(val_path, val_rows)

    actual_bucket_counts = Counter(r["bucket"] for r in train_rows + val_rows)
    actual_ratios = {
        b: round(actual_bucket_counts[b] / max(1, total_selected), 4)
        for b in BUCKET_ORDER
    }

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "enable_thinking": False,
        "dedup_backend": dedup_backend,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "inputs": [str(p) for p in inputs],
        "golden_path": str(golden_path),
        "loaded_records": loaded,
        "drops": dict(drops),
        "available_by_bucket": available_counts,
        "selected_by_bucket": {b: actual_bucket_counts[b] for b in BUCKET_ORDER},
        "target_ratios": {b: round(ratios[b], 4) for b in BUCKET_ORDER},
        "actual_ratios": actual_ratios,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    write_json_atomic(out_dir / "dataset_manifest.json", manifest)
    return manifest


def push_dataset_to_hf(out_dir: Path, repo_id: str, *, private: bool = True) -> None:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for fname in ("train.jsonl", "val.jsonl", "dataset_manifest.json"):
        fpath = out_dir / fname
        if fpath.is_file():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="dataset",
            )


def pull_dataset_from_hf(out_dir: Path, repo_id: str) -> None:
    from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("train.jsonl", "val.jsonl", "dataset_manifest.json"):
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            token=token,
        )
        dest = out_dir / fname
        dest.write_bytes(Path(downloaded).read_bytes())


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deduplicated, ratio-mixed SpaceLang SFT dataset")
    parser.add_argument("--inputs", nargs="+", type=Path, default=[], help="Input JSONL files to merge")
    parser.add_argument("--golden", type=Path, default=GOLDEN_EVAL_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("training/data/dataset_v1"))
    parser.add_argument("--mix", default="40,25,20,15", help="Bucket ratios: mirror,codegen,repair,replay")
    parser.add_argument("--target-total", type=int, default=0, help="Cap total dataset size (0 = all surviving)")
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--max-val", type=int, default=1000)
    parser.add_argument("--max-chars", type=int, default=24_000)
    parser.add_argument("--near-threshold", type=float, default=0.65)
    parser.add_argument("--no-strict-mix", action="store_true", help="Keep surplus samples even if buckets are imbalanced")
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=5.0,
        help="Periodic stderr progress interval in seconds during deduplication (0 = quiet)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--push-hf", default=None, help=f"Push dataset to HF repo (e.g. {DEFAULT_HF_DATASET_REPO})")
    parser.add_argument("--pull-hf", default=None, help=f"Pull dataset from HF repo into --out-dir")
    parser.add_argument("--public", action="store_true", help="Create public HF repo (default: private)")
    args = parser.parse_args(argv)

    if args.pull_hf:
        pull_dataset_from_hf(args.out_dir, args.pull_hf)
        print(json.dumps({"pulled_hf": args.pull_hf, "out_dir": str(args.out_dir)}, indent=2))
        return 0

    if not args.inputs:
        print("Error: provide --inputs <file1.jsonl> ... or --pull-hf <repo>", file=sys.stderr)
        return 2

    manifest = build_dataset(
        inputs=args.inputs,
        golden_path=args.golden,
        out_dir=args.out_dir,
        mix_spec=args.mix,
        target_total=args.target_total,
        val_ratio=args.val_ratio,
        max_val=args.max_val,
        max_chars=args.max_chars,
        near_threshold=args.near_threshold,
        seed=args.seed,
        strict_mix=not args.no_strict_mix,
        progress_interval=args.progress_interval,
    )
    if args.push_hf:
        push_dataset_to_hf(args.out_dir, args.push_hf, private=not args.public)
        manifest["pushed_hf"] = args.push_hf
        manifest["hf_private"] = not args.public
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
