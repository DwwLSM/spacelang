"""Anti-contamination deduplication, ratio mixer, and train/val/HF dataset publisher.

Combines synthetic, collected, SpaceLang Q&A, optional custom/chat-replay, and
general-Python replay JSONL pools:
  1. Drops every sample colliding with `training/eval_golden.jsonl` via canonicalized
     AST hash, canonical `.spasm` hash, exact Q&A question guard, OR 5-gram Jaccard
     near-duplicate index (>= 0.65).
  2. Deduplicates within the training pool using the same AST + near-duplicate filters.
  3. Mixes according to `--mix 38,24,18,14,6` (mirror_sync, spacelang_codegen,
     error_repair, general_python_replay, spacelang_qa) — backward-compatible with
     4-part mixes — while capping Tier C `general_chat_replay` within `spacelang_qa`
     via `--max-chat-replay-share` (default 0.15) and accepting drop-in `--qa-inputs`.
  4. Optionally pushes/pulls the resulting dataset to a private Hugging Face Dataset repo
     (`dawenwenL/spacelang-qwen3.5-4b-dataset`) for fast Colab startup.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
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
    "spacelang_qa",
)

_USER_QUESTION_MARKER = "[User question]"


def _extract_user_question_text(user_text: str) -> str:
    """Return the `[User question]` tail when OPT_SP page context is prepended."""
    if _USER_QUESTION_MARKER in user_text:
        return user_text.rsplit(_USER_QUESTION_MARKER, 1)[-1].strip()
    return user_text.strip()


def _normalize_qa_question_key(text: str) -> str:
    return " ".join((text or "").lower().split())


def _extract_texts_for_dedup(
    rec: Mapping[str, Any],
    *,
    is_qa_record: bool = False,
) -> tuple[str, str, str, str]:
    """Return `(user_text, assistant_text, ast_hash, spasm_hash)` for dedup & leak checks."""
    msgs = rec.get("messages") or []
    user_parts = [str(m.get("content") or "") for m in msgs if m.get("role") == "user"]
    asst_parts = [str(m.get("content") or "") for m in msgs if m.get("role") == "assistant"]
    user_text = "\n".join(user_parts).strip()
    asst_text = asst_parts[-1].strip() if asst_parts else str(rec.get("reference") or "").strip()

    if is_qa_record:
        # For Q&A records, do not treat distractor Studio panes as code AST/SPASM hashes.
        ast_h = str(rec.get("ast_hash") or "")
        spasm_h = str(rec.get("spasm_hash") or "")
        return user_text, asst_text, ast_h, spasm_h

    task_type_raw = str(rec.get("task_type") or "").strip()
    if task_type_raw in ("spasm_gen", "spasm_chat"):
        ast_h = str(rec.get("ast_hash") or "")
    else:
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
) -> tuple[set[str], set[str], set[str], NearDedupIndex]:
    ast_hashes: set[str] = set()
    spasm_hashes: set[str] = set()
    qa_questions: set[str] = set()
    near_idx = NearDedupIndex(threshold=near_threshold)
    if not golden_path.is_file():
        return ast_hashes, spasm_hashes, qa_questions, near_idx

    for case in load_jsonl(golden_path):
        is_qa = str(case.get("slice") or case.get("task_type") or "") in (
            "spacelang_qa_canary",
            "spacelang_qa",
        )
        user_t, asst_t, ast_h, spasm_h = _extract_texts_for_dedup(case, is_qa_record=is_qa)
        if is_qa:
            q_tail = _extract_user_question_text(user_t)
            q_key = _normalize_qa_question_key(q_tail)
            if q_key:
                qa_questions.add(q_key)
            if len(q_tail) >= 35:
                near_idx.add(q_tail)
            if asst_t:
                near_idx.add(asst_t)
            continue
        if ast_h:
            ast_hashes.add(ast_h)
        if spasm_h:
            spasm_hashes.add(spasm_h)
        if user_t:
            near_idx.add(user_t)
        if asst_t:
            near_idx.add(asst_t)
    return ast_hashes, spasm_hashes, qa_questions, near_idx


def _parse_mix(raw: str) -> dict[str, float]:
    parts = [float(p.strip()) for p in raw.split(",") if p.strip()]
    if len(parts) == 4:
        parts.append(0.0)
    if len(parts) != 5 or any(p < 0 for p in parts) or sum(parts) <= 0:
        raise ValueError(
            "--mix must be 4 or 5 non-negative numbers "
            f"(mirror,codegen,repair,replay[,spacelang_qa]); got {raw!r}"
        )
    total = sum(parts)
    return {b: parts[i] / total for i, b in enumerate(BUCKET_ORDER)}


def _normalize_record_bucket(
    rec: Mapping[str, Any],
    *,
    default_bucket: str = "spacelang_codegen",
) -> str:
    b = str(rec.get("bucket") or rec.get("slice") or rec.get("task_type") or "").strip()
    if b in ("mirror_sync", "mirror_diff", "decompile"):
        return "mirror_sync"
    if b in ("spacelang_codegen", "python_codegen", "spasm_gen", "trace_reasoning", "distilled_chat"):
        return "spacelang_codegen"
    if b in ("error_repair", "compile_repair", "counterexample_repair"):
        return "error_repair"
    if b in ("general_python_replay", "general_python_canary", "replay"):
        return "general_python_replay"
    if (
        b in ("spacelang_qa", "spacelang_qa_canary", "qa_chat", "general_chat_replay", "doc_qa", "context_qa", "custom_qa")
        or b.startswith("context_qa")
    ):
        return "spacelang_qa"
    return default_bucket


def _select_spacelang_qa_rows(
    qa_rows: Sequence[dict[str, Any]],
    want: int,
    *,
    max_chat_replay_share: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Select up to `want` rows for `spacelang_qa`, capping Tier C `general_chat_replay` share.

    Within the grounded pool, curated `custom_qa` and core ISA `doc_qa` rows are prioritized
    (preserved up to `take_grounded`) so a large Tier B `context_qa_*` pool can never dilute
    them at full scale. Remaining grounded slots are sampled randomly from Tier B. The final
    selected list is shuffled before returning.
    """
    if want <= 0 or not qa_rows:
        return []
    grounded = [r for r in qa_rows if r.get("task_type") != "general_chat_replay"]
    replay = [r for r in qa_rows if r.get("task_type") == "general_chat_replay"]

    if not grounded:
        return list(replay[: min(want, len(replay))])

    share = max(0.0, min(1.0, float(max_chat_replay_share)))
    if share >= 1.0:
        return list(qa_rows[: min(want, len(qa_rows))])
    if share <= 0.0:
        take_grounded = min(len(grounded), want)
        take_replay = 0
    else:
        max_replay_for_want = int(want * share)
        take_replay = min(len(replay), max_replay_for_want)
        take_grounded = min(len(grounded), want - take_replay)
        # Guarantee `take_replay / (take_grounded + take_replay) <= share` even if grounded < want.
        if take_grounded > 0:
            max_replay_for_grounded = int((take_grounded * share) / (1.0 - share) + 1e-9)
            take_replay = min(take_replay, max_replay_for_grounded)
        else:
            take_replay = 0

    priority_rows: list[dict[str, Any]] = []
    tier_b_rows: list[dict[str, Any]] = []
    for row in grounded:
        task_type = str(row.get("task_type") or "").strip()
        if task_type in ("custom_qa", "doc_qa"):
            priority_rows.append(row)
        else:
            tier_b_rows.append(row)
    # User-curated custom_qa outranks Tier A doc_qa; both beat Tier B fill rows.
    priority_rows.sort(key=lambda row: 0 if str(row.get("task_type") or "").strip() == "custom_qa" else 1)
    rng.shuffle(tier_b_rows)
    chosen_priority = priority_rows[:take_grounded]
    remaining = max(0, take_grounded - len(chosen_priority))
    selected = list(chosen_priority) + tier_b_rows[:remaining] + list(replay[:take_replay])
    rng.shuffle(selected)
    return selected


def _effective_qa_available(qa_rows: Sequence[dict[str, Any]], *, max_chat_replay_share: float) -> int:
    if not qa_rows:
        return 0
    grounded_n = sum(1 for r in qa_rows if r.get("task_type") != "general_chat_replay")
    replay_n = len(qa_rows) - grounded_n
    if grounded_n == 0:
        return replay_n
    share = max(0.0, min(1.0, float(max_chat_replay_share)))
    if share <= 0.0:
        return grounded_n
    if share >= 1.0:
        return len(qa_rows)
    max_replay = int((grounded_n * share) / (1.0 - share) + 1e-9)
    return grounded_n + min(replay_n, max_replay)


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
    qa_inputs: Sequence[Path] = (),
    max_chat_replay_share: float = 0.15,
) -> dict[str, Any]:
    ratios = _parse_mix(mix_spec)
    t_start = time.monotonic()
    last_progress = t_start
    golden_ast, golden_spasm, golden_qa_questions, golden_near = _build_golden_guard(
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

    tagged_inputs: list[tuple[Path, bool]] = [(p, False) for p in inputs] + [
        (p, True) for p in qa_inputs
    ]

    try:
        for path, force_qa_bucket in tagged_inputs:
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

                bucket = (
                    "spacelang_qa"
                    if force_qa_bucket
                    else _normalize_record_bucket(rec)
                )
                is_qa = bucket == "spacelang_qa"
                user_t, asst_t, ast_h, spasm_h = _extract_texts_for_dedup(
                    rec, is_qa_record=is_qa
                )
                # Strict anti-contamination against held-out eval_golden.jsonl.
                if (ast_h and ast_h in golden_ast) or (spasm_h and spasm_h in golden_spasm):
                    drops["golden_hash_leak"] += 1
                    continue
                if is_qa:
                    q_tail = _extract_user_question_text(user_t)
                    if _normalize_qa_question_key(q_tail) in golden_qa_questions:
                        drops["golden_qa_question_leak"] += 1
                        continue
                    if (len(q_tail) >= 35 and golden_near.is_duplicate(q_tail)) or (
                        asst_t and golden_near.is_duplicate(asst_t)
                    ):
                        drops["golden_ngram_leak"] += 1
                        continue
                else:
                    if (user_t and golden_near.is_duplicate(user_t)) or (
                        asst_t and golden_near.is_duplicate(asst_t)
                    ):
                        drops["golden_ngram_leak"] += 1
                        continue

                # Within-pool dedup: allow the same program across DIFFERENT tasks (e.g. diff vs repair),
                # while deduplicating identical (task_type, code/text) even when `ast_h` is absent.
                raw_task_type = str(rec.get("task_type") or "").strip()
                task_type = raw_task_type or ("custom_qa" if force_qa_bucket else bucket)
                if ast_h:
                    pair_key = f"{task_type}:ast:{ast_h}:{spasm_h}"
                    if pair_key in seen_exact_pair:
                        drops["duplicate_task_ast"] += 1
                        continue
                elif spasm_h:
                    pair_key = f"{task_type}:spasm:{spasm_h}"
                    if pair_key in seen_exact_pair:
                        drops["duplicate_exact"] += 1
                        continue
                else:
                    norm_u = " ".join(user_t.split())
                    norm_a = " ".join(asst_t.split())
                    text_h = hashlib.sha256(f"{norm_u}\n---\n{norm_a}".encode("utf-8")).hexdigest()[:24]
                    pair_key = f"{task_type}:text:{text_h}"
                    if pair_key in seen_exact_pair:
                        drops["duplicate_exact"] += 1
                        continue
                conv_sig = f"{task_type}\n{user_t}\n{asst_t}"
                if not train_near.add(conv_sig):
                    drops["near_duplicate_train"] += 1
                    continue
                seen_exact_pair.add(pair_key)
                kept += 1

                row_id = str(rec.get("id") or f"ds_{loaded}")
                if is_qa:
                    q_key = _normalize_qa_question_key(_extract_user_question_text(user_t))
                    fallback_grp = (
                        "qa:" + hashlib.sha256(q_key.encode("utf-8")).hexdigest()[:20]
                        if q_key
                        else f"id:{row_id}"
                    )
                else:
                    norm_u_grp = " ".join(user_t.split())
                    fallback_grp = (
                        "text:" + hashlib.sha256(norm_u_grp.encode("utf-8")).hexdigest()[:20]
                        if norm_u_grp
                        else f"id:{row_id}"
                    )

                by_bucket[bucket].append(
                    {
                        "id": row_id,
                        "bucket": bucket,
                        "task_type": task_type,
                        "messages": [
                            {"role": str(m["role"]), "content": str(m["content"])}
                            for m in msgs
                        ],
                        "_ast_h": ast_h,
                        "_spasm_h": spasm_h,
                        "_fallback_group": fallback_grp,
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
    effective_avail = {
        b: (
            _effective_qa_available(by_bucket[b], max_chat_replay_share=max_chat_replay_share)
            if b == "spacelang_qa"
            else len(by_bucket[b])
        )
        for b in BUCKET_ORDER
    }
    available_total = sum(effective_avail.values())
    if available_total == 0:
        raise RuntimeError("No valid training records survived filtering; check input JSONL files.")

    # Compute per-bucket quotas honoring target ratios without oversampling empty buckets.
    non_empty = [b for b in BUCKET_ORDER if ratios[b] > 0.0 and effective_avail[b] > 0]
    norm_sum = sum(ratios[b] for b in non_empty) or 1.0
    eff_ratios = {b: (ratios[b] / norm_sum if b in non_empty else 0.0) for b in BUCKET_ORDER}
    max_balanced = (
        min(int(effective_avail[b] / eff_ratios[b]) for b in non_empty)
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
        if b == "spacelang_qa":
            chosen = _select_spacelang_qa_rows(
                by_bucket[b],
                want,
                max_chat_replay_share=max_chat_replay_share,
                rng=rng,
            )
            take = len(chosen)
            selected_by_bucket[b] = chosen
        else:
            take = min(want, len(by_bucket[b]))
            selected_by_bucket[b] = by_bucket[b][:take]
        remaining_budget -= take
        if effective_avail[b] > take and eff_ratios[b] > 0.0:
            unfilled.append(b)

    # Redistribute leftover quota only when strict_mix is disabled or an explicit
    # target_total exceeds the balanced cap (or for +-1 rounding residuals).
    if not strict_mix or target_total > 0:
        # Pre-order eligible QA rows respecting max_chat_replay_share for smooth top-up.
        qa_topup_pool = _select_spacelang_qa_rows(
            by_bucket["spacelang_qa"],
            effective_avail["spacelang_qa"],
            max_chat_replay_share=max_chat_replay_share,
            rng=rng,
        )
        qa_selected_ids = {r["id"] for r in selected_by_bucket.get("spacelang_qa", [])}
        qa_extras = [r for r in qa_topup_pool if r["id"] not in qa_selected_ids]
        qa_extra_idx = 0
        while remaining_budget > 0 and unfilled:
            progressed = False
            for b in list(unfilled):
                cur_n = len(selected_by_bucket[b])
                if b == "spacelang_qa":
                    if qa_extra_idx < len(qa_extras) and remaining_budget > 0:
                        selected_by_bucket[b].append(qa_extras[qa_extra_idx])
                        qa_extra_idx += 1
                        remaining_budget -= 1
                        progressed = True
                    if qa_extra_idx >= len(qa_extras):
                        unfilled.remove(b)
                else:
                    if cur_n < len(by_bucket[b]) and remaining_budget > 0:
                        selected_by_bucket[b].append(by_bucket[b][cur_n])
                        remaining_budget -= 1
                        progressed = True
                    if len(selected_by_bucket[b]) >= len(by_bucket[b]):
                        unfilled.remove(b)
            if not progressed:
                break

    train_rows, val_rows, split_group_stats = _split_grouped_train_val(
        selected_by_bucket,
        val_ratio=val_ratio,
        max_val=max_val,
        rng=rng,
    )
    total_selected = len(train_rows) + len(val_rows)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    write_jsonl_atomic(train_path, train_rows)
    write_jsonl_atomic(val_path, val_rows)

    all_selected = train_rows + val_rows
    actual_bucket_counts = Counter(r["bucket"] for r in all_selected)
    actual_ratios = {
        b: round(actual_bucket_counts[b] / max(1, total_selected), 4)
        for b in BUCKET_ORDER
    }
    qa_selected = [r for r in all_selected if r["bucket"] == "spacelang_qa"]
    qa_replay_n = sum(1 for r in qa_selected if r["task_type"] == "general_chat_replay")
    qa_grounded_n = len(qa_selected) - qa_replay_n

    manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "enable_thinking": False,
        "dedup_backend": dedup_backend,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "inputs": [str(p) for p in inputs],
        "qa_inputs": [str(p) for p in qa_inputs],
        "golden_path": str(golden_path),
        "loaded_records": loaded,
        "drops": dict(drops),
        "available_by_bucket": available_counts,
        "selected_by_bucket": {b: actual_bucket_counts[b] for b in BUCKET_ORDER},
        "spacelang_qa_breakdown": {
            "grounded_qa": qa_grounded_n,
            "general_chat_replay": qa_replay_n,
            "chat_replay_share": round(qa_replay_n / max(1, len(qa_selected)), 4) if qa_selected else 0.0,
            "max_chat_replay_share": round(float(max_chat_replay_share), 4),
        },
        "target_ratios": {b: round(ratios[b], 4) for b in BUCKET_ORDER},
        "actual_ratios": actual_ratios,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_group_count": split_group_stats["train_groups"],
        "val_group_count": split_group_stats["val_groups"],
        "train_path": str(train_path),
        "val_path": str(val_path),
    }
    write_json_atomic(out_dir / "dataset_manifest.json", manifest)
    return manifest


def _split_grouped_train_val(
    selected_by_bucket: Mapping[str, Sequence[dict[str, Any]]],
    *,
    val_ratio: float,
    max_val: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Assign entire underlying program groups atomically across all buckets to train or val.

    Two records sharing a non-empty `_ast_h` or `_spasm_h` (even across different buckets
    such as `mirror_sync`, `spacelang_codegen`, and `error_repair`) are merged via union-find
    into one atomic group so the same program never leaks across `train.jsonl` and `val.jsonl`.
    """
    all_rows: list[dict[str, Any]] = []
    bucket_totals: Counter[str] = Counter()
    for b in BUCKET_ORDER:
        for row in selected_by_bucket.get(b, ()):
            all_rows.append(row)
            bucket_totals[b] += 1

    total_selected = len(all_rows)
    if total_selected == 0:
        return [], [], {"train_groups": 0, "val_groups": 0}

    parent = list(range(total_selected))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    ast_owner: dict[str, int] = {}
    spasm_owner: dict[str, int] = {}
    fallback_owner: dict[str, int] = {}
    for idx, row in enumerate(all_rows):
        ast_h = str(row.get("_ast_h") or "")
        spasm_h = str(row.get("_spasm_h") or "")
        if ast_h:
            prev = ast_owner.get(ast_h)
            if prev is None:
                ast_owner[ast_h] = idx
            else:
                _union(prev, idx)
        if spasm_h:
            prev = spasm_owner.get(spasm_h)
            if prev is None:
                spasm_owner[spasm_h] = idx
            else:
                _union(prev, idx)
        if not ast_h and not spasm_h:
            fb = str(row.get("_fallback_group") or f"idx:{idx}")
            prev = fallback_owner.get(fb)
            if prev is None:
                fallback_owner[fb] = idx
            else:
                _union(prev, idx)

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(all_rows):
        grouped[_find(idx)].append(row)

    groups = list(grouped.values())
    rng.shuffle(groups)

    val_budget = min(max_val, max(1, int(round(total_selected * val_ratio)))) if total_selected >= 10 else 0
    bucket_soft_cap: dict[str, int] = {}
    bucket_hard_cap: dict[str, int] = {}
    for b in BUCKET_ORDER:
        n_b = bucket_totals[b]
        bucket_hard_cap[b] = max(0, n_b - 1)
        if val_budget > 0 and n_b >= 4:
            bucket_soft_cap[b] = min(
                max(1, n_b // 4),
                max(1, int(round(val_budget * (n_b / max(1, total_selected))))),
            )
        else:
            bucket_soft_cap[b] = 0

    val_group_indices: set[int] = set()
    val_bucket_counts: Counter[str] = Counter()
    val_total = 0

    if val_budget > 0 and len(groups) >= 2:
        # Pass 1: respect soft per-bucket caps to keep bucket ratios balanced in val.
        for g_idx, g in enumerate(groups):
            if val_total >= val_budget:
                break
            if val_total + len(g) > val_budget or len(val_group_indices) + 1 >= len(groups):
                continue
            g_counts = Counter(r["bucket"] for r in g)
            if all(val_bucket_counts[b] + cnt <= bucket_soft_cap[b] for b, cnt in g_counts.items()):
                val_group_indices.add(g_idx)
                val_bucket_counts.update(g_counts)
                val_total += len(g)

        # Pass 2: fill remaining val budget while never emptying any bucket out of train.
        if val_total < val_budget:
            for g_idx, g in enumerate(groups):
                if val_total >= val_budget:
                    break
                if g_idx in val_group_indices:
                    continue
                if val_total + len(g) > val_budget or len(val_group_indices) + 1 >= len(groups):
                    continue
                g_counts = Counter(r["bucket"] for r in g)
                if all(val_bucket_counts[b] + cnt <= bucket_hard_cap[b] for b, cnt in g_counts.items()):
                    val_group_indices.add(g_idx)
                    val_bucket_counts.update(g_counts)
                    val_total += len(g)

        # Pass 3: if all multi-task groups exceeded val_budget individually, place one small group in val.
        if val_total == 0:
            smallest_idx = min(range(len(groups)), key=lambda i: len(groups[i]))
            if len(groups[smallest_idx]) <= total_selected // 2:
                val_group_indices.add(smallest_idx)

    def _strip_internal(row: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in row.items() if not k.startswith("_")}

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for g_idx, g in enumerate(groups):
        target = val_rows if g_idx in val_group_indices else train_rows
        for row in g:
            target.append(_strip_internal(row))

    return train_rows, val_rows, {
        "train_groups": len(groups) - len(val_group_indices),
        "val_groups": len(val_group_indices),
    }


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
    parser.add_argument(
        "--qa-inputs",
        nargs="+",
        type=Path,
        default=[],
        help="Optional drop-in QA/chat JSONL files auto-normalized into the `spacelang_qa` bucket",
    )
    parser.add_argument("--golden", type=Path, default=GOLDEN_EVAL_PATH)
    parser.add_argument("--out-dir", type=Path, default=Path("training/data/dataset_v1"))
    parser.add_argument(
        "--mix",
        default="38,24,18,14,6",
        help="Bucket ratios: mirror,codegen,repair,replay[,spacelang_qa] (default: 38,24,18,14,6)",
    )
    parser.add_argument(
        "--max-chat-replay-share",
        type=float,
        default=0.15,
        help="Max share of Tier C `general_chat_replay` within `spacelang_qa` when grounded QA is present (default: 0.15)",
    )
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

    if not args.inputs and not args.qa_inputs:
        print("Error: provide --inputs / --qa-inputs <file1.jsonl> ... or --pull-hf <repo>", file=sys.stderr)
        return 2

    manifest = build_dataset(
        inputs=args.inputs,
        qa_inputs=args.qa_inputs,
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
        max_chat_replay_share=max(0.0, min(1.0, float(args.max_chat_replay_share))),
    )
    if args.push_hf:
        push_dataset_to_hf(args.out_dir, args.push_hf, private=not args.public)
        manifest["pushed_hf"] = args.push_hf
        manifest["hf_private"] = not args.public
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
