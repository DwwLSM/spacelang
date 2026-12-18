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
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    GOLDEN_EVAL_PATH,
    NearDedupIndex,
    canonical_ast_hash,
    detect_gpu_profile,
    extract_code_block,
    format_messages_qwen35,
    has_think_leak,
    iter_jsonl,
    load_jsonl,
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


# ------------------------------------------------------------------ Offline ReST^EM (L4 Default)


def compute_safe_rest_em_batch_size(
    *,
    profile: Any,
    k_samples: int,
    requested_batch_size: int = 0,
    free_vram_gb: float | None = None,
) -> int:
    """Choose an OOM-safe prompt batch size for `generate(..., num_return_sequences=k)`.

    Respects explicit `--sample-batch-size > 0`; otherwise starts from `profile.rest_em_batch_size`
    and bounds `batch_size * k_samples` conservatively against available VRAM headroom.
    """
    if requested_batch_size > 0:
        return int(requested_batch_size)
    k = max(1, int(k_samples))
    base_bs = max(1, int(getattr(profile, "rest_em_batch_size", 2)))
    vram = float(free_vram_gb) if free_vram_gb is not None else float(getattr(profile, "vram_gb", 0.0))
    if vram <= 0.0:
        return 1
    # Reserve ~9 GB for BF16 4B weights when using total VRAM, then ~1.15 concurrent seqs/GB.
    usable_gb = max(4.0, vram - 9.0) if free_vram_gb is None else max(2.0, vram)
    max_concurrent_seqs = max(k, int(usable_gb * 1.15))
    vram_safe_bs = max(1, max_concurrent_seqs // k)
    return max(1, min(base_bs, vram_safe_bs))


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
    model_src = str(args.adapter) if args.adapter else args.model

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_src,
        max_seq_length=eff_seq,
        dtype=torch.bfloat16 if profile.bf16 else None,
        load_in_4bit=False,
    )
    FastLanguageModel.for_inference(model)
    tokenizer = unwrap_text_tokenizer(tokenizer)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    free_vram_gb: float | None = None
    if torch.cuda.is_available():
        try:
            free_bytes, _total_bytes = torch.cuda.mem_get_info()
            free_vram_gb = free_bytes / (1024**3)
        except Exception:  # noqa: BLE001
            free_vram_gb = None
    eff_bs = compute_safe_rest_em_batch_size(
        profile=profile,
        k_samples=eff_k,
        requested_batch_size=args.sample_batch_size,
        free_vram_gb=free_vram_gb,
    )

    prompts_text = [
        format_messages_qwen35(
            tokenizer,
            t["prompt_messages"],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in tasks
    ]

    all_completions: list[str] = []
    all_tasks_expanded: list[dict[str, Any]] = []
    all_records_expanded: list[dict[str, Any]] = []

    for start in range(0, len(tasks), max(1, eff_bs)):
        batch_texts = prompts_text[start : start + eff_bs]
        batch_items = tasks[start : start + eff_bs]
        enc = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max(512, eff_seq - args.max_new_tokens),
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        prompt_len = enc["input_ids"].shape[1]

        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_return_sequences=eff_k,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )

        for local_idx, item in enumerate(batch_items):
            for k_idx in range(eff_k):
                seq = out_ids[local_idx * eff_k + k_idx]
                gen_text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                all_completions.append(gen_text)
                all_tasks_expanded.append(item["task"])
                all_records_expanded.append(item)

    del model
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    scored = compute_decomposed_rewards(all_completions, all_tasks_expanded, workers=args.workers)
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
        pid = rec["id"]
        code = extract_code_block(text)
        h = canonical_ast_hash(code) if code else canonical_ast_hash(text)
        if h in seen_hashes_per_prompt[pid]:
            continue
        if len(winners_by_prompt[pid]) >= args.max_per_prompt:
            continue
        seen_hashes_per_prompt[pid].add(h)
        winners_by_prompt[pid].append(
            {
                "id": f"restem_r{args.round}_{pid}_{len(winners_by_prompt[pid])}",
                "bucket": rec["bucket"],
                "task_type": rec["task_type"],
                "source": f"rest_em_round{args.round}",
                "messages": [*rec["prompt_messages"], {"role": "assistant", "content": text}],
                "reward": eq_r,
            }
        )

    winner_rows = [row for rows in winners_by_prompt.values() for row in rows]
    rng = random.Random(args.seed + args.round)

    anchor_rows: list[dict[str, Any]] = []
    if args.sft_anchor is not None and args.sft_anchor.is_file() and winner_rows and args.anchor_ratio > 0:
        pool = load_jsonl(args.sft_anchor)
        rng.shuffle(pool)
        want_anchor = int(round(len(winner_rows) * args.anchor_ratio / max(1e-6, 1.0 - args.anchor_ratio)))
        anchor_rows = pool[: min(len(pool), want_anchor)]

    merged = winner_rows + anchor_rows
    rng.shuffle(merged)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = args.output_dir / f"rest_em_round{args.round}.jsonl"
    write_jsonl_atomic(out_jsonl, merged)

    stats = {
        "mode": "rest-em",
        "round": args.round,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prompts_sampled": len(tasks),
        "k_samples": eff_k,
        "total_completions": len(all_completions),
        "prompts_solved": len(winners_by_prompt),
        "solve_rate": round(len(winners_by_prompt) / max(1, len(tasks)), 4),
        "verified_winners": len(winner_rows),
        "anchor_rows_mixed": len(anchor_rows),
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
        "report_to": "none",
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

    model_src = str(args.adapter) if args.adapter else args.model
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_src,
        max_seq_length=eff_seq,
        dtype=torch.bfloat16 if profile.bf16 else None,
        load_in_4bit=False,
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
    }
    write_json_atomic(args.output_dir / "grpo_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


def _run_dry_run(mode: str, profile: Any) -> int:
    """Exercise the real C++20 verifier reward channels on CPU with zero GPU imports."""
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
        choices=("auto", "l4", "a100", "a100-40", "a100-80", "g4", "g4-96", "cpu"),
    )
    parser.add_argument("--max-prompts", type=int, default=2000)
    parser.add_argument("--max-seq-length", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None, help="C++20 verifier worker processes")
    # ReST^EM options
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--k-samples", type=int, default=0, help="0 = auto from GPU profile (8 on L4/A100)")
    parser.add_argument("--sample-batch-size", type=int, default=0)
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
    parser.add_argument("--dry-run", action="store_true", help="Exercise C++20 reward functions on CPU")
    args = parser.parse_args(argv)

    profile = detect_gpu_profile(args.gpu_profile)
    if args.dry_run:
        return _run_dry_run(args.mode, profile)
    if args.mode == "rest-em":
        return _run_rest_em(args, profile)
    return _run_online_grpo(args, profile)


if __name__ == "__main__":
    raise SystemExit(main())
