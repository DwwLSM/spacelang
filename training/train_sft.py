"""Unsloth BF16 LoRA SFT trainer for SpaceLang Qwen3.5-4B (L4 24 GB & A100 40/80 GB).

Key design guarantees:
  - Always uses BF16 LoRA (`load_in_4bit=False`) on the language backbone ONLY
    (vision/mmproj/embed/lm_head excluded via `resolve_qwen35_language_target_modules`).
  - Strict `enable_thinking=False` chat template formatting and assistant-only loss masking.
  - Auto-scales sequence length, batch size, and gradient accumulation by GPU VRAM
    (`L4 24 GB` -> 4096 ctx, `A100 40/80 GB` -> 8192 ctx matching `OPT_SP`).
  - Resumable Google Drive checkpoints + optional held-out `eval_gate.py` best-checkpoint
    selection so model promotion is governed by SpaceLang equivalence + canary guard.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    GOLDEN_EVAL_PATH,
    detect_gpu_profile,
    format_messages_qwen35,
    has_think_leak,
    iter_jsonl,
    resolve_qwen35_language_target_modules,
    unwrap_text_tokenizer,
    write_json_atomic,
)

_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")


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
        report = json.loads(report_path.read_text(encoding="utf-8"))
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

        # Rank BLESSED candidates ahead of non-BLESSED, then by SpaceLang overall, then canary.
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
        "optim": "adamw_8bit",
        "bf16": bf16,
        "fp16": not bf16,
        "logging_steps": logging_steps,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": save_total_limit,
        "seed": seed,
        "report_to": "none",
        "packing": False,
    }
    if max_steps > 0:
        kwargs["max_steps"] = max_steps
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = warmup_ratio
    if "dataset_text_field" in params:
        kwargs["dataset_text_field"] = "text"
    if "max_length" in params:
        kwargs["max_length"] = max_seq_length
    elif "max_seq_length" in params:
        kwargs["max_seq_length"] = max_seq_length
    if "dataset_num_proc" in params:
        kwargs["dataset_num_proc"] = min(4, os.cpu_count() or 2)
    if has_val:
        if "eval_strategy" in params:
            kwargs["eval_strategy"] = "steps"
            kwargs["eval_steps"] = save_steps
        elif "evaluation_strategy" in params:
            kwargs["evaluation_strategy"] = "steps"
            kwargs["eval_steps"] = save_steps
    # Filter defensively to exact accepted keys (unless **kwargs is present).
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if not has_var_kw:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return SFTConfig(**kwargs)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceLang Qwen3.5-4B BF16 LoRA SFT Trainer")
    parser.add_argument("--train-file", type=Path, default=Path("training/data/dataset_v1/train.jsonl"))
    parser.add_argument("--val-file", type=Path, default=Path("training/data/dataset_v1/val.jsonl"))
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("training/outputs/sft_run01"))
    parser.add_argument("--gpu-profile", default="auto", choices=("auto", "l4", "a100", "a100-80", "cpu"))
    parser.add_argument("--max-seq-length", type=int, default=0, help="0 = auto from GPU profile (4096 L4 / 8192 A100)")
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto from GPU profile")
    parser.add_argument("--grad-accum", type=int, default=0, help="0 = auto from GPU profile")
    parser.add_argument("--lora-r", type=int, default=0, help="0 = auto from GPU profile")
    parser.add_argument("--lora-alpha", type=int, default=0, help="0 = auto from GPU profile")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap for smoke runs")
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.01)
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
    eff_seq = args.max_seq_length or profile.sft_max_seq_length
    eff_bs = args.batch_size or profile.sft_batch_size
    eff_ga = args.grad_accum or profile.sft_grad_accum
    eff_r = args.lora_r or profile.lora_r
    eff_alpha = args.lora_alpha or profile.lora_alpha
    resume_ckpt = resolve_resume_checkpoint(args.output_dir, args.resume_from_checkpoint)

    plan = {
        "mode": "sft_bf16_lora",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "load_in_4bit": False,
        "enable_thinking": False,
        "language_backbone_only_lora": True,
        "gpu_profile": profile.to_dict(),
        "effective_hparams": {
            "max_seq_length": eff_seq,
            "per_device_train_batch_size": eff_bs,
            "gradient_accumulation_steps": eff_ga,
            "effective_batch_size": eff_bs * eff_ga,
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

    # Lazy GPU imports so CPU dry-runs have zero torch/unsloth dependency.
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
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

    def _load_formatted(path: Path) -> Any:
        texts: list[dict[str, str]] = []
        for rec in iter_jsonl(path):
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                continue
            formatted = format_messages_qwen35(
                tokenizer,
                msgs,
                add_generation_prompt=False,
                enable_thinking=False,
            )
            texts.append({"text": formatted})
        return Dataset.from_list(texts)

    train_ds = _load_formatted(args.train_file)
    val_ds = _load_formatted(args.val_file) if args.val_file.is_file() else None
    if val_ds is not None and len(val_ds) == 0:
        val_ds = None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_dir / "train_config.json", plan)

    sft_cfg = _build_sft_config(
        SFTConfig,
        output_dir=args.output_dir,
        max_seq_length=eff_seq,
        batch_size=eff_bs,
        grad_accum=eff_ga,
        epochs=args.epochs,
        max_steps=args.max_steps,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        bf16=profile.bf16,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        has_val=val_ds is not None,
        seed=args.seed,
    )

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "args": sft_cfg,
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = SFTTrainer(**trainer_kwargs)

    # Mask user/system prompt tokens so loss is computed strictly on assistant turns.
    try:
        from unsloth.chat_templates import train_on_responses_only  # type: ignore[import-not-found]

        trainer = train_on_responses_only(
            trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )
        plan["assistant_only_loss"] = True
    except Exception as exc:  # noqa: BLE001
        plan["assistant_only_loss"] = False
        plan["assistant_only_loss_note"] = f"{type(exc).__name__}: {exc}"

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
        "assistant_only_loss": plan.get("assistant_only_loss", False),
    }

    # Free GPU memory before running isolated checkpoint evaluations.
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
