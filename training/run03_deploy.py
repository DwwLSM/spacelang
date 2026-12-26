"""One-click, resumable Run 03 training & deployment orchestrator for SpaceLang.

Turns a fresh git clone on a university Linux T4 server, a local RTX 4060 PC, or a
Colab VM into the complete Run 03 flow:

  dataprep -> pretokenize -> sft -> rest_em -> eval -> export

Run03 defaults are baked in:
  * dataset mix            : 38,24,18,14,6 (--max-chat-replay-share 0.15)
  * SFT learning rate      : pi * phi / 6 * 1e-4  (~8.4720e-5)
  * pretokenized Arrow cache passed via --pretokenized-dir
  * --aot-schedule on for >= 24 GB GPUs, off for <= 16 GB (grad_ckpt stays on)
  * ReST^EM                : --mode rest-em --resume-rollouts --run-sft
  * GGUF export            : --quant Q4_K_M -> SpaceLang-Qwen3.5-4B.Q4_K_M.gguf

A unified <work_dir>/run_status.json is continuously updated with the active stage,
status, timestamps, hardware profile, active subprocess command/PID, and artifact paths.

Usage:
  python training/run03_deploy.py --work-dir runs/run03 --monitor
  python training/run03_deploy.py --dry-run --gpu-profile t4-16gb
  bash scripts/run03.sh --work-dir runs/run03 --monitor --resume
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    GOLDEN_EVAL_PATH,
    GPUProfile,
    detect_gpu_profile,
    detect_optional_kernels,
    install_prebuilt_linear_attention_kernels,
    resolve_load_in_4bit,
    write_json_atomic,
)
from training.monitor_server import detect_monitor_access_info  # noqa: E402
from training.pretokenize import AOT_MANIFEST_FILENAME  # noqa: E402

TRAINING_DIR = Path(__file__).resolve().parent
REPO_ROOT = TRAINING_DIR.parent

RUN03_MIX = "38,24,18,14,6"
RUN03_MAX_CHAT_REPLAY_SHARE = 0.15
RUN03_EXPORT_QUANT = "Q4_K_M"
RUN03_GGUF_FILENAME = "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"
# Golden-ratio learning rate: pi * ((1 + sqrt(5)) / 2) / 6 * 1e-4 (~8.4720e-5).
RUN03_LR = math.pi * ((1.0 + math.sqrt(5.0)) / 2.0) / 6.0 * 1e-4
# Corrected Run 03 SFT schedule (608,823 train rows / batch 32 / 1.0 epoch -> ~19,026 steps).
RUN03_EFFECTIVE_BATCH_SIZE = 32
RUN03_EPOCHS = 1.0
RUN03_SAVE_STEPS = 500
RUN03_EVAL_STEPS = 500
RUN03_EVAL_MAX_SAMPLES = 0
RUN03_SAVE_TOTAL_LIMIT = 8
RUN03_MAX_EVAL_CHECKPOINTS = 6

STAGES: tuple[str, ...] = ("dataprep", "pretokenize", "sft", "rest_em", "eval", "export")
GPU_PROFILE_CHOICES: tuple[str, ...] = (
    "auto",
    "t4",
    "t4-16gb",
    "rtx4060",
    "rtx4060-8gb",
    "8gb",
    "l4",
    "l4-24",
    "l4-24gb",
    "a100-40",
    "a100-40gb",
    "a100",
    "a100-80",
    "a100-80gb",
    "g4",
    "g4-96",
    "g4-96gb",
    "cpu",
)
DEFAULT_MONITOR_HOST = "127.0.0.1"
DEFAULT_MONITOR_PORT = 8765


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def work_paths(work_dir: Path, baseline_path: Path | None = None) -> dict[str, Path]:
    """Unified shared Run 03 layout (aligned with common.training_run_paths()).

    <work_dir>/data_cache/{dataset,aot_pretokenized,custom_qa}
    <work_dir>/{sft,rest_em,eval,export,logs,run_status.json,blessed_baseline.json}
    """
    work_dir = Path(work_dir)
    data_cache = work_dir / "data_cache"
    dataset_dir = data_cache / "dataset"
    baseline = Path(baseline_path) if baseline_path is not None else work_dir / "blessed_baseline.json"
    return {
        "work_dir": work_dir,
        "data_cache": data_cache,
        "data_cache_dir": data_cache,
        "data_dir": data_cache,
        "custom_qa_dir": data_cache / "custom_qa",
        "collected": data_cache / "collected_python.jsonl",
        "replay": data_cache / "replay_python.jsonl",
        "synthetic": data_cache / "synthetic_tasks.jsonl",
        "qa": data_cache / "spacelang_qa.jsonl",
        "dataset_dir": dataset_dir,
        "train_file": dataset_dir / "train.jsonl",
        "val_file": dataset_dir / "val.jsonl",
        "pretok_dir": data_cache / "aot_pretokenized",
        "sft_dir": work_dir / "sft",
        "rest_em_dir": work_dir / "rest_em",
        "eval_dir": work_dir / "eval",
        "export_dir": work_dir / "export",
        "logs_dir": work_dir / "logs",
        "status": work_dir / "run_status.json",
        "status_path": work_dir / "run_status.json",
        "baseline": baseline,
        "baseline_path": baseline,
        "gguf": work_dir / "export" / RUN03_GGUF_FILENAME,
        "gguf_path": work_dir / "export" / RUN03_GGUF_FILENAME,
    }


def export_requires_blessed(
    stage1_verdict: str | None,
    *,
    baseline_exists: bool = False,
) -> bool:
    """Fail closed unless this is an explicit fresh BASELINE bootstrap with no prior baseline."""
    if baseline_exists:
        return True
    return str(stage1_verdict or "").strip().upper() != "BASELINE"


def _read_eval_report_verdict(report_path: Path | str | None) -> str | None:
    if report_path is None:
        return None
    path = Path(report_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    verdict = data.get("verdict")
    return str(verdict) if verdict is not None else None


def profile_cli_name(profile: GPUProfile) -> str:
    # `detect_gpu_profile('cpu')` falls through to the 'cpu-or-small' dataclass; map it
    # back to a CLI-accepted `--gpu-profile` choice for subprocesses.
    return "cpu" if profile.name == "cpu-or-small" else profile.name


def aot_schedule_setting(profile: GPUProfile) -> str:
    """Strategy C AOT grad-ckpt scheduling only on >= 24 GB GPUs (L4/A100/G4)."""
    return "on" if float(profile.vram_gb) >= 24.0 else "off"


def discover_custom_qa(custom_qa_dir: Path | None) -> list[Path]:
    if custom_qa_dir is None:
        return []
    directory = Path(custom_qa_dir)
    if not directory.is_dir():
        return []
    return [p for p in sorted(directory.glob("*.jsonl"), key=lambda p: p.name) if p.is_file()]


def _script(name: str) -> str:
    return str(TRAINING_DIR / name)


def _fmt_lr(lr: float) -> str:
    return f"{lr:.12g}"


def build_commands(
    *,
    work_dir: Path,
    profile: GPUProfile,
    model: str = DEFAULT_BASE_MODEL,
    custom_qa_dir: Path | None = None,
    push_hf: str | None = None,
    push_dataset_hf: str | None = None,
    resume: bool = False,
    collect_limit: int = 10000,
    replay_limit: int = 10000,
    synthetic_limit: int = 50000,
    qa_limit: int = 0,
    workers: int | None = None,
    epochs: float = RUN03_EPOCHS,
    max_prompts: int = 2000,
    rest_em_round: int = 1,
    sft_max_steps: int = 0,
    seed: int = 2026,
    golden: Path = GOLDEN_EVAL_PATH,
    load_in_4bit_spec: str = "auto",
    baseline_path: Path | None = None,
    stage1_verdict: str | None = None,
    baseline_exists: bool | None = None,
    effective_batch_size: int = RUN03_EFFECTIVE_BATCH_SIZE,
    save_steps: int = RUN03_SAVE_STEPS,
    eval_steps: int = RUN03_EVAL_STEPS,
    eval_max_samples: int = RUN03_EVAL_MAX_SAMPLES,
    save_total_limit: int = RUN03_SAVE_TOTAL_LIMIT,
    max_eval_checkpoints: int = RUN03_MAX_EVAL_CHECKPOINTS,
) -> dict[str, list[list[str]]]:
    """Return {stage: [argv, ...]} for the full Run 03 workflow (pure, CPU-testable)."""
    py = sys.executable
    p = work_paths(work_dir, baseline_path)
    workers_n = int(workers) if workers and workers > 0 else min(8, os.cpu_count() or 2)
    custom_qa = discover_custom_qa(custom_qa_dir)
    profile_name = profile_cli_name(profile)
    seq_len = int(profile.sft_max_seq_length)
    baseline = str(p["baseline"])

    # ---- dataprep
    collect_cmd = [
        py, _script("collect_python.py"),
        "--mode", "spacelang",
        "--limit", str(collect_limit),
        "--workers", str(workers_n),
        "--resume",
        "--out", str(p["collected"]),
    ]
    replay_cmd = [
        py, _script("collect_python.py"),
        "--mode", "replay",
        "--limit", str(replay_limit),
        "--resume",
        "--out", str(p["replay"]),
    ]
    synth_cmd = [
        py, _script("gen_synthetic.py"),
        "--collected", str(p["collected"]),
        "--limit", str(synthetic_limit),
        "--workers", str(workers_n),
        "--seed", str(seed),
        "--out", str(p["synthetic"]),
    ]
    qa_cmd = [
        py, _script("gen_qa.py"),
        "--collected", str(p["collected"]),
        "--out", str(p["qa"]),
        "--seed", str(seed),
    ]
    if qa_limit > 0:
        qa_cmd.extend(["--limit", str(qa_limit)])
    build_cmd = [
        py, _script("build_dataset.py"),
        "--inputs", str(p["synthetic"]), str(p["replay"]),
        "--qa-inputs", str(p["qa"]), *[str(c) for c in custom_qa],
        "--out-dir", str(p["dataset_dir"]),
        "--mix", RUN03_MIX,
        "--max-chat-replay-share", str(RUN03_MAX_CHAT_REPLAY_SHARE),
        "--seed", str(seed),
    ]
    if push_dataset_hf:
        build_cmd.extend(["--push-hf", push_dataset_hf])
    dataprep = [collect_cmd, replay_cmd, synth_cmd, qa_cmd, build_cmd]

    # ---- pretokenize (Stage I CPU AOT Arrow cache; shared max{seq_len} layout with notebooks)
    aot_seq_dir = p["pretok_dir"] / f"max{seq_len}"
    pretok_cmd = [
        py, _script("pretokenize.py"),
        "--train-file", str(p["train_file"]),
        "--val-file", str(p["val_file"]),
        "--model", model,
        "--out-dir", str(aot_seq_dir),
        "--max-seq-length", str(seq_len),
        "--num-proc", str(workers_n),
    ]

    # ---- sft (Run 03 golden-ratio LR, 4-bit auto on t4-16gb / rtx4060-8gb)
    sft_cmd = [
        py, _script("train_sft.py"),
        "--model", model,
        "--train-file", str(p["train_file"]),
        "--val-file", str(p["val_file"]),
        "--pretokenized-dir", str(aot_seq_dir),
        "--output-dir", str(p["sft_dir"]),
        "--gpu-profile", profile_name,
        "--max-seq-length", str(seq_len),
        "--load-in-4bit", load_in_4bit_spec,
        "--aot-schedule", aot_schedule_setting(profile),
        "--effective-batch-size", str(effective_batch_size),
        "--epochs", str(epochs),
        "--lr", _fmt_lr(RUN03_LR),
        "--save-steps", str(save_steps),
        "--eval-steps", str(eval_steps),
        "--eval-max-samples", str(eval_max_samples),
        "--save-total-limit", str(save_total_limit),
        "--max-eval-checkpoints", str(max_eval_checkpoints),
        "--resume-from-checkpoint", "auto",
        "--seed", str(seed),
    ]
    if sft_max_steps > 0:
        sft_cmd.extend(["--max-steps", str(sft_max_steps)])

    # ---- rest_em (ReST^EM rollouts + clean re-SFT on winners)
    sft_adapter = p["sft_dir"] / "final_adapter"
    rest_em_cmd = [
        py, _script("train_grpo.py"),
        "--mode", "rest-em",
        "--model", model,
        "--adapter", str(sft_adapter),
        "--prompts-file", str(p["train_file"]),
        "--sft-anchor", str(p["train_file"]),
        "--val-file", str(p["val_file"]),
        "--golden", str(golden),
        "--output-dir", str(p["rest_em_dir"]),
        "--gpu-profile", profile_name,
        "--max-prompts", str(max_prompts),
        "--round", str(rest_em_round),
        "--resume-rollouts",
        "--run-sft",
        "--load-in-4bit", load_in_4bit_spec,
        "--seed", str(seed),
    ]

    # ---- eval (candidate post-RL adapter first; SFT final_adapter fallback)
    post_rl_adapter = p["rest_em_dir"] / f"sft_after_rest_em_r{rest_em_round}" / "final_adapter"

    def _eval_cmd(adapter: Path, out_report: Path) -> list[str]:
        return [
            py, _script("eval_gate.py"),
            "--backend", "unsloth",
            "--model", model,
            "--adapter", str(adapter),
            "--golden", str(golden),
            "--stage", "bf16",
            "--batch-size", str(profile.eval_batch_size),
            "--baseline", baseline,
            "--out", str(out_report),
        ]

    eval_cmds = [_eval_cmd(post_rl_adapter, p["eval_dir"] / "eval_report.json")]
    if post_rl_adapter != sft_adapter:
        eval_cmds.append(_eval_cmd(sft_adapter, p["eval_dir"] / "eval_report_sft.json"))

    # ---- export (fail-closed: always pass --require-blessed whenever a prior baseline exists
    # or Stage 1 verdict is anything other than explicit fresh BASELINE bootstrap)
    eff_baseline_exists = p["baseline"].is_file() if baseline_exists is None else bool(baseline_exists)
    export_cmd = [
        py, _script("export_gguf.py"),
        "--adapter", str(post_rl_adapter),
        "--eval-report", str(p["eval_dir"] / "eval_report.json"),
        "--baseline", baseline,
        "--golden", str(golden),
        "--export-dir", str(p["export_dir"]),
        "--quant", RUN03_EXPORT_QUANT,
        "--update-baseline",
        "--release-tag", Path(work_dir).name,
    ]
    if export_requires_blessed(stage1_verdict, baseline_exists=eff_baseline_exists):
        export_cmd.append("--require-blessed")
    if push_hf:
        export_cmd.extend(["--push-hf", push_hf])

    return {
        "dataprep": dataprep,
        "pretokenize": [pretok_cmd],
        "sft": [sft_cmd],
        "rest_em": [rest_em_cmd],
        "eval": eval_cmds,
        "export": [export_cmd],
    }


def monitor_endpoints(
    host: str,
    port: int,
    *,
    user: str | None = None,
    server: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Environment-adaptive monitor URLs (Colab proxy, JupyterHub proxy, local URL + SSH tunnel)."""
    return detect_monitor_access_info(host, port, env=env, user=user, server=server)


def _check_python_and_cuda() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "python_ok": sys.version_info >= (3, 10),
        "platform": platform.platform(),
        "executable": sys.executable,
        "cuda": {"available": False, "detail": "nvidia-smi not found"},
    }
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                check=False,
            )
            lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
            info["cuda"] = {
                "available": proc.returncode == 0 and bool(lines),
                "detail": lines or (proc.stderr or "").strip()[:400],
            }
        except (OSError, subprocess.SubprocessError) as exc:
            info["cuda"] = {"available": False, "detail": str(exc)}
    return info


def _has_cpp_build_tools() -> dict[str, bool]:
    compiler = None
    for name in (os.environ.get("CXX", "").strip(), "g++", "clang++", "c++"):
        if name and (Path(name).is_file() or shutil.which(name)):
            compiler = name
            break
    if compiler is None and os.name == "nt" and shutil.which("cl"):
        compiler = "cl"
    return {"cmake": bool(shutil.which("cmake")), "compiler": bool(compiler)}


def run_bootstrap(*, install_deps: bool = False, dry_run: bool = False) -> dict[str, Any]:
    """Check Python/CUDA, optionally install deps, build native extensions with fallback."""
    checks = _check_python_and_cuda()
    tools = _has_cpp_build_tools()
    ext_cpp_present = importlib.util.find_spec("spacelang._spacelang_cpp") is not None
    summary: dict[str, Any] = {
        "checks": checks,
        "build_tools": tools,
        "install_deps": bool(install_deps),
        "kernel_availability": detect_optional_kernels(),
        "actions": [],
        "ok": True,
    }

    def _record(name: str, status: str, detail: Any = None) -> None:
        summary["actions"].append({"name": name, "status": status, "detail": detail})

    if dry_run:
        _record("check_python_cuda", "planned", checks)
        if install_deps:
            _record("install_deps", "planned", [sys.executable, "-m", "pip", "install", "-r", str(TRAINING_DIR / "requirements.txt")])
            kernel_plan = install_prebuilt_linear_attention_kernels(dry_run=True)
            _record("install_prebuilt_kernels", "planned" if kernel_plan["eligible"] else "skipped", kernel_plan)
        else:
            _record("install_prebuilt_kernels", "skipped", "--install-deps not requested")
        if ext_cpp_present:
            _record("build_spacelang_cpp", "already_available", "spacelang._spacelang_cpp importable")
        elif tools["cmake"] and tools["compiler"]:
            _record("build_spacelang_cpp", "planned", [sys.executable, "-m", "pip", "install", "--no-deps", "-e", "."])
        else:
            _record("build_spacelang_cpp", "fallback_python", "cmake/C++ compiler unavailable")
        if tools["compiler"]:
            _record("build_near_dedup", "planned", "compile training/_near_dedup.cpp into training/.cache")
        else:
            _record("build_near_dedup", "fallback_python", "no C++ compiler available")
        return summary

    _record("check_python_cuda", "ok" if checks["python_ok"] else "warning", checks)
    if not checks["python_ok"]:
        summary["ok"] = False
        return summary

    if install_deps:
        cmd = [sys.executable, "-m", "pip", "install", "-r", str(TRAINING_DIR / "requirements.txt")]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        _record("install_deps", "ok" if proc.returncode == 0 else "failed", {"returncode": proc.returncode})
        if proc.returncode != 0:
            summary["ok"] = False
            return summary
    else:
        _record("install_deps", "skipped", "--install-deps not requested")

    if install_deps:
        kernel_result = install_prebuilt_linear_attention_kernels(dry_run=False)
        _record(
            "install_prebuilt_kernels",
            "ok" if kernel_result.get("ok") else "warning",
            kernel_result,
        )
        summary["kernel_availability"] = detect_optional_kernels()
    else:
        _record("install_prebuilt_kernels", "skipped", "--install-deps not requested")

    if ext_cpp_present:
        _record("build_spacelang_cpp", "already_available", "spacelang._spacelang_cpp importable")
    elif tools["cmake"] and tools["compiler"]:
        cmd = [sys.executable, "-m", "pip", "install", "--no-deps", "-e", "."]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        _record(
            "build_spacelang_cpp",
            "ok" if proc.returncode == 0 else "fallback_python",
            {"returncode": proc.returncode},
        )
    else:
        _record("build_spacelang_cpp", "fallback_python", "cmake/C++ compiler unavailable; pure-Python VM stays active")

    try:
        from training._near_dedup_loader import load_native_near_dedup

        lib = load_native_near_dedup(force_reload=True)
        _record("build_near_dedup", "ok" if lib is not None else "fallback_python", "ctypes library loaded" if lib is not None else "Python MinHash fallback")
    except Exception as exc:  # noqa: BLE001
        _record("build_near_dedup", "fallback_python", str(exc)[:300])

    return summary


def sft_resume_batch_size_conflict(sft_dir: Path, requested_effective_batch_size: int) -> dict[str, Any] | None:
    """Return prior-vs-requested batch size when an old SFT run would be silently inherited."""
    cfg_path = Path(sft_dir) / "train_config.json"
    if not cfg_path.is_file():
        return None
    try:
        saved = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict):
        return None
    hp = saved.get("effective_hparams") if isinstance(saved.get("effective_hparams"), dict) else {}
    prior = hp.get("effective_batch_size", saved.get("effective_batch_size"))
    try:
        prior_int = int(prior)
    except (TypeError, ValueError):
        return None
    if prior_int > 0 and prior_int != int(requested_effective_batch_size):
        return {
            "prior_effective_batch_size": prior_int,
            "requested_effective_batch_size": int(requested_effective_batch_size),
            "config_path": str(cfg_path),
        }
    return None


def _artifact_ok(stage: str, paths: Mapping[str, Path], *, round_num: int = 1) -> bool:
    if stage == "dataprep":
        return (paths["dataset_dir"] / "train.jsonl").is_file() and (paths["dataset_dir"] / "dataset_manifest.json").is_file()
    if stage == "pretokenize":
        if (paths["pretok_dir"] / AOT_MANIFEST_FILENAME).is_file():
            return True
        return any((d / AOT_MANIFEST_FILENAME).is_file() for d in paths["pretok_dir"].glob("max*"))
    if stage == "sft":
        return (paths["sft_dir"] / "final_adapter").is_dir() or (paths["sft_dir"] / "train_summary.json").is_file()
    if stage == "rest_em":
        return (paths["rest_em_dir"] / f"sft_after_rest_em_r{round_num}" / "final_adapter").is_dir()
    if stage == "eval":
        if not paths["eval_dir"].is_dir():
            return False
        for report in paths["eval_dir"].glob("eval_report*.json"):
            try:
                data = json.loads(report.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict) and str(data.get("verdict") or "") in ("BLESSED", "BASELINE"):
                return True
        return False
    if stage == "export":
        return paths["gguf"].is_file() and (paths["export_dir"] / "release_manifest.json").is_file()
    return False


def _build_status(
    *,
    work_dir: Path,
    profile: GPUProfile,
    load_in_4bit: bool,
    resume: bool,
    baseline_path: Path | None = None,
) -> dict[str, Any]:
    p = work_paths(work_dir, baseline_path)
    now = _utc_now_iso()
    previous: dict[str, Any] = {}
    if resume and p["status"].is_file():
        try:
            loaded = json.loads(p["status"].read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                previous = loaded
        except (OSError, ValueError):
            previous = {}
    stages = previous.get("stages") if isinstance(previous.get("stages"), dict) else {}
    artifacts = previous.get("artifacts") if isinstance(previous.get("artifacts"), dict) else {}
    artifacts = {
        **artifacts,
        "work_dir": str(p["work_dir"].resolve()),
        "data_cache": str(p["data_cache"]),
        "dataset_dir": str(p["dataset_dir"]),
        "pretokenized_dir": str(p["pretok_dir"]),
        "custom_qa_dir": str(p["custom_qa_dir"]),
        "telemetry_path": str(p["sft_dir"] / "telemetry.jsonl"),
        "eval_dir": str(p["eval_dir"]),
        "export_dir": str(p["export_dir"]),
        "log_dir": str(p["logs_dir"]),
        "baseline_path": str(p["baseline"]),
        "gguf_path": str(p["gguf"]),
    }
    return {
        "schema_version": 1,
        "run_name": p["work_dir"].name,
        "work_dir": str(p["work_dir"].resolve()),
        "status": previous.get("status", "pending") if resume else "pending",
        "current_stage": previous.get("current_stage") if resume else None,
        "started_at": (previous.get("started_at") if resume else None) or now,
        "updated_at": now,
        "finished_at": None if not resume else previous.get("finished_at"),
        "hardware_profile": profile.to_dict(),
        "gpu_profile": profile_cli_name(profile),
        "load_in_4bit": bool(load_in_4bit),
        "active_command": None,
        "active_pid": None,
        "telemetry_path": str(p["sft_dir"] / "telemetry.jsonl"),
        "eval_report_path": previous.get("eval_report_path") if resume else None,
        "gguf_path": str(p["gguf"]),
        "monitor_url": previous.get("monitor_url") if resume else None,
        "artifacts": artifacts,
        "stages": dict(stages),
    }


def _write_status(status_path: Path, status: dict[str, Any]) -> None:
    status["updated_at"] = _utc_now_iso()
    status_path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(status_path, status)


def _run_logged_command(
    cmd: Sequence[str],
    *,
    log_path: Path,
    on_poll: Callable[[subprocess.Popen[str]], None] | None = None,
    on_start: Callable[[subprocess.Popen[str]], None] | None = None,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        if on_start is not None:
            on_start(proc)

        def _pump() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    log_fh.write(line)
                    log_fh.flush()
                    try:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                    except (OSError, UnicodeError):
                        pass
            except (OSError, ValueError):
                pass
            finally:
                try:
                    proc.stdout.close()
                except OSError:
                    pass

        reader = threading.Thread(target=_pump, daemon=True)
        reader.start()
        while proc.poll() is None:
            if on_poll is not None:
                on_poll(proc)
            time.sleep(0.5)
        reader.join(timeout=3.0)
        rc = proc.wait()
    return int(rc or 0)


def _start_monitor(
    *,
    work_dir: Path,
    host: str,
    port: int,
    logs_dir: Path,
) -> tuple[subprocess.Popen[Any] | None, Any, Path]:
    log_path = logs_dir / "monitor.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8", errors="replace")
    cmd = [
        sys.executable,
        str(TRAINING_DIR / "monitor_server.py"),
        "--run-dir", str(work_dir),
        "--host", host,
        "--port", str(port),
    ]
    try:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=log_fh, stderr=subprocess.STDOUT)
    except OSError:
        log_fh.close()
        raise
    return proc, log_fh, log_path


def _stop_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        try:
            proc.kill()
        except OSError:
            pass


def run_pipeline(args: argparse.Namespace) -> int:
    work_dir: Path = Path(args.work_dir)
    baseline_override = Path(args.baseline) if getattr(args, "baseline", None) is not None else None
    p = work_paths(work_dir, baseline_override)
    profile = detect_gpu_profile(args.gpu_profile)
    load4 = resolve_load_in_4bit(args.load_in_4bit, profile)
    selected_stages = list(STAGES) if args.stage == "all" else [args.stage]
    commands = build_commands(
        work_dir=work_dir,
        profile=profile,
        model=args.model,
        custom_qa_dir=args.custom_qa_dir,
        push_hf=args.push_hf,
        push_dataset_hf=args.push_dataset_hf,
        resume=args.resume,
        collect_limit=args.collect_limit,
        replay_limit=args.replay_limit,
        synthetic_limit=args.synthetic_limit,
        qa_limit=args.qa_limit,
        epochs=args.epochs,
        max_prompts=args.max_prompts,
        rest_em_round=1,
        sft_max_steps=args.max_steps,
        seed=args.seed,
        load_in_4bit_spec=args.load_in_4bit,
        baseline_path=baseline_override,
        effective_batch_size=args.effective_batch_size,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_max_samples=args.eval_max_samples,
        save_total_limit=args.save_total_limit,
        max_eval_checkpoints=args.max_eval_checkpoints,
    )

    status = _build_status(
        work_dir=work_dir,
        profile=profile,
        load_in_4bit=load4,
        resume=args.resume,
        baseline_path=baseline_override,
    )
    monitor_info = monitor_endpoints(args.monitor_host, args.monitor_port) if args.monitor else None
    if monitor_info is not None:
        status["monitor_url"] = monitor_info["local_url"]
    p["logs_dir"].mkdir(parents=True, exist_ok=True)
    _write_status(p["status"], status)

    monitor_proc: subprocess.Popen[Any] | None = None
    monitor_fh: Any = None
    try:
        if args.bootstrap:
            print("[run03] Bootstrap: checking Python/CUDA and native extensions...", flush=True)
            boot = run_bootstrap(install_deps=args.install_deps, dry_run=False)
            status["bootstrap"] = boot
            _write_status(p["status"], status)
            if not boot.get("ok", False):
                status["status"] = "failed"
                status["finished_at"] = _utc_now_iso()
                _write_status(p["status"], status)
                print(json.dumps({"status": "failed", "stage": "bootstrap", "bootstrap": boot}, indent=2), file=sys.stderr)
                return 1

        if args.monitor and monitor_info is not None:
            try:
                monitor_proc, monitor_fh, monitor_log = _start_monitor(
                    work_dir=work_dir,
                    host=args.monitor_host,
                    port=args.monitor_port,
                    logs_dir=p["logs_dir"],
                )
                status["artifacts"]["monitor_log"] = str(monitor_log)
                status["monitor_pid"] = monitor_proc.pid
                _write_status(p["status"], status)
            except OSError as exc:
                monitor_info["start_error"] = str(exc)
                print(f"[run03] Warning: monitor failed to start: {exc}", file=sys.stderr, flush=True)
            print(f"[run03] Monitor: {monitor_info['local_url']}", flush=True)
            if monitor_info.get("jupyterhub_proxy_url"):
                print(f"[run03] JupyterHub proxy URL: {monitor_info['jupyterhub_proxy_url']}", flush=True)
            if monitor_info.get("colab_proxy_expr"):
                print(f"[run03] Colab proxy: {monitor_info['colab_proxy_js']}", flush=True)
            print(f"[run03] SSH tunnel (from your laptop): {monitor_info['ssh_tunnel']}", flush=True)
            print(f"[run03] SSH tunnel template: {monitor_info['ssh_tunnel_template']}", flush=True)

        status["status"] = "running"
        status["finished_at"] = None
        _write_status(p["status"], status)

        for stage in selected_stages:
            prev = status["stages"].get(stage) if isinstance(status["stages"].get(stage), dict) else {}
            if args.resume and _artifact_ok(stage, p, round_num=1):
                status["stages"][stage] = {
                    **prev,
                    "status": "completed",
                    "finished_at": prev.get("finished_at") or _utc_now_iso(),
                    "skipped_resume": True,
                }
                status["current_stage"] = stage
                _write_status(p["status"], status)
                print(f"[run03] Stage {stage}: already complete, skipping (--resume)", flush=True)
                continue

            if stage == "sft":
                conflict = sft_resume_batch_size_conflict(p["sft_dir"], int(args.effective_batch_size))
                if conflict is not None:
                    message = (
                        f"[run03] ERROR: {conflict['config_path']} was created with "
                        f"effective_batch_size={conflict['prior_effective_batch_size']} but Run 03 requests "
                        f"{conflict['requested_effective_batch_size']}. Stop any running SFT process and "
                        f"archive/move {p['sft_dir']} before starting a clean Run 03 SFT."
                    )
                    print(message, file=sys.stderr, flush=True)
                    status["current_stage"] = "sft"
                    status["status"] = "failed"
                    status["finished_at"] = _utc_now_iso()
                    status["stages"]["sft"] = {
                        "status": "failed",
                        "started_at": _utc_now_iso(),
                        "finished_at": _utc_now_iso(),
                        "error": message,
                    }
                    _write_status(p["status"], status)
                    return 1

            status["current_stage"] = stage
            stage_doc: dict[str, Any] = {
                "status": "running",
                "started_at": _utc_now_iso(),
                "finished_at": None,
                "command": None,
                "pid": None,
                "returncode": None,
                "log": None,
            }
            status["stages"][stage] = stage_doc
            _write_status(p["status"], status)
            print(f"[run03] Stage {stage}: starting", flush=True)

            stage_cmds = list(commands.get(stage, []))
            stage_failed = False
            fail_rc = 1

            if stage == "eval":
                # Evaluate the newest candidate first, falling back to the SFT adapter if it regresses.
                chosen_adapter: Path | None = None
                chosen_report: Path | None = None
                last_rc = 2
                for idx, cmd in enumerate(stage_cmds):
                    adapter_idx = cmd.index("--adapter") + 1
                    out_idx = cmd.index("--out") + 1
                    adapter = Path(cmd[adapter_idx])
                    report_path = Path(cmd[out_idx])
                    log_path = p["logs_dir"] / (f"eval_{idx}.log" if len(stage_cmds) > 1 else "eval.log")
                    stage_doc["log"] = str(log_path)

                    def _on_start(proc: subprocess.Popen[str], _cmd=cmd, _log=log_path) -> None:
                        stage_doc["command"] = list(_cmd)
                        stage_doc["pid"] = proc.pid
                        stage_doc["log"] = str(_log)
                        status["active_command"] = list(_cmd)
                        status["active_pid"] = proc.pid
                        _write_status(p["status"], status)

                    def _on_poll(proc: subprocess.Popen[str]) -> None:
                        stage_doc["pid"] = proc.pid
                        _write_status(p["status"], status)

                    rc = _run_logged_command(cmd, log_path=log_path, on_start=_on_start, on_poll=_on_poll)
                    last_rc = rc
                    ver = None
                    if report_path.is_file():
                        try:
                            ver = str(json.loads(report_path.read_text(encoding="utf-8-sig")).get("verdict") or "")
                        except (OSError, ValueError):
                            ver = None
                    if rc == 0 and ver in ("BLESSED", "BASELINE"):
                        chosen_adapter = adapter
                        chosen_report = report_path
                        break
                    print(f"[run03] Stage eval candidate {adapter} returned rc={rc} verdict={ver}", flush=True)
                if chosen_adapter is None or chosen_report is None:
                    stage_failed = True
                    fail_rc = last_rc if last_rc != 0 else 1
                else:
                    status["eval_report_path"] = str(chosen_report)
                    status["export_adapter"] = str(chosen_adapter)
                    status["artifacts"]["eval_report_path"] = str(chosen_report)
                    status["artifacts"]["export_adapter"] = str(chosen_adapter)
            elif stage == "export":
                cmd = list(stage_cmds[0])
                adapter = status.get("export_adapter") or status.get("artifacts", {}).get("export_adapter")
                report = status.get("eval_report_path") or status.get("artifacts", {}).get("eval_report_path")
                if not report:
                    report = cmd[cmd.index("--eval-report") + 1]
                if adapter:
                    cmd[cmd.index("--adapter") + 1] = str(adapter)
                if report:
                    cmd[cmd.index("--eval-report") + 1] = str(report)
                stage1_verdict = _read_eval_report_verdict(report)
                norm_verdict = str(stage1_verdict or "").strip().upper()
                baseline_exists = p["baseline"].is_file()
                status["stage1_verdict"] = stage1_verdict
                if norm_verdict not in ("BLESSED", "BASELINE") or (
                    baseline_exists and norm_verdict != "BLESSED"
                ):
                    reason = (
                        f"[run03] Stage export blocked (fail-closed): Stage 1 verdict is {stage1_verdict!r} "
                        f"(baseline_exists={baseline_exists}, eval_report={report})."
                    )
                    print(reason, file=sys.stderr, flush=True)
                    stage_doc["error"] = reason
                    stage_failed = True
                    fail_rc = 2
                else:
                    strict_gate = export_requires_blessed(stage1_verdict, baseline_exists=baseline_exists)
                    cmd = [token for token in cmd if token not in ("--require-blessed", "--no-require-blessed")]
                    if strict_gate:
                        cmd.append("--require-blessed")
                    else:
                        print(
                            f"[run03] Stage 1 verdict is {stage1_verdict!r} with no prior baseline; "
                            "exporting fresh baseline bootstrap (Stage 2 eval still enforced).",
                            flush=True,
                        )
                    log_path = p["logs_dir"] / "export.log"
                    stage_doc["log"] = str(log_path)

                    def _on_start_exp(proc: subprocess.Popen[str]) -> None:
                        stage_doc["command"] = cmd
                        stage_doc["pid"] = proc.pid
                        status["active_command"] = cmd
                        status["active_pid"] = proc.pid
                        _write_status(p["status"], status)

                    def _on_poll_exp(proc: subprocess.Popen[str]) -> None:
                        stage_doc["pid"] = proc.pid
                        _write_status(p["status"], status)

                    rc = _run_logged_command(cmd, log_path=log_path, on_start=_on_start_exp, on_poll=_on_poll_exp)
                    if rc != 0:
                        stage_failed = True
                        fail_rc = rc
                    else:
                        status["gguf_path"] = str(p["gguf"])
                        status["artifacts"]["gguf_path"] = str(p["gguf"])
            else:
                for idx, cmd in enumerate(stage_cmds):
                    log_name = f"{stage}.log" if len(stage_cmds) == 1 else f"{stage}_{idx}.log"
                    log_path = p["logs_dir"] / log_name
                    stage_doc["log"] = str(log_path)

                    def _on_start_gen(proc: subprocess.Popen[str], _cmd=cmd, _log=log_path) -> None:
                        stage_doc["command"] = list(_cmd)
                        stage_doc["pid"] = proc.pid
                        stage_doc["log"] = str(_log)
                        status["active_command"] = list(_cmd)
                        status["active_pid"] = proc.pid
                        _write_status(p["status"], status)

                    def _on_poll_gen(proc: subprocess.Popen[str]) -> None:
                        stage_doc["pid"] = proc.pid
                        _write_status(p["status"], status)

                    rc = _run_logged_command(cmd, log_path=log_path, on_start=_on_start_gen, on_poll=_on_poll_gen)
                    if rc != 0:
                        stage_failed = True
                        fail_rc = rc
                        break

            status["active_command"] = None
            status["active_pid"] = None
            stage_doc["pid"] = None
            stage_doc["returncode"] = fail_rc if stage_failed else 0
            stage_doc["finished_at"] = _utc_now_iso()
            if stage_failed:
                stage_doc["status"] = "failed"
                status["status"] = "failed"
                status["finished_at"] = _utc_now_iso()
                _write_status(p["status"], status)
                print(f"[run03] Stage {stage}: FAILED (rc={fail_rc})", file=sys.stderr, flush=True)
                return int(fail_rc if fail_rc > 0 else 1)
            stage_doc["status"] = "completed"
            _write_status(p["status"], status)
            print(f"[run03] Stage {stage}: completed", flush=True)

        status["status"] = "completed"
        status["finished_at"] = _utc_now_iso()
        _write_status(p["status"], status)
        summary = {
            "status": "completed",
            "work_dir": str(work_dir.resolve()),
            "status_file": str(p["status"].resolve()),
            "stages": {k: v.get("status") for k, v in status["stages"].items()},
            "load_in_4bit": load4,
            "gpu_profile": profile_cli_name(profile),
            "gguf_path": str(p["gguf"]),
            "eval_report_path": status.get("eval_report_path"),
        }
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        _stop_process(monitor_proc)
        if monitor_fh is not None:
            try:
                monitor_fh.close()
            except OSError:
                pass


def build_dry_run_plan(args: argparse.Namespace) -> dict[str, Any]:
    work_dir: Path = Path(args.work_dir)
    baseline_override = Path(args.baseline) if getattr(args, "baseline", None) is not None else None
    profile = detect_gpu_profile(args.gpu_profile)
    load4 = resolve_load_in_4bit(args.load_in_4bit, profile)
    selected_stages = list(STAGES) if args.stage == "all" else [args.stage]
    p = work_paths(work_dir, baseline_override)
    stage1_verdict_preview = _read_eval_report_verdict(p["eval_dir"] / "eval_report.json")
    baseline_exists = p["baseline"].is_file()
    all_commands = build_commands(
        work_dir=work_dir,
        profile=profile,
        model=args.model,
        custom_qa_dir=args.custom_qa_dir,
        push_hf=args.push_hf,
        push_dataset_hf=args.push_dataset_hf,
        resume=args.resume,
        collect_limit=args.collect_limit,
        replay_limit=args.replay_limit,
        synthetic_limit=args.synthetic_limit,
        qa_limit=args.qa_limit,
        epochs=args.epochs,
        max_prompts=args.max_prompts,
        rest_em_round=1,
        sft_max_steps=args.max_steps,
        seed=args.seed,
        load_in_4bit_spec=args.load_in_4bit,
        baseline_path=baseline_override,
        stage1_verdict=stage1_verdict_preview,
        baseline_exists=baseline_exists,
        effective_batch_size=args.effective_batch_size,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_max_samples=args.eval_max_samples,
        save_total_limit=args.save_total_limit,
        max_eval_checkpoints=args.max_eval_checkpoints,
    )
    plan: dict[str, Any] = {
        "dry_run": "ok",
        "stage": args.stage,
        "selected_stages": selected_stages,
        "stage_order": list(STAGES),
        "work_dir": str(work_dir.resolve()),
        "status_path": str(p["status"].resolve()),
        "baseline_path": str(p["baseline"]),
        "baseline_exists": baseline_exists,
        "baseline_argument": str(args.baseline) if getattr(args, "baseline", None) is not None else None,
        "stage1_verdict_preview": stage1_verdict_preview,
        "export_requires_blessed": export_requires_blessed(
            stage1_verdict_preview, baseline_exists=baseline_exists
        ),
        "pretokenized_dir": str(p["pretok_dir"] / f"max{profile.sft_max_seq_length}"),
        "awaiting_artifacts": {
            "dataset_dir": str(p["dataset_dir"]),
            "pretokenized_dir": str(p["pretok_dir"]),
            "pretokenized_seq_dir": str(p["pretok_dir"] / f"max{profile.sft_max_seq_length}"),
            "sft_dir": str(p["sft_dir"]),
            "rest_em_dir": str(p["rest_em_dir"]),
            "eval_dir": str(p["eval_dir"]),
            "export_dir": str(p["export_dir"]),
            "gguf": str(p["gguf"]),
            "telemetry": str(p["sft_dir"] / "telemetry.jsonl"),
        },
        "model": args.model,
        "gpu_profile": profile_cli_name(profile),
        "hardware_profile": profile.to_dict(),
        "load_in_4bit": load4,
        "mix": RUN03_MIX,
        "max_chat_replay_share": RUN03_MAX_CHAT_REPLAY_SHARE,
        "sft_lr": RUN03_LR,
        "effective_batch_size": int(args.effective_batch_size),
        "sft_epochs": float(args.epochs),
        "save_steps": int(args.save_steps),
        "eval_steps": int(args.eval_steps),
        "eval_max_samples": int(args.eval_max_samples),
        "save_total_limit": int(args.save_total_limit),
        "max_eval_checkpoints": int(args.max_eval_checkpoints),
        "sft_defaults": {
            "effective_batch_size": int(args.effective_batch_size),
            "epochs": float(args.epochs),
            "lr": RUN03_LR,
            "save_steps": int(args.save_steps),
            "eval_steps": int(args.eval_steps),
            "eval_max_samples": int(args.eval_max_samples),
            "save_total_limit": int(args.save_total_limit),
            "max_eval_checkpoints": int(args.max_eval_checkpoints),
            "resume_from_checkpoint": "auto",
            "load_in_4bit": args.load_in_4bit,
            "aot_schedule": aot_schedule_setting(profile),
        },
        "aot_schedule": aot_schedule_setting(profile),
        "export_quant": RUN03_EXPORT_QUANT,
        "gguf_filename": RUN03_GGUF_FILENAME,
        "resume": bool(args.resume),
        "custom_qa_files": [str(path) for path in discover_custom_qa(args.custom_qa_dir)],
        "commands": {stage: all_commands[stage] for stage in selected_stages},
        "bootstrap": None,
        "monitor": None,
    }
    if args.bootstrap or args.install_deps:
        plan["bootstrap"] = run_bootstrap(install_deps=args.install_deps, dry_run=True)
    if args.monitor:
        plan["monitor"] = monitor_endpoints(args.monitor_host, args.monitor_port)
    return plan


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="One-click, resumable SpaceLang Run 03 training & GGUF deployment orchestrator"
    )
    parser.add_argument("--stage", choices=("all",) + STAGES, default="all")
    parser.add_argument("--work-dir", type=Path, default=Path("runs/run03"))
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional existing blessed_baseline.json from a prior run (default: <work_dir>/blessed_baseline.json)",
    )
    parser.add_argument(
        "--custom-qa-dir",
        type=Path,
        default=None,
        help="Directory of drop-in custom_qa/*.jsonl files (auto-globbed into --qa-inputs)",
    )
    parser.add_argument("--gpu-profile", default="auto", choices=GPU_PROFILE_CHOICES)
    parser.add_argument("--load-in-4bit", default="auto", choices=("auto", "true", "false"))
    parser.add_argument("--resume", action="store_true", help="Skip stages whose artifacts/status already completed")
    parser.add_argument("--dry-run", action="store_true", help="Print the full stage orchestration plan and exit")
    parser.add_argument("--push-hf", default=None, help="HF model repo for export_gguf.py --push-hf")
    parser.add_argument("--push-dataset-hf", default=None, help="Optional HF dataset repo for build_dataset.py --push-hf")
    parser.add_argument("--bootstrap", action="store_true", help="Check Python/CUDA and build native extensions")
    parser.add_argument("--install-deps", action="store_true", help="pip install -r training/requirements.txt during bootstrap")
    parser.add_argument("--monitor", action="store_true", help="Spawn training/monitor_server.py alongside the run")
    parser.add_argument("--monitor-host", default=DEFAULT_MONITOR_HOST)
    parser.add_argument("--monitor-port", type=int, default=DEFAULT_MONITOR_PORT)
    parser.add_argument("--model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=float, default=RUN03_EPOCHS)
    parser.add_argument("--effective-batch-size", type=int, default=RUN03_EFFECTIVE_BATCH_SIZE)
    parser.add_argument("--save-steps", type=int, default=RUN03_SAVE_STEPS)
    parser.add_argument("--eval-steps", type=int, default=RUN03_EVAL_STEPS)
    parser.add_argument("--eval-max-samples", type=int, default=RUN03_EVAL_MAX_SAMPLES)
    parser.add_argument("--save-total-limit", type=int, default=RUN03_SAVE_TOTAL_LIMIT)
    parser.add_argument("--max-eval-checkpoints", type=int, default=RUN03_MAX_EVAL_CHECKPOINTS)
    parser.add_argument("--collect-limit", type=int, default=10000)
    parser.add_argument("--replay-limit", type=int, default=10000)
    parser.add_argument("--synthetic-limit", type=int, default=50000)
    parser.add_argument("--qa-limit", type=int, default=0)
    parser.add_argument("--max-prompts", type=int, default=2000, help="ReST^EM prompt cap")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional SFT hard step cap (smoke runs)")
    parser.add_argument("--seed", type=int, default=2026)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    # Subprocesses run from REPO_ROOT; resolve user paths up front so relative paths are stable.
    args.work_dir = Path(args.work_dir).expanduser().resolve()
    if args.baseline is not None:
        args.baseline = Path(args.baseline).expanduser().resolve()
    if args.custom_qa_dir is not None:
        args.custom_qa_dir = Path(args.custom_qa_dir).expanduser().resolve()
    else:
        default_custom_qa = Path(args.work_dir) / "data_cache" / "custom_qa"
        if default_custom_qa.is_dir():
            args.custom_qa_dir = default_custom_qa
    if args.dry_run:
        plan = build_dry_run_plan(args)
        print(json.dumps(plan, indent=2))
        return 0
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
