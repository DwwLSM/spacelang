"""Shared configuration, hardware profiling, Qwen3.5 formatting, and deduplication utilities.

Kept free of top-level ML imports (`torch`, `unsloth`, `transformers`) so CPU scripts
(`verifier.py`, `gen_synthetic.py`, `collect_python.py`, `build_dataset.py`,
`eval_gate.py --backend openai|mock`) work in a plain SpaceLang checkout.
"""

from __future__ import annotations

import ast
from collections import defaultdict
import ctypes
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Iterable, Iterator, Mapping, MutableMapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_DIR = Path(__file__).resolve().parent
GOLDEN_EVAL_PATH = TRAINING_DIR / "eval_golden.jsonl"

DEFAULT_BASE_MODEL = "unsloth/Qwen3.5-4B"
DEFAULT_HF_OWNER = "dawenwenL"
DEFAULT_HF_GGUF_REPO = f"{DEFAULT_HF_OWNER}/spacelang-qwen3.5-4b-gguf"
DEFAULT_HF_DATASET_REPO = f"{DEFAULT_HF_OWNER}/spacelang-qwen3.5-4b-dataset"
DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/spacelang-training")
DEFAULT_OPT_SP_CTX_SIZE = 8192

# Standard language-backbone linear layers on Qwen3.5 (text only; vision/mmproj excluded).
QWEN35_BASE_LANGUAGE_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
# Text-side Gated DeltaNet projection leaf names if exposed as nn.Linear on language layers.
QWEN35_DELTANET_CANDIDATE_MODULES: tuple[str, ...] = (
    "in_proj_qkvz",
    "in_proj_ba",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)
_EXCLUDED_MODULE_FRAGMENTS: tuple[str, ...] = (
    "vision",
    "visual",
    "merger",
    "mmproj",
    "patch_embed",
    "embed_tokens",
    "lm_head",
)

THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)
_FENCE_BLOCK_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.DOTALL)
_SPASM_ANNOTATION_RE = re.compile(r"\s*;[^\n]*$")
_WS_RE = re.compile(r"\s+")


def ensure_repo_on_path() -> None:
    """Ensure the repository root is importable when running `python training/<script>.py`."""
    root_str = str(REPO_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


@dataclass(frozen=True)
class GPUProfile:
    """Hardware-scaled training defaults (L4 24 GB primary, A100 40/80 GB auto-scaled)."""

    name: str
    gpu_name: str
    vram_gb: float
    bf16: bool
    load_in_4bit: bool
    lora_r: int
    lora_alpha: int
    sft_max_seq_length: int
    sft_batch_size: int
    sft_grad_accum: int
    rest_em_batch_size: int
    rest_em_k: int
    grpo_num_generations: int
    grpo_max_prompt_length: int
    grpo_max_completion_length: int
    grpo_batch_size: int
    grpo_grad_accum: int
    eval_batch_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_load_in_4bit(spec: str | bool | None, profile: GPUProfile) -> bool:
    """Resolve `--load-in-4bit` (`auto|true|false`) against the active GPU profile."""
    if isinstance(spec, bool):
        return spec
    norm = (spec or "auto").strip().lower()
    if norm in ("", "auto"):
        return bool(profile.load_in_4bit)
    if norm in ("true", "1", "yes", "on"):
        return True
    if norm in ("false", "0", "no", "off"):
        return False
    raise ValueError(f"unsupported load_in_4bit value: {spec!r} (expected auto|true|false)")


def detect_gpu_profile(
    force_profile: str | None = None,
    *,
    vram_gb_override: float | None = None,
    gpu_name_override: str | None = None,
    bf16_override: bool | None = None,
) -> GPUProfile:
    """Auto-detect CUDA VRAM and return safe BF16 LoRA settings for L4 / A100 / G4 / CPU.

    Matches high-VRAM accelerators strictly by VRAM capacity (`>= 90 GB` for G4 96 GB,
    `>= 70 GB` for 80 GB class, `>= 34 GB` for 40 GB class) rather than device-name strings.
    """
    req = (force_profile or "auto").strip().lower()
    gpu_name = gpu_name_override or "cpu"
    vram_gb = float(vram_gb_override) if vram_gb_override is not None else 0.0
    bf16_ok = bool(bf16_override) if bf16_override is not None else (vram_gb >= 16.0)

    if req == "auto" and vram_gb_override is None:
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                gpu_name = str(props.name)
                vram_gb = round(props.total_memory / (1024**3), 2)
                bf16_ok = bool(torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001
            gpu_name = "cpu"
            vram_gb = 0.0
            bf16_ok = False

    if req in ("g4", "g4-96", "g4-96gb", "high-vram") or (req == "auto" and vram_gb >= 90.0):
        return GPUProfile(
            name="g4-96gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "G4-96GB",
            vram_gb=vram_gb or 96.0,
            bf16=True,
            load_in_4bit=False,
            lora_r=64,
            lora_alpha=128,
            sft_max_seq_length=DEFAULT_OPT_SP_CTX_SIZE,
            sft_batch_size=8,
            sft_grad_accum=2,
            rest_em_batch_size=8,
            rest_em_k=8,
            grpo_num_generations=8,
            grpo_max_prompt_length=2048,
            grpo_max_completion_length=2048,
            grpo_batch_size=4,
            grpo_grad_accum=4,
            eval_batch_size=16,
        )

    if req in ("a100-80", "a100-80gb", "80gb") or (req == "auto" and vram_gb >= 70.0):
        return GPUProfile(
            name="a100-80gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "A100-80GB",
            vram_gb=vram_gb or 80.0,
            bf16=True,
            load_in_4bit=False,
            lora_r=64,
            lora_alpha=128,
            sft_max_seq_length=DEFAULT_OPT_SP_CTX_SIZE,
            sft_batch_size=8,
            sft_grad_accum=2,
            rest_em_batch_size=8,
            rest_em_k=8,
            grpo_num_generations=8,
            grpo_max_prompt_length=2048,
            grpo_max_completion_length=2048,
            grpo_batch_size=4,
            grpo_grad_accum=4,
            eval_batch_size=16,
        )

    if req in ("a100", "a100-40", "a100-40gb") or (req == "auto" and vram_gb >= 34.0):
        return GPUProfile(
            name="a100-40gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "A100-40GB",
            vram_gb=vram_gb or 40.0,
            bf16=True,
            load_in_4bit=False,
            lora_r=32,
            lora_alpha=64,
            sft_max_seq_length=DEFAULT_OPT_SP_CTX_SIZE,
            sft_batch_size=4,
            sft_grad_accum=4,
            rest_em_batch_size=4,
            rest_em_k=8,
            grpo_num_generations=8,
            grpo_max_prompt_length=2048,
            grpo_max_completion_length=1536,
            grpo_batch_size=2,
            grpo_grad_accum=8,
            eval_batch_size=8,
        )

    # Turing T4 (14-18 GB) lacks native BF16: use FP16 + 4-bit QLoRA. Must precede the
    # L4 >= 16 GB branch so a 16 GB T4 is not misclassified as a 24 GB L4.
    if req in ("t4", "t4-16gb") or (req == "auto" and 14.0 <= vram_gb <= 18.0):
        return GPUProfile(
            name="t4-16gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "Tesla T4",
            vram_gb=vram_gb or 16.0,
            bf16=False,
            load_in_4bit=True,
            lora_r=32,
            lora_alpha=64,
            sft_max_seq_length=4096,
            sft_batch_size=1,
            sft_grad_accum=16,
            rest_em_batch_size=2,
            rest_em_k=4,
            grpo_num_generations=4,
            grpo_max_prompt_length=1024,
            grpo_max_completion_length=1024,
            grpo_batch_size=1,
            grpo_grad_accum=16,
            eval_batch_size=2,
        )

    # RTX 4060 8 GB (Ada sm_89: native BF16, 4-bit QLoRA, short 1536-token window).
    if (
        req in ("rtx4060", "rtx4060-8gb", "rtx-4060", "rtx-4060-8gb", "8gb")
        or (req == "auto" and 7.0 <= vram_gb <= 11.0)
    ):
        rtx_bf16 = bool(bf16_override) if bf16_override is not None else (bf16_ok if req == "auto" else True)
        return GPUProfile(
            name="rtx4060-8gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "NVIDIA GeForce RTX 4060",
            vram_gb=vram_gb or 8.0,
            bf16=rtx_bf16,
            load_in_4bit=True,
            lora_r=16,
            lora_alpha=32,
            sft_max_seq_length=1536,
            sft_batch_size=1,
            sft_grad_accum=16,
            rest_em_batch_size=1,
            rest_em_k=4,
            grpo_num_generations=2,
            grpo_max_prompt_length=1024,
            grpo_max_completion_length=512,
            grpo_batch_size=1,
            grpo_grad_accum=8,
            eval_batch_size=1,
        )

    if req in ("l4", "l4-24", "l4-24gb") or (req == "auto" and vram_gb >= 16.0):
        return GPUProfile(
            name="l4-24gb",
            gpu_name=gpu_name if gpu_name != "cpu" else "L4-24GB",
            vram_gb=vram_gb or 24.0,
            bf16=bf16_ok if req == "auto" else True,
            load_in_4bit=False,
            lora_r=32,
            lora_alpha=64,
            sft_max_seq_length=4096,
            sft_batch_size=2,
            sft_grad_accum=8,
            rest_em_batch_size=2,
            rest_em_k=8,
            grpo_num_generations=4,
            grpo_max_prompt_length=1536,
            grpo_max_completion_length=1024,
            grpo_batch_size=1,
            grpo_grad_accum=8,
            eval_batch_size=4,
        )

    return GPUProfile(
        name="cpu-or-small",
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        bf16=bf16_ok,
        load_in_4bit=False,
        lora_r=16,
        lora_alpha=32,
        sft_max_seq_length=2048,
        sft_batch_size=1,
        sft_grad_accum=4,
        rest_em_batch_size=1,
        rest_em_k=4,
        grpo_num_generations=2,
        grpo_max_prompt_length=1024,
        grpo_max_completion_length=512,
        grpo_batch_size=1,
        grpo_grad_accum=4,
        eval_batch_size=1,
    )


def parse_proc_meminfo(text: str) -> dict[str, float]:
    """Parse Linux `/proc/meminfo` text into `{ram_total_gb, ram_avail_gb, ram_used_gb}`."""
    kb: dict[str, int] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            kb[key.strip()] = int(parts[0])
        except ValueError:
            continue
    total_kb = kb.get("MemTotal", 0)
    avail_kb = kb.get("MemAvailable", kb.get("MemFree", 0) + kb.get("Buffers", 0) + kb.get("Cached", 0))
    total_gb = round(total_kb / (1024**2), 3)
    avail_gb = round(min(avail_kb, total_kb) / (1024**2), 3) if total_kb > 0 else round(avail_kb / (1024**2), 3)
    used_gb = round(max(0.0, total_gb - avail_gb), 3)
    return {
        "ram_total_gb": total_gb,
        "ram_avail_gb": avail_gb,
        "ram_used_gb": used_gb,
    }


def read_host_memory_gb() -> dict[str, float]:
    """Return host RAM stats in GB using zero third-party dependencies."""
    proc_meminfo = Path("/proc/meminfo")
    if proc_meminfo.is_file():
        try:
            return parse_proc_meminfo(proc_meminfo.read_text(encoding="utf-8"))
        except OSError:
            pass

    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            st = _MemoryStatusEx()
            st.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                total_gb = round(st.ullTotalPhys / (1024**3), 3)
                avail_gb = round(st.ullAvailPhys / (1024**3), 3)
                return {
                    "ram_total_gb": total_gb,
                    "ram_avail_gb": avail_gb,
                    "ram_used_gb": round(max(0.0, total_gb - avail_gb), 3),
                }
        except Exception:  # noqa: BLE001
            pass

    # POSIX sysconf fallback (e.g. macOS).
    try:
        if hasattr(os, "sysconf"):
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            total_gb = round((page_size * phys_pages) / (1024**3), 3)
            avail_gb = total_gb
            if "SC_AVPHYS_PAGES" in os.sysconf_names:
                avail_pages = int(os.sysconf("SC_AVPHYS_PAGES"))
                avail_gb = round((page_size * avail_pages) / (1024**3), 3)
            return {
                "ram_total_gb": total_gb,
                "ram_avail_gb": avail_gb,
                "ram_used_gb": round(max(0.0, total_gb - avail_gb), 3),
            }
    except Exception:  # noqa: BLE001
        pass

    return {"ram_total_gb": 0.0, "ram_avail_gb": 0.0, "ram_used_gb": 0.0}


@dataclass(frozen=True)
class SystemResources:
    cpu_count: int
    ram_total_gb: float
    ram_avail_gb: float
    dataloader_num_workers: int
    dataloader_pin_memory: bool
    dataloader_prefetch_factor: int | None
    dataset_num_proc: int
    fast_stage_dir: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_system_resources(
    *,
    has_cuda: bool = False,
    cpu_count_override: int | None = None,
    ram_total_gb_override: float | None = None,
    ram_avail_gb_override: float | None = None,
) -> SystemResources:
    """Derive safe DataLoader, preprocessing, and local staging settings from host CPU/RAM."""
    cpu_count = max(1, int(cpu_count_override if cpu_count_override is not None else (os.cpu_count() or 2)))
    mem = read_host_memory_gb()
    ram_total = float(ram_total_gb_override) if ram_total_gb_override is not None else mem["ram_total_gb"]
    ram_avail = float(ram_avail_gb_override) if ram_avail_gb_override is not None else mem["ram_avail_gb"]

    # Conservative cap so forked DataLoader workers never blow up Colab host RAM.
    if os.name == "nt":
        dl_workers = 0
    elif ram_avail >= 24.0 and cpu_count >= 4:
        dl_workers = min(4, cpu_count - 1)
    elif ram_avail >= 10.0 and cpu_count >= 2:
        dl_workers = min(2, cpu_count - 1)
    else:
        dl_workers = 0

    prefetch = 2 if dl_workers > 0 else None
    pin_mem = bool(has_cuda and ram_avail >= 8.0)

    if ram_avail >= 16.0:
        ds_proc = min(8, max(1, cpu_count - 1))
    elif ram_avail >= 8.0:
        ds_proc = min(4, max(1, cpu_count - 1))
    else:
        ds_proc = min(2, cpu_count)

    stage_dir = tempfile.gettempdir()
    shm = Path("/dev/shm")
    if os.name != "nt" and shm.is_dir() and os.access(shm, os.W_OK):
        try:
            free_gb = shutil.disk_usage(shm).free / (1024**3)
            if free_gb >= 4.0 and ram_avail >= 12.0:
                stage_dir = str(shm)
        except OSError:
            pass

    return SystemResources(
        cpu_count=cpu_count,
        ram_total_gb=round(ram_total, 2),
        ram_avail_gb=round(ram_avail, 2),
        dataloader_num_workers=dl_workers,
        dataloader_pin_memory=pin_mem,
        dataloader_prefetch_factor=prefetch,
        dataset_num_proc=ds_proc,
        fast_stage_dir=stage_dir,
    )


# ------------------------------------------------------------------ Optional CUDA Kernel Bootstrap & Env Hygiene

KERNEL_PIP_PACKAGES: tuple[tuple[str, str], ...] = (
    ("causal_conv1d", "causal-conv1d"),
    ("fla", "flash-linear-attention"),
)


def detect_optional_kernels() -> dict[str, bool]:
    """Non-blocking spec check for optional CUDA kernels (zero imports, zero source builds)."""
    return {
        name: (importlib.util.find_spec(name) is not None)
        for name in ("causal_conv1d", "fla", "flash_attn", "xformers")
    }


def is_ampere_or_newer_compute_capability(
    compute_capability: tuple[int, int] | None = None,
    *,
    major: int | None = None,
) -> bool:
    """True for Ampere/Hopper/Blackwell (SM >= 8.0); False for Turing (T4, SM 7.5) and CPU."""
    if compute_capability is not None:
        return int(compute_capability[0]) >= 8
    if major is not None:
        return int(major) >= 8
    return False


def _runtime_gpu_compute_capability() -> tuple[int, int] | None:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            cc = torch.cuda.get_device_capability(0)
            return (int(cc[0]), int(cc[1]))
    except Exception:  # noqa: BLE001
        pass
    return None


def install_prebuilt_linear_attention_kernels(
    *,
    dry_run: bool = False,
    compute_capability: tuple[int, int] | None = None,
    platform_system: str | None = None,
    runner: Callable[[Sequence[str]], Any] | None = None,
    availability: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Best-effort install of prebuilt `causal-conv1d` + `fla` wheels on Ampere+ CUDA.

    Prefers binary wheels (`--only-binary=:all:`) instead of slow source builds.
    Never fails setup: Turing/CPU or unavailable wheels fall back to pure PyTorch.
    """
    sys_platform = sys.platform if platform_system is None else platform_system.lower()
    avail = dict(detect_optional_kernels() if availability is None else availability)
    summary: dict[str, Any] = {
        "eligible": False,
        "reason": None,
        "available_before": avail,
        "available_after": avail,
        "packages": [],
        "commands": [],
        "dry_run": bool(dry_run),
        "ok": True,
    }
    if not sys_platform.startswith("linux"):
        summary["reason"] = "non_linux_runtime"
        return summary
    cc = compute_capability if compute_capability is not None else _runtime_gpu_compute_capability()
    if cc is None:
        summary["reason"] = "cuda_unavailable"
        return summary
    summary["compute_capability"] = [int(cc[0]), int(cc[1])]
    if not is_ampere_or_newer_compute_capability(cc):
        summary["reason"] = "compute_capability_below_ampere"
        return summary
    summary["eligible"] = True
    run_fn = runner or (lambda cmd: subprocess.run(cmd, check=False, timeout=900))
    for module_name, pip_name in KERNEL_PIP_PACKAGES:
        if avail.get(module_name):
            summary["packages"].append({"module": module_name, "pip": pip_name, "status": "already_available"})
            continue
        cmd = [sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--prefer-binary", "-q", pip_name]
        summary["commands"].append(cmd)
        if dry_run:
            summary["packages"].append({"module": module_name, "pip": pip_name, "status": "planned", "command": cmd})
            continue
        try:
            result = run_fn(cmd)
            if isinstance(result, int):
                code = result
            else:
                code = int(getattr(result, "returncode", 1))
        except Exception as exc:  # noqa: BLE001
            summary["packages"].append(
                {"module": module_name, "pip": pip_name, "status": "failed", "returncode": 1, "error": str(exc)[:200]}
            )
            continue
        if code == 0:
            summary["packages"].append({"module": module_name, "pip": pip_name, "status": "installed", "returncode": 0})
        else:
            summary["packages"].append(
                {"module": module_name, "pip": pip_name, "status": "failed", "returncode": code}
            )
    summary["available_after"] = detect_optional_kernels() if availability is None else avail
    return summary


def configure_pytorch_cuda_alloc_conf(env: MutableMapping[str, str] | None = None) -> dict[str, Any]:
    """Default `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` before CUDA init.

    Any existing non-empty user override is respected and left untouched.
    """
    target = os.environ if env is None else env
    existing = target.get("PYTORCH_CUDA_ALLOC_CONF")
    if existing is None or not str(existing).strip():
        target["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        return {"action": "set_default", "setting": target["PYTORCH_CUDA_ALLOC_CONF"], "prior": existing}
    text = str(existing)
    if "expandable_segments" in text:
        return {"action": "already_configured", "setting": text, "prior": existing}
    return {"action": "preserved_override", "setting": text, "prior": existing}


def resolve_qwen35_language_target_modules(
    model: Any,
    *,
    include_deltanet: bool = True,
) -> list[str]:
    """Return language-backbone-only nn.Linear module leaf names for Qwen3.5 LoRA.

    Explicitly skips vision encoder / multimodal projector / embedding / lm_head layers
    so GGUF merge produces a clean text-model GGUF without vision-adapter conflicts.
    """
    try:
        import torch.nn as nn  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return list(QWEN35_BASE_LANGUAGE_MODULES)

    allowed = set(QWEN35_BASE_LANGUAGE_MODULES)
    if include_deltanet:
        allowed.update(QWEN35_DELTANET_CANDIDATE_MODULES)

    found: set[str] = set()
    vision_leaf_collisions: set[str] = set()
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        low = full_name.lower()
        leaf = full_name.rsplit(".", 1)[-1]
        is_excluded = any(frag in low for frag in _EXCLUDED_MODULE_FRAGMENTS)
        if is_excluded:
            if leaf in allowed:
                vision_leaf_collisions.add(leaf)
            continue
        if leaf in allowed:
            found.add(leaf)

    # If a leaf name appears in BOTH vision and language subtrees (e.g. generic `out_proj`),
    # exclude it from leaf-name matching so PEFT never attaches LoRA to vision layers!
    safe = sorted(found - vision_leaf_collisions)
    if not safe:
        return list(QWEN35_BASE_LANGUAGE_MODULES)
    return safe


def unwrap_text_tokenizer(tok_or_proc: Any) -> Any:
    """Unwrap a multimodal ProcessorMixin (e.g. Qwen3.5 VLM processor) to its text tokenizer."""
    inner = getattr(tok_or_proc, "tokenizer", None)
    return inner if inner is not None else tok_or_proc


def format_messages_qwen35(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
) -> str:
    """Apply the Qwen3.5 chat template with explicit `enable_thinking=False` parity."""
    tok = unwrap_text_tokenizer(tokenizer)
    msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
    try:
        return str(
            tok.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=enable_thinking,
            )
        )
    except TypeError:
        # Fallback for older tokenizers whose Jinja template does not accept enable_thinking kwarg.
        return str(
            tok.apply_chat_template(
                msg_list,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def has_think_leak(text: str) -> bool:
    """Return True if a non-thinking completion leaked `<think>` / `</think>` tags."""
    return bool(THINK_TAG_RE.search(text or ""))


def extract_code_block(text: str, *, prefer_langs: tuple[str, ...] = ("python", "py", "")) -> str:
    """Extract a fenced code block if present, otherwise return stripped raw text."""
    raw = (text or "").strip()
    matches = list(_FENCE_BLOCK_RE.finditer(raw))
    if not matches:
        return raw
    for m in matches:
        lang = (m.group(1) or "").strip().lower()
        if lang in prefer_langs:
            return m.group(2).strip()
    return matches[0].group(2).strip()


# ------------------------------------------------------------------ Canonical Hashing & Dedup


class _ASTCanonicalizer(ast.NodeTransformer):
    """Alpha-rename identifiers & strip docstrings so renamed duplicates hash identically."""

    def __init__(self) -> None:
        self._var_map: dict[str, str] = {}
        self._fn_map: dict[str, str] = {}
        self._preserve = frozenset(
            {
                "print",
                "input",
                "len",
                "int",
                "float",
                "str",
                "bool",
                "abs",
                "range",
                "type",
                "getattr",
                "setattr",
                "callable",
                "repr",
                "isinstance",
                "set",
                "list",
                "dict",
                "tuple",
                "sum",
                "min",
                "max",
                "sorted",
                "reversed",
                "enumerate",
                "zip",
                "map",
                "filter",
                "any",
                "all",
                "chr",
                "ord",
                "round",
                "pow",
                "divmod",
                "math",
                "random",
                "re",
                "std",
                "IntArray",
                "FloatArray",
                "ByteBuffer",
                "True",
                "False",
                "None",
            }
        )

    def _var(self, name: str) -> str:
        if name in self._preserve or name.startswith("__"):
            return name
        if name not in self._var_map:
            self._var_map[name] = f"v{len(self._var_map)}"
        return self._var_map[name]

    def _fn(self, name: str) -> str:
        if name in self._preserve or name.startswith("__"):
            return name
        if name not in self._fn_map:
            self._fn_map[name] = f"f{len(self._fn_map)}"
        return self._fn_map[name]

    @staticmethod
    def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
            and len(body) > 1
        ):
            return body[1:]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._fn(node.name)
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._var(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self._fn_map:
            node.id = self._fn_map[node.id]
        else:
            node.id = self._var(node.id)
        return node


def canonical_ast_hash(py_src: str) -> str:
    """Return a renaming-invariant SHA-256 hex digest of Python source AST."""
    try:
        tree = ast.parse(py_src)
        canon = _ASTCanonicalizer().visit(tree)
        ast.fix_missing_locations(canon)
        dumped = ast.dump(canon, include_attributes=False)
    except SyntaxError:
        dumped = _WS_RE.sub(" ", py_src.strip())
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:24]


_NATIVE_STRIP_SPASM_FN = None
_NATIVE_STRIP_SPASM_PROBED = False


def _get_native_strip_spasm():
    global _NATIVE_STRIP_SPASM_FN, _NATIVE_STRIP_SPASM_PROBED
    if not _NATIVE_STRIP_SPASM_PROBED:
        _NATIVE_STRIP_SPASM_PROBED = True
        try:
            from spacelang._spacelang_cpp import strip_spasm_annotations as fn
        except ImportError:
            fn = None
        _NATIVE_STRIP_SPASM_FN = fn
    if _NATIVE_STRIP_SPASM_FN is None:
        return None
    if os.environ.get("SPACELANG_DISABLE_NATIVE", "").strip().lower() in ("1", "true", "yes"):
        return None
    return _NATIVE_STRIP_SPASM_FN


def _strip_spasm_annotations_python(spasm_src: str) -> str:
    cleaned_lines: list[str] = []
    for raw in (spasm_src or "").splitlines():
        quote: str | None = None
        escaped = False
        cut_idx: int | None = None
        for idx, ch in enumerate(raw):
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            else:
                if ch in ('"', "'"):
                    quote = ch
                elif ch == ";":
                    cut_idx = idx
                    break
        segment = raw if cut_idx is None else raw[:cut_idx]
        trimmed = segment.rstrip()
        if trimmed:
            cleaned_lines.append(trimmed)
    return "\n".join(cleaned_lines)


def strip_spasm_annotations(spasm_src: str) -> str:
    """Strip trailing `; ...` comments/annotations from `.spasm` without breaking string literals.

    Scans each line respecting `"..."` and `'...'` string literals (including `\\` escapes),
    so semicolons inside `PUSH_STR` payloads (e.g. `PUSH_STR "a;b" ; line=1 spaces=...`)
    are preserved verbatim while disassembler annotations outside quotes are removed.
    Uses the C++20 `_spacelang_cpp.strip_spasm_annotations` fast path when built and
    `SPACELANG_DISABLE_NATIVE` is not set, falling back transparently to pure Python.
    """
    if isinstance(spasm_src, str):
        native_fn = _get_native_strip_spasm()
        if native_fn is not None:
            try:
                return native_fn(spasm_src)
            except Exception as exc:  # noqa: BLE001 - transparent fallback to reference impl
                if isinstance(exc, MemoryError):
                    raise
    return _strip_spasm_annotations_python(spasm_src)


def canonical_spasm_hash(spasm_src: str) -> str:
    """Return a comment/whitespace-normalized SHA-256 hex digest of `.spasm` assembly."""
    cleaned = strip_spasm_annotations(spasm_src)
    lines = [_WS_RE.sub(" ", raw.strip()) for raw in cleaned.splitlines() if raw.strip()]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:24]


_ASCII_LOWER_TABLE = bytes(b + 32 if 65 <= b <= 90 else b for b in range(256))
_UTF8_TOK_RE = re.compile(
    rb"[a-z_][a-z0-9_]*|[0-9]+|[\x80-\xFF][\x80-\xBF]*|[^\x09-\x0D\x20a-z0-9_\x80-\xFF]"
)


def _fnv1a_32(data: bytes) -> int:
    h = 0x811C9DC5
    for byte in data:
        h = ((h ^ byte) * 0x01000193) & 0xFFFFFFFF
    return h


def _combine_ngram(tok_hashes: Sequence[int], start: int, count: int) -> int:
    h = 0x811C9DC5
    for k in range(count):
        v = tok_hashes[start + k]
        h = (h ^ ((v + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2)) & 0xFFFFFFFF)) & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def _token_shingles(text: str, n: int = 5) -> set[int]:
    """Deterministic UTF-8 token 5-gram hashes (bit-for-bit identical to `_near_dedup.cpp`)."""
    raw = text.encode("utf-8").translate(_ASCII_LOWER_TABLE)
    tokens = _UTF8_TOK_RE.findall(raw)
    if not tokens:
        return set()
    tok_hashes = [_fnv1a_32(tok) for tok in tokens]
    ntok = len(tok_hashes)
    if ntok < n:
        return {_combine_ngram(tok_hashes, 0, ntok)}
    return {_combine_ngram(tok_hashes, i, n) for i in range(ntok - n + 1)}


class NearDedupIndex:
    """Fast 5-gram Jaccard near-duplicate index using banded MinHash signatures.

    Uses the standalone C++20 accelerator (`training/_near_dedup.cpp`) when a
    compiler is available, falling back seamlessly to a bit-for-bit equivalent
    pure-Python implementation. Scales to 100k-500k+ samples in O(N) time/memory.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.65,
        ngram: int = 5,
        num_hashes: int = 64,
        bands: int = 16,
        max_bucket_size: int = 512,
        backend: str = "auto",
    ) -> None:
        thr = float(threshold)
        if not math.isfinite(thr) or thr <= 0.0 or thr > 1.0:
            raise ValueError(f"NearDedupIndex threshold must be finite and in (0.0, 1.0]; got {threshold!r}")
        ng = int(ngram)
        nh = int(num_hashes)
        bd = int(bands)
        mbs = int(max_bucket_size)
        if ng <= 0:
            raise ValueError(f"NearDedupIndex ngram must be >= 1; got {ngram!r}")
        if nh <= 0 or bd <= 0 or (nh % bd) != 0:
            raise ValueError(
                f"NearDedupIndex requires positive num_hashes ({nh}) divisible by positive bands ({bd})"
            )
        if mbs < 0:
            raise ValueError(f"NearDedupIndex max_bucket_size must be >= 0; got {max_bucket_size!r}")

        self.threshold = thr
        self.ngram = ng
        self.num_hashes = nh
        self.bands = bd
        self.rows_per_band = self.num_hashes // self.bands
        self.max_bucket_size = mbs

        self._lock = threading.Lock()
        self._native_lib: Any = None
        self._handle: Any = None
        self.backend_name = "python"

        req = (backend or "auto").strip().lower()
        if req == "auto":
            req = os.environ.get("SPACELANG_DEDUP_BACKEND", "auto").strip().lower() or "auto"
        if req not in ("auto", "cpp", "python"):
            raise ValueError(f"unsupported NearDedupIndex backend: {req!r}")

        if req in ("auto", "cpp"):
            from training._near_dedup_loader import load_native_near_dedup

            lib = load_native_near_dedup()
            if lib is not None:
                handle = lib.nd_create(
                    self.threshold,
                    self.ngram,
                    self.num_hashes,
                    self.bands,
                    self.max_bucket_size,
                )
                if handle:
                    self._native_lib = lib
                    self._handle = handle
                    self.backend_name = "cpp"
            if req == "cpp" and self.backend_name != "cpp":
                raise RuntimeError("C++20 NearDedupIndex backend requested but unavailable.")

        # Python fallback state (allocated only when native backend is inactive).
        self._coeffs: list[tuple[int, int]] = []
        self._buckets: list[dict[int, list[int]]] = []
        self._shingles: list[set[int]] = []
        if self.backend_name == "python":
            self._coeffs = [
                (((i * 2654435761 + 1) | 1) & 0xFFFFFFFF, (i * 2246822519 + 3266489917) & 0xFFFFFFFF)
                for i in range(self.num_hashes)
            ]
            self._buckets = [defaultdict(list) for _ in range(self.bands)]

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                handle = getattr(self, "_handle", None)
                lib = getattr(self, "_native_lib", None)
                self._handle = None
        else:
            handle = getattr(self, "_handle", None)
            lib = getattr(self, "_native_lib", None)
            self._handle = None
        if handle is not None and lib is not None:
            try:
                lib.nd_destroy(handle)
            except Exception:  # noqa: BLE001
                pass

    def __del__(self) -> None:
        self.close()

    def _signature(self, shingles: set[int]) -> list[int]:
        if not shingles:
            return [0] * self.num_hashes
        sig: list[int] = []
        for a, b in self._coeffs:
            m = 0xFFFFFFFF
            for s in shingles:
                v = (a * s + b) & 0xFFFFFFFF
                if v < m:
                    m = v
            sig.append(m)
        return sig

    def _band_keys(self, sig: list[int]) -> list[int]:
        r = self.rows_per_band
        keys: list[int] = []
        for band_idx in range(self.bands):
            key = 0
            base = band_idx * r
            for k in range(r):
                key = _splitmix64(key ^ sig[base + k])
            keys.append(key)
        return keys

    def is_duplicate(self, text: str) -> bool:
        with self._lock:
            if self._handle is not None:
                raw = text.encode("utf-8")
                rc = int(self._native_lib.nd_is_duplicate(self._handle, raw, len(raw)))
                if rc < 0:
                    raise RuntimeError("native NearDedupIndex.is_duplicate failed")
                return rc == 1

            shingles = _token_shingles(text, self.ngram)
            if not shingles:
                return False
            sig = self._signature(shingles)
            candidates: set[int] = set()
            for band_idx, key in enumerate(self._band_keys(sig)):
                hits = self._buckets[band_idx].get(key)
                if hits:
                    candidates.update(hits)
            len_a = len(shingles)
            for doc_id in candidates:
                other = self._shingles[doc_id]
                len_b = len(other)
                min_len = len_a if len_a < len_b else len_b
                max_len = len_b if len_a < len_b else len_a
                if min_len < self.threshold * max_len - 1e-12:
                    continue
                inter = len(shingles & other)
                union = len_a + len_b - inter
                if union > 0 and (inter / union) >= self.threshold:
                    return True
            return False

    def add(self, text: str) -> bool:
        """Insert `text` if not a near-duplicate. Returns True if inserted, False if duplicate."""
        with self._lock:
            if self._handle is not None:
                raw = text.encode("utf-8")
                rc = int(self._native_lib.nd_add(self._handle, raw, len(raw)))
                if rc < 0:
                    raise RuntimeError("native NearDedupIndex.add failed")
                return rc == 1

            shingles = _token_shingles(text, self.ngram)
            if not shingles:
                return False
            sig = self._signature(shingles)
            candidates: set[int] = set()
            keys = self._band_keys(sig)
            for band_idx, key in enumerate(keys):
                hits = self._buckets[band_idx].get(key)
                if hits:
                    candidates.update(hits)
            len_a = len(shingles)
            for doc_id in candidates:
                other = self._shingles[doc_id]
                len_b = len(other)
                min_len = len_a if len_a < len_b else len_b
                max_len = len_b if len_a < len_b else len_a
                if min_len < self.threshold * max_len - 1e-12:
                    continue
                inter = len(shingles & other)
                union = len_a + len_b - inter
                if union > 0 and (inter / union) >= self.threshold:
                    return False
            doc_id = len(self._shingles)
            self._shingles.append(shingles)
            for band_idx, key in enumerate(keys):
                bucket = self._buckets[band_idx][key]
                if self.max_bucket_size == 0 or len(bucket) < self.max_bucket_size:
                    bucket.append(doc_id)
            return True

    def __len__(self) -> int:
        with self._lock:
            if self._handle is not None:
                return int(self._native_lib.nd_len(self._handle))
            return len(self._shingles)




# ------------------------------------------------------------------ Adaptive Runtime / Workspace Helpers


def _colab_module_available() -> bool:
    if "google.colab" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("google.colab") is not None
    except (ImportError, ValueError):
        return False


def detect_environment_kind(env: Mapping[str, str] | None = None) -> str:
    """Classify the runtime as `colab`, `kaggle`, `jupyterhub`, or `local`."""
    env_map = os.environ if env is None else env
    if env_map.get("COLAB_RELEASE_TAG") or _colab_module_available():
        return "colab"
    if env_map.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if env_map.get("JUPYTERHUB_SERVICE_PREFIX") or env_map.get("JUPYTERHUB_USER"):
        return "jupyterhub"
    return "local"


def _looks_like_spacelang_repo(path: Path) -> bool:
    try:
        return (path / "training" / "train_sft.py").is_file() and (path / "spacelang" / "ir.py").is_file()
    except OSError:
        return False


def find_existing_repo_root(cwd: Path | str | None = None) -> Path | None:
    """Walk cwd + parents (and cwd/`spacelang`) for an existing SpaceLang checkout."""
    start = Path(cwd) if cwd is not None else Path.cwd()
    try:
        start = start.expanduser().resolve()
    except OSError:
        start = start.expanduser()
    candidates = [start, *start.parents, start / "spacelang"]
    for candidate in candidates:
        if _looks_like_spacelang_repo(candidate):
            return candidate
    return None


def _work_root_beside_notebooks(repo_target: Path) -> Path:
    training_dir = repo_target / "training"
    if training_dir.is_dir():
        writable = os.access(training_dir, os.W_OK)
    else:
        parent = repo_target.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        writable = os.access(parent, os.W_OK)
    if writable:
        return repo_target / "training" / "runs"
    return Path.home() / "spacelang-training"


def detect_runtime_environment(
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Environment-adaptive repo root, clone target, and persistent workspace root.

    Works identically in Google Colab (Drive or no Drive), Kaggle, University
    JupyterHub/JupyterLab, headless Linux SSH servers, and local Windows/Linux PCs.
    `SPACELANG_WORK_ROOT` overrides the persistent workspace root.
    """
    env_map = os.environ if env is None else env
    base = Path(cwd) if cwd is not None else Path.cwd()
    try:
        base = base.expanduser().resolve()
    except OSError:
        base = base.expanduser()
    kind = detect_environment_kind(env_map)
    existing = find_existing_repo_root(base)

    if kind == "colab":
        clone_target = Path("/content/spacelang")
    elif kind == "kaggle":
        clone_target = Path("/kaggle/working/spacelang")
    else:
        clone_target = base / "spacelang"
    repo_root = existing if existing is not None else clone_target
    resolved_target = repo_root

    override = str(env_map.get("SPACELANG_WORK_ROOT") or "").strip()
    drive_mounted = False
    drive_root: Path | None = None
    source = "env_override"
    if override:
        work_root = Path(override).expanduser()
    elif kind == "colab":
        drive_env = str(env_map.get("SPACELANG_DRIVE_ROOT") or "").strip()
        drive_root = Path(drive_env).expanduser() if drive_env else Path("/content/drive/MyDrive")
        drive_mounted = drive_root.is_dir()
        if drive_mounted:
            work_root = drive_root / "spacelang-training"
            source = "colab_drive"
        else:
            work_root = _work_root_beside_notebooks(repo_root)
            source = "beside_notebooks"
    elif kind == "kaggle":
        work_root = Path("/kaggle/working/spacelang-training")
        source = "kaggle"
    else:
        work_root = _work_root_beside_notebooks(repo_root)
        source = "beside_notebooks" if work_root == (repo_root / "training" / "runs") else "home_fallback"

    return {
        "kind": kind,
        "runtime": kind,
        "environment": kind,
        "is_colab": kind == "colab",
        "is_kaggle": kind == "kaggle",
        "is_jupyterhub": kind == "jupyterhub",
        "is_local": kind == "local",
        "cwd": str(base),
        "repo_root": str(repo_root),
        "repo_dir": str(repo_root),
        "repo_path": str(repo_root),
        "existing_repo_root": str(existing) if existing is not None else None,
        "repo_exists": existing is not None,
        "is_existing_repo": existing is not None,
        "needs_clone": existing is None,
        "clone_needed": existing is None,
        "should_clone": existing is None,
        "clone_dir": str(resolved_target),
        "clone_target": str(resolved_target),
        "target_repo_dir": str(resolved_target),
        "work_root": str(work_root),
        "workspace_root": str(work_root),
        "work_root_source": source,
        "drive_mounted": drive_mounted,
        "colab_drive_root": str(drive_root) if (kind == "colab" and drive_mounted and drive_root is not None) else None,
    }


def training_run_paths(work_root: Path | str, run_name: str = "run03") -> dict[str, Path]:
    """Unified shared Run 03 layout used by both notebooks and `run03_deploy.py`.

    <work_root>/<run_name>/data_cache/{dataset,aot_pretokenized,custom_qa}
    <work_root>/<run_name>/{sft,rest_em,eval,export,logs,run_status.json,blessed_baseline.json}
    """
    run_dir = Path(work_root) / run_name
    data_cache = run_dir / "data_cache"
    dataset_dir = data_cache / "dataset"
    aot_dir = data_cache / "aot_pretokenized"
    return {
        "work_root": Path(work_root),
        "run_name": run_name,
        "run_dir": run_dir,
        "data_cache": data_cache,
        "data_cache_dir": data_cache,
        "dataset_dir": dataset_dir,
        "dataset": dataset_dir,
        "aot_root": aot_dir,
        "aot_pretokenized": aot_dir,
        "pretok_dir": aot_dir,
        "pretokenized_dir": aot_dir,
        "custom_qa_dir": data_cache / "custom_qa",
        "collected": data_cache / "collected_python.jsonl",
        "replay": data_cache / "replay_python.jsonl",
        "synthetic": data_cache / "synthetic_tasks.jsonl",
        "qa": data_cache / "spacelang_qa.jsonl",
        "train_file": dataset_dir / "train.jsonl",
        "val_file": dataset_dir / "val.jsonl",
        "manifest": dataset_dir / "dataset_manifest.json",
        "sft_dir": run_dir / "sft",
        "rest_em_dir": run_dir / "rest_em",
        "eval_dir": run_dir / "eval",
        "export_dir": run_dir / "export",
        "logs_dir": run_dir / "logs",
        "status": run_dir / "run_status.json",
        "status_path": run_dir / "run_status.json",
        "baseline": run_dir / "blessed_baseline.json",
        "baseline_path": run_dir / "blessed_baseline.json",
        "gguf": run_dir / "export" / "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
        "gguf_path": run_dir / "export" / "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf",
    }


def detect_monitor_access_info(
    host: str,
    port: int,
    env: Mapping[str, str] | None = None,
    *,
    user: str | None = None,
    server: str | None = None,
) -> dict[str, Any]:
    """Alias for `training.monitor_server.detect_monitor_access_info` (lazy import avoids cycles)."""
    from training.monitor_server import detect_monitor_access_info as _impl

    return _impl(host, port, env=dict(env) if env is not None else None, user=user, server=server)


# ------------------------------------------------------------------ Atomic JSON / JSONL I/O


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects line-by-line from a UTF-8 JSONL file."""
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            text = raw.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
            if isinstance(obj, dict):
                yield obj


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl_atomic(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Write JSONL atomically via a temporary sibling file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    count = 0
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return count


def append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> int:
    """Append JSONL records and flush immediately for Colab disconnect resilience."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
        fh.flush()
    return count


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def update_run_status(
    run_dir: Path | str,
    stage: str,
    status: str,
    *,
    hardware_profile: Mapping[str, Any] | None = None,
    load_in_4bit: bool | None = None,
    artifacts: Mapping[str, Any] | None = None,
    active_command: Sequence[str] | None = None,
    active_pid: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically update <run_dir>/run_status.json (same schema as run03_deploy.py).

    Used by notebooks so the monitor dashboard shows live stage badges identically
    whether a run is driven by `run03_deploy.py` or by `colab_train.ipynb`.
    """
    run_path = Path(run_dir)
    status_path = run_path / "run_status.json"
    doc: dict[str, Any] = {}
    if status_path.is_file():
        try:
            loaded = json.loads(status_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                doc = loaded
        except (OSError, ValueError):
            doc = {}
    now = datetime.now(timezone.utc).isoformat()
    doc.setdefault("schema_version", 1)
    doc["run_name"] = doc.get("run_name") or run_path.name
    doc["work_dir"] = str(run_path.resolve())
    doc.setdefault("started_at", now)
    doc["updated_at"] = now
    doc["current_stage"] = stage
    doc["stage"] = stage
    doc["status"] = status
    if status == "running":
        doc["finished_at"] = None
    elif status in ("completed", "failed"):
        doc["finished_at"] = now

    if hardware_profile is not None:
        hw = dict(hardware_profile)
        doc["hardware_profile"] = hw
        gp_name = hw.get("name")
        if gp_name:
            doc["gpu_profile"] = gp_name
    if load_in_4bit is not None:
        doc["load_in_4bit"] = bool(load_in_4bit)

    existing_artifacts = doc.get("artifacts") if isinstance(doc.get("artifacts"), dict) else {}
    if artifacts is not None:
        for key, value in artifacts.items():
            if value is not None:
                existing_artifacts[key] = str(value) if isinstance(value, Path) else value
    doc["artifacts"] = existing_artifacts
    for artifact_key in ("telemetry_path", "eval_report_path", "gguf_path"):
        if existing_artifacts.get(artifact_key) and not doc.get(artifact_key):
            doc[artifact_key] = existing_artifacts[artifact_key]

    doc["active_command"] = list(active_command) if active_command is not None else None
    doc["active_pid"] = active_pid

    stages = doc.get("stages") if isinstance(doc.get("stages"), dict) else {}
    prev = stages.get(stage) if isinstance(stages.get(stage), dict) else {}
    stage_doc = dict(prev)
    stage_doc["status"] = status
    stage_doc.setdefault("started_at", now)
    if status == "running":
        stage_doc["finished_at"] = None
    elif status in ("completed", "failed"):
        stage_doc["finished_at"] = now
    if active_command is not None:
        stage_doc["command"] = list(active_command)
    if active_pid is not None:
        stage_doc["pid"] = active_pid
    stages[stage] = stage_doc
    doc["stages"] = stages

    if extra:
        for key, value in extra.items():
            if key not in ("stages", "artifacts", "updated_at"):
                doc[key] = value
    write_json_atomic(status_path, doc)
    return doc

