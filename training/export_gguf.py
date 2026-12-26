"""Two-stage gated GGUF exporter, live `llama-server` verifier, and private HF uploader.

Release Pipeline (Never publishes an unverified or regressed model):
  1. Stage 1 BF16 Gate (`--require-blessed`, explicit strict mode): verifies `--eval-report`
     recorded `verdict == "BLESSED"` before merging or quantizing. Fresh runs without
     a prior baseline export without this flag and seed `blessed_baseline.json`.
  2. LoRA Merge & `Q4_K_M` GGUF Export: merges the language-backbone LoRA into the
     base `Qwen3.5-4B` weights and exports a quantized `.gguf` via Unsloth
     (`save_pretrained_gguf`) or an explicit `--llama-cpp-dir` toolchain.
  3. Live `llama-server` Smoke & Stage 2 Quantized Gate: starts `llama-server` using
     `spacelang.opt_sp.local_llm.LocalAIManager` (identical `--ctx-size 8192 --jinja`
     and `LLAMA_API_KEY` env var as `OPT_SP`), runs Studio + Chat non-thinking smoke
     checks, and re-runs `training/eval_gate.py --backend openai --stage gguf_q4_k_m`
     against the quantized GGUF.
  4. Release Promotion: only when Stage 2 ALSO passes `BLESSED`, copies the GGUF and
     reports to Google Drive, updates `blessed_baseline.json` (if requested), and
     uploads to the private Hugging Face repo (`dawenwenL/spacelang-qwen3.5-4b-gguf`).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from spacelang.opt_sp.llm_proxy import build_messages, chat_system_prompt  # noqa: E402
from spacelang.opt_sp.local_llm import (  # noqa: E402
    DEFAULT_CTX_SIZE,
    LocalAIConfig,
    LocalAIManager,
    resolve_local_ai_config,
)
from training.common import (  # noqa: E402
    DEFAULT_BASE_MODEL,
    DEFAULT_HF_GGUF_REPO,
    GOLDEN_EVAL_PATH,
    has_think_leak,
    write_json_atomic,
)
from training import eval_gate  # noqa: E402

CANONICAL_GGUF_PREFIX = "SpaceLang-Qwen3.5-4B"


def canonical_gguf_filename(quant: str = "q4_k_m") -> str:
    """Return standardized GGUF filename: `SpaceLang-Qwen3.5-4B.<QUANT>.gguf`."""
    clean_q = (quant or "q4_k_m").strip().upper()
    return f"{CANONICAL_GGUF_PREFIX}.{clean_q}.gguf"


def _finalize_gguf_path(src_path: Path, export_dir: Path, quant: str) -> Path:
    """Atomically move/rename an exported `.gguf` to `export_dir / canonical_gguf_filename(quant)`."""
    export_dir.mkdir(parents=True, exist_ok=True)
    target = (export_dir / canonical_gguf_filename(quant)).resolve()
    src_resolved = src_path.resolve()
    if src_resolved == target:
        return target
    try:
        os.replace(src_resolved, target)
    except OSError:
        shutil.move(str(src_resolved), str(target))
    return target


def check_stage1_blessed(eval_report_path: Path | None) -> tuple[bool, str, dict[str, Any] | None]:
    if eval_report_path is None:
        return False, "missing --eval-report for --require-blessed gate", None
    if not eval_report_path.is_file():
        return False, f"eval report not found: {eval_report_path}", None
    try:
        report = json.loads(eval_report_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        return False, f"unreadable or invalid eval report {eval_report_path}: {exc}", None
    if not isinstance(report, dict):
        return False, f"eval report is not a JSON object: {eval_report_path}", None
    verdict = str(report.get("verdict") or "")
    if verdict != "BLESSED":
        return False, f"Stage 1 verdict is {verdict!r} (required 'BLESSED')", report
    return True, "Stage 1 BLESSED verified", report


def _discover_exported_gguf(export_dir: Path, quant: str) -> Path:
    """Locate an exported `.gguf` strictly within this run's export directories (never CWD)."""
    search_dirs = [export_dir, export_dir.parent / f"{export_dir.name}_gguf"]
    found: list[Path] = []
    for d in search_dirs:
        if d.is_dir():
            found.extend(sorted(d.glob("*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True))
    preferred = [p for p in found if quant.lower() in p.name.lower()]
    if preferred:
        return _finalize_gguf_path(preferred[0], export_dir, quant)
    if found:
        return _finalize_gguf_path(found[0], export_dir, quant)
    raise FileNotFoundError(f"GGUF export finished but no .gguf file was found under {export_dir}")


def evaluate_export_promotion_gate(
    *,
    stage2_verdict: str | None,
    stage2_ran: bool,
    prior_baseline_exists: bool,
    require_blessed: bool,
    promotion_requested: bool,
    eval_limit: int = 0,
) -> tuple[bool, str]:
    """Fail-closed Stage 2 gate governing baseline overwrites and Drive/HF promotion."""
    if int(eval_limit or 0) > 0 and promotion_requested:
        return (
            False,
            f"Refusing baseline overwrite or artifact promotion with partial --eval-limit={int(eval_limit)} "
            "(full golden evaluation is required for promotion)",
        )
    norm = str(stage2_verdict or "").strip().upper()
    if not stage2_ran:
        if require_blessed:
            return False, "Stage 2 GGUF evaluation was skipped while --require-blessed is enabled"
        if promotion_requested:
            return False, "Refusing baseline overwrite or artifact promotion when Stage 2 GGUF evaluation was skipped"
        return True, "local debug export only (Stage 2 skipped, no promotion requested)"
    if prior_baseline_exists or require_blessed:
        if norm == "BLESSED":
            return True, "Stage 2 BLESSED verified"
        return (
            False,
            f"Stage 2 verdict is {stage2_verdict!r}; required 'BLESSED' "
            f"(prior_baseline_exists={prior_baseline_exists}, require_blessed={require_blessed})",
        )
    if norm in ("BLESSED", "BASELINE"):
        return True, f"Stage 2 {norm} verified for fresh baseline bootstrap"
    return False, f"Stage 2 verdict is {stage2_verdict!r}; refusing baseline overwrite and release promotion"


def _http_chat_probe(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int = 256,
    timeout: float = 60.0,
) -> str:
    parsed = urlsplit(base_url.rstrip("/") + "/chat/completions")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
    payload = {
        "model": model,
        "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = (
        http.client.HTTPSConnection(host, port, timeout=timeout)
        if parsed.scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=timeout)
    )
    try:
        conn.request("POST", path, body=json.dumps(payload).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"llama-server smoke HTTP {resp.status}: {raw[:300]}")
        data = json.loads(raw)
        choices = data.get("choices") or []
        return str((choices[0].get("message") or {}).get("content") or "") if choices else ""
    finally:
        try:
            conn.close()
        except OSError:
            pass


def _run_llama_server_smoke(base_url: str, api_key: str, model_name: str) -> dict[str, Any]:
    """Send 1 Studio sync probe and 1 Chat probe with `enable_thinking=False`."""
    spasm = "PUSH_INT 21\nPUSH_INT 2\nOP 3\nCALL_BUILTIN 0 1\nSTACK 3\nHALT\n"
    studio_msgs = build_messages("print(21 + 2)\n", spasm, verify_mode="behavioral")
    studio_reply = _http_chat_probe(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        messages=studio_msgs,
        max_tokens=256,
    )
    chat_msgs = [
        {"role": "system", "content": chat_system_prompt("studio")},
        {"role": "user", "content": "Write a 2-line SpaceLang Python snippet that prints 42."},
    ]
    chat_reply = _http_chat_probe(
        base_url=base_url,
        api_key=api_key,
        model=model_name,
        messages=chat_msgs,
        max_tokens=256,
    )
    think_leaked = has_think_leak(studio_reply) or has_think_leak(chat_reply)
    return {
        "ok": bool(studio_reply.strip()) and bool(chat_reply.strip()) and not think_leaked,
        "think_leaked": think_leaked,
        "studio_preview": studio_reply[:160],
        "chat_preview": chat_reply[:160],
    }


def _read_adapter_config(target: str | Path) -> dict[str, Any] | None:
    """Return parsed `adapter_config.json` when `target` is a LoRA adapter directory."""
    path = Path(target)
    if not path.is_dir():
        return None
    cfg_path = path / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def resolve_export_merge_plan(adapter_or_model: str | Path) -> dict[str, Any]:
    """Describe how the exporter merges the source before GGUF quantization.

    BF16 LoRA and 4-bit QLoRA both store precision-independent LoRA delta weights, so the
    exporter always loads the base model in 16-bit (`load_in_4bit=False`) and merges the
    delta into it. That gives T4/L4/A100 one identical merge path for both training modes;
    training precision only affects VRAM during training, never GGUF merge correctness.
    """
    adapter_cfg = _read_adapter_config(adapter_or_model)
    is_adapter = adapter_cfg is not None
    base_model = str((adapter_cfg or {}).get("base_model_name_or_path") or DEFAULT_BASE_MODEL)
    return {
        "source": str(adapter_or_model),
        "is_lora_adapter": is_adapter,
        "base_model": base_model if is_adapter else str(adapter_or_model),
        "merge_method": "merged_16bit",
        "merge_load_in_4bit": False,
        "supports_training_precision": ["bf16_lora", "qlora_4bit"],
    }


def _export_gguf_weights(
    *,
    adapter_or_model: str,
    export_dir: Path,
    quant: str,
    max_seq_length: int,
    llama_cpp_dir: Path | None,
) -> Path:
    """Merge a BF16-LoRA or 4-bit-QLoRA adapter into 16-bit weights and quantize to GGUF."""
    import torch  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    export_dir.mkdir(parents=True, exist_ok=True)
    plan = resolve_export_merge_plan(adapter_or_model)
    # T4 (Turing) has no native BF16: merge in FP16 there, BF16 everywhere else (incl. CPU).
    use_bf16 = (not torch.cuda.is_available()) or bool(torch.cuda.is_bf16_supported())
    merge_dtype = torch.bfloat16 if use_bf16 else torch.float16
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_or_model),
        max_seq_length=max_seq_length,
        dtype=merge_dtype,
        load_in_4bit=False,
    )
    if plan["is_lora_adapter"] and getattr(model, "peft_config", None) is None:
        # Older Unsloth builds may not auto-attach an adapter passed as `model_name`;
        # explicitly load the base model and merge the PEFT delta in 16-bit.
        base_model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=plan["base_model"],
            max_seq_length=max_seq_length,
            dtype=merge_dtype,
            load_in_4bit=False,
        )
        from peft import PeftModel  # type: ignore[import-not-found]

        model = PeftModel.from_pretrained(base_model, str(adapter_or_model))
        model = model.merge_and_unload()

    if llama_cpp_dir is not None:
        merged_dir = export_dir / "merged_bf16"
        model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        del model
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

        convert_py = llama_cpp_dir / "convert_hf_to_gguf.py"
        quant_bin = llama_cpp_dir / "build" / "bin" / ("llama-quantize.exe" if os.name == "nt" else "llama-quantize")
        if not quant_bin.is_file():
            alt = shutil.which("llama-quantize")
            if alt:
                quant_bin = Path(alt)
        f16_gguf = export_dir / f"{CANONICAL_GGUF_PREFIX}.F16.tmp.gguf"
        out_gguf = export_dir / canonical_gguf_filename(quant)
        subprocess.run(
            [sys.executable, str(convert_py), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "bf16"],
            check=True,
        )
        subprocess.run(
            [str(quant_bin), str(f16_gguf), str(out_gguf), quant.upper()],
            check=True,
        )
        f16_gguf.unlink(missing_ok=True)
        return out_gguf.resolve()

    model.save_pretrained_gguf(str(export_dir), tokenizer, quantization_method=quant.lower())
    del model
    try:
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass

    # Locate the produced GGUF strictly inside this run's export directories (never Path.cwd())
    # and rename it to the canonical SpaceLang filename before Stage 2 eval & HF upload.
    return _discover_exported_gguf(export_dir, quant)


def _upload_gguf_to_hf(
    *,
    gguf_path: Path,
    reports: Sequence[Path],
    repo_id: str,
    private: bool,
    tag: str,
) -> dict[str, Any]:
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set; refusing to push to Hugging Face Hub.")
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    uploaded: list[str] = []
    remote_gguf = f"{tag}/{gguf_path.name}" if tag else gguf_path.name
    api.upload_file(
        path_or_fileobj=str(gguf_path),
        path_in_repo=remote_gguf,
        repo_id=repo_id,
        repo_type="model",
    )
    uploaded.append(remote_gguf)
    for rep in reports:
        if rep.is_file():
            remote_rep = f"{tag}/{rep.name}" if tag else rep.name
            api.upload_file(
                path_or_fileobj=str(rep),
                path_in_repo=remote_rep,
                repo_id=repo_id,
                repo_type="model",
            )
            uploaded.append(remote_rep)
    return {"repo_id": repo_id, "private": private, "uploaded_files": uploaded}


def _discover_llama_server_bin(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    candidates = [
        Path.cwd() / "llama.cpp" / "build" / "bin" / ("llama-server.exe" if os.name == "nt" else "llama-server"),
        Path.cwd() / "llama.cpp" / ("llama-server.exe" if os.name == "nt" else "llama-server"),
        Path("/content/llama.cpp/build/bin/llama-server"),
        Path("/content/llama.cpp/llama-server"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two-stage gated Q4_K_M GGUF exporter & publisher")
    parser.add_argument("--adapter", default=None, help="Merged model or LoRA adapter directory to export")
    parser.add_argument("--gguf-in", type=Path, default=None, help="Existing .gguf to verify & promote (skips export)")
    parser.add_argument("--eval-report", type=Path, default=None, help="Stage 1 BF16 eval_report.json")
    parser.add_argument("--baseline", type=Path, default=None, help="blessed_baseline.json for Stage 2 quantized gate")
    parser.add_argument("--golden", type=Path, default=GOLDEN_EVAL_PATH)
    parser.add_argument("--export-dir", type=Path, default=Path("training/outputs/gguf_export"))
    parser.add_argument("--quant", default="q4_k_m", help="GGUF quantization method (default: q4_k_m)")
    parser.add_argument("--max-seq-length", type=int, default=DEFAULT_CTX_SIZE)
    parser.add_argument("--ctx-size", type=int, default=DEFAULT_CTX_SIZE)
    parser.add_argument("--llama-server-bin", type=Path, default=None, help="Path to llama-server binary")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None, help="Optional llama.cpp checkout for manual quant")
    parser.add_argument("--startup-timeout", type=float, default=120.0)
    parser.add_argument("--eval-limit", type=int, default=0, help="Stratified subset size for fast smoke tests (0=all)")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--require-blessed",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Strictly require Stage 1 & Stage 2 BLESSED verdicts before publishing (default: False; pass --require-blessed for strict releases)",
    )
    parser.add_argument("--skip-gguf-eval", action="store_true", help="Skip Stage 2 live llama-server eval (debug only)")
    parser.add_argument("--drive-release-dir", type=Path, default=None, help="Destination release dir on Google Drive")
    parser.add_argument("--update-baseline", action="store_true", help="Update --baseline with blessed Stage 2 report")
    parser.add_argument("--push-hf", default=None, help=f"HF model repo (default private: {DEFAULT_HF_GGUF_REPO})")
    parser.add_argument("--public", action="store_true", help="Create public HF model repo (default: private)")
    parser.add_argument("--release-tag", default=datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M"))
    parser.add_argument("--dry-run", action="store_true", help="Validate gates & OPT_SP llama-server parity on CPU")
    args = parser.parse_args(argv)

    # 1. Stage 1 BF16 Blessing Gate & partial-eval promotion check.
    prior_baseline_exists = args.baseline is not None and args.baseline.is_file()
    promotion_requested = bool(args.update_baseline or args.drive_release_dir is not None or args.push_hf)
    if args.eval_limit > 0 and promotion_requested:
        print(
            json.dumps(
                {
                    "status": "blocked_partial_eval_promotion",
                    "eval_limit": int(args.eval_limit),
                    "reason": (
                        "Refusing to combine --eval-limit > 0 with baseline update or artifact promotion "
                        "(--update-baseline, --drive-release-dir, --push-hf)."
                    ),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    stage1_ok, stage1_msg, stage1_report = check_stage1_blessed(args.eval_report)
    stage1_verdict_norm = str((stage1_report or {}).get("verdict") or "").strip().upper()
    if args.require_blessed and not stage1_ok:
        print(
            json.dumps(
                {
                    "status": "blocked_stage1",
                    "require_blessed": True,
                    "reason": stage1_msg,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    if not args.dry_run:
        if prior_baseline_exists and not stage1_ok:
            print(
                json.dumps(
                    {
                        "status": "blocked_stage1_existing_baseline",
                        "prior_baseline_exists": True,
                        "reason": stage1_msg,
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2
        if args.eval_report is not None and stage1_verdict_norm not in ("BLESSED", "BASELINE"):
            print(
                json.dumps(
                    {
                        "status": "blocked_stage1",
                        "reason": stage1_msg,
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2

    discovered_bin = _discover_llama_server_bin(args.llama_server_bin)
    canonical_name = canonical_gguf_filename(args.quant)
    resolved_cfg = resolve_local_ai_config(
        enabled=True,
        model_path=args.gguf_in or (args.export_dir / canonical_name),
        binary_path=discovered_bin,
        ctx_size=args.ctx_size,
        startup_timeout=args.startup_timeout,
    )

    if args.dry_run:
        plan = {
            "dry_run": "ok",
            "stage1_gate": {"ok": stage1_ok, "detail": stage1_msg},
            "quant": args.quant.lower(),
            "gguf_filename": canonical_name,
            "merge_plan": resolve_export_merge_plan(args.adapter or DEFAULT_BASE_MODEL),
            "llama_server_flags_preview": [
                str(resolved_cfg.binary_path or "llama-server"),
                "--model",
                str(resolved_cfg.model_path),
                "--host",
                "127.0.0.1",
                "--port",
                "<ephemeral>",
                "--ctx-size",
                str(resolved_cfg.ctx_size),
                "--jinja",
            ],
            "api_key_delivery": "LLAMA_API_KEY env var (never in argv)",
            "stage2_quantized_eval": not args.skip_gguf_eval,
            "hf_target": args.push_hf or DEFAULT_HF_GGUF_REPO,
            "hf_private": not args.public,
            "release_tag": args.release_tag,
        }
        print(json.dumps(plan, indent=2))
        return 0

    # 2. Export (or reuse provided) GGUF file.
    if args.gguf_in is not None:
        gguf_path = args.gguf_in.resolve()
        if not gguf_path.is_file():
            print(f"Error: --gguf-in file not found: {gguf_path}", file=sys.stderr)
            return 2
    else:
        src = args.adapter or DEFAULT_BASE_MODEL
        gguf_path = _export_gguf_weights(
            adapter_or_model=str(src),
            export_dir=args.export_dir,
            quant=args.quant,
            max_seq_length=args.max_seq_length,
            llama_cpp_dir=args.llama_cpp_dir,
        )

    args.export_dir.mkdir(parents=True, exist_ok=True)
    stage2_report_path = args.export_dir / "eval_report_gguf_q4_k_m.json"
    smoke_info: dict[str, Any] = {"skipped": True}
    stage2_verdict = "SKIPPED"
    stage2_report: dict[str, Any] = {}
    stage2_rc = 0

    # 3. Stage 2 Live `llama-server` Smoke + Quantized Blessing Gate.
    if not args.skip_gguf_eval:
        cfg = resolve_local_ai_config(
            enabled=True,
            model_path=gguf_path,
            binary_path=_discover_llama_server_bin(args.llama_server_bin),
            ctx_size=args.ctx_size,
            startup_timeout=args.startup_timeout,
        )
        ok_avail, reason = cfg.availability()
        if not ok_avail:
            print(
                json.dumps(
                    {
                        "status": "error",
                        "reason": f"llama-server unavailable for Stage 2 GGUF eval: {reason}",
                        "gguf_path": str(gguf_path),
                    },
                    indent=2,
                ),
                file=sys.stderr,
            )
            return 2

        mgr = LocalAIManager(cfg)
        try:
            st = mgr.start(wait=True, timeout=args.startup_timeout + 5.0)
            if st.get("state") != "ready":
                print(json.dumps({"status": "llama_server_failed", "server_status": st}, indent=2), file=sys.stderr)
                return 2
            endpoint = mgr.active_endpoint()
            assert endpoint is not None
            base_url, api_key, model_name = endpoint

            smoke_info = _run_llama_server_smoke(base_url, api_key, model_name)
            if not smoke_info["ok"]:
                print(json.dumps({"status": "smoke_failed", "smoke": smoke_info}, indent=2), file=sys.stderr)
                return 2

            gate_argv = [
                "--golden",
                str(args.golden),
                "--backend",
                "openai",
                "--base-url",
                base_url,
                "--api-key",
                api_key,
                "--model",
                model_name,
                "--stage",
                "gguf_q4_k_m",
                "--out",
                str(stage2_report_path),
            ]
            if prior_baseline_exists and args.baseline is not None:
                gate_argv.extend(["--baseline", str(args.baseline)])
            if args.eval_limit > 0:
                gate_argv.extend(["--limit", str(args.eval_limit)])
            if args.workers is not None:
                gate_argv.extend(["--workers", str(args.workers)])

            stage2_rc = eval_gate.main(gate_argv)
            try:
                loaded_report = json.loads(stage2_report_path.read_text(encoding="utf-8-sig"))
                stage2_report = loaded_report if isinstance(loaded_report, dict) else {}
            except (OSError, ValueError):
                stage2_report = {}
            stage2_verdict = str(stage2_report.get("verdict") or "REJECTED")
        finally:
            mgr.stop()

    gate_ok, gate_reason = evaluate_export_promotion_gate(
        stage2_verdict=stage2_verdict,
        stage2_ran=not args.skip_gguf_eval,
        prior_baseline_exists=prior_baseline_exists,
        require_blessed=bool(args.require_blessed),
        promotion_requested=promotion_requested,
        eval_limit=int(args.eval_limit),
    )
    if not args.skip_gguf_eval and stage2_rc != 0:
        gate_ok = False
        gate_reason = f"Stage 2 eval_gate returned exit code {stage2_rc} (verdict={stage2_verdict!r})"

    # 4. Write release manifest; promote ONLY when the fail-closed Stage 2 gate passes.
    release_manifest: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "release_tag": args.release_tag,
        "quant": args.quant.lower(),
        "gguf_path": str(gguf_path),
        "gguf_size_mb": round(gguf_path.stat().st_size / (1024 * 1024), 2),
        "stage1_eval_report": str(args.eval_report) if args.eval_report else None,
        "stage2_eval_report": str(stage2_report_path) if stage2_report_path.is_file() else None,
        "stage2_verdict": stage2_verdict,
        "promoted": False,
        "gate_reason": gate_reason,
        "smoke": smoke_info,
        "opt_sp_command": f'spacelang-opt-sp --local-ai --local-ai-model "{gguf_path}"',
    }
    manifest_path = args.export_dir / "release_manifest.json"
    write_json_atomic(manifest_path, release_manifest)

    if not gate_ok:
        print(
            json.dumps(
                {
                    "status": "blocked_stage2_quantized_regression",
                    "stage2_verdict": stage2_verdict,
                    "reason": gate_reason,
                    "reasons": stage2_report.get("reasons"),
                    "gguf_path": str(gguf_path),
                    "stage2_report": str(stage2_report_path) if stage2_report_path.is_file() else None,
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    if not args.skip_gguf_eval:
        if args.update_baseline and args.baseline is not None and stage2_report_path.is_file():
            args.baseline.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stage2_report_path, args.baseline)
            release_manifest["baseline_updated"] = str(args.baseline)
            release_manifest["promoted"] = True

        if args.drive_release_dir is not None:
            dest_dir = args.drive_release_dir / args.release_tag
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(gguf_path, dest_dir / gguf_path.name)
            for rep in (args.eval_report, stage2_report_path, manifest_path):
                if rep is not None and rep.is_file():
                    shutil.copy2(rep, dest_dir / rep.name)
            release_manifest["drive_release_dir"] = str(dest_dir)
            release_manifest["promoted"] = True

        if args.push_hf:
            reports = [p for p in (args.eval_report, stage2_report_path, manifest_path) if p is not None and p.is_file()]
            release_manifest["hf_upload"] = _upload_gguf_to_hf(
                gguf_path=gguf_path,
                reports=reports,
                repo_id=args.push_hf,
                private=not args.public,
                tag=args.release_tag,
            )
            release_manifest["promoted"] = True

    write_json_atomic(manifest_path, release_manifest)
    print(json.dumps(release_manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
