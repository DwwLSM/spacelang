"""Live training monitor server for SpaceLang Run 03 (Starlette + Uvicorn, zero build step).

Works identically on a university Linux T4 server, a local RTX 4060 PC, and Google Colab.
All data access is read-only and fault-tolerant while files are still being written:

  <run_dir>/run_status.json                    orchestrator status (stage, PIDs, artifacts)
  <run_dir>/sft/telemetry.jsonl                SFT loss / LR / grad-norm / tokens/sec / VRAM
  <run_dir>/sft/trainer_state.json             Hugging Face Trainer global_step / max_steps / epoch
  <run_dir>/sft/train_config.json              GPU profile + load_in_4bit precision
  <run_dir>/**/eval_report*.json               Stage 1 / Stage 2 blessing gate reports
  <run_dir>/**/best_eval_report.json           best-checkpoint eval report
  <run_dir>/rest_em/rest_em_round*_rollouts.jsonl  ReST^EM rollout progress
  <run_dir>/**/*.log                           live log tail

JSON endpoints:
  GET /                     single-file dashboard (vanilla JS + inline SVG charts)
  GET /__monitor/health     liveness probe
  GET /api/runs             discovered runs for the run switcher
  GET /api/status           current stage, progress/ETA, hardware/precision, artifacts
  GET /api/telemetry        telemetry records (tail, ?limit=)
  GET /api/evals            eval scorecard summaries
  GET /api/logs             recent log lines (?limit=)
  GET /api/stream           SSE updates every 2 seconds (polling fallback in UI)

Usage:
  python training/monitor_server.py --run-dir runs/run03
  python training/monitor_server.py --runs-root runs
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from training.common import detect_runtime_environment  # noqa: E402

SCORECARD_KEYS: tuple[str, ...] = (
    "spacelang_overall",
    "mirror_sync",
    "spacelang_codegen",
    "error_repair",
    "general_python_canary",
    "spacelang_qa_canary",
    "think_leak_rate",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _utc_mtime_iso(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()
    except OSError:
        return None


def detect_monitor_access_info(
    host: str,
    port: int,
    env: dict[str, str] | None = None,
    *,
    user: str | None = None,
    server: str | None = None,
) -> dict[str, Any]:
    """Return environment-appropriate ways to open the live monitor dashboard.

    Supports Google Colab (kernel port proxy), University JupyterHub/JupyterLab
    (`jupyter-server-proxy` relative URL when `JUPYTERHUB_SERVICE_PREFIX` is set),
    and local / headless SSH servers (local URL + `ssh -L` tunnel).
    """
    env_map = dict(os.environ if env is None else env)
    kind = detect_runtime_environment(env=env_map).get("kind", "local")
    port_i = int(port)
    host_str = str(host or "127.0.0.1")
    url_host = "127.0.0.1" if host_str in ("0.0.0.0", "::", "localhost", "") else host_str
    local_url = f"http://{url_host}:{port_i}"
    ssh_user = user or env_map.get("USER") or env_map.get("USERNAME") or "<user>"
    ssh_server = server or env_map.get("HOSTNAME") or socket.gethostname() or "<server>"
    ssh_tunnel = f"ssh -L {port_i}:127.0.0.1:{port_i} {ssh_user}@{ssh_server}"
    ssh_tunnel_template = f"ssh -L {port_i}:127.0.0.1:{port_i} <user>@<server>"

    jupyterhub_proxy_url: str | None = None
    prefix = str(env_map.get("JUPYTERHUB_SERVICE_PREFIX") or "").strip()
    if prefix:
        jupyterhub_proxy_url = prefix.rstrip("/") + f"/proxy/{port_i}/"

    colab_proxy_expr: str | None = None
    colab_proxy_js: str | None = None
    if kind == "colab":
        colab_proxy_expr = f"google.colab.kernel.proxyPort({port_i})"
        colab_proxy_js = f"google.colab.output.eval_js('google.colab.kernel.proxyPort({port_i})')"

    urls = [local_url]
    if jupyterhub_proxy_url:
        urls.append(jupyterhub_proxy_url)
    instructions: list[str] = []
    if kind == "colab" and colab_proxy_expr:
        instructions.append(
            "from google.colab import output; print(output.eval_js('" + colab_proxy_expr + "'))"
        )
    if jupyterhub_proxy_url:
        instructions.append(f"Open the JupyterHub/jupyter-server-proxy URL: {jupyterhub_proxy_url}")
    instructions.append(f"Local URL: {local_url}")
    instructions.append(f"SSH tunnel: {ssh_tunnel}")

    return {
        "kind": kind,
        "runtime": kind,
        "host": host_str,
        "port": port_i,
        "local_url": local_url,
        "ssh_tunnel": ssh_tunnel,
        "ssh_tunnel_template": ssh_tunnel_template,
        "jupyterhub_proxy_url": jupyterhub_proxy_url,
        "colab_proxy_expr": colab_proxy_expr,
        "colab_proxy_js": colab_proxy_js,
        "urls": urls,
        "instructions": instructions,
    }


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _tail_jsonl(path: Path, *, limit: int) -> list[dict[str, Any]]:
    """Read the last `limit` valid JSON-object lines, skipping partial/corrupt lines."""
    if limit <= 0 or not path.is_file():
        return []
    rows: deque[dict[str, Any]] = deque(maxlen=limit)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    rows.append(obj)
    except OSError:
        return []
    return list(rows)


def _count_valid_jsonl_lines(path: Path) -> int:
    count = 0
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    json.loads(line)
                except ValueError:
                    continue
                count += 1
    except OSError:
        return 0
    return count


def _run_looks_valid(path: Path) -> bool:
    return any(
        (path / rel).exists()
        for rel in ("run_status.json", "sft/telemetry.jsonl", "sft/trainer_state.json")
    )


def discover_runs(run_dir: Path | None, runs_root: Path | None) -> dict[str, Path]:
    """Return `{run_name: run_path}` ordered newest-first for the UI switcher."""
    runs: dict[str, Path] = {}
    if runs_root is not None and runs_root.is_dir():
        children: list[tuple[float, Path]] = []
        try:
            for child in runs_root.iterdir():
                if child.is_dir() and _run_looks_valid(child):
                    try:
                        mtime = max(
                            (p.stat().st_mtime for p in (child / "run_status.json", child / "sft" / "telemetry.jsonl") if p.exists()),
                            default=child.stat().st_mtime,
                        )
                    except OSError:
                        mtime = 0.0
                    children.append((mtime, child))
        except OSError:
            children = []
        children.sort(key=lambda pair: pair[0], reverse=True)
        for _mtime, child in children:
            runs[child.name] = child
    if run_dir is not None:
        runs.setdefault(run_dir.name, run_dir)
    return runs


MAX_TELEMETRY_LIMIT = 10_000
MAX_LOG_LIMIT = 5_000


def load_telemetry(run_dir: Path, *, limit: int = 2000) -> list[dict[str, Any]]:
    clamped = max(1, min(int(limit), MAX_TELEMETRY_LIMIT))
    return _tail_jsonl(run_dir / "sft" / "telemetry.jsonl", limit=clamped)


def load_trainer_state(run_dir: Path) -> dict[str, Any]:
    return _safe_read_json(run_dir / "sft" / "trainer_state.json") or {}


def load_run_config(run_dir: Path) -> dict[str, Any]:
    return _safe_read_json(run_dir / "sft" / "train_config.json") or {}


def load_rollout_progress(run_dir: Path) -> dict[str, Any] | None:
    """Summarize the latest ReST^EM rollout checkpoint + optional stats JSON."""
    rest_dir = run_dir / "rest_em"
    if not rest_dir.is_dir():
        return None
    rollout_files = sorted(rest_dir.glob("rest_em_round*_rollouts.jsonl"))
    if not rollout_files:
        return None
    latest = rollout_files[-1]
    import re as _re

    match = _re.search(r"rest_em_round(\d+)_rollouts\.jsonl$", latest.name)
    round_num = int(match.group(1)) if match else 0
    stats_path = latest.with_name(f"rest_em_round{round_num}_stats.json") if round_num else None
    stats = _safe_read_json(stats_path) if stats_path is not None else None
    return {
        "round": round_num,
        "rollouts_file": str(latest),
        "completed_prompts": _count_valid_jsonl_lines(latest),
        "stats": stats,
        "stats_path": str(stats_path) if stats_path is not None and stats_path.is_file() else None,
    }


def _discover_eval_report_paths(run_dir: Path) -> list[Path]:
    if not run_dir.is_dir():
        return []
    found: dict[Path, Path] = {}
    patterns = (
        "eval_report*.json",
        "*eval_report*.json",
        "best_eval_report.json",
        "eval/*.json",
        "eval/*eval_report*.json",
        "sft/*eval_report*.json",
        "sft/best_eval_report.json",
        "rest_em/*eval_report*.json",
        "*/*eval_report*.json",
        "*/best_eval_report.json",
    )
    for pattern in patterns:
        try:
            for path in run_dir.glob(pattern):
                if path.is_file():
                    found[path.resolve()] = path
        except OSError:
            continue
    return sorted(found.values(), key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)


def load_evals(run_dir: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for path in _discover_eval_report_paths(run_dir):
        raw = _safe_read_json(path)
        if raw is None:
            continue
        metrics = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else raw
        slices_raw = metrics.get("slices") if isinstance(metrics.get("slices"), dict) else {}
        slices: dict[str, float | None] = {}
        for key, val in slices_raw.items():
            if isinstance(val, dict):
                pr = val.get("pass_rate")
                slices[str(key)] = float(pr) if isinstance(pr, (int, float)) else None
            elif isinstance(val, (int, float)):
                slices[str(key)] = float(val)
        item: dict[str, Any] = {
            "name": path.name,
            "path": str(path.relative_to(run_dir)) if path.is_relative_to(run_dir) else str(path),
            "mtime_utc": _utc_mtime_iso(path),
            "stage": raw.get("stage"),
            "verdict": raw.get("verdict"),
            "model": raw.get("model"),
            "adapter": raw.get("adapter"),
            "timestamp_utc": raw.get("timestamp_utc"),
            "spacelang_overall": metrics.get("spacelang_overall"),
            "think_leak_rate": metrics.get("think_leak_rate"),
            "slices": slices,
            "reasons": raw.get("reasons") if isinstance(raw.get("reasons"), list) else [],
        }
        for key in SCORECARD_KEYS:
            if key in ("spacelang_overall", "think_leak_rate"):
                item[key] = metrics.get(key)
            else:
                item[key] = slices.get(key)
        reports.append(item)
    return reports


def _log_source_paths(run_dir: Path) -> list[Path]:
    if not run_dir.is_dir():
        return []
    paths: dict[Path, Path] = {}
    for pattern in ("logs/*.log", "logs/*.txt", "*.log", "sft/*.log", "rest_em/*.log"):
        try:
            for path in run_dir.glob(pattern):
                if path.is_file():
                    paths[path.resolve()] = path
        except OSError:
            continue
    return sorted(paths.values(), key=lambda p: p.stat().st_mtime if p.exists() else 0.0)


def tail_logs(run_dir: Path, *, limit: int = 200) -> dict[str, Any]:
    limit = max(1, min(int(limit), 5000))
    sources = _log_source_paths(run_dir)
    files_meta: list[dict[str, Any]] = []
    collected: list[dict[str, str]] = []
    for path in sources:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        rel = str(path.relative_to(run_dir)) if path.is_relative_to(run_dir) else str(path)
        files_meta.append({"source": path.name, "path": rel, "size_bytes": size})
        lines: deque[str] = deque(maxlen=limit)
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    lines.append(line.rstrip("\r\n"))
        except OSError:
            continue
        for line in lines:
            collected.append({"source": path.name, "text": line})
    return {"lines": collected[-limit:], "files": files_meta}


def _format_precision(hardware: dict[str, Any], config: dict[str, Any], load_in_4bit: bool) -> str:
    bf16 = hardware.get("bf16")
    if bf16 is None:
        gp = config.get("gpu_profile") if isinstance(config.get("gpu_profile"), dict) else {}
        bf16 = gp.get("bf16", False)
    base = "BF16" if bool(bf16) else "FP16"
    if load_in_4bit:
        return f"4-bit QLoRA ({base})"
    return f"{base} LoRA"


def build_status_payload(run_dir: Path) -> dict[str, Any]:
    status_doc = _safe_read_json(run_dir / "run_status.json") or {}
    trainer_state = load_trainer_state(run_dir)
    config = load_run_config(run_dir)
    telemetry = load_telemetry(run_dir, limit=50)
    rollouts = load_rollout_progress(run_dir)

    hardware = status_doc.get("hardware_profile")
    if not isinstance(hardware, dict) or not hardware:
        gp = config.get("gpu_profile")
        hardware = gp if isinstance(gp, dict) else {}
    load4 = status_doc.get("load_in_4bit")
    if load4 is None:
        load4 = config.get("load_in_4bit")
    if load4 is None:
        load4 = hardware.get("load_in_4bit", False)
    load4 = bool(load4)

    latest_tel = telemetry[-1] if telemetry else {}
    step = trainer_state.get("global_step")
    if not isinstance(step, (int, float)):
        step = latest_tel.get("step")
    if not isinstance(step, (int, float)):
        step = status_doc.get("step", 0)
    step_i = int(step or 0)

    max_steps = trainer_state.get("max_steps")
    if not isinstance(max_steps, (int, float)) or max_steps <= 0:
        max_steps = status_doc.get("max_steps")
    max_steps_i = int(max_steps) if isinstance(max_steps, (int, float)) and max_steps > 0 else None

    percent: float | None = None
    eta_seconds: float | None = None
    if max_steps_i:
        percent = round(min(100.0, max(0.0, (step_i / max_steps_i) * 100.0)), 2)
        if step_i < max_steps_i and telemetry:
            sps = telemetry[-1].get("steps_per_sec")
            if isinstance(sps, (int, float)) and sps > 0:
                eta_seconds = round((max_steps_i - step_i) / float(sps), 1)

    telemetry_path = run_dir / "sft" / "telemetry.jsonl"
    eval_report_path = status_doc.get("eval_report_path")
    if not eval_report_path:
        evals = load_evals(run_dir)
        if evals:
            eval_report_path = str(run_dir / evals[0]["path"])
    gguf_path = status_doc.get("gguf_path")
    if not gguf_path:
        artifacts = status_doc.get("artifacts") if isinstance(status_doc.get("artifacts"), dict) else {}
        gguf_path = artifacts.get("gguf_path") or artifacts.get("gguf")

    stage = status_doc.get("current_stage") or status_doc.get("stage")
    return {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "status": status_doc.get("status", "unknown"),
        "current_stage": stage,
        "stage": stage,
        "started_at": status_doc.get("started_at"),
        "updated_at": status_doc.get("updated_at"),
        "finished_at": status_doc.get("finished_at"),
        "hardware_profile": hardware,
        "gpu_profile": hardware.get("name"),
        "load_in_4bit": load4,
        "precision": _format_precision(hardware, config, load4),
        "active_command": status_doc.get("active_command") or status_doc.get("command"),
        "active_pid": status_doc.get("active_pid") or status_doc.get("pid"),
        "telemetry_path": status_doc.get("telemetry_path") or (str(telemetry_path) if telemetry_path.exists() else None),
        "eval_report_path": str(eval_report_path) if eval_report_path else None,
        "gguf_path": str(gguf_path) if gguf_path else None,
        "artifacts": status_doc.get("artifacts") if isinstance(status_doc.get("artifacts"), dict) else {},
        "stages": status_doc.get("stages") if isinstance(status_doc.get("stages"), dict) else {},
        "step": step_i,
        "max_steps": max_steps_i,
        "epoch": trainer_state.get("epoch"),
        "progress_percent": percent,
        "eta_seconds": eta_seconds,
        "latest_telemetry": latest_tel or None,
        "rest_em": rollouts,
        "monitor_url": status_doc.get("monitor_url"),
    }


def _run_summary_for_list(path: Path) -> dict[str, Any]:
    status_doc = _safe_read_json(path / "run_status.json") or {}
    return {
        "name": path.name,
        "path": str(path),
        "status": status_doc.get("status", "unknown"),
        "current_stage": status_doc.get("current_stage") or status_doc.get("stage"),
        "updated_at": status_doc.get("updated_at") or _utc_mtime_iso(path),
    }


def create_app(*, run_dir: Path | None = None, runs_root: Path | None = None) -> Any:
    """Build the Starlette ASGI app (imported lazily so pure helpers stay light)."""
    from starlette.applications import Starlette
    from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
    from starlette.routing import Route

    fixed_run_dir = Path(run_dir).resolve() if run_dir is not None else None
    root = Path(runs_root).resolve() if runs_root is not None else None

    def _select_run(request: Any) -> tuple[Path | None, dict[str, Path]]:
        runs = discover_runs(fixed_run_dir, root)
        requested = request.query_params.get("run")
        if requested:
            if requested in runs:
                return runs[requested], runs
            if fixed_run_dir is not None and requested == fixed_run_dir.name:
                return fixed_run_dir, runs
            return None, runs
        if runs:
            return next(iter(runs.values())), runs
        if fixed_run_dir is not None:
            return fixed_run_dir, runs
        return None, runs

    def _missing_run(runs: dict[str, Path]) -> JSONResponse:
        return JSONResponse({"error": "run_not_found", "available_runs": list(runs)}, status_code=404)

    def index(request: Any) -> HTMLResponse:
        return HTMLResponse(INDEX_HTML)

    def health(request: Any) -> JSONResponse:
        return JSONResponse({"ok": True, "server": "spacelang-training-monitor", "timestamp_utc": _utc_now_iso()})

    def api_runs(request: Any) -> JSONResponse:
        runs = discover_runs(fixed_run_dir, root)
        return JSONResponse(
            {"runs": [_run_summary_for_list(path) for path in runs.values()], "default": next(iter(runs), None)}
        )

    def api_status(request: Any) -> JSONResponse:
        run_path, runs = _select_run(request)
        if run_path is None:
            return _missing_run(runs)
        return JSONResponse(build_status_payload(run_path))

    def api_telemetry(request: Any) -> JSONResponse:
        run_path, runs = _select_run(request)
        if run_path is None:
            return _missing_run(runs)
        try:
            limit = int(request.query_params.get("limit", "2000"))
        except ValueError:
            limit = 2000
        limit = max(1, min(limit, MAX_TELEMETRY_LIMIT))
        return JSONResponse({"run": run_path.name, "records": load_telemetry(run_path, limit=limit)})

    def api_evals(request: Any) -> JSONResponse:
        run_path, runs = _select_run(request)
        if run_path is None:
            return _missing_run(runs)
        return JSONResponse({"run": run_path.name, "reports": load_evals(run_path)})

    def api_logs(request: Any) -> JSONResponse:
        run_path, runs = _select_run(request)
        if run_path is None:
            return _missing_run(runs)
        try:
            limit = int(request.query_params.get("limit", "200"))
        except ValueError:
            limit = 200
        limit = max(1, min(limit, MAX_LOG_LIMIT))
        payload = tail_logs(run_path, limit=limit)
        return JSONResponse({"run": run_path.name, **payload})

    async def api_stream(request: Any) -> StreamingResponse:
        run_path, runs = _select_run(request)
        if run_path is None:
            return _missing_run(runs)

        async def _events():
            while True:
                payload = {
                    "status": build_status_payload(run_path),
                    "telemetry": load_telemetry(run_path, limit=200),
                    "evals": load_evals(run_path),
                    "logs": tail_logs(run_path, limit=80),
                }
                yield "event: update\ndata: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                try:
                    await asyncio.sleep(2.0)
                except asyncio.CancelledError:
                    break

        return StreamingResponse(
            _events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    routes = [
        Route("/", index),
        Route("/index.html", index),
        Route("/__monitor/health", health),
        Route("/api/runs", api_runs),
        Route("/api/status", api_status),
        Route("/api/telemetry", api_telemetry),
        Route("/api/evals", api_evals),
        Route("/api/logs", api_logs),
        Route("/api/stream", api_stream),
    ]
    return Starlette(routes=routes)


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpaceLang Run 03 Monitor</title>
<style>
  :root { color-scheme: dark; --bg:#0d1117; --panel:#161b22; --line:#30363d; --fg:#e6edf3; --muted:#8b949e;
          --accent:#58a6ff; --good:#3fb950; --warn:#d29922; --bad:#f85149; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.45 ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }
  header { position:sticky; top:0; z-index:5; background:rgba(13,17,23,.94); border-bottom:1px solid var(--line);
           padding:12px 18px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; }
  h1 { font-size:16px; margin:0 8px 0 0; font-weight:650; }
  select { background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:6px; padding:4px 8px; }
  .badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; font-weight:600;
           border:1px solid var(--line); background:var(--panel); }
  .badge.running { border-color:var(--accent); color:var(--accent); }
  .badge.completed { border-color:var(--good); color:var(--good); }
  .badge.failed { border-color:var(--bad); color:var(--bad); }
  .badge.stage { border-color:var(--warn); color:var(--warn); text-transform:uppercase; font-size:11px; }
  .meta { color:var(--muted); font-size:12px; }
  main { padding:16px 18px 40px; max-width:1500px; margin:0 auto; }
  .progress-wrap { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; margin-bottom:16px; }
  .progress-label { display:flex; justify-content:space-between; gap:10px; flex-wrap:wrap; margin-bottom:7px; font-size:13px; }
  .progress-track { height:12px; background:#21262d; border-radius:999px; overflow:hidden; }
  .progress-fill { height:100%; width:0%; background:linear-gradient(90deg,#1f6feb,#58a6ff); transition:width .4s ease; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:12px; margin-bottom:16px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; min-width:0; }
  .card h2 { font-size:13px; font-weight:600; margin:0 0 8px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
  svg.chart { width:100%; height:150px; display:block; }
  .chart-empty { color:var(--muted); font-size:12px; padding:28px 0; text-align:center; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:middle; }
  th { color:var(--muted); font-weight:600; font-size:12px; }
  .bar-track { background:#21262d; height:8px; border-radius:999px; overflow:hidden; min-width:90px; }
  .bar-fill { height:100%; background:var(--good); }
  .verdict-BLESSED { color:var(--good); font-weight:600; }
  .verdict-REJECTED { color:var(--bad); font-weight:600; }
  .verdict-BASELINE { color:var(--accent); font-weight:600; }
  .two-col { display:grid; grid-template-columns:repeat(auto-fit,minmax(400px,1fr)); gap:12px; }
  pre.logs { margin:0; max-height:300px; overflow:auto; white-space:pre-wrap; word-break:break-word;
             font:12px/1.45 ui-monospace,SFMono-Regular,Consolas,monospace; color:#c9d1d9; }
  .empty { color:var(--muted); font-size:12px; padding:10px 0; }
  .err { color:var(--bad); font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>SpaceLang Run 03 Monitor</h1>
  <label class="meta">Run <select id="runSelect"><option value="">(loading)</option></select></label>
  <span id="stageBadge" class="badge stage">-</span>
  <span id="statusBadge" class="badge">-</span>
  <span id="profileMeta" class="meta">-</span>
  <span id="updateMeta" class="meta"></span>
</header>
<main>
  <section class="progress-wrap">
    <div class="progress-label">
      <strong id="progressTitle">Waiting for training status…</strong>
      <span id="progressDetail" class="meta"></span>
    </div>
    <div class="progress-track"><div id="progressFill" class="progress-fill"></div></div>
    <div id="taskMeta" class="meta" style="margin-top:7px"></div>
  </section>

  <section class="grid" id="charts">
    <div class="card"><h2>Loss</h2><div id="chart-loss"></div></div>
    <div class="card"><h2>Learning Rate</h2><div id="chart-lr"></div></div>
    <div class="card"><h2>Grad Norm</h2><div id="chart-grad"></div></div>
    <div class="card"><h2>Tokens / sec</h2><div id="chart-tps"></div></div>
    <div class="card"><h2>GPU VRAM (GB)</h2><div id="chart-vram"></div></div>
  </section>

  <section class="card" style="margin-bottom:16px">
    <h2>Eval Scorecard</h2>
    <div id="evalSummary" class="empty">No eval report yet.</div>
    <div style="overflow-x:auto"><table id="evalTable"></table></div>
  </section>

  <section class="two-col">
    <div class="card"><h2>ReST^EM Rollouts</h2><div id="rolloutBox" class="empty">No ReST^EM progress yet.</div></div>
    <div class="card"><h2>Recent Log Events</h2><pre id="logBox" class="logs">Waiting for logs…</pre></div>
  </section>
</main>
<script>
(function () {
  "use strict";
  var state = { run: "", telemetry: [], report: null, timer: null };
  var scoreKeys = ["spacelang_overall","mirror_sync","spacelang_codegen","error_repair","general_python_canary","spacelang_qa_canary","think_leak_rate"];

  function $(id) { return document.getElementById(id); }
  function qs(run) { return run ? ("?run=" + encodeURIComponent(run)) : ""; }
  function fmtPct(v) { return (typeof v === "number" && isFinite(v)) ? (v * 100).toFixed(1) + "%" : "-"; }
  function fmtNum(v, d) { return (typeof v === "number" && isFinite(v)) ? v.toFixed(d === undefined ? 3 : d) : "-"; }
  function fmtDur(s) {
    if (typeof s !== "number" || !isFinite(s) || s < 0) return "-";
    var sec = Math.round(s), h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), r = sec % 60;
    if (h > 0) return h + "h " + String(m).padStart(2, "0") + "m";
    if (m > 0) return m + "m " + String(r).padStart(2, "0") + "s";
    return r + "s";
  }
  function getJSON(url) {
    return fetch(url, { cache: "no-store" }).then(function (res) {
      if (!res.ok) throw new Error("HTTP " + res.status);
      return res.json();
    });
  }

  function pointsFor(records, key) {
    var pts = [];
    for (var i = 0; i < records.length; i++) {
      var v = records[i][key];
      if (typeof v === "number" && isFinite(v)) pts.push({ x: Number(records[i].step || i), y: v });
    }
    return pts;
  }

  function el(tag, attrs, text) {
    var node = document.createElement(tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        if (k === "className") node.className = attrs[k];
        else node.setAttribute(k, attrs[k]);
      });
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs, text) {
    var node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      Object.keys(attrs).forEach(function (k) {
        node.setAttribute(k, String(attrs[k]));
      });
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function drawChart(containerId, records, series, opts) {
    opts = opts || {};
    var host = $(containerId);
    if (!host) return;
    var allPts = [];
    for (var s = 0; s < series.length; s++) allPts = allPts.concat(pointsFor(records, series[s].key));
    if (allPts.length === 0) {
      host.replaceChildren(el("div", { className: "chart-empty" }, "Waiting for telemetry\u2026"));
      return;
    }
    var W = 360, H = 150, L = 46, R = 8, T = 8, B = 20;
    var xs = allPts.map(function (p) { return p.x; });
    var ys = allPts.map(function (p) { return p.y; });
    var xmin = Math.min.apply(null, xs), xmax = Math.max.apply(null, xs);
    var ymin = Math.min.apply(null, ys), ymax = Math.max.apply(null, ys);
    if (xmax === xmin) xmax = xmin + 1;
    if (ymax === ymin) { ymax = ymin + 1; ymin = ymin - 1; }
    if (opts.zeroFloor && ymin > 0) ymin = 0;
    var pad = (ymax - ymin) * 0.08; ymin -= pad; ymax += pad;
    function px(x) { return L + (x - xmin) / (xmax - xmin) * (W - L - R); }
    function py(y) { return T + (1 - (y - ymin) / (ymax - ymin)) * (H - T - B); }

    var svg = svgEl("svg", {
      class: "chart",
      viewBox: "0 0 " + W + " " + H,
      preserveAspectRatio: "none",
      role: "img"
    });
    for (var g = 0; g <= 3; g++) {
      var gy = T + (g / 3) * (H - T - B);
      var val = ymax - (g / 3) * (ymax - ymin);
      svg.appendChild(svgEl("line", {
        x1: L,
        y1: gy.toFixed(1),
        x2: W - R,
        y2: gy.toFixed(1),
        stroke: "#30363d",
        "stroke-width": "0.6"
      }));
      svg.appendChild(svgEl("text", {
        x: L - 4,
        y: (gy + 3).toFixed(1),
        fill: "#8b949e",
        "font-size": "8.5",
        "text-anchor": "end"
      }, opts.fmt ? opts.fmt(val) : val.toPrecision(3)));
    }
    svg.appendChild(svgEl("text", {
      x: W - R,
      y: H - 3,
      fill: "#8b949e",
      "font-size": "8.5",
      "text-anchor": "end"
    }, "step " + xmax));
    for (var j = 0; j < series.length; j++) {
      var pts = pointsFor(records, series[j].key);
      if (!pts.length) continue;
      var d = pts.map(function (p, i) { return (i === 0 ? "M" : "L") + px(p.x).toFixed(1) + " " + py(p.y).toFixed(1); }).join(" ");
      svg.appendChild(svgEl("path", {
        d: d,
        fill: "none",
        stroke: series[j].color,
        "stroke-width": "1.6",
        "stroke-linejoin": "round",
        "stroke-linecap": "round"
      }));
    }
    host.replaceChildren(svg);
  }

  function renderCharts(records) {
    state.telemetry = records;
    drawChart("chart-loss", records, [{ key: "loss", color: "#58a6ff" }], { fmt: function (v) { return v.toFixed(2); } });
    drawChart("chart-lr", records, [{ key: "learning_rate", color: "#bc8cff" }], { fmt: function (v) { return v.toExponential(1); } });
    drawChart("chart-grad", records, [{ key: "grad_norm", color: "#d29922" }], { fmt: function (v) { return v.toFixed(2); } });
    drawChart("chart-tps", records, [{ key: "approx_tokens_per_sec", color: "#3fb950" }], { zeroFloor: true, fmt: function (v) { return (v >= 1000 ? (v / 1000).toFixed(1) + "k" : v.toFixed(0)); } });
    drawChart("chart-vram", records, [
      { key: "vram_alloc_gb", color: "#58a6ff" },
      { key: "vram_reserved_gb", color: "#f778ba" }
    ], { zeroFloor: true, fmt: function (v) { return v.toFixed(1); } });
  }

  function renderStatus(st) {
    var stage = st.current_stage || st.stage || "-";
    $("stageBadge").textContent = stage;
    var sb = $("statusBadge"); sb.textContent = st.status || "unknown";
    sb.className = "badge " + (st.status || "");
    var gp = st.gpu_profile || (st.hardware_profile && st.hardware_profile.name) || "-";
    $("profileMeta").textContent = "GPU: " + gp + "  |  " + (st.precision || "-") + (st.load_in_4bit ? "  |  4-bit" : "");
    $("updateMeta").textContent = st.updated_at ? ("updated " + st.updated_at) : "";
    var pct = typeof st.progress_percent === "number" ? st.progress_percent : 0;
    $("progressFill").style.width = Math.max(0, Math.min(100, pct)) + "%";
    $("progressTitle").textContent = stage !== "-" ? ("Stage: " + stage) : "Waiting for training status…";
    var detail = "";
    if (st.max_steps) detail = "step " + st.step + " / " + st.max_steps + " (" + pct.toFixed(1) + "%)";
    else if (st.step) detail = "step " + st.step;
    if (st.epoch !== null && st.epoch !== undefined) detail += "  |  epoch " + Number(st.epoch).toFixed(2);
    if (st.eta_seconds !== null && st.eta_seconds !== undefined) detail += "  |  ETA " + fmtDur(st.eta_seconds);
    $("progressDetail").textContent = detail;
    var task = [];
    if (st.active_pid) task.push("PID " + st.active_pid);
    if (st.active_command) task.push(Array.isArray(st.active_command) ? st.active_command.join(" ") : String(st.active_command));
    if (st.gguf_path) task.push("GGUF: " + st.gguf_path);
    if (st.eval_report_path) task.push("Eval: " + st.eval_report_path);
    $("taskMeta").textContent = task.join("  |  ");
    renderRollout(st.rest_em);
  }

  function renderRollout(r) {
    var box = $("rolloutBox");
    if (!r) {
      box.replaceChildren(el("div", { className: "empty" }, "No ReST^EM progress yet."));
      return;
    }
    var frag = document.createDocumentFragment();
    var head = el("div");
    head.appendChild(el("strong", null, "Round " + String(r.round)));
    head.appendChild(document.createTextNode(" \u2014 " + String(r.completed_prompts) + " prompt rollouts checkpointed"));
    frag.appendChild(head);
    if (r.stats) {
      var s = r.stats;
      var meta = el("div", { className: "meta" },
        "prompts_sampled: " + String(s.prompts_sampled) +
        " | solved: " + String(s.prompts_solved) + " (" + fmtPct(s.solve_rate) + ")" +
        " | verified_winners: " + String(s.verified_winners) +
        " | anchor_rows: " + String(s.anchor_rows_mixed) +
        " | OOM recoveries: " + String(s.oom_recoveries)
      );
      meta.style.marginTop = "6px";
      frag.appendChild(meta);
    }
    box.replaceChildren(frag);
  }

  function renderEvals(reports) {
    var summary = $("evalSummary"), table = $("evalTable");
    if (!reports || !reports.length) {
      summary.replaceChildren(el("div", { className: "empty" }, "No eval report yet."));
      table.replaceChildren();
      state.report = null;
      return;
    }
    state.report = reports[0];
    var frag = document.createDocumentFragment();
    var headRow = el("tr");
    headRow.appendChild(el("th", null, "Report"));
    headRow.appendChild(el("th", null, "Verdict"));
    for (var h = 0; h < scoreKeys.length; h++) {
      headRow.appendChild(el("th", null, scoreKeys[h]));
    }
    frag.appendChild(headRow);

    reports.forEach(function (r) {
      var tr = el("tr");
      var repTd = el("td");
      repTd.appendChild(el("strong", null, r.stage || "-"));
      repTd.appendChild(el("br"));
      repTd.appendChild(el("span", { className: "meta" }, r.name || ""));
      tr.appendChild(repTd);

      var verdictStr = String(r.verdict || "");
      var verdictClass = (verdictStr === "BLESSED" || verdictStr === "REJECTED" || verdictStr === "BASELINE")
        ? ("verdict-" + verdictStr)
        : "";
      tr.appendChild(el("td", verdictClass ? { className: verdictClass } : null, verdictStr || "-"));

      for (var i = 0; i < scoreKeys.length; i++) {
        var k = scoreKeys[i], v = r[k];
        var td = el("td");
        if (typeof v === "number" && isFinite(v)) {
          var pct = Math.max(0, Math.min(100, v * 100));
          td.appendChild(el("div", null, fmtPct(v)));
          var track = el("div", { className: "bar-track" });
          var fill = el("div", { className: "bar-fill" });
          fill.style.width = pct.toFixed(1) + "%";
          fill.style.background = (k === "think_leak_rate" ? (v > 0.01 ? "#f85149" : "#3fb950") : "#3fb950");
          track.appendChild(fill);
          td.appendChild(track);
        } else {
          td.textContent = "-";
        }
        tr.appendChild(td);
      }
      frag.appendChild(tr);
    });
    table.replaceChildren(frag);

    var latest = reports[0];
    var line = el("div", { className: "meta" },
      "Latest: " + (latest.stage || "-") +
      " | verdict " + (latest.verdict || "-") +
      " | " + (latest.adapter || latest.model || "") +
      (latest.reasons && latest.reasons.length ? " | " + latest.reasons.join("; ") : "")
    );
    summary.replaceChildren(line);
  }

  function renderLogs(logs) {
    var box = $("logBox");
    var lines = (logs && logs.lines) || [];
    if (!lines.length) { box.textContent = "No log files yet…"; return; }
    box.textContent = lines.map(function (e) { return "[" + e.source + "] " + e.text; }).join("\n");
    box.scrollTop = box.scrollHeight;
  }

  function refresh() {
    var q = qs(state.run);
    return Promise.all([
      getJSON("/api/status" + q),
      getJSON("/api/telemetry" + q + (q ? "&" : "?") + "limit=2000"),
      getJSON("/api/evals" + q),
      getJSON("/api/logs" + q + (q ? "&" : "?") + "limit=120")
    ]).then(function (all) {
      renderStatus(all[0]);
      renderCharts(all[1].records || []);
      renderEvals(all[2].reports || []);
      renderLogs(all[3]);
    }).catch(function (err) {
      $("updateMeta").textContent = "refresh error: " + err.message;
    });
  }

  function loadRuns() {
    return getJSON("/api/runs").then(function (data) {
      var sel = $("runSelect"), runs = data.runs || [];
      sel.replaceChildren();
      if (!runs.length) {
        var opt = document.createElement("option"); opt.value = ""; opt.textContent = "(no runs)"; sel.appendChild(opt);
      }
      runs.forEach(function (r) {
        var o = document.createElement("option");
        o.value = r.name;
        o.textContent = r.name + "  [" + (r.current_stage || r.status || "-") + "]";
        sel.appendChild(o);
      });
      var urlRun = new URLSearchParams(window.location.search).get("run");
      var pick = (urlRun && runs.some(function (r) { return r.name === urlRun; })) ? urlRun : (data.default || (runs[0] && runs[0].name) || "");
      sel.value = pick;
      state.run = pick;
      sel.onchange = function () { state.run = sel.value; refresh(); };
    }).catch(function () {});
  }

  loadRuns().then(refresh);
  state.timer = setInterval(function () { refresh(); }, 2500);
  setInterval(function () { loadRuns(); }, 15000);
})();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpaceLang Run 03 live training monitor server")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run-dir", type=Path, default=None, help="Single run directory (contains run_status.json)")
    group.add_argument("--runs-root", type=Path, default=None, help="Directory containing multiple run dirs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--log-level", default="warning")
    args = parser.parse_args(argv)

    run_dir = args.run_dir
    runs_root = args.runs_root
    if run_dir is None and runs_root is None:
        runs_root = Path("runs")

    try:
        import uvicorn  # type: ignore[import-not-found]
    except ImportError:
        print(
            "Error: uvicorn is required for monitor_server.py (pip install 'starlette>=0.37' 'uvicorn>=0.30').",
            file=sys.stderr,
        )
        return 2

    try:
        app = create_app(run_dir=run_dir, runs_root=runs_root)
    except ImportError:
        print(
            "Error: starlette is required for monitor_server.py (pip install 'starlette>=0.37' 'uvicorn>=0.30').",
            file=sys.stderr,
        )
        return 2

    target = str(run_dir) if run_dir is not None else str(runs_root)
    access = detect_monitor_access_info(args.host, args.port)
    print(f"[monitor] Serving {target} (Ctrl+C to stop)", file=sys.stderr, flush=True)
    print(f"[monitor] Local URL: {access['local_url']}", file=sys.stderr, flush=True)
    if access.get("jupyterhub_proxy_url"):
        print(f"[monitor] JupyterHub proxy URL: {access['jupyterhub_proxy_url']}", file=sys.stderr, flush=True)
    if access.get("colab_proxy_expr"):
        print(f"[monitor] Colab proxy: {access['colab_proxy_js']}", file=sys.stderr, flush=True)
    print(f"[monitor] SSH tunnel: {access['ssh_tunnel']}", file=sys.stderr, flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
