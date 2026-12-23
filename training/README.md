# SpaceLang `Qwen3.5-4B` Training Pipeline

Self-contained, reproducible training, verification, gating, and `Q4_K_M` GGUF export pipeline for SpaceLang's local 4B assistant (`OPT_SP` Studio diff sync, `.spasm -> Python` decompilation, SpaceLang Python/`.spasm` generation, natural-language Q&A, and compiler/counterexample repair).

This directory is isolated from SpaceLang's core runtime and PyPI package (`pyproject.toml` stays zero-runtime-dependency, excludes `training/**` from sdist).

---

## Architecture Highlights

- **Base Model & LoRA Hygiene**: Fine-tunes `unsloth/Qwen3.5-4B` on the **language backbone only** (`resolve_qwen35_language_target_modules()` strictly excludes `vision_tower` / `visual` / `merger` / `mmproj` / `embed_tokens` / `lm_head`). Uses **BF16 LoRA on >= 24 GB GPUs** (L4 / A100 / G4) and **4-bit QLoRA on low/mid-VRAM GPUs** (T4 16 GB FP16, RTX 4060 8 GB), selected by GPU profile and `--load-in-4bit auto|true|false`.
- **GPU Profiles**:
  | Profile | Auto-detect VRAM | Precision | Seq len | Micro-batch x accum | LoRA | ReST^EM batch | Eval batch |
  |---|---|---|---|---|---|---|---|
  | `l4-24gb` | 18-34 GB | BF16 LoRA | 4096 | 2 x 8 | r=32, alpha=64 | 2 | 4 |
  | `t4-16gb` | 14-18 GB | 4-bit QLoRA (FP16) | 4096 | 1 x 16 | r=32, alpha=64 | 2 | 2 |
  | `rtx4060-8gb` | 7-11 GB | 4-bit QLoRA (BF16 on Ada) | 1536 | 1 x 16 | r=16, alpha=32 | 1 | 1 |
  | `a100-40gb` / `a100-80gb` / `g4-96gb` | >= 34 / 70 / 90 GB | BF16 LoRA | 8192 | 4-8 x 2-4 | r=32-64 | 4-8 | 8-16 |
- **4-bit QLoRA -> GGUF Merge Path**: LoRA adapter weights are precision-independent, so `export_gguf.py` always merges the adapter into a **16-bit base model** (`load_in_4bit=False`; FP16 on T4, BF16 elsewhere) and then converts/quantizes to `SpaceLang-Qwen3.5-4B.Q4_K_M.gguf`. BF16-LoRA and 4-bit-QLoRA adapters share the exact same merge path; training precision affects only training VRAM. On an 8 GB RTX 4060, prefer exporting on a T4/L4/Colab or a >= 16 GB machine.
- **Zero Train/Serve Skew**:
  - Directly imports `spacelang.opt_sp.llm_proxy` prompt builders (`build_messages`, `_build_repair_feedback`, `chat_system_prompt`, `generated_core_reference`).
  - Enforces `enable_thinking=False` across dataset formatting, SFT, ReST^EM, GRPO, `eval_gate.py`, and `llama-server` verification.
  - Generated QA prompts stay inside a 4096-token SFT window (`full_live` folded into `core_ref` with an 11,500-char prompt budget).
- **Wave 2 BinOp Coverage**: `training/gen_qa.py` derives binary `OP` coverage from `spacelang.ir.BINOP_SPECS` (`1..34`, including in-place `OP 23..34`); fast anti-drift tests keep generated QA, embedded prompts, and `training/eval_golden.jsonl` aligned with the current compiler.
- **Lossless Hardware Efficiency (Run 03)**:
  - GPU setup (`colab_train.ipynb` + `run03_deploy.py --install-deps`) best-effort installs prebuilt `causal-conv1d` / `flash-linear-attention` (`fla`) wheels on Ampere/Hopper/Blackwell CUDA runtimes and falls back cleanly on Turing T4 / CPU; active kernel availability is logged and stored in `train_config.json`.
  - `train_sft.py` defaults `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (respecting user overrides), enables TF32 on Ampere+ BF16 GPUs (`--no-tf32` disables), pads the collator to multiples of `64` (`--pad-to-multiple-of`), enables `dataloader_persistent_workers` when workers > 0, unlocks `bs=32, grad_accum=1` probing on `>= 90 GB` GPUs (G4 96 GB), auto-sizes `per_device_eval_batch_size` upward, stages checkpoints on local NVMe with non-blocking background sync to Drive/network output dirs (flushed at end/signals), and offers `--profile-steps N` to write `cuda_profile_top15.json`.
  - `train_grpo.py` supports `--rollout-backend auto|vllm|hf` (vLLM when installed/compatible, clean GPU release before re-SFT, transparent HF `model.generate()` fallback) and overlaps GPU rollout generation with the multi-process C++20 `SafeCppVM` verifier while preserving deterministic resume order and exact rewards.
- **Curated QA Protection**: At 500k scale, `build_dataset.py` keeps **100% of surviving `custom_qa` and `doc_qa` rows** first (up to the grounded quota) and fills remaining `spacelang_qa` slots randomly from scalable Tier B `context_qa_*` rows, while still capping Tier C `general_chat_replay` at `--max-chat-replay-share 0.15`.
- **Process-Isolated C++20 Verifier (`training/verifier.py`)**: Wraps SpaceLang's native `SafeCppVM` inside worker processes with hard per-task timeouts and gracefully falls back to pure Python when native extensions are unavailable.
- **Native Codec Fast Path (`_spacelang_cpp`)**: Stage A generation (`gen_synthetic.py`, `gen_qa.py`, `build_dataset.py`, `verifier.py`) automatically uses the C++20 `.sp`/`.spasm` codec and annotation stripper when the native extension is built, with transparent pure-Python fallback and unchanged generated dataset bytes/hashes (`tests/test_codec_native_parity.py`).
- **Anti-Contamination Guard (`training/build_dataset.py`)**: Drops any training example colliding with the held-out `training/eval_golden.jsonl` via AST hash, canonical `.spasm` hash, question normalization, and banded MinHash 5-gram Jaccard filtering.
- **One-Click Run 03 Orchestrator (`training/run03_deploy.py`)**: Resumable `dataprep -> pretokenize -> sft -> rest_em -> eval -> export` pipeline with `run_status.json`, native extension bootstrap (graceful fallback), and an integrated live monitor.
- **Live Monitor (`training/monitor_server.py`)**: Standalone Starlette + Uvicorn dashboard (single self-contained HTML/CSS/JS page, inline SVG charts, no Node build). Reads `run_status.json`, `sft/telemetry.jsonl`, `sft/trainer_state.json`, `eval_report*.json`, and `rest_em/rest_em_round*_rollouts.jsonl`. Works on a Linux server (SSH tunnel), local PC, or Colab port proxy.

---

## Run 03 Quick Starts

Both notebooks and `run03_deploy.py` are **environment-adaptive**: they reuse an existing checkout,
pick the right persistent workspace root, and print the right monitor access URL automatically.

| Runtime | Existing checkout | Workspace root (`<work_root>`) | Monitor access |
|---|---|---|---|
| Google Colab (Drive mounted) | reused, else `/content/spacelang` | Drive `spacelang-training/` | `google.colab.kernel.proxyPort(8765)` |
| Colab without Drive | reused, else `/content/spacelang` | `<repo_root>/training/runs` | Colab proxy + local URL |
| University JupyterHub / JupyterLab (T4) | walked from cwd/parents, else `./spacelang` | `<repo_root>/training/runs` (visible beside notebooks) | `<JUPYTERHUB_SERVICE_PREFIX>proxy/8765/` + local + SSH tunnel |
| Kaggle notebook | walked from cwd/parents, else `/kaggle/working/spacelang` | `/kaggle/working/spacelang-training` | local URL + SSH tunnel |
| Headless Linux SSH / local PC | walked from cwd/parents, else `./spacelang` | `<repo_root>/training/runs` (or read-only fallback `~/spacelang-training`) | `http://127.0.0.1:8765` + `ssh -L` tunnel |

`SPACELANG_WORK_ROOT=/custom/path` overrides `<work_root>` everywhere. Shared layout for Stage A,
Stage B, and the CLI:

```text
<work_root>/<RUN_NAME>/data_cache/{dataset,aot_pretokenized,custom_qa,*.jsonl}
<work_root>/<RUN_NAME>/{sft,rest_em,eval,export,logs,run_status.json,blessed_baseline.json}
```

### A. Headless Linux SSH Server (one command after `git clone`)

```bash
git clone --branch feat/training-pipeline https://github.com/DwwLSM/spacelang.git
cd spacelang

# Auto-detects t4-16gb (4-bit QLoRA, FP16, seq 4096), bootstraps deps/native VM,
# runs dataprep -> pretokenize -> sft -> rest_em -> eval -> export, and serves the monitor.
bash scripts/run03.sh --work-dir runs/run03 --install-deps --monitor
```

Resume interrupted runs, drop in custom QA files, reuse a prior baseline, and optionally push the GGUF:

```bash
bash scripts/run03.sh --work-dir runs/run03 --resume --monitor \
  --custom-qa-dir /data/custom_qa \
  --baseline /data/prev_run/blessed_baseline.json \
  --push-hf dawenwenL/spacelang-qwen3.5-4b-gguf
```

- `--custom-qa-dir <dir>` auto-globs `*.jsonl` and passes them via `build_dataset.py --qa-inputs`.
- `--baseline <path>` optionally points to an existing baseline from an earlier run (default:
  `<work_dir>/blessed_baseline.json`). `eval_gate.py` evaluates against it and records
  `verdict: "BLESSED"` when the candidate beats it.
- **Fresh-run export:** if the selected Stage 1 report verdict is `"BASELINE"` (no prior baseline),
  the orchestrator omits `--require-blessed` so the first `SpaceLang-Qwen3.5-4B.Q4_K_M.gguf` exports
  cleanly and seeds `blessed_baseline.json`; once `"BLESSED"`, `--require-blessed` stays enabled for
  strict regression gating. `export_gguf.py --require-blessed` remains strict (`"BLESSED"` only)
  when explicitly requested (CI/release gating).
- Monitor URL: `http://127.0.0.1:8765`; from your laptop create the tunnel it prints:
  `ssh -L 8765:127.0.0.1:8765 <user>@<server>`
- Dry-run the exact stage commands without touching GPU/network:
  `python3 training/run03_deploy.py --dry-run --gpu-profile t4-16gb --monitor`
- Single stage (e.g. only export after a blessed eval report):
  `python3 training/run03_deploy.py --stage export --work-dir runs/run03 --resume`
- Run03 baked defaults: mix `38,24,18,14,6`, `--max-chat-replay-share 0.15`, corrected SFT
  schedule `--effective-batch-size 32 --epochs 1.0 --lr 8.47200615386e-05
  --save-steps 500 --eval-steps 500 --eval-max-samples 0 --save-total-limit 8
  --max-eval-checkpoints 6 --resume-from-checkpoint auto` (~19,026 optimizer steps on the
  608,823-row Run 03 train set), AOT Arrow cache via `--pretokenized-dir` (`--aot-schedule on`
  on >= 24 GB, `off` on <= 16 GB), ReST^EM with `--resume-rollouts --run-sft`, export
  `--quant Q4_K_M`.
- **Before changing batch size on an existing run:** stop any old SFT process and archive/move
  `<work_dir>/sft` (e.g. `mv training/runs/run03/sft training/runs/run03/sft_batch16_archive`);
  `train_sft.py` preserves `effective_batch_size` from prior `train_config.json` on resume, so
  both `run03_deploy.py` and `colab_train.ipynb` now refuse mismatched prior batch-16 metadata
  and `training/runs/run03/data_cache/` stays intact.

### B. University JupyterHub / JupyterLab (T4 GPU notebook)

1. Open the repo's `training/colab_dataprep_cpu.ipynb` on a CPU notebook (or the same T4 notebook
   server) and run all cells. It detects JupyterHub, **reuses the existing checkout**, and writes
   under `<repo_root>/training/runs/run03/` so files are visible beside the notebooks in the file
   browser (no Google Drive required).
2. Open `training/colab_train.ipynb` on the T4 runtime and run all cells. It reads the same
   `training/runs/run03/data_cache/dataset` + `aot_pretokenized` (auto-selects `t4-16gb`:
   4-bit QLoRA, FP16, seq 4096), updates `run_status.json` at every stage, and launches the optional
   monitor cell printing the **jupyter-server-proxy** URL `<JUPYTERHUB_SERVICE_PREFIX>proxy/8765/`
   alongside the local URL and SSH tunnel.
3. If `jupyter-server-proxy` is unavailable, use the printed local URL via SSH tunnel, or set
   `SPACELANG_WORK_ROOT` to a shared path if multiple notebook servers should share artifacts.

> Stop any Jupyter kernel monitor cell after training (restart the kernel or terminate
> `monitor_proc`) when finished. `run_status.json` makes the dashboard show the same stage badges
> for notebook runs and CLI runs.

### C. Google Colab Two-Stage Workflow (CPU -> T4 / L4 / A100)

1. **Stage A — `training/colab_dataprep_cpu.ipynb`** on a **free Colab CPU runtime** (0 GPU units):
   detects Colab + Drive, reuses/clones the repo, collects/synthesizes data, runs `gen_qa.py`,
   optionally ingests `<run_dir>/data_cache/custom_qa/*.jsonl` via `--qa-inputs`, builds the
   `38,24,18,14,6` dataset, and runs `pretokenize.py` into Drive-persisted Arrow caches
   (`max4096` and `max8192`). It updates `run_status.json`/logs as stages run.
2. **Stage B — `training/colab_train.ipynb`** on a **T4 / L4 / A100 GPU runtime**:
   mounts Drive, picks the shared workspace (Drive if mounted, else `training/runs`), auto-detects
   `t4-16gb` / `l4-24gb` / `a100-40gb`, runs Run 03 SFT (LR = `pi * phi / 6 * 1e-4`) +
   ReST^EM + gated `SpaceLang-Qwen3.5-4B.Q4_K_M.gguf` export with conditional
   `--require-blessed`, and has an optional monitor cell that prints the Colab port-proxy URL via
   `detect_monitor_access_info()`.
3. Set `AUTO_DISCONNECT_AT_END = True` in Stage B's config cell for unattended overnight runs so
   Colab releases the GPU immediately after finishing.

### D. Local RTX 4060 (8 GB) — Smoke Test & Lightweight LoRA

`--gpu-profile auto` selects `rtx4060-8gb` (4-bit QLoRA, BF16 on Ada, `max_seq_length=1536`,
micro-batch 1 x grad-accum 16, `lora_r=16`, `lora_alpha=32`, ReST^EM batch 1, eval batch 1).
On local Windows/Linux the notebooks use `<repo_root>/training/runs/run03/` (visible beside the
notebooks). A reduced-scale smoke run:

```bash
python training/run03_deploy.py --gpu-profile rtx4060-8gb \
  --work-dir runs/run03_smoke --monitor \
  --collect-limit 500 --replay-limit 500 --synthetic-limit 2000 --epochs 0.1 --max-steps 20
```

Or run only a tiny SFT after data prep/pretokenize exist:

```bash
python training/run03_deploy.py --stage sft --gpu-profile rtx4060-8gb \
  --work-dir runs/run03_smoke --max-steps 20 --dry-run   # inspect first, then drop --dry-run
```

> The 8 GB card is intended for smoke tests / lightweight LoRA training. GGUF merge loads the base
> model in 16-bit for a clean merge, so run the final export on a T4/L4/Colab (or any >= 16 GB GPU).

---

## Directory Layout

| File | Purpose |
|---|---|
| `common.py` | Hardware profiles (`t4-16gb`, `rtx4060-8gb`, `l4-24gb`, `a100-40/80gb`, `g4-96gb`, `cpu`), `resolve_load_in_4bit`, `detect_runtime_environment()` / `training_run_paths()` / `update_run_status()` (adaptive repo root + shared workspace + live status), Qwen3.5 language-only LoRA resolver, `enable_thinking=False` template helper, hashes, MinHash dedup |
| `collect_python.py` | Streaming HF / `--local-dir` Python collector + `pyfront` normalizer + C++20 verification + replay/chat_replay modes |
| `gen_synthetic.py` | Deterministic SpaceLang AST synthesizer + semantic/forbidden mutator emitting `llm_proxy` multi-task conversations |
| `gen_qa.py` | Grounded `spacelang_qa` generator: Tier A `doc_qa` (ISA/docs, protected from dilution) + Tier B `context_qa_*` over collected programs (prompt budget capped for 4096-token SFT) |
| `build_dataset.py` | Applies golden-set leak filter, within-pool dedup, 5-bucket `38,24,18,14,6` mixer, `custom_qa`/`doc_qa` priority survival, Tier C cap, stratified train/val export, HF push/pull |
| `pretokenize.py` | Stage I zero-torch CPU AOT pretokenizer producing Arrow datasets + manifest for `--pretokenized-dir` |
| `train_sft.py` | Unsloth SFT trainer (BF16 LoRA / 4-bit QLoRA, assistant-only loss, AOT cache, Strategy C `--aot-schedule`, `--load-in-4bit auto\|true\|false`, `--report-to none\|wandb\|tensorboard`, `--no-tf32`, `--pad-to-multiple-of 64`, `--profile-steps N`, `--no-local-first-checkpoints`, `telemetry.jsonl`, checkpoint resume & eval selection) |
| `train_grpo.py` | Post-SFT refinement: `--mode rest-em` (length-bucketed, OOM-recoverable, resumable rollouts, `--rollout-backend auto\|vllm\|hf`, overlapped GPU-generate/CPU-verify, optional `--run-sft`) and `--mode grpo` (online Dr. GRPO); both honor `--load-in-4bit` |
| `eval_gate.py` | TFX-style Blessing Gate (`--backend unsloth\|hf\|openai\|mock`), weights unchanged for Run 01/Run 2.1 comparability |
| `export_gguf.py` | Two-stage gated `Q4_K_M` GGUF exporter: 16-bit LoRA merge (BF16 or 4-bit QLoRA adapters), live `llama-server` Stage 2 verification, Drive + private HF publisher, canonical `SpaceLang-Qwen3.5-4B.Q4_K_M.gguf` |
| `run03_deploy.py` | One-click resumable Run 03 orchestrator (`--stage`, `--resume`, `--dry-run`, `--bootstrap`, `--install-deps`, `--custom-qa-dir`, `--baseline`, `--monitor`, `--push-hf`); writes `run_status.json`; exports with `--require-blessed` only when Stage 1 verdict is `BLESSED` (fresh `BASELINE` exports seed `blessed_baseline.json`) |
| `monitor_server.py` | Standalone Starlette/Uvicorn live training dashboard: `/`, `/api/status`, `/api/telemetry`, `/api/evals`, `/api/logs`, `/api/runs`, `/api/stream` (SSE); `--run-dir` or `--runs-root`; `detect_monitor_access_info()` for Colab proxy / JupyterHub proxy / local + SSH |
| `../scripts/run03.sh` | Thin Linux launcher: `bash scripts/run03.sh --work-dir runs/run03 --monitor` |
| `colab_dataprep_cpu.ipynb` | Environment-adaptive Stage A (Colab CPU / JupyterHub / Kaggle / local): collect/synthesize/QA/build dataset + CPU AOT Arrow cache in the shared workspace |
| `colab_train.ipynb` | Environment-adaptive Stage B GPU: Run 03 SFT + ReST^EM + conditional-gate GGUF export + optional adaptive monitor cell; updates `run_status.json` live |
| `verifier.py` | Process-isolated C++20 `SafeCppVM` batch verifier & shaped reward scorer (`--smoke`) |
| `eval_golden.jsonl` | 136 curated, verifier-checked held-out tasks (120 original + 16 `spacelang_qa_canary`) |
| `requirements.txt` | Pinned Colab GPU stack + monitor (`starlette`, `uvicorn`) |

---

## Manual / Lower-Level Commands

```bash
# 0. Sanity-check native C++20 verifier
python training/verifier.py --smoke

# 1. Collect verifiable Python seeds + general-Python anti-forgetting replay
python training/collect_python.py --mode spacelang --limit 10000 --workers 8 --resume \
  --out training/data/collected_python.jsonl
python training/collect_python.py --mode replay --limit 10000 --resume \
  --out training/data/replay_python.jsonl

# 2. Generate compiler-reversed SpaceLang tasks + grounded Q&A
python training/gen_synthetic.py --collected training/data/collected_python.jsonl \
  --limit 50000 --workers 8 --seed 2026 --out training/data/synthetic_tasks.jsonl
python training/gen_qa.py --collected training/data/collected_python.jsonl \
  --out training/data/spacelang_qa.jsonl --seed 2026

# 3. Deduplicate, strip eval_golden.jsonl collisions, mix 38/24/18/14/6
python training/build_dataset.py \
  --inputs training/data/synthetic_tasks.jsonl training/data/replay_python.jsonl \
  --qa-inputs training/data/spacelang_qa.jsonl custom_qa/*.jsonl \
  --out-dir training/data/dataset_v1 --mix 38,24,18,14,6 --max-chat-replay-share 0.15

# 4. Stage I CPU AOT pretokenization
python training/pretokenize.py \
  --train-file training/data/dataset_v1/train.jsonl \
  --val-file training/data/dataset_v1/val.jsonl \
  --model unsloth/Qwen3.5-4B --out-dir training/data/dataset_v1/aot_pretokenized \
  --max-seq-length 4096

# 5. SFT (example: T4 16 GB, 4-bit QLoRA auto)
python training/train_sft.py --model unsloth/Qwen3.5-4B \
  --train-file training/data/dataset_v1/train.jsonl \
  --val-file training/data/dataset_v1/val.jsonl \
  --pretokenized-dir training/data/dataset_v1/aot_pretokenized \
  --output-dir training/outputs/sft_run03 --gpu-profile t4-16gb \
  --max-seq-length 4096 --load-in-4bit auto --aot-schedule off \
  --effective-batch-size 32 --epochs 1.0 --lr 8.47200615386e-05 \
  --save-steps 500 --eval-steps 500 --eval-max-samples 0 --save-total-limit 8 \
  --max-eval-checkpoints 6 --resume-from-checkpoint auto

# 6. ReST^EM refinement + clean re-SFT
python training/train_grpo.py --mode rest-em --model unsloth/Qwen3.5-4B \
  --adapter training/outputs/sft_run03/final_adapter \
  --prompts-file training/data/dataset_v1/train.jsonl \
  --sft-anchor training/data/dataset_v1/train.jsonl \
  --val-file training/data/dataset_v1/val.jsonl \
  --output-dir training/outputs/rest_em_run03 --gpu-profile t4-16gb \
  --resume-rollouts --run-sft --load-in-4bit auto

# 7. Stage 1 eval + gated GGUF export
python training/eval_gate.py --backend unsloth --model unsloth/Qwen3.5-4B \
  --adapter training/outputs/rest_em_run03/sft_after_rest_em_r1/final_adapter \
  --golden training/eval_golden.jsonl --stage bf16 \
  --out training/outputs/run03/eval_report.json
python training/export_gguf.py \
  --adapter training/outputs/rest_em_run03/sft_after_rest_em_r1/final_adapter \
  --eval-report training/outputs/run03/eval_report.json \
  --export-dir training/outputs/gguf_export --quant Q4_K_M
```

Optional Run 02+ API enrichment (not needed for Run 03):

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"
export OPENAI_API_KEY="sk-..."
python training/distill.py --input training/data/collected_python.jsonl \
  --out training/data/distilled_chat.jsonl --rpm 20 --limit 1000 --resume
```

External trackers (optional): add `--report-to wandb` or `--report-to tensorboard` to
`train_sft.py` and `train_grpo.py` (default `none`; the built-in `telemetry.jsonl` and monitor
work with no external dependency).

---

## Live Monitoring

```bash
# Single run
python training/monitor_server.py --run-dir runs/run03 --host 127.0.0.1 --port 8765
# Multiple runs (dropdown switcher)
python training/monitor_server.py --runs-root runs --host 0.0.0.0 --port 8765
```

From a local laptop browse `http://127.0.0.1:8765`; on a remote university server use
`ssh -L 8765:127.0.0.1:8765 <user>@<server>` and open the same local URL. On JupyterHub the monitor
prints the `jupyter-server-proxy` URL `<JUPYTERHUB_SERVICE_PREFIX>proxy/8765/`. On Colab start
inside the notebook and open the printed `google.colab.kernel.proxyPort(8765)` URL.

Endpoints: `/api/status` (stage, status, step/ETA, GPU profile + precision, artifact paths),
`/api/telemetry` (Loss / LR / grad-norm / tokens-per-sec / VRAM series), `/api/evals`
(scorecard for `spacelang_overall`, `mirror_sync`, `spacelang_codegen`, `error_repair`,
`general_python_canary`, `spacelang_qa_canary`, `think_leak_rate`), `/api/logs` (recent log tail),
`/api/runs`, and `/api/stream` (SSE every 2s; UI also polls every 2.5s).

---

## Storage & Artifact Boundaries

- **Git (`training/`)**: code, `requirements.txt`, `.gitignore`, `eval_golden.jsonl`, notebooks,
  `README.md`, and `scripts/run03.sh` only. Never commit datasets, checkpoints, `.gguf` weights, or
  API tokens.
- **Shared run directory** — CLI default `runs/run03/` (ignored by root `.gitignore`); notebooks
  non-Colab default `<repo_root>/training/runs/run03/`; Colab Drive default
  `spacelang-training/run03/`; Kaggle `/kaggle/working/spacelang-training/run03/`:
  - `data_cache/` — resumable raw JSONL (`collected_python.jsonl`, `replay_python.jsonl`, `synthetic_tasks.jsonl`, `spacelang_qa.jsonl`) + `dataset/` (`train.jsonl`, `val.jsonl`, `dataset_manifest.json`) + `aot_pretokenized/` (Arrow cache + `aot_manifest.json`) + `custom_qa/` (drop-in `*.jsonl`)
  - `sft/` — LoRA checkpoints, `train_config.json`, `telemetry.jsonl`, `final_adapter/`
  - `rest_em/` — rollout checkpoints, `rest_em_round1.jsonl`, `sft_after_rest_em_r1/`
  - `eval/` — Stage 1 `eval_report*.json`; `export/` — blessed GGUF + `release_manifest.json`
  - `logs/` — per-stage logs + `monitor.log`; `run_status.json` — unified live status; `blessed_baseline.json` — champion baseline
- **Hugging Face Hub (Private by default)**:
  - Model releases: `dawenwenL/spacelang-qwen3.5-4b-gguf` (`private=True`)
  - Cached datasets: `dawenwenL/spacelang-qwen3.5-4b-dataset` (`private=True`)

---

## Load the Blessed GGUF in SpaceLang `OPT_SP`

Once `export_gguf.py` reports `BLESSED` on both Stage 1 and Stage 2 (`Q4_K_M`), download
`SpaceLang-Qwen3.5-4B.Q4_K_M.gguf` from Drive or Hugging Face and launch `OPT_SP`:

```bash
spacelang-opt-sp --local-ai --local-ai-model /path/to/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf
```

Or persist it via environment variable:

```bash
export SPACELANG_LOCAL_AI_MODEL=/path/to/SpaceLang-Qwen3.5-4B.Q4_K_M.gguf
spacelang-opt-sp --local-ai
```
