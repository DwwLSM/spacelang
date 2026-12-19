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
- **Curated QA Protection**: At 500k scale, `build_dataset.py` keeps **100% of surviving `custom_qa` and `doc_qa` rows** first (up to the grounded quota) and fills remaining `spacelang_qa` slots randomly from scalable Tier B `context_qa_*` rows, while still capping Tier C `general_chat_replay` at `--max-chat-replay-share 0.15`.
- **Process-Isolated C++20 Verifier (`training/verifier.py`)**: Wraps SpaceLang's native `SafeCppVM` inside worker processes with hard per-task timeouts and gracefully falls back to pure Python when native extensions are unavailable.
- **Anti-Contamination Guard (`training/build_dataset.py`)**: Drops any training example colliding with the held-out `training/eval_golden.jsonl` via AST hash, canonical `.spasm` hash, question normalization, and banded MinHash 5-gram Jaccard filtering.
- **One-Click Run 03 Orchestrator (`training/run03_deploy.py`)**: Resumable `dataprep -> pretokenize -> sft -> rest_em -> eval -> export` pipeline with `run_status.json`, native extension bootstrap (graceful fallback), and an integrated live monitor.
- **Live Monitor (`training/monitor_server.py`)**: Standalone Starlette + Uvicorn dashboard (single self-contained HTML/CSS/JS page, inline SVG charts, no Node build). Reads `run_status.json`, `sft/telemetry.jsonl`, `sft/trainer_state.json`, `eval_report*.json`, and `rest_em/rest_em_round*_rollouts.jsonl`. Works on a Linux server (SSH tunnel), local PC, or Colab port proxy.

---

## Run 03 Quick Starts

### A. University T4 / Linux Server (one command after `git clone`)

```bash
git clone --branch feat/training-pipeline https://github.com/DwwLSM/spacelang.git
cd spacelang

# Auto-detects t4-16gb (4-bit QLoRA, FP16, seq 4096), bootstraps deps/native VM,
# runs dataprep -> pretokenize -> sft -> rest_em -> eval -> export, and serves the monitor.
bash scripts/run03.sh --work-dir runs/run03 --install-deps --monitor
```

Resume interrupted runs, drop in custom QA files from a directory, and optionally push the blessed GGUF:

```bash
bash scripts/run03.sh --work-dir runs/run03 --resume --monitor \
  --custom-qa-dir /data/custom_qa --push-hf dawenwenL/spacelang-qwen3.5-4b-gguf
```

- `--custom-qa-dir <dir>` auto-globs `*.jsonl` and passes them via `build_dataset.py --qa-inputs`.
- Monitor URL: `http://127.0.0.1:8765`; from your laptop create the tunnel it prints:
  `ssh -L 8765:127.0.0.1:8765 <user>@<server>`
- Dry-run the exact stage commands without touching GPU/network:
  `python3 training/run03_deploy.py --dry-run --gpu-profile t4-16gb --monitor`
- Single stage (e.g. only export after a blessed eval report):
  `python3 training/run03_deploy.py --stage export --work-dir runs/run03 --resume`
- Run03 baked defaults: mix `38,24,18,14,6`, `--max-chat-replay-share 0.15`, SFT LR
  `pi * ((1 + sqrt(5)) / 2) / 6 * 1e-4` (~`8.4720e-5`), AOT Arrow cache via
  `--pretokenized-dir` (`--aot-schedule on` on >= 24 GB, `off` on <= 16 GB), ReST^EM with
  `--resume-rollouts --run-sft`, export `--quant Q4_K_M`.
- If `<work_dir>/blessed_baseline.json` exists, it is used for Stage 1/2 gating; after a blessed
  export it is updated. On the first run without a baseline the gate still enforces hygiene
  checks (think-leak rate, canaries).

### B. Local RTX 4060 (8 GB) — Smoke Test & Lightweight LoRA

`--gpu-profile auto` selects `rtx4060-8gb` (4-bit QLoRA, BF16 on Ada, `max_seq_length=1536`,
micro-batch 1 x grad-accum 16, `lora_r=16`, `lora_alpha=32`, ReST^EM batch 1, eval batch 1).
A reduced-scale smoke run:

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

### C. Google Colab Two-Stage Workflow (CPU -> GPU)

1. **Stage A — `training/colab_dataprep_cpu.ipynb`** on a **free Colab CPU runtime** (0 GPU units):
   collects/synthesizes data, runs `gen_qa.py`, optionally ingests Drive `custom_qa/*.jsonl` via
   `--qa-inputs`, builds the `38,24,18,14,6` dataset, and runs `pretokenize.py` into
   Drive-persisted Arrow caches (`max4096` and `max8192`).
2. **Stage B — `training/colab_train.ipynb`** on a **T4 / L4 / A100 GPU runtime**:
   mounts the Drive dataset + matching Arrow cache, auto-detects
   `t4-16gb` / `l4-24gb` / `a100-40gb`, runs Run 03 SFT (LR = `pi * phi / 6 * 1e-4`) +
   ReST^EM + gated `SpaceLang-Qwen3.5-4B.Q4_K_M.gguf` export, with an optional cell that launches
   `monitor_server.py` and prints the Colab port-proxy URL.

> Set `AUTO_DISCONNECT_AT_END = True` in Stage B's config cell for unattended overnight runs so
> Colab releases the GPU immediately after finishing.

---

## Directory Layout

| File | Purpose |
|---|---|
| `common.py` | Hardware profiles (`t4-16gb`, `rtx4060-8gb`, `l4-24gb`, `a100-40/80gb`, `g4-96gb`, `cpu`), `resolve_load_in_4bit`, Qwen3.5 language-only LoRA resolver, `enable_thinking=False` template helper, hashes, MinHash dedup |
| `collect_python.py` | Streaming HF / `--local-dir` Python collector + `pyfront` normalizer + C++20 verification + replay/chat_replay modes |
| `gen_synthetic.py` | Deterministic SpaceLang AST synthesizer + semantic/forbidden mutator emitting `llm_proxy` multi-task conversations |
| `gen_qa.py` | Grounded `spacelang_qa` generator: Tier A `doc_qa` (ISA/docs, protected from dilution) + Tier B `context_qa_*` over collected programs (prompt budget capped for 4096-token SFT) |
| `build_dataset.py` | Applies golden-set leak filter, within-pool dedup, 5-bucket `38,24,18,14,6` mixer, `custom_qa`/`doc_qa` priority survival, Tier C cap, stratified train/val export, HF push/pull |
| `pretokenize.py` | Stage I zero-torch CPU AOT pretokenizer producing Arrow datasets + manifest for `--pretokenized-dir` |
| `train_sft.py` | Unsloth SFT trainer (BF16 LoRA / 4-bit QLoRA, assistant-only loss, AOT cache, Strategy C `--aot-schedule`, `--load-in-4bit auto\|true\|false`, `--report-to none\|wandb\|tensorboard`, `telemetry.jsonl`, checkpoint resume & eval selection) |
| `train_grpo.py` | Post-SFT refinement: `--mode rest-em` (length-bucketed, OOM-recoverable, resumable rollouts + optional `--run-sft`) and `--mode grpo` (online Dr. GRPO); both honor `--load-in-4bit` |
| `eval_gate.py` | TFX-style Blessing Gate (`--backend unsloth\|hf\|openai\|mock`), weights unchanged for Run 01/Run 2.1 comparability |
| `export_gguf.py` | Two-stage gated `Q4_K_M` GGUF exporter: 16-bit LoRA merge (BF16 or 4-bit QLoRA adapters), live `llama-server` Stage 2 verification, Drive + private HF publisher, canonical `SpaceLang-Qwen3.5-4B.Q4_K_M.gguf` |
| `run03_deploy.py` | One-click resumable Run 03 orchestrator (`--stage`, `--resume`, `--dry-run`, `--bootstrap`, `--install-deps`, `--custom-qa-dir`, `--monitor`, `--push-hf`); writes `run_status.json` |
| `monitor_server.py` | Standalone Starlette/Uvicorn live training dashboard: `/`, `/api/status`, `/api/telemetry`, `/api/evals`, `/api/logs`, `/api/runs`, `/api/stream` (SSE); `--run-dir` or `--runs-root` |
| `../scripts/run03.sh` | Thin Linux launcher: `bash scripts/run03.sh --work-dir runs/run03 --monitor` |
| `colab_dataprep_cpu.ipynb` | Colab CPU Stage A: collect/synthesize/QA/build dataset + CPU AOT Arrow cache on Drive |
| `colab_train.ipynb` | Colab GPU Stage B: Run 03 SFT + ReST^EM + gated GGUF export + optional monitor cell |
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
  --load-in-4bit auto --lr 8.472006153858766e-05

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
`ssh -L 8765:127.0.0.1:8765 <user>@<server>` and open the same local URL. On Colab start inside
the notebook and open the printed `google.colab.kernel.proxyPort(8765)` URL.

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
- **Run work directory (`runs/run03/` or Drive `runs/run03/`)**:
  - `data/` — resumable raw JSONL (`collected_python.jsonl`, `replay_python.jsonl`, `synthetic_tasks.jsonl`, `spacelang_qa.jsonl`)
  - `dataset/` — built `train.jsonl` / `val.jsonl` / `dataset_manifest.json`
  - `aot_pretokenized/` — Arrow cache + `aot_manifest.json`
  - `sft/` — LoRA checkpoints, `train_config.json`, `telemetry.jsonl`, `final_adapter/`
  - `rest_em/` — rollout checkpoints, `rest_em_round1.jsonl`, `sft_after_rest_em_r1/`
  - `eval/` — Stage 1 `eval_report*.json`; `export/` — blessed GGUF + `release_manifest.json`
  - `logs/` — per-stage logs + `monitor.log`; `run_status.json` — unified live status
- **Google Drive (`/content/drive/MyDrive/spacelang-training/`)**: `run03/data_cache/` (Colab CPU
  dataset + Arrow cache) and `runs/run03/` (GPU outputs).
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
