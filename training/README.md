# SpaceLang `Qwen3.5-4B` Training Pipeline

Self-contained, reproducible training, verification, gating, and `Q4_K_M` GGUF export pipeline for SpaceLang's local 4B assistant (`OPT_SP` Studio diff sync, `.spasm -> Python` decompilation, SpaceLang Python/`.spasm` generation, and compiler/counterexample repair).

This directory is isolated from SpaceLang's core runtime and PyPI package (`pyproject.toml` stays at `0.2.5`, excludes `training/**` from sdist, and adds zero runtime dependencies).

---

## Architecture Highlights

- **Base Model & LoRA Hygiene**: Fine-tunes `unsloth/Qwen3.5-4B` using **BF16 LoRA (`load_in_4bit=False`) on the language backbone only** (`resolve_qwen35_language_target_modules()` strictly excludes `vision_tower` / `visual` / `merger` / `mmproj` / `embed_tokens` / `lm_head`). Avoids 4-bit QLoRA divergence on Qwen3.5.
- **Zero Train/Serve Skew**:
  - Directly imports `spacelang.opt_sp.llm_proxy` prompt builders (`build_messages`, `_build_repair_feedback`, `chat_system_prompt`).
  - Enforces `enable_thinking=False` across dataset formatting, SFT, ReST^EM, GRPO, `eval_gate.py`, and `llama-server` verification.
- **Process-Isolated C++20 Verifier (`training/verifier.py`)**: Wraps SpaceLang's native C++20 `SafeCppVM` (`spacelang.web_bridge.verify_py` + `spacelang.equivalence`) inside worker processes with hard per-task timeouts (`50,000` steps / `1.5s` VM limit / `5.0s` hard kill) so 30k–100k dataset synthesis and RL rollouts never stall on infinite loops or OOM payloads.
- **Anti-Contamination Guard (`training/build_dataset.py`)**: Drops any training example colliding with the 120-case held-out `training/eval_golden.jsonl` via renaming-invariant AST hash (`canonical_ast_hash`), canonical `.spasm` hash, and banded MinHash 5-gram Jaccard filtering (`threshold=0.65`), then enforces the `40/25/20/15` task mix.
- **Two-Stage Model Blessing Gate (`training/eval_gate.py` + `training/export_gguf.py`)**:
  1. **Stage 1 (BF16 LoRA)**: Must beat `blessed_baseline.json` by `>= +2%` weighted SpaceLang score, regress no SpaceLang slice by `> 2%`, keep `general_python_canary` within `-3%`, and keep `<think>` leaks `<= 1%`.
  2. **Stage 2 (Quantized `Q4_K_M` GGUF)**: Spins up `llama-server` through `spacelang.opt_sp.local_llm.LocalAIManager` (`--ctx-size 8192 --jinja`, `LLAMA_API_KEY` env var), runs Studio + Chat smoke probes, and re-runs `eval_gate.py` against the live quantized GGUF before copying to Google Drive or uploading to private Hugging Face Hub (`dawenwenL/spacelang-qwen3.5-4b-gguf`).

---

## Directory Layout

| File | Purpose |
|---|---|
| `requirements.txt` | Pinned Colab GPU stack (`transformers>=5.0`, `unsloth`, `trl`, `peft`, `datasets`, `huggingface_hub`) |
| `common.py` | Hardware profiles (`L4` / `A100-40` / `A100-80`), Qwen3.5 language-only LoRA resolver, `enable_thinking=False` template helper, canonical AST/spasm hashes, MinHash dedup |
| `verifier.py` | Process-isolated C++20 `SafeCppVM` batch verifier & shaped reward scorer (`--smoke`) |
| `eval_golden.jsonl` | 120 curated, 100% verifier-checked held-out tasks (`36` mirror sync, `30` codegen, `24` repair, `30` general Python canary) |
| `eval_gate.py` | TFX-style Blessing Gate (`--backend unsloth\|hf\|openai\|mock`, exits `0` BLESSED / `2` REJECTED) |
| `collect_python.py` | Streaming HF / `--local-dir` Python collector + `pyfront` normalizer + C++20 verification + replay collector |
| `gen_synthetic.py` | Deterministic 11-family SpaceLang AST synthesizer + semantic/forbidden mutator emitting exact `llm_proxy` multi-task conversations |
| `distill.py` | Optional OpenAI-compatible enricher for Run 02+ (`OPENAI_*` / `LITELLM_*`, `--rpm` throttle, C++20 post-check) |
| `build_dataset.py` | Golden-set leak filter, within-pool dedup, `40/25/20/15` mixer, stratified train/val export, private HF Dataset push/pull |
| `train_sft.py` | Unsloth BF16 LoRA SFT trainer (assistant-only loss, Drive checkpoint resume, held-out `eval_gate.py` checkpoint selection) |
| `train_grpo.py` | Post-SFT refinement: `--mode rest-em` (L4 default) and `--mode grpo` (A100/L4 online Dr. GRPO) |
| `export_gguf.py` | Two-stage gated `Q4_K_M` GGUF exporter, live `llama-server` Stage 2 verifier, Drive + private HF publisher |
| `colab_train.ipynb` | End-to-end Google Colab notebook (L4 default, A100 auto-scaling) |

---

## 1. Local CPU Data Prep (Run 01 — 100% Zero-API, 30k–100k Scale)

Build datasets locally (or on Colab CPU) to save GPU Compute Units, then push once to your private Hugging Face Dataset repo (`dawenwenL/spacelang-qwen3.5-4b-dataset`):

```bash
# 0. Sanity-check native C++20 verifier
python training/verifier.py --smoke

# 1. Collect verifiable Python seeds + general-Python anti-forgetting replay
python training/collect_python.py --mode spacelang --limit 10000 --workers 8 --resume \
  --out training/data/collected_python.jsonl
python training/collect_python.py --mode replay --limit 10000 \
  --out training/data/replay_python.jsonl

# 2. Generate 50,000 compiler-reversed SpaceLang tasks (mirror diff, decompile, codegen, .spasm, repair)
python training/gen_synthetic.py \
  --collected training/data/collected_python.jsonl \
  --limit 50000 --workers 8 --seed 2026 \
  --out training/data/synthetic_tasks.jsonl

# 3. Deduplicate, strip any eval_golden.jsonl collisions, mix 40/25/20/15, and push to private HF repo
export HF_TOKEN=hf_...
python training/build_dataset.py \
  --inputs training/data/synthetic_tasks.jsonl training/data/replay_python.jsonl \
  --out-dir training/data/dataset_v1 \
  --mix 40,25,20,15 \
  --push-hf dawenwenL/spacelang-qwen3.5-4b-dataset
```

Optional Run 02+ API enrichment (not needed for Run 01):

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"
export OPENAI_API_KEY="sk-..."
python training/distill.py --input training/data/collected_python.jsonl \
  --out training/data/distilled_chat.jsonl --rpm 20 --limit 1000 --resume
```

---

## 2. Google Colab Compute Budget & Iteration Plan (~600 CU)

Open `training/colab_train.ipynb` in Google Colab, store `HF_TOKEN` in **Colab Secrets**, and mount Google Drive (`/content/drive/MyDrive/spacelang-training/`):

| Stage | Recommended Runtime | Typical Wall Time | Est. Compute Units | Notes |
|---|---|---|---|---|
| Steps 1–4 Corpus collection & dataset build | **Free CPU (2 vCPU)** | ~10–30 min | **0 CU** | Persists under `Drive/data_cache/` (`--resume`), skips GPU pip installs |
| Stock `Qwen3.5-4B` baseline eval | **L4 (24 GB)** | ~10–15 min | ~0.5–1 CU | Always run **first** (`--capture-baseline`) before SFT |
| Smoke / rapid SFT (10k–30k, 1–2 epochs) | **L4 (24 GB)** | ~1–2 hours | ~2–4 CU | `max_seq_length=4096`, `batch=2 x accum=8`, Drive checkpoints |
| Offline ReST^EM (`K=8` + re-SFT) | **L4 (24 GB)** | ~1.5–2 hours | ~3–4 CU | Best stability-per-CU on 24 GB VRAM |
| Full-scale SFT (50k–100k, 1–2 epochs, 8192 ctx) | **A100 (40/80 GB)** | ~1.5–3 hours | ~10–25 CU | Auto-switches to `max_seq_length=8192` (`OPT_SP` parity) |
| Online Dr. GRPO (`--mode grpo`, 300 steps) | **A100 (40/80 GB)** | ~1.5–2.5 hours | ~12–20 CU | `num_generations=8`, C++20 `SafeCppVM` multi-reward |
| Two-stage `Q4_K_M` GGUF export + live eval | **L4 (24 GB)** | ~15–20 min | ~0.7 CU | Exports GGUF, runs `llama-server` Stage 2 gate, uploads if `BLESSED` |

> **Tip:** Set `AUTO_DISCONNECT_AT_END = True` in the notebook's config cell for unattended overnight runs so Colab releases the GPU immediately after finishing.

---

## 3. Storage & Artifact Boundaries

- **Git (`training/`)**: Code, `requirements.txt`, `.gitignore`, `eval_golden.jsonl`, `colab_train.ipynb`, and `README.md` only. Never commit datasets, checkpoints, `.gguf` weights, or API tokens.
- **Google Drive (`/content/drive/MyDrive/spacelang-training/`)**:
  - `data_cache/` — resumable raw collection JSONL & built `dataset_v1/` (survives free-CPU Colab disconnects)
  - `blessed_baseline.json` — current champion benchmark report
  - `runs/<run_name>/sft/` — resumable LoRA checkpoints + `best_adapter/`
  - `runs/<run_name>/rl/` — ReST^EM datasets or GRPO adapter
  - `releases/<tag>/` — blessed `Q4_K_M` GGUF + Stage 1 & Stage 2 eval reports
- **Hugging Face Hub (Private by default)**:
  - Model releases: `dawenwenL/spacelang-qwen3.5-4b-gguf` (`private=True`)
  - Cached datasets: `dawenwenL/spacelang-qwen3.5-4b-dataset` (`private=True`)

---

## 4. Load the Blessed GGUF in SpaceLang `OPT_SP`

Once `export_gguf.py` reports `BLESSED` on both Stage 1 (BF16) and Stage 2 (`Q4_K_M`), download the `.gguf` from Google Drive or Hugging Face and launch `OPT_SP`:

```bash
spacelang-opt-sp --local-ai --local-ai-model /path/to/spacelang-qwen3.5-4b-q4_k_m.gguf
```

Or persist it via environment variable:

```bash
export SPACELANG_LOCAL_AI_MODEL=/path/to/spacelang-qwen3.5-4b-q4_k_m.gguf
spacelang-opt-sp --local-ai
```
