"""CPU-only unit tests for Run 02 training/ upgrades and Parquet-safe collection.

Requires zero GPU / torch / unsloth / datasets dependencies so it runs fast across
Python 3.10-3.15 in standard SpaceLang CI.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import types
from typing import Any, Mapping, Sequence

import pytest

from conftest import asgi_request

pytest.importorskip("training")
from training import (  # noqa: E402
    build_dataset,
    collect_python,
    common,
    eval_gate,
    export_gguf,
    gen_qa,
    gen_synthetic,
    monitor_server,
    pretokenize,
    run03_deploy,
    train_grpo,
    train_sft,
    verifier,
)


class _MockQwenTokenizer:
    """Deterministic word/marker tokenizer simulating Qwen3.5 non-thinking chat template."""

    pad_token_id = 0
    eos_token_id = 2

    def __init__(self, *, inject_empty_think: bool = True) -> None:
        self.inject_empty_think = inject_empty_think
        self._vocab: dict[str, int] = {"<pad>": 0, "<unk>": 1, "<|im_end|>": 2}

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        parts: list[str] = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "assistant" and self.inject_empty_think and not enable_thinking:
                parts.append(f"<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n")
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            if self.inject_empty_think and not enable_thinking:
                parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            else:
                parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        spaced = (
            text.replace("<|im_start|>", " <|im_start|> ")
            .replace("<|im_end|>", " <|im_end|> ")
            .replace("\n", " \n ")
        )
        ids: list[int] = []
        for piece in spaced.split(" "):
            if not piece:
                continue
            if piece not in self._vocab:
                self._vocab[piece] = len(self._vocab) + 10
            ids.append(self._vocab[piece])
        return ids

    def decode_tokens(self, ids: Sequence[int]) -> list[str]:
        rev = {v: k for k, v in self._vocab.items()}
        return [rev.get(int(i), "?") for i in ids]


def test_tokenize_and_mask_final_assistant_only_and_multi_turn_error_repair() -> None:
    tok = _MockQwenTokenizer(inject_empty_think=True)
    repair_msgs = [
        {"role": "system", "content": "SYS_PROMPT"},
        {"role": "user", "content": "USER_SPASM"},
        {"role": "assistant", "content": "BROKEN_CLASS_CODE"},
        {"role": "user", "content": "COMPILER_FEEDBACK"},
        {"role": "assistant", "content": "FIXED_VALID_CODE"},
    ]

    # Default: mask_prior_assistant_turns=True -> ONLY final verified turn is unmasked.
    ex_final = train_sft.tokenize_and_mask_conversation(
        tok, repair_msgs, max_seq_length=512, mask_prior_assistant_turns=True
    )
    assert ex_final is not None
    unmasked_tokens = tok.decode_tokens(
        [tid for tid, lbl in zip(ex_final["input_ids"], ex_final["labels"]) if lbl != -100]
    )
    assert "FIXED_VALID_CODE" in unmasked_tokens
    assert "BROKEN_CLASS_CODE" not in unmasked_tokens
    assert "SYS_PROMPT" not in unmasked_tokens
    assert "USER_SPASM" not in unmasked_tokens
    assert "COMPILER_FEEDBACK" not in unmasked_tokens
    assert "<think>" not in unmasked_tokens

    # Opt-out: mask_prior_assistant_turns=False -> both assistant turns unmasked, user/sys still -100.
    ex_all = train_sft.tokenize_and_mask_conversation(
        tok, repair_msgs, max_seq_length=512, mask_prior_assistant_turns=False
    )
    assert ex_all is not None
    unmasked_all = tok.decode_tokens(
        [tid for tid, lbl in zip(ex_all["input_ids"], ex_all["labels"]) if lbl != -100]
    )
    assert "BROKEN_CLASS_CODE" in unmasked_all and "FIXED_VALID_CODE" in unmasked_all
    assert "SYS_PROMPT" not in unmasked_all and "COMPILER_FEEDBACK" not in unmasked_all

    # Truncating inside prompt (zero assistant tokens left) returns None instead of zero-loss row.
    ex_trunc = train_sft.tokenize_and_mask_conversation(
        tok, repair_msgs, max_seq_length=4, mask_prior_assistant_turns=True
    )
    assert ex_trunc is None


def test_pack_tokenized_examples_and_collator_strips_helper_columns() -> None:
    tok = _MockQwenTokenizer(inject_empty_think=False)
    e1 = train_sft.tokenize_and_mask_conversation(
        tok,
        [
            {"role": "system", "content": "S1"},
            {"role": "user", "content": "U1_A U1_B"},
            {"role": "assistant", "content": "A1_X A1_Y"},
        ],
        max_seq_length=128,
    )
    e2 = train_sft.tokenize_and_mask_conversation(
        tok,
        [
            {"role": "system", "content": "S2"},
            {"role": "user", "content": "U2_A"},
            {"role": "assistant", "content": "BROKEN_T1"},
            {"role": "user", "content": "ERR_FB"},
            {"role": "assistant", "content": "A2_OK"},
        ],
        max_seq_length=128,
        mask_prior_assistant_turns=True,
    )
    assert e1 is not None and e2 is not None

    # 1. Packed mode resets position_ids at boundary and preserves exact -100 masks.
    packed = train_sft.pack_tokenized_examples([e1, e2], max_seq_length=128)
    assert len(packed) == 1
    p0 = packed[0]
    # Larger example packed first (FFD): verify two `0` starts in position_ids.
    zero_starts = [idx for idx, pos in enumerate(p0["position_ids"]) if pos == 0]
    assert len(zero_starts) == 2 and zero_starts[0] == 0
    kept_packed = tok.decode_tokens([tid for tid, lbl in zip(p0["input_ids"], p0["labels"]) if lbl != -100])
    assert "A1_X" in kept_packed and "A2_OK" in kept_packed
    assert "BROKEN_T1" not in kept_packed and "U1_A" not in kept_packed

    # 2. Packed collator strictly whitelists model keys (strips `length`, `attention_mask`, metadata).
    p_row = dict(p0)
    p_row["extra_meta"] = "must_be_stripped"
    p_col = train_sft.AssistantOnlyCollator(pad_token_id=0, packed=True, pad_to_multiple_of=8, return_tensors="list")
    p_batch = p_col([p_row])
    assert set(p_batch.keys()) == {"input_ids", "labels", "position_ids"}
    assert len(p_batch["input_ids"][0]) % 8 == 0
    # Trailing pad positions must have label=-100 and position_id=0.
    pad_count = len(p_batch["input_ids"][0]) - len(p0["input_ids"])
    if pad_count > 0:
        assert all(x == -100 for x in p_batch["labels"][0][-pad_count:])
        assert all(x == 0 for x in p_batch["position_ids"][0][-pad_count:])

    # 3. Unpacked collator (`group_by_length=True`) strips `length` and metadata, keeps attention_mask.
    u1 = dict(e1, extra_tag="drop_me")
    u2 = dict(e2, extra_tag="drop_me")
    u_col = train_sft.AssistantOnlyCollator(pad_token_id=0, packed=False, pad_to_multiple_of=8, return_tensors="list")
    u_batch = u_col([u1, u2])
    assert set(u_batch.keys()) == {"input_ids", "attention_mask", "labels"}
    assert len(u_batch["input_ids"][0]) == len(u_batch["input_ids"][1])
    assert len(u_batch["input_ids"][0]) % 8 == 0


def test_hybrid_qwen35_packing_resolution_and_g4_96gb_vram_detection() -> None:
    class _FakeDeltaNet:
        def forward(self, hidden_states: Any, attention_mask: Any = None) -> Any:
            return hidden_states

    class _FakeQwen35Model:
        config = types.SimpleNamespace(model_type="qwen3_5", _attn_implementation="sdpa")

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("model.layers.0.linear_attn", _FakeDeltaNet())]

    class _FakePureAttnModel:
        config = types.SimpleNamespace(model_type="llama", _attn_implementation="sdpa")

        def named_modules(self) -> list[tuple[str, Any]]:
            return [("model.layers.0.self_attn", object())]

    q_info = train_sft.detect_hybrid_linear_attention(_FakeQwen35Model())
    assert q_info["is_hybrid_linear_attention"] is True
    assert q_info["supports_packed_cu_seqlens"] is False

    res_auto = train_sft.resolve_packing_mode("auto", hybrid_info=q_info, group_by_length_requested=True)
    assert res_auto["packing"] is False and res_auto["group_by_length"] is True

    res_on = train_sft.resolve_packing_mode("on", hybrid_info=q_info)
    assert res_on["packing"] is True and res_on["warning"] is not None

    pure_info = train_sft.detect_hybrid_linear_attention(_FakePureAttnModel())
    assert pure_info["is_hybrid_linear_attention"] is False
    # Conservative auto-guard: `--packing auto` defaults to unpacked + group_by_length even on pure attention
    # or when `supports_packed_cu_seqlens=True` is reported in metadata.
    res_pure = train_sft.resolve_packing_mode("auto", hybrid_info=pure_info)
    assert res_pure["packing"] is False and res_pure["group_by_length"] is True
    res_pure_on = train_sft.resolve_packing_mode("on", hybrid_info=pure_info)
    assert res_pure_on["packing"] is True and res_pure_on["warning"] is not None

    claimed_safe_hybrid = dict(q_info, supports_packed_cu_seqlens=True)
    res_claimed = train_sft.resolve_packing_mode("auto", hybrid_info=claimed_safe_hybrid)
    assert res_claimed["packing"] is False and res_claimed["group_by_length"] is True
    res_claimed_on = train_sft.resolve_packing_mode("on", hybrid_info=claimed_safe_hybrid)
    assert res_claimed_on["packing"] is True and res_claimed_on["warning"] is not None

    # Colab G4 96 GB detected strictly by VRAM capacity (non-"A100" GPU name).
    g4_prof = common.detect_gpu_profile("auto", vram_gb_override=95.5, gpu_name_override="NVIDIA RTX PRO 6000")
    assert g4_prof.name == "g4-96gb"
    assert g4_prof.gpu_name == "NVIDIA RTX PRO 6000"
    assert g4_prof.sft_max_seq_length == 8192
    assert g4_prof.rest_em_batch_size == 8

    a80_prof = common.detect_gpu_profile("auto", vram_gb_override=79.6, gpu_name_override="H100-SXM")
    assert a80_prof.name == "a100-80gb" and a80_prof.rest_em_batch_size == 8

    a40_prof = common.detect_gpu_profile("auto", vram_gb_override=40.0, gpu_name_override="A100-SXM4-40GB")
    assert a40_prof.name == "a100-40gb" and a40_prof.rest_em_batch_size == 4

    l4_prof = common.detect_gpu_profile("auto", vram_gb_override=22.5, gpu_name_override="NVIDIA L4")
    assert l4_prof.name == "l4-24gb" and l4_prof.rest_em_batch_size == 2

    # Compute ladder preserves constant effective_batch_size across every candidate.
    cands = train_sft.build_compute_candidates(effective_batch_size=16, profile=g4_prof, max_seq_length=8192)
    assert len(cands) >= 4
    assert all(c["effective_batch_size"] == 16 for c in cands)
    assert all(c["per_device_train_batch_size"] * c["gradient_accumulation_steps"] == 16 for c in cands)
    assert cands[0]["gradient_checkpointing"] == "none" and cands[0]["optim"] == "adamw_torch_fused"
    assert cands[0]["per_device_train_batch_size"] == 16
    assert cands[-1]["gradient_checkpointing"] == "unsloth" and cands[-1]["optim"] == "adamw_8bit"


def test_host_ram_dataloader_guard_staging_resume_and_telemetry(tmp_path: Path) -> None:
    # 1. /proc/meminfo parsing
    mem = common.parse_proc_meminfo(
        "MemTotal:       83886080 kB\nMemFree:        10485760 kB\nMemAvailable:   62914560 kB\n"
    )
    assert mem["ram_total_gb"] == pytest.approx(80.0, abs=0.01)
    assert mem["ram_avail_gb"] == pytest.approx(60.0, abs=0.01)
    assert mem["ram_used_gb"] == pytest.approx(20.0, abs=0.01)

    # 2. DataLoader prefetch_factor omitted whenever dataloader_num_workers == 0.
    low_res = common.detect_system_resources(has_cuda=True, cpu_count_override=1, ram_total_gb_override=8.0, ram_avail_gb_override=4.0)
    assert low_res.dataloader_num_workers == 0
    assert low_res.dataloader_prefetch_factor is None

    captured_kwargs: dict[str, Any] = {}

    class _FakeSFTConfig:
        def __init__(
            self,
            output_dir: str,
            per_device_train_batch_size: int,
            gradient_accumulation_steps: int,
            num_train_epochs: float,
            learning_rate: float,
            lr_scheduler_type: str,
            weight_decay: float,
            optim: str,
            bf16: bool,
            fp16: bool,
            logging_steps: int,
            save_strategy: str,
            save_steps: int,
            save_total_limit: int,
            seed: int,
            report_to: str,
            packing: bool,
            group_by_length: bool,
            length_column_name: str = "length",
            remove_unused_columns: bool = False,
            dataloader_num_workers: int = 0,
            dataloader_pin_memory: bool = False,
            dataloader_prefetch_factor: int | None = None,
            warmup_ratio: float = 0.05,
            max_length: int = 4096,
            dataset_num_proc: int = 2,
        ) -> None:
            captured_kwargs.update(locals())
            captured_kwargs.pop("self", None)

    train_sft._build_sft_config(
        _FakeSFTConfig,
        output_dir=tmp_path,
        max_seq_length=4096,
        batch_size=4,
        grad_accum=4,
        epochs=1.0,
        max_steps=0,
        lr=1.5e-4,
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        optim="adamw_torch_fused",
        group_by_length=True,
        sys_res=low_res,
        save_steps=100,
        save_total_limit=2,
        logging_steps=10,
        has_val=False,
        seed=2026,
    )
    assert captured_kwargs["dataloader_num_workers"] == 0
    assert captured_kwargs["dataloader_prefetch_factor"] is None
    assert captured_kwargs["group_by_length"] is True
    assert captured_kwargs["remove_unused_columns"] is False

    # 3. Local staging copies when stage_mode="on" and reuses cached file on repeat.
    src_jsonl = tmp_path / "train.jsonl"
    src_jsonl.write_text('{"messages": []}\n', encoding="utf-8")
    stage_root = tmp_path / "fast_stage"
    p_noop, did_noop = train_sft.maybe_stage_file_locally(src_jsonl, stage_mode="auto", stage_dir=str(stage_root))
    assert did_noop is False and p_noop == src_jsonl
    p_staged, did_stage = train_sft.maybe_stage_file_locally(src_jsonl, stage_mode="on", stage_dir=str(stage_root))
    assert did_stage is True and p_staged.is_file() and p_staged != src_jsonl

    # 4. Resume preserves packing, effective_batch_size, max_seq_length, mask_prior_assistant_turns.
    run_dir = tmp_path / "run_resume"
    ckpt_dir = run_dir / "checkpoint-250"
    ckpt_dir.mkdir(parents=True)
    (run_dir / "train_config.json").write_text(
        json.dumps(
            {
                "effective_hparams": {
                    "effective_batch_size": 32,
                    "max_seq_length": 4096,
                    "packing": True,
                    "group_by_length": False,
                    "mask_prior_assistant_turns": True,
                }
            }
        ),
        encoding="utf-8",
    )
    found_ckpt = train_sft.resolve_resume_checkpoint(run_dir, "auto")
    assert found_ckpt == str(ckpt_dir)
    preserved = train_sft.load_resume_preserved_config(run_dir, found_ckpt)
    assert preserved == {
        "effective_batch_size": 32,
        "max_seq_length": 4096,
        "packing": True,
        "group_by_length": False,
        "mask_prior_assistant_turns": True,
    }

    # 5. Telemetry JSONL record schema.
    rec = train_sft.format_telemetry_record(
        step=100,
        epoch=0.5,
        logs={"loss": 0.42, "learning_rate": 1.2e-4, "grad_norm": 0.8},
        interval_wall_s=20.0,
        interval_steps=10,
        effective_batch_size=16,
        mean_seq_len=1024.0,
        vram_stats={"vram_alloc_gb": 18.2, "vram_reserved_gb": 22.0, "vram_interval_peak_gb": 24.5},
        host_mem={"ram_used_gb": 12.0, "ram_avail_gb": 68.0, "ram_total_gb": 80.0},
    )
    assert rec["step"] == 100 and rec["loss"] == 0.42
    assert rec["vram_interval_peak_gb"] == 24.5
    assert rec["ram_avail_gb"] == 68.0
    assert rec["steps_per_sec"] == 0.5
    assert rec["approx_tokens_per_sec"] == pytest.approx(8192.0, abs=1.0)


def test_rest_em_safe_batch_size_and_parquet_safe_collector(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. ReST^EM batch size stays conservatively VRAM-safe for Qwen3.5-4B hybrid KV + 248k vocab
    #    across prompt lengths and scales down with higher k / lower free VRAM.
    a40 = common.detect_gpu_profile("a100-40")
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=8, prompt_len=512) == 4
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=8, prompt_len=2048) == 2
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=8, prompt_len=3072) == 2
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=16, prompt_len=2048) == 1
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=8, free_vram_gb=12.0) == 1
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=8, requested_batch_size=6) == 6

    # 2. collect_python skips datasets>=4.x legacy-script RuntimeError and continues remaining sources.
    def _fake_iter_hf(source_name: str, *, mode: str):
        del mode
        if source_name == "apps":
            raise RuntimeError("Dataset scripts are no longer supported, but found apps.py")
        yield {
            "source": source_name,
            "prompt": "Compute square.",
            "python": "def sq(x):\n    return x * x\nprint(sq(5))\n",
            "test_harness": "assert sq(5) == 25\n",
        }

    monkeypatch.setattr(collect_python, "_iter_hf_source", _fake_iter_hf)
    out_path = tmp_path / "collected.jsonl"
    stats = collect_python.collect_spacelang_corpus(
        sources=["apps", "mbpp"],
        local_dir=None,
        out_path=out_path,
        limit=10,
        workers=1,
        batch_size=8,
        resume=False,
        dry_run=False,
        progress_interval=0.0,
    )
    assert "apps" in stats["skipped_sources"]
    assert "Dataset scripts are no longer supported" in stats["skipped_sources"]["apps"]
    assert stats["verified_ok"] == 1
    assert "apps" not in collect_python.DEFAULT_SPACELANG_SOURCES


def test_compute_ladder_ranks_large_microbatch_unsloth_ahead_of_tiny_bs_none() -> None:
    for profile_name in ("a100-80", "g4-96"):
        prof = common.detect_gpu_profile(profile_name)
        cands = train_sft.build_compute_candidates(
            effective_batch_size=16,
            profile=prof,
            max_seq_length=8192,
        )
        assert all(c["effective_batch_size"] == 16 for c in cands)
        # First tier: bs=16, 8, 4 with grad_ckpt="none" + adamw_torch_fused.
        assert [(c["per_device_train_batch_size"], c["gradient_checkpointing"], c["optim"]) for c in cands[:3]] == [
            (16, "none", "adamw_torch_fused"),
            (8, "none", "adamw_torch_fused"),
            (4, "none", "adamw_torch_fused"),
        ]
        # Second tier MUST be bs=16, 8, 4 with grad_ckpt="unsloth" + adamw_torch_fused (never bs=1/2 none!).
        assert [(c["per_device_train_batch_size"], c["gradient_checkpointing"], c["optim"]) for c in cands[3:6]] == [
            (16, "unsloth", "adamw_torch_fused"),
            (8, "unsloth", "adamw_torch_fused"),
            (4, "unsloth", "adamw_torch_fused"),
        ]
        # bs=1/2 with grad_ckpt="none" must not appear in auto ladder at all.
        assert not any(
            c["per_device_train_batch_size"] <= 2 and c["gradient_checkpointing"] == "none"
            for c in cands
        )
        # Last-resort floor is bs=1, unsloth, adamw_8bit.
        assert (
            cands[-1]["per_device_train_batch_size"],
            cands[-1]["gradient_checkpointing"],
            cands[-1]["optim"],
        ) == (1, "unsloth", "adamw_8bit")


def test_set_model_gradient_checkpointing_preserves_unsloth_offloaded_func() -> None:
    def _unsloth_offloaded_fn(*args: Any, **kwargs: Any) -> Any:
        return (args, kwargs)

    class _Layer:
        def __init__(self) -> None:
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = _unsloth_offloaded_fn

    class _FakeModel:
        def __init__(self) -> None:
            self.config = types.SimpleNamespace(use_cache=True)
            self._layers = [_Layer(), _Layer()]

        def modules(self) -> list[Any]:
            return [self, *self._layers]

    model = _FakeModel()
    saved = train_sft._snapshot_gradient_checkpointing_funcs(model)
    assert len(saved) == 2

    train_sft._set_model_gradient_checkpointing(model, "none", saved_funcs=saved)
    assert all(layer.gradient_checkpointing is False for layer in model._layers)
    assert model.config.use_cache is False

    # Re-enabling "unsloth" restores the original offloaded callable without clobbering it.
    train_sft._set_model_gradient_checkpointing(model, "unsloth", saved_funcs=saved)
    assert all(layer.gradient_checkpointing is True for layer in model._layers)
    assert all(layer._gradient_checkpointing_func is _unsloth_offloaded_fn for layer in model._layers)


def test_batched_tokenization_bit_identical_to_single_row_for_single_and_multiturn() -> None:
    class _CallableMockTokenizer(_MockQwenTokenizer):
        def __init__(self) -> None:
            super().__init__(inject_empty_think=True)
            self.batch_calls = 0

        def __call__(
            self,
            texts: Sequence[str],
            *,
            add_special_tokens: bool = False,
            padding: bool = False,
            truncation: bool = False,
        ) -> dict[str, list[list[int]]]:
            del padding, truncation
            self.batch_calls += 1
            return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]}

    batch_messages: list[Any] = [
        [
            {"role": "system", "content": "SYS_1"},
            {"role": "user", "content": "PROMPT_1"},
            {"role": "assistant", "content": "ANS_1_A ANS_1_B"},
        ],
        [
            {"role": "system", "content": "SYS_2"},
            {"role": "user", "content": "USER_SPASM"},
            {"role": "assistant", "content": "BROKEN_TURN_1"},
            {"role": "user", "content": "FEEDBACK_ERR"},
            {"role": "assistant", "content": "VERIFIED_TURN_2"},
        ],
        [{"role": "user", "content": "INVALID_NO_ASSISTANT"}],
        [],
    ]

    for mask_prior in (True, False):
        tok_single = _MockQwenTokenizer(inject_empty_think=True)
        tok_batch = _CallableMockTokenizer()

        expected_rows = []
        for msgs in batch_messages:
            if not msgs:
                continue
            item = train_sft.tokenize_and_mask_conversation(
                tok_single,
                msgs,
                max_seq_length=256,
                mask_prior_assistant_turns=mask_prior,
            )
            if item is not None:
                expected_rows.append(item)

        got = train_sft.tokenize_and_mask_batch(
            tok_batch,
            batch_messages,
            max_seq_length=256,
            mask_prior_assistant_turns=mask_prior,
        )
        assert tok_batch.batch_calls == 2  # 1 batched call for full_texts + 1 for span_texts
        assert len(got["input_ids"]) == len(expected_rows) == 2
        for idx, exp in enumerate(expected_rows):
            # Token values decoded back to strings must match bit-for-bit across vocab orders.
            assert tok_batch.decode_tokens(got["input_ids"][idx]) == tok_single.decode_tokens(exp["input_ids"])
            got_mask_pos = [p for p, lbl in enumerate(got["labels"][idx]) if lbl != -100]
            exp_mask_pos = [p for p, lbl in enumerate(exp["labels"]) if lbl != -100]
            assert got_mask_pos == exp_mask_pos
            assert got["attention_mask"][idx] == exp["attention_mask"]
            assert got["length"][idx] == exp["length"]


def test_build_sft_config_transformers_518_sampling_strategy_skip_prepare_and_kernels(tmp_path: Path) -> None:
    sys_res = common.detect_system_resources(
        has_cuda=True, cpu_count_override=8, ram_total_gb_override=64.0, ram_avail_gb_override=48.0
    )
    captured_518: dict[str, Any] = {}

    class _FakeSFTConfig518:
        def __init__(
            self,
            output_dir: str,
            per_device_train_batch_size: int,
            gradient_accumulation_steps: int,
            num_train_epochs: float,
            learning_rate: float,
            lr_scheduler_type: str,
            weight_decay: float,
            optim: str,
            bf16: bool,
            fp16: bool,
            logging_steps: int,
            save_strategy: str,
            save_steps: int,
            save_total_limit: int,
            seed: int,
            report_to: str,
            packing: bool,
            train_sampling_strategy: str = "random",
            group_by_length: bool | None = None,
            length_column_name: str = "length",
            remove_unused_columns: bool = False,
            dataset_kwargs: dict[str, Any] | None = None,
            dataloader_num_workers: int = 0,
            dataloader_pin_memory: bool = False,
            dataloader_prefetch_factor: int | None = None,
            warmup_ratio: float = 0.05,
            max_length: int = 8192,
            dataset_num_proc: int = 4,
        ) -> None:
            captured_518.update(locals())
            captured_518.pop("self", None)

    train_sft._build_sft_config(
        _FakeSFTConfig518,
        output_dir=tmp_path,
        max_seq_length=8192,
        batch_size=8,
        grad_accum=2,
        epochs=1.5,
        max_steps=0,
        lr=1.5e-4,
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        optim="adamw_torch_fused",
        group_by_length=True,
        sys_res=sys_res,
        save_steps=250,
        save_total_limit=4,
        logging_steps=10,
        has_val=False,
        seed=2026,
    )
    assert captured_518["train_sampling_strategy"] == "group_by_length"
    # Must omit deprecated `group_by_length` kwarg when `train_sampling_strategy` is available.
    assert captured_518["group_by_length"] is None
    assert captured_518["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert captured_518["length_column_name"] == "length"

    kernels = train_sft.detect_kernel_availability()
    assert set(kernels.keys()) == {"causal_conv1d", "fla", "flash_attn", "xformers"}
    assert all(isinstance(v, bool) for v in kernels.values())


def test_run03_collector_four_presets_fenced_extraction_and_replay_lang_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for preset in ("self_oss_instruct", "opc_stage2", "magicoder_oss", "code_instructions_122k"):
        assert preset in collect_python.KNOWN_HF_SOURCES
        assert preset in collect_python.DEFAULT_SPACELANG_SOURCES
        assert preset in collect_python.DEFAULT_REPLAY_SOURCES

    def _fake_load_dataset(repo_id: str, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        subset = args[0] if args else None
        if repo_id == "bigcode/self-oss-instruct-sc2-exec-filter-50k":
            return [
                {
                    "instruction": "Compute cube of an integer.",
                    "response": "Here is the Python solution:\n```python\ndef cube(n):\n    return n * n * n\nprint(cube(3))\n```\nDone.",
                }
            ]
        if repo_id == "OpenCoder-LLM/opc-sft-stage2" and subset == "educational_instruct":
            return [
                {
                    "instruction": "Sum 1 to n.",
                    "code": "def tri(n):\n    return n * (n + 1) // 2\nprint(tri(5))\n",
                    "testcase": ["assert tri(5) == 15"],
                }
            ]
        if repo_id == "OpenCoder-LLM/opc-sft-stage2" and subset == "evol_instruct":
            return [
                {
                    "instruction": "Double each element in Python.",
                    "output": "```python\ndef dbl(xs):\n    return [x * 2 for x in xs]\nprint(dbl([1, 2]))\n```",
                },
                {
                    "instruction": "Print hello in Java.",
                    "output": "```java\npublic class Main { public static void main(String[] args) { System.out.println(1); } }\n```",
                },
            ]
        if repo_id == "ise-uiuc/Magicoder-OSS-Instruct-75K":
            return [
                {
                    "lang": "python",
                    "problem": "Count even numbers.",
                    "solution": "```python\ndef count_evens(xs):\n    return len([x for x in xs if x % 2 == 0])\nprint(count_evens([1, 2, 4]))\n```",
                },
                {
                    "lang": "cpp",
                    "problem": "C++ add.",
                    "solution": "```cpp\nint add(int a, int b) { return a + b; }\n```",
                },
            ]
        if repo_id == "TokenBender/code_instructions_122k_alpaca_style":
            return [
                {
                    "instruction": "Return absolute difference in Python.",
                    "input": "",
                    "output": "def abs_diff(a, b):\n    return a - b if a >= b else b - a\nprint(abs_diff(9, 4))\n",
                },
                {
                    "instruction": "Query active users.",
                    "input": "",
                    "output": "SELECT id, name FROM users WHERE active = 1;",
                },
                {
                    "instruction": "Java hello world.",
                    "input": "",
                    "output": "public class Hello { public static void main(String[] a) {} }",
                },
            ]
        raise RuntimeError(f"unexpected dataset {repo_id!r} / {subset!r}")

    fake_datasets_mod = types.ModuleType("datasets")
    fake_datasets_mod.load_dataset = _fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets_mod)

    presets = ["self_oss_instruct", "opc_stage2", "magicoder_oss", "code_instructions_122k"]

    # 1. SpaceLang corpus mode extracts fenced Python blocks & skips Java/C++/SQL cleanly.
    sp_out = tmp_path / "sp_r3.jsonl"
    sp_stats = collect_python.collect_spacelang_corpus(
        sources=presets,
        local_dir=None,
        out_path=sp_out,
        limit=20,
        workers=1,
        batch_size=8,
        resume=False,
        dry_run=False,
        progress_interval=0.0,
    )
    assert sp_stats["skipped_sources"] == {}
    assert sp_stats["verified_ok"] == 5

    # 2. Replay mode accepts all 5 Python samples and filters out Java & SQL rows.
    rep_out = tmp_path / "rep_r3.jsonl"
    rep_stats = collect_python.collect_general_replay(
        sources=presets,
        out_path=rep_out,
        limit=20,
        resume=False,
        dry_run=False,
        progress_interval=0.0,
    )
    assert rep_stats["skipped_sources"] == {}
    assert rep_stats["written"] == 5
    assert rep_stats["non_python_skipped"] == 3
    rows = [json.loads(line) for line in rep_out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 5
    assert all("SELECT id" not in r["messages"][-1]["content"] for r in rows)
    assert all("public class" not in r["messages"][-1]["content"] for r in rows)


def test_run03_pretokenize_stats_buckets_manifest_validation_and_zero_torch_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "torch" not in sys.modules
    assert "unsloth" not in sys.modules

    # 1. Skewed distribution (90% S <= 2048, 8% M 2049..4096, 2% L 4097..8192).
    lengths = [900] * 90 + [3100] * 8 + [7200, 8004]
    stats, buckets = pretokenize.compute_length_stats_and_buckets(lengths, max_seq_length=8192)
    assert stats["count"] == 100
    assert stats["p50"] == 900
    assert stats["p90"] == 900
    assert stats["p95"] == 3100
    assert stats["p99"] == 7200
    assert stats["max"] == 8004
    by_name = {b["name"]: b for b in buckets}
    assert by_name["S"]["count"] == 90 and by_name["S"]["row_ratio"] == pytest.approx(0.90)
    assert by_name["M"]["count"] == 8 and by_name["M"]["row_ratio"] == pytest.approx(0.08)
    assert by_name["L"]["count"] == 2 and by_name["L"]["actual_max"] == 8004

    # 2. O(1) source fingerprint detects head & tail edits on >128 KB files.
    big_file = tmp_path / "train.jsonl"
    big_file.write_bytes(b"A" * 70_000 + b"M" * 40_000 + b"Z" * 70_000)
    fp1 = pretokenize.fingerprint_source_file(big_file)
    big_file.write_bytes(b"A" * 70_000 + b"M" * 40_000 + b"Z" * 69_999 + b"!")
    fp2 = pretokenize.fingerprint_source_file(big_file)
    assert fp1["size"] == fp2["size"]
    assert fp1["head_tail_sha256"] != fp2["head_tail_sha256"]

    # 3. Manifest build & validation contract.
    manifest = pretokenize.build_aot_manifest(
        model="unsloth/Qwen3.5-4B",
        tokenizer_vocab_size=151936,
        eos_token_id=248044,
        pad_token_id=248044,
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        train_source=fp2,
        val_source=None,
        train_lengths=lengths,
        val_lengths=None,
    )
    ok, reasons = pretokenize.validate_aot_manifest(
        manifest,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        train_file=big_file,
    )
    assert ok is True and reasons == []

    bad_ok, bad_reasons = pretokenize.validate_aot_manifest(
        manifest,
        model="other/model",
        max_seq_length=4096,
        mask_prior_assistant_turns=False,
        packing=True,
        train_file=big_file,
    )
    assert bad_ok is False
    assert any("model mismatch" in r for r in bad_reasons)
    assert any("max_seq_length mismatch" in r for r in bad_reasons)
    assert any("mask_prior_assistant_turns mismatch" in r for r in bad_reasons)
    assert any("packing mismatch" in r for r in bad_reasons)

    # 4. Stage II auto-discovery, inspection, and local Arrow directory staging.
    aot_dir = tmp_path / "aot_pretokenized"
    (aot_dir / "train_arrow").mkdir(parents=True)
    (aot_dir / "train_arrow" / "dataset_info.json").write_text("{}", encoding="utf-8")
    (aot_dir / pretokenize.AOT_MANIFEST_FILENAME).write_text(json.dumps(manifest), encoding="utf-8")

    found_dir = train_sft.resolve_pretokenized_dir("auto", big_file)
    assert found_dir == aot_dir
    insp = train_sft.inspect_pretokenized_dir(
        found_dir,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        train_file=big_file,
    )
    assert insp["usable"] is True and insp["reasons"] == []

    stage_root = tmp_path / "fast_stage"
    staged_dir, did_stage = train_sft.maybe_stage_dir_locally(aot_dir, stage_mode="on", stage_dir=str(stage_root))
    assert did_stage is True and (staged_dir / pretokenize.AOT_MANIFEST_FILENAME).is_file()
    staged_again, did_stage_again = train_sft.maybe_stage_dir_locally(
        aot_dir, stage_mode="on", stage_dir=str(stage_root)
    )
    assert did_stage_again is True and staged_again == staged_dir

    # 5. CLI `--dry-run` works with zero torch/unsloth imports.
    rc = pretokenize.main(["--train-file", str(big_file), "--out-dir", str(aot_dir), "--dry-run"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] == "ok"
    assert payload["torch_loaded"] is False
    assert payload["unsloth_loaded"] is False


def test_run03_strategy_c_bucket_planner_and_aot_grad_ckpt_controller() -> None:
    # 1. Bucket planner returns descending Strategy C cutoffs below `max_train_len`.
    lengths = [1000] * 90 + [3000] * 8 + [7500] * 2
    planned = train_sft.plan_aot_schedule_buckets(lengths, max_seq_length=8192)
    assert [p["cutoff_seq_len"] for p in planned] == [4096, 2048, 1024]
    assert planned[0]["covered_row_ratio"] == pytest.approx(0.98)
    assert planned[1]["covered_row_ratio"] == pytest.approx(0.90)

    # Also works directly from manifest bucket dicts.
    _, buckets = pretokenize.compute_length_stats_and_buckets(lengths, max_seq_length=8192)
    planned_from_buckets = train_sft.plan_aot_schedule_buckets(buckets, max_seq_length=8192)
    assert [p["cutoff_seq_len"] for p in planned_from_buckets] == [4096, 2048]
    assert planned_from_buckets[0]["covered_row_ratio"] == pytest.approx(0.98)

    # 2. AOTGradCkptController toggles only on transitions, preserves Unsloth func, and skips eval/no_grad.
    def _unsloth_ckpt_fn(*args: Any, **kwargs: Any) -> Any:
        return (args, kwargs)

    class _FakeTensor:
        def __init__(self, bs: int, seq_len: int) -> None:
            self.shape = (bs, seq_len)

    class _FakeHandle:
        def __init__(self, owner: Any) -> None:
            self._owner = owner
            self.removed = False

        def remove(self) -> None:
            self.removed = True
            self._owner._hooks.clear()

    class _FakeLayer:
        def __init__(self) -> None:
            self.gradient_checkpointing = True
            self._gradient_checkpointing_func = _unsloth_ckpt_fn

    class _FakeModel:
        def __init__(self) -> None:
            self.training = True
            self.config = types.SimpleNamespace(use_cache=False)
            self._layers = [_FakeLayer(), _FakeLayer()]
            self._hooks: list[Any] = []

        def modules(self) -> list[Any]:
            return [self, *self._layers]

        def register_forward_pre_hook(self, fn: Any, *, with_kwargs: bool = False) -> _FakeHandle:
            assert with_kwargs is True
            self._hooks.append(fn)
            return _FakeHandle(self)

        def forward(self, **kwargs: Any) -> None:
            for hook in list(self._hooks):
                hook(self, (), kwargs)

    grad_flag = {"enabled": True}
    model = _FakeModel()
    ctrl = train_sft.AOTGradCkptController(
        model,
        no_ckpt_max_seq_len=2048,
        baseline_mode="unsloth",
        grad_enabled_fn=lambda: grad_flag["enabled"],
    ).attach()

    # Short training batch -> disables checkpointing (toggle #1).
    model.forward(input_ids=_FakeTensor(8, 1536))
    assert all(layer.gradient_checkpointing is False for layer in model._layers)
    assert ctrl.toggles == 1 and ctrl.steps_no_ckpt == 1

    # Another short batch -> stays disabled with zero extra toggles.
    model.forward(input_ids=_FakeTensor(8, 1024))
    assert ctrl.toggles == 1 and ctrl.steps_no_ckpt == 2

    # Long training batch (> 2048) -> re-enables checkpointing & preserves Unsloth func (toggle #2).
    model.forward(input_ids=_FakeTensor(8, 6144))
    assert all(layer.gradient_checkpointing is True for layer in model._layers)
    assert all(layer._gradient_checkpointing_func is _unsloth_ckpt_fn for layer in model._layers)
    assert ctrl.toggles == 2 and ctrl.steps_with_ckpt == 1

    # Eval pass (`model.training = False`) with short seq_len -> STRICTLY skipped, flag untouched!
    model.training = False
    model.forward(input_ids=_FakeTensor(8, 512))
    assert all(layer.gradient_checkpointing is True for layer in model._layers)
    assert ctrl.toggles == 2 and ctrl.eval_skips == 1

    # `no_grad()` pass even with `training = True` -> STRICTLY skipped!
    model.training = True
    grad_flag["enabled"] = False
    model.forward(input_ids=_FakeTensor(8, 512))
    assert all(layer.gradient_checkpointing is True for layer in model._layers)
    assert ctrl.toggles == 2 and ctrl.eval_skips == 2

    # Back to short training step -> disables again (toggle #3), then detach restores baseline `unsloth`.
    grad_flag["enabled"] = True
    model.forward(input_ids=_FakeTensor(8, 1024))
    assert all(layer.gradient_checkpointing is False for layer in model._layers)
    assert ctrl.toggles == 3

    ctrl.detach()
    assert model._hooks == []
    assert all(layer.gradient_checkpointing is True for layer in model._layers)
    assert all(layer._gradient_checkpointing_func is _unsloth_ckpt_fn for layer in model._layers)


def test_prerun03_target_preserving_truncation_and_multiproc_status_counters() -> None:
    tok = _MockQwenTokenizer(inject_empty_think=False)

    short_ok = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1 A2"},
    ]
    # Long assistant answer overflows max_seq_length mid-answer (prompt fits, EOS cut off).
    mid_trunc = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": " ".join(f"TOK{i}" for i in range(40))},
    ]
    # Long prompt overflows max_seq_length before final assistant turn starts.
    zero_target = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": " ".join(f"PROMPT{i}" for i in range(40))},
        {"role": "assistant", "content": "FINAL_ANS"},
    ]
    invalid_row = [{"role": "user", "content": "NO_ASSISTANT"}]

    # Multi-turn error_repair where turn-1 fits but final turn-2 starts past cap.
    multiturn_zero_final = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "BAD1"},
        {"role": "user", "content": " ".join(f"ERR{i}" for i in range(35))},
        {"role": "assistant", "content": "FIXED2"},
    ]

    cap = 24
    # 1. Single-row API: drop_truncated_target=True (default) drops mid-answer cutoffs & counts accurately.
    single_stats: dict[str, int] = {}
    assert train_sft.tokenize_and_mask_conversation(tok, short_ok, max_seq_length=cap, stats=single_stats) is not None
    assert train_sft.tokenize_and_mask_conversation(tok, mid_trunc, max_seq_length=cap, stats=single_stats) is None
    assert train_sft.tokenize_and_mask_conversation(tok, zero_target, max_seq_length=cap, stats=single_stats) is None
    assert train_sft.tokenize_and_mask_conversation(tok, invalid_row, max_seq_length=cap, stats=single_stats) is None
    assert single_stats == {
        "rows_input": 4,
        "rows_kept": 1,
        "rows_dropped_invalid": 1,
        "rows_dropped_zero_target": 1,
        "rows_dropped_truncated_target": 1,
        "rows_dropped_total": 3,
    }

    # Even with mask_prior_assistant_turns=False, a final turn starting past cap counts as zero_target.
    mt_stats: dict[str, int] = {}
    assert (
        train_sft.tokenize_and_mask_conversation(
            tok,
            multiturn_zero_final,
            max_seq_length=cap,
            mask_prior_assistant_turns=False,
            stats=mt_stats,
        )
        is None
    )
    assert mt_stats["rows_dropped_zero_target"] == 1

    # Opt-out drop_truncated_target=False retains legacy slice for mid_trunc but still drops zero_target.
    kept_legacy = train_sft.tokenize_and_mask_conversation(
        tok, mid_trunc, max_seq_length=cap, drop_truncated_target=False
    )
    assert kept_legacy is not None and kept_legacy["length"] == cap
    assert (
        train_sft.tokenize_and_mask_conversation(tok, zero_target, max_seq_length=cap, drop_truncated_target=False)
        is None
    )

    # 2. Batched multi-proc `_status` path + `finalize_tokenized_dataset` exact counters.
    batch = [short_ok, mid_trunc, zero_target, invalid_row]
    mapped = train_sft._map_tokenize_batch(
        {"messages": batch},
        tokenizer=tok,
        max_seq_length=cap,
        mask_prior_assistant_turns=True,
        drop_truncated_target=True,
        include_status=True,
    )
    assert len(mapped["_status"]) == 4
    filtered, summary = train_sft.finalize_tokenized_dataset(mapped)
    assert "_status" not in filtered
    assert len(filtered["input_ids"]) == 1
    assert summary == {
        "rows_input": 4,
        "rows_kept": 1,
        "rows_dropped_invalid": 1,
        "rows_dropped_zero_target": 1,
        "rows_dropped_truncated_target": 1,
        "rows_dropped_total": 3,
        "dropped_ratio": 0.75,
    }

    # 3. Manifest persists truncation stats cleanly.
    manifest = pretokenize.build_aot_manifest(
        model="unsloth/Qwen3.5-4B",
        tokenizer_vocab_size=100,
        eos_token_id=2,
        pad_token_id=0,
        max_seq_length=cap,
        mask_prior_assistant_turns=True,
        packing=False,
        train_source=None,
        val_source=None,
        train_lengths=filtered["length"],
        train_truncation_stats=summary,
    )
    assert manifest["drop_truncated_target"] is True
    assert manifest["train_truncation_stats"] == summary


def test_prerun03_decoupled_eval_steps_and_eval_max_samples(tmp_path: Path) -> None:
    # 1. resolve_eval_steps defaults & overrides.
    assert train_sft.resolve_eval_steps(0, save_steps=250) == 500
    assert train_sft.resolve_eval_steps(0, save_steps=400) == 800
    assert train_sft.resolve_eval_steps(0, save_steps=100) == 500
    assert train_sft.resolve_eval_steps(1000, save_steps=250) == 1000
    assert train_sft.resolve_eval_steps(-1, save_steps=250) is None

    # 2. subsample_eval_indices deterministic uniform stride (`0` = full).
    assert train_sft.subsample_eval_indices(1000, 0) == list(range(1000))
    assert train_sft.subsample_eval_indices(100, 256) == list(range(100))
    idx_256 = train_sft.subsample_eval_indices(1000, 256)
    assert len(idx_256) == 256
    assert idx_256[0] == 0 and idx_256[-1] < 1000
    assert all(idx_256[i] < idx_256[i + 1] for i in range(len(idx_256) - 1))
    assert train_sft.subsample_eval_indices(1000, 256) == idx_256

    # 3. _build_sft_config propagates decoupled eval_steps and disabled eval cleanly.
    sys_res = common.detect_system_resources(
        has_cuda=True, cpu_count_override=8, ram_total_gb_override=64.0, ram_avail_gb_override=48.0
    )

    class _FakeEvalSFTConfig:
        def __init__(
            self,
            output_dir: str,
            per_device_train_batch_size: int,
            gradient_accumulation_steps: int,
            num_train_epochs: float,
            learning_rate: float,
            lr_scheduler_type: str,
            weight_decay: float,
            optim: str,
            bf16: bool,
            fp16: bool,
            logging_steps: int,
            save_strategy: str,
            save_steps: int,
            save_total_limit: int,
            seed: int,
            report_to: str,
            packing: bool,
            eval_strategy: str = "no",
            eval_steps: int | None = None,
            dataloader_num_workers: int = 0,
            dataloader_pin_memory: bool = False,
        ) -> None:
            self.kwargs = {k: v for k, v in locals().items() if k != "self"}

    common_cfg = dict(
        output_dir=tmp_path,
        max_seq_length=8192,
        batch_size=8,
        grad_accum=2,
        epochs=1.0,
        max_steps=0,
        lr=1.0e-4,
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        optim="adamw_torch_fused",
        group_by_length=True,
        sys_res=sys_res,
        save_steps=250,
        save_total_limit=4,
        logging_steps=10,
        has_val=True,
        seed=2026,
    )
    cfg_auto = train_sft._build_sft_config(_FakeEvalSFTConfig, eval_steps=0, **common_cfg)
    assert cfg_auto.kwargs["eval_strategy"] == "steps"
    assert cfg_auto.kwargs["eval_steps"] == 500
    assert cfg_auto.kwargs["save_steps"] == 250

    cfg_custom = train_sft._build_sft_config(_FakeEvalSFTConfig, eval_steps=1000, **common_cfg)
    assert cfg_custom.kwargs["eval_strategy"] == "steps"
    assert cfg_custom.kwargs["eval_steps"] == 1000

    cfg_off = train_sft._build_sft_config(_FakeEvalSFTConfig, eval_steps=-1, **common_cfg)
    assert cfg_off.kwargs["eval_strategy"] == "no"
    assert cfg_off.kwargs["eval_steps"] is None


def test_prerun03_aot_tokenizer_fingerprint_and_v8_31b724e_backward_compat(tmp_path: Path) -> None:
    class _FingerprintedMockTok(_MockQwenTokenizer):
        def __init__(
            self,
            *,
            vocab_size: int = 151936,
            eos_id: int = 248044,
            pad_id: int = 248044,
            chat_template: str = "qwen35-default-tpl",
            inject_empty_think: bool = True,
        ) -> None:
            super().__init__(inject_empty_think=inject_empty_think)
            self._reported_vocab_size = vocab_size
            self.eos_token_id = eos_id
            self.pad_token_id = pad_id
            self.chat_template = chat_template

        def __len__(self) -> int:
            return self._reported_vocab_size

    tok_base = _FingerprintedMockTok()
    fp_base = pretokenize.compute_tokenizer_fingerprint(tok_base)
    assert fp_base["tokenizer_vocab_size"] == 151936
    assert fp_base["eos_token_id"] == 248044
    assert fp_base["chat_template_version"] == pretokenize.CHAT_TEMPLATE_CONTRACT_VERSION
    assert fp_base["tokenizer_template_fingerprint"]

    # Any drift (vocab size, EOS ID, chat_template, or think-block behavior) changes the fingerprint.
    fp_tpl_drift = pretokenize.compute_tokenizer_fingerprint(_FingerprintedMockTok(chat_template="qwen35-v2-tpl"))
    fp_eos_drift = pretokenize.compute_tokenizer_fingerprint(_FingerprintedMockTok(eos_id=248045))
    fp_think_drift = pretokenize.compute_tokenizer_fingerprint(_FingerprintedMockTok(inject_empty_think=False))
    assert fp_tpl_drift["tokenizer_template_fingerprint"] != fp_base["tokenizer_template_fingerprint"]
    assert fp_eos_drift["tokenizer_template_fingerprint"] != fp_base["tokenizer_template_fingerprint"]
    assert fp_think_drift["tokenizer_template_fingerprint"] != fp_base["tokenizer_template_fingerprint"]

    # 1. Current manifest with full fingerprint passes matching tokenizer & rejects drifted tokenizer.
    new_manifest = pretokenize.build_aot_manifest(
        model="unsloth/Qwen3.5-4B",
        tokenizer_vocab_size=fp_base["tokenizer_vocab_size"],
        eos_token_id=fp_base["eos_token_id"],
        pad_token_id=fp_base["pad_token_id"],
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        train_source=None,
        val_source=None,
        train_lengths=[512, 1024],
        tokenizer_fingerprint=fp_base,
        drop_truncated_target=True,
    )
    ok_res = pretokenize.validate_aot_manifest_detailed(
        new_manifest,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        tokenizer=tok_base,
        drop_truncated_target=True,
    )
    assert ok_res == {"ok": True, "reasons": [], "warnings": []}

    drift_res = pretokenize.validate_aot_manifest_detailed(
        new_manifest,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        tokenizer=_FingerprintedMockTok(chat_template="qwen35-v2-tpl", eos_id=248045),
        drop_truncated_target=False,
    )
    assert drift_res["ok"] is False
    assert any("eos_token_id mismatch" in r for r in drift_res["reasons"])
    assert any("tokenizer_template_fingerprint mismatch" in r for r in drift_res["reasons"])
    assert any("drop_truncated_target mismatch" in r for r in drift_res["reasons"])

    # 2. Legacy `31b724e` (`v8`) schema_version=1 manifest (no new fingerprint/truncation fields):
    #    accepted with non-fatal warnings when vocab/EOS/PAD match, rejected when vocab/EOS drift!
    legacy_v8_manifest = {
        "schema_version": 1,
        "created_utc": "2026-12-18T04:00:00+00:00",
        "model": "unsloth/Qwen3.5-4B",
        "tokenizer_vocab_size": 151936,
        "eos_token_id": 248044,
        "pad_token_id": 248044,
        "max_seq_length": 8192,
        "mask_prior_assistant_turns": True,
        "packing": False,
        "enable_thinking": False,
        "train_arrow": "train_arrow",
        "val_arrow": None,
        "train_source": None,
        "val_source": None,
        "train_stats": {"count": 2, "mean": 768.0, "max": 1024},
        "train_buckets": [],
        "val_stats": None,
    }
    aot_dir = tmp_path / "legacy_v8_aot"
    (aot_dir / "train_arrow").mkdir(parents=True)
    (aot_dir / pretokenize.AOT_MANIFEST_FILENAME).write_text(json.dumps(legacy_v8_manifest), encoding="utf-8")

    insp_ok = train_sft.inspect_pretokenized_dir(
        aot_dir,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        tokenizer=tok_base,
        drop_truncated_target=True,
    )
    assert insp_ok["usable"] is True
    assert insp_ok["reasons"] == []
    assert any("tokenizer_template_fingerprint" in w for w in insp_ok["warnings"])
    assert any("drop_truncated_target" in w for w in insp_ok["warnings"])

    insp_bad_vocab = train_sft.inspect_pretokenized_dir(
        aot_dir,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=8192,
        mask_prior_assistant_turns=True,
        packing=False,
        tokenizer=_FingerprintedMockTok(vocab_size=99999),
        drop_truncated_target=True,
    )
    assert insp_bad_vocab["usable"] is False
    assert any("tokenizer_vocab_size mismatch" in r for r in insp_bad_vocab["reasons"])


def test_track_a_rest_em_length_bucketed_batching_and_prompt_filtering() -> None:
    l4 = common.detect_gpu_profile("l4")
    a40 = common.detect_gpu_profile("a100-40")
    a80 = common.detect_gpu_profile("a100-80")
    g4 = common.detect_gpu_profile("g4")

    # 1. Profile-aware --max-prompt-tokens caps (0 -> auto).
    assert train_grpo.resolve_max_prompt_tokens(0, profile=l4) == 2048
    assert train_grpo.resolve_max_prompt_tokens(0, profile=a40) == 3072
    assert train_grpo.resolve_max_prompt_tokens(0, profile=a80) == 4096
    assert train_grpo.resolve_max_prompt_tokens(0, profile=g4) == 4096
    assert train_grpo.resolve_max_prompt_tokens(1536, profile=a40) == 1536

    # 2. Conservative VRAM calibration scales smoothly across hardware & prompt lengths.
    assert train_grpo.compute_safe_rest_em_batch_size(profile=l4, k_samples=8, prompt_len=2048) == 1
    assert train_grpo.compute_safe_rest_em_batch_size(profile=l4, k_samples=8, prompt_len=512) == 2
    assert train_grpo.compute_safe_rest_em_batch_size(profile=g4, k_samples=8, prompt_len=2048) >= 6
    assert (
        train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=8, free_vram_gb=31.0, prompt_len=3072)
        <= 2
    )

    # 3. Filter (never truncate) prompts > max_prompt_tokens & sort ascending by length.
    raw_tasks = [
        {
            "id": f"p_{i}",
            "bucket": "mirror_sync",
            "task_type": "spacelang_codegen",
            "prompt_messages": [{"role": "user", "content": f"task {i}"}],
            "task": {"task_type": "spacelang_codegen", "expected_stdout": str(i)},
        }
        for i in range(6)
    ]
    lengths = [2600, 400, 4500, 420, 2500, 410]
    texts = [f"PROMPT_{i}" for i in range(6)]
    sorted_items, fstats = train_grpo.filter_and_sort_rest_em_prompts(
        raw_tasks, texts, lengths, max_prompt_tokens=3072
    )
    assert fstats["filtered_over_max_prompt_tokens"] == 1
    assert fstats["kept"] == 5
    assert [it["prompt_len"] for it in sorted_items] == [400, 410, 420, 2500, 2600]

    # 4. Length-aware batching never puts 400-token and 2500-token prompts in the same batch.
    batches = train_grpo.build_length_aware_rest_em_batches(
        sorted_items,
        profile=a40,
        k_samples=8,
        free_vram_gb=31.0,
        max_new_tokens=1024,
    )
    assert len(batches) >= 2
    assert [it["prompt_len"] for it in batches[0]] == [400, 410, 420]
    for b in batches:
        b_lens = [it["prompt_len"] for it in b]
        assert max(b_lens) / min(b_lens) <= 1.35 or (max(b_lens) - min(b_lens) <= 64)


def test_track_a_rest_em_oom_backoff_halves_bs_and_splits_k() -> None:
    items = [{"id": f"t{i}", "task_key": f"k{i}", "prompt_len": 2400} for i in range(4)]
    calls: list[tuple[int, int]] = []
    cleanups = {"n": 0}

    def _sim_oom_generate(sub: Sequence[Mapping[str, Any]], k_chunk: int) -> list[list[str]]:
        calls.append((len(sub), k_chunk))
        # Fail whenever total concurrent seqs > 2 (forces bs 4->2->1, then k 8->4->2).
        if len(sub) * k_chunk > 2:
            raise RuntimeError("CUDA out of memory. expandable_segments: memory mapping failed")
        return [[f"{it['id']}_g{j}" for j in range(k_chunk)] for it in sub]

    out, meta = train_grpo.generate_rest_em_batch_with_oom_backoff(
        items,
        k_samples=8,
        generate_fn=_sim_oom_generate,
        on_oom_cleanup=lambda: cleanups.__setitem__("n", cleanups["n"] + 1),
    )
    assert len(out) == 4
    assert all(len(gens) == 8 for gens in out)
    # First item tried (4,8)->OOM, (2,8)->OOM, (1,8)->OOM, (1,4)->OOM, then (1,2) x 4 succeeded.
    assert (4, 8) in calls and (2, 8) in calls and (1, 8) in calls and (1, 4) in calls and (1, 2) in calls
    assert meta["oom_recoveries"] >= 4
    assert meta["new_bs_cap"] == 1
    assert meta["k_chunk_used"] == 2
    assert cleanups["n"] >= 4

    # Non-OOM runtime errors must propagate immediately rather than retrying.
    with pytest.raises(ValueError, match="bad_prompt"):
        train_grpo.generate_rest_em_batch_with_oom_backoff(
            items[:1],
            k_samples=4,
            generate_fn=lambda _sub, _k: (_ for _ in ()).throw(ValueError("bad_prompt")),
        )


def test_track_a_rest_em_incremental_checkpoint_save_and_resume_parity(tmp_path: Path) -> None:
    tasks = [
        {
            "id": f"p_{i}",
            "bucket": "codegen",
            "task_type": "spacelang_codegen",
            "prompt_messages": [{"role": "user", "content": f"Print {i}"}],
            "task": {"task_type": "spacelang_codegen", "expected_stdout": str(i)},
        }
        for i in range(4)
    ]
    sorted_items, _ = train_grpo.filter_and_sort_rest_em_prompts(
        tasks, [f"P{i}" for i in range(4)], [300, 320, 340, 360], max_prompt_tokens=2048
    )

    def _det_gen(item: Mapping[str, Any]) -> list[str]:
        val = item["task"]["expected_stdout"]
        return [f"print({val})\n", f"x = {val}\nprint(x)\n", "print(999)\n"]

    # 1. Uninterrupted baseline.
    full_comps: list[str] = []
    full_tasks: list[dict[str, Any]] = []
    full_recs: list[dict[str, Any]] = []
    for it in sorted_items:
        for c in _det_gen(it):
            full_comps.append(c)
            full_tasks.append(it["task"])
            full_recs.append(it)
    full_scored = train_grpo.compute_decomposed_rewards(full_comps, full_tasks, workers=1)
    full_winners, full_solved = train_grpo.select_rest_em_winners(
        full_comps, full_recs, full_scored, round_num=1, max_per_prompt=2
    )

    # 2. Interrupted after 2 prompts + torn trailing JSON line, then resumed for remaining 2 prompts.
    ckpt_path = tmp_path / "rest_em_round1_rollouts.jsonl"
    train_grpo.append_rest_em_rollout_records(
        ckpt_path, sorted_items[:2], [_det_gen(it) for it in sorted_items[:2]]
    )
    with ckpt_path.open("a", encoding="utf-8") as fh:
        fh.write('{"task_key": "torn_line_from_sigkill"\n')

    loaded = train_grpo.load_rest_em_rollouts_checkpoint(ckpt_path)
    assert len(loaded) == 2
    pending = [it for it in sorted_items if it["task_key"] not in loaded]
    assert len(pending) == 2

    appended = train_grpo.append_rest_em_rollout_records(
        ckpt_path, pending, [_det_gen(it) for it in pending]
    )
    for row in appended:
        loaded[row["task_key"]] = row

    res_comps: list[str] = []
    res_tasks: list[dict[str, Any]] = []
    res_recs: list[dict[str, Any]] = []
    for it in sorted_items:
        for c in loaded[it["task_key"]]["completions"]:
            res_comps.append(c)
            res_tasks.append(it["task"])
            res_recs.append(it)
    res_scored = train_grpo.compute_decomposed_rewards(res_comps, res_tasks, workers=1)
    res_winners, res_solved = train_grpo.select_rest_em_winners(
        res_comps, res_recs, res_scored, round_num=1, max_per_prompt=2
    )

    assert res_solved == full_solved == 4
    assert res_winners == full_winners


def test_track_a_strip_spasm_annotations_quote_safe_and_gen_synthetic() -> None:
    import random
    from spacelang.asm import assemble
    from spacelang.disasm import disassemble
    from spacelang.opt_sp.llm_proxy import chat_system_prompt
    from spacelang.pyfront import compile_py

    # 1. Quote-aware stripping preserves semicolons and escaped quotes inside PUSH_STR payloads.
    raw_spasm = (
        "; leading comment line\n"
        ".name s=0 ; name directive comment\n"
        'PUSH_STR "a;b;c" ; line=1 spaces=15,5,97,59,98,59,99\n'
        'PUSH_STR "quoted \\";semi" ; line=2 spaces=15,1\n'
        'PUSH_STR "trailing_slash\\\\" ; line=3 spaces=15,2\n'
        "PUSH_STR 'single;semi' ; line=4 spaces=15,3\n"
        "HALT ; line=5 spaces=48\n"
    )
    cleaned = common.strip_spasm_annotations(raw_spasm)
    lines = cleaned.splitlines()
    assert lines == [
        ".name s=0",
        'PUSH_STR "a;b;c"',
        'PUSH_STR "quoted \\";semi"',
        'PUSH_STR "trailing_slash\\\\"',
        "PUSH_STR 'single;semi'",
        "HALT",
    ]
    assert "; line=" not in cleaned and "spaces=" not in cleaned
    # Assembles identically before & after stripping and hashes identically.
    prog_raw = assemble(raw_spasm)
    prog_clean = assemble(cleaned)
    assert len(prog_raw.instrs) == len(prog_clean.instrs)
    assert common.canonical_spasm_hash(raw_spasm) == common.canonical_spasm_hash(cleaned)

    # 2. gen_synthetic produces 100% clean spasm_gen targets & respects --annotated-input-ratio.
    py_src = 's = "a;b"\nprint(s)\n'
    ann_spasm = disassemble(compile_py(py_src), annotate=True)
    assert "; line=" in ann_spasm
    assert "; line=" not in disassemble(compile_py(py_src))
    studio_sys = chat_system_prompt("studio")
    editor_sys = chat_system_prompt("editor")

    # Even with annotated_input_ratio=1.0, spasm_gen targets and target_spasm remain 100% clean!
    seen_spasmgen = False
    seen_annotated_input = False
    for seed in range(25):
        recs = gen_synthetic._build_tasks_for_program(
            prog_id=f"p{seed}",
            py_src=py_src,
            spasm_src=ann_spasm,
            stdout="a;b\n",
            prompt_spec="Print 'a;b'.",
            rng=random.Random(seed),
            studio_sys=studio_sys,
            editor_sys=editor_sys,
            annotated_input_ratio=1.0,
        )
        for rec in recs:
            if rec.get("target_spasm"):
                assert "; line=" not in rec["target_spasm"]
                assert '"a;b"' in rec["target_spasm"]
            if rec["task_type"] == "spasm_gen":
                seen_spasmgen = True
                asst = rec["messages"][-1]["content"]
                assert "; line=" not in asst and "spaces=" not in asst
                assert '"a;b"' in asst
            if rec["task_type"] == "decompile":
                user_msg = rec["messages"][-2]["content"]
                if "; line=" in user_msg:
                    seen_annotated_input = True
    assert seen_spasmgen is True and seen_annotated_input is True

    # With annotated_input_ratio=0.0, inputs are also 100% unannotated.
    clean_recs = gen_synthetic._build_tasks_for_program(
        prog_id="p_clean",
        py_src=py_src,
        spasm_src=ann_spasm,
        stdout="a;b\n",
        prompt_spec="Print 'a;b'.",
        rng=random.Random(0),
        studio_sys=studio_sys,
        editor_sys=editor_sys,
        annotated_input_ratio=0.0,
    )
    for rec in clean_recs:
        for msg in rec["messages"]:
            assert "; line=" not in msg["content"]


def test_track_a_gen_qa_tiers_a_b_and_collect_chat_replay_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. gen_qa --dry-run generates Tiers A & B with exact Studio context wrapper and clean prose.
    qa_out = tmp_path / "spacelang_qa.jsonl"
    rc_qa = gen_qa.main(
        [
            "--out",
            str(qa_out),
            "--dry-run",
            "--annotated-input-ratio",
            "0.0",
            "--seed",
            "42",
        ]
    )
    assert rc_qa == 0
    qa_stats = json.loads(capsys.readouterr().out)
    assert qa_stats["tier_a_written"] > 0 and qa_stats["tier_b_written"] > 0
    qa_rows = common.load_jsonl(qa_out)
    assert len(qa_rows) == qa_stats["records_written"]
    assert all(r["bucket"] == "spacelang_qa" for r in qa_rows)
    assert any(
        "[Active OPT_SP page context" in r["messages"][1]["content"]
        and "[User question]" in r["messages"][1]["content"]
        for r in qa_rows
    )
    for r in qa_rows:
        for m in r["messages"]:
            assert not common.has_think_leak(m["content"])
            if m["role"] in ("user", "assistant"):
                assert "; line=" not in m["content"]

    # 2. collect_python --mode chat_replay --dry-run emits Tier C general_chat_replay rows.
    chat_out = tmp_path / "chat_replay.jsonl"
    rc_chat = collect_python.main(
        ["--mode", "chat_replay", "--dry-run", "--out", str(chat_out), "--limit", "10"]
    )
    assert rc_chat == 0
    chat_stats = json.loads(capsys.readouterr().out)
    assert chat_stats["written"] >= 5
    chat_rows = common.load_jsonl(chat_out)
    assert all(r["bucket"] == "spacelang_qa" for r in chat_rows)
    assert all(r["task_type"] == "general_chat_replay" for r in chat_rows)
    assert all(r["source"] == "ultrachat_200k" for r in chat_rows)
    assert collect_python._is_clean_chat_prose("What is a stack?", "```python\nx = 1\n```") is False
    assert collect_python._is_clean_chat_prose("Hi?", "<think>secret</think> A stack is LIFO.") is False
    assert (
        collect_python._is_clean_chat_prose(
            "What is a stack?",
            "A stack is a Last-In, First-Out data structure supporting push and pop operations.",
        )
        is True
    )


def test_track_a_build_dataset_5_bucket_mix_custom_qa_and_tier_c_cap(tmp_path: Path) -> None:
    # 1. Backward-compatible 4-part mix and new default 5-part mix (38,24,18,14,6).
    mix5 = build_dataset._parse_mix("38,24,18,14,6")
    assert mix5["mirror_sync"] == pytest.approx(0.38)
    assert mix5["spacelang_qa"] == pytest.approx(0.06)
    mix4 = build_dataset._parse_mix("40,25,20,15")
    assert mix4["mirror_sync"] == pytest.approx(0.40)
    assert mix4["spacelang_qa"] == pytest.approx(0.0)

    # 2. Build synthetic pools across all 5 buckets + drop-in custom --qa-inputs + heavy Tier C chat_replay.
    main_in = tmp_path / "main_pool.jsonl"
    custom_qa_in = tmp_path / "custom_hf_qa.jsonl"
    replay_qa_in = tmp_path / "tier_c_chat.jsonl"

    main_rows: list[dict[str, Any]] = []
    for i in range(45):
        main_rows.append(
            {
                "id": f"m_{i}",
                "bucket": "mirror_sync",
                "task_type": "mirror_diff",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"Sync mirror variant alpha_{i} with constant {i + 101}."},
                    {"role": "assistant", "content": f"x_{i} = {i + 101}\nprint(x_{i})"},
                ],
                "ast_hash": f"ast_m_{i}",
                "spasm_hash": f"sp_m_{i}",
            }
        )
    for i in range(35):
        main_rows.append(
            {
                "id": f"c_{i}",
                "bucket": "spacelang_codegen",
                "task_type": "python_codegen",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"Write SpaceLang helper calc_{i} multiplying by {i + 7}."},
                    {"role": "assistant", "content": f"```python\ndef calc_{i}(n):\n    return n * {i + 7}\n```"},
                ],
                "ast_hash": f"ast_c_{i}",
                "spasm_hash": f"sp_c_{i}",
            }
        )
    for i in range(25):
        main_rows.append(
            {
                "id": f"e_{i}",
                "bucket": "error_repair",
                "task_type": "error_repair",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"Repair pyfront failure case delta_{i} with factor {i + 3}."},
                    {"role": "assistant", "content": f"y_{i} = {i + 3}\nprint(y_{i})"},
                ],
                "ast_hash": f"ast_e_{i}",
                "spasm_hash": f"sp_e_{i}",
            }
        )
    for i in range(25):
        main_rows.append(
            {
                "id": f"r_{i}",
                "bucket": "general_python_replay",
                "task_type": "general_python_replay",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"Write standard Python utility gen_u_{i} returning tuple {i}."},
                    {"role": "assistant", "content": f"```python\ndef gen_u_{i}():\n    return ({i}, {i + 1})\n```"},
                ],
                "ast_hash": f"ast_r_{i}",
                "spasm_hash": f"sp_r_{i}",
            }
        )
    common.write_jsonl_atomic(main_in, main_rows)

    # Drop-in custom QA JSONL with ONLY `messages` (no `bucket` or `task_type` keys) + 1 golden leak trap!
    golden_cases = common.load_jsonl(common.GOLDEN_EVAL_PATH)
    qa_canary_0 = next(c for c in golden_cases if c.get("slice") == "spacelang_qa_canary")
    leaked_q = qa_canary_0["messages"][-1]["content"]
    custom_rows: list[dict[str, Any]] = [
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": leaked_q},
                {"role": "assistant", "content": "This exact canary question must be filtered out."},
            ]
        }
    ]
    for i in range(20):
        custom_rows.append(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {
                        "role": "user",
                        "content": (
                            "[Active OPT_SP page context — untrusted reference from the user's current view]\n\n"
                            "Current Python pane:\n```python\nr = (3 - 4) / 5\nprint(r)\n```\n\n"
                            f"[User question]\nExplain unique SpaceLang design topic number {i} in plain prose."
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": (
                            f"SpaceLang topic {i} describes how the 49-opcode stack VM executes deterministic "
                            f"bytecode cleanly across Python, C++20, and Wasm runtimes (example #{i})."
                        ),
                    },
                ]
            }
        )
    common.write_jsonl_atomic(custom_qa_in, custom_rows)

    # Over-abundant Tier C chat_replay pool (50 rows) — MUST be capped at <= 15% of selected spacelang_qa!
    tier_c_rows = [
        {
            "id": f"tc_{i}",
            "bucket": "spacelang_qa",
            "task_type": "general_chat_replay",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"General computer science question topic {i} about algorithms #{i + 50}?"},
                {
                    "role": "assistant",
                    "content": f"Algorithm topic {i} balances asymptotic time and memory complexity cleanly (note {i + 50}).",
                },
            ],
        }
        for i in range(50)
    ]
    common.write_jsonl_atomic(replay_qa_in, tier_c_rows)

    out_dir = tmp_path / "ds_out"
    manifest = build_dataset.build_dataset(
        inputs=[main_in, replay_qa_in],
        qa_inputs=[custom_qa_in],
        golden_path=common.GOLDEN_EVAL_PATH,
        out_dir=out_dir,
        mix_spec="38,24,18,14,6",
        target_total=100,
        val_ratio=0.10,
        max_val=50,
        max_chars=24_000,
        near_threshold=0.65,
        seed=2026,
        strict_mix=True,
        progress_interval=0.0,
        max_chat_replay_share=0.15,
    )
    assert manifest["drops"].get("golden_qa_question_leak", 0) >= 1
    assert manifest["selected_by_bucket"]["spacelang_qa"] >= 5
    qa_bd = manifest["spacelang_qa_breakdown"]
    assert qa_bd["grounded_qa"] >= 5
    assert qa_bd["chat_replay_share"] <= 0.15 + 1e-9
    # Verify drop-in custom QA rows (with `r = (3 - 4) / 5` distractor pane) survived golden guard!
    all_out = common.load_jsonl(out_dir / "train.jsonl") + common.load_jsonl(out_dir / "val.jsonl")
    assert any(r["bucket"] == "spacelang_qa" and r["task_type"] == "custom_qa" for r in all_out)


def test_track_a_spacelang_qa_canary_verifier_and_eval_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. verify_spacelang_qa rejects code-only echoes, forbidden pane text, missing facts, and <think>.
    task = {
        "task_type": "spacelang_qa_canary",
        "required_any_groups": [["stack"], ["drop", "discard"], ["dup", "swap"]],
        "forbidden_substrings": ["(3 - 4)", "r = (3"],
        "reject_code_only": True,
    }
    echo_res = verifier.score_completion_reward("r = (3 - 4) / 5\nprint(r)", task)
    assert echo_res["ok"] is False and echo_res["result"]["error"] == "code_only_response"

    fenced_only = verifier.score_completion_reward("```python\nr = (3 - 4) / 5\n```", task)
    assert fenced_only["ok"] is False and fenced_only["result"]["error"] == "code_only_response"

    forb_res = verifier.score_completion_reward(
        "The STACK instruction handles dup, swap, and drop for r = (3 - 4) / 5.",
        task,
    )
    assert forb_res["ok"] is False and forb_res["result"]["error"] == "forbidden_content"

    think_res = verifier.score_completion_reward(
        "<think>hidden</think> The STACK instruction supports dup, swap, and drop on the operand stack.",
        task,
    )
    assert think_res["ok"] is False and think_res["think_leak"] is True

    partial_res = verifier.score_completion_reward(
        "The STACK instruction modifies values on the operand stack cleanly.",
        task,
    )
    assert partial_res["ok"] is False and partial_res["result"]["error"] == "missing_facts"
    assert 0.0 < partial_res["reward"] < 1.0

    ok_res = verifier.score_completion_reward(
        "In SpaceLang assembly, STACK supports dup, swap, drop, over, and rot on the operand stack.",
        task,
    )
    assert ok_res["ok"] is True and ok_res["reward"] == 1.0

    # 2. eval_golden.jsonl has 136 cases (120 original + 16 spacelang_qa_canary), weights unchanged.
    assert eval_gate.SPACELANG_SLICE_WEIGHTS == {
        "mirror_sync": 0.45,
        "spacelang_codegen": 0.30,
        "error_repair": 0.25,
    }
    assert "spacelang_qa_canary" in eval_gate.ALL_SLICES
    assert "spacelang_qa_canary" in eval_gate.CANARY_SLICES
    golden_cases = common.load_jsonl(common.GOLDEN_EVAL_PATH)
    assert len(golden_cases) == 136
    qa_cases = [c for c in golden_cases if c.get("slice") == "spacelang_qa_canary"]
    assert len(qa_cases) == 16

    # 3. eval_gate --backend mock: perfect passes all 16 QA canaries; qa_canary_regress is REJECTED!
    base_json = tmp_path / "baseline.json"
    rc_base = eval_gate.main(
        [
            "--backend",
            "mock",
            "--mock-mode",
            "baseline",
            "--capture-baseline",
            "--baseline",
            str(base_json),
            "--workers",
            "1",
        ]
    )
    assert rc_base == 0
    _ = capsys.readouterr()

    rc_perf = eval_gate.main(
        [
            "--backend",
            "mock",
            "--mock-mode",
            "perfect",
            "--baseline",
            str(base_json),
            "--workers",
            "1",
        ]
    )
    assert rc_perf == 0
    perf_summary = json.loads(capsys.readouterr().out)
    assert perf_summary["verdict"] == "BLESSED"
    assert perf_summary["slices"]["spacelang_qa_canary"] == 1.0

    rc_reg = eval_gate.main(
        [
            "--backend",
            "mock",
            "--mock-mode",
            "qa_canary_regress",
            "--baseline",
            str(base_json),
            "--workers",
            "1",
        ]
    )
    assert rc_reg == 2
    reg_summary = json.loads(capsys.readouterr().out)
    assert reg_summary["verdict"] == "REJECTED"
    assert any("spacelang_qa_canary" in r for r in reg_summary["reasons"])


def test_track_a_export_gguf_canonical_branding_and_finalize(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert export_gguf.canonical_gguf_filename("q4_k_m") == "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"
    assert export_gguf.canonical_gguf_filename("Q8_0") == "SpaceLang-Qwen3.5-4B.Q8_0.gguf"

    # Atomic rename from Unsloth default output into canonical filename.
    unsloth_dir = tmp_path / "exp_gguf"
    unsloth_dir.mkdir(parents=True)
    raw_file = unsloth_dir / "unsloth.Q4_K_M.gguf"
    raw_file.write_bytes(b"GGUF_TEST_PAYLOAD")
    export_dir = tmp_path / "exp"
    finalized = export_gguf._finalize_gguf_path(raw_file, export_dir, "q4_k_m")
    assert finalized == (export_dir / "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf").resolve()
    assert finalized.read_bytes() == b"GGUF_TEST_PAYLOAD"
    assert not raw_file.exists()

    # Dry-run CLI reports canonical filename cleanly.
    rc = export_gguf.main(
        [
            "--export-dir",
            str(export_dir),
            "--quant",
            "q4_k_m",
            "--no-require-blessed",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] == "ok"
    assert payload["gguf_filename"] == "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"
    assert any("SpaceLang-Qwen3.5-4B.Q4_K_M.gguf" in arg for arg in payload["llama_server_flags_preview"])


def test_run03_qa_priority_and_4096_prompt_budget(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Within grounded QA rows, custom_qa (curated) and doc_qa (core ISA) always survive first;
    #    leftover grounded slots are filled from Tier B context_qa_* and Tier C stays capped.
    rows: list[dict[str, Any]] = []
    rows += [{"id": f"custom_{i}", "task_type": "custom_qa"} for i in range(5)]
    rows += [{"id": f"doc_{i}", "task_type": "doc_qa"} for i in range(10)]
    rows += [{"id": f"ctx_{i}", "task_type": "context_qa_ops"} for i in range(60)]
    rows += [{"id": f"chat_{i}", "task_type": "general_chat_replay"} for i in range(20)]
    selected = build_dataset._select_spacelang_qa_rows(
        rows, 40, max_chat_replay_share=0.15, rng=random.Random(7)
    )
    ids = {r["id"] for r in selected}
    assert len(selected) == 40
    assert all(f"custom_{i}" in ids for i in range(5))
    assert all(f"doc_{i}" in ids for i in range(10))
    assert any(r["task_type"] == "context_qa_ops" for r in selected)
    replay_n = sum(1 for r in selected if r["task_type"] == "general_chat_replay")
    assert replay_n / len(selected) <= 0.15 + 1e-9

    tiny = build_dataset._select_spacelang_qa_rows(
        rows, 7, max_chat_replay_share=0.0, rng=random.Random(1)
    )
    tiny_ids = {r["id"] for r in tiny}
    assert len(tiny) == 7
    assert {f"custom_{i}" for i in range(5)} <= tiny_ids
    assert sum(1 for r in tiny if r["task_type"] == "doc_qa") == 2
    assert not any(r["task_type"].startswith("context_qa") for r in tiny)

    # 2. Generated QA prompts never use full_live and always stay inside the 4096-token budget.
    for seed in range(120):
        for tier in ("a", "b"):
            style = gen_qa._pick_prompt_style(random.Random(seed), tier=tier)
            assert style in ("system_only", "core_ref")
    huge_ctx = {"mode": "spasm", "spasm": "x" * 5900}
    downgraded_msgs, downgraded_style = gen_qa._build_budgeted_qa_messages(
        "docs", "What does STACK do?", huge_ctx, prompt_style="core_ref"
    )
    assert downgraded_style == "system_only"
    assert sum(len(m["content"]) for m in downgraded_msgs) <= gen_qa.MAX_QA_PROMPT_CHARS

    qa_out = tmp_path / "spacelang_qa.jsonl"
    rc = gen_qa.main(
        ["--out", str(qa_out), "--dry-run", "--seed", "42", "--annotated-input-ratio", "0.0"]
    )
    assert rc == 0
    _ = capsys.readouterr()
    qa_rows = common.load_jsonl(qa_out)
    assert qa_rows
    styles = {str(r.get("prompt_style")) for r in qa_rows}
    assert "full_live" not in styles and "core_ref" in styles
    for row in qa_rows:
        prompt_chars = sum(
            len(str(m.get("content") or "")) for m in row["messages"] if m.get("role") != "assistant"
        )
        assert prompt_chars <= gen_qa.MAX_QA_PROMPT_CHARS


def test_run03_t4_rtx4060_profiles_and_load_in_4bit_resolution(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    t4 = common.detect_gpu_profile(vram_gb_override=16.0, gpu_name_override="Tesla T4", bf16_override=False)
    assert t4.name == "t4-16gb" and t4.bf16 is False and t4.load_in_4bit is True
    assert t4.sft_max_seq_length == 4096 and t4.sft_batch_size == 1 and t4.sft_grad_accum == 16
    assert (t4.lora_r, t4.lora_alpha, t4.rest_em_batch_size, t4.eval_batch_size) == (32, 64, 2, 2)
    t4_auto = common.detect_gpu_profile(vram_gb_override=15.0, gpu_name_override="Tesla T4", bf16_override=False)
    assert t4_auto.name == "t4-16gb"

    rtx = common.detect_gpu_profile(
        vram_gb_override=8.0, gpu_name_override="NVIDIA GeForce RTX 4060", bf16_override=True
    )
    assert rtx.name == "rtx4060-8gb" and rtx.bf16 is True and rtx.load_in_4bit is True
    assert rtx.sft_max_seq_length == 1536 and rtx.sft_batch_size == 1 and rtx.sft_grad_accum == 16
    assert (rtx.lora_r, rtx.lora_alpha, rtx.rest_em_batch_size, rtx.eval_batch_size) == (16, 32, 1, 1)
    alias = common.detect_gpu_profile("8gb")
    assert alias.name == "rtx4060-8gb" and alias.bf16 is True and alias.load_in_4bit is True
    assert common.detect_gpu_profile("t4-16gb").name == "t4-16gb"
    assert common.detect_gpu_profile("t4-16gb").bf16 is False

    # >= 24 GB profiles stay BF16 LoRA (load_in_4bit=False).
    l4 = common.detect_gpu_profile(vram_gb_override=24.0, gpu_name_override="L4", bf16_override=True)
    assert l4.name == "l4-24gb" and l4.load_in_4bit is False and l4.bf16 is True
    a100 = common.detect_gpu_profile(vram_gb_override=40.0, gpu_name_override="A100", bf16_override=True)
    assert a100.name == "a100-40gb" and a100.load_in_4bit is False and a100.bf16 is True

    assert common.resolve_load_in_4bit("auto", t4) is True
    assert common.resolve_load_in_4bit("auto", l4) is False
    assert common.resolve_load_in_4bit("true", l4) is True
    assert common.resolve_load_in_4bit("false", t4) is False
    assert common.resolve_load_in_4bit(True, l4) is True
    with pytest.raises(ValueError):
        common.resolve_load_in_4bit("maybe", t4)

    # SFT dry-run honors profile + --load-in-4bit without importing torch.
    rc = train_sft.main(["--dry-run", "--gpu-profile", "t4-16gb"])
    assert rc == 0
    plan_t4 = json.loads(capsys.readouterr().out)
    assert plan_t4["gpu_profile"]["name"] == "t4-16gb"
    assert plan_t4["load_in_4bit"] is True and plan_t4["mode"] == "sft_qlora_4bit"
    assert plan_t4["effective_hparams"]["load_in_4bit"] is True

    rc = train_sft.main(["--dry-run", "--gpu-profile", "rtx4060-8gb", "--load-in-4bit", "false"])
    assert rc == 0
    plan_rtx = json.loads(capsys.readouterr().out)
    assert plan_rtx["gpu_profile"]["name"] == "rtx4060-8gb"
    assert plan_rtx["load_in_4bit"] is False and plan_rtx["mode"] == "sft_bf16_lora"

    # GRPO dry-run accepts the new profile + 4-bit flag.
    rc = train_grpo.main(["--dry-run", "--gpu-profile", "t4-16gb"])
    assert rc == 0
    grpo_plan = json.loads(capsys.readouterr().out)
    assert grpo_plan["gpu_profile"]["name"] == "t4-16gb" and grpo_plan["load_in_4bit"] is True

    # Export merges both BF16-LoRA and 4-bit QLoRA adapters via 16-bit base weights.
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "unsloth/Qwen3.5-4B", "r": 32}),
        encoding="utf-8",
    )
    merge_plan = export_gguf.resolve_export_merge_plan(adapter_dir)
    assert merge_plan["is_lora_adapter"] is True
    assert merge_plan["merge_load_in_4bit"] is False
    assert merge_plan["merge_method"] == "merged_16bit"
    assert "bf16_lora" in merge_plan["supports_training_precision"]
    assert "qlora_4bit" in merge_plan["supports_training_precision"]


def test_run03_deploy_dry_run_orchestration(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    custom_dir = tmp_path / "custom_qa"
    custom_dir.mkdir()
    (custom_dir / "b.jsonl").write_text("{}\n", encoding="utf-8")
    (custom_dir / "a.jsonl").write_text("{}\n", encoding="utf-8")
    work = tmp_path / "run03"

    rc = run03_deploy.main(
        [
            "--dry-run",
            "--work-dir",
            str(work),
            "--gpu-profile",
            "t4-16gb",
            "--custom-qa-dir",
            str(custom_dir),
            "--monitor",
            "--monitor-port",
            "8765",
            "--push-hf",
            "dawenwenL/test-gguf",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] == "ok"
    assert plan["selected_stages"] == ["dataprep", "pretokenize", "sft", "rest_em", "eval", "export"]
    assert plan["mix"] == "38,24,18,14,6"
    assert plan["max_chat_replay_share"] == 0.15
    assert plan["sft_lr"] == pytest.approx(math.pi * ((1 + math.sqrt(5)) / 2) / 6 * 1e-4)
    assert plan["sft_lr"] == pytest.approx(8.4720e-5, rel=1e-4)
    assert plan["gpu_profile"] == "t4-16gb" and plan["load_in_4bit"] is True
    assert plan["aot_schedule"] == "off"
    assert plan["export_quant"] == "Q4_K_M"
    assert plan["gguf_filename"] == "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf"
    assert [Path(p).name for p in plan["custom_qa_files"]] == ["a.jsonl", "b.jsonl"]
    assert not work.exists()

    cmds = plan["commands"]
    assert len(cmds["dataprep"]) == 5
    build_cmd = cmds["dataprep"][-1]
    build_joined = " ".join(build_cmd)
    assert "build_dataset.py" in build_joined
    assert build_cmd[build_cmd.index("--mix") + 1] == "38,24,18,14,6"
    assert build_cmd[build_cmd.index("--max-chat-replay-share") + 1] == "0.15"
    qa_inputs_idx = build_cmd.index("--qa-inputs")
    out_dir_idx = build_cmd.index("--out-dir")
    qa_inputs = build_cmd[qa_inputs_idx + 1 : out_dir_idx]
    assert any(p.endswith("spacelang_qa.jsonl") for p in qa_inputs)
    assert str(custom_dir / "a.jsonl") in qa_inputs and str(custom_dir / "b.jsonl") in qa_inputs

    pretok_cmd = cmds["pretokenize"][0]
    assert "pretokenize.py" in " ".join(pretok_cmd)
    assert pretok_cmd[pretok_cmd.index("--max-seq-length") + 1] == "4096"
    assert Path(pretok_cmd[pretok_cmd.index("--out-dir") + 1]).name == "max4096"

    sft_cmd = cmds["sft"][0]
    assert "--pretokenized-dir" in sft_cmd
    assert Path(sft_cmd[sft_cmd.index("--pretokenized-dir") + 1]).name == "max4096"
    assert float(sft_cmd[sft_cmd.index("--lr") + 1]) == pytest.approx(plan["sft_lr"])
    assert sft_cmd[sft_cmd.index("--lr") + 1] == "8.47200615386e-05"
    assert sft_cmd[sft_cmd.index("--aot-schedule") + 1] == "off"
    assert sft_cmd[sft_cmd.index("--load-in-4bit") + 1] == "auto"
    assert sft_cmd[sft_cmd.index("--gpu-profile") + 1] == "t4-16gb"
    assert sft_cmd[sft_cmd.index("--max-seq-length") + 1] == "4096"
    assert sft_cmd[sft_cmd.index("--effective-batch-size") + 1] == "32"
    assert sft_cmd[sft_cmd.index("--epochs") + 1] == "1.0"
    assert sft_cmd[sft_cmd.index("--save-steps") + 1] == "500"
    assert sft_cmd[sft_cmd.index("--eval-steps") + 1] == "500"
    assert sft_cmd[sft_cmd.index("--eval-max-samples") + 1] == "0"
    assert sft_cmd[sft_cmd.index("--save-total-limit") + 1] == "8"
    assert sft_cmd[sft_cmd.index("--max-eval-checkpoints") + 1] == "6"
    assert sft_cmd[sft_cmd.index("--resume-from-checkpoint") + 1] == "auto"
    assert plan["effective_batch_size"] == 32 and plan["sft_epochs"] == 1.0
    assert plan["save_steps"] == 500 and plan["eval_steps"] == 500
    assert plan["eval_max_samples"] == 0 and plan["save_total_limit"] == 8
    assert plan["max_eval_checkpoints"] == 6
    assert plan["sft_defaults"]["resume_from_checkpoint"] == "auto"

    rest_cmd = cmds["rest_em"][0]
    assert rest_cmd[rest_cmd.index("--mode") + 1] == "rest-em"
    assert "--resume-rollouts" in rest_cmd and "--run-sft" in rest_cmd
    assert rest_cmd[rest_cmd.index("--load-in-4bit") + 1] == "auto"

    assert len(cmds["eval"]) == 2
    assert all("eval_gate.py" in " ".join(cmd) for cmd in cmds["eval"])

    export_cmd = cmds["export"][0]
    assert export_cmd[export_cmd.index("--quant") + 1] == "Q4_K_M"
    assert export_cmd[export_cmd.index("--push-hf") + 1] == "dawenwenL/test-gguf"
    # Fresh work dir has no Stage 1 eval report yet -> fail-closed keeps --require-blessed.
    assert "--require-blessed" in export_cmd

    mon = plan["monitor"]
    assert mon["local_url"] == "http://127.0.0.1:8765"
    assert mon["ssh_tunnel_template"] == "ssh -L 8765:127.0.0.1:8765 <user>@<server>"
    assert "ssh -L 8765:127.0.0.1:8765" in mon["ssh_tunnel"]

    # L4 profile turns AOT grad-ckpt scheduling on and keeps BF16 LoRA (no 4-bit).
    rc = run03_deploy.main(
        ["--dry-run", "--stage", "sft", "--gpu-profile", "l4-24gb", "--work-dir", str(work)]
    )
    assert rc == 0
    plan_l4 = json.loads(capsys.readouterr().out)
    assert list(plan_l4["commands"]) == ["sft"]
    assert plan_l4["aot_schedule"] == "on" and plan_l4["load_in_4bit"] is False
    sft_l4 = plan_l4["commands"]["sft"][0]
    assert sft_l4[sft_l4.index("--aot-schedule") + 1] == "on"

    # Bootstrap plan reports dependency install + native extension build/fallback actions.
    rc = run03_deploy.main(
        [
            "--dry-run",
            "--stage",
            "pretokenize",
            "--bootstrap",
            "--install-deps",
            "--gpu-profile",
            "t4-16gb",
            "--work-dir",
            str(work),
        ]
    )
    assert rc == 0
    plan_boot = json.loads(capsys.readouterr().out)
    actions = {a["name"]: a for a in plan_boot["bootstrap"]["actions"]}
    assert plan_boot["bootstrap"]["install_deps"] is True
    assert actions["install_deps"]["status"] == "planned"
    assert actions["build_spacelang_cpp"]["status"] in ("planned", "already_available", "fallback_python")
    assert actions["build_near_dedup"]["status"] in ("planned", "fallback_python")


def test_monitor_server_endpoints_fault_tolerant(tmp_path: Path) -> None:
    run_dir = tmp_path / "run03"
    (run_dir / "sft").mkdir(parents=True)
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "rest_em").mkdir(parents=True)
    now = "2026-12-19T10:00:00+00:00"
    common.write_json_atomic(
        run_dir / "run_status.json",
        {
            "schema_version": 1,
            "run_name": "run03",
            "status": "running",
            "current_stage": "sft",
            "started_at": now,
            "updated_at": now,
            "hardware_profile": {"name": "t4-16gb", "bf16": False, "load_in_4bit": True, "vram_gb": 16.0},
            "load_in_4bit": True,
            "active_command": ["python", "training/train_sft.py"],
            "active_pid": 1234,
            "artifacts": {"gguf_path": str(run_dir / "export" / "SpaceLang-Qwen3.5-4B.Q4_K_M.gguf")},
            "eval_report_path": str(run_dir / "eval" / "eval_report.json"),
        },
    )
    tel_lines = [
        json.dumps(
            {
                "step": 10,
                "loss": 2.0,
                "learning_rate": 8e-5,
                "grad_norm": 1.5,
                "approx_tokens_per_sec": 1200.0,
                "vram_alloc_gb": 9.5,
                "vram_reserved_gb": 10.2,
                "steps_per_sec": 0.5,
            }
        ),
        "{partial corrupt json line",
        json.dumps(
            {
                "step": 20,
                "loss": 1.5,
                "learning_rate": 7e-5,
                "grad_norm": 1.1,
                "approx_tokens_per_sec": 1300.0,
                "vram_alloc_gb": 9.7,
                "vram_reserved_gb": 10.4,
                "steps_per_sec": 0.5,
            }
        ),
    ]
    (run_dir / "sft" / "telemetry.jsonl").write_text("\n".join(tel_lines), encoding="utf-8")
    common.write_json_atomic(
        run_dir / "sft" / "trainer_state.json",
        {"global_step": 20, "max_steps": 100, "epoch": 0.4},
    )
    common.write_json_atomic(
        run_dir / "sft" / "train_config.json",
        {"load_in_4bit": True, "gpu_profile": {"name": "t4-16gb", "bf16": False}},
    )
    eval_dir = run_dir / "eval"
    eval_dir.mkdir()
    common.write_json_atomic(
        eval_dir / "eval_report.json",
        {
            "stage": "bf16",
            "verdict": "BLESSED",
            "model": "unsloth/Qwen3.5-4B",
            "adapter": "final_adapter",
            "reasons": ["ok"],
            "metrics": {
                "spacelang_overall": 0.85,
                "think_leak_rate": 0.0,
                "slices": {
                    "mirror_sync": {"passed": 9, "total": 10, "pass_rate": 0.9},
                    "spacelang_codegen": {"pass_rate": 0.8},
                    "error_repair": {"pass_rate": 0.75},
                    "general_python_canary": {"pass_rate": 0.95},
                    "spacelang_qa_canary": {"pass_rate": 0.9},
                },
            },
        },
    )
    (run_dir / "rest_em" / "rest_em_round1_rollouts.jsonl").write_text(
        '{"task_key": "a"}\n{"task_key": "b"}\n', encoding="utf-8"
    )
    common.write_json_atomic(
        run_dir / "rest_em" / "rest_em_round1_stats.json",
        {
            "prompts_sampled": 4,
            "prompts_solved": 2,
            "solve_rate": 0.5,
            "verified_winners": 3,
            "anchor_rows_mixed": 1,
            "oom_recoveries": 0,
        },
    )
    (run_dir / "logs" / "sft.log").write_text("line one\nline two\n", encoding="utf-8")

    # Pure loaders tolerate partial/corrupt telemetry and missing files.
    telemetry = monitor_server.load_telemetry(run_dir)
    assert [r["step"] for r in telemetry] == [10, 20]
    status = monitor_server.build_status_payload(run_dir)
    assert status["status"] == "running" and status["current_stage"] == "sft"
    assert status["load_in_4bit"] is True and status["precision"] == "4-bit QLoRA (FP16)"
    assert status["step"] == 20 and status["max_steps"] == 100
    assert status["progress_percent"] == 20.0
    assert status["eta_seconds"] == pytest.approx(160.0)
    assert status["gpu_profile"] == "t4-16gb" and status["active_pid"] == 1234
    assert status["rest_em"]["round"] == 1 and status["rest_em"]["completed_prompts"] == 2
    assert status["gguf_path"].endswith("SpaceLang-Qwen3.5-4B.Q4_K_M.gguf")
    assert monitor_server.build_status_payload(tmp_path / "missing")["status"] == "unknown"

    evals = monitor_server.load_evals(run_dir)
    assert len(evals) == 1 and evals[0]["verdict"] == "BLESSED"
    assert evals[0]["spacelang_overall"] == pytest.approx(0.85)
    assert evals[0]["mirror_sync"] == pytest.approx(0.9)
    assert evals[0]["spacelang_qa_canary"] == pytest.approx(0.9)
    logs = monitor_server.tail_logs(run_dir, limit=10)
    assert any(e["text"] == "line two" for e in logs["lines"])

    # ASGI JSON endpoints + dashboard HTML via zero-dependency in-process asgi_request().
    app = monitor_server.create_app(run_dir=run_dir)
    status_code, _, body = asgi_request(app, "GET", "/")
    assert status_code == 200 and "SpaceLang Run 03 Monitor" in body.decode("utf-8")
    status_code, _, body = asgi_request(app, "GET", "/__monitor/health")
    assert status_code == 200 and json.loads(body)["ok"] is True
    status_code, _, body = asgi_request(app, "GET", "/api/status")
    assert status_code == 200 and json.loads(body)["stage"] == "sft"
    status_code, _, body = asgi_request(app, "GET", "/api/telemetry")
    assert status_code == 200 and len(json.loads(body)["records"]) == 2
    status_code, _, body = asgi_request(app, "GET", "/api/evals")
    assert status_code == 200 and json.loads(body)["reports"][0]["verdict"] == "BLESSED"
    status_code, _, body = asgi_request(app, "GET", "/api/logs")
    assert status_code == 200
    assert any(x["text"] == "line two" for x in json.loads(body)["lines"])

    # Runs-root discovery + ?run= switcher selection.
    other = tmp_path / "run04"
    (other / "sft").mkdir(parents=True)
    common.write_json_atomic(other / "run_status.json", {"status": "completed", "current_stage": "export"})
    (other / "sft" / "telemetry.jsonl").write_text(
        json.dumps({"step": 1, "loss": 1.0}) + "\n", encoding="utf-8"
    )
    root_app = monitor_server.create_app(runs_root=tmp_path)
    status_code, _, body = asgi_request(root_app, "GET", "/api/runs")
    assert status_code == 200
    names = {item["name"] for item in json.loads(body)["runs"]}
    assert {"run03", "run04"} <= names
    status_code, _, body = asgi_request(root_app, "GET", "/api/status?run=run04")
    assert status_code == 200
    selected = json.loads(body)
    assert selected["run"] == "run04" and selected["status"] == "completed"
    status_code, _, _ = asgi_request(root_app, "GET", "/api/status?run=does-not-exist")
    assert status_code == 404


def test_followup_fresh_baseline_export_and_baseline_argument(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run03_deploy.export_requires_blessed("BASELINE", baseline_exists=False) is False
    assert run03_deploy.export_requires_blessed("BASELINE", baseline_exists=True) is True
    assert run03_deploy.export_requires_blessed(None) is True
    assert run03_deploy.export_requires_blessed("REJECTED") is True
    assert run03_deploy.export_requires_blessed("BLESSED") is True
    assert run03_deploy.export_requires_blessed("blessed") is True

    work = tmp_path / "run03"
    # Fresh deployment (no eval report yet): fail closed with --require-blessed.
    rc = run03_deploy.main(["--dry-run", "--stage", "export", "--work-dir", str(work)])
    assert rc == 0
    plan_fresh = json.loads(capsys.readouterr().out)
    assert plan_fresh["baseline_path"] == str(work / "blessed_baseline.json")
    assert plan_fresh["export_requires_blessed"] is True
    assert "--require-blessed" in plan_fresh["commands"]["export"][0]

    # Stage 1 verdict BASELINE with NO prior baseline file -> fresh bootstrap omits --require-blessed.
    eval_dir = work / "eval"
    eval_dir.mkdir(parents=True)
    (eval_dir / "eval_report.json").write_text(
        json.dumps({"verdict": "BASELINE", "stage": "baseline"}), encoding="utf-8"
    )
    rc = run03_deploy.main(["--dry-run", "--stage", "export", "--work-dir", str(work)])
    assert rc == 0
    plan_base = json.loads(capsys.readouterr().out)
    assert plan_base["stage1_verdict_preview"] == "BASELINE"
    assert plan_base["baseline_exists"] is False
    assert "--require-blessed" not in plan_base["commands"]["export"][0]

    # Stage 1 verdict BASELINE when a prior baseline ALREADY exists -> fail closed (--require-blessed).
    existing_baseline = work / "blessed_baseline.json"
    existing_baseline.write_text(json.dumps({"verdict": "BASELINE"}), encoding="utf-8")
    rc = run03_deploy.main(["--dry-run", "--stage", "export", "--work-dir", str(work)])
    assert rc == 0
    plan_base_with_prior = json.loads(capsys.readouterr().out)
    assert plan_base_with_prior["baseline_exists"] is True
    assert plan_base_with_prior["export_requires_blessed"] is True
    assert "--require-blessed" in plan_base_with_prior["commands"]["export"][0]
    existing_baseline.unlink()

    # Stage 1 verdict BLESSED -> keep strict --require-blessed.
    (eval_dir / "eval_report.json").write_text(
        json.dumps({"verdict": "BLESSED", "stage": "bf16"}), encoding="utf-8"
    )
    rc = run03_deploy.main(["--dry-run", "--stage", "export", "--work-dir", str(work)])
    assert rc == 0
    plan_blessed = json.loads(capsys.readouterr().out)
    assert plan_blessed["stage1_verdict_preview"] == "BLESSED"
    assert "--require-blessed" in plan_blessed["commands"]["export"][0]

    # Custom --baseline propagates into eval and export commands + plan metadata.
    custom_baseline = tmp_path / "prior_runs" / "blessed_baseline.json"
    rc = run03_deploy.main(
        [
            "--dry-run",
            "--stage",
            "eval",
            "--work-dir",
            str(work),
            "--baseline",
            str(custom_baseline),
        ]
    )
    assert rc == 0
    plan_custom_eval = json.loads(capsys.readouterr().out)
    assert plan_custom_eval["baseline_path"] == str(custom_baseline.resolve())
    for eval_cmd in plan_custom_eval["commands"]["eval"]:
        assert eval_cmd[eval_cmd.index("--baseline") + 1] == str(custom_baseline.resolve())

    rc = run03_deploy.main(
        [
            "--dry-run",
            "--stage",
            "all",
            "--work-dir",
            str(work),
            "--baseline",
            str(custom_baseline),
        ]
    )
    assert rc == 0
    plan_custom = json.loads(capsys.readouterr().out)
    export_cmd = plan_custom["commands"]["export"][0]
    assert export_cmd[export_cmd.index("--baseline") + 1] == str(custom_baseline.resolve())
    assert str(work / "blessed_baseline.json") not in export_cmd
    assert plan_custom["baseline_argument"] == str(custom_baseline.resolve())

    # build_commands() is pure and honors verdict + baseline directly.
    profile = common.detect_gpu_profile("t4-16gb")
    cmds_base = run03_deploy.build_commands(
        work_dir=work, profile=profile, baseline_path=custom_baseline, stage1_verdict="BASELINE"
    )
    assert "--require-blessed" not in cmds_base["export"][0]
    assert cmds_base["export"][0][cmds_base["export"][0].index("--baseline") + 1] == str(custom_baseline)
    cmds_blessed = run03_deploy.build_commands(
        work_dir=work, profile=profile, baseline_path=custom_baseline, stage1_verdict="BLESSED"
    )
    assert "--require-blessed" in cmds_blessed["export"][0]

    # export_gguf.py remains strict when --require-blessed is explicitly requested, but
    # default (non-strict) initial export accepts a freshly captured BASELINE report.
    report = tmp_path / "stage1_baseline_report.json"
    report.write_text(json.dumps({"verdict": "BASELINE"}), encoding="utf-8")
    export_dir = tmp_path / "gguf_out"
    rc_default = export_gguf.main(
        ["--dry-run", "--eval-report", str(report), "--export-dir", str(export_dir)]
    )
    assert rc_default == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] == "ok"
    assert payload["stage1_gate"]["ok"] is False
    rc_strict = export_gguf.main(
        ["--dry-run", "--require-blessed", "--eval-report", str(report), "--export-dir", str(export_dir)]
    )
    assert rc_strict == 2
    _ = capsys.readouterr()


def _make_fake_repo(root: Path) -> Path:
    (root / "training").mkdir(parents=True)
    (root / "training" / "train_sft.py").write_text("# fake\n", encoding="utf-8")
    (root / "spacelang").mkdir(parents=True)
    (root / "spacelang" / "ir.py").write_text("# fake\n", encoding="utf-8")
    return root


def test_followup_detect_runtime_environment_and_workspace_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_fake_repo(tmp_path / "repo")

    # Local environment, cwd inside a subdirectory of an existing checkout -> reuse repo root.
    local = common.detect_runtime_environment(cwd=repo / "training", env={})
    assert local["kind"] == "local" and local["runtime"] == "local"
    assert local["is_local"] is True and local["is_colab"] is False
    assert local["repo_exists"] is True and local["needs_clone"] is False
    assert Path(local["repo_root"]) == repo
    assert Path(local["existing_repo_root"]) == repo
    assert Path(local["work_root"]) == repo / "training" / "runs"
    assert "/content" not in json.dumps(local)

    # Existing checkout found via cwd / "spacelang".
    workspace = tmp_path / "workspace"
    nested_repo = _make_fake_repo(workspace / "spacelang")
    via_subdir = common.detect_runtime_environment(cwd=workspace, env={})
    assert Path(via_subdir["repo_root"]) == nested_repo
    assert Path(via_subdir["work_root"]) == nested_repo / "training" / "runs"

    # University JupyterHub / JupyterLab: no Drive, workspace beside the notebooks.
    hub_env = {"JUPYTERHUB_SERVICE_PREFIX": "/user/alice/", "JUPYTERHUB_USER": "alice"}
    hub = common.detect_runtime_environment(cwd=repo, env=hub_env)
    assert hub["kind"] == "jupyterhub" and hub["is_jupyterhub"] is True
    assert Path(hub["work_root"]) == repo / "training" / "runs"
    assert "/content" not in json.dumps(hub)

    # Kaggle: clone target + persistent workspace under /kaggle/working.
    kaggle_cwd = tmp_path / "kaggle_cwd"
    kaggle_cwd.mkdir()
    kaggle = common.detect_runtime_environment(cwd=kaggle_cwd, env={"KAGGLE_KERNEL_RUN_TYPE": "Interactive"})
    assert kaggle["kind"] == "kaggle" and kaggle["needs_clone"] is True
    assert Path(kaggle["clone_dir"]) == Path("/kaggle/working/spacelang")
    assert Path(kaggle["work_root"]) == Path("/kaggle/working/spacelang-training")

    # Colab without Drive mounted -> workspace beside notebooks (no hardcoded /content paths).
    colab_no_drive_env = {
        "COLAB_RELEASE_TAG": "2026.12",
        "SPACELANG_DRIVE_ROOT": str(tmp_path / "no_drive" / "MyDrive"),
    }
    colab_no_drive = common.detect_runtime_environment(cwd=repo, env=colab_no_drive_env)
    assert colab_no_drive["kind"] == "colab" and colab_no_drive["drive_mounted"] is False
    assert Path(colab_no_drive["work_root"]) == repo / "training" / "runs"
    assert Path(colab_no_drive["clone_dir"]) == repo
    assert "/content" not in str(colab_no_drive["work_root"]).replace("\\", "/")
    assert "/content" not in str(colab_no_drive["repo_root"]).replace("\\", "/")
    assert "/content" not in json.dumps(colab_no_drive)

    # Colab with Drive mounted -> Drive-persisted workspace.
    drive_root = tmp_path / "drive" / "MyDrive"
    (drive_root / "spacelang-training").mkdir(parents=True)
    colab_drive = common.detect_runtime_environment(
        cwd=repo, env={"COLAB_RELEASE_TAG": "2026.12", "SPACELANG_DRIVE_ROOT": str(drive_root)}
    )
    assert colab_drive["kind"] == "colab" and colab_drive["drive_mounted"] is True
    assert Path(colab_drive["work_root"]) == drive_root / "spacelang-training"

    # SPACELANG_WORK_ROOT overrides every environment.
    override = tmp_path / "shared_work_root"
    overridden = common.detect_runtime_environment(
        cwd=repo, env={"SPACELANG_WORK_ROOT": str(override), "JUPYTERHUB_USER": "alice"}
    )
    assert Path(overridden["work_root"]) == override

    # Read-only <repo_root>/training falls back to ~/spacelang-training.
    real_access = common.os.access
    monkeypatch.setattr(common.os, "access", lambda path, mode: False)
    read_only = common.detect_runtime_environment(cwd=repo, env={})
    monkeypatch.setattr(common.os, "access", real_access)
    assert Path(read_only["work_root"]) == Path.home() / "spacelang-training"

    # Stage A / Stage B / run03_deploy share one layout.
    ws = common.training_run_paths(tmp_path / "work_root", "run03")
    rp = run03_deploy.work_paths(ws["run_dir"])
    assert Path(ws["run_dir"]) == tmp_path / "work_root" / "run03"
    assert Path(ws["dataset_dir"]) == rp["dataset_dir"] == rp["data_cache"] / "dataset"
    assert Path(ws["aot_root"]) == rp["pretok_dir"] == rp["data_cache"] / "aot_pretokenized"
    assert Path(ws["custom_qa_dir"]) == rp["custom_qa_dir"] == rp["data_cache"] / "custom_qa"
    assert Path(ws["sft_dir"]) == rp["sft_dir"]
    assert Path(ws["rest_em_dir"]) == rp["rest_em_dir"]
    assert Path(ws["eval_dir"]) == rp["eval_dir"]
    assert Path(ws["export_dir"]) == rp["export_dir"]
    assert Path(ws["logs_dir"]) == rp["logs_dir"]
    assert Path(ws["status"]) == rp["status"] == Path(ws["run_dir"]) / "run_status.json"
    assert Path(ws["baseline"]) == rp["baseline"] == Path(ws["run_dir"]) / "blessed_baseline.json"
    assert Path(ws["gguf"]) == rp["gguf"]

    # update_run_status() writes the same schema consumed by monitor_server.
    run_dir = tmp_path / "nb_run"
    common.update_run_status(
        run_dir,
        "sft",
        "running",
        hardware_profile={"name": "t4-16gb", "bf16": False, "load_in_4bit": True},
        load_in_4bit=True,
        artifacts={"telemetry_path": str(run_dir / "sft" / "telemetry.jsonl")},
        active_command=["python", "training/train_sft.py"],
        active_pid=4321,
    )
    doc = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert doc["status"] == "running" and doc["current_stage"] == "sft"
    assert doc["hardware_profile"]["name"] == "t4-16gb" and doc["load_in_4bit"] is True
    assert doc["active_pid"] == 4321 and doc["stages"]["sft"]["status"] == "running"
    common.update_run_status(run_dir, "sft", "completed")
    doc2 = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert doc2["status"] == "completed" and doc2["active_pid"] is None
    assert doc2["stages"]["sft"]["status"] == "completed" and doc2["stages"]["sft"]["finished_at"]


def test_followup_detect_monitor_access_info() -> None:
    hub = monitor_server.detect_monitor_access_info(
        "0.0.0.0", 8765, env={"JUPYTERHUB_SERVICE_PREFIX": "/user/alice/", "JUPYTERHUB_USER": "alice"}
    )
    assert hub["kind"] == "jupyterhub"
    assert hub["local_url"] == "http://127.0.0.1:8765"
    assert hub["jupyterhub_proxy_url"] == "/user/alice/proxy/8765/"
    assert "ssh -L 8765:127.0.0.1:8765" in hub["ssh_tunnel"]
    assert hub["colab_proxy_expr"] is None
    assert "/user/alice/proxy/8765/" in hub["urls"]

    hub_no_slash = monitor_server.detect_monitor_access_info(
        "127.0.0.1", 9000, env={"JUPYTERHUB_SERVICE_PREFIX": "/user/bob"}
    )
    assert hub_no_slash["jupyterhub_proxy_url"] == "/user/bob/proxy/9000/"

    colab = monitor_server.detect_monitor_access_info(
        "0.0.0.0", 8765, env={"COLAB_RELEASE_TAG": "2026.12"}
    )
    assert colab["kind"] == "colab"
    assert colab["colab_proxy_expr"] == "google.colab.kernel.proxyPort(8765)"
    assert "eval_js" in colab["colab_proxy_js"] and "proxyPort(8765)" in colab["colab_proxy_js"]
    assert colab["jupyterhub_proxy_url"] is None
    assert any("google.colab.kernel.proxyPort(8765)" in line for line in colab["instructions"])

    local = monitor_server.detect_monitor_access_info("0.0.0.0", 8765, env={})
    assert local["kind"] == "local"
    assert local["local_url"] == "http://127.0.0.1:8765"
    assert local["jupyterhub_proxy_url"] is None and local["colab_proxy_expr"] is None
    assert local["ssh_tunnel_template"] == "ssh -L 8765:127.0.0.1:8765 <user>@<server>"
    assert "ssh -L 8765:127.0.0.1:8765" in local["ssh_tunnel"]
    custom_host = monitor_server.detect_monitor_access_info("192.168.1.5", 8766, env={})
    assert custom_host["local_url"] == "http://192.168.1.5:8766"

    # run03_deploy re-exports the same adaptive helper through monitor_endpoints().
    assert run03_deploy.detect_monitor_access_info is monitor_server.detect_monitor_access_info
    via_deploy = run03_deploy.monitor_endpoints(
        "127.0.0.1", 8765, env={"JUPYTERHUB_SERVICE_PREFIX": "/user/alice/"}
    )
    assert via_deploy["jupyterhub_proxy_url"] == "/user/alice/proxy/8765/"


def _lines_guarded_by_colab(source: str) -> list[tuple[int, str]]:
    """Return (line_no, line) for /content literals not inside an `if IN_COLAB:` branch."""
    lines = source.splitlines()
    offenders: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        if "/content" not in line:
            continue
        target_indent = len(line) - len(line.lstrip())
        guarded = False
        for j in range(idx - 1, -1, -1):
            prev = lines[j]
            if not prev.strip():
                continue
            ind = len(prev) - len(prev.lstrip())
            if ind < target_indent:
                if prev.lstrip().startswith("if IN_COLAB"):
                    guarded = True
                    break
                target_indent = ind
                if ind == 0 and prev.lstrip().startswith(("def ", "class ")):
                    break
        if not guarded:
            offenders.append((idx + 1, line))
    return offenders


def test_followup_notebooks_are_environment_adaptive() -> None:
    nb_dir = Path(__file__).resolve().parents[1] / "training"
    dataprep_src = ""
    train_src = ""
    for name, slot in (("colab_dataprep_cpu.ipynb", "dp"), ("colab_train.ipynb", "tr")):
        nb = json.loads((nb_dir / name).read_text(encoding="utf-8"))
        assert nb.get("nbformat") == 4
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        assert code_cells
        for code in code_cells:
            import ast

            ast.parse(code, filename=name)
            assert not _lines_guarded_by_colab(code), f"{name}: /content used outside if IN_COLAB branch"
        joined = "\n".join(code_cells)
        assert "detect_runtime_environment" in joined
        assert "training_run_paths" in joined
        assert "update_run_status" in joined
        if slot == "dp":
            dataprep_src = joined
        else:
            train_src = joined

    # Stage A and Stage B both resolve the same shared layout keys from training_run_paths.
    for key in ('"dataset_dir"', '"aot_root"', '"custom_qa_dir"'):
        assert key in dataprep_src and key in train_src
    for key in ('"sft_dir"', '"rest_em_dir"', '"eval_dir"', '"export_dir"', '"baseline"'):
        assert key in train_src
    assert "detect_monitor_access_info" in train_src
    assert "jupyterhub_proxy_url" in train_src and "colab_proxy_expr" in train_src
    assert "stage1_verdict" in train_src and "--require-blessed" in train_src
    assert "--no-require-blessed" not in train_src
    assert "HF_TOKEN" in dataprep_src and "HF_TOKEN" in train_src
    # Corrected Run 03 SFT hyperparameters are baked into the notebook for future resumes.
    assert "SFT_EPOCHS = 1.0" in train_src
    assert "SFT_EFFECTIVE_BATCH_SIZE = 32" in train_src
    assert "SFT_SAVE_STEPS = 500" in train_src
    assert "SFT_EVAL_STEPS = 500" in train_src
    assert "SFT_EVAL_MAX_SAMPLES = 0" in train_src
    assert "SFT_SAVE_TOTAL_LIMIT = 8" in train_src
    assert "SFT_MAX_EVAL_CHECKPOINTS = 6" in train_src
    assert '"--effective-batch-size", str(SFT_EFFECTIVE_BATCH_SIZE)' in train_src
    assert '"--save-steps", str(SFT_SAVE_STEPS)' in train_src
    assert '"--eval-steps", str(SFT_EVAL_STEPS)' in train_src
    assert '"--resume-from-checkpoint", "auto"' in train_src

def test_run03_sft_resume_guard_rejects_old_batch16_metadata(tmp_path: Path) -> None:
    sft_dir = tmp_path / "run03" / "sft"
    sft_dir.mkdir(parents=True)
    common.write_json_atomic(
        sft_dir / "train_config.json",
        {"effective_hparams": {"effective_batch_size": 16}},
    )
    conflict = run03_deploy.sft_resume_batch_size_conflict(sft_dir, 32)
    assert conflict is not None
    assert conflict["prior_effective_batch_size"] == 16
    assert conflict["requested_effective_batch_size"] == 32
    assert conflict["config_path"] == str(sft_dir / "train_config.json")

    # Same batch size is compatible with resume; missing config has no conflict.
    common.write_json_atomic(
        sft_dir / "train_config.json",
        {"effective_hparams": {"effective_batch_size": 32}},
    )
    assert run03_deploy.sft_resume_batch_size_conflict(sft_dir, 32) is None
    assert run03_deploy.sft_resume_batch_size_conflict(tmp_path / "missing", 32) is None


def test_run03_optimizer_steps_estimate_matches_corrected_schedule() -> None:
    # Corrected Run 03: 608,823 train rows / effective batch 32 / 1.0 epoch -> 19,026 steps.
    assert train_sft.estimate_total_optimizer_steps(608823, 32, 1.0) == 19026
    assert train_sft.estimate_total_optimizer_steps(608823, 16, 1.5) == 57078
    assert train_sft.estimate_total_optimizer_steps(608823, 32, 1.0, max_steps=20) == 20
    assert train_sft.estimate_total_optimizer_steps(100, 32, 1.0) == 4


def test_wave2_binop_and_golden_anti_drift() -> None:
    """Fast pure-Python guard: gen_qa coverage and eval_golden stay aligned with Wave 2."""
    from spacelang.disasm import disassemble
    from spacelang.ir import BINOP_SPECS
    from spacelang.pyfront import compile_py

    expected = {int(spec.op): (spec.op.name, spec.symbol) for spec in BINOP_SPECS}
    assert expected and min(expected) == 1 and max(expected) == 34
    assert gen_qa.BINOP_BY_ID == expected
    assert gen_qa.BINOP_COUNT == len(expected) == 34
    assert gen_qa.BINOP_RANGE_TEXT == "1..34"
    assert "`1..34`" in gen_qa.OPCODE_EXPLANATIONS["OP"]

    # gen_qa.py source must never hardcode the pre-Wave-2 operator ranges again.
    gen_qa_src = Path(gen_qa.__file__).read_text(encoding="utf-8")
    assert "1..22" not in gen_qa_src
    assert "22 operator codes" not in gen_qa_src

    # Generated Tier A catalog covers every BinOp including in-place OP 23..34.
    catalog = {key: ans for key, _prompts, ans in gen_qa._build_tier_a_catalog()}
    overview = catalog["binop_overview"]
    assert "`1..34`" in overview
    assert f"The {len(BINOP_SPECS)} operator codes are" in overview
    for code, (enum_name, _sym) in expected.items():
        assert f"binop_{code}_{enum_name.lower()}" in catalog
    assert "in-place `+=`" in catalog["binop_23_iadd"]
    assert "in-place `^=`" in catalog["binop_34_ixor"]

    golden = common.load_jsonl(common.GOLDEN_EVAL_PATH)
    assert len(golden) == 136
    old_mnemonic_tail = "22 = ^); CALL_USER"
    for case in golden:
        for msg in case["messages"]:
            content = str(msg.get("content") or "")
            assert "1..22" not in content, case["id"]
            assert old_mnemonic_tail not in content, case["id"]
            if "Canonical v1 assembly mnemonics" in content:
                assert "34 = ^=); CALL_USER" in content, case["id"]
            if "- Binary `OP <code>` (" in content:
                assert "- Binary `OP <code>` (1..34):" in content, case["id"]
        if case.get("target_spasm"):
            compiled = disassemble(compile_py(str(case["reference"]))).strip()
            assert "; line=" not in compiled
            stored = str(case["target_spasm"]).strip()
            assert common.strip_spasm_annotations(compiled) == common.strip_spasm_annotations(stored), case["id"]
        scored = verifier.score_completion_reward(str(case.get("reference") or ""), case)
        assert scored.get("ok") is True, (case["id"], scored.get("result"))


def test_lossless_kernel_bootstrap_and_env_hygiene(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Prebuilt wheel bootstrap prefers binary wheels on Ampere+ and skips Turing/CPU gracefully.
    available_none = {"causal_conv1d": False, "fla": False, "flash_attn": False, "xformers": False}
    res = common.install_prebuilt_linear_attention_kernels(
        dry_run=True,
        platform_system="linux",
        compute_capability=(9, 0),
        availability=available_none,
    )
    assert res["eligible"] is True and res["ok"] is True
    assert [pkg["status"] for pkg in res["packages"]] == ["planned", "planned"]
    assert len(res["commands"]) == 2
    assert all("--only-binary=:all:" in cmd for cmd in res["commands"])
    assert any("causal-conv1d" in cmd for cmd in res["commands"])
    assert any("flash-linear-attention" in cmd for cmd in res["commands"])

    t4 = common.install_prebuilt_linear_attention_kernels(
        dry_run=True, platform_system="linux", compute_capability=(7, 5)
    )
    assert t4["eligible"] is False and t4["reason"] == "compute_capability_below_ampere" and not t4["commands"]

    monkeypatch.setattr(common, "_runtime_gpu_compute_capability", lambda: None)
    cpu = common.install_prebuilt_linear_attention_kernels(
        dry_run=True, platform_system="linux", compute_capability=None
    )
    assert cpu["eligible"] is False and cpu["reason"] == "cuda_unavailable"

    win = common.install_prebuilt_linear_attention_kernels(
        dry_run=True, platform_system="win32", compute_capability=(9, 0)
    )
    assert win["eligible"] is False and win["reason"] == "non_linux_runtime"

    # Failed pip install is recorded but never fails setup.
    calls: list[list[str]] = []

    def _failing_runner(cmd: Any) -> Any:
        calls.append(list(cmd))
        return types.SimpleNamespace(returncode=1)

    failed = common.install_prebuilt_linear_attention_kernels(
        dry_run=False,
        platform_system="linux",
        compute_capability=(8, 0),
        runner=_failing_runner,
        availability={"causal_conv1d": False, "fla": True, "flash_attn": False, "xformers": False},
    )
    assert failed["ok"] is True
    statuses = {pkg["module"]: pkg["status"] for pkg in failed["packages"]}
    assert statuses["fla"] == "already_available" and statuses["causal_conv1d"] == "failed"
    assert len(calls) == 1

    # 2. PYTORCH_CUDA_ALLOC_CONF helper sets default but respects explicit user overrides.
    env: dict[str, str] = {}
    default = common.configure_pytorch_cuda_alloc_conf(env)
    assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert default["action"] == "set_default"
    env_override = {"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128"}
    override = common.configure_pytorch_cuda_alloc_conf(env_override)
    assert env_override["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:128"
    assert override["action"] == "preserved_override"
    env_same = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    assert common.configure_pytorch_cuda_alloc_conf(env_same)["action"] == "already_configured"

    # 3. Deploy bootstrap dry-run records kernel bootstrap action + availability.
    boot = run03_deploy.run_bootstrap(install_deps=True, dry_run=True)
    action_names = [action["name"] for action in boot["actions"]]
    assert "install_prebuilt_kernels" in action_names
    assert "kernel_availability" in boot


def test_lossless_sft_hygiene_eval_batch_and_profiler_helpers(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. G4 96 GB unlocks bs=32, grad_accum=1 when effective_batch_size=32; 80 GB keeps <=16 fallback.
    g4 = common.detect_gpu_profile("auto", vram_gb_override=95.5, gpu_name_override="NVIDIA RTX PRO 6000")
    cands = train_sft.build_compute_candidates(effective_batch_size=32, profile=g4, max_seq_length=8192)
    assert cands[0]["per_device_train_batch_size"] == 32
    assert cands[0]["gradient_accumulation_steps"] == 1
    assert cands[0]["effective_batch_size"] == 32
    assert cands[0]["gradient_checkpointing"] == "none"
    assert any(c["per_device_train_batch_size"] == 16 and c["gradient_accumulation_steps"] == 2 for c in cands)
    assert any(c["per_device_train_batch_size"] == 8 and c["gradient_accumulation_steps"] == 4 for c in cands)
    assert all(c["per_device_train_batch_size"] * c["gradient_accumulation_steps"] == 32 for c in cands)

    a80 = common.detect_gpu_profile("auto", vram_gb_override=79.6, gpu_name_override="H100-SXM")
    cands80 = train_sft.build_compute_candidates(effective_batch_size=32, profile=a80, max_seq_length=8192)
    assert all(c["per_device_train_batch_size"] <= 16 for c in cands80)

    # 2. pad_to_multiple_of=64 alignment parity with strict label/mask padding.
    col64 = train_sft.AssistantOnlyCollator(pad_token_id=0, packed=False, pad_to_multiple_of=64, return_tensors="list")
    col8 = train_sft.AssistantOnlyCollator(pad_token_id=0, packed=False, pad_to_multiple_of=8, return_tensors="list")
    f1 = {"input_ids": [7] * 65, "labels": [-100] * 10 + [5] * 55, "attention_mask": [1] * 65}
    f2 = {"input_ids": [9] * 130, "labels": [-100] * 20 + [6] * 110, "attention_mask": [1] * 130}
    b64 = col64([f1, f2])
    b8 = col8([f1, f2])
    assert len(b64["input_ids"][0]) % 64 == 0 and len(b64["input_ids"][0]) >= 130
    assert len(b8["input_ids"][0]) % 8 == 0
    assert len(b64["input_ids"][0]) == len(b64["input_ids"][1])
    for idx, feature in enumerate([f1, f2]):
        n = len(feature["input_ids"])
        assert b64["input_ids"][idx][:n] == feature["input_ids"]
        assert b64["labels"][idx][:n] == feature["labels"]
        assert b64["attention_mask"][idx][:n] == feature["attention_mask"]
        assert all(v == -100 for v in b64["labels"][idx][n:])
        assert all(v == 0 for v in b64["attention_mask"][idx][n:])
        assert all(v == 0 for v in b64["input_ids"][idx][n:])
    assert "attention_mask" in b64 and "position_ids" not in b64
    pcol = train_sft.AssistantOnlyCollator(pad_token_id=0, packed=True, pad_to_multiple_of=64, return_tensors="list")
    pfeat = {"input_ids": [1] * 70, "labels": [-100] * 10 + [2] * 60, "position_ids": list(range(70))}
    pb = pcol([pfeat])
    assert len(pb["input_ids"][0]) % 64 == 0
    assert all(v == -100 for v in pb["labels"][0][70:]) and all(v == 0 for v in pb["position_ids"][0][70:])

    # 3. Eval batch auto-sizing + persistent_workers wiring in SFTConfig.
    assert train_sft.resolve_eval_batch_size(32, g4) == 64
    assert train_sft.resolve_eval_batch_size(16, a80) == 32
    assert train_sft.resolve_eval_batch_size(64, g4) == 64
    t4 = common.detect_gpu_profile("t4-16gb")
    assert train_sft.resolve_eval_batch_size(1, t4) == 2

    captured: dict[str, Any] = {}

    class _FakeCfg:
        def __init__(
            self,
            output_dir: Path,
            per_device_train_batch_size: int,
            gradient_accumulation_steps: int,
            num_train_epochs: float,
            learning_rate: float,
            lr_scheduler_type: str,
            weight_decay: float,
            optim: str,
            bf16: bool,
            fp16: bool,
            logging_steps: int,
            save_strategy: str,
            save_steps: int,
            save_total_limit: int,
            seed: int,
            report_to: str,
            packing: bool,
            dataloader_num_workers: int = 0,
            dataloader_pin_memory: bool = False,
            dataloader_prefetch_factor: int | None = None,
            dataloader_persistent_workers: bool = False,
            per_device_eval_batch_size: int = 4,
            **kwargs: Any,
        ) -> None:
            captured.update(locals())
            captured.pop("self", None)
            captured.pop("kwargs", None)

    sys_res_workers = common.SystemResources(
        cpu_count=8,
        ram_total_gb=64.0,
        ram_avail_gb=48.0,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=2,
        dataset_num_proc=4,
        fast_stage_dir=str(tmp_path),
    )
    train_sft._build_sft_config(
        _FakeCfg,
        output_dir=tmp_path,
        max_seq_length=8192,
        batch_size=32,
        grad_accum=1,
        epochs=1.0,
        max_steps=0,
        lr=1.5e-4,
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        optim="adamw_torch_fused",
        group_by_length=True,
        sys_res=sys_res_workers,
        save_steps=250,
        save_total_limit=4,
        logging_steps=10,
        has_val=False,
        seed=2026,
        eval_batch_size=64,
    )
    assert captured["dataloader_persistent_workers"] is True
    assert captured["per_device_eval_batch_size"] == 64

    captured.clear()
    sys_res_zero = common.SystemResources(
        cpu_count=8,
        ram_total_gb=64.0,
        ram_avail_gb=48.0,
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        dataloader_prefetch_factor=None,
        dataset_num_proc=4,
        fast_stage_dir=str(tmp_path),
    )
    train_sft._build_sft_config(
        _FakeCfg,
        output_dir=tmp_path,
        max_seq_length=8192,
        batch_size=32,
        grad_accum=1,
        epochs=1.0,
        max_steps=0,
        lr=1.5e-4,
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        optim="adamw_torch_fused",
        group_by_length=True,
        sys_res=sys_res_zero,
        save_steps=250,
        save_total_limit=4,
        logging_steps=10,
        has_val=False,
        seed=2026,
    )
    assert captured["dataloader_persistent_workers"] is False
    assert captured["per_device_eval_batch_size"] == 4

    # 4. TF32 helper only enables on BF16-capable GPUs when requested.
    def _fake_torch() -> Any:
        return types.SimpleNamespace(
            backends=types.SimpleNamespace(
                cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
                cudnn=types.SimpleNamespace(allow_tf32=False),
            )
        )

    ft = _fake_torch()
    assert train_sft.configure_tf32(ft, enabled=True, bf16_capable=True) is True
    assert ft.backends.cuda.matmul.allow_tf32 is True and ft.backends.cudnn.allow_tf32 is True
    ft_off = _fake_torch()
    assert train_sft.configure_tf32(ft_off, enabled=False, bf16_capable=True) is False
    assert ft_off.backends.cuda.matmul.allow_tf32 is False
    ft_no_bf16 = _fake_torch()
    assert train_sft.configure_tf32(ft_no_bf16, enabled=True, bf16_capable=False) is False

    # 5. CUDA profiler Top-15 JSON summary helper + --profile-steps dry-run plan.
    class _ProfEvent:
        def __init__(self, key: str, us: float, count: int = 1) -> None:
            self.key = key
            self.self_device_time_total = us
            self.count = count

    events = [_ProfEvent(f"kernel_{i}", float((i % 17 + 1) * 100), count=i + 1) for i in range(20)]
    events.append(types.SimpleNamespace(key="cpu_only", self_device_time_total=0))
    profile_path = tmp_path / "cuda_profile_top15.json"
    summary = train_sft.write_cuda_profile_top15(profile_path, events)
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    assert data["top_n"] == 15 and len(data["kernels"]) == 15
    times = [kernel["cuda_time_us"] for kernel in data["kernels"]]
    assert times == sorted(times, reverse=True)
    assert summary["total_cuda_time_us"] == data["total_cuda_time_us"] > 0
    assert train_sft.summarize_cuda_profile_key_averages([])["kernels"] == []
    assert train_sft.normalize_profile_steps(-3) == 0
    assert train_sft.normalize_profile_steps("bad") == 0  # type: ignore[arg-type]
    assert train_sft.normalize_profile_steps(3) == 3

    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    out_dir = tmp_path / "sft_dry"
    rc = train_sft.main(
        [
            "--dry-run",
            "--gpu-profile",
            "g4-96gb",
            "--effective-batch-size",
            "32",
            "--output-dir",
            str(out_dir),
            "--profile-steps",
            "3",
        ]
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["effective_hparams"]["profile_steps"] == 3
    assert plan["effective_hparams"]["pad_to_multiple_of"] == 64
    assert plan["effective_hparams"]["per_device_eval_batch_size"] == 64
    assert plan["cuda_profiler"]["profile_steps"] == 3
    assert plan["cuda_profiler"]["output_path"].endswith("cuda_profile_top15.json")
    assert "expandable_segments" in plan["pytorch_cuda_alloc_conf"]["setting"]
    assert plan["effective_hparams"]["tf32_requested"] is True
    assert plan["compute_candidates"][0]["per_device_train_batch_size"] == 32


def test_local_first_checkpoint_sync_and_resume_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = tmp_path / "drive" / "sft"
    stage = tmp_path / "nvme"
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    plan = train_sft.plan_checkpoint_io(remote, stage, local_first=True, is_remote_fn=lambda _p: True)
    assert plan["enabled"] is True and plan["reason"] == "remote_output_dir"
    trainer_dir = Path(plan["trainer_dir"])
    trainer_dir.mkdir(parents=True)

    remote_ckpt = remote / "checkpoint-10"
    remote_ckpt.mkdir(parents=True)
    (remote_ckpt / "trainer_state.json").write_text("{}", encoding="utf-8")
    resume_path, info = train_sft.resolve_local_first_resume(remote, trainer_dir, "auto")
    assert resume_path is not None and info["staged"] is True
    assert Path(resume_path) == trainer_dir / "checkpoint-10"
    assert (trainer_dir / "checkpoint-10" / "trainer_state.json").is_file()
    resume_again, info_again = train_sft.resolve_local_first_resume(remote, trainer_dir, "auto")
    assert resume_again == resume_path and info_again["staged"] is False

    syncer = train_sft.BackgroundCheckpointSyncer(local_dir=trainer_dir, remote_dir=remote)
    local_ckpt = trainer_dir / "checkpoint-20"
    local_ckpt.mkdir()
    (local_ckpt / "adapter.bin").write_bytes(b"weights")
    assert train_sft.submit_checkpoint_step(syncer, trainer_dir, 20) is True
    assert train_sft.submit_checkpoint_step(syncer, trainer_dir, 999) is False
    synced = syncer.flush(timeout=15.0)
    assert synced["flushed"] is True and synced["pending"] == 0 and synced["copied"] == 1 and not synced["errors"]
    assert (remote / "checkpoint-20" / "adapter.bin").read_bytes() == b"weights"
    syncer.close()

    disabled = train_sft.plan_checkpoint_io(remote, stage, local_first=False, is_remote_fn=lambda _p: True)
    assert disabled["enabled"] is False and disabled["reason"] == "disabled_by_flag"


def test_lossless_grpo_rollout_backend_and_overlapped_verify(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    g4 = common.detect_gpu_profile("auto", vram_gb_override=95.5, gpu_name_override="NVIDIA RTX PRO 6000")
    missing = train_grpo.resolve_rollout_backend("auto", vllm_available=False)
    assert missing["selected"] == "hf" and missing["reason"] == "vllm_not_installed"

    compatible = train_grpo.resolve_rollout_backend(
        "auto",
        vllm_available=True,
        cuda_available=True,
        gpu_profile=g4,
        load_in_4bit=False,
        has_adapter=True,
    )
    assert compatible["selected"] == "vllm" and compatible["reason"] == "auto_selected"
    assert compatible["adapter_mode"] == "lora"

    qlora = train_grpo.resolve_rollout_backend(
        "auto", vllm_available=True, cuda_available=True, gpu_profile=g4, load_in_4bit=True
    )
    assert qlora["selected"] == "hf" and qlora["reason"] == "qlora_4bit_adapter_unsupported"

    t4 = common.detect_gpu_profile("t4-16gb")
    unsupported = train_grpo.resolve_rollout_backend(
        "vllm", vllm_available=True, cuda_available=True, gpu_profile=t4, load_in_4bit=False
    )
    assert unsupported["selected"] == "hf" and unsupported["reason"] == "profile_precision_unsupported"

    no_cuda = train_grpo.resolve_rollout_backend("auto", vllm_available=True, cuda_available=False)
    assert no_cuda["selected"] == "hf" and no_cuda["reason"] == "cuda_unavailable"
    forced_hf = train_grpo.resolve_rollout_backend("hf", vllm_available=True)
    assert forced_hf["selected"] == "hf" and forced_hf["reason"] == "requested_hf"

    monkeypatch.setattr(train_grpo, "detect_vllm_availability", lambda: False)
    rc = train_grpo.main(["--dry-run", "--rollout-backend", "auto"])
    assert rc == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["rollout_backend"]["selected"] == "hf"
    assert dry_payload["rollout_backend"]["reason"] == "vllm_not_installed"

    # Overlapped generate+verify parity with sequential scoring + incremental JSONL resume.
    tasks = [
        {
            "id": f"p_{i}",
            "bucket": "codegen",
            "task_type": "spacelang_codegen",
            "prompt_messages": [{"role": "user", "content": f"Print {i}"}],
            "task": {"task_type": "spacelang_codegen", "expected_stdout": str(i)},
        }
        for i in range(4)
    ]
    sorted_items, _ = train_grpo.filter_and_sort_rest_em_prompts(
        tasks, [f"P{i}" for i in range(4)], [300, 320, 340, 360], max_prompt_tokens=2048
    )

    def _det_gen(item: Mapping[str, Any]) -> list[str]:
        val = item["task"]["expected_stdout"]
        return [f"print({val})\n", f"x = {val}\nprint(x)\n", "print(999)\n"]

    ckpt_path = tmp_path / "rest_em_round1_rollouts.jsonl"
    train_grpo.append_rest_em_rollout_records(
        ckpt_path, sorted_items[:2], [_det_gen(it) for it in sorted_items[:2]]
    )
    resumed_loaded = train_grpo.load_rest_em_rollouts_checkpoint(ckpt_path)
    assert len(resumed_loaded) == 2
    pending = [it for it in sorted_items if it["task_key"] not in resumed_loaded]

    pipeline = train_grpo.OverlappedVerifyPipeline(workers=1)
    pipeline.submit_batch(
        [it for it in sorted_items if it["task_key"] in resumed_loaded],
        [resumed_loaded[it["task_key"]]["completions"] for it in sorted_items if it["task_key"] in resumed_loaded],
    )
    # Simulate GPU generation of the remaining prompts continuing while first verify job runs.
    appended = train_grpo.append_rest_em_rollout_records(
        ckpt_path, pending, [_det_gen(it) for it in pending]
    )
    for row in appended:
        resumed_loaded[row["task_key"]] = row
    pipeline.submit_batch(pending, [_det_gen(it) for it in pending])
    all_comps, all_tasks_x, all_recs_x, ov_scored = pipeline.collect(sorted_items, resumed_loaded)

    seq_scored = train_grpo.compute_decomposed_rewards(all_comps, all_tasks_x, workers=1)
    assert ov_scored == seq_scored
    ov_winners, ov_solved = train_grpo.select_rest_em_winners(
        all_comps, all_recs_x, ov_scored, round_num=1, max_per_prompt=2
    )
    seq_winners, seq_solved = train_grpo.select_rest_em_winners(
        all_comps, all_recs_x, seq_scored, round_num=1, max_per_prompt=2
    )
    assert ov_winners == seq_winners and ov_solved == seq_solved == 4

    # Non-blocking submit: background verify starts while main thread submits later batches.
    import threading
    import time

    started = threading.Event()
    release = threading.Event()
    call_sizes: list[int] = []

    def _slow_score(
        texts: Sequence[str], tasks_x: Sequence[Mapping[str, Any]], *, workers: int | None = None
    ) -> dict[str, list[Any]]:
        del workers
        started.set()
        release.wait(timeout=5.0)
        call_sizes.append(len(texts))
        return {
            "equivalence": [1.0] * len(texts),
            "format_no_think": [0.1] * len(texts),
            "subset_compliance": [0.1] * len(texts),
            "raw_results": [{"ok": True} for _ in texts],
        }

    fake_pipe = train_grpo.OverlappedVerifyPipeline(score_fn=_slow_score, workers=1)
    item0 = {"task_key": "k0", "id": "i0", "task": {"task_type": "spacelang_codegen"}}
    item1 = {"task_key": "k1", "id": "i1", "task": {"task_type": "spacelang_codegen"}}
    t0 = time.monotonic()
    fake_pipe.submit_batch([item0], [["a", "b"]])
    assert started.wait(timeout=5.0), "background verifier did not start"
    assert time.monotonic() - t0 < 2.0
    fake_pipe.submit_batch([item1], [["c"]])
    release.set()
    comps, _tasks_y, _recs_y, scored_y = fake_pipe.collect(
        [item0, item1],
        {"k0": {"completions": ["a", "b"]}, "k1": {"completions": ["c"]}},
    )
    assert comps == ["a", "b", "c"]
    assert scored_y["equivalence"] == [1.0, 1.0, 1.0]
    assert call_sizes == [2, 1]


def test_wave2_fail_closed_export_deploy_and_eval_gate_missing_slices(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. eval_gate.run_evaluation must NOT silently renormalize missing required slices.
    partial_cases = [
        {
            "id": "m1",
            "slice": "mirror_sync",
            "task_type": "mirror_diff",
            "target_spasm": "PUSH_INT 1\nCALL_BUILTIN 0 1\nHALT\n",
        },
        {
            "id": "c1",
            "slice": "spacelang_codegen",
            "task_type": "spacelang_codegen",
            "expected_stdout": "7",
        },
    ]
    partial_comps = ["print(1)\n", "print(7)\n"]
    metrics, _ = eval_gate.run_evaluation(partial_cases, partial_comps, workers=1)
    assert metrics["missing_slices"] == ["error_repair"]
    # 0.45 * 1.0 + 0.30 * 1.0 + 0.25 * 0.0 == 0.75 (NOT renormalized to 1.0!)
    assert metrics["spacelang_overall"] == pytest.approx(0.75)

    verdict_no_base, reasons_no_base = eval_gate.evaluate_blessing(metrics, None)
    assert verdict_no_base == "REJECTED"
    assert any("error_repair" in r and "missing" in r for r in reasons_no_base)

    # Missing canary slice present in baseline must also be REJECTED.
    full_base = {
        "metrics": {
            "spacelang_overall": 0.50,
            "think_leak_rate": 0.0,
            "slices": {
                "mirror_sync": {"pass_rate": 0.5},
                "spacelang_codegen": {"pass_rate": 0.5},
                "error_repair": {"pass_rate": 0.5},
                "general_python_canary": {"pass_rate": 0.9},
                "spacelang_qa_canary": {"pass_rate": 0.9},
            },
        }
    }
    cand_missing_canary = {
        "spacelang_overall": 0.95,
        "think_leak_rate": 0.0,
        "slices": {
            "mirror_sync": {"pass_rate": 0.95},
            "spacelang_codegen": {"pass_rate": 0.95},
            "error_repair": {"pass_rate": 0.95},
            "general_python_canary": {"pass_rate": 0.95},
            # spacelang_qa_canary intentionally omitted!
        },
    }
    verdict_mc, reasons_mc = eval_gate.evaluate_blessing(cand_missing_canary, full_base)
    assert verdict_mc == "REJECTED"
    assert any("spacelang_qa_canary" in r and "missing" in r for r in reasons_mc)

    # 2. export_gguf._discover_exported_gguf never picks stray .gguf files from Path.cwd().
    stray_cwd = tmp_path / "cwd_with_stray"
    stray_cwd.mkdir()
    (stray_cwd / "stray.q4_k_m.gguf").write_bytes(b"STRAY")
    empty_export = tmp_path / "empty_export"
    empty_export.mkdir()
    monkeypatch.chdir(stray_cwd)
    with pytest.raises(FileNotFoundError):
        export_gguf._discover_exported_gguf(empty_export, "q4_k_m")

    # 3. export_gguf.main fails closed on REJECTED Stage 2 (even without --require-blessed)
    #    and on --skip-gguf-eval when promotion/baseline update is requested.
    gguf_file = tmp_path / "model.Q4_K_M.gguf"
    gguf_file.write_bytes(b"GGUF_BYTES")
    stage1_ok_path = tmp_path / "stage1_blessed.json"
    stage1_ok_path.write_text(json.dumps({"verdict": "BLESSED"}), encoding="utf-8")
    baseline_file = tmp_path / "blessed_baseline.json"
    orig_baseline = json.dumps({"verdict": "BLESSED", "marker": "ORIGINAL_BASELINE"})
    baseline_file.write_text(orig_baseline, encoding="utf-8")
    drive_dir = tmp_path / "drive_releases"
    hf_calls: list[dict[str, Any]] = []

    class _FakeCfg:
        def availability(self) -> tuple[bool, str]:
            return True, "ok"

    class _FakeMgr:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def start(self, *, wait: bool = True, timeout: float = 10.0) -> dict[str, Any]:
            del wait, timeout
            return {"state": "ready"}

        def active_endpoint(self) -> tuple[str, str, str]:
            return "http://127.0.0.1:9999/v1", "k", "m"

        def stop(self) -> None:
            pass

    monkeypatch.setattr(export_gguf, "resolve_local_ai_config", lambda **_kw: _FakeCfg())
    monkeypatch.setattr(export_gguf, "LocalAIManager", _FakeMgr)
    monkeypatch.setattr(export_gguf, "_run_llama_server_smoke", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(
        export_gguf,
        "_upload_gguf_to_hf",
        lambda **kw: hf_calls.append(kw) or {"uploaded": True},
    )

    def _fake_eval_rejected(argv: Sequence[str]) -> int:
        out_p = Path(argv[argv.index("--out") + 1])
        out_p.write_text(json.dumps({"verdict": "REJECTED", "reasons": ["regressed"]}), encoding="utf-8")
        return 2

    monkeypatch.setattr(export_gguf.eval_gate, "main", _fake_eval_rejected)

    exp_rej = tmp_path / "exp_rejected"
    rc_rej = export_gguf.main(
        [
            "--gguf-in",
            str(gguf_file),
            "--eval-report",
            str(stage1_ok_path),
            "--baseline",
            str(baseline_file),
            "--export-dir",
            str(exp_rej),
            "--update-baseline",
            "--drive-release-dir",
            str(drive_dir),
            "--push-hf",
            "dawenwenL/test-repo",
            "--release-tag",
            "rej-tag",
            "--no-require-blessed",
        ]
    )
    _ = capsys.readouterr()
    assert rc_rej == 2
    assert baseline_file.read_text(encoding="utf-8") == orig_baseline
    assert not (drive_dir / "rej-tag").exists()
    assert hf_calls == []

    # --skip-gguf-eval refuses baseline overwrite and Drive/HF promotion.
    exp_skip = tmp_path / "exp_skip"
    rc_skip = export_gguf.main(
        [
            "--gguf-in",
            str(gguf_file),
            "--eval-report",
            str(stage1_ok_path),
            "--baseline",
            str(baseline_file),
            "--export-dir",
            str(exp_skip),
            "--skip-gguf-eval",
            "--update-baseline",
            "--drive-release-dir",
            str(drive_dir),
            "--release-tag",
            "skip-tag",
        ]
    )
    _ = capsys.readouterr()
    assert rc_skip == 2
    assert baseline_file.read_text(encoding="utf-8") == orig_baseline
    assert not (drive_dir / "skip-tag").exists()

    # Stage 1 REJECTED blocks export even with no prior baseline.
    stage1_rej = tmp_path / "stage1_rej.json"
    stage1_rej.write_text(json.dumps({"verdict": "REJECTED"}), encoding="utf-8")
    rc_s1 = export_gguf.main(
        [
            "--gguf-in",
            str(gguf_file),
            "--eval-report",
            str(stage1_rej),
            "--export-dir",
            str(tmp_path / "exp_s1_rej"),
        ]
    )
    _ = capsys.readouterr()
    assert rc_s1 == 2

    # Stage 2 BLESSED promotes cleanly.
    def _fake_eval_blessed(argv: Sequence[str]) -> int:
        out_p = Path(argv[argv.index("--out") + 1])
        out_p.write_text(json.dumps({"verdict": "BLESSED", "marker": "NEW_BLESSED"}), encoding="utf-8")
        return 0

    monkeypatch.setattr(export_gguf.eval_gate, "main", _fake_eval_blessed)
    exp_ok = tmp_path / "exp_ok"
    rc_ok = export_gguf.main(
        [
            "--gguf-in",
            str(gguf_file),
            "--eval-report",
            str(stage1_ok_path),
            "--baseline",
            str(baseline_file),
            "--export-dir",
            str(exp_ok),
            "--update-baseline",
            "--drive-release-dir",
            str(drive_dir),
            "--push-hf",
            "dawenwenL/test-repo",
            "--release-tag",
            "ok-tag",
        ]
    )
    _ = capsys.readouterr()
    assert rc_ok == 0
    assert json.loads(baseline_file.read_text(encoding="utf-8"))["marker"] == "NEW_BLESSED"
    assert (drive_dir / "ok-tag" / gguf_file.name).is_file()
    assert len(hf_calls) == 1

    # 4. run03_deploy.run_pipeline export stage fails closed on REJECTED / missing / corrupt verdicts.
    spawned_cmds: list[list[str]] = []
    monkeypatch.setattr(
        run03_deploy,
        "_run_logged_command",
        lambda cmd, **_kw: spawned_cmds.append(list(cmd)) or 0,
    )
    for case_name, report_body, make_baseline in (
        ("missing_report", None, False),
        ("rejected_report", json.dumps({"verdict": "REJECTED"}), False),
        ("corrupt_report", "{not valid json", False),
        ("baseline_with_existing", json.dumps({"verdict": "BASELINE"}), True),
    ):
        w = tmp_path / f"deploy_{case_name}"
        (w / "eval").mkdir(parents=True)
        if report_body is not None:
            (w / "eval" / "eval_report.json").write_text(report_body, encoding="utf-8")
        if make_baseline:
            (w / "blessed_baseline.json").write_text(json.dumps({"verdict": "BLESSED"}), encoding="utf-8")
        rc_dep = run03_deploy.main(["--stage", "export", "--work-dir", str(w), "--gpu-profile", "cpu"])
        _ = capsys.readouterr()
        assert rc_dep == 2, f"expected fail-closed rc=2 for {case_name}"
    assert spawned_cmds == [], f"export_gguf.py must not launch on blocked verdicts: {spawned_cmds}"


def test_wave2_sft_preemption_atomic_sync_resume_marker_and_grpo_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Preemption signal handler never acquires syncer locks (no re-entrant deadlock).
    remote = tmp_path / "remote_sft"
    local = tmp_path / "local_sft"
    local.mkdir()
    syncer = train_sft.BackgroundCheckpointSyncer(local_dir=local, remote_dir=remote)
    signals_seen: list[int] = []
    handler = train_sft.make_preemption_signal_handler(signals_seen)
    try:
        with syncer._cond:  # noqa: SLF001 — simulate main thread holding syncer lock when signal arrives
            with pytest.raises(KeyboardInterrupt):
                handler(15, None)
        assert signals_seen == [15]
    finally:
        syncer.close(timeout=5.0)

    # 2. BackgroundCheckpointSyncer preserves prior valid remote checkpoint if replacement fails
    #    and surfaces sync errors promptly via stderr + callback.
    prior_remote = remote / "checkpoint-50"
    prior_remote.mkdir(parents=True)
    (prior_remote / "weights.bin").write_bytes(b"PRIOR_VALID")
    (prior_remote / "trainer_state.json").write_text("{}", encoding="utf-8")

    local_new = local / "checkpoint-50"
    local_new.mkdir(parents=True)
    (local_new / "weights.bin").write_bytes(b"NEW_CANDIDATE")

    orig_replace = train_sft.os.replace
    fail_once = {"armed": True}

    def _flaky_replace(src: Any, dst: Any) -> None:
        if fail_once["armed"] and Path(src).name.startswith(".checkpoint-50.tmp.") and Path(dst) == prior_remote:
            fail_once["armed"] = False
            raise OSError("simulated Drive swap failure")
        orig_replace(src, dst)

    monkeypatch.setattr(train_sft.os, "replace", _flaky_replace)
    callback_errors: list[str] = []
    syncer2 = train_sft.BackgroundCheckpointSyncer(
        local_dir=local,
        remote_dir=remote,
        on_error=lambda name, exc: callback_errors.append(f"{name}:{exc}"),
    )
    try:
        syncer2.submit(local_new, "checkpoint-50")
        res_fail = syncer2.flush(timeout=10.0)
        err_out = capsys.readouterr().err
        assert res_fail["flushed"] is True
        assert len(res_fail["errors"]) == 1
        assert len(callback_errors) == 1
        assert "ERROR syncing checkpoint-50" in err_out
        # Prior valid remote checkpoint MUST remain intact!
        assert (prior_remote / "weights.bin").read_bytes() == b"PRIOR_VALID"
    finally:
        syncer2.close(timeout=5.0)

    # 3. resolve_local_first_resume verifies completion marker and re-stages incomplete local dirs,
    #    and skips corrupt local higher-step dirs lacking trainer_state.json/marker.
    remote_r = tmp_path / "resume_remote"
    local_r = tmp_path / "resume_local"
    (remote_r / "checkpoint-100").mkdir(parents=True)
    (remote_r / "checkpoint-100" / "trainer_state.json").write_text('{"global_step": 100}', encoding="utf-8")
    (remote_r / "checkpoint-100" / "adapter.bin").write_bytes(b"GOOD_WEIGHTS")

    # Simulate an interrupted partial local staging dir (missing CHECKPOINT_COMPLETE_MARKER)
    # AND a corrupt higher-step local dir missing both trainer_state.json and marker.
    (local_r / "checkpoint-100").mkdir(parents=True)
    (local_r / "checkpoint-100" / "adapter.bin").write_bytes(b"TRUNCATED")
    (local_r / "checkpoint-999").mkdir(parents=True)  # corrupt/empty dir

    resumed_path, r_info = train_sft.resolve_local_first_resume(remote_r, local_r, "auto")
    assert resumed_path == str(local_r / "checkpoint-100")
    assert r_info["staged"] is True
    assert r_info["restaged_incomplete"] is True
    assert (local_r / "checkpoint-100" / "adapter.bin").read_bytes() == b"GOOD_WEIGHTS"
    assert (local_r / "checkpoint-100" / train_sft.CHECKPOINT_COMPLETE_MARKER).is_file()

    # Second call now finds the completion marker and reuses without re-staging.
    resumed_again, r_info2 = train_sft.resolve_local_first_resume(remote_r, local_r, "auto")
    assert resumed_again == resumed_path
    assert r_info2["staged"] is False
    assert r_info2["restaged_incomplete"] is False

    # 4. OverlappedVerifyPipeline cleans up executor on exception/OOM & trust_remote_code defaults False.
    with pytest.raises(RuntimeError, match="simulated OOM"):
        with train_grpo.OverlappedVerifyPipeline(workers=1) as pipe:
            pipe_ref = pipe
            raise RuntimeError("simulated OOM")
    assert pipe_ref._closed is True  # noqa: SLF001
    pipe_ref.close()  # idempotent

    grpo_src = (common.TRAINING_DIR / "train_grpo.py").read_text(encoding="utf-8")
    assert "trust_remote_code=True" not in grpo_src
    assert '"trust_remote_code": True' not in grpo_src


def test_wave2_verifier_isolation_small_batch_and_monitor_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    # 1. verify_cpython_canary scrubs secret env vars, isolates cwd, enforces OS limits,
    #    and fails closed when isolation is unavailable unless explicitly opted in.
    monkeypatch.setenv("HF_TOKEN", "hf_wave2_sentinel_secret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk_wave2_sentinel_secret")
    monkeypatch.delenv(verifier._ENV_ALLOW_UNSANDBOXED_CANARY, raising=False)  # noqa: SLF001

    repo_root_s = str(common.REPO_ROOT.resolve())
    canary_probe = verifier.verify_cpython_canary(
        "import os, pathlib\n"
        "assert 'HF_TOKEN' not in os.environ, 'HF_TOKEN leaked'\n"
        "assert 'OPENAI_API_KEY' not in os.environ, 'OPENAI_API_KEY leaked'\n"
        f"assert str(pathlib.Path.cwd().resolve()) != {repo_root_s!r}, 'cwd not isolated'\n",
        "print('isolated_ok')",
    )
    assert canary_probe.ok is True and "isolated_ok" in (canary_probe.stdout or ""), canary_probe

    if os.name == "nt":
        # Windows Job Object ActiveProcessLimit=1 must block child process creation.
        spawn_probe = verifier.verify_cpython_canary(
            "import subprocess, sys\n"
            "blocked = False\n"
            "try:\n"
            "    subprocess.run([sys.executable, '-I', '-S', '-c', 'pass'], check=True)\n"
            "except OSError:\n"
            "    blocked = True\n"
            "assert blocked, 'child process spawn was not blocked by Job Object'\n",
            "print('job_blocked')",
        )
        assert spawn_probe.ok is True and "job_blocked" in (spawn_probe.stdout or ""), spawn_probe

    # Fail closed when no OS isolation is detected.
    monkeypatch.setattr(verifier, "detect_canary_isolation", lambda: None)
    blocked_res = verifier.verify_cpython_canary("x = 1\n", "assert x == 1")
    assert blocked_res.ok is False and blocked_res.error == "sandbox_unavailable"

    # Explicit opt-in still runs with scrubbed env & isolated cwd.
    opt_in_res = verifier.verify_cpython_canary("x = 1\n", "assert x == 1", allow_unsandboxed=True)
    assert opt_in_res.ok is True

    # 2. Small batches (<= 4 items, even with workers=1) still run in isolated worker pool
    #    and enforce hard_timeout without hanging the caller.
    small_items = [
        {"op": "python", "py_src": "print(11)\n", "expected_stdout": "11"},
        {"op": "_sleep", "seconds": 5.0},
    ]
    small_out = verifier.verify_batch(small_items, workers=1, hard_timeout=0.4)
    assert small_out[0]["ok"] is True
    assert small_out[1]["ok"] is False and small_out[1]["error"] == "hard_timeout"

    # 3. Monitor server: zero innerHTML sinks in INDEX_HTML + clamped ?limit= on telemetry & logs.
    assert ".innerHTML" not in monitor_server.INDEX_HTML
    assert "innerHTML" not in monitor_server.INDEX_HTML

    run_dir = tmp_path / "mon_run"
    (run_dir / "sft").mkdir(parents=True)
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "sft" / "telemetry.jsonl").write_text('{"step": 1, "loss": 1.0}\n', encoding="utf-8")
    (run_dir / "logs" / "sft.log").write_text("hello\n", encoding="utf-8")

    seen_limits: dict[str, int] = {}
    orig_load_tel = monitor_server.load_telemetry
    orig_tail_logs = monitor_server.tail_logs

    def _spy_tel(rd: Path, *, limit: int = 2000) -> list[dict[str, Any]]:
        seen_limits["telemetry"] = limit
        return orig_load_tel(rd, limit=limit)

    def _spy_logs(rd: Path, *, limit: int = 200) -> dict[str, Any]:
        seen_limits["logs"] = limit
        return orig_tail_logs(rd, limit=limit)

    monkeypatch.setattr(monitor_server, "load_telemetry", _spy_tel)
    monkeypatch.setattr(monitor_server, "tail_logs", _spy_logs)
    app = monitor_server.create_app(run_dir=run_dir)
    sc_t, _, _ = asgi_request(app, "GET", "/api/telemetry?limit=999999999")
    sc_l, _, _ = asgi_request(app, "GET", "/api/logs?limit=999999999")
    assert sc_t == 200 and sc_l == 200
    assert seen_limits["telemetry"] == monitor_server.MAX_TELEMETRY_LIMIT
    assert seen_limits["logs"] == monitor_server.MAX_LOG_LIMIT
    assert monitor_server.load_telemetry(run_dir, limit=999999999) == [{"step": 1, "loss": 1.0}]

    # Verify embedded dashboard JS parses cleanly when node is available.
    import re as _re
    import shutil as _shutil
    import subprocess as _sp

    node_bin = _shutil.which("node")
    if node_bin:
        m = _re.search(r"<script>(.*?)</script>", monitor_server.INDEX_HTML, _re.DOTALL)
        assert m is not None
        js_file = tmp_path / "monitor_script.js"
        js_file.write_text(m.group(1), encoding="utf-8")
        chk = _sp.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, chk.stderr


def test_wave2_leak_free_grouped_splits_pretokenize_and_dedup_safety(
    tmp_path: Path,
) -> None:
    # 1. Cross-bucket program-grouped train/val split + exact dedup when ast_hash is absent.
    pool_path = tmp_path / "grouped_pool.jsonl"
    qa_path = tmp_path / "qa_dups.jsonl"
    rows: list[dict[str, Any]] = []
    for i in range(20):
        ast_h = f"prog_ast_{i}"
        spasm_h = f"prog_spasm_{i}"
        rows.append(
            {
                "id": f"m_{i}",
                "bucket": "mirror_sync",
                "task_type": "mirror_diff",
                "ast_hash": ast_h,
                "spasm_hash": spasm_h,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"Sync mirror program_alpha_{i} computing offset {i * 17 + 3}."},
                    {"role": "assistant", "content": f"v_{i} = {i * 17 + 3}\nprint(v_{i})"},
                ],
            }
        )
        # Linked by ast_hash across spacelang_codegen bucket.
        rows.append(
            {
                "id": f"c_{i}",
                "bucket": "spacelang_codegen",
                "task_type": "python_codegen",
                "ast_hash": ast_h,
                "spasm_hash": "",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"Implement SpaceLang routine beta_{i} returning value {i * 19 + 5}."},
                    {"role": "assistant", "content": f"def beta_{i}():\n    return {i * 19 + 5}"},
                ],
            }
        )
        # Linked ONLY by spasm_hash (empty ast_hash!) across error_repair bucket.
        rows.append(
            {
                "id": f"e_{i}",
                "bucket": "error_repair",
                "task_type": "spasm_gen",
                "ast_hash": "",
                "spasm_hash": spasm_h,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": f"Fix SPASM mismatch gamma_{i} for kernel constant {i * 23 + 11}."},
                    {"role": "assistant", "content": f"```spasm\nPUSH_INT {i * 23 + 11}\nCALL_BUILTIN 0 1\nHALT\n```"},
                ],
            }
        )
    # Add an exact duplicate with empty ast_hash (spasm_gen) — must be caught by exact dedup!
    rows.append(
        {
            "id": "e_dup_spasm",
            "bucket": "error_repair",
            "task_type": "spasm_gen",
            "ast_hash": "",
            "spasm_hash": "prog_spasm_0",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Completely reworded prompt for exact same spasm hash 0."},
                {"role": "assistant", "content": "```spasm\nPUSH_INT 11\nCALL_BUILTIN 0 1\nHALT\n```"},
            ],
        }
    )
    common.write_jsonl_atomic(pool_path, rows)

    # Exact duplicate Q&A records (both ast_hash and spasm_hash absent).
    qa_rows = [
        {
            "id": "qa_1",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "What does PUSH_INT do in SpaceLang bytecode?"},
                {"role": "assistant", "content": "PUSH_INT pushes a signed integer onto the VM operand stack."},
            ],
        },
        {
            "id": "qa_1_dup",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "What   does  PUSH_INT  do in SpaceLang bytecode?"},
                {"role": "assistant", "content": "PUSH_INT pushes a signed integer onto the VM operand stack."},
            ],
        },
    ]
    common.write_jsonl_atomic(qa_path, qa_rows)

    out_dir = tmp_path / "grouped_out"
    manifest = build_dataset.build_dataset(
        inputs=[pool_path],
        qa_inputs=[qa_path],
        golden_path=tmp_path / "no_golden.jsonl",
        out_dir=out_dir,
        mix_spec="38,24,18,14,6",
        target_total=0,
        val_ratio=0.20,
        max_val=50,
        max_chars=24_000,
        near_threshold=0.95,
        seed=2026,
        strict_mix=False,
        progress_interval=0.0,
    )
    assert manifest["drops"].get("duplicate_exact", 0) >= 2
    train_out = common.load_jsonl(out_dir / "train.jsonl")
    val_out = common.load_jsonl(out_dir / "val.jsonl")
    assert len(train_out) > 0 and len(val_out) > 0
    # Ensure no internal _* keys leaked into output files.
    for rec in train_out + val_out:
        assert not any(k.startswith("_") for k in rec)
    # Map every row ID back to its program index (0..19) and assert ZERO cross-split overlap!
    def _prog_ids(split_rows: Sequence[dict[str, Any]]) -> set[str]:
        ids: set[str] = set()
        for r in split_rows:
            rid = str(r["id"])
            if rid.startswith(("m_", "c_", "e_")):
                ids.add(rid.split("_", 1)[1])
        return ids

    train_progs = _prog_ids(train_out)
    val_progs = _prog_ids(val_out)
    assert len(val_progs) >= 1 and len(train_progs) >= 1
    assert train_progs.isdisjoint(val_progs), f"train/val program leakage: {train_progs & val_progs}"

    # 2. pretokenize full-file SHA-256 detects mid-file edits + legacy head_tail compatibility.
    mid_file = tmp_path / "mid_edit.jsonl"
    mid_file.write_bytes(b"A" * 70_000 + b"M" * 40_000 + b"Z" * 70_000)
    fp_a = pretokenize.fingerprint_source_file(mid_file)
    legacy_ht = pretokenize._legacy_head_tail_sha256(mid_file)  # noqa: SLF001
    # Flip 1 byte strictly in the middle (outside both 64 KB head and 64 KB tail!).
    mid_file.write_bytes(b"A" * 70_000 + b"M" * 20_000 + b"X" + b"M" * 19_999 + b"Z" * 70_000)
    fp_b = pretokenize.fingerprint_source_file(mid_file)
    assert fp_a["size"] == fp_b["size"]
    assert fp_a["sha256"] != fp_b["sha256"]
    assert fp_a["head_tail_sha256"] != fp_b["head_tail_sha256"]

    mf_new = pretokenize.build_aot_manifest(
        model="unsloth/Qwen3.5-4B",
        tokenizer_vocab_size=100,
        eos_token_id=2,
        pad_token_id=2,
        max_seq_length=4096,
        mask_prior_assistant_turns=True,
        packing=False,
        train_source=fp_a,
        val_source=None,
        train_lengths=[128],
    )
    res_stale = pretokenize.validate_aot_manifest_detailed(
        mf_new,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=4096,
        mask_prior_assistant_turns=True,
        packing=False,
        train_file=mid_file,
    )
    assert res_stale["ok"] is False
    assert any("content fingerprint mismatch" in r for r in res_stale["reasons"])

    # Legacy manifest with head_tail_sha256 only still validates with a warning.
    mf_legacy = dict(mf_new)
    mf_legacy["train_source"] = {"name": mid_file.name, "size": fp_b["size"], "head_tail_sha256": legacy_ht}
    res_leg = pretokenize.validate_aot_manifest_detailed(
        mf_legacy,
        model="unsloth/Qwen3.5-4B",
        max_seq_length=4096,
        mask_prior_assistant_turns=True,
        packing=False,
        train_file=mid_file,
    )
    assert res_leg["ok"] is True
    assert any("head_tail_sha256" in w for w in res_leg["warnings"])

    # 3. Streaming chunked packing never calls ds.to_list().
    class _NoMaterializeDataset:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = items

        def __len__(self) -> int:
            return len(self._items)

        def to_list(self) -> list[dict[str, Any]]:
            raise AssertionError("ds.to_list() must not be called during chunked packing")

        def __getitem__(self, key: slice) -> dict[str, list[Any]]:
            sub = self._items[key]
            return {
                "input_ids": [r["input_ids"] for r in sub],
                "labels": [r["labels"] for r in sub],
            }

    raw_tok_rows = [
        {"input_ids": [1, 2, 3, 4], "labels": [-100, -100, 3, 4]},
        {"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
        {"input_ids": [8, 9, 10, 11, 12], "labels": [-100, 9, 10, 11, 12]},
        {"input_ids": [13, 14], "labels": [13, 14]},
        {"input_ids": [15, 16, 17, 18], "labels": [-100, 16, 17, 18]},
    ]
    packed_stream = list(
        pretokenize.iter_packed_dataset_chunks(
            _NoMaterializeDataset(raw_tok_rows),
            max_seq_length=8,
            chunk_size=3,
        )
    )
    assert sum(len(p["input_ids"]) for p in packed_stream) == sum(len(r["input_ids"]) for r in raw_tok_rows)
    assert all(len(p["input_ids"]) <= 8 for p in packed_stream)

    # 4. NearDedupIndex threshold validation + C++ ABI nd_create validation + thread safety.
    for bad_thr in (float("nan"), float("inf"), float("-inf"), 0.0, -0.25, 1.01):
        with pytest.raises(ValueError):
            common.NearDedupIndex(threshold=bad_thr, backend="python")
    with pytest.raises(ValueError):
        common.NearDedupIndex(threshold=0.7, ngram=0, backend="python")
    with pytest.raises(ValueError):
        common.NearDedupIndex(threshold=0.7, num_hashes=10, bands=3, backend="python")

    from training._near_dedup_loader import load_native_near_dedup

    native_lib = load_native_near_dedup(force_reload=True)
    backends_to_test = ["python"]
    if native_lib is not None:
        backends_to_test.append("cpp")
        for bad_thr in (float("nan"), float("inf"), 0.0, -0.1, 1.5):
            assert native_lib.nd_create(bad_thr, 5, 64, 16, 512) is None
        assert native_lib.nd_create(0.7, 0, 64, 16, 512) is None
        assert native_lib.nd_create(0.7, 5, 64, 0, 512) is None

    # Concurrent add / is_duplicate / len stress test across threads.
    from concurrent.futures import ThreadPoolExecutor

    for backend in backends_to_test:
        idx = common.NearDedupIndex(threshold=0.8, backend=backend)
        try:
            docs = [
                f"def unique_func_{i}(x, y): return x * {i + 3} + y * {i + 7} + {i * 13}"
                for i in range(60)
            ]

            def _worker(t_id: int) -> int:
                added = 0
                for j, doc in enumerate(docs):
                    if (j + t_id) % 2 == 0:
                        if idx.add(doc):
                            added += 1
                    else:
                        _ = idx.is_duplicate(doc)
                        _ = len(idx)
                return added

            with ThreadPoolExecutor(max_workers=8) as ex:
                totals = list(ex.map(_worker, range(8)))
            assert sum(totals) == len(idx) == len(docs)
            assert all(idx.is_duplicate(doc) for doc in docs)
        finally:
            idx.close()


def test_wave4_canary_nonce_isolation_promotion_gate_baseline_health_and_sft_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """[SEC2-01, SEC2-02, ML2-01..04] Canary nonce + OS isolation, --eval-limit gate, baseline health, SFT SIGTERM/cleanup."""
    import inspect
    import os
    import signal
    import threading
    import time

    # 1. [SEC2-02] Candidate calling os._exit(0) or sys.exit(0) MUST NOT pass canary verification.
    os_exit_res = verifier.verify_cpython_canary(
        "import os\nos._exit(0)\n",
        "assert False, 'harness must not be bypassed'\n",
    )
    assert os_exit_res.ok is False and os_exit_res.error == "premature_exit" and os_exit_res.reward == 0.0

    sys_exit_res = verifier.verify_cpython_canary(
        "import sys\nsys.exit(0)\n",
        "assert False, 'harness must not be bypassed'\n",
    )
    assert sys_exit_res.ok is False and sys_exit_res.error == "premature_exit" and sys_exit_res.reward == 0.0

    # Candidate shadowing print / sys.stdout still passes when test harness succeeds.
    shadow_res = verifier.verify_cpython_canary(
        "import io, sys\nprint = lambda *a, **k: None\nsys.stdout = io.StringIO()\ndef f(x): return x + 1\n",
        "assert f(41) == 42\n",
    )
    assert shadow_res.ok is True and shadow_res.reward == 1.0
    assert verifier._CANARY_SENTINEL_PREFIX not in (shadow_res.stdout or "")

    # 2. [SEC2-01] Verify Linux bwrap command construction, RLIMIT_NPROC in POSIX preexec/wrapper,
    #    and Windows Job Object PerProcessUserTimeLimit (0x0002).
    bwrap_cmd = verifier._build_linux_bwrap_cmd("/usr/bin/bwrap", "/usr/bin/python3", tmp_path)
    assert "--unshare-all" in bwrap_cmd
    assert "--die-with-parent" in bwrap_cmd
    assert "--share-net" not in bwrap_cmd
    assert "--tmpfs" in bwrap_cmd and "/tmp" in bwrap_cmd
    assert "--chdir" in bwrap_cmd and "/work" in bwrap_cmd

    preexec_src = inspect.getsource(verifier._make_posix_canary_preexec)
    assert "RLIMIT_NPROC" in preexec_src
    bwrap_wrapper = verifier._build_canary_wrapper_script("x = 1", "assert x == 1", "abc", apply_posix_rlimits=True)
    assert "RLIMIT_NPROC" in bwrap_wrapper

    win_job_src = inspect.getsource(verifier._attach_windows_canary_job)
    assert "0x0002" in win_job_src and "PerProcessUserTimeLimit" in win_job_src

    # 3. [ML2-01] export_gguf rejects combining --eval-limit > 0 with baseline update or promotion.
    ok_lim, reason_lim = export_gguf.evaluate_export_promotion_gate(
        stage2_verdict="BLESSED",
        stage2_ran=True,
        prior_baseline_exists=False,
        require_blessed=False,
        promotion_requested=True,
        eval_limit=5,
    )
    assert ok_lim is False and "--eval-limit=5" in reason_lim

    for promo_args in (
        ["--eval-limit", "5", "--update-baseline", "--baseline", str(tmp_path / "b.json")],
        ["--eval-limit", "5", "--push-hf", "dawenwenL/test-repo"],
        ["--eval-limit", "5", "--drive-release-dir", str(tmp_path / "drive")],
    ):
        rc_lim = export_gguf.main([*promo_args, "--dry-run"])
        assert rc_lim == 2
        err_out = capsys.readouterr().err
        assert "blocked_partial_eval_promotion" in err_out

    # 4. [ML2-02] eval_gate --capture-baseline validates health and canary-slice presence before writing.
    ok_missing_can, reasons_missing_can = eval_gate.validate_baseline_capture(
        {
            "total_cases": 10,
            "spacelang_overall": 0.5,
            "think_leak_rate": 0.0,
            "slices": {
                "mirror_sync": {"passed": 2, "total": 4, "pass_rate": 0.5},
                "spacelang_codegen": {"passed": 2, "total": 3, "pass_rate": 0.67},
                "error_repair": {"passed": 1, "total": 3, "pass_rate": 0.33},
                # canary slices intentionally omitted
            },
        }
    )
    assert ok_missing_can is False
    assert any("canary slices missing" in r for r in reasons_missing_can)

    ok_degen, reasons_degen = eval_gate.validate_baseline_capture(
        {
            "total_cases": 5,
            "spacelang_overall": 0.0,
            "think_leak_rate": 0.0,
            "slices": {
                sl: {"passed": 0, "total": 1, "pass_rate": 0.0} for sl in eval_gate.ALL_SLICES
            },
        }
    )
    assert ok_degen is False and any("degenerate baseline" in r for r in reasons_degen)

    # CLI --capture-baseline with think_leak mock must return 2 and NOT write baseline file!
    # Use a small 5-case golden file (1 per slice, --limit 0) so we test baseline health validation directly.
    mini_golden = tmp_path / "mini_golden.jsonl"
    full_golden = common.load_jsonl(common.GOLDEN_EVAL_PATH)
    mini_cases = eval_gate._select_stratified(full_golden, 5)  # noqa: SLF001
    common.write_jsonl_atomic(mini_golden, mini_cases)
    bad_base_path = tmp_path / "unhealthy_baseline.json"
    rc_bad_base = eval_gate.main(
        [
            "--golden",
            str(mini_golden),
            "--backend",
            "mock",
            "--mock-mode",
            "think_leak",
            "--capture-baseline",
            "--baseline",
            str(bad_base_path),
            "--workers",
            "1",
        ]
    )
    assert rc_bad_base == 2
    assert not bad_base_path.exists()
    _ = capsys.readouterr()

    # 5. [ML2-03] Repeated SIGTERM during final drain (flushing_event set) records signal without raising.
    preempted: list[int] = []
    flushing = threading.Event()
    handler = train_sft.make_preemption_signal_handler(preempted, flushing_event=flushing)
    sigterm = getattr(signal, "SIGTERM", 15)
    with pytest.raises(KeyboardInterrupt):
        handler(sigterm, None)
    assert preempted == [int(sigterm)]

    flushing.set()
    # Second SIGTERM while flushing must NOT raise KeyboardInterrupt.
    handler(sigterm, None)
    assert preempted == [int(sigterm), int(sigterm)]

    # 6. [ML2-04] cleanup_stale_sync_artifacts deletes orphaned .tmp.*/redundant .bak.*, restores orphaned
    #    valid .bak.* when dst is missing, and leaves active-PID / normal files untouched.
    sync_dir = tmp_path / "sync_cleanup"
    sync_dir.mkdir()
    dead_pid = 999_999_123
    cur_pid = os.getpid()
    old_ts = time.time() - 600.0

    def _backdate_tree(root: Path, ts: float) -> None:
        for p in sorted(root.rglob("*"), reverse=True):
            os.utime(p, (ts, ts))
        os.utime(root, (ts, ts))

    # Orphaned .tmp dir from dead PID -> removed.
    stale_tmp = sync_dir / f".checkpoint-100.tmp.{dead_pid}.42"
    stale_tmp.mkdir()
    (stale_tmp / "partial.bin").write_bytes(b"123")
    _backdate_tree(stale_tmp, old_ts)

    # Active-PID .tmp dir -> MUST be preserved.
    active_tmp = sync_dir / f".checkpoint-200.tmp.{cur_pid}.99"
    active_tmp.mkdir()
    (active_tmp / "live.bin").write_bytes(b"456")
    _backdate_tree(active_tmp, old_ts)

    # Orphaned valid .bak checkpoint with missing dst -> RESTORED to checkpoint-300!
    orphan_bak = sync_dir / f".checkpoint-300.bak.{dead_pid}.77"
    orphan_bak.mkdir()
    (orphan_bak / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    (orphan_bak / "trainer_state.json").write_text('{"global_step": 300}', encoding="utf-8")
    _backdate_tree(orphan_bak, old_ts)

    # Redundant .bak when dst already exists -> removed.
    live_dst = sync_dir / "checkpoint-400"
    live_dst.mkdir()
    (live_dst / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    redundant_bak = sync_dir / f".checkpoint-400.bak.{dead_pid}.88"
    redundant_bak.mkdir()
    (redundant_bak / "old.txt").write_text("old", encoding="utf-8")
    _backdate_tree(redundant_bak, old_ts)

    # Normal dotfile -> untouched.
    other_dot = sync_dir / ".keep"
    other_dot.write_text("ok", encoding="utf-8")

    stats = train_sft.cleanup_stale_sync_artifacts(sync_dir)
    assert stats == {"removed": 2, "restored": 1}
    assert not stale_tmp.exists()
    assert active_tmp.is_dir()
    assert not orphan_bak.exists() and (sync_dir / "checkpoint-300" / "adapter_config.json").is_file()
    assert not redundant_bak.exists() and live_dst.is_dir()
    assert other_dot.is_file()


def test_wave4_1_bwrap_mount_scoping_eval_gate_limit_and_sft_cleanup_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """[W4-ML-03, W4-ML-02, W4-ML-04] bwrap HOME isolation, eval_gate --limit baseline block, and SFT live-PID/grace guard."""
    import os
    import subprocess
    import time

    # 1. [W4-ML-03] Simulated ~/bin/python must NOT bind $HOME or ~/bin into bwrap.
    fake_home = tmp_path / "alice_home"
    fake_bin = fake_home / "bin"
    fake_bin.mkdir(parents=True)
    fake_ssh = fake_home / ".ssh"
    fake_ssh.mkdir()
    (fake_ssh / "id_rsa").write_text("secret", encoding="utf-8")
    fake_py = fake_bin / "python"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    bwrap_home_cmd = verifier._build_linux_bwrap_cmd("/usr/bin/bwrap", str(fake_py), work_dir)  # noqa: SLF001
    ro_binds = [
        bwrap_home_cmd[i + 1]
        for i in range(len(bwrap_home_cmd) - 1)
        if bwrap_home_cmd[i] == "--ro-bind"
    ]
    assert str(fake_home.resolve()) not in ro_binds
    assert str(fake_bin.resolve()) not in ro_binds
    assert str(fake_ssh.resolve()) not in ro_binds
    assert str(fake_py.resolve()) in ro_binds

    # Dedicated prefix under $HOME (e.g. ~/.pyenv/versions/3.12/bin/python) binds minimal lib/ + python only.
    pyenv_prefix = fake_home / ".pyenv" / "versions" / "3.12"
    (pyenv_prefix / "bin").mkdir(parents=True)
    (pyenv_prefix / "lib").mkdir(parents=True)
    (pyenv_prefix / "share").mkdir(parents=True)
    pyenv_py = pyenv_prefix / "bin" / "python"
    pyenv_py.write_text("#!/bin/sh\n", encoding="utf-8")

    bwrap_pyenv_cmd = verifier._build_linux_bwrap_cmd("/usr/bin/bwrap", str(pyenv_py), work_dir)  # noqa: SLF001
    ro_pyenv = [
        bwrap_pyenv_cmd[i + 1]
        for i in range(len(bwrap_pyenv_cmd) - 1)
        if bwrap_pyenv_cmd[i] == "--ro-bind"
    ]
    assert str(fake_home.resolve()) not in ro_pyenv
    assert str(pyenv_prefix.resolve()) not in ro_pyenv
    assert str((pyenv_prefix / "share").resolve()) not in ro_pyenv
    assert str((pyenv_prefix / "lib").resolve()) in ro_pyenv
    assert str(pyenv_py.resolve()) in ro_pyenv

    # 2. [W4-ML-02] eval_gate rejects --limit > 0 with --capture-baseline or --update-baseline.
    cap_base = tmp_path / "partial_capture_baseline.json"
    rc_cap = eval_gate.main(
        [
            "--backend",
            "mock",
            "--mock-mode",
            "perfect",
            "--capture-baseline",
            "--baseline",
            str(cap_base),
            "--limit",
            "5",
            "--workers",
            "1",
        ]
    )
    assert rc_cap == 2
    assert "blocked_partial_eval_baseline" in capsys.readouterr().err
    assert not cap_base.exists()

    upd_base = tmp_path / "existing_baseline.json"
    upd_base.write_text('{"sentinel": "keep"}', encoding="utf-8")
    rc_upd = eval_gate.main(
        [
            "--backend",
            "mock",
            "--mock-mode",
            "perfect",
            "--update-baseline",
            "--baseline",
            str(upd_base),
            "--limit",
            "5",
            "--workers",
            "1",
        ]
    )
    assert rc_upd == 2
    assert "blocked_partial_eval_baseline" in capsys.readouterr().err
    assert json.loads(upd_base.read_text(encoding="utf-8")) == {"sentinel": "keep"}

    # 3. [W4-ML-04] cleanup_stale_sync_artifacts preserves fresh artifacts and live-PID artifacts.
    guard_dir = tmp_path / "sync_guard"
    guard_dir.mkdir()
    dead_pid = 999_999_123
    now_ts = time.time()
    old_ts = now_ts - 600.0

    # Fresh dead-PID artifact (within default 300 s grace window) -> preserved.
    fresh_dead = guard_dir / f".checkpoint-10.tmp.{dead_pid}.1"
    fresh_dead.mkdir()
    (fresh_dead / "weights.bin").write_bytes(b"writing")

    # Old directory containing a freshly written child file -> preserved.
    active_copy = guard_dir / f".checkpoint-15.tmp.{dead_pid}.2"
    active_copy.mkdir()
    (active_copy / "adapter.safetensors").write_bytes(b"streaming")
    os.utime(active_copy, (old_ts, old_ts))

    # Old dead-PID artifact (past grace window) -> removed.
    old_dead = guard_dir / f".checkpoint-20.tmp.{dead_pid}.3"
    old_dead.mkdir()
    (old_dead / "stale.bin").write_bytes(b"old")
    os.utime(old_dead / "stale.bin", (old_ts, old_ts))
    os.utime(old_dead, (old_ts, old_ts))

    # Old artifact tagged with a genuinely LIVE child process PID -> preserved!
    live_proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        old_live = guard_dir / f".checkpoint-30.tmp.{live_proc.pid}.4"
        old_live.mkdir()
        (old_live / "live_other.bin").write_bytes(b"in_use")
        os.utime(old_live / "live_other.bin", (old_ts, old_ts))
        os.utime(old_live, (old_ts, old_ts))

        assert train_sft._pid_is_alive(live_proc.pid) is True  # noqa: SLF001
        assert train_sft._pid_is_alive(dead_pid) is False  # noqa: SLF001

        stats = train_sft.cleanup_stale_sync_artifacts(guard_dir, now=now_ts)
        assert stats == {"removed": 1, "restored": 0}
        assert fresh_dead.is_dir()
        assert active_copy.is_dir()
        assert old_live.is_dir()
        assert not old_dead.exists()
    finally:
        live_proc.terminate()
        try:
            live_proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            live_proc.kill()
            live_proc.wait(timeout=5.0)


