"""CPU-only unit tests for Run 02 training/ upgrades and Parquet-safe collection.

Requires zero GPU / torch / unsloth / datasets dependencies so it runs fast across
Python 3.10-3.15 in standard SpaceLang CI.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import types
from typing import Any, Mapping, Sequence

import pytest

pytest.importorskip("training")
from training import (  # noqa: E402
    build_dataset,
    collect_python,
    common,
    eval_gate,
    export_gguf,
    gen_qa,
    gen_synthetic,
    pretokenize,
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
    ann_spasm = disassemble(compile_py(py_src))
    assert "; line=" in ann_spasm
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
