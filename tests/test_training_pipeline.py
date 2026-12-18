"""CPU-only unit tests for Run 02 training/ upgrades and Parquet-safe collection.

Requires zero GPU / torch / unsloth / datasets dependencies so it runs fast across
Python 3.10-3.15 in standard SpaceLang CI.
"""

from __future__ import annotations

import json
from pathlib import Path
import types
from typing import Any, Mapping, Sequence

import pytest

pytest.importorskip("training")
from training import collect_python, common, train_grpo, train_sft  # noqa: E402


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
    res_pure = train_sft.resolve_packing_mode("auto", hybrid_info=pure_info)
    assert res_pure["packing"] is True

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
    # 1. ReST^EM batch size stays safe under default A100-40 / L4 and scales down with higher k.
    a40 = common.detect_gpu_profile("a100-40")
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=8) == 4
    assert train_grpo.compute_safe_rest_em_batch_size(profile=a40, k_samples=16) == 2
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
