# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for the Dots.OCR recipe and cooperative megakernel."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.parameters import OnlineMXFP8Parameters
from hyperflare_recipes.recipes import aliases, resolve
from hyperflare_recipes.recipes.dots_ocr import contract as dots_contract
from hyperflare_recipes.recipes.dots_ocr import cute_decode_megakernel as mg
from hyperflare_recipes.recipes.dots_ocr import frontend as dots_frontend
from hyperflare_recipes.recipes.dots_ocr.bootstrap import PreparationConfig, _resolve_precision
from hyperflare_recipes.recipes.dots_ocr.config import (
    DotsOCRConfig,
    FEATURES_PER_REQUEST,
    IMAGE_END_TOKEN_ID,
    IMAGE_START_TOKEN_ID,
    IMAGE_TOKEN_ID,
    MAX_PIXELS_CAP,
    PAGE_TOKENS,
    PATCH_CAPACITIES,
    VIDEO_TOKEN_ID,
)
from hyperflare_recipes.recipes.dots_ocr.pool import continuation_layout, page_bytes
from hyperflare_recipes.recipes.dots_ocr.recipe import DotsOCRParameters, RECIPE
from ignition import planning
from ignition.parameters import VisionParameters
from ignition.preparation import runtime_core_pb2 as pb
from ignition.preparation.execution import GraphSignature

ROOT = Path(__file__).resolve().parents[2]


def _sample_config_dict() -> dict:
    return {
        "architectures": ["DotsOCRForCausalLM"],
        "model_type": "dots_ocr",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "num_hidden_layers": 28,
        "num_attention_heads": 12,
        "num_key_value_heads": 2,
        "hidden_act": "silu",
        "attention_bias": True,
        "tie_word_embeddings": False,
        "vocab_size": 151936,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "image_token_id": IMAGE_TOKEN_ID,
        "video_token_id": VIDEO_TOKEN_ID,
        "vision_config": {
            "embed_dim": 1536,
            "hidden_size": 1536,
            "intermediate_size": 4224,
            "num_hidden_layers": 42,
            "num_attention_heads": 12,
            "num_channels": 3,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 1,
            "use_bias": False,
            "post_norm": True,
            "is_causal": False,
            "rms_norm_eps": 1e-5,
        },
    }


def _write_fake_snapshot(snapshot: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / "config.json").write_text(json.dumps(_sample_config_dict()))
    (snapshot / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|endoftext|>"}))
    (snapshot / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "image_processor_type": "Qwen2VLImageProcessor",
                "patch_size": 14,
                "merge_size": 2,
                "temporal_patch_size": 1,
                "min_pixels": 3136,
                "max_pixels": 11289600,
                "image_mean": [0.48145466, 0.4578275, 0.40821073],
                "image_std": [0.26862954, 0.26130258, 0.27577711],
            }
        )
    )
    vocab = {
        "<|endoftext|>": 151643,
        "<|video_pad|>": VIDEO_TOKEN_ID,
        "<|imgpad|>": IMAGE_TOKEN_ID,
        "<|img|>": IMAGE_START_TOKEN_ID,
        "<|endofimg|>": IMAGE_END_TOKEN_ID,
        "<|user|>": 151670,
        "<|endofuser|>": 151671,
        "<|assistant|>": 151672,
        "<|endofassistant|>": 151673,
    }
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    tokenizer.save(str(snapshot / "tokenizer.json"))
    template = (
        "{% for m in messages %}"
        "{% if m['role'] == 'system' %}{{ '<|system|>' + m['content'] + '<|endofsystem|>\\n' }}"
        "{% elif m['role'] == 'user' %}<|user|>{% if m['images'] %}<|img|><|imgpad|><|endofimg|>{% endif %}"
        "{{ m['content'] + '<|endofuser|>' }}"
        "{% elif m['role'] == 'assistant' %}{{ '<|assistant|>' + m['content'] + '<|endofassistant|>' }}{% endif %}"
        "{% endfor %}<|assistant|>"
    )
    (snapshot / "chat_template.json").write_text(json.dumps({"chat_template": template}))


def test_dots_ocr_registration_and_lazy_recipe_import():
    assert "dots-ocr" in aliases()
    resolved = resolve("dots-ocr")
    assert resolved.recipe is RECIPE
    assert resolved.recipe.name == "dots_ocr"
    assert resolved.recipe.served_model_name == "dots.mocr"
    assert resolved.checkpoint.repository == "dots-studio/dots.mocr"
    assert resolved.checkpoint.revision == "6f8b484f2b2ab8f8fb7817ca41b38958776ca9aa"
    assert resolved.checkpoint.architecture == "DotsOCRForCausalLM"
    assert resolve("dots-studio/dots.mocr").checkpoint is resolved.checkpoint
    assert resolve(f"dots-studio/dots.mocr@{resolved.checkpoint.revision}").checkpoint is resolved.checkpoint
    assert resolved.recipe.sampling_defaults.as_dict() == {
        "seed": 0,
        "temperature": 0.1,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.dots_ocr.recipe import RECIPE;"
            " assert RECIPE.name == 'dots_ocr';"
            " assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dots_ocr_rank_costs_and_single_gpu_planning(tmp_path):
    _write_fake_snapshot(tmp_path)
    cfg = DotsOCRConfig.load(tmp_path)
    costs = RECIPE.costs(1, None)
    assert costs.page_bytes == page_bytes(cfg) == 3_670_016
    assert costs.state_row_bytes == continuation_layout(cfg).row_bytes == 3_673_344

    gpu = planning.Gpu(0, "NVIDIA RTX PRO 6000 Blackwell", "GPU-0", 96 << 30, 95 << 30, (12, 0))
    plan = planning.fit(RECIPE, RECIPE.checkpoints[0], (gpu,), parameters=RECIPE.parameters, reserve_bytes=0)
    assert plan.fits and plan.world_size == 1

    with pytest.raises(ValueError, match="TP=1"):
        RECIPE.prepare(
            tmp_path,
            replace(plan, gpus=(gpu, replace(gpu, index=1))),
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
        )
    with pytest.raises(ValueError, match="TP=1"):
        RECIPE.prepare(
            tmp_path,
            plan,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
            ranks=SimpleNamespace(hosts=("a",)),
        )


def test_dots_ocr_config_loading_and_validation(tmp_path):
    _write_fake_snapshot(tmp_path)
    cfg = DotsOCRConfig.load(tmp_path)
    assert (cfg.layers, cfg.hidden, cfg.intermediate) == (28, 1536, 8960)
    assert (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim) == (12, 2, 128)
    assert (cfg.vocabulary, cfg.kv_dtype, cfg.kv_element_bytes, cfg.kv_torch_dtype) == (
        151936,
        "bfloat16",
        2,
        torch.bfloat16,
    )

    cfg_fp8 = DotsOCRConfig.load(tmp_path, online_mxfp8=True, mxfp8_head=True, fp8_vision_attn=True, kv_dtype="float8_e4m3fn")
    assert cfg_fp8.online_mxfp8 and cfg_fp8.mxfp8_vision and cfg_fp8.mxfp8_head and cfg_fp8.fp8_vision_attn
    assert cfg_fp8.kv_element_bytes == 1 and cfg_fp8.kv_torch_dtype == torch.float8_e4m3fn

    with pytest.raises(ValueError, match="kv_dtype"):
        DotsOCRConfig.load(tmp_path, kv_dtype="int8")

    raw = _sample_config_dict()
    raw["model_type"] = "qwen2"
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="model_type"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    raw["hidden_size"] = 2048
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="text config hidden_size"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    del raw["vision_config"]
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="vision_config"):
        DotsOCRConfig.load(tmp_path)

    raw = _sample_config_dict()
    raw["vision_config"]["num_hidden_layers"] = 24
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="vision config num_hidden_layers"):
        DotsOCRConfig.load(tmp_path)


@pytest.mark.parametrize(
    ("enabled", "scope", "expected"),
    [
        (False, None, (False, False, False, False, "bfloat16")),
        (True, None, (True, True, False, True, "bfloat16")),
        (True, "all", (True, True, False, False, "float8_e4m3fn")),
        (True, "all-head", (True, True, True, False, "float8_e4m3fn")),
        (True, "bf16kv", (True, True, False, False, "bfloat16")),
        (True, "all-head-bf16kv", (True, True, True, False, "bfloat16")),
        (True, "bf16kv-fp8vit", (True, True, False, True, "bfloat16")),
        (True, "all-head-bf16kv-fp8vit", (True, True, True, True, "bfloat16")),
        (True, "llm-only", (True, False, False, False, "float8_e4m3fn")),
    ],
)
def test_precision_scope_resolution_and_preparation_config(enabled, scope, expected):
    params = replace(
        RECIPE.parameters,
        online_mxfp8=replace(RECIPE.parameters.online_mxfp8, enabled=enabled, scope=scope),
    )
    assert _resolve_precision(params) == expected

    bad_params = DotsOCRParameters(
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=True,
            scope="unsupported-scope",
            default_scope="unsupported-scope",
            supported_scopes=("unsupported-scope",),
        )
    )
    with pytest.raises(ValueError, match="unsupported dots_ocr online_mxfp8 scope"):
        _resolve_precision(bad_params)

    cfg = PreparationConfig(parameters=RECIPE.parameters)
    assert cfg.vision is True and cfg.request_capacity == 32
    lmo = PreparationConfig(
        parameters=replace(
            RECIPE.parameters,
            vision=VisionParameters(separable_encoder=True, language_model_only=True, image_concurrency=0),
        ),
    )
    assert lmo.vision is False
    with pytest.raises(ValueError, match="non-negative GPU ordinal"):
        PreparationConfig(parameters=RECIPE.parameters, device=-1)
    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=RECIPE.parameters, context=100)
    with pytest.raises(ValueError, match="64-aligned"):
        PreparationConfig(parameters=replace(RECIPE.parameters, prefill_chunk=100))


def test_dots_ocr_frontend_assets_and_contract(tmp_path):
    _write_fake_snapshot(tmp_path)
    settings = dots_frontend.prepare(tmp_path, vision=True)
    assert settings["eos_token_ids"] == [151643, 151672, 151673]
    pm = settings["image"]["patch_merge"]
    assert pm["patch_size"] == 14
    assert pm["max_pixels"] == MAX_PIXELS_CAP
    assert (pm["image_token"], pm["start_token"], pm["end_token"]) == ("<|imgpad|>", "<|img|>", "<|endofimg|>")

    text_only = dots_frontend.prepare(tmp_path, vision=False)
    assert "image" not in text_only

    assets = dots_frontend.runtime_assets(tmp_path)
    assert set(assets) == {"tokenizer", "chat_template"}
    tpl = assets["chat_template"]["text"]
    assert "<|img|><|imgpad|><|endofimg|>" not in tpl
    assert "<|imgpad|>" in tpl
    assert "{%- mark -%}" in tpl

    # Contract validation (with and without vision graphs) using real meta tensors.
    cfg = DotsOCRConfig.load(tmp_path)
    layout = continuation_layout(cfg)
    pages = {
        f"layer{layer}.{kind}": torch.empty((2, PAGE_TOKENS * cfg.num_kv_heads * cfg.head_dim * 2), dtype=torch.uint8, device="meta")
        for layer in range(cfg.layers)
        for kind in ("key", "value")
    }
    pool = SimpleNamespace(layout=layout, pages=pages)
    buffers = {
        "state_pool": torch.empty((4, layout.row_bytes), dtype=torch.uint8, device="meta"),
        "request_pending_token": torch.empty((4,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((4, 16), dtype=torch.int32, device="meta"),
        **{f"cache.{name}": tensor for name, tensor in pages.items()},
    }
    vision_fields = (
        "vision_pixel_values",
        "vision_position_ids",
        "vision_cu_seqlens",
        "vision_num_patches",
        "vision_num_features",
        "vision_slot",
        "vision_generation",
        "vision_feature_offset",
        "vision_feature_slot",
    )
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("token_ids", "sampling_grammar_mask"), speculation_enabled=False),
        "vision512": GraphSignature("vision", 1, 512, vision_fields, speculation_enabled=None),
    }
    with_vis = dots_contract.prepare(
        sigs, buffers, pool, vocabulary=cfg.vocabulary, frontend=dots_frontend.FRONTEND, image_slots=4
    )
    assert with_vis["vision"]["feature_slots"] == 4
    assert with_vis["vision"]["features_per_request"] == FEATURES_PER_REQUEST
    assert with_vis["vision"]["patch_capacities"] == list(PATCH_CAPACITIES)
    assert with_vis["frontend"]["image_preparation"] == pb.PATCH_MERGE_IMAGE_PREPARATION
    assert with_vis["frontend"]["image_layout"] == pb.BRACKETED_IMAGE_LAYOUT

    text_sigs = {"decode1": sigs["decode1"]}
    without_vis = dots_contract.prepare(
        text_sigs, buffers, pool, vocabulary=cfg.vocabulary, frontend=dots_frontend.FRONTEND, image_slots=0
    )
    assert without_vis["vision"]["feature_slots"] == 0
    assert without_vis["vision"]["patch_capacities"] == []
    assert "image_tokens" not in without_vis["frontend"]
    assert "image_preparation" not in without_vis["frontend"]
    assert "image_layout" not in without_vis["frontend"]
    assert dots_contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (65536,)) == dots_contract.c.CodecEncoding.BYTES


def test_megakernel_scratch_layout_and_sm_residency_policy(monkeypatch):
    # Scratch layout and split capacity must not depend on runtime CTA count.
    l_full = mg.megakernel_scratch_layout(1, 376)
    l_half = mg.megakernel_scratch_layout(1, 188)
    l_min = mg.megakernel_scratch_layout(1, 2)
    assert l_full == l_half == l_min
    assert l_full["splits"] == 64
    assert l_full["total_bytes"] % 256 == 0
    for key, val in l_full.items():
        if key not in ("splits", "total_bytes"):
            assert val % 256 == 0

    cuda0 = torch.device("cuda:0")
    # Active SM count across full SKUs, smaller-SM SKUs, and Green Context partitions.
    for sms in (2, 16, 40, 48, 96, 128, 188):
        monkeypatch.setattr(mg, "get_active_sm_count", lambda _dev, s=sms: s)
        assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=2) is True
        assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=1) is True
        assert mg.optimal_num_ctas(cuda0, 1, blocks_per_sm=2) == sms * 2
        assert mg.optimal_num_ctas(cuda0, 1, blocks_per_sm=1) == sms

    # Clean fallback when active SM residency or occupancy drops below floor, on CPU, or B > MAX_BATCH.
    for low_sms in (0, 1):
        monkeypatch.setattr(mg, "get_active_sm_count", lambda _dev, s=low_sms: s)
        assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=2) is False
    monkeypatch.setattr(mg, "get_active_sm_count", lambda _dev: 48)
    assert mg.supports_decode_megakernel(cuda0, 1, blocks_per_sm=0) is False
    assert mg.optimal_num_ctas(cuda0, 1, blocks_per_sm=0) == 0
    assert mg.supports_decode_megakernel(torch.device("cpu"), 1) is False
    assert mg.supports_decode_megakernel(cuda0, 0) is False
    assert mg.supports_decode_megakernel(cuda0, mg.MEGAKERNEL_MAX_BATCH + 1) is False

    # Reject launching below the cooperative CTA floor, and verify num_ctas=None defers resolution
    # inside the custom op by forwarding 0 (keeping fullgraph torch.compile free of graph breaks).
    dummy = torch.empty((1, mg.HIDDEN), dtype=torch.bfloat16)
    dummy_weights = SimpleNamespace(
        norm1_all=dummy,
        norm2_all=dummy,
        w_qkv_all=dummy,
        s_qkv_all=dummy,
        b_qkv_all=dummy,
        w_o_all=dummy,
        s_o_all=dummy,
        w_gu_all=dummy,
        s_gu_all=dummy,
        w_down_all=dummy,
        s_down_all=dummy,
    )
    for bad_ctas in (0, 1):
        with pytest.raises(ValueError, match=f"at least {mg.MEGAKERNEL_MIN_CTAS} CTAs"):
            mg.cute_decode_megakernel_28l(
                dummy,
                torch.zeros((1,), dtype=torch.int64),
                torch.zeros((1,), dtype=torch.int64),
                torch.zeros((1, 4), dtype=torch.int32),
                torch.zeros((1,), dtype=torch.int32),
                torch.zeros((16, 64), dtype=torch.float32),
                torch.zeros((16, 64), dtype=torch.float32),
                dummy_weights,
                torch.zeros((1024,), dtype=torch.uint8),
                [dummy],
                [dummy],
                num_ctas=bad_ctas,
            )

    seen_op_ctas: list[int] = []
    monkeypatch.setattr(mg, "_op_decode_megakernel", lambda *args: seen_op_ctas.append(args[-1]))
    mg.cute_decode_megakernel_28l(
        dummy,
        torch.zeros((1,), dtype=torch.int64),
        torch.zeros((1,), dtype=torch.int64),
        torch.zeros((1, 4), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((16, 64), dtype=torch.float32),
        torch.zeros((16, 64), dtype=torch.float32),
        dummy_weights,
        torch.zeros((1024,), dtype=torch.uint8),
        [dummy],
        [dummy],
    )
    assert seen_op_ctas == [0]


def test_megakernel_cooperative_capture_records_clamp_policy_and_min_sms(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    track_policies = getattr(_static_triton, "track_capture_cooperative_policies", None)
    if track_policies is None:
        policy_local = threading.local()

        def _fallback_record_policy(function: int, policy: str) -> None:
            stack = getattr(policy_local, "stack", None)
            if stack:
                stack[-1][int(function)] = policy

        @contextmanager
        def _fallback_track_policies():
            entry: dict[int, str] = {}
            policy_local.stack = [entry]
            try:
                yield entry
            finally:
                policy_local.stack.pop()

        monkeypatch.setattr(_static_triton, "_CAPTURE_COOPERATIVE_POLICIES_LOCAL", policy_local, raising=False)
        monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", _fallback_record_policy, raising=False)
        track_policies = _fallback_track_policies

    # 1. With both trackers active: records clamp_largest_axis + min_compute_sms == 2 (not 188!).
    fake_compiled = SimpleNamespace(function=0xCAFEBABE)
    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        mg._record_megakernel_cooperative_capture(fake_compiled, 376, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == mg.MEGAKERNEL_MIN_COMPUTE_SMS == 2
    assert pol_tr == {0xCAFEBABE: "clamp_largest_axis"}

    # 2. Policy tracker inactive: conservative ceil(total_ctas / blocks_per_sm) floor.
    with track_capture_min_compute_sms() as sm_tr:
        mg._record_megakernel_cooperative_capture(fake_compiled, 376, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == 188

    # 3. Policy recorder unavailable: conservative floor, no policy recorded.
    monkeypatch.setattr(_static_triton, "record_cooperative_grid_policy", None, raising=False)
    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        mg._record_megakernel_cooperative_capture(fake_compiled, 80, blocks_per_sm=2)
    assert sm_tr["min_compute_sms"] == 40
    assert pol_tr == {}

    # 4. Neither tracker active: clean no-op even without a loaded function handle.
    mg._record_megakernel_cooperative_capture(SimpleNamespace(), 376)


def test_prepared_decoder_falls_back_when_active_sms_below_megakernel_floor(monkeypatch):
    from hyperflare_recipes.recipes.dots_ocr import decoder as dots_decoder

    class _StubOp:
        def __init__(self, *args, **kwargs):
            pass

        def functional(self, **kwargs):
            return self

        def finalize(self, *args, **kwargs):
            pass

    monkeypatch.setattr(dots_decoder, "PreparedEmbedding", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedPagedSchedules", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedDecoderLayer", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedIndexedRMSNorm", _StubOp)
    monkeypatch.setattr(dots_decoder, "PreparedVocabularyProjection", _StubOp)

    cuda0 = torch.device("cuda:0")
    fake_residual = SimpleNamespace(shape=(1, mg.HIDDEN), device=cuda0)
    scratch = SimpleNamespace(
        residual=fake_residual,
        hidden=fake_residual,
        local_logits=fake_residual,
        logits=fake_residual,
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros((1,), dtype=torch.int64),
        live_counts=torch.ones((1,), dtype=torch.int32),
        lengths=torch.zeros((1,), dtype=torch.int32),
        query_start_loc=torch.zeros((2,), dtype=torch.int32),
        sample_indices=torch.zeros((1,), dtype=torch.int64),
    )
    cfg = SimpleNamespace(layers=2, rms_norm_eps=1e-6)
    weights = SimpleNamespace(
        config=cfg,
        embedding=object(),
        layers=[object(), object()],
        norm=object(),
        head=object(),
        stacked_mxfp8=object(),
    )
    pool = SimpleNamespace(attention=lambda i, c: (object(), object()))
    mg_scratch = torch.zeros((256,), dtype=torch.uint8)

    monkeypatch.setattr(dots_decoder, "supports_decode_megakernel", lambda dev, b: False)
    dec_fallback = dots_decoder.PreparedDecoder(
        weights,
        scratch,
        metadata,
        pool,
        cos_table=torch.zeros((16, 64)),
        sin_table=torch.zeros((16, 64)),
        mode="decode",
        session=SimpleNamespace(),
        workspace=SimpleNamespace(),
        name="decode1",
        sample=False,
        megakernel_scratch=mg_scratch,
    )
    assert dec_fallback._use_megakernel is False
    assert len(dec_fallback.layers) == 2

    monkeypatch.setattr(dots_decoder, "supports_decode_megakernel", lambda dev, b: True)
    dec_coop = dots_decoder.PreparedDecoder(
        weights,
        scratch,
        metadata,
        pool,
        cos_table=torch.zeros((16, 64)),
        sin_table=torch.zeros((16, 64)),
        mode="decode",
        session=SimpleNamespace(),
        workspace=SimpleNamespace(),
        name="decode1",
        sample=False,
        megakernel_scratch=mg_scratch,
    )
    assert dec_coop._use_megakernel is True
    assert dec_coop.layers == ()
