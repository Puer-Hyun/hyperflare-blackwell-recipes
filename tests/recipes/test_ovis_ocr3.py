# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit, planning, contract, and cooperative-grid tests for OvisOCR3."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.ovis_ocr3 import config as ovis_config
from hyperflare_recipes.recipes.ovis_ocr3 import contract as ovis_contract
from hyperflare_recipes.recipes.ovis_ocr3 import cute_decode_megakernel as ovis_mg
from hyperflare_recipes.recipes.ovis_ocr3 import frontend as ovis_frontend
from hyperflare_recipes.recipes.ovis_ocr3 import pool as ovis_pool
from hyperflare_recipes.recipes.ovis_ocr3 import recipe as ovis_recipe
from hyperflare_recipes.recipes.ovis_ocr3 import weights as ovis_weights
from hyperflare_recipes.recipes.ovis_ocr3.bootstrap import PreparationConfig, resolve_precision
from hyperflare_recipes.parameters import OnlineMXFP8Parameters
from ignition.preparation import contract as ignition_contract
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.execution import GraphSignature


def _sample_ovis_ocr3_raw_config() -> dict:
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": ovis_config.IMAGE_TOKEN_ID,
        "video_token_id": ovis_config.VIDEO_TOKEN_ID,
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": ovis_config.HIDDEN,
            "intermediate_size": ovis_config.INTERMEDIATE,
            "num_hidden_layers": ovis_config.NUM_LAYERS,
            "num_attention_heads": ovis_config.Q_HEADS,
            "num_key_value_heads": ovis_config.KV_HEADS,
            "head_dim": ovis_config.HEAD_DIM,
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "linear_conv_kernel_dim": ovis_config.GDN_CONV_KERNEL,
            "linear_key_head_dim": ovis_config.GDN_HEAD_DIM,
            "linear_num_key_heads": ovis_config.GDN_K_HEADS,
            "linear_num_value_heads": ovis_config.GDN_V_HEADS,
            "linear_value_head_dim": ovis_config.GDN_HEAD_DIM,
            "tie_word_embeddings": True,
            "vocab_size": ovis_config.VOCABULARY,
            "rms_norm_eps": ovis_config.RMS_NORM_EPS,
            "layer_types": list(ovis_config.LAYER_TYPES),
            "rope_parameters": {
                "rope_type": "default",
                "partial_rotary_factor": ovis_config.PARTIAL_ROTARY_FACTOR,
                "mrope_interleaved": True,
                "mrope_section": list(ovis_config.MROPE_SECTIONS),
                "rope_theta": ovis_config.ROPE_THETA,
            },
        },
        "vision_config": {
            "model_type": "qwen3_5",
            "depth": ovis_config.VISION_DEPTH,
            "hidden_size": ovis_config.VISION_HIDDEN,
            "num_heads": ovis_config.VISION_HEADS,
            "intermediate_size": ovis_config.VISION_INTERMEDIATE,
            "hidden_act": "gelu_pytorch_tanh",
            "in_channels": ovis_config.VISION_IN_CHANNELS,
            "patch_size": ovis_config.VISION_PATCH_SIZE,
            "temporal_patch_size": ovis_config.VISION_TEMPORAL_PATCH_SIZE,
            "spatial_merge_size": ovis_config.VISION_MERGE_SIZE,
            "num_position_embeddings": ovis_config.VISION_POS_EMBEDS,
            "out_hidden_size": ovis_config.HIDDEN,
            "deepstack_visual_indexes": [],
        },
    }


def test_ovis_ocr3_recipe_registration_and_torch_free_declaration():
    registered = [r for r in recipes() if r.name == "ovis_ocr3"]
    assert len(registered) == 1
    assert registered[0] is ovis_recipe.RECIPE
    assert "ovis-ocr3" in aliases()

    for query in ("ovis-ocr3", "ATH-MaaS/OvisOCR3"):
        resolved = resolve(query)
        assert resolved.recipe is ovis_recipe.RECIPE
        assert resolved.recipe.served_model_name == "OvisOCR3"
        assert resolved.checkpoint.repository == "ATH-MaaS/OvisOCR3"
        assert len(resolved.checkpoint.revision) == 40
        assert resolved.checkpoint.architecture == "Qwen3_5ForConditionalGeneration"
        assert resolved.checkpoint.device_bytes <= resolved.checkpoint.stored_bytes

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.ovis_ocr3.recipe import RECIPE; "
            "assert RECIPE.name == 'ovis_ocr3'; "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_matches_ovis_ocr3_config_positive_and_negative_cases():
    raw = _sample_ovis_ocr3_raw_config()
    assert ovis_config.matches_ovis_ocr3_config(raw)

    # Negative cases: other Qwen3.5 sizes and unrelated architectures.
    assert not ovis_config.matches_ovis_ocr3_config({**raw, "architectures": ["LlamaForCausalLM"]})
    assert not ovis_config.matches_ovis_ocr3_config({**raw, "text_config": None})
    for key, bad_val in (
        ("model_type", "qwen2_text"),
        ("hidden_size", 2560),
        ("intermediate_size", 9216),
        ("num_hidden_layers", 32),
        ("linear_num_key_heads", 32),
        ("linear_num_value_heads", 32),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 4),
        ("head_dim", 128),
        ("tie_word_embeddings", False),
    ):
        bad_text = {**raw["text_config"], key: bad_val}
        assert not ovis_config.matches_ovis_ocr3_config({**raw, "text_config": bad_text})


def test_ovis_ocr3_config_load_rotary_precision_and_preparation_validation(tmp_path):
    raw = _sample_ovis_ocr3_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")

    cfg_bf16 = ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="bfloat16")
    assert cfg_bf16.num_layers == 24
    assert cfg_bf16.hidden == 1024
    assert cfg_bf16.intermediate == 3584
    assert cfg_bf16.vocabulary == 248320
    assert cfg_bf16.kv_torch_dtype == torch.bfloat16
    assert cfg_bf16.kv_element_bytes == 2

    cfg_fp8 = ovis_config.OvisOCR3Config.load(tmp_path, vision=False, kv_dtype="float8_e4m3fn")
    assert cfg_fp8.vision is None
    assert cfg_fp8.kv_torch_dtype == torch.float8_e4m3fn
    assert cfg_fp8.kv_element_bytes == 1

    axes = ovis_config.rotary_axes(raw["text_config"]["rope_parameters"])
    assert axes.shape == (32,)
    assert int((axes == 0).sum()) == 11
    assert int((axes == 1).sum()) == 11
    assert int((axes == 2).sum()) == 10

    with pytest.raises(ValueError, match="must be 'bfloat16' or 'float8_e4m3fn'"):
        ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="int8")

    base_params = ovis_recipe.RECIPE.parameters
    assert resolve_precision(base_params) == (False, False, False, False, "bfloat16")
    for scope in base_params.online_mxfp8.supported_scopes:
        enabled = replace(base_params, online_mxfp8=replace(base_params.online_mxfp8, enabled=True, scope=scope))
        llm_mxfp8, _vit_mxfp8, _head_mxfp8, _fp8_attn, kv_dtype = resolve_precision(enabled)
        assert llm_mxfp8 is True
        assert kv_dtype in ("bfloat16", "float8_e4m3fn")

    bad_scope = replace(
        base_params,
        online_mxfp8=OnlineMXFP8Parameters(
            enabled=True,
            scope="bad-scope",
            supported_scopes=("all", "bad-scope"),
            default_scope="all",
        ),
    )
    with pytest.raises(ValueError, match="unsupported ovis_ocr3 online_mxfp8 scope"):
        resolve_precision(bad_scope)

    prep = PreparationConfig(parameters=base_params)
    assert prep.vision is True
    assert prep.request_capacity >= base_params.max_concurrency

    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=base_params, context=50)
    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(parameters=replace(base_params, prefill_chunk=100))


def test_ovis_ocr3_pool_contract_frontend_and_manifest_verification(tmp_path):
    raw = _sample_ovis_ocr3_raw_config()
    (tmp_path / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    cfg_bf16 = ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="bfloat16")
    cfg_fp8 = ovis_config.OvisOCR3Config.load(tmp_path, kv_dtype="float8_e4m3fn")

    layout_text = ovis_pool.continuation_layout(cfg_bf16, rotary_offset=False)
    layout_image = ovis_pool.continuation_layout(cfg_bf16, rotary_offset=True)
    assert layout_text.row_bytes == ovis_recipe.STATE_ROW_BYTES_TEXT
    assert layout_image.row_bytes == ovis_recipe.STATE_ROW_BYTES_IMAGE
    assert ovis_pool.page_bytes(cfg_bf16) == ovis_recipe.KV_PAGE_BYTES_BF16
    assert ovis_pool.page_bytes(cfg_fp8) == ovis_recipe.KV_PAGE_BYTES_BF16 // 2

    # Checkpoint manifest verification covers all 473 keys.
    expected_shapes = ovis_weights.expected_checkpoint_shapes(vision=True)
    assert len(expected_shapes) == 473
    full_manifest = SimpleNamespace(tensors={k: SimpleNamespace(shape=v) for k, v in expected_shapes.items()})
    report = ovis_weights.verify_checkpoint_manifest(full_manifest, vision=True)
    assert report == {"total_keys": 473, "missing": 0, "unexpected": 0, "shape_mismatches": 0}

    missing_key = next(iter(expected_shapes))
    bad_manifest = SimpleNamespace(
        tensors={k: SimpleNamespace(shape=v) for k, v in expected_shapes.items() if k != missing_key}
    )
    with pytest.raises(ValueError, match="missing"):
        ovis_weights.verify_checkpoint_manifest(bad_manifest, vision=True)

    # Chat template annotation inserts Helios turn marks and rejects templates without markers.
    src_template = "{{- '<|im_start|>system\\n' + content + '<|im_end|>\\n' }}"
    marked = ovis_frontend.annotate_chat_template(src_template)
    assert "{%- mark -%}" in marked
    assert ovis_frontend.annotate_chat_template(marked) == marked
    with pytest.raises(ValueError, match="expected <\\|im_end\\|>"):
        ovis_frontend.annotate_chat_template("plain template")

    # Contract validation for text-only and vision modes.
    pool_fp8 = ovis_pool.ContinuationPool.for_model(cfg_fp8, slots=2, pages=3, device=torch.device("meta"))
    assert ovis_contract.checkpoint_encoding("cache.layer3.key", torch.uint8, (ovis_config.PAGE_TOKENS * 512,)) == (
        ignition_contract.CodecEncoding.FP8_PAGE_512
    )
    buffers = {
        "state_pool": pool_fp8.backing,
        "request_pending_token": torch.empty((2,), dtype=torch.int64, device="meta"),
        "page_tables": torch.empty((2, 4), dtype=torch.int32, device="meta"),
        **pool_fp8.pages,
    }
    sigs = {
        "decode1": GraphSignature("decode", 1, 1, ("token_ids",), speculation_enabled=False),
        "prefill128": GraphSignature("prefill", 1, 128, ("token_ids", "prefill_positions"), speculation_enabled=False),
        "vision512": GraphSignature("vision", 1, 512, ("vision_pixel_values",), speculation_enabled=None),
    }
    mc = ovis_contract.prepare(sigs, buffers, pool_fp8, image_slots=2)
    assert mc["vision"]["feature_slots"] == 2
    assert mc["frontend"]["position_dimensions"] == 3
    assert mc["frontend"]["image_preparation"] == p.QWEN_IMAGE_PREPARATION
    assert mc["frontend"]["image_layout"] == p.QWEN_IMAGE_LAYOUT

    with pytest.raises(ValueError, match="vision graphs require"):
        ovis_contract.prepare(sigs, buffers, pool_fp8, image_slots=0)


def test_ovis_ocr3_megakernel_cooperative_sm_contract(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    assert ovis_mg.MEGAKERNEL_MIN_COMPUTE_SMS == 1
    assert ovis_mg.COOPERATIVE_GRID_POLICY == "clamp_largest_axis"

    # Scratch layout and split count are independent of GPU SM count.
    for batch_size in (1, 2, 4, 8):
        assert ovis_mg.megakernel_scratch_layout(batch_size, 376) == ovis_mg.megakernel_scratch_layout(batch_size, 2)
        assert ovis_mg.megakernel_scratch_layout(batch_size) == ovis_mg.megakernel_scratch_layout(batch_size, 80)

    # optimal_num_ctas sizes to active SMs * min(2, blocks_per_sm) across SKUs and Green Context partitions.
    for active_sms, bps, expected_ctas in (
        (188, 2, 376),
        (188, 4, 376),
        (188, 1, 188),
        (48, 2, 96),
        (40, 2, 80),
        (16, 2, 32),
        (1, 2, 2),
        (1, 1, 1),
    ):
        monkeypatch.setattr(ovis_mg, "get_active_sm_count", lambda _dev, s=active_sms: s)
        monkeypatch.setattr(ovis_mg, "_compiled_blocks_per_sm", lambda _c, block_threads=128, b=bps: b)
        assert ovis_mg.optimal_num_ctas(torch.device("cpu"), 1, compiled=object()) == expected_ctas

    # Cooperative capture registration records clamp_largest_axis + min_compute_sms=1 when policy tracking is active.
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

    fn_handle = 0x72C0
    monkeypatch.setattr(ovis_mg, "_compiled_cu_function_handle", lambda _c: fn_handle)
    monkeypatch.setattr(ovis_mg, "_compiled_blocks_per_sm", lambda _c, block_threads=128: 2)

    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        ovis_mg._record_megakernel_cooperative_capture(object(), 376)
    assert sm_tr["min_compute_sms"] == 1
    assert pol_tr == {fn_handle: "clamp_largest_axis"}

    # Without an active cooperative policy tracker, falls back to conservative grid-derived SM floor.
    with track_capture_min_compute_sms() as sm_tr:
        ovis_mg._record_megakernel_cooperative_capture(object(), 96)
    assert sm_tr["min_compute_sms"] == 48

    # Invalid negative num_ctas fails closed before launch.
    dummy = torch.zeros(1, dtype=torch.int64)
    with pytest.raises(ValueError, match="num_ctas must be nonnegative"):
        ovis_mg._op_decode_megakernel_24l(
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, 0,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy, dummy,
            *([dummy] * 12),
            False, False, -1,
        )
