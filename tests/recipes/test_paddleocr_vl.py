# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit and contract tests for the PaddleOCR-VL recipe and shared component extensions."""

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

from hyperflare_recipes.components import paged_batch, paged_tma
from hyperflare_recipes.recipes import aliases, recipes, resolve
from hyperflare_recipes.recipes.paddleocr_vl import bootstrap, config, contract, draft_config, frontend, recipe
from hyperflare_recipes.recipes.paddleocr_vl import cute_decode_megakernel as megakernel
from ignition.declaration import Recipe
from ignition.errors import UsageError
from ignition.parameters import ParameterContext


def _valid_raw_config() -> dict:
    return {
        "model_type": "paddleocr_vl",
        "architectures": ["PaddleOCRVLForConditionalGeneration"],
        "hidden_size": config.HIDDEN,
        "num_hidden_layers": config.NUM_LAYERS,
        "num_attention_heads": config.Q_HEADS,
        "num_key_value_heads": config.KV_HEADS,
        "head_dim": config.HEAD_DIM,
        "intermediate_size": config.INTER,
        "vocab_size": config.VOCABULARY,
        "tie_word_embeddings": False,
        "use_bias": False,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "vision_config": {
            "hidden_size": config.VISION_HIDDEN,
            "num_hidden_layers": config.VISION_LAYERS,
            "num_attention_heads": config.VISION_HEADS,
            "intermediate_size": config.VISION_INTER,
            "patch_size": config.VISION_PATCH_SIZE,
            "layer_norm_eps": 1e-6,
        },
    }


def test_recipe_registration_and_torch_free_declaration():
    assert "paddleocr-vl" in aliases()
    resolved = resolve("paddleocr-vl")
    assert resolved.recipe is recipe.RECIPE
    assert resolved.recipe.name == "paddleocr_vl"
    assert resolved.recipe.served_model_name == "PaddleOCR-VL-1.8"
    assert resolved.checkpoint.repository == "PaddlePaddle/PaddleOCR-VL-1.8"
    assert len(resolved.checkpoint.revision) == 40
    assert resolved.checkpoint.architecture == "PaddleOCRVLForConditionalGeneration"
    if "matches_config" in Recipe.__dataclass_fields__:
        assert resolved.recipe.matches_config is config.matches_paddleocr_vl_config

    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from hyperflare_recipes.recipes.paddleocr_vl.recipe import RECIPE; "
            "assert RECIPE.name == 'paddleocr_vl'; "
            "assert not {'torch', 'transformers', 'flare_heliopause'} & set(sys.modules)",
        ],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_matches_paddleocr_vl_config_positive_and_negative():
    base = _valid_raw_config()
    assert config.matches_paddleocr_vl_config(base) is True

    # Fine-tune metadata differences outside architecture geometry still match.
    finetune = {**base, "transformers_version": "4.56.0", "custom_tag": "ocr-ft"}
    assert config.matches_paddleocr_vl_config(finetune) is True

    negatives = [
        {**base, "model_type": "qwen2_5_vl"},
        {**base, "hidden_size": 2048},
        {**base, "num_hidden_layers": 24},
        {**base, "num_attention_heads": 8},
        {**base, "num_key_value_heads": 4},
        {**base, "head_dim": 64},
        {**base, "intermediate_size": 4096},
        {**base, "vocab_size": 100000},
        {**base, "vision_config": None},
        {**base, "vision_config": {**base["vision_config"], "hidden_size": 1024}},
        {**base, "vision_config": {**base["vision_config"], "num_hidden_layers": 24}},
        {**base, "vision_config": {**base["vision_config"], "num_attention_heads": 12}},
        {**base, "vision_config": {**base["vision_config"], "intermediate_size": 4096}},
        {**base, "vision_config": {**base["vision_config"], "patch_size": 16}},
    ]
    for bad in negatives:
        assert config.matches_paddleocr_vl_config(bad) is False


def test_config_load_draft_config_and_precision_scopes(tmp_path):
    snap = tmp_path / "model"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(_valid_raw_config()), encoding="utf-8")

    cfg = config.PaddleOCRVLConfig.load(snap)
    assert (cfg.layers, cfg.hidden, cfg.intermediate, cfg.num_heads, cfg.num_kv_heads, cfg.head_dim) == (
        18, 1024, 3072, 16, 2, 128
    )
    assert cfg.vocabulary == 103424
    assert cfg.kv_torch_dtype == torch.bfloat16 and cfg.kv_element_bytes == 2

    cfg_fp8 = config.PaddleOCRVLConfig.load(snap, online_mxfp8=True, kv_dtype="float8_e4m3fn")
    assert cfg_fp8.kv_torch_dtype == torch.float8_e4m3fn and cfg_fp8.kv_element_bytes == 1
    assert cfg_fp8.mxfp8_vision is True

    dcfg = draft_config.from_dict(draft_config.default_config_dict(), cfg)
    assert dcfg.target_layers == (3, 8, 13, 16)
    assert dcfg.block_size == 8

    for bad_patch, match in (
        ({"tie_word_embeddings": True}, "untied lm_head"),
        ({"use_bias": True}, "use_bias=false"),
    ):
        bad_dir = tmp_path / f"bad_{next(iter(bad_patch))}"
        bad_dir.mkdir()
        (bad_dir / "config.json").write_text(json.dumps({**_valid_raw_config(), **bad_patch}), encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            config.PaddleOCRVLConfig.load(bad_dir)

    with pytest.raises(ValueError, match="kv_dtype"):
        config.PaddleOCRVLConfig.load(snap, kv_dtype="fp4")

    base_params = recipe.RECIPE.parameters
    assert bootstrap.resolve_precision(base_params) == (False, False, False, False, "bfloat16")
    for scope, expected in (
        ("bf16kv-bf16vit", (True, False, False, False, "bfloat16")),
        ("llm-only", (True, False, False, False, "bfloat16")),
        ("vit-only", (False, True, False, False, "bfloat16")),
        ("bf16kv", (True, True, False, False, "bfloat16")),
        ("bf16kv-fp8vit", (True, True, False, True, "bfloat16")),
        ("all", (True, True, False, False, "float8_e4m3fn")),
        ("all-head", (True, True, True, False, "float8_e4m3fn")),
        ("all-head-fp8vit", (True, True, True, True, "float8_e4m3fn")),
        ("all-head-bf16kv", (True, True, True, False, "bfloat16")),
        ("all-head-bf16kv-fp8vit", (True, True, True, True, "bfloat16")),
    ):
        p = replace(base_params, online_mxfp8=replace(base_params.online_mxfp8, enabled=True, scope=scope))
        assert bootstrap.resolve_precision(p) == expected


def test_resolve_local_draft_snapshot_and_no_env_var_switch(tmp_path, monkeypatch):
    snap = tmp_path / "model"
    snap.mkdir()

    # Missing draft checkpoint fails closed even if legacy env var is set (Principle 10).
    env_draft = tmp_path / "env_draft"
    env_draft.mkdir()
    (env_draft / "config.json").write_text("{}", encoding="utf-8")
    (env_draft / "model.safetensors").write_bytes(b"weights")
    monkeypatch.setenv("PADDLEOCR_VL_DFLASH2_DIR", str(env_draft))
    with pytest.raises(FileNotFoundError, match="--draft-checkpoint"):
        recipe.resolve_local_draft_snapshot(snap, None)

    # Explicit --draft-checkpoint resolves.
    assert recipe.resolve_local_draft_snapshot(snap, str(env_draft)) == env_draft.resolve()

    # Embedded <model>/dflash2 resolves when present.
    embedded = snap / draft_config.DRAFT_SUBDIR
    embedded.mkdir()
    (embedded / "config.json").write_text("{}", encoding="utf-8")
    (embedded / "model.safetensors").write_bytes(b"weights")
    assert recipe.resolve_local_draft_snapshot(snap, None) == embedded.resolve()


def test_no_draft_option_clears_speculation_and_rejects_draft_checkpoint():
    params = recipe.RECIPE.parameters
    ctx = ParameterContext(recipe=recipe.RECIPE, checkpoint=recipe.RECIPE.checkpoints[0], root=params)
    no_draft_opts = recipe.PaddleOCRVLOptions(no_draft=True)
    cleared = no_draft_opts.adjust_resolved(params, ctx)
    assert cleared.speculation is None

    conflict = recipe.PaddleOCRVLOptions(no_draft=True, draft_checkpoint="/tmp/draft")
    with pytest.raises(UsageError, match="--no-draft cannot be combined with --draft-checkpoint"):
        conflict.validate(ctx)


def test_frontend_contract_and_chat_template_assets(tmp_path):
    vc = frontend.frontend_contract(vision=True)
    assert vc["position_dimensions"] == 3
    assert vc["image_tokens"]["feature_token"] == config.IMAGE_TOKEN_ID
    tc = frontend.frontend_contract(vision=False)
    assert tc["position_dimensions"] == 0
    assert "image_tokens" not in tc

    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (snap / "chat_template.jinja").write_text(
        '{{- "<|begin_of_sentence|>" -}}'
        '{{ "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" }}'
        '{{ "\\n" -}}{{ eos_token -}}',
        encoding="utf-8",
    )
    assets = frontend.runtime_assets(snap)
    assert "<|IMAGE_START|>" not in assets["chat_template"]["text"]
    assert "<|IMAGE_PLACEHOLDER|>" in assets["chat_template"]["text"]
    assert "{%- mark -%}" in assets["chat_template"]["text"]

    (snap / "chat_template.jinja").write_text("plain template without image wrapper", encoding="utf-8")
    with pytest.raises(ValueError, match="IMAGE_START"):
        frontend.runtime_assets(snap)


def test_paged_batch_allow_packed_vision_flag(monkeypatch):
    monkeypatch.setattr(
        paged_batch,
        "PreparedTokenState",
        lambda *a, **kw: SimpleNamespace(prepare=lambda: None, functional=lambda **_: None),
    )

    rows, tokens = 4, 32
    metadata = SimpleNamespace(
        starts=torch.zeros(rows, dtype=torch.int64),
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        sample_indices=torch.arange(rows, dtype=torch.int64),
        max_query_tokens=8,
        steering_scale=None,
        lengths=torch.zeros(rows, dtype=torch.int32),
        query_start_loc=torch.zeros(rows + 1, dtype=torch.int32),
        positions=torch.zeros(tokens, dtype=torch.int64),
        requests=torch.zeros(tokens, dtype=torch.int64),
        state_rows=torch.zeros(rows, dtype=torch.int64),
        page_table=torch.zeros((rows, 4), dtype=torch.int32),
        token_page_table=torch.zeros((tokens, 4), dtype=torch.int32),
        live_counts=torch.zeros(2, dtype=torch.int32),
    )
    requests = SimpleNamespace(capacity=8, vocab_size=1024)
    inputs = SimpleNamespace(
        row_slot_ids=torch.zeros(rows, dtype=torch.int32),
        row_generations=torch.zeros(rows, dtype=torch.int64),
        live_rows=torch.zeros(1, dtype=torch.int32),
    )
    pool = SimpleNamespace(layout=SimpleNamespace(rotary_region=None))

    def validator(toks, lens):
        return torch.ones(rows, dtype=torch.bool)

    with pytest.raises(ValueError, match="Packed multi-request prefill does not support vision prefill validation"):
        paged_batch.PreparedBatch(
            inputs,
            requests,
            metadata,
            mode="prefill",
            shard=SimpleNamespace(rank=0, world_size=1),
            pool=pool,
            validate_prefill=validator,
            allow_packed_vision=False,
        )

    batch = paged_batch.PreparedBatch(
        inputs,
        requests,
        metadata,
        mode="prefill",
        shard=SimpleNamespace(rank=0, world_size=1),
        pool=pool,
        validate_prefill=validator,
        allow_packed_vision=True,
    )
    assert batch.validate_prefill is validator


def test_paged_tma_supports_dim_128_256_and_packed_pages(monkeypatch):
    assert paged_tma.CONTRACT.semantic_version == 4
    assert paged_tma.Query(128, 16, 2, 128, 128, False, True).balanced is True
    assert paged_tma.Query(128, 16, 2, 128, 128, False, True, False).balanced is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (12, 0))
    for dim in (128, 256):
        for batch_rows in (1, 4):
            q = torch.empty((128, 16, dim), dtype=torch.float8_e4m3fn)
            k = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
            v = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
            pages = torch.zeros((batch_rows, 4), dtype=torch.int32)
            cu = torch.zeros((batch_rows + 1,), dtype=torch.int32)
            out = torch.empty((128, 16, dim), dtype=torch.bfloat16)
            assert paged_tma.supports(q, k, v, pages, cu, out) is True

    # Unsupported head_dim, empty pages, short rows, and non-SM120/121 fail closed.
    for dim, rows, page_rows, cap in (
        (64, 128, 1, (12, 0)),
        (192, 128, 1, (12, 0)),
        (128, 64, 1, (12, 0)),
        (128, 128, 0, (12, 0)),
        (128, 128, 1, (9, 0)),
    ):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev, c=cap: c)
        q = torch.empty((rows, 16, dim), dtype=torch.float8_e4m3fn)
        k = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
        v = torch.empty((4, 128, 2, dim), dtype=torch.float8_e4m3fn)
        pages = torch.zeros((page_rows, 4), dtype=torch.int32)
        cu = torch.zeros((page_rows + 1,), dtype=torch.int32)
        out = torch.empty((rows, 16, dim), dtype=torch.bfloat16)
        assert paged_tma.supports(q, k, v, pages, cu, out) is False


def test_megakernel_cooperative_sm_contract_and_grid_sizing(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    # 1. Verify layout & split invariants across B=1..8 and arbitrary CTA counts.
    for b in range(1, megakernel.MEGAKERNEL_MAX_BATCH + 1):
        for ctas in (1, 2, 32, 80, 376):
            layout = megakernel.megakernel_scratch_layout(b, ctas)
            assert layout["splits"] >= 1
            assert layout["total_bytes"] % 256 == 0
            assert layout["split_ml"] > layout["split_o"] > layout["barrier"] == 0

    # 2. Verify resolve_launch_grid_x and optimal_num_ctas scale with active SM count and occupancy.
    fake_compiled = SimpleNamespace()
    monkeypatch.setattr(megakernel, "_compiled_cufunction_handle", lambda _c: 0x4242)
    for active_sms, bps, expected in (
        (1, 1, 1),
        (1, 2, 2),
        (16, 2, 32),
        (40, 2, 80),
        (48, 1, 48),
        (188, 2, 376),
        (188, 4, 376),
    ):
        monkeypatch.setattr(megakernel, "get_active_sm_count", lambda _d, s=active_sms: s)
        monkeypatch.setattr(megakernel, "_compiled_blocks_per_sm", lambda _c, **_kw: bps)
        assert megakernel.resolve_launch_grid_x(fake_compiled, torch.device("cpu"), 1) == expected
        assert megakernel.optimal_num_ctas(torch.device("cpu"), 1) == active_sms * 2

    # Active SM count below floor or invalid occupancy fails closed.
    monkeypatch.setattr(megakernel, "get_active_sm_count", lambda _d: 0)
    with pytest.raises(ValueError, match="at least 1 active SM"):
        megakernel.resolve_launch_grid_x(fake_compiled, torch.device("cpu"), 1)
    monkeypatch.setattr(megakernel, "get_active_sm_count", lambda _d: 40)
    monkeypatch.setattr(megakernel, "_compiled_blocks_per_sm", lambda _c, **_kw: 0)
    with pytest.raises(RuntimeError, match="invalid occupancy"):
        megakernel.resolve_launch_grid_x(fake_compiled, torch.device("cpu"), 1)

    # 3. Verify cooperative policy + min_compute_sms=1 capture recording on active trackers.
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

    # Both policy and min_compute_sms trackers active (never pins to export device SM count!).
    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        megakernel._record_megakernel_cooperative_capture(fake_compiled, 376)
    assert sm_tr["min_compute_sms"] == 1
    assert pol_tr == {0x4242: "clamp_largest_axis"}

    # Fallback path when record_cooperative_kernel_capture is absent (older ignition).
    monkeypatch.setattr(_static_triton, "record_cooperative_kernel_capture", None, raising=False)
    with track_capture_min_compute_sms() as sm_tr, track_policies() as pol_tr:
        megakernel._record_megakernel_cooperative_capture(fake_compiled, 376)
    assert sm_tr["min_compute_sms"] == 1
    assert pol_tr == {0x4242: "clamp_largest_axis"}

    # Only min_compute_sms tracker active -> still records floor 1.
    with track_capture_min_compute_sms() as sm_tr:
        megakernel._record_megakernel_cooperative_capture(fake_compiled, 80)
    assert sm_tr["min_compute_sms"] == 1

    # Missing function handle when policy tracking is active fails closed.
    monkeypatch.setattr(megakernel, "_compiled_cufunction_handle", lambda _c: 0)
    with track_capture_min_compute_sms(), track_policies():
        with pytest.raises(ValueError, match="positive integer"):
            megakernel._record_megakernel_cooperative_capture(fake_compiled, 80)


def test_checkpoint_encoding_and_contract_defaults():
    assert contract.checkpoint_encoding("cache.layer0.key", torch.uint8, (128,)) == contract.c.CodecEncoding.BYTES
    assert contract.checkpoint_encoding("cache.layer0.value", torch.uint8, (128,)) == contract.c.CodecEncoding.BYTES
    assert any(r.name == "paddleocr_vl" for r in recipes())
