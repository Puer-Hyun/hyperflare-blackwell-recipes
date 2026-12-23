# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU verification suite for DeepSeek-V4.1 SM120 persistent decode wiring.

Covers (strictly on CPU with ``CUDA_VISIBLE_DEVICES=""``):
1. Clean-architecture invariants (Apache-2.0 header, zero ``import os`` / env vars).
2. ``DecodeFusionPolicy`` defaults, validation, and weight-layout fingerprint invariance.
3. Fail-closed ``inspect_persistent_decode_layer`` / ``supports_persistent_decode_layer`` guards.
4. ``staged.py`` carry layouts, ``schema_key`` non-collision, ``_layer_out_mode``, template
   collapse across distinct ``PreparedPersistentDecodeLayer.handle`` values, in-flight
   ``write_stream_mean`` aux capture, and ``EPILOGUE_COLLAPSE_FINAL_NORM`` tail handoff.
5. Ignition AOT ``FakeTensorMode`` + ``aot_forward`` tracing of both custom ops and
   ``forward_metadata.dumps/loads`` / ``pickle`` round-trip of ``PreparedPersistentDecodeLayer``.
"""

from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
import pickle
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.quantization import mxfp8
from ignition.preparation.aot import aot_forward, bind_device
from ignition.preparation.forward_metadata import dumps as fm_dumps, loads as fm_loads

from hyperflare_recipes.components import persistent_decode as pd_mod
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.persistent_decode import (
    EPILOGUE_COLLAPSE_FINAL_NORM,
    EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED,
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    PreparedPersistentDecodeLayer,
    inspect_persistent_decode_layer,
    supports_persistent_decode_layer,
)
from hyperflare_recipes.recipes.deepseek41.staged import (
    _CarryLayout,
    _assemble_decoder_tail_outputs,
    _infer_standard_carry_layout,
    _layer_out_mode,
    _layer_produces_stream_mean_aux,
    _layer_structural_signature,
    _prev_layer_captures_aux,
    _store_outgoing_to_carry,
    _unpack_incoming_from_carry,
)
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DecodeFusionPolicy,
    DeepSeek41TP3Policy,
)


def _sample_text_config() -> dict:
    return {
        "hidden_size": 5120,
        "num_experts_per_tok": 6,
        "scoring_func": "sigmoid",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "swiglu_limit": 10.0,
        "o_groups": 8,
    }


def _stub_persistent_decode(
    *,
    handle: int,
    backend: str = "w4a8",
    epilogue_mode: int = EPILOGUE_FUSED_NEXT_PRE_ATTN,
    emit_next_mxfp8: bool = True,
    write_stream_mean: bool = False,
    has_attn_fn: bool = True,
    run_ffn_fn: bool = True,
    csf_inline: bool = False,
    weight_pack: str = "canonical_presplit",
    wire_mode: str = "bf16",
    has_valid_tokens: bool = True,
    has_image_bias: bool = False,
    has_token_scale: bool = False,
    shared_inter: int = 512,
    local_groups: int = 2,
    p8_input_mode: str = "1plane",
    rp2_stride: int = 0,
    fp16_route_output: bool = False,
    persistent_incoming: bool = True,
):
    pd_obj = SimpleNamespace(
        handle=handle,
        backend=backend,
        epilogue_mode=epilogue_mode,
        write_stream_mean=write_stream_mean,
        emit_next_mxfp8=emit_next_mxfp8,
        has_attn_fn=has_attn_fn,
        run_ffn_fn=run_ffn_fn,
        csf_inline=csf_inline,
        weight_pack=weight_pack,
        wire_mode=wire_mode,
        has_valid_tokens=has_valid_tokens,
        has_image_bias=has_image_bias,
        has_token_scale=has_token_scale,
        shared_inter=shared_inter,
        local_groups=local_groups,
        p8_input_mode=p8_input_mode,
        rp2_stride=rp2_stride,
        fp16_route_output=fp16_route_output,
    )
    return SimpleNamespace(
        tokens=16,
        persistent_decode=pd_obj,
        persistent_incoming=persistent_incoming,
        attention=SimpleNamespace(
            mode="decode",
            ratio=2,
            window_page_size=128,
            global_kv=None,
            selectors=(),
            external_tail=True,
            output_projection=None,
        ),
        attention_hc=None,
        ffn_hc=None,
        experts=None,
        shared=None,
        post=None,
    )


# ---------------------------------------------------------------------------
# 1. Clean-architecture invariants
# ---------------------------------------------------------------------------


def test_persistent_decode_module_has_clean_spdx_and_zero_os_env_sprawl():
    src_path = Path(pd_mod.__file__)
    text = src_path.read_text(encoding="utf-8")
    assert "SPDX-License-Identifier: Apache-2.0" in text[:400]
    assert "os.environ" not in text
    assert "FLARE_" not in text
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "os", "persistent_decode.py must not import os"
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "os", "persistent_decode.py must not import from os"


# ---------------------------------------------------------------------------
# 2. DecodeFusionPolicy defaults, validation & weight fingerprint invariance
# ---------------------------------------------------------------------------


def test_decode_fusion_policy_persistent_decode_defaults_and_validation():
    # TP=3 resident SM120 -> enabled by default.
    pol_tp3 = DeepSeek41TP3Policy.resolve(
        world_size=3,
        prefill_chunk_size=18432,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_tp3.decode.persistent_decode is True
    assert pol_tp3.decode.persistent_decode_max_tokens == 128
    assert pol_tp3.decode.persistent_decode_wire_mode == "bf16"

    # TP=4 resident SM120 -> enabled by default.
    pol_tp4 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_tp4.decode.persistent_decode is True
    assert pol_tp4.decode.persistent_decode_max_tokens == 128
    assert pol_tp4.decode.persistent_decode_wire_mode == "bf16"

    # TrellisMX resident (TP=1/2/3/4) -> enabled by default.
    for ws in (1, 2, 3, 4):
        pol_tmx = DeepSeek41TP3Policy.resolve(
            world_size=ws,
            prefill_chunk_size=16384,
            trellismx=True,
            tiered_offload=False,
        )
        assert pol_tmx.decode.persistent_decode is True

    # TrellisMX offload, SM103, RoCE, tiered offload, and conservative baseline -> disabled.
    pol_tmx_offload = DeepSeek41TP3Policy.resolve(
        world_size=1,
        prefill_chunk_size=16384,
        trellismx=True,
        tiered_offload=True,
    )
    assert pol_tmx_offload.decode.persistent_decode is False

    pol_sm103 = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        is_sm103=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_sm103.decode.persistent_decode is False

    pol_roce = DeepSeek41TP3Policy.resolve(
        world_size=4,
        prefill_chunk_size=16384,
        is_roce=True,
        row_shard_prefill=True,
        row_shard_attention=True,
        packed_prefill=True,
        vocabulary_parallel_sampling=True,
    )
    assert pol_roce.decode.persistent_decode is False

    pol_tiered = DeepSeek41TP3Policy.resolve(
        world_size=4, prefill_chunk_size=16384, tiered_offload=True
    )
    assert pol_tiered.decode.persistent_decode is False

    pol_tp8 = DeepSeek41TP3Policy.resolve(world_size=8, prefill_chunk_size=16384)
    assert pol_tp8.decode.persistent_decode is False

    # Weight layout fingerprints are strictly invariant to persistent_decode (zero VRAM/loader delta).
    pol_tp4_off = replace(pol_tp4, decode=replace(pol_tp4.decode, persistent_decode=False))
    assert pol_tp4.target_weight_layout_fingerprint() == pol_tp4_off.target_weight_layout_fingerprint()
    assert pol_tp4.draft_weight_layout_fingerprint() == pol_tp4_off.draft_weight_layout_fingerprint()

    # Bounds validation on DecodeFusionPolicy.
    with pytest.raises(ValueError, match="persistent_decode_max_tokens"):
        DecodeFusionPolicy(persistent_decode=True, persistent_decode_max_tokens=-1)
    with pytest.raises(ValueError, match="persistent_decode_max_tokens"):
        DecodeFusionPolicy(persistent_decode=True, persistent_decode_max_tokens=129)
    with pytest.raises(ValueError, match="persistent_decode_wire_mode"):
        DecodeFusionPolicy(persistent_decode=True, persistent_decode_wire_mode="int4")


# ---------------------------------------------------------------------------
# 3. Fail-closed eligibility checks
# ---------------------------------------------------------------------------


def test_inspect_persistent_decode_layer_fail_closed_guards():
    cfg = _sample_text_config()
    shard = TensorParallelShard(0, 4)
    dummy_weights = SimpleNamespace(
        experts=SimpleNamespace(hot_map=None, experts=SimpleNamespace(_is_offloaded_layer_scales=False))
    )

    # CPU device -> rejected immediately.
    assert (
        inspect_persistent_decode_layer(
            dummy_weights,
            text_config=cfg,
            shard=shard,
            tokens=16,
            mode="decode",
            runtime=None,
            device=torch.device("cpu"),
        )
        is None
    )

    # Prefill mode, steering, boundary, out-of-range tokens, unsupported world_size -> rejected.
    cuda_dev = torch.device("cuda:0")
    common = dict(text_config=cfg, shard=shard, tokens=16, mode="decode", runtime=None, device=cuda_dev)
    assert inspect_persistent_decode_layer(dummy_weights, **{**common, "mode": "prefill"}) is None
    assert inspect_persistent_decode_layer(dummy_weights, **{**common, "steering": object()}) is None
    assert inspect_persistent_decode_layer(dummy_weights, **{**common, "boundary": object()}) is None
    assert inspect_persistent_decode_layer(dummy_weights, **{**common, "tokens": 0}) is None
    assert inspect_persistent_decode_layer(dummy_weights, **{**common, "tokens": 97, "max_tokens_cap": 96}) is None
    assert inspect_persistent_decode_layer(dummy_weights, **{**common, "tokens": 129, "max_tokens_cap": 256}) is None
    assert (
        inspect_persistent_decode_layer(
            dummy_weights, **{**common, "shard": TensorParallelShard(0, 8)}
        )
        is None
    )
    assert (
        inspect_persistent_decode_layer(
            dummy_weights, **{**common, "text_config": {**cfg, "scoring_func": "unknown"}}
        )
        is None
    )
    hot_weights = SimpleNamespace(experts=SimpleNamespace(hot_map=torch.zeros(4), experts=object()))
    assert supports_persistent_decode_layer(hot_weights, **common) is False
    offload_weights = SimpleNamespace(
        experts=SimpleNamespace(hot_map=None, experts=SimpleNamespace(_is_offloaded_layer_scales=True))
    )
    assert supports_persistent_decode_layer(offload_weights, **common) is False


# ---------------------------------------------------------------------------
# 4. Staged compilation carry layouts, schema_key, signatures & tail handoff
# ---------------------------------------------------------------------------


def test_staged_carry_layout_persistent_bf16_mxfp8_and_schema_key_non_collision():
    dev = torch.device("cpu")
    tokens, hidden = 16, 5120
    qkv_shapes = mxfp8.dense_rows_storage_shapes(tokens, hidden)

    lay_deferred5 = _CarryLayout(
        tokens=tokens,
        hidden=hidden,
        has_mhc4=False,
        has_deferred5=True,
        qkv_dense_layout=None,
        device=dev,
        has_persistent_norm=False,
    )
    lay_pers_bf16 = _CarryLayout(
        tokens=tokens,
        hidden=hidden,
        has_mhc4=False,
        has_deferred5=False,
        qkv_dense_layout=None,
        device=dev,
        has_persistent_norm=True,
    )
    lay_pers_mxfp8 = _CarryLayout(
        tokens=tokens,
        hidden=hidden,
        has_mhc4=False,
        has_deferred5=False,
        qkv_dense_layout=qkv_shapes,
        device=dev,
        has_persistent_norm=True,
    )

    # Both deferred5 and persistent_mxfp8 have 6 tensors, so schema_key MUST distinguish them!
    assert lay_deferred5.tensor_count == 6
    assert lay_pers_mxfp8.tensor_count == 6
    assert lay_deferred5.schema_key != lay_pers_mxfp8.schema_key
    assert lay_pers_bf16.tensor_count == 3

    # Allocate & verify non-128-multiple mma scale padding is zero-initialized.
    bundle_mxfp8 = lay_pers_mxfp8.allocate(dev)
    assert len(bundle_mxfp8) == len(lay_pers_mxfp8.specs()) == 6
    assert torch.equal(bundle_mxfp8[-1], torch.zeros_like(bundle_mxfp8[-1]))

    # Round-trip store + unpack for persistent_bf16.
    bundle_bf16 = lay_pers_bf16.allocate(dev)
    res_in = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16)
    ynorm_in = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    mix_in = torch.randn((tokens, 4), dtype=torch.float32)
    _store_outgoing_to_carry((res_in, ynorm_in), mix_in, bundle_bf16, lay_pers_bf16, "persistent_bf16")
    unpacked_in, unpacked_mix = _unpack_incoming_from_carry(bundle_bf16, lay_pers_bf16, "persistent_bf16")
    assert len(unpacked_in) == 2
    assert torch.equal(unpacked_in[0], res_in)
    assert torch.equal(unpacked_in[1], ynorm_in)
    assert torch.equal(unpacked_mix, mix_in)

    # Round-trip store + unpack for persistent_mxfp8.
    vals_s, rows_s, mma_s = qkv_shapes
    yfp8_in = torch.zeros(vals_s, dtype=torch.float8_e4m3fn)
    ysrows_in = torch.randint(0, 255, rows_s, dtype=torch.uint8)
    ysmma_in = torch.randint(0, 255, mma_s, dtype=torch.uint8)
    _store_outgoing_to_carry(
        (res_in, ynorm_in, yfp8_in, ysrows_in, ysmma_in),
        mix_in,
        bundle_mxfp8,
        lay_pers_mxfp8,
        "persistent_mxfp8",
    )
    up5, up5_mix = _unpack_incoming_from_carry(bundle_mxfp8, lay_pers_mxfp8, "persistent_mxfp8")
    assert len(up5) == 5
    assert torch.equal(up5[0], res_in)
    assert torch.equal(up5[1], ynorm_in)
    assert torch.equal(up5[2].view(torch.uint8), yfp8_in.view(torch.uint8))
    assert torch.equal(up5[3], ysrows_in)
    assert torch.equal(up5[4], ysmma_in)
    assert torch.equal(up5_mix, mix_in)


def test_staged_layer_out_mode_inference_signature_collapse_and_aux_ownership():
    l_post = _stub_persistent_decode(handle=1, epilogue_mode=EPILOGUE_POST_ONLY, emit_next_mxfp8=False)
    l_bf16 = _stub_persistent_decode(handle=2, epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_next_mxfp8=False)
    l_fp8_a = _stub_persistent_decode(handle=3, epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_next_mxfp8=True)
    l_fp8_b = _stub_persistent_decode(handle=4, epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN, emit_next_mxfp8=True)
    l_fp8_aux = _stub_persistent_decode(
        handle=5,
        epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
        emit_next_mxfp8=True,
        write_stream_mean=True,
    )
    l_final = _stub_persistent_decode(handle=6, epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM, emit_next_mxfp8=False)
    l_draft_final = _stub_persistent_decode(
        handle=7, epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED, emit_next_mxfp8=False
    )

    assert _layer_out_mode(l_post) == "single"
    assert _layer_out_mode(l_bf16) == "persistent_bf16"
    assert _layer_out_mode(l_fp8_a) == "persistent_mxfp8"
    assert _layer_out_mode(l_final) == "persistent_final"
    assert _layer_out_mode(l_draft_final) == "persistent_final_draft"

    inferred = _infer_standard_carry_layout([l_post, l_fp8_a, l_final], tokens=16, device=torch.device("cpu"))
    assert inferred.has_persistent_norm is True
    assert inferred.qkv_dense_layout == mxfp8.dense_rows_storage_shapes(16, 5120)

    # Homogeneous persistent layers with different handles MUST produce IDENTICAL signatures.
    sig_a = _layer_structural_signature(l_fp8_a, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8")
    sig_b = _layer_structural_signature(l_fp8_b, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8")
    assert sig_a == sig_b

    # Distinguishing attributes MUST change the signature.
    sig_aux = _layer_structural_signature(
        l_fp8_aux,
        in_mode="persistent_mxfp8",
        out_mode="persistent_mxfp8",
        is_stream_mean_aux_out=True,
    )
    assert sig_aux != sig_a
    l_tmx = _stub_persistent_decode(handle=8, backend="trellismx_p8")
    assert _layer_structural_signature(l_tmx, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8") != sig_a
    l_csf = _stub_persistent_decode(handle=9, csf_inline=True)
    assert _layer_structural_signature(l_csf, in_mode="persistent_mxfp8", out_mode="persistent_mxfp8") != sig_a

    # Aux ownership: layer 1 produces stream_mean for layer 2 -> layer 2 skips duplicate aux capture.
    fake_decoder = SimpleNamespace(layers=[l_post, l_fp8_aux, l_fp8_a, l_final], aux_layers=(2,))
    assert _layer_produces_stream_mean_aux(fake_decoder, 1) is True
    assert _layer_produces_stream_mean_aux(fake_decoder, 0) is False
    assert _prev_layer_captures_aux(fake_decoder, 2) is True
    assert _prev_layer_captures_aux(fake_decoder, 1) is False


def test_assemble_decoder_tail_outputs_uses_precomputed_final_norm_hidden(monkeypatch):
    from hyperflare_recipes.recipes.deepseek41 import staged as staged_mod

    def _forbid_collapse(*args, **kwargs):
        raise AssertionError("_collapse_and_normalize must be skipped when EPILOGUE_COLLAPSE_FINAL_NORM is active")

    monkeypatch.setattr(staged_mod, "_collapse_and_normalize", _forbid_collapse)

    tokens, hidden = 4, 32
    residual = torch.zeros((tokens, 4, hidden), dtype=torch.bfloat16)
    precomputed = torch.randn((tokens, hidden), dtype=torch.bfloat16)
    pre_mix = torch.full((tokens, 4), 0.25, dtype=torch.float32)
    samples = torch.tensor([1, 3], dtype=torch.int64)
    metadata = SimpleNamespace(sample_indices=samples, lengths=torch.tensor([1, 1], dtype=torch.int32))
    indices = SimpleNamespace(angles={})
    last_layer = _stub_persistent_decode(handle=99, epilogue_mode=EPILOGUE_COLLAPSE_FINAL_NORM, emit_next_mxfp8=False)

    head_called_with = []

    def _head(h, row_indices=None):
        head_called_with.append((h.clone(), row_indices))
        return h * 2.0

    decoder = SimpleNamespace(
        layers=[last_layer],
        aux_layers=(),
        concatenated_feedback=False,
        fused_feedback=False,
        compact_head=False,
        compact_logits=False,
        mode="decode",
        packing=None,
        weights=SimpleNamespace(norm=torch.ones(hidden, dtype=torch.bfloat16), config=SimpleNamespace(text={"rms_norm_eps": 1e-20})),
        head=_head,
        table_requests=None,
    )

    out_hidden, out_logits, out_aux, _ = _assemble_decoder_tail_outputs(
        decoder,
        metadata,
        metadata,
        indices,
        (residual, precomputed),
        pre_mix,
        None,
        None,
        None,
        (),
        None,
        commit_table_requests=False,
    )
    assert out_aux is None
    assert torch.equal(out_hidden, precomputed[samples])
    assert torch.equal(out_logits, precomputed[samples] * 2.0)
    assert len(head_called_with) == 1


# ---------------------------------------------------------------------------
# 5. Ignition AOT FakeTensor tracing & forward_metadata pickling
# ---------------------------------------------------------------------------


class _DummyPersistentOwner:
    def __init__(self, handle: int, delta: float):
        self.handle = handle
        self.delta = delta
        self.calls: list[torch.Size] = []

    def run_eager(self, **kwargs):
        self.calls.append(kwargs["resid_in"].shape)
        kwargs["resid_out"].copy_(kwargs["resid_in"] + self.delta)
        kwargs["next_pre_mix"].fill_(0.25)
        kwargs["next_y_norm"].fill_(self.delta * 2.0)


class _AotW4A8OpWrapper:
    def __init__(self, handle: int, scratch: torch.Tensor):
        self.handle = handle
        self.scratch = scratch

    def __call__(self, attn_t: torch.Tensor, res_t: torch.Tensor):
        r_out = torch.empty_like(res_t)
        mix_out = torch.empty((res_t.shape[0], 4), dtype=torch.float32)
        y_out = torch.empty((res_t.shape[0], res_t.shape[2]), dtype=torch.bfloat16)
        work_scratch = torch.empty((1024,), dtype=torch.uint8, device=self.scratch.device)
        torch.ops.flare.persistent_w4a8_decode_layer(
            attn_t,
            res_t,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            self.scratch,
            work_scratch,
            r_out,
            mix_out,
            y_out,
            None,
            None,
            None,
            None,
            None,
            [],
            self.handle,
        )
        return r_out, mix_out, y_out


class _AotTrellisOpWrapper:
    def __init__(self, handle: int, scratch: torch.Tensor, p8_scratch: torch.Tensor):
        self.handle = handle
        self.scratch = scratch
        self.p8_scratch = p8_scratch

    def __call__(self, attn_t: torch.Tensor, res_t: torch.Tensor):
        r_out = torch.empty_like(res_t)
        mix_out = torch.empty((res_t.shape[0], 4), dtype=torch.float32)
        y_out = torch.empty((res_t.shape[0], res_t.shape[2]), dtype=torch.bfloat16)
        torch.ops.flare.persistent_trellismx_decode_layer(
            attn_t,
            res_t,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            self.scratch,
            self.p8_scratch,
            r_out,
            mix_out,
            y_out,
            None,
            None,
            None,
            None,
            None,
            [],
            self.handle,
        )
        return r_out, mix_out, y_out


def test_persistent_decode_custom_ops_trace_under_fake_tensor_and_aot_forward():
    from ignition.preparation.aot import BoundForward

    m, h = 4, 128
    vals_s, rows_s, mma_s = mxfp8.dense_rows_storage_shapes(m, h)

    # Trace both custom ops under FakeTensorMode (validating register_fake + mutating schemas).
    with FakeTensorMode():
        attn_out = torch.empty((m, 2, 512), dtype=torch.bfloat16)
        resid_in = torch.empty((m, 4, h), dtype=torch.bfloat16)
        positions = torch.empty((m,), dtype=torch.int64)
        cos_sin = torch.empty((m, 64), dtype=torch.float32)
        scratch = torch.empty((4096,), dtype=torch.uint8)
        work_scratch = torch.empty((4096,), dtype=torch.uint8)
        p8_scratch = torch.empty((2048,), dtype=torch.uint8)
        resid_out = torch.empty((m, 4, h), dtype=torch.bfloat16)
        next_pre_mix = torch.empty((m, 4), dtype=torch.float32)
        next_y_norm = torch.empty((m, h), dtype=torch.bfloat16)
        next_y_fp8 = torch.empty(vals_s, dtype=torch.float8_e4m3fn)
        next_y_sf_rows = torch.empty(rows_s, dtype=torch.uint8)
        next_y_sf_mma = torch.empty(mma_s, dtype=torch.uint8)
        stream_mean = torch.empty((m, h), dtype=torch.bfloat16)
        head_hidden = torch.empty((m, h), dtype=torch.bfloat16)
        dep = torch.empty((1,), dtype=torch.int32)

        ret_w4 = torch.ops.flare.persistent_w4a8_decode_layer(
            attn_out,
            resid_in,
            positions,
            cos_sin,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scratch,
            work_scratch,
            resid_out,
            next_pre_mix,
            next_y_norm,
            next_y_fp8,
            next_y_sf_rows,
            next_y_sf_mma,
            stream_mean,
            head_hidden,
            [dep],
            12345,
        )
        assert ret_w4 is None

        ret_tmx = torch.ops.flare.persistent_trellismx_decode_layer(
            attn_out,
            resid_in,
            positions,
            cos_sin,
            None,
            None,
            None,
            None,
            None,
            scratch,
            p8_scratch,
            resid_out,
            next_pre_mix,
            next_y_norm,
            next_y_fp8,
            next_y_sf_rows,
            next_y_sf_mma,
            stream_mean,
            head_hidden,
            [dep],
            12346,
        )
        assert ret_tmx is None

    # Verify real Ignition aot_forward + BoundForward template reuse across DIFFERENT handles!
    owner_a = _DummyPersistentOwner(987654, delta=1.0)
    owner_b = _DummyPersistentOwner(987655, delta=3.0)
    owner_tmx = _DummyPersistentOwner(987656, delta=5.0)
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_a.handle] = owner_a
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_b.handle] = owner_b
    pd_mod._PERSISTENT_DECODE_OWNERS[owner_tmx.handle] = owner_tmx
    try:
        scratch_real = torch.zeros((1024,), dtype=torch.uint8)
        p8_scratch_real = torch.zeros((512,), dtype=torch.uint8)
        wrap_a = _AotW4A8OpWrapper(owner_a.handle, scratch_real)
        wrap_b = _AotW4A8OpWrapper(owner_b.handle, scratch_real)
        wrap_tmx = _AotTrellisOpWrapper(owner_tmx.handle, scratch_real, p8_scratch_real)

        ex_attn = torch.zeros((m, 2, 512), dtype=torch.bfloat16)
        ex_res = torch.ones((m, 4, h), dtype=torch.bfloat16)

        art_w4 = aot_forward(wrap_a, example_args=(ex_attn, ex_res))
        bound_w4 = BoundForward(art_w4, wrap_a, cache_hit=False, takes_args=True)
        bound_w4.prepare_capture()

        out_ra, out_ma, out_ya = bound_w4.run_for(wrap_a, (ex_attn, ex_res))
        out_rb, out_mb, out_yb = bound_w4.run_for(wrap_b, (ex_attn, ex_res))
        assert owner_a.calls == [torch.Size([m, 4, h])]
        assert owner_b.calls == [torch.Size([m, 4, h])]
        assert torch.equal(out_ra, torch.full_like(ex_res, 2.0))
        assert torch.equal(out_ma, torch.full((m, 4), 0.25, dtype=torch.float32))
        assert torch.equal(out_ya, torch.full((m, h), 2.0, dtype=torch.bfloat16))
        assert torch.equal(out_rb, torch.full_like(ex_res, 4.0))
        assert torch.equal(out_mb, torch.full((m, 4), 0.25, dtype=torch.float32))
        assert torch.equal(out_yb, torch.full((m, h), 6.0, dtype=torch.bfloat16))

        art_tmx = aot_forward(wrap_tmx, example_args=(ex_attn, ex_res))
        bound_tmx = BoundForward(art_tmx, wrap_tmx, cache_hit=False, takes_args=True)
        bound_tmx.prepare_capture()
        out_rt, _, out_yt = bound_tmx.run_for(wrap_tmx, (ex_attn, ex_res))
        assert owner_tmx.calls == [torch.Size([m, 4, h])]
        assert torch.equal(out_rt, torch.full_like(ex_res, 6.0))
        assert torch.equal(out_yt, torch.full((m, h), 10.0, dtype=torch.bfloat16))
    finally:
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_a.handle, None)
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_b.handle, None)
        pd_mod._PERSISTENT_DECODE_OWNERS.pop(owner_tmx.handle, None)


def test_prepared_persistent_decode_layer_pickle_and_forward_metadata_roundtrip():
    obj = PreparedPersistentDecodeLayer.__new__(PreparedPersistentDecodeLayer)
    obj.handle = next(pd_mod._PERSISTENT_DECODE_HANDLES)
    obj.backend = "w4a8"
    obj.device = torch.device("cpu")
    obj.hidden_size = 5120
    obj.epilogue_mode = EPILOGUE_FUSED_NEXT_PRE_ATTN
    obj.emit_next_mxfp8 = True
    obj.write_stream_mean = False
    obj.runtime = object()  # non-picklable live runtime handle
    obj._runners = {(False, 0): lambda *a, **kw: None}
    obj._p8_attachment = object()
    obj._l2_configured = True
    obj.scratch = torch.zeros((64,), dtype=torch.uint8)
    pd_mod._PERSISTENT_DECODE_OWNERS[obj.handle] = obj

    # Standard pickle round-trip strips live process-local state, preserves handle/metadata,
    # and MUST NOT clobber the live owner registered in _PERSISTENT_DECODE_OWNERS!
    restored = pickle.loads(pickle.dumps(obj))
    assert restored.handle == obj.handle
    assert restored.backend == "w4a8"
    assert restored.runtime is None
    assert restored._runners == {}
    assert restored._p8_attachment is None
    assert restored._l2_configured is False
    assert pd_mod._PERSISTENT_DECODE_OWNERS.get(obj.handle) is obj

    # Ignition forward_metadata round-trip (used by staged_compile workers).
    raw = fm_dumps(obj)
    with bind_device(torch.device("cpu")):
        fm_restored = fm_loads(raw)
    assert isinstance(fm_restored, PreparedPersistentDecodeLayer)
    assert fm_restored.handle == obj.handle
    assert fm_restored.emit_next_mxfp8 is True
    assert fm_restored.runtime is None
    assert fm_restored._runners == {}
