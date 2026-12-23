# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity, multi-GPU (TP1/TP3/TP4), CUDA-graph & AOT tests for persistent decode.

Exercises the full ``hyperflare_recipes`` DeepSeek-V4.1 wiring end-to-end on real SM120 GPUs:
1. Single-layer ``PreparedLayer`` parity vs non-megakernel reference (`persistent_decode=False`)
   across W4A8 MXFP4 Dense (`M=1,4,8,16,32,64`, `experts=32` & `384`, `image_mask`, `live_counts`)
   and W4A8 inline 1-bit CSF (`Mxfp4CsfWeights`, `M=1,4,16,64`).
2. Multi-layer ``PreparedDecoder`` chain (`L0..L3`) with `EPILOGUE_FUSED_NEXT_PRE_ATTN`
   (`emit_next_mxfp8=True`), `write_stream_mean=True` aux capture, `EPILOGUE_COLLAPSE_FINAL_NORM`,
   `RecordedPreparationSession` + `ScratchArena` + `freeze_kernel_resolution`, Ignition AOT
   `compile_forward`, and multi-iteration `torch.cuda.CUDAGraph` replay.
3. Multi-layer DSpark ``PreparedDraft`` (`D0..D2`) with `EPILOGUE_COLLAPSE_FINAL_NORM_WITH_UNNORMED`
   (both `logit_slice=None` and `logit_slice=(0, 2)`) and CUDA-graph replay.
4. TrellisMX P8 (`P8NativeTPMoE` 3-stage PDL via `load_ds41_trellis_experts`) 2-layer parity +
   `ScratchArena` workspace isolation + CUDA-graph replay at TP=1.
5. Multi-GPU **TP=3** (explicitly exercising Rank-2 padded WO group `active_wo_groups=2`) and
   **TP=4** (W4A8 Dense, W4A8 inline CSF, AND TrellisMX P8) over a single shared
   ``PCIeOneshotAllReduce`` channel with multi-layer parity and CUDA-graph replay.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import traceback

import numpy as np
import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from b12x.gemm import wo_projection
from b12x.loader._csf_blocks import export_csf_blocks
from b12x.moe import fused_moe as moe
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.compilation import compile_forward
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession

from hyperflare_recipes.components.collectives import create_all_reduce_runtime
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.persistent_decode import (
    EPILOGUE_FUSED_NEXT_PRE_ATTN,
    EPILOGUE_POST_ONLY,
    _next_qkv_accepts_prequant,
    link_persistent_decode_layers,
)
from hyperflare_recipes.components.weights import MLPWeights, quantize_bf16_linear_as_mxfp8
from hyperflare_recipes.recipes.deepseek41 import attention as ds_attention
from hyperflare_recipes.recipes.deepseek41 import config as ds_config
from hyperflare_recipes.recipes.deepseek41.decoder import (
    DraftScratch,
    PreparedDecoder,
    PreparedLayer,
    Scratch,
    initial_mix,
)
from hyperflare_recipes.recipes.deepseek41.dspark import PreparedDraft
from hyperflare_recipes.recipes.deepseek41.engram import Tables
from hyperflare_recipes.recipes.deepseek41.pool import ContinuationPool
from hyperflare_recipes.recipes.deepseek41.tp3_policy import (
    DecodeFusionPolicy,
    DeepSeek41TP3Policy,
)
from hyperflare_recipes.recipes.deepseek41.trellismx import (
    load_ds41_trellis_experts,
    resolve_trellismx_source,
)
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    ExpertWeights,
    LayerWeights,
    ModelWeights,
)


def _require_sm120(min_gpus: int = 1) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    if torch.cuda.device_count() < min_gpus:
        pytest.skip(f"requires >= {min_gpus} visible CUDA GPUs")
    major, minor = torch.cuda.get_device_capability(0)
    if (major, minor) < (12, 0):
        pytest.skip(f"persistent decode requires SM120+, got SM{major}{minor}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _assert_close_cos(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str,
    min_cos: float = 0.998,
    max_rel_l2: float = 0.08,
    atol: float = 0.25,
) -> None:
    a = actual.detach().float().reshape(-1)
    e = expected.detach().float().reshape(-1)
    assert torch.isfinite(a).all(), f"{label}: non-finite values in actual"
    assert torch.isfinite(e).all(), f"{label}: non-finite values in expected"
    an = float(a.norm().item())
    en = float(e.norm().item())
    if en < 1e-6:
        assert float((a - e).abs().max().item()) < 1e-3, f"{label}: zero ref mismatch"
        return
    cos = float(torch.dot(a, e).item() / max(an * en, 1e-12))
    rel_l2 = float((a - e).norm().item() / max(en, 1e-12))
    max_abs = float((a - e).abs().max().item())
    assert cos >= min_cos, f"{label}: cos={cos:.6f} < {min_cos} (rel_l2={rel_l2:.4f}, max_abs={max_abs:.4f})"
    assert rel_l2 <= max_rel_l2 or max_abs <= atol, (
        f"{label}: rel_l2={rel_l2:.4f} > {max_rel_l2} and max_abs={max_abs:.4f} > {atol} (cos={cos:.6f})"
    )


# ---------------------------------------------------------------------------
# Authentic DeepSeek-V4.1 synthetic model & weight builders
# ---------------------------------------------------------------------------


def _make_model_config(
    *,
    num_layers: int = 4,
    num_experts: int = 32,
    top_k: int = 6,
    aux_layers: tuple[int, ...] = (2,),
    draft_layers: int = 3,
    draft_experts: int = 32,
    draft_top_k: int = 3,
    swiglu_limit: float | None = 10.0,
) -> ds_config.ModelConfig:
    text = {
        **ds_config.TEXT_GEOMETRY,
        "num_hidden_layers": int(num_layers),
        "n_routed_experts": int(num_experts),
        "num_experts_per_tok": int(top_k),
        "scoring_func": "sqrtsoftplus",
        "norm_topk_prob": True,
        "routed_scaling_factor": 2.5,
        "rms_norm_eps": 1e-20,
        "hc_eps": 1e-6,
        "hc_sinkhorn_iters": 20,
        "swiglu_limit": swiglu_limit,
        "rope_theta": 10000.0,
        "compress_rope_theta": 10000.0,
        "rope_scaling": {
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 40.0,
        },
        "compress_ratios": [0] * (num_layers + draft_layers),
        "kv_source_layer_ids": [],
        "index_source_layer_ids": [],
        "candidate_source_layer_id": -1,
    }
    draft_cfg = ds_config.DSparkConfig(
        layers=draft_layers,
        block_size=4,
        noise_token=1,
        target_layers=tuple(aux_layers),
        markov_rank=256,
        experts=draft_experts,
        top_k=draft_top_k,
    )
    return ds_config.ModelConfig(text, {}, draft_override=draft_cfg)


def _policy_for_test(
    world_size: int,
    *,
    persistent_decode: bool,
    max_tokens: int = 96,
    wire_mode: str = "bf16",
    trellismx: bool = False,
) -> DeepSeek41TP3Policy:
    base = DeepSeek41TP3Policy.resolve(
        world_size=world_size,
        prefill_chunk_size=16384,
        trellismx=trellismx,
        staged_compile=True,
    )
    return replace(
        base,
        decode=replace(
            DecodeFusionPolicy(
                rotary_once=True,
                glue_pass2=True,
                mma_pad_once=True,
                fuse_decode_prologue=True,
                defer_aux_mhc=False,
                persistent_decode=persistent_decode,
                persistent_decode_max_tokens=max_tokens,
                persistent_decode_wire_mode=wire_mode,
            ),
        ),
    )


def _encode_mxfp4_csf_planes(sf_grid: torch.Tensor) -> moe.CsfBlockPlanes:
    """Encode logical UE8M0 grid [E, N, K/32] (uint8) into exact b12x CsfBlockPlanes."""
    e, n_rows, cols = sf_grid.shape
    sf_np = sf_grid.detach().cpu().numpy()
    planes = []
    code_bytes = (cols + 7) // 8
    for ei in range(e):
        grid = sf_np[ei]
        bases = np.minimum(grid.min(axis=1), 254).astype(np.uint8)
        diff = grid.astype(np.int32) - bases[:, None].astype(np.int32)
        bits = (diff == 1).astype(np.uint8)
        packed = np.zeros((n_rows, code_bytes), dtype=np.uint8)
        for c in range(cols):
            packed[:, c // 8] |= bits[:, c] << (c % 8)
        fixed = np.concatenate(
            [bases.reshape(n_rows // 16, 16), packed.reshape(n_rows // 16, 16 * code_bytes)],
            axis=1,
        ).astype(np.uint8)
        exc_mask = (diff != 0) & (diff != 1)
        rr, cc = np.nonzero(exc_mask)
        pos = (rr * cols + cc).astype(np.uint32)
        vals = grid[rr, cc].astype(np.uint32)
        exceptions = (pos | (vals << np.uint32(24))).astype("<u4")
        planes.append(
            export_csf_blocks(fixed, exceptions, rows=n_rows, columns=cols, quantization="mxfp4")
        )
    return moe.CsfBlockPlanes(tuple(planes))


def _build_w4a8_experts(
    *,
    num_experts: int,
    hidden_size: int,
    inter_global: int,
    shard: TensorParallelShard,
    swiglu_limit: float | None,
    device: torch.device,
    seed: int,
    use_csf: bool = False,
):
    """Build rank-local authentic b12x PreparedExperts (Dense W4A8 or inline CSF W4A8)."""
    first, last = shard.partition(inter_global, alignment=64)
    inter_local = last - first
    # Generate deterministic global FP4 nibbles + UE8M0 scales on CPU, then slice rank interval
    # so TP=1/TP=3/TP=4 ranks see exact complementary slices of the same global model!
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w13_g = torch.randint(0, 256, (num_experts, 2, inter_global, hidden_size // 2), generator=gen, dtype=torch.uint8)
    w2_g = torch.randint(0, 256, (num_experts, hidden_size, inter_global // 2), generator=gen, dtype=torch.uint8)
    # Moderate UE8M0 scales (119..122 => 2^-8..2^-5) keep SwiGLU activations in realistic range.
    s13_g = torch.randint(119, 123, (num_experts, 2, inter_global, hidden_size // 32), generator=gen, dtype=torch.uint8)
    s2_g = torch.randint(119, 123, (num_experts, hidden_size, inter_global // 32), generator=gen, dtype=torch.uint8)

    w13_loc = w13_g[:, :, first:last, :].reshape(num_experts, 2 * inter_local, hidden_size // 2).contiguous().to(device)
    w2_loc = w2_g[:, :, first // 2 : last // 2].contiguous().to(device)
    s13_loc = s13_g[:, :, first:last, :].reshape(num_experts, 2 * inter_local, hidden_size // 32).contiguous()
    s2_loc = s2_g[:, :, first // 32 : last // 32].contiguous()

    plan = moe.plan_weights(
        source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w31"),
        activation=moe.ActivationSpec(
            mode="a8", nonlinearity="silu", io_dtype=torch.bfloat16, swiglu_limit=swiglu_limit
        ),
        geometry=moe.MoEGeometry(
            num_experts=num_experts, hidden_size=hidden_size, intermediate_size=inter_local
        ),
    )
    if use_csf:
        sc13 = torch.empty((num_experts, hidden_size // 32, 2 * inter_local), dtype=torch.uint8, device=device)
        sc2 = torch.empty((num_experts, inter_local // 32, hidden_size), dtype=torch.uint8, device=device)
        return moe.prepare_weights(
            plan=plan,
            weights=moe.Mxfp4CsfWeights(
                w13=w13_loc,
                w2=w2_loc,
                w13_scales=_encode_mxfp4_csf_planes(s13_loc),
                w2_scales=_encode_mxfp4_csf_planes(s2_loc),
                w13_scale_scratch=sc13,
                w2_scale_scratch=sc2,
            ),
        )
    ones = torch.ones((num_experts,), dtype=torch.float32, device=device)
    return moe.prepare_weights(
        plan=plan,
        weights=moe.PackedWeights(
            w13=w13_loc,
            w2=w2_loc,
            w13_block_scales=s13_loc.to(device),
            w2_block_scales=s2_loc.to(device),
            w13_global_scales=ones,
            w2_global_scales=ones.clone(),
        ),
    )


def _encode_row_base_csf(
    plane: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = plane.contiguous().reshape(-1, plane.shape[-1])
    rows, cols = flat.shape
    base = flat.min(dim=1).values.clamp(max=254).to(torch.uint8)
    delta = flat.to(torch.int16) - base[:, None].to(torch.int16)
    in_range = (delta == 0) | (delta == 1)
    bits = (delta == 1).to(torch.uint8)
    pad = (8 - (cols % 8)) % 8
    if pad:
        bits = torch.cat((bits, torch.zeros((rows, pad), dtype=torch.uint8)), dim=1)
    shifts = torch.arange(8, dtype=torch.uint8)
    bitplane = (
        ((bits.reshape(rows, -1, 8) << shifts).sum(dim=-1, dtype=torch.int16))
        .to(torch.uint8)
        .contiguous()
    )
    exc_idx = torch.nonzero((~in_range).reshape(-1), as_tuple=False).squeeze(-1).to(torch.int64)
    exc_val = flat.reshape(-1)[exc_idx].to(torch.uint8).contiguous()
    return base.contiguous(), bitplane, exc_val, exc_idx.to(torch.uint32).contiguous()


def _write_synthetic_trellismx_sidecar(
    root: Path,
    *,
    num_layers: int,
    num_experts: int,
    hidden_size: int = 5120,
    inter_global: int = 2304,
    seed: int = 777,
) -> Path:
    """Create canonical trellismx_tp2/ sidecar reshardable to TP=1, TP=2, TP=3, TP=4."""
    sub = root / "trellismx_tp2"
    sub.mkdir(parents=True, exist_ok=True)
    local_inter = inter_global // 2  # 1152 -> divisible by 16 & reshardable to 2304/1152/768/576
    h_tiles, i_tiles = hidden_size // 16, local_inter // 16
    rates_cycle = ("k2", "p25", "k3", "k4")
    rates_list = [rates_cycle[e % len(rates_cycle)] for e in range(num_experts)]
    rate_code = {"k2": 0, "p25": 1, "k3": 2, "k4": 3}
    tile_i16 = {"k2": 32, "p25": 40, "k3": 48, "k4": 64}
    rates_u8 = torch.tensor([rate_code[r] for r in rates_list], dtype=torch.uint8)
    slots_u16 = torch.zeros(num_experts, dtype=torch.uint16)
    counts = {r: 0 for r in rate_code}
    for e, r in enumerate(rates_list):
        slots_u16[e] = counts[r]
        counts[r] += 1

    gen = torch.Generator(device="cpu").manual_seed(seed)
    for layer in range(num_layers):
        suh = torch.where(
            torch.rand((hidden_size,), generator=gen) > 0.5,
            torch.ones((hidden_size,), dtype=torch.float16),
            -torch.ones((hidden_size,), dtype=torch.float16),
        )
        svh = torch.where(
            torch.rand((hidden_size,), generator=gen) > 0.5,
            torch.ones((hidden_size,), dtype=torch.float16),
            -torch.ones((hidden_size,), dtype=torch.float16),
        )
        draws = torch.zeros((num_experts,), dtype=torch.uint8)
        for rank in range(2):
            raw_inter = (torch.randn((num_experts, 3 * local_inter), generator=gen) * 0.05).to(torch.float16)
            inter_sc = torch.where(raw_inter.abs() < 0.01, torch.full_like(raw_inter, 0.05), raw_inter)
            s13 = torch.randint(118, 121, (num_experts, 2 * local_inter, hidden_size // 32), generator=gen, dtype=torch.uint8)
            s2 = torch.randint(118, 121, (num_experts, hidden_size, local_inter // 32), generator=gen, dtype=torch.uint8)
            b13, bp13, ex13, idx13 = _encode_row_base_csf(s13)
            b2, bp2, ex2, idx2 = _encode_row_base_csf(s2)
            tensors: dict[str, torch.Tensor] = {
                "gate_up_suh_fp16": suh,
                "down_svh_fp16": svh,
                "coupled_sign_draw_u8": draws,
                "expert_rate_u8": rates_u8,
                "expert_slot_u16": slots_u16,
                "intermediate_scales_fp16": inter_sc,
                "w13_scale_csf_base": b13,
                "w13_scale_csf_bitplane": bp13,
                "w13_scale_csf_exceptions": ex13,
                "w13_scale_csf_exc_index": idx13,
                "w2_scale_csf_base": b2,
                "w2_scale_csf_bitplane": bp2,
                "w2_scale_csf_exceptions": ex2,
                "w2_scale_csf_exc_index": idx2,
            }
            for r, c in counts.items():
                if c == 0:
                    continue
                tensors[f"w13_trellis_{r}"] = torch.randint(
                    -32768, 32768, (2, c, h_tiles, i_tiles, tile_i16[r]), generator=gen, dtype=torch.int16
                )
                tensors[f"w2_trellis_{r}"] = torch.randint(
                    -32768, 32768, (c, i_tiles, h_tiles, tile_i16[r]), generator=gen, dtype=torch.int16
                )
            meta = {
                "schema": "trellismx-p8-coupled-per-expert-rank.v2",
                "layer": str(layer),
                "rank": str(rank),
                "tp_size": "2",
                "world_size": "2",
                "num_experts": str(num_experts),
                "hidden_size": str(hidden_size),
                "local_intermediate_size": str(local_inter),
                "rate_set": "k2,p25,k3,k4",
                "law": "procedural-mcg-alpha2",
                "alphabet": "e4m3",
                "scale": "ue8m0-k32",
                "pair_mix_multiplier": "1664525",
                "pair_mix_increment": "1013904223",
                "rate_assignment_sha256": "0" * 64,
                **{f"experts_{r}": str(c) for r, c in counts.items()},
                "scale_storage": "csf",
                "csf_encoding": "ue8m0-row-base-offset1-u32-exceptions.v1",
                "weight_payload_bits": "1024",
            }
            save_file(tensors, str(sub / f"layer-{layer:03d}-rank-{rank}.safetensors"), metadata=meta)
    return root


def _quantize_bf16_mxfp8_unpadded(weight: torch.Tensor):
    """Pack a 64-aligned BF16 matrix as unpadded MXFP8LinearWeight (matches deepseek41/weights.py k_alignment=64)."""
    from b12x.gemm.blockscaled import MXFP8LinearWeight
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    rows, cols = weight.shape
    if cols % 128 == 0:
        return quantize_bf16_linear_as_mxfp8(weight)
    return MXFP8LinearWeight(quantize_mxfp8_rows_torch(weight), cols, cols, rows)


def _build_layer_weights(
    *,
    layer_idx: int,
    shard: TensorParallelShard,
    device: torch.device,
    seed: int,
    num_experts: int = 32,
    top_k: int = 6,
    swiglu_limit: float | None = 10.0,
    use_csf: bool = False,
    trellismx_root: Path | None = None,
    with_vision_correction: bool = False,
    fn_dtype: torch.dtype = torch.float32,
    separated_router: bool = False,
    routed_inter_global: int = 2304,
) -> LayerWeights:
    """Construct one rank's authentic DeepSeek-V4.1 LayerWeights with exact TP sharding."""
    hidden = 5120
    inter_global = 2304
    total_heads = 64
    total_groups = 8
    hpg = total_heads // total_groups  # 8
    group_width = hpg * 512  # 4096
    rank_dim = 1024

    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Attention projections: qkv_a is replicated; q_b, sink, wo_a, wo_b are group-partitioned (padded on TP3 Rank-2!).
    g_first, g_last = shard.padded_partition(total_groups)
    local_groups = g_last - g_first
    active_groups = max(0, min(total_groups, g_last) - g_first)
    local_heads = local_groups * hpg

    qkv_a_full = (torch.randn((1792, hidden), generator=gen) * 0.02).bfloat16().to(device)
    q_b_full = (torch.randn((total_heads * 512, 1280), generator=gen) * 0.02).bfloat16()
    q_b_loc = torch.zeros((local_heads * 512, 1280), dtype=torch.bfloat16)
    if active_groups > 0:
        q_b_loc[: active_groups * hpg * 512].copy_(
            q_b_full[g_first * hpg * 512 : (g_first + active_groups) * hpg * 512]
        )

    sink_full = torch.linspace(-0.2, 0.2, total_heads, dtype=torch.float32)
    sink_loc = torch.zeros((local_heads,), dtype=torch.float32)
    if active_groups > 0:
        sink_loc[: active_groups * hpg].copy_(sink_full[g_first * hpg : (g_first + active_groups) * hpg])

    wo_a_full = (torch.randn((total_groups * rank_dim, group_width), generator=gen) * 0.02).bfloat16()
    wo_b_full = (torch.randn((hidden, total_groups * rank_dim), generator=gen) * 0.02).bfloat16()
    wo_a_loc = torch.zeros((local_groups * rank_dim, group_width), dtype=torch.bfloat16)
    wo_b_loc = torch.zeros((hidden, local_groups * rank_dim), dtype=torch.bfloat16)
    if active_groups > 0:
        wo_a_loc[: active_groups * rank_dim].copy_(
            wo_a_full[g_first * rank_dim : (g_first + active_groups) * rank_dim]
        )
        wo_b_loc[:, : active_groups * rank_dim].copy_(
            wo_b_full[:, g_first * rank_dim : (g_first + active_groups) * rank_dim]
        )

    def _quantize_block32_fp8(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, k = w_bf16.shape
        blocks = w_bf16.float().reshape(n // 32, 32, k // 32, 32).permute(0, 2, 1, 3)
        amax = blocks.abs().amax(dim=(-2, -1))
        req = (amax / 448.0).clamp(min=2.0 ** -126)
        exp = torch.ceil(torch.log2(req)).to(torch.int32).clamp(-126, 127)
        sf_u8 = torch.where(amax == 0, torch.full_like(exp, 127), exp + 127).to(torch.uint8)
        scale = torch.pow(2.0, (sf_u8.to(torch.int32) - 127).float())
        q = (blocks / scale.unsqueeze(-1).unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        vals = q.permute(0, 2, 1, 3).reshape(n, k).contiguous()
        return vals, sf_u8.contiguous().view(torch.float8_e8m0fnu)

    wo_a_vals, wo_a_scales = _quantize_block32_fp8(wo_a_loc.to(device))
    wo_b_vals, wo_b_scales = _quantize_block32_fp8(wo_b_loc.to(device))
    wo_weights = wo_projection.pack_weights(
        wo_a_vals,
        wo_a_scales,
        wo_b_vals,
        wo_b_scales,
        groups=local_groups,
        group_width=group_width,
        rank=rank_dim,
        hidden=hidden,
        block_size=(32, 32),
    )

    attention = {
        "qkv_a": quantize_bf16_linear_as_mxfp8(qkv_a_full),
        "q_b": quantize_bf16_linear_as_mxfp8(q_b_loc.to(device)),
        "output": wo_weights,
        "q_norm": (1.0 + torch.randn((1280,), generator=gen) * 0.05).bfloat16().to(device),
        "kv_norm": (1.0 + torch.randn((512,), generator=gen) * 0.05).bfloat16().to(device),
        "sink": sink_loc.to(device),
    }

    # Shared expert: TP-sharded along intermediate dim (2304 / world_size).
    sh_first, sh_last = shard.partition(inter_global, alignment=64)
    sh_local = sh_last - sh_first
    sh_gate_full = (torch.randn((inter_global, hidden), generator=gen) * 0.02).bfloat16()
    sh_up_full = (torch.randn((inter_global, hidden), generator=gen) * 0.02).bfloat16()
    sh_down_full = (torch.randn((hidden, inter_global), generator=gen) * 0.02).bfloat16()
    sh_gu_loc = torch.cat((sh_gate_full[sh_first:sh_last], sh_up_full[sh_first:sh_last]), dim=0).contiguous()
    sh_dn_loc = sh_down_full[:, sh_first:sh_last].contiguous()
    assert sh_gu_loc.shape == (2 * sh_local, hidden)
    assert sh_dn_loc.shape == (hidden, sh_local)
    shared = MLPWeights(
        gate_up=quantize_bf16_linear_as_mxfp8(sh_gu_loc.to(device)),
        down=_quantize_bf16_mxfp8_unpadded(sh_dn_loc.to(device)),
    )

    router = (torch.randn((num_experts, hidden), generator=gen) * (0.005 if separated_router else 0.04)).bfloat16().to(device)
    if separated_router:
        perm = torch.randperm(num_experts, generator=gen)
        correction = ((torch.arange(num_experts, dtype=torch.float32) - 0.5 * num_experts) * 1.0)[perm].to(device)
    else:
        correction = (torch.randn((num_experts,), generator=gen) * 0.03).float().to(device)
    vision_correction = (
        (torch.randn((num_experts,), generator=gen) * 0.03).float().to(device)
        if with_vision_correction
        else None
    )

    if trellismx_root is not None:
        src = resolve_trellismx_source(trellismx_root, world_size=shard.world_size, num_layers=layer_idx + 1)
        assert src is not None
        routed = load_ds41_trellis_experts(
            src,
            layer=layer_idx,
            rank=shard.rank,
            world_size=shard.world_size,
            hidden_size=hidden,
            global_intermediate_size=routed_inter_global,
            num_experts=num_experts,
            top_k=top_k,
            swiglu_limit=10.0 if swiglu_limit is None else float(swiglu_limit),
            device=device,
        )
    else:
        routed = _build_w4a8_experts(
            num_experts=num_experts,
            hidden_size=hidden,
            inter_global=routed_inter_global,
            shard=shard,
            swiglu_limit=swiglu_limit,
            device=device,
            seed=seed + 1000,
            use_csf=use_csf,
        )

    experts = ExpertWeights(
        router=router,
        correction=correction,
        experts=routed,
        shared=shared,
        vision_correction=vision_correction,
    )

    residual = {
        "attn_norm.weight": (1.0 + torch.randn((hidden,), generator=gen) * 0.05).bfloat16().to(device),
        "ffn_norm.weight": (1.0 + torch.randn((hidden,), generator=gen) * 0.05).bfloat16().to(device),
        "hc_attn_fn": (torch.randn((24, 4 * hidden), generator=gen) * 0.03).to(fn_dtype).to(device),
        "hc_attn_scale": torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device),
        "hc_attn_base": (torch.randn((24,), generator=gen) * 0.1).float().to(device),
        "hc_ffn_fn": (torch.randn((24, 4 * hidden), generator=gen) * 0.03).to(fn_dtype).to(device),
        "hc_ffn_scale": torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=device),
        "hc_ffn_base": (torch.randn((24,), generator=gen) * 0.1).float().to(device),
    }
    return LayerWeights(attention=attention, experts=experts, residual=residual, engram=None)


def _empty_tables(shard: TensorParallelShard, device: torch.device) -> Tables:
    tmap = tuple(range(64))
    tbl = Tables(
        geometry=None,
        token_map=tmap,
        sources={},
        inputs={},
        mailboxes={},
        sequence=torch.zeros((1,), dtype=torch.int64, device=device),
        shard=shard,
        row_mapping={},
        columns=torch.zeros((1,), dtype=torch.int64, device=device),
    )
    tbl.__dict__["device_token_map"] = torch.tensor(tmap, dtype=torch.int64, device=device)
    tbl.__dict__["device_hash_geometry"] = (
        torch.zeros((1,), dtype=torch.int64, device=device),
        torch.ones((1,), dtype=torch.int64, device=device),
        torch.zeros((1,), dtype=torch.int64, device=device),
    )
    return tbl


def _make_decode_metadata(
    tokens: int,
    *,
    batch: int,
    device: torch.device,
    seed: int = 123,
    valid_tokens: int | None = None,
    samples: int | None = None,
) -> Metadata:
    per_req = tokens // batch
    assert per_req * batch == tokens
    n_samples = batch if samples is None else int(samples)
    md = Metadata.allocate(tokens, batch, 2, device, samples=n_samples, max_query_tokens=per_req)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    token_ids = torch.randint(4, 1000, (batch, per_req), generator=gen, dtype=torch.int64).to(device)
    starts = torch.arange(batch, dtype=torch.int64, device=device) * 3 + 5
    counts = torch.full((batch,), per_req, dtype=torch.int32, device=device)
    states = torch.arange(1, batch + 1, dtype=torch.int64, device=device)
    pages = torch.arange(1, batch * 2 + 1, dtype=torch.int32, device=device).view(batch, 2)
    live_rows = torch.tensor([batch], dtype=torch.int32, device=device)
    md.set(starts, counts, states, pages, token_ids, live_rows)
    if n_samples == tokens:
        md.sample_indices.copy_(torch.arange(tokens, dtype=torch.int64, device=device))
    if valid_tokens is not None:
        md.live_counts[0] = int(valid_tokens)
    return md


def _make_model_weights(
    cfg: ds_config.ModelConfig,
    layers: tuple[LayerWeights, ...],
    *,
    shard: TensorParallelShard,
    device: torch.device,
    seed: int = 999,
    draft_layers: tuple[LayerWeights, ...] | None = None,
) -> ModelWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    vocab = int(cfg.text["vocab_size"])
    hidden = int(cfg.text["hidden_size"])
    embedding = (torch.randn((vocab, hidden), generator=gen) * 0.05).bfloat16().to(device)
    norm = (1.0 + torch.randn((hidden,), generator=gen) * 0.05).bfloat16().to(device)
    v_first, v_last = shard.padded_partition(vocab, alignment=64)
    head = torch.zeros((v_last - v_first, hidden), dtype=torch.bfloat16, device=device)
    v_valid = max(0, min(vocab, v_last) - v_first)
    if v_valid > 0:
        head[:v_valid].copy_((torch.randn((v_valid, hidden), generator=gen) * 0.02).bfloat16().to(device))
    draft = None
    if draft_layers is not None:
        d_norm = (1.0 + torch.randn((hidden,), generator=gen) * 0.05).bfloat16().to(device)
        draft = DSparkWeights(
            layers=draft_layers,
            main_projection=None,
            context_kv=None,
            main_norm=torch.ones((hidden,), dtype=torch.bfloat16, device=device),
            norm=d_norm,
            markov_embedding=torch.zeros((16, hidden), dtype=torch.bfloat16, device=device),
            markov_head=head,
        )
    return ModelWeights(
        config=cfg,
        shard=shard,
        embedding=embedding,
        norm=norm,
        head=head,
        layers=layers,
        draft=draft,
        allocated_bytes=0,
    )


# ---------------------------------------------------------------------------
# 1. Single-layer PreparedLayer parity (W4A8 Dense & inline CSF, TP=1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tokens", "num_experts", "use_csf", "with_vision_and_valid"),
    [
        (1, 32, False, False),
        (4, 384, False, True),
        (8, 32, False, False),
        (16, 32, False, False),
        (32, 32, False, False),
        (64, 384, False, False),
        (1, 32, True, False),
        (4, 32, True, False),
        (16, 32, True, False),
        (64, 384, True, False),
    ],
)
@torch.no_grad()
def test_prepared_layer_w4a8_dense_and_csf_parity_tp1(
    tokens: int, num_experts: int, use_csf: bool, with_vision_and_valid: bool
):
    _require_sm120(1)
    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    cfg = _make_model_config(num_layers=2, num_experts=num_experts, aux_layers=())
    layer_w = _build_layer_weights(
        layer_idx=0,
        shard=shard,
        device=device,
        seed=4100 + tokens + (500 if use_csf else 0),
        num_experts=num_experts,
        use_csf=use_csf,
        with_vision_correction=with_vision_and_valid,
        # MidM (tokens > 8) runs native MXFP8 E4M3 wo_a QMMA while non-persistent reference
        # stays in BF16 until M >= 64; separate router margins for MidM so ~1% FP8 wo_a
        # rounding does not flip near-tie synthetic Gaussian top-k experts.
        separated_router=(tokens > 8),
    )
    batch = min(tokens, 4)
    md = _make_decode_metadata(
        tokens,
        batch=batch,
        device=device,
        seed=200 + tokens,
        valid_tokens=max(1, tokens - 1) if with_vision_and_valid else None,
    )
    if with_vision_and_valid:
        md.token_ids[0] = 129285  # triggers vision router correction bias on row 0

    gen = torch.Generator(device=device).manual_seed(300 + tokens)
    resid_in = (torch.randn((tokens, 4, 5120), generator=gen, device=device) * 0.15).bfloat16()
    pre_mix = initial_mix(tokens, device)
    rotary = ds_attention.Rotary(cfg, device)

    def run_variant(*, enable_pd: bool):
        pool = ContinuationPool.allocate(cfg, batch + 1, 8, device)
        pool.clear_for_preparation()
        scratch = Scratch.allocate(tokens, tokens, 1, device, experts=num_experts, top_k=6)
        arena = ScratchArena(device, overlap=True)
        pol = _policy_for_test(1, persistent_decode=enable_pd)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"pd-layer-t{tokens}-e{num_experts}-csf{int(use_csf)}-{int(enable_pd)}",
            workload_schema="decode-tp1",
            numerical_policy="checkpoint",
            autotune_effort="off",
            compile_workers=4,
        ) as session:
            session.register_scratch(arena)
            win_meta = ds_attention.AttentionIndices(md, mode="decode", tokens=tokens, page_size=128, width=128)
            layer = PreparedLayer(
                0,
                layer_w,
                None,
                scratch,
                md,
                pool,
                rotary,
                shard=shard,
                mode="decode",
                runtime=None,
                coordinator=None,
                session=session,
                name="layer0",
                workspace=arena,
                carry=False,
                defer_post=False,
                window_metadata=win_meta,
                policy=pol,
            )
            win_meta.functional()
            if enable_pd:
                assert layer.persistent_decode is not None
                assert layer.persistent_decode.backend == "w4a8"
                assert layer.persistent_decode.csf_inline is use_csf
            else:
                assert layer.persistent_decode is None
            session.tune(show_progress=False)
            arena.release_preparation()
            indices = win_meta(md)
            img_mask = (md.token_ids >= 129280) if with_vision_and_valid else None
            out_inc, out_mix, _, _ = layer(
                (resid_in.clone(),),
                pre_mix.clone(),
                md,
                indices,
                (None, None, None),
                image_mask=img_mask,
            )
            torch.cuda.synchronize(device)
            return out_inc[0].clone(), out_mix.clone()

    ref_res, ref_mix = run_variant(enable_pd=False)
    pd_res, pd_mix = run_variant(enable_pd=True)
    valid_n = max(1, tokens - 1) if with_vision_and_valid else tokens
    # Persistent decode runs native SM120 MXFP8 E4M3 QMMA (3-bit mantissa) on WO-B and Shared Down
    # across all M (and at M >= 64 reference PreparedAttention/PreparedMLP also quantize activations
    # to MXFP8 E4M3), yielding ~0.07-0.08 rel_l2 vs the non-persistent BF16 reference path.
    resid_min_cos = 0.994
    resid_max_rel = 0.11
    _assert_close_cos(
        pd_res[:valid_n],
        ref_res[:valid_n],
        label=f"W4A8 layer resid M={tokens} csf={use_csf}",
        min_cos=resid_min_cos,
        max_rel_l2=resid_max_rel,
    )
    _assert_close_cos(pd_mix[:valid_n], ref_mix[:valid_n], label=f"W4A8 layer pre_mix M={tokens} csf={use_csf}", min_cos=0.9995)


# ---------------------------------------------------------------------------
# 2. Multi-layer PreparedDecoder chain + aux + final norm + AOT + CUDAGraph
# ---------------------------------------------------------------------------


@torch.no_grad()
def test_prepared_decoder_multilayer_chain_aux_final_norm_aot_and_cudagraph_tp1():
    _require_sm120(1)
    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    tokens, batch = 8, 4
    num_layers, num_experts = 4, 32
    cfg = _make_model_config(num_layers=num_layers, num_experts=num_experts, aux_layers=(2,))
    layer_ws = tuple(
        _build_layer_weights(
            layer_idx=i,
            shard=shard,
            device=device,
            seed=5000 + i * 37,
            num_experts=num_experts,
            separated_router=True,
        )
        for i in range(num_layers)
    )
    weights = _make_model_weights(cfg, layer_ws, shard=shard, device=device, seed=5555, draft_layers=layer_ws[:1])
    tables = _empty_tables(shard, device)
    md = _make_decode_metadata(tokens, batch=batch, device=device, seed=600)

    def build_decoder(*, enable_pd: bool):
        pool = ContinuationPool.allocate(cfg, batch + 1, 8, device, dspark=True)
        pool.clear_for_preparation()
        scratch = Scratch.allocate(tokens, batch, 1, device, experts=num_experts, top_k=6)
        arena = ScratchArena(device, overlap=True)
        pol = _policy_for_test(1, persistent_decode=enable_pd)
        session = RecordedPreparationSession(
            device=device,
            checkpoint=f"pd-decoder-chain-{int(enable_pd)}",
            workload_schema="decode-chain-tp1",
            numerical_policy="checkpoint",
            autotune_effort="off",
            compile_workers=8,
        )
        session.__enter__()
        session.register_scratch(arena)
        dec = PreparedDecoder(
            weights,
            tables,
            scratch,
            md,
            pool,
            mode="decode",
            runtime=None,
            vocabulary_runtime=None,
            coordinator=None,
            session=session,
            name="decoder",
            workspace=arena,
            policy=pol,
        )
        if enable_pd:
            assert dec.has_persistent_decode is True
            assert dec.layers[0].persistent_decode.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
            assert dec.layers[0].persistent_decode.emit_next_mxfp8 is _next_qkv_accepts_prequant(dec.layers[1])
            assert dec.layers[1].persistent_decode.write_stream_mean is True
            assert dec.layers[2].persistent_incoming is True
            assert dec.layers[-1].persistent_decode.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
            assert dec.layers[-1].persistent_decode.emit_next_mxfp8 is False
            # Sequential homogeneous layers reuse one persistent scratch buffer safely!
            assert dec.layers[1].persistent_decode.scratch is not None
        else:
            assert all(layer.persistent_decode is None for layer in dec.layers)
        session.tune(show_progress=False)
        arena.release_preparation()
        return session, dec, pool, arena

    ref_session, ref_dec, _, _ = build_decoder(enable_pd=False)
    pd_session, pd_dec, _, _ = build_decoder(enable_pd=True)
    try:
        # Verify zero runtime compilation inside session.capture() + Ignition AOT compile_forward!
        out_h = torch.empty((batch, 5120), dtype=torch.bfloat16, device=device)
        out_l = torch.empty((batch, 129280), dtype=torch.float32, device=device)
        out_a = torch.empty((tokens, 5120), dtype=torch.bfloat16, device=device)

        def _pd_step():
            h, lg, aux, _ = pd_dec(md)
            out_h.copy_(h)
            out_l.copy_(lg)
            out_a.copy_(aux)

        compiled_pd = compile_forward(_pd_step)
        with pd_session.capture():
            compiled_pd()
        torch.cuda.synchronize(device)
        ref_h, ref_l, ref_a, _ = ref_dec(md)
        torch.cuda.synchronize(device)

        # 4 stacked layers with native MXFP8 WO-B/ShDown vs BF16 reference compound by sqrt(4) (~0.14 rel_l2);
        # layer-1 aux (2 layers) compounds by sqrt(2) (~0.10 rel_l2).
        _assert_close_cos(out_h, ref_h, label="Decoder chain eager hidden", min_cos=0.985, max_rel_l2=0.17)
        _assert_close_cos(out_l, ref_l, label="Decoder chain eager logits", min_cos=0.985, max_rel_l2=0.17)
        _assert_close_cos(out_a, ref_a, label="Decoder chain eager aux (write_stream_mean)", min_cos=0.992, max_rel_l2=0.12)

        # Capture into CUDA graph and replay 6 iterations with changing token_ids & positions!
        graph = torch.cuda.CUDAGraph()
        try:
            with pd_session.capture(), torch.cuda.graph(graph):
                compiled_pd()
            for step in range(6):
                md.token_ids.add_(7).remainder_(1000).add_(4)
                md.starts.add_(1)
                md.positions.add_(1)
                out_h.zero_()
                out_l.zero_()
                out_a.zero_()
                before_alloc = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                graph.replay()
                torch.cuda.synchronize(device)
                after_alloc = torch.cuda.memory_stats(device)["allocation.all.allocated"]
                assert after_alloc == before_alloc, f"replay {step}: unexpected CUDA allocation"

                ref_h, ref_l, ref_a, _ = ref_dec(md)
                torch.cuda.synchronize(device)
                _assert_close_cos(out_h, ref_h, label=f"Decoder CUDAGraph replay {step} hidden", min_cos=0.985, max_rel_l2=0.17)
                _assert_close_cos(out_l, ref_l, label=f"Decoder CUDAGraph replay {step} logits", min_cos=0.985, max_rel_l2=0.17)
                _assert_close_cos(out_a, ref_a, label=f"Decoder CUDAGraph replay {step} aux", min_cos=0.992, max_rel_l2=0.12)
        finally:
            graph.reset()
    finally:
        pd_session.__exit__(None, None, None)
        ref_session.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 3. DSpark PreparedDraft chain (D0..D2) parity & CUDAGraph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("logit_slice", [None, (0, 2)])
@torch.no_grad()
def test_prepared_draft_dspark_chain_parity_and_cudagraph_tp1(logit_slice):
    _require_sm120(1)
    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    batch, block = 2, 4
    tokens = batch * block
    cfg = _make_model_config(num_layers=2, num_experts=32, draft_layers=3, draft_experts=32, draft_top_k=3)
    draft_ws = tuple(
        _build_layer_weights(
            layer_idx=i,
            shard=shard,
            device=device,
            seed=7000 + i * 53,
            num_experts=32,
            top_k=3,
            separated_router=True,
        )
        for i in range(3)
    )
    weights = _make_model_weights(cfg, draft_ws[:2], shard=shard, device=device, seed=7777, draft_layers=draft_ws)
    md = _make_decode_metadata(tokens, batch=batch, device=device, seed=800, samples=tokens)

    def run_draft(*, enable_pd: bool, capture_replay: bool):
        pool = ContinuationPool.allocate(cfg, batch + 1, 8, device, dspark=True)
        pool.clear_for_preparation()
        scratch = DraftScratch.allocate(tokens, tokens, 1, device, experts=32, top_k=3)
        arena = ScratchArena(device, overlap=True)
        pol = _policy_for_test(1, persistent_decode=enable_pd)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"pd-draft-slice{logit_slice}-{int(enable_pd)}",
            workload_schema="draft-tp1",
            numerical_policy="checkpoint",
            autotune_effort="off",
            compile_workers=4,
        ) as session:
            session.register_scratch(arena)
            draft = PreparedDraft(
                weights,
                scratch,
                md,
                pool,
                runtime=None,
                vocabulary_runtime=None,
                coordinator=None,
                session=session,
                name="draft",
                workspace=arena,
                logit_slice=logit_slice,
                policy=pol,
            )
            if enable_pd:
                assert draft.layers[0].persistent_decode.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                assert draft.layers[1].persistent_decode.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                assert draft.layers[-1].persistent_decode.epilogue_mode == EPILOGUE_POST_ONLY
            else:
                assert all(layer.persistent_decode is None for layer in draft.layers)
            session.tune(show_progress=False)
            arena.release_preparation()
            logits, _, features = draft(md)
            torch.cuda.synchronize(device)
            eager_res = (logits.clone(), features["head_hidden"].clone())
            if capture_replay:
                out_lg = torch.empty_like(logits)
                out_hh = torch.empty_like(features["head_hidden"])

                def _step():
                    lg, _, feat = draft(md)
                    out_lg.copy_(lg)
                    out_hh.copy_(feat["head_hidden"])

                comp = compile_forward(_step)
                comp()
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                try:
                    with session.capture(), torch.cuda.graph(graph):
                        comp()
                    for _ in range(3):
                        out_lg.zero_()
                        out_hh.zero_()
                        graph.replay()
                        torch.cuda.synchronize(device)
                        _assert_close_cos(out_lg, eager_res[0], label="Draft CUDAGraph logits", min_cos=0.9999)
                        _assert_close_cos(out_hh, eager_res[1], label="Draft CUDAGraph head_hidden", min_cos=0.9999)
                finally:
                    graph.reset()
            return eager_res

    ref_lg, ref_hh = run_draft(enable_pd=False, capture_replay=False)
    pd_lg, pd_hh = run_draft(enable_pd=True, capture_replay=True)
    _assert_close_cos(pd_hh, ref_hh, label=f"Draft head_hidden slice={logit_slice}", min_cos=0.990, max_rel_l2=0.14)
    _assert_close_cos(pd_lg, ref_lg, label=f"Draft logits slice={logit_slice}", min_cos=0.990, max_rel_l2=0.14)


# ---------------------------------------------------------------------------
# 4. TrellisMX P8 (P8NativeTPMoE 3-stage PDL) parity & CUDAGraph (TP=1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tokens", [1, 4, 16])
@torch.no_grad()
def test_prepared_layer_trellismx_p8_3stage_pdl_parity_and_cudagraph_tp1(tmp_path, tokens: int):
    _require_sm120(1)
    device = torch.device("cuda:0")
    shard = TensorParallelShard(0, 1)
    num_layers, num_experts = 2, 32
    _write_synthetic_trellismx_sidecar(tmp_path, num_layers=num_layers, num_experts=num_experts, seed=9100)
    cfg = _make_model_config(num_layers=num_layers, num_experts=num_experts, aux_layers=())
    layer_ws = tuple(
        _build_layer_weights(
            layer_idx=i,
            shard=shard,
            device=device,
            seed=9200 + i * 29,
            num_experts=num_experts,
            trellismx_root=tmp_path,
        )
        for i in range(num_layers)
    )
    batch = min(tokens, 4)
    md = _make_decode_metadata(tokens, batch=batch, device=device, seed=9300 + tokens)
    gen = torch.Generator(device=device).manual_seed(9400 + tokens)
    resid_in = (torch.randn((tokens, 4, 5120), generator=gen, device=device) * 0.15).bfloat16()
    pre_mix = initial_mix(tokens, device)
    rotary = ds_attention.Rotary(cfg, device)

    def run_tmx_chain(*, enable_pd: bool, capture_replay: bool):
        pool = ContinuationPool.allocate(cfg, batch + 1, 8, device)
        pool.clear_for_preparation()
        scratch = Scratch.allocate(tokens, tokens, 1, device, experts=num_experts, top_k=6)
        arena = ScratchArena(device, overlap=True)
        pol = _policy_for_test(1, persistent_decode=enable_pd, trellismx=True)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"pd-tmx-t{tokens}-{int(enable_pd)}",
            workload_schema="decode-tmx-tp1",
            numerical_policy="checkpoint",
            autotune_effort="off",
            compile_workers=4,
        ) as session:
            session.register_scratch(arena)
            win_meta = ds_attention.AttentionIndices(md, mode="decode", tokens=tokens, page_size=128, width=128)
            layers = []
            carry = False
            for i in range(num_layers):
                prev_pd = None if i == 0 else layers[i - 1].persistent_decode
                layer = PreparedLayer(
                    i,
                    layer_ws[i],
                    None,
                    scratch,
                    md,
                    pool,
                    rotary,
                    shard=shard,
                    mode="decode",
                    runtime=None,
                    coordinator=None,
                    session=session,
                    name=f"tmx.layer{i}",
                    workspace=arena,
                    carry=carry,
                    defer_post=(i + 1 < num_layers),
                    window_metadata=win_meta,
                    policy=pol,
                    prev_persistent_fused=(prev_pd is not None),
                    defer_persistent_link=True,
                )
                layers.append(layer)
                carry = (i + 1 < num_layers) and layer.persistent_decode is None
            if enable_pd:
                link_persistent_decode_layers(
                    layers, layer_ws, session=session, workspace=arena, name="tmx"
                )
                assert all(layer.persistent_decode is not None for layer in layers)
                assert all(layer.persistent_decode.backend == "trellismx_p8" for layer in layers)
                assert layers[0].persistent_decode.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                assert layers[1].persistent_decode.epilogue_mode == EPILOGUE_POST_ONLY
            win_meta.functional()
            session.tune(show_progress=False)
            arena.release_preparation()
            if enable_pd:
                # Verify P8 Stage-2 workspace was allocated via ScratchArena while persistent barrier scratch is separate!
                assert layers[0].persistent_decode.p8_scratch is not None
                assert layers[0].persistent_decode.p8_scratch.data_ptr() != layers[0].persistent_decode.scratch.data_ptr()

            indices = win_meta(md)
            inc = (resid_in.clone(),)
            mix = pre_mix.clone()
            for layer in layers:
                inc, mix, _, _ = layer(inc, mix, md, indices, (None, None, None))
            torch.cuda.synchronize(device)
            eager_out = (inc[0].clone(), mix.clone())

            if capture_replay:
                out_r = torch.empty_like(eager_out[0])
                out_m = torch.empty_like(eager_out[1])

                def _step():
                    c_inc = (resid_in,)
                    c_mix = pre_mix
                    for layer in layers:
                        c_inc, c_mix, _, _ = layer(c_inc, c_mix, md, indices, (None, None, None))
                    out_r.copy_(c_inc[0])
                    out_m.copy_(c_mix)

                comp = compile_forward(_step)
                comp()
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                try:
                    with session.capture(), torch.cuda.graph(graph):
                        comp()
                    for _ in range(4):
                        out_r.zero_()
                        out_m.zero_()
                        graph.replay()
                        torch.cuda.synchronize(device)
                        _assert_close_cos(out_r, eager_out[0], label=f"TMX CUDAGraph resid M={tokens}", min_cos=0.9999)
                finally:
                    graph.reset()
            return eager_out

    ref_res, ref_mix = run_tmx_chain(enable_pd=False, capture_replay=False)
    pd_res, pd_mix = run_tmx_chain(enable_pd=True, capture_replay=True)
    # 2 stacked TrellisMX P8 layers with native MXFP8 WO-B/ShDown vs BF16 reference (~0.08 rel_l2).
    _assert_close_cos(pd_res, ref_res, label=f"TMX P8 3-stage PDL resid M={tokens}", min_cos=0.994, max_rel_l2=0.10)
    _assert_close_cos(pd_mix, ref_mix, label=f"TMX P8 3-stage PDL pre_mix M={tokens}", min_cos=0.999)


# ---------------------------------------------------------------------------
# 5. Multi-GPU TP=3 (Rank-2 padded WO!) & TP=4 (W4A8 Dense, CSF & TrellisMX P8)
# ---------------------------------------------------------------------------


def _tp_worker(
    rank: int,
    world_size: int,
    port: int,
    backend_kind: str,  # "w4a8_dense" | "w4a8_csf" | "trellismx_p8"
    tokens: int,
    trellismx_dir: str | None,
) -> None:
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    pg = dist.group.WORLD
    coord = CollectivePreparation(pg)
    shard = TensorParallelShard(rank, world_size)
    is_tmx = backend_kind == "trellismx_p8"
    use_csf = backend_kind == "w4a8_csf"
    num_layers = 2 if is_tmx else 3
    num_experts = 32
    batch = min(tokens, 4)

    # Single shared PCIeOneshotAllReduce channel (reused across all layers, zero duplicate IPC!).
    ar_runtime = create_all_reduce_runtime(
        pg, device, max_tokens=max(96, tokens), hidden_size=5120
    )
    cfg = _make_model_config(
        num_layers=num_layers,
        num_experts=num_experts,
        aux_layers=(num_layers - 1,) if not is_tmx else (),
    )
    routed_inter_global = 2048 if (is_tmx and world_size == 4) else 2304
    tmx_path = Path(trellismx_dir) if trellismx_dir is not None else None
    layer_ws = tuple(
        _build_layer_weights(
            layer_idx=i,
            shard=shard,
            device=device,
            seed=11000 + i * 41,
            num_experts=num_experts,
            use_csf=use_csf,
            trellismx_root=tmx_path,
            separated_router=True,
            routed_inter_global=routed_inter_global,
        )
        for i in range(num_layers)
    )
    md = _make_decode_metadata(tokens, batch=batch, device=device, seed=12000 + tokens)
    gen = torch.Generator(device="cpu").manual_seed(13000 + tokens)
    resid_in = (torch.randn((tokens, 4, 5120), generator=gen) * 0.15).bfloat16().to(device)
    pre_mix = initial_mix(tokens, device)
    rotary = ds_attention.Rotary(cfg, device)
    final_norm = (1.0 + torch.randn((5120,), generator=gen) * 0.05).bfloat16().to(device)

    def run_tp_chain(*, enable_pd: bool, capture_replay: bool):
        pool = ContinuationPool.allocate(cfg, batch + 1, 8, device)
        pool.clear_for_preparation()
        scratch = Scratch.allocate(tokens, tokens, world_size, device, experts=num_experts, top_k=6)
        arena = ScratchArena(device, overlap=True)
        pol = _policy_for_test(world_size, persistent_decode=enable_pd, trellismx=is_tmx)
        with RecordedPreparationSession(
            device=device,
            checkpoint=f"pd-tp{world_size}-{backend_kind}-t{tokens}-r{rank}-{int(enable_pd)}",
            workload_schema=f"decode-tp{world_size}",
            numerical_policy="checkpoint",
            autotune_effort="off",
            coordinator=coord,
            compile_workers=4,
        ) as session:
            session.register_scratch(arena)
            win_meta = ds_attention.AttentionIndices(md, mode="decode", tokens=tokens, page_size=128, width=128)
            layers = []
            carry = False
            for i in range(num_layers):
                prev_pd = None if i == 0 else layers[i - 1].persistent_decode
                layer = PreparedLayer(
                    i,
                    layer_ws[i],
                    None,
                    scratch,
                    md,
                    pool,
                    rotary,
                    shard=shard,
                    mode="decode",
                    runtime=ar_runtime,
                    coordinator=coord,
                    session=session,
                    name=f"tp{world_size}.layer{i}",
                    workspace=arena,
                    carry=carry,
                    defer_post=(i + 1 < num_layers),
                    window_metadata=win_meta,
                    policy=pol,
                    prev_persistent_fused=(prev_pd is not None),
                    defer_persistent_link=True,
                )
                layers.append(layer)
                carry = (i + 1 < num_layers) and layer.persistent_decode is None
            if enable_pd:
                link_persistent_decode_layers(
                    layers,
                    layer_ws,
                    session=session,
                    workspace=arena,
                    name=f"tp{world_size}",
                    aux_layers=(num_layers - 1,) if not is_tmx else (),
                    final_norm_weight=final_norm,
                    final_epilogue_mode=EPILOGUE_FUSED_NEXT_PRE_ATTN,
                )
                for layer in layers:
                    assert layer.persistent_decode is not None
                    assert layer.persistent_decode.backend == ("trellismx_p8" if is_tmx else "w4a8")
                    if world_size == 3 and rank == 2:
                        assert layer.persistent_decode.local_groups == 3
                        assert layer.persistent_decode.active_wo_groups == 2
                    assert layer.persistent_decode.csf_inline is use_csf
                assert layers[-1].persistent_decode.epilogue_mode == EPILOGUE_FUSED_NEXT_PRE_ATTN
                assert layers[-1].persistent_decode.emit_next_mxfp8 is False
            win_meta.functional()
            session.tune(show_progress=False)
            arena.release_preparation()

            indices = win_meta(md)
            dist.barrier()
            inc = (resid_in.clone(),)
            mix = pre_mix.clone()
            aux_cap = []
            for layer in layers:
                sm_h = aux_cap if (enable_pd and layer.persistent_decode.write_stream_mean) else None
                inc, mix, _, _ = layer(inc, mix, md, indices, (None, None, None), stream_mean_handoff=sm_h)
            torch.cuda.synchronize(device)
            dist.barrier()

            eager_resid = inc[0].clone()
            if enable_pd:
                eager_hidden = inc[1].clone()
            else:
                eager_hidden = ds_attention.collapse_rmsnorm(
                    eager_resid, mix, final_norm, cfg.text["rms_norm_eps"]
                ).clone()
            eager_aux = aux_cap[0].clone() if aux_cap else None

            if capture_replay:
                out_r = torch.empty_like(eager_resid)
                out_h = torch.empty_like(eager_hidden)

                def _step():
                    c_inc = (resid_in,)
                    c_mix = pre_mix
                    for layer in layers:
                        c_inc, c_mix, _, _ = layer(c_inc, c_mix, md, indices, (None, None, None))
                    out_r.copy_(c_inc[0])
                    out_h.copy_(c_inc[1])

                comp = compile_forward(_step)
                comp()
                torch.cuda.synchronize(device)
                dist.barrier()
                capture_stream = torch.cuda.Stream(device=device)
                capture_stream.wait_stream(torch.cuda.current_stream(device))
                graph = torch.cuda.CUDAGraph()
                try:
                    with (
                        ar_runtime.capture(stream=capture_stream),
                        session.capture(),
                        torch.cuda.graph(graph, stream=capture_stream),
                    ):
                        comp()
                    torch.cuda.current_stream(device).wait_stream(capture_stream)
                    dist.barrier()
                    for rep in range(4):
                        out_r.zero_()
                        out_h.zero_()
                        graph.replay()
                        torch.cuda.synchronize(device)
                        dist.barrier()
                        _assert_close_cos(
                            out_r,
                            eager_resid,
                            label=f"TP{world_size} r{rank} {backend_kind} CUDAGraph rep={rep} resid",
                            min_cos=0.9998,
                        )
                        _assert_close_cos(
                            out_h,
                            eager_hidden,
                            label=f"TP{world_size} r{rank} {backend_kind} CUDAGraph rep={rep} hidden",
                            min_cos=0.9998,
                        )
                finally:
                    graph.reset()
            return eager_resid, eager_hidden, eager_aux

    ref_resid, ref_hidden, _ = run_tp_chain(enable_pd=False, capture_replay=False)
    pd_resid, pd_hidden, pd_aux = run_tp_chain(enable_pd=True, capture_replay=True)
    # 2-3 stacked W4A8/MXFP8 layers compound single-layer quantization noise by sqrt(L) (~0.10-0.12 rel_l2).
    _assert_close_cos(
        pd_resid,
        ref_resid,
        label=f"TP{world_size} r{rank} {backend_kind} M={tokens} resid",
        min_cos=0.990,
        max_rel_l2=0.14,
    )
    _assert_close_cos(
        pd_hidden,
        ref_hidden,
        label=f"TP{world_size} r{rank} {backend_kind} M={tokens} hidden",
        min_cos=0.990,
        max_rel_l2=0.14,
    )
    if not is_tmx:
        assert pd_aux is not None and torch.isfinite(pd_aux).all()
    ar_runtime.close()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize(
    ("world_size", "backend_kind", "tokens"),
    [
        (3, "w4a8_dense", 4),
        (3, "w4a8_dense", 16),
        (4, "w4a8_dense", 4),
        (4, "w4a8_csf", 4),
        (3, "trellismx_p8", 4),
        (4, "trellismx_p8", 4),
    ],
)
def test_multigpu_tp3_tp4_persistent_decode_parity_and_cudagraph(
    world_size: int, backend_kind: str, tokens: int
):
    _require_sm120(world_size)
    tmx_dir = ""
    tmp_ctx = None
    if backend_kind == "trellismx_p8":
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ds41_pd_tmx_")
        _write_synthetic_trellismx_sidecar(
            Path(tmp_ctx.name),
            num_layers=2,
            num_experts=32,
            inter_global=2048 if world_size == 4 else 2304,
            seed=14000 + world_size,
        )
        tmx_dir = tmp_ctx.name
    try:
        port = _free_port()
        procs: list[subprocess.Popen] = []
        for rank in range(world_size):
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                str(rank),
                str(world_size),
                str(port),
                backend_kind,
                str(tokens),
                tmx_dir,
            ]
            procs.append(
                subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            )
        failures: list[str] = []
        for rank, proc in enumerate(procs):
            out, err = proc.communicate(timeout=210)
            if proc.returncode != 0:
                failures.append(f"rank {rank} rc={proc.returncode}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        if failures:
            pytest.fail(f"TP{world_size} {backend_kind} M={tokens} failed:\n" + "\n---\n".join(failures))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    try:
        _tp_worker(
            rank=int(sys.argv[1]),
            world_size=int(sys.argv[2]),
            port=int(sys.argv[3]),
            backend_kind=str(sys.argv[4]),
            tokens=int(sys.argv[5]),
            trellismx_dir=sys.argv[6] or None,
        )
    except BaseException:
        traceback.print_exc()
        sys.exit(1)
