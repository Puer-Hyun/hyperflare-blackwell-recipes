# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused SM120 Triton kernels for Dots.OCR ViT 2D-RoPE split and LLM QKV-bias+1D-RoPE+KV-write."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _vision_qkv_rope_split_kernel(
    QKV,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    QKV_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    """Fuse ViT QKV split + NeoX 2D RoPE (FP32 trig) into contiguous [P, H, D] outputs."""
    pid = tl.program_id(0)
    token = pid // HEADS
    head = pid % HEADS
    half = tl.arange(0, HALF_DIM)

    qkv_base = QKV + token * QKV_STRIDE
    out_off = (token * HEADS + head) * HEAD_DIM
    cos = tl.load(COS + token * HALF_DIM + half).to(tl.float32)
    sin = tl.load(SIN + token * HALF_DIM + half).to(tl.float32)

    # Q: [0 : HEADS * HEAD_DIM]
    q_base = qkv_base + head * HEAD_DIM
    q0 = tl.load(q_base + half).to(tl.float32)
    q1 = tl.load(q_base + HALF_DIM + half).to(tl.float32)
    tl.store(Q_OUT + out_off + half, (q0 * cos - q1 * sin).to(tl.bfloat16))
    tl.store(Q_OUT + out_off + HALF_DIM + half, (q1 * cos + q0 * sin).to(tl.bfloat16))

    # K: [HEADS * HEAD_DIM : 2 * HEADS * HEAD_DIM]
    k_base = qkv_base + (HEADS + head) * HEAD_DIM
    k0 = tl.load(k_base + half).to(tl.float32)
    k1 = tl.load(k_base + HALF_DIM + half).to(tl.float32)
    tl.store(K_OUT + out_off + half, (k0 * cos - k1 * sin).to(tl.bfloat16))
    tl.store(K_OUT + out_off + HALF_DIM + half, (k1 * cos + k0 * sin).to(tl.bfloat16))

    # V: [2 * HEADS * HEAD_DIM : 3 * HEADS * HEAD_DIM]
    v_base = qkv_base + (2 * HEADS + head) * HEAD_DIM
    v0 = tl.load(v_base + half)
    v1 = tl.load(v_base + HALF_DIM + half)
    tl.store(V_OUT + out_off + half, v0)
    tl.store(V_OUT + out_off + HALF_DIM + half, v1)


def vision_qkv_rope_split(
    qkv: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
) -> None:
    """Split fused [P, 3*H*D] BF16 QKV and apply FP32 NeoX 2D RoPE to Q and K."""
    tokens, heads, head_dim = q_out.shape
    half_dim = head_dim // 2
    torch.library.wrap_triton(_vision_qkv_rope_split_kernel)[(tokens * heads,)](
        qkv,
        cos,
        sin,
        q_out,
        k_out,
        v_out,
        QKV_STRIDE=qkv.stride(0),
        HEADS=heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        num_warps=4,
    )


@triton.jit
def _llm_qkv_bias_rope_kv_write_kernel(
    QKV,
    BIAS,
    POSITIONS,
    SLOTS,
    COS_TABLE,
    SIN_TABLE,
    Q_OUT,
    K_CACHE,
    V_CACHE,
    QKV_STRIDE: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF_DIM: tl.constexpr,
    MAX_POS: tl.constexpr,
    KV_FP8: tl.constexpr,
):
    """Fuse QKV bias add + 1D NeoX RoPE (FP32) + direct BF16/FP8 paged KV cache write."""
    pid = tl.program_id(0)
    total_heads = Q_HEADS + KV_HEADS
    token = pid // total_heads
    head = pid % total_heads
    half = tl.arange(0, HALF_DIM)

    raw_pos = tl.load(POSITIONS + token).to(tl.int64)
    pos = tl.minimum(tl.maximum(raw_pos, 0), MAX_POS - 1)
    cos = tl.load(COS_TABLE + pos * HALF_DIM + half).to(tl.float32)
    sin = tl.load(SIN_TABLE + pos * HALF_DIM + half).to(tl.float32)

    qkv_base = QKV + token * QKV_STRIDE
    if head < Q_HEADS:
        col0 = head * HEAD_DIM + half
        col1 = col0 + HALF_DIM
        q0 = tl.load(qkv_base + col0).to(tl.float32) + tl.load(BIAS + col0).to(tl.float32)
        q1 = tl.load(qkv_base + col1).to(tl.float32) + tl.load(BIAS + col1).to(tl.float32)
        q0 = q0.to(tl.bfloat16).to(tl.float32)
        q1 = q1.to(tl.bfloat16).to(tl.float32)
        out_off = (token * Q_HEADS + head) * HEAD_DIM
        tl.store(Q_OUT + out_off + half, (q0 * cos - q1 * sin).to(tl.bfloat16))
        tl.store(Q_OUT + out_off + HALF_DIM + half, (q1 * cos + q0 * sin).to(tl.bfloat16))
    else:
        slot = tl.load(SLOTS + token).to(tl.int64)
        if slot >= 0:
            kv_h = head - Q_HEADS
            k_col0 = (Q_HEADS + kv_h) * HEAD_DIM + half
            k_col1 = k_col0 + HALF_DIM
            k0 = tl.load(qkv_base + k_col0).to(tl.float32) + tl.load(BIAS + k_col0).to(tl.float32)
            k1 = tl.load(qkv_base + k_col1).to(tl.float32) + tl.load(BIAS + k_col1).to(tl.float32)
            k0 = k0.to(tl.bfloat16).to(tl.float32)
            k1 = k1.to(tl.bfloat16).to(tl.float32)
            rk0 = k0 * cos - k1 * sin
            rk1 = k1 * cos + k0 * sin

            v_col0 = (Q_HEADS + KV_HEADS + kv_h) * HEAD_DIM + half
            v_col1 = v_col0 + HALF_DIM
            v0 = (tl.load(qkv_base + v_col0).to(tl.float32) + tl.load(BIAS + v_col0).to(tl.float32)).to(tl.bfloat16)
            v1 = (tl.load(qkv_base + v_col1).to(tl.float32) + tl.load(BIAS + v_col1).to(tl.float32)).to(tl.bfloat16)

            cache_off = (slot * KV_HEADS + kv_h) * HEAD_DIM
            if KV_FP8:
                rk0_u8 = tl.minimum(tl.maximum(rk0, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                rk1_u8 = tl.minimum(tl.maximum(rk1, -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                v0_u8 = tl.minimum(tl.maximum(v0.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                v1_u8 = tl.minimum(tl.maximum(v1.to(tl.float32), -448.0), 448.0).to(tl.float8e4nv).to(tl.uint8, bitcast=True)
                tl.store(K_CACHE + cache_off + half, rk0_u8)
                tl.store(K_CACHE + cache_off + HALF_DIM + half, rk1_u8)
                tl.store(V_CACHE + cache_off + half, v0_u8)
                tl.store(V_CACHE + cache_off + HALF_DIM + half, v1_u8)
            else:
                tl.store(K_CACHE + cache_off + half, rk0.to(tl.bfloat16))
                tl.store(K_CACHE + cache_off + HALF_DIM + half, rk1.to(tl.bfloat16))
                tl.store(V_CACHE + cache_off + half, v0)
                tl.store(V_CACHE + cache_off + HALF_DIM + half, v1)


def llm_qkv_bias_rope_kv_write(
    qkv: torch.Tensor,
    bias: torch.Tensor,
    positions: torch.Tensor,
    slots: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    """Apply QKV bias + 1D NeoX RoPE and write K/V directly into paged BF16 or FP8 cache."""
    tokens, q_heads, head_dim = q_out.shape
    kv_heads = k_cache.shape[2]
    half_dim = head_dim // 2
    kv_fp8 = k_cache.dtype == torch.float8_e4m3fn
    k_dst = k_cache.view(torch.uint8) if kv_fp8 else k_cache
    v_dst = v_cache.view(torch.uint8) if kv_fp8 else v_cache
    torch.library.wrap_triton(_llm_qkv_bias_rope_kv_write_kernel)[(tokens * (q_heads + kv_heads),)](
        qkv,
        bias,
        positions,
        slots,
        cos_table,
        sin_table,
        q_out,
        k_dst,
        v_dst,
        QKV_STRIDE=qkv.stride(0),
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=half_dim,
        MAX_POS=cos_table.shape[0],
        KV_FP8=kv_fp8,
        num_warps=4,
    )
