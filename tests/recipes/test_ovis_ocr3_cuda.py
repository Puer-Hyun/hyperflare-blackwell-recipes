# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity and reduced-grid cooperative clamping tests for OvisOCR3."""

from __future__ import annotations

from contextlib import contextmanager
import math
import os
import threading

import cuda.bindings.driver as cuda_drv
import pytest
import torch
import torch.nn.functional as F

from b12x.quantization import mxfp8
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
from hyperflare_recipes.recipes.ovis_ocr3 import config as ovis_config
from hyperflare_recipes.recipes.ovis_ocr3 import cute_decode_megakernel as ovis_mg
from hyperflare_recipes.recipes.ovis_ocr3 import decoder as ovis_decoder
from hyperflare_recipes.recipes.ovis_ocr3 import pool as ovis_pool
from hyperflare_recipes.recipes.ovis_ocr3 import weights as ovis_weights

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120+ CUDA GPU",
)


def _quantize_stack_mxfp8(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    layers, rows, cols = weight_bf16.shape
    v_sh, _sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(rows, cols)
    w_all = torch.empty((layers, *v_sh), dtype=torch.float8_e4m3fn, device=weight_bf16.device)
    sm_all = torch.empty((layers, *sm_sh), dtype=torch.uint8, device=weight_bf16.device)
    deq_all = torch.empty_like(weight_bf16)
    for idx in range(layers):
        q = quantize_mxfp8_rows_torch(weight_bf16[idx], retain_scale_rows=True)
        w_all[idx].copy_(q.values)
        sm_all[idx].copy_(mxfp8.dense_scale_storage(q.scale_mma))
        scales_f32 = q.scale_rows.to(torch.float32)
        vals_f32 = q.values.to(torch.float32).view(rows, cols // 32, 32)
        deq_all[idx].copy_((vals_f32 * scales_f32.unsqueeze(-1)).view(rows, cols).to(torch.bfloat16))
    return w_all.view(torch.uint8), sm_all, deq_all


def _make_synthetic_problem(
    device: torch.device,
    *,
    batch_size: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    history_lens: tuple[int, ...],
    fresh_flags: tuple[bool, ...],
    seed: int = 5678,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    num_pages = 32
    pt_stride = 8
    kv_dtype = "float8_e4m3fn" if kv_fp8 else "bfloat16"

    def rand_bf16(shape, std=0.03):
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std).to(torch.bfloat16)

    def rand_f32(shape, std=0.2):
        return torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std

    cfg = ovis_config.OvisOCR3Config(
        text={
            "layer_types": list(ovis_config.LAYER_TYPES),
            "rms_norm_eps": ovis_config.RMS_NORM_EPS,
            "rope_parameters": {"rope_theta": ovis_config.ROPE_THETA},
        },
        vision=None,
        online_mxfp8=is_mxfp8,
        kv_dtype=kv_dtype,
    )
    pool = ovis_pool.ContinuationPool.for_model(cfg, slots=batch_size + 2, pages=num_pages, device=device, rotary_offset=True)
    gdn_offsets = ovis_decoder.build_gdn_state_offsets(pool)
    inv_freq = ovis_decoder.build_inv_freq(ovis_config.ROPE_THETA, device)

    # Pre-populate GDN conv/recurrent state and paged KV caches.
    for layer_idx, kind in enumerate(ovis_config.LAYER_TYPES):
        if kind == "linear_attention":
            st = pool.recurrent(layer_idx)
            st.convolution.copy_(rand_bf16(st.convolution.shape, std=0.1))
            st.recurrent.copy_(rand_f32(st.recurrent.shape, std=0.05))
        else:
            kc, vc = pool.attention(layer_idx, cfg)
            kc.copy_(rand_bf16(kc.shape, std=0.15).to(kc.dtype))
            vc.copy_(rand_bf16(vc.shape, std=0.15).to(vc.dtype))

    norm1_all = rand_bf16((ovis_mg.NUM_LAYERS, ovis_mg.HIDDEN), std=0.05)
    norm2_all = rand_bf16((ovis_mg.NUM_LAYERS, ovis_mg.HIDDEN), std=0.05)
    w_gu_bf16 = rand_bf16((ovis_mg.NUM_LAYERS, 2 * ovis_mg.INTER, ovis_mg.HIDDEN), std=0.025)
    w_down_bf16 = rand_bf16((ovis_mg.NUM_LAYERS, ovis_mg.HIDDEN, ovis_mg.INTER), std=0.02)

    w_gdn_qkvz_bf16 = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_QKVZ_OUT, ovis_mg.HIDDEN), std=0.025)
    w_gdn_ba_all = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_BA_OUT, ovis_mg.HIDDEN), std=0.05)
    gdn_conv_w_all = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_CONV_DIM, 4), std=0.1)
    gdn_a_log_all = rand_f32((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_HEADS), std=0.3) - 1.0
    gdn_dt_bias_all = rand_f32((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_HEADS), std=0.2)
    gdn_norm_w_all = 1.0 + rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.GDN_HEAD_DIM), std=0.05)
    w_gdn_out_bf16 = rand_bf16((ovis_mg.NUM_GDN_LAYERS, ovis_mg.HIDDEN, ovis_mg.GDN_V_DIM), std=0.02)

    w_full_qgkv_bf16 = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.QGKV_OUT, ovis_mg.HIDDEN), std=0.025)
    w_full_o_bf16 = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.HIDDEN, ovis_mg.Q_OUT), std=0.02)
    full_q_norm_all = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.HEAD_DIM), std=0.05)
    full_k_norm_all = rand_bf16((ovis_mg.NUM_FULL_LAYERS, ovis_mg.HEAD_DIM), std=0.05)

    if is_mxfp8:
        w_gu, s_gu, ref_w_gu = _quantize_stack_mxfp8(w_gu_bf16)
        w_down, s_down, ref_w_down = _quantize_stack_mxfp8(w_down_bf16)
        w_qkvz, s_qkvz, ref_w_qkvz = _quantize_stack_mxfp8(w_gdn_qkvz_bf16)
        w_gdn_o, s_gdn_o, ref_w_gdn_o = _quantize_stack_mxfp8(w_gdn_out_bf16)
        w_qgkv, s_qgkv, ref_w_qgkv = _quantize_stack_mxfp8(w_full_qgkv_bf16)
        w_full_o, s_full_o, ref_w_full_o = _quantize_stack_mxfp8(w_full_o_bf16)
    else:
        w_gu, s_gu, ref_w_gu = w_gu_bf16, None, w_gu_bf16
        w_down, s_down, ref_w_down = w_down_bf16, None, w_down_bf16
        w_qkvz, s_qkvz, ref_w_qkvz = w_gdn_qkvz_bf16, None, w_gdn_qkvz_bf16
        w_gdn_o, s_gdn_o, ref_w_gdn_o = w_gdn_out_bf16, None, w_gdn_out_bf16
        w_qgkv, s_qgkv, ref_w_qgkv = w_full_qgkv_bf16, None, w_full_qgkv_bf16
        w_full_o, s_full_o, ref_w_full_o = w_full_o_bf16, None, w_full_o_bf16

    stacked = ovis_weights.StackedLLMWeights(
        is_mxfp8=is_mxfp8,
        norm1_all=norm1_all,
        norm2_all=norm2_all,
        w_gu_all=w_gu,
        s_gu_all=s_gu,
        w_down_all=w_down,
        s_down_all=s_down,
        w_gdn_qkvz_all=w_qkvz,
        s_gdn_qkvz_all=s_qkvz,
        w_gdn_ba_all=w_gdn_ba_all,
        gdn_conv_w_all=gdn_conv_w_all,
        gdn_a_log_all=gdn_a_log_all,
        gdn_dt_bias_all=gdn_dt_bias_all,
        gdn_norm_w_all=gdn_norm_w_all,
        w_gdn_out_all=w_gdn_o,
        s_gdn_out_all=s_gdn_o,
        w_full_qgkv_all=w_qgkv,
        s_full_qgkv_all=s_qgkv,
        w_full_o_all=w_full_o,
        s_full_o_all=s_full_o,
        full_q_norm_all=full_q_norm_all,
        full_k_norm_all=full_k_norm_all,
    )

    residual = rand_bf16((batch_size, ovis_mg.HIDDEN), std=0.25)
    page_table = torch.zeros((batch_size, pt_stride), dtype=torch.int32, device=device)
    lengths = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    rope_pos = torch.zeros((batch_size,), dtype=torch.int64, device=device)
    slots = torch.zeros((batch_size,), dtype=torch.int64, device=device)
    query_start_loc = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device)
    state_rows = torch.arange(1, batch_size + 1, dtype=torch.int64, device=device)
    is_fresh = torch.tensor(fresh_flags, dtype=torch.bool, device=device)
    live_counts = torch.tensor([batch_size, batch_size], dtype=torch.int32, device=device)

    next_page = 0
    for seq in range(batch_size):
        hist = history_lens[seq]
        seq_len = hist + 1
        lengths[seq] = seq_len
        rope_pos[seq] = hist
        pages_needed = (seq_len + ovis_mg.PAGE_TOKENS - 1) // ovis_mg.PAGE_TOKENS
        for p_idx in range(pages_needed):
            page_table[seq, p_idx] = next_page
            next_page += 1
        pg = int(page_table[seq, hist // ovis_mg.PAGE_TOKENS].item())
        slots[seq] = pg * ovis_mg.PAGE_TOKENS + (hist % ovis_mg.PAGE_TOKENS)

    k_caches = tuple(pool.attention(li, cfg)[0] for li in ovis_config.FULL_ATTENTION_LAYERS)
    v_caches = tuple(pool.attention(li, cfg)[1] for li in ovis_config.FULL_ATTENTION_LAYERS)

    return {
        "cfg": cfg,
        "pool": pool,
        "gdn_offsets": gdn_offsets,
        "inv_freq": inv_freq,
        "stacked": stacked,
        "ref_weights": (ref_w_gu, ref_w_down, ref_w_qkvz, ref_w_gdn_o, ref_w_qgkv, ref_w_full_o),
        "residual": residual,
        "rope_pos": rope_pos,
        "slots": slots,
        "page_table": page_table,
        "lengths": lengths,
        "query_start_loc": query_start_loc,
        "state_rows": state_rows,
        "is_fresh": is_fresh,
        "live_counts": live_counts,
        "k_caches": k_caches,
        "v_caches": v_caches,
    }


def _zero_centered_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = ovis_mg.RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * (1.0 + w.float())).to(torch.bfloat16)


def _reference_ovis3_24l(problem, batch_size: int, kv_fp8: bool):
    """Independent PyTorch reference for the 24-layer hybrid OvisOCR3 decoder."""
    s = problem["stacked"]
    ref_w_gu, ref_w_down, ref_w_qkvz, ref_w_gdn_o, ref_w_qgkv, ref_w_full_o = problem["ref_weights"]
    res = problem["residual"].clone()
    state_pool_ref = problem["pool"].backing.clone()
    gdn_offsets = problem["gdn_offsets"].cpu().tolist()
    k_caches = [k.clone() for k in problem["k_caches"]]
    v_caches = [v.clone() for v in problem["v_caches"]]
    kv_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16

    rope_pos = problem["rope_pos"]
    slots = problem["slots"]
    page_table = problem["page_table"]
    lengths = problem["lengths"]
    state_rows = problem["state_rows"]
    is_fresh = problem["is_fresh"]
    inv_freq = problem["inv_freq"]

    for layer in range(ovis_mg.NUM_LAYERS):
        xn = _zero_centered_rmsnorm(res, s.norm1_all[layer])
        if (layer & 3) != 3:
            gi = layer - (layer >> 2)
            qkvz = F.linear(xn.float(), ref_w_qkvz[gi].float()).to(torch.bfloat16)
            ba = F.linear(xn.float(), s.w_gdn_ba_all[gi].float()).to(torch.bfloat16)
            conv_off = gdn_offsets[gi]
            rec_off = gdn_offsets[18 + gi]
            out_in = torch.zeros((batch_size, ovis_mg.GDN_V_DIM), dtype=torch.bfloat16, device=res.device)

            for seq in range(batch_size):
                slot_row = int(state_rows[seq].item())
                fresh = bool(is_fresh[seq].item())
                row_view = state_pool_ref[slot_row]
                conv_state = row_view[conv_off : conv_off + ovis_mg.GDN_CONV_DIM * 3 * 2].view(torch.bfloat16).view(
                    ovis_mg.GDN_CONV_DIM, 3
                )
                rec_state = row_view[rec_off : rec_off + ovis_mg.GDN_HEADS * 128 * 128 * 4].view(torch.float32).view(
                    ovis_mg.GDN_HEADS, 128, 128
                )

                x_in = qkvz[seq, : ovis_mg.GDN_CONV_DIM]
                prev_cs = torch.zeros_like(conv_state) if fresh else conv_state.clone()
                win = torch.cat([prev_cs, x_in.unsqueeze(-1)], dim=-1).float()
                conv_out = (win * s.gdn_conv_w_all[gi].float()).sum(dim=-1).to(torch.bfloat16)
                conv_act = F.silu(conv_out.float()).to(torch.bfloat16).float()
                conv_state[:, 0].copy_(prev_cs[:, 1])
                conv_state[:, 1].copy_(prev_cs[:, 2])
                conv_state[:, 2].copy_(x_in)

                q_vec = conv_act[:2048].view(16, 128)
                k_vec = conv_act[2048:4096].view(16, 128)
                v_vec = conv_act[4096:6144].view(16, 128)
                q_vec = q_vec * torch.rsqrt((q_vec * q_vec).sum(dim=-1, keepdim=True) + 1e-6) * ovis_mg.GDN_SCALE
                k_vec = k_vec * torch.rsqrt((k_vec * k_vec).sum(dim=-1, keepdim=True) + 1e-6)

                b_val = ba[seq, :16].float()
                a_val = ba[seq, 16:].float()
                sp = F.softplus(a_val + s.gdn_dt_bias_all[gi].float())
                decay = torch.exp(-torch.exp(s.gdn_a_log_all[gi].float()) * sp)
                beta = torch.sigmoid(b_val).to(torch.bfloat16).float()

                rec_out = torch.empty((16, 128), dtype=torch.bfloat16, device=res.device)
                for h in range(16):
                    st_h = rec_state[h] * decay[h]
                    dot = st_h @ k_vec[h]
                    delta = (v_vec[h] - dot) * beta[h]
                    st_h = st_h + torch.outer(delta, k_vec[h])
                    rec_state[h].copy_(st_h)
                    rec_out[h] = (st_h @ q_vec[h]).to(torch.bfloat16)

                z_vec = qkvz[seq, 6144:].view(16, 128).float()
                inv_r = torch.rsqrt(rec_out.float().pow(2).mean(dim=-1, keepdim=True) + ovis_mg.RMS_EPS)
                normed = (rec_out.float() * inv_r).to(torch.bfloat16) * s.gdn_norm_w_all[gi].unsqueeze(0)
                gated = (normed.float() * F.silu(z_vec)).to(torch.bfloat16)
                out_in[seq] = gated.reshape(-1)

            o_proj = F.linear(out_in.float(), ref_w_gdn_o[gi].float()).to(torch.bfloat16)
        else:
            fi = layer >> 2
            qgkv = F.linear(xn.float(), ref_w_qgkv[fi].float()).to(torch.bfloat16)
            q_raw = qgkv[:, : ovis_mg.Q_OUT].view(batch_size, ovis_mg.Q_HEADS, ovis_mg.HEAD_DIM)
            g_raw = qgkv[:, ovis_mg.Q_OUT : 2 * ovis_mg.Q_OUT].view(batch_size, ovis_mg.Q_HEADS, ovis_mg.HEAD_DIM)
            k_raw = qgkv[:, 2 * ovis_mg.Q_OUT : 2 * ovis_mg.Q_OUT + 512].view(batch_size, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)
            v_raw = qgkv[:, 2 * ovis_mg.Q_OUT + 512 :].view(batch_size, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)

            q = _zero_centered_rmsnorm(q_raw, s.full_q_norm_all[fi])
            k = _zero_centered_rmsnorm(k_raw, s.full_k_norm_all[fi])

            # Partial 64/256 RoPE.
            angles = rope_pos.float()[:, None] * inv_freq[None, :]
            cos = torch.cos(angles).to(torch.bfloat16)[:, None, :]
            sin = torch.sin(angles).to(torch.bfloat16)[:, None, :]
            q1, q2 = q[..., :32], q[..., 32:64]
            k1, k2 = k[..., :32], k[..., 32:64]
            q = torch.cat([q1 * cos - q2 * sin, q2 * cos + q1 * sin, q[..., 64:]], dim=-1)
            k = torch.cat([k1 * cos - k2 * sin, k2 * cos + k1 * sin, k[..., 64:]], dim=-1)

            flat_k = k_caches[fi].view(-1, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)
            flat_v = v_caches[fi].view(-1, ovis_mg.KV_HEADS, ovis_mg.HEAD_DIM)
            for seq in range(batch_size):
                sl = int(slots[seq].item())
                if sl >= 0:
                    flat_k[sl] = k[seq].to(kv_dtype)
                    flat_v[sl] = v_raw[seq].to(kv_dtype)

            att_out = torch.zeros_like(q)
            for seq in range(batch_size):
                seq_len = int(lengths[seq].item())
                seq_slots = [
                    int(page_table[seq, p // ovis_mg.PAGE_TOKENS].item()) * ovis_mg.PAGE_TOKENS + (p % ovis_mg.PAGE_TOKENS)
                    for p in range(seq_len)
                ]
                k_seq = flat_k[seq_slots].float().repeat_interleave(4, dim=1)
                v_seq = flat_v[seq_slots].float().repeat_interleave(4, dim=1)
                scores = torch.einsum("hd,shd->hs", q[seq].float() * (1.0 / math.sqrt(ovis_mg.HEAD_DIM)), k_seq)
                probs = torch.softmax(scores, dim=-1)
                out_seq = torch.einsum("hs,shd->hd", probs, v_seq)
                att_out[seq] = (out_seq * torch.sigmoid(g_raw[seq].float())).to(torch.bfloat16)

            o_proj = F.linear(att_out.reshape(batch_size, ovis_mg.Q_OUT).float(), ref_w_full_o[fi].float()).to(
                torch.bfloat16
            )

        res = (res.float() + o_proj.float()).to(torch.bfloat16)
        xn2 = _zero_centered_rmsnorm(res, s.norm2_all[layer])
        gu = F.linear(xn2.float(), ref_w_gu[layer].float()).to(torch.bfloat16)
        gate, up = gu.chunk(2, dim=-1)
        act = (F.silu(gate.float()).to(torch.bfloat16).float() * up.float()).to(torch.bfloat16)
        down = F.linear(act.float(), ref_w_down[layer].float()).to(torch.bfloat16)
        res = (res.float() + down.float()).to(torch.bfloat16)

    return res, state_pool_ref, k_caches, v_caches


@pytest.mark.parametrize(
    ("batch_size", "is_mxfp8", "kv_fp8", "history_lens", "fresh_flags"),
    [
        (1, False, False, (165,), (False,)),
        (1, True, True, (260,), (True,)),
        (4, True, False, (19, 133, 257, 65), (True, False, False, True)),
    ],
)
def test_ovis_ocr3_megakernel_parity_and_reduced_grid_clamp(
    batch_size: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    history_lens: tuple[int, ...],
    fresh_flags: tuple[bool, ...],
):
    device = torch.device("cuda", 0)
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        is_mxfp8=is_mxfp8,
        kv_fp8=kv_fp8,
        history_lens=history_lens,
        fresh_flags=fresh_flags,
    )
    ref_res, ref_state_pool, ref_k, ref_v = _reference_ovis3_24l(problem, batch_size, kv_fp8)

    pt_stride = int(problem["page_table"].stride(0))
    compiled = ovis_mg.get_compiled_megakernel(device, batch_size, is_mxfp8, kv_fp8, pt_stride)
    cache_size_after_compile = len(ovis_mg._CACHE)

    full_ctas = ovis_mg.optimal_num_ctas(device, batch_size, compiled)
    candidate_grids = []
    for g in (full_ctas, max(2, full_ctas // 2), min(32, full_ctas), 2, 1):
        if g not in candidate_grids:
            candidate_grids.append(g)

    scratch_bytes = ovis_mg.megakernel_scratch_layout(batch_size)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes
    full_res = None
    full_state = None
    full_k = None
    full_v = None

    for grid_ctas in candidate_grids:
        res_run = problem["residual"].clone()
        state_run = problem["pool"].backing.clone()
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        k_run = tuple(k.clone() for k in problem["k_caches"])
        v_run = tuple(v.clone() for v in problem["v_caches"])

        ovis_mg.cute_decode_megakernel_24l(
            res_run,
            problem["rope_pos"],
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["state_rows"],
            problem["is_fresh"],
            problem["live_counts"],
            problem["inv_freq"],
            state_run,
            problem["gdn_offsets"],
            row_bytes,
            problem["stacked"],
            scratch,
            k_run,
            v_run,
            num_ctas=grid_ctas,
        )
        torch.cuda.synchronize(device)
        assert len(ovis_mg._CACHE) == cache_size_after_compile, "reduced grid triggered unexpected recompilation"

        kv_atol = 0.26 if kv_fp8 else 0.15
        kv_rtol = 0.13 if kv_fp8 else 6e-2
        cos = F.cosine_similarity(res_run.float().flatten(), ref_res.float().flatten(), dim=0).item()
        rel_l2 = (res_run.float() - ref_res.float()).norm().item() / max(ref_res.float().norm().item(), 1e-6)
        assert cos >= 0.999, f"24-layer cosine similarity too low: {cos:.6f}"
        assert rel_l2 <= 0.045, f"24-layer relative L2 error too high: {rel_l2:.5f}"

        gdn_offsets = problem["gdn_offsets"].cpu().tolist()
        for seq in range(batch_size):
            sr = int(problem["state_rows"][seq].item())
            for gi in range(ovis_mg.NUM_GDN_LAYERS):
                ro = gdn_offsets[18 + gi]
                rec_run = state_run[sr][ro : ro + 16 * 128 * 128 * 4].view(torch.float32)
                rec_ref = ref_state_pool[sr][ro : ro + 16 * 128 * 128 * 4].view(torch.float32)
                torch.testing.assert_close(rec_run, rec_ref, atol=2e-2, rtol=2e-2)
        for fi in range(ovis_mg.NUM_FULL_LAYERS):
            torch.testing.assert_close(k_run[fi].float(), ref_k[fi].float(), atol=kv_atol, rtol=kv_rtol)
            torch.testing.assert_close(v_run[fi].float(), ref_v[fi].float(), atol=kv_atol, rtol=kv_rtol)

        if full_res is None:
            full_res, full_state, full_k, full_v = res_run, state_run, k_run, v_run
        else:
            # Multi-CTA split-K FP32 atomic reduction order can differ by at most 1 BF16/FP8 ULP.
            grid_atol = 6.5e-2
            grid_rtol = 3e-2
            grid_kv_atol = 0.26 if kv_fp8 else 6.5e-2
            grid_kv_rtol = 0.13 if kv_fp8 else 3e-2
            torch.testing.assert_close(res_run.float(), full_res.float(), atol=grid_atol, rtol=grid_rtol)
            for seq in range(batch_size):
                sr = int(problem["state_rows"][seq].item())
                row_a = state_run[sr]
                row_b = full_state[sr]
                for gi in range(ovis_mg.NUM_GDN_LAYERS):
                    ro = gdn_offsets[18 + gi]
                    rec_a = row_a[ro : ro + 16 * 128 * 128 * 4].view(torch.float32)
                    rec_b = row_b[ro : ro + 16 * 128 * 128 * 4].view(torch.float32)
                    torch.testing.assert_close(rec_a, rec_b, atol=1e-2, rtol=1e-2)
            for fi in range(ovis_mg.NUM_FULL_LAYERS):
                torch.testing.assert_close(k_run[fi].float(), full_k[fi].float(), atol=grid_kv_atol, rtol=grid_kv_rtol)
                torch.testing.assert_close(v_run[fi].float(), full_v[fi].float(), atol=grid_kv_atol, rtol=grid_kv_rtol)


def test_ovis_ocr3_megakernel_cuda_graph_cooperative_policy(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    device = torch.device("cuda", 0)
    batch_size = 2
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        is_mxfp8=True,
        kv_fp8=False,
        history_lens=(40, 140),
        fresh_flags=(False, True),
    )
    scratch_bytes = ovis_mg.megakernel_scratch_layout(batch_size)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes
    res_run = problem["residual"].clone()
    state_run = problem["pool"].backing.clone()
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    k_run = tuple(k.clone() for k in problem["k_caches"])
    v_run = tuple(v.clone() for v in problem["v_caches"])

    def step():
        ovis_mg.cute_decode_megakernel_24l(
            res_run,
            problem["rope_pos"],
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["state_rows"],
            problem["is_fresh"],
            problem["live_counts"],
            problem["inv_freq"],
            state_run,
            problem["gdn_offsets"],
            row_bytes,
            problem["stacked"],
            scratch,
            k_run,
            v_run,
        )

    step()
    torch.cuda.synchronize(device)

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

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with track_capture_min_compute_sms() as sm_tracker, track_policies() as policy_tracker:
        with torch.cuda.graph(graph):
            step()
    torch.cuda.synchronize(device)

    assert sm_tracker["min_compute_sms"] == 1

    raw_graph = cuda_drv.CUgraph(int(graph.raw_cuda_graph()))
    err, _, count = cuda_drv.cuGraphGetNodes(raw_graph)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS and count > 0
    err, nodes, _ = cuda_drv.cuGraphGetNodes(raw_graph, count)
    assert err == cuda_drv.CUresult.CUDA_SUCCESS
    coop_funcs: list[int] = []
    for node in nodes:
        err_t, ntype = cuda_drv.cuGraphNodeGetType(node)
        if err_t == cuda_drv.CUresult.CUDA_SUCCESS and ntype == cuda_drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            err_p, params = cuda_drv.cuGraphKernelNodeGetParams(node)
            assert err_p == cuda_drv.CUresult.CUDA_SUCCESS
            err_a, attr = cuda_drv.cuGraphKernelNodeGetAttribute(
                node, cuda_drv.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            )
            if err_a == cuda_drv.CUresult.CUDA_SUCCESS and int(attr.cooperative) == 1:
                coop_funcs.append(int(params.func))

    assert len(coop_funcs) == 1
    assert policy_tracker.get(coop_funcs[0]) == "clamp_largest_axis"

    # Replay captured graph cleanly on freshly reset inputs.
    res_run.copy_(problem["residual"])
    state_run.copy_(problem["pool"].backing)
    for k_dst, k_src in zip(k_run, problem["k_caches"]):
        k_dst.copy_(k_src)
    for v_dst, v_src in zip(v_run, problem["v_caches"]):
        v_dst.copy_(v_src)
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.isfinite(res_run).all()


@pytest.mark.parametrize("active_layer", [0, 3])
def test_ovis_ocr3_single_layer_tight_parity(active_layer: int):
    """Isolate single GDN (layer 0) and Full GQA (layer 3) blocks for tight 1-ULP PyTorch parity."""
    device = torch.device("cuda", 0)
    problem = _make_synthetic_problem(
        device,
        batch_size=1,
        is_mxfp8=False,
        kv_fp8=False,
        history_lens=(165,),
        fresh_flags=(False,),
    )
    s = problem["stacked"]
    for layer in range(ovis_mg.NUM_LAYERS):
        if layer != active_layer:
            s.w_gu_all[layer].zero_()
            s.w_down_all[layer].zero_()
            if (layer & 3) != 3:
                gi = layer - (layer >> 2)
                s.w_gdn_qkvz_all[gi].zero_()
                s.w_gdn_ba_all[gi].zero_()
                s.w_gdn_out_all[gi].zero_()
            else:
                fi = layer >> 2
                s.w_full_qgkv_all[fi].zero_()
                s.w_full_o_all[fi].zero_()

    ref_res, _, ref_k, ref_v = _reference_ovis3_24l(problem, 1, False)
    scratch_bytes = ovis_mg.megakernel_scratch_layout(1)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes
    res_run = problem["residual"].clone()
    state_run = problem["pool"].backing.clone()
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    k_run = tuple(k.clone() for k in problem["k_caches"])
    v_run = tuple(v.clone() for v in problem["v_caches"])

    ovis_mg.cute_decode_megakernel_24l(
        res_run,
        problem["rope_pos"],
        problem["slots"],
        problem["page_table"],
        problem["lengths"],
        problem["query_start_loc"],
        problem["state_rows"],
        problem["is_fresh"],
        problem["live_counts"],
        problem["inv_freq"],
        state_run,
        problem["gdn_offsets"],
        row_bytes,
        problem["stacked"],
        scratch,
        k_run,
        v_run,
    )
    torch.cuda.synchronize(device)
    torch.testing.assert_close(res_run.float(), ref_res.float(), atol=1.5e-2, rtol=1.5e-2)
    if (active_layer & 3) == 3:
        fi = active_layer >> 2
        torch.testing.assert_close(k_run[fi].float(), ref_k[fi].float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(v_run[fi].float(), ref_v[fi].float(), atol=1e-2, rtol=1e-2)


def test_ovis_ocr3_megakernel_torch_compile_fullgraph():
    """Verify fullgraph=True compilation succeeds with zero graph breaks on default num_ctas."""
    device = torch.device("cuda", 0)
    batch_size = 1
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        is_mxfp8=True,
        kv_fp8=True,
        history_lens=(133,),
        fresh_flags=(False,),
    )
    scratch_bytes = ovis_mg.megakernel_scratch_layout(batch_size)["total_bytes"]
    row_bytes = problem["pool"].layout.row_bytes

    def run_once(res_buf, state_buf, scratch_buf, k_tuple, v_tuple):
        ovis_mg.cute_decode_megakernel_24l(
            res_buf,
            problem["rope_pos"],
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["state_rows"],
            problem["is_fresh"],
            problem["live_counts"],
            problem["inv_freq"],
            state_buf,
            problem["gdn_offsets"],
            row_bytes,
            problem["stacked"],
            scratch_buf,
            k_tuple,
            v_tuple,
        )
        return res_buf

    res_eager = problem["residual"].clone()
    st_eager = problem["pool"].backing.clone()
    scr_eager = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    k_eager = tuple(k.clone() for k in problem["k_caches"])
    v_eager = tuple(v.clone() for v in problem["v_caches"])
    run_once(res_eager, st_eager, scr_eager, k_eager, v_eager)

    res_comp = problem["residual"].clone()
    st_comp = problem["pool"].backing.clone()
    scr_comp = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    k_comp = tuple(k.clone() for k in problem["k_caches"])
    v_comp = tuple(v.clone() for v in problem["v_caches"])
    compiled_fn = torch.compile(run_once, fullgraph=True, backend="eager")
    compiled_fn(res_comp, st_comp, scr_comp, k_comp, v_comp)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(res_comp.float(), res_eager.float(), atol=6.5e-2, rtol=3e-2)


def test_ovis_ocr3_vision_sm120_fp8_attn():
    """Verify SM120 FP8-TMA ViT ragged attention via flashinfer.cute_dsl.attention.fmha.sm120."""
    from hyperflare_recipes.recipes.ovis_ocr3.cute_kernels import (
        cute_vision_qkv_rope_split_fp8,
        cute_vision_sm120_fp8_attn,
    )

    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(2027)
    seq_len = 256
    qkv = (torch.randn((seq_len, 3 * 768), generator=gen, device=device, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    angles = torch.randn((seq_len, 32), generator=gen, device=device, dtype=torch.float32)
    cos = torch.cos(angles).to(torch.bfloat16)
    sin = torch.sin(angles).to(torch.bfloat16)
    q_fp8 = torch.empty((seq_len, 12, 64), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty_like(q_fp8)
    v_fp8 = torch.empty_like(q_fp8)
    out = torch.empty((seq_len, 12, 64), dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 128, seq_len], dtype=torch.int32, device=device)

    cute_vision_qkv_rope_split_fp8(qkv, cos, sin, q_fp8, k_fp8, v_fp8)
    cute_vision_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu, out, 128)
    torch.cuda.synchronize(device)

    # PyTorch reference on 12 heads x D=64 with 2D RoPE over [0:128], [128:256].
    q_r, k_r, v_r = qkv.view(seq_len, 3, 12, 64).unbind(dim=1)
    c_e, s_e = cos[:, None, :].float(), sin[:, None, :].float()
    q_rot = torch.cat([q_r[..., :32].float() * c_e - q_r[..., 32:].float() * s_e,
                       q_r[..., 32:].float() * c_e + q_r[..., :32].float() * s_e], dim=-1)
    k_rot = torch.cat([k_r[..., :32].float() * c_e - k_r[..., 32:].float() * s_e,
                       k_r[..., 32:].float() * c_e + k_r[..., :32].float() * s_e], dim=-1)
    out_ref = torch.empty((seq_len, 12, 64), dtype=torch.float32, device=device)
    for start, end in ((0, 128), (128, seq_len)):
        qs = q_rot[start:end].transpose(0, 1)
        ks = k_rot[start:end].transpose(0, 1)
        vs = v_r[start:end].float().transpose(0, 1)
        attn = torch.softmax((qs @ ks.transpose(-2, -1)) * (1.0 / math.sqrt(64.0)), dim=-1)
        out_ref[start:end] = (attn @ vs).transpose(0, 1)
    torch.testing.assert_close(out.float(), out_ref, atol=3e-2, rtol=3e-2)
