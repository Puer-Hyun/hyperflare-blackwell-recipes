# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM120 CUDA parity and reduced-grid cooperative clamping tests for Nemotron-3.5-Parse."""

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
from hyperflare_recipes.recipes.nemotron_parse import cute_decode_megakernel as np_mg

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1"
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability(0)[0] < 12,
    reason="requires FLARE_RUN_CUDA_TESTS=1 on SM120+ CUDA GPU",
)


def _quantize_stack_mxfp8(weight_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [L, M, K] BF16 weights to stacked MXFP8 (uint8 values, swizzled scale_mma, dequantized BF16 ref)."""
    layers, rows, cols = weight_bf16.shape
    v_sh, _sr_sh, sm_sh = mxfp8.dense_rows_storage_shapes(rows, cols)
    w_all = torch.empty((layers, *v_sh), dtype=torch.float8_e4m3fn, device=weight_bf16.device)
    sm_all = torch.empty((layers, *sm_sh), dtype=torch.uint8, device=weight_bf16.device)
    deq_all = torch.empty_like(weight_bf16)
    for idx in range(layers):
        q = quantize_mxfp8_rows_torch(weight_bf16[idx], retain_scale_rows=True)
        w_all[idx].copy_(q.values)
        sm_all[idx].copy_(mxfp8.dense_scale_storage(q.scale_mma))
        # Exact MXFP8 dequantization (UE8M0 group-32 scales) for PyTorch reference parity.
        scales_f32 = q.scale_rows.to(torch.float32)
        vals_f32 = q.values.to(torch.float32).view(rows, cols // 32, 32)
        deq_all[idx].copy_((vals_f32 * scales_f32.unsqueeze(-1)).view(rows, cols).to(torch.bfloat16))
    return w_all.view(torch.uint8), sm_all, deq_all


def _make_synthetic_problem(
    device: torch.device,
    *,
    batch_size: int,
    width: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    history_lens: tuple[int, ...],
    seed: int = 1234,
):
    gen = torch.Generator(device=device).manual_seed(seed)
    total_tokens = batch_size * width
    num_pages = 32
    pt_stride = 8
    kv_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16

    def rand_bf16(shape, std=0.04):
        return (torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * std).to(torch.bfloat16)

    embed_w = rand_bf16((256, np_mg.HIDDEN), std=0.05)
    ln_emb_w = 1.0 + rand_bf16((np_mg.HIDDEN,), std=0.05)
    ln_emb_b = rand_bf16((np_mg.HIDDEN,), std=0.02)
    final_ln_w = 1.0 + rand_bf16((np_mg.HIDDEN,), std=0.05)
    final_ln_b = rand_bf16((np_mg.HIDDEN,), std=0.02)
    ln1_w_all = 1.0 + rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN), std=0.05)
    ln1_b_all = rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN), std=0.02)
    ln2_w_all = 1.0 + rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN), std=0.05)
    ln2_b_all = rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN), std=0.02)

    w_qkv_bf16 = rand_bf16((np_mg.NUM_LAYERS, np_mg.QKV_OUT, np_mg.HIDDEN), std=0.03)
    w_o_bf16 = rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN, np_mg.Q_DIM), std=0.03)
    w_fc1_bf16 = rand_bf16((np_mg.NUM_LAYERS, np_mg.INTER, np_mg.HIDDEN), std=0.03)
    w_fc2_bf16 = rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN, np_mg.INTER), std=0.02)

    b_qkv_all = rand_bf16((np_mg.NUM_LAYERS, np_mg.QKV_OUT), std=0.02)
    b_o_all = rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN), std=0.02)
    b_fc1_all = rand_bf16((np_mg.NUM_LAYERS, np_mg.INTER), std=0.02)
    b_fc2_all = rand_bf16((np_mg.NUM_LAYERS, np_mg.HIDDEN), std=0.02)

    if is_mxfp8:
        w_qkv, s_qkv, ref_w_qkv = _quantize_stack_mxfp8(w_qkv_bf16)
        w_o, s_o, ref_w_o = _quantize_stack_mxfp8(w_o_bf16)
        w_fc1, s_fc1, ref_w_fc1 = _quantize_stack_mxfp8(w_fc1_bf16)
        w_fc2, s_fc2, ref_w_fc2 = _quantize_stack_mxfp8(w_fc2_bf16)
    else:
        w_qkv, s_qkv, ref_w_qkv = w_qkv_bf16, None, w_qkv_bf16
        w_o, s_o, ref_w_o = w_o_bf16, None, w_o_bf16
        w_fc1, s_fc1, ref_w_fc1 = w_fc1_bf16, None, w_fc1_bf16
        w_fc2, s_fc2, ref_w_fc2 = w_fc2_bf16, None, w_fc2_bf16

    stacked = np_mg.StackedNemotron10LWeights(
        is_mxfp8=is_mxfp8,
        ln_emb_w=ln_emb_w,
        ln_emb_b=ln_emb_b,
        final_ln_w=final_ln_w,
        final_ln_b=final_ln_b,
        ln1_w_all=ln1_w_all,
        ln1_b_all=ln1_b_all,
        ln2_w_all=ln2_w_all,
        ln2_b_all=ln2_b_all,
        w_qkv_all=w_qkv,
        s_qkv_all=s_qkv,
        b_qkv_all=b_qkv_all,
        w_o_all=w_o,
        s_o_all=s_o,
        b_o_all=b_o_all,
        w_fc1_all=w_fc1,
        s_fc1_all=s_fc1,
        b_fc1_all=b_fc1_all,
        w_fc2_all=w_fc2,
        s_fc2_all=s_fc2,
        b_fc2_all=b_fc2_all,
    )
    ref_weights = (ref_w_qkv, ref_w_o, ref_w_fc1, ref_w_fc2)

    k_caches = tuple(
        rand_bf16((num_pages, np_mg.PAGE_TOKENS, np_mg.KV_HEADS, np_mg.HEAD_DIM), std=0.2).to(kv_dtype)
        for _ in range(np_mg.NUM_LAYERS)
    )
    v_caches = tuple(
        rand_bf16((num_pages, np_mg.PAGE_TOKENS, np_mg.KV_HEADS, np_mg.HEAD_DIM), std=0.2).to(kv_dtype)
        for _ in range(np_mg.NUM_LAYERS)
    )

    # Build packed metadata with disjoint pages per sequence.
    token_ids = torch.randint(0, 256, (total_tokens,), generator=gen, device=device, dtype=torch.int64)
    sample_indices = torch.arange(total_tokens - 1, -1, -1, device=device, dtype=torch.int64)
    page_table = torch.zeros((batch_size, pt_stride), dtype=torch.int32, device=device)
    lengths = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    query_start_loc = torch.zeros((batch_size + 1,), dtype=torch.int32, device=device)
    slots = torch.full((total_tokens,), -1, dtype=torch.int64, device=device)

    next_page = 0
    tok_cursor = 0
    for seq in range(batch_size):
        hist = history_lens[seq]
        seq_len = hist + width
        lengths[seq] = seq_len
        pages_needed = (seq_len + np_mg.PAGE_TOKENS - 1) // np_mg.PAGE_TOKENS
        for p_idx in range(pages_needed):
            page_table[seq, p_idx] = next_page
            next_page += 1
        query_start_loc[seq] = tok_cursor
        for w in range(width):
            pos = hist + w
            pg = int(page_table[seq, pos // np_mg.PAGE_TOKENS].item())
            slots[tok_cursor + w] = pg * np_mg.PAGE_TOKENS + (pos % np_mg.PAGE_TOKENS)
        tok_cursor += width
    query_start_loc[batch_size] = tok_cursor
    live_counts = torch.tensor([total_tokens, batch_size], dtype=torch.int32, device=device)

    return {
        "token_ids": token_ids,
        "sample_indices": sample_indices,
        "slots": slots,
        "page_table": page_table,
        "lengths": lengths,
        "query_start_loc": query_start_loc,
        "live_counts": live_counts,
        "embed_w": embed_w,
        "stacked": stacked,
        "ref_weights": ref_weights,
        "k_caches": k_caches,
        "v_caches": v_caches,
    }


def _reference_nemotron_10l(problem, batch_size: int, width: int, kv_fp8: bool):
    """Independent PyTorch reference for Nemotron-3.5-Parse 10L NoPE GQA decode/verify."""
    s = problem["stacked"]
    ref_w_qkv, ref_w_o, ref_w_fc1, ref_w_fc2 = problem["ref_weights"]
    k_caches = [k.clone() for k in problem["k_caches"]]
    v_caches = [v.clone() for v in problem["v_caches"]]
    kv_dtype = torch.float8_e4m3fn if kv_fp8 else torch.bfloat16

    x = (problem["embed_w"][problem["token_ids"]].float() * np_mg.EMBED_SCALE).to(torch.bfloat16)
    res = F.layer_norm(x.float(), (np_mg.HIDDEN,), s.ln_emb_w.float(), s.ln_emb_b.float(), np_mg.LN_EPS).to(
        torch.bfloat16
    )

    page_table = problem["page_table"]
    lengths = problem["lengths"]
    qsl = problem["query_start_loc"]
    slots = problem["slots"]

    for li in range(np_mg.NUM_LAYERS):
        xn = F.layer_norm(res.float(), (np_mg.HIDDEN,), s.ln1_w_all[li].float(), s.ln1_b_all[li].float(), np_mg.LN_EPS).to(
            torch.bfloat16
        )
        qkv = F.linear(xn.float(), ref_w_qkv[li].float(), s.b_qkv_all[li].float()).to(torch.bfloat16)
        q = qkv[:, : np_mg.Q_DIM].view(-1, np_mg.Q_HEADS, np_mg.HEAD_DIM)
        k = qkv[:, np_mg.Q_DIM : np_mg.Q_DIM + np_mg.KV_DIM].view(-1, np_mg.KV_HEADS, np_mg.HEAD_DIM)
        v = qkv[:, np_mg.Q_DIM + np_mg.KV_DIM :].view(-1, np_mg.KV_HEADS, np_mg.HEAD_DIM)

        flat_k = k_caches[li].view(-1, np_mg.KV_HEADS, np_mg.HEAD_DIM)
        flat_v = v_caches[li].view(-1, np_mg.KV_HEADS, np_mg.HEAD_DIM)
        for tok in range(q.shape[0]):
            sl = int(slots[tok].item())
            if sl >= 0:
                flat_k[sl] = k[tok].to(kv_dtype)
                flat_v[sl] = v[tok].to(kv_dtype)

        attn_out = torch.zeros_like(q)
        for seq in range(batch_size):
            t0 = int(qsl[seq].item())
            t1 = int(qsl[seq + 1].item())
            q_len = t1 - t0
            seq_len = int(lengths[seq].item())
            if q_len <= 0 or seq_len <= 0:
                continue
            seq_slots = [
                int(page_table[seq, p // np_mg.PAGE_TOKENS].item()) * np_mg.PAGE_TOKENS + (p % np_mg.PAGE_TOKENS)
                for p in range(seq_len)
            ]
            k_seq = flat_k[seq_slots].float()  # [seq_len, 8, 64]
            v_seq = flat_v[seq_slots].float()  # [seq_len, 8, 64]
            k_rep = k_seq.repeat_interleave(2, dim=1)  # [seq_len, 16, 64]
            v_rep = v_seq.repeat_interleave(2, dim=1)
            for w in range(q_len):
                tok = t0 + w
                tok_kv_len = seq_len - q_len + w + 1
                q_tok = q[tok].float() * (1.0 / math.sqrt(np_mg.HEAD_DIM))
                scores = torch.einsum("hd,shd->hs", q_tok, k_rep[:tok_kv_len])
                probs = torch.softmax(scores, dim=-1)
                out_tok = torch.einsum("hs,shd->hd", probs, v_rep[:tok_kv_len])
                attn_out[tok] = out_tok.to(torch.bfloat16)

        o = F.linear(attn_out.reshape(-1, np_mg.Q_DIM).float(), ref_w_o[li].float(), s.b_o_all[li].float()).to(
            torch.bfloat16
        )
        res = (res.float() + o.float()).to(torch.bfloat16)

        xn2 = F.layer_norm(res.float(), (np_mg.HIDDEN,), s.ln2_w_all[li].float(), s.ln2_b_all[li].float(), np_mg.LN_EPS).to(
            torch.bfloat16
        )
        fc1 = F.linear(xn2.float(), ref_w_fc1[li].float(), s.b_fc1_all[li].float()).to(torch.bfloat16)
        act = F.gelu(fc1.float(), approximate="none").to(torch.bfloat16)
        fc2 = F.linear(act.float(), ref_w_fc2[li].float(), s.b_fc2_all[li].float()).to(torch.bfloat16)
        res = (res.float() + fc2.float()).to(torch.bfloat16)

    normed = F.layer_norm(res.float(), (np_mg.HIDDEN,), s.final_ln_w.float(), s.final_ln_b.float(), np_mg.LN_EPS).to(
        torch.bfloat16
    )
    out = normed.index_select(0, problem["sample_indices"])
    return out, k_caches, v_caches


@pytest.mark.parametrize(
    ("batch_size", "width", "is_mxfp8", "kv_fp8", "history_lens"),
    [
        (1, 1, False, False, (165,)),
        (1, 2, True, True, (260,)),
        (4, 2, True, False, (19, 133, 257, 65)),
    ],
)
def test_nemotron_parse_megakernel_parity_and_reduced_grid_clamp(
    batch_size: int,
    width: int,
    is_mxfp8: bool,
    kv_fp8: bool,
    history_lens: tuple[int, ...],
):
    device = torch.device("cuda", 0)
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        width=width,
        is_mxfp8=is_mxfp8,
        kv_fp8=kv_fp8,
        history_lens=history_lens,
    )
    ref_out, ref_k, ref_v = _reference_nemotron_10l(problem, batch_size, width, kv_fp8)

    pt_stride = int(problem["page_table"].stride(0))
    compiled = np_mg.get_compiled_megakernel(device, batch_size, width, is_mxfp8, kv_fp8, pt_stride)
    cache_size_after_compile = len(np_mg._CACHE)

    full_ctas = np_mg.optimal_num_ctas(device, compiled)
    candidate_grids = []
    for g in (full_ctas, max(2, full_ctas // 2), min(32, full_ctas), 2, 1):
        if g not in candidate_grids:
            candidate_grids.append(g)

    total_tokens = batch_size * width
    scratch_bytes = np_mg.megakernel_scratch_layout(batch_size, width)["total_bytes"]
    full_out = None
    full_k = None
    full_v = None

    for grid_ctas in candidate_grids:
        out_hidden = torch.empty((total_tokens, np_mg.HIDDEN), dtype=torch.bfloat16, device=device)
        scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
        k_run = tuple(k.clone() for k in problem["k_caches"])
        v_run = tuple(v.clone() for v in problem["v_caches"])

        np_mg.cute_decode_megakernel_10l(
            problem["token_ids"],
            problem["sample_indices"],
            out_hidden,
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["live_counts"],
            problem["embed_w"],
            problem["stacked"],
            scratch,
            k_run,
            v_run,
            batch_size=batch_size,
            width=width,
            num_ctas=grid_ctas,
        )
        torch.cuda.synchronize(device)
        assert len(np_mg._CACHE) == cache_size_after_compile, "reduced grid triggered unexpected recompilation"

        # Parity against independent PyTorch reference (FP8 E4M3 KV has 1/8 relative ULP step).
        kv_atol = 0.26 if kv_fp8 else 5e-2
        kv_rtol = 0.13 if kv_fp8 else 3e-2
        torch.testing.assert_close(out_hidden.float(), ref_out.float(), atol=5e-2, rtol=3e-2)
        for li in range(np_mg.NUM_LAYERS):
            torch.testing.assert_close(k_run[li].float(), ref_k[li].float(), atol=kv_atol, rtol=kv_rtol)
            torch.testing.assert_close(v_run[li].float(), ref_v[li].float(), atol=kv_atol, rtol=kv_rtol)

        # Parity across reduced grids on the exact same compiled specialization
        # (multi-CTA split-K FP32 atomic reduction order can nudge a BF16/FP8 tie-break by 1 ULP).
        if full_out is None:
            full_out, full_k, full_v = out_hidden, k_run, v_run
        else:
            grid_kv_atol = 0.26 if kv_fp8 else 4e-2
            grid_kv_rtol = 0.13 if kv_fp8 else 3e-2
            torch.testing.assert_close(out_hidden.float(), full_out.float(), atol=4e-2, rtol=3e-2)
            for li in range(np_mg.NUM_LAYERS):
                torch.testing.assert_close(k_run[li].float(), full_k[li].float(), atol=grid_kv_atol, rtol=grid_kv_rtol)
                torch.testing.assert_close(v_run[li].float(), full_v[li].float(), atol=grid_kv_atol, rtol=grid_kv_rtol)


def test_nemotron_parse_megakernel_cuda_graph_cooperative_policy(monkeypatch):
    from b12x._lib.utils.device import track_capture_min_compute_sms
    from ignition.runtime_patches import static_triton as _static_triton

    device = torch.device("cuda", 0)
    batch_size, width = 2, 2
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        width=width,
        is_mxfp8=True,
        kv_fp8=False,
        history_lens=(40, 140),
    )
    total_tokens = batch_size * width
    scratch_bytes = np_mg.megakernel_scratch_layout(batch_size, width)["total_bytes"]
    out_hidden = torch.empty((total_tokens, np_mg.HIDDEN), dtype=torch.bfloat16, device=device)
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    k_run = tuple(k.clone() for k in problem["k_caches"])
    v_run = tuple(v.clone() for v in problem["v_caches"])

    def step():
        np_mg.cute_decode_megakernel_10l(
            problem["token_ids"],
            problem["sample_indices"],
            out_hidden,
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["live_counts"],
            problem["embed_w"],
            problem["stacked"],
            scratch,
            k_run,
            v_run,
            batch_size=batch_size,
            width=width,
        )

    # Warm up before graph capture.
    step()
    torch.cuda.synchronize(device)
    expected = out_hidden.clone()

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

    out_hidden.zero_()
    graph.replay()
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_hidden.float(), expected.float(), atol=2e-2, rtol=1e-2)


def test_nemotron_parse_megakernel_torch_compile_fullgraph():
    """Verify fullgraph=True compilation succeeds with zero graph breaks on default and explicit num_ctas."""
    device = torch.device("cuda", 0)
    batch_size, width = 1, 2
    problem = _make_synthetic_problem(
        device,
        batch_size=batch_size,
        width=width,
        is_mxfp8=True,
        kv_fp8=True,
        history_lens=(133,),
    )
    scratch_bytes = np_mg.megakernel_scratch_layout(batch_size, width)["total_bytes"]
    out_eager = torch.empty((batch_size * width, np_mg.HIDDEN), dtype=torch.bfloat16, device=device)
    out_compiled = torch.empty_like(out_eager)
    scratch_eager = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=device)
    scratch_compiled = torch.zeros_like(scratch_eager)
    k_eager = tuple(k.clone() for k in problem["k_caches"])
    v_eager = tuple(v.clone() for v in problem["v_caches"])
    k_comp = tuple(k.clone() for k in problem["k_caches"])
    v_comp = tuple(v.clone() for v in problem["v_caches"])

    def fn(out_buf, scratch_buf, k_tuple, v_tuple):
        np_mg.cute_decode_megakernel_10l(
            problem["token_ids"],
            problem["sample_indices"],
            out_buf,
            problem["slots"],
            problem["page_table"],
            problem["lengths"],
            problem["query_start_loc"],
            problem["live_counts"],
            problem["embed_w"],
            problem["stacked"],
            scratch_buf,
            k_tuple,
            v_tuple,
            batch_size=batch_size,
            width=width,
        )
        return out_buf

    fn(out_eager, scratch_eager, k_eager, v_eager)
    compiled_fn = torch.compile(fn, fullgraph=True, backend="eager")
    compiled_fn(out_compiled, scratch_compiled, k_comp, v_comp)
    torch.cuda.synchronize(device)
    torch.testing.assert_close(out_compiled.float(), out_eager.float(), atol=4e-2, rtol=3e-2)


def test_nemotron_parse_radio_sm120_fp8_attn():
    """Verify SM120 FP8-TMA ViT ragged attention via flashinfer.cute_dsl.attention.fmha.sm120."""
    from hyperflare_recipes.recipes.nemotron_parse.cute_kernels import (
        RADIO_FP8_QK_SCALE,
        RADIO_FP8_V_SCALE,
        cute_radio_qkv_split_fp8_pad128,
        cute_radio_sm120_fp8_attn,
    )

    device = torch.device("cuda", 0)
    gen = torch.Generator(device=device).manual_seed(2026)
    seq_len = 256
    qkv = (torch.randn((seq_len, 3 * 1152), generator=gen, device=device, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    q_fp8 = torch.empty((seq_len, 16, 128), dtype=torch.float8_e4m3fn, device=device)
    k_fp8 = torch.empty_like(q_fp8)
    v_fp8 = torch.empty_like(q_fp8)
    tmp_128 = torch.empty((seq_len, 16, 128), dtype=torch.bfloat16, device=device)
    out_1152 = torch.empty((seq_len, 1152), dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 128, seq_len], dtype=torch.int32, device=device)

    cute_radio_qkv_split_fp8_pad128(qkv, q_fp8, k_fp8, v_fp8)
    cute_radio_sm120_fp8_attn(q_fp8, k_fp8, v_fp8, cu, tmp_128, out_1152, 128)
    torch.cuda.synchronize(device)

    # PyTorch reference on 16 heads x D=72 over the two ragged segments [0:128], [128:256].
    q_ref, k_ref, v_ref = qkv.view(seq_len, 3, 16, 72).unbind(dim=1)
    out_ref = torch.empty((seq_len, 16, 72), dtype=torch.float32, device=device)
    for start, end in ((0, 128), (128, seq_len)):
        qs = q_ref[start:end].float().transpose(0, 1)
        ks = k_ref[start:end].float().transpose(0, 1)
        vs = v_ref[start:end].float().transpose(0, 1)
        attn = torch.softmax((qs @ ks.transpose(-2, -1)) * (1.0 / math.sqrt(72.0)), dim=-1)
        out_ref[start:end] = (attn @ vs).transpose(0, 1)
    assert RADIO_FP8_QK_SCALE > 0 and RADIO_FP8_V_SCALE > 0
    torch.testing.assert_close(out_1152.float(), out_ref.reshape(seq_len, 1152), atol=3e-2, rtol=3e-2)
