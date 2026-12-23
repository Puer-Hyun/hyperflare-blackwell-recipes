# GLM-5.4 (`glm54`)

GLM-5.4 (`GlmLoopForConditionalGeneration`) prepares the language-model stack
across TP4 and TP8 with a 1,048,576-token logical context, 64-record per-rank
pages (256 global tokens per page at TP4 and 512 at TP8 with decode context
parallelism enabled), 4,096-token default prefill chunks, and rectangular
multi-token prediction (MTP) speculation (5 drafts default, max 7, 128-row
token capacity). Sampling defaults follow `RadixArk/GLM-5.4-NVFP4`
(`generation_config.json`): `temperature=1.0`, `top_p=0.95`, `top_k=-1`.
Multimodal vision and video preparation are not implemented in this recipe;
multimodal special tokens are rejected at admission until Helios 3D
`ImageLayoutKind::Glm` position emission lands.

## Architecture summary

- **Looped decoder topology:** 78 physical decoder layers execute as 106
  effective layers: 26 prelude layers (`0..25`), 28 loop layers (`26..53`)
  executed for 2 cycles with per-cycle learned scalar damping gates
  (`loop_region_gate_1_{0,1}`), and 24 coda layers (`54..77`), with
  `hidden_size=6144` and `vocab_size=154880`.
- **Mixture of Experts:** Layers `0..2` use dense SwiGLU MLPs
  (`intermediate_size=12288`). Layers `3..77` and MTP layer `78` use 256 routed
  experts (`moe_intermediate_size=2048`, sigmoid routing, top-8 with
  `routed_scaling_factor=2.5`) plus 1 shared expert.
- **Attention, IndexShare, and cycle-1 sliding window:** All 78 physical layers
  and MTP layer `78` use absorbed multi-head latent attention
  (`num_attention_heads=64`, `q_lora_rank=2048`, `kv_lora_rank=512`,
  `qk_nope_head_dim=192`, `qk_rope_head_dim=64`, `v_head_dim=256`) with
  interleaved rotary embeddings (`mrope_section=[8, 12, 12]`,
  `rope_theta=8e6`). Sparse attention indexing (DSA, `index_n_heads=32`,
  `index_head_dim=128`, `index_topk=2048`, one 132-byte index record per token)
  runs on 21 full-indexer target layers (`0, 1, 2`, then every fourth layer
  starting at `6` through `74`) plus MTP layer `78`; the remaining 57 target
  layers share top-k indices from the preceding full-indexer layer. During loop
  cycle 1, layers `26..53` read and write a separate 128-token sliding-window
  latent bank (`loop_swa_window=128`) rather than the full-context bank used in
  cycle 0.
- **KV and continuation storage:** Each 64-record rank page occupies `3.29 MiB`
  (`3,452,160` bytes: 78 latent planes × `64 × 656` B + 21 index planes ×
  `64 × 132` B) without MTP and `3.34 MiB` (`3,502,592` bytes) with MTP. Fixed
  cycle-1 SWA ring storage keeps `4.52 MiB` (`4,741,376` bytes) per MTP
  continuation row (`4.43 MiB` without MTP) under decode context parallelism;
  disabling context parallelism (`--no-context-parallel`) doubles the
  per-slot SWA ring to two 64-record blocks (`5.64 MiB` with MTP, `5.55 MiB`
  without). Enabling `--paged-swa` moves the 28 cycle-1 SWA banks into `KV_PAGES`,
  adding `1.12 MiB` (`1,175,552` bytes) per page (`4.46 MiB` with MTP,
  `4.41 MiB` without).

## Checkpoint precision and load-time weight diet

| Alias | Repository | Revision | Stored / Draft | Checkpoint precision |
| --- | --- | --- | ---: | --- |
| `glm-5.4-nvfp4` | `RadixArk/GLM-5.4-NVFP4` | `846b0582a7c70ddbfc435c6f4a974833139c2c97` | `434.10 GiB` / `18.54 GiB` | Experts-only NVFP4 W4A4 (`group_size=16`) on target MoE layers `3..77` (`379.69 GiB` raw: `337.50 GiB` weights + `42.19 GiB` E4M3 scales); all non-expert target projections, embeddings, `lm_head`, and MTP layer `78` (`18.00 GiB` routed experts + `551.69 MiB` dense/attention weights) are stored in BF16. Checkpoint `model.visual.*` tensors (`1.22 GiB`) are skipped by text-only loading. |

By default on SM120/SM121, load-time conversion applies four memory reductions
before graph capture:

1. **Lossless compact scale format (CSF) expert scale compression
   (`--compress-expert-scales`, default on):** Encodes NVFP4 E4M3 routed-expert
   block scales losslessly (estimated ~42% scale reduction) backed by one shared
   per-rank scale-expansion scratch buffer (`144 MiB` at TP4, `72 MiB` at TP8).
   SM103 and shared-slab offload paths keep expanded scales automatically.
2. **Online MXFP8 for BF16 linear projections (`--online-mxfp8`, default on):**
   Quantizes eligible BF16 target attention (`qkv_a_proj`, `q_b_proj`,
   `o_proj`), dense MLPs (`0..2`), shared experts, and padded `lm_head` to
   MXFP8 (`33/32` B/element with swizzled UE8M0 scales). Absorbed `kv_b_proj`,
   indexers, routers, norms, loop damping gates, and `embed_tokens` remain in
   checkpoint precision.
3. **MTP layer-78 load-time quantization (defaults:
   `--draft-expert-quantization nvfp4_w4a16`,
   `--draft-projection-quantization nvfp4`,
   `--draft-head-quantization nvfp4`):** Quantizes BF16 MTP routed experts to
   NVFP4 W4A16 with CSF scales (~`13.16 GiB` total reduction vs BF16), quantizes
   eligible MTP dense/attention projections (`eh_proj`, `qkv_a_proj`, `q_b_proj`,
   `o_proj`, shared experts) to NVFP4, and builds an NVFP4 proposal head
   (`+127.64 MiB`/rank at TP4, `+63.94 MiB`/rank at TP8) while target
   verification retains its precision.
4. **Optional host-mapped token embedding (`--host-embedding`, default off):**
   Places replicated BF16 `embed_tokens` in device-visible mapped host memory
   accessed via `HostRowGather`, saving `1.77 GiB` (`1,903,165,440` bytes) of
   VRAM per rank.

### Planned per-rank resident weight budgets (text-only)

| Configuration | TP4 per rank | TP8 per rank | Target GPU fit |
| --- | ---: | ---: | --- |
| Default diet (device `embed_tokens`) | `99.75 GiB` | `51.69 GiB` | TP4 requires `--enable-offload` on `95.59 GiB` SM120 GPUs and runs resident on `>= 128 GiB` GPUs; TP8 runs resident on 8× `95.59 GiB` SM120 GPUs. |
| Default diet (`--host-embedding`) | `97.98 GiB` | `49.92 GiB` | Saves `1.77 GiB`/rank of VRAM on both TP4 and TP8. |
| Default diet (`--no-mtp`) | `98.32 GiB` | `50.94 GiB` | Omits MTP layer `78` and the NVFP4 proposal head. |
| Default diet + `--enable-offload --offload-only` | `9.26 GiB` | `6.45 GiB` | Non-expert + MTP resident weights after offloading `379.69 GiB` (`407,686,348,800` B) of target routed experts; fits 4× `95.59 GiB` SM120 GPUs. |
| Raw precision (`--no-online-mxfp8 --no-compress-expert-scales --draft-expert-quantization bf16 --draft-projection-quantization bf16 --draft-head-quantization bf16`) | `111.89 GiB` | `58.39 GiB` | Retains checkpoint BF16 projections, BF16 MTP layer `78`, and uncompressed E4M3 scales. |

## Recipe-specific flags (`Glm54Parameters`)

- `--online-mxfp8` / `--no-online-mxfp8`: enable (default) or disable load-time
  MXFP8 conversion of eligible BF16 linear projections.
- `--compress-expert-scales` / `--no-compress-expert-scales`: enable (default)
  or disable lossless CSF encoding of NVFP4 routed-expert block scales on
  SM120/SM121.
- `--draft-expert-quantization {nvfp4_w4a16,bf16}` (default `nvfp4_w4a16`):
  load-time quantization of BF16 MTP layer-78 routed experts.
- `--draft-projection-quantization {nvfp4,mxfp8,bf16}` (default `nvfp4`):
  load-time quantization of eligible BF16 MTP layer-78 linear projections.
- `--draft-head-quantization {nvfp4,mxfp8,bf16}` (default `nvfp4`): separate
  quantized draft proposal vocabulary head (`bf16` shares the target head).
- `--host-embedding`: place BF16 `embed_tokens` in device-visible mapped host
  memory (`-1.77 GiB`/rank VRAM).
- `--paged-swa`: store the 28 cycle-1 `SWA=128` banks in paged `KV_PAGES`
  regions (`PAGED_LATENT`) instead of fixed per-request `SLIDING_WINDOW` rings.
- `--enable-offload` (`--offload-only`, `--offload-predictor`,
  `--offload-predictor-weights`, `--offload-max-concurrency`): 3-tier MoE
  routed-expert offloading on SM120/SM121 (`auto` resolves to demand-only
  `none` unless `--offload-predictor-weights` or `--offload-predictor direct`
  is specified).
- `--no-context-parallel`, `--no-stream-overlap`, `--native-dense-activations`,
  `--prompt-logprobs`.

## Qualification status

- **Qualified on 4× NVIDIA RTX PRO 6000 Blackwell Max-Q (`SM120`, `95.59 GiB`/GPU):**
  Full 78-layer TP4 text export with `--enable-offload --offload-only`
  (`11.57 GiB`/rank fixed VRAM, `132 KiB` mapped host, `2.27 GiB` peer views,
  `34` captured graphs/rank, `94.92 GiB`/rank `tiered_moe` extents across 25
  segments; requires `ulimit -Sn 65536` for TP4 `export_combine`) and live
  native `flare run` serving (`34.4 s` startup, `167,024/167,024`
  `AsyncTransfer` commands, zero errors; exact arithmetic and Python code
  generation, `88.5%` MTP draft acceptance (`355/401` drafts, `3.50` emitted
  tokens/round) on a 512-token code completion, and multi-turn message-boundary
  prefix-cache reuse).
- **Unqualified / unsupported:** Resident TP8 on 8× SM120, resident TP4 on
  `>= 128 GiB` GPUs, SM121 (GB10), SM103 (GB300), `--paged-swa`,
  `--host-embedding`, `--no-context-parallel`, `--prompt-logprobs` live
  serving, and multimodal vision/video preparation.
