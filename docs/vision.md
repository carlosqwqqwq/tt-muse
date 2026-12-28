# Muse Glimmer vision on Blackhole P150a

The CLI and HTTP worker borrow the text decoder's `&mut Card` for each image. They encode images sequentially, then splice the resulting 6,656-wide rows into text prefill at absolute patch positions. `MUSE_VISION_CPU=1` selects the same FP32 encoder as `--cpu-ref` while keeping text generation on the card.

## Execution

1. The shared host path resizes the image with a bit-exact separable multi-threaded bicubic pass, runs the FP32 patch embedder (AVX2+FMA L2-tiled microkernel on x86_64), interpolates the position table, and applies the input LayerNorm. The host prepares the sine and cosine table from the original raster coordinates. Swapping the dimensions for positional interpolation leaves RoPE coordinates unchanged.
2. The [host scheduler](../src/vision/gpu.rs) places patches in 32×32 window order, keeping each 2×2 cell together. Both dimensions are even. Every window except the last has at least one side of length 32, so its patch count is divisible by 64. Only the last slab can need padding. Each query slab has a single window start and valid key count.
3. By default (`MUSE_VISION_RESIDENT != 0`, and when neither `MUSE_BF16_KV` nor `muse_draft_body8` is active), `preload_device` uploads all 50 compressed layers (MXFP8 + NVFP4), the BF16→FP16 adapter/projection weights, and the conversion LUT once into five 60 MiB/bank resident slots on banks 1–7 (~667 ms one-time; preloaded at `--serve` startup). Subsequent images incur `0 ms` weight upload. When residency is disabled or ineligible, seven host producers stream four-layer batches over `HostDma` into transient `COMPRESSED` scratch.
4. Three RV32/Tensix tile programs run on all 120 tiles with strict `HiFi3` FP16×FP16 math and FP32 accumulation (`vision_tower` for 3-stage pipelined weight expansion, double-buffered / Resident-X GEMM with fused 32-wide SFPU deg-9 GELU + FP16 PACR, 3-stage 3-pass fused RVV LayerNorm, and 3-stage fused RVV RoPE; `vision_attn` for Multi-Q 512-key 1-pass in-Dst SFPU FlashAttention with zero score L1 round-trip; `vision_tail` for post-tower LayerNorm and final RMSNorm). The residual stream stays in FP32 across all 50 layers.
5. Post-tower LayerNorm writes the four patches of each cell in channel-major order into the first adapter operand. After the two GELU projections, final projection, and RMSNorm, the host reads back FP32 rows and scatters them into raster order.

## Memory ownership

Vision uses banks 1–7 exclusively and never touches bank 0 (which holds the [native DFlash2 vocabulary shard](../src/draft_layout.rs.in) at `0xe8200000`). Tile reads use NoC 0 and writes use NoC 1.

### Resident weight slots (banks 1–7, read-only during inference)

Five 60 MiB/bank slots (`300 MiB/bank` total) live strictly above `KV_1M` (`0x80000000..0x9d92e000`), strictly below `PACKED` (`0xb5400000..0xc362e000`), and strictly above the first 4 MiB (16,384 tokens) of each global FP32 KV allocation (`cache_base(35 + k * 4) + 0x400000`), so they coexist with both 1M Hybrid and BFP8 256K KV modes:

| Slot | Range (banks 1–7) | MiB/bank | Contents |
| --- | ---: | ---: | --- |
| Slot 0 | `0xa1180000..0xa4d80000` | 60 | Vision layers 0–11 compressed weights (55.8 MiB) |
| Slot 1 | `0xa5300000..0xa8f00000` | 60 | Vision layers 12–23 compressed weights (55.8 MiB) |
| Slot 2 | `0xa9480000..0xad080000` | 60 | Vision layers 24–35 compressed weights (55.8 MiB) |
| Slot 3 | `0xad600000..0xb1200000` | 60 | Vision layers 36–47 compressed weights (55.8 MiB) |
| Slot 4 | `0xb1780000..0xb5380000` | 60 | Vision layers 48–49 (9.3 MiB), adapter/projection (19.7 MiB), LUT (136 KiB) |

### Transient scratch (banks 1–7, borrowed only during the call)

The [shared layout](../src/vision/layout.rs) reserves at most 37 slabs of 64 patches per bank. Its compile-time checks cover the bounds of each GEMM, the final output, resident slot alignment, and separation from persistent regions.

| Buffer | Start | KiB | Uses over time |
| --- | ---: | ---: | --- |
| R | `0xe7000000` | 14,208 | FP32 residual, then normalized output extending into X |
| X | `0xe7de0000` | 7,104 | FP16 input or attention result |
| Y | `0xe84d0000` | 42,624 | FP32 QKV, FP16 MLP intermediate or adapter input |
| Z | `0xeae70000` | 23,680 | Head panels, FP32 residual update or adapter result |
| W | `0xec590000` | 12,288 | Current expanded weights |
| ANGLES | `0xed190000` | 888 | RoPE coefficients |
| PARAM | `0xed26e000` | 128 | Layer parameters and window ranges |
| TABLE | `0xed28e000` | 136 | Streaming weight conversion tables |
| COMPRESSED | `0xed2b0000` | 19,520 | 4-layer streaming fallback buffer (`MUSE_VISION_RESIDENT=0`) |

The exclusive scratch end is `0xee5c0000` (`<= 4,000,000,000`). The final RMSNorm reads only Z and can overwrite both R and X. Set `MUSE_VISION_PROFILE=1` to print per-stage timings.

See the [hardware test instructions](../CONTRIBUTING.md#vision-on-card-0) for the comparison with CPU FP32, grid limits, and mid-conversation state checks.

## Measured encoder performance

Measured with the Muse-Glimmer-1.5-30B-NVFP4 checkpoint on Blackhole P150a Card 0 (release build, strict `HiFi3`, resident weights after 666.5 ms one-time preload). Timing starts with preprocessed pixels and ends with host FP32 embeddings.

| Patch grid | Tokens | Streaming (s) | Resident (s) | Cosine vs CPU FP32 |
| --- | ---: | ---: | ---: | ---: |
| 2×2 | 1 | 0.890 | 0.227 | — |
| 18×38 | 171 | 1.017 | — | 0.999863 |
| 32×32 | 256 | 1.117 | — | 0.999856 |
| 64×64 | 1,024 | 1.627 | — | 0.999688 |
| 64×128 | 2,048 | 2.286 | 1.621 | — |
| 78×138 (FHD 1920×1080 PNG e2e) | 2,691 | — | 2.305 (2.323 e2e) | — |
| 96×170 (4K 3840×2160 PNG e2e) | 4,080 | — | 3.585 (3.641 e2e) | — |
| 128×128 (4K max) | 4,096 | 4.269 | 3.606 | — |

In both 1M Hybrid and BFP8 256K KV modes, `gpu_preserves_state` verifies 28,396,830,720 protected bytes (including all of bank 0, all KV caches, the first 4 MiB of every legacy FP32 KV layer, and all LLM/DFlash2 weights) before and after consecutive resident encodes, confirming bit-identical embeddings and exact decode resumption at token 683.
