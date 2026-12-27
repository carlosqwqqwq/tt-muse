# Muse Glimmer vision on Blackhole P150a

The CLI and HTTP worker borrow the text decoder's `&mut Card` for each image. They encode images sequentially, then splice the resulting 6,656-wide rows into text prefill at absolute patch positions. `MUSE_VISION_CPU=1` selects the same FP32 encoder as `--cpu-ref` while keeping text generation on the card.

## Execution

1. The shared host path resizes the image, embeds the patches, interpolates the position table and applies the input LayerNorm. The host prepares the sine and cosine table from the original raster coordinates. Swapping the dimensions for positional interpolation leaves RoPE coordinates unchanged.
2. The [host scheduler](../src/vision/gpu.rs) places patches in 32×32 window order, keeping each 2×2 cell together. Both dimensions are even. Every window except the last has at least one side of length 32, so its patch count is divisible by 64. Only the last slab can need padding. Each query slab has a single window start and valid key count.
3. Seven host producers pack checkpoint data into bounded queues. HostDma sends compressed MXFP8 and NVFP4 pages with their block scales. The [worker](../src/vision/worker.rs) expands each 64×256 page into transposed FP16 faces on the card. For NVFP4 it applies the tensor scale after accumulation and before bias and GELU. The host converts the adapter and projection from BF16 to FP16 during packing. Values below normal FP16 range are flushed on weight conversion.
4. The 120 tiles compute the tower and adapter with FP32 accumulation. The residual stream stays in FP32 across all 50 layers. Each attention job handles one head and 64 queries. It streams up to 1,024 keys at a time, masks padding, and rescales the running sum and weighted values when the running maximum changes. This bounds score storage at 256 KiB per tile even for 16,384 keys. The checkpoint selects local or full attention per layer.
5. Post-tower LayerNorm writes the four patches of each cell in channel-major order into the first adapter operand. After the two GELU projections, final projection and RMSNorm, the host reads back FP32 rows and scatters them into raster order.

## Memory ownership

Vision borrows prefill scratch only during the call. Bank 0 contains the [native DFlash2 vocabulary shard](../src/draft_layout.rs.in) at `0xe8200000`, inside the nominal scratch interval. All vision transfers use banks 1–7. Tile reads use NoC 0 and writes use NoC 1.

The [shared layout](../src/vision/layout.rs) reserves at most 37 slabs of 64 patches per bank. Its compile-time checks cover the bounds of each GEMM, the final output, and separation from persistent regions. The table gives per-bank offsets in bytes and capacities in KiB.

| Buffer | Start | KiB | Uses over time |
| --- | ---: | ---: | --- |
| R | `0xe7000000` | 14,208 | FP32 residual, then normalized output extending into X |
| X | `0xe7de0000` | 7,104 | FP16 input or attention result |
| Y | `0xe84d0000` | 42,624 | FP32 QKV, FP16 MLP intermediate or adapter input |
| Z | `0xeae70000` | 23,680 | Head panels, FP32 residual update or adapter result |
| W | `0xec590000` | 12,288 | Current expanded weights |
| ANGLES | `0xed190000` | 888 | RoPE coefficients |
| PARAM | `0xed26e000` | 128 | Layer parameters and window ranges |
| TABLE | `0xed28e000` | 136 | Weight conversion tables |
| COMPRESSED | `0xed2b0000` | 3,072 | Checkpoint pages |

The exclusive end is `0xed5b0000`. The final RMSNorm reads only Z and can overwrite both R and X. No image-specific GDDR6 allocation survives a call.

See the [hardware test instructions](../CONTRIBUTING.md#vision-on-card-0) for the comparison with CPU FP32, grid limits and mid-conversation state checks.

## Measured encoder performance

The [parity test](../src/vision/tests.rs) used the Muse-Glimmer-1.5-30B-NVFP4 checkpoint and a blue circle on a gradient. Each row is one release-mode run on an AMD Ryzen 7 5700X and Blackhole P150a Card 0. Timing starts with preprocessed pixels and ends with host FP32 embeddings. It includes patch embedding, weight packing, transfers and output reordering. It excludes model loading, image decoding, resizing and text generation. Cosine and maximum absolute error cover all output elements together.

| Patch grid | Layout | Tokens | CPU FP32 (s) | P150a (s) | Speedup | Cosine | Max absolute error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18×38 | Swapped | 171 | 19.029753 | 1.074945 | 17.703× | 0.9999168550 | 1.022942 |
| 32×32 | Ij | 256 | 32.275546 | 1.310028 | 24.637× | 0.9998760548 | 1.408725 |
| 64×64 | Ij | 1,024 | 185.178218 | 2.414663 | 76.689× | 0.9995879192 | 5.457521 |

The larger 64×128 and 128×128 runs took 4.719222 s and 11.263646 s respectively. Those checks covered shape and per-row RMS only. In each KV mode the state test compared 30,716,739,584 protected bytes before and after encoding, then continued a 512-token prefix with 171 image rows.
