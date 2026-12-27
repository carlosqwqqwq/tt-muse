# Attributions and Technical References

The following open-source projects, hardware specifications, and research papers informed the design and implementation of `tt-muse`.

## 1. [`drednauts-engineering/rapidtt`](https://github.com/drednauts-engineering/rapidtt) (Apache-2.0)

Reference commit: [`b942b19`](https://github.com/Drednauts-Engineering/RapidTT/commit/b942b1939e9926c16ab472ffafe312786d69237f).

| Technique | Upstream reference | Use in `tt-muse` |
| --- | --- | --- |
| **Max-less single-pass FlashAttention + deferred FP32 denominator sum** | `rapidtt/kernels/nn_attn_long.hpp`, `nn_attn_long_compute.cpp`, `nn_attn_compute.cpp` | Uses Muse Glimmer 1.5 QK-RMSNorm boundedness to remove per-block row-max tracking and online alpha rescaling, with deferred vertical FP32 `PACR` denominator accumulation. Default on global prefill layers (`MUSE_BUILD_MAXLESS=0` to opt out); fixed-reference polynomial verification (`poly`) is default for long packed verification kernels. |
| **`SFPLOADMACRO` pipelined exponential (`raise_fine`)** | `rapidtt/kernels/nn_fast_powers.hpp` (upstream credits: N. N. Schraudolph, Tenstorrent `ckernel_sfpu_exp.h`, Jason Davies; Apache-2.0) | Schraudolph bit-conversion pipelined via Blackhole `SFPLOADMACRO` with quadratic mantissa correction (~0.25% RMS error) and half-DST FPU/SFPU overlap. Default in global prefill (`src/softmax_fine.rs.in`). |
| **Final-layer (L51) prefill early exit + 1-row attention tail** | `rapidtt/nets/glimmer.py`, `rapidtt/nn/last.py` | Writes only KV on layer 51 during chunked prefill and runs a dedicated 1-row attention tail for the last token, reducing global prefill attention from 13 layers to 12. Enabled by default. |
| **Clock-monitored thermal/power pacing** | `rapidtt/pace.py`, `docs/engine.md` §7 | Monitors `tt_aiclk` to insert short pauses before firmware power-throttling drops clocks. Available opt-in via `MUSE_PREFILL_PACE=1` (`src/peak_pace.rs`). |
| **On-device $e^{-7}$ candidate-extraction sampling** | `rapidtt/nn/draw.py`, `docs/engine.md` §2 | Extracts candidate logits within probability ratio $e^{-7}$ of the maximum with an upper-bound proof and full-logit fallback when needed. Enabled by default for eligible nonzero-temperature sampling with neutral penalties (`src/candidates.rs`, `MUSE_CANDIDATES=0` to opt out). |
| **Single-barrier residual + norm fusion via Pythagorean expansion** | `rapidtt/nn/residual.py` | Fuses post-norm and next pre-norm statistics into one barrier via $\sum (x + cu)^2$. Available opt-in for batched B=8 (`MUSE_BUILD_B8_MOMENTS=1`, `src/batch_moments.rs.in`). |
| **Single-reciprocal fused sigmoid gate** | `rapidtt/kernels/nn_attn_long_compute.cpp` | Combines attention normalization and sigmoid gating into one FP32 Newton reciprocal (`src/verify_gate.rs.in`). |
| **Prompt lookup and Blackhole hardware notes** | `rapidtt/lookup.py`, `docs/engine.md` §5, `nn_products.hpp`, `nn_fpu.hpp` | Referenced for prompt-copy speculation (`src/ngram.rs`) and Blackhole NoC/FPU operational details. |

## 2. [`duycaoxyz/muse-glimmer-1.5-p150a`](https://github.com/duycaoxyz/muse-glimmer-1.5-p150a) (Apache-2.0)

Reference commit: [`db6b13d`](https://github.com/duycaoxyz/muse-glimmer-1.5-p150a/commit/db6b13d8e2daf659ad7a2b319bda70fe59e2ce05) (v11) and earlier v4–v10 revisions.

| Technique | Upstream reference | Use in `tt-muse` |
| --- | --- | --- |
| **DFlash2 speculative drafting and tree verification** | `muse_glimmer/tt/dflash2/model.py`, `selector.py`, `dflash_attn_prep_kv.cpp`, `dflash_sdpa.cpp` | Single-pass 5-layer DFlash2 block drafting (`1 + 15` non-causal attention, dynamic convolution, rank-256 bigram selector) and tree verification (`src/dflash.rs`, `src/dflash_hw.rs`). |
| **Shared-prefix split-KV verification attention + fused gate** | `muse_glimmer/tt/fast/kernels/verify_sdpa_gate.cpp`, `verify_sdpa.py` (upstream credit: Mike O'Connor, `moconnor/muse-glimmer-1.5-30b-qb2-regen`) | Shares prefix KV reads across candidate tree nodes and parallelizes KV length across cores with FP32 partial merge (`MUSE_SHARE_KV=1` + `MUSE_VERIFY_PACKED=1`). |
| **Host prompt N-gram / suffix lookup hybrid** | `muse_glimmer/server/ngram.py`, `server.py` | Zero-VRAM incremental 6–16-gram suffix index with backoff for code-editing and quote workloads (`MUSE_NGRAM=1`, `src/ngram.rs`; active with `expected` mode, budget 7 or 15, resident drafting, and non-profiled runs). |
| **Hybrid 1M KV cache (BFP4 global + BFP8 sliding)** | `muse_glimmer/tt/common.py`, `kv_cache.py` (upstream credit: Mike O'Connor) | Fits 1,048,576 tokens on one 32 GB P150a by storing the 13 global layers in BFP4 and the 39 sliding-window layers in BFP8 (default single-stream KV mode). |

## 3. Additional upstream references

- **Meta:** Muse Glimmer 1.5 30B / NVFP4 / DFlash2 assistant architecture, ATEM chat template, QK-RMSNorm (`3.87`), and logit softcap (`20.0`).
- **NVIDIA Model-Optimizer ([`NVIDIA/TensorRT-Model-Optimizer`](https://github.com/NVIDIA/TensorRT-Model-Optimizer)):** NVFP4 packing specification (`nvfp4_tensor.py` nibble ordering, FP8 block scales, and FP32 tensor scale).
- **z-lab DFlash ([`z-lab/dflash`](https://github.com/z-lab/dflash)):** Diffusion-style speculative draft decoding algorithm.
- **Tenstorrent ([`tenstorrent/tt-metal`](https://github.com/tenstorrent/tt-metal), [`tenstorrent/tt-isa-documentation`](https://github.com/tenstorrent/tt-isa-documentation)):** Blackhole Tensix ISA documentation (`SFPLOADMACRO`, `NoC`, `MatrixUnitArithmetic`), `ckernel_sfpu_exp.h` (Jason Davies / Tenstorrent), and PR `#68277`.
- **N. N. Schraudolph (1999):** *"A Fast, Compact Approximation of the Exponential Function"*, Neural Computation 11(4), 853–862.
- **Community contributors (Mike O'Connor, LottoLabs, Codys12, Xylolabs):** Prior P150a DRAM streaming, shared-KV FlashGQA, and 1M BFP4 KV cache techniques.
