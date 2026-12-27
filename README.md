# tt-muse

English | [日本語](README_ja.md)

**Bare-metal Muse Glimmer 1.5 30B NVFP4 inference engine for a single Tenstorrent Blackhole P150a.**

`tt-muse` runs **Muse Glimmer 1.5 30B NVFP4** directly on a single 32 GB Blackhole P150a card without TT-Metalium, Python, or a C/C++ toolchain. All device kernels are written in Rust and compiled to RV32IM machine code using [`tt-bare`](https://github.com/yayoimizuha/tt-bare).

The engine memory-maps the official NVFP4 checkpoint shards read-only and loads **417 device-resident NVFP4 matrices totaling 14,911,064,064 bytes** (excluding input embeddings and other host-side tensors) directly to the card without offline requantization or a persistent dequantized copy in GDDR6. On one P150a, it supports up to **1,048,576 tokens** of context (Hybrid KV), **DFlash2 speculative decoding**, parallel batched decoding (`B = 2, 4, 8, 16`, plus `32` with `MUSE_PC_DECODE=1`), single-frame vision input on the P150a, and a built-in OpenAI-compatible HTTP server with a browser UI.

The project currently targets x86-64 Linux with one Blackhole P150a card.

> [!WARNING]
> `tt-muse` requires exclusive access to `/dev/tenstorrent/0`. It controls Tensix tile resets and writes directly to L1 SRAM and GDDR6. Stop TT-NN, TT-Metalium, or any other process using the card before running. Startup automatically scrubs Tensix, NIU, DRAM port, L1, and GDDR6 state via `tt-bare::Device::open()` (~140 ms), so switching from TT-NN or TT-Metalium requires no manual card reset.

## Architecture at a glance

- **Weights:** The 417 device-resident NVFP4 matrices (14,911,064,064 bytes) are mapped read-only (`mmap`) from the official checkpoint and unpacked on-device on the fly; no offline requantization is needed.
- **KV cache modes:**
  - **Hybrid (`bfp4` / `hybrid`, default for single-stream):** BFP4 on the 13 global attention layers and BFP8 on the 39 sliding-window layers, fitting up to **1,048,576 tokens** on one 32 GB card.
  - **BFP8 (`--kv bfp8`, default for `--batch > 1`):** BFP8 on all 52 layers, with a **262,144-token** total KV budget shared across streams (`prompt_tokens + max_tokens <= 262,144 / B`) and closer agreement to non-speculative single-stream greedy decoding in our tests.
- **Speculative decoding (DFlash2):** Automatically enabled when a sibling `<model_dir>-assistant` directory (or `MUSE_ASSISTANT_DIR` / `--assistant DIR`) is present, using native on-device BFP4 drafting, packed split-KV verification, and `--tree-mode dynamic` by default (`--no-assistant` disables it). Speculative decoding activates under greedy-compatible sampling with neutral repetition/presence/frequency penalties and available taps; otherwise generation falls back to ordinary decoding. Optional host prompt N-gram lookup (`MUSE_NGRAM=1`) and serial verification against single-stream greedy decoding (`--verify-guard` / `--verify-guard-margin`) are supported.
- **Vision input** runs on the P150a in the HTTP server and single-stream `--device` mode. Pass `--image PATH` to the CLI. Set `MUSE_VISION_CPU=1` for host FP32 vision with device text generation, or use `--cpu-ref` to run both on the CPU.
- **Serving & UI:** `--serve ADDR` exposes both **OpenAI-compatible** (`POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /v1/models/{id}`) and **Anthropic Messages-compatible** (`POST /v1/messages`, `POST /v1/messages/count_tokens`) APIs with SSE streaming, `reasoning_content` / `thinking` blocks, `tool_calls` / `tool_use`, image attachments, chunked request bodies, prefix KV caching, and a built-in WebUI at `/` supporting Markdown tables, LaTeX/KaTeX math, Japanese IME-safe input, structured tool-call cards, browser-side PDF text/image import (`PDF.js`), and persistent `IndexedDB` chat history. **Note:** The HTTP server has no built-in authentication or TLS; bind to loopback (`127.0.0.1`) or place it behind an authenticated reverse proxy.

## Getting started

### Prerequisites

- x86-64 Linux with a Tenstorrent Blackhole P150a card and Tenstorrent Linux KMD (`2.13.0` tested).
- Rust toolchain with the `riscv32im-unknown-none-elf` target.
- Official **Muse-Glimmer-1.5-30B-NVFP4** checkpoint directory (and optionally **Muse-Glimmer-1.5-30B-NVFP4-assistant** for DFlash2 speculative decoding).

### Build and host tests

```sh
rustup target add riscv32im-unknown-none-elf
cargo build --release --locked
cargo test --release --locked
```

The build and default unit tests require no Tenstorrent hardware and no model weights.

### Model paths

Model directory precedence is `--model DIR` → `MUSE_MODEL_DIR` → `./Muse-Glimmer-1.5-30B-NVFP4`. DFlash2 assistant weights are resolved automatically from `--assistant DIR` → `MUSE_ASSISTANT_DIR` → `<model_dir>-assistant` (when `config.json` is present); pass `--no-assistant` (or `MUSE_ASSISTANT_DIR=0`) to run without speculative decoding.

### OpenAI / Anthropic-compatible server and WebUI

```sh
./target/release/tt-muse --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 --serve 127.0.0.1:8080
```

By default, this launches with the recommended P150a settings: Hybrid 1M KV (`bfp4`), Mode B prefill (`MUSE_WIDE=B`), 8-checkpoint prefix KV cache, on-device Vision, and DFlash2 dynamic speculative decoding with native BFP4 drafting + packed shared-KV verification (whenever `<model_dir>-assistant` exists). Open `http://127.0.0.1:8080/` in a browser for the interactive WebUI (Markdown tables, LaTeX math via KaTeX, Japanese IME-safe input, structured Function Calling cards, image & browser-side PDF text/image upload, persistent conversation history, and sampling controls). Clients using either the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) or the Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`) can connect directly to the same address.

### CLI examples

```sh
BIN=./target/release/tt-muse
MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4

# 1. Single-stream chat on P150a (defaults: Hybrid 1M KV, Mode B prefill, auto DFlash2 dynamic)
"$BIN" --model "$MODEL" --chat \
    --prompt 'Write a lock-free ring buffer in Rust.' --max-tokens 256

# 2. Single-stream chat without speculative decoding (Plain B=1)
"$BIN" --model "$MODEL" --no-assistant --chat \
    --prompt 'Explain how a CPU cache works.' --max-tokens 256

# 3. BFP8 KV with short-context FP32 verify (enabled by default for --kv bfp8)
"$BIN" --model "$MODEL" --kv bfp8 --greedy \
    --tree-mode expected --tree-budget 7 \
    --prompt 'Explain how a CPU cache works.' --max-tokens 128

# 4. Parallel batched decode (independent streams; auto-selects BFP8 KV)
"$BIN" --model "$MODEL" --batch 4 \
    --prompts 'The capital of France is|In Rust, a mutable reference allows|SELECT name FROM users WHERE|Explain TCP congestion control:' \
    --max-tokens 32

# 5. Inspect VRAM allocation plan without accessing the card
"$BIN" --model "$MODEL" --plan-only
```

## Performance on Blackhole P150a

All numbers below were measured on a single Blackhole P150a card with exclusive access. Prefill throughput and power breakdowns are available in [`docs/prefill.csv`](docs/prefill.csv) and in the standalone Japanese interactive chart [`docs/prefill.html`](docs/prefill.html) (download and open locally in a browser; GitHub displays HTML source directly).

### Prefill (Mode B default: HiFi2 attention, LoFi MLP; `MUSE_WIDE=B`)

Each `append` row measures appending **4,096 new tokens** ending at the stated context length (not a full cold prefill from zero).

| Context length | Hybrid KV (`bfp4`, up to 1M) | BFP8 KV (`--kv bfp8`, up to 256K) |
| ---: | ---: | ---: |
| 4K (4,096, cold) | 3,844.3 tok/s | 4,016.9 tok/s |
| 16K (16,384, cold) | 3,609.6 tok/s | 3,644.9 tok/s |
| 64K (65,536, append 4K) | **2,716.5 tok/s** | 2,413.2 tok/s |
| 256K (262,144, append 4K) | **1,444.8 tok/s** | 1,086.9 tok/s |
| 512K (524,288, append 4K) | **887.9 tok/s** | — |
| 1M (1,048,576, append 4K) | **499.2 tok/s** (275.9 W avg board power) | — |

### Single-stream decode and DFlash2 speculative decoding

Default builds enable fixed-reference polynomial verification (`poly`) for the long packed verification kernels. Parity counts below compare unguarded greedy speculative output against non-speculative single-stream decoding (Plain B=1).

| Workload | Plain B=1 | DFlash2 B=8 / B=16 | Greedy parity vs Plain B=1 |
| --- | ---: | ---: | --- |
| Short prompts (Hybrid default) | 28.1 tok/s | **52.2–58.1** / **51.4–64.4 tok/s** | 511 / 512 across EN, JA, Code, Math |
| Short prompts (`--kv bfp8`, `MUSE_VERIFY_FP32=1`) | 30.7 tok/s | **40.8–62.9** / **39.6–68.6 tok/s** | **1,024 / 1,024** exact |
| 16K–64K real code (Hybrid) | 25.4–26.1 tok/s | **43.4–60.8** / **51.0–65.4 tok/s** | Occasional single-token mismatches without verification guards |
| 16K–64K real code (`--kv bfp8`) | 24.9–25.9 tok/s | **45.4–60.8** / **47.3–62.6 tok/s** | **768 / 768** exact across 12 cases |
| 256K real code (Hybrid) | 22.95 tok/s | **67.04** / **70.03 tok/s** (3.05×) | **64 / 64** exact |
| 1M synthetic (Hybrid) | 16.73 tok/s | Dynamic mode falls back to non-speculative decoding\* | — |

\*At 1M context, native Hybrid B=8 panel verification measured 88.25 ms/step.

### Parallel batched decode (`--batch 2|4|8|16`, BFP8 KV)

The 262,144-token BFP8 KV pool is divided evenly across streams (`prompt_tokens + max_tokens <= 262,144 / B`).

| Streams | Per-stream throughput | Aggregate throughput |
| ---: | ---: | ---: |
| 2 | 16.07 tok/s | 32.13 tok/s |
| 4 | 9.98 tok/s | 39.92 tok/s |
| 8 | 9.43 tok/s | 75.46 tok/s |
| 16 | 8.83 tok/s | **141.22 tok/s** |

## Key CLI options and environment variables

| Option / variable | Purpose |
| --- | --- |
| `--model DIR` / `MUSE_MODEL_DIR` | Path to the Muse Glimmer 1.5 30B NVFP4 checkpoint |
| `--assistant DIR` / `--no-assistant` | Override or disable DFlash2 speculative decoding (auto-discovers `MUSE_ASSISTANT_DIR` or `<model_dir>-assistant` by default) |
| `--kv bfp4\|hybrid\|bfp8` / `MUSE_KV` | Select KV format (`bfp4`/`hybrid` default for B=1; `bfp8` default for `--batch > 1`) |
| `--tree-mode dynamic\|expected\|linear\|chain32` | Speculative tree policy (default `dynamic`); `--tree-budget` (default `15`) sets `7\|15\|31\|63` for `expected` or `7\|15` for `linear` |
| `--verify-guard` / `MUSE_DFLASH_GUARD=1` | Re-verify accepted tokens serially with Plain B=1 for guaranteed greedy equivalence |
| `--verify-guard-margin GAP` | Re-verify only tokens whose top-1/top-2 logit margin is below `GAP` |
| `MUSE_WIDE=B\|A\|baseline` | Prefill precision mode (default `B`: HiFi2 attention, LoFi MLP; set `baseline` or `0` to opt out) |
| `MUSE_DFLASH_NATIVE`, `MUSE_DFLASH_HEAD` | On-device DFlash2 drafting (defaults: `1` and `bfp4`; set `MUSE_DFLASH_NATIVE=0` or `MUSE_DFLASH_HEAD=bfp8\|host` to override) |
| `MUSE_VERIFY_PACKED`, `MUSE_SHARE_KV` | Packed verification at `pos >= 2048` and shared-prefix split-KV on eligible fast B=8/16 paths (both default `1`; set `0` to opt out) |
| `MUSE_VERIFY_FP32` | Shared-prefix FP32 verification on short BFP8 contexts (`pos` 1–128 for B=8; conditional mirror at 65–128 for B=16; default `1`, set `0` to opt out) |
| `MUSE_NGRAM=1` | Combine host prompt N-gram lookup with DFlash2 (`expected` mode, budget 7 or 15, resident drafting, non-profiled; enables full guard unless `--verify-guard-margin` is set) |
| `--trace-perfetto PATH --perfetto-steps N` | Record a 120-tile / 600-hart Perfetto JSON trace ([docs/PERFETTO_NOTES.md](docs/PERFETTO_NOTES.md)) |

## Scope and limitations

- **Single model and single card:** Built specifically for Muse Glimmer 1.5 30B NVFP4 on one Blackhole P150a (x86-64 Linux).
- **Vision input** supports up to 4,096 merged tokens per image (multiple images per request are encoded sequentially, including multi-page / all-page PDF Vision imports in the WebUI). The host handles preprocessing, patch embedding and initial positional encoding. The [P150a path](docs/vision.md) streams MXFP8 and NVFP4 weights into scratch for on-device expansion. It runs the 50 layers and the adapter with FP16 matrix operands and FP32 accumulation. Vision uses banks 1–7 only, leaving the native draft head on bank 0 untouched.
- **Speculative greedy parity:** Unguarded Hybrid (`bfp4`) speculative decoding matches Plain B=1 on nearly all tested positions, and `--kv bfp8` matched all tested cases above, but minor reduction-order and BF16 probability rounding differences can still flip a greedy token without serial checks. Use `--verify-guard` whenever strict single-stream greedy equivalence is required.
- **API stability:** Version `0.1.0`; CLI flags, environment variables, and internal modules may change between releases.

## Documentation

| Document | Contents |
| --- | --- |
| [ATTRIBUTIONS.md](ATTRIBUTIONS.md) | Acknowledgments and upstream technical references (`rapidtt`, `muse-glimmer-1.5-p150a`, Meta, Tenstorrent, and research papers) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Host-only tests, Clippy, RV32 image size/stack audits (`tools/check_images.py`), and hardware test procedures |
| [docs/vision.md](docs/vision.md) | On-device P150a vision encoder execution, memory layout, and parity benchmarks |
| [docs/PERFETTO_NOTES.md](docs/PERFETTO_NOTES.md) | 120-tile / 600-hart Perfetto tracing architecture and timeline interpretation |
| [docs/prefill.html](docs/prefill.html) | Standalone Japanese interactive prefill throughput and power chart — download and open locally ([CSV data](docs/prefill.csv)) |

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
