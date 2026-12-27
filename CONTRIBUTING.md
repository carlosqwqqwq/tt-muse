# Contributing and Verification

This guide covers host-only testing, linting, RV32 device-image auditing, and hardware test execution for `tt-muse`.

## Prerequisites

- x86-64 Linux
- Rust toolchain with `riscv32im-unknown-none-elf`:
  ```sh
  rustup target add riscv32im-unknown-none-elf
  ```
- Python 3 (for [`tools/check_images.py`](tools/check_images.py))

## Host-only verification (no hardware or model weights required)

On a fresh checkout, Cargo fetches crates and the `tt-bare` Git dependency before building (add `--offline` once dependencies are cached):

```sh
# Build the release binary
cargo build --release --locked --bin tt-muse

# Run all host-side unit and integration tests
cargo test --release --locked

# Lint check with warnings denied
cargo clippy --release --locked --lib --bins -- -D warnings
```

### Device image size and stack audit

All compiled RV32 Tensix images must stay within:
- **Image size limit:** `45,056` bytes (`0xb000`, below the launch mailbox)
- **Reported stack usage:** at or below each report's declared stack budget (`4,096` bytes per hart; reports with indirect transfers or unknown stack updates are flagged `unverified` and permitted by the script)

Always clean both the emission directory and the dedicated Cargo target directory so Cargo does not skip proc-macro expansion:

```sh
rm -rf target/audit target/audit-build
CARGO_TARGET_DIR=target/audit-build TT_BARE_EMIT_DIR="$PWD/target/audit" \
    cargo build --release --locked --bin tt-muse
python3 -B tools/check_images.py "$PWD/target/audit" \
    --in-binary "$PWD/target/audit-build/release/tt-muse"
```

`tools/check_images.py` audits every emitted `.report`/`.bin` pair and verifies binary embedding for the required programs passed via `--require` (defaulting to `resident_wide` and `prefill_long_layer`).

## Model-dependent and hardware tests

Tests that open local checkpoints or access `/dev/tenstorrent/0` are marked `#[ignore]`.

### Checkpoint-only tests (no card required)

```sh
export MUSE_MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4
cargo test --release --locked --lib -- --ignored \
    safetensors::real_layout tokenizer::actual hw_nvfp4::tests::model_storage_and_scale_range
```

### Exclusive Blackhole P150a hardware tests

> [!WARNING]
> Hardware tests require exclusive access to `/dev/tenstorrent/0`. Stop any other workload using the card before running. Use `flock /tmp/peak/card.lock` to serialize concurrent local runs. All processes must use the same lock path.

Run core hardware parity tests (excluding benchmark harnesses that require extra fixture environment variables):

```sh
export MUSE_MODEL_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4
export MUSE_ASSISTANT_DIR=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant

flock /tmp/peak/card.lock \
    cargo test --release --locked --lib -- --ignored --test-threads=1 --nocapture \
    dflash_cpu::tests::dflash_cpu_reference_parity \
    dflash_hw::hardware_checks::shared_panel_parity \
    dflash_hw::hardware_checks::packed_global_parity \
    dflash_hw::hardware_checks::tree_continuity
```

Additional benchmark harnesses require extra environment variables before running:
- `dflash_hw::hardware_checks::hybrid_matrix` requires `HYBRID_FIXTURES` and `HYBRID_CASES`.
- `checkpoint::peak::measure` requires `PEAK_DIR` and prepared prompt inputs.

### Vision on Card 0

With the same model and assistant directories, run the three vision checks under one lock.

```sh
flock /tmp/peak/card.lock cargo test --offline --locked --release --lib -- \
    --ignored --test-threads=1 --nocapture vision::tests::gpu_
```

- `gpu_parity` times the CPU and P150a encoders on identical preprocessed pixels. Both include patch embedding. The device time includes packing, transfers and readback. Both exclude loading the model, decoding and resizing the image. The test compares the flattened final embeddings on three grids.
- `gpu_max_grid` checks dimensions and RMS on the smallest grid and at 2,048 and 4,096 tokens.
- `gpu_preserves_state` needs the assistant and at least 32 GiB of free host memory for a byte-for-byte snapshot. It checks both KV modes across image encoding and continues prefill with the image rows.

For a custom image, run `examples/vision_check.rs` once on the CPU and again under the card lock with `VISION_DEVICE=1` to save `projection.f32` and `device.f32`. Set `VISION_SWAPPED=1` for both runs to test swapped positions.
