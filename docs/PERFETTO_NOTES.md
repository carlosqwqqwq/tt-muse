# Perfetto Profiling on Blackhole P150a

`tt-muse` can emit Chrome/Perfetto JSON traces covering all 120 Tensix tiles (600 RISC-V harts) plus host-side pipeline phases and PCIe transfers.

## Recording a trace

Pass `--trace-perfetto PATH` and `--perfetto-steps N` when running on hardware (`--perfetto-steps` defaults to `4` and counts captured decode iterations containing device launches; `0` removes the step limit):

```sh
./target/release/tt-muse --model "$MUSE_MODEL_DIR" --device --greedy \
    --prompt 'Explain how a CPU cache works.' --max-tokens 16 \
    --trace-perfetto trace.json --perfetto-steps 4
```

`tt-muse` writes plain JSON regardless of the filename extension. Compress the output separately (`gzip trace.json`) if desired, then open the `.json` or `.json.gz` file in [https://ui.perfetto.dev](https://ui.perfetto.dev). Full 4K prefill traces can expand to over 2 GiB in memory when loaded in Perfetto.

Tracing can also be enabled by setting `MUSE_PERFETTO=trace.json` to the desired output file path.

## Reading the timeline

- **PID 0 (Pipeline & DMA):** Separates high-level pipeline spans from PCIe DMA transfers.
  - *Caveat:* Payload GB/s and useful matrix TFLOP/s are layer-window estimates, and per-bank counters reflect scheduled panels. Count transferred bytes on tile tracks once (hart tracks repeat attribution for context).
- **PID 1 (Coordinator phases):** Records phase boundaries from the tile coordinator hart (NCRISC for single-stream decode and PC kernels; BRISC for other kernels). On 512-token prefill launches, 32 tiles own five residuals and 88 own four, with the first 96 participating in two or three attention waves.
- **PIDs 2–11 (Per-tile harts):** Expose all five physical harts (`BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, `TRISC2`) per tile across the 10-row × 12-column grid.
  - *Caveat:* The first record carries cumulative cycle timers where instrumented; 100 µs waveforms sample coordinator state and do not resolve every individual instruction or engine overlap.
- **Alignment and scale:** Host-relative timestamps align dispatch time with per-hart clocks sampled after the entry barrier, scaled at 1,350 cycles/µs.
  - *Caveat:* Launch latency and entry skew limit cross-hart timestamp comparisons. Endpoints are rounded to integer nanoseconds, longer intervals sort first at shared timestamps, and overlapping spans are clipped to their nesting boundary.

## Device trace buffers and production isolation

- **Separate instrumented images:** Production device images are built without trace instrumentation; [`build/trace.rs`](../build/trace.rs) instruments private copies used only when tracing is active.
- **L1 trace layout:** Most instrumented images reserve five 8 KiB regions at `0x176000` (up to 1,019 records per hart). Wide prefill uses the 6,144 unused bytes following each 26,624-byte residual in its 32 KiB slot (up to 763 records per hart). Each record packs a relative `u32` start time, a 20-bit duration (in 16-cycle units), a layer ID (`63` for launch-wide/sampled spans), and an event tag.
- **Exit flush:** After rendezvous, BRISC flushes each tile's buffer over NoC 1 to bank `t % 8` at `0x05f0_0000 + (t / 8) * 40960` (wide layout issues five discontiguous writes). The host reads back the buffers before reusing the slot; no periodic flush occurs mid-kernel.
- **Scope and timing caveats:** Default 512-token resident prefill is instrumented without taps, and 512-token traced dispatch is also supported under `muse_peak_profiled` (`src/p150a.rs`); million-context wide prefill and optional 2D paths retain production dispatch. The final prefill logits pass is outside device traces. Because instrumentation, readback, and JSON serialization alter wall-clock time, always use untraced runs for throughput benchmarks.
