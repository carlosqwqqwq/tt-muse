#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod forward {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 1, false, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 1, false, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 1, false, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 1, false, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 1, false, false, false>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod matrix_prefill {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 0, false, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 0, false, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 0, false, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 0, false, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 0, false, false, false>(t, a)
    }
}
#[cfg(not(muse_causal_mask))]
#[tt_bare::tile(
    opt = "z",
    inline_threshold = 60,
    lto = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod resident_pair {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 128, true, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 128, true, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 128, true, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 128, true, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 128, true, false, false>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod long {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 1, false, true, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 1, false, true, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 1, false, true, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 1, false, true, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 1, false, true, false>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod compact {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::compact::<0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::compact::<1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::compact::<2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::compact::<3>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::compact::<4>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod step_attention {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 1, true, false, true>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 1, true, false, true>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 1, true, false, true>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 1, true, false, true>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 1, true, false, true>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod seed {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::seed::<0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::seed::<1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::seed::<2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::seed::<3>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::seed::<4>(t, a)
    }
}

#[tt_bare::tile(
    opt = "s",
    inline_threshold = 70,
    lto = true,
    unroll_threshold = 0,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod resident_decode_image {
    // One launch spans all 52 layers.
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 1, true, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 1, true, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 1, true, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 1, true, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 1, true, false, false>(t, a)
    }
}

#[cfg(not(muse_prefill_sfpu))]
#[tt_bare::tile(
    relax = true,
    opt = "z",
    inline_threshold = 60,
    lto = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod resident_wide {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 512, true, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 512, true, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 512, true, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 512, true, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 512, true, false, false>(t, a)
    }
}

#[cfg(not(muse_causal_mask))]
#[tt_bare::tile(
    opt = "z",
    inline_threshold = 60,
    lto = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod resident_quad {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 256, true, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 256, true, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 256, true, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 256, true, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 256, true, false, false>(t, a)
    }
}
#[tt_bare::tile(
    opt = "3",
    inline_threshold = 60,
    lto = true,
    unroll_threshold = 30,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod fused_decode {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 2, false, false, true>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 2, false, false, true>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 2, false, false, true>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 2, false, false, true>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 2, false, false, true>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod fused_head {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 3, false, false, true>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 3, false, false, true>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 3, false, false, true>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 3, false, false, true>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 3, false, false, true>(t, a)
    }
}

#[tt_bare::tile(
    opt = "s",
    inline_threshold = 70,
    lto = true,
    unroll_threshold = 0,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/kv_bfp4.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod decode_bfp4_1m {
    // One launch spans all 52 layers.
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::specialize::<0, 1, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::specialize::<1, 1, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::specialize::<2, 1, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::specialize::<3, 1, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::specialize::<4, 1, true, false, false, kv_bfp4::Million>(t, a)
    }
}

#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/kv_bfp4.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod step_attention_bfp4 {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::specialize::<0, 1, true, false, true, kv_bfp4::Million>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::specialize::<1, 1, true, false, true, kv_bfp4::Million>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::specialize::<2, 1, true, false, true, kv_bfp4::Million>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::specialize::<3, 1, true, false, true, kv_bfp4::Million>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::specialize::<4, 1, true, false, true, kv_bfp4::Million>(t, a)
    }
}

#[cfg(not(muse_causal_mask))]
#[tt_bare::tile(
    opt = "z",
    inline_threshold = 60,
    lto = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/kv_bfp4.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod prefill_bfp4_1m {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::specialize::<0, 128, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::specialize::<1, 128, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::specialize::<2, 128, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::specialize::<3, 128, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::specialize::<4, 128, true, false, false, kv_bfp4::Million>(t, a)
    }
}

#[cfg(not(muse_causal_mask))]
#[tt_bare::tile(
    opt = "z",
    inline_threshold = 60,
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/kv_bfp4.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod prefill_bfp4_1m_wide {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::specialize::<0, 512, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::specialize::<1, 512, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::specialize::<2, 512, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::specialize::<3, 512, true, false, false, kv_bfp4::Million>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::specialize::<4, 512, true, false, false, kv_bfp4::Million>(t, a)
    }
}

#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod seed_bfp4_1m {
    #[brisc]
    fn seed(t: u32, _a: u32) -> u32 {
        use schedule::*;
        // stream_io routes GDDR reads to NoC 0 and writes to NoC 1.
        for (input, base, slots, bytes) in [
            (INPUT, KV_1M, LOCAL_SLOTS, BLOCK),
            (INPUT + 8 * BLOCK, GLOBAL_BASE, GLOBAL_SLOTS, BLOCK_BFP4),
        ] {
            let bank = t % 8;
            engine::stream_io(t, 0, input + bank * bytes, 0x70000, bytes, false);
            for i in (t / 8..slots).step_by(15) {
                engine::stream_io(t, bank, base + i * bytes, 0x70000, bytes, true);
            }
        }
        t
    }
}

#[cfg(not(muse_causal_mask))]
#[tt_bare::tile(
    opt = "z",
    inline_threshold = 60,
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod prefill_2d {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 513, true, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 513, true, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 513, true, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 513, true, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 513, true, false, false>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod prefill_long_expand {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        prefill_v2::layer::<0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        prefill_v2::layer::<1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        prefill_v2::layer::<2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        prefill_v2::layer::<3>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        prefill_v2::layer::<4>(t, a)
    }
}
#[cfg(not(muse_prefill_sfpu))]
#[tt_bare::tile(
    opt = "z",
    inline_threshold = 60,
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod prefill_long_layer {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 512, true, false, true>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 512, true, false, true>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 512, true, false, true>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 512, true, false, true>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 512, true, false, true>(t, a)
    }
}
#[tt_bare::tile(
    opt = "z",
    inline_threshold = 60,
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/engine.rs",
    module = "src/prefill_v2.rs",
    module = "src/pc_decode.rs"
)]
pub mod pc_decode {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        pc_decode::run::<0, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        pc_decode::run::<1, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        pc_decode::run::<2, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        pc_decode::run::<3, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        pc_decode::run::<4, false>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/engine.rs",
    module = "src/prefill_v2.rs",
    module = "src/pc_decode.rs"
)]
pub mod pc_head {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        pc_decode::run::<0, true>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        pc_decode::run::<1, true>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        pc_decode::run::<2, true>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        pc_decode::run::<3, true>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        pc_decode::run::<4, true>(t, a)
    }
}

#[tt_bare::tile(
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs",
    module = "src/kv_bfp4.rs",
    module = "src/verify_tree.rs"
)]
pub mod tree_commit {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        verify_tree::commit::<0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        verify_tree::commit::<1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        verify_tree::commit::<2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        verify_tree::commit::<3>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        verify_tree::commit::<4>(t, a)
    }
}
#[tt_bare::tile(
    opt = "z",
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs",
    module = "src/kv_bfp4.rs",
    module = "src/verify_tree.rs"
)]
pub mod verify_packed1 {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        verify_tree::run::<0, 0, true, 1>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        verify_tree::run::<1, 0, true, 1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        verify_tree::run::<2, 0, true, 1>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        verify_tree::run::<3, 0, true, 1>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        verify_tree::run::<4, 0, true, 1>(t, a)
    }
}
#[tt_bare::tile(
    opt = "z",
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs",
    module = "src/kv_bfp4.rs",
    module = "src/verify_tree.rs"
)]
pub mod verify_packed2 {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        verify_tree::run::<0, 0, true, 2>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        verify_tree::run::<1, 0, true, 2>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        verify_tree::run::<2, 0, true, 2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        verify_tree::run::<3, 0, true, 2>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        verify_tree::run::<4, 0, true, 2>(t, a)
    }
}
#[tt_bare::tile(
    lto = true,
    relax = true,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs",
    module = "src/kv_bfp4.rs",
    module = "src/verify_tree.rs"
)]
pub mod verify_large {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        verify_tree::run::<0, 2, false, 0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        verify_tree::run::<1, 2, false, 0>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        verify_tree::run::<2, 2, false, 0>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        verify_tree::run::<3, 2, false, 0>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        verify_tree::run::<4, 2, false, 0>(t, a)
    }
}
#[tt_bare::tile(
    opt = "3",
    inline_threshold = 60,
    lto = true,
    unroll_threshold = 100,
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod full_decode {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 2, false, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 2, false, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 2, false, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 2, false, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 2, false, false, false>(t, a)
    }
}
#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/engine.rs"
)]
pub mod full_head {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        engine::run::<0, 3, false, false, false>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        engine::run::<1, 3, false, false, false>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        engine::run::<2, 3, false, false, false>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        engine::run::<3, 3, false, false, false>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        engine::run::<4, 3, false, false, false>(t, a)
    }
}
include!(concat!(env!("OUT_DIR"), "/profiled.rs"));

#[tt_bare::tile(
    module = "src/schedule.rs",
    module = "src/ondevice_ops.rs",
    module = "src/ondevice_attn.rs",
    module = "src/hw_nvfp4.rs",
    module = "src/fpu_attn.rs",
    module = "src/prefill_v2.rs",
    module = "src/candidates.rs",
    module = "src/engine.rs"
)]
pub mod candidates {
    #[brisc]
    fn r0(t: u32, _a: u32) -> u32 {
        candidates::run::<0>(t)
    }
    #[ncrisc]
    fn r1(t: u32, _a: u32) -> u32 {
        candidates::run::<1>(t)
    }
    #[trisc0]
    fn r2(t: u32, _a: u32) -> u32 {
        candidates::run::<2>(t)
    }
    #[trisc1]
    fn r3(t: u32, _a: u32) -> u32 {
        candidates::run::<3>(t)
    }
    #[trisc2]
    fn r4(t: u32, _a: u32) -> u32 {
        candidates::run::<4>(t)
    }
}
