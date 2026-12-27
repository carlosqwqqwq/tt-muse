#[tt_bare::tile(
    opt = "3",
    inline_threshold = 40,
    unroll_threshold = 12,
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
pub mod parallel_decode {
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
pub mod parallel_head {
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
pub mod verify_small {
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
pub mod verify_tree {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        verify_tree::run::<0, 0, true, 0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        verify_tree::run::<1, 0, true, 0>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        verify_tree::run::<2, 0, true, 0>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        verify_tree::run::<3, 0, true, 0>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        verify_tree::run::<4, 0, true, 0>(t, a)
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
    module = "src/dflash_projection.rs",
    module = "src/dflash_resident.rs"
)]
pub mod dflash_resident {
    #[brisc]
    fn r0(t: u32, a: u32) -> u32 {
        dflash_resident::run::<0>(t, a)
    }
    #[ncrisc]
    fn r1(t: u32, a: u32) -> u32 {
        dflash_resident::run::<1>(t, a)
    }
    #[trisc0]
    fn r2(t: u32, a: u32) -> u32 {
        dflash_resident::run::<2>(t, a)
    }
    #[trisc1]
    fn r3(t: u32, a: u32) -> u32 {
        dflash_resident::run::<3>(t, a)
    }
    #[trisc2]
    fn r4(t: u32, a: u32) -> u32 {
        dflash_resident::run::<4>(t, a)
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
    module = "src/dflash_projection.rs",
    module = "src/dflash_resident.rs"
)]
pub mod dflash_head_topk {
    #[brisc]
    fn r0(t: u32, _a: u32) -> u32 {
        dflash_resident::head::<0>(t, _a)
    }
    #[ncrisc]
    fn r1(t: u32, _a: u32) -> u32 {
        dflash_resident::head::<1>(t, _a)
    }
    #[trisc0]
    fn r2(t: u32, _a: u32) -> u32 {
        dflash_resident::head::<2>(t, _a)
    }
    #[trisc1]
    fn r3(t: u32, _a: u32) -> u32 {
        dflash_resident::head::<3>(t, _a)
    }
    #[trisc2]
    fn r4(t: u32, _a: u32) -> u32 {
        dflash_resident::head::<4>(t, _a)
    }
}
