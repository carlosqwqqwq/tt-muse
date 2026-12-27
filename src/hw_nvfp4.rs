#[cfg(any(test, target_arch = "riscv32"))]
pub(crate) fn masked_face(row: u32, face: u32, oldest: bool) -> (u32, u32) {
    let split = (row + 1).saturating_sub(face * 16).min(16);
    if oldest { (0, split) } else { (split, 16) }
}

// Blackhole compressed NVFP4 projection. docs/results/BENCH_HW_NVFP4.md describes
// the host launch sequence and which combinations of layout flags are valid.
// The tile macro also compiles this file as an RV32 module.
#[cfg(not(target_arch = "riscv32"))]
#[tt_bare::tile(module = "src/hw_nvfp4.rs")]
pub mod product {
    #[brisc]
    fn role0(t: u32, a: u32) -> u32 {
        hw_nvfp4::run::<0>(t, a)
    }
    #[ncrisc]
    fn role1(t: u32, a: u32) -> u32 {
        hw_nvfp4::run::<1>(t, a)
    }
    #[trisc0]
    fn role2(t: u32, a: u32) -> u32 {
        hw_nvfp4::run::<2>(t, a)
    }
    #[trisc1]
    fn role3(t: u32, a: u32) -> u32 {
        hw_nvfp4::run::<3>(t, a)
    }
    #[trisc2]
    fn role4(t: u32, a: u32) -> u32 {
        hw_nvfp4::run::<4>(t, a)
    }
}

#[cfg(target_arch = "riscv32")]
use super::tt;
#[cfg(target_arch = "riscv32")]
pub use device::{
    block_exp, direct_dot, direct_dot_batch, expand, load_pair, matrix, matrix_panels, matrix_run,
    pack_p, run, run_at, silu, silu_rows, spill, tile_x,
};
// On a freshly reset card the packer edge mask is zero. A kernel
// that packs before its first GEMM has to initialize it independently.
// TRISC0 owns this configuration until the first local rendezvous.
#[cfg(target_arch = "riscv32")]
#[inline(always)]
pub fn init_packer() {
    unsafe {
        tt::tensix::cfg(24, 0xffff);
        tt::tensix::cfg(28, 1 << 8);
        // UNPACR uses THCON_SEC0_REG5.Tile_x_dim_cntx0/1 before
        // expansion on the first normalization. Both face widths are 16.
        tt::tensix::cfg(86, 0x100010);
        tt::tensix::cfg(220, 0);
    }
    tt::fence();
}

#[cfg(target_arch = "riscv32")]
mod device {
    use super::tt;
    // Logical opcodes through the Tensix instruction buffer.
    #[inline(always)]
    fn op(word: u32) {
        unsafe { crate::tt_bare::tensix::op(word) }
    }
    fn drain() {
        unsafe {
            crate::tt_bare::tensix::drain();
        }
    }
    #[inline(never)]
    fn cfg(i: u32, v: u32) {
        unsafe { crate::tt_bare::tensix::cfg(i, v) }
    }
    fn fence() {
        crate::tt_bare::fence()
    }
    fn clock() -> u32 {
        crate::tt_bare::rdcycle()
    }
    fn unpack(base: u32, part: u32, scale: bool, half: u32) {
        unpack_panel::<false>(base, part, scale, half)
    }
    #[inline(always)]
    fn direct_cfg(i: u32, v: u32) {
        unsafe { crate::tt_bare::tensix::cfg(i, v) }
    }
    #[inline(always)]
    fn unpack_panel<const DIRECT: bool>(base: u32, part: u32, scale: bool, half: u32) {
        let cfg = |i, v| if DIRECT { direct_cfg(i, v) } else { cfg(i, v) };
        let fmt = if scale { 5 } else { 7 };
        cfg(64, 0x100010 | fmt);
        cfg(65, 0x80020);
        cfg(66, if scale { 1 } else { 8 });
        cfg(72, 0x810 | fmt);
        cfg(73, 0x13);
        cfg(76, base / 16 - 1);
        // Advance both Z counters together. The output stride is in bytes
        // for BF16, in datums for BFP4. Each burst stays below 768 datums.
        cfg(57, if scale { 1024 } else { 512 });
        cfg(84, 64 + half * 16);
        fence();
        op(0x5420000f | (part << 9));
        for _ in 0..if scale { 4 } else { 8 } {
            op(0x42088081)
        }
        op(0xa2400006);
        drain();
    }
    // Macro 0 schedules LUT into LReg16, then stores it two cycles later.
    fn configure_lut_macro() {
        for ins in [
            0x710a0006, 0x71089506, 0x91000000, 0x8f000000, 0x710a4400, 0x71085300, 0x91000040,
            0x8f000000, 0x91001081, 0x8f000000,
        ] {
            op(ins)
        }
    }
    fn configure_mad_macro() {
        for ins in [
            // MAD templates 1..3 multiply r4 by the load and add the previous sum.
            0x710a0100, 0x71088404, 0x91000010, 0x8f000000, 0x710a0200, 0x91000020, 0x8f000000,
            0x710a0300, 0x91000030, 0x8f000000, 0x91850051, 0x91860061, 0x91870071, 0x8f000000,
        ] {
            op(ins)
        }
    }
    fn expand_lut(slot: u32) {
        op(0xb2010000 + slot);
        unsafe { crate::tt_bare::tensix::record_loads::<32, 2, 3>() }
        for i in 1..4 {
            op(0xb2010000 + slot + i * 64);
            op(0x04000200);
        }
        for _ in 0..3 {
            op(0x8f000000)
        }
        op(0xb2010000);
    }
    fn lut() {
        unsafe {
            use crate::tt_bare::tensix::isa::*;
            crate::tt_bare::tensix_seq!(
                load_imm(0, 10, 0x3c00),
                load_imm(1, 10, 0x3c00),
                load_imm(2, 10, 0x4000),
                load_imm(4, 10, 0x7c00),
                load_imm(5, 10, 0x7c00),
                load_imm(6, 10, 0xc000),
                load_imm(0, 8, 0x3c00),
                load_imm(1, 8, 0x3c00),
                load_imm(2, 8, 0x4400),
                load_imm(4, 8, 0x7c00),
                load_imm(5, 8, 0x7c00),
                load_imm(6, 8, 0xc800)
            )
        }
    }
    // Each four-row scale group fills one parity of a BF16 vector.
    // Reuse r7 across both column parities of the four weight rows.
    fn convert(weight: u32, scale: u32, fp8: bool) {
        op(0xb2010000 + weight);
        let load = if fp8 { 0x7071e000 } else { 0x7072e000 };
        op(load + scale - weight);
        op(0x040000a3);
        for x in [0, 2] {
            op(0x7032e000 + x);
            op(0x95060036);
            op(0x86337930);
            op(0x8f000000);
            op(0x7232e000 + x);
        }
        for a in 1..64 {
            op(0xb2010000 + weight + a * 4);
            op(load + scale - weight - a * 2);
            op(0x040000a0)
        }
        op(0xb2010000);
        op(0xa28e0800);
        drain()
    }
    #[inline(never)]
    fn pack_rows<const FAST: bool>(half: u32, stride: u32) {
        cfg(13, stride);
        fence();
        op(0x5480000f + half / 4);
        if FAST {
            unsafe { crate::tt_bare::tensix::pack_rows::<64, 0>() }
        } else {
            for i in 0..64 {
                op(0x50840000 + i * 4);
                op(0x41000000 + u32::from(i == 63));
            }
        }
    }
    #[inline(always)]
    unsafe fn dot_loads(ptr: u32) {
        use crate::tt_bare::tensix::isa::*;
        unsafe {
            core::arch::asm!(
                ".4byte {z0}",".4byte {z1}",".set dk,0",".rept 8",
                "lw t0,dk({ptr})","lw t1,dk+4({ptr})",
                "sw t0,0({fifo})",".4byte {a}+dk*4",".4byte {b}+dk*4",
                "sw t1,0({fifo})",".4byte {c}+dk*4",".4byte {d}+dk*4",
                ".set dk,dk+8",".endr",
                z0=const load_imm(0,0,0x0).rotate_left(2),z1=const load_imm(1,0,0x0).rotate_left(2),
                ptr=in(reg)ptr,fifo=in(reg)0xffe40000u32,
                a=const load_macro(2,0).rotate_left(2),b=const load_macro(7,2).rotate_left(2),
                c=const load_macro(8,4).rotate_left(2),d=const load_macro(13,6).rotate_left(2),out("t0") _,out("t1") _
            )
        }
    }
    #[inline(always)]
    unsafe fn pack_face(row: u32, last: bool) {
        use crate::tt_bare::tensix::isa::*;
        // Addition lets LLVM peel the last face and hoist the other 63
        // pack words. OR leaves the comparison in the hot loop.
        unsafe {
            core::arch::asm!(
                ".rept 3","sw {row},0({fifo})",".4byte {pac}","addi {row},{row},4",".endr",
                "sw {row},0({fifo})","sw {last},0({fifo})",
                row=inout(reg)row=>_,fifo=in(reg)0xffe40000u32,
                pac=const pack(true,false).rotate_left(2),
                last=in(reg)pack(true,false)+u32::from(last),options(nostack)
            )
        }
    }
    #[inline(always)]
    unsafe fn pack_256() {
        use crate::tt_bare::tensix::isa::*;
        unsafe {
            core::arch::asm!(
                ".set row_i,0",".rept 256",
                ".4byte {set}+((row_i/64)*64+(row_i/16)%4+(row_i%16)*4)*4",
                ".if row_i==255",".4byte {last}",".else",".4byte {pac}",".endif",
                ".set row_i,row_i+1",".endr",
                set=const set_row(0).rotate_left(2),
                pac=const pack(true,false).rotate_left(2),
                last=const pack(true,true).rotate_left(2),options(nostack)
            )
        }
    }
    #[inline(always)]
    unsafe fn pack_group(last: bool) {
        use crate::tt_bare::tensix::isa::*;
        unsafe {
            core::arch::asm!(
                ".set br_i,0",".rept 64",
                ".4byte {set}+((br_i/16)%4+(br_i%16)*4)*4",
                ".if br_i==63","sw {last},0({fifo})",".else",".4byte {pac}",".endif",
                ".set br_i,br_i+1",".endr",
                set=const set_row(0).rotate_left(2),
                pac=const pack(true,false).rotate_left(2),
                last=in(reg)pack(true,false)+u32::from(last),fifo=in(reg)0xffe40000u32,options(nostack)
            )
        }
    }
    #[inline(never)]
    fn batch_pack_group(group: u32) {
        unsafe { pack_group(group == 3) }
    }
    fn pack<const FAST: bool, const WIDTH: u32>(addr: u32, bfp: bool, half: u32, rows: bool) {
        // Each strip puts its 256 exponents in the common 2 KiB header.
        let strip = (addr - 0x40000) / 8192;
        let addr = if bfp { 0x40000 + strip * 256 } else { addr };
        cfg(12, 32 << 16);
        cfg(18, 0);
        cfg(68, if bfp { (128 + 240 * strip) << 16 } else { 0 });
        cfg(70, if bfp { 0x569 } else { 0x559 });
        cfg(40, 0);
        cfg(69, addr / 16 - 1);
        fence();
        op(0x5e803c00);
        op(0x5480000f);
        if rows {
            cfg(13, 8192);
            fence();
            op(0x5480000f + half / 4);
            if matches!(WIDTH, 2 | 3 | 256) {
                // One 64-row group per Z step. Keep the selector stream
                // small enough for the shared layer and attention image.
                cfg(13, 2048 | (16384 << 16));
                fence();
                for group in 0..core::hint::black_box(4) {
                    op(0x5480000f + (half / 64 + group) * 64);
                    batch_pack_group(group);
                }
            } else if FAST {
                // Each face needs a different selector. Emit both
                // instructions directly, with the row folded into SETADCXY.
                unsafe { pack_256() }
            } else {
                // A face is read with stride four. Stream the row selectors
                // through the FIFO to keep the generated image below 0xb000.
                for face in 0..64 {
                    let row = 0x50840000 + (face / 16) * 64 + face / 4 % 4 + face % 4 * 16;
                    unsafe { pack_face(row, face == 63) }
                }
            }
        } else {
            pack_rows::<false>(half, 8192);
        }
        drain()
    }
    // Publish the ready flag only after all X multicasts have been acknowledged.
    fn stage<const H: u32>(tile: u32, arg: u32, bases: [u32; 4]) -> u32 {
        if tile != 119 || H != 0 {
            return 0;
        }
        let t = clock();
        let count = arg & 63;
        let slices = 1 + ((arg >> 17) & 7);
        let direct = arg & (1 << 22) != 0;
        let window = !direct && count * slices > 15;
        let start = ((arg >> 25) & 63) * slices;
        let bytes = if direct {
            count * 2048
        } else if window {
            slices * 65536
        } else {
            count * slices * 65536
        };
        let dest = if window { 0x100000 } else { 0x90000 };
        unsafe {
            // BRISC owns both ports until the tile-local start barrier.
            // Keep the following read in flight while sending this page.
            tt::transfers_on(tile, tt::Noc::Zero, |reader| {
                tt::transfers_on(tile, tt::Noc::One, |q| {
                    let scratch = |i: u32| {
                        tt::Local::new(0x20000 + (i % 2) * 65536, (bytes - i * 65536).min(65536))
                            .unwrap()
                    };
                    let pages = bytes.div_ceil(65536);
                    let mut pending = None;
                    for i in 0..=pages {
                        let next = if i < pages {
                            let page = start + i;
                            let tmp = scratch(i);
                            let src = tt::Dram::via(
                                page % 8,
                                page / 8 % 3,
                                bases[1] + page * 65536,
                                tmp.bytes(),
                            )
                            .unwrap();
                            Some(reader.read(tt::Noc::Zero, src, tmp).unwrap())
                        } else {
                            None
                        };
                        if let Some(ev) = pending {
                            reader.wait(ev).unwrap();
                            let tmp = scratch(i - 1);
                            q.multicast(
                                tt::Noc::One,
                                tmp,
                                tt::Mesh::ALL,
                                tt::Local::new(dest + (i - 1) * 65536, tmp.bytes()).unwrap(),
                                true,
                                tt::Axis::X,
                            )
                            .unwrap();
                        }
                        pending = next;
                    }
                    let src = tt::Local::new(0x1b440, 64).unwrap();
                    tt::Semaphore::new(src).unwrap().swap(1);
                    q.multicast(
                        tt::Noc::One,
                        src,
                        tt::Mesh::ALL,
                        tt::Local::new(0x1b400, 64).unwrap(),
                        true,
                        tt::Axis::X,
                    )
                    .unwrap();
                })
            })
        }
        clock().wrapping_sub(t)
    }
    pub fn run<const H: u32>(tile: u32, arg: u32) -> u32 {
        run_at::<H>(tile, arg, [0x6000000, 0x4000000, 0x20000000, 0x30000000])
    }
    /// Per-bank byte offsets of W, X, partial or final Y, and merged Y.
    /// Call on all five harts with identical arguments on each tile.
    pub fn run_at<const H: u32>(tile: u32, arg: u32, bases: [u32; 4]) -> u32 {
        let sem = |a| unsafe { tt::Semaphore::new(tt::Local::new(a, 64).unwrap()).unwrap() };
        let all = tt::Barrier::new(sem(0x1b000), sem(0x1b040), 5).unwrap();
        if arg & (1 << 23) != 0 {
            return merge::<H>(tile, arg, all, bases);
        }
        if arg > 4 {
            return project::<H>(tile, arg, all, bases);
        }
        if arg >= 3 {
            let t = clock();
            matrix::<H, false>(
                all,
                0x50000,
                0x60000,
                if arg == 3 { 2 } else { 1 },
                false,
                1,
                false,
                false,
            );
            return clock().wrapping_sub(t);
        }
        probe::<H>(arg)
    }

    // Mixed operand version of the tt_bare Blackhole matrix instruction schedule.
    // The shared row layout uses a 64 KiB BF16 panel with three phases.
    // The standalone K-major path retains its two-phase BFP8 format.
    pub fn matrix<const H: u32, const FAST: bool>(
        gate: tt::Barrier,
        x: u32,
        y: u32,
        phases: u32,
        accumulate: bool,
        slices: u32,
        rows: bool,
        bfp: bool,
    ) {
        matrix_run::<H, FAST, false>(
            gate,
            x,
            y,
            phases,
            accumulate,
            slices,
            rows,
            0x40000,
            32,
            true,
            if bfp { 6 } else { 5 },
        );
    }

    #[inline(never)]
    pub fn pack_p(rows: u32) {
        // PACR truncates. Add 0x7fff + retained LSB before packing.
        op(0x71227fff);
        for r in (0..rows).step_by(4) {
            op(0x7013e000 + 256 + r);
            for j in 0..8 {
                let a = r / 8 * 32 + r % 8 + j / 2 * 8 + j % 2 * 2;
                op(0x7003e000 + a);
                op(0x86001900);
                op(0x8f000000);
                // Immediate shifts in mode 5 isolate bit 16 from L0 in L4.
                op(0x7a00f045);
                op(0x7afe1445);
                op(0x79000204);
                op(0x79000404);
                op(0x7204e000 + a);
            }
        }
        op(0xa28e0800);
        drain();
        pack_faces(0x3d000, rows);
    }
    // Dst 384..511 is outside both the matrix clear and the statistics.
    // Keep these loops rolled in the batch image to fit the mailbox.
    pub fn spill<const SMALL: bool>() {
        for half in 0..if SMALL { core::hint::black_box(2) } else { 2 } {
            cfg(69, (0x3f000 + half * 8192) / 16 - 1);
            fence();
            op(0x5e803c00);
            op(0x5480004f);
            for r in 0..if SMALL { core::hint::black_box(16) } else { 16 } {
                op(0x50840000 + 128 + half * 64 + r * 4);
                op(0x41000000 + u32::from(r == 15));
            }
            drain();
        }
    }
    macro_rules! issue {
        ($word:literal) => {
            unsafe { crate::tt_bare::tensix_seq!($word as u32) }
        };
    }
    #[inline(always)]
    fn imm(r: u32, x: f32) {
        op(0x71020000 | r << 20 | (x.to_bits() & 65535));
        op(0x71080000 | r << 20 | x.to_bits() >> 16);
    }
    #[inline(never)]
    fn pack_faces(dst: u32, rows: u32) {
        cfg(70, 0x59);
        for face in 0..4 {
            cfg(69, (dst + face * 2048) / 16 - 1);
            fence();
            issue!(0x5e803c00);
            issue!(0x5480000f);
            for r in (0..rows).step_by(4) {
                op(0x50840000 + r / 8 * 32 + r % 8 + face * 8);
                op(0x41000000 + u32::from(r + 4 == rows));
            }
            drain();
        }
        cfg(70, 1);
        fence();
    }
    // Sixteen 512-channel FP32 rows occupy both halves of Dst.
    #[inline(never)]
    pub fn tile_x(dst: u32) {
        for (i, v) in [
            (12, 64 << 16),
            (18, 1),
            (68, 0),
            (40, 0),
            (13, 16384),
            (70, 0x59),
        ] {
            cfg(i, v);
        }
        issue!(0xb2010000);
        issue!(0x3700000f);
        issue!(0x8a00300a);
        // PACR truncates. Add 0x7fff and the retained low bit in SFPU.
        issue!(0x71227fff);
        for a in (0..512).step_by(2) {
            op(0x7003e000 + a);
            issue!(0x7a00f045);
            issue!(0x7afe1445);
            issue!(0x79000204);
            issue!(0x79000404);
            op(0x7204e000 + a);
        }
        issue!(0xa28e0800);
        drain();
        // ReadIntfSel=1 takes one 16-channel row per token. Adjacent
        // Dst rows belong to different faces of the same token.
        for f in 0..32 {
            cfg(69, (dst + f * 2048) / 16 - 1);
            fence();
            issue!(0x5e803c00);
            issue!(0x5480000f);
            for r in 0..16 {
                op(0x50840000 + f + r * 32);
                op(0x41000100 + u32::from(r == 15));
            }
            drain();
        }
    }
    // Matrix L1 accumulation is complete. UNPACR fills both FP32
    // halves, eight 512-element bursts per operand.
    #[inline(never)]
    pub fn load_pair(g: u32, up: u32) {
        // Undo the matrix address modifier and select direct FP32 Dst.
        issue!(0xb2050000);
        cfg(1, 1 << 29);
        for (i, v) in [
            (71, 0),
            (64, 0x100010),
            (65, 0x80020),
            (66, 0),
            (72, 0x810),
            (73, 0x13),
            (57, 2048),
        ] {
            cfg(i, v)
        }
        issue!(0x5e27fc00);
        issue!(0x5160000b);
        for half in 0..2 {
            cfg(76, (if half == 0 { g } else { up }) / 16 - 1);
            cfg(84, 64 + half * 4096);
            fence();
            issue!(0x5420000f);
            for _ in 0..8 {
                issue!(0x42088081)
            }
            issue!(0xa2400006);
            drain();
        }
    }
    #[inline(never)]
    pub fn silu(dst: u32, g: f32, u: f32) {
        silu_rows(dst, g, u, 64)
    }
    #[inline(never)]
    pub fn silu_rows(dst: u32, g: f32, u: f32, rows: u32) {
        issue!(0xb2010000);
        issue!(0x3700000f);
        issue!(0x8a00300a);
        imm(2, 12582912.);
        for a in (0..256).step_by(2) {
            op(0x7003e000 + a);
            op(0x7013e100 + a);
            imm(5, g);
            issue!(0x86005902);
            imm(5, u);
            issue!(0x86015912);
            imm(5, -80.);
            issue!(0x7c000031);
            issue!(0x92000351);
            issue!(0x7c000331);
            issue!(0x92000351);
            issue!(0x7c000331);
            if a == 0 {
                record_exp()
            } else {
                issue!(0x04000200)
            }
            // L6 = 1+exp(-gate), L4 = reciprocal seed. Refine with
            // r += r*(1-d*r) before multiplying the two scaled inputs.
            issue!(0x850a6a60);
            imm(7, f32::from_bits(0x7ef311c3));
            issue!(0x7c000640);
            issue!(0x79000746);
            issue!(0x7c000651);
            for _ in 0..3 {
                issue!(0x84054a30);
                issue!(0x8f000000);
                issue!(0x84043440);
                issue!(0x8f000000);
            }
            issue!(0x86004902);
            issue!(0x71627fff);
            issue!(0x86001902);
            issue!(0x8f000000);
            issue!(0x7a00f045);
            issue!(0x7afe1445);
            issue!(0x79000604);
            issue!(0x79000404);
            op(0x7204e000 + a);
        }
        issue!(0xa28e0800);
        drain();
        pack_faces(dst, rows);
    }
    // Record 32 instructions on the issuing thread. L2 holds the
    // rounding bias, L3 the clamped argument, L6 receives exp(L3).
    #[inline(never)]
    fn record_exp() {
        issue!(0x04000203);
        imm(5, core::f32::consts::LOG2_E);
        issue!(0x86035932);
        issue!(0x8f000000);
        issue!(0x850a3240);
        issue!(0x8f000000);
        issue!(0x850a4252);
        issue!(0x8f000000);
        issue!(0x850a3532);
        issue!(0x7a017041);
        imm(6, 0.001339529);
        for c in [
            0.00967076,
            0.05550341,
            0.24022212,
            core::f32::consts::LN_2,
            1.,
        ] {
            imm(7, c);
            issue!(0x84063760);
            if c != 0.00967076 {
                issue!(0x8f000000);
            }
        }
        issue!(0x79000464);
    }
    // Matrix order interleaves four 8x16 faces. On a diagonal block
    // discard columns > row. At the oldest local block discard <= row.
    #[inline(never)]
    fn mask_dst(oldest: bool, bits: u32) {
        for r in 0..64 {
            for face in 0..4 {
                let base = 0xffbd8000u32 + r / 8 * 2048 + face * 512 + r % 8 * 64;
                let (a, b) = super::masked_face(r, face, oldest);
                // A zero VL suppresses all stores on a fully visible face.
                unsafe {
                    crate::tt_bare::trisc2::rvv::fill_face(base + a * 4, bits, b - a);
                }
            }
        }
        fence();
    }
    // Exclusive access to both halves of Dst and the issuing thread's
    // replay buffer. Low half holds matrix scores, high half receives
    // raw maxima and numerator sums in rows 256+r and 320+r.
    #[inline(never)]
    pub fn block_exp(rows: u32) {
        op(0xb2010000);
        op(0x3700000f);
        op(0x8a00300a);
        // A group contains four rows and eight vectors, in matrix result
        // order. Each vector selects one column parity from one face.
        let offset = |r: u32, j: u32| r / 8 * 32 + r % 8 + j / 2 * 8 + j % 2 * 2;
        imm(1, 0.088388346);
        imm(2, 12582912.);
        for r in (0..rows).step_by(4) {
            op(0x7003e000 + offset(r, 0));
            for j in 1..8 {
                op(0x7033e000 + offset(r, j));
                op(0x92000031); // L0 = max(L0,L3)
            }
            for _ in 0..7 {
                op(0x94000033); // rotate within each row
                op(0x92000031);
            }
            op(0x7204e000 + 256 + r);
            for j in 0..8 {
                let a = offset(r, j);
                op(0x7033e000 + a);
                // L3 = (score - max) * scale. L4 holds biased integer bits.
                op(0x850a3032);
                op(0x8f000000);
                op(0x86031932);
                op(0x8f000000);
                imm(5, -80.);
                op(0x92000351);
                if r == 0 && j == 0 {
                    record_exp();
                } else {
                    op(0x04000200);
                }
                op(0x7264e000 + a);
            }
            op(0x7003e000 + offset(r, 0));
            for j in 1..8 {
                op(0x7033e000 + offset(r, j));
                op(0x850a0300);
                op(0x8f000000);
            }
            op(0x7c000030);
            for _ in 0..7 {
                op(0x94000333);
                op(0x850a0300);
                op(0x8f000000);
            }
            op(0x7204e000 + 320 + r);
        }

        op(0xa28e0800);
        drain();
    }
    // One MVMUL produces eight rows. Decode needs only two per column.
    #[inline(always)]
    pub fn matrix_run<const H: u32, const FAST: bool, const SHORT: bool>(
        gate: tt::Barrier,
        x: u32,
        y: u32,
        phases: u32,
        accumulate: bool,
        slices: u32,
        rows: bool,
        right: u32,
        panels: u32,
        first: bool,
        fmt: u32,
    ) {
        matrix_panels::<H, FAST, SHORT, false, false>(
            gate, x, y, phases, accumulate, slices, rows, right, panels, first, fmt,
        )
    }
    // Shared projection steps keep X fixed and advance the weight address.
    #[inline(never)]
    pub fn matrix_panels<
        const H: u32,
        const FAST: bool,
        const SHORT: bool,
        const SHARED: bool,
        const TRIM: bool,
    >(
        gate: tt::Barrier,
        x: u32,
        y: u32,
        phases: u32,
        accumulate: bool,
        slices: u32,
        rows: bool,
        right: u32,
        panels: u32,
        first: bool,
        fmt: u32,
    ) {
        let configure = |i: u32, v: u32| {
            if SHORT {
                unsafe { crate::tt_bare::tensix::cfg(i, v) }
            } else {
                cfg(i, v)
            }
        };
        let shape = panels << 16 | 64;
        // Only compact PC decode passes a face stride above the format byte.
        let x_shape = if SHORT && fmt > 255 {
            panels << 16 | (fmt >> 8)
        } else {
            shape
        };
        // Resident tree/draft products keep the 64-row X stride but
        // emit only the live 8-row face strips (2, 4, or 8).
        let height = if TRIM {
            fmt >> 16
        } else if SHORT {
            2
        } else {
            8
        };
        let fmt = fmt & 255;
        let last = 32 * (height - 1) + 24;
        let replay = 0x04000000 + ((4 * height - 1) << 4);
        // Record and execute the first panel once per attention stream.
        // MOP counts are thread-local. The preceding product drains both
        // engines before we change the depth or either operand address.
        if first {
            if H == 2 {
                for (i, v) in [
                    (1, (1 << 29) | (6 << 17) | (5 << 21)),
                    (71, 0),
                    (119, 0),
                    (24, 65535),
                    (28, 256),
                    (50, 256),
                    (57, 0),
                    (56, 1 << 20),
                    (59, 256),
                    (84, 0x400040),
                    (64, 0x100015),
                    (65, shape),
                    (66, 0),
                    (72, 5),
                    (73, 3),
                    (86, 0x100010),
                    (112, 0x100016),
                    (113, x_shape),
                    (124, 0x4000 - 1),
                    (120, 6),
                    (121, 3),
                ] {
                    configure(i, v)
                }
                if rows {
                    // Right operand: BF16 (5), BFP8 (6), or native BFP4 (7).
                    let left = if fmt == 1 { 1 } else { 5 };
                    configure(1, (1 << 29) | (fmt << 17) | (left << 21));
                    configure(64, 0x100010 | fmt);
                    configure(72, fmt);
                    configure(76, right / 16 - 1);
                    configure(112, 0x100010 | left);
                    configure(120, left);
                }
                fence();
                for v in [
                    0xb2010000, 0xb2050004, 0xb20c0000, 0xb21c0000, 0x5e2ffc00, 0x5e4ffc00,
                ] {
                    op(v)
                }
                drain();
                unsafe { tt::configure_mop(0x04000020, panels - 1) }
            }
            if H == 3 {
                for v in [
                    0xb2010000,
                    0xb20b0000,
                    0xb21d0000,
                    0xb21e0000,
                    0xb20c8080,
                    0xb21c8000,
                    if phases > 1 { 0xb21f2000 } else { 0xb21f0000 },
                    0xb20d0800,
                    0xb20e8010,
                    0xb20f8080,
                    0xa3200004,
                    0xa3220008,
                ] {
                    op(v)
                }
                drain();
                let nop = 0x02000000;
                let words = if phases > 1 {
                    [
                        panels - 1,
                        phases,
                        nop,
                        nop,
                        nop,
                        replay,
                        0x2600c000 + last,
                        0x26c00000 + last,
                        0x26c00000 + last,
                    ]
                } else {
                    [
                        1,
                        panels - 1,
                        nop,
                        nop,
                        nop,
                        replay + 16,
                        nop,
                        replay + 16,
                        replay + 16,
                    ]
                };
                for (i, v) in words.into_iter().enumerate() {
                    unsafe { ((0xffb80000 + 4 * i) as *mut u32).write_volatile(v) }
                }
                fence()
            }
        } else if H == 2 {
            configure(76, right / 16 - 1);
            configure(65, shape);
            configure(113, x_shape);
            unsafe { (0xffb80004 as *mut u32).write_volatile(panels - 1) }
            fence();
        } else if H == 3 {
            unsafe {
                ((if phases > 1 {
                    0xffb80000u32
                } else {
                    0xffb80004u32
                }) as *mut u32)
                    .write_volatile(panels - 1)
            }
            fence();
        }
        // Protect live Dst values across Decode products. In Prefill the
        // PV1 rendezvous also retires all three scalar workers before
        // either delta buffer or the saved alpha can be overwritten.
        gate.wait();

        for s in 0..slices {
            // Expansion uses the math replay buffer. Record once after
            // expansion, then reuse both threads' programs across slices.
            let first = first && s == 0;
            let x = if SHARED {
                x
            } else if FAST && x == 0x20000 && s >= 2 {
                0x130000 + (s - 2) * 65536
            } else {
                x + s * 65536
            };
            let y = y + s * 16384;
            if H == 2 {
                if SHARED && s != 0 {
                    // The preceding UNPACR has drained. Slots 1..7 are contiguous.
                    configure(76, (0x11a000 + (s - 1) * 34816) / 16 - 1);
                }
                configure(if rows { 124 } else { 76 }, x / 16 - 1);
                fence();
                op(0x5160000b);
                op(0x5460000f);
                if first {
                    op(0x04000023);
                    op(0x420080c1);
                    op(0x428080c1);
                } else {
                    op(0x04000020);
                }
                op(0x01800000);
                op(0xa2400006);
                drain();
            }
            if H == 3 {
                op(0xa6010009);
                op(0xa5000008);
                op(0xb2010000 + ((s & 1) << 8));
                op(0x10140000 + (s & 1));
                if first {
                    op(if phases > 1 { replay + 3 } else { replay + 19 });
                    for col in [0, 8, 16, 24] {
                        for r in 0..height - 1 {
                            op(0x26004000 + col + 32 * r)
                        }
                        if col != 24 {
                            op(0x26008000 + 32 * (height - 1) + col)
                        }
                    }
                } else if phases > 1 {
                    op(replay)
                } else {
                    op(replay + 16)
                }
                if phases > 1 {
                    if phases == 3 {
                        op(0x2600c000 + last);
                        op(replay);
                    }
                    op(0x2600c000 + last);
                    op(replay);
                    op(0x26c00000 + last)
                } else {
                    if first {
                        op(0x26c0c000 + last)
                    }
                }
                op(0x01800000);
                op(0xa2010010);
                op(0xa4000004);
            }
            if H == 4 {
                if SHORT && panels == 32 {
                    configure(13, 16384)
                }
                if SHORT && panels != 32 {
                    if first {
                        for (i, v) in [
                            (12, 64 << 16),
                            (18, 1),
                            (68, 0),
                            (70, 1),
                            (40, 0),
                            (13, 16384),
                        ] {
                            configure(i, v)
                        }
                    }
                    configure(69, y / 16 - 1);
                    fence();
                    op(0xa6010005);
                    op(0xa5000004);
                } else {
                    op(0xa6010005);
                    op(0xa5000004);
                    drain();
                    for (i, v) in [
                        (12, 64 << 16),
                        (18, 1),
                        (68, 0),
                        (70, 1),
                        (40, 0),
                        (69, y / 16 - 1),
                        (71, (accumulate as u32) << 19),
                    ] {
                        configure(i, v)
                    }
                    fence();
                }
                // QK uses a dedicated slot. The first Decode PV copies directly.
                // The producer has posted Dst. Drain the acquire before
                // SFPU loads and finish all stores before PACR reads it.
                if (!SHORT || y == 0x54000) && panels == 8 {
                    drain();
                    let edge = !SHORT && y != 0x54000;
                    if edge {
                        mask_dst(y == 0x54020, (-1e30f32).to_bits());
                    }
                    block_exp(if SHORT { 16 } else { 64 });
                    if edge {
                        mask_dst(y == 0x54020, 0);
                    }
                } else if SHORT && panels == 4 {
                    drain();
                    op(0xb2010000);
                    op(0x3700000f);
                    op(0x8a00300a);
                    let base = 384 + (y - 0x3f000) / 128;
                    for r in (0..if FAST { core::hint::black_box(16) } else { 16 }).step_by(4) {
                        op(0x7013e000 + 320 + r);
                        for j in 0..8 {
                            let a = r / 8 * 32 + r % 8 + j / 2 * 8 + j % 2 * 2;
                            op(0x7003e000 + a);
                            if !accumulate {
                                op(0x7023e000 + base + a);
                                op(0x84021000);
                                op(0x8f000000);
                            }
                            op(0x7204e000 + base + a);
                        }
                    }
                    op(0xa28e0800);
                    drain();
                } else {
                    op(0x5e803c00);
                    op(0x5480000f);
                    if SHORT {
                        unsafe {
                            crate::tt_bare::tensix::pack_rows::<16, 0>();
                        }
                    } else {
                        if panels <= 8 {
                            pack_rows::<false>(0, 16384)
                        } else {
                            if TRIM {
                                cfg(13, 16384);
                                fence();
                                op(0x5480000f);
                                for i in 0..height * 8 {
                                    op(0x50840000 + i * 4);
                                    op(0x41000000 + u32::from(i + 1 == height * 8));
                                }
                            } else {
                                pack_rows::<FAST>((s & 1) * 256, 16384);
                            }
                        }
                    }
                }
                if !SHORT || panels == 32 {
                    drain();
                }
                op(0xa4000008);
                if !SHORT || panels == 32 {
                    configure(71, 0);
                    fence()
                }
            }
        }
        if H >= 2 && (!SHORT || H != 2) {
            drain()
        }
        if SHORT || panels != 8 {
            gate.wait();
        }
    }
    // TRISC0 unpacks, TRISC1 converts and TRISC2 packs distinct strips.
    // BRISC and NCRISC prepare two disjoint ranges in each strip while
    // the TRISCs process earlier strips. One word covers two output rows.
    fn stage_scales(src: u32, start: u32, fp8: bool) {
        if fp8 {
            unsafe {
                let mut j = start;
                while j < start + 64 {
                    let a = (src + j * 2) as *const u8;
                    for r in 0..4 {
                        let pair = a.add(r).read() as u32 | ((a.add(r + 4).read() as u32) << 8);
                        let dst = (0x20000 + j * 16) as *mut u32;
                        for n in 0..4 {
                            dst.add(r * 4 + n).write(pair * 65537)
                        }
                    }
                    j += 4;
                }
            }
            return;
        }
        unsafe {
            let mut j = start;
            while j < start + 64 {
                let a = src + (j / 4) * 8 + j % 4;
                let lut = 0x1ea00 as *const u32;
                let lo = lut.add((a as *const u8).read() as usize).read();
                let hi = lut.add(((a + 4) as *const u8).read() as usize).read();
                let w = lo | (hi << 16);
                let dst = (0x20000 + j * 32) as *mut u32;
                for n in 0..8 {
                    dst.add(n).write(w)
                }
                j += 1;
            }
        }
    }
    pub fn expand<const H: u32, const FAST: bool, const WIDTH: u32>(
        gate: tt::Barrier,
        base: u32,
        fp8: bool,
        rows: bool,
        bfp: bool,
        init: bool,
    ) {
        if H == 2 {
            for (i, v) in [(1, 0), (49, 0), (71, 0), (86, 0x100010), (70, 0x569)] {
                cfg(i, v)
            }
            for v in [
                0xb2010000, 0xb2050000, 0xb20c0000, 0xb21c0000, 0x5e27fc00, 0x5160000b,
            ] {
                op(v)
            }
            drain()
        }
        if H == 3 {
            for v in [
                0xb2010000, 0xb2050000, 0xb20c0000, 0xb21c0000, 0x3700000f, 0x8a00300a,
            ] {
                op(v)
            }
            // Matrix products overwrite replay instructions but do not
            // touch the SFPU constants or macro definitions between panels.
            if init {
                if rows {
                    configure_lut_macro();
                    // Macro 1 multiplies the decoded values by the broadcast FP8 scale.
                    op(0x710a0900);
                    op(0x71088607);
                    op(0x91000010);
                    op(0x8f000000);
                    op(0x710ac500);
                    op(0x71085300);
                    op(0x91000050);
                    op(0x8f000000);
                    op(0x91003081);
                    op(0x8f000000);
                }
                lut();
            }
            drain()
        }
        let sem = |i: u32| unsafe {
            tt::Semaphore::new(tt::Local::new(0x1b100 + i * 64, 64).unwrap()).unwrap()
        };
        sem(H).swap(0);
        gate.wait();
        for p in 0..if matches!(WIDTH, 2 | 3) {
            core::hint::black_box(8)
        } else {
            8
        } {
            let slot = p % 3 * 256;
            let scale = 768 + (p & 1) * 128;
            if H < 2 {
                if !rows {
                    stage_scales(base + 18432, p * 128 + H * 64, fp8);
                }
            } else if H == 2 {
                if p >= 3 {
                    sem(4).wait(p - 2)
                }
                unpack(base, p, false, slot);
                if !rows {
                    sem(0).wait(p + 1);
                    sem(1).wait(p + 1);
                }
                if p >= 2 {
                    sem(3).wait(p - 1)
                }
                if rows {
                    cfg(71, 1 << 22);
                    cfg(64, 0x10001a);
                    cfg(65, 0x10010);
                    cfg(66, 1);
                    cfg(72, 0x81a);
                    cfg(76, base / 16 + 1152 + p * 16 - 1);
                    cfg(84, 64 + scale * 16);
                    fence();
                    op(0x5e23fc00);
                    op(0x5420000f);
                    op(0x42000081);
                    op(0xa2400006);
                    drain();
                    op(0x5e27fc00);
                } else if fp8 {
                    cfg(71, 1 << 22);
                    cfg(64, 0x10001a);
                    cfg(65, 0x40020);
                    cfg(66, 1);
                    cfg(72, 0x81a);
                    cfg(76, 0x2000 + p * 128 - 1);
                    cfg(84, 64 + scale * 16);
                    fence();
                    op(0x5420000f);
                    for _ in 0..4 {
                        op(0x42088081)
                    }
                    op(0xa2400006);
                    drain();
                } else {
                    unpack(0x20000 + p * 4096, 0, true, scale);
                }
            } else if H == 3 {
                sem(2).wait(p + 1);
                if rows {
                    expand_lut(slot);
                    for b in 0..if fp8 { 4 } else { core::hint::black_box(4) } {
                        for offset in 0..if fp8 { 2 } else { core::hint::black_box(2) } {
                            let parity = offset * 2;
                            op(0xb2010000);
                            op(0x7071e000 + scale + b * 4 + parity);
                            op(0xb2010000 + slot + b * 64 + parity);
                            unsafe { crate::tt_bare::tensix::record_loads::<16, 4, 7>() }
                        }
                    }
                    for _ in 0..3 {
                        op(0x8f000000)
                    }
                    op(0xb2010000);
                    op(0xa28e0800);
                    drain();
                } else {
                    convert(slot, scale, fp8);
                }
            } else {
                sem(3).wait(p + 1);
                pack::<FAST, WIDTH>(0x40000 + p * 8192, !rows || bfp, slot, rows);
            }
            sem(H).swap(p + 1);
        }
        gate.wait();
    }
    // Row-contiguous decode, 64 lanes per K, four 16-K blocks per slot.
    pub fn direct_dot<const H: u32>(
        base: u32,
        x: u32,
        setup: bool,
        first: bool,
        last: bool,
        gate: tt::Barrier,
    ) {
        dot_vectors::<H, false>(1, base, x, setup, first, last, gate)
    }
    pub fn direct_dot_batch<const H: u32>(
        streams: u32,
        base: u32,
        x: u32,
        setup: bool,
        first: bool,
        last: bool,
        gate: tt::Barrier,
    ) {
        dot_vectors::<H, true>(streams, base, x, setup, first, last, gate)
    }
    // The two Dst halves share the final 32 rows of the first
    // half for up to eight FP32 vectors, four rows each.
    #[inline(always)]
    fn dot_vectors<const H: u32, const BATCH: bool>(
        streams: u32,
        base: u32,
        x: u32,
        setup: bool,
        first: bool,
        last: bool,
        gate: tt::Barrier,
    ) {
        if first && H == 2 {
            for (i, v) in [(1, 0), (49, 0), (71, 1 << 22), (86, 0x100010), (70, 9)] {
                direct_cfg(i, v)
            }
            for v in [0xb2010000, 0xb2050000, 0xb20c0000, 0xb21c0000, 0x5160000b] {
                op(v)
            }
        }
        if first && H == 3 {
            for v in [
                0xb2010000, 0xb2050000, 0xb20c0000, 0xb21c0000, 0x3700000f, 0x8a00300a,
            ] {
                op(v)
            }
            // Only template zero is rewritten by LUT expansion. Templates
            // 1..3 survive output groups until the next projection.
            if setup {
                configure_mad_macro();
            }
            issue!(0x91001081);
            issue!(0x8f000000);
        }
        let sem = |a| unsafe { tt::Semaphore::new(tt::Local::new(a, 64).unwrap()).unwrap() };
        let ready = sem(0x1b080);
        let done = sem(0x1b0c0);
        let epoch = (x - if BATCH { 0x20000 } else { 0x90000 }) / 256;
        if first {
            if H == 2 {
                ready.swap(epoch);
                done.swap(epoch);
            }
            gate.wait();
        }
        for p in 0..9 {
            if H == 2 && p < 8 {
                if !first || p >= 2 {
                    done.wait(epoch + p - 1)
                }
                let slot = p % 2 * 512;
                issue!(0x5e27fc00);
                unpack_panel::<true>(base, p, false, slot);
                direct_cfg(64, 0x10001a);
                direct_cfg(65, 0x10010);
                direct_cfg(66, 1);
                direct_cfg(72, 0x81a);
                direct_cfg(76, base / 16 + 1152 + p * 16 - 1);
                direct_cfg(84, 64 + (slot + 256) * 16);
                fence();
                issue!(0x5e23fc00);
                issue!(0x5420000f);
                issue!(0x42000081);
                issue!(0xa2400006);
                drain();
                ready.swap(epoch + p + 1);
            }
            if H == 3 && p != 0 {
                ready.wait(epoch + p);
                let slot = (p - 1) % 2 * 512;
                // Template zero is shared with the LUT pass.
                issue!(0x710a0006);
                issue!(0x71089506);
                issue!(0x91000000);
                issue!(0x8f000000);
                issue!(0x710a4400);
                issue!(0x71085300);
                issue!(0x91000040);
                issue!(0x8f000000);
                lut();
                expand_lut(slot);
                issue!(0x710a0000);
                issue!(0x71088404);
                issue!(0x91000000);
                issue!(0x8f000000);
                issue!(0x91840041);
                issue!(0x8f000000);
                for stream in 0..streams {
                    let x = x + stream * 79872;
                    if first && p == 1 {
                        issue!(0x71600000);
                        issue!(0x71700000)
                    } else {
                        if BATCH {
                            op(0x7063e1e0 + stream * 4)
                        } else {
                            issue!(0x7063e1e0)
                        };
                        if BATCH {
                            op(0x7073e1e2 + stream * 4)
                        } else {
                            issue!(0x7073e1e2)
                        }
                    }
                    // Alternating destination pairs (2,3) and (0,1) keep the
                    // previous sums live while loading both channel parities.
                    for b in 0..4 {
                        op(0xb2010000 + slot + b * 64);

                        unsafe {
                            dot_loads(x + (p - 1) * 256 + b * 64);
                        }
                        op(0x7021e100 - b * 60);
                        op(0x7031e102 - b * 60);
                        unsafe {
                            use crate::tt_bare::tensix::isa::*;
                            crate::tt_bare::tensix_seq!(mad(0, 2, 6, 6), mad(1, 3, 7, 7))
                        }
                    }
                    issue!(0xb2010000);
                    issue!(0x8f000000);
                    if BATCH {
                        op(0x7263e1e0 + stream * 4)
                    } else {
                        issue!(0x7263e1e0)
                    };
                    if BATCH {
                        op(0x7273e1e2 + stream * 4)
                    } else {
                        issue!(0x7273e1e2)
                    };
                }
                issue!(0xa28e0800);
                drain();
                done.swap(epoch + p);
            }
        }
        if !last {
            return;
        }
        gate.wait();
        if H == 4 && BATCH {
            for (i, v) in [
                (1, 1 << 29),
                (12, 64 << 16),
                (13, 16384),
                (18, 1),
                (68, 0),
                (70, 1),
                (71, 0),
                (40, 0),
                (69, 0x1000 - 1),
            ] {
                direct_cfg(i, v)
            }
            fence();
            issue!(0x5e803c00);
            issue!(0x5480000f);
            for s in 0..streams {
                op(0x508401e0 + s * 4);
                op(0x41000000 + u32::from(s + 1 == streams))
            }
            drain()
        }
        if H == 4 && !BATCH {
            for (i, v) in [
                (1, 1 << 29),
                (12, 64 << 16),
                (18, 1),
                (68, 0),
                (70, 1),
                (71, 0),
                (40, 0),
                (69, 0x7000 - 1),
            ] {
                direct_cfg(i, v)
            }
            fence();
            issue!(0x5e803c00);
            issue!(0x5480000f);
            issue!(0x508401e0);
            issue!(0x41000001);
            drain()
        }
        gate.wait();
    }
    // A separate launch is the grid-wide fence between partials and merge.
    // Each group belongs to one tile. Its output has a separate bank region.
    fn merge<const H: u32>(tile: u32, arg: u32, gate: tt::Barrier, bases: [u32; 4]) -> u32 {
        use tt::{Dram, Local, Noc::*};
        let size = if arg & (1 << 22) != 0 { 256 } else { 16384 };
        let parts = 1 << ((arg >> 20) & 3);
        let span = parts * size;
        let start = clock();
        let mut g = tile / 8;
        while g < ((arg >> 6) & 511) {
            unsafe {
                if H == 0 {
                    tt::transfers_on(tile, Zero, |q| {
                        let ev = q
                            .read(
                                Zero,
                                Dram::via(tile % 8, tile / 8 % 3, bases[2] + g * span, span)
                                    .unwrap(),
                                Local::new(0x40000, span).unwrap(),
                            )
                            .unwrap();
                        q.wait(ev).unwrap();
                    })
                }
                gate.wait();
                if H == 4 {
                    for h in 1..parts {
                        add(0x40000 + h * size, size, 0x40000)
                    }
                }
                gate.wait();
                if H == 1 {
                    tt::transfers_on(tile, One, |q| {
                        let ev = q
                            .write(
                                One,
                                Local::new(0x40000, size).unwrap(),
                                Dram::via(tile % 8, tile / 8 % 3, bases[3] + g * size, size)
                                    .unwrap(),
                            )
                            .unwrap();
                        q.wait(ev).unwrap();
                    })
                }
                gate.wait();
            }
            g += 15
        }
        clock().wrapping_sub(start)
    }
    unsafe fn add(src: u32, bytes: u32, dst: u32) {
        unsafe {
            crate::tt_bare::trisc2::rvv::add_blocks(src, bytes, dst);
        }
    }
    fn project<const H: u32>(tile: u32, arg: u32, gate: tt::Barrier, bases: [u32; 4]) -> u32 {
        use tt::{Dram, Local, Noc::*};
        let count = arg & 63;
        let end = (arg >> 6) & 511;
        let slices = 1 + ((arg >> 17) & 7);
        let parts = 1 << ((arg >> 20) & 3);
        let bank = tile % 8;
        let port = tile / 8 % 3;
        let direct = arg & (1 << 22) != 0;
        let loc = |a, n| Local::new(a, n).unwrap();
        let mut read = 0u32;
        let mut deq = 0u32;
        let mut mm = 0u32;
        // The last tile normally has fewer output groups. Let it multicast
        // X while other tiles fetch and expand their first weight panel.
        let staged = arg >> 31 != 0;
        let received = unsafe { tt::Semaphore::new(loc(0x1b400, 64)).unwrap() };
        let stage_time = if staged {
            stage::<H>(tile, arg, bases)
        } else {
            0
        };
        let start = clock();
        unsafe {
            for p in [0x10000, 0x15000] {
                let mut j = H;
                while j < 512 {
                    (p as *mut u32).add(j as usize).write(0x80808080);
                    j += 5
                }
            }
            gate.wait();
            let mut work = |mut channel: Option<&mut tt::Transfers<'_>>| {
                let window = !direct && count * slices > 15 && parts == 1;
                let block = (arg >> 25) & 63;
                let resident = direct || count * slices <= 15;
                let spill = window && end.div_ceil(15) * slices > 44;
                if !staged && H == 0 && count == 1 && end == 1 {
                    let q = channel.as_mut().unwrap();
                    let n = if direct {
                        count * 2048
                    } else {
                        count * slices * 65536
                    };
                    for pos in (0..n).step_by(65536) {
                        let len = (n - pos).min(65536);
                        let _ = q
                            .read(
                                Zero,
                                Dram::new(bank, bases[1] + pos, len).unwrap(),
                                loc(0x90000 + pos, len),
                            )
                            .unwrap();
                    }
                }
                let mut pending = staged && H == 0;
                let loaded = tt::Semaphore::new(loc(0x1b500, 64)).unwrap();
                let consumed = tt::Semaphore::new(loc(0x1b540, 64)).unwrap();
                let mut serial = 1;
                if direct {
                    if H == 0 {
                        loaded.swap(0);
                        consumed.swap(0);
                    }
                    gate.wait();
                }
                let mut job = tile / 8;
                let mut ping = 0;
                let buf = |p: u32| 0x10000 + p * 0x5000;
                let mut idx = job * count / parts + block;
                let weight = |q: &mut tt::Transfers<'_>, i, p| {
                    let _ = q
                        .read(
                            Zero,
                            Dram::via(bank, port, bases[0] + i * 18432, 18432).unwrap(),
                            loc(buf(p) + 2048, 18432),
                        )
                        .unwrap();
                };
                if H == 0 && job < end * parts {
                    weight(channel.as_mut().unwrap(), idx, ping)
                }
                while job < end * parts {
                    let first = idx == job * count / parts;
                    let last = idx + 1 == (job + 1) * count / parts;
                    let next = if window {
                        (job + 15) * count + block
                    } else if last {
                        (job + 15) * count / parts
                    } else {
                        idx + 1
                    };
                    let t = clock();
                    if H == 0 {
                        let q = channel.as_mut().unwrap();
                        q.barrier();
                        if direct && pending {
                            received.wait(1);
                            pending = false;
                        }
                        if spill && !first {
                            let e = q
                                .read(
                                    Zero,
                                    Dram::via(
                                        bank,
                                        port,
                                        bases[2] + job * slices * 16384,
                                        slices * 16384,
                                    )
                                    .unwrap(),
                                    loc(0x50000, slices * 16384),
                                )
                                .unwrap();
                            q.wait(e).unwrap();
                        }
                        if !direct && next < end * count {
                            weight(q, next, 1 - ping)
                        }
                    }
                    read = read.wrapping_add(clock().wrapping_sub(t));
                    if direct {
                        if H == 0 {
                            loaded.swap(serial);
                        }
                        if H == 2 {
                            loaded.wait(serial)
                        }
                    } else {
                        gate.wait();
                    }
                    let u = clock();

                    if direct {
                        if H == 0 && next < end * count {
                            consumed.wait(serial - 1);
                            weight(channel.as_mut().unwrap(), next, 1 - ping)
                        }
                        direct_dot::<H>(
                            buf(ping),
                            0x90000 + (idx % count) * 2048,
                            first,
                            first,
                            last,
                            gate,
                        );
                        if H == 2 {
                            consumed.swap(serial);
                        }
                        serial += 1;
                        deq = deq.wrapping_add(clock().wrapping_sub(u));
                        if last {
                            if H == 1 {
                                let q = channel.as_mut().unwrap();
                                let e = q
                                    .write(
                                        One,
                                        loc(0x70000, 256),
                                        Dram::via(bank, port, bases[2] + job * 256, 256).unwrap(),
                                    )
                                    .unwrap();
                                q.wait(e).unwrap()
                            }
                            gate.wait();
                        }
                    } else {
                        let x = |s: u32| {
                            if window {
                                0x100000 + s * 65536
                            } else {
                                0x90000
                                    + (if resident {
                                        idx % count * slices + s
                                    } else {
                                        s & 1
                                    }) * 65536
                            }
                        };
                        let prefetch = |q: &mut tt::Transfers<'_>, s: u32| {
                            let _ = q
                                .read(
                                    Zero,
                                    Dram::via(
                                        bank,
                                        port,
                                        bases[1] + ((idx % count) * slices + s) * 65536,
                                        65536,
                                    )
                                    .unwrap(),
                                    loc(x(s), 65536),
                                )
                                .unwrap();
                        };
                        if H == 0 && !resident && !window {
                            prefetch(channel.as_mut().unwrap(), 0)
                        }
                        expand::<H, false, 0>(
                            gate,
                            buf(ping),
                            arg & (1 << 24) != 0,
                            arg & (1 << 15) != 0,
                            false,
                            true,
                        );
                        deq = deq.wrapping_add(clock().wrapping_sub(u));
                        let t = clock();
                        if pending {
                            received.wait(1);
                            pending = false;
                        }
                        if H == 0 && !resident && !window {
                            channel.as_mut().unwrap().barrier()
                        }
                        gate.wait();
                        let u = clock();
                        read = read.wrapping_add(u.wrapping_sub(t));
                        let out = if window {
                            0x50000 + (if spill { 0 } else { job / 15 }) * slices * 16384
                        } else {
                            0x70000
                        };
                        matrix::<H, false>(
                            gate,
                            x(0),
                            out,
                            if arg & 65536 == 0 {
                                1
                            } else if arg & (1 << 15) != 0 {
                                3
                            } else {
                                2
                            },
                            !first,
                            slices,
                            arg & (1 << 15) != 0,
                            false,
                        );
                        mm = mm.wrapping_add(clock().wrapping_sub(u));
                        if last || spill {
                            for s in 0..slices {
                                let acc = out + s * 16384;
                                if H == 1 && (last || spill) {
                                    let q = channel.as_mut().unwrap();
                                    let e = q
                                        .write(
                                            One,
                                            loc(acc, 16384),
                                            Dram::via(
                                                bank,
                                                port,
                                                bases[2] + (job * slices + s) * 16384,
                                                16384,
                                            )
                                            .unwrap(),
                                        )
                                        .unwrap();
                                    q.wait(e).unwrap();
                                }
                            }
                            gate.wait();
                        }
                    }
                    if last || window {
                        job += 15
                    }
                    ping = 1 - ping;
                    idx = next;
                }
                if pending {
                    received.wait(1);
                }
                if staged && H == 0 {
                    received.swap(0);
                }
            };
            if H < 2 {
                tt::transfers_on(tile, if H == 0 { Zero } else { One }, |q| work(Some(q)))
            } else {
                work(None)
            }
        }
        match H {
            0 => {
                if tile == 119 && staged {
                    stage_time
                } else {
                    read
                }
            }
            3 => deq,
            2 => mm,
            _ => clock().wrapping_sub(start),
        }
    }
    fn probe<const H: u32>(arg: u32) -> u32 {
        if H != 2 {
            return 0;
        }
        let start = clock();
        for (i, v) in [(1, 0), (49, 0), (71, 0), (86, 0x100010), (70, 9)] {
            cfg(i, v)
        }
        for v in [
            0xb2010000, 0xb2050000, 0xb20c0000, 0xb21c0000, 0x3700000f, 0x8a00300a, 0x5e27fc00,
            0x5160000b,
        ] {
            op(v)
        }
        configure_lut_macro();
        lut();
        for p in 0..8 {
            unpack(0x10000, p, false, 0);
            if arg == 0 {
                expand_lut(0);
                op(0xa28e0800);
                drain();
            }
            if arg != 0 {
                unpack(0x20000 + p * 4096, 0, true, 256);
                convert(0, 256, false)
            }
            pack::<false, 0>(0x40000 + p * 8192, arg == 2, 0, false);
        }
        cfg(66, 0);
        cfg(1, 1 << 29);
        op(0xb2050004);
        drain();
        clock().wrapping_sub(start)
    }
}
#[cfg(not(target_arch = "riscv32"))]
pub const PANEL: usize = 18432;
#[cfg(not(target_arch = "riscv32"))]
/// Encode one 64 by 512 window. Coordinates are in weights. The matrix
/// global multiplier remains separate and applies after the K reduction.
pub fn pack_hw_nvfp4(m: crate::nvfp4::Matrix<'_>, row: usize, k: usize, out: &mut [u8]) {
    assert_eq!(out.len(), PANEL);
    assert!(m.cols.is_multiple_of(16) && m.cols >= 512);
    assert_eq!(m.data.len(), m.scales.len() * 8);
    assert!(row + 64 <= m.rows() && k + 512 <= m.cols && k.is_multiple_of(16));
    for i in 0..64 {
        for (j, (b, s)) in m.blocks(row + i).skip(k / 16).take(32).enumerate() {
            assert_ne!(s & 127, 127);
            let h = j * 64 + i;
            out[16384 + h] = s & 127;
            // Each nibble's low three bits plus seven set the sign bit
            // iff its magnitude is nonzero. No carry crosses a nibble.
            let word = u64::from_le_bytes(*b);
            let mag = word & 0x7777777777777777;
            let sign = (word ^ u64::from(s >> 7).wrapping_neg())
                & (mag + 0x7777777777777777)
                & 0x8888888888888888;
            out[h * 8..h * 8 + 8].copy_from_slice(&(mag | sign).to_le_bytes());
        }
    }
}
#[cfg(not(target_arch = "riscv32"))]
/// Per-tile control words for the mixed matrix kernel. For split K, run
/// the same image a second time with MERGE set after grid completion.
pub fn arguments(rows: usize, k: usize, b: usize, hifi: bool, parts: usize) -> [u32; 120] {
    assert!(matches!(parts, 1 | 2 | 4) && matches!(b, 1 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512));
    assert!(parts == 1 || b <= 32);
    assert!(
        rows > 0
            && rows.is_multiple_of(64)
            && rows <= 512 * 511
            && k.is_multiple_of(512)
            && (512 * parts..=19968).contains(&k)
    );
    std::array::from_fn(|t| {
        (1 << 24)
            | (k / 512) as u32
            | (((rows / 64 + 7 - t % 8) / 8) as u32) << 6
            | ((hifi as u32) << 16)
            | (((b.div_ceil(64) - 1) as u32) << 17)
            | (parts.ilog2() << 20)
    })
}

pub const MERGE: u32 = 1 << 23;
pub const DIRECT: u32 = 1 << 22;
#[cfg(not(target_arch = "riscv32"))]
pub fn scale_table() -> [u8; 512] {
    let mut table = [0; 512];
    for i in 0..127 {
        let w = crate::nvfp4::fp8(i).to_bits() >> 16;
        table[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    table
}

/// Convert the 16-K panel to the single layout shared by ROWS and DIRECT.
/// Scales retain their block order. No additional device allocation is needed.
#[cfg(not(target_arch = "riscv32"))]
pub fn transpose_decode(panel: &mut [u8]) {
    assert_eq!(panel.len(), PANEL);
    for block in panel[..16384].as_chunks_mut::<512>().0 {
        let mut dst = [0u8; 512];
        for (pair, rows) in block.as_chunks::<16>().0.iter().enumerate() {
            for k in 0..8 {
                let a = rows[k];
                let b = rows[k + 8];
                dst[k * 64 + pair] = a & 15 | b << 4;
                dst[k * 64 + 32 + pair] = a >> 4 | b & 240;
            }
        }
        block.copy_from_slice(&dst);
    }
}

pub const STAGE: u32 = 1 << 31;

pub const ROWS: u32 = 1 << 15;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvfp4::{Matrix, fp4, fp8};

    #[test]
    fn both_orders_preserve_values_and_canonicalize_zero() {
        let data: Vec<u8> = (0..65536)
            .map(|i| ((i * 31 + i / 128) % 256) as u8)
            .collect();
        let scales: Vec<u8> = (0..8192)
            .map(|i| (i % 127) as u8 | if i % 3 == 0 { 128 } else { 0 })
            .collect();
        let m = Matrix {
            data: &data,
            scales: &scales,
            cols: 1024,
            global: 0.125,
        };
        let mut page = [0xcc; PANEL];
        pack_hw_nvfp4(m, 64, 512, &mut page);
        for rows in [false, true] {
            if rows {
                transpose_decode(&mut page)
            }
            for r in 0..64 {
                for (k, v) in m.values(64 + r).skip(512).enumerate() {
                    let h = k / 16 * 64 + r;
                    let s = page[16384 + h];
                    let pos = if rows { k * 64 + r } else { h * 16 + k % 16 };
                    let n = page[pos / 2] >> (pos % 2 * 4) & 15;
                    assert_ne!(n, 8);
                    assert!(s < 127);
                    assert_eq!(fp4(n) * fp8(s) * m.global, v);
                }
            }
        }
    }

    #[test]
    fn all_decode_jobs_cover_each_panel_once() {
        for shape in 0..5 {
            let (rows, k) = crate::schedule::shape(shape << 26);
            let count = k / 512;
            for split in [1, 2, 4] {
                let args = arguments(rows as usize, k as usize, 1, true, split);
                let mut seen = vec![0; (rows / 64 * count) as usize];
                for (t, a) in args.into_iter().enumerate() {
                    let mut j = t / 8;
                    let n = split as u32;
                    while j < ((a >> 6) & 511) as usize * split {
                        for i in j as u32 * count / n..(j as u32 + 1) * count / n {
                            let g = i / count * 8 + t as u32 % 8;
                            seen[(g * count + i % count) as usize] += 1;
                        }
                        j += 15;
                    }
                }
                assert!(seen.iter().all(|&n| n == 1))
            }
        }
    }

    #[test]
    #[ignore = "requires local Muse-Glimmer-1.5-30B-NVFP4 checkpoint (set MUSE_MODEL_DIR)"]
    fn model_storage_and_scale_range() {
        let dir = crate::safetensors::default_model_dir();
        let store = crate::safetensors::Store::open(&dir);
        let model = store.model();
        let weights = &model.m[1..];
        assert_eq!(weights.len(), 417);
        let mut bytes = 0;
        for m in weights {
            assert!(m.rows().is_multiple_of(64) && m.cols.is_multiple_of(512));
            assert_eq!(
                m.data.len() + m.scales.len(),
                m.rows() / 64 * (m.cols / 512) * PANEL
            );
            bytes += m.data.len() + m.scales.len();
            assert!(m.scales.iter().all(|s| matches!(s & 127, 0 | 8..=126)));
        }
        assert_eq!(bytes, 14_911_064_064);
    }
}
