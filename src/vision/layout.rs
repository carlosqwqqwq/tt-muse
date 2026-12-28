//! Shared host/worker ABI. Stripe 64-row slabs across banks 1..7.
//! Bank zero is excluded even when no draft model is attached.
use super::schedule::*;
pub const BANKS: u32 = 7;
pub const MAX: u32 = 16384;
const SLABS: u32 = (MAX / 64).div_ceil(BANKS);
pub const ROWS: u32 = 64 * 1536;
pub const R: u32 = WIDE_INPUT; // FP32 residual
pub const X: u32 = R + SLABS * ROWS * 4; // left operand
pub const Y: u32 = X + SLABS * ROWS * 2; // FP32 QKV or FP16 MLP
pub const Z: u32 = Y + SLABS * ROWS * 12; // head panels or FP32 residual update
pub const HEAD_BYTES: u32 = 40960;
pub const W: u32 = Z + SLABS * 16 * HEAD_BYTES;
pub const ANGLES: u32 = W + 12 * 1024 * 1024;
pub const PARAM: u32 = ANGLES + SLABS * 64 * 384;
pub const TABLE: u32 = PARAM + 131072;
pub const COMPRESSED: u32 = TABLE + TABLE_BYTES;
pub const COMPRESSED_BYTES: u32 = 0x131_0000;
pub const LAYERS_PER_BATCH: usize = 4;
pub const END: u32 = COMPRESSED + COMPRESSED_BYTES;
pub const EXPAND: u32 = 32;
pub const fn page(op: u32) -> u32 {
    if op == UP { 9216 } else { 16896 }
}
pub const fn op_compressed_bytes(op: u32) -> u32 {
    let (_, _, k, n, _, _) = shape_of(op);
    n.div_ceil(BANKS) * (k / 256) * page(op)
}
pub const fn layer_compressed_bytes() -> u32 {
    op_compressed_bytes(QKV)
        + op_compressed_bytes(OUT)
        + op_compressed_bytes(UP)
        + op_compressed_bytes(DOWN)
}
pub const QKV: u32 = 1;
pub const OUT: u32 = 2;
pub const UP: u32 = 3;
pub const DOWN: u32 = 4;
pub const ADAPT: u32 = 5;
pub const SECOND: u32 = 6;
pub const PROJECT: u32 = 7;
pub const RESIDUAL: u32 = 14;
pub const NORM: u32 = 8;
pub const ROTATE: u32 = 9;
pub const LOCAL: u32 = 10;
pub const FULL: u32 = 11;
pub const POST: u32 = 12;
pub const RMS: u32 = 13;
// (left, output, depth, output tiles, depth per product, GELU)
pub const fn shape_of(op: u32) -> (u32, u32, u32, u32, u32, bool) {
    match op {
        QKV => (X, Y, 1536, 72, 384, false),
        OUT => (X, Z, 1536, 24, 384, false),
        UP => (X, Y, 1536, 140, 384, true),
        DOWN => (Y, Z, 8960, 24, 224, false),
        ADAPT => (Y, Z, 6144, 64, 384, true),
        SECOND => (Z, Y, 4096, 64, 256, true),
        PROJECT => (Y, Z, 4096, 104, 256, false),
        _ => panic!(),
    }
}
pub const fn bank(i: u32) -> u32 {
    1 + i % BANKS
}
pub const fn slab(base: u32, i: u32, bytes: u32) -> u32 {
    base + i / BANKS * bytes
}
#[cfg(any(test, target_arch = "riscv32"))]
pub const fn face(row: u32, c: u32) -> u32 {
    c / 64 * 4096 + row / 8 * 512 + c % 64 / 16 * 128 + row % 8 * 16 + c % 16
}
const _: () = {
    assert!(BASE + 52 * LAYER_BYTES + DRAFT_SHARD <= DRAFT_BASE);
    assert!(DRAFT_BASE + 395 * 13 * PANEL8 <= KV_1M);
    // Legacy BFP8 rings and global cache, 13 groups of four layers.
    assert!(0x80000000u32 + 13 * (67_108_864 + 3 * 524_288) <= PACKED);
    assert!(KV_1M + BANK_1M <= PACKED && PACKED + PACKED_BANK_BYTES <= TRACE);
    assert!(TRACE + 53 * TRACE_ROWS * HIDDEN <= COMPACT);
    assert!(DRAFT_HIGH + (845u32 * 8).div_ceil(7) * PANEL8 <= draft_head(1).1);
    assert!(draft_head(0).1 + DRAFT_SHARD <= COMPACT);
    assert!(COMPACT + 52 * 262144 <= R && R == 0xe7000000);
    assert!(END <= 4_000_000_000);
    // At final RMSNorm the only live input is Z. The FP32 output
    // reuses both the residual and the retired left operand.
    assert!(R + (MAX / 256).div_ceil(BANKS) * 64 * 6656 * 4 <= Y);
    assert!(PARAM + 49152 + 8960 * 4 + 64 <= PARAM + 90112);
    assert!(PARAM + 90112 + MAX / 64 * 4 <= TABLE);
    assert!(16 * HEAD_BYTES * SLABS <= W - Z);
    let mut i = 0;
    while i < MAX / 64 {
        assert!(bank(i) > 0 && bank(i) < 8);
        i += 1;
    }
    let mut op = QKV;
    while op <= PROJECT {
        let (a, b, k, n, step, gelu) = shape_of(op);
        assert!(step <= 448 && k % step == 0 && step % 16 == 0);
        assert!(W + n.div_ceil(BANKS) * 128 * k <= ANGLES);
        if op < ADAPT {
            assert!(op_compressed_bytes(op).is_multiple_of(256));
        }
        let count = if op >= ADAPT {
            SLABS.div_ceil(4)
        } else {
            SLABS
        };
        assert!(
            a + count * 128 * k
                <= if a == X {
                    Y
                } else if a == Y {
                    Z
                } else {
                    W
                }
        );
        assert!(b + count * n * if gelu { 8192 } else { 16384 } <= if b == Y { Z } else { W });
        op += 1;
    }
    assert!(COMPRESSED + LAYERS_PER_BATCH as u32 * layer_compressed_bytes() <= END);
};

// The native DFlash build redirects shard zero above WIDE_INPUT.
// Unlike the legacy schedule this overlaps vision offsets, exclusively
// on the bank which bank() never returns.
#[cfg(not(target_arch = "riscv32"))]
const _: () = {
    assert!(BANKS == 7 && crate::dflash_hw::draft_head(0).0 == 0);
    let mut b = 1;
    while b <= BANKS {
        let (_, base) = crate::dflash_hw::draft_head(b);
        assert!(base + DRAFT_SHARD <= COMPACT);
        b += 1;
    }
    assert!(crate::dflash_resident::PENDING + 65 * 65536 <= COMPACT);
    assert!(crate::dflash_resident::CACHE + 5 * 1048576 <= R);
};

// The last five global FP32 KV allocations retain 16K tokens each.
// Their tails are unused by packed KV and lie above the entire hybrid pool.
pub const RES_SLOTS: usize = 5;
pub const RES_SLOT_BYTES: u32 = 60 * 1024 * 1024;
pub const LAYERS_PER_RES_SLOT: usize = 12;
pub const RES_FLAG: u32 = 1 << 23;
pub const TABLE_BYTES: u32 = 131072 + 8192;

pub const fn res_slot_base(slot: usize) -> u32 {
    cache_base(35 + slot as u32 * 4) + 0x40_0000
}

pub const fn op_offset_within_layer(op: u32) -> u32 {
    match op {
        QKV => 0,
        OUT => op_compressed_bytes(QKV),
        UP => op_compressed_bytes(QKV) + op_compressed_bytes(OUT),
        DOWN => layer_compressed_bytes() - op_compressed_bytes(DOWN),
        _ => panic!(),
    }
}

pub const fn res_layer_op_addr(layer: usize, op: u32) -> u32 {
    res_slot_base(layer / LAYERS_PER_RES_SLOT)
        + (layer % LAYERS_PER_RES_SLOT) as u32 * layer_compressed_bytes()
        + op_offset_within_layer(op)
}

pub const fn adapter_bytes(op: u32) -> u32 {
    let (_, _, k, n, _, _) = shape_of(op);
    n.div_ceil(BANKS) * 128 * k
}

pub const fn res_adapter_addr(op: u32) -> u32 {
    res_slot_base(4)
        + 2 * layer_compressed_bytes()
        + match op {
            ADAPT => 0,
            SECOND => adapter_bytes(ADAPT),
            PROJECT => adapter_bytes(ADAPT) + adapter_bytes(SECOND),
            _ => panic!(),
        }
}

pub const RES_TABLE: u32 = res_adapter_addr(PROJECT) + adapter_bytes(PROJECT);

pub const fn res_slot_contains(addr: u32, len: u32) -> bool {
    let mut slot = 0;
    while slot < RES_SLOTS {
        let base = res_slot_base(slot);
        if addr >= base && addr < base + RES_SLOT_BYTES && len <= base + RES_SLOT_BYTES - addr {
            return true;
        }
        slot += 1;
    }
    false
}

const _: () = {
    let mut s = 0;
    while s < RES_SLOTS {
        let base = res_slot_base(s);
        assert!(base == cache_base(35 + s as u32 * 4) + 0x40_0000);
        assert!(base >= KV_1M + BANK_1M && base + RES_SLOT_BYTES <= PACKED);
        assert!(base + RES_SLOT_BYTES == cache_base(36 + s as u32 * 4));
        assert!(base.is_multiple_of(256));
        s += 1;
    }
    assert!(LAYERS_PER_RES_SLOT as u32 * layer_compressed_bytes() <= RES_SLOT_BYTES);
    let mut l = 0;
    while l < 50 {
        let mut op = QKV;
        while op <= DOWN {
            let addr = res_layer_op_addr(l, op);
            assert!(addr.is_multiple_of(256));
            assert!(
                addr + op_compressed_bytes(op)
                    <= res_slot_base(l / LAYERS_PER_RES_SLOT) + RES_SLOT_BYTES
            );
            op += 1;
        }
        l += 1;
    }
    let end = res_slot_base(4) + RES_SLOT_BYTES;
    let mut op = ADAPT;
    while op <= PROJECT {
        let addr = res_adapter_addr(op);
        assert!(addr.is_multiple_of(256) && addr + adapter_bytes(op) <= end);
        op += 1;
    }
    assert!(RES_TABLE.is_multiple_of(256) && RES_TABLE + TABLE_BYTES <= end);
    assert!(res_slot_contains(RES_TABLE, TABLE_BYTES));
};

#[test]
fn resident_boundaries() {
    for (slot, base) in [
        0xa118_0000,
        0xa530_0000,
        0xa948_0000,
        0xad60_0000,
        0xb178_0000,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(res_slot_base(slot), base);
        let end = base + RES_SLOT_BYTES;
        assert!(base >= KV_1M + BANK_1M && end <= PACKED);
        assert!(res_slot_contains(base, RES_SLOT_BYTES));
        assert!(!res_slot_contains(base - 1, 2));
        assert!(!res_slot_contains(end - 1, 2));
        assert!(!res_slot_contains(end, 1));
        assert!(!res_slot_contains(base, u32::MAX));
        for l in 0..52 {
            let start = cache_base(l);
            assert!(end <= start || base >= start + 0x40_0000);
        }
    }
}
