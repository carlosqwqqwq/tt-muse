//! Native 64-token packed panels for the million-token pool.
//! The four K header fragments always occupy [0,512). Each strip
//! owns a disjoint K payload or one entire V half including its header.

#[inline(always)]
pub const fn payload(bytes: u32, strip: u32) -> (u32, u32) {
    let len = if strip < 4 {
        bytes / 8 - 128
    } else {
        bytes / 4
    };
    let dst = if strip < 4 {
        512 + strip * len
    } else {
        (strip - 2) * len
    };
    (dst, len)
}

/// The format byte has already been stripped of the Q height.
/// QK uses the first half of this panel. PV uses two V operands.
#[inline(always)]
pub const fn value_stride(fmt: u32) -> u32 {
    if fmt == 7 { 2304 } else { 4352 }
}

/// Eight complete BF16 panels live only on the 13 non-owner helpers.
/// The remote staging area ends immediately before the local expander.
pub const BF16_PANEL: u32 = 65536;

/// A second pair adds 42 complete 512-channel pages before Up.
/// Keep both sets of 84 pages in [0xc0000,0x114000), below R.
#[inline(always)]
pub const fn up_offset(rows: u32) -> u32 {
    if rows == 256 { 42 * 2048 } else { 0 }
}

/// Split each 256-row Down input across the original owner and a
/// second owner 39 tiles away. Each tile handles at most 128 rows.
#[inline(always)]
pub const fn down_target(job: u32, rows: u32) -> (u32, u32) {
    let row = job % rows;
    (job / rows + row / 128 * 39, row % 128)
}

/// 39 panels each for rows 0..128 and 128..256. Each owner holds
/// exactly two 64 KiB BF16 pages once the FP32 scatter has retired.
pub const fn down_live(tile: u32) -> u32 {
    if tile < 78 {128} else {0}
}

pub const fn tilized_row(local: u32) -> u32 {
    0xb0000 + local / 64 * 65536 + local % 64 * 32
}
