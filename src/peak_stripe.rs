// The 64 × 512 row window occupies 4096 consecutive FP32 rows per bank.
// The 120 workers store 4 or 5 rows each. Since 120 is a multiple of 8,
// a single batch of requests spreads evenly over all eight banks.
#[inline(always)]
pub const fn bank_row(chunk: u32, row: u32) -> (u32, u32) {
    (row % 8, chunk * 64 + row / 8)
}

// Permute 4 KiB of IDs before host dequantization. The backing 13 MiB
// embedding buffer can then go straight to the eight GDDR endpoints.
#[cfg(not(target_arch = "riscv32"))]
pub fn bank_order(ids: &[usize; 512]) -> [usize; 512] {
    core::array::from_fn(|i| ids[i % 64 * 8 + i / 64])
}

// Long input positions are multiples of 512. Low bits 0..5 carry the
// number of *additional* chunks. They never enter position-dependent
// attention, and only the final chunk may write the row for the head.
#[inline(always)]
#[allow(dead_code)]
pub const fn chunk_arg(group:u32,index:u32)->u32 {
    let mut value = (group & !63) + (index << 9);
    if index != group & 63 { value &= !(1<<27); }
    value
}

// The device selects the X slot from bits 9..14 of the absolute position.
// Each 64-chunk host window may start at any slot on a continuation.
#[cfg(not(target_arch = "riscv32"))]
pub const fn x_slot(pos:u32)->u32 {
    (pos >> 9) & 63
}

// Limit the global-attention records per launch as well as the count of
// chunks. At 256K this means <=8 chunks. Preserve one host read per tap
// buffer, and let the tracing and step-by-step test images use width one.
#[cfg(not(target_arch = "riscv32"))]
#[allow(dead_code)]
pub fn group_width(pos:u32,available:u32,single:bool,limit:u32)->u32 {
    if single { return 1; }
    // The lookahead read adds one to the previous slot. Finish a group
    // at the end of the X ring so it cannot read slot 64.
    let mut n=available.min(limit.clamp(1,32)).min(64-x_slot(pos));
    while n>1 && n*(pos+n*512).div_ceil(64)>32768 {
        n-=1;
    }
    n
}

// A nonzero descriptor requests the final post-norm writeback. A tap
// reads the current residual again, and layer 52 feeds only the head.
// A group begins with an ordinary input read and ends without a prefetch.
#[inline(always)]
pub const fn row_io(layer:u32, tap:bool, chunk:u32, last:bool)->u32 {
    if layer==0 || layer>=52 || tap { return 0; }
    128 | chunk | ((!last as u32) << 8)
}

#[inline(always)]
pub const fn flush_row(arg:u32, t:u32, slot:u32, fetch:bool)->(u32,u32) {
    bank_row((arg&63)+fetch as u32, t+120*slot)
}
