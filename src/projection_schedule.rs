// Physical columns are 64-wide, grouped by GDDR bank. Every worker
// computes a full-width panel. The last 16 panels are shared among
// helpers in the same bank, with no splitting or reordering along K.
pub const PARTS: u32 = 4;
pub const EXTRA: u32 = 8 / PARTS;
pub const HELPERS: u32 = 16 * PARTS;

pub const fn qkv_owner(group: u32, slice: u32) -> u32 {
    if group < 120 {
        group
    } else {
        group % 8 + 8 * ((group / 8 - 15) * PARTS + slice / EXTRA)
    }
}

// Tiles 104..120 fetch the two extra panels per bank first, then
// perform their own full-strip multiply while the helpers finish.
pub const fn qkv_share(tile: u32) -> u32 {
    tile + 16
}

// Inverse of qkv_owner for a participating helper.
pub const fn qkv_extra(tile: u32) -> (u32, u32) {
    (
        120 + tile / (8 * PARTS) * 8 + tile % 8,
        tile / 8 % PARTS * EXTRA,
    )
}
const _: () = assert!(HELPERS <= 104 && 8 % PARTS == 0);

// Each X source owns a 256-row half. The relays transfer one 128-row
// quarter at a time. Paired GLU products retire X only on the Up pass.
pub const fn x_owner(k: u32, step: u32, half: u32, glu: bool) -> u32 {
    if k == 39 && glu {
        return 13 + step + half * 52;
    }
    step + half * if k <= 13 { 4 * k } else { k }
}

pub const fn x_release(step: u32, last: bool, slice: u32) -> Option<u32> {
    if last && slice % 2 == 1 {
        Some(4 * step + 1 + slice / 2)
    } else {
        None
    }
}

// DMA publishes an aligned 64 or 128 B marker after the data ACKs.
// A marker is not an atomic semaphore. Flush the non-coherent BabyRISCV
// L0 cache before every load. Generations restart at zero each launch.
#[cfg(target_arch = "riscv32")]
#[inline(never)]
pub fn wait_marker(address: u32, epoch: u32) {
    loop {
        crate::tt_bare::fence();
        if unsafe { (address as *const u32).read_volatile() } >= epoch {
            crate::tt_bare::fence();
            break;
        }
    }
}

pub const X_FREE: u32 = 0x1b640;
pub const X_READY: u32 = 0x1b700;
pub const X_ARRIVALS: u32 = 0x800c0;
pub const X_REPLY: u32 = 0x1b680;

pub const X_CONSUMERS: u32 = 104;
pub const RELAY_A: u32 = 119;
pub const RELAY_B: u32 = 105;

// All X casts stop at 0x150000. A 32 KiB norm row including the
// discarded tail of its second unpack fits before the first residual.
pub const NORM_W:u32=0x150000;
// Reuse the top of the Up output interval after projection retirement.
// Separate from 0x80000, where the X receive credits are recycled.
pub const PRE_NORM_W:u32=0x88000;
#[inline(always)]
pub const fn following_norm(l:u32,p:u32,end:u32)->Option<u32> {
    if p==1 || (p==3 && l+1<end) { Some(l*4+p+1) } else { None }
}

#[inline(always)]
pub const fn norm_sender(tile:u32,p:u32)->bool {
    tile==X_CONSUMERS && p&1!=0
}

pub const fn x_relay(q: u32) -> u32 {
    if q.is_multiple_of(2) { RELAY_A } else { RELAY_B }
}

pub const fn x_arrivals(q: u32) -> u32 {
    X_ARRIVALS + q / 2 * 64
}

pub const fn x_relay_slot(i: u32) -> u32 {
    0x20000 + i % 3 * 131072
}

pub const fn x_port(t: u32) -> u32 {
    (t / 8 + t % 8) % 3
}

// QKV has no idle workers. One acknowledged half-row multicast also
// publishes two quarter-row generations expected by the shared H2 loop.
pub const fn qkv_ready(half: u32) -> u32 {
    X_READY + half * 128
}

// H1 sends the half-row QKV input while H0 may use command buffer 0
// on the same NIU. Automatic splitting forbids launching on *any*
// other command buffer of that NIU until the split finishes. Only
// the dedicated quarter relays have exclusive NIU ownership.
pub const fn cast_packet(n:u32) -> u32 {
    if n==131072 { n } else if n>16384 {16384} else {n}
}

// One half-row lane per NIU, two quarters per step. Compare modulo
// 2^32. In flight distance is bounded by the finite 39-step schedule.
#[inline(always)]
pub const fn x_delivered(start:u32,ack:u32,step:u32,slice:u32)->bool {
    let need=((step-1)*2+slice/4+1)*8;
    (ack.wrapping_sub(start) as i32)>=need as i32
}

// Step zero uses the initial collective. The two sets of subsequent
// Down senders are disjoint, one 256-row half per tile.
pub const fn down_source(tile: u32, glu: bool) -> Option<(u32, u32)> {
    let half = (tile >= x_owner(39, 0, 1, glu)) as u32;
    let first = x_owner(39, 0, half, glu);
    if tile <= first || tile >= first + 39 {
        None
    } else {
        Some((tile - first, half))
    }
}

// Each pair of complete 12-tile rows maps to 24 output strips. Mirroring
// only the unmatched strips pairs the two halves of the worker mesh with
// the corresponding groups of four GDDR banks. The last row is partial.
#[inline(never)]
pub fn wire_group(tile: u32) -> u32 {
    if tile < 96 && (tile % 12 < 6) != (tile % 8 < 4) {
        tile / 24 * 48 + 23 - tile
    } else {
        tile
    }
}

// The first chunk can populate the temporary BFP8 ring directly from
// the expansion serving its own matrix multiply. All offsets below are
// bank-local. The bank is always the low three bits of the source tile.
#[inline(always)]
pub const fn seed_panel(offset:u32,layer_bytes:u32)->u32 {
    offset % layer_bytes / 18432
}
#[inline(always)]
pub const fn seed_release(qkv:bool, i:u32)->u32 {
    if qkv {i} else {0}
}

// Minimum-cost assignment of 104 strips to physical workers with
// 13 per bank. Read replies and ring writes take reverse routes.
// See audit/peak/owner_map.py. The GDDR addresses stay canonical.
#[inline(never)]
pub fn local_group(tile:u32)->u32 {
    const MAP:[u8;104]=[
        1, 64, 0, 48, 8, 17, 12, 60, 84, 4, 52, 13,
        40, 16, 24, 32, 9, 33, 36, 20, 68, 28, 5, 29,
        88, 96, 89, 65, 18, 42, 92, 44, 61, 37, 14, 38,
        72, 56, 41, 3, 27, 51, 76, 100, 53, 23, 47, 71,
        80, 57, 90, 19, 43, 67, 85, 101, 62, 15, 39, 63,
        81, 66, 11, 59, 35, 83, 77, 86, 7, 55, 31, 79,
        99, 75, 74, 2, 50, 26, 95, 87, 22, 70, 46, 94,
        91, 98, 34, 10, 82, 58, 103, 54, 30, 6, 78, 102,
        93, 69, 49, 25, 73, 97, 45, 21,
    ];
    MAP[tile as usize] as u32
}

#[inline(always)]
pub const fn extra_slice(first:u32,s:u32)->u32 {
    first+(s-8)
}

// Each of the 13 otherwise idle tiles 106..119 can serve eight
// consumers. Slots are reused only after the reader returns a credit.
// The other inactive tiles include both X relays (105 and 119).
pub const ASSIST: u32 = 0x1b800;
#[inline(always)]
pub const fn assist_slot(job: u32) -> u32 {
    job % 8 / 3 + 3 * (job % 8 % 3)
}

// Map each slot to twelve same-column recipients and one overflow.
#[inline(always)]
pub const fn assist_owner(t: u32, job: u32) -> u32 {
    let slot = assist_slot(job);
    let lane = if t == 106 { 12 } else { (t % 12 + 12 - slot) % 12 };
    lane + 13 * slot
}

#[inline(always)]
pub const fn assist_source(t: u32) -> u32 {
    if t % 13 == 12 { 106 } else { 107 + (t + 1) % 12 }
}

// Keep the first panel local for the SFPU configuration and LUT.
// After that, each helper serves slots 0,3,6 then 1,4,7 then
// 2,5 on successive visits. Each consumer reads one in three.
#[inline(always)]
pub const fn assist_count(visits: u32) -> u32 {
    8 * ((visits - 1) / 3) + 3 * ((visits - 1) % 3)
}

#[inline(always)]
pub const fn assist_visit(job: u32) -> u32 {
    (job / 8) * 3 + job % 8 / 3 + 1
}

#[inline(always)]
pub const fn assist_remote(t: u32, n: u32) -> bool {
    n != 0 && (n - 1) % 3 == t / 13 % 3
}

#[inline(always)]
pub const fn assist_panel(owner: u32, k: u32, paired: bool, n: u32) -> u32 {
    let up = paired && !n.is_multiple_of(2);
    (owner / 8 + (up as u32) * 39) * k + (n >> paired as u32)
}

// H0 publishes W only after its NoC read fence. H2 releases each slot
// only after its last UNPACR drains. The slots are shared with the
// short-only expansion helpers, which are never active on RING_READ.
pub const W_READY: u32 = ASSIST;
pub const W_FREE: u32 = ASSIST + 64;

// The two counters change ownership at a team barrier. The supplier
// tiles 104..120 receive extra-W retirements. The disjoint X owners
// receive release counts. H0 publishes local primary W on Q_READY.
pub const Q_RELEASE: u32 = W_READY;
pub const Q_READY: u32 = W_FREE;
const _: () = assert!(0x10000 + 34816 <= W_READY && W_FREE + 64 <= 0x20000);
const _: () = assert!(EXTRA == 2);

#[inline(always)]
pub const fn q_extra_slot(i: u32) -> u32 {
    if i.is_multiple_of(2) { 0x20000 } else { 0x80000 }
}

// Each helper takes one duplicate from each half, balancing both
// releases at exactly five products. Issued parity selects Dst.
// Logical slot selects W, X and the accumulator address in L1.
#[inline(always)]
pub const fn q_issue(s: u32) -> u32 {
    match s {
        4 => 8,
        5..=8 => s - 1,
        _ => s,
    }
}

#[inline(always)]
pub const fn q_slice(first: u32, slot: u32) -> u32 {
    first / 2 + 4 * (slot - 8)
}

#[inline(always)]
pub const fn q_release(step: u32, s: u32, slices: u32) -> Option<u32> {
    if s + 1 == slices / 2 {
        Some(2 * step + 1)
    } else if s + 1 == slices {
        Some(2 * step + 2)
    } else { None }
}

// The final GLU Up retires all four quarters of K step 12.
// Retain that value until the first complete BF16 page is visible.
#[inline(always)]
pub const fn glu_ready(page: u32) -> u32 {
    4 * 13 + 1 + page
}
